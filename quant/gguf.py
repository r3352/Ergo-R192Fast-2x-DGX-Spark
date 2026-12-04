"""Read the model's GGUF v3 table and derive expert slice coordinates."""
from dataclasses import dataclass
import itertools
import math
import re
import struct

MiB = 1 << 20
ALIGN = 32
QUANT = {0: (1, 4), 16: (256, 66), 29: (256, 56)}
EXPECTED = {
    "ffn_up_exps.weight": ((8192, 4096, 256), {16, 29}),
    "ffn_down_exps.weight": ((4096, 8192, 256), {16}),
    "ffn_gate_inp.weight": ((8192, 256), {0}),
    "exp_probs_b.bias": ((256,), {0}),
    "ffn_post_exp_norm.weight": ((8192, 256), {0}),
}
NUMERIC_META = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
LABELS = {"general.name": (b"Src Bf16", b"ErgoR192"),
          "general.size_label": (b"256x27B", b"192x27B")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def aligned(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def integer(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]


def short_string(f):
    n = integer(f, "Q")
    require(n <= 4096, "Oversized GGUF name")
    return f.read(n).decode()


def skip_value(f, kind):
    if kind in NUMERIC_META:
        f.seek(struct.calcsize("<" + NUMERIC_META[kind]), 1)
    elif kind == 8:
        f.seek(integer(f, "Q"), 1)
    elif kind == 9:
        sub, n = integer(f, "I"), integer(f, "Q")
        require(n < 5_000_000, "Oversized metadata array")
        if sub in NUMERIC_META:
            f.seek(n * struct.calcsize("<" + NUMERIC_META[sub]), 1)
        elif sub == 8:
            for _ in range(n):
                f.seek(integer(f, "Q"), 1)
        else:
            raise ValueError("Unexpected nested metadata")
    else:
        raise ValueError("Unexpected metadata type " + str(kind))


@dataclass
class Tensor:
    name: str
    shape: tuple
    typ: int
    offset: int
    dimpos: int
    offpos: int
    extent: int = 0

    def routing(self, count):
        match = re.fullmatch(r"blk\.(\d+)\.(.+)", self.name)
        role = match.group(2) if match else ""
        if role not in EXPECTED:
            require(not self.shape or self.shape[-1] != count, "Unrecognized expert axis: " + self.name)
            return None
        expected, types = EXPECTED[role]
        require(self.shape == expected[:-1] + (count,) and self.typ in types, "Unexpected routed tensor: " + self.name)
        layer = int(match.group(1))
        require(1 <= layer <= 63, "Invalid routed layer")
        block, size = QUANT[self.typ]
        require(self.shape[0] % block == 0, "Quant block crosses first dimension")
        bytes_per_expert = math.prod(self.shape[:-1]) * size // block
        require(self.extent == bytes_per_expert * count, "Expert tensor extent mismatch: " + self.name)
        return layer, role, bytes_per_expert


class Header:
    def __init__(self, path):
        self.size = path.stat().st_size
        with path.open("rb") as f:
            require(f.read(4) == b"GGUF" and integer(f, "I") == 3, "Unexpected GGUF header")
            n, nm = integer(f, "Q"), integer(f, "Q")
            require(0 < n <= 5000 and 0 < nm <= 2048, "Unexpected header counts")
            self.meta = {}
            for _ in range(nm):
                key, typ = short_string(f), integer(f, "I")
                require(key not in self.meta, "Duplicate metadata key")
                start = f.tell()
                skip_value(f, typ)
                self.meta[key] = typ, start, f.tell()
            self.directory_start = f.tell()
            self.tensors = []
            for _ in range(n):
                name, nd = short_string(f), integer(f, "I")
                require(0 < nd <= 4, "Unexpected rank: " + name)
                dimpos = f.tell()
                shape = tuple(integer(f, "Q") for _ in range(nd))
                typ, offpos = integer(f, "I"), f.tell()
                self.tensors.append(Tensor(name, shape, typ, integer(f, "Q"), dimpos, offpos))
            self.data = aligned(f.tell())
            require(self.data <= 32 * MiB, "Unexpected header length")
            f.seek(0)
            self.raw = f.read(self.data)
        self.physical = sorted(self.tensors, key=lambda t: t.offset)
        require(self.physical[0].offset == 0, "Nonzero initial tensor offset")
        for t, next_off in zip(self.physical, [x.offset for x in self.physical[1:]] + [self.size - self.data]):
            t.extent = next_off - t.offset
            require(t.extent > 0 and t.extent % ALIGN == 0 and t.offset % ALIGN == 0, "Invalid alignment: " + t.name)
        require(len({t.name for t in self.tensors}) == len(self.tensors), "Duplicate tensor name")

    def value(self, key):
        typ, begin, end = self.meta[key]
        return struct.unpack("<" + NUMERIC_META[typ], self.raw[begin:end])[0]

    def compose(self, keep, index):
        draft = bytearray(self.raw)
        require(self.value("split.no") == index - 1 and self.value("split.count") == 7, "Invalid shard numbering")
        require(self.value("split.tensors.count") == 1149, "Unexpected tensor count")
        if index == 1:
            require(self.value("ergo.expert_count") == 256 and self.value("ergo.expert_used_count") == 8, "Invalid model routing")
            typ, start, _ = self.meta["ergo.expert_count"]
            struct.pack_into("<" + NUMERIC_META[typ], draft, start, 192)
            for key, (old, new) in LABELS.items():
                typ, start, end = self.meta[key]
                require(typ == 8 and self.raw[start+8:end] == old and len(old) == len(new),
                        "Unexpected source label: " + key)
                draft[start+8:end] = new
        else:
            require("ergo.expert_count" not in self.meta, "Unexpected shard metadata")
        output_offset = 0
        for t in self.physical:
            spec = t.routing(256)
            struct.pack_into("<Q", draft, t.offpos, output_offset)
            if spec:
                layer, _, width = spec
                struct.pack_into("<Q", draft, t.dimpos + 8 * (len(t.shape) - 1), len(keep[layer]))
                output_offset += width * len(keep[layer])
            else:
                output_offset += t.extent
        return bytes(draft), self.data + output_offset


def runs(ids):
    for _, group in itertools.groupby(enumerate(ids), key=lambda pair: pair[1] - pair[0]):
        sequence = [idx for _, idx in group]
        yield sequence[0], len(sequence)
