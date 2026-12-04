"""Check public source files and extract the calibration columns and vocabulary types."""
import hashlib
import json
import math
from pathlib import Path
import struct

from gguf import Header, require

HERE = Path(__file__).resolve().parent
MANIFESTS = HERE / "manifests"
RECIPE = json.loads((MANIFESTS / "dense.json").read_text())
PARENT = json.loads((MANIFESTS / "parent.json").read_text())
LICENSE_SHA = "8d5d4e7df1df6709a71c014875ea1b773ca4f896ac485f1c82ea2a26f7354fb9"
VOCAB_SHA = "8146667a1240dd1078cb744fed064230b0d86fdfeda5321d749cb9109a9e5431"
TYPES_SHA = "03f5365edd6dab3e79bf81d1e7b644f2e13ae2910d372461d6aafc5a5b834e38"
OLD_TYPES_SHA = "e6258711f578a79be803fe7e9608c9f9a4a50d301378b6418b5582a89e713ddc"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def hashes(filename):
    return dict((name, digest) for digest, name in
                (line.split() for line in (MANIFESTS / filename).read_text().splitlines()))


def selections():
    path = MANIFESTS / "reap_kept_experts.json"
    require(sha(path) == PARENT["selection_sha256"], "Incorrect selection digest")
    mapping = {int(layer): ids for layer, ids in json.loads(path.read_text()).items()}
    require(set(mapping) == set(range(1, 64)), "Incorrect set of routed layers")
    for layer, ids in mapping.items():
        require(len(ids) == 192 and ids == sorted(set(ids)) and
                all(type(i) is int and 0 <= i < 256 for i in ids), f"Invalid expert IDs in layer {layer}")
    return mapping


def varint(data, index):
    value = 0
    for shift in range(0, 64, 7):
        byte = data[index]
        index += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, index
    raise ValueError("Invalid protobuf varint")


def fields(data):
    index = 0
    while index < len(data):
        tag, index = varint(data, index)
        wire = tag & 7
        if wire == 0:
            value, index = varint(data, index)
        else:
            if wire == 2:
                size, index = varint(data, index)
            elif wire in (1, 5):
                size = 8 if wire == 1 else 4
            else:
                raise ValueError("Unexpected protobuf wire type")
            require(index + size <= len(data), "Truncated protobuf field")
            value = data[index:index + size]
            index += size
        yield tag >> 3, value


def prepare(work):
    selections()
    inputs = work / "inputs"
    require(sha(inputs / "LICENSE.md") == LICENSE_SHA, "Incorrect source license")
    vocab = inputs / "tokenizer.model"
    require(sha(vocab) == VOCAB_SHA, "Incorrect Amazon SentencePiece model")
    table = b"".join(struct.pack("<i", dict(fields(piece)).get(3, 1))
                     for tag, piece in fields(vocab.read_bytes()) if tag == 1)
    require(len(table) == 4 * 262144 and hashlib.sha256(table).hexdigest() == TYPES_SHA,
            "Incorrect SentencePiece types")
    tmp = work / "official-token-types.tmp"
    tmp.write_bytes(table)
    tmp.replace(work / "official-token-types.i32le")

    cal = inputs / "ergo-imatrix.gguf"
    require(sha(cal) == RECIPE["calibration_source_sha256"], "Incorrect source imatrix")
    h = Header(cal)
    require(h.value("imatrix.chunk_count") == 372, "Incorrect calibration dataset")
    tensors = {t.name: t for t in h.tensors}
    tmp = work / "dense-calibration.tmp"
    with cal.open("rb") as src, tmp.open("wb") as out:
        for entry in RECIPE["tensors"]:
            name = entry["name"]
            if entry["sums"] == -1:
                require(name in ("output.weight", "token_embd.weight") and entry["counts"] == -1,
                        f"Missing calibration for {name}")
                continue
            for key, suffix, width in (("sums", ".in_sum2", entry["cols"]), ("counts", ".counts", 1)):
                tensor = tensors[name + suffix]
                require(tensor.typ == 0 and math.prod(tensor.shape) == width and out.tell() == entry[key],
                        f"Calibration layout mismatch for {name}")
                src.seek(h.data + tensor.offset)
                data = src.read(width * 4)
                require(len(data) == width * 4, "Truncated imatrix")
                out.write(data)
    require(sha(tmp) == RECIPE["calibration_slice_sha256"], "Incorrect selected calibration digest")
    tmp.replace(work / "dense-calibration.f32")
    print("Verified Amazon token types, the retained-expert mapping and 256 calibration vectors", flush=True)
