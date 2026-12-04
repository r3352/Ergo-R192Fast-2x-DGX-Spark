#!/usr/bin/env python3
"""Build or verify the seven released Ergo R192Fast GGUF shards."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import shutil
import struct

from assets import LICENSE_SHA, MANIFESTS, OLD_TYPES_SHA, PARENT, RECIPE, TYPES_SHA, hashes, prepare, selections, sha
from dense import quantize, smoke
from gguf import Header, require, runs

DENSE = {entry["name"]: entry for entry in RECIPE["tensors"]}


def copy_span(src, dst, begin, size):
    src.seek(begin)
    while size:
        data = src.read(min(8 << 20, size))
        require(data, "Truncated input")
        dst.write(data)
        size -= len(data)


def prune_shard(src, dst, mask, number):
    h = Header(src)
    header, expected = h.compose(mask, number)
    with src.open("rb") as raw, dst.open("wb") as out:
        out.write(header)
        for tensor in h.physical:
            offset = h.data + tensor.offset
            routed = tensor.routing(256)
            if routed:
                layer, _, width = routed
                for first, count in runs(mask[layer]):
                    copy_span(raw, out, offset + first * width, count * width)
            else:
                copy_span(raw, out, offset, tensor.extent)
        require(out.tell() == expected, "Unexpected pruned shard size")


def corrected_types(header, h, table):
    kind, lo, hi = h.meta["tokenizer.ggml.token_type"]
    require(kind == 9 and struct.unpack_from("<IQ", header, lo) == (5, 262144), "Invalid GGUF token type array")
    original = bytes(header[lo + 12:hi])
    require(hashlib.sha256(original).hexdigest() == OLD_TYPES_SHA and hashlib.sha256(table).hexdigest() == TYPES_SHA,
            "Bad parent or official token type digest")
    corrected = bytearray(original)
    for idx in (4, 5, 6, *range(106, 247)):
        require(struct.unpack_from("<i", original, 4 * idx)[0] == 1, "Incorrect original token type")
        struct.pack_into("<i", corrected, 4 * idx, 4)
    require(corrected == table, "Unexpected token type change")
    header[lo + 12:hi] = table


def fast_header(h, table):
    header = bytearray(h.raw)
    if "general.name" in h.meta:
        kind, lo, hi = h.meta["general.name"]
        require(kind == 8 and header[lo + 8:hi] == b"ErgoR192" and h.value("ergo.expert_count") == 192 and
                h.value("ergo.expert_used_count") == 8, "Wrong intermediate model")
        header[lo + 8:hi] = b"R192Fast"
        corrected_types(header, h, table)
    offset = 0
    for tensor in h.physical:
        kind, size = tensor.typ, tensor.extent
        if tensor.name in DENSE:
            e = DENSE[tensor.name]
            require(kind == 8 and tensor.shape == (e["cols"], e["rows"]) and size == e["cols"] * e["rows"] * 34 // 32,
                    f"Invalid intermediate Q8_0 tensor {tensor.name}")
            kind, size = e["ggml_type"], e["quant_bytes"]
        require(size % 32 == 0, "Misaligned tensor")
        struct.pack_into("<IQ", header, tensor.offpos - 4, kind, offset)
        offset += size
    return bytes(header), h.data + offset


def fast_shard(src, dst, work):
    h = Header(src)
    header, expected = fast_header(h, (work / "official-token-types.i32le").read_bytes())
    with src.open("rb") as raw, dst.open("wb") as out:
        out.write(header)
        for tensor in h.physical:
            if tensor.name in DENSE:
                e = DENSE[tensor.name]
                dense = work / "dense" / (tensor.name + ".bin")
                require(dense.stat().st_size == e["quant_bytes"], f"Wrong size for {tensor.name}")
                with dense.open("rb") as data:
                    copy_span(data, out, 0, e["quant_bytes"])
            else:
                copy_span(raw, out, h.data + tensor.offset, tensor.extent)
        require(out.tell() == expected, "Unexpected assembled shard size")


def produce(work, release):
    require(sha(work / "inputs" / "LICENSE.md") == LICENSE_SHA, "Incorrect source license")
    fast = release == "R192Fast"
    output = work / release
    output.mkdir(exist_ok=True)
    manifest = release + ".sha256"
    expected = hashes(manifest)
    mask = selections()
    inputs = list(hashes("R192.sha256").items()) if fast else [(e["name"], e["sha256"]) for e in PARENT["shards"]]
    require(len(expected) == len(inputs) == 7, "Invalid shard manifests")
    for i, ((src_name, src_sha), (name, expected_sha)) in enumerate(zip(inputs, expected.items()), 1):
        src = work / ("R192" if fast else "inputs") / src_name
        dst = output / name
        if dst.exists():
            require(sha(dst) == expected_sha, f"Existing shard failed verification: {dst.name}")
            continue
        require(sha(src) == src_sha, f"Source SHA-256 mismatch: {src.name}")
        partial = dst.with_suffix(".partial")
        if fast:
            fast_shard(src, partial, work)
        else:
            prune_shard(src, partial, mask, i)
        require(sha(partial) == expected_sha, f"Output SHA-256 mismatch: {partial.name}")
        partial.replace(dst)
        print(f"Verified {i}/7: {dst.name}  {expected_sha}", flush=True)
    shutil.copyfile(work / "inputs" / "LICENSE.md", output / "LICENSE.md")
    shutil.copyfile(MANIFESTS / "reap_kept_experts.json", output / "reap_kept_experts.json")
    shutil.copyfile(MANIFESTS / manifest, output / "weights.sha256")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["assets", "smoke", "prune", "dense", "assemble", "verify"])
    p.add_argument("work", type=Path, help="Dedicated build directory")
    p.add_argument("--threads", type=int, default=4, choices=range(1, 33), metavar="1-32")
    args = p.parse_args()
    work = args.work.resolve()
    if args.step == "verify":
        expected = hashes("R192Fast.sha256")
        for name, digest in expected.items():
            require(sha(work / "R192Fast" / name) == digest, f"Release SHA-256 mismatch: {name}")
        print("Verified all seven R192Fast release shards")
        return
    work.mkdir(exist_ok=True, parents=True)
    with (work / ".quant.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.step == "assets":
            prepare(work)
        elif args.step == "smoke":
            smoke(work)
        elif args.step == "prune":
            produce(work, "R192")
        elif args.step == "dense":
            quantize(work, args.threads)
        else:
            produce(work, "R192Fast")


if __name__ == "__main__":
    main()
