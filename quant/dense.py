"""Retrieve pinned safetensors byte ranges and encode dense matrices on the CPU."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

from assets import RECIPE, sha
from gguf import require

CHUNK = 16 << 20


def fetch(entry, lo, hi):
    size = entry["shard_bytes"]
    require(0 <= lo < hi <= size, "Invalid safetensors range")
    base = f"https://huggingface.co/{RECIPE['repo']}/resolve/{RECIPE['revision']}/{quote(entry['file'])}"
    for attempt in range(7):
        try:
            url = f"{base}?range={lo}-{hi - 1}&attempt={attempt}"
            request = Request(url, headers={"Range": f"bytes={lo}-{hi - 1}", "Accept-Encoding": "identity"})
            with urlopen(request, timeout=90) as response:
                expected = f"bytes {lo}-{hi - 1}/{size}"
                require(response.status == 206 and response.headers.get("Content-Range") == expected,
                        f"Unexpected HTTP range for {entry['file']}")
                data = response.read(hi - lo + 1)
                require(len(data) == hi - lo, "Short HTTP read")
                return data
        except (IncompleteRead, OSError, ValueError) as exc:
            if attempt == 6:
                raise
            print(f"Retrying {entry['file']} at {lo} after {type(exc).__name__}", flush=True)
            time.sleep(min(18, 2 ** attempt))


def check_header(entry, cache):
    key = entry["file"]
    if key not in cache:
        length = struct.unpack("<Q", fetch(entry, 0, 8))[0]
        require(0 < length < 8 << 20, "Invalid safetensors header size")
        raw = fetch(entry, 8, 8 + length)
        cache[key] = (hashlib.sha256(raw).hexdigest(), 8 + length, json.loads(raw))
    digest, base, metadata = cache[key]
    field = metadata[entry["hf_name"]]
    lo, hi = field["data_offsets"]
    require(digest == entry["source_header_sha256"] and base + lo == entry["start"] and
            hi - lo == entry["length"] and field["dtype"] == entry["dtype"] and
            field["shape"] == entry["source_shape"], f"Unexpected source metadata for {entry['name']}")


def row_size(entry):
    return entry["cols"] // 256 * {12: 144, 13: 176}[entry["ggml_type"]]


def encode(work, entry, src, dst, rows, threads):
    with dst.open("wb") as stream:
        stream.truncate(row_size(entry) * rows)
    args = [work / "native", src, 0, entry["dtype"], int(entry["transpose"]),
            entry["cols"], rows, 1, dst, 0, entry["ggml_type"], work / "dense-calibration.f32",
            entry["sums"], entry["counts"], threads]
    subprocess.run([str(arg) for arg in args], check=True)


def smoke(work):
    require(sha(work / "dense-calibration.f32") == RECIPE["calibration_slice_sha256"], "Run assets first")
    cache = {}
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        raw = Path(tmp) / "row.src"
        packed = Path(tmp) / "row.quant"
        checks = [entry for entry in RECIPE["tensors"] if "row0_sha256" in entry]
        require({entry["name"] for entry in checks} == {"output.weight", "blk.0.attn_qkv.weight"},
                "Invalid smoke-test manifest")
        for entry in checks:
            check_header(entry, cache)
            require(not entry["transpose"], "Select contiguous rows for this preflight")
            width = {"BF16": 2, "F32": 4}[entry["dtype"]]
            raw.write_bytes(fetch(entry, entry["start"], entry["start"] + entry["cols"] * width))
            encode(work, entry, raw, packed, 1, 1)
            require(sha(packed) == entry["row0_sha256"],
                    f"{entry['name']} row 0 differs from the released Spark encoding. Check CPU, compiler and GGML build.")
            print(entry["name"], "row 0", sha(packed), flush=True)


def quantize_one(work, entry, threads, cache):
    target_dir = work / "dense"
    target_dir.mkdir(exist_ok=True)
    name = entry["name"]
    dest = target_dir / (name + ".bin")
    if dest.exists():
        require(sha(dest) == entry["quant_sha256"], f"Existing dense tensor failed verification: {name}")
        return
    check_header(entry, cache)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        raw = Path(tmp) / "tensor.src"
        packed = Path(tmp) / "tensor.quant"
        with raw.open("wb") as f:
            def fetch_chunk(offset):
                length = min(CHUNK, entry["length"] - offset)
                payload = fetch(entry, entry["start"] + offset, entry["start"] + offset + length)
                require(os.pwrite(f.fileno(), payload, offset) == length, "Short local write")
            with ThreadPoolExecutor(max_workers=3) as pool:
                for _ in pool.map(fetch_chunk, range(0, entry["length"], CHUNK)):
                    pass
        require(sha(raw) == entry["source_sha256"], f"Original source tensor digest mismatch: {name}")
        encode(work, entry, raw, packed, entry["rows"], threads)
        require(packed.stat().st_size == entry["quant_bytes"] and sha(packed) == entry["quant_sha256"],
                f"Dense tensor differs from the released Spark encoding: {name}")
        packed.replace(dest)


def quantize(work, threads):
    smoke(work)
    cache = {}
    entries = sorted(RECIPE["tensors"], key=lambda t: (t["file"], t["start"]))
    for i, entry in enumerate(entries, 1):
        quantize_one(work, entry, threads, cache)
        print(f"Verified {i}/{len(entries)} dense tensors: {entry['name']}", flush=True)
