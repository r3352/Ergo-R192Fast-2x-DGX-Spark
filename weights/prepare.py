"""Build the part manifest from the seven verified, unmodified GGUF files."""

import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import sys

GIB = 1 << 30
BLOCK = 4 << 20
TOTAL = 208675330432
CHECKSUMS = "14dcaebcc36599465917a530831bf74c2ae609f9984c90510004290fb5407b3d"


def prepare(source, checksums, direct):
    raw = checksums.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CHECKSUMS:
        raise ValueError("Unexpected original shard checksum manifest")
    files = []
    for i, line in enumerate(raw.decode("ascii").splitlines(), 1):
        expected, name = line.split("  ")
        if name != f"Ergo-R192Fast-Q4K-Q5Kout-{i:05d}-of-00007.gguf":
            raise ValueError("Unexpected shard name")
        path = source / name
        total = path.stat().st_size
        full = hashlib.sha256()
        parts = []
        fd = os.open(path, os.O_RDONLY | (os.O_DIRECT if direct else 0))
        try:
            with mmap.mmap(-1, BLOCK) as buffer:
                offset = 0
                while offset < total:
                    start = offset
                    end = min(start + GIB, total)
                    sha = hashlib.sha256()
                    while offset < end:
                        n = os.preadv(fd, [buffer], offset)
                        if n != min(BLOCK, end - offset):
                            raise IOError(
                                f"Unexpected read length at {name} offset {offset}"
                            )
                        with memoryview(buffer)[:n] as view:
                            full.update(view)
                            sha.update(view)
                        offset += n
                    parts.append(
                        dict(
                            name=f"{name}.part{len(parts) + 1:04d}",
                            offset=start,
                            bytes=end - start,
                            sha256=sha.hexdigest(),
                        )
                    )
        finally:
            os.close(fd)
        if full.hexdigest() != expected:
            raise ValueError(f"Source shard differs from signed release recipe: {name}")
        files.append(dict(name=name, bytes=total, sha256=expected, parts=parts))
        print(f"Verified {name}: {len(parts)} parts", file=sys.stderr, flush=True)
    if len(files) != 7 or sum(f["bytes"] for f in files) != TOTAL:
        raise ValueError("Incorrect total model size")
    return dict(
        format=1,
        part_bytes=GIB,
        total_bytes=TOTAL,
        weights_manifest_sha256=CHECKSUMS,
        files=files,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("checksums", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "--direct",
        action="store_true",
        help="Use aligned Linux direct I/O to avoid polluting the file cache.",
    )
    args = ap.parse_args()
    result = prepare(args.source, args.checksums, args.direct)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
