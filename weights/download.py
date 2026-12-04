#!/usr/bin/env python3
"""Download or reassemble the seven R192Fast GGUF shards with SHA-256 verification."""

import argparse
import concurrent.futures
import contextlib
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
REPO = "r3352/Ergo-R192Fast-2x-DGX-Spark"
CHECKSUMS = "14dcaebcc36599465917a530831bf74c2ae609f9984c90510004290fb5407b3d"
LICENSE_NAME = "MODEL-LICENSE.md"
LICENSE_SHA = "8d5d4e7df1df6709a71c014875ea1b773ca4f896ac485f1c82ea2a26f7354fb9"
BLOCK = 2 << 20


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while data := f.read(BLOCK):
            h.update(data)
    return h.hexdigest()


def install_license(destination, base, assets, verify_only):
    target = destination / LICENSE_NAME
    if target.exists() or verify_only:
        if sha_file(target) != LICENSE_SHA:
            raise ValueError(
                "Existing Amazon license differs from the upstream copy: " + str(target)
            )
        return
    candidates = [HERE.parent / LICENSE_NAME, HERE / LICENSE_NAME]
    if assets:
        candidates.insert(0, assets / LICENSE_NAME)
    source = next((p for p in candidates if p.is_file()), None)
    if source:
        data = source.read_bytes()
    elif assets:
        raise FileNotFoundError(
            "Supply the original "
            + LICENSE_NAME
            + " beside the offline release assets."
        )
    else:
        with urllib.request.urlopen(base + "/" + LICENSE_NAME, timeout=45) as response:
            data = response.read(6417)
    if hashlib.sha256(data).hexdigest() != LICENSE_SHA:
        raise ValueError("Amazon license failed verification")
    with tempfile.NamedTemporaryFile(
        dir=destination, prefix=".license-", delete=False
    ) as f:
        temp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            try:
                os.link(temp, target)
            except FileExistsError:
                if sha_file(target) != LICENSE_SHA:
                    raise
        finally:
            temp.unlink(missing_ok=True)


def load_manifest():
    raw = (HERE / "parts.json").read_bytes()
    sums = (HERE / "weights.sha256").read_bytes()
    if hashlib.sha256(sums).hexdigest() != CHECKSUMS:
        raise ValueError("Invalid original shard checksum manifest")
    if not shutil.which("ssh-keygen"):
        raise RuntimeError(
            "OpenSSH ssh-keygen is required to verify the detached release signature."
        )
    subprocess.run(
        [
            "ssh-keygen",
            "-Y",
            "verify",
            "-f",
            str(HERE / "allowed_signers"),
            "-I",
            "r192fast-release",
            "-n",
            "ergo-r192fast-weights",
            "-s",
            str(HERE / "parts.json.sig"),
        ],
        input=raw,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    m = json.loads(raw)
    if (
        m["format"],
        m["part_bytes"],
        m["total_bytes"],
        m["weights_manifest_sha256"],
    ) != (1, 1 << 30, 208675330432, CHECKSUMS):
        raise ValueError("Unexpected release manifest metadata")
    if len(m["files"]) != 7:
        raise ValueError("Expected seven GGUF shards")
    unique = set()
    for i, (f, line) in enumerate(zip(m["files"], sums.decode().splitlines()), 1):
        name = f"Ergo-R192Fast-Q4K-Q5Kout-{i:05d}-of-00007.gguf"
        if f["name"] != name or line != f"{f['sha256']}  {name}":
            raise ValueError("Unexpected shard identity")
        pos = 0
        for j, p in enumerate(f["parts"], 1):
            if (
                p["name"] != f"{name}.part{j:04d}"
                or p["name"] in unique
                or p["offset"] != pos
                or p["bytes"] != min(m["part_bytes"], f["bytes"] - pos)
                or p["bytes"] <= 0
                or not re.fullmatch("[0-9a-f]{64}", p["sha256"])
            ):
                raise ValueError("Invalid part layout")
            unique.add(p["name"])
            pos += p["bytes"]
        if pos != f["bytes"]:
            raise ValueError("Incomplete shard layout")
    if sum(f["bytes"] for f in m["files"]) != m["total_bytes"] or len(unique) != 199:
        raise ValueError("Incorrect release weight size or part count")
    return m


@contextlib.contextmanager
def open_part(part, existing, base, assets):
    if assets:
        path = assets / part["name"]
        if path.stat().st_size != part["bytes"]:
            raise IOError("Incorrect offline asset size: " + path.name)
        with path.open("rb") as src:
            src.seek(existing)
            yield src
        return
    headers = {
        "Accept-Encoding": "identity",
        "User-Agent": "Ergo-R192Fast-weight-downloader/1",
    }
    if existing:
        headers["Range"] = f"bytes={existing}-"
    req = urllib.request.Request(
        base + "/" + urllib.parse.quote(part["name"]), headers=headers
    )
    with urllib.request.urlopen(req, timeout=90) as response:
        if existing and response.status == 200:
            raise RangeIgnored("Host ignored the requested byte range")
        if existing:
            want = f"bytes {existing}-{part['bytes'] - 1}/{part['bytes']}"
            if response.status != 206 or response.headers.get("Content-Range") != want:
                raise IOError("Host returned an unexpected byte range")
        elif response.status != 200:
            raise IOError("Unexpected response status: " + str(response.status))
        yield response


class RangeIgnored(OSError):
    pass


def restore_part(out, part, base, assets):
    start, count = part["offset"], part["bytes"]
    for attempt in range(6):
        out.seek(0, os.SEEK_END)
        existing = min(max(0, out.tell() - start), count)
        try:
            h = hashlib.sha256()
            out.seek(start)
            left = existing
            while left:
                data = out.read(min(BLOCK, left))
                if not data:
                    raise IOError("Partial file changed during verification")
                h.update(data)
                left -= len(data)
            if existing < count:
                with open_part(part, existing, base, assets) as src:
                    left = count - existing
                    while left:
                        data = src.read(min(BLOCK, left))
                        if not data:
                            raise IOError("Short part response")
                        out.write(data)
                        h.update(data)
                        left -= len(data)
                    if src.read(1):
                        raise IOError("Oversized part response")
            if h.hexdigest() != part["sha256"]:
                out.truncate(start)
                if existing and attempt < 5:
                    continue
                raise IOError("Part checksum mismatch")
            out.flush()
            return
        except (OSError, http.client.HTTPException) as exc:
            if isinstance(exc, RangeIgnored):
                out.truncate(start)
            if assets or attempt == 5:
                raise
            print(f"Retrying {part['name']}: {exc}", file=sys.stderr, flush=True)
            time.sleep(min(2**attempt, 16))


def restore(shard, dest, base, assets, verify_only):
    name = shard["name"]
    final = dest / name
    if final.is_file() or verify_only:
        if final.stat().st_size != shard["bytes"] or sha_file(final) != shard["sha256"]:
            raise ValueError(f"Existing file failed verification: {final}")
        print("Verified " + name, flush=True)
        return
    partial = dest / (name + ".downloading")
    with partial.open("a+b", buffering=0) as out:
        fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if final.exists():
            raise FileExistsError(final)
        if out.seek(0, os.SEEK_END) > shard["bytes"]:
            raise ValueError(f"Partial file is larger than expected: {partial}")
        for p in shard["parts"]:
            restore_part(out, p, base, assets)
        os.fsync(out.fileno())
        if (
            out.seek(0, os.SEEK_END) != shard["bytes"]
            or sha_file(partial) != shard["sha256"]
        ):
            raise ValueError("Final GGUF checksum mismatch: " + name)
        os.link(partial, final)
        partial.unlink()
    print("Verified " + name, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "destination", type=Path, help="Directory for the original seven GGUF files."
    )
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--tag", help="Exact GitHub release tag.")
    group.add_argument(
        "--assets",
        type=Path,
        help="Offline directory containing already-downloaded release parts.",
    )
    group.add_argument(
        "--verify-only",
        action="store_true",
        help="Check all seven GGUF files and the bundled Amazon license offline.",
    )
    ap.add_argument("--jobs", type=int, choices=range(1, 8), default=3)
    args = ap.parse_args()
    m = load_manifest()
    if args.verify_only and not args.destination.is_dir():
        raise FileNotFoundError(args.destination)
    args.destination.mkdir(parents=True, exist_ok=True)
    base = f"https://github.com/{REPO}/releases/download/{urllib.parse.quote(args.tag or '', safe='')}"
    install_license(args.destination, base, args.assets, args.verify_only)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            pool.submit(
                restore, f, args.destination, base, args.assets, args.verify_only
            )
            for f in m["files"]
        ]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    print(f"All seven shards verified ({m['total_bytes']:,} bytes).")


if __name__ == "__main__":
    main()
