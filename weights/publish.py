#!/usr/bin/env python3
"""Upload verified weight parts to an existing GitHub draft release, or verify its asset inventory."""

import argparse
import concurrent.futures
import hashlib
import http.client
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import time
import urllib.parse

from download import BLOCK, HERE, LICENSE_NAME, LICENSE_SHA, REPO, load_manifest

# Read from an immutable GGUF in bounded aligned Linux direct-I/O blocks.
READER = """
import mmap, os, sys
path, begin, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
remaining = count
with mmap.mmap(-1, 4 << 20) as buf:
    while remaining:
        n = os.preadv(fd, [buf], begin)
        if n <= 0 or n > remaining: raise IOError("Bad source extent")
        with memoryview(buf)[:n] as data: sys.stdout.buffer.write(data)
        begin += n
        remaining -= n
os.close(fd)
"""


def api(path):
    return json.loads(subprocess.check_output(["gh", "api", path], text=True))


def inventory(release_id):
    result = {}
    page = 1
    while True:
        rows = api(
            f"repos/{REPO}/releases/{release_id}/assets?per_page=100&page={page}"
        )
        for a in rows:
            if a["name"] in result:
                raise ValueError("Duplicate release asset name")
            result[a["name"]] = a
        if len(rows) < 100:
            return result
        page += 1


def matches(asset, part):
    return (
        asset is not None
        and asset["state"] == "uploaded"
        and asset["size"] == part["bytes"]
        and asset.get("digest") == "sha256:" + part["sha256"]
    )


def verify_support_assets(assets):
    expected = {LICENSE_NAME: {"bytes": 6416, "sha256": LICENSE_SHA}}
    for name in ("parts.json", "parts.json.sig", "allowed_signers", "weights.sha256"):
        data = (HERE / name).read_bytes()
        expected[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    for name, item in expected.items():
        if not matches(assets.get(name), item):
            raise ValueError("Missing or incorrect release metadata: " + name)


def materialize(shard, part, source, ssh, output):
    digest = hashlib.sha256()
    n = 0
    with output.open("xb") as dst:
        if ssh:
            cmd = shlex.join(
                [
                    "python3",
                    "-c",
                    READER,
                    str(source / shard),
                    str(part["offset"]),
                    str(part["bytes"]),
                ]
            )
            with subprocess.Popen(
                ["ssh", "-T", "-o", "BatchMode=yes", "-o", "Compression=no", ssh, cmd],
                stdout=subprocess.PIPE,
            ) as proc:
                try:
                    while data := proc.stdout.read(BLOCK):
                        n += len(data)
                        if n > part["bytes"]:
                            raise ValueError("Source exceeded its declared part size")
                        dst.write(data)
                        digest.update(data)
                finally:
                    proc.stdout.close()
                if proc.wait():
                    raise IOError("SSH source read failed")
        else:
            with (source / shard).open("rb") as src:
                src.seek(part["offset"])
                while n < part["bytes"]:
                    data = src.read(min(BLOCK, part["bytes"] - n))
                    if not data:
                        break
                    dst.write(data)
                    digest.update(data)
                    n += len(data)
    if n != part["bytes"] or digest.hexdigest() != part["sha256"]:
        raise ValueError(
            "Source bytes differ from the signed manifest: " + part["name"]
        )


def upload(part, path, release_id, token):
    endpoint = f"/repos/{REPO}/releases/{release_id}/assets?" + urllib.parse.urlencode(
        {"name": part["name"]}
    )
    con = http.client.HTTPSConnection(
        "uploads.github.com", timeout=300, blocksize=1 << 20
    )
    try:
        with path.open("rb") as f:
            con.request(
                "POST",
                endpoint,
                body=f,
                headers={
                    "Content-Length": str(part["bytes"]),
                    "Content-Type": "application/octet-stream",
                    "Authorization": "Bearer " + token,
                    "Accept": "application/vnd.github+json",
                    "User-Agent": "Ergo-R192Fast-release-publisher/1",
                },
            )
        response = con.getresponse()
        body = response.read(75000)
        if response.status != 201:
            raise IOError(f"GitHub upload status {response.status} for {part['name']}")
        if not matches(json.loads(body), part):
            raise ValueError("GitHub upload digest or size mismatch: " + part["name"])
    finally:
        con.close()


def check_target(args):
    if not re.fullmatch("[0-9a-f]{40}", args.commit):
        raise ValueError("Supply the full reviewed commit SHA")
    row = api(f"repos/{REPO}/releases/{args.release_id}")
    if row["tag_name"] != args.tag or (args.upload_to_draft and not row["draft"]):
        raise ValueError("Wrong tag or release is already published")
    # An existing tag can point to an annotated tag, so peel it through the commits API.
    tag = urllib.parse.quote(args.tag, safe="")
    if row["target_commitish"] != args.commit:
        resolved = api(f"repos/{REPO}/commits/{tag}")
        if resolved["sha"] != args.commit:
            raise ValueError("The release does not resolve to the reviewed commit")


def recover_empty_asset(asset, part, args):
    """GitHub may leave an empty starter asset after a failed upload."""
    if not (
        args.upload_to_draft
        and asset["name"] == part["name"]
        and asset["state"] == "starter"
        and asset["size"] == 0
        and not asset.get("digest")
    ):
        raise ValueError("Conflicting existing release asset: " + part["name"])
    check_target(args)
    subprocess.run(
        [
            "gh",
            "api",
            "--method",
            "DELETE",
            f"repos/{REPO}/releases/assets/{asset['id']}",
        ],
        check=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release-id", type=int, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--source", type=Path, help="Directory of original GGUF shards.")
    p.add_argument(
        "--ssh",
        help="Read the GGUF directory on this SSH host. GitHub credentials stay local.",
    )
    p.add_argument("--jobs", type=int, choices=range(1, 7), default=3)
    p.add_argument(
        "--workspace",
        type=Path,
        help="Optional parent for the bounded temporary local part files.",
    )
    p.add_argument(
        "--upload-to-draft",
        action="store_true",
        help="Upload missing parts. Otherwise only verify the release.",
    )
    args = p.parse_args()
    m = load_manifest()
    check_target(args)
    items = [(f["name"], part) for f in m["files"] for part in f["parts"]]
    assets = inventory(args.release_id)
    verify_support_assets(assets)
    todo = []
    for shard, part in items:
        old = assets.get(part["name"])
        if old is None:
            todo.append((shard, part))
        elif not matches(old, part):
            recover_empty_asset(old, part, args)
            todo.append((shard, part))
    if todo and not args.upload_to_draft:
        raise ValueError(f"{len(todo)} signed weight assets are missing")
    if todo:
        if args.source is None:
            p.error("--source is required to upload missing parts")
        token = subprocess.check_output(
            ["gh", "auth", "token", "--hostname", "github.com"], text=True
        ).strip()

        def deliver(item):
            shard, part = item
            with tempfile.TemporaryDirectory(dir=args.workspace) as d:
                name = part["name"]
                path = Path(d) / name
                for attempt in range(6):
                    try:
                        materialize(shard, part, args.source, args.ssh, path)
                        break
                    except OSError:
                        path.unlink(missing_ok=True)
                        if attempt == 5:
                            raise
                        time.sleep(min(2**attempt * 3, 60))
                for attempt in range(8):
                    try:
                        upload(part, path, args.release_id, token)
                        break
                    except (OSError, http.client.HTTPException):
                        old = inventory(args.release_id).get(name)
                        if matches(old, part):
                            break
                        if old:
                            recover_empty_asset(old, part, args)
                        if attempt == 7:
                            raise
                        time.sleep(min(2**attempt * 3, 90))
            print("Verified uploaded " + name, flush=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(deliver, item) for item in todo]
            try:
                for f in concurrent.futures.as_completed(futures):
                    f.result()
            except BaseException:
                for f in futures:
                    f.cancel()
                raise
    assets = inventory(args.release_id)
    verify_support_assets(assets)
    if not all(matches(assets.get(p["name"]), p) for _, p in items):
        raise ValueError(
            "Final GitHub asset inventory does not match the signed manifest"
        )
    print(
        f"Verified all {len(items)} GitHub weight assets, {m['total_bytes']:,} bytes."
    )


if __name__ == "__main__":
    main()
