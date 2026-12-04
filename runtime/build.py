#!/usr/bin/env python3
"""Build a pinned, locally patched llama.cpp in a separate directory."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
from urllib.request import urlopen

REVISION = "59b716523f1ba73be12a9f0f51eb4c072b7fa523"
ARCHIVE_URL = "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/" + REVISION
ARCHIVE_SHA256 = "2381af022e4637fdc6ae70826ced76b6f2b0fa109c9206c7c60e7cbb8a460bbe"
PATCHES = sorted((Path(__file__).resolve().parent / "patches").glob("*.patch"))
FINAL_SOURCES = {
    "ggml/src/ggml-rpc/ggml-rpc.cpp": "784f662fcac225e5ef6bc22653b16dda25a05047abb40473c3c1b41527f50982",
    "ggml/src/ggml-rpc/transport.cpp": "7b96d0ca50e7e9ee2f5a421c9e46a1e9481efbed6c7bae5d0d4d654ced4e65e4",
    "src/llama-model-loader.cpp": "b615872059969df2b7b55f3d68204741108dbf28abb10e8850bdf7c4ae8776d3",
    "src/llama-vocab.cpp": "388d9298ce603058696f8664e2aad74344dc986e457af829bcb69b6f89888430",
}

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def verify_sources(folder):
    for name, expected in FINAL_SOURCES.items():
        if digest(folder / name) != expected:
            raise ValueError("Unexpected patched source file " + name)

def prepare(work, archive):
    fingerprint = hashlib.sha256(b"".join(p.read_bytes() for p in PATCHES)).hexdigest()[:12]
    dest = work / ("src-" + REVISION[:10] + "-" + fingerprint)
    if dest.exists():
        verify_sources(dest)
        return dest
    with tempfile.TemporaryDirectory(prefix=".preparing-", dir=work) as tmp:
        stage = Path(tmp)
        if archive is None:
            archive = stage / "llama.cpp.tar.gz"
            with urlopen(ARCHIVE_URL, timeout=90) as remote, archive.open("xb") as target:
                shutil.copyfileobj(remote, target)
        if digest(archive) != ARCHIVE_SHA256:
            raise ValueError("Pinned upstream archive checksum mismatch")
        src = stage / "src"
        src.mkdir()
        subprocess.run(["tar", "-xzf", str(archive), "--strip-components=1", "-C", str(src)], check=True)
        for patch in PATCHES:
            subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(patch)], cwd=src, check=True)
        verify_sources(src)
        try:
            src.rename(dest)
        except OSError:
            if not dest.is_dir():
                raise
            verify_sources(dest)
    return dest

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="local source and build directory")
    parser.add_argument("--archive", type=Path, help="use an existing pinned source archive")
    parser.add_argument("--prepare-only", action="store_true", help="verify and patch sources without compiling")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--nvcc", type=Path, default=Path(os.environ.get("CUDACXX", "/usr/local/cuda/bin/nvcc")))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    work = args.work.expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    source = prepare(work, args.archive.expanduser().resolve() if args.archive else None)
    print("Verified source", source, flush=True)
    if args.prepare_only:
        return
    if platform.system() != "Linux" or platform.machine() != "aarch64" or not args.nvcc.is_file():
        parser.error("The Spark build requires Linux/aarch64 and a CUDA compiler with SM121 support")
    out = work / "build"
    args_cmake = ["cmake", "-S", str(source), "-B", str(out), "-DCMAKE_BUILD_TYPE=Release",
                  "-DCMAKE_CUDA_ARCHITECTURES=121", "-DCMAKE_CUDA_COMPILER=" + str(args.nvcc),
                  "-DBUILD_SHARED_LIBS=ON", "-DGGML_NATIVE=ON", "-DGGML_CUDA=ON", "-DGGML_CUDA_FA=ON",
                  "-DGGML_CUDA_NCCL=OFF", "-DGGML_RPC=ON", "-DGGML_RPC_RDMA=ON",
                  "-DGGML_BACKEND_DL=OFF", "-DGGML_BLAS=OFF", "-DGGML_OPENMP=ON",
                  "-DLLAMA_BUILD_COMMON=ON", "-DLLAMA_BUILD_TOOLS=ON", "-DLLAMA_BUILD_SERVER=ON",
                  "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_TESTS=OFF",
                  "-DLLAMA_BUILD_MTMD=OFF"]
    subprocess.run(args_cmake, check=True)
    subprocess.run(["cmake", "--build", str(out), "--parallel", str(args.jobs), "--target",
                    "llama-server", "ggml-rpc-server"], check=True)
    print("Built", out / "bin/llama-server", "and", out / "bin/ggml-rpc-server")

if __name__ == "__main__":
    main()
