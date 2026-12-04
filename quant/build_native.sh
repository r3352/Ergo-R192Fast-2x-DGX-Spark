#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
    echo "usage: bash quant/build_native.sh LLAMA_CPP_CHECKOUT WORK_DIRECTORY" >&2
    exit 2
fi
source_dir=$(cd "$1" && pwd)
mkdir -p "$2"
work_dir=$(cd "$2" && pwd)
script_dir=$(cd "$(dirname "$0")" && pwd)
expected=59b716523f1ba73be12a9f0f51eb4c072b7fa523
if [[ "$(git -C "$source_dir" rev-parse HEAD)" != "$expected" ]] || ! git -C "$source_dir" diff --quiet HEAD -- ggml; then
    echo "Expected the pinned llama.cpp checkout and unmodified GGML sources" >&2
    exit 1
fi
cmake -S "$source_dir" -B "$work_dir/ggml-build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF -DGGML_OPENMP=ON
cmake --build "$work_dir/ggml-build" --config Release --target ggml-base --parallel "${ERGO_BUILD_JOBS:-4}"
"${CXX:-c++}" -O3 -std=c++17 -pthread -I"$source_dir/ggml/include" "$script_dir/native.cc" \
    -L"$work_dir/ggml-build/bin" -Wl,-rpath,"$work_dir/ggml-build/bin" -lggml-base -o "$work_dir/native"
