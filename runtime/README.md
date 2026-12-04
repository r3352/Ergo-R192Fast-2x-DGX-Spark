# Run Ergo on two DGX Sparks

Both GB10 GPUs serve one model. Each machine runs one GPU RPC rank. The head also runs the API and reads the model shards from its local SSD. The topology uses equal tensor parallelism, a 16,384-token context, one request slot, and F16 KV cache. In three runs with a 512-token prompt and 256 forced output tokens, the native decoder reported 11.90, 11.97, and 11.98 generated tokens/s.

## Build on both nodes

The upstream revision is `59b716523f1ba73be12a9f0f51eb4c072b7fa523`. The build script downloads the source archive, verifies its SHA-256 and the four final patched source files, and builds the server and RPC executable in a directory you choose. An anonymous Git fetch also resolves the full commit ID. [Upstream revision](https://github.com/ggml-org/llama.cpp/commit/59b716523f1ba73be12a9f0f51eb4c072b7fa523)

The measured system used Ubuntu 24.04 on aarch64, GCC 13, CMake 3.28.3, CUDA 13.0.88, and SM121. Both nodes need the build tools, NVIDIA driver and toolkit, RDMA core, libibverbs development headers, `iproute2`, Python 3, and `patch`. On Ubuntu, the development packages include `build-essential`, `cmake`, and `libibverbs-dev`. The build targets CUDA architecture 121 explicitly. The measured setup used the native CPU backend, CUDA Flash Attention, RPC with libibverbs, and the two-rank pairwise communicator. NCCL was absent there. The script explicitly disables NCCL for this recipe.

From the release directory, run these commands on each Spark.

```bash
export ERGO_WORK="$HOME/ergo-runtime"
python3 runtime/build.py --work "$ERGO_WORK" --jobs 2
export ERGO_BIN="$ERGO_WORK/build/bin"
ldd "$ERGO_BIN/libggml-rpc.so.1" | grep libibverbs
"$ERGO_BIN/ggml-rpc-server" --help
```

For an offline source build, pass `--archive /path/to/llama.cpp.tar.gz`. The expected archive SHA-256 is `2381af022e4637fdc6ae70826ced76b6f2b0fa109c9206c7c60e7cbb8a460bbe`. The option `--prepare-only` checks and patches the source without compiling. The source archive retains the upstream license files. The license for upstream code in these patches is also included here. [llama.cpp MIT license](licenses/llama.cpp-MIT.txt)

## Set up the private link and weights

Use the two IPv4 addresses assigned to the dedicated Spark link. On each node, identify the RDMA device attached to its local address. Device names may differ between nodes. Each GPU rank needs a memlock limit sufficient for two receive rings of 24 MiB each, plus send buffers and driver memory. The test hosts had unlimited memlock. Check the soft and hard limits in the same session that will launch the process.

```bash
ip -br -4 address
rdma link show
ulimit -Sl
ulimit -Hl
```

Set both addresses on both machines. These are example addresses. Set `ERGO_RDMA` independently on each machine. On the head, set `ERGO_MODEL` to the first of the seven published R192Fast shards. Keep all seven adjacent on a local filesystem that supports direct I/O. The head sends weights to both GPU ranks during startup. The worker needs the runtime binaries and its own GPU.

```bash
export ERGO_HEAD_IP=192.168.100.1
export ERGO_WORKER_IP=192.168.100.2
export ERGO_RDMA=YOUR_LOCAL_RDMA_DEVICE
export ERGO_MODEL=/path/to/Ergo-R192Fast-Q4K-Q5Kout-00001-of-00007.gguf
```

Use a dedicated, trusted link. GPU RPC has no application authentication. The patched bootstrap listener binds the same private address as rank zero. The defaults use TCP port 50052 on both ranks, port 51052 temporarily on the head for bootstrap, and loopback port 18082 for inference. Stop other large models before loading the checkpoint so both GPUs have enough unified memory. Use `--print-command` with either role to inspect the generated commands before launch.

## Start one instance

Start the worker first, in its own terminal.

```bash
python3 runtime/serve.py worker --bin "$ERGO_BIN" --rdma "$ERGO_RDMA" \
  --head-ip "$ERGO_HEAD_IP" --worker-ip "$ERGO_WORKER_IP"
```

Start the head in a separate terminal. On a system with a user systemd manager, the following reproduces the startup file-cache limit used in the benchmark. The head rank and API share the scope. `MemoryHigh` applies reclaim pressure to cgroup-accounted memory. It allows temporary use above the threshold and differs from a hard total GPU-memory limit.

```bash
systemd-run --user --scope --unit=ergo-serving-head \
  -p MemoryHigh=8G -p MemorySwapMax=0 \
  python3 runtime/serve.py head --bin "$ERGO_BIN" --rdma "$ERGO_RDMA" \
    --head-ip "$ERGO_HEAD_IP" --worker-ip "$ERGO_WORKER_IP" --model "$ERGO_MODEL"
```

If your user session lacks delegated memory controls, you can run the same Python command directly and monitor available memory during loading. After the API returns `{"status":"ok"}` from `/health`, the measured run increased the head scope to 12 GiB.

```bash
curl --fail --silent http://127.0.0.1:18082/health
systemctl --user set-property --runtime ergo-serving-head.scope MemoryHigh=12G
```

On the head and worker, check the rank logs for `using pairwise communicator, rank 0` and `rank 1`, respectively. Verify the peer transport prints `RDMA activated` with `rx_depth=96`. The head model-loader log should include `Ergo direct-I/O per-expert upload enabled for Meta buffers`. A healthy endpoint alone cannot distinguish RDMA from TCP fallback. Run `ss -ltn` on both machines to check the listeners. Stop the two foreground launchers with Ctrl+C when finished.

## Smoke and speed checks

Run the smoke check from the head. It round-trips interior whitespace, checks a deterministic chat answer and its normal stop condition, and optionally times one forced single-request decode. The original three runs used a longer prompt than the small smoke fixture. Compare like prompt lengths, output lengths, context positions, and sampler settings.

```bash
python3 runtime/smoke.py --decode 256
```

Use `predicted_per_second` for generated tokens/s. Report prompt processing and time to first token separately. The runtime uses Amazon sampling defaults of temperature 1.0, top-p 0.99, disabled top-k and min-p filtering, and repeat penalty 1.0. The arithmetic smoke overrides temperature for repeatability.

## Patches

| Change | What it does |
| --- | --- |
| Private bootstrap binding | Binds the two-rank collective bootstrap to the head RPC interface. |
| RDMA receive depth | Preposts 96 receive slots of 256 KiB on the Linux RDMA path when enabled. |
| Packed control messages | Sends each eligible graph-recompute or all-reduce request as one RDMA SEND. The request bytes and rank receive logic stay compatible. |
| Streamed expert uploads | Loads one packed Ergo expert at a time into the tensor-split buffer under direct I/O, bounding the host-side staging allocation. |
| Amazon token rendering and stops | Restores whitespace in user-defined SentencePiece tokens and honors Amazon stop token IDs 1 and 248. The R192Fast checkpoint also needs its corrected token-type metadata. [Amazon generation configuration](https://huggingface.co/Amazon-FMR/Ergo-bf16/resolve/f47e685ec4b5095a0880e05cc514a4026859f9ed/generation_config.json) |

A clean arm64 CPU build linked both executables and passed 2,160 tokenizer fixture checks. The four final source files also match the sources compiled for the measured Linux/CUDA run. The portable launcher itself has been checked offline. [Validation record](validation.json)

The speed measurements used target-only decoding. The package uses the R192Fast quant and its 192 retained experts. Model weights and their terms are supplied separately from this runtime.
