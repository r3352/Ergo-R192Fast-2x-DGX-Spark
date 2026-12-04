# Rebuild the R192Fast weights

R192Fast retains 192 of the original 256 routed experts in each of 63 layers. The router still selects eight experts per token. The seven GGUF files total **208,675,330,432 bytes (194.344 GiB)**. Building the weights uses a CPU and disk. Serving them on two Sparks is a separate step.

## Provenance

| Input | Pinned source | Use |
| --- | --- | --- |
| Mixed IQ1_M and IQ2_XXS checkpoint | [HumanjavaEnterprises/Ergo-upstream-GGUF at 41911d3](https://huggingface.co/HumanjavaEnterprises/Ergo-upstream-GGUF/tree/41911d3f65fd20b412cff90316d5eef926f01801) | Source bytes for retained expert weights and routing tensors. Seven source shards total 285,041,039,488 bytes. |
| Expert selection | [goutam/Ergo-REAP-192E-MXFP4 at 44cdc2e](https://huggingface.co/goutam/Ergo-REAP-192E-MXFP4/blob/44cdc2e688557e2ffb9475ead2a64bc82d0d835b/reap_kept_experts.json) | Original expert IDs in destination order for each layer. The map is included verbatim. |
| Dense weights and tokenizer | [Amazon-FMR/Ergo-bf16 at f47e685](https://huggingface.co/Amazon-FMR/Ergo-bf16/tree/f47e685ec4b5095a0880e05cc514a4026859f9ed) | 258 tensors read directly from Amazon’s BF16/FP32 safetensors. Their payloads total 50,197,430,272 bytes. The SentencePiece model supplies the official token types. |
| Calibration | [Humanjava’s ergo-imatrix.gguf](https://huggingface.co/HumanjavaEnterprises/Ergo-upstream-GGUF/blob/41911d3f65fd20b412cff90316d5eef926f01801/ergo-imatrix.gguf) | 256 dense input-column vectors from a 372-chunk importance matrix. |
| Encoder | [ggml-org/llama.cpp at 59b7165](https://github.com/ggml-org/llama.cpp/tree/59b716523f1ba73be12a9f0f51eb4c072b7fa523) | GGML reference K-quant encoding on a DGX Spark CPU using GCC 13.3.0, CMake 3.28.3, Linux aarch64, and a Release build with OpenMP. |

The intermediate R192 checkpoint retains the selected expert blocks in their original quantization. It uses the same selection for each layer’s up and down expert matrices, router weights, router bias, and post-expert normalization. This changes 315 tensor shapes. The other 834 tensors retain their original shapes and bytes. The intermediate is 219,882,510,720 bytes.

The second stage replaces 257 dense matrices with Q4_K and the output projection with Q5_K. It encodes Amazon’s original dense values, including the FP32 token embeddings. The 126 shared expert projections use the axis transpose recorded per tensor. The encoder divides each calibration column sum by its recorded count. The embedding and output projection use GGML’s unweighted encoding. The other 891 tensors match the intermediate byte for byte.

The final header changes the display name to `R192Fast` and corrects 144 token types against Amazon’s SentencePiece model. Token IDs 4 through 6 and 106 through 246 become `USER_DEFINED`. Token IDs and piece ordering stay the same. Runtime handling of whitespace and stopping tokens is described in the serving instructions.

## Prerequisites

Use Linux, Python 3.9 or later, Git, CMake, a C++17 compiler, and the Hugging Face `hf` CLI. Use the DGX Spark CPU and GCC 13.3.0 for release-byte reproduction. A different compiler or CPU can choose different floating-point rounding paths in GGML. An independent Apple-arm64 encoding produced different Q5_K bytes from the same source rows. The short encoder check below catches that difference before the large downloads.

Allow **760 GB of free disk** on a single volume if keeping all stages. The final model, source shards, intermediate, calibration, and 13.18 GB of encoded dense tensors can coexist. The dense stage also needs workspace for one original tensor, up to 8.59 GB, and its encoded output. Build in an empty directory reserved for this job. Downloads and verified shards can be reused on restart.

## Build

Run from the repository root. Choose a writable volume and change the `work` assignment to suit your machine. Use a clean llama.cpp checkout for the encoder.

```bash
work="$PWD/ergo-quant-work"
mkdir -p "$work/inputs"
git clone https://github.com/ggml-org/llama.cpp.git "$work/llama.cpp"
git -C "$work/llama.cpp" checkout --detach 59b716523f1ba73be12a9f0f51eb4c072b7fa523
bash quant/build_native.sh "$work/llama.cpp" "$work"

hf download HumanjavaEnterprises/Ergo-upstream-GGUF ergo-imatrix.gguf LICENSE.md \
  --revision 41911d3f65fd20b412cff90316d5eef926f01801 --local-dir "$work/inputs"
hf download Amazon-FMR/Ergo-bf16 tokenizer.model \
  --revision f47e685ec4b5095a0880e05cc514a4026859f9ed --local-dir "$work/inputs"
python3 quant/build.py assets "$work"
python3 quant/build.py smoke "$work"
```

The smoke check downloads one source row from the output projection and one from the first attention projection. It requires an exact match to both released row hashes. The check includes the weighted Q4_K and unweighted Q5_K paths. Each full dense tensor and each assembled shard also has its own mandatory SHA-256 check.

```bash
hf download HumanjavaEnterprises/Ergo-upstream-GGUF \
  --include 'Ergo-IQ2_XXS-onecard-*-of-00007.gguf' \
  --revision 41911d3f65fd20b412cff90316d5eef926f01801 --local-dir "$work/inputs"
python3 quant/build.py prune "$work"
python3 quant/build.py dense "$work" --threads 4
python3 quant/build.py assemble "$work"
python3 quant/build.py verify "$work"
```

Find the seven final files under `$work/R192Fast/`. The pipeline checks each parent shard before pruning. It checks each downloaded Amazon safetensors header and the SHA-256 of every selected tensor range. This permits a rebuild without downloading the entire Amazon checkpoint. An interruption during a shard or tensor restarts that item. Completed outputs are verified before reuse. A different digest stops the build.

## Reproduction checks

A clean CPU-only Spark build reproduced the original `libggml-base.so` SHA-256, `10508a87f6e2f6b77dfa57585a8711d48dfcd9342ebbead1f2ced42c6770b52a`. Both encoder smoke rows matched. Two complete 128 MiB Amazon BF16 matrices also reproduced the released dense bytes, including a transposed shared-expert projection.

| Rebuilt tensor | Encoded bytes | Released SHA-256 |
| --- | ---: | --- |
| `blk.0.attn_output.weight` | 37,748,736 | `987faf2b531a644687314e7df1bf9763cf54600eee62353c7bf03b2b67fbed03` |
| `blk.1.ffn_down_shexp.weight` | 37,748,736 | `7dbfacdd9d3b3acdfb21ab348225c6917f85ce1301ce4b8bca57a25de02a3f14` |

The public writer reproduced all seven intermediate and all seven final GGUF headers and file lengths from the source layouts. Three source-coordinate checks per routed tensor matched the original for all 315 remapped tensors. The original build supplied the full checkpoint hashes. The public pipeline was checked against these existing artifacts and representative full tensors. A second full 208.68 GB rebuild has not been run.

## Verify an existing download

From the directory containing all seven final shards, use the release manifest directly. Replace the argument with the path to your checkout.

```bash
sha256sum --check /path/to/checkout/quant/manifests/R192Fast.sha256
```

The expert map SHA-256 is `d693d384712987280c6ee675b204394066389787de43c13d7ee54bdfdd506f32`. The final seven-line manifest SHA-256 is `14dcaebcc36599465917a530831bf74c2ae609f9984c90510004290fb5407b3d`. All file names, source coordinates, shapes, transposition flags, calibration offsets, and source and destination SHA-256 values are included. [Parent shards](manifests/parent.json) · [Expert selection](manifests/reap_kept_experts.json) · [Dense recipe](manifests/dense.json) · [Intermediate digests](manifests/R192.sha256) · [Final digests](manifests/R192Fast.sha256)

The weight build carries the source checkpoint’s `LICENSE.md` into each output directory. See the terms accompanying the Amazon weights and the source quantization. [Amazon model license](https://huggingface.co/Amazon-FMR/Ergo-bf16/blob/f47e685ec4b5095a0880e05cc514a4026859f9ed/LICENSE.md) · [Humanjava model license](https://huggingface.co/HumanjavaEnterprises/Ergo-upstream-GGUF/blob/41911d3f65fd20b412cff90316d5eef926f01801/LICENSE.md)
