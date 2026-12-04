# Ergo R192Fast on two NVIDIA DGX Sparks

R192Fast is a community GGUF derivative of Amazon Ergo for two 128 GB DGX Sparks. The pair serves one model through one API. With equal tensor parallelism, we measured about **12 generated tokens/s on a single stream**. The seven GGUF shards occupy **194.34 GiB** (208,675,330,432 bytes).

## Download and run

1. Connect the Sparks over their private ConnectX link. Both need a working GB10 CUDA environment and an RDMA device. Set aside at least 195 GiB of local SSD space for the assembled model on the head, plus separate space for the runtime build. The worker receives its share of the weights over the link at startup.
2. Clone the repository on both machines. On the head, download the weights when the `weights-v1` release appears. The download resumes on interruption and verifies the signed part manifest and all seven final shard hashes. The GitHub source ZIP contains the recipe. The 199 binary parts are separate release assets. [Releases](https://github.com/r3352/Ergo-R192Fast-2x-DGX-Spark/releases) · [Download and offline verification](weights/README.md)

   ```sh
   git clone https://github.com/r3352/Ergo-R192Fast-2x-DGX-Spark.git
   cd Ergo-R192Fast-2x-DGX-Spark
   python3 weights/download.py --tag weights-v1 ~/models/R192Fast
   ```

3. On each Spark, build the pinned llama.cpp revision with the five supplied patches. These cover private GPU-rank connections, RDMA buffers and control messages, streamed expert loading, and Ergo token rendering and stopping.

   ```sh
   python3 runtime/build.py --work "$HOME/ergo-runtime" --jobs 2
   ```

4. Start the worker rank first. Then start the head rank and API with the first GGUF shard. The runbook gives both commands, the network settings, memory limits, and stop procedure. The server listens on the head’s loopback address. [Two-Spark setup and launcher](runtime/README.md)
5. Check a normal completion, the tokenizer, and native throughput from the head.

   ```sh
   python3 runtime/smoke.py
   python3 bench/decode.py --reps 3
   ```

### Call the model

The model ID is `ergo`. This request uses the OpenAI-compatible interface on the head. The tested server also exposes the Anthropic Messages API at `/v1/messages`.

```sh
curl --fail-with-body -sS http://127.0.0.1:18082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ergo","messages":[{"role":"user","content":"Explain the difference between a shallow and a deep copy in Python."}],"max_tokens":512,"temperature":1.0,"top_p":0.99}'
```

From a workstation with Claude Code and key-based SSH to the head, set `ERGO_SSH_HOST` to your SSH alias. The optional launcher opens a session-specific loopback tunnel, checks the active model, and points Claude Code at the native Messages endpoint. It uses a separate client profile with local file tools. Interactive edits use the client's normal permission prompts.

```sh
export ERGO_SSH_HOST=my-spark-head
./clients/claude-sparks-ergo --check
./clients/claude-sparks-ergo
```

On the first interactive launch, Claude Code may ask for a theme and whether to use the displayed API key. Select **Yes** for the launcher’s local placeholder ending in `loopback-only`. Your SSH key authenticates the connection to the Spark. Subsequent sessions reuse the same local profile.

We verified the launcher with Claude Code 2.1.336 against the live two-Spark instance. The client invoked `Read` on a fresh local file and returned its exact contents in two turns. That run took 58 seconds inside the client, including both prompts and generations.

## Measurements

The table reports native generated tokens per second for one request on one pair of Sparks. The fixed test used the same 512 input token IDs, forced 256 output tokens, greedy sampling, and no prompt cache. Prompt processing and time to first token are separate. All results are observations from this pair.

| Configuration | Context | Native fixed decode, tok/s |
|---|---:|---:|
| R192Fast, layer split | 4,096 | 8.72 |
| R192Fast, equal tensor split | 4,096 | 11.91, 12.00, 12.01 |
| R192Fast, equal tensor split, corrected tokenizer and stop rules, packed RPC controls | 16,384 | 11.90, 11.97, 11.98 |
| Same corrected target with n-gram speculation | 16,384 | 11.24, 11.32, 11.33 |
| Same corrected target with ten CPU cores generating DSpark drafts | 16,384 | 5.87, 5.84, 5.84 |

The published serving profile uses target-only decoding. The CPU draft accepted 137 of 313 proposed tokens per run. Its draft and verification work cost more time than those accepted tokens saved. The n-gram path accepted four of 27 proposed tokens per run on this fixture.

On the corrected 16K profile, a project-data question returned the correct JSON at 11.47 tok/s in 65.24 seconds. One structured tool call produced the expected arguments at 11.28 tok/s in 10.49 seconds and selected the expected row. A JavaScript implementation generated at 11.45 tok/s but failed all seven fixture groups on a syntax error. Those three individual samples used seed 42 and Amazon’s suggested temperature 1.0 and top-p 0.99. They illustrate the difference between decode speed and time to a usable result.

The fixed throughput fixture contains tokenized text from the CPython Functional Programming HOWTO. [Fixture source](https://github.com/python/cpython/blob/a4a2d2b0d85273f746c3834ce2753e19c898949d/Doc/howto/functional.rst) · [CPython license](bench/LICENSE-CPython.txt)

## What changed

R192Fast keeps 192 of the original 256 routed experts in each of 63 mixture-of-experts layers. The router still selects eight experts per token. The retained checkpoint has 834,901,929,792 parameters and averages approximately 2.00 bits per stored parameter including file overhead.

| Component | Source and treatment |
|---|---|
| Expert selection | Goutam’s published, layer-specific REAP selections |
| Retained expert weights | Copied from Humanjava’s calibrated GGUF in their original IQ2_XXS or IQ1_M encoding |
| Dense matrices | 257 tensors encoded as Q4_K directly from Amazon BF16, including the input embedding |
| Output projection | Encoded separately as Q5_K from Amazon BF16 |
| Tokenizer | Original vocabulary order, scores, and types, including 144 special-piece type corrections |

Expert pruning can affect output quality. The six short tests on code repair, defensive log triage, and tool selection passed on the tensor-parallel profile. A separate JavaScript implementation task produced a syntax error. We have not measured perplexity or KL divergence against the full BF16 checkpoint. The 16,384-token context is the tested serving configuration.

## Rebuild and verify

The quantization recipe streams selected BF16 tensors from pinned public inputs. It also includes the exact per-layer expert choices, quantizer source, calibration inputs and hashes, and byte counts for each shard. Building the weights is optional for serving. A full rebuild needs about 760 GB of free disk. We checked the public pipeline against the original artifacts and reproduced two complete BF16-input matrices byte for byte. [Build the quant](quant/README.md) · [Runtime validation](runtime/validation.json)

## Sources and license

The Amazon Ergo Open-Weights License, including Exhibit A, applies to the model and its derivatives. Keep the license with your copy of the weights. This is an independent community release. [Model license](MODEL-LICENSE.md)

- Amazon published the original weights and tokenizer. [Amazon-FMR/Ergo-bf16](https://huggingface.co/Amazon-FMR/Ergo-bf16/tree/f47e685ec4b5095a0880e05cc514a4026859f9ed)
- Humanjava Enterprises published the calibrated GGUF used for retained experts. [HumanjavaEnterprises/Ergo-upstream-GGUF](https://huggingface.co/HumanjavaEnterprises/Ergo-upstream-GGUF/tree/41911d3f65fd20b412cff90316d5eef926f01801)
- Goutam published the expert selections. [goutam/Ergo-REAP-192E-MXFP4](https://huggingface.co/goutam/Ergo-REAP-192E-MXFP4/tree/44cdc2e688557e2ffb9475ead2a64bc82d0d835b)
- The inference runtime uses llama.cpp and GGML. [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
