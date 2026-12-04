# Ergo R192Fast on two NVIDIA DGX Sparks

R192Fast is a community GGUF derivative of Amazon Ergo for two 128 GB DGX Sparks. The pair serves one model through one API. With equal tensor parallelism, we measured about **12 generated tokens/s on a single stream**. The seven GGUF shards occupy **194.34 GiB** (208,675,330,432 bytes).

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

## Sources and license

The Amazon Ergo Open-Weights License, including Exhibit A, applies to the model and its derivatives. Keep the license with your copy of the weights. This is an independent community release. [Model license](MODEL-LICENSE.md)

- Amazon published the original weights and tokenizer. [Amazon-FMR/Ergo-bf16](https://huggingface.co/Amazon-FMR/Ergo-bf16/tree/f47e685ec4b5095a0880e05cc514a4026859f9ed)
- Humanjava Enterprises published the calibrated GGUF used for retained experts. [HumanjavaEnterprises/Ergo-upstream-GGUF](https://huggingface.co/HumanjavaEnterprises/Ergo-upstream-GGUF/tree/41911d3f65fd20b412cff90316d5eef926f01801)
- Goutam published the expert selections. [goutam/Ergo-REAP-192E-MXFP4](https://huggingface.co/goutam/Ergo-REAP-192E-MXFP4/tree/44cdc2e688557e2ffb9475ead2a64bc82d0d835b)
- The inference runtime uses llama.cpp and GGML. [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
