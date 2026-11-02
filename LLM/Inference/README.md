## Overview 


We use `vLLM` which is an open-source library designed to optimize the inference and serving. Originally developed at UC Berkeley's Sky Computing Lab, it has evolved into a community-driven project. The library is built around the innovative PagedAttention algorithm, which significantly improves memory management by reducing waste in Key-Value (KV) cache memory.

We use OpenAI `gpt-oss-120b` for FOM calculation, an open-weight Mixture-of-Experts (MoE) language model released under the Apache 2.0 license. It has 36 Transformer layers with hidden dimension 2880, and each layer has 128 experts of which 4 are activated per token, giving about 117B total and 5.1B active parameters per token. Attention uses Grouped Query Attention (64 query heads, 8 KV heads) and alternates between full attention and 128-token sliding-window attention across layers. The model supports a context length of 128k tokens. OpenAI releases the weights in MXFP4; this benchmark uses the BF16 conversion [`unsloth/gpt-oss-120b-BF16`](https://huggingface.co/unsloth/gpt-oss-120b-BF16) (~234 GB).

Throughput is a key indicator of a hardware’s processing efficiency. It provides insight into the model’s capacity to handle sequences and batches. We define throughput as the total number of tokens (both input and output) processed by the hardware per second. We first calculate the end-to-end latency, the time elapsed between the input prompt provided to LLM, and the generation of the final output token.

## Code Access


## vLLM on Aurora

gpt-oss requires vLLM >= 0.10. The Aurora `frameworks` module ships an XPU build of vLLM (0.26 in `frameworks/2026.1.0`), so no separate install is needed:

```bash linenums="1"
module load frameworks
python -c "import vllm; print(vllm.__version__)"
```

## Access Model Weights

`run-fom.sh` sets `HF_HOME` (default `/flare/datascience/model-weights/hub`) and downloads the weights there on first run if they are not present. Override `HF_HOME` to use a different location, and `model_name` to use a different checkpoint. The model is not gated, so no Hugging Face token is required.
```bash linenums="1"
export HF_HOME="/flare/datascience/model-weights/hub"
export HF_DATASETS_CACHE="/flare/datascience/model-weights/hub"
export TMPDIR="/tmp"
```

## Running Experiment to collect FOM

Submit the `run-fom.sh` script (`qsub run-fom.sh`). It serves `unsloth/gpt-oss-120b-BF16` on a single Aurora node with Tensor Parallel = 8. The BF16 weights (~234 GB) fit on 8 tiles, so no Ray cluster or pipeline parallelism is needed. It has the following steps:

1. Serve model using vLLM.
    ```
    export tp_size=8
    export context_length=32768
    start_vllm_serve $model_name $tp_size $context_length 0.9
    ```
    Prefix caching is disabled (`--no-enable-prefix-caching`) because the benchmark sends the same prompt repeatedly; with caching on, every iteration after the first would skip the prefill phase.

2. Finally `infr-bench.py` is used to collect the throughput and FOM metrics in `results.csv`.

    ```bash
    python infr-bench.py --input-length 8192 --output-length 8192 --batch-size 1
    python infr-bench.py --input-length 8192 --output-length 1 --batch-size 1
    python infr-bench.py --input-length 512 --output-length 8192 --batch-size 1
    ```
    We collect 3 scenarios:
    (1) same input, output length of `8192` tokens
    (2) Prefill Stage: `8192` input length, `1` output length
    (3) decode stage: `512` input length, `8192` output length
    `max-model-len` for all scenarios is `32768`. Requests set `ignore_eos` so that exactly the requested number of output tokens is generated.

## Figure of Merit 
Since inference includes two phases, prefill (compute-bound) and decode (memory bandwidth-bound), we introduce problem complexities (C) separately for two phases. The detailed modeling and projection report is at:
[LLM_Inference_Performance.pdf](https://github.com/argonne-lcf/alcf4_aibenchmarks/blob/main/LLM/Inference/LLM_Inference_FOM.pdf)

For an MoE model only the activated experts do work for a given token, so the weight term counts the **active** parameters per layer, and attention is counted separately for full-attention and sliding-window layers:

```math
P_{a} = d (2 d_{attn} + 2 d_{kv}) + d E + 3 A d d_{ff}
```

```math
C_{prefill} = b \left[ 2 N P_{a} T_{in} + 2 N_{f} d_{attn} T_{in}^2 + 4 N_{s} d_{attn} w T_{in} \right]
```

```math
C_{decode} = b \left[ 2 N P_{a} T_{out} + 4 N_{f} d_{attn} \left( T_{in} T_{out} + \tfrac{T_{out}(T_{out}-1)}{2} \right) + 4 N_{s} d_{attn} w T_{out} \right]
```

```math
FOM = \frac {C_{prefill} + C_{decode}} {L}
```

```bash
where
      N         = Number of layers (36)
      N_f, N_s  = Number of full-attention / sliding-window layers (18 / 18)
      d         = hidden dimension of the model (2880)
      d_attn    = query heads x head dim (64 x 64 = 4096)
      d_kv      = KV heads x head dim (8 x 64 = 512)
      d_ff      = expert intermediate dimension (2880)
      E         = number of experts per layer (128)
      A         = number of activated experts per token (4)
      w         = sliding window size (128)
      P_a       = active weight parameters per layer (~126.4M)
      b         = global batch size
      T_{in}    = input token length
      T_{out}   = output token length
      L         = End-to-end latency
```

`infr-bench.py` computes this FOM with $T_{in}$ and $T_{out}$ taken from the token counts vLLM reports, which include the gpt-oss chat template, and writes it to the `FOM` column of `results.csv`. The embedding and LM head are excluded, as in the original formulation.


## Figure of Merit on Aurora

### `unsloth/gpt-oss-120b-BF16`
| Number of Nodes | Tiles per Node | Input Length | Output Length | Time to Solution | FOM |
|---|---|---|---|---|---|
|1|8|8192|8192| TBD | TBD |
|1|8|8192|1| TBD | TBD |
|1|8|512|8192| TBD | TBD |

### Previous results: `meta-llama/Llama-3.1-405B-Instruct`
These were collected with the earlier dense-model FOM ($C_{prefill} = bN(6d^2 T_{in} + d T_{in}^2)$, $C_{decode} = bNT_{out} \cdot 6d^2$) on vLLM 0.6.6 with TP=8 and PP=number of nodes, and are not directly comparable to the gpt-oss numbers above.

| Number of Nodes | Tiles per Node | Input Length | Output Length | Time to Solution | FOM |
|---|---|---|---|---|---|
|2|8|1024|1024|39.319|1.36 × 10^11|
|2|8|8100|1|8.376|1.77 × 10^13|
|2|8|512|7168|18.13|6.91 × 10^11|
|4|8|8192|8192|105.625|1.55 × 10^12|
|4|8|8192|1|9.385|1.61 × 10^13|
|4|8|512|8192|8.435|1.67 × 10^12|
|8|8|8192|8192|26.528|6.19 × 10^12|
|8|8|8192|1|10.802|1.4 × 10^13|
|8|8|512|8192|7.551|1.87 × 10^12|
|10|8|8192|8192|160.146|1.02 × 10^12|
|10|8|8192|1|11.579|1.31 × 10^13|
|10|8|512|8192|12.688|1.11 × 10^12|
