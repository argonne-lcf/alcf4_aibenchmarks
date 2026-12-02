## Overview 


We use `vLLM` which is an open-source library designed to optimize the inference and serving. Originally developed at UC Berkeley's Sky Computing Lab, it has evolved into a community-driven project. The library is built around the innovative PagedAttention algorithm, which significantly improves memory management by reducing waste in Key-Value (KV) cache memory.

We use OpenAI `gpt-oss-120b` for FOM calculation, an open-weight Mixture-of-Experts (MoE) language model released under the Apache 2.0 license. It has 36 Transformer layers with hidden dimension 2880, and each layer has 128 experts of which 4 are activated per token, giving about 117B total and 5.1B active parameters per token. Attention uses Grouped Query Attention (64 query heads, 8 KV heads) and alternates between full attention and 128-token sliding-window attention across layers. The model supports a context length of 128k tokens. This benchmark uses the original OpenAI checkpoint [`openai/gpt-oss-120b`](https://huggingface.co/openai/gpt-oss-120b) (~61 GB). Its MoE expert weights are in MXFP4. Attention, router, embedding and LM head weights are BF16, and vLLM runs activations in BF16 (`--dtype bfloat16`). Results are labelled with precision `mxfp4+bf16`.

Throughput is a key indicator of a hardware’s processing efficiency. It provides insight into the model’s capacity to handle sequences and batches. We define throughput as the total number of tokens (both input and output) processed by the hardware per second. We first calculate the end-to-end latency, the time elapsed between the input prompt provided to LLM, and the generation of the final output token.

## Code Access


## vLLM on Aurora

gpt-oss requires vLLM >= 0.10. The Aurora `frameworks` module ships an XPU build of vLLM (0.26 in `frameworks/2026.1.0`), so no separate install is needed:

```bash linenums="1"
module use /soft/modulefiles
module load frameworks
export PATH="$CONDA_PREFIX/bin:$PATH"
python -c "import vllm; print(vllm.__version__)"
```

The `PATH` line is needed because the module activates the frameworks conda environment and then puts `miniforge3/bin` back in front of it, so `python` would otherwise be the miniforge base without vLLM. The scripts also set `no_proxy=localhost,127.0.0.1,::1`: with the ALCF proxy variables set, the benchmark client would otherwise send its requests to the local vLLM server through the proxy and get `503 Service Unavailable`.

## Access Model Weights

The weights are pre-downloaded in the shared Hugging Face cache `/flare/datasets/model-weights/hub`. The scripts point `HF_HUB_CACHE` at it and set `HF_HUB_OFFLINE=1`, so a missing model fails at startup instead of starting a ~61 GB download. Override `model_name` to use a different checkpoint. The model is not gated, so no Hugging Face token is required.
```bash linenums="1"
export HF_HUB_CACHE="/flare/datasets/model-weights/hub"
export HF_HUB_OFFLINE=1
export TMPDIR="/tmp"
```
Set `HF_HUB_CACHE` rather than `HF_HOME`: Hugging Face looks for models in `$HF_HOME/hub`, so `HF_HOME=/flare/datasets/model-weights/hub` would search `.../hub/hub` and download again. To download a checkpoint that is not in the shared cache, set `HF_HUB_OFFLINE=0` and point `HF_HUB_CACHE` at a directory you can write to.

## Running Experiment to collect FOM

`run_fom.sh` is the single entry point, for one node or many. It starts one or more independent vLLM servers per node with `mpiexec`, and each server gets its own `vllm bench serve` client on the same node, so there is no traffic between servers. The servers stay up for the whole sweep.

```bash
qsub run_fom.sh                                   # 1 node, 1 x TP=8, full sweep (capacity queue, 8 h)
tp_size=4 qsub -v tp_size run_fom.sh              # 1 node, 3 x TP=4
preset=sanity qsub -q debug -l walltime=1:00:00 -v preset run_fom.sh   # quick check
qsub -q prod -l select=256 -l walltime=6:00:00 run_fom.sh             # 256 nodes
python make_fom_table.py results-fom              # FOM table in the format below
```

The full sweep runs the three scenarios at 1, 8 and 32 concurrent requests per server, with 4 × concurrency prompts per server:
(1) `8192` input, `8192` output tokens
(2) prefill: `8192` input, `1` output token
(3) decode: `512` input, `8192` output tokens

`max-model-len` is `32768`. Requests use fixed lengths and `ignore_eos`, so every request has exactly the requested number of input and output tokens. `preset=sanity` runs `1024:256` and `1024:1` at concurrency 2 with `max-model-len` 4096, which fits the debug queue's 1 h walltime. Any setting can be overridden with an environment variable passed through `qsub -v`: `model_name`, `tp_size`, `instances_per_node`, `concurrencies`, `scenarios` (list of `input:output`), `context_length`, `enforce_eager`, `cpu_bind`, `server_timeout`.

Server settings:

- Prefix caching is disabled (`--no-enable-prefix-caching`) so that every request goes through prefill.
- The servers run in eager mode (`--enforce-eager`, controlled by `enforce_eager`, default `1`), which turns off torch.compile and graph capture. With the compiled path, a TP worker segfaulted during startup on the `frameworks/2026.1.0` vLLM XPU build. Eager-mode throughput is expected to be lower than compiled, so report FOM numbers together with the `enforce_eager` setting. Set `enforce_eager=0` to try the compiled path.

### Servers per node

An Aurora node has 12 tiles. By default `instances_per_node = 12 / tp_size`: TP=8 gives 1 server per node, TP=4 gives 3, TP=2 gives 6 and TP=1 gives 12. Each server gets its own tiles (`ZE_AFFINITY_MASK`), port (8000 + local rank) and CPU cores, and `concurrencies` are per server. `tp_size` must divide 12, and vLLM also needs the model's attention head counts to be divisible by it; for gpt-oss-120b (64 query heads, 8 KV heads) TP 4 or 8 work on one node (the weights need more than 2 tiles).

With 1 server per node, servers and clients are started with `mpiexec --cpu-bind none`. With the mpiexec default binding, the vLLM server on each node decoded at ~560 ms per output token instead of ~40 ms, about 13× slower, because it was restricted to a small subset of the node's CPUs. With several servers per node, each gets 8 cores per tile on the socket of its tiles (tiles 0-5 on socket 0, 6-11 on socket 1; cores 0 and 52 are left to the OS), e.g. `list:1-32:33-48,53-68:69-100` for 3 × TP=4. Every server log starts with a line recording its port, tiles and CPU affinity.

### Results

Each job writes its results to `results-fom/job_<PBS job id>/`: one log per server and one directory per run with the per-server JSON from `vllm bench serve` and a summary CSV with one row per server and an aggregate row. The aggregate FOM of a run is the total work of all requests on all servers divided by the wall-clock time of the slowest server, using the FOM formula below (`compute_fom` in `infr-bench.py`). Servers that do not become healthy are left out, and the run is labelled with the number of nodes that took part (`n<N>` in the run name, plus `_i<N>` with several servers per node).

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

`infr-bench.py` computes this FOM with $T_{in}$ and $T_{out}$ taken from the token counts vLLM reports, which include the gpt-oss chat template, and `run_fom.sh` uses the same function for the `FOM` column of its summaries. The embedding and LM head are excluded, as in the original formulation.


## Figure of Merit on Aurora

### `openai/gpt-oss-120b` (MXFP4 MoE weights, BF16 activations, eager mode)
Measured with `vllm bench serve` on one node (the `run_fom.sh` default; collected with its single-node predecessor `run_fom_bench.sh`) on vLLM 0.26 (`frameworks/2026.1.0`), TP=8, `enforce_eager=1`. Each run sends 4 × (concurrent requests) prompts. Time to Solution is the wall-clock duration of the run in seconds, and FOM uses $b$ = number of completed requests over that duration. Generate this table with `python make_fom_table.py <results directory>`.

| Number of Nodes | Tiles per Node | Concurrent Requests | Input Length | Output Length | Time to Solution | FOM |
|---|---|---|---|---|---|---|
|1|8|1|8192|8192|1350.898|5.61 × 10^11|
|1|8|1|8192|1|1.710|1.98 × 10^14|
|1|8|1|512|8192|1531.230|2.37 × 10^11|
|1|8|8|8192|8192|1554.884|3.9 × 10^12|
|1|8|8|8192|1|12.610|2.15 × 10^14|
|1|8|8|512|8192|1550.684|1.87 × 10^12|
|1|8|32|8192|8192|1597.087|1.52 × 10^13|
|1|8|32|8192|1|50.415|2.15 × 10^14|
|1|8|32|512|8192|1584.011|7.33 × 10^12|
|2|8| | | | TBD | TBD |
|4|8| | | | TBD | TBD |
|8|8| | | | TBD | TBD |
|256|8| | | | TBD | TBD |

### Multi-node scaling test: 8 nodes, 1024 output tokens
Measured with the multi-node predecessor of `run_fom.sh` (PBS job 9071414, debug-scaling queue, `-l select=8`, `scenarios="8192:1024 8192:1 512:1024"`) on vLLM 0.26 (`frameworks/2026.1.0`), one TP=8 server per node, `enforce_eager=1`, `cpu_bind=none`, `max-model-len` 32768. To fit the queue's 1 h walltime, the output length is 1024 tokens instead of 8192, so these rows are **not comparable** with the full-scenario rows above. Concurrent Requests is the total over all nodes (8 × the per-node concurrency of 1, 8 and 32), and each node sends 4 × its per-node concurrency prompts. Time to Solution is the duration of the slowest node in seconds, and FOM is the aggregate over all 8 nodes. All 9 runs completed every request on every node.

| Number of Nodes | Tiles per Node | Concurrent Requests | Input Length | Output Length | Time to Solution | FOM |
|---|---|---|---|---|---|---|
|8|8|8|8192|1024|172.262|1.8 × 10^13|
|8|8|8|8192|1|1.845|1.47 × 10^15|
|8|8|8|512|1024|178.633|2.58 × 10^12|
|8|8|64|8192|1024|207.042|1.2 × 10^14|
|8|8|64|8192|1|13.780|1.58 × 10^15|
|8|8|64|512|1024|188.731|1.95 × 10^13|
|8|8|256|8192|1024|234.490|4.23 × 10^14|
|8|8|256|8192|1|55.057|1.58 × 10^15|
|8|8|256|512|1024|192.730|7.65 × 10^13|

Mean time per output token (TPOT) on each node was 39–44 ms at per-node concurrency 1, 42–49 ms at 8 and 41–54 ms at 32. Mean time to first token at per-node concurrency 32 was ~0.32 s for 512 input tokens and 2.1–2.6 s for 8192 input tokens with 1024 output tokens. A 4-node run with the same settings (job 9067839, concurrency 1 and 32 only) gave per-node FOM within 7% of the 8-node values (within 3% in all but one scenario), so the 8-node aggregate FOM is 93–99.7% of twice the 4-node value. Because the slowest node sets the Time to Solution, node-to-node variation (up to ~13% in run duration at per-node concurrency 32) lowers the aggregate FOM slightly as nodes are added.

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
