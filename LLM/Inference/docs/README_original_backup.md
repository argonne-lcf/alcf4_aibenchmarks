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
Measured with `vllm bench serve`, one TP=8 server per node (the `run_fom.sh` default), on vLLM 0.26 (`frameworks/2026.1.0`), `enforce_eager=1`. The 1-node rows come from the single-node predecessor `run_fom_bench.sh`. The 256-node rows come from the multi-node predecessor `run_fom_bench_multinode.sh` (PBS job 9069203, `cpu_bind=none`, `max-model-len` 32768): all 256 servers completed every request in all 9 runs, and Concurrent Requests there is the total over all nodes. Each server sends 4 × its per-server concurrency prompts. At 256 nodes, per-node FOM is 85–97% of the single-node value for 8192:8192 (higher at higher concurrency), 95–99% for 512:8192 and 90–91% for 8192:1. Time to Solution is the wall-clock duration of the run in seconds, and FOM uses $b$ = number of completed requests over that duration. Generate this table with `python make_fom_table.py <results directory>`.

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
|256|8|256|8192|8192|1589.600|1.22 × 10^14|
|256|8|256|8192|1|1.901|4.57 × 10^16|
|256|8|256|512|8192|1599.588|5.81 × 10^13|
|256|8|2048|8192|8192|1657.713|9.36 × 10^14|
|256|8|2048|8192|1|13.886|5 × 10^16|
|256|8|2048|512|8192|1636.802|4.54 × 10^14|
|256|8|8192|8192|8192|1649.728|3.76 × 10^15|
|256|8|8192|8192|1|55.461|5.01 × 10^16|
|256|8|8192|512|8192|1604.951|1.85 × 10^15|

### Three TP=4 servers per node (12 tiles), 1 to 4096 nodes
Measured with `run_fom.sh` (`tp_size=4`, giving 3 independent TP=4 servers per node on all 12 tiles) on vLLM 0.26 (`frameworks/2026.1.0`), `enforce_eager=1`, `max-model-len` 32768, default `cpu_bind`. PBS jobs: 9190315 (1 node), 9153482 (256 nodes), 9188573 (512 nodes), 9188574 (1024 nodes), 9203477 (2048 nodes) and 9203478 (4096 nodes; note 3). The 1- and 256-node jobs completed every request on every server in all 9 runs. Concurrent Requests is the total over all servers (3 × nodes × the per-server concurrency of 1, 8 and 32), and each server sends 4 × its per-server concurrency prompts. Time to Solution is the duration of the slowest server in seconds, and FOM is the aggregate over all servers.

| Number of Nodes | Tiles per Node | Concurrent Requests | Input Length | Output Length | Time to Solution | FOM |
|---|---|---|---|---|---|---|
|1|12|3|8192|8192|1513.104|1.5 × 10^12|
|1|12|3|8192|1|2.752|3.7 × 10^14|
|1|12|3|512|8192|1524.131|7.14 × 10^11|
|1|12|24|8192|8192|1585.135|1.15 × 10^13|
|1|12|24|8192|1|20.780|3.92 × 10^14|
|1|12|24|512|8192|1574.367|5.53 × 10^12|
|1|12|96|8192|8192|1657.681|4.39 × 10^13|
|1|12|96|8192|1|83.062|3.92 × 10^14|
|1|12|96|512|8192|1576.395|2.21 × 10^13|
|256|12|768|8192|8192|1576.981|3.69 × 10^14|
|256|12|768|8192|1|3.267|7.97 × 10^16|
|256|12|768|512|8192|1554.396|1.79 × 10^14|
|256|12|6144|8192|8192|1643.210|2.83 × 10^15|
|256|12|6144|8192|1|21.186|9.84 × 10^16|
|256|12|6144|512|8192|1627.253|1.37 × 10^15|
|256|12|24576|8192|8192|1688.041|1.1 × 10^16|
|256|12|24576|8192|1|84.825|9.83 × 10^16|
|256|12|24576|512|8192|1594.776|5.59 × 10^15|
|512|12|1536|8192|8192|failed (note 1)| |
|512|12|1536|8192|1|2.820|1.85 × 10^17|
|512|12|1536|512|8192|1648.257|3.38 × 10^14|
|512|12|12288|8192|8192|1706.609|5.45 × 10^15|
|512|12|12288|8192|1|24.508|1.7 × 10^17|
|512|12|12288|512|8192|1706.312|2.61 × 10^15|
|512|12|49152|8192|8192|1766.554|2.11 × 10^16|
|512|12|49152|8192|1|84.830|1.97 × 10^17|
|512|12|49152|512|8192|1571.753|9.94 × 10^15 (partial, note 2)|
|1024|12|3072|8192|8192|1823.359|1.28 × 10^15|
|1024|12|3072|8192|1|3.854|2.7 × 10^17|
|1024|12|3072|512|8192|1809.685|6.16 × 10^14|
|1024|12|24576|8192|8192|1883.482|9.88 × 10^15|
|1024|12|24576|8192|1|29.488|2.83 × 10^17|
|1024|12|24576|512|8192|1866.784|4.78 × 10^15|
|1024|12|98304|8192|8192|2027.133|3.67 × 10^16|
|1024|12|98304|8192|1|117.588|2.84 × 10^17|
|1024|12|98304|512|8192|failed (note 1)| |
|2048|12|6144|8192|8192|1525.795|1.89 × 10^15 (partial, note 5)|
|2048|12|6144|8192|1|2.852|7.3 × 10^17|
|2048|12|6144|512|8192|1663.835|1.34 × 10^15|
|2048|12|49152|8192|8192|1599.180|2.28 × 10^16 (partial, note 5)|
|2048|12|49152|8192|1|21.414|7.78 × 10^17|
|2048|12|49152|512|8192|1662.572|1.07 × 10^16|
|2048|12|196608|8192|8192|1729.877|8.61 × 10^16|
|2048|12|196608|8192|1|85.488|7.8 × 10^17|
|2048|12|196608|512|8192|1503.418|2.39 × 10^16 (partial, note 5)|
|4096|12|12288|8192|8192|1727.334|3.26 × 10^15 (notes 3, 4)|
|4096|12|12288|8192|1|2.853|8.84 × 10^17 (note 3)|
|4096|12|12288|512|8192|1509.782|9.94 × 10^14 (notes 3, 5)|
|4096|12|98304|8192|8192|1542.326|1.54 × 10^16 (notes 3, 5)|
|4096|12|98304|8192|1|38.871|5.19 × 10^17 (note 3)|
|4096|12|98304|512|8192|1719.314|1.26 × 10^16 (note 3)|
|4096|12|393216|8192|8192|1746.584|1.03 × 10^17 (note 3)|
|4096|12|393216|8192|1|108.054|7.47 × 10^17 (note 3)|
|4096|12|393216|512|8192|1506.855|2.61 × 10^16 (notes 3, 5)|

Note 1: the client launch failed (`mpiexec`: "No reply from shepherd" on one node), so no requests completed in this run.

Note 2: only 1345 of 1536 servers returned results (`mpiexec` lost one node's client step), so this FOM covers about 88% of the servers but is still labelled 512 nodes.

Note 3: job 9203478 had 4096 nodes, but within the 5400 s startup timeout only 7432 of 12288 servers became healthy, on 2478 nodes. These rows are labelled with the 4096 allocated nodes and the nominal Concurrent Requests, but the FOM comes from at most 2478 nodes (7432 servers), so it is about 60% of what all 4096 nodes would give.

Note 4: 3 requests failed (29729 completed); the row is kept with `make_fom_table.py --include-failed`.

Note 5: `mpiexec` exited with 127 partway through the client step, so not every server returned results. 2048 nodes: 3801 (8192:8192, per-server concurrency 1), 6014 (8192:8192, concurrency 8) and 3090 (512:8192, concurrency 32) of the 6142 healthy servers. In the 512:8192 run one more client left an empty result file, which `run_fom.sh` now skips (the summary for that run was rebuilt afterwards). 4096 nodes: 4134 (512:8192, concurrency 1), 3917 (8192:8192, concurrency 8) and 3385 (512:8192, concurrency 32) of the 7434 servers started. The FOM covers only the servers that returned results.

Note 6: in job 9203477 (2048 nodes), 6142 of 6144 servers became healthy (one did not answer within the 5400 s startup timeout and one exited during startup); every 2048-node row covers at most those 6142 servers.

On one node, three TP=4 servers give 2.7–3.0× the FOM of one TP=8 server at the same per-server concurrency for the decode-heavy scenarios, and 1.8–1.9× for 8192:1. At 256 nodes, per-node FOM is 96–99% of the single-node value in every run except 8192:1 at per-server concurrency 1 (84%, a 3.3 s run where one slow server matters most), and in those runs the slowest server takes only 1.02–1.06× the median. At 512 nodes, per-node FOM is 92–94% of the single-node value for the 8192-output scenarios and 98% for 8192:1 at per-server concurrency 1 and 32. At 1024 nodes it falls to 82–84% and 70–71%. Median server duration and TPOT are the same as on one node (TPOT ~45–49 ms), so the loss comes from slow outliers: the slowest server takes 1.1–1.2× the median at 512 nodes and 1.2–1.4× at 1024 nodes (up to 61 ms TPOT), and the slowest server sets Time to Solution.

Runs at 2048 nodes (job 9188575) and 4096 nodes (job 9188576) produced no results. On one node in each job, a tile already had 8–17 GiB of memory in use at startup, so that vLLM server refused to start (`Free memory on device ... is less than desired GPU memory utilization (0.9, 57.59 GiB)`). Its rank exited with code 1, and `mpiexec` then killed all servers on every node within about 2–4 minutes.

The 4096-node rerun (job 9203478) is in the table above. In its runs where every healthy server returned results, per-node FOM over the 2478 healthy nodes is 88% (8192:8192) and 96% (8192:1) of the single-node value at per-server concurrency 1, 92% for 512:8192 at concurrency 8, 95% for 8192:8192 at concurrency 32, and 53% and 77% for 8192:1 at concurrency 8 and 32.

### Three TP=4 servers per node: complete runs only, 1 to 2478 nodes
This table repeats the rows of the table above from runs where every healthy server returned results and no request failed, so each FOM covers the whole run. Rows with "failed" or "partial" in the table above, and the 4096-node 8192:8192 run at per-server concurrency 1 (3 failed requests, note 4), are left out. Unlike the table above, Number of Nodes is the number of nodes that ran servers and Concurrent Requests is the number of healthy servers × the per-server concurrency. So the 2048-node rows have 6142 servers rather than 6144 (note 6), and the 4096-node job (9203478) is listed as 2478 nodes with 7432 servers (note 3).

| Number of Nodes | Tiles per Node | Concurrent Requests | Input Length | Output Length | Time to Solution | FOM |
|---|---|---|---|---|---|---|
|1|12|3|8192|8192|1513.104|1.5 × 10^12|
|1|12|3|8192|1|2.752|3.7 × 10^14|
|1|12|3|512|8192|1524.131|7.14 × 10^11|
|1|12|24|8192|8192|1585.135|1.15 × 10^13|
|1|12|24|8192|1|20.780|3.92 × 10^14|
|1|12|24|512|8192|1574.367|5.53 × 10^12|
|1|12|96|8192|8192|1657.681|4.39 × 10^13|
|1|12|96|8192|1|83.062|3.92 × 10^14|
|1|12|96|512|8192|1576.395|2.21 × 10^13|
|256|12|768|8192|8192|1576.981|3.69 × 10^14|
|256|12|768|8192|1|3.267|7.97 × 10^16|
|256|12|768|512|8192|1554.396|1.79 × 10^14|
|256|12|6144|8192|8192|1643.210|2.83 × 10^15|
|256|12|6144|8192|1|21.186|9.84 × 10^16|
|256|12|6144|512|8192|1627.253|1.37 × 10^15|
|256|12|24576|8192|8192|1688.041|1.1 × 10^16|
|256|12|24576|8192|1|84.825|9.83 × 10^16|
|256|12|24576|512|8192|1594.776|5.59 × 10^15|
|512|12|1536|8192|1|2.820|1.85 × 10^17|
|512|12|1536|512|8192|1648.257|3.38 × 10^14|
|512|12|12288|8192|8192|1706.609|5.45 × 10^15|
|512|12|12288|8192|1|24.508|1.7 × 10^17|
|512|12|12288|512|8192|1706.312|2.61 × 10^15|
|512|12|49152|8192|8192|1766.554|2.11 × 10^16|
|512|12|49152|8192|1|84.830|1.97 × 10^17|
|1024|12|3072|8192|8192|1823.359|1.28 × 10^15|
|1024|12|3072|8192|1|3.854|2.7 × 10^17|
|1024|12|3072|512|8192|1809.685|6.16 × 10^14|
|1024|12|24576|8192|8192|1883.482|9.88 × 10^15|
|1024|12|24576|8192|1|29.488|2.83 × 10^17|
|1024|12|24576|512|8192|1866.784|4.78 × 10^15|
|1024|12|98304|8192|8192|2027.133|3.67 × 10^16|
|1024|12|98304|8192|1|117.588|2.84 × 10^17|
|2048|12|6142|8192|1|2.852|7.3 × 10^17|
|2048|12|6142|512|8192|1663.835|1.34 × 10^15|
|2048|12|49136|8192|1|21.414|7.78 × 10^17|
|2048|12|49136|512|8192|1662.572|1.07 × 10^16|
|2048|12|196544|8192|8192|1729.877|8.61 × 10^16|
|2048|12|196544|8192|1|85.488|7.8 × 10^17|
|2478|12|7432|8192|1|2.853|8.84 × 10^17|
|2478|12|59456|8192|1|38.871|5.19 × 10^17|
|2478|12|59456|512|8192|1719.314|1.26 × 10^16|
|2478|12|237824|8192|8192|1746.584|1.03 × 10^17|
|2478|12|237824|8192|1|108.054|7.47 × 10^17|

Missing from this table: 512 nodes, 8192:8192 at per-server concurrency 1 (failed, note 1) and 512:8192 at 32 (note 2); 1024 nodes, 512:8192 at 32 (note 1); 2048 nodes, 8192:8192 at 1 and 8 and 512:8192 at 32 (note 5); 2478 nodes, 8192:8192 at 1 (note 4) and at 8, and 512:8192 at 1 and 32 (note 5).

At 2048 nodes, per-node FOM in the complete runs is 92–97% of the single-node value (96–97% for 8192:1, 92–94% for 512:8192 and 96% for 8192:8192 at per-server concurrency 32), higher than at 1024 nodes (70–84%). At 2478 nodes it is 92–96% except 8192:1 at per-server concurrency 8 and 32 (53% and 77%).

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

### Multi-node scaling test: 128 nodes, 3 × TP=4 servers per node, 1024 output tokens
Measured with `run_fom.sh` (PBS job 9190322, `-l select=128`, `tp_size=4`, `scenarios="8192:1024 8192:1 512:1024"`) on vLLM 0.26 (`frameworks/2026.1.0`), `enforce_eager=1`, `max-model-len` 32768. As above, the 1024-token output rows are **not comparable** with the 8192-token rows. All 384 servers started and every run completed all requests on every server. Concurrent Requests is the total over all 384 servers (per-server concurrency 1, 8 and 32).

| Number of Nodes | Tiles per Node | Concurrent Requests | Input Length | Output Length | Time to Solution | FOM |
|---|---|---|---|---|---|---|
|128|12|384|8192|1024|220.279|6.75 × 10^14|
|128|12|384|8192|1|2.800|4.65 × 10^16|
|128|12|384|512|1024|192.203|1.15 × 10^14|
|128|12|3072|8192|1024|264.558|4.49 × 10^15|
|128|12|3072|8192|1|86.329|1.21 × 10^16|
|128|12|3072|512|1024|199.188|8.88 × 10^14|
|128|12|12288|8192|1024|304.572|1.56 × 10^16|
|128|12|12288|8192|1|84.909|4.91 × 10^16|
|128|12|12288|512|1024|204.969|3.45 × 10^15|

The 8192:1 run at 3072 concurrent requests is an outlier. Most servers finished in ~21 s, but one took 86 s, which lowers that FOM to about a quarter of the 384- and 12288-request values. The other two 8192:1 runs reach 98% of the single-node per-node FOM.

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
