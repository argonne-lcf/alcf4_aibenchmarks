# Running the FOM Benchmark

## Quick start

```bash
qsub run_fom.sh                                   # 1 node, 1×TP=8, full sweep (capacity queue, 8h)
tp_size=4 qsub -v tp_size run_fom.sh              # 1 node, 3×TP=4 (all 12 tiles)
preset=sanity qsub -q debug -l walltime=1:00:00 -v preset run_fom.sh   # quick check (~1h)
qsub -q prod -l select=256 -l walltime=6:00:00 run_fom.sh             # 256 nodes
python make_fom_table.py results-fom              # regenerate FOM table
```

Any variable can be overridden via `qsub -v`: `model_name`, `tp_size`, `instances_per_node`, `concurrencies`, `scenarios` (`input:output` list), `context_length`, `enforce_eager`, `cpu_bind`, `server_timeout`.

## What the sweep does

- **Scenarios** (default `scenarios="8192:8192 8192:1 512:8192"`):
  1. `8192:8192` — balanced
  2. `8192:1` — prefill-heavy
  3. `512:8192` — decode-heavy
- **Concurrencies** per server: `1, 8, 32` (default `concurrencies="1 8 32"`). Each scenario is run with `4 × concurrency` prompts per server.
- **Context**: `max-model-len 32768`, `ignore_eos` so every request has exactly the requested `T_in`/`T_out`, `random-range-ratio 0`.
- **Sanity preset**: `1024:256` and `1024:1` at `concurrency 2` with `max-model-len 4096` to fit the debug queue.

`run_fom.sh` is the single entry point for 1 or many nodes. It starts one or more independent vLLM servers per node with `mpiexec`, each with its own `vllm bench serve` client on the same node — no cross-server traffic. Servers stay up for the whole sweep. Each PBS job writes to `results-fom/job_<id>/` (server logs + one `n*_isl*_osl*_c*` dir per run with per-server JSON and `summary_*.csv`).

## Aurora setup

### vLLM

`gpt-oss-120b` needs `vllm>=0.10`. The `frameworks` module ships an XPU build (0.26 in `frameworks/2026.1.0`):

```bash
module use /soft/modulefiles
module load frameworks
export PATH="$CONDA_PREFIX/bin:$PATH"
python -c "import vllm; print(vllm.__version__)"
```

The `PATH` fix is required because the module `conda activate`s then Lmod prepends `miniforge3/bin` in front, so plain `python` would miss vLLM. The script also sets `no_proxy=localhost,127.0.0.1,::1` — otherwise the local `vllm bench serve` client goes through `proxy.alcf.anl.gov:3128` and gets `503`.

### Model weights

Pre-downloaded in the shared cache `/flare/datasets/model-weights/hub` (original checkpoint [`openai/gpt-oss-120b`](https://huggingface.co/openai/gpt-oss-120b) ~61 GB, MXFP4+BF16):

```bash
export HF_HUB_CACHE="/flare/datasets/model-weights/hub"
export HF_HUB_OFFLINE=1
export TMPDIR="/tmp"
```

Use `HF_HUB_CACHE` not `HF_HOME` (which would look in `.../hub/hub` and re-download). To fetch a missing checkpoint, set `HF_HUB_OFFLINE=0` and point `HF_HUB_CACHE` at a writable dir. The model is not gated — no HF token needed.

## Servers per node

An Aurora node has 12 tiles. Default `instances_per_node = 12 / tp_size`:

| `tp_size` | servers/node | tiles/server |
|---|---|---|
| 8 | 1 | 8 |
| 4 | 3 | 4 |
| 2 | 6 | 2 |
| 1 | 12 | 1 |

`tp_size` must divide 12 and divide the head counts (gpt-oss: 64 Q heads, 8 KV heads → TP 4 or 8 work; TP=2 needs >2 tiles for weights). Each rank gets `ZE_AFFINITY_MASK` tiles `i*tp_size … i*tp_size+tp_size-1`, port `8000+rank`, and `VLLM_PORT=29500+rank*100`.

**CPU binding**: with 1 server/node `mpiexec --cpu-bind none`; the default binding slowed decode to ~560 ms/TPOT vs ~40 ms (13×, starved of CPUs). With N servers/node each gets 8 cores per tile on its socket (tiles 0–5 socket 0, 6–11 socket 1; cores 0,52 reserved), e.g. `list:1-32:33-48,53-68:69-100` for 3×TP=4. Each `vllm-serve_*.log` starts with port/tiles/affinity.

## Server settings

- `--no-enable-prefix-caching` — every request does a full prefill.
- `--enforce-eager` (`enforce_eager=1` default) — disables `torch.compile`/graph capture. On `frameworks/2026.1.0` the compiled path (`enforce_eager=0`) segfaults a TP worker at startup; eager FOM is lower. Report `enforce_eager` with numbers.
- `--dtype bfloat16`, `--gpu-memory-utilization 0.9`, `--max-model-len $context_length`.

## Results layout

```
results-fom/job_<PBS id>/
  healthy_hosts.txt
  vllm-serve_<host>_r<rank>.log
  n1_tp4_i3_isl8192_osl8192_c1_p4/
    summary_n1_tp4_i3_isl8192_osl8192_c1_p4.csv  # one row/server + aggregate
    n1_tp4_i3_isl8192_osl8192_c1_p4_<host>_r<rank>.json
    logs/bench_<host>_r<rank>.log
```

`summary_*.csv` columns: `run_tag`, `scope` (`aggregate` vs per-server), `num_nodes`, `tiles`, `precision`, `enforce_eager`, `input_length`, `output_length`, `max_concurrency_per_node`, `completed`/`failed`, `duration_s`, `mean_e2el_ms`/`mean_ttft_ms`/`mean_tpot_ms` + p99, `total_token_throughput`, `FOM`. Aggregate `FOM = total_work / max_duration` (`b` = completed requests). `make_fom_table.py` keeps only `scope=aggregate` rows.

Failed starts are left out; `run_tag` `n<N>` reflects nodes that actually ran (e.g., `n2478` for job `9203478` which allocated 4096 but only 7432/12288 servers on 2478 nodes became healthy within `server_timeout=5400`s).

## Re-generating tables

```bash
python make_fom_table.py results-fom                          # default: all concurrencies
python make_fom_table.py results-fom -c 32                    # single concurrency
python make_fom_table.py results-fom --include-failed         # keep partial/failed rows
python make_fom_table.py results-fom/job_9153482/summary*.csv # single job
```

See [`scaling_results.md`](scaling_results.md) for the published tables and `results-fom/` for raw logs.
