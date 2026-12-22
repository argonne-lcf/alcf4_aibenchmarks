# LLM Inference FOM — `gpt-oss-120b` on Aurora

> **FOM** = `(C_prefill + C_decode) / latency` for an MoE model (active params only). Full tables moved to [`docs/scaling_results.md`](docs/scaling_results.md); definition in [`docs/fom_definition.md`](docs/fom_definition.md).

## Overview

We use **vLLM** (PagedAttention) to serve **OpenAI `gpt-oss-120b`** — 36-layer MoE, 128 experts / top-4 per token, ~117B total / ~5.1B active per token, GQA 64Q/8KV, alt full + 128-window sliding attention, 128k context. Checkpoint [`openai/gpt-oss-120b`](https://huggingface.co/openai/gpt-oss-120b) (~61 GB, MXFP4 experts + BF16 rest, activations BF16 via `--dtype bfloat16`). Results labelled `mxfp4+bf16`.

Throughput = tokens/s; FOM = model FLOPs / end-to-end latency (prefill + decode counted separately).

- **Code**: `run_fom.sh` (single entry point, 1→4096 nodes), `make_fom_table.py`, `infr-bench.py`
- **Docs**: [Run Reference](docs/run_reference.md) · [FOM Definition](docs/fom_definition.md) · [Scaling Results](docs/scaling_results.md) · [FOM PDF](LLM_Inference_FOM.pdf) · [Review](review/ai-benchmark-review.html)

## Quick start on Aurora

```bash
module use /soft/modulefiles; module load frameworks
export PATH="$CONDA_PREFIX/bin:$PATH"   # frameworks env has vLLM 0.26

# weights (shared cache, no token needed)
export HF_HUB_CACHE="/flare/datasets/model-weights/hub"
export HF_HUB_OFFLINE=1

# run
qsub run_fom.sh                                    # 1 node, 1×TP=8, 8h full sweep
tp_size=4 qsub -v tp_size run_fom.sh               # 1 node, 3×TP=4 (all 12 tiles)
preset=sanity qsub -q debug -l walltime=1:00:00 -v preset run_fom.sh  # ~1h sanity
qsub -q prod -l select=256 -l walltime=6:00:00 run_fom.sh              # 256 nodes

# table
python make_fom_table.py results-fom
```

Defaults: 3 scenarios (`8192:8192`, `8192:1` prefill, `512:8192` decode) at per-server concurrencies `1, 8, 32` with `4×concurrency` prompts per server, `max-model-len 32768`, `ignore_eos`, `no-enable-prefix-caching`, `enforce_eager=1`. Override via `qsub -v` (e.g., `scenarios="8192:1024"` `concurrencies="8 32"`). See [Run Reference](docs/run_reference.md) for `tp_size`/`instances_per_node`/`cpu_bind`/`server_timeout`.

## Figure of Merit

Separate `C_prefill` / `C_decode` for MoE, counting only activated experts and splitting full vs sliding-window attention:

```math
P_a = d(2d_{attn}+2d_{kv}) + dE + 3Ad d_{ff}
FOM = (C_{prefill}+C_{decode})/L
```

`N=36` (18 full + 18 window), `d=2880`, `d_attn=4096`, `d_kv=512`, `E=128`, `A=4`, `w=128`, `P_a≈126M`. Token lengths from vLLM's reported `prompt_tokens`/`completion_tokens` (includes chat template); embedding/LM head excluded. Details: [`docs/fom_definition.md`](docs/fom_definition.md) and [`LLM_Inference_FOM.pdf`](LLM_Inference_FOM.pdf).

## FOM on Aurora — snapshot

Measured with `vllm bench serve` on vLLM 0.26 `frameworks/2026.1.0`, `enforce_eager=1`. **Concurrent Requests** = total over servers; **Time to Solution** = slowest server's wall time; FOM = aggregate over that time.

- **TP=8 (1 srv/node, 8 tiles)**: 256 nodes = 85–99% per-node FOM vs 1 node (see [`docs/scaling_results.md#openai/gpt-oss-120b-mxfp4-moe-weights-bf16-activations-eager-mode`](docs/scaling_results.md)).
- **TP=4 (3 srv/node, 12 tiles)**: 3×TP=4 is 1.8–3.0× TP=8 on 1 node. Scaling healthy nodes: 256 → 96–99%, 512 → 92–98%, 1024 → 70–84% (straggler-bound), 2048 → 92–97%, 2478 → 92–96% except 8192:1 outliers. **Note**: job `9203478` allocated 4096 but only 7432/12288 servers on 2478 nodes healthy within 5400s — first large table labels allocated nodes, second table relabels to healthy.

Full tables, notes 1–6, and 1024-output / Llama-405B appendix: **[`docs/scaling_results.md`](docs/scaling_results.md)**.

## Repository layout

```
run_fom.sh                  # driver: serve/wait/client via mpiexec
run_fom_bench*.sh           # legacy single/multi-node predecessors
infr-bench.py               # compute_fom() (P_a, sliding window)
make_fom_table.py           # summary_*.csv → markdown table
results-fom/job_<id>/       # per-job: vllm-serve*.log, n*_isl*_osl*_c*/summary_*.csv
LLM_Inference_FOM.pdf       # derivation
docs/                       # split docs (this refactor)
review/ai-benchmark-review.html
```

## Citation / provenance

`gpt-oss-120b` Apache-2.0, vLLM XPU build from `frameworks/2026.1.0`. PBS jobs `9153482` (256), `9188573` (512), `9188574` (1024), `9203477` (2048), `9203478` (4096→2478) are the TP=4 sources; `9069203` for TP=8 256-node.
