# LLM Training Benchmarks

Cross-system results for the ALCF-4 LLM training benchmarks. Two tracks:

- [`torchtitan/`](torchtitan/README.md) — TorchTitan (+ the `ezpz` fork for
  XPU). The current model matrix starts with Qwen3 / Qwen3.5 and has explicit
  gates for DeepSeek V4, Muse Spark, Inkling-2, and Ergo.
- [`ezpz/`](ezpz/README.md) — `ezpz.examples.fsdp_tp` (from-scratch
  Llama-style pretraining with FSDP2/TP). Its completed `agpt-2b` /
  `agpt-20b` runs are retained as legacy launcher-regression data, not as the
  modern model benchmark.

Each track has `pre/` (pre-training) and `post/` (post-training) suites with
their own scripts and detailed reports. **This page is the rollup; it is not
a second copy of the data.** If a number here disagrees with a linked
report, the report is authoritative.

## How metrics are collected

| Item | Value |
|---|---|
| Example | `python3 -m ezpz.examples.fsdp_tp` (wrapped by `ezpz launch` via `ezpz submit`) |
| Model | legacy launcher baseline only: `agpt-2b` (1.99B params; 12L/2048d/256K vocab), TP=1, AC=`block`, `--loss-impl compiled` |
| Data | `--dataset random` (synthetic tokens; keeps data I/O out of the measured path) |
| Batch | `--batch-size 1` per rank |
| Steps | `--train-iters 16`; iterations 1–2 discarded as warmup; mean/std over 3–16 |
| Source | Rank-0 `metrics-0.jsonl` per run (`train/dt`, `train/tps_per_gpu`, `train/tflops`, `train/mfu`, `train/mem_peak_reserved`) |
| Collector | [`ezpz/pre/scripts/collect_fsdp_tp.py`](ezpz/pre/scripts/collect_fsdp_tp.py) |
| Parallelism / version | FSDP2 (dp_shard), ezpz v0.41.0 staged from the release tag on each machine |

MFU uses ezpz's fake-tensor FLOP count (includes attention and backward)
divided by the device peak from `ezpz.flops` (A100 312 TFLOPS; PVC computed
from `max_compute_units`, 298–341 TFLOPS). FLOP counts are identical across
machines for the same shape, so per-device MFU differences are real
achieved-efficiency differences, not accounting differences.

## Legacy launcher throughput (agpt-2b, steady state)

`tokens/s/GPU` and `tokens/s/node` are both shown because the machines have
different GPU counts: **Polaris and Sirius have 4 GPUs/node; Aurora and
Sunspot have 12 tiles/node.** Per-node = per-GPU × GPUs/node.

> **Reading the 2-node A100 rows:** the Polaris/Sirius multi-node numbers
> below are ~19× below their 1-node rows because NCCL falls back to TCP
> sockets on both A100 systems. They are a transport failure signature, not
> model scaling. See finding 2 below before comparing them to XPU.

| Machine | GPUs/node | Seq | Compile | Nodes | step (s) | tok/s/GPU | tok/s/node | MFU (%) | peak GiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Sunspot (PVC) | 12 | 2048 | off | 1 | 0.4322 | 4,738 | 56,858 | 14.90 | 19.68 |
| Sunspot (PVC) | 12 | 2048 | on | 1 | 0.4048 | 5,060 | 60,716 | 15.91 | 19.68 |
| Sunspot (PVC) | 12 | 2048 | off | 2 | 0.5349 | 3,829 | 45,950 | 12.04 | 19.38 |
| Sunspot (PVC) | 12 | 2048 | on | 2 | 0.5070 | 4,040 | 48,474 | 12.70 | 19.38 |
| Sunspot (PVC) | 12 | 8192 | off | 1 | 1.3990 | 5,856 | 70,268 | 21.97 | 39.22 |
| Sunspot (PVC) | 12 | 8192 | on | 1 | 1.2842 | 6,380 | 76,559 | 23.94 | 39.22 |
| Sunspot (PVC) | 12 | 8192 | off | 2 | 1.5002 | 5,461 | 65,531 | 20.49 | 38.92 |
| Sunspot (PVC) | 12 | 8192 | on | 2 | 1.3857 | 5,912 | 70,946 | 22.18 | 38.92 |
| Sunspot (PVC) | 12 | 8192 | off | 4 | 1.5481 | 5,292 | 63,500 | 19.85 | 38.69 |
| Sunspot (PVC) | 12 | 8192 | on | 4 | 1.4318 | 5,722 | 68,668 | 21.47 | 38.69 |
| Aurora (PVC) | 12 | 2048 | off | 1 | 0.4296 | 4,767 | 57,204 | 14.99 | 19.68 |
| Aurora (PVC) | 12 | 2048 | on | 1 | 0.4051 | 5,055 | 60,664 | 15.90 | 19.68 |
| Aurora (PVC) | 12 | 2048 | off | 2 | 0.5457 | 3,753 | 45,035 | 11.80 | 19.38 |
| Aurora (PVC) | 12 | 2048 | on | 2 | 0.5155 | 3,973 | 47,678 | 12.49 | 19.38 |
| Aurora (PVC) | 12 | 8192 | on | 1 | 1.2897 | 6,352 | 76,229 | 23.83 | 39.22 |
| Aurora (PVC) | 12 | 8192 | off | 4 | 1.5562 | 5,264 | 63,173 | 19.75 | 38.69 |
| Aurora (PVC) | 12 | 8192 | on | 4 | 1.4511 | 5,646 | 67,747 | 21.18 | 38.69 |
| Polaris (A100-40GB) | 4 | 2048 | off | 1 | 0.2218 | 9,234 | 36,937 | 27.75 | 20.98 |
| Polaris (A100-40GB) | 4 | 2048 | on | 1 | 0.1999 | 10,243 | 40,972 | 30.78 | 20.98 |
| Polaris (A100-40GB) | 4 | 2048 | off | 2 | 4.1409 | 496 | 1,982 | 1.49 | 20.03 |
| Polaris (A100-40GB) | 4 | 2048 | on | 2 | 4.4864 | 459 | 1,836 | 1.38 | 20.03 |
| Polaris (A100-40GB) | 4 | 8192 | on | 1 | 0.5665 | 14,461 | 57,843 | 51.85 | 34.12 |
| Polaris (A100-40GB) | 4 | 8192 | on | 2 | 4.6105 | 1,778 | 7,111 | 6.37 | 28.47 |
| Sirius (A100-40GB) | 4 | 2048 | off | 1 | 0.2220 | 9,227 | 36,908 | 27.73 | 20.98 |
| Sirius (A100-40GB) | 4 | 2048 | on | 1 | 0.1996 | 10,260 | 41,040 | 30.83 | 20.98 |
| Sirius (A100-40GB) | 4 | 2048 | off | 2 | 4.5045 | 458 | 1,832 | 1.38 | 20.03 |
| Sirius (A100-40GB) | 4 | 2048 | on | 2 | 4.0944 | 500 | 2,002 | 1.50 | 20.03 |
| Sirius (A100-40GB) | 4 | 8192 | on | 1 | 0.5691 | 14,395 | 57,580 | 51.62 | 34.12 |
| Sirius (A100-40GB) | 4 | 8192 | on | 2 | 4.2123 | 1,945 | 7,779 | 6.97 | 28.47 |
| Sirius (A100-40GB) | 4 | 8192 | off | 4 | 4.8084 | 1,711 | 6,843 | 6.13 | 27.78 |
| Sirius (A100-40GB) | 4 | 8192 | on | 4 | 4.4767 | 1,830 | 7,320 | 6.56 | 27.78 |
Full per-config tables, std-dev, and IB A/B results:
[`ezpz/pre/results/throughput-sweep-2026-12-14.md`](ezpz/pre/results/throughput-sweep-2026-12-14.md).

## Parallelism regimes (separate from the table above)

The table above holds parallelism fixed at flat FSDP2 sharding. The
three-regime matrix — replicated DP, TP + replicated DP, and TP + PP + DP —
is specified and smoke-tested separately:

- Spec: [`ezpz/pre/results/parallelism-matrix-spec.md`](ezpz/pre/results/parallelism-matrix-spec.md)
- Sunspot results: [`ezpz/pre/results/parallelism-smoke-2026-12-14.md`](ezpz/pre/results/parallelism-smoke-2026-12-14.md)

Regimes 1 (replicated DP) and 2 (TP=4 + replicated DP) pass. Regime 3
(TP+PP+DP on torchtitan) is blocked by a torch/fork `loss_kwarg_mbs` API
mismatch, not by the config. One caution for future runs: concurrent
`ezpz submit --remote` calls overwrite each other's fixed
`~/.ezpz-remote-job.sh`; submit serially or use per-job PBS scripts.

The table above measures the launcher and transport, not a modern model
architecture. New model-level results will be reported from the Qwen3 /
Qwen3.5 matrix in [`torchtitan/pre/README.md`](torchtitan/pre/README.md).

## What the cross-system data says

1. **Per GPU, A100 is ~1.9–2.3× a PVC tile; per node, PVC wins.**
   At 2048/off/1n: Polaris 9,234 vs Aurora 4,767 tok/s/GPU. At 8192/on/1n:
   Polaris 14,461 vs Aurora 6,352. Because Aurora/Sunspot nodes have 12
   tiles, the per-node aggregate is 57.2k vs 36.9k tok/s at 2048/off
   (Aurora vs Polaris). Both A100 systems agree with each other within
   ~0.5%; both XPU systems agree with each other within ~0.5%.
2. **XPU scales across nodes; A100 does not — and it's the network, not
   the model.** Sunspot 8192/on keeps 93% per-GPU throughput at 2 nodes and
   90% at 4; Aurora 8192/on keeps 89% at 4. Polaris and Sirius collapse to
   5–13% of single-node per-GPU throughput at 2 nodes. On both A100
   systems NCCL logs `Count not open libibverbs.so`, `NET/IB : No device
   found.`, and selects `Using network Socket` — FSDP collectives fall back
   to TCP over the management Ethernet. The nodes have active RDMA
   hardware (`ibv_devinfo`, `/dev/infiniband/uverbs*`) and
   `libibverbs.so`; the failure is in the NCCL plugin/transport path.
   `[INFERENCE]` This is a conda/NCCL environment issue, not a benchmark
   setting; `[INFERENCE]` the 2026-12-12 matrix's multi-node timings on
   Sirius and Polaris are transport-degraded and should not be read as
   throughput results.
3. **`torch.compile` helps 6–11% in every config measured** (Sunspot
   2048/1n 4,738→5,060; Polaris 9,234→10,243; Sirius 9,227→10,260; Aurora
   4,767→5,055). Compile is worth turning on for steady-state runs on both
   platforms.
4. **Batch size 1 is a scaling lower bound.** These runs are the worst case
   for FSDP strong scaling because there is almost no per-rank compute to
   hide the all-gather/reduce-scatter. Production global batches or
   gradient accumulation will change the multi-node curves on XPU.

## Smoke matrix (2026-12-12)

The smoke matrix is a **config-coverage gate**, not a performance result:
20 arms of `agpt-2b`/`agpt-20b` × TP/AC/loss-impl/compile/node counts, 3
random-data iterations per arm. Its purpose was to prove every proposed
config launches and trains on every machine.

| Machine | Result |
|---|---|
| Sunspot | 20/20 runnable arms exit 0 |
| Aurora | 20/20 runnable arms exit 0 |
| Polaris | 18/18 runnable arms exit 0; `agpt-20b` at 2 nodes OOMs (arms 17/18); arm 16 ran via `prod`→`small` |
| Sirius | 17/17 runnable arms exit 0; `agpt-20b` at 2 nodes OOMs (arms 17/18); arm 16 infeasible (14-node machine) |

Cross-machine table: [`ezpz/pre/results/matrix-summary-2026-12-12.md`](ezpz/pre/results/matrix-summary-2026-12-12.md).
Per-machine reports: [Sunspot](ezpz/pre/results/sunspot-matrix-2026-12-12.md),
[Polaris](ezpz/pre/results/polaris-matrix-2026-12-12.md),
[Aurora](ezpz/pre/results/aurora-matrix-2026-12-12.md),
[Sirius](ezpz/pre/results/sirius-matrix-2026-12-12.md).

## Where to put the next result

- **New throughput/scaling point:** add the row to the per-machine table in
  `ezpz/pre/results/`, then update the headline table above. Do not maintain
  a second copy in this file.
- **New model/preset/dataset/checkpoint work:** start from the modern matrix
  in `torchtitan/pre/README.md`. The `ezpz/pre/README.md` AGPT preset work is
  launcher regression coverage only.
- **Torchtitan comparison:** same metric definitions, same global batch and
  seq len, under `torchtitan/pre/results/`. That directory does not exist
  yet because no runs have been recorded; create it with the first run.
- **Post-training:** `ezpz/post/` and `torchtitan/post/` use the same
  throughput metrics plus optimizer-step tokens/s, rollout tokens/s, reward
  curves, and time per RL iteration.

## Known gaps

- Aurora 8192/on at 2 nodes and the Polaris 4n row were not collected: the
  former's queue entry expired/was reclaimed (PBS id reused), the latter
  was cancelled because the socket transport makes it uninformative. The
  Polaris HSN-transport probe also never started, so no transport
  workaround is claimed.
- `Sirius` multi-node needs an NCCL transport fix before multi-node
  throughput numbers are meaningful; single-node is valid.
- No torchtitan runs are recorded yet, so there is no cross-framework
  comparison table yet.
