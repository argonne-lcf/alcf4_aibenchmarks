# Modern-model smoke — Sunspot, 2026-12-14

## Scope

Bring-up results for the modern-model matrix, replacing `agpt-2b` as the
headline architecture. These are **smoke / feasibility runs**, not production
throughput or convergence claims.

- Machine: Sunspot, 1 node × 12 Intel Data Center GPU Max 1550 tiles
- Job IDs: `12488001` (Qwen3-0.6B), `12488002` (Qwen3-8B FSDP), `12488006`
  (Qwen3-8B TP=2)
- Framework: torchtitan fork `fix/ezpz-rl-passconfig` plus the benchmark
  changes in this PR; torch `2.16.0.dev20261015+xpu`; ezpz `0.41.0`
- Launcher: `ezpz launch --nproc 12 --ppn 12 -- python3 -m
  torchtitan.experiments.ezpz.train`
- Model config: `torchtitan_recipes.benchmarks.modern_pretrain`
- Sequence length: 2048; microbatch: one sequence per DP rank; 20 steps
- Data: local `tests/assets/c4_test`; tokenizer/config from `assets/hf/<repo>`
  (real Qwen tokenizer, no weights loaded)
- Precision: bf16 default; activation remat `DefaultActivationRematConfig`
- XPU attention: `XPUFullAttentionTransform` replaces full-attention
  `VarlenInnerAttention` with the fork's `XPUScaledDotProductAttention`
  (OVERRIDEABLE/MATH SDPA). This is required because
  `aten._flash_attention_forward` is not implemented for XPU in this torch.
- Accelerator graphs: **disabled**. XPU + oneCCL with `CCL_OP_SYNC=1` cannot
  capture collectives (`wait method cannot be used for an event associated
  with a command graph`).
- MFU peak assumption: 298.2 TFLOP/s/tile, as reported by the run.

## Results

Steady-state values are means over steps 2–20 (step 1 is warmup). The
15–20-step means are included to show stability. `tps` is per-GPU tokens/s
from torchtitan's metrics processor; aggregate = 12 × tps.

| Model | Parallelism | Steps 2–20 tps/GPU | Steps 2–20 TFLOP/s/GPU | Steps 2–20 MFU | Steps 15–20 tps/GPU | Steps 15–20 MFU | Peak memory | Final loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B (596.0M) | FSDP, dp_shard=12 | 4,919.8 | 19.08 | 6.40% | 4,906.7 | 6.45% | 4.46 GiB (6.97%) | 8.14136 |
| Qwen3-8B (8.191B) | FSDP, dp_shard=12 | 1,110.8 | 51.31 | 17.21% | 1,113.2 | 17.28% | 26.42 GiB (41.29%) | 9.00497 |
| Qwen3-8B (8.191B) | TP=2 + FSDP, dp_shard=6 | 666.1 | 30.81 | 10.33% | 668.8 | 10.41% | 19.26 GiB (30.10%) | 8.46770 |

Raw final-step values (20): 0.6B 4,928 tps / 19.19 TFLOP/s / 6.44% MFU;
8B FSDP 1,113 tps / 51.46 / 17.26%; 8B TP=2 668 tps / 31.10 / 10.43%.

## Interpretation

- Qwen3-8B FSDP is the first useful modern-model baseline on Sunspot: about
  13.3k tokens/s/node and 17.2% MFU at 2K sequence length, batch one sequence
  per rank. It is a starting point, not an optimized result.
- TP=2 reduces peak memory (26.42 → 19.26 GiB) but costs about 40% throughput
  at this small batch. That is the expected TP trade-off at one sequence per
  rank; larger microbatches, sequence lengths, and multi-node runs are needed
  before choosing a production parallelism regime.
- The 0.6B row is a launcher/regression anchor only. It is not a useful
  efficiency target on 12 tiles.

## Caveats

- No pretrained weights were loaded; initialization and loss values are a
  sanity check only. The 8B loss is not comparable to a real pretraining run.
- `tests/assets/c4_test` is a local 2,000-row corpus. It keeps the smoke
  offline and deterministic; it does not measure a production data pipeline.
- Qwen3.5 configs use the real `assets/hf/Qwen3.5-*` tokenizer paths in the
  recipes but have not been run on hardware yet. Qwen3-32B and Qwen3-30B-A3B
  are likewise config-validated only.
- DeepSeek V4, Muse Spark, Inkling-2, and Ergo are not claimed as runnable
  here; see the model-matrix gates in `../README.md`.

## Logs

On Sunspot under
`/lus/tegu/projects/datascience/foremans/scratch/alcf4-bench/logs/`:

- `12488001.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov.OU`
- `12488002.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov.OU`
- `12488006.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov.OU`

Rank-0 JSONL logs are under `logs/torchtitan.experiments.ezpz.train/`.
