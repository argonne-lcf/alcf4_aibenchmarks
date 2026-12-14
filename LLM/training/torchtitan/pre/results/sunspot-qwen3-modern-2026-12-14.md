# Modern-model smoke — Sunspot, 2026-12-14

## Scope

Bring-up results for the modern-model matrix, replacing `agpt-2b` as the
headline architecture. These are **smoke / feasibility runs**, not production
throughput or convergence claims.

- Machine: Sunspot, 1 node × 12 Intel Data Center GPU Max 1550 tiles
- Job IDs: `12488028` (corrected Qwen3-0.6B), `12488034` (corrected
  Qwen3-8B FSDP), and `12488045` (corrected Qwen3-8B TP=2). The earlier
  `12488001` (Qwen3-0.6B), `12488002` (Qwen3-8B FSDP), and `12488006`
  (Qwen3-8B TP=2) runs used the first causal-only XPU fallback and are
  retained only as bring-up history; see the correction note below.
- Framework: torchtitan fork `fix/ezpz-rl-passconfig` plus the benchmark
  changes in this PR; torch `2.16.0.dev20261015+xpu`; ezpz `0.41.0`
- Launcher: `ezpz launch --nproc 12 --ppn 12 -- python3 -m
  torchtitan.experiments.ezpz.train`
- Model config: `torchtitan_recipes.benchmarks.modern_pretrain`
- Sequence length: 2048; microbatch: one sequence per DP rank; 20 steps
- Data: local `tests/assets/c4_test`; tokenizer/config from `assets/hf/<repo>`
  (real Qwen tokenizer, no weights loaded)
- Precision: bf16 default; activation remat `DefaultActivationRematConfig`
- XPU attention: `XPUFullAttentionTransform` replaces `VarlenInnerAttention`
  (including sliding-window variants) with the fork's SDPA adapter. The
  adapter builds a dense mask from `VarlenAttentionMetadata`, preserving
  packed-document boundaries and sliding windows while using
  OVERRIDEABLE/MATH SDPA. This is required because
  `aten._flash_attention_forward` is not implemented for XPU in this torch.
  The first version of this fallback used plain causal SDPA and was
  semantically wrong for packed documents; it has been replaced.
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
| Qwen3-0.6B (596.0M) | FSDP, dp_shard=12 | 2,802.5 | 10.87 | 3.65% | 2,804.5 | 3.68% | 13.46 GiB (21.03%) | 8.12308 |
| Qwen3-8B (8.191B) | FSDP, dp_shard=12 | 756.9 | 34.95 | 11.72% | 758.2 | 11.77% | 48.53 GiB (75.85%) | 8.22464 |
| Qwen3-8B (8.191B) | TP=2 + FSDP, dp_shard=6 | 523.6 | 24.21 | 8.12% | 525.2 | 8.17% | 31.21 GiB (48.77%) | 9.12137 |

Raw final-step values (20): 0.6B 2,805 tps / 10.93 TFLOP/s / 3.66% MFU;
8B FSDP 757 tps / 34.98 TFLOP/s / 11.73% MFU; 8B TP=2 524 tps / 24.40 /
8.18%.

### Correction to the earlier rows

The initial 0.6B (4,919.8 tps/GPU, 6.40% MFU), 8B FSDP (1,110.8 tps/GPU,
17.21% MFU), and 8B TP=2 (666.1 tps/GPU, 10.33% MFU) rows were measured with
a first-pass XPU fallback that used plain causal SDPA. That path did not
preserve packed-document boundaries, so it is **not** a valid model-semantics
baseline. It has been replaced by the metadata-masked SDPA described above,
with numerical tests against explicit per-document attention. Both corrected
8B rows are now included above.

## Interpretation

- Qwen3-8B FSDP is a valid modern-model baseline on the corrected path:
  about 9.1k tokens/s/node and 11.7% MFU at 2K sequence length, one sequence
  per rank. It is a starting point, not an optimized result.
- The corrected 0.6B row is a launcher/regression anchor only. The
  metadata-masked fallback is intentionally correctness-first and much slower
  than FlashAttention; it is not a competitive attention implementation yet.
- On the corrected path, TP=2 reduces peak memory (48.53 → 31.21 GiB) but
  costs about 31% throughput at this small batch. Larger microbatches and
  multi-node runs are needed before choosing a production regime.

## Checkpoint-free Muse Spark debug smoke

`muse_spark_debugmodel_512` uses the real Muse Spark debug architecture
(8 layers, alternating full and sliding-window attention, MoE) from random
initialization. It uses the test tokenizer/corpus and no checkpoint.

- Job `12488046`, 12 XPU tiles, TP=2 × FSDP=2 × DP-replicate=3, EP=2,
  seq 512, 20 steps, exit 0.
- Final step: loss 4.21217, 849 tokens/s/GPU, 0.45 GiB peak memory.
- Steps 2–20 mean: 678.1 tokens/s/GPU. The last five steps are faster
  (steps 15–20 mean 844.0), so this is not a stable throughput measurement.
- The reported tflops/MFU are 0.02/0.01% (steps 2–20) because the debug MoE
  path is not covered by the current FLOP accounting. Treat them as invalid
  for benchmarking, not as an efficiency result.
- The full 816B-A42B architecture is a separate multi-node problem. Weight
  gating blocks real-weight loading, not architecture-only random-init runs.

## Caveats

- No pretrained weights were loaded; initialization and loss values are a
  sanity check only. The 8B loss is not comparable to a real pretraining run.
- `tests/assets/c4_test` is a local 2,000-row corpus. It keeps the smoke
  offline and deterministic; it does not measure a production data pipeline.
- Qwen3.5 configs use the real `assets/hf/Qwen3.5-*` tokenizer paths in the
  recipes but have not been run on hardware yet. Qwen3-32B and Qwen3-30B-A3B
  are likewise config-validated only.
- DeepSeek V4, Inkling-2, and Ergo are not claimed as runnable here; see the
  model-matrix gates in `../README.md`.
- Muse Spark's gated 816B weights were not used. A separate checkpoint-free
  debug-architecture smoke is recorded below; that says nothing about 816B
  memory requirements or convergence.

## Logs

On Sunspot under
`/lus/tegu/projects/datascience/foremans/scratch/alcf4-bench/logs/`:

- Corrected: `12488028.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov.OU`
  (0.6B), `12488034.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov.OU` (8B
  FSDP), and `12488045.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov.OU`
  (8B TP=2).
- Muse Spark debug: `12488046.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov.OU`.
- Invalidated first-pass fallback: `12488001...`, `12488002...`,
  `12488006...` (full names use the same suffix).

Rank-0 JSONL logs are under `logs/torchtitan.experiments.ezpz.train/`.
