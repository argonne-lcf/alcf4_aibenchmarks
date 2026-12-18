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
- Framework: torchtitan fork `fix/ezpz-rl-passconfig`; benchmark recipes
  through `732068897`; attention/probe changes through `a5fb09519`;
  torch `2.16.0.dev20261015+xpu`; ezpz `0.41.0`
- Launcher: `ezpz launch --nproc 12 --ppn 12 -- python3 -m
  torchtitan.experiments.ezpz.train`
- Model config: `torchtitan_recipes.benchmarks.modern_pretrain`
- Sequence length: 2048; 20 steps; microbatch and activation remat are
  listed per row. The original smoke uses one sequence per DP rank.
- Data: local `tests/assets/c4_test`; tokenizer/config from `assets/hf/<repo>`
  (real Qwen tokenizer, no weights loaded)
- Precision: bf16 default.
- XPU attention: two model-valid paths are reported. The original control
  uses `XPUFullAttentionTransform`, which replaces `VarlenInnerAttention`
  with a metadata-masked SDPA adapter. The tuning recipes use upstream
  packed-document `FlexInnerAttention` (BlockMask), which is substantially
  faster on XPU. Both preserve document boundaries and sliding windows.
  `aten._flash_attention_forward` is not implemented for XPU in this torch.
  The first, invalid fallback used plain causal SDPA and was replaced.
- Accelerator graphs: **disabled**. XPU + oneCCL with `CCL_OP_SYNC=1` cannot
  capture collectives (`wait method cannot be used for an event associated
  with a command graph`).
- MFU peak assumption: 298.2 TFLOP/s/tile, as reported by the run.

## Results

Steady-state values are means over steps 2–20 (step 1 is warmup). The
15–20-step means are included to show stability. `tps` is per-GPU tokens/s
from torchtitan's metrics processor; aggregate = 12 × tps.

The metrics parser (`../scripts/parse_torchtitan_metrics.py`) reports both
mean and median tps. It excludes nonpositive throughputs and low outliers
beyond `max(3*MAD, 5% of median)`; every exclusion is named below. This
handles the occasional windowed-timer artifact without hiding raw data.

| Model / recipe | Parallelism; microbatch; remat | Steps 2–20 tps/GPU | Median tps/GPU | TFLOP/s/GPU | MFU | Steps 15–20 tps/GPU | Peak memory | Final loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B, `qwen3_0_6b_2k` | FSDP12; 2048; default | 2,802.5 | n/a | 10.87 | 3.65% | 2,804.5 | 13.46 GiB (21.03%) | 8.12308 |
| Qwen3-8B, `qwen3_8b_2k` (SDPA control) | FSDP12; 2048; default | 756.9 | n/a | 34.95 | 11.72% | 758.2 | 48.53 GiB (75.85%) | 8.22464 |
| Qwen3-8B, `qwen3_8b_2k_tp2` (SDPA control) | TP=2 + FSDP6; 2048; default | 523.6 | n/a | 24.21 | 8.12% | 525.2 | 31.21 GiB (48.77%) | 9.12137 |
| Qwen3-8B, `qwen3_8b_2k_flex_tp2` | TP=2 + FSDP6; 2048; default | 649.5 | 647.0 | 30.04 | 10.07% | 647.3 | 19.24 GiB (30.08%) | 8.42004 |
| Qwen3-8B, `qwen3_8b_2k_flex` | FSDP12; 2048; default | 1,093.9 | 1,091.0 | 50.53 | 16.95% | 1,085.8 | 26.31 GiB (41.12%) | 8.89550 |
| Qwen3-8B, `qwen3_8b_2k_flex_fullremat` | FSDP12; 2048; full | 978.1 | 978.0 | 45.17 | 15.15% | 972.8 | 20.06 GiB (31.35%) | 8.29883 |
| **Qwen3-8B, `qwen3_8b_2k_flex_mb2`** | **FSDP12; 4096; default** | **1,493.8** | **1,494.0** | **68.89** | **23.10%** | **1,504.3** | **32.07 GiB (50.13%)** | **8.03436** |
| Qwen3-8B, `qwen3_8b_2k_flex_fullremat_mb2` | FSDP12; 4096; full | 1,293.6 | 1,292.0 | 59.64 | 20.00% | 1,301.0 | 20.74 GiB (32.41%) | 8.13159 |
| **Qwen3-8B, `qwen3_8b_2k_flex_mb4`** | **FSDP12; 8192; default** | **1,792.4** | **1,787.0** | **68.71** | **23.04%** | **1,794.5** | **44.71 GiB (69.87%)** | **8.26630** |

Exclusions: `qwen3_8b_2k_flex_fullremat` step 18 had nonpositive tps (-6).
`qwen3_8b_2k_flex_fullremat_mb2` steps 11 and 12 were low outliers (422 and
1,202 tps versus a 1,292 median); 17 of 19 samples remain in its mean. No
other tuning row had exclusions. The older 0.6B/TP=2 rows were computed
before the parser existed and retain their original means; all new rows use
the robust parser.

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

- **Recommended throughput config: `qwen3_8b_2k_flex_mb4`.**
  Packed-document FlexAttention with four 2K sequences per DP rank reaches
  about 21.5k tokens/s/node at 44.71 GiB. That is 20% higher throughput than
  microbatch 2 and 2.37x the original SDPA control (1,792.4 vs 756.9
  tps/GPU). Use `qwen3_8b_2k_flex_mb2` when memory headroom matters more:
  1,493.8 tps/GPU at 32.07 GiB.
- Packed Flex alone (microbatch 1) already improves throughput by 44% and
  cuts memory by 46% versus the SDPA control. Microbatch 2 recovers
  additional efficiency: 23.1% vs 16.95% MFU.
- Full remat is the memory-efficient alternative. At microbatch 2 it uses
  20.74 GiB (35% less than default remat) but costs about 13% throughput
  (1,293.6 vs 1,493.8 tps/GPU). At microbatch 1 it costs about 11% versus
  default remat (978.1 vs 1,093.9).
- Flex TP=2 is now measured (job `12488384`): 649.5 tps/GPU at 19.24 GiB.
  That is 24% faster than the metadata-masked SDPA TP=2 control (523.6) and
  uses 38% less memory, but it is 41% slower than Flex FSDP at the same
  microbatch (1,093.9) while saving 27% memory. TP=2 is a memory fallback
  for this small per-rank batch, not the throughput configuration. The
  comparison uses one sequence per DP rank in both cases.
- Microbatch 4 is the throughput leader: 1,792.4 tps/GPU at 44.71 GiB,
  another 20% over microbatch 2. It leaves about 19 GiB of headroom on a
  64 GiB tile; microbatch 2 is the safer lower-memory default for larger
  sequence lengths or less predictable production data. A microbatch-6
  recipe is config-validated only; its first run was intentionally stopped
  to keep the sweep focused, so no mb6 result is claimed.
- MFU is not a reliable cross-row comparison here. Torchtitan computes
  per-step FLOPs from packed-document positions, so the same microbatch can
  report 20.9–25.1% MFU across steps while throughput stays near 1.8k
  tokens/s. Compare tokens/s at fixed global batch first; use MFU only as a
  rough efficiency indicator.
- On the corrected SDPA path, TP=2 reduces memory (48.53 → 31.21 GiB) but
  costs about 31% throughput at this small batch. The Flex TP=2 run confirms
  the same direction: lower memory, lower throughput than FSDP at this small
  per-rank batch.
- The 0.6B row is a launcher/regression anchor only. The metadata-masked
  SDPA fallback remains useful as a portable correctness control, not as the
  performance path.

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
  Microbatch changes also change the global token batch per optimizer step,
  so final losses across rows are not convergence comparisons. The FLOP
  accounting varies with packed-document composition; do not over-interpret
  small MFU differences between rows.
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

- Corrected SDPA control: `12488028...` (0.6B),
  `12488034...` (8B FSDP), and `12488045...` (8B TP=2).
- Flex tuning: `12488082...` (Flex), `12488084...` (full remat),
  `12488089...` (microbatch 2), `12488090...` (full remat +
  microbatch 2), `12488092...` (microbatch 4), and `12488384...` (Flex
  TP=2). Full log names use the suffix
  `.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov.OU`.
- Muse Spark debug: `12488046.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov.OU`.
- Invalidated first-pass fallback: `12488001...`, `12488002...`,
  `12488006...` (full names use the same suffix).

Rank-0 JSONL logs are under `logs/torchtitan.experiments.ezpz.train/`.
