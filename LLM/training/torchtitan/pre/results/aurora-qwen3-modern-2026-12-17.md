# Aurora Qwen3-8B modern benchmark — 2026-12-17

## Result

`qwen3_8b_2k_flex_mb2` completed the 20-step Aurora benchmark with exit 0.
This is the first completed Aurora training run for the modern recipe. It is
a smoke/benchmark result on the local C4 test corpus, not a convergence or
production-data result.

Within the 2K Qwen3-8B recipe family, the throughput-leading Aurora config is
`qwen3_8b_2k_flex_mb4` with BF16 gradient reduction
(`--precision.reduce-dtype bfloat16`). This is not an overall throughput
record: the historical AGPT-2B shape reached 93.75 TFLOP/s/GPU and the
separate MDS `4096x10` shape reached 102.9-110.36 TFLOP/s/GPU:

| Config | Job | Mean tps/GPU (steps 2–20) | Median tps/GPU | TFLOP/s/GPU | MFU | Valid steps | Peak memory |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen3_8b_2k_flex_mb2` | `9223629` | 1,423.8 | 1,426.0 | 65.67 | 22.02% | 19/19 | 33.16 GiB (51.83%) |
| `qwen3_8b_2k_flex_mb4` | `9224241` | 1,780.4 | 1,794.0 | 68.04 | 22.82% | 18/19 | 46.04 GiB (71.96%) |
| **`qwen3_8b_2k_flex_mb4`, BF16 reduce** | **`9224945`** | **1,866.5** | **1,878.0** | **71.56** | **24.00%** | **19/19** | **42.26 GiB (66.05%)** |

The combined config is **30.9% faster than the original mb2 baseline**, 4.8%
faster than plain mb4, and uses 3.78 GiB less memory than plain mb4. All 19
measured steps were valid; final loss is 8.1184 and PBS exit status 0.
Use this exact override for the current best-known config:

```bash
qsub -v 'TAG=bf16-mb4,CONFIG=qwen3_8b_2k_flex_mb4,TRAIN_EXTRA_ARGS=--precision.reduce-dtype bfloat16' \
  aurora_xpu215_tune.pbs
```

Microbatch 4 is **25.0% faster than microbatch 2** and essentially matches
the same-config Sunspot result (1,792.4 tps/GPU, 68.71 TFLOP/s, 23.04% MFU,
44.71 GiB) at a 3.0% memory cost. The throughput gain is real, but MFU rises
only 0.8 points because the FLOP estimator counts non-padding positions while
the token counter counts configured token slots; changing microbatch changes
the packing and therefore the reported MFU denominator independently of
wall-clock efficiency. Use tokens/s/GPU and step time for same-machine tuning.

### Microbatch-2 same-config comparison

| Metric | Aurora | Sunspot reference |
|---|---:|---:|
| Job | `9223629` | `12488089` |
| Runtime | torch `2.15.0.dev20260915+xpu` | torch `2.16.0.dev20261015+xpu` |
| Parallelism / microbatch | FSDP12; 4096 tokens/DP rank | FSDP12; 4096 tokens/DP rank |
| Steps 2–20 mean tps/GPU | **1,423.8** | **1,493.8** |
| Steps 2–20 median tps/GPU | **1,426.0** | **1,494.0** |
| TFLOP/s/GPU | 65.67 | 68.89 |
| MFU | 22.02% | 23.10% |
| Steps 15–20 mean tps/GPU | 1,429.2 | 1,504.3 |
| Steps 15–20 median tps/GPU | 1,430.5 | not recorded |
| Peak memory | **33.16 GiB (51.83%)** | **32.07 GiB (50.13%)** |
| Final loss | 8.64666 | 8.03436 |
| Excluded samples | none | none for this recipe |

Aurora delivered **4.7% lower mean throughput** and **3.4% higher peak
memory** than the same-config Sunspot run. That is below the >5% regression
threshold and within the current run-to-run/noise budget, so it needs a repeat
before acting on it as a hardware/runtime regression. The torch versions and
runtime overlays differ; the comparison is not a controlled hardware study.

### Microbatch-4 result

`qwen3_8b_2k_flex_mb4` completed all 20 steps with exit 0. The robust parser
excluded step 10 (`tps: -1`, the windowed-timer artifact); the remaining 18
samples average 1,780.4 tps/GPU (median 1,794.0), 68.04 TFLOP/s, 22.82% MFU.
Steps 15–20 average 1,779.2 tps/GPU (median 1,797.0), 68.91 TFLOP/s, 23.11%
MFU; final-step loss is 8.01942.

The first step spent about 3 minutes in FlexAttention autotuning (31 choices)
and is excluded from steady-state metrics. Cache warm-up is part of every
fresh-shape run and should be reported separately from steady-state throughput.

## Configuration

- Machine: Aurora, 1 node × 12 Intel Data Center GPU Max 1550 tiles
- Account/queue: `AuroraGPT` / `debug`
- Recipe: `qwen3_8b_2k_flex_mb2` (packed-document Flex, two sequences per DP
  rank, seq 2048, 20 steps, default remat)
- Data: local `tests/assets/c4_test`; tokenizer/config from staged
  `assets/hf/Qwen3-8B` (tokenizer/config only, no weights)
- Runtime: `/lus/flare/projects/AuroraGPT/foremans/venvs/xpu-torch215`
  (`2.15.0.dev20260915+xpu`) plus the isolated `runtime-overlay-xpu215`
  (`spmd-types 0.3.1`, `renderers 0.2.0`, `einops`, `torch_remat`,
  `torch_checkpointing`)
- Fork: `fix/ezpz-rl-passconfig` with `cc550eb08` and `d8d8bc5f7`
- Launcher: `aurora_xpu215_benchmark.pbs` through
  `ezpz launch --nproc 12 --ppn 12`
- Accelerator graphs: disabled by the recipe
- MFU peak assumption: 298.2 TFLOP/s/tile, as reported by the run

## Metrics

Parsed from `logs/9223629.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov.OU`
with `pre/scripts/parse_torchtitan_metrics.py`:

```text
steps 2–20:  n=19, mean 1,423.79 tps/GPU, median 1,426.0,
             65.67 TFLOP/s/GPU, 22.02% MFU, 33.16 GiB (51.83%)
steps 15–20: n=6,  mean 1,429.17 tps/GPU, median 1,430.5,
             65.79 TFLOP/s/GPU, 22.06% MFU
exclusions:  none (no nonpositive tps, no low MAD outliers)
final step:  loss 8.64666, grad_norm 3.5380, 1,427 tps, 66.02 TFLOP/s,
             22.14% MFU
```

Step 1 is warmup and reported `tps: -25` (cold-start timer artifact); it is
excluded from the steady-state window. Steps 2–20 were finite and stable
(mean 1,423.8, median 1,426.0, std 17.0 tps/GPU).

## Gate history

The runtime and compatibility gates are documented in
`aurora-modern-bringup-2026-12-16.md`. Key commits:

- `cc550eb08` — torch-2.15 `manual_backward_finalization` fallback
- `d8d8bc5f7` — derive pending backward state from
  `unsharded_accumulated_grad` on torch 2.15
- `226437d` — Aurora torch 2.15 runtime/overlay and gate scripts
- `35afafb` — 20-step benchmark job and configurable rank wrapper

## Tuning results

The 20-step baseline is not a demonstrated hardware ceiling. The following
A/B jobs use the same 12-tile FSDP allocation and the same finite-loss and
exit-0 gates:

| Config | Job | Mean tps/GPU | TFLOP/s/GPU | MFU | Peak memory | Result |
|---|---|---:|---:|---:|---:|---|
| `mb2` (baseline) | `9223629` | 1,423.8 | 65.67 | 22.02% | 33.16 GiB | baseline |
| `mb2`, BF16 reduce | `9224384` | **1,512.3** | **69.74** | **23.39%** | **30.11 GiB** | **+6.2% tps, −9.2% memory** |
| `mb2`, reshard-never | `9224493` | **1,547.6** | **71.37** | **23.94%** | **47.71 GiB** | +8.7% tps, +43.7% memory |
| `mb4` | `9224241` | 1,780.4 | 68.04 | 22.82% | 46.04 GiB | +25.0% |
| **`mb4`, BF16 reduce** | **`9224945`** | **1,866.5** | **71.56** | **24.00%** | **42.26 GiB** | **2K Qwen3-8B leader, +30.9%** |

BF16 gradient reduction is the best memory/throughput tradeoff so far:
it improves both metrics over the mb2 baseline and, combined with mb4,
gives the highest throughput at lower memory than plain mb4.
`reshard_after_forward=never` improves the mb2 baseline by 8.7% but costs
14.55 GiB more; use it when throughput matters more than capacity.

### Long-sequence and historical-anchor comparison

The 2K result is not an overall throughput record. The historical AGPT-2B
anchor used a different model and recipe: seq 8192, local batch 2, no
activation remat, and per-block compilation. Its July 2026 record is
**93.75 TFLOP/s/tile**. A same-source/runtime rerun on Sunspot
(`12488678`, commit `4a72fa1bf`, torch `2.13.0a0+gitcf30153`) completed 20
steps with exit 0 and measured:

| Config | Job | Mean tps/GPU (steps 2-20) | TFLOP/s/GPU | MFU | Peak memory |
|---|---|---:|---:|---:|---:|
| Historical AGPT-2B anchor, July record | `6tc71of4` | ~8,380 | **93.75** | **31.44%** | not recorded here |
| Same anchor, Sunspot rerun | `12488678` | **7,839.0** | **87.70** | **29.41%** | **45.51 GiB (71.13%)** |
| Qwen3-8B, 2K, mb4, BF16 reduce | `9224945` | **1,866.5** | **71.56** | **24.00%** | **42.26 GiB (66.05%)** |
| Qwen3-8B, 8K, full remat, mb2 | `9226473` | **1,321.0** | **28.57** | **9.58%** | **27.96 GiB (43.70%)** |
| Qwen3-8B, 8K, full remat, mb2, block compile | `9226764` | **990.5** | **21.42** | **7.18%** | **27.96 GiB (43.70%)** |

The 8K Qwen3-8B block-compile variant is **25.0% slower** than its
non-block-compile 8K control (990.5 vs 1,321.0 tps/GPU), so it is not a
candidate for beating the AGPT-2B anchor. The separate MDS `4096x10`
shape reached 102.9-110.36 TFLOP/s/GPU; that is a different, wider/shallower
model and must not be compared as if it were standard AGPT-2B.

The Sunspot anchor rerun was the first launch on its node. The historical
record documents a cold-launch penalty: 88.00 TFLOP/s on the first launch,
then 92.6-95.1 on later launches in the same allocation. Treat this rerun as
consistent with that effect, not as a controlled hardware regression.

### Aurora AGPT-2B A/B

The current `agpt_2b_real` recipe was run on Aurora with the same seq 8192,
LBS 2, no-remat, per-block-compile contract as the historical anchor. Each
row is a 20-step job on `next-eval`; raw means all valid steps 2-20, while the
filtered column applies the parser's low-outlier rule. `bf16red` is
`--precision.reduce-dtype bfloat16`; `reshard-never` is
`--parallelism.fsdp-reshard-after-forward never`.

| Aurora config | Job | Raw TFLOP/s/GPU | Filtered TFLOP/s/GPU | Filtered tps/GPU | MFU | Peak memory |
|---|---|---:|---:|---:|---:|---:|
| baseline | `9227026` | 73.20 | 76.74 | 7,689.5 | 25.74% | 47.92 GiB |
| baseline repeat | `9227031` | 77.56 | 77.56 | 7,771.8 | 26.01% | 47.92 GiB |
| BF16 reduce | `9227027` | 77.37 | 77.37 | 7,752.6 | 25.95% | 48.01 GiB |
| **reshard-never** | **`9227028`** | **80.99** | **80.99** | **8,114.9** | **27.16%** | **55.20 GiB** |
| BF16 reduce + reshard-never | `9227030` | 79.78 | 79.78 | 7,993.8 | 26.75% | 55.28 GiB |
| max-autotune block compile | `9227032` | 78.39 | 78.39 | 7,854.3 | 26.29% | 47.92 GiB |
| no block compile | `9227029` | 72.26 | 72.97 | 7,311.3 | 24.47% | 52.33 GiB |

`reshard_after_forward=never` is the best current Aurora variant, **9.6%
above the raw baseline** and **5.5% above the filtered baseline**, at a
7.28 GiB memory cost. Max-autotune is within run-to-run noise of the
baseline. Removing block compilation is neutral to slightly negative, not
the primary gap.

The 4-node run (`9227033`) completed 20 steps with exit 0 and is
substantially slower per GPU: 26.65 TFLOP/s/GPU at 2,670.7 tps/GPU over
steps 2-20 (26.60 TFLOP/s/GPU over the 18 valid steps after the timer
artifact at step 2). That is a scaling problem, not a better throughput
configuration. The 8-node (`9227034`) and 50-node (`9227070`) runs are
reported below.

The next Aurora A/B set targets the documented path from ~80 to ~95
TFLOP/s/GPU on this model family:

| Config | Job | TFLOP/s/GPU | tps/GPU | MFU | Peak memory |
|---|---|---:|---:|---:|---:|
| block-causal attention (4 chunks) | `9227305` | **84.91** | 8,507.5 | 28.47% | 49.28 GiB |
| **block-causal + reshard-never** | **`9227306`** | **86.94** | **8,711.3** | **29.16%** | **56.55 GiB** |
| **block-causal + BF16 reduce + reshard-never** | **`9227307`** | **91.29** | **9,146.7** | **30.61%** | **56.63 GiB** |
| block-causal + max-autotune block compile | `9227308` | 87.51 | 8,768.2 | 29.35% | 49.28 GiB |
| `agpt_2b_flex_attn` smoke | `9227233` | passed (1 step) | n/a | n/a | 25.09 GiB |
| `agpt_2b_flex_attn` 20-step | `9227325` | 39.33 | 3,940.9 | 13.19% | 32.91 GiB |

The best Aurora config is **block-causal + BF16 reduce + reshard-never at
91.29 TFLOP/s/GPU**: 24.7% above the raw 73.20 baseline and only **2.6%
below** the July 93.75 record. Block-causal attention is the main lever
(84.91 alone); reshard-never adds 2.4%, and BF16 reduction adds another
5.0% on top. Max-autotune does not help beyond the block-causal baseline.
`agpt_2b_flex_attn` is much slower (39.33) and is not the answer on this
stack.

The 50-node run (`9227070`) reached training but was terminated before
step 1 completed (exit 143; no throughput metrics). The 4-node (26.65) and
8-node (10.14) runs show that multi-node scaling is a separate, unsolved
problem for this config.

The historical Sunspot record reports block-causal attention at 88.17
TFLOP/s/GPU on AGPT-2B (10.5% over its same-job control), so this is the
most credible next lever. It is opt-in because the documented gradient A/B
found different single-batch gradients from the default path, with loss
within seed spread over 400 updates.

The next A/B set is a repeat of mb4 + BF16 reduce, mb6 + BF16 reduce, and
mb4 + `reshard_after_forward=never`. The mb6 variant is already defined in
the recipe; both are launched through the same parameterized job with the
appropriate `TRAIN_EXTRA_ARGS`. Do not claim either result until its 20-step
run completes and passes the parser gate.

### Profiler diagnostic

`qwen3_8b_2k_flex_mb2_profile` (job `9224289`) completed and wrote
`outputs/profile-mb2/profiling/traces/iteration_5/rank0_trace.json.gz`.
One rank-0 step (not a timing result) showed:

```text
span:       7.58 s
busy:       2.17 s (28.7%)
idle:       5.41 s (71.3%)
GEMM:       0.91 s
comm:       0.47 s
attention:  ~0.19 s (fwd+bwd)
recompute triggers: 36
large gaps: 35 gaps of 100–200 ms, 4.81 s total
```

The 36 recompute triggers match the 36 transformer blocks, and the large
gaps align with them. This identifies a hypothesis—per-block activation-remat
replay/launch overhead—not a proven recoverable 71% of wall time. The trace
is profiler-inflated and must not be compared directly with the unprofiled
20-step timings.

The first no-remat experiment does not confirm that hypothesis:

| Config | Job | Mean tps/GPU | TFLOP/s/GPU | MFU | Peak memory |
|---|---|---:|---:|---:|---:|
| mb1, no remat | `9224680` | 1,091.2 | 50.39 | 16.90% | 30.73 GiB |
| mb1, default remat (Aurora control) | `9224877` | 1,060.1 | 48.96 | 16.42% | 27.47 GiB |
| mb1, default remat (Sunspot reference) | `12488082` | 1,093.9 | 50.53 | 16.95% | 26.31 GiB |

No-remat is **not a meaningful speedup** at mb1 (2.9% over the Aurora
control, within the current run-to-run/noise budget) and costs 3.26 GiB
more memory. It does not reproduce the profiler's implied opportunity.
The default-remat control completed after the first no-remat run, so the
comparison is same-machine, same-runtime. Treat the trace's idle-time
attribution as diagnostic only: the unprofiled A/B does not confirm a
remat problem.

Use `aurora_xpu215_tune.pbs` with `TAG`, `CONFIG`, and whitespace-separated
`TRAIN_EXTRA_ARGS` for these A/B jobs. The timed recipes keep accelerator
graphs disabled because oneCCL collectives cannot currently be captured with
the required `CCL_OP_SYNC=1` setting.

The first no-remat recipes exposed a config-construction bug: passing
`activation_remat=None` was normalized to `DefaultActivationRematConfig`.
The recipe now has an explicit `use_default_remat=False` path and tests
assert that no-remat stays disabled while the default recipes remain
unchanged. Do not cite no-remat jobs submitted before that fix.

## Remaining limits

- Microbatch 4 has one completed Aurora run; repeat before treating small
  differences as actionable.
- C4 test corpus and tokenizer-only assets; production throughput needs a
  fixed real token stream and the `qwen3_8b_2k_flex_mb4_c4` recipe.
- Torch 2.15 lacks `MixedPrecisionPolicy.param_dtype_override_fn`; the two
  `preserve_dtype_params` unit cases remain deselected for that separate
  existing limitation.
### Multi-node scaling root cause and HSDP fix

The original 4/8-node runs used global FSDP (`dp_shard=48/96`,
`dp_replicate=1`) and the 50-node run used `dp_shard=600`. Those runs did
not use the later 91.29 TFLOP/s block-causal/BF16/reshard-never recipe.
Repeating the 91.29 recipe at 2 nodes with global FSDP (`dp_shard=24`,
`dp_replicate=1`, job `9227638`) reproduced the 50-node failure:
`UR_RESULT_ERROR_OUT_OF_RESOURCES` in `_all_gather_copy_in_cuda` /
`torch._foreach_copy_` on ranks spread across both nodes, followed by
SIGTERM/exit 143 before a complete step. This is a global-FSDP fan-out
failure, not evidence that 50-node Aurora jobs cannot run.

The fix is node-local sharding with cross-node replication (HSDP):
`dp_shard=12`, `dp_replicate=NNODES`, one shard group per node. The same
2-node recipe then completes 20 steps with exit 0.

| 2-node config | Job | Raw TFLOP/s/GPU | Filtered TFLOP/s/GPU | Filtered tps/GPU | MFU | Peak memory |
|---|---|---:|---:|---:|---:|---:|
| global FSDP, sync | `9227638` | failed before step 1 | failed | failed | n/a | n/a |
| **HSDP 2x12, sync** | **`9227639`** | **81.93** | **82.21** | **8,237.6** | **27.57%** | **57.30 GiB** |
| HSDP 2x12, `CCL_OP_SYNC=0` | `9227697` | 64.88 | 65.33 | 6,545.6 | 21.91% | 57.30 GiB |

Synchronous oneCCL is materially better at this scale; async is 20.8% slower
than sync on the same HSDP topology. The sync HSDP result retains about
**90%** of the 1-node 91.29 TFLOP/s/GPU result per GPU. The prior 4-node
26.65 and 8-node 10.14 global-FSDP numbers are therefore not valid scaling
baselines for the tuned recipe.

| HSDP nodes | Job | Raw TFLOP/s/GPU | Filtered TFLOP/s/GPU | Filtered tps/GPU | MFU | Scaling vs 1 node |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `9227307` | 91.29 | 91.29 | 9,146.7 | 30.61% | 100% |
| 2 | `9227639` | 81.93 | 82.21 | 8,237.6 | 27.57% | 90.0% |
| 4 | `9227732` | 79.08 | 79.08 | 7,924.1 | 26.52% | 86.6% |
| 8 | `9227733` | 76.97 | 78.24 | 7,839.5 | 26.24% | 85.8% |
| 4, `CCL_OP_SYNC=0` | `9227734` | 34.92 | 34.92 | 3,498.5 | 11.71% | 38.3% |

HSDP scales cleanly through 8 nodes: the 8-node raw result is **7.6x the
old 8-node global-FSDP result** (76.97 vs 10.14 TFLOP/s/GPU) and retains
84.3% of the 1-node raw throughput per GPU. Async is not a useful escape
hatch: at 4 nodes it is 55.9% slower than sync. Keep `CCL_OP_SYNC=1`.
The 48-node (`9227836`) and 50-node (`9227745`) HSDP submissions were
withdrawn while still queued; neither started nor consumed an allocation.
Eight nodes is the largest verified HSDP result in this campaign.

### Frontier-model coverage on Aurora

**Muse Spark has only a random-init debug smoke; Inkling-2 Small has no
runnable implementation.** Neither is a real pretrained-model benchmark.

- `muse_spark_debugmodel_512` (job `9227768`, 1 node, 12 XPU tiles) ran 20
  steps with exit 0 on Aurora torch 2.15. Topology was TP=2, FSDP=2,
  DP-replicate=3, EP=2, seq 512, matching the earlier Sunspot smoke. Final
  step loss 4.26153, grad norm 1.282, 820 tokens/s/GPU, 0.45 GiB peak
  memory. Steps 2-20 raw mean was 817.9 tokens/s/GPU; the parser's
  low-outlier filtering excludes five windowed-timer artifacts (steps 2, 3,
  9, 10, 16) and gives the same 817.9 on the remaining 14 samples. This is
  an architecture-path smoke only: random initialization, test
  tokenizer/corpus, no gated 816B weights, and FLOP accounting that is
  effectively zero for the debug MoE path. Do not compare its throughput or
  MFU to production models.
- **Muse Spark 816B-A42B:** no real-weight Aurora/Sunspot run. The fork has
  native model/adapter code and `_fake` 64/256/512-GPU Dist-MoE recipes, but
  real execution needs the gated `meta-models/Muse-Spark-Open-816B-A42B`
  assets, checkpoint parity, and a Blackwell/Dist-MoE or validated PVC
  all-to-all path. The `_fake` recipes validate geometry/memory, not
  throughput.
- **Inkling-2 Small:** no TorchTitan model, adapter, tokenizer, recipe, or
  benchmark entry exists. The HF architecture is 48-layer multimodal MoE
  with NVFP4-native weights; there is no random-init debug path either.
  Running it requires an implementation + HF numerical-parity project
  first. Inkling-2 Mini likewise needs its looped/shared-weight semantics
  explicitly represented; do not substitute a generic MoE shape and call it
  Inkling.
