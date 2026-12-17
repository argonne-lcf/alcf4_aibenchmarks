# Aurora Qwen3-8B modern benchmark — 2026-12-17

## Result

`qwen3_8b_2k_flex_mb2` completed the 20-step Aurora benchmark with exit 0.
This is the first completed Aurora training run for the modern recipe. It is
a smoke/benchmark result on the local C4 test corpus, not a convergence or
production-data result.

The throughput-leading Aurora config is now `qwen3_8b_2k_flex_mb4`:

| Config | Job | Mean tps/GPU (steps 2–20) | Median tps/GPU | TFLOP/s/GPU | MFU | Valid steps | Peak memory |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen3_8b_2k_flex_mb2` | `9223629` | 1,423.8 | 1,426.0 | 65.67 | 22.02% | 19/19 | 33.16 GiB (51.83%) |
| **`qwen3_8b_2k_flex_mb4`** | **`9224241`** | **1,780.4** | **1,794.0** | **68.04** | **22.82%** | **18/19** | **46.04 GiB (71.96%)** |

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
| `mb4` | `9224241` | **1,780.4** | **68.04** | **22.82%** | **46.04 GiB** | **throughput leader, +25.0%** |

BF16 gradient reduction is the best memory/throughput tradeoff so far:
it improves both metrics over the mb2 baseline. `reshard_after_forward=never`
is faster still but costs 14.55 GiB more than the baseline; use it when
throughput matters more than capacity. Microbatch 4 remains the throughput
leader at the cost of 46.04 GiB.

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
| mb1, default remat (Sunspot reference) | `12488082` | 1,093.9 | 50.53 | 16.95% | 26.31 GiB |

No-remat is **not a speedup** at mb1 and does not reproduce the profiler's
implied opportunity; it uses more memory for the same throughput. A
same-machine default-remat mb1 control (`9224877`) is queued to separate the
cross-machine comparison from the remat effect. Treat the trace's idle-time
attribution as diagnostic only until an unprofiled A/B confirms it.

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