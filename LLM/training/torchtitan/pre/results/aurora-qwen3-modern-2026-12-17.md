# Aurora Qwen3-8B modern benchmark — 2026-12-17

## Result

`qwen3_8b_2k_flex_mb2` completed the 20-step Aurora benchmark with exit 0.
This is the first completed Aurora training run for the modern recipe. It is
a smoke/benchmark result on the local C4 test corpus, not a convergence or
production-data result.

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

## Remaining limits

- One Aurora run; repeat before treating the 4.7% Sunspot gap as actionable.
- C4 test corpus and tokenizer-only assets; production throughput needs a
  fixed real token stream and the `qwen3_8b_2k_flex_mb4_c4` recipe.
- Torch 2.15 lacks `MixedPrecisionPolicy.param_dtype_override_fn`; the two
  `preserve_dtype_params` unit cases remain deselected for that separate
  existing limitation.