# ezpz Benchmarks

Benchmarks built on [`ezpz`](https://github.com/saforem2/ezpz) — the portable
distributed launcher / training runtime used for Aurora, Sunspot, Polaris and
Sirius.

- [`pre/`](pre/README.md) — pre-training / from-scratch training benchmarks
- [`post/`](post/README.md) — post-training: SFT, RL (GRPO/PPO), DPO

## Why a separate track from torchtitan?

ezpz is the layer that actually launches and supervises jobs on ALCF systems:
`ezpz launch` (in-job launcher), `ezpz submit` (PBS/SLURM submission),
`ezpz benchmark` (example sweep + markdown report), `ezpz tinker` (LoRA
training API with pluggable losses), and `ezpz.examples.fsdp_tp` (from-scratch
Llama-style pretraining with FSDP2/TP, including `agpt-2b` / `agpt-20b`
presets matching the AuroraGPT architecture).

The torchtitan track measures the *framework*; this track measures what runs
through ezpz on real ALCF allocations, including launch overhead, env setup,
checkpointing, and failure recovery.

## Common invocation

```bash
# Inside a PBS/SLURM allocation
ezpz launch --nproc 24 --ppn 12 -- python3 my_train.py

# From a login node — `ezpz submit` auto-wraps the command in `ezpz launch`
ezpz submit sunspot -N 2 -q workq -A <account> \
    -- python3 -m ezpz.examples.fsdp_tp --model agpt-2b
```

## Submission on ALCF systems

ALCF systems (Aurora, Sunspot, Polaris, Sirius) are PBS. Submit from a login
node with `ezpz submit <host> ...` (positional host or `--remote <host>`), and
always pass `--dry-run` first to inspect the generated script before anything
is queued. Things that bite:

- PBS does **not** forward your local environment to the job — knobs must be
  staged (e.g. a staged `xpu_job.env`) or passed as `ezpz submit` flags.
- If the job script uses `#PBS -o logs/`, the `logs/` directory must exist
  **before** submit — PBS opens the output file at submit time.

For the per-machine status matrix (2026-12-12 matrix against ezpz v0.41.0 on all four machines — see [pre/results/matrix-summary-2026-12-12.md](pre/results/matrix-summary-2026-12-12.md)), both `ezpz submit` modes, and the per-machine caveats (proxy, `qstat` location, debug-queue limits), see [pre/README.md — Submission notes (ezpz submit on ALCF)](pre/README.md#submission-notes-ezpz-submit-on-alcf).

`ezpz benchmark` runs a fixed set of built-in examples and emits a markdown
report (`outputs/benchmarks/<timestamp>/report.md`) with timings, env metadata
and logs — useful as a smoke/regression gate, not a substitute for the
model-scale benchmarks described here.

## Metrics

Same as [`../README.md`](../../README.md): tokens/s/GPU, MFU, peak memory, step
time. Additionally, for launch-path measurements: job startup overhead
(queue→first step), checkpoint save/load wall time, and restart success rate.
