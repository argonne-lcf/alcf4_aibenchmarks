# LLM Benchmarks

New-generation LLM benchmarks for the ALCF-4 suite: LLM **training** (pre-training and
post-training, including RL) and **inference**, on current ALCF machines.

The legacy 2025 benchmarks (Megatron-DeepSpeed 1T pre-training, vLLM 405B
inference) were moved to [`2025/`](2025/) and are kept for reference. New work
goes here.

## Layout

```text
LLM/
  training/
    torchtitan/        # benchmarks built on TorchTitan (+ the ezpz fork for XPU)
      pre/             # pre-training
      post/            # post-training: SFT, RL (GRPO), DPO (planned)
    ezpz/              # benchmarks built on the ezpz launcher / runtime
      pre/             # pre-training
      post/            # post-training: SFT, RL (GRPO), DPO (planned)
  inference/           # inference benchmarks (scaffold, see file)
  2025/                # legacy 2025 benchmarks (unchanged)
```

## Machines

| Machine | Accelerator | Scheduler | Notes |
|---|---|---|---|
| Aurora | Intel Data Center GPU Max 1550 (XPU) | PBS | Primary XPU target; AuroraGPT production runs |
| Sunspot | Intel Data Center GPU Max 1550 (XPU) | PBS | Aurora bring-up / 2-node validation |
| Polaris | NVIDIA A100 (CUDA) | PBS | CUDA reference / cross-check |
| Sirius | NVIDIA A100-SXM4-40GB (CUDA) | PBS | CUDA at scale; used for AGPT-v2 4B/10B hedge runs |

Primary development forks/repos (not vendored here):

- `saforem2/torchtitan` — TorchTitan fork with Aurora/XPU support, `torchtitan_recipes/`
  (pretraining, SFT, RL), and `torchtitan/experiments/ezpz/` (AuroraGPT configs, RL/GRPO work).
- `saforem2/ezpz` — `ezpz launch` / `ezpz submit` launcher, `ezpz benchmark`, `ezpz tinker`
  (LoRA fine-tuning API), `ezpz.examples.fsdp_tp`.

## Common metrics

- **Throughput:** tokens/s/GPU (and aggregate tokens/s), measured over a steady-state
  window after warmup (compile + first iterations excluded).
- **Step time:** wall-clock per optimizer step.
- **MFU:** model FLOPs utilization. Training FOM is
  `6 * N_active * tokens / (peak_FLOPS * walltime)` for dense models; for MoE use
  active params and note the routing assumption. Peak FLOPS is device-specific
  (XPU vs A100 vs H100) — record the number used in the report.
- **Memory:** peak per-device memory (GiB).
- **Post-training additionally:** optimizer-step tokens/s, rollout tokens/s (RL),
  reward/accuracy curves, time per RL iteration (generation + training).
- **Time-to-solution** for fixed token budgets where relevant.

Report template: hardware, node count, parallelism (DP/TP/PP/CP/EP), batch sizes,
seq len, precision, commit SHA of the training repo, dataset, and the above
metrics. Follow the conventions in `2025/` and `../ViT/README.md` for FOM
reporting.

## Results rollup

[`training/README.md`](training/README.md) is the cross-system training results
index: metric definitions, the legacy agpt-2b steady-state launcher-throughput
table (with per-GPU and per-node numbers), and the smoke-matrix status. Start
there for measured numbers; the per-machine reports live under
`training/ezpz/pre/results/`. The modern model matrix lives in
`training/torchtitan/pre/`.

## Status

`training/ezpz/pre/` has completed runs: a 20-arm smoke/config-coverage matrix
on all four machines (2026-12-12) and a steady-state throughput/MFU sweep on
all four machines (2026-12-14), including a cross-system transport finding
(see the rollup). `training/torchtitan/pre/` now defines the modern model matrix and runnable
Qwen3/Qwen3.5 smoke recipes; its hardware results are still pending.
`training/ezpz/post/`, and `inference/` remain **scaffold only**. No torchtitan
or post-training runs are recorded yet.
