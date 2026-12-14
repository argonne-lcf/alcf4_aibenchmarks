# TorchTitan Benchmarks

Benchmarks built on [TorchTitan](https://github.com/pytorch/torchtitan) using
the `saforem2/torchtitan` fork (XPU/Aurora support, modern Qwen/DeepSeek/Muse
recipes, `torchtitan_recipes/`, `torchtitan/experiments/ezpz/`). The active
pre-training matrix is Qwen3/Qwen3.5 first; AuroraGPT configs are retained as
legacy production/regression coverage.

- [`pre/`](pre/README.md) — pre-training benchmarks
- [`post/`](post/README.md) — post-training: SFT, RL (GRPO), DPO (planned)

## Common setup

The fork is expected at `~/projects/saforem2/torchtitan` (or wherever it is
checked out on the target system). On Aurora/Sunspot, use the experiment venv
(e.g. `/flare/AuroraGPT/.../venvs/...`) rather than a fresh install. General
invocation:

```bash
cd $TORCHTITAN_FORK
NGPU=$((12 * $NNODES)) MODULE=<module> CONFIG=<config> ./run_train.sh
```

XPU caveats from production use:

- Invoke the launcher from the active experiment venv (`"$V/bin/ezpz" launch
  --nproc N --ppn P -- ...`), not a guessed path and not bare `mpiexec`.
- Some Aurora framework builds ship a `torch_remat` incompatible with the
  installed torch; AuroraGPT configs that need activation checkpointing pin
  `activation_checkpoint_mode="none"` until the framework is fixed.
- FSDP needs hidden dims divisible by the DP sharding width; the
  `*_dp12` AuroraGPT flavors exist for this reason (Aurora, 12 tiles/node).

See [`../README.md`](../../README.md) for shared metric definitions and reporting
conventions.
