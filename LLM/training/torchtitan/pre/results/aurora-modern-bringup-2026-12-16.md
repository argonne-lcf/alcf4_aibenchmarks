# Aurora modern-model bring-up — 2026-12-16

## Scope

First attempt to run the modern Qwen3 benchmark recipe on Aurora. This is a
bring-up report, not a throughput result. No Aurora tokens/s claim is made.

- Machine: Aurora, 1 node × 12 Intel Data Center GPU Max 1550 tiles requested
- Account/queue: `AuroraGPT` / `debug`
- Fork staged at
  `/lus/flare/projects/datascience/foremans/torchtitan-modern-bench-2026-12-16`
  from `fix/ezpz-rl-passconfig` (recipes through `94ecf2623`)
- Launcher: `aurora_modern_pretrain.pbs` via
  `ezpz launch --nproc 12 --ppn 12`
- Recipe: `qwen3_8b_2k_flex_mb2` (packed-document Flex, two sequences per DP
  rank, seq 2048, 20 steps, default remat)
- Data: local `tests/assets/c4_test`; tokenizer/config from the staged
  `assets/hf/Qwen3-8B` (tokenizer/config only, no weights)
- Accelerator graphs: disabled by the recipe

## Staging

- `torchtitan_recipes/benchmarks/modern_pretrain.py` and
  `tests/assets/c4_test/data.json` are present in the staged fork.
- `assets/hf/Qwen3-8B` contains `config.json`, `generation_config.json`,
  `merges.txt`, `tokenizer.json`, `tokenizer_config.json`, and `vocab.json`.
  No `*.safetensors`, `*.bin`, `*.pt`, `*.pth`, or `*.ckpt` files are present.
- Validated Frameworks/venv setup:

  ```bash
  module load oneapi/release/2025.3.1 hdf5 pti-gpu frameworks/2025.3.1
  source /lus/flare/projects/datascience/foremans/projects/saforem2/torchtitan/venvs/aurora/torchtitan-aurora_frameworks-2025.3.1/bin/activate
  ```

  With the Frameworks module loaded, login-node torch imports as
  `2.10.0a0+git449b176`; `torch.xpu.device_count()` is 0 on the login node as
  expected. The first compute-node job must confirm 12 XPU devices.
- ezpz: `/lus/flare/projects/AuroraGPT/foremans/ezpz-src-v0.41.0` with
  `PYTHONPATH=/lus/flare/projects/AuroraGPT/foremans/ezpz-src-v0.41.0/src`.
  The long-lived `projects/saforem2/ezpz` checkout is v0.34.1 and is
  intentionally not used. The staged `bin/ezpz` shim provides the launcher.

## Job history

### `9219202` — failed at import, exit 1

The first job reached the compute node and launched 12 ranks, but failed
immediately:

```
ModuleNotFoundError: No module named 'grain'
```

The Frameworks venv
`.../torchtitan-aurora_frameworks-2025.3.1` does not include `grain`, which
`torchtitan/components/data/balancing.py` imports. This was a missing Python
dependency, not a model, attention, or XPU failure. The job's log is
`logs/9219202.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov.OU` in the
staged directory.

### `9219224` — canceled before starting; launcher shim fix

The torch-2.16 venv has no `python3` on the default PATH after activation in
the wrapper's `#!/bin/bash --login` context, so the env now installs a
`bin/python3` shim next to the existing `bin/ezpz` shim, both pointing at the
venv interpreter. `9219224` was canceled before it ran; the resubmission is
`9219240`.

### `9219240` — resubmitted with dependency and launcher fixes

`aurora_modern_env.sh` now selects
`/lus/flare/projects/AuroraGPT/foremans/venvs/xpu-torch216-sync-5a7a622f16`,
which has `grain 0.2.18` and `torch 2.16.0.dev20261015+xpu` (the same torch
family used for the Sunspot results). The Frameworks module remains loaded
for the XPU runtime libraries. Status at the time of writing: submitted;
awaiting a compute-node result. Update this section with the final exit
status and metrics before claiming any Aurora run.

## Next step

If `9219240` completes 20/20 steps, parse its log with
`pre/scripts/parse_torchtitan_metrics.py`, record tokens/s/GPU, MFU, memory,
and exclusions here, and compare only against the same-config Sunspot
`qwen3_8b_2k_flex_mb2` row (1,493.8 tps/GPU, 32.07 GiB). If it fails, record
the exact error and fix the environment before resubmitting.
