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
- Frameworks setup:

  ```bash
  module load oneapi/release/2025.3.1 hdf5 pti-gpu frameworks/2025.3.1
  source /lus/flare/projects/datascience/foremans/projects/saforem2/torchtitan/venvs/aurora/torchtitan-aurora_frameworks-2025.3.1/bin/activate
  ```

  With the Frameworks module loaded, login-node torch imports as
  `2.10.0a0+git449b176`; `torch.xpu.device_count()` is 0 on the login node as
  expected. The compute-node job must confirm 12 XPU devices.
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

### `9219240` — SYCL runtime mismatch, exit 1

The torch-2.16 venv reached a compute node but failed before model import:

```
ImportError: .../libsycl.so.9: undefined symbol: urDeviceWaitExp,
version LIBUR_LOADER_0.12
```

That venv's bundled SYCL stack does not match Aurora's loaded unified runtime.
It is not a usable torch on Aurora compute nodes in this environment. The
Frameworks venv does have a working Aurora torch (`2.10.0a0+git449b176`), but
it lacks `grain`.

### `9219283` — Frameworks torch + minimal grain shim

`aurora_modern_env.sh` now keeps the Frameworks venv's torch 2.10 and exposes
only `grain`, `array_record`, `etils`, and a small `portpicker` shim through
`${MODERN_BENCH_ROOT}/pydeps`. It does **not** put the torch-2.16 venv's whole
site-packages on `PYTHONPATH`; doing that shadows Frameworks torch and
reproduces the SYCL failure. The `bin/python3` and `bin/ezpz` shims use the
Frameworks interpreter. Login-node validation succeeds:

```
torch 2.10.0a0+git449b176 grain 0.2.18 ezpz 0.41.0
torchtitan ok
```

Aurora therefore uses torch 2.10, not the torch 2.16 stack used for the
Sunspot results. Any Aurora-vs-Sunspot comparison must account for the
framework version difference.

### `9219283` — not submitted to completion; superseded by clean-venv work

The env-shim path accumulated too many version-sensitive dependencies to be a
trustworthy benchmark environment. A clean Frameworks-based venv was built
with the pinned `grain`, `spmd_types`, `renderers`, and `tensorboard`
packages, and the fork now has explicit torch 2.10 compatibility shims:

- `torchtitan/distributed/local_compile.py` falls back to Dynamo's
  `cache_size_limit` when `torch.compile` rejects `recompile_limit`.
- `torchtitan/distributed/utils.py` handles missing `torch.distributed.config`.
- `torchtitan/distributed/accelerator_graph.py` handles missing
  `torch.cuda._graph_annotations`.

The clean venv still needs a final pinned dependency reconciliation: the
generic `--target` install resolved `huggingface-hub 2.7.0`, `tokenizers
1.0.0`, and `protobuf 7.37.0`, which conflict with the rest of the Frameworks
stack. Those versions are not acceptable for a benchmark run. No Aurora
throughput result is claimed.

## Current status: blocked on a validated Aurora dependency set

Aurora is not yet runnable for this benchmark. The blockers are:

1. Frameworks provides torch 2.10; this fork targets torch 2.16 APIs.
   Compatibility shims now cover the import-time gaps encountered, but the
   full dependency set must be validated together.
2. A clean venv must pin `grain`, `spmd_types`, `renderers`, `tensorboard`,
   `tokenizers`, `huggingface-hub`, and `protobuf` to mutually compatible
   versions without replacing Frameworks torch/Triton. The reusable
   `build_aurora_modern_env.sh` and `aurora-modern-requirements.txt` are the
   starting point; `torch_remat` must be installed with `--no-deps`.
3. Qwen3.5 hybrid GDN kernels are CUDA-only in `attn_gym` and remain a
   separate blocker; Qwen3-8B dense recipes do not hit that path.

Re-run only after the staged venv passes a login-node config import and a
compute-node `config.build()` with `torch.xpu.device_count() == 12`. Then
parse the log with `pre/scripts/parse_torchtitan_metrics.py` and compare only
against the same-config Sunspot `qwen3_8b_2k_flex_mb2` row (1,493.8 tps/GPU,
32.07 GiB), noting the torch version difference.
