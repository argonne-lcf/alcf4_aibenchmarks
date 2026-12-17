# Aurora modern-model bring-up — 2026-12-16

## Scope

Bring-up of the modern Qwen3 benchmark recipe on Aurora. This is not a
throughput result. No Aurora tokens/s claim is made.

- Machine: Aurora, 1 node × 12 Intel Data Center GPU Max 1550 tiles requested
- Account/queue: `AuroraGPT` / `debug`
- Fork staged at
  `/lus/flare/projects/datascience/foremans/torchtitan-modern-bench-2026-12-16`
  from `fix/ezpz-rl-passconfig`
- Launcher: `aurora_modern_pretrain.pbs` via
  `ezpz launch --nproc 12 --ppn 12`
- Recipe: `qwen3_8b_2k_flex_mb2` (packed-document Flex, two sequences per DP
  rank, seq 2048, 20 steps, default remat)
- Data: local `tests/assets/c4_test`; tokenizer/config from the staged
  `assets/hf/Qwen3-8B` (tokenizer/config only, no weights)
- Accelerator graphs: disabled by the recipe

## Runtime selection: torch 2.15 XPU is required for this recipe

The earlier environment used `frameworks/2025.3.1` and torch
`2.10.0a0+git449b176` because that was the default in a previous builder.
That was a stale environment choice, not a requirement of this benchmark.
Aurora Frameworks `2026.1.0` provides torch `2.13.0a0+gitcf30153`, and the
venv/dependency setup below was validated against it. However, this recipe
uses `dp_mesh_dims`, which needs PyTorch's FSDP SPMD consumer. Torch 2.13 does
not provide it: `9223024` reached 12 XPU ranks, passed the two compatibility
fixes, and failed in FSDP with:

```text
ValueError: When dp_mesh_dims is provided, all parameters must be DTensors
on the full SPMD mesh (e.g. via distribute_module). Got plain tensor for
parameter 'weight'.
```

The current runtime is the validated Aurora XPU venv:

```text
/lus/flare/projects/AuroraGPT/foremans/venvs/xpu-torch215
torch 2.15.0.dev20260915+xpu
Python 3.12.6
```

Its base `spmd-types 0.2.5` lacks the `spmd_types.rules` API required by this
fork, so the benchmark uses an isolated overlay with `spmd-types 0.3.1` and
`renderers 0.2.0`. The overlay also carries `einops`, `torch_remat`, and
`torch_checkpointing`. The shared venv is not modified.

The runtime setup preloads only the venv's `libur_loader.so.0`. Do **not**
prepend the whole venv `lib` directory: the bundled `impi-rt 2021.18.1` then
shadows Aurora's MPICH/PMIx and fails in `MPI_Init_thread` with
`PMIX_Init returned -25`. The single-library preload avoids that failure.

Reusable scripts:

- `pre/scripts/build_aurora_xpu215_env.sh`
- `pre/scripts/aurora-xpu215-requirements.txt`
- `pre/scripts/aurora_xpu215_env.sh`
- `pre/scripts/aurora_xpu215_verify.pbs`
- `pre/scripts/aurora_xpu215_verify_rank.sh`

The staged equivalents are `.../aurora_xpu215_env.sh` and
`.../aurora_xpu215_verify.pbs` in the benchmark root, with the overlay at
`.../runtime-overlay-xpu215`.

## Earlier Frameworks 2026.1.0 / torch 2.13 setup

The earlier builder targets Frameworks 2026.1.0. It creates a pip-less venv
with `--system-site-packages`, so torch and Triton remain the
Frameworks-provided builds. `ensurepip` was observed hanging/corrupting on
Lustre; `pip --python <venv>/bin/python` installs into the venv reliably.
This remains useful for dependency bring-up, but torch 2.13 cannot run the
modern FSDP SPMD recipe.

### `grain` is a normal dependency, not a blocker

`grain==0.2.18` is installed in the Aurora venv and imports successfully.
The earlier `ModuleNotFoundError: No module named 'grain'` was a missing
Python dependency in an unconfigured Frameworks venv, not a model/XPU
failure.

The runtime closure installed into the venv is deliberately small:

```text
grain 0.2.18
array-record 0.8.3
etils 1.14.0
portpicker 1.6.0
spmd_types 0.3.1
renderers 0.2.0
prime-pydantic-config 0.4.3
tensorboard 2.21.0
tiktoken 0.14.0
torch_remat 0.2.0 (pinned git commit, --no-deps)
torch_checkpointing 0.1.0 (pinned git commit, --no-deps)
```

`--no-deps` is used because `aurora-modern-requirements.txt` is the complete
runtime closure. This prevents pip from replacing Frameworks torch/Triton or
upgrading Frameworks-provided packages such as numpy, tokenizers,
huggingface-hub, protobuf, transformers, jinja2, and fsspec.

Reusable scripts:

- `pre/scripts/build_aurora_modern_env.sh`
- `pre/scripts/aurora-modern-requirements.txt`

The staged environment is
`/lus/flare/projects/datascience/foremans/torchtitan-modern-bench-2026-12-16/aurora_modern_env.sh`
with venv `.../venv-2026c`. `bin/ezpz` invokes the Frameworks 2026 venv
interpreter explicitly. The launcher requires `ENV_SETUP` and fails fast
rather than silently falling back to a different stack.

## Earlier Frameworks login-node validation (torch 2.13)

With `PYTHONPATH` set to the staged fork, the Frameworks venv imports `grain`,
`spmd_types`, `renderers`, `torch_remat`, and `torch_checkpointing`, and the
benchmark recipes construct successfully:

```text
torch 2.13.0a0+gitcf30153
deps ok
CONFIG_OK qwen3_0_6b_2k 2048
CONFIG_OK qwen3_8b_2k_flex_mb2 4096
CONFIG_OK qwen3_8b_2k_flex_mb4 8192
```

A login-node model build also succeeded:

```text
MODEL_BUILD_OK Qwen3Model 8190735360
```

That is config/model-construction evidence only. The compute node must confirm
`torch.xpu.device_count() == 12`, the FSDP SPMD capability, and a training
step. On the torch 2.15 runtime, the login-node torch import is slow and the
recipe import can stall after XPU enumeration; the compute-node gate is the
authoritative runtime check.

## Earlier failures, for the record

- `9219202`: 12 ranks launched, failed immediately with
  `ModuleNotFoundError: No module named 'grain'`. This is now fixed by
  installing grain in the venv.
- `9219240`: the separate torch-2.16 venv failed with
  `ImportError: .../libsycl.so.9: undefined symbol: urDeviceWaitExp,
  version LIBUR_LOADER_0.12`. Do not put that venv's site-packages on
  `PYTHONPATH`; it shadows the Frameworks runtime.
- `9219283`: an env-shim approach was abandoned in favor of a clean venv.
- `9219514`: compute-node verification of the Frameworks 2026.1.0 /
  torch 2.13 venv. Superseded by `9219609`; no completed run claimed.
- `9219609`: reached 12 XPU ranks with the Frameworks 2026.1.0 / torch 2.13
  venv and grain installed. It failed only at
  `torch.distributed.set_timeout`, which is absent in torch 2.13.
- `9222785`: one-step retry with the torch-2.13 process-group timeout fix
  (`825a083445`). It reports `torch 2.13.0a0+gitcf30153 xpu 12` and passed
  the old `set_timeout` failure point, then failed during FSDP setup because
  torch 2.13's `MixedPrecisionPolicy` lacks `param_dtype_override_fn`
  (`510fcfade3` adds the compatibility path). Exit 143; no completed
  Aurora training run is claimed.
- `9223024`: one-step retry with both torch-2.13 compatibility fixes. It
  passed the old failure points, then failed in FSDP because torch 2.13 lacks
  the SPMD consumer required by `dp_mesh_dims`. This is a PyTorch capability
  gap, not a missing Python dependency. The fix is to use the torch 2.15 XPU
  runtime, not to add more shims.
- `9223212`: one-node gate on the torch 2.15 runtime and isolated overlay.
  It verified 12 XPUs, `_resolve_spmd_types_for_storage`,
  `spmd-types==0.3.1`, and all three Qwen3 recipe constructors. Training
  reached FSDP setup, then failed in chunked-loss backward because this torch
  2.15 build lacks `FSDPStateContext.manual_backward_finalization`.
- `9223351`: retry with `cc550eb08`, which reads the missing
  manual-finalization attribute as its upstream default (`False`). It passed
  the previous failure point and then exposed the second missing private
  field, `FSDPParamGroup._post_backward_pending`.
- `9223480`: retry with the pending-state compatibility patch staged, but the
  PBS prologue's torch import hung on the allocated node before `mpiexec`.
  Canceled; it did not reach training. Runtime checks now run inside the
  launched ranks (`aurora_xpu215_verify_rank.sh`) instead.
- `9223539`: rank-level runtime/one-step gate with both compatibility fixes
  (`cc550eb08`, `d8d8bc5f7`). All 12 ranks reported `RUNTIME_OK` with torch
  `2.15.0.dev20260915+xpu`, 12 XPUs, `spmd-types 0.3.1`, and all three
  recipes. The training step completed: loss 12.77030, grad norm 5.5843,
  peak memory 28.52 GiB (44.58%), exit 0. The reported `tps: -23` is a
  one-step cold-start artifact, not a throughput measurement.
- `9223629`: 20-step `qwen3_8b_2k_flex_mb2` benchmark queued after the
  one-step gate passed. No throughput result is claimed yet.

The fork's torch-2.10 compatibility fallbacks (`recompile_limit`, missing
`torch.distributed.config`, missing `torch.cuda._graph_annotations`) remain
narrow and are not needed to justify using the old Frameworks stack.

## `attn_gym` is installed; the issue is kernel portability

On Sunspot, `attn_gym==0.0.21` is already installed in
`/lus/tegu/projects/datascience/foremans/venvs/xpu-torch216-sync-5a7a622f16`.
The Qwen3.5 blocker is not a missing package. `attn_gym`'s short-convolution
backend (`attn_gym.linear.short_conv.cute.causal_conv1d`) explicitly requires
CUDA tensors:

```text
ValueError: x must be a CUDA FP16, BF16, or FP32 tensor with contiguous channels
```

Reinstalling the same package does not help. A native XPU GDN fallback has
since passed one Qwen3.5-4B Sunspot step (`12488477`), but `attn_gym`'s GDN
path remains CUDA-only and the fallback is not a throughput configuration.
See `sunspot-qwen35-blocker-2026-12-16.md`.

## Next gate

`9223539` completed the one-step gate with exit 0. `9223629` is the 20-step
`qwen3_8b_2k_flex_mb2` benchmark. Parse it with
`pre/scripts/parse_torchtitan_metrics.py` and compare against the same-config
Sunspot result (1,493.8 tps/GPU, 32.07 GiB) with the torch version and runtime
overlay stated. No Aurora throughput number is claimed before that run.

The targeted runtime suite passes 38 tests, with the two
`preserve_dtype_params` cases deselected: torch 2.15 lacks
`MixedPrecisionPolicy.param_dtype_override_fn`, which is a separate existing
limitation, not a regression from these changes.
