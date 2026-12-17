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

## Environment correction: Frameworks 2026.1.0 / torch 2.13

The earlier environment used `frameworks/2025.3.1` and torch
`2.10.0a0+git449b176` because that was the default in a previous builder.
That was a stale environment choice, not a requirement of this benchmark.
Aurora also provides `frameworks/2026.1.0`:

```text
torch 2.13.0a0+gitcf30153
triton-xpu 3.7.2
```

The current builder targets Frameworks 2026.1.0. It creates a pip-less venv
with `--system-site-packages`, so torch and Triton remain the
Frameworks-provided builds. `ensurepip` was observed hanging/corrupting on
Lustre; `pip --python <venv>/bin/python` installs into the venv reliably.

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

## Login-node validation

With `PYTHONPATH` set to the staged fork, the venv imports `grain`,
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

The login node has zero XPU devices, as expected. The compute-node job must
confirm `torch.xpu.device_count() == 12` and complete a training step.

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
  torch 2.13 venv. Pending at the time of this report; no result claimed.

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

Reinstalling the same package does not help. Qwen3.5 needs an XPU-capable
`attn_gym` backend or a torchtitan fallback for the GDN short-convolution
path. See `sunspot-qwen35-blocker-2026-12-16.md`.

## Next gate

`9219514` must show `torch 2.13.0a0+gitcf30153 xpu 12` and complete a
training step. After that, run the 20-step `qwen3_8b_2k_flex_mb2` benchmark,
parse with `pre/scripts/parse_torchtitan_metrics.py`, and compare against the
same-config Sunspot result (1,493.8 tps/GPU, 32.07 GiB) with the torch
version difference stated.
