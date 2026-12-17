# Qwen3.5-4B smoke blocker — Sunspot, 2026-12-16

## Result

`qwen35_4b_2k` is config-validated but **not runnable on Sunspot XPU**. Do not
count it as a hardware smoke result.

- Recipe: `qwen35_4b_2k` from `torchtitan_recipes.benchmarks.modern_pretrain`
- First job: `12488392`, exit 1
- Retry after installing `attn-gym[linear]==0.0.21`: `12488400`, exit 1
- Config construction succeeds: seq 2048, 20 steps, 2048 tokens per microbatch
  per DP rank, accelerator graphs disabled
- Tokenizer/config assets are staged and load successfully:
  `/lus/tegu/projects/datascience/foremans/torchtitan-par-2026-12-14/assets/hf/Qwen3.5-4B`

## Failure chain

### 1. Missing `attn_gym` (`12488392`)

Model construction fails on every rank:

```
ModuleNotFoundError: Attention Gym kernels require attn_gym.
Install TorchTitan's pinned dependencies with:
python -m pip install -r requirements.txt.
```

### 2. CUDA-only kernel validation (`12488400`)

After installing `attn-gym[linear]==0.0.21` (torch remained
`2.16.0.dev20261015+xpu`), model construction proceeds further but fails on
all ranks in the GDN short-convolution path:

```
torchtitan/models/common/attention/gdn.py:73, in _causal_conv1d_varlen
    out_BTD = causal_conv1d(...)
attn_gym/linear/short_conv/cute.py:2919, in _validate_channel_contiguous_input
    raise ValueError("x must be a CUDA FP16, BF16, or FP32 tensor with contiguous channels")
ValueError: x must be a CUDA FP16, BF16, or FP32 tensor with contiguous channels
```

## Root cause

Qwen3.5-4B is a hybrid architecture with gated-deltanet linear-attention
layers:

- `torchtitan/models/common/attention/gdn.py:312` requires
  `chunk_gdn`, `recurrent_gdn`, and `l2norm`.
- `torchtitan/models/common/attention/gdn.py:391` requires `causal_conv1d`.

The pinned `attn_gym` package is present, but its short-convolution
implementation explicitly validates inputs as **CUDA** tensors. Installing
the package is not sufficient; the kernel path itself is not XPU-compatible.
The Qwen3-8B dense recipes do not hit this path and are unaffected.

## Required next step

1. Do not retry the same recipe on XPU. The blocker is kernel support, not
   dependency installation.
2. Determine whether `attn_gym` provides an XPU-compatible GDN/short-conv
   implementation or whether torchtitan has an XPU fallback for these layers.
   If not, Qwen3.5-4B remains blocked on kernel support.
3. Only after a successful compute-node `config.build()` and forward/backward
   pass on XPU, rerun the 20-step smoke and record metrics.

Qwen3.5-35B-A3B has the same hybrid-attention dependency and is blocked for
the same reason until the 4B path is proven.
