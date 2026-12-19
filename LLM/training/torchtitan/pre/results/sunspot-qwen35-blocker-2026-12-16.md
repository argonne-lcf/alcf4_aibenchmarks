# Qwen3.5-4B smoke blocker — Sunspot, 2026-12-16

## Result

`qwen35_4b_2k` now completes the full 20-step Sunspot XPU smoke using a
native XPU GDN fallback (`12488580`, exit 0). Final loss is 8.11766 and
peak memory is 52.65 GiB (82.29%). Post-warmup throughput has a median of
228 tokens/s/GPU with substantial step-to-step variance. This is a
correctness/bring-up result only, not a throughput configuration.

- Recipe: `qwen35_4b_2k` from `torchtitan_recipes.benchmarks.modern_pretrain`
- First job: `12488392`, exit 1
- Retry after installing `attn-gym[linear]==0.0.21`: `12488400`, exit 1
- Native XPU GDN fallback, one step: `12488477`, exit 0 (loss 12.92025,
  43 tokens/s/GPU, 45.54 GiB)
- Native XPU GDN fallback, 20 steps: `12488580`, exit 0 (final loss
  8.11766, 52.65 GiB, 228 tokens/s/GPU median post-warmup)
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
The native XPU GDN fallback bypasses this path and completes the 20-step
smoke; it is not a throughput configuration. The Qwen3-8B dense recipes do
not hit this path and are unaffected.

## Required next step

1. Do not retry the `attn_gym` path on XPU. Its GDN kernels remain CUDA-only;
   dependency installation does not change that.
2. Treat the native XPU fallback as a correctness path only. Do not report its
   throughput as a benchmark result; use an XPU-compatible fused GDN/short-conv
   backend before performance runs.
3. Validate Qwen3.5-35B-A3B separately. It has the same hybrid-attention
   dependency and still needs a suitable MoE configuration plus the native
   fallback path exercised end to end.

Fork commits for the fallback: `ced15aa4e6` (native XPU GDN path) and
`4e50d40704` (packed-document history and ring-CP guard).
