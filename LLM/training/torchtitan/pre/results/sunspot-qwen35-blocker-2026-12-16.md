# Qwen3.5-4B smoke blocker — Sunspot, 2026-12-16

## Result

`qwen35_4b_2k` is config-validated but **not runnable on Sunspot with the
current environment**. Do not count it as a hardware smoke result.

- Recipe: `qwen35_4b_2k` from `torchtitan_recipes.benchmarks.modern_pretrain`
- Job: `12488392`, 1 node × 12 XPU tiles, exit 1
- Config construction succeeded: seq 2048, 20 steps, 2048 tokens per
  microbatch per DP rank, accelerator graphs disabled
- Tokenizer/config assets are staged and load successfully:
  `/lus/tegu/projects/datascience/foremans/torchtitan-par-2026-12-14/assets/hf/Qwen3.5-4B`
- Failure occurs during `config.build()` on every rank:

  ```
  ModuleNotFoundError: Attention Gym kernels require attn_gym.
  Install TorchTitan's pinned dependencies with:
  python -m pip install -r requirements.txt.
  ```

## Root cause

Qwen3.5-4B is a hybrid architecture with gated-deltanet linear-attention
layers. Those layers call `require_attn_gym(...)` at model construction:

- `torchtitan/models/common/attention/gdn.py:312` requires
  `chunk_gdn`, `recurrent_gdn`, and `l2norm`.
- `torchtitan/models/common/attention/gdn.py:391` requires `causal_conv1d`.

The Sunspot XPU venv does not contain `attn_gym`. The fork's
`requirements.txt` pins `attn-gym[linear]==0.0.21`, but installing that
package is not by itself evidence that its kernels support Intel XPU. The
Qwen3-8B dense recipes do not hit this path and are unaffected.

## Required next step

Before rerunning Qwen3.5-4B:

1. Install the pinned `attn-gym[linear]==0.0.21` dependency in a disposable
   environment and verify `import attn_gym`.
2. Verify that the required GDN/linear-attention kernels have an XPU-compatible
   implementation or a supported fallback. If they are CUDA/Triton-only,
   mark the recipe blocked on kernel support rather than retrying the same
   job.
3. Only after a successful `config.build()` on a compute node, rerun the
   20-step smoke and record metrics. Do not claim a Qwen3.5 result from the
   config-only validation.

Qwen3.5-35B-A3B has the same hybrid-attention dependency and is blocked for
the same reason until the 4B path is proven.
