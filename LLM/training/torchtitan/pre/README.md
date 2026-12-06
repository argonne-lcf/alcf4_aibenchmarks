# Pre-training Benchmarks (TorchTitan)

Status: **scaffold** — no runs recorded yet.

## Goal

Throughput/MFU scaling curves for frontier-scale pre-training configs on
Aurora (XPU), Sunspot (XPU), Polaris (A100), Sirius (H100). Primary FOM:
**tokens/s/GPU** and **MFU** at fixed global batch and sequence length;
secondary: peak memory, step time, time-to-fixed-token-count.

## Model matrix

| Family | Config / flavor | Source in fork | Notes |
|---|---|---|---|
| AuroraGPT-2B | `agpt_2b` / `agpt_2b_real` | `torchtitan/experiments/ezpz/agpt/config_registry.py` | 2048 dim, 12L, 16H/4KV, vocab 256128, seq 8192; production-proven on Aurora |
| AuroraGPT-4B (v2) | `agpt_v2_4b_4k_olmo_mix` (`5b_olmo2tok_dp12`) | same | 4.64B, 3072 dim, 40L, OLMo-3 tokenizer, 4K seq; 512N Aurora + Sirius 2N runs |
| AuroraGPT-10B (v2) | `agpt_v2_10b_4k_olmo_mix` (`10b_olmo2tok_dp12`) | same | 9.48B, 4096 dim, 48L |
| AuroraGPT-20B | `agpt_20b` / `agpt_20B` | same | 5120 dim, 64L, GQA 40/8, vocab 256128, seq 8192; production runs 256N/512N |
| AuroraGPT-30B (exp) | `agpt_30b` | same | 6144 dim, 64L, proposed next flagship |
| AuroraGPT MoE | `moe_10b_2b`, `moe_16b`, `moe_671b` (`experiments/ezpz/moe/config_registry.py`) | same | MoE ladder incl. 671B DeepSeek-class |
| Llama 3 | `torchtitan_recipes.models.llama3.llama3_8b` / `llama3_70b` | `torchtitan_recipes/models/llama3.py` | reference dense baseline |
| Qwen3 | `torchtitan_recipes.models.qwen3.qwen3_14b` | `torchtitan_recipes/models/qwen3.py` | reference dense baseline |
| DeepSeek V3 671B | `torchtitan_recipes.models.deepseek_v3.deepseek_v3_671b*` | `torchtitan_recipes/models/deepseek_v3.py` | MoE, DeepSeek-scale |
| Kimi K3 | `torchtitan_recipes.models.kimi_k3.kimi_k3_dist_moe_mxfp8_gb200_512` | `torchtitan_recipes/models/kimi_k3.py` | GB200-class; reference only on ALCF |
| Muse Spark | `torchtitan_recipes.models.muse_spark.muse_spark_816b_a42b` (+ `_dist_moe_bf16_spmd_{64,256,512}`) | `torchtitan_recipes/models/muse_spark.py` | 816B-A42B MoE, 32K ctx; the requested Muse Spark target; **not yet run on ALCF** — needs the released `meta-models/Muse-Spark-Open-816B-A42B` checkpoint staged under `assets/hf/` |
| Muse Glimmer 30B | `torchtitan_recipes.models.muse_glimmer.muse_glimmer_30b` | `torchtitan_recipes/models/muse_glimmer.py` | 6656 dim, 52L, iRoPE; text decoder |
| GPT-OSS 20B | `torchtitan_recipes.rl.*` uses `models/gpt_oss`; pretrain flavor TBD | `torchtitan/models/gpt_oss/` | MXFP4 MoE; needs recipe entry |

Notes:

- AuroraGPT-{4,10}B in production use the `5b_olmo2tok_dp12` / `10b_olmo2tok_dp12`
  flavors (hidden 8448 / 11520 so FSDP shards evenly at 12 tiles/node). The
  canonical `5B_olmo2tok` / `10B_olmo2tok` (8192 / 11264) do **not** shard evenly
  on Aurora — use the `_dp12` variants there.
- Muse Spark 816B-A42B is the largest target; expect to need the
  `dist_moe_bf16_spmd_256/512` recipes and a very large allocation. Treat first
  runs as bring-up, not benchmark.
- On Polaris/Sirius (CUDA), XPU-specific workarounds do not apply; use the
  stock upstream configs where possible.

## Sweep axes

- Nodes: 1, 2, 4, 8, 16, 32, 64, 128, 256, 512 (as available)
- Parallelism: FSDP/HSDP shard degree; TP ∈ {1,2,4,8}; PP ∈ {1,2,4,8};
  CP ∈ {1,2,4,8} (long-context); EP for MoE
- Precision: bf16 (default), fp8 where supported (MXFP8 on supported hardware)
- Activation checkpointing: none / selective / full
- `torch.compile` on/off
- Sequence length: 4K / 8K / 32K (and 128K+ for CP scaling)

Keep the matrix small: one reference config per model, then a parallelism sweep,
not a full cross-product.

## Metrics to record

Per (model, nodes, parallelism, precision, compile) point — after ≥20 warmup
steps, steady-state over ≥20 steps:

- tokens/s/GPU and aggregate tokens/s
- step time (mean, min)
- MFU (state the peak-FLOPS assumption)
- peak memory per device
- loss curve (sanity: matches reference for first N steps)
- commit SHA, env (framework version, driver), node list

## Reporting

One markdown report per machine under `results/<machine>/<date>-<model>.md`,
following the existing `docs/benchmarks/` convention in the torchtitan fork
(entity, hardware, config, resolved config via `--print-config`, results table).

## Open items

- [ ] Decide canonical dataset(s) for pre-training runs (OLMo-mix-1124 streaming
      vs. a small fixed packed set for pure throughput).
- [ ] Confirm dataset staging path on Polaris/Sirius.
- [ ] Define pass/fail thresholds (e.g. MFU within X% of reference).
- [ ] Muse Spark: confirm checkpoint access and license before staging.
