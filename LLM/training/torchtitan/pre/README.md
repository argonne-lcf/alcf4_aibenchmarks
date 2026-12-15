# Pre-training Benchmarks (TorchTitan)

Status: **modernized model matrix defined; Qwen3 smoke and tuning runs
recorded on Sunspot** (see
[`results/sunspot-qwen3-modern-2026-12-14.md`](results/sunspot-qwen3-modern-2026-12-14.md)).
The current Qwen3-8B throughput leader is `qwen3_8b_2k_flex_mb4` at 1,792.4
tokens/s/GPU; `qwen3_8b_2k_flex_mb2` is the lower-memory alternative at
1,493.8 tokens/s/GPU. The historical `agpt-2b` throughput table in the parent
rollup remains a launcher/regression baseline, not the representative
modern-model result.

## Goal

Throughput/MFU scaling curves for modern pre-training configs on Aurora (XPU),
Sunspot (XPU), Polaris (A100), and Sirius (A100). Primary FOM:
**tokens/s/GPU** and **MFU** at fixed global batch and sequence length;
secondary: peak memory, step time, and time-to-fixed-token-count.

The benchmark model must be an architecture people actually train today. The
old `agpt-2b` numbers are retained only as a known-good launcher regression
point; they are no longer the headline model.

## Model matrix

### Runnable smoke recipes

`torchtitan_recipes.benchmarks.modern_pretrain` (in the torchtitan fork)
provides the ALCF smoke entry points below. They use seq 2048, 20 steps, one
sequence per microbatch, the local `tests/assets/c4_test` corpus, and the
model's real tokenizer from `assets/hf/<repo>` (tokenizer/config files only;
no weights are loaded). The corpus and tokenizer choices are for deterministic,
offline smoke runs only: do not report them as production data-pipeline
throughput or convergence. `muse_spark_debugmodel_512` is the exception to the
2K/tokenizer convention: it uses the 512-token debug model, test tokenizer and
test corpus, and random initialization (no checkpoint).

| Family | Recipe | Flavor | Benchmark role | Parallelism |
|---|---|---|---|---|
| Qwen3 | `qwen3_0_6b_2k` | 0.6B dense | single-device / replicated-DP anchor | FSDP |
| Qwen3 | `qwen3_8b_2k` | 8B dense | headline dense model, SDPA control | FSDP |
| Qwen3 | `qwen3_8b_2k_flex` | 8B dense | packed-document FlexAttention tuning candidate | FSDP |
| Qwen3 | `qwen3_8b_2k_flex_mb2` | 8B dense | FlexAttention, two sequences per DP rank | FSDP |
| Qwen3 | `qwen3_8b_2k_flex_mb4` | 8B dense | FlexAttention, four sequences per DP rank | FSDP |
| Qwen3 | `qwen3_8b_2k_flex_mb6` | 8B dense | FlexAttention, six sequences per DP rank; config-validated, not run | FSDP |
| Qwen3 | `qwen3_8b_2k_flex_fullremat` | 8B dense | FlexAttention + full activation recomputation | FSDP |
| Qwen3 | `qwen3_8b_2k_flex_fullremat_mb2` | 8B dense | full remat, two sequences per DP rank | FSDP |
| Qwen3 | `qwen3_8b_2k_tp2` | 8B dense | TP + sequence-parallel regime | TP=2, FSDP |
| Qwen3 | `qwen3_32b_2k` | 32B dense | multi-node dense scaling | FSDP |
| Qwen3 | `qwen3_30b_a3b_2k` | 30B-A3B MoE | MoE/expert-parallel bring-up | FSDP, EP sweep |
| Qwen3.5 | `qwen35_4b_2k` | 4B text-only | newer dense architecture | FSDP |
| Qwen3.5 | `qwen35_35b_a3b_2k` | 35B-A3B text-only MoE | newer MoE architecture | FSDP, EP sweep |
| Muse Spark | `muse_spark_debugmodel_512` | debug architecture | checkpoint-free architecture smoke; real full/sliding attention semantics | TP=2, FSDP=2, DP-replicate=3, EP=2 |

Qwen3/Qwen3.5 checkpoints are public (`Qwen/Qwen3-0.6B`, `Qwen/Qwen3-8B`,
`Qwen/Qwen3-32B`, `Qwen/Qwen3-30B-A3B`, `Qwen/Qwen3.5-4B`,
`Qwen/Qwen3.5-35B-A3B`). Production throughput runs must stage the matching HF
tokenizer/assets and use a fixed real token stream; the test assets are only
for bring-up.

### Implemented, but not yet ALCF-validated

| Family | Checkpoint / flavor | Source in fork | Gate |
|---|---|---|---|
| DeepSeek V4 | `deepseek-ai/DeepSeek-V4-Flash` (~291B total) | `torchtitan/models/deepseek_v4/`; debug recipes only | add production recipe and bring-up on target allocation |
| DeepSeek V4 Pro | `deepseek-ai/DeepSeek-V4-Pro` (~1.6T total) | same | same; frontier scale |
| DeepSeek V3 | `deepseek_v3_671b*` | `torchtitan_recipes/models/deepseek_v3.py` | verified recipe exists; ALCF run and current-path check |
| Muse Spark | `meta-models/Muse-Spark-Open-816B-A42B` (~822B total) | `torchtitan_recipes/models/muse_spark.py`, `dist_moe_*_64/256/512` | architecture implemented; run random-init/fake-backend geometry validation. Real-weight runs need gated checkpoint access |
| Muse Glimmer | 30B | `torchtitan_recipes/models/muse_glimmer.py` | recipe exists; ALCF run |
| Llama 3 | 8B / 70B | `torchtitan_recipes/models/llama3.py` | reference baseline |
| gpt-oss | 20B / 120B | `torchtitan/models/gpt_oss/` | pretrain recipe entry needed |

### Needs model implementation, not just a launcher

| Model | Hugging Face architecture | Why it is not in the runnable matrix |
|---|---|---|
| Inkling-2 Mini / Small | `Inkling2LoopForConditionalGeneration`, `Inkling2ForConditionalGeneration` (~26B / ~594B) | no torchtitan model implementation or validated adapter |
| Amazon Ergo | `ErgoForCausalLM` (~1.1T) | no torchtitan model implementation or validated adapter |

Do not substitute a same-sized Llama/Qwen shape and call it Inkling or Ergo.
The model code, state-dict mapping, and numerical check are prerequisites.

### Legacy regression only

| Family | Config / flavor | Notes |
|---|---|---|
| AuroraGPT-2B | `agpt_2b` / `agpt_2b_real` | 2048 dim, 12L, 16H/4KV, vocab 256128, seq 8192; production-proven on Aurora |
| AuroraGPT-4B (v2) | `agpt_v2_4b_4k_olmo_mix` (`5b_olmo2tok_dp12`) | 4.64B, 40L, OLMo-3 tokenizer, 4K seq |
| AuroraGPT-10B (v2) | `agpt_v2_10b_4k_olmo_mix` (`10b_olmo2tok_dp12`) | 9.48B |
| AuroraGPT-20B / 30B | `agpt_20b`, `agpt_30b` | existing production/experimental ladder |
| AuroraGPT MoE | `moe_10b_2b`, `moe_16b`, `moe_671b` | `experiments/ezpz/moe/config_registry.py` |

## Run a modern smoke

From a checkout of the torchtitan fork, on a compute node inside an allocation:

```bash
FORK=/path/to/torchtitan \
ENV_SETUP=/path/to/xpu_env.sh \
CONFIG=qwen3_8b_2k \
NPROC=12 \
  LLM/training/torchtitan/pre/scripts/run_modern_pretrain.sh
```

`ENV_SETUP` is optional and should source the machine's validated venv/module
setup. The launcher runs `torchtitan.train` through `ezpz launch` with
`--nproc/--ppn`; it does not use bare `mpiexec`. `NPROC` defaults to
`unique nodes in PBS_NODEFILE × NGPU_PER_NODE`, or one node's GPUs when there
is no PBS nodefile.

To inspect the resolved config without a GPU:

```bash
python3 -m torchtitan.train \
  --module torchtitan_recipes.benchmarks.modern_pretrain \
  --config qwen3_8b_2k --print-config
```

For production-throughput runs, add a separate recipe that points
`hf_assets_path` at the model's real staged HF assets and selects the canonical
dataset. Do not silently turn the smoke recipe's C4-test path into a benchmark
result.

## Sweep axes

- Nodes: 1, 2, 4, 8, 16, 32, 64, 128, 256, 512 (as available)
- Parallelism: FSDP/HSDP shard degree; TP ∈ {1,2,4,8}; PP ∈ {1,2,4,8};
  CP ∈ {1,2,4,8} (long-context); EP for MoE
- Precision: bf16 (default), fp8 where supported (MXFP8 on supported hardware)
- Activation checkpointing: none / selective / full
- `torch.compile` on/off
- Sequence length: 4K / 8K / 32K (and 128K+ for CP scaling)

Keep the matrix small: one reference config per model, then a parallelism
sweep, not a full cross-product.

## Metrics to record

Per (model, nodes, parallelism, precision, compile) point — after ≥20 warmup
steps, steady-state over ≥20 steps:

- tokens/s/GPU and aggregate tokens/s
- step time (mean, min)
- MFU (state the peak-FLOPS assumption)
- peak memory per device
- loss curve (sanity only for smoke; convergence requires the real data path)
- commit SHA, env (framework version, driver), node list

## Reporting

One markdown report per machine under `results/<machine>/<date>-<model>.md`,
following the existing `docs/benchmarks/` convention in the torchtitan fork
(entity, hardware, config, resolved config via `--print-config`, results table).

## Open items

- [x] Run Qwen3-0.6B and Qwen3-8B smoke recipes on Sunspot with the
      metadata-preserving XPU attention path (FSDP12 and TP=2).
- [x] Tune Qwen3-8B on Sunspot: packed-Flex, activation remat, and
      microbatch sweep. Throughput leader `qwen3_8b_2k_flex_mb4` at
      1,792.4 tokens/s/GPU.
- [ ] Re-test Qwen3-8B TP=2 on the packed-Flex path; the existing TP=2 row
      is the slower metadata-masked SDPA control.
- [x] Run Muse Spark debug architecture smoke on Sunspot (random-init, no
      gated weights).
- [ ] Run the winning Qwen3-8B packed-Flex/microbatch-2 config on Aurora.
- [ ] Stage matching Qwen3/Qwen3.5 HF tokenizer assets for all runnable
      recipes and add production-data throughput recipes.
- [ ] Add Qwen3-32B and Qwen3-30B-A3B multi-node recipes with explicit TP/PP/EP.
- [ ] Decide canonical dataset(s) for pre-training runs (OLMo-mix-1124 streaming
      vs. a small fixed packed set for pure throughput).
- [ ] Confirm dataset staging path on Polaris/Sirius.
- [ ] Define pass/fail thresholds (e.g. MFU within X% of reference).
- [ ] DeepSeek V4 Flash/Pro: add production recipes and smoke on target scale.
- [x] Muse Spark: checkpoint-free debug architecture smoke on Sunspot.
- [ ] Muse Spark: validate the 816B-A42B architecture on a multi-node
      allocation; real-weight runs additionally need the gated checkpoint.
- [ ] Inkling-2 / Ergo: implement and numerically validate model support before
      adding them to the runnable matrix.
