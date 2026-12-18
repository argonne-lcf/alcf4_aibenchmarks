# Pre-training Benchmarks (TorchTitan)

Status: **modernized model matrix defined; Qwen3 smoke and tuning runs
recorded on Sunspot and Aurora** (see
[`results/sunspot-qwen3-modern-2026-12-14.md`](results/sunspot-qwen3-modern-2026-12-14.md)
and
[`results/aurora-qwen3-modern-2026-12-17.md`](results/aurora-qwen3-modern-2026-12-17.md)).
Within the **2K Qwen3-8B** recipe family, the throughput leader is
`qwen3_8b_2k_flex_mb4` at 1,792.4 tokens/s/GPU on Sunspot and 1,780.4
tokens/s/GPU on Aurora; `qwen3_8b_2k_flex_mb2` is the lower-memory
alternative at 1,423.8 tokens/s/GPU on Aurora. On Aurora,
`qwen3_8b_2k_flex_mb4` with `--precision.reduce-dtype bfloat16` leads that
family at 1,866.5 tokens/s/GPU (71.56 TFLOP/s, 24.00% MFU, 42.26 GiB).
This is **not** the overall throughput record: the historical AGPT-2B
recipe reached 93.75 TFLOP/s/GPU at seq 8192 / LBS 2 / no remat / per-block
compile, and the separate MDS `4096x10` shape reached 102.9-110.36
TFLOP/s/GPU. On Aurora, the best AGPT-2B A/B result so far is
block-causal attention plus BF16 gradient reduction and
`reshard_after_forward=never` at **91.29 TFLOP/s/GPU** (`9227307`), only
2.6% below the record and above the cold Sunspot anchor rerun (87.05 raw,
87.70 filtered). The earlier multi-node runs used global FSDP and failed
(2 nodes/50 nodes) or collapsed (4-node 26.65, 8-node 10.14). Node-local
HSDP (`dp_shard=12`, `dp_replicate=NNODES`) fixes that: the tuned recipe
now reaches 81.93 (2 nodes), 79.08 (4 nodes), and 76.97 (8 nodes)
TFLOP/s/GPU, retaining 84.3% of the 1-node result at 8 nodes. The launcher
defaults multi-node jobs to HSDP and keeps `CCL_OP_SYNC=1`; async oneCCL is
20.8% slower at 2 nodes and 55.9% slower at 4 nodes. The 8K Qwen3-8B
experiments are documented in
`results/aurora-qwen3-modern-2026-12-17.md`; they do not beat either target.
The historical `agpt-2b` table in the parent rollup is a launcher/regression
baseline, not the representative modern-model result.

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
throughput or convergence. `qwen3_8b_2k_flex_mb4_c4` is the explicit
production-data counterpart; it keeps the same model and four-sequence
microbatch but streams `allenai/c4` from `DATASETS["c4"]`.
`muse_spark_debugmodel_512` is the exception to the 2K/tokenizer
convention: it uses the 512-token debug model, test tokenizer and test corpus,
and random initialization (no checkpoint).

| Family | Recipe | Flavor | Benchmark role | Parallelism |
|---|---|---|---|---|
| Qwen3 | `qwen3_0_6b_2k` | 0.6B dense | single-device / replicated-DP anchor | FSDP |
| Qwen3 | `qwen3_8b_2k` | 8B dense | headline dense model, SDPA control | FSDP |
| Qwen3 | `qwen3_8b_2k_flex` | 8B dense | packed-document FlexAttention tuning candidate | FSDP |
| Qwen3 | `qwen3_8b_2k_flex_mb2` | 8B dense | FlexAttention, two sequences per DP rank | FSDP |
| Qwen3 | `qwen3_8b_2k_flex_mb4` | 8B dense | FlexAttention, four sequences per DP rank | FSDP |
| Qwen3 | `qwen3_8b_2k_flex_mb4_c4` | 8B dense | production-data counterpart: streaming C4, four sequences per DP rank | FSDP |
| Qwen3 | `qwen3_8b_2k_flex_mb6` | 8B dense | FlexAttention, six sequences per DP rank; config-validated, not run | FSDP |
| Qwen3 | `qwen3_8b_2k_flex_fullremat` | 8B dense | FlexAttention + full activation recomputation | FSDP |
| Qwen3 | `qwen3_8b_2k_flex_fullremat_mb2` | 8B dense | full remat, two sequences per DP rank | FSDP |
| Qwen3 | `qwen3_8b_2k_tp2` | 8B dense | TP + sequence-parallel SDPA control | TP=2, FSDP |
| Qwen3 | `qwen3_8b_2k_flex_tp2` | 8B dense | packed-document Flex TP=2 counterpart | TP=2, FSDP |
| Qwen3 | `qwen3_32b_2k` | 32B dense | multi-node dense scaling | FSDP |
| Qwen3 | `qwen3_32b_2k_tp2` | 32B dense | explicit TP=2 multi-node variant; config-validated only | TP=2, FSDP |
| Qwen3 | `qwen3_30b_a3b_2k` | 30B-A3B MoE | MoE/expert-parallel bring-up | FSDP, EP sweep |
| Qwen3 | `qwen3_30b_a3b_2k_ep2` | 30B-A3B MoE | explicit TP=2/EP=2 multi-node variant; config-validated only | TP=2, EP=2, FSDP |
| Qwen3.5 | `qwen35_4b_2k` | 4B text-only | hybrid GDN; 20-step Sunspot smoke passes via native XPU fallback (correctness only) | FSDP |
| Qwen3.5 | `qwen35_35b_a3b_2k` | 35B-A3B text-only MoE | same hybrid-attention dependency as 4B; MoE configuration and native XPU fallback not yet validated | FSDP, EP sweep |
| Muse Spark | `muse_spark_debugmodel_512` | debug architecture | checkpoint-free architecture smoke; real full/sliding attention semantics | TP=2, FSDP=2, DP-replicate=3, EP=2 |

Every recipe in this table is architecture-only random initialization: the
smoke configs load tokenizer/config assets but no pretrained model weights.
In particular, `muse_spark_debugmodel_512` is a debug-geometry smoke and is not
evidence for an 816B-A42B real-weight run.

Qwen3/Qwen3.5 checkpoints are public (`Qwen/Qwen3-0.6B`, `Qwen/Qwen3-8B`,
`Qwen/Qwen3-32B`, `Qwen/Qwen3-30B-A3B`, `Qwen/Qwen3.5-4B`,
`Qwen/Qwen3.5-35B-A3B`). Production throughput runs must stage the matching HF
tokenizer/assets and use a fixed real token stream; the test assets are only
for bring-up.

### Implemented, but not yet ALCF-validated

| Family | Checkpoint / flavor | Source in fork | Gate |
|---|---|---|---|
| DeepSeek V4 | `deepseek-ai/DeepSeek-V4-Flash` (parameter total not checkpoint-verified) | `torchtitan/models/deepseek_v4/`; debug/CI path and full-scale test configs | debug/CI path exists; no validated production recipe, staged assets, or real-checkpoint adapter validation. `deepseek_v4_flash` in `torchtitan_recipes/tests/models/deepseek_v4.py` is a full-scale random-init test config (EP=1), not an ALCF benchmark recipe |
| DeepSeek V4 Pro | `deepseek-ai/DeepSeek-V4-Pro` (parameter total not checkpoint-verified) | same | same as Flash; Pro remains behind Flash bring-up, with unvalidated memory and parallelism requirements |
| DeepSeek V3 | `deepseek_v3_671b*` | `torchtitan_recipes/models/deepseek_v3.py` | verified recipe exists; ALCF run and current-path check |
| Muse Spark | `meta-models/Muse-Spark-Open-816B-A42B` (parameter total not checkpoint-verified) | `torchtitan_recipes/models/muse_spark.py`, `dist_moe_*_64/256/512` | native text/multimodal implementation, HF adapter, debug recipes, and 64/256/512-GPU configs with `_fake` geometry variants exist. `modern_pretrain.py` has only the random-init `muse_spark_debugmodel_512`. Real weights need staged gated assets and checkpoint parity; Dist-MoE recipes require Blackwell + `dist_moe`, so PVC/A100 needs a validated all-to-all or HybridEP plan |
| Muse Glimmer | 30B | `torchtitan_recipes/models/muse_glimmer.py` | recipe exists; ALCF run |
| Llama 3 | 8B / 70B | `torchtitan_recipes/models/llama3.py` | reference baseline |
| gpt-oss | 20B / 120B | `torchtitan/models/gpt_oss/` | pretrain recipe entry needed |

### Needs model implementation, not just a launcher

| Model | Hugging Face architecture | Why it is not in the runnable matrix |
|---|---|---|
| Inkling-2 Mini / Small | `Inkling2LoopForConditionalGeneration`, `Inkling2ForConditionalGeneration` (~26B / ~594B) | no torchtitan model implementation or validated adapter; new port + tokenizer + adapter + quantization path + HF numerical-parity tests required before any random-init recipe |
| Amazon Ergo | `ErgoForCausalLM` (~1.1T) | no torchtitan model implementation or validated adapter; new port + tokenizer + adapter + mxfp4 path + HF numerical-parity tests required before any random-init recipe |

Do not substitute a same-sized Llama/Qwen shape and call it Inkling or Ergo.
The model code, state-dict mapping, and numerical check are prerequisites.

See [`results/frontier-model-readiness-2026-12-16.md`](results/frontier-model-readiness-2026-12-16.md)
for the source-level readiness audit and exact next steps. As of the
2026-12-16 audit, no DeepSeek V4 or Muse Spark tokenizer/checkpoint assets
are staged in the local or Sunspot `assets/hf` trees; production recipes
must not be treated as runnable until their `hf_assets_path` exists and
checkpoint access is confirmed. Qwen3.5 tokenizer assets are staged; `attn_gym`
is installed but its GDN kernels are CUDA-only. A native XPU GDN fallback
passed the 20-step Sunspot smoke (`12488580`, exit 0), not a throughput
result; see `results/sunspot-qwen35-blocker-2026-12-16.md`. The audit's Aurora staging boundary is
superseded for Qwen3-8B: tokenizer/config and the modern fork are now staged
on Aurora for bring-up jobs `9219202`/`9219283`, but no frontier-model assets
are staged there.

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

### Aurora runtime

The modern recipe uses `dp_mesh_dims`, which requires PyTorch's FSDP SPMD
consumer. Aurora Frameworks `2026.1.0` ships torch
`2.13.0a0+gitcf30153`, which lacks that support and fails with
`ValueError: ... all parameters must be DTensors on the full SPMD mesh`.
Use the validated torch 2.15 XPU runtime instead:

```bash
# Login node: create the isolated benchmark-only package overlay.
LLM/training/torchtitan/pre/scripts/build_aurora_xpu215_env.sh

# Compute node: source the runtime and run one recipe.
source /path/to/staged/aurora_xpu215_env.sh
FORK=/path/to/torchtitan CONFIG=qwen3_8b_2k_flex_mb2 NPROC=12 \
  LLM/training/torchtitan/pre/scripts/run_modern_pretrain.sh

# Or submit the one-node runtime + one-step gate from the staged job dir:
qsub aurora_xpu215_verify.pbs
```

The base runtime is
`/lus/flare/projects/AuroraGPT/foremans/venvs/xpu-torch215`
(`2.15.0.dev20260915+xpu`). The overlay carries `spmd-types==0.3.1`,
`renderers==0.2.0`, `einops`, `torch_remat`, and `torch_checkpointing`; it does
not modify the shared venv. `aurora_xpu215_env.sh` preloads only the runtime's
`libur_loader.so.0`. Do **not** prepend the whole venv `lib` directory:
its `impi-rt` shadows Aurora's MPICH/PMIx and breaks `MPI_Init_thread`.

`build_aurora_modern_env.sh` remains a Frameworks torch 2.13 dependency
builder, but that runtime is not suitable for this FSDP SPMD recipe. Do not
use it as the modern benchmark runtime.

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

## Pass/fail criteria

- Correctness gate: recipe invariant tests and attention parity tests must
  pass; packed-document runs must not fall back to plain causal SDPA.
- Smoke gate: 20/20 steps, exit 0, finite loss and grad norm, no OOM, and a
  completed final metrics line. Smoke success says nothing about convergence.
- Performance gate: compare the same model, sequence length, and global token
  batch. Report steps 2–20 mean and median tokens/s/GPU with every excluded
  sample named. A >5% drop in median tokens/s/GPU or >10% increase in peak
  memory versus the same-config reference is a regression; smaller changes
  are within the current run-to-run/noise budget and need a repeat before
  acting.
- Production gate: a fixed real token stream, staged tokenizer, and data
  pipeline measurement are required before a smoke config becomes a
  production throughput result.

## Reporting

Use one markdown report per machine/date/model under `results/`, for example
`results/sunspot-qwen3-modern-2026-12-14.md` and
`results/aurora-modern-bringup-2026-12-16.md`. Follow the existing
`docs/benchmarks/` convention in the torchtitan fork: entity, hardware,
config, resolved config via `--print-config`, and a results table. Include
job IDs, exclusions, and caveats. Keep bring-up reports separate from
throughput reports until a run completes.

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
- [x] Run the winning Qwen3-8B packed-Flex/microbatch-2 config on Aurora.
      Frameworks `2026.1.0` / torch 2.13 cannot run this recipe: after the
      process-group timeout (`825a083445`) and mixed-precision (`510fcfade3`)
      compatibility fixes, `9223024` reached FSDP and failed because torch
      2.13 lacks the SPMD consumer. The validated path is the torch
      `2.15.0.dev20260915+xpu` runtime plus the isolated
      `spmd-types==0.3.1` overlay, with torch-2.15 compatibility fixes
      `cc550eb08` and `d8d8bc5f7`; see the Aurora runtime section above.
      `9223629` completed 20/20 steps at 1,423.8 tps/GPU mean (1,426.0
      median), 22.02% MFU, 33.16 GiB (51.83%), final loss 8.64666, exit 0.
      See `results/aurora-qwen3-modern-2026-12-17.md`.
      Earlier, `9219202` failed on missing `grain`, `9219240` exposed the
      torch-2.16 venv's SYCL/runtime mismatch, and `9222785` stopped at the
      torch-2.13 mixed-precision gap. See
      `results/aurora-modern-bringup-2026-12-16.md`.
- [x] Stage matching Qwen3/Qwen3.5 HF tokenizer assets for all runnable
      recipes; see `results/sunspot-asset-staging-2026-12-16.md`.
- [x] Qwen3.5-4B: complete the 20-step smoke on the native XPU GDN fallback.
      `12488580` passed all 20 steps (final loss 8.11766, 52.65 GiB,
      228 tokens/s/GPU median post-warmup); `attn_gym` GDN remains CUDA-only and
      the fallback is not a throughput configuration. Jobs `12488392` and
      `12488400` failed first on missing `attn_gym`, then on its CUDA-only
      short-convolution validation; see
      `results/sunspot-qwen35-blocker-2026-12-16.md`.
- [ ] Qwen3.5-35B-A3B: validate the MoE configuration and exercise the
      native XPU GDN fallback end to end. The 4B smoke does not cover it.
- [x] Add the production-data counterpart `qwen3_8b_2k_flex_mb4_c4`
      (config-validated; no production throughput run claimed yet).
- [x] Add Qwen3-32B and Qwen3-30B-A3B multi-node recipes with explicit TP/PP/EP
      (`qwen3_32b_2k_tp2`, `qwen3_30b_a3b_2k_ep2`; config-validated only).
- [ ] Decide canonical dataset(s) for pre-training runs (OLMo-mix-1124 streaming
      vs. a small fixed packed set for pure throughput).
- [ ] Confirm dataset staging path on Polaris/Sirius.
- [x] Define pass/fail thresholds for correctness, smoke, performance
      regression, and production readiness (see above).
- [ ] DeepSeek V4 Flash/Pro: add validated production recipes after debug
      smoke, staged assets, and real-checkpoint adapter parity.
- [x] Muse Spark: checkpoint-free debug architecture smoke on Sunspot.
- [ ] Muse Spark: validate the 816B-A42B architecture on a multi-node
      allocation; real-weight runs additionally need the gated checkpoint,
      checkpoint parity, and a non-Blackwell EP plan for PVC/A100.
- [ ] Inkling-2 / Ergo: implement and numerically validate model support before
      adding them to the runnable matrix.
