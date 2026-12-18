# Frontier model readiness — 2026-12-16

Scope: DeepSeek V4 Flash/Pro, Muse Spark 816B-A42B, Inkling-2 Mini/Small, and
Amazon Ergo for the ALCF TorchTitan pre-training matrix. This is a source and
asset readiness audit, not a hardware or convergence report. It contains no
hardware results.

Evidence base:

- TorchTitan fork: `/Users/sam/checkouts/modern-bench`, branch
  `fix/ezpz-rl-passconfig`, HEAD `732068897`.
- Sunspot manual-sync copy (no `.git`):
  `/lus/tegu/projects/datascience/foremans/torchtitan-par-2026-12-14`.
- Benchmark claims audited: `LLM/training/torchtitan/pre/README.md` in
  `alcf4_aibenchmarks`.
- Staged assets checked locally and on Sunspot. Aurora asset staging was not
  inspected; no Aurora readiness is implied here.

**Random-init versus real-weight:** “architecture-only” below means a model is
constructed from a flavor and trained/smoke-tested from random initialization;
it does not load a released checkpoint. “Geometry-only” means the configuration
is built or exercised with a fake/simulated backend, without claiming a
production hardware run. A “real-weight” run requires the released HF
checkpoint/tokenizer, a validated state-dict mapping, and numerical checks
against the HF model. No family in this report currently has a supportable
real-weight ALCF benchmark claim.

## Summary

| Family | Implementation and config evidence | Highest demonstrated readiness | Real-weight readiness | Smallest credible next step |
|---|---|---|---|---|
| DeepSeek V4 Flash / Pro | Full native model, flavors, HF adapter, debug and full-scale test configs | Debug architecture/CI path; Flash/Pro configs exist but are not production recipes or scale-validated | Blocked: no staged assets, no numerical checkpoint validation, unproven scale/parallelism | Build/print the existing debug and Flash/Pro configs, then run the debug smoke; stage tokenizer/config and validate adapter keys before any weight run |
| Muse Spark 816B-A42B | Full native text/multimodal model, HF adapter, debug recipes, production and FakePG recipe family | Random-init debug benchmark entry; 64/256/512-GPU geometry recipes with `_fake` variants | Blocked: gated checkpoint/tokenizer not staged; no real-checkpoint parity or scale run; Dist-MoE path is Blackwell-only | Exercise a `_fake` production geometry recipe, then stage gated assets and run an HF parity check on an allocation sized for the checkpoint |
| Inkling-2 Mini / Small | No TorchTitan model, adapter, recipe, test, registry, or benchmark entry found | None; architecture-only support does not exist | Blocked on implementation first, then assets and NVFP4 handling | Make a scope decision; if accepted, build an HF numerical-parity harness and a minimal text-only debug port before any benchmark recipe |
| Amazon Ergo | No TorchTitan model, adapter, recipe, test, registry, or benchmark entry found | None; architecture-only support does not exist | Blocked on implementation first, then assets and mxfp4 handling | Make a scope decision; if accepted, build an HF numerical-parity harness and a minimal debug port before any benchmark recipe |

## 1. DeepSeek V4 Flash / Pro

### Implementation and registry

- Native implementation:
  `/Users/sam/checkouts/modern-bench/torchtitan/models/deepseek_v4/`.
  Relevant files are `model.py`, `attention.py`, `compressor.py`, `mhc.py`,
  `mtp.py`, `moe.py`, `sharding.py`, `state_dict_adapter.py`, and
  `flavors.py`. The implementation includes compressed/sparse attention,
  compressor/indexer modules, mHC, MTP, and MoE; it is not a Llama/Qwen shape
  substitution.
- Model entry point and registry:
  `torchtitan/models/deepseek_v4/flavors.py:1164-1167` defines
  `MODEL_FLAVORS = {"debugmodel", "deepseek_v4_flash", "deepseek_v4_pro"}`;
  `build_model_config(flavor=...)` is the entry point. Both production flavor
  names therefore exist, but registry presence is not evidence of a validated
  training recipe.
- The model README,
  `torchtitan/models/deepseek_v4/README.md`, explicitly says Flash and Pro
  remain available through `build_model_config` and that “no unverified full
  training recipes are shipped for them.” It also says checkpoint compatibility
  and larger-scale convergence validation remain prerequisites for production
  recipes.

### Config and geometry recipes

- Test/debug recipes: `torchtitan_recipes/tests/models/deepseek_v4.py`.
  - `deepseek_v4_debugmodel` (line 292): debug flavor, DistMuon + AdamW,
    `c4_test`, 10 steps, EP=1 by default.
  - `deepseek_v4_debugmodel_fsdp4_ep4` (line 347): FSDP4/EP4, one step.
  - `deepseek_v4_mtp_debugmodel` (line 360): one MTP layer and
    `MTPLossWrapper`.
  - `deepseek_v4_flash` (line 416) and `deepseek_v4_pro` (line 464): full-scale
    random-init configurations with EP=1, 10 steps, and `c4_test`. These are
    test configs, not tuned or validated ALCF production recipes.
- Integration coverage: `tests/integration_tests/models.py` defines
  `deepseek_v4_debugmodel_fsdp2_tp2_ep2_pp2` (line 225) and
  `deepseek_v4_mtp_debugmodel_fsdp4_ep4` (line 250), registered at lines
  708-721.
- Unit coverage: `tests/unit_tests/cpu/models/deepseek_v4/` contains
  `test_deepseek_v4_dsa.py`, `test_deepseek_v4_mhc.py`,
  `test_deepseek_v4_moe.py`, `test_deepseek_v4_mtp.py`,
  `test_deepseek_v4_pipeline.py`, and `test_deepseek_v4_flops.py`.
- Flash geometry in `flavors.py:878-1020`: dim 4096, 43 layers, vocab 129,280,
  64 heads, head dim 512, 256 experts, top-6, one shared expert, MoE
  intermediate dim 2048, default/maximum recipe context 4096. Pro geometry in
  `flavors.py:1021-1162`: dim 7168, 61 layers, vocab 129,280, 128 heads,
  384 experts, top-6, MoE intermediate dim 3072, default/maximum recipe
  context 4096.
- There is **no** `deepseek_v4` entry in
  `torchtitan_recipes/benchmarks/modern_pretrain.py`; that module currently
  contains Qwen3, Qwen3.5, and `muse_spark_debugmodel_512` only. A test recipe
  must not be presented as an ALCF benchmark entry.
- Optimizer constraint: `_DeepSeekV4TrainerConfig` in
  `torchtitan_recipes/tests/models/deepseek_v4.py:278-290` rejects DistMuon
  when TP > 1 or PP > 1. Flash/Pro at scale therefore need a validated
  FSDP/EP plan within that constraint or a separately validated non-DistMuon
  optimizer path.

### State-dict / HF adapter support

- `torchtitan/models/deepseek_v4/state_dict_adapter.py` defines
  `DeepSeekV4StateDictAdapter(DeepSeekV3StateDictAdapter)` with `to_hf` and
  `from_hf` (lines 20, 176, 217).
- The mapping covers attention, norms, routed/shared experts, router bias,
  mHC keys, MTP remapping between native `mtp_layers.N` and HF `mtp.N`,
  compressor/indexer keys, and `tid2eid` conversion. This is substantive
  adapter support, not a stub.
- The adapter has not been numerically round-trip validated against released
  DeepSeek V4 safetensors in this environment. Structural mappings and unit
  tests do not establish checkpoint parity, correct quantization handling, or
  convergence.

### Tokenizer and assets

- No DeepSeek V4 tokenizer, config, or weights are staged in the local fork
  (there is no local `assets/hf` directory) or under the Sunspot copy's
  `assets/hf`; the Sunspot staged assets are Qwen3-0.6B and Qwen3-8B only.
- Relevant HF repository IDs named by the existing matrix are
  `deepseek-ai/DeepSeek-V4-Flash` and `deepseek-ai/DeepSeek-V4-Pro` (the
  readiness investigation also found `-0731` and `-0813` variants).
  Availability of repository IDs is not evidence that ALCF jobs can access
  them. License/gating terms, exact checkpoint revisions, sizes, and download
  requirements were not verified from this host.
- The `~291B` Flash and `~1.6T` Pro totals in `pre/README.md` are not verified
  against checkpoint metadata and should be treated as estimates.

### Exact blockers

1. No staged DeepSeek tokenizer/config/checkpoint on the audited systems.
2. No real-checkpoint `to_hf`/`from_hf` round-trip or HF numerical-parity
   result; `torchtitan/models/deepseek_v4/README.md` calls out checkpoint
   compatibility as unfinished validation.
3. Flash/Pro full-scale configs use EP=1 and an untested scale path; memory,
   sharding, communication, and allocation requirements are unproven.
4. DistMuon currently requires TP=1 and PP=1, constraining the viable
   full-scale parallelism plan.
5. Sparse-attention/indexer kernels are CUDA-oriented; the XPU path is
   unverified. The ROCm integration skip list also identifies these kernels as
   CUDA-only (`tests/integration_tests/hardware_skips/skipped_tests.toml`).
6. No production benchmark recipe exists in `modern_pretrain.py`, and no
   real-data or convergence claim is supportable.

### Smallest credible next step

First, without claiming a benchmark, resolve and inspect the existing configs
(`deepseek_v4_debugmodel_fsdp4_ep4`, the integration debug config, and
`deepseek_v4_flash --print-config`) and run the debugmodel smoke on the target
software stack. This is an **architecture-only random-init** check. In
parallel, stage only the Flash tokenizer/config and checkpoint index, then run
a key-set/shape validation of `DeepSeekV4StateDictAdapter` before downloading
or attempting a full weight load. Only after those gates should a Flash
real-weight, single-node numerical check be attempted; Pro should remain out
of scope until Flash has a validated adapter, parallelism plan, and allocation
budget.

## 2. Muse Spark 816B-A42B

### Implementation and registry

- Native implementation:
  `/Users/sam/checkouts/modern-bench/torchtitan/models/muse_spark/`, including
  `model.py`, `flavors.py`, `moe.py`, `state_dict_adapter.py`, `tokenizer.py`,
  `renderer.py`, `vision_encoder.py`, `audio_encoder.py`, and `sharding.py`.
  It includes text and multimodal (`_mm`) paths, NaViT vision, audio, MoE,
  and native tokenizer support.
- Flavor registry: `torchtitan/models/muse_spark/flavors.py:1087-1110`
  defines `debugmodel`, `debugmodel_mm`, `816B-A42B`, and `816B-A42B_mm`;
  `build_model_config` begins at line 1120. Production flavors default to
  32,768 context and accept up to 1,048,576.
- Production geometry in `flavors.py:1025-1085`: dim 8192, 62 layers, vocab
  202,048, 128 query heads / 16 KV heads, head dim 64, 256 experts with top-8,
  compressed MoE dim 4096, sliding window 2048, global attention every fourth
  layer, and output softcap. `torchtitan/models/muse_spark/README.md` documents
  these flavors and the checkpoint requirement.

### Config and geometry recipes

- Production recipes: `torchtitan_recipes/models/muse_spark.py`.
  - `muse_spark_816b_a42b` (line 249) is the full-parameter continuation base
    config; its docstring says it is not verified as a recipe on its own and
    requires staged `meta-models/Muse-Spark-Open-816B-A42B` assets.
  - BF16 Dist-MoE SPMD recipes and FakePG variants are at lines 541-598:
    `muse_spark_816b_a42b_dist_moe_bf16_spmd_64`,
    `..._64_fake`, `..._256`, `..._256_fake`, `..._512`, and `..._512_fake`.
    The `_fake` variants use FakePG and are **geometry-only**; they are not
    real-weight or production hardware validation.
  - SFT/RL recipes also exist in `torchtitan_recipes/sft/slake.py` and
    `torchtitan_recipes/rl/dapo_math.py`, but they do not establish base-model
    pre-training readiness and have the same asset/scale prerequisites.
- Debug recipes: `torchtitan_recipes/tests/models/muse_spark.py` defines
  `muse_spark_debugmodel`, `muse_spark_debugmodel_hybridep`,
  `muse_spark_debugmodel_with_cp`, Dist-MoE BF16/MXFP8 variants, and
  `muse_spark_debugmodel_mm` (lines 79-207).
- Benchmark entry: `torchtitan_recipes/benchmarks/modern_pretrain.py:286`
  defines `muse_spark_debugmodel_512`. It explicitly constructs the
  `debugmodel` flavor with random initialization and a test tokenizer/corpus;
  it does not load 816B weights or the released tokenizer. The fork's
  `muse_spark_debugmodel_512` is the only frontier-family entry in the
  benchmark module.
- Integration and unit evidence includes
  `tests/integration_tests/models.py:573-604` and
  `tests/unit_tests/cpu/models/muse_spark/` (`test_state_dict_adapter.py`,
  `test_tokenizer.py`, `test_renderer.py`, `test_audio_encoder.py`,
  `test_navit_encoder.py`).

### State-dict / HF adapter support

- `torchtitan/models/muse_spark/state_dict_adapter.py:124` defines
  `MuseSparkStateDictAdapter(MoEStateDictAdapter)` with `to_hf` and `from_hf`
  at lines 634 and 704.
- It builds explicit native/checkpoint key metadata, validates mapped,
  missing, unexpected, and modality keys (`_validate_checkpoint_key_set`, line
  575), validates the safetensors index (`_validate_checkpoint_index`, line
  589), checks tensor shapes, handles fused expert `w13`/`gate_up_proj`
  layout, and permutes Q/K RoPE ordering between native and HF layouts.
- `tests/unit_tests/cpu/models/muse_spark/test_state_dict_adapter.py` provides
  round-trip coverage against synthetic metadata/tensors. It is not a
  numerical validation against the released 816B checkpoint, whose weights
  are not staged.

### Tokenizer and assets

- Production recipes hard-code
  `_MUSE_SPARK_HF_ASSETS_PATH = "./assets/hf/Muse-Spark-Open-816B-A42B"` in
  `torchtitan_recipes/models/muse_spark.py:68`. That directory is absent
  locally and on the audited Sunspot copy.
- `torchtitan/models/muse_spark/tokenizer.py` provides `MuseSparkTokenizer`;
  `flavors.py:122-146` defines released `MUSE_SPARK_SPECIAL_TOKENS` and a
  separate `MUSE_SPARK_DEBUG_SPECIAL_TOKENS` mapping. The adjacent TODO states
  that the released Muse special tokens are missing from
  `tests/assets/tokenizer`, which is why the debug mapping exists.
- Production use therefore needs the gated HF tokenizer and its special-token
  metadata, not merely the debug test tokenizer. The released HF repository is
  `meta-models/Muse-Spark-Open-816B-A42B`; checkpoint access/gating and the
  roughly 1.6 TB-class staging requirement must be resolved before a
  real-weight run. The README's `~822B total` is an estimate, not a verified
  checkpoint-size measurement.

### Exact blockers

1. Gated checkpoint and tokenizer are not staged on the audited systems; no
   real-checkpoint key-set/index or tensor-parity validation has run.
2. No validated 816B allocation/parallelism point exists. The production
   recipe family spans 64-512 GPUs and 32K-192K contexts, which is a separate
   bring-up effort from the one-node debug smoke.
3. Dist-MoE requires Blackwell GPUs and the optional `dist_moe` package
   (`torchtitan/models/muse_spark/README.md`, “Dist-MoE scale recipes”). It is
   not a Sunspot/Aurora PVC or Polaris/Sirius A100 path. On non-Blackwell
   systems, the standard all-to-all EP path (or HybridEP where supported) must
   be validated instead.
4. Production constraints from the model README include TP >= EP, TP dividing
   the 16 KV heads, EP dividing 256 experts and the relevant rank product,
   and accelerator graphs disabled for standard all-to-all EP/DeepEP. These
   constraints must be reflected in any ALCF recipe.
5. Only the debug model has an ALCF benchmark entry; there is no 816B
   production entry in `modern_pretrain.py` and no validated real-data path.

### Smallest credible next step

First run the existing `muse_spark_816b_a42b_dist_moe_bf16_spmd_64_fake`
(or `_256_fake`) configuration as a **geometry-only** check, then write an
ALCF-specific non-Blackwell EP recipe rather than assuming the Dist-MoE recipe
can run on PVC/A100. In parallel, obtain gated access and stage the released
tokenizer/config/index at the recipe's `hf_assets_path`; validate
`MuseSparkStateDictAdapter` against the real index and a bounded set of real
checkpoint tensors before attempting a full load. The first real-weight gate
should be an HF-versus-native numerical forward/adapter check on an allocation
that can hold the sharded checkpoint, not a throughput benchmark.

## 3. Inkling-2 Mini / Small

### Implementation, config, and registry status

- No Inkling-2 implementation was found under
  `/Users/sam/checkouts/modern-bench/torchtitan/models/`,
  `torchtitan_recipes/`, or the model test trees. There is no model directory,
  `build_model_config`, `MODEL_FLAVORS` entry, state-dict adapter, tokenizer
  integration, debug recipe, integration test, or `modern_pretrain.py` entry.
  Search hits for “inkling” are unrelated dataset/run-ledger references such
  as `inkling-distill`, not model support.
- Consequently there is no architecture-only random-init recipe today, and no
  basis for a real-weight claim.

### HF architecture facts that drive the port

- `thinkingmachines/Inkling-2-Mini`: `inkling2_loop` /
  `Inkling2LoopForConditionalGeneration`; 24 layers, hidden size 2304,
  24 query heads / 8 KV heads, head dim 128, 128 experts with top-8, and a
  looped core (layers 6-17 repeated three times). It is multimodal,
  NVFP4-quantized, and has a 1M-token context in the HF description.
- `thinkingmachines/Inkling-2-Small`: `Inkling2ForConditionalGeneration`,
  48-layer MoE, multimodal and NVFP4-native. The existing README's approximate
  `~26B` / `~594B` labels are not a substitute for a checked config/checkpoint
  parameter count.
- The looped/shared-weight repeated layers, multimodal towers, and NVFP4
  checkpoint layout are material implementation requirements. A same-sized
  dense or generic MoE config is not Inkling-2.

### State-dict, tokenizer, and assets

- No native state-dict mapping, tokenizer plumbing, parity tests, staged HF
  assets, or quantization/dequantization path exists in the fork for this
  architecture.
- TorchTitan has NVFP4-related infrastructure elsewhere, but no evidence in
  this audit establishes that it supports Inkling-2's exact checkpoint layout.
  That must be proven rather than assumed.

### Exact blockers

1. No model implementation or registry/config entry.
2. No adapter, tokenizer integration, tests, debug recipe, or benchmark entry.
3. Looped shared-weight execution and multimodal semantics require new model
   code and numerical references, not only a launcher.
4. NVFP4 weights require a validated dequantization or native quantized-kernel
   path.
5. No staged tokenizer/checkpoint and no HF numerical-parity harness.

### Smallest credible next step

First obtain an explicit scope decision: Inkling-2 is an implementation
project, not a bring-up checkbox. If accepted, build a small HF parity harness
around the released Mini config/checkpoint (starting text-only, with the loop
explicitly represented), then add a minimal `torchtitan/models/inkling2/`
debug flavor, adapter, tokenizer support, and CPU/unit parity tests. Only
after parity should a debug random-init recipe be proposed; real-weight and
benchmark work follow separately. Small should not be started until Mini's
loop/adapter/quantization path is proven.

## 4. Amazon Ergo

### Implementation, config, and registry status

- No Ergo implementation was found under
  `/Users/sam/checkouts/modern-bench/torchtitan/models/`,
  `torchtitan_recipes/`, or the model test trees. There is no model directory,
  flavor registry, adapter, tokenizer integration, recipe, test, or benchmark
  entry. Ergo has no architecture-only random-init path today.

### HF architecture facts that drive the port

- `Amazon-FMR/Ergo`: `ErgoForCausalLM`, model type `ergo`, approximately 1.1T
  total / 55B active parameters in the HF description, 64 layers, hidden size
  8192, 256 experts with top-8, sigmoid routing and DeepSeek-style load
  balancing, vocab 262,144, local window 512, global attention every fourth
  layer, no RoPE on global layers, and a 1M-token context.
- The released weights are mxfp4-quantized. The architecture has motifs in
  common with Muse Spark and DeepSeek V4 (sigmoid-top-k MoE and alternating
  global/local attention), but those implementations are not drop-in Ergo
  ports: norms, dense/MoE layout, routing details, RoPE usage, and other
  parameters differ.

### State-dict, tokenizer, and assets

- No Ergo state-dict mapping, tokenizer integration, parity tests, staged HF
  assets, or mxfp4 dequantization path exists in the fork.
- As with Inkling-2, quantization support elsewhere in TorchTitan is not
  evidence of compatibility with Ergo's released checkpoint layout.

### Exact blockers

1. No model implementation, registry/config entry, adapter, tokenizer, tests,
   or recipes.
2. Architecture-specific MoE/attention/norm behavior requires a new port and
   numerical reference; borrowing a similar flavor would be invalid.
3. mxfp4 weights need a proven dequantization or native quantized execution
   path.
4. No staged assets and no HF parity harness.

### Smallest credible next step

Make the same scope decision as for Inkling-2. If accepted, begin with an HF
numerical-parity harness and a minimal text-only debug flavor under a new
`torchtitan/models/ergo/` directory, using Muse Spark/DeepSeek V4 only as
implementation references. Add the adapter, tokenizer, and unit parity tests
before creating a random-init debug recipe; defer any real-weight or benchmark
claim until the mxfp4 load path and architecture parity are demonstrated.

## Corrections to `pre/README.md`

Do not edit the README as part of this audit; apply the following wording in a
separate documentation change.

1. **DeepSeek V4 Flash row — replace the `Source in fork` / `Gate` wording.**
   - Current implication: the family is merely “implemented” and waiting for
     an ALCF run.
   - Precise replacement for the row's gate:
     **“Debug/CI path and full-scale architecture flavors exist; no validated
     production recipe, staged tokenizer/checkpoint, or real-checkpoint
     adapter validation. `deepseek_v4_flash` in
     `torchtitan_recipes/tests/models/deepseek_v4.py` is a full-scale
     random-init test config (EP=1), not an ALCF benchmark recipe. First run
     debug smoke and config/adapter checks; then add a validated production
     recipe and real-weight parity gate.”**
   - For Pro, use the same wording with `deepseek_v4_pro`, and add:
     **“Pro remains behind Flash bring-up; its full-scale memory and
     parallelism requirements are unvalidated.”**

2. **Muse Spark row — replace the gate with an explicit readiness split.**
   - Precise replacement:
     **“Native text/multimodal implementation, HF adapter, debug recipes, and
     64/256/512-GPU recipe configs with `_fake` geometry variants exist.
     `modern_pretrain.py` contains only `muse_spark_debugmodel_512`, which is
     random-init/test-tokenizer architecture smoke, not an 816B real-weight
     run. Production requires staged gated HF assets and real-checkpoint
     parity. Dist-MoE recipes require Blackwell + `dist_moe`; PVC/A100
     bring-up needs a validated standard all-to-all or HybridEP plan with
     TP >= EP.”**
   - The existing checked item “Run Muse Spark debug architecture smoke on
     Sunspot” is consistent with repository history, but it must remain
     labeled checkpoint-free/random-init and must not be cited as 816B or
     real-weight validation.

3. **Add an explicit matrix-wide weight-status sentence immediately after the
   runnable-smoke table.**
   - Insert:
     **“Every recipe in this table is architecture-only random initialization:
     the smoke configs load tokenizer/config assets but no pretrained model
     weights. In particular, `muse_spark_debugmodel_512` is a debug-geometry
     smoke and is not evidence for an 816B-A42B real-weight run.”**

4. **Qualify parameter totals instead of presenting them as verified facts.**
   - Replace `DeepSeek-V4-Flash (~291B total)`,
     `DeepSeek-V4-Pro (~1.6T total)`, and
     `Muse-Spark-Open-816B-A42B (~822B total)` with wording such as
     **“parameter total not re-verified against checkpoint metadata”**, or
     retain the numbers explicitly prefixed by **“rough architecture
     estimate; not checkpoint-verified.”** Do not use these estimates as
     allocation-sizing inputs without checking the released configs/indexes.

5. **Add an explicit asset-availability note near the model matrix.**
   - Insert:
     **“As of 2026-12-16, no DeepSeek V4 or Muse Spark tokenizer/checkpoint
     assets are staged in the audited local or Sunspot `assets/hf` trees;
     Sunspot has Qwen3-0.6B and Qwen3-8B assets only. Aurora staging was not
     audited. Production recipes must not be treated as runnable until their
     `hf_assets_path` exists and checkpoint access is confirmed.”**

6. **Retain the Inkling-2 / Ergo “Needs model implementation” rows.** Their
   core claim is accurate: no model implementation or validated adapter was
   found. Strengthen the gate to say **“new architecture port + tokenizer +
   adapter + quantization path + HF numerical-parity tests are prerequisites;
   no random-init recipe exists yet.”** Also retain the prohibition on
   substituting a same-sized Llama/Qwen shape.

## Bottom line

- **DeepSeek V4:** substantial architecture and adapter work exists, with
  debug-oriented coverage. Flash/Pro configs are not production recipes;
  random-init config construction is the current ceiling, and real weights
  remain blocked on assets, adapter validation, and a viable scale plan.
- **Muse Spark:** the broadest frontier recipe coverage, including production
  geometry configs and a debug benchmark entry. The existing debug artifact
  is architecture-only/random-init; 816B real-weight work remains gated by
  checkpoint/tokenizer access, parity validation, allocation size, and the
  Blackwell-only Dist-MoE restriction.
- **Inkling-2 and Ergo:** no TorchTitan implementation exists. Their next step
  is a scoped model-port and numerical-parity project, not a launcher or
  benchmark submission.