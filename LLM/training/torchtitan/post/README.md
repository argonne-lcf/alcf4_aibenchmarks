# Post-training Benchmarks (TorchTitan)

Status: **scaffold + one untested smoke script** — nothing in this directory
has been executed on hardware yet. Treat the first submission of any script
here as bring-up, not as a benchmark.

Paths into post-training from the torchtitan side: the upstream-style RL
stack (`torchtitan.rl` — Monarch actors + TorchStore policy sync + vLLM or
HF-generate; trainer + generator are separate process groups), the recipe
registry in `torchtitan_recipes/` (SFT, decision FT, RL), and the XPU-validated
AuroraGPT fork overlay under `torchtitan/experiments/ezpz/` (SFT via
`train_sft.py`, GRPO via `rl/`).

## Runnable scripts

| Script | Status | What it is |
|---|---|---|
| `scripts/rl_grpo_qwen3_0_6b_aurora.pbs` | **UNTESTED** | Single-node GRPO smoke: upstream recipe `rl_grpo_qwen3_0_6b_varlen` (alphabet-sort task), self-launching `torchtitan.rl.train`. Aurora `debug` queue, 1 node. |

```bash
qsub -v FORK=/path/to/torchtitan,VENV=/path/to/venv,\
HF_ASSETS=/path/to/Qwen3-0.6B \
  /abs/path/to/alcf4_aibenchmarks/LLM/training/torchtitan/post/scripts/rl_grpo_qwen3_0_6b_aurora.pbs
```

The recipe defaults to `./assets/hf/Qwen3-0.6B` relative to the fork root; the
script symlinks `$HF_ASSETS` there if you pass it. `torchtitan.rl.train`
self-launches via Monarch — do **not** wrap it in torchrun/srun. The loader
accepts only `--module/--config/--override/--comm-backend/--output-dir/
--resume-step/--print-config`; there is no `--hf-assets-path` flag. Use
`EXTRA=--print-config` to dump the resolved config before burning a
node-hour. Success criterion: `Train | Step` lines in the log and reward
rising above a flat-zero baseline.

Prerequisites (not handled by the script):

- Fork checkout at `FORK` with `torchtitan` + `torchtitan_recipes` importable
  (or pass `VENV=`).
- HF snapshot of `Qwen/Qwen3-0.6B` (tokenizer + safetensors).
- A generator backend the recipe expects. The default `rl_grpo_qwen3_0_6b_varlen`
  uses the in-tree generator path; the Aurora/Sunspot-validated production
  stack (monarch + TorchStore + **vLLM built for XPU**) is what
  `torchtitan/experiments/ezpz/rl/multihost_train_upstream.py` uses. If the
  default recipe fails on XPU, fall back to the validated 2-host path in
  `../../ezpz/post/scripts/grpo_agpt2b_sunspot.pbs` (AuroraGPT-2B, not Qwen3).
- 6 XPU tiles (TP=4 generator + TP=2 trainer) fit on one Aurora node.

## SFT

| Model | Recipe config | Module | Notes |
|---|---|---|---|
| Muse Spark 816B-A42B | `muse_spark_816b_a42b_slake_lora_decoder_sft`, `..._vision_decoder_sft`, `..._full_vision_lora_decoder_sft` | `torchtitan_recipes.sft.slake` | SLAKE medical VQA, LoRA; largest post-training target |
| Muse Spark 816B-A42B (ultradata) | `_ultradata_lora_sft_transform` path in `muse_spark.py` | `torchtitan_recipes.models.muse_spark` | GB300-oriented LoRA SFT recipe |
| AuroraGPT-2B | SFT recipes under `experiments/ezpz/rl/` (`train_sft.py`, `datasets_sft.py`) | `torchtitan/experiments/ezpz/rl/` | Used for the 2B post-training runs (checkpoint-900 lineage) |
| Qwen3 1.7B (decision) | `qwen3_1_7b_decision` | `torchtitan_recipes.decision.qwen3` | Typed-decision FT, 600-step full FT, single-node reference |
| Qwen3 14B | (no dedicated SFT recipe yet; reuse `torchtitan_recipes.models.qwen3` + SFT data path) | — | gap, see below |

Benchmark axes: LoRA vs full FT, sequence length, global batch, nodes,
compile on/off. Metric: tokens/s/GPU, time-to-N-steps, peak memory, and
(for the decision recipe) post-FT accuracy as a correctness gate.

## RL (GRPO)

Entry point: `torchtitan.rl` (upstream-style RL with Monarch actors +
TorchStore policy sync + vLLM generation), plus the XPU-validated wrapper
under `torchtitan/experiments/ezpz/rl/`.

| Model | Recipe config | Module | Notes |
|---|---|---|---|
| Qwen3-0.6B | `rl_grpo_qwen3_0_6b_varlen`, `..._no_compile`, `..._flex`, `..._batch_invariant`, `..._sglang` | `torchtitan_recipes.rl.alphabet_sort` | Smallest GRPO smoke/bench target; alphabet-sort task; **scripted, untested — see above** |
| Qwen3-1.7B | `rl_grpo_qwen3_1_7b`, `rl_grpo_qwen3_1_7b_search_r1` | `torchtitan_recipes.rl.alphabet_sort`, `...rl.search_r1` | Search-R1 retrieval task |
| Qwen3-4B | `rl_dapo_qwen3_4b_math_8k`, `rl_dapo_qwen3_4b_verifiers_8k` | `torchtitan_recipes.rl.dapo_math`, `...verifiers_dapo_math` | DAPO math, 8K/32K context |
| Qwen3-5.9B / 9B | `rl_grpo_qwen3_5_9b_varlen`, `rl_grpo_qwen3_5_9b_geometry3k`, `rl_grpo_qwen35_9b_terminal_bench` | `rl.alphabet_sort`, `rl.geometry3k`, `rl.verifiers_terminal_bench` | Qwen3.5 9B line |
| Qwen3-14B | `rl_grpo_qwen3_14b` | `torchtitan_recipes.rl.alphabet_sort` | |
| Qwen3-30B-A3B (MoE) | `rl_grpo_qwen3_30b_a3b_varlen`, `rl_dapo_qwen3_30b_a3b_math_8k`, `rl_grpo_qwen3_30b_a3b_deepep_search_r1_perf` | `rl.alphabet_sort`, `rl.dapo_math`, `rl.search_r1` | MoE RL at scale |
| Qwen3.5-27B | `rl_grpo_qwen3_6_27b_varlen_perf` | `torchtitan_recipes.rl.alphabet_sort` | |
| Qwen3.5-35B-A3B | `rl_grpo_qwen35_35b_a3b_terminal_bench` | `torchtitan_recipes.rl.verifiers_terminal_bench` | |
| GPT-OSS 20B | `rl_grpo_gpt_oss_20b_varlen` | `torchtitan_recipes.rl.alphabet_sort` | MXFP4 MoE |
| Muse Glimmer 30B | `rl_grpo_muse_glimmer_30b_search_r1`, `rl_grpo_muse_glimmer_30b_terminal_bench` | `rl.search_r1`, `rl.verifiers_terminal_bench` | |
| Muse Spark 816B-A42B | `rl_muse_spark_816b_a42b_slake_lora_gb300` | `torchtitan_recipes.rl.slake` | SLAKE VQA GRPO, LoRA; GB300-class target |
| AuroraGPT-2B | AuroraGPT GRPO path (`experiments/ezpz/rl/`, xpu_trial; `train_grpo.py`) | `torchtitan/experiments/ezpz/rl/` | The only RL path exercised on Aurora/Sunspot XPUs so far (TRL-era and Monarch+TorchStore+vLLM); see `docs/production/rl/` in the fork |

RL benchmark axes: nodes (trainer + generator placement), rollouts/step,
`max_rollout_tokens`, vLLM vs HF generate, LoRA vs full FT, sync vs async
generation. Metrics: rollout tokens/s, training tokens/s, iteration wall time,
reward vs step (to confirm the run is learning, not just fast), peak memory on
both trainer and generator.

Reference points (from the fork's `docs/production/rl/`): two-host Sunspot
Monarch+TorchStore+vLLM run (`12478711`) validated multi-host GRPO end-to-end;
alphabet-sort reward 0.4 → 0.9 over 1000 steps on a small model. Use these as
smoke tests before any throughput measurement.

## DPO

Status: **not yet supported upstream in this fork.** There is no DPO recipe in
`torchtitan_recipes/`; the only preference-style path is the typed-decision
SFT recipe (`torchtitan_recipes.decision.qwen3`), which is not DPO.

Plan when picked up:

- Implement DPO as a loss in the RL/trainer path (or via `ezpz.tinker`,
  which is designed for pluggable losses — currently only `cross_entropy` is
  implemented; `ppo`/`cispo`/`dro` are reserved but unimplemented).
- Benchmark targets: Qwen3-1.7B/8B DPO on a standard preference set
  (UltraFeedback / HelpSteer3), measuring step time, tokens/s, and
  preference accuracy vs the SFT baseline.
- Until then, mark DPO cells in any benchmark matrix as **N/A (unimplemented)**
  rather than omitting them silently.

## Reporting

Per run: hardware, nodes, parallelism, recipe config name, resolved config
(`--print-config`), git SHA, dataset, wall time per phase
(rollout/train/checkpoint), tokens/s, peak memory, and a learning-curve plot
(reward or eval accuracy vs step) to prove the run was healthy.

## Open items

- [ ] Run `rl_grpo_qwen3_0_6b_aurora.pbs` on Aurora `debug`; record reward curve and step time.
- [ ] Verify the default generator path under XPU; fall back to the validated 2-host Monarch+TorchStore+vLLM path if the single-node recipe does not come up.
- [ ] Muse Spark SFT/RL: confirm checkpoint access (`meta-models/Muse-Spark-Open-816B-A42B`) and stage under `assets/hf/` before any run.
- [ ] Muse Spark SFT/RL configs are GB300/GB200-class; no ALCF allocation target chosen yet.
- [ ] Qwen3 14B SFT: no dedicated recipe; decide between reusing `models/qwen3.py` + an SFT data path vs. upstreaming a recipe.
- [ ] DPO: blocked on upstream recipe or `ezpz.tinker` loss implementation.
