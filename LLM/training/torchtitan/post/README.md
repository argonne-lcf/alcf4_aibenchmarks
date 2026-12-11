# Post-training Benchmarks (TorchTitan)

Status: **scaffold** — no runs recorded yet.

Post-training = SFT, RL (GRPO), and DPO (planned). Metrics differ from
pre-training: report **optimizer-step tokens/s**, plus RL-specific
**rollout tokens/s**, **time per RL iteration**, and learning-curve behavior,
not just MFU.

## SFT (supervised fine-tuning)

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
| Qwen3-0.6B | `rl_grpo_qwen3_0_6b_varlen`, `..._no_compile`, `..._flex`, `..._batch_invariant`, `..._sglang` | `torchtitan_recipes.rl.alphabet_sort` | Smallest GRPO smoke/bench target; alphabet-sort task |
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
