# Post-training Benchmarks (ezpz)

Status: **scaffold** — no runs recorded yet.

Paths into post-training from the ezpz side: the HF `Trainer` wrapper
(`ezpz.examples.hf_trainer`), a hand-rolled loop (`ezpz.examples.hf`), the
`ezpz.tinker` LoRA API (SFT / DPO / GRPO-ready), and the AuroraGPT RL path in
the torchtitan fork (`torchtitan/experiments/ezpz/rl/`, launched via `ezpz launch`).

## SFT

| Target | Path | Notes |
|---|---|---|
| Any HF causal LM, full FT | `ezpz.examples.hf_trainer` | `--model_name_or_path`, FSDP; simplest baseline; use Llama-3.1-8B / Qwen3-8B as references |
| Same, hand-rolled loop | `ezpz.examples.hf` | A/B the loop vs HF Trainer |
| LoRA on HF model | `ezpz.tinker` (`build_training_client`, `apply_lora`) | Tinker-style API; FSDP2/TP/HSDP-aware; checkpoint via async DCP |
| AuroraGPT-2B SFT | fork `experiments/ezpz/rl/train_sft.py` + `datasets_sft.py` | The actual 2B post-training lineage (tulu-math-uc-mix, checkpoint-900) |
| Muse Spark SFT | via torchtitan recipes (see `../../torchtitan/post/`) | ezpz launches it; not an ezpz-native trainer |

Benchmark axes: LoRA rank / full FT, nodes, seq len, global batch, tokens/s/GPU,
peak memory, wall time to fixed step count, post-SFT eval (accuracy on the
task used for SFT) as a sanity gate.

Reference targets: Qwen3-1.7B and Qwen3-8B (small, fast iteration),
AuroraGPT-2B (production lineage), Llama-3.1-8B (neutral reference).

## RL (GRPO / PPO)

| Target | Path | Notes |
|---|---|---|
| AuroraGPT-2B GRPO | fork `experiments/ezpz/rl/train_grpo.py`, `train_upstream.py`; launchers in `rl/scripts/` | Validated on Aurora/Sunspot XPUs; Monarch+TorchStore+vLLM is the production route (`rl/xpu_trial`). TRL path is legacy |
| Small GRPO smoke | `rl/xpu_trial` Qwen3-0.6B launcher | Two-host Sunspot-validated (job 12478711 lineage) |
| `ezpz.tinker` PPO/GRPO | `ezpz.tinker.types.LossFnType` | `ppo`, `cispo`, `dro` are **reserved but not implemented** — only `cross_entropy` works today. Do not benchmark until implemented |

RL benchmark axes: trainer nodes × generator nodes, rollouts per prompt,
`max_rollout_tokens`, vLLM vs HF generate, LoRA vs full FT, sync vs async
rollout. Metrics: rollout tokens/s, train tokens/s, iteration wall time,
reward vs step (must rise, else the benchmark is meaningless), peak memory on
both roles.

Smoke gate before any timing run: the aurora/sunspot GRPO smoke must reach
finite rewards and clean shutdown. On Aurora, 2N RL goes to `prod`
(routes to small/medium/large); `next-eval` is retired — do not port old job
headers.

## DPO

Status: **not implemented.**

- `ezpz.tinker` reserves the loss slot but raises `NotImplementedError` for
  anything except `cross_entropy`.
- No DPO trainer exists in the ezpz examples.

Benchmark placeholder targets once implemented: Qwen3-1.7B / Qwen3-8B and
AuroraGPT-2B on a standard preference set (UltraFeedback / HelpSteer3);
metrics: step time, tokens/s, preference accuracy vs the SFT baseline, and
peak memory. Until then mark DPO cells **N/A (unimplemented)**.

## Reporting

Per run: machine, nodes, ezpz version + torch/framework versions, config/CLI,
dataset, wall time per phase (rollout / train / checkpoint), tokens/s, peak
memory, and a learning-curve plot. For xPU runs record the framework module
(`module load frameworks/...`) and the venv path.
