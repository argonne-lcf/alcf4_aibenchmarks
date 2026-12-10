# Post-training Benchmarks (ezpz)

Status: **starter kit, untested on hardware.** Two PBS scripts under
`scripts/` are provided; neither has been executed end-to-end from this repo.
No benchmark numbers are recorded yet. DPO and tinker-PPO are **not
implemented** (see below) — do not benchmark them.

Paths into post-training from the ezpz side: the HF `Trainer` wrapper
(`ezpz.examples.hf_trainer`), a hand-rolled loop (`ezpz.examples.hf`), the
`ezpz.tinker` LoRA API (SFT loss only today), and the AuroraGPT RL path in
the torchtitan fork (`torchtitan/experiments/ezpz/rl/`, launched via `ezpz
launch` or the fork's own PBS launchers).

## What runs today vs. what is blocked

| Path | Status | Script / entry point |
|---|---|---|
| SFT via HF Trainer (`ezpz.examples.hf_trainer`) | **Runnable, untested** — script provided, Qwen3-8B target | `scripts/hf_sft_qwen3_8b.pbs` |
| SFT via hand-rolled loop (`ezpz.examples.hf`) | Runnable, untested, no wrapper script yet | `ezpz.examples.hf` (`ACCELERATE_USE_FSDP=true`) |
| SFT via `ezpz.tinker` (LoRA) | API present; **no runnable example wired up here** | `ezpz.tinker` (`build_training_client`, `apply_lora`) |
| GRPO via torchtitan fork, single-node Qwen3-0.6B (upstream recipe) | **UNTESTED** — Aurora `debug` 1-node smoke | see `../../torchtitan/post/scripts/rl_grpo_qwen3_0_6b_aurora.pbs` |
| GRPO via torchtitan fork (AuroraGPT-2B) | **Validated upstream on Sunspot (`12478711`, exit 0) and Aurora (`9089138`, `9092336`, 2026-11-14); this wrapper script UNVERIFIED** | `scripts/grpo_agpt2b_sunspot.pbs` |
| GRPO via `ezpz.tinker` (`ppo`/`cispo`/`dro`) | **BLOCKED — not implemented.** Only `cross_entropy` is in `IMPLEMENTED_LOSS_FNS`; the rest raise `NotImplementedError` via `validate_loss_fn`. | — |
| DPO (any path) | **BLOCKED — not implemented.** No DPO trainer in ezpz examples; tinker raises `NotImplementedError` for non-`cross_entropy` losses. | — |

## SFT

### Script: `scripts/hf_sft_qwen3_8b.pbs`

HF `Trainer` + FSDP fine-tune of `Qwen/Qwen3-8B` (default; override with
`-v MODEL=...`) on a streaming public dataset
(`eliplutchok/fineweb-small-sample`), 20 steps, seq len 2048, bf16,
`shard_grad_op`. Intended for Aurora (XPU) and Polaris (A100); both are PBS.

```bash
# Aurora (AuroraGPT project)
qsub -A AuroraGPT -q debug -l select=2 -l walltime=01:00:00 \
  -v MODEL=Qwen/Qwen3-8B,STEPS=20,SEQ_LEN=2048 \
  LLM/training/ezpz/post/scripts/hf_sft_qwen3_8b.pbs

# Polaris
qsub -A <polaris-project> -q debug -l select=2 -l walltime=01:00:00 \
  -l filesystems=home \
  -v MODEL=Qwen/Qwen3-8B \
  LLM/training/ezpz/post/scripts/hf_sft_qwen3_8b.pbs
```

Key env knobs (all optional, `qsub -v`): `MODEL`, `TOKENIZER`, `DATASET`,
`STEPS`, `SEQ_LEN`, `BATCH`, `GRAD_ACCUM`, `LR`, `FSDP` (`shard_grad_op` |
`full_shard`), `OUT`, `EXTRA_ARGS`. The script calls `ezpz launch python3 -m
ezpz.examples.hf_trainer ...` with the exact flag spellings verified against
`ezpz/src/ezpz/examples/hf_trainer.py` and `ezpz/src/ezpz/configs.py`
(`HfModelArguments`, `HfDataTrainingArguments`; the HF `TrainingArguments`
flags come from transformers). `--report-to=none` is set; swap to `wandb` for
real runs. No `--fsdp_config` is passed, so the script's auto-injection path
for tied-embedding models is left in place.

Prerequisites (not handled by the script):

- An environment with `ezpz` importable by `python3` on the compute nodes:
  `pip install ezpz-ai[mpi,hf]` (or `source <(curl -fsSL https://ezpz.cool/utils.sh) && ezpz_setup_env`).
  On Aurora, load a `frameworks/` module providing the XPU torch+mpi4py; on
  Polaris, the cray-mpich + CUDA modules.
- `Qwen/Qwen3-8B` is **not** gated, but `HF_TOKEN` still helps avoid rate
  limits; the dataset streams and needs no auth.
- transformers must be new enough to know `qwen3` (>= 4.51). Pin per your site.
- **Qwen3-8B is a hybrid reasoning model.** `hf_trainer` fine-tunes it as a
  plain causal LM; it does not understand `/think` `/no_think` modes. For
  reasoning-trace SFT use the torchtitan path, not this script.

What it measures: loss (`--include-for-metrics='inputs,loss'`),
`train_tokens_per_second` / `train_num_input_tokens_seen` (via
`--include-tokens-per-second --include-num-input-tokens-seen`), wall time per
step (Trainer logs), peak memory (`ezpz` injects `train/*` memory metrics via
`MemoryMetricsCallback`).

### SFT reference targets

| Target | Path | Notes |
|---|---|---|
| Any HF causal LM, full FT | `ezpz.examples.hf_trainer` | `--model_name_or_path`, FSDP; Qwen3-8B default here; Qwen3-1.7B for cheap iteration |
| Same, hand-rolled loop | `ezpz.examples.hf` | A/B the loop vs HF Trainer; no PBS wrapper in this repo yet |
| LoRA on HF model | `ezpz.tinker` (`build_training_client`, `apply_lora`) | Tinker-style API; FSDP2/TP/HSDP-aware; async DCP checkpoint. `cross_entropy` only |
| AuroraGPT-2B SFT | fork `experiments/ezpz/rl/train_sft.py` + `datasets_sft.py` | Actual 2B post-training lineage (tulu-math-uc-mix, checkpoint-900) |
| Muse Spark SFT | via torchtitan recipes (see `../../torchtitan/post/`) | ezpz launches it; not an ezpz-native trainer |

Benchmark axes: LoRA rank / full FT, nodes, seq len, global batch, tokens/s/GPU,
peak memory, wall time to fixed step count, post-SFT eval (accuracy on the
task used for SFT) as a sanity gate.

Reference targets: Qwen3-1.7B and Qwen3-8B (small, fast iteration),
AuroraGPT-2B (production lineage), Llama-3.1-8B (neutral reference).

## RL (GRPO / PPO)

### Script: `scripts/grpo_agpt2b_sunspot.pbs`

Two-host GRPO smoke (AuroraGPT-2B + LoRA, GSM8K, 3 steps by default,
`rl_grpo_lora_agpt_2b_gsm8k_b2smoke`) via the fork's upstream-style RL path
(Monarch + TorchStore + vLLM). Sunspot `workq`, `select=2`.

**Status: UNVERIFIED.** This wraps the same command line as the fork's
`multihost_grpo_e2e.pbs` / `agpt2b_multihost_torchstore_validate.pbs` — the
AGPT-2B LoRA GSM8K recipe that passed on Sunspot as `12478711` (validate
script, exit 0) and on Aurora as `9089138` / `9092336` (2026-11-14, exit 0).
The wrapper itself has never been run; treat the first submission as a smoke,
not a benchmark. Read `monarch.md` in the fork before submitting.

```bash
cd /path/to/torchtitan    # the FORK, not this repo
qsub -A datascience -q workq -l filesystems=tegu:home \
  -v V=/lus/tegu/projects/datascience/foremans/venvs/rl-monarch-torch214,\
CKPT=/lus/tegu/projects/datascience/foremans/reproductions/agpt2b-mds154391-broad-grain-sft900/stage2/agpt2b-mds154391-step600-gsm8k-r1cot-2n-r2/final,\
TORCHTITAN_DIR=$PWD \
  /path/to/alcf4_aibenchmarks/LLM/training/ezpz/post/scripts/grpo_agpt2b_sunspot.pbs
```

Required: `V` (RL venv with monarch/torchstore/vllm built for XPU), `CKPT`
(HF export with `model.safetensors` + `chat_template.jinja`), optionally
`TORCHTITAN_DIR`, `STEPS` (default 3), `EXPECTED_COMMIT`. `OUT` defaults to
`$TORCHTITAN_DIR/outputs/grpo-agpt2b-sunspot-<jobid>`.

Success criterion: `Train | Step` lines in the log and a clean exit. A finished
run may still exit non-zero from teardown abort — judge by the step lines, not
the exit code alone (see `xpu_trial/README.md` "A healthy run").

**Aurora note:** `next-eval` is retired; do not port a `next-eval` PBS header.
The fork's docs disagree on the replacement: `production/rl/README.md` says 2N
RL goes to `capacity` in one place and that `prod` routes to small/medium/large
for the `xpu_trial` path in another; `monarch.md` says 2N goes to `capacity`.
Treat queue choice as UNVERIFIED and confirm with AuroraGPT ops before
submitting. This script targets Sunspot `workq` only. The Aurora AGPT-2B GRPO
path is separately validated — job `9089138` (2026-11-14, exit 0, via
`multihost_grpo_e2e.pbs`); see `monarch.md` for the current contract. To run on
Aurora, edit the `#PBS` directives and venv path; do not submit this file
unchanged.

### RL paths and status

| Target | Path | Notes |
|---|---|---|
| AuroraGPT-2B GRPO | fork `experiments/ezpz/rl/train_grpo.py`, `train_upstream.py`; launchers in `rl/scripts/grpo/` | Validated on Aurora/Sunspot XPUs; Monarch+TorchStore+vLLM is the production route (`multihost_grpo_e2e.pbs`). TRL path is legacy |
| Small GRPO smoke | `rl/xpu_trial` Qwen3-0.6B launcher (`run_grpo.sh`) | Aurora/Sunspot 2N path; first `prod`-queue smokes `xpu-smoke-*` queued, not yet gated (per fork docs) |
| `ezpz.tinker` PPO/GRPO | `ezpz.tinker.types.LossFnType` | `ppo`, `cispo`, `dro` are **reserved but not implemented** — only `cross_entropy` works today. Do not benchmark until implemented |

RL benchmark axes: trainer nodes × generator nodes, rollouts per prompt,
`max_rollout_tokens`, vLLM vs HF generate, LoRA vs full FT, sync vs async
rollout. Metrics: rollout tokens/s, train tokens/s, iteration wall time,
reward vs step (must rise, else the benchmark is meaningless), peak memory on
both roles.

Smoke gate before any timing run: the Aurora/Sunspot GRPO smoke must reach
finite rewards and clean shutdown.

## DPO

Status: **not implemented.**

- `ezpz.tinker` reserves the loss slot but raises `NotImplementedError` for
  anything except `cross_entropy` (`validate_loss_fn` in `ezpz/tinker/types.py`;
  `IMPLEMENTED_LOSS_FNS = {"cross_entropy"}`).
- No DPO trainer exists in the ezpz examples.

Benchmark placeholder targets once implemented: Qwen3-1.7B / Qwen3-8B and
AuroraGPT-2B on a standard preference set (UltraFeedback / HelpSteer3);
metrics: step time, tokens/s, preference accuracy vs the SFT baseline, and
peak memory. Until then mark DPO cells **N/A (unimplemented)**.

## Metrics to record

Per run: machine, nodes, ezpz version + torch/framework versions (`module
list` on Aurora/Polaris), config/CLI, dataset, wall time per phase (rollout /
train / checkpoint), tokens/s, peak memory, and a learning-curve plot. For XPU
runs record the framework module (`module load frameworks/...`) and the venv
path. Reward curves are mandatory for RL; a flat reward means the run is
meaningless regardless of throughput.

## Open items

- [ ] Run `hf_sft_qwen3_8b.pbs` on Aurora and Polaris; record tokens/s, peak
      memory, and loss at step 20; add a tiny eval (e.g. held-out perplexity).
- [ ] Decide default SFT dataset — `fineweb-small-sample` is a streaming smoke
      set, not a benchmark-quality corpus.
- [ ] Wire a second PBS wrapper for `ezpz.examples.hf` (Path 2) for A/B vs
      HF Trainer.
- [ ] GRPO wrapper: validate on Sunspot (`workq`, `select=2`), then port to
      Aurora (queue TBD — see the Aurora note); record reward curve.
- [ ] Tinker LoRA SFT: needs an example script; currently API-only.
- [ ] DPO / PPO / CISPO / DRO: blocked on `ezpz.tinker` implementation.
- [ ] Qwen3 reasoning-trace SFT: needs a reasoning-aware data path — not
      covered by `hf_trainer`.

## Corrections vs. the original scaffold

- `ezpz.tinker` GRPO/PPO row: clarified that `IMPLEMENTED_LOSS_FNS` is
  literally `{"cross_entropy"}` — there is no partial PPO/GRPO implementation.
- Aurora queue guidance: the scaffold's "2N RL goes to `prod`" does not match
  `monarch.md` (2N → `capacity`); `production/rl/README.md` is itself
  inconsistent (its table says `prod` routes to small/medium/large for the
  `xpu_trial` path). Queue choice left UNVERIFIED pending AuroraGPT ops
  confirmation; `next-eval` is retired either way.
- SFT Qwen3 note: the scaffold listed Qwen3-8B as a reference without noting
  it is a hybrid-reasoning model; `hf_trainer` treats it as a plain causal LM.
