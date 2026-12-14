# ALCF ezpz / torchtitan parallelism-regime matrix

Companion to `throughput-sweep-2026-12-14.md`. That sweep varied model
size, sequence length, compile and node count at a **fixed parallel
strategy**; this matrix varies the strategy itself.

## Why a separate matrix

`ezpz.examples.fsdp_tp` defaults to `--tp 1 --dp-shard -1`, which is FSDP2
**sharding** across every non-TP rank, not replicated DDP. It also has no
pipeline parallelism (`pipeline_parallel = 1`). So the existing "scaling"
numbers do not cover the three regimes below:

1. **Fits one GPU → replicated data parallelism** (`dp_replicate=N,
   dp_shard=1`). No model parallelism and no parameter sharding.
2. **Fits one node → TP within node, replicated DP across nodes**
   (`tp>1, dp_shard=1, dp_replicate=N`).
3. **Needs multiple nodes → TP + PP + DP** (torchtitan; `fsdp_tp` cannot
   do PP).

## Method

- Synthetic tokens (`--dataset random`) for the ezpz track; seq 2048,
  per-rank batch 1, 16 steps, warmup 1–2 discarded. This is weak scaling:
  global batch grows with DP degree. `fsdp_tp` has no gradient
  accumulation, so strong scaling would require changing local batch.
- AC `block`, `--loss-impl compiled`, compile off. TP/PP smokes change one
  thing at a time relative to the existing FSDP sweeps.
- Metrics: step time, tokens/s/GPU, MFU, peak GiB, loss trace. Collectors:
  `scripts/collect_fsdp_tp.py` (ezpz), torchtitan rank-0 logs (PP).
- Start on **Sunspot**; then Aurora. Do not use Polaris/Sirius multi-node
  results until the NCCL socket fallback is fixed — they measure the
  transport, not the parallelism strategy.

## Regimes and configs

| Regime | Model | Track | Parallelism | Nodes (smoke → scale) | Purpose |
|---|---|---|---|---|---|
| 1. Single-GPU fit, replicated DP | `xl` (~1.21B, 24L/2048d, 32H/8KV, vocab 32k) | ezpz `fsdp_tp` | `TP=1, dp_replicate=12, dp_shard=1` | 1 → 1,2,4 | Pure replicated-DP scaling baseline; no TP, no FSDP sharding |
| 2. Single-node fit, TP + replicated DP | `agpt-2b` | ezpz `fsdp_tp` | `TP=4, dp_replicate=3, dp_shard=1` | 1 → 1,2,4 | TP within node, replicated DP across nodes |
| 3. Multi-node, TP + PP + DP | `agpt-20b` | torchtitan `ezpz.agpt` | `TP=4, PP=2, dp_shard=3`, 1F1B, `num_pp_microbatches=4` | 2 → 2,4 | 3D parallelism, pipeline bubbles and stage balance |

### Why these models / degrees

- **Regime 1 uses `xl`, not `agpt-2b`.** It is the largest ezpz preset whose
  weights + gradients + Adam state comfortably fit one 40 GB A100 or 64 GB
  PVC tile (about 19 GB of optimizer/parameter state at bf16 + fp32 Adam).
  `agpt-2b` has a 256K vocab and is a boundary case on 40 GB; keep it for
  the TP regime and, later, a PVC-only replicated-DP A/B.
- **TP=4 on XPU, not TP=12.** `agpt-2b` has 16 query heads and 4 KV heads;
  TP must divide both, so 12 is invalid. TP=4 is the largest valid
  intra-node degree. On a 12-tile node the remaining 3 ranks form the
  replicated-DP groups.
- **Regime 3 uses `agpt-20b` and torchtitan.** Its bf16 weights alone are
  ~41.5 GB, so it is genuinely multi-node on A100. `fsdp_tp` has no PP;
  torchtitan's `ParallelismConfig` provides TP/PP/DP and the 1F1B schedule.
  Two nodes is the minimum for `TP=4, PP=2, DP=3`; this is the only smoke
  that is not single-node.
- **Regime 3's DP is FSDP sharding, not replicated DP.** On 2 nodes the
  mesh is `TP4 × PP2 × dp_shard3`. At 4 nodes it becomes `TP4 × PP2 ×
  dp_shard6`. This is the intended "TP + PP + DP" production shape.

## Smoke plan (Sunspot)

| Job | Track | Nodes | Config | Steps |
|---|---|---:|---|---:|
| `par1-xl-1n` | ezpz | 1 | `xl`, TP=1, dp_replicate=12, dp_shard=1 | 16 |
| `par2-agpt2b-1n` | ezpz | 1 | `agpt-2b`, TP=4, dp_replicate=3, dp_shard=1 | 16 |
| `par3-agpt20b-2n` | torchtitan | 2 | `agpt_20b`, TP=4, PP=2, dp_shard=3, 1F1B, 4 PP microbatches | 8 |

Smokes are **bring-up**, not final numbers: they must exit 0 with finite
loss, no OOM/hang, and leave per-step metrics. Only then run the 2/4-node
scale points. Results are in `parallelism-smoke-2026-12-14.md`: regimes 1
and 2 passed; regime 3 is blocked by the torch/fork mismatch documented
there.

## Submission

Sunspot paths:

- ezpz v0.41.0: `/lus/tegu/projects/datascience/foremans/ezpz-src-v0.41.0`
- venv: `/lus/tegu/projects/datascience/foremans/venvs/xpu-torch216-sync-5a7a622f16`
- workdir: `/lus/tegu/projects/datascience/foremans/scratch/alcf4-bench`
- torchtitan: `/lus/tegu/projects/datascience/foremans/torchtitan-par-2026-12-14`
  (clean `git archive` of the fork)

Regimes 1/2 (from the repo root):

```
ezpz submit --remote sunspot -N 1 -q workq -A datascience -t 00:30:00 \
  --filesystems tegu:home --workdir <workdir> --job-name par1-xl-1n \
  --env-setup-script <workdir>/xpu_env.sh -- \
  python3 -m ezpz.examples.fsdp_tp --model xl --seq-len 2048 \
    --dataset random --train-iters 16 --batch-size 1 --tp 1 \
    --dp-replicate 12 --dp-shard 1 --loss-impl compiled \
    --activation-checkpoint block --outdir outputs/par1-xl-1n
```

**Submit one generated-command job at a time.** `ezpz submit --remote`
streams every job to a fixed `~/.ezpz-remote-job.sh`, so concurrent
submissions overwrite each other. For regime 2 use the dedicated wrapper
(`scripts/sunspot_fsdp_tp_parallelism_smoke.pbs`), which also supports the
DP flags and does not race:

```
scp LLM/training/ezpz/pre/scripts/sunspot_fsdp_tp_parallelism_smoke.pbs \
  sunspot:<workdir>/par2_fsdp_tp_smoke.pbs
ssh sunspot 'cd <workdir> && /opt/pbs/bin/qsub -v \
  MODEL=agpt-2b,TP=4,DP_REPLICATE=3,DP_SHARD=1,NODES=1 \
  <workdir>/par2_fsdp_tp_smoke.pbs'
```

Regime 3 (from the repo root, after staging the fork):

```
git -C /Users/sam/projects/saforem2/torchtitan archive HEAD | \
  ssh sunspot 'mkdir -p <torchtitan-dir> && tar -x -C <torchtitan-dir>'
scp LLM/training/torchtitan/pre/scripts/sunspot_ezpz_pp_smoke.pbs \
  sunspot:<workdir>/
ssh sunspot 'cd <workdir> && qsub -v FORK=<torchtitan-dir>,NODES=2 \
  sunspot_ezpz_pp_smoke.pbs'
```

## Acceptance / next step

A smoke passes only if exit 0, finite loss, no OOM/hang, and per-step
metrics are present. Record job IDs, commands and first/last loss in a
follow-up `parallelism-smoke-2026-12-14.md`. If a regime fails, capture
the exact error; do not silently substitute a different parallelism.

Next: add 2/4-node scale points for regimes 1–2 on Sunspot and Aurora, and
4-node `agpt-20b` (`TP4 PP2 DP6`) for regime 3. Only after that compare
strategies at matched model/global batch, and report per-GPU **and**
per-node throughput.