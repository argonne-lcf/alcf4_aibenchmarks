# Sunspot parallelism-regime smokes (2026-12-14)

Bring-up runs for `parallelism-matrix-spec.md`. Smoke criterion: exit 0,
finite loss, no OOM/hang, per-step metrics present. These are **not**
throughput-of-record numbers; they establish that each regime can run before
the 2/4-node scale points.

## Results

| Regime | Model / config | Nodes | Job | Exit | Step time (s) | tok/s/GPU | MFU (%) | Peak GiB | Loss (first → last) |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| 1. replicated DP | `xl`, TP=1, dp_replicate=12, dp_shard=1 | 1 | 12487940 | 0 | 0.5065 ± 0.0022 | 4,044 ± 18 | 10.98 | 18.58 | 10.86 → 11.77 |
| 2. TP + replicated DP | `agpt-2b`, TP=4, dp_replicate=3, dp_shard=1 | 1 | 12487942 | 0 | 0.4633 ± 0.0012 | 1,105 ± 3 | 3.47 | 18.78 | 12.93 → 14.62 |
| 3. TP + PP + DP | `agpt-20b`, TP=4, PP=2, dp_shard=3, 1F1B, 4 PP microbatches | 2 | 12487941 | **blocked** | — | — | — | — | — |

Step time / throughput are iters 3–16, 14 samples, from the job's own PBS
log (rank-0 `log_metrics` lines). Regime 1 and regime 2 used different
models, so compare them to their own FSDP baselines, not to each other.

The two regime-1 jobs (12487939 and duplicate 12487940) wrote to the same
`--outdir`, interleaving their JSONL files; the table therefore uses the
per-job PBS logs, which are independent. The duplicate job is the one
reported because its log is the complete, uncontaminated trace; the
original's own log gives 0.4976 ± 0.0037 s and 4,116 ± 30 tok/s/GPU, the
same result within run-to-run noise. Peak memory in the table is the
`memory=cur/peak` value from the log line (18.58 GiB); the JSONL's
`train/mem_peak_reserved` reads 19.34 GiB because it includes reserved
allocator blocks rather than the peak live allocation.

## Regime 1 — replicated DP (`xl`, 1 node)

- `python3 -m ezpz.examples.fsdp_tp --model xl --seq-len 2048 --dataset
  random --train-iters 16 --batch-size 1 --tp 1 --dp-replicate 12
  --dp-shard 1 --loss-impl compiled --activation-checkpoint block`
- Device mesh `(dp_replicate=12, dp_shard=1, tp=1)`, so every rank holds a
  full replica; this is the pure replicated-DP baseline the existing
  `dp_shard=-1` runs never provided.
- 1.21B params, 24 layers, seq 2048, vocab 32k. 16/16 steps, exit 0.
- Baseline is weak scaling: per-rank batch 1, global batch 12.

## Regime 2 — TP + replicated DP (`agpt-2b`, 1 node)

- `python3 -m ezpz.examples.fsdp_tp --model agpt-2b --seq-len 2048
  --dataset random --train-iters 16 --batch-size 1 --tp 4
  --dp-replicate 3 --dp-shard 1 --loss-impl compiled
  --activation-checkpoint block`
- Device mesh `(dp_replicate=3, dp_shard=1, tp=4)` — TP=4 within the node,
  3 replicated DP groups. Global batch 3.
- **Result:** 1,105 tok/s/GPU at seq 2048, versus 4,738 tok/s/GPU for the
  same model with flat FSDP sharding across 12 ranks
  (`throughput-sweep-2026-12-14.md`). Replicated DP after TP=4 is ~4.3×
  slower per GPU than FSDP sharding here.
- `[INFERENCE]` The 256K-vocab embedding/output is replicated in every DP
  group and the DP groups reduce gradients across the full model; FSDP
  sharding amortizes both. Treat this as evidence for the regime tradeoff,
  not as a final tuned TP result. TP=2 and activation-checkpoint variants
  remain to be measured.
- Also note the TP run's per-rank memory (18.78 GiB) is comparable to the
  FSDP run's 19.68 GiB: TP=4 did not reduce memory enough to matter at this
  small scale.

## Regime 3 — blocked by torch/fork API mismatch

Job 12487941 reached model construction and failed in the pipeline schedule:

```
ValueError: Unexpected keyword arguments with pre-split inputs: loss_kwarg_mbs.
Pass pre-split keyword inputs through kwarg_mbs=...
```

Root cause:

- The fork's `torchtitan/training_engine.py` calls
  `pp_schedule.step(..., loss_kwarg_mbs=[...])` for per-microbatch loss
  kwargs.
- That keyword was added to PyTorch by
  [pytorch/pytorch#200238](https://github.com/pytorch/pytorch/pull/200238)
  (commit `9a2d9d7b`, 2026-10-15).
- Sunspot's validated venv has torch `2.16.0.dev20261015+xpu`; its
  `PipelineSchedule.step` predates the change and only accepts one shared
  `loss_kwargs` dict. The `xpu-torch215` venv is
  `2.15.0.dev20260915+xpu` and also lacks it.
- The fork's `release/0.4` branch carries a process-local compatibility
  shim for this exact PR (`torchtitan/_torch_compat/`), but it is gated to
  `torch == 2.15.0` and verifies exact source fingerprints. We tested it
  against `2.15.0.dev20260915+xpu`: the `200238` patch's core functions
  (`_maybe_compute_loss`, `_check_inputs`, `_compute_loss`,
  `_get_microbatch_inputs`) match, but `__init__`, `_initialize_pp_stages`,
  `step`, and the schedule classes do not, so the shim correctly refuses
  to apply. The shim was removed from the staged smoke checkout afterward.

**This is a dependency/toolchain gap, not a bad TP+PP+DP config.** Options
to unblock, in order of preference:

1. Use a torch build that contains `9a2d9d7b` (or a 2.15.0 RC matching the
   shim's fingerprints) with the `release/0.4` shim.
2. Backport just the `200238` API change to the staged torch 2.15 dev
   source, with tests. Do not hand-patch `step()` to ignore the kwarg:
   that would silently share one `loss_metrics` dict across microbatches.
3. As a diagnostic only, run PP with a single shared `loss_kwargs` dict
   (drop per-microbatch metrics) to validate the TP/PP/DP mesh. This
   changes what is measured and is not the production path.

## Operational finding: generated-command `ezpz submit --remote` races

The two regime-1/2 submissions were launched in parallel via
`ezpz submit --remote sunspot ... -- <command>`. Both jobs ended up named
`par1-xl-1n` and ran the regime-1 command:

- `ezpz submit --remote` streams the generated script to a fixed
  `~/.ezpz-remote-job.sh` on the target, then submits it. The second
  submission overwrote that file before the first job's shell read it.
- Jobs 12487939 and 12487940 both ran regime 1 (the second submission
  overwrote the shared script). Both completed; the table uses 12487940.
  Regime 2 was resubmitted from its own PBS file (job 12487942) and passed.
- The two regime-1 jobs also shared one `--outdir` timestamp directory, so
  their JSONL metrics are interleaved. Use their PBS logs, not that
  directory, for per-run numbers.
- **Do not submit generated-command jobs concurrently to the same remote
  account.** Use per-job PBS scripts (as in this directory) or serialize
  the submissions. A fix belongs in ezpz (`mktemp`-style remote script
  name), not in the benchmark config.

## Next

- Regime 1: 2/4-node `xl` replicated-DP scale points on Sunspot and Aurora.
- Regime 2: TP=2 and TP=4 with/without AC on Sunspot/Aurora; compare
  against the flat-FSDP baseline at matched model and global batch.
- Regime 3: resolve the torch dependency, then 2-node `TP4 PP2 DP3`, then
  4-node `TP4 PP2 DP6`.
