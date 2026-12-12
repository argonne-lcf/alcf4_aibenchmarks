# ALCF ezpz matrix — shared spec (2026-12-12)

Goal: smoke/config-coverage matrix of `ezpz.examples.fsdp_tp` across **all four ALCF machines** using **ezpz v0.41.0**. This is a smoke-scale sweep (TRAIN_ITERS=3, DATASET=random), not a throughput benchmark.

Local repo: `/Users/sam/projects/saforem2/alcf4_aibenchmarks`
ezpz source (v0.41.0, staged on every machine):
- Aurora:  `/lus/flare/projects/AuroraGPT/foremans/ezpz-src-v0.41.0`
- Sunspot: `/lus/tegu/projects/datascience/foremans/ezpz-src-v0.41.0`
- Polaris: `/lus/eagle/projects/datascience/foremans/ezpz-src-v0.41.0`
- Sirius:  `/lus/tegu/projects/PolarisAT/foremans/ezpz-src-v0.41.0`

Local CLI `ezpz` (0.41.0) is on PATH — submit from the laptop with `ezpz submit --remote <host> ...`. SSH aliases: `aurora`, `sunspot`, `polaris`, `sirius` (sirius jumps via polaris).

## Arms (run ALL that your machine's queues permit)

Common: `--dataset random --train-iters 3 --batch-size 1 --loss-impl <X>`. TRAIN_ITERS=3 always.

| Arm | model | seq | tp | nodes | AC | loss | compile | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | agpt-2b | 2048 | 1 | 2 | block | compiled | off | baseline (matches known-good) |
| 2 | agpt-2b | 2048 | 1 | 2 | none | compiled | off | AC off |
| 3 | agpt-2b | 2048 | 1 | 2 | none | eager | off | no compile |
| 4 | agpt-2b | 2048 | 1 | 2 | block | chunked-backward | off | no compile |
| 5 | agpt-2b | 2048 | 1 | 2 | block | compiled | **on** (`--compile`) | EXPECTED FAIL (AOTAutograd DeviceMesh) — record as expected-fail |
| 6 | agpt-2b | 2048 | 1 | 2 | none | compiled | on | compile without AC |
| 7 | agpt-2b | 2048 | 2 | 2 | block | compiled | off | TP=2 (XPU hang risk: rerun once if it hangs) |
| 8 | agpt-2b | 2048 | 4 | 2 | block | compiled | off | TP=4 |
| 9 | agpt-2b | 2048 | 1 | 2 | full | compiled | off | |
| 10 | agpt-2b | 2048 | 1 | 2 | selective | compiled | off | |
| 11 | agpt-2b | 2048 | 1 | 2 | block | fused-linear | off | |
| 12 | agpt-2b | 8192 | 1 | 2 | block | compiled | off | production seq |
| 13 | agpt-2b | 2048 | 2 | 2 | none | compiled | off | TP=2, AC off |
| 14 | agpt-2b | 2048 | 2 | 4 | block | compiled | off | scale |
| 15 | agpt-2b | 2048 | 2 | 8 | block | compiled | off | scale |
| 16 | agpt-2b | 2048 | 2 | 16 | block | compiled | off | scale (large queues only) |
| 17 | agpt-20b | 2048 | 1 | 2 | block | compiled | off | 20b, tp1 |
| 18 | agpt-20b | 2048 | 2 | 2 | block | compiled | off | 20b, tp2 |
| 19 | agpt-20b | 2048 | 2 | 4 | block | compiled | off | 20b, tp2, 4n |
| 20 | agpt-20b | 2048 | 4 | 8 | block | compiled | off | 20b, tp4, 8n |

If an arm OOMs or the queue rejects the node count, record `OOM`/`blocked` with the exact error — do not retry more than once, do not shrink the model.

## Procedure per arm

1. `mkdir -p` a per-machine scratch/workdir on the machine's fast shared FS; jobs use `--workdir <dir>`; put `OUTDIR` under it (pass `--outdir outputs/<arm>` to the training command, NOT to ezpz submit).
2. Dry-run first for arm 1: `ezpz submit --remote <host> ... --dry-run -- python3 -m ezpz.examples.fsdp_tp ...` and eyeball the emitted script.
3. Submit with `ezpz submit --remote <host> -N <nodes> -q <queue> -A <account> -t <walltime> --filesystems <fs> --job-name ezpz-mtrx-<arm> --workdir <workdir> --env-setup-script <remote setup script> -- python3 -m ezpz.examples.fsdp_tp --model ... ` (or use `--ml` + `--env` if the machine needs modules; see machine notes in your brief).
4. `ezpz launch` wrapping is automatic (do NOT prefix `ezpz launch` in the command).
5. Poll with `ezpz status --remote <host> --limit 10` / `ezpz fetch <jobid> --remote <host> --lines 60`. One poller per machine — no parallel poll loops against the same host from multiple processes.
6. Record: job id, queue, nodes, walltime, exit status, `train_loss` trace, peak memory if printed, step time, whether compile happened, and the exact command.

## Hard rules

- Do **not** edit the alcf4_aibenchmarks repo except writing your own report file `LLM/training/ezpz/pre/results/<machine>-matrix-2026-12-12.md` (absolute path `/Users/sam/projects/saforem2/alcf4_aibenchmarks/LLM/training/ezpz/pre/results/<machine>-matrix-2026-12-12.md`).
- Do **not** touch other machines, other agents' files, or the user's running jobs (aurora `9176668.aurora-pbs-*` umbrella; sunspot `12487689`, `12487691`).
- Use only the v0.41.0 trees listed above. Never fall back to venv-shipped ezpz or other checkouts.
- Do not run `git` in the repo; the orchestrator handles commits.
- If `ezpz submit` fails for a config reason (flag rejected), record it and use the closest equivalent; do not silently change the arm's meaning.
- Walltime: 00:30:00 for ≤2-node arms, 01:00:00 for 4-node, 02:00:00 for ≥8-node.
- If a queue is full or an account/queue is not authorized, record `blocked: <exact error>` and move to the next arm — do not shop queues endlessly.
- No `--compile` unless the arm says so; arm 5/6 only.
- `TP=2/4` needs `CCL_OP_SYNC=1` (default on ezpz XPU paths); do not disable it.

## Report format (`<machine>-matrix-2026-12-12.md`)

Markdown table with columns: Arm | Model | Seq | TP | Nodes | AC | Loss | Compile | Queue | JobID | Exit | Wall | Loss(first→last) | Notes. Then a short "findings" section: what broke, what hung, OOMs, and the exact error strings worth remembering. End with the exact submit command template that worked, and any machine-specific caveats discovered.
