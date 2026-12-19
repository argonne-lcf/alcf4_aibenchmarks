# Sunspot — ezpz fsdp_tp 20-arm config-coverage matrix (2026-12-12)

Machine: Sunspot (`ssh sunspot`, account `datascience`, queue `workq`, filesystem `tegu:home`).
Job: 20 arms of `python3 -m ezpz.examples.fsdp_tp` via `ezpz submit --remote sunspot` from the laptop, ezpz **v0.41.0** (`/lus/tegu/projects/datascience/foremans/ezpz-src-v0.41.0`, shadowing the stale venv copy via `PYTHONPATH` in `xpu_env.sh`).
Workdir: `/lus/tegu/projects/datascience/foremans/scratch/alcf4-bench` (logs in `./`, outputs in `./outputs/mtrx-<arm>/`).
Venv: `/lus/tegu/projects/datascience/foremans/venvs/xpu-torch216-sync-5a7a622f16` (torch 2.16.0.dev20261015+xpu).
Env setup script: `/lus/tegu/projects/datascience/foremans/scratch/alcf4-bench/xpu_env.sh` (exports `EZPZ_REPO=...ezpz-src-v0.41.0`, sources `xpu_venv_setup.sh` with the venv path).
Submit mode: generated-command with `--env-setup-script` (no `ezpz launch` prefix; launch wrapping is automatic).

**Result: 20/20 arms exited 0. No hangs, no OOMs, no AOTAutograd DeviceMesh crash (arm 5 completed despite the in-code warning).** One persistent non-fatal warning in every arm: wandb init fails (`wandb.errors.errors.CommError: Timed out initializing run: POST https://api.wandb.ai/graphql ... context deadline exceeded`) — ezpz logs "Continuing without wandb logging" and proceeds. Not a real failure.

## Table

| Arm | Model | Seq | TP | Nodes | AC | Loss | Compile | Queue | JobID | Exit | Wall (used) | Loss(first→last) | Notes |
|----|---|---|----|-------|----|------|---------|-------|-------|------|-------------|------------------|-------|
| 1 | agpt-2b | 2048 | 1 | 2 | block | compiled | off | workq | 12487694 | 0 | 00:05:14 | 12.92→14.05→13.52 | baseline |
| 2 | agpt-2b | 2048 | 1 | 2 | none | compiled | off | workq | 12487695 | 0 | 00:05:12 | 12.93→14.15→13.34 | AC off |
| 3 | agpt-2b | 2048 | 1 | 2 | none | eager | off | workq | 12487696 | 0 | 00:05:07 | 12.92→14.08→14.01 | no compile |
| 4 | agpt-2b | 2048 | 1 | 2 | block | chunked-backward | off | workq | 12487697 | 0 | 00:05:06 | 12.94→14.07→13.33 | no compile |
| 5 | agpt-2b | 2048 | 1 | 2 | block | compiled | **on** | workq | 12487698 | 0 | 00:05:24 | 12.95→14.14→12.80 | **expected-fail did NOT trigger** — see findings |
| 6 | agpt-2b | 2048 | 1 | 2 | none | compiled | on | workq | 12487699 | 0 | 00:05:22 | 12.93→14.15→13.39 | compile w/o AC, OK |
| 7 | agpt-2b | 2048 | 2 | 2 | block | compiled | off | workq | 12487700 | 0 | 00:02:02 | 12.94→13.92→13.37 | **suspect timing — see findings** |
| 8 | agpt-2b | 2048 | 4 | 2 | block | compiled | off | workq | 12487701 | 0 | 00:02:02 | 12.94→13.50→13.81 | TP=4 OK |
| 9 | agpt-2b | 2048 | 1 | 2 | full | compiled | off | workq | 12487702 | 0 | 00:02:00 | 12.95→14.17→13.44 | |
| 10 | agpt-2b | 2048 | 1 | 2 | selective | compiled | off | workq | 12487703 | 0 | 00:02:00 | 12.95→14.11→13.78 | |
| 11 | agpt-2b | 2048 | 1 | 2 | block | fused-linear | off | workq | 12487704 | 0 | 00:01:58 | 12.95→14.14→13.54 | |
| 12 | agpt-2b | 8192 | 1 | 2 | block | compiled | off | workq | 12487705 | 0 | 00:02:09 | 12.93→13.29→13.39 | peak 21.0 GiB |
| 13 | agpt-2b | 2048 | 2 | 2 | none | compiled | off | workq | 12487706 | 0 | 00:02:54 | 12.98→13.83→13.89 | TP=2 AC off |
| 14 | agpt-2b | 2048 | 2 | 4 | block | compiled | off | workq | 12487707 | 0 | 00:02:55 | 12.98→13.92→13.60 | |
| 15 | agpt-2b | 2048 | 2 | 8 | block | compiled | off | workq | 12487708 | 0 | 00:02:58 | 12.92→13.77→13.67 | |
| 16 | agpt-2b | 2048 | 2 | 16 | block | compiled | off | workq | 12487709 | 0 | 00:03:17 | 12.96→13.22→13.38 | |
| 17 | agpt-20b | 2048 | 1 | 2 | block | compiled | off | workq | 12487710 | 0 | 00:02:52 | 12.97→13.00→15.06 | 20.7B params, peak 22.1 GiB |
| 18 | agpt-20b | 2048 | 2 | 2 | block | compiled | off | workq | 12487711 | 0 | 00:02:50 | 12.93→13.10→16.33 | 20.7B, TP=2 |
| 19 | agpt-20b | 2048 | 2 | 4 | block | compiled | off | workq | 12487712 | 0 | 00:02:52 | 12.93→12.91→14.65 | 20.7B, TP=2, 4n |
| 20 | agpt-20b | 2048 | 4 | 8 | block | compiled | off | workq | 12487713 | 0 | 00:02:54 | 12.94→12.90→14.50 | 20.7B, TP=4, 8n |

All jobs ran on `workq`, `-A datascience`, `--filesystems tegu:home`. 2-node arms used `-t 00:30:00`, 4-node `01:00:00`, ≥8-node `02:00:00`. PBS used walltime is far below the request (2–5.5 min); jobs exit as soon as training finishes.

Per-iter peak memory (GiB, from `log_metrics`): 1: 7.12 · 2: 10.05 · 3: 11.84 · 4: 7.93 · 5: 7.12 · 6: 9.16 · 7: 5.92 · 8: 5.90 · 9: 7.12 · 10: 9.79 · 11: 6.96 · 12: 21.01 · 13: 7.47 · 14: 5.46 · 15: 5.22 · 16: 5.10 · 17: 22.13 · 18: 20.21 · 19: 13.86 · 20: 9.15.

## Findings

1. **Arm 5 (the designated expected-fail) did NOT crash.** With `--compile --activation-checkpoint block`, ezpz logs the warning `"--compile + --activation-checkpoint=block will likely crash with an AOTAutograd 'tensors_saved_with_vc_check ... DeviceMesh' assertion (upstream bug; fires under FSDP2 even at --tp 1). Drop one of --ac / --compile."` and proceeds to `torch.compile(mode=default, fullgraph=True)` each of the 12 blocks. It ran to completion, exit 0, losses 12.95→14.14→12.80. The expected AOTAutograd DeviceMesh assertion did not reproduce on this stack (torch 2.16.0.dev20261015+xpu, ezpz v0.41.0, FSDP2). Arm 5 is therefore a **pass, not an expected-fail** — the spec's expectation is stale for this environment.
2. **No TP-hang.** TP=2 and TP=4 arms (7, 8, 13, 18, 20) all completed in ~2–3 min with no CCL hang; `CCL_OP_SYNC=1` default held. `CCL_WARN` lines appear (`CCL_OP_SYNC changed to be 1`, `Could not initialize Sysman API ... oneCCL will fall back to legacy behavior`) — benign.
3. **All 3 loss values per arm are noisy/random** (expected with `--dataset random`, lr=3e-3); losses hover ~12.8–16.3 rather than converging. 20b arms (17–20) show the largest third-iter bump (15.1/16.3/14.7/14.5). Do not read these as training signal.
4. **wandb init fails on every arm** (`CommError: Timed out ... api.wandb.ai ... context deadline exceeded`); ezpz continues without wandb. Not blocking; cosmetic. Would need either network egress to api.wandb.ai or `WANDB_MODE=offline`/`WANDB_DISABLED` if a clean log is wanted.
5. **Job walltime vs PBS elapsed mismatch**: `qstat` shows `resources_used.walltime` of 2–5.5 min while jobs were submitted with 30 min–2 h limits — normal; jobs exit promptly. The `R`→`F` transition happens without holding the full allocation.
6. Full logs: `/lus/tegu/projects/datascience/foremans/scratch/alcf4-bench/ezpz-mtrx-<arm>.o<jobid>`; outputs under `.../outputs/mtrx-<arm>/ezpz.examples.fsdp_tp/<timestamp>/` (train_loss.txt, report-train.md, metrics-0.jsonl).
7. Exit codes confirmed via `qstat -fx` (`Exit_status = 0` for all 20; `substate=92`).
8. 20b model reports `Total params: 20,742,804,480`; 2b reports `1,986,578,432`.

## Working submit template (generated-command mode)

```bash
ssh sunspot 'mkdir -p /lus/tegu/projects/datascience/foremans/scratch/alcf4-bench/logs'
cat > /lus/tegu/projects/datascience/foremans/scratch/alcf4-bench/xpu_env.sh <<'EOF'
#!/bin/bash
export EZPZ_REPO=/lus/tegu/projects/datascience/foremans/ezpz-src-v0.41.0
source /lus/tegu/projects/datascience/foremans/scratch/alcf4-bench/xpu_venv_setup.sh /lus/tegu/projects/datascience/foremans/venvs/xpu-torch216-sync-5a7a622f16
EOF
ezpz submit --remote sunspot -N <NODES> -q workq -A datascience -t <WALLTIME> \
  --filesystems tegu:home \
  --workdir /lus/tegu/projects/datascience/foremans/scratch/alcf4-bench \
  --job-name ezpz-mtrx-<arm> \
  --env-setup-script /lus/tegu/projects/datascience/foremans/scratch/alcf4-bench/xpu_env.sh \
  -- python3 -m ezpz.examples.fsdp_tp --model <model> --seq-len <seq> \
    --dataset random --train-iters 3 --batch-size 1 \
    --tp <TP> --loss-impl <impl> --activation-checkpoint <ac> [--compile] \
    --outdir outputs/mtrx-<arm>
# Walltime: 00:30:00 (<=2n) | 01:00:00 (4n) | 02:00:00 (>=8n)
```

Dry-run first with `--dry-run` (prints the generated PBS script; no submission). Poll with `ezpz status --remote sunspot --limit 25` and `ezpz fetch <id> --remote sunspot --lines 80`; per-job exit via `ssh sunspot "/opt/pbs/bin/qstat -fx <id> | grep -E 'Exit_status|resources_used.walltime'"`. Never rely on the walltime column of `ezpz status` for completion (it shows `—`/stale); use `qstat -fx` or the `-o` log tail.

## Machine-specific caveats

- `xpu_venv_setup.sh` must be sourced, not executed; `--env-setup-script` handles that correctly.
- `xpu_env.sh` **must** point `EZPZ_REPO` at v0.41.0 — the venv ships a stale ezpz; without the override you get the old version.
- `--filesystems tegu:home` is required on Sunspot.
- The `ezpz launch` wrapper is added automatically — do not prefix the command with `ezpz launch`.
- Do not put `--outdir` on `ezpz submit`; it belongs on the training command.
- wandb cannot reach api.wandb.ai from compute nodes; harmless, logged and skipped.
- `qstat` is at `/opt/pbs/bin/qstat`, not on PATH.
- Workdir is on Lustre; outputs (`outputs/mtrx-*`) include full plots + history JSONL — ~10s of MB per arm.
