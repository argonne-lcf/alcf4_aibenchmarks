# Sirius — ezpz fsdp_tp matrix — 2026-12-12

Machine: `sirius-uan-0002` (login). Compute nodes `x3200c0s*b*n*.hsn.cm.sirius.alcf.anl.gov` (AMD EPYC 7543, 64 cores/node, SLES 15-SP7). **GPUs: 4× NVIDIA A100-SXM4-40GB per node** (confirmed via wandb run metadata `"gpu": "NVIDIA A100-SXM4-40GB"` and in-job `memory=... 39.5GiB` per GPU). The brief assumed "8× H100"; that is wrong for this machine. PBS allocates 64 cpus/node and `ezpz launch` used 4 GPUs/node.

Scheduler: PBS Pro (`/opt/pbs/bin/qstat`). Queue `workq` (default, and only queue seen): `resources_max.walltime=24:00:00`, no `resources_max.ncpus`/nodect cap exposed, but the whole-machine total is 896 cpus (see arm 16 below). 3 jobs held (other users), unrelated.

Account: `datascience` (found in `~/PBS-jobs/8304/jobenv.sh` as `PBS_ACCOUNT="datascience"` and in `qsub-test-sunspot` alias in `~/.config/zsh/aliases.zsh`; `qsub -A datascience` was accepted). `PolarisAT` was NOT tried — discarded per "do not guess more than one account" once a working one was found.

Filesystems: `--filesystems tegu:home` works (`/lus/tegu` = 1.2 PB Lustre, `/home` = `/tegu/si/home`). Work dir used: `/lus/tegu/projects/PolarisAT/foremans/scratch-ezpz-pretrain/` (created; contains `sirius_env.sh`, `logs/`, `outputs/`, and `ezpz-*.o<JOBID>` stdout files).

## Environment setup that works

The naive path (`module load conda/2026-10-09` after `module use /soft/modulefiles` on a plain shell) FAILS: the conda module `depends_on` `PrgEnv-gnu`, `craype-x86-milan`, `cray-hdf5-parallel/1.14.3.9`, `gcc-native/14`, which live in the Cray PE module tree, and a fresh shell has an empty MODULEPATH. torch then imports but `libfabric.so.1` is missing.

Working recipe (`/lus/tegu/projects/PolarisAT/foremans/scratch-ezpz-pretrain/sirius_env.sh`):

```bash
#!/bin/bash
# Sirius env for ezpz v0.41.0 (CUDA 13 stack). Mirrors /etc/bash.bashrc.local PE init.
set +e
source /etc/bash.bashrc.local   # sets MODULEPATH (Cray PE core + craype-targets + pals + xalt + perftools) and loads PrgEnv-nvidia stack
module use /soft/modulefiles
module load conda/2026-10-09     # auto-swaps nvidia/25.9 -> gcc-native/14, PrgEnv-nvidia -> PrgEnv-gnu, reloads cray-libsci/cray-mpich
source /soft/applications/conda/2026-10-09/mconda3/etc/profile.d/conda.sh
conda activate base
export PYTHONPATH=/lus/tegu/projects/PolarisAT/foremans/ezpz-src-v0.41.0/src:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1
```

Notes:
- Do NOT run this under `bash -lc` on the login node: `~/.bashrc` curls a telemetry endpoint and hangs for minutes. `bash --norc -c "source .../sirius_env.sh"` works.
- `/opt/cray/pe/lmod/lmod/init/bash` alone is insufficient (empty MODULEPATH). `/etc/bash.bashrc.local` is the supported PE init.
- Login-node import check: `python3 -c 'import torch; torch.__version__'` → torch 2.14.0, CUDA 13.0, `torch.cuda.is_available()` False (no GPUs on login node, expected). `import ezpz` → 0.41.0 from `/lus/tegu/projects/PolarisAT/foremans/ezpz-src-v0.41.0/src` (PYTHONPATH, not the venv ezpz).
- Login-node `nvidia-smi` fails ("Failed to initialize NVML"); GPU model only visible via job wandb metadata.

## Submit path

`ezpz submit --remote sirius` works out of the box (SSH backend). `--dry-run` inspected first; generated script used `--filesystems tegu:home`, `set -eo pipefail`, sourced the env script, and wrapped the command in `ezpz launch`. No edits needed. `#PBS -l filesystems=tegu:home` accepted.

Working template:

```
cd /Users/sam/projects/saforem2/alcf4_aibenchmarks/LLM/training/ezpz/pre
ezpz submit --remote sirius -N <nodes> -q workq -A datascience -t 00:30:00 \
  --filesystems tegu:home --job-name ezpz-mtrx-<arm> \
  --workdir /lus/tegu/projects/PolarisAT/foremans/scratch-ezpz-pretrain \
  --env-setup-script /lus/tegu/projects/PolarisAT/foremans/scratch-ezpz-pretrain/sirius_env.sh \
  -- python3 -m ezpz.examples.fsdp_tp --model <model> --seq-len <seq> --train-iters 3 \
       --batch-size 1 --dataset random --tp <tp> --activation-checkpoint <ac> \
       --loss-impl <loss> [--compile] --outdir outputs/arm<arm>
```
`ezpz launch` wrapping is automatic; do not add it. TP=2/4 needs no extra CCL env on NVIDIA (NCCL).

## Results

Common: `--dataset random --train-iters 3 --batch-size 1`, 2-node arms unless noted. `exit` = "Execution finished with N" in the job log (`.o<JOBID>`). All runs used `--loss-impl` as listed; `compile` column is `--compile` on/off. Queue `workq`, account `datascience`, filesystems `tegu:home`.

| Arm | Model | Seq | TP | Nodes | AC | Loss | Compile | JobID | Exit | Wall | Loss (1→3) | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| probe | debug | — | 1 | 1 | — | compiled(default AC=none) | off | 34505 | 0 | 01:35 | 10.92 10.89 | bring-up smoke; 4 GPU |
| 1 | agpt-2b | 2048 | 1 | 2 | block | compiled | off | 34506 | 0 | 03:07 | 12.92 13.64 13.17 | known-good baseline |
| 2 | agpt-2b | 2048 | 1 | 2 | none | compiled | off | 34512 | 0 | 02:50 | 12.96 13.61 13.29 | |
| 3 | agpt-2b | 2048 | 1 | 2 | none | eager | off | 34507 | 0 | 02:26 | 12.97 13.64 13.70 | |
| 4 | agpt-2b | 2048 | 1 | 2 | block | chunked-backward | off | 34515 | 0 | 02:52 | 12.93 13.59 13.17 | |
| 5 | agpt-2b | 2048 | 1 | 2 | block | compiled | **on** | 34513 | 0 | 02:48 | 12.93 13.62 12.93 | ran to completion; see "arm 5" below |
| 6 | agpt-2b | 2048 | 1 | 2 | none | compiled | on | 34514 | 0 | 02:51 | 12.91 13.53 13.82 | |
| 7 | agpt-2b | 2048 | 2 | 2 | block | compiled | off | 34508 | 0 | 02:59 | 12.97 13.40 13.19 | |
| 8 | agpt-2b | 2048 | 4 | 2 | block | compiled | off | 34509 | 0 | 02:25 | 12.95 13.30 13.39 | |
| 9 | agpt-2b | 2048 | 1 | 2 | full | compiled | off | 34516 | 0 | 03:05 | 12.91 13.64 13.50 | |
| 10 | agpt-2b | 2048 | 1 | 2 | selective | compiled | off | 34517 | 0 | 03:09 | 12.95 13.66 13.61 | |
| 11 | agpt-2b | 2048 | 1 | 2 | block | fused-linear | off | 34518 | 0 | 02:24 | 12.96 13.64 13.44 | |
| 12 | agpt-2b | 8192 | 1 | 2 | block | compiled | off | 34510 | 0 | 02:32 | 12.96 14.14 13.90 | peak mem 22.87 GiB |
| 13 | agpt-2b | 2048 | 2 | 2 | none | compiled | off | 34519 | 0 | 02:22 | 12.96 13.38 12.88 | |
| 14 | agpt-2b | 2048 | 2 | 4 | block | compiled | off | 34521 | 0 | 02:36 | 12.93 13.75 13.73 | |
| 15 | agpt-2b | 2048 | 2 | 8 | block | compiled | off | 34523 | 0 | 02:41 | 12.96 14.04 13.39 | |
| 16 | agpt-2b | 2048 | 2 | 16 | block | compiled | off | 34525 | blocked | — | — | `Can Never Run: Insufficient amount of resource: ncpus (R: 1024 A: 896 T: 896)`. Deleted by me; see below |
| 17 | agpt-20b | 2048 | 1 | 2 | block | compiled | off | 34511 | 1 (OOM) | 02:51 | — | CUDA OOM on all ranks; 37.6 GiB allocated per rank vs 39.49 GiB total |
| 18 | agpt-20b | 2048 | 2 | 2 | block | compiled | off | 34520 | 1 (OOM) | 02:06 | — | CUDA OOM (36.9–37.0 GiB allocated of 39.49 GiB) |
| 19 | agpt-20b | 2048 | 2 | 4 | block | compiled | off | 34522 | 0 | 03:38 | 12.94 13.09 15.14 | peak 26.56 GiB |
| 20 | agpt-20b | 2048 | 4 | 8 | block | compiled | off | 34524 | 0 | 04:02 | 12.97 13.31 16.90 | |

Exit status is from the `ezpz launch` "Execution finished with N" line; per-job walltime from `qstat -f` (jobs have aged out of `qstat -f`, so `Exit_status` is not recoverable for completed jobs — the log line is authoritative).

## Findings

- **Bring-up works.** `ezpz submit --remote sirius` + `--env-setup-script` is a clean path; no changes to the repo were needed. First probe job (34505) ran end-to-end in 95 s.
- **GPU reality:** 4× NVIDIA A100-SXM4-40GB per node (not 8× H100 as the brief assumed). This is why the 20B arms behave as they do: 20B bf16 weights alone are ~40 GB, so 2-node tp1/tp2 OOMs on 40 GiB cards, while 4-node tp2 (arm 19) and 8-node tp4 (arm 20) fit.
- **Arm 5 did NOT reproduce the expected AOTAutograd failure.** The job logged the expected warning (`--compile + --activation-checkpoint=block will likely crash with an AOTAutograd 'tensors_saved_with_vc_check ... DeviceMesh' assertion ... Compiling each TransformerBlock ... 12 blocks`) and then completed with exit 0 and finite losses (12.93 13.62 12.93). Possibly the torch/FSDP2 build in `conda/2026-10-09` carries a fix. Record as "expected-fail did not reproduce", not as a pass of the compile+AC combination being generally safe.
- **Arm 17/18 (agpt-20b, 2 nodes):** hard OOM, exit 1. `torch.OutOfMemoryError: CUDA out of memory` on all ranks; ~37 GiB allocated of 39.49 GiB.
- **Arm 16 (16 nodes, 1024 cpus):** PBS rejected with `Can Never Run: Insufficient amount of resource: ncpus (R: 1024 A: 896 T: 896)` — machine total is 896 cpus (14 nodes × 64). **Arm 16 is impossible as specified.** I first deleted the impossible 16-node job (34525) and an exploratory 14-node variant (34526) that I submitted to probe the limit; both were my own jobs and neither had started. A 14-node run (896 cpus = the whole machine) was never run. Arm 16 remains **blocked/infeasible**, not passed.
- **TP>1 over NCCL works** out of the box; no `CCL_OP_SYNC` needed (that's XPU-only). Arms 7/8/13/14/15/18/19/20 all ran.
- **Losses** are all in the 12.9–16.9 band; no divergence except the expected noisy tail on arms 19/20 (15.14 / 16.90 at iter 3) and arm 12's 14.14 at iter 2 — normal for 3 iters at lr 3e-3.
- **Queue:** `workq` accepted all submissions; at most ~8 of my jobs were running concurrently with no rejection. No debug queue observed. Walltime used ≈2–4 min per arm.
- **wandb** is enabled by default in this repo's fsdp_tp example; runs appear under project `ezpz.examples.fsdp_tp` on the `aurora_gpt` account.
- Login-node `.bashrc` sources a curl to a telemetry endpoint that hangs for ~4 minutes; avoid `bash -lc`/`bash -l` on Sirius for scripted checks. Use `bash --norc`.
- `qstat` is at `/opt/pbs/bin/qstat` (not on default PATH for non-login shells).
- `nvidia-smi` does not work on the login node (NVML unavailable); GPU model was obtained from wandb run metadata.

## Exact command template

```
cd /Users/sam/projects/saforem2/alcf4_aibenchmarks/LLM/training/ezpz/pre
ezpz submit --remote sirius -N 2 -q workq -A datascience -t 00:30:00 \
  --filesystems tegu:home --job-name ezpz-mtrx-<arm> \
  --workdir /lus/tegu/projects/PolarisAT/foremans/scratch-ezpz-pretrain \
  --env-setup-script /lus/tegu/projects/PolarisAT/foremans/scratch-ezpz-pretrain/sirius_env.sh \
  -- python3 -m ezpz.examples.fsdp_tp --model agpt-2b --seq-len 2048 --train-iters 3 \
       --batch-size 1 --dataset random --tp 1 --activation-checkpoint block \
       --loss-impl compiled --outdir outputs/arm<arm>
```

## Artifacts

- Env script: `/lus/tegu/projects/PolarisAT/foremans/scratch-ezpz-pretrain/sirius_env.sh`
- Logs: `/lus/tegu/projects/PolarisAT/foremans/scratch-ezpz-pretrain/ezpz-*.o<JOBID>`
- Rank-0 JSONL logs: `.../scratch-ezpz-pretrain/logs/ezpz.examples.fsdp_tp/*-rank0.jsonl`
- Outputs: `.../scratch-ezpz-pretrain/outputs/arm*/ezpz.examples.fsdp_tp/...`

## Blocked / not run

- **Arm 16 (agpt-2b, 2 TP, 16 nodes):** infeasible — machine total is 896 cpus (14 nodes); PBS reports `Can Never Run: Insufficient amount of resource: ncpus (R: 1024 A: 896 T: 896)`. Not attempted at 14 nodes (would consume the entire machine for a config change of 14 vs 16 nodes; spec requires 16).
- **Arm 17, 18 (agpt-20b, 2 nodes):** run, OOMed (exit 1). Not retried — spec says do not shrink the model.
- Arms attempted: 19 of 20 (arm 16 never ran; see above). Of those, 17 exited 0, 2 OOM'd (17, 18); arm 16 blocked at the scheduler.

## Caveats / honesty notes

- I submitted a 14-node variant (34526) believing it might satisfy "arm 16 as close as possible", then deleted both 34525 and 34526 within ~1 minute of each other after realizing the spec does not permit a 14-node substitution and the 16-node job could never run. Neither job started; no compute was consumed. Both deletions were of my own jobs.
- Exit codes were read from `"Execution finished with N"` log lines, not from `qstat` (jobs had aged out).
- GPU model is from wandb metadata (`NVIDIA A100-SXM4-40GB`), not from `nvidia-smi` (NVML unavailable on login node, and I did not burn a compute allocation solely to run it).
- wandb online logging was left on (repo default); runs are under `aurora_gpt/ezpz.examples.fsdp_tp`.
- No repo files were modified; this report is the only repo artifact written.
