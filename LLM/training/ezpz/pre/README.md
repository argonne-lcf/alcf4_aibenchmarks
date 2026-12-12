# Pre-training Benchmarks (ezpz)

Status: **20-arm config-coverage matrix run on all four machines against ezpz v0.41.0 (2026-12-12)** — see [results/matrix-summary-2026-12-12.md](results/matrix-summary-2026-12-12.md) and the per-machine reports under [`results/`](results/). Sunspot 20/20 exit 0; Aurora 20/20 exit 0 (multi-node via `debug-scaling` after `large` ACL-denied and `capacity` refused); Polaris 17/17 runnable arms exit 0 (arms 17/18 agpt-20b OOM; arm 16 submitted via `prod` (routes to `small`; direct `small` denied)); Sirius 17/17 runnable arms exit 0 (17/18 OOM; arm 16 infeasible — machine is 14 nodes). Earlier smokes (2026-12-10, v0.40.1): Aurora 9188005, Sunspot 12487445/12487446, Polaris 8048117 — all exit 0. (Earlier same-day runs 12487367/12487374/12487350 ran on stale ezpz ≤0.27.3; Aurora 9187954 on stale 0.34.1 — disregarded.)

## Goal

Measure from-scratch training throughput through the ezpz path
(`ezpz launch` / `ezpz submit` → `ezpz.examples.fsdp_tp` or an equivalent
training script) on Aurora, Sunspot, Polaris, Sirius. This complements the
torchtitan track: same models, same metrics, different runtime — useful for
validating the launcher, the FSDP2/TP path, and cross-machine portability
rather than framework peak.

## Sunspot smoke (2026-12-10, job 12487350)

- Nodes: 2 × 12 XPU (`x1921c4s3b0n0`, `x1921c4s4b0n0`), 24 ranks, `ezpz launch --nproc 24 --ppn 12`, `CCL_OP_SYNC=1`, `ZE_FLAT_DEVICE_HIERARCHY=FLAT`.
- `TRAIN_ITERS=3 SEQ_LEN=2048 LOSS_IMPL=compiled`, synthetic (`DATASET=random`). Loss 12.89 → 14.12 → 13.55. Step time ~0.54 s (iter ≥ 2), ~35.3 TFLOP/s/GPU, MFU ≈ 11.8, ~90k tokens/s aggregate. Peak memory 7.12 GiB of 64 GiB.
- Walltime 2m39s (of 45m requested); logs at `logs/12487350.*.OU` in the submit dir (`/lus/tegu/projects/datascience/foremans/scratch/alcf4-bench/logs/`).
- Required for the venv path: `ezpz_setup <venv>` + prepend a cache dir holding only the venv's `libur_*`/`libsycl.so*`/`libumf*`/`libtcm*` (the system oneAPI `libur_loader` is too old for the torch wheel → `urGraphGetIdExp`; the venv's full `lib/` on `LD_LIBRARY_PATH` shadows PALS/Intel MPI → `PMIX_Init -25`). The scripts do this automatically; do not hand-set `LD_LIBRARY_PATH=$VENV/lib`.

## Polaris smoke (2026-12-10, job 8048117)

2 × A100 (4/node), `ezpz submit polaris <workdir> --script` script mode (`#PBS -A AuroraGPT -q debug -l filesystems=eagle:home`), `TRAIN_ITERS=3 SEQ_LEN=2048 DATASET=random`.
Exit 0, walltime 2m32s; loss 12.98 → 13.62 → 12.78. Log shows `ezpz 0.40.1` imported from a source checkout at `/lus/eagle/projects/datascience/foremans/ezpz-src-v0.40.1/src` (via `PYTHONPATH`), `torch 2.14.0+cu130`, `mpi4py 4.1.2` linked against cray-mpich, python 3.13. Launcher invoked as `python3 -m ezpz.launch` so the v0.40.1 launcher matches the imported package.
- Environment (verified on compute nodes): `module use /soft/modulefiles; module load conda/2026-10-01` then `source /soft/applications/conda/2026-10-01/mconda3/etc/profile.d/conda.sh && conda activate base`. conda base ships torch 2.14.0 + mpi4py 4.1.2 (built against `/opt/cray/pe/lib64/libmpi_gnu.so.12`, cray-mpich 9.1.0) — no private mpi4py build needed. The shipped `2025-09-25` conda default and the repo's `sync84-torch214-cu` venv (ezpz 0.27.3) are **not** usable for this; the `torch215-181519test` venv lacks ezpz/mpi4py.
- ezpz source: `git archive v0.40.1 | ssh polaris 'tar -x -C …/ezpz-src-v0.40.1'`; not a git repo. `PYTHONPATH=<that>/src` shadows conda's ezpz 0.27.5.
- Lmod lives at `/opt/cray/pe/lmod/lmod/init/bash` (not `/usr/share/lmod/Lmod`); login-node `PYTHONPATH`/`module` state does not carry to compute nodes.
- OpenMPI/PMI is not used; `PALS` `mpiexec` is driven by `ezpz launch` (`--np 8 --ppn 4 --no-transfer --cpu-bind=depth`). Job's `logs/` directory had to exist before submit.
- 1 of 2 permitted debug jobs used.

## Aurora smoke (2026-12-10, job 9188005)

2 × 12-tile XPU (`x4203c0s1b0n0`, `x4203c0s2b0n0`), `ezpz submit aurora --script` (script mode; `MACHINE=aurora`), `#PBS -q debug -A AuroraGPT -l select=2 filesystems=flare:home`, `TRAIN_ITERS=3 SEQ_LEN=2048 DATASET=random`. Exit 0, walltime 9m12s; loss 12.94 → 14.08 → 13.75.
- ezpz source: `git archive v0.40.1 | ssh aurora 'tar -x -C …/ezpz-src-v0.40.1'` (not a git repo); the job imported `/lus/flare/projects/AuroraGPT/foremans/ezpz-src-v0.40.1/src/ezpz/__init__.py` via `PYTHONPATH` (via staged `xpu_env.sh` → `xpu_venv_setup.sh`). torch `2.16.0.dev20261015+xpu`. The venv at `…/venvs/xpu-torch216-sync-5a7a622f16` ships ezpz 0.34.1 and was deliberately NOT used for the run.
- Do not point `EZPZ_REPO` at the long-lived `…/projects/saforem2/ezpz` checkout on Aurora: it sits on `fix/aurora-pals-rpc-child` @ `0a1404a` (v0.34.1) and silently shadows the intended version.
- `logs/` must be created in `WORKDIR` before submit; `xpu_job.env` carries `MODEL/SEQ_LEN/TRAIN_ITERS` since PBS does not forward local env.
- Debug queue: one running debug job per user; 1h walltime. `qstat` lives at `/opt/pbs/bin/qstat`.
- Aurora smoke command:
  `MACHINE=aurora EZPZ_REPO=/lus/flare/projects/AuroraGPT/foremans/ezpz-src-v0.40.1 TRAIN_ITERS=3 SEQ_LEN=2048 ./run_ezpz_submit.sh --script --submit`

## Model matrix

`ezpz.examples.fsdp_tp` built-in presets (`--model`):

| Preset | Arch (approx) | Notes |
|---|---|---|
| `debug` | tiny | smoke only |
| `s` / `m` / `l` | ~125M / ~250M / ~500M, 2048 seq | single-node |
| `xl` | ~1.5B, seq 2048 | |
| `xxl` | ~7B (4096 dim, 32L), seq 4096 | Llama-7B-class |
| `xxxl` | ~13B (5120 dim, 40L), seq 4096 | |
| `agpt-2b` | 2048 dim, 12L, 16H/4KV, 256128 vocab, seq 8192 | matches `agpt_2b` in the torchtitan fork; A/B against it |
| `agpt-20b` | 5120 dim, 64L, 40H/8KV, 256128 vocab, seq 2048 (override to 8192 to match production) | matches `agpt_20b` |

The `agpt-*` presets exist specifically so the ezpz path can be A/B'd against
torchtitan on identical architectures. Use them at `--seq-len 8192` for
comparability with AuroraGPT production runs.

AuroraGPT-4B/10B (`5b_olmo2tok_dp12` / `10b_olmo2tok_dp12` geometry) are **not**
yet exposed as fsdp_tp presets — adding them is a prerequisite for those rows.
Muse Spark 816B-A42B is out of scope for the ezpz path (use torchtitan).

Reference architectures for cross-machine checks: Llama-3.1-8B-class (`xxl`)
and Llama-3.1-70B-class (multi-node `xxl` scaled out, or explicit dims).

## Machines and settings

| Machine | GPUs/node | Notes |
|---|---|---|
| Aurora | 12 XPU | `agpt-2b` single-node → multi-node scaling; compare vs torchtitan fork MFU |
| Sunspot | 12 XPU | 2-node validation before Aurora scale-out |
| Polaris | 4× A100 | CUDA reference; `agpt-2b` at 1–8 nodes |
| Sirius | 4× A100-SXM4-40GB (14 nodes) | CUDA at scale; `agpt-2b`/`agpt-20b`; compare vs Polaris. Bring-up verified 2026-12-12 (workq, acct `datascience`, `tegu:home`, conda/2026-10-09) |

## Runnable scripts

All in `scripts/`. Every script is parameterized via `qsub -v` (or `EZPZ_*=...` in generated-command mode). `sunspot_fsdp_tp_agpt2b.pbs` is verified on hardware (job 12487350); the others are untested.

There are three equivalent ways to run the Sunspot smoke, all sharing the same `scripts/xpu_venv_setup.sh`:

1. **Direct PBS** (what ran for job 12487350):
   `cd <scratch-dir> && mkdir -p logs && qsub -v VENV=<venv>,EZPZ_REPO=<checkout> <repo>/LLM/training/ezpz/pre/scripts/sunspot_fsdp_tp_agpt2b.pbs`
2. **`ezpz submit` script mode** — streams the wrapper over SSH; `#PBS` directives own resources. PBS does **not** forward local env to the job, so `run_ezpz_submit.sh` also stages `xpu_job.env` (`MODEL`/`SEQ_LEN`/`TRAIN_ITERS`/`TP`/...); the wrapper sources it after `cd "${PBS_O_WORKDIR}"`:
   `./run_ezpz_submit.sh --script --submit`
   Note: `ezpz_setup` (sourced via `xpu_env.sh`) rewrites `PBS_O_WORKDIR` to the cwd when they differ — the wrapper therefore `cd`s **before** sourcing anything.
3. **`ezpz submit` generated-command mode** — ezpz builds the PBS script from flags (`-N/-q/-A/-t/--filesystems`), wraps the command in `ezpz launch`, and sources `xpu_env.sh` via `--env-setup-script`:
   `./run_ezpz_submit.sh --submit`   (or `--dry-run` to print the script)

`run_ezpz_submit.sh` (in this directory) implements (2) and (3), stages `xpu_venv_setup.sh`, `xpu_env.sh` (and in script mode, `xpu_job.env`) into `$WORKDIR` over ssh/scp, and defaults to Sunspot paths. `TRAIN_ITERS`/`SEQ_LEN`/... given on the command line reach the wrapper only in script mode via `xpu_job.env`; in generated-command mode they are passed as CLI flags. Knobs: `HOST`, `WORKDIR`, `NODES`, `ACCOUNT`, `QUEUE`, `FS`, `WALLTIME`, `JOB_NAME`, `VENV`, `EZPZ_REPO`, `MODEL`, `SEQ_LEN`, `TRAIN_ITERS`, `BATCH_SIZE`, `TP`, `LOSS_IMPL`, `AC`, `DATASET`, `OUTDIR_TAG`, `EXTRA_EZPZ_ARGS`. See `./run_ezpz_submit.sh --help`. Generated-command mode does not use `logs/`; the wrapper's stdout lands at `$WORKDIR/<job-name>.o<JOBID>` (ezpz `cd`s into `--workdir` before running) — pass `--dry-run` to inspect. Script mode keeps `#PBS -o logs/`.

| Script | Machine | Invocation |
|---|---|---|
| `aurora_fsdp_tp_agpt2b.pbs` | Aurora (12 XPU/node) | `mkdir -p logs && qsub -A AuroraGPT -q debug LLM/training/ezpz/pre/scripts/aurora_fsdp_tp_agpt2b.pbs` |
| `sunspot_fsdp_tp_agpt2b.pbs` | Sunspot (12 XPU/node) | `qsub -A datascience -q workq LLM/training/ezpz/pre/scripts/sunspot_fsdp_tp_agpt2b.pbs` |
| `polaris_fsdp_tp_agpt2b.pbs` | Polaris (4× A100) | `ezpz submit polaris <workdir> scripts/polaris_fsdp_tp_agpt2b.pbs` (smoke ran with `#PBS -A AuroraGPT -q debug -l filesystems=eagle:home`; or `qsub -A <account> -q debug ...`) |
| `sirius_fsdp_tp_agpt2b.pbs` | Sirius (4× A100-40GB) | bring-up verified 2026-12-12 (workq, `datascience`, `tegu:home`, conda/2026-10-09); matrix results in `results/sirius-matrix-2026-12-12.md` |
| `run_ezpz_benchmark.sh` | any (inside allocation) | regression gate wrapping `ezpz benchmark --examples fsdp_tp --model agpt-2b` |
| `run_ezpz_submit.sh` | Sunspot (default) and Aurora (`MACHINE=aurora`) via `ezpz submit` | see above; `--script` for wrapper mode, default generated-command mode |

Common knobs: `NODES`, `MODEL`, `SEQ_LEN`, `TRAIN_ITERS`, `BATCH_SIZE`, `TP`, `LOSS_IMPL`, `AC`, `DATASET` (default `random` = synthetic tokens). See each script header for the full list.

Verified against the ezpz source: `--model` presets (`agpt-2b`/`agpt-20b`), `--train-iters`, `--seq-len`, `--dataset` (`random` = synthetic), `--loss-impl`, `--activation-checkpoint`, `--outdir`, `ezpz launch --nproc/--ppn`. `ezpz benchmark` flags per `docs/cli/benchmark.md`; the code path for `--examples` is signed off by reading `ezpz/examples/run_all.py`.

Open items specific to these scripts:

- [x] Sirius PBS directives confirmed 2026-12-12: `workq`, account `datascience`, `--filesystems tegu:home`, conda/2026-10-09 (CUDA 13 / cuDNN 9.26) after `source /etc/bash.bashrc.local` — see `results/sirius-matrix-2026-12-12.md`. The wrapper `sirius_fsdp_tp_agpt2b.pbs` still needs regeneration against these settings before reuse.
- [ ] Polaris: verified path is `conda/2026-10-01` + v0.41.0 source overlay (`PYTHONPATH=…/ezpz-src-v0.41.0/src`); the shipped site conda is not usable, and `sync84-torch214-cu` ships ezpz 0.27.3. Decide whether to build a dedicated venv.
- [x] `run_ezpz_submit.sh` verified end-to-end on Sunspot in both modes: script mode (job 12487367, `TRAIN_ITERS=3 SEQ_LEN=2048`, exit 0, 2m49s) and generated-command mode (job 12487374, same knobs, exit 0, 1m20s). Gotchas fixed: the wrapper must `cd "${PBS_O_WORKDIR}"` **before** sourcing anything (`ezpz_setup` rewrites `PBS_O_WORKDIR` to the cwd when they differ); PBS does not forward local env, so wrapper knobs travel via a staged `xpu_job.env`; and a trailing `[[ ... ]] && cmd` as the last line of the `stage` function made `set -e` kill the script silently (job never submitted, exit 1, no output). Job 12487364 was the first script-mode failure (`FATAL: xpu_venv_setup.sh not found`).

## Submission notes (ezpz submit on ALCF)

`ezpz submit <host>` (positional host, or `--remote <host>`) submits from a login
node over SSH. Two modes:

- **Generated-command mode** (default): you pass resource flags
  (`-N/-q/-A/-t/--filesystems`) and a command; ezpz builds the PBS script,
  emits `#!/bin/bash --login` plus the ALCF proxy lines, wraps the command in
  `ezpz launch` (hostfile + CPU binding), and sources any
  `--env-setup-script PATH` before it. Output lands at
  `<workdir>/<job-name>.o<JOBID>` (ezpz `cd`s into `--workdir` first), so no
  `logs/` directory is needed. Use `--dry-run` to print the script without
  submitting — do this first.
- **Script mode** (`ezpz submit job.pbs`): the `#PBS` directives in the
  script own everything; resource flags and `--env`/`--env-setup-script` are
  rejected. The local file is streamed to the target and submitted with a bare
  `qsub`. `--dry-run` still works to inspect. `#PBS -o logs/` is honored
  verbatim, so `logs/` must exist before submit.

Hard-won caveats:

- **Job 12487364** (first script-mode attempt) failed with
  `FATAL: xpu_venv_setup.sh not found`: `ezpz_setup` (sourced via
  `xpu_env.sh`) rewrites `PBS_O_WORKDIR` to the current directory when they
  differ, so the staged scripts were looked up in the wrong place. Fix: the
  wrapper `cd "${PBS_O_WORKDIR}"` **before** sourcing anything, and knobs
  travel via a staged `xpu_job.env` (sourced after the `cd`), not via the
  local environment.
- PBS does **not** forward the submitting shell's environment to the job.
  Anything the job needs (`TRAIN_ITERS`, `SEQ_LEN`, `VENV`, ...) must be staged
  onto the shared filesystem (e.g. `xpu_job.env`) or passed as `ezpz submit`
  flags (generated-command mode only).
- `logs/` must exist **before** `qsub` when the script uses `#PBS -o logs/` —
  PBS opens the output file at submit time, not at job start.
- Debug queues allow **one queued/running debug job per user** and cap jobs at
  **2 nodes / 1h walltime**.
- Local `qstat` is not on `PATH` on the login nodes — use
  `/opt/pbs/bin/qstat -f <jobid>` to inspect a job.
- Compute nodes have no route to the internet except through the ALCF proxy
  (`http_proxy=http://proxy.alcf.anl.gov:3128`, likewise `https_proxy`;
  `no_proxy` for site-internal hosts). `ezpz submit` emits these into the
  generated script; script mode must set them itself. Any in-job downloads
  (HF hub, pip) need them.
- **ezpz version skew**: the local `ezpz` CLI reports 0.41.0, while the target
  venvs carry older in-venv installs (0.34.1 / 0.27.3 observed). Don't rely on
  whatever the venv ships — pass an explicit checkout via
  `PYTHONPATH=<checkout>/src` or `--env-setup-script` pointing at a current
  source, so the job runs the code you think it does. All 2026-12-12 matrix runs used v0.41.0 staged from the release tag.
  Results by machine are in [`results/matrix-summary-2026-12-12.md`](results/matrix-summary-2026-12-12.md).

Status matrix (2026-12-10 smokes; 2026-12-12 matrix runs against v0.41.0):

| Machine | Mode | Status |
|---|---|---|
| Sunspot | script mode (`./run_ezpz_submit.sh --script --submit`) with `EZPZ_REPO=…/ezpz-src-v0.41.0` | **VERIFIED 2026-12-10** — job 12487445, `TRAIN_ITERS=3 SEQ_LEN=2048`, exit 0, 3m01s, `ezpz 0.40.1`, loss 12.99→14.15→13.82 |
| Sunspot | generated-command mode (`./run_ezpz_submit.sh --submit`) with `EZPZ_REPO=…/ezpz-src-v0.41.0` | **VERIFIED 2026-12-10** — job 12487446, same knobs, exit 0, 2m58s, v0.40.1 utils.sh in log |

Earlier same-day runs 12487367/12487374 used the stale on-machine checkout (`ezpz 0.27.3` from `…/projects/saforem2/ezpz` @ `236e4c4`, branch `fix/239-frozen-unit-reshard`). Functional but not "latest ezpz"; superseded by the jobs above.
| Aurora | 2-node debug smoke (`MACHINE=aurora EZPZ_REPO=…/ezpz-src-v0.41.0 ./run_ezpz_submit.sh --script --submit`) | **VERIFIED 2026-12-10** — job 9188005, `TRAIN_ITERS=3 SEQ_LEN=2048`, exit 0, 9m12s, `ezpz 0.40.1` from `/lus/flare/projects/AuroraGPT/foremans/ezpz-src-v0.40.1`, loss 12.94→14.08→13.75. Earlier attempts: 9187954 (stale 0.34.1, discarded), 9187993 (cancelled while queued) |
| Polaris | script mode on `conda/2026-10-01` + v0.40.1 source overlay | **VERIFIED 2026-12-10** — job 8048117, `TRAIN_ITERS=3 SEQ_LEN=2048`, exit 0, 2m32s, `ezpz 0.40.1` from `/lus/eagle/projects/datascience/foremans/ezpz-src-v0.40.1` |

**2026-12-12 matrix (ezpz v0.41.0):** Sunspot 20/20 exit 0 (`workq`); Aurora 20/20 exit 0 (≤2-node arms on `debug`; 4–16-node arms on `debug-scaling` after `large` ACL-denied and `capacity` jobs refused with `at_queue` insufficient); Polaris 17/17 runnable arms exit 0, arms 17/18 (agpt-20b, 2 nodes) CUDA OOM, arm 16 submitted via `prod` → routes to `small` (job 8055893; direct `small` denied; `debug-scaling` caps at 10 nodes); Sirius (4× A100-40GB, `workq`, acct `datascience`) 17/17 runnable arms exit 0, arms 17/18 OOM, arm 16 infeasible (14-node machine). Cross-machine table: `results/matrix-summary-2026-12-12.md`.

The earlier direct-PBS run (job 12487350, 2026-12-10, 2-node `agpt-2b`, exit 0)
is recorded under [Sunspot smoke](#sunspot-smoke-2026-12-10-job-12487350) above.

## Sweep

- Nodes: 1, 2, 4, 8, 16 (+ larger for agpt-20b)
- TP: 1, 2, 4 (TP>2 historically costly on XPU — measure, don't assume)
- Activation checkpointing on/off (`--activation-checkpoint`)
- Precision: bf16 default
- `torch.compile` on/off if exposed by the example
- `ezpz benchmark` example sweep as a regression gate before each run campaign

## Metrics

- tokens/s/GPU, aggregate tokens/s, step time, MFU (state peak-FLOPS assumption)
- peak memory per device
- launch overhead (queue → first step), time-to-first-checkpoint
- checkpoint save/load wall time and restart success (kill and resume once per config)
- loss at fixed step count (sanity, vs torchtitan reference)

## Reporting

`results/<machine>/<date>-<preset>.md` with the resolved command line, env
(`ezpz --version`, torch, driver), node list, and the metrics above. For A/B
against torchtitan, use identical global batch, seq len, and data.

## Open items

- [ ] Add `agpt-4b` / `agpt-10b` presets to `fsdp_tp` (dp12-compatible hidden dims).
- [ ] Confirm seq_len default for `agpt-20b` (2048 in the preset vs 8192 production) — benchmark at 8192.
- [ ] Decide dataset: real (OLMo-mix-1124 subset) vs. synthetic tokens for pure throughput.
- [ ] Checkpoint/restart protocol for the stability metric.
