# Aurora matrix resume (2026-12-12)

Prior agent died to a model-gateway 504 after staging and submitting arm 1 only.
State on Aurora (verified by orchestrator):
- Workdir: /lus/flare/projects/AuroraGPT/foremans/scratch/ezpz-pretrain
  (xpu_env.sh + xpu_venv_setup.sh staged, EZPZ_REPO=v0.41.0)
- Job 9196198 (ezpz-mtrx-1, debug, 2n) SUBMITTED 17:17, state R. Output will land at
  /lus/flare/projects/AuroraGPT/foremans/scratch/ezpz-pretrain/ezpz-iri.out (~ezpz-iri.err) when the job finishes — do NOT resubmit arm 1; just wait and record.
- No other matrix outputs exist yet.

Steps:
1. ssh aurora; watch 9196198 with a single background loop: `while /opt/pbs/bin/qstat 9196198 >/dev/null 2>&1; do sleep 30; done` then read ezpz-iri.out/.err tail. Record exit state via `/opt/pbs/bin/qstat -x -f 9196198 | grep -E 'job_state|Exit_status|resources_used.walltime'`.
2. Then run arms 2-20 per /Users/sam/projects/saforem2/alcf4_aibenchmarks/LLM/training/ezpz/pre/results/matrix-spec.md using the same recipe (generated-command mode, generated script via `ezpz submit --remote aurora ... --env-setup-script /lus/flare/projects/AuroraGPT/foremans/scratch/ezpz-pretrain/xpu_env.sh -- python3 -m ezpz.examples.fsdp_tp ... --outdir outputs/mtrx-<arm>`).
   - Debug queue: only one queued/running debug job per user. Multi-node arms (>2 nodes) need `large` queue with -A AuroraGPT; test with arm 14 first (4n). If large rejects, mark arms 14-16, 19, 20 blocked with exact error.
   - Note: the user's umbrella job 9176668 (23 nodes, large) is THEIRS — never touch it.
   - Arms 10 and 9 (AC=selective/full) etc. still run as specced.
3. ezpz fetch <id> may fail on IRI (as it did); the reliable path on Aurora for IRI-submitted jobs is waiting for ezpz-iri.out in the workdir, or use `ezpz submit --backend ssh` for later arms to get $WORKDIR-local logs. For consistency with arm 1, keep default backend, but if fetch keeps failing, just poll the workdir files.
4. Write results to /Users/sam/projects/saforem2/alcf4_aibenchmarks/LLM/training/ezpz/pre/results/aurora-matrix-2026-12-12.md in the spec format. Include the exact submit command used for each arm, job IDs, exit codes, walltimes, loss traces, and any OOM/hang/queue rejections.

Do NOT commit anything; do not edit other machines' reports; no qdel of anything you did not submit; no changes to user's jobs.
