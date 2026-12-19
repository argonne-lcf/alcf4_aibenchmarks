#!/bin/bash
# Submit the ezpz fsdp_tp pre-training smoke via `ezpz submit`, in either of
# its two modes. No hand-written PBS directives on the command line.
#
#   --dry-run (default)  print what would be submitted, do nothing
#   --submit             stage helper scripts to the target and submit
#   --script             script mode: submit the checked-in .pbs wrapper as-is
#                        (resources come from the #PBS header, not from flags).
#                        xpu_venv_setup.sh, xpu_env.sh and xpu_job.env are staged
#                        to $WORKDIR; MODEL/SEQ_LEN/TRAIN_ITERS/... reach the wrapper
#                        via xpu_job.env (PBS does not forward local env).
#   (default)            generated-command mode: ezpz submit builds the PBS
#                        script from -N/-q/-A/... and --env-setup-script.
#
# Generated-command mode: two files under $WORKDIR are used on the target:
# `xpu_venv_setup.sh` (module stack + venv + UR/SYCL shim) and a tiny `xpu_env.sh`
# that pins VENV/EZPZ_REPO and sources the former. The generated script does:
# source $WORKDIR/xpu_env.sh  then  ezpz launch python3 -m ...
# Resource flags (-N/-q/-A/-t/--filesystems) live on the ezpz submit line.
# Knobs travel as CLI flags here, not via xpu_job.env (read by the wrapper only).
#
# Knobs (env):
#   MACHINE      target machine profile        (default: sunspot; or: aurora)
#   HOST         target host alias              (default: per MACHINE)
#   WORKDIR      remote shared-FS workdir       (default: per MACHINE)
#   NODES        nodes                           (default: 2)
#   ACCOUNT      PBS account                     (default: per MACHINE)
#   QUEUE        PBS queue                       (default: per MACHINE)
#   FS           PBS filesystems                 (default: per MACHINE)
#   WALLTIME     HH:MM:SS                        (default: per MACHINE)
#   JOB_NAME     PBS job name                    (default: ezpz-fsdp-tp-agpt2b)
#   VENV         venv on the target              (default: per MACHINE)
#   EZPZ_REPO    ezpz checkout ON THE TARGET     (default: per MACHINE; "" disables)
#   OUTDIR_TAG   suffix for outputs/ezpz-pre-<model>-<tag> (default: submit)
#   MODEL SEQ_LEN TRAIN_ITERS BATCH_SIZE TP LOSS_IMPL AC DATASET
#   EZPZ         local ezpz executable           (default: `ezpz` on PATH, else the local checkout's .venv)
#   EXTRA_EZPZ_ARGS  extra args inserted before `--` (e.g. "--copper")
#
# Machine profiles (MACHINE=):
#   sunspot  HOST=sunspot  WORKDIR=/lus/tegu/projects/datascience/foremans/scratch/alcf4-bench
#            QUEUE=workq ACCOUNT=datascience FS=tegu:home WALLTIME=00:45:00
#            VENV/EZPZ_REPO under /lus/tegu/...  WRAPPER=sunspot_fsdp_tp_agpt2b.pbs
#   aurora   HOST=aurora  WORKDIR=/lus/flare/projects/AuroraGPT/foremans/scratch/ezpz-pretrain
#            QUEUE=debug ACCOUNT=AuroraGPT FS=flare:home WALLTIME=01:00:00
#            VENV/EZPZ_REPO under /lus/flare/projects/AuroraGPT/foremans/...
#            WRAPPER=aurora_fsdp_tp_agpt2b.pbs
#
# Examples:
#   ./run_ezpz_submit.sh --dry-run
#   ./run_ezpz_submit.sh --submit
#   ./run_ezpz_submit.sh --script --submit
#   TRAIN_ITERS=20 SEQ_LEN=8192 ./run_ezpz_submit.sh --submit
set -euo pipefail

MACHINE="${MACHINE:-sunspot}"
case "${MACHINE}" in
    sunspot)
        _DEF_HOST=sunspot
        _DEF_WORKDIR=/lus/tegu/projects/datascience/foremans/scratch/alcf4-bench
        _DEF_ACCOUNT=datascience
        _DEF_QUEUE=workq
        _DEF_FS=tegu:home
        _DEF_WALLTIME=00:45:00
        _DEF_VENV=/lus/tegu/projects/datascience/foremans/venvs/xpu-torch216-sync-5a7a622f16
        _DEF_EZPZ_REPO=/lus/tegu/projects/datascience/foremans/ezpz-src-v0.41.0  # v0.41.0; the long-lived checkout is on fix/239-frozen-unit-reshard (v0.27.3)
        _DEF_WRAPPER=sunspot_fsdp_tp_agpt2b.pbs
        ;;
    aurora)
        _DEF_HOST=aurora
        _DEF_WORKDIR=/lus/flare/projects/AuroraGPT/foremans/scratch/ezpz-pretrain
        _DEF_ACCOUNT=AuroraGPT
        _DEF_QUEUE=debug
        _DEF_FS=flare:home
        _DEF_WALLTIME=01:00:00
        _DEF_VENV=/lus/flare/projects/AuroraGPT/foremans/venvs/xpu-torch216-sync-5a7a622f16
        _DEF_EZPZ_REPO=/lus/flare/projects/AuroraGPT/foremans/ezpz-src-v0.41.0  # v0.41.0; the long-lived checkout is on fix/aurora-pals-rpc-child (v0.34.1)
        _DEF_WRAPPER=aurora_fsdp_tp_agpt2b.pbs
        ;;
    *)
        echo "FATAL: unknown MACHINE=${MACHINE} (expected sunspot|aurora)" >&2
        exit 2
        ;;
esac
HOST="${HOST:-$_DEF_HOST}"
WORKDIR="${WORKDIR:-$_DEF_WORKDIR}"
ACCOUNT="${ACCOUNT:-$_DEF_ACCOUNT}"
QUEUE="${QUEUE:-$_DEF_QUEUE}"
FS="${FS:-$_DEF_FS}"
WALLTIME="${WALLTIME:-$_DEF_WALLTIME}"
VENV="${VENV:-$_DEF_VENV}"
EZPZ_REPO="${EZPZ_REPO-$_DEF_EZPZ_REPO}"
WRAPPER="${WRAPPER:-$_DEF_WRAPPER}"
NODES="${NODES:-2}"
JOB_NAME="${JOB_NAME:-ezpz-fsdp-tp-agpt2b}"

MODEL="${MODEL:-agpt-2b}"
SEQ_LEN="${SEQ_LEN:-2048}"
TRAIN_ITERS="${TRAIN_ITERS:-3}"
BATCH_SIZE="${BATCH_SIZE:-1}"
TP="${TP:-1}"
LOSS_IMPL="${LOSS_IMPL:-compiled}"
AC="${AC:-block}"
DATASET="${DATASET:-random}"
OUTDIR="outputs/ezpz-pre-${MODEL//\//_}-${OUTDIR_TAG:-submit}"

MODE=generated
SUBMIT=0
for arg in "$@"; do
    case "$arg" in
        --submit) SUBMIT=1 ;;
        --dry-run) SUBMIT=0 ;;
        --script) MODE=script ;;
        -h|--help) sed -n '2,42p' "$0"; exit 0 ;;
        *) echo "unknown argument: $arg (try --help)" >&2; exit 2 ;;
    esac
done

EZPZ_BIN="${EZPZ:-$(command -v ezpz || true)}"
if [[ -z "${EZPZ_BIN}" ]]; then
    _local="/Users/sam/projects/saforem2/ezpz/.venv/bin/ezpz"
    [[ -x "${_local}" ]] && EZPZ_BIN="${_local}"
fi
[[ -n "${EZPZ_BIN}" ]] || { echo "FATAL: ezpz not found; set EZPZ=/path/to/ezpz" >&2; exit 1; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SETUP_SRC="$HERE/scripts/xpu_venv_setup.sh"
WRAPPER_SRC="$HERE/scripts/$WRAPPER"
[[ -f "$SETUP_SRC" ]] || { echo "FATAL: missing $SETUP_SRC" >&2; exit 1; }
[[ -f "$WRAPPER_SRC" ]] || { echo "FATAL: missing $WRAPPER_SRC" >&2; exit 1; }

REMOTE_SETUP="${WORKDIR}/xpu_venv_setup.sh"
REMOTE_ENV="${WORKDIR}/xpu_env.sh"
REMOTE_JOBENV="${WORKDIR}/xpu_job.env"

LOCAL_ENV="$(mktemp)"
LOCAL_JOBENV="$(mktemp)"
trap 'rm -f "$LOCAL_ENV" "$LOCAL_JOBENV"' EXIT
{
    printf '#!/bin/bash\n'
    if [[ -n "${EZPZ_REPO}" ]]; then printf 'export EZPZ_REPO=%q\n' "$EZPZ_REPO"; fi
    printf 'source %q %q\n' "$REMOTE_SETUP" "$VENV"
} > "$LOCAL_ENV"
{
    printf '# Knobs consumed by the .pbs wrapper; written by run_ezpz_submit.sh\n'
    for _k in NODES MODEL SEQ_LEN TRAIN_ITERS BATCH_SIZE TP LOSS_IMPL AC DATASET EZPZ_LAUNCH; do
        eval "_v=\${${_k}:-}"
        [[ -n "${_v}" ]] && printf 'export %s=%q\n' "$_k" "$_v"
    done
} > "$LOCAL_JOBENV"

stage() {
    # xpu_venv_setup.sh (module stack + UR/SYCL shim), xpu_env.sh (VENV/EZPZ_REPO)
    # and xpu_job.env (MODEL/SEQ_LEN/TRAIN_ITERS/...). The script-mode wrapper
    # itself is streamed by `ezpz submit` over SSH.
    # logs/ must exist BEFORE qsub: PBS opens `-o logs/` at job start, before
    # this script runs.
    ssh "$HOST" "mkdir -p '$WORKDIR' '$WORKDIR/logs'"
    scp -q "$SETUP_SRC" "${HOST}:${REMOTE_SETUP}"
    scp -q "$LOCAL_ENV" "${HOST}:${REMOTE_ENV}"
    if [[ "${MODE}" == "script" ]]; then scp -q "$LOCAL_JOBENV" "${HOST}:${REMOTE_JOBENV}"; fi
    return 0
}

if [[ "${SUBMIT}" == "1" ]]; then
    stage
else
    echo "# stage: $SETUP_SRC -> $HOST:$REMOTE_SETUP" >&2
    echo "# stage: generated xpu_env.sh -> $HOST:$REMOTE_ENV (VENV=$VENV EZPZ_REPO=${EZPZ_REPO:-<unset>})" >&2
    [[ "${MODE}" == "script" ]] && echo "# stage: generated xpu_job.env -> $HOST:$REMOTE_JOBENV (MODEL=$MODEL SEQ_LEN=$SEQ_LEN TRAIN_ITERS=$TRAIN_ITERS TP=$TP)" >&2
fi

if [[ "${MODE}" == "script" ]]; then
    # The wrapper is streamed over SSH (`ezpz submit` writes it to
    # ~/.ezpz-remote-job.sh), so it need not exist on the target; the staged
    # xpu_venv_setup.sh / xpu_env.sh / xpu_job.env are found via PBS_O_WORKDIR.
    # Resource flags are rejected in script mode; the #PBS header owns them.
    SCRIPT_ARGS=("$HOST" --workdir "$WORKDIR")
    if [[ -n "${EXTRA_EZPZ_ARGS:-}" ]]; then
        # shellcheck disable=SC2206
        SCRIPT_ARGS+=(${EXTRA_EZPZ_ARGS})
    fi
    if [[ "${SUBMIT}" == "1" ]]; then
        exec "$EZPZ_BIN" submit "${SCRIPT_ARGS[@]}" "$WRAPPER_SRC"
    fi
    exec "$EZPZ_BIN" submit "${SCRIPT_ARGS[@]}" --dry-run "$WRAPPER_SRC"
fi

CMD=(python3 -m ezpz.examples.fsdp_tp
    --model "$MODEL"
    --seq-len "$SEQ_LEN"
    --dataset "$DATASET"
    --train-iters "$TRAIN_ITERS"
    --batch-size "$BATCH_SIZE"
    --tp "$TP"
    --loss-impl "$LOSS_IMPL"
    --activation-checkpoint "$AC"
    --outdir "$OUTDIR")

SUBMIT_ARGS=(
    "$HOST"
    -N "$NODES"
    -q "$QUEUE"
    -A "$ACCOUNT"
    -t "$WALLTIME"
    --filesystems "$FS"
    --job-name "$JOB_NAME"
    --workdir "$WORKDIR"
    --env-setup-script "$REMOTE_ENV"
)
if [[ -n "${EXTRA_EZPZ_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    SUBMIT_ARGS+=(${EXTRA_EZPZ_ARGS})
fi
if [[ "${SUBMIT}" == "1" ]]; then
    exec "$EZPZ_BIN" submit "${SUBMIT_ARGS[@]}" -- "${CMD[@]}"
else
    exec "$EZPZ_BIN" submit "${SUBMIT_ARGS[@]}" --dry-run -- "${CMD[@]}"
fi
