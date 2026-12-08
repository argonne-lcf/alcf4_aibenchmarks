#!/bin/bash
# Submit one machine-specific PBS job, or preview the exact submission.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
if [[ $# -lt 1 || ! "$1" =~ ^(tara|sunspot)$ ]]; then
    printf 'Usage: bash jobscript.sh {tara|sunspot} [--dry-run] [qsub options...]\n' >&2
    exit 2
fi
MACHINE=$1; shift
DRY_RUN=0
if [[ ${1:-} == --dry-run ]]; then DRY_RUN=1; shift; fi
# Export a stable checkout path: PBS spool locations are not the source tree.
COMMAND=(qsub -v "MINIAPP_ROOT=$ROOT" "$@" "$ROOT/$MACHINE/jobscripts/run.pbs")
if [[ $DRY_RUN == 1 ]]; then printf '%q ' "${COMMAND[@]}"; printf '\n'; else exec "${COMMAND[@]}"; fi
