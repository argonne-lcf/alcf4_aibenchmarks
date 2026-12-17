#!/usr/bin/env bash
# Run one modern-model torchtitan benchmark recipe from inside an allocation.
#
# Required:
#   FORK       torchtitan checkout containing torchtitan_recipes/benchmarks
#   CONFIG     recipe function, e.g. qwen3_8b_2k_flex
#
# Optional:
#   MODULE     recipe module (default: torchtitan_recipes.benchmarks.modern_pretrain)
#   ENV_SETUP  shell script to source before launch (XPU venv/module setup)
#   NPROC      total ranks (default: detected from PBS_NODEFILE * NGPU_PER_NODE)
#   NGPU_PER_NODE  ranks per node (default: 12 for Aurora/Sunspot, 4 otherwise)
#   OUTDIR     output directory (default: $PWD/outputs/<CONFIG>)
#   EZPZ       launcher (default: ezpz on PATH)
#   EXTRA      extra train CLI args, word-split (e.g. --training.steps=20)
#
# Example (Sunspot, after staging the fork and XPU setup):
#   FORK=/lus/tegu/projects/datascience/foremans/torchtitan-par-2026-12-14 \
#   ENV_SETUP=/lus/tegu/projects/datascience/foremans/scratch/alcf4-bench/xpu_env.sh \
#   CONFIG=qwen3_8b_2k NPROC=12 \
#     ./run_modern_pretrain.sh
set -eo pipefail

FORK="${FORK:?set FORK=/path/to/torchtitan-checkout}"
CONFIG="${CONFIG:?set CONFIG=qwen3_0_6b_2k|qwen3_8b_2k|qwen3_8b_2k_flex|qwen3_8b_2k_flex_mb2|qwen3_8b_2k_flex_mb4|qwen3_8b_2k_flex_fullremat|qwen3_8b_2k_flex_fullremat_mb2|qwen3_8b_2k_tp2|qwen3_8b_2k_flex_tp2|qwen3_32b_2k|qwen3_32b_2k_tp2|qwen3_30b_a3b_2k|qwen3_30b_a3b_2k_ep2|qwen35_4b_2k|qwen35_35b_a3b_2k}"
MODULE="${MODULE:-torchtitan_recipes.benchmarks.modern_pretrain}"
EZPZ="${EZPZ:-ezpz}"

case "$(hostname -s)" in
    x4*|x1*|aurora*|sunspot*) _DEFAULT_PPN=12 ;;
    *) _DEFAULT_PPN=4 ;;
esac
NGPU_PER_NODE="${NGPU_PER_NODE:-$_DEFAULT_PPN}"
if [[ -n "${NPROC:-}" ]]; then
    :
elif [[ -n "${PBS_NODEFILE:-}" && -r "${PBS_NODEFILE}" ]]; then
    NNODES=$(sort -u "${PBS_NODEFILE}" | wc -l)
    NPROC=$((NNODES * NGPU_PER_NODE))
else
    NPROC="${NGPU_PER_NODE}"
fi
OUTDIR="${OUTDIR:-${PWD}/outputs/${CONFIG}}"

cd "${FORK}"
if [[ -n "${ENV_SETUP:-}" ]]; then
    # shellcheck disable=SC1090
    source "${ENV_SETUP}"
fi
mkdir -p "${OUTDIR}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export WANDB_MODE=offline

CMD=(python3 -m torchtitan.experiments.ezpz.train --module "${MODULE}" --config "${CONFIG}" --dump-folder "${OUTDIR}")
# EXTRA is word-split intentionally so it can carry multiple flags.
# shellcheck disable=SC2206
[[ -n "${EXTRA:-}" ]] && CMD+=(${EXTRA})
echo "=== host=$(hostname) nproc=${NPROC} ppn=${NGPU_PER_NODE} module=${MODULE} config=${CONFIG} outdir=${OUTDIR} ==="
exec "${EZPZ}" launch --nproc "${NPROC}" --ppn "${NGPU_PER_NODE}" -- "${CMD[@]}"
