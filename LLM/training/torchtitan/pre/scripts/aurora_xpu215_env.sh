#!/usr/bin/env bash
# Aurora benchmark runtime: validated torch 2.15 XPU + benchmark-only overlay.
#
# Source this file from a PBS job (or an interactive compute-node shell):
#   source /path/to/aurora_xpu215_env.sh
#
# The base venv is the site-validated torch 2.15 XPU runtime. The overlay holds
# only benchmark-specific package overrides, so the shared venv's original
# spmd-types, MPI, and system libraries are not modified. Override any of these
# paths through the environment when staging on another filesystem.

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    echo "aurora_xpu215_env.sh: source this file, do not execute it" >&2
    exit 2
fi

MODERN_BENCH_ROOT="${MODERN_BENCH_ROOT:-/lus/flare/projects/datascience/foremans/torchtitan-modern-bench-2026-12-16}"
BASE_VENV="${BASE_VENV:-/lus/flare/projects/AuroraGPT/foremans/venvs/xpu-torch215}"
EZPZ_REPO="${EZPZ_REPO:-/lus/flare/projects/AuroraGPT/foremans/ezpz-src-v0.41.0}"
OVERLAY="${OVERLAY:-${MODERN_BENCH_ROOT}/runtime-overlay-xpu215}"

if ! command -v module >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source /usr/share/lmod/lmod/init/bash 2>/dev/null || true
fi
module load oneapi/release/2026.1.0 hdf5 pti-gpu || {
    echo "FATAL: failed to load Aurora oneAPI modules" >&2
    return 1
}

[[ -x "${BASE_VENV}/bin/python" ]] || {
    echo "FATAL: missing base Python: ${BASE_VENV}/bin/python" >&2
    return 1
}
[[ -d "${OVERLAY}/spmd_types" ]] || {
    echo "FATAL: missing runtime overlay: ${OVERLAY}" >&2
    return 1
}
[[ -d "${EZPZ_REPO}/src" && -d "${MODERN_BENCH_ROOT}" ]] || {
    echo "FATAL: missing ezpz or torchtitan checkout" >&2
    return 1
}

# torch 2.15 XPU needs its own UR loader. Prepending the whole venv lib also
# exposes bundled impi-rt, which shadows site MPICH/PMIx and breaks
# MPI_Init_thread. Preload only the loader and leave LD_LIBRARY_PATH alone.
export LD_PRELOAD="${BASE_VENV}/lib/libur_loader.so.0${LD_PRELOAD:+:${LD_PRELOAD}}"
export PYTHONPATH="${OVERLAY}:${EZPZ_REPO}/src:${MODERN_BENCH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PATH="${BASE_VENV}/bin:${PATH}"

export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export ONEAPI_DEVICE_SELECTOR='opencl:gpu;level_zero:gpu'
export CCL_PROCESS_LAUNCHER=pmix
export CCL_OP_SYNC="${CCL_OP_SYNC:-1}"
export CCL_SYCL_KERNEL_SYNC=0
export CCL_ATL_SYNC_COLL=1
export CCL_KVS_MODE=pmi
export PALS_RPC_TIMEOUT=600
export TORCH_CPP_LOG_LEVEL=ERROR
export HF_HUB_OFFLINE=1
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1