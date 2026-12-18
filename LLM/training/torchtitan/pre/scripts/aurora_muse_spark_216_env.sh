#!/usr/bin/env bash
# Aurora torch 2.16 runtime for Muse Spark pipeline parallelism.
#
# The released Muse recipe needs PyTorch's post-metadata-inference cleanup
# registrar, which exists in the staged torch 2.16 build but not torch 2.15.
# The torch 2.16 wheel's UR/SYCL libraries must precede the older oneAPI
# module copies without shadowing the system MPI/libfabric stack, so expose
# only that library set through a private symlink directory.

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    echo "aurora_muse_spark_216_env.sh: source this file, do not execute it" >&2
    exit 2
fi

MODERN_BENCH_ROOT="${MODERN_BENCH_ROOT:-/lus/flare/projects/datascience/foremans/torchtitan-modern-bench-2026-12-16}"
VENV="${VENV:-/lus/flare/projects/AuroraGPT/foremans/venvs/xpu-torch216-sync-5a7a622f16}"
EZPZ_REPO="${EZPZ_REPO:-/lus/flare/projects/AuroraGPT/foremans/ezpz-src-v0.41.0}"
OVERLAY="${OVERLAY:-${MODERN_BENCH_ROOT}/runtime-overlay-xpu215}"

if ! command -v module >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source /usr/share/lmod/lmod/init/bash 2>/dev/null || true
fi
# PBS batch shells don't inherit the login shell's MODULEPATH.
if [[ -d /opt/aurora/26.181.0/modulefiles ]]; then
    export MODULEPATH="/opt/aurora/26.181.0/modulefiles${MODULEPATH:+:${MODULEPATH}}"
fi
module load oneapi/release/2026.1.0 hdf5 pti-gpu || {
    echo "FATAL: failed to load Aurora oneAPI modules" >&2
    return 1
}

[[ -x "${VENV}/bin/python" ]] || {
    echo "FATAL: missing torch 2.16 venv: ${VENV}" >&2
    return 1
}

_LD_FIRST="${MODERN_BENCH_ROOT}/.cache/xpu-ld-first/$(basename "${VENV}")"
if [[ ! -e "${_LD_FIRST}/.complete" ]]; then
    mkdir -p "${_LD_FIRST}"
    for _lib in "${VENV}"/lib/libur_* "${VENV}"/lib/libsycl.so* \
                "${VENV}"/lib/libumf* "${VENV}"/lib/libtcm*; do
        [[ -e "${_lib}" ]] && ln -sf "${_lib}" "${_LD_FIRST}/"
    done
    touch "${_LD_FIRST}/.complete"
fi

export VIRTUAL_ENV="${VENV}"
export PATH="${VENV}/bin:${PATH}"
export LD_LIBRARY_PATH="${_LD_FIRST}:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${OVERLAY}:${EZPZ_REPO}/src:${MODERN_BENCH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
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
hash -r