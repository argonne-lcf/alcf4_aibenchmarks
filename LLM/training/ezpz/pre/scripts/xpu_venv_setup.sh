#!/bin/bash
# Shared XPU environment setup for the ezpz fsdp_tp benchmark scripts.
# Sourced by the .pbs wrappers and usable as `ezpz submit --env-setup-script`.
#
# Usage:
#   source xpu_venv_setup.sh /path/to/venv
#   # or: VENV=/path/to/venv source xpu_venv_setup.sh
#
# Optional env:
#   EZPZ_REPO   ezpz checkout; if set and contains src/ezpz/bin/utils.sh its
#               `ezpz_setup "$VENV"` is used (handles module load, venv
#               activation and the XPU lib shim). Falls back to the system
#               oneAPI module stack + manual shim otherwise.
#   CCL_OP_SYNC, ZE_FLAT_DEVICE_HIERARCHY, ONEAPI_DEVICE_SELECTOR,
#   PALS_RPC_TIMEOUT   override the defaults below.
#
# Must be sourced, not executed. Requires a PBS job environment (or a shell
# where `module` is available) for the module-loading path.

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    echo "xpu_venv_setup.sh: source this file, do not execute it" >&2
    exit 2
fi

_VENV="${1:-${VENV:-}}"
if [[ -z "${_VENV}" ]]; then
    echo "FATAL: pass the venv path as an argument or set \$VENV" >&2
    return 1
fi
if [[ ! -d "${_VENV}" ]]; then
    echo "FATAL: venv not found: ${_VENV}" >&2
    return 1
fi
export VENV="${_VENV}"

# Need lmod. The .pbs wrappers already source /etc/profile + lmod init; when
# used via `ezpz submit --env-setup-script` the generated script runs under
# `#!/bin/bash --login`, so `module` is normally present already.
if ! command -v module >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "${MODULESHOME:-/usr/share/lmod/lmod}/init/bash" 2>/dev/null || true
fi

# 24 ranks cold-importing torch from Lustre can exceed the 120s PALS
# start-rendezvous timeout.
export PALS_RPC_TIMEOUT="${PALS_RPC_TIMEOUT:-600}"

if [[ -n "${EZPZ_REPO:-}" && -f "${EZPZ_REPO}/src/ezpz/bin/utils.sh" ]]; then
    # shellcheck disable=SC1091
    source "${EZPZ_REPO}/src/ezpz/bin/utils.sh" || {
        echo "FATAL: cannot source ${EZPZ_REPO}/src/ezpz/bin/utils.sh" >&2
        return 1
    }
    # ezpz_setup: module stack + venv activation (+ lib shim on newer ezpz).
    ezpz_setup "$VENV" || { echo "FATAL: ezpz_setup failed" >&2; return 1; }
else
    # Bare-module fallback: no ezpz checkout available. Load the XPU stack
    # directly and activate the venv ourselves.
    if command -v module >/dev/null 2>&1; then
        module load oneapi/release pti-gpu hdf5 || {
            echo "FATAL: module load oneapi/release pti-gpu hdf5 failed" >&2
            return 1
        }
    else
        echo "FATAL: no ezpz checkout (EZPZ_REPO) and no module command available" >&2
        return 1
    fi
    export ZE_FLAT_DEVICE_HIERARCHY="${ZE_FLAT_DEVICE_HIERARCHY:-FLAT}"
    export CCL_PROCESS_LAUNCHER="${CCL_PROCESS_LAUNCHER:-pmix}"
    export CCL_OP_SYNC="${CCL_OP_SYNC:-1}"
    export ONEAPI_DEVICE_SELECTOR="${ONEAPI_DEVICE_SELECTOR:-opencl:gpu;level_zero:gpu}"
    export TORCH_CPP_LOG_LEVEL="${TORCH_CPP_LOG_LEVEL:-ERROR}"
    # shellcheck disable=SC1091
    source "${VENV}/bin/activate" || { echo "FATAL: cannot activate ${VENV}" >&2; return 1; }
fi

# The oneAPI module ships an libur_loader older than the torch wheel's
# (urGraphGetIdExp missing). Prepend a cache dir holding ONLY the venv's
# UR/SYCL/UMF/TCM libs. Do NOT put "$VENV/lib" on LD_LIBRARY_PATH: it ships an
# Intel MPI/libfabric that shadows the system ones and PALS then dies with
# PMIX_Init -25 / SIGSEGV. Newer ezpz (ezpz_fix_accelerator_libpaths) does
# this itself; repeating it is idempotent.
_ld_first="${XPU_LD_FIRST:-${PBS_O_WORKDIR:-${SLURM_SUBMIT_DIR:-$PWD}}/.cache/xpu-ld-first/$(basename "$VENV")}"
if [[ ! -e "${_ld_first}/.complete" ]]; then
    mkdir -p "${_ld_first}" || { echo "FATAL: cannot mkdir ${_ld_first}" >&2; return 1; }
    for _src in "$VENV"/lib "$VENV"/lib/python*/site-packages/torch/lib; do
        [[ -d "${_src}" ]] || continue
        find "${_src}" -maxdepth 1 \
            \( -name 'libur_*' -o -name 'libsycl.so*' -o -name 'libumf*' -o -name 'libtcm*' \) \
            -exec ln -sfn {} "${_ld_first}/" \;
    done
    touch "${_ld_first}/.complete"
fi
export LD_LIBRARY_PATH="${_ld_first}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Prefer the checkout over any ezpz installed in the venv (mirrors what the
# .pbs wrappers do). The generated `ezpz launch ...` line still resolves `ezpz`
# from PATH (the venv's console script); only `import ezpz` picks up the src tree.
if [[ -n "${EZPZ_REPO:-}" && -d "${EZPZ_REPO}/src" ]]; then
    export PYTHONPATH="${EZPZ_REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"
fi
