#!/usr/bin/env bash
# Build a clean Aurora environment for the modern torchtitan benchmark.
#
# Run on an Aurora login or compute node with network access:
#   bash build_aurora_modern_env.sh /path/to/venv /path/to/staged/fork
#
# The venv is created from the Frameworks Python so torch stays the
# Aurora-provided XPU build. Do not replace torch with a PyPI build.
set -eo pipefail

VENV="${1:?usage: build_aurora_modern_env.sh VENV FORK}"
FORK="${2:?usage: build_aurora_modern_env.sh VENV FORK}"
FRAMEWORKS_ROOT=/opt/aurora/26.26.0/frameworks/aurora_frameworks-2025.3.1

module load oneapi/release/2025.3.1 hdf5 pti-gpu frameworks/2025.3.1
"${FRAMEWORKS_ROOT}/bin/python" -m venv --system-site-packages "${VENV}"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "$(dirname "$0")/aurora-modern-requirements.txt"
# --no-deps is required: torch_remat's metadata otherwise makes pip replace
# Aurora's Frameworks torch and Triton. The compatibility shims in the fork
# handle missing torch 2.10 modules.
python -m pip install --no-deps \
  'torch_remat @ git+https://github.com/meta-pytorch/remat.git@6c05e8d8d6895a60dcc02674af0774b28155b5af'

export PYTHONPATH="${FORK}"
python - <<'PY'
import torch
import grain
import spmd_types
import renderers
import torch_remat
print("torch", torch.__version__)
print("grain", grain.__version__)
print("spmd_types", spmd_types.__file__)
print("renderers", renderers.__file__)
print("torch_remat", torch_remat.__file__)
from torchtitan_recipes.benchmarks import modern_pretrain as m
c = m.qwen3_8b_2k_flex_mb2()
print("CONFIG_OK", c.training.num_tokens_per_microbatch_per_dp_rank)
PY
