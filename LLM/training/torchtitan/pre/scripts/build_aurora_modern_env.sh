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
FRAMEWORKS_VERSION="${FRAMEWORKS_VERSION:-2026.1.0}"
FRAMEWORKS_ROOT="/opt/aurora/26.181.0/frameworks/aurora_frameworks-${FRAMEWORKS_VERSION}"

module load "frameworks/${FRAMEWORKS_VERSION}" hdf5 pti-gpu
# ensurepip is unreliable on Lustre (observed hanging/corrupt partial installs).
# Create a pip-less venv and use the Frameworks pip with --python instead.
"${FRAMEWORKS_ROOT}/bin/python" -m venv --without-pip --system-site-packages "${VENV}"
# --no-deps is required: the runtime requirement metadata otherwise makes pip
# replace Aurora's Frameworks torch/Triton. All runtime deps are installed
# explicitly from the pinned list, so --no-deps does not drop anything.
python -m pip --python "${VENV}/bin/python" install --no-cache-dir --no-compile \
  --no-deps -r "$(dirname "$0")/aurora-modern-requirements.txt"
python -m pip --python "${VENV}/bin/python" install --no-cache-dir --no-compile \
  --no-deps \
  'torch_remat @ git+https://github.com/meta-pytorch/remat.git@6c05e8d8d6895a60dcc02674af0774b28155b5af' \
  'torch_checkpointing @ git+https://github.com/meta-pytorch/torch_checkpointing.git@5c45dc320441d62feb319ed752cdab982bef843c'

EZPZ_ROOT="${EZPZ_ROOT:-/lus/flare/projects/AuroraGPT/foremans/ezpz-src-v0.41.0}"
export PYTHONPATH="${EZPZ_ROOT}/src:${FORK}"
"${VENV}/bin/python" - <<'PY'
from pathlib import Path

import torch
import grain
import spmd_types
import renderers
import torch_remat

frameworks_root = Path("/opt/aurora/26.181.0/frameworks")
assert frameworks_root in Path(torch.__file__).parents, torch.__file__
print("torch", torch.__version__)
print("grain", grain.__version__)
print("spmd_types", spmd_types.__file__)
print("renderers", renderers.__file__)
print("torch_remat", torch_remat.__file__)
from torchtitan_recipes.benchmarks import modern_pretrain as m
c = m.qwen3_8b_2k_flex_mb2()
print("CONFIG_OK", c.training.num_tokens_per_microbatch_per_dp_rank)
PY
