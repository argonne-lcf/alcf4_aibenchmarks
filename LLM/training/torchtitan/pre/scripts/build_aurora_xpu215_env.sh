#!/usr/bin/env bash
# Build the benchmark-only overlay for Aurora's validated torch 2.15 XPU venv.
#
# Run on an Aurora login node with network access:
#   bash build_aurora_xpu215_env.sh
#
# Optional arguments:
#   $1  base torch 2.15 venv
#   $2  overlay destination
#   $3  staged torchtitan fork (used in the next-step hint)
#
# This does not install into the shared venv. It creates an isolated --target
# overlay with --no-deps so the validated torch/Triton/MPI stack cannot change.
set -eo pipefail

BASE_VENV="${1:-/lus/flare/projects/AuroraGPT/foremans/venvs/xpu-torch215}"
OVERLAY="${2:-/lus/flare/projects/datascience/foremans/torchtitan-modern-bench-2026-12-16/runtime-overlay-xpu215}"
FORK="${3:-/lus/flare/projects/datascience/foremans/torchtitan-modern-bench-2026-12-16}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

command -v uv >/dev/null 2>&1 || {
    echo "FATAL: uv is required" >&2
    exit 1
}
[[ -x "${BASE_VENV}/bin/python" ]] || {
    echo "FATAL: missing base Python: ${BASE_VENV}/bin/python" >&2
    exit 1
}

mkdir -p "${OVERLAY}"
uv pip install \
    --python "${BASE_VENV}/bin/python" \
    --target "${OVERLAY}" \
    --no-cache \
    --link-mode=copy \
    --no-deps \
    --upgrade \
    -r "${SCRIPT_DIR}/aurora-xpu215-requirements.txt"

# Metadata-only verification is safe on login nodes; importing torch here can
# take minutes and is not a useful gate. The compute-node job below imports
# torch, checks 12 XPUs and SPMD support, and runs the actual training path.
OVERLAY="${OVERLAY}" "${BASE_VENV}/bin/python" - <<'PY'
import importlib.metadata as md
import importlib.util
import os
from pathlib import Path
import sys

overlay = Path(os.environ["OVERLAY"]).resolve()
# Do not rely on PYTHONPATH here: the target directory must be first so the
# overlay's versions are checked, not the base venv's installed copies.
sys.path.insert(0, str(overlay))

expected = {
    "spmd-types": "0.3.1",
    "renderers": "0.2.0",
    "einops": "0.8.2",
    "torch-remat": "0.2.0",
    "torch-checkpointing": "0.1.0",
}
for package, version in expected.items():
    actual = md.version(package)
    assert actual == version, (package, actual, version)
    print(f"{package} {actual}")
for package in ("torch", "grain", "datasets", "tokenizers"):
    print(f"base {package} {md.version(package)}")
for package in ("spmd_types", "renderers", "einops", "torch_remat", "torch_checkpointing"):
    location = Path(importlib.util.find_spec(package).origin).resolve()
    assert location.is_relative_to(overlay), (package, location, overlay)
    print(f"overlay {package} {location}")
PY

echo "OVERLAY_OK ${OVERLAY}"
echo "Next: submit aurora_xpu215_verify.pbs with FORK=${FORK}"