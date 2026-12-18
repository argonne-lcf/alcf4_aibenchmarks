#!/usr/bin/env bash
# Per-rank training entry point for parameterized Aurora benchmark jobs.
# Expects TAG, CONFIG, STEPS, DUMP_FOLDER, and optional TRAIN_EXTRA_ARGS.
set -eo pipefail

: "${CONFIG:?set CONFIG}"
: "${STEPS:?set STEPS}"
: "${DUMP_FOLDER:?set DUMP_FOLDER}"

python3 - <<'PY'
import importlib.metadata as md

import torch
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam

assert torch.__version__.startswith("2.15"), torch.__version__
assert torch.xpu.is_available() and torch.xpu.device_count() == 12
assert hasattr(FSDPParam, "_resolve_spmd_types_for_storage")
assert md.version("spmd-types") == "0.3.1", md.version("spmd-types")
assert md.version("renderers") == "0.2.0", md.version("renderers")
print(
    "RUNTIME_OK",
    torch.__version__,
    "spmd-types",
    md.version("spmd-types"),
    "xpu",
    torch.xpu.device_count(),
    flush=True,
)
PY

read -r -a extra_args <<< "${TRAIN_EXTRA_ARGS:-}"
exec python3 -m torchtitan.experiments.ezpz.train \
    --module torchtitan_recipes.benchmarks.modern_pretrain \
    --config "${CONFIG}" \
    --training.steps="${STEPS}" \
    --dump-folder "${DUMP_FOLDER}" \
    "${extra_args[@]}"