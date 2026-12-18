#!/usr/bin/env bash
# Per-rank runtime validation and one-step training gate for Aurora.
# Launched by aurora_xpu215_verify.pbs through ezpz; expects DUMP_FOLDER.
set -eo pipefail

: "${DUMP_FOLDER:?set DUMP_FOLDER}"
STEPS="${STEPS:-1}"

python3 - <<'PY'
import importlib.metadata as md

import torch
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam

assert torch.__version__.startswith("2.15"), torch.__version__
assert torch.xpu.is_available() and torch.xpu.device_count() == 12
assert hasattr(FSDPParam, "_resolve_spmd_types_for_storage")
assert md.version("spmd-types") == "0.3.1", md.version("spmd-types")
assert md.version("renderers") == "0.2.0", md.version("renderers")

from torchtitan_recipes.benchmarks import modern_pretrain as m

for name in ("qwen3_0_6b_2k", "qwen3_8b_2k_flex_mb2", "qwen3_8b_2k_flex_mb4"):
    config = getattr(m, name)()
    print(
        "CONFIG_OK",
        name,
        config.training.num_tokens_per_microbatch_per_dp_rank,
        flush=True,
    )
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

exec python3 -m torchtitan.experiments.ezpz.train \
    --module torchtitan_recipes.benchmarks.modern_pretrain \
    --config qwen3_8b_2k_flex_mb2 \
    --training.steps="${STEPS}" \
    --dump-folder "${DUMP_FOLDER}"