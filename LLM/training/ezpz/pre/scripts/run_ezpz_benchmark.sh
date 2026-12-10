#!/bin/bash
# run_ezpz_benchmark.sh — regression-gate wrapper around `ezpz benchmark`.
#
# Runs ONLY the fsdp_tp example (the pre-training path this directory
# covers) instead of the full default suite, with the agpt-2b preset:
#
#   ./run_ezpz_benchmark.sh                 # ezpz benchmark --examples fsdp_tp --model agpt-2b
#   ./run_ezpz_benchmark.sh agpt-20b        # same, different preset
#   OUTDIR=/path/to/out ./run_ezpz_benchmark.sh
#   ./run_ezpz_benchmark.sh --outdir /path  # extra args are passed through
#
# Intended to run INSIDE a PBS allocation (qsub/qsub -I); `ezpz benchmark`
# auto-detects PBS and lets `ezpz launch` size itself from the allocation,
# so no -n/--ppn is passed here.
#
# CAVEATS (verified against src/ezpz/examples/run_all.py and docs/cli/benchmark.md):
#   * The fsdp_tp example is always run with `--model <preset> --dataset
#     stanfordnlp/imdb` and the argparse defaults for everything else
#     (seq-len 1024 unless SEQ_LEN is set in the environment, train-iters
#     unset => full epoch, no --train-iters cap). This is a smoke gate,
#     NOT the production agpt-2b config. For the real thing use the
#     *_fsdp_tp_agpt2b.pbs scripts in this directory.
#   * stanfordnlp/imdb requires HF hub access or a pre-staged cache on the
#     shared filesystem. Compute nodes have no outbound internet; either
#     pre-stage the dataset or export HF_HUB_OFFLINE=1 with a warm cache.
#   * `--model agpt-2b` also appears in `ezpz benchmark`'s help text as
#     valid for fsdp_tp only; other examples (test/fsdp/vit/diffusion/hf)
#     do not define agpt presets and would fail — that is why this wrapper
#     pins --examples fsdp_tp.
#   * Outputs: <outdir>/{env.json,timings.csv,report.md,fsdp_tp.log}.
#     <outdir> defaults to outputs/ezpz-benchmarks/<timestamp> per the code
#     (docs/cli/benchmark.md says outputs/benchmarks/<timestamp>; the code
#     is authoritative).
#
# The docs (docs/cli/benchmark.md) also expose `--run`/`--examples`
# (comma- or space-separated), `--model`, and `--outdir`.

set -euo pipefail

MODEL="agpt-2b"
if [[ $# -gt 0 && "${1}" != --* ]]; then
    MODEL="$1"
    shift
fi

OUTDIR_ARGS=()
if [[ -n "${OUTDIR:-}" ]]; then
    OUTDIR_ARGS=(--outdir "${OUTDIR}")
fi

echo "=== ezpz benchmark --examples fsdp_tp --model ${MODEL} ${OUTDIR_ARGS[*]:-} $* ==="
exec ezpz benchmark --examples fsdp_tp --model "${MODEL}" "${OUTDIR_ARGS[@]}" "$@"
