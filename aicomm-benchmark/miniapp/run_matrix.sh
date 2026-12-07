#!/bin/bash
# Execute inside an existing TWO-node allocation, exactly one rank per node.
# Caller supplies launcher explicitly; no scheduler submissions here.
set -euo pipefail
DEVICE=${DEVICE:?Set DEVICE=cuda or xpu}
RUN=${RUN:?Set RUN to a fresh output directory}
ROOT=$(cd "$(dirname "$0")" && pwd)
if [[ -e "$RUN/results_summary.csv" ]]; then
    printf 'Refusing existing matrix summary: %s\n' "$RUN" >&2
    exit 1
fi
if [[ $# -eq 0 ]]; then
    printf 'Usage: DEVICE=xpu RUN=/fresh/path bash run_matrix.sh mpiexec -n 2 -ppn 1\n' >&2
    exit 1
fi
mkdir -p "$RUN"
COMMON=(--device "$DEVICE" --sequence_length 1024 --hidden_dimension 1024 --precision float32 --number_of_transformer_layers 2 --warmup_iterations 5 --iterations 20 --grad_allreduce_bucket 1048576 --require_cross_node --logging)
for CONFIG in tp2 sp2 ulysses2 dp2; do
    FLAGS=(-tp_degree 2 --no_grad_sync)
    case "$CONFIG" in
        sp2) FLAGS+=(-sp_switch);;
        ulysses2) FLAGS+=(-ulysses_enable);;
        dp2) FLAGS=(-tp_degree 1 -dp_switch True);;
    esac
    "$@" python -u "$ROOT/miniapp_tp_sp_dp_comm_benchmark.py" "${COMMON[@]}" "${FLAGS[@]}" --configuration "$CONFIG" --log_directory "$RUN/$CONFIG" --log_file miniapp.log > "$RUN/$CONFIG.log" 2>&1
    cat "$RUN/$CONFIG.log"
done
python "$ROOT/metrics.py" "$RUN"
