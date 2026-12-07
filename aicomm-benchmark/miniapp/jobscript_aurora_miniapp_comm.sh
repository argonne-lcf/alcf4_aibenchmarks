#!/bin/bash
#PBS -A datascience
#PBS -q workq
#PBS -l select=2
#PBS -l place=scatter:group=tier1
#PBS -l walltime=00:10:00
#PBS -l filesystems=tegu
#PBS -j oe
module load frameworks/2026.1.0
set -euo pipefail
ROOT="${PBS_O_WORKDIR:?Submit from the miniapp directory}"
RUN="$ROOT/logs/${PBS_JOBID%%.*}"
mkdir -p "$RUN";cd "$RUN"
FRAMEWORKS_DIR=/opt/aurora/26.181.0/frameworks/aurora_frameworks-2026.1.0
export LD_PRELOAD="$FRAMEWORKS_DIR/lib/libcrypto.so.3:$FRAMEWORKS_DIR/lib/libssl.so.3"
# One PVC tile per rank; load modules before nounset to avoid Lmod failures.
export ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE OMP_NUM_THREADS=1 CCL_PROCESS_LAUNCHER=pmix CCL_ATL_TRANSPORT=mpi CCL_KVS_MODE=mpi
# DETAIL adds consistency-check collectives and inflates measured latency.
unset TORCH_DISTRIBUTED_DEBUG TORCH_CPP_LOG_LEVEL
# Preserve scheduler host order and explicitly launch one rank on each node.
HOSTS=$(python -c 'import os; from pathlib import Path; print(",".join(dict.fromkeys(Path(os.environ["PBS_NODEFILE"]).read_text().split())))')
sha256sum "$ROOT/miniapp_tp_sp_dp_comm_benchmark.py" "$ROOT/metrics.py" "$ROOT/run_matrix.sh" > SOURCE.sha256
rc=0
timeout 540 env DEVICE=xpu RUN="$RUN/matrix" bash "$ROOT/run_matrix.sh" mpiexec --hosts "$HOSTS" -n 8 -ppn 4 "$ROOT/ze_tile_per_card.sh" > run.log 2>&1 || rc=$?
printf '%s\n' "$rc" > exit_code.txt
exit "$rc"
