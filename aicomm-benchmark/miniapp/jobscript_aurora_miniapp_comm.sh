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
export ZE_FLAT_DEVICE_HIERARCHY=FLAT OMP_NUM_THREADS=1 CCL_PROCESS_LAUNCHER=pmix CCL_ATL_TRANSPORT=mpi CCL_KVS_MODE=mpi
printf '%s\n' 'Two nodes, one XPU rank/node, TP=2, sequence=128 hidden=256 float32 layers=1 iterations=3 warmup=1 bucket=65536; legacy miniapp native XCCL plumbing; no numerical correctness claim.' > PARAMETERS.txt
sha256sum "$ROOT/miniapp_tp_sp_dp_comm_benchmark.py" > SOURCE.sha256
rc=0
timeout 240 mpiexec -n 2 -ppn 1 python -u "$ROOT/miniapp_tp_sp_dp_comm_benchmark.py" --device xpu -tp_degree 2 --sequence_length 128 --hidden_dimension 256 --precision float32 -n_layers 1 --iterations 3 --warmup_iterations 1 -bucket 65536 --logging --log_directory "$RUN" --log_file miniapp.log > run.log 2>&1 || rc=$?
printf '%s\n' "$rc" > exit_code.txt
exit "$rc"
