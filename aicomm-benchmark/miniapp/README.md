# Transformer communication miniapp

## Measured 4-GPU/node results


2 nodes x4 distinct physical GPU cards/node=8 ranks. Tara4 GH200/node. Sunspot4 of 6 PVC cards/node, one tile 0 per card, COMPOSITE masks0.0,1.0,2.0,3.0; physical BDFs verified. All8rank groups span both nodes: mixed intra-node and inter-node traffic.

Tara12036 and Sunspot12486926 completed with exit 0,3 repeats x20 timed steps after 5 warmups; S1024H1024batch1layers2float32. Tara uses NCCL_RUNTIME_CONNECT=0 eager connection with Simple/P2Pon/OFICXI; default lazy jobs12034/12035 hung in Ulysses, so default support is unresolved. Eager setup passed 6 repeats across 2 node pairs including previously failing pair. No physical wire or full training claim.

|Section|Tara ms ± SD|Tara alg GB/s|Sunspot ms ± SD|Sunspot alg GB/s|
|---|---:|---:|---:|---:|
|Tensor parallelism|1.494 ± 0.015|11.232|12.543 ± 0.361|1.338|
|Sequence parallelism|1.661 ± 0.072|20.197|8.532 ± 0.028|3.933|
|Ulysses sequence parallelism|0.682 ± 0.024|3.073|1.471 ± 0.168|1.426|
|DP gradient sync|7.295 ± 0.037|11.498|57.388 ± 3.055|1.462|
|Data parallelism — whole proxy step|9.373 ± 0.034|N/A|60.301 ± 3.076|N/A|

Latency=maximum rank sum of communication calls per step; mean over 60 steps, SD of three repeat means. AlgorithmBW=pooled logical bytes / critical time, not mean rates. Busnormalization8 ranksAR1.75,AG/RS/A2A0.875. TP4calls16MiB/rank;SP8calls32MiB;Ulysses4calls2MiB;DP20buckets80MiB. Whole DP step includes proxy compute and has no bandwidth. Numericalcollectivechecks a separate untimed pass; finite buffers after steps, not full-model validation.

Failure evidence: /mnt/shared/executions/miniapp-eight-evidence-20261207T200726Z (includesSunspotPASS/TaraFAIL12034), /mnt/shared/executions/miniapp-eight-tara-retry-evidence-20261207T202423Z (TaraFAIL12035withstacks). FinalTaraeager evidence: /mnt/shared/executions/miniapp-eight-tara-eager-evidence-20261207T203009Z. All source and rawconfiguration CSVs independently verified.

## Run
Load existing CUDA/NCCL or XPU/XCCL and MPI-compatible mpi4py. In2nodeallocationlaunch8 ranks4/node: `DEVICE=cuda RUN=/fresh/path bash run_matrix.sh mpiexec --hosts "$HOSTS" -n 8 -ppn 4`. Tara `NCCL_PROTO=Simple NCCL_RUNTIME_CONNECT=0`, unset TORCH_DISTRIBUTED_DEBUG. Sunspot uses a per-rank wrapper with COMPOSITE `ZE_AFFINITY_MASK=${PALS_LOCAL_RANKID}.0` before Python starts; no global tile-0 mask. The exact executed launchers and source are in immutable evidence.

Four modesTP8/SP8/Ulysses8/DP8; configuration parameters are fixed in run_matrix.sh. Detailed CSV and raw metadata are under results/eight_gpu. Previous one-GPU/node outputs removed. Proxy with four GEMMs per layer, no attention/backward/optimizer. Corrected DP tail buckets and computed Ulysses QKV are not comparable with old legacy code.

Tests: `python -m pytest test_metrics.py test_workload.py -q` (8 passed, including two-rank CPU/Gloo).
