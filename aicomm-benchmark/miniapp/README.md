# Transformer communication miniapp

Measures tensor parallelism (TP), sequence parallelism (SP), Ulysses SP,
and data-parallel (DP) gradient synchronization alongside four proxy GEMMs per
layer. This is a communication/compute proxy, **not full model training**:
there is no attention kernel, backward pass or optimizer.

## Measured latency and bandwidth

[Concise CSV](results/section_metrics/results_summary.csv) ·
[Definitions and evidence](results/section_metrics/README.md)

| Section | Tara latency ms ± SD | Tara algorithm GB/s | Sunspot latency ms ± SD | Sunspot algorithm GB/s |
|---|---:|---:|---:|---:|
| Tensor parallelism | 1.842 ± 0.032 | 9.110 | 2.599 ± 0.255 | 6.456 |
| Sequence parallelism | 2.113 ± 0.032 | 15.883 | 2.455 ± 0.001 | 13.670 |
| Ulysses sequence parallelism | 0.638 ± 0.009 | 13.140 | 1.404 ± 0.249 | 5.975 |
| DP gradient sync | 9.141 ± 0.045 | 9.177 | 13.688 ± 0.165 | 6.128 |
| DP whole proxy step | 11.574 ± 0.066 | N/A | 16.510 ± 0.203 | N/A |

Tara job **12031** (GH200, CUDA/NCCL Simple, OFI/CXI) and Sunspot job
**12486920** (Intel PVC, native XCCL) completed with exit 0. Two nodes, one
rank/device per node; sequence **1024**, hidden **1024**, batch **1**, layers
**2**, float32, CUDA TF32 disabled. Three repetitions, each with five warmups
and twenty timed steps. SD is the sample standard deviation of repeat means.
The repeats share one node pair per system; Sunspot TP/Ulysses showed noticeable
variation. Production Aurora was unreachable: these Intel results are Sunspot.

**Latency is communication time per two-layer step**, not per-call latency.
For each step, sum the completed communication durations on each rank, then
select the largest rank sum. Report the mean of those critical-rank values.
Compute and packing are excluded from communication timers; DP whole-step
latency is measured separately and includes compute/allocations/instrumentation.

**Algorithm bandwidth** is logical collective bytes divided by pooled critical
communication time, in decimal GB/s. It is not physical link throughput.
Normalized bus bandwidth is also in CSV: multiply allreduce bytes by
`2*(n-1)/n`, gather/scatter/equal-split alltoall bytes by `(n-1)/n`.
For two ranks, SP/Ulysses bus bandwidth is half algorithm bandwidth; TP/DP is
unchanged. A mixed compute-plus-communication step has no meaningful bandwidth.

The old `logs/` outputs and zero-filled status tables have been removed. The new
results contain enabled sections only, with actual per-rank timing records,
metadata, source hashes, environments, transport logs and completed PBS evidence.

## Run

Dependencies: PyTorch with CUDA/NCCL or native XPU/XCCL, and mpi4py compatible
with the site's MPI. No installation or scheduler submission occurs in
`run_matrix.sh`. Run inside a two-node allocation, one accelerator rank per node.
Use a fresh absolute output path and the existing site runtime environment.

```bash
cd alcf4_aibenchmarks/aicomm-benchmark/miniapp
# Cray MPICH/PALS used for the measured runs: preserve PBS host ordering.
HOSTS=$(python -c 'import os; from pathlib import Path; print(",".join(dict.fromkeys(Path(os.environ["PBS_NODEFILE"]).read_text().split())))')
unset TORCH_DISTRIBUTED_DEBUG TORCH_CPP_LOG_LEVEL

# Tara: existing CUDA PyTorch and aws-ofi-nccl plugin, FI_PROVIDER=cxi.
export CUDA_VISIBLE_DEVICES=0 NCCL_PROTO=Simple
DEVICE=cuda RUN="$PWD/results/tara-new" \
  bash run_matrix.sh mpiexec --hosts "$HOSTS" -n 2 -ppn 1

# Sunspot: load frameworks/2026.1.0 BEFORE enabling shell nounset.
# Retain the site's MPI/PMIx and crypto/SSL preload settings.
export ZE_FLAT_DEVICE_HIERARCHY=FLAT ZE_AFFINITY_MASK=0
DEVICE=xpu RUN="$PWD/results/sunspot-new" \
  bash run_matrix.sh mpiexec --hosts "$HOSTS" -n 2 -ppn 1
```

`jobscript_aurora_miniapp_comm.sh` is the XPU PBS launcher; submit with
`qsub jobscript_aurora_miniapp_comm.sh` from this directory after checking the
account/queue/filesystems for your allocation. Its updated host/affinity/debug
settings follow the clean measured launchers. Exact executed wrappers are kept
in `results/section_metrics/launchers/` for provenance; site-specific environment
paths may need adjustment elsewhere. Do not enable PyTorch distributed DETAIL:
its extra consistency checks substantially inflated the superseded debug runs.
Tara transport must show OFI/CXI, not silent Socket fallback.

The matrix uses the same model for four configurations:

| Mode | Flags | Active group | Calls per step/rank | Logical bytes per step/rank |
|---|---|---|---:|---:|
| TP | `-tp_degree 2 --no_grad_sync` | TP [0,1] | 4 allreduces | 16 MiB |
| SP | `-tp_degree 2 -sp_switch --no_grad_sync` | TP [0,1] | 4 gathers + 4 scatters | 32 MiB |
| Ulysses | `-tp_degree 2 -ulysses_enable --no_grad_sync` | TP [0,1] | 4 alltoalls | 8 MiB |
| DP | `-tp_degree 1 -dp_switch True` | DP [0,1] | 20 allreduces | 80 MiB |

`run_matrix.sh` fixes warmup=5, timed=20 and gradient bucket=1,048,576 elements.
For custom models, call `miniapp_tp_sp_dp_comm_benchmark.py` with
`--sequence_length`, `--hidden_dimension`, `--number_of_transformer_layers`,
`--precision`, `--iterations`, `--warmup_iterations` and the flags above.
`--require_cross_node` rejects active groups contained on one host.

Each config writes raw JSONL, metadata and a two-row CSV (communication and
whole step). Matrix aggregation writes exactly five rows: TP, SP, Ulysses SP,
DP gradient sync and DP overall. No disabled zero placeholders. Existing results
or incomplete `RUNNING` markers are refused rather than reused after failure.

## Correctness and scope

- Timers synchronize the device before starting and after the collective;
  warmups are excluded. A separate untimed pass checks active collectives
  against gathered input references. Finite retained output buffers and proxy
  compute are checked after timed steps, outside timing. This is not validation
  of every timed collective snapshot or full-model numerical equivalence.
- DP uses exact parameter buckets plus any tail, resetting reused storage to
  prevent accumulated sums overflowing. It replaces legacy padded traffic.
- Ulysses now packs computed QKV into sequence/head shards, exchanges it and
  reverses the exchange before subsequent GEMMs; the old path discarded QKV.
  These corrected workloads are **not directly comparable to the old outputs**.
- Metric validation rejects missing samples and nonfinite/nonpositive latency.
  Half-TP experimental `--tg1/--tg2` paths fail closed. `-dp_switch False` is
  supported; `--save` stores raw records, and `--trace` is an untimed extra pass.
- Committed Python sources have explanatory comments added after measurement;
  executable Python ASTs match the frozen measured sources. Exact measured
  sources and hashes are included under `results/section_metrics/measured_source/`.

## Tests

With CPU PyTorch, pytest and mpi4py available in an isolated environment:

```bash
python -m pytest test_metrics.py test_workload.py -q
python -m py_compile miniapp_tp_sp_dp_comm_benchmark.py metrics.py
bash -n run_matrix.sh jobscript_aurora_miniapp_comm.sh
```

Eight tests passed, including real two-rank CPU/Gloo execution of all modes and
disabled DP. CPU tests are functional checks, not accelerator performance data.
Hardware evidence covers 24 config runs and 9,600 raw timing records. The clean
shared evidence's 252 hashes and every config CSV were independently verified.
