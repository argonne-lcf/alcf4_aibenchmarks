# Transformer communication miniapp

Measures TP, SP, Ulysses SP, and DP gradient synchronization alongside four
proxy GEMMs per layer. This is not full training: no attention, backward pass,
or optimizer is modeled.

## Directory layout

```text
miniapp/
  jobscript.sh                      # master PBS submission / dry-run launcher
  run_matrix.sh                     # shared TP8 / SP8 / Ulysses8 / DP8 matrix
  miniapp_tp_sp_dp_comm_benchmark.py # shared proxy workload
  metrics.py                        # timing and summary generation
  tara/
    jobscripts/run.pbs              # reusable Tara job
    jobscripts/executed/            # exact historical job scripts, not portable
    outputs/                       # clean CSV, JSON metadata, raw JSONL
    logs/                          # console, NCCL, environment, scheduler logs
  sunspot/
    jobscripts/run.pbs              # reusable Sunspot job
    jobscripts/ze_tile_per_card.sh  # tile 0 on each distinct physical PVC card
    jobscripts/executed/            # exact historical job scripts
    outputs/
    logs/
  results/eight_gpu/                # combined summary, image, measured source
  results/RELOCATION.json           # old evidence paths -> new evidence paths
  SHA256SUMS                       # checksums for the reorganized evidence
```

Published measurements remain byte-for-byte unchanged. `outputs/repeat1` through
`repeat3` contain the verified runs; new submissions use `outputs/<job_id>/repeatN`
and `logs/<job_id>/`. The original run checksum files are retained under logs as
`ORIGINAL_RUN_SHA256SUMS`; their paths refer to the old layout. Use root
`SHA256SUMS` for the current layout.

## Submit or preview

From the miniapp directory on the selected machine:

```bash
bash jobscript.sh sunspot --dry-run
bash jobscript.sh tara --dry-run
bash jobscript.sh sunspot
bash jobscript.sh tara
# Optional qsub options follow the machine name:
bash jobscript.sh tara -A tara_deployment
```

The master exports the actual checkout path as `MINIAPP_ROOT`, avoiding PBS spool
path assumptions. Scripts request two nodes and launch eight ranks, four per
node. They use existing site frameworks, not system installs. Tara's venv,
MPI Python path, and OFI plugin defaults can be overridden using `TARA_VENV`,
`TARA_MPI4PY`, and `TARA_PLUGIN` via qsub's `-v` option.

The reusable launchers have local syntax and stub execution tests; they have not
been resubmitted to either cluster in this layout-only update. Exact launchers
used for the measurements are preserved under each machine's `jobscripts/executed/`.
They reference the original execution bundle and are provenance, not portable
submission templates.

## Verified eight-rank results

- **Tara job 12036:** two nodes, four GH200 GPUs per node.
- **Sunspot job 12486926:** two nodes, four distinct physical PVC cards per
  node, using **one tile (tile 0) per card**. This does not use both tiles of
  each card. COMPOSITE masks `0.0`, `1.0`, `2.0`, `3.0`; physical PCI addresses
  verified in `sunspot/outputs/evidence/ze_pci_per_rank.json`.
- All eight-rank groups span both nodes: mixed intra-node and inter-node traffic.
- Sequence length 1024, hidden dimension 1024, batch 1, two layers, float32.
- Three repeats, each with five warmups and 20 measured iterations; both jobs exit 0.

| Section | Tara latency ms ± SD | Tara GB/s | Sunspot latency ms ± SD | Sunspot GB/s |
|---|---:|---:|---:|---:|
| Tensor parallelism | 1.494 ± 0.015 | 11.232 | 12.543 ± 0.361 | 1.338 |
| Sequence parallelism | 1.661 ± 0.072 | 20.197 | 8.532 ± 0.028 | 3.933 |
| Ulysses sequence parallelism | 0.682 ± 0.024 | 3.073 | 1.471 ± 0.168 | 1.426 |
| DP gradient sync | 7.295 ± 0.037 | 11.498 | 57.388 ± 3.055 | 1.462 |
| Data parallelism — whole proxy step | 9.373 ± 0.034 | N/A | 60.301 ± 3.076 | N/A |

[Combined CSV](results/eight_gpu/results_summary.csv) ·
[Comparison image](results/eight_gpu/comparison.png)

Latency is the maximum rank's summed communication time per proxy step, not
latency per collective. SD describes three repeat means. Algorithm bandwidth is
pooled logical payload / critical time, not physical wire speed or average rates.
For eight ranks, normalized bus factors are 1.75 for allreduce and 0.875 for
allgather/reduce-scatter/all-to-all. Whole DP step latency includes compute and
has no meaningful communication bandwidth.

**Tara caveat:** NCCL `NCCL_RUNTIME_CONNECT=0` (eager connections) is required
for the published configuration, alongside `NCCL_PROTO=Simple`, GPU P2P enabled,
and OFI/CXI transport. Default lazy setup hung twice in Ulysses (jobs 12034 and
12035); default support remains unresolved. Eager setup passed six repeats on
two node pairs, including the failing pair. This is a tested workaround, not a
proven upstream root-cause fix. Earlier immutable failure evidence remains in
`/mnt/shared/executions/miniapp-eight-evidence-20261207T200726Z` and
`/mnt/shared/executions/miniapp-eight-tara-retry-evidence-20261207T202423Z`.

Collective numerical checks occur in a separate untimed pass; finite buffers are
checked after steps. This is not full-model numerical equivalence. Corrected DP
bucket tails and computed Ulysses QKV make old legacy measurements incomparable.
Intel measurements are from Sunspot, not production Aurora.

## Local tests

```bash
python -m pytest test_metrics.py test_workload.py test_layout.py -q
```

## Historical README (restored verbatim)

The following is the full README from before the metrics rewrite, recovered
from the parent of PR #40 (`902afad^`). It preserves the original motivation and
documentation. Its filenames, paths, old FOM statement, backend descriptions,
and commands are historical; use the current instructions above when running.

---

# MiniApp transformer_parallelism_comm_benchmark covering tensor parallelism, sequence parallelism, Ulysses sequence parallelism, and data-parallel gradient synchronization, with proxy compute

## Overview 

This mini-app captures the performance effects on major collectives (`allreduce`,
`allgather`, `reduce-scatter`, `alltoall`) in the presence of proxy compute (for example, 
GEMM calculations). The mini-app is designed to accommodate different 
parallelisms such as tensor parallelism, sequence parallelism, data parallelism 
-- commonly used in LLM and ViT training schemes. We also have a proxy
implementation of the communication pattern of the Ulysses sequence 
parallelism.

### Important Features
Here, we reason why we need this benchmark, unlike standard MPI benchmarks like OSU.

In this work, we tried to capture the dominant communication patterns in LLM
and ViT training while remaining faithful to the full application. We measure 
the timing of the collectives in the presence of proxy compute which presents a
more realistic (although not complete) scenario than measuring them in isolation.

In capturing the communication patterns, we tried to implement different 
communication groups following the patterns in the full application. This 
captures the main essence of the sub-communicators in the training scheme which
plays important role in the estimating the training iteration time. This critical component of capturing communication patterns 
from realistic AI models is not present in OSU/NCCL benchmarks. A detailed performance modeling report is at [AICommsBench-performance-projection.pdf](https://github.com/argonne-lcf/alcf4_aibenchmarks/blob/main/AICommsBench/analytics/Communication_Benchmark_Projection.pdf)

_Note_: We are working on a code path, where this mini-app can be utilized as a
communication only (no compute) benchmark.

## Code Access

There are two scripts in the repository:

`tensor_parallel_with_gradient_synchronization_a2a_debug.py`: The main Python file with 
the PyTorch implementation of the benchmark mini-app.

`qsub_aurora_1t_analytical.sh`: An example PBS job submission
script to run on Aurora.

### Important Arguments
The most important arguments that the mini-app takes are the following:

- `sequence_length`, `hidden_dimension`
- `tp_degree`: Degree of tensor parallelism, representing the `allreduce` communication pattern.
- `sp_switch`: Allowing sequence parallelism, representing the `allgather`, `reduce-scatter` communication patterns.
- `ulysses_enable`: Allowing Ulysses sequence parallelism, representing the `alltoall` communication pattern

## FOM

We do not have a strictly defined FOM, but we measure several important 
characteristic quantities regarding collectives (i.e. Throughput, and timing 
measurement of each collective operations)

## Steps to Run

This mini-app depends only on PyTorch and associated collective communication 
library for backends (i.e. NCCL, oneCCL). At this point of development, we 
tested the app on Nvidia A100 and Intel Data Center Max 1550 machines.

```
git clone https://github.com/argonne-lcf/alcf4_aibenchmarks.git

cd alcf4_aibenchmarks/AICommsBench

python tensor_parallel_with_gradient_synchronization_a2a_debug.py -dvc "xpu" \
-tp_degree=${TP_DEGREE} --warmup_iterations ${WARMUPS} --iterations=${TIMING_LOOPS} --precision ${PRECISION} -n_layers ${N_LAYERS} \
--logging --log_directory=${WORK_DIR}/logs --log_file=${RUN_ID}.log
```