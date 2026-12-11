# AI Communication Benchmark

## Overview

This app captures the performance effects on major collectives (`allreduce`, `allgather`, `reduce-scatter`, `alltoall`, `broadcast`, `reduce`, `alltoallsingle`, `gather`, `scatter`, `barrier`) at scale reflecting the common workloads and parallelism degrees (tensor parallelism, data parallelism, sequence parallelism) commonly used in most AI-ML training schemes.

### Important Features

Here, we list the reasons why we need this benchmark

1. ***Realistic Communication Benchmarking:** AIComm* is a benchmarking framework designed to evaluate real-world collective communication performance in AI workloads, capturing the interplay between Python runtimes, threading models, AI frameworks, and collective communication libraries (CCLs). Unlike conventional MPI/OSU benchmarks, it reflects application-level communication patterns, making the results directly relevant to production environments.
2. **Focus on Collective Communication Bottlenecks:** Collective communication performance is often the primary limiting factor in large-scale AI training, inference, and reasoning workloads. This benchmark serves as a stress test to evaluate and enhance system resilience against network performance degradation at scale.
3. **Runtime and Backend Flexibility:** The framework allows rapid reconfiguration of different distributed runtimes (Pytorch/Jax) and CCL backends, as well as fine-grained control of scale-up and scale-out parallelism, algorithms, and payloads through a simple YAML interface, enabling targeted evaluation of network performance under varying software configurations. Built-in correctness verification facilitates early detection of numerical anomalies, such as NaNs, during large-scale operations.
4. **Comprehensive System Stress Testing:** *AIComm* provides the capability to stress-test a wide range of software, hardware and interconnect components involved in high-performance networking, enabling more thorough and representative system evaluations.

In most AI workloads, the slowest communitcation or the I/O through the network is going to determine the performance of the completion of the epoch, leading to a need for low latency and reliable networks topologies.The straggler communicator in the network is going to determine the performance of the AI workloads and there is a need to quickly dedect failures, straglers and test the collectivies at scale at the python ai frameworks / distributed runtimes level.

The num nodes and num gpus should be full system or max gpu.
Payload should be 1/4 or 1/2 of the single gpu memory. min 1 GB.

## FOM

We do not have a strictly defined FOM, but we measure several important characteristic quantities regarding collectives (i.e. Throughput, and latency timing measurement of each collective operations). The metrics obtained from this benchmark should be considered as a separate entity per task within the benchmark and should not be combined as a single averaged value for the entire run.



## Steps to Run

This mini-app depends only on distributed runtime ( Pytorch / Jax ) and associated collective communication library for backends ( NCCL, XCCL, RCCL).

https://github.com/argonne-lcf/aicomm-benchmark/

```
pip install aicomm-benchmark

mpiexec --np ${NRANKS} \
        -ppn ${RANKS_PER_NODE} \
        --depth 16 \
        --cpu-bind depth \
        python3 -m aicomm_benchmark.aicomm_main --config-path="$SCRIPT_DIR" --config-name=aicomm_all_collectives_scale_config 2>&1 | tee "$TERMINAL_LOG_FILE"

```

For Sunspot, install on the login node into a fresh project-local directory without replacing the site's PyTorch/MPI stack:

```bash
module load frameworks/2026.1.0
export AICOMM_INSTALL=/lus/tegu/projects/datascience/$USER/aicomm-install-0.5.1
python -m pip install --target "$AICOMM_INSTALL" --no-deps 'aicomm-benchmark==0.5.1'
python -m pip install --target "$AICOMM_INSTALL" 'hydra-core==1.3.8' 'omegaconf<2.4' 'antlr4-python3-runtime==4.9.3' pytz
```

Run `bash 00RunMe` from `1_simple_all_reduce/` or `2_simple_d2d_d2h_h2d/` with `AICOMM_INSTALL` exported. Both launchers forward it to PBS. Python imports use `aicomm_benchmark`. The original mini-app and its README are retained in [3_miniapp/](3_miniapp/).

Sunspot verification with PyPI 0.5.1: two-node/12-rank Allreduce passed 120 checks; the transfer matrix passed 32 launches/64 cases. The scale template's nine payload collectives passed reduced-size tests, but standalone barrier timed out; full-system validation is not claimed.

Job Scripts for NCCL and XCCL can be found at https://github.com/argonne-lcf/aicomm-benchmark/tree/master/examples/



### Local and MPI transfer benchmarks

Use `2_simple_d2d_d2h_h2d/transfer_expanded.py` for local and MPI transfers. It uses PyTorch copies and mpi4py, with Intel XPU support required for device endpoints. Run the following commands in Bash inside an existing compute allocation, after loading the runtime environment. Two-node examples require two allocated nodes.

Host IDs are MPI world-rank indices, starting at 0, with one rank per node. GPU IDs are the PyTorch XPU indices visible on each node. Use `host` or omit a GPU ID to select host memory at that endpoint. Each transfer uses a fixed 1 GiB int32 payload per direction.

```bash
# From aicomm-benchmark:
cd 2_simple_d2d_d2h_h2d
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export OMP_NUM_THREADS=1

# Same-node peer copy, XPU 1 to XPU 2
mpiexec -np 1 -ppn 1 --cpu-bind none python -u transfer_expanded.py \
    --source-host-id 0 --source-gpu-id 1 \
    --destination-host-id 0 --destination-gpu-id 2 \
    --host-memory both --direction unidirectional

# Two-node device copy, staged through host memory and MPI
mpiexec -np 2 -ppn 1 --cpu-bind none python -u transfer_expanded.py \
    --source-host-id 0 --source-gpu-id 1 \
    --destination-host-id 1 --destination-gpu-id 2 \
    --host-memory both --direction bidirectional

# Two-node host-to-host MPI copy
mpiexec -np 2 -ppn 1 --cpu-bind none python -u transfer_expanded.py \
    --source-host-id 0 --source-gpu-id host \
    --destination-host-id 1 --destination-gpu-id host \
    --host-memory both --direction unidirectional
```

For local H2H, set both host IDs to 0 and both GPU IDs to `host`. For H2D or D2H, select `host` at one endpoint and an XPU index at the other. Local peer-XPU copies require confirmed peer access.

`--host-memory` accepts `pinned`, `pageable`, or `both` (default). `both` runs separate cases for the two host allocation types. `--direction` accepts `unidirectional` (default) or `bidirectional`. Bidirectional results report aggregate bandwidth for two payloads and per-direction bandwidth over the shared completion interval; hardware overlap is not verified.

Each successful launch writes `results.json` in its working directory, replacing any existing file with that name. Use separate working directories and an absolute path to `transfer_expanded.py` to retain results from multiple launches.

#### Aurora host names and CPU binding

Use `--source-host-name` and `--destination-host-name` instead of numeric host IDs when selecting nodes by name. Names must match the launched nodes' `socket.gethostname()` values (short or qualified); PBS `-hsn` aliases may need normalization. Numeric host IDs avoid this alias mismatch.

The CPU flags use Linux logical CPU IDs. Use `--cpu-bind none` so the script can select CPUs within the allocation's allowed affinity. For example:

```bash
# Two-node allocation: bind the source rank to CPU 4 and destination rank to CPU 56.
mpiexec -np 2 -ppn 1 --cpu-bind none python -u transfer_expanded.py \
    --source-host-id 0 --source-cpu-id 4 --source-gpu-id 0 \
    --destination-host-id 1 --destination-cpu-id 56 --destination-gpu-id 6 \
    --host-memory both --direction bidirectional

# One node: both CPU IDs form one shared affinity mask for the transfer rank.
mpiexec -np 1 -ppn 1 --cpu-bind none python -u transfer_expanded.py \
    --source-host-id 0 --source-cpu-id 4 --source-gpu-id 0 \
    --destination-host-id 0 --destination-cpu-id 56 --destination-gpu-id 6 \
    --host-memory both --direction unidirectional
```

Omit the GPU flags to use the same CPU bindings for H2H. On one node, the CPU flags do not independently place the source and destination buffers on different NUMA nodes. The script applies affinity before allocating buffers and records the effective masks in `results.json`. CPU affinity does not select the network NIC.

For the full two-node matrix, use `bash 00RunMe` in `2_simple_d2d_d2h_h2d` after reviewing the project, queue, and paths in `00RunMe` and `pbs-script`. The PBS runner invokes `transfer_expanded.py` with `--host-memory both` for both directions and stores each case in a separate output directory. Endpoint and CPU selections are configured in `pbs-script`; it does not read the previously documented endpoint override variables or `CPU_BINDING1`. See the [expanded transfer README](2_simple_d2d_d2h_h2d/README.md) for details.

### Aurora Largest AllReduce Results

For reference, currently all reduce on 8192 (12ppn) Aurora nodes takes around 0.1 seconds for 1 GB payload.

Common configuration for all runs:

| Parameter | Value |
|---|---|
| Ranks | 98,304 |
| Collective | allreduce |
| Reduction | sum |
| Data type | float32 |
| Data type size | 4 bytes |
| Elements per buffer | 268,435,456 |
| Message size | 1,073,741,824 bytes (1 GiB) |
| Buffers | 1 |
| Repetitions | 100 |

| Algorithm | Run | Min time (µs) | Max time (µs) | Avg time (µs) | Stddev (%) | Avg wait time (µs) |
|---|---:|---:|---:|---:|---:|---:|
| rabenseifner | 1 | 58221 | 58231.1 | 58225.9 | 0.00200293 | 57868.5 |
| rabenseifner | 2 | 58033.6 | 58042.3 | 58038.4 | 0.00247312 | 57680.1 |
| rabenseifner | 3 | 58137.4 | 58142.1 | 58140.2 | 0.00132228 | 57776.2 |
| ring | 1 | 1.15E+06 | 1.15E+06 | 1.15E+06 | 0.00620106 | 1.14E+06 |
| ring | 2 | 1.18E+06 | 1.18E+06 | 1.18E+06 | 0.0054635 | 1.17E+06 |
| ring | 3 | 1.15E+06 | 1.15E+06 | 1.15E+06 | 0.00547384 | 1.14E+06 |
| double_tree | 1 | 291329 | 291395 | 291358 | 0.00284701 | 291196 |
| double_tree | 2 | 291228 | 291277 | 291260 | 0.00225249 | 291098 |
| double_tree | 3 | 291440 | 291466 | 291449 | 0.00107308 | 291290 |
| recursive_doubling | 1 | 374898 | 375136 | 375007 | 0.0108045 | 374822 |
| recursive_doubling | 2 | 374551 | 374839 | 374668 | 0.00977261 | 374485 |
| recursive_doubling | 3 | 373667 | 373901 | 373777 | 0.0095612 | 373596 |
| direct | 1 | 281779 | 281979 | 281884 | 0.00342142 | 281404 |
| direct | 2 | 281754 | 281988 | 281862 | 0.00336776 | 281381 |
| direct | 3 | 281599 | 281812 | 281701 | 0.00340922 | 281220 |




## Scale up Vs Scale out configuration

Set `comm_group: within_node` for scaleup benchmarks and `comm_group: across_node` for scale out benchmarks

## Some of the parameters that influence the performance projections are

Scale up:

1. Number of GPUs per compute node
2. Accelerator interconnect B/W
3. H2D and D2H PCIe B/W
4. GPU Memory - HBM
5. CPU Memory - DRAM

Scale out :

1. Number of compute nodes
2. Number of compute nodes per Rack
3. Number of NICs per compute node
4. NIC B/W
5. NIC attached to CPU/GPU
6. Number of switches per Compute Rack [copper cables Vs fiber optics]
7. Number of Switches/Routers per L2
8. Number of Switches/Routers per L1
9. DragonFly or Flat Tree topology
10. Ratio of number of dragon fly groups to compute racks
11. Adaptive dynamic routing
12. CCLs Ability to utilize ATL_TRANSPORT layer to ofi/libfabric instead of just mpi-direct

| Feature                                             | Aurora      | Frontier   |
|-----------------------------------------------------|-------------|------------|
| Num Nodes                                           | 10,624      | 9,856      |
| Num GPUs per node                                   | 12          | 8          |
| Num NICs per node                                   | 8           | 4          |
| NIC connected to device                             | Host        | Device     |
| Per NIC B/W                                         | 200 Gb/s    | 200 Gb/s   |
| Total Cabinets                                      | 166         | 77         |
| Global Bandwidth                                    | 1.38 PB/s   | –          |
| Global Bisection Bandwidth                          | 0.69 PB/s   | –          |
| Injection Bandwidth                                 | 2.12 PB/s   | –          |
| Global links from each cabinet to every other cab.  | 2           | 4          |
| % Non-blocking                                      | 32%         | 67%        |

Total global bisection bandwidth should be as close as possible to injection bandwidth

Each slingshot link is raw bandwidth

## Frequent Communication Patterns

| Parallelism | Description | Communication |
|---|---|---|
| Data parallelism | Each GPU holds the full model and processes different data batches. | AllReduce gradients. |
| Tensor parallelism | A single layer’s weights and computation are split across GPUs. | AllReduce partial results/outputs. |
| Pipeline parallelism | Model layers are divided across GPUs. | Send/Recv activations between pipeline stages. |
| Expert parallelism (MoE) | Experts are distributed across GPUs; only a subset is active for each input. | AllToAll for token dispatch and combining results. |
| Sequence parallelism | A long sequence is split across GPUs. | AllGather / ReduceScatter. |
| Context parallelism | Long-sequence context (KV-cache) is split across GPUs. | In the illustrated scheme: AllGather queries and ReduceScatter attention outputs. |

### Example Distribution Across Four GPUs

| Parallelism | GPU1 | GPU2 | GPU3 | GPU4 |
|---|---|---|---|---|
| Data parallelism | Full model + batch 1 | Full model + batch 2 | Full model + batch 3 | Full model + batch 4 |
| Tensor parallelism | Weight slice 1 | Weight slice 2 | Weight slice 3 | Weight slice 4 |
| Pipeline parallelism | Layers 1–3 | Layers 4–6 | Layers 7–9 | Layers 10–12 |
| Expert parallelism | Expert 1 | Expert 2 | Expert 3 | Expert 4 |
| Sequence parallelism | Tokens [0, 256) | Tokens [256, 512) | Tokens [512, 768) | Tokens [768, 1024) |
| Context parallelism | KV slice: tokens [0, 256) | KV slice: tokens [256, 512) | KV slice: tokens [512, 768) | KV slice: tokens [768, 1024) |

Send/Recv is point-to-point communication rather than a collective operation. Communication patterns vary by implementation.

Latest committed outputs: `1_simple_all_reduce/outputs/sunspot-12486650/`, `2_simple_d2d_d2h_h2d/outputs/sunspot-12486651/`, and `miniapp/logs/12486657/`. Miniapp ran two nodes/one XPU each, TP=2, sequence 128, hidden 256, float32, one layer and three timed iterations with native XCCL; both ranks finished (exit 0). This is a reduced-size execution smoke, not a numerical-correctness or original model-scale claim.

### Sunspot and Tara results tables

Actual results across all three benchmarks are in [Sunspot status.csv](outputs/sunspot/status.csv) and [Tara status.csv](outputs/tara/status.csv). Each has 86 rows: two Allreduce payloads, 40 selected transfer stage/pipeline metrics (20 cases), and 44 miniapp per-rank timing arrays. Times are milliseconds, bandwidth is decimal GB/s; miniapp rows are execution-only and include zero timings for disabled operations. These are measured runs, not same-topology performance comparisons (Sunspot Allreduce used 12 ranks; Tara used 8). `status.tsv` remains a separate launch exit-status ledger. `status.csv` within each test output directory is the actual result table. Regenerate all tables with `python report_status.py`.

Tara job 11999 ran on two GH200 nodes with published `aicomm-benchmark==0.5.1`, site CUDA PyTorch/NCCL and CXI transport; `NCCL_PROTO=Simple`. Allreduce: float32 1 MiB/1 GiB, 80 checks, zero failures. Transfers: 32 launches/64 verified pinned/pageable cases; CUDA adaptation preserves algorithms, using peer GPU 2 instead of Sunspot GPU 6. Miniapp: two ranks TP=2, sequence128 hidden256 float32 one layer, three timing loops; both ranks finished. Exact Tara launcher and CUDA transfer adaptation are retained under `outputs/tara-11999/adaptation/`; source/wheel hashes are in `provenance/`. No shared framework or published package code was changed.

Current committed transfer outputs are limited to `outputs/sunspot/` and `outputs/tara/` in the transfer subfolder. Each retains the selected 10 scenarios / 20 pinned-pageable cases from its latest unified-source full run, with 40 metric rows and 158 timing samples. These are curated subsets, not newly executed 10-launch jobs. See each output folder’s README for all 10 exact launch commands. Previous full-matrix validation counts describe the original run; unselected transfer outputs are no longer committed.

Current curated transfer reports retain only the five key unidirectional scenarios per machine: staged network D2D, network H2H, local H2D, local D2H and local peer D2D (GPU0→1). This supersedes previous ten-scenario report descriptions. In each transfer output folder, `results_summary.csv` now has five scenario rows with pinned/pageable side-by-side; `backup_detailed_results_summary.csv` has 18 stage metrics, and `backup_detailed_results_samples.csv` has 88 samples. No transfer `status.csv` remains. `summarize_results.py` generates all three new files; the system-wide combined status tables have 64 rows (2 Allreduce, 18 transfer metrics, 44 miniapp). Historical full-run validation remains unchanged.
