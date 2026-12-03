# DLComm all collectives scale stress benchmark

## Overview

This app captures the performance effects on major collectives (`allreduce`, `allgather`, `reduce-scatter`, `alltoall`, `broadcast`, `reduce`, `alltoallsingle`, `gather`, `scatter`, `barrier`) at scale reflecting the common workloads and parallelism degrees (tensor parallelism, data parallelism, sequence parallelism) commonly used in most AI-ML training schemes.

### Important Features

Here, we list the reasons why we need this benchmark

1. ***Realistic Communication Benchmarking:** DLComm* is a benchmarking framework designed to evaluate real-world collective communication performance in AI workloads, capturing the interplay between Python runtimes, threading models, AI frameworks, and collective communication libraries (CCLs). Unlike conventional MPI/OSU benchmarks, it reflects application-level communication patterns, making the results directly relevant to production environments.
2. **Focus on Collective Communication Bottlenecks:** Collective communication performance is often the primary limiting factor in large-scale AI training, inference, and reasoning workloads. This benchmark serves as a stress test to evaluate and enhance system resilience against network performance degradation at scale.
3. **Runtime and Backend Flexibility:** The framework allows rapid reconfiguration of different distributed runtimes (Pytorch/Jax) and CCL backends, as well as fine-grained control of scale-up and scale-out parallelism, algorithms, and payloads through a simple YAML interface, enabling targeted evaluation of network performance under varying software configurations. Built-in correctness verification facilitates early detection of numerical anomalies, such as NaNs, during large-scale operations.
4. **Comprehensive System Stress Testing:** *DLComm* provides the capability to stress-test a wide range of software, hardware and interconnect components involved in high-performance networking, enabling more thorough and representative system evaluations.

In most AI workloads, the slowest communitcation or the I/O through the network is going to determine the performance of the completion of the epoch, leading to a need for low latency and reliable networks topologies.The straggler communicator in the network is going to determine the performance of the AI workloads and there is a need to quickly dedect failures, straglers and test the collectivies at scale at the python ai frameworks / distributed runtimes level.

The num nodes and num gpus should be full system or max gpu.
Payload should be 1/4 or 1/2 of the single gpu memory. min 1 GB.

## FOM

We do not have a strictly defined FOM, but we measure several important characteristic quantities regarding collectives (i.e. Throughput, and latency timing measurement of each collective operations). The metrics obtained from this benchmark should be considered as a separate entity per task within the benchmark and should not be combined as a single averaged value for the entire run.



## Steps to Run

This mini-app depends only on distributed runtime ( Pytorch / Jax ) and associated collective communication library for backends ( NCCL, XCCL, RCCL).

https://github.com/argonne-lcf/DLcomm_benchmark/

```
pip install dlcomm

mpiexec --np ${NRANKS} \
        -ppn ${RANKS_PER_NODE} \
        --depth 16 \
        --cpu-bind depth \
        python3 -m dl_comm.dl_comm_main --config-path="$SCRIPT_DIR" --config-name=6_all_collectives_scale 2>&1 | tee "$TERMINAL_LOG_FILE"

```

Job Scripts for NCCL and XCCL can be found at https://github.com/argonne-lcf/DLcomm_benchmark/tree/master/examples/



### Local and MPI transfer benchmarks

Both PBS jobs use `transfer.py` from this directory. Host IDs are MPI rank indices, starting at 0, with one rank per node. GPU IDs are the PyTorch XPU indices visible on each node. Use `host` or omit a GPU ID to select host memory at that endpoint.

```bash
# Same-node peer copy, XPU 1 to XPU 2
python -u transfer.py --source-host-id 0 --source-gpu-id 1 \
    --destination-host-id 0 --destination-gpu-id 2

# Two-node device copy, staged through host memory and MPI
mpiexec -np 2 -ppn 1 python -u transfer.py --source-host-id 0 --source-gpu-id 1 \
    --destination-host-id 1 --destination-gpu-id 2

# Two-node host-to-host MPI copy
mpiexec -np 2 -ppn 1 python -u transfer.py --source-host-id 0 --destination-host-id 1
```

For local H2H, set both host IDs to 0 and omit both GPU IDs. Use `--host-memory pinned` or `--host-memory pageable` to choose the host buffer type. The default is pageable for H2H and pinned for transfers involving an XPU. Run from the directory where you want `results.json` to be written. The PBS jobs accept endpoint overrides through `SOURCE_HOST_ID`, `SOURCE_GPU_ID`, `DESTINATION_HOST_ID`, and `DESTINATION_GPU_ID`. Set a GPU variable to `host` to use host memory.

#### Aurora host names and CPU binding

Use `--source-host-name` and `--destination-host-name` in place of numeric host IDs. Names refer to nodes in the MPI allocation. The two CPU flags use Linux logical CPU IDs. Aurora CPUs 4 and 56 are on different sockets. [ALCF Aurora job guide](https://docs.alcf.anl.gov/aurora/running-jobs-aurora/#binding-mpi-ranks-and-threads-to-cores)

```bash
# In a two-node PBS allocation, bind the source rank to CPU 4 and the destination rank to CPU 56.
mapfile -t hosts < <(awk '!seen[$0]++' "$PBS_NODEFILE")
export OMP_NUM_THREADS=1
mpiexec -np 2 -ppn 1 --cpu-bind=none python -u transfer.py \
    --source-host-name "${hosts[0]}" --source-cpu-id 4 --source-gpu-id 0 \
    --destination-host-name "${hosts[1]}" --destination-cpu-id 56 --destination-gpu-id 6

# On one node, both CPU IDs are in the single transfer rank's affinity mask.
mpiexec -np 1 -ppn 1 --cpu-bind=none python -u transfer.py \
    --source-host-id 0 --source-cpu-id 4 --source-gpu-id 0 \
    --destination-host-id 0 --destination-cpu-id 56 --destination-gpu-id 6
```

Omit the GPU flags to use the same bindings for H2H. For PBS jobs, use `SOURCE_HOST_NAME`, `DESTINATION_HOST_NAME`, `SOURCE_CPU_ID`, and `DESTINATION_CPU_ID`. The script applies affinity before allocating buffers and records the effective masks in `results.json`. Launcher-level affinity can be passed through `CPU_BINDING1` and takes effect before MPI initializes. The `list:4:9:14:19:20:25:56:61:66:71:74:79` example assigns CPUs to 12 ranks per node. Use the two endpoint flags above to select different CPUs with one rank per node. CPU affinity constrains where the transfer runs. MPI controls which NIC carries off-node traffic. [ALCF binding examples](https://docs.alcf.anl.gov/aurora/data-science/frameworks/oneccl/)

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

