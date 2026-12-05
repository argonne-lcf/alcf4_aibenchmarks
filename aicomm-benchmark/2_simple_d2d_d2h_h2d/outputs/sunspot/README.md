# Selected sunspot transfer results

These are 10 selected scenarios from the completed full matrix in job 12486664, not a new 10-launch run. Each launch tested both pinned and pageable host memory: 20 cases. All selected cases verified. Payload: 1 GiB int32 per direction. Local scenarios use node 0; peer D2D uses distinct GPUs 0 and 1. Network D2D is host-staged MPI, not direct GPU networking. Bidirectional rates distinguish per-direction and aggregate bandwidth; hardware overlap was not verified.

## Allocation and launch

Sunspot: two nodes, project datascience, workq, scatter:group=tier1, frameworks/2026.1.0. Submitted from the `2_simple_d2d_d2h_h2d` directory with `AICOMM_INSTALL=/lus/tegu/projects/datascience/kaushik/alcf4-aicomm-migration/install bash 00RunMe`. The PBS runner selected XPU and peer GPU 6. Job finished with exit 0.

## The 10 recorded launch commands

Commands below are copied verbatim from each scenario’s `command.txt`. Historical absolute paths point to the original compute-node run directories. Each command uses `--host-memory both`; JSON and logs retain measured results.

### 1. network_d2d_staged_unidirectional

```bash
mpiexec --hosts x1921c0s0b0n0\,x1921c0s3b0n0 -n 2 -ppn 1 --cpu-bind none python -u /lus/tegu/projects/datascience/kaushik/alcf4-aicomm-migration/aicomm-benchmark/2_simple_d2d_d2h_h2d/outputs/20261205T035238Z-12486664.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov/transfer_expanded.py --device auto --source-host-name x1921c0s0b0n0 --destination-host-name x1921c0s3b0n0 --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id 0 --destination-gpu-id 6 --direction unidirectional --host-memory both
```

### 2. network_h2h_unidirectional

```bash
mpiexec --hosts x1921c0s0b0n0\,x1921c0s3b0n0 -n 2 -ppn 1 --cpu-bind none python -u /lus/tegu/projects/datascience/kaushik/alcf4-aicomm-migration/aicomm-benchmark/2_simple_d2d_d2h_h2d/outputs/20261205T035238Z-12486664.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov/transfer_expanded.py --device auto --source-host-name x1921c0s0b0n0 --destination-host-name x1921c0s3b0n0 --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id host --destination-gpu-id host --direction unidirectional --host-memory both
```

### 3. local0_h2d_unidirectional

```bash
mpiexec --hosts x1921c0s0b0n0\,x1921c0s3b0n0 -n 2 -ppn 1 --cpu-bind none python -u /lus/tegu/projects/datascience/kaushik/alcf4-aicomm-migration/aicomm-benchmark/2_simple_d2d_d2h_h2d/outputs/20261205T035238Z-12486664.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov/transfer_expanded.py --device auto --source-host-name x1921c0s0b0n0 --destination-host-name x1921c0s0b0n0 --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id host --destination-gpu-id 0 --direction unidirectional --host-memory both
```

### 4. local0_d2h_unidirectional

```bash
mpiexec --hosts x1921c0s0b0n0\,x1921c0s3b0n0 -n 2 -ppn 1 --cpu-bind none python -u /lus/tegu/projects/datascience/kaushik/alcf4-aicomm-migration/aicomm-benchmark/2_simple_d2d_d2h_h2d/outputs/20261205T035238Z-12486664.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov/transfer_expanded.py --device auto --source-host-name x1921c0s0b0n0 --destination-host-name x1921c0s0b0n0 --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id 0 --destination-gpu-id host --direction unidirectional --host-memory both
```

### 5. local0_d2d_peer01_unidirectional

```bash
mpiexec --hosts x1921c0s0b0n0\,x1921c0s3b0n0 -n 2 -ppn 1 --cpu-bind none python -u /lus/tegu/projects/datascience/kaushik/alcf4-aicomm-migration/aicomm-benchmark/2_simple_d2d_d2h_h2d/outputs/20261205T035238Z-12486664.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov/transfer_expanded.py --device auto --source-host-name x1921c0s0b0n0 --destination-host-name x1921c0s0b0n0 --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id 0 --destination-gpu-id 1 --direction unidirectional --host-memory both
```

### 6. network_d2d_staged_bidirectional

```bash
mpiexec --hosts x1921c0s0b0n0\,x1921c0s3b0n0 -n 2 -ppn 1 --cpu-bind none python -u /lus/tegu/projects/datascience/kaushik/alcf4-aicomm-migration/aicomm-benchmark/2_simple_d2d_d2h_h2d/outputs/20261205T035238Z-12486664.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov/transfer_expanded.py --device auto --source-host-name x1921c0s0b0n0 --destination-host-name x1921c0s3b0n0 --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id 0 --destination-gpu-id 6 --direction bidirectional --host-memory both
```

### 7. network_h2h_bidirectional

```bash
mpiexec --hosts x1921c0s0b0n0\,x1921c0s3b0n0 -n 2 -ppn 1 --cpu-bind none python -u /lus/tegu/projects/datascience/kaushik/alcf4-aicomm-migration/aicomm-benchmark/2_simple_d2d_d2h_h2d/outputs/20261205T035238Z-12486664.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov/transfer_expanded.py --device auto --source-host-name x1921c0s0b0n0 --destination-host-name x1921c0s3b0n0 --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id host --destination-gpu-id host --direction bidirectional --host-memory both
```

### 8. local0_d2d_peer01_bidirectional

```bash
mpiexec --hosts x1921c0s0b0n0\,x1921c0s3b0n0 -n 2 -ppn 1 --cpu-bind none python -u /lus/tegu/projects/datascience/kaushik/alcf4-aicomm-migration/aicomm-benchmark/2_simple_d2d_d2h_h2d/outputs/20261205T035238Z-12486664.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov/transfer_expanded.py --device auto --source-host-name x1921c0s0b0n0 --destination-host-name x1921c0s0b0n0 --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id 0 --destination-gpu-id 1 --direction bidirectional --host-memory both
```

### 9. network_h2d_unidirectional

```bash
mpiexec --hosts x1921c0s0b0n0\,x1921c0s3b0n0 -n 2 -ppn 1 --cpu-bind none python -u /lus/tegu/projects/datascience/kaushik/alcf4-aicomm-migration/aicomm-benchmark/2_simple_d2d_d2h_h2d/outputs/20261205T035238Z-12486664.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov/transfer_expanded.py --device auto --source-host-name x1921c0s0b0n0 --destination-host-name x1921c0s3b0n0 --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id host --destination-gpu-id 6 --direction unidirectional --host-memory both
```

### 10. network_d2h_unidirectional

```bash
mpiexec --hosts x1921c0s0b0n0\,x1921c0s3b0n0 -n 2 -ppn 1 --cpu-bind none python -u /lus/tegu/projects/datascience/kaushik/alcf4-aicomm-migration/aicomm-benchmark/2_simple_d2d_d2h_h2d/outputs/20261205T035238Z-12486664.sunspot-pbs-0001.head.cm.sunspot.alcf.anl.gov/transfer_expanded.py --device auto --source-host-name x1921c0s0b0n0 --destination-host-name x1921c0s3b0n0 --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id 0 --destination-gpu-id host --direction unidirectional --host-memory both
```

