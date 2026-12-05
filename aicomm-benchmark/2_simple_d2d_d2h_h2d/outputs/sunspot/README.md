# Selected sunspot transfer results

These are 5 selected scenarios from the completed full matrix in job 12486664, not a new 10-launch run. Each launch tested both pinned and pageable host memory: 10 cases. All selected cases verified. Payload: 1 GiB int32 per direction. Local scenarios use node 0; peer D2D uses distinct GPUs 0 and 1. Network D2D is host-staged MPI, not direct GPU networking. Bidirectional rates distinguish per-direction and aggregate bandwidth; hardware overlap was not verified.

## Allocation and launch

Sunspot: two nodes, project datascience, workq, scatter:group=tier1, frameworks/2026.1.0. Submitted from the `2_simple_d2d_d2h_h2d` directory with `AICOMM_INSTALL=/lus/tegu/projects/datascience/kaushik/alcf4-aicomm-migration/install bash 00RunMe`. The PBS runner selected XPU and peer GPU 6. Job finished with exit 0.

## The five recorded launch commands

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

`results_summary.csv` is the five-row headline table with pinned/pageable side-by-side. `backup_detailed_results_summary.csv` retains stage-level metrics; `backup_detailed_results_samples.csv` retains all samples for these five scenarios. Network headlines use end-to-end destination pipeline time. `status.tsv` is the separate launch exit-code ledger.
