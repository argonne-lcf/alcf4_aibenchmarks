# Selected tara transfer results

These are 10 selected scenarios from the completed full matrix in job 12000, not a new 10-launch run. Each launch tested both pinned and pageable host memory: 20 cases. All selected cases verified. Payload: 1 GiB int32 per direction. Local scenarios use node 0; peer D2D uses distinct GPUs 0 and 1. Network D2D is host-staged MPI, not direct GPU networking. Bidirectional rates distinguish per-direction and aggregate bandwidth; hardware overlap was not verified.

## Allocation and launch

Tara: two GH200 nodes (four GPUs/node), project tara_deployment, workq, select=2:ngpus=4. `wrapper.pbs` prepared the site CUDA PyTorch/MPI environment and project-local aicomm-benchmark 0.5.1 installation, set `AICOMM_DEVICE=cuda` and `PEER_GPU_ID=2`, then invoked the shared `pbs-script`. Exact wrapper and evidence are retained here. Job finished normally; runner exit 0.

## The 10 recorded launch commands

Commands below are copied verbatim from each scenario’s `command.txt`. Historical absolute paths point to the original compute-node run directories. Each command uses `--host-memory both`; JSON and logs retain measured results.

### 1. network_d2d_staged_unidirectional

```bash
mpiexec --hosts x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov\,x4819c4s3b0n0.hsn4819.north.tara.alcf.anl.gov -n 2 -ppn 1 --cpu-bind none python -u /home/kaushikvelusamy/unified_20261205/canonical/outputs/20261205T034244Z-12000.tara-north-pbs-01.lab.alcf.anl.gov/transfer_expanded.py --device cuda --source-host-name x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov --destination-host-name x4819c4s3b0n0.hsn4819.north.tara.alcf.anl.gov --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id 0 --destination-gpu-id 2 --direction unidirectional --host-memory both
```

### 2. network_h2h_unidirectional

```bash
mpiexec --hosts x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov\,x4819c4s3b0n0.hsn4819.north.tara.alcf.anl.gov -n 2 -ppn 1 --cpu-bind none python -u /home/kaushikvelusamy/unified_20261205/canonical/outputs/20261205T034244Z-12000.tara-north-pbs-01.lab.alcf.anl.gov/transfer_expanded.py --device cuda --source-host-name x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov --destination-host-name x4819c4s3b0n0.hsn4819.north.tara.alcf.anl.gov --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id host --destination-gpu-id host --direction unidirectional --host-memory both
```

### 3. local0_h2d_unidirectional

```bash
mpiexec --hosts x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov\,x4819c4s3b0n0.hsn4819.north.tara.alcf.anl.gov -n 2 -ppn 1 --cpu-bind none python -u /home/kaushikvelusamy/unified_20261205/canonical/outputs/20261205T034244Z-12000.tara-north-pbs-01.lab.alcf.anl.gov/transfer_expanded.py --device cuda --source-host-name x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov --destination-host-name x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id host --destination-gpu-id 0 --direction unidirectional --host-memory both
```

### 4. local0_d2h_unidirectional

```bash
mpiexec --hosts x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov\,x4819c4s3b0n0.hsn4819.north.tara.alcf.anl.gov -n 2 -ppn 1 --cpu-bind none python -u /home/kaushikvelusamy/unified_20261205/canonical/outputs/20261205T034244Z-12000.tara-north-pbs-01.lab.alcf.anl.gov/transfer_expanded.py --device cuda --source-host-name x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov --destination-host-name x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id 0 --destination-gpu-id host --direction unidirectional --host-memory both
```

### 5. local0_d2d_peer01_unidirectional

```bash
mpiexec --hosts x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov\,x4819c4s3b0n0.hsn4819.north.tara.alcf.anl.gov -n 2 -ppn 1 --cpu-bind none python -u /home/kaushikvelusamy/unified_20261205/canonical/outputs/20261205T034244Z-12000.tara-north-pbs-01.lab.alcf.anl.gov/transfer_expanded.py --device cuda --source-host-name x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov --destination-host-name x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id 0 --destination-gpu-id 1 --direction unidirectional --host-memory both
```

### 6. network_d2d_staged_bidirectional

```bash
mpiexec --hosts x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov\,x4819c4s3b0n0.hsn4819.north.tara.alcf.anl.gov -n 2 -ppn 1 --cpu-bind none python -u /home/kaushikvelusamy/unified_20261205/canonical/outputs/20261205T034244Z-12000.tara-north-pbs-01.lab.alcf.anl.gov/transfer_expanded.py --device cuda --source-host-name x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov --destination-host-name x4819c4s3b0n0.hsn4819.north.tara.alcf.anl.gov --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id 0 --destination-gpu-id 2 --direction bidirectional --host-memory both
```

### 7. network_h2h_bidirectional

```bash
mpiexec --hosts x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov\,x4819c4s3b0n0.hsn4819.north.tara.alcf.anl.gov -n 2 -ppn 1 --cpu-bind none python -u /home/kaushikvelusamy/unified_20261205/canonical/outputs/20261205T034244Z-12000.tara-north-pbs-01.lab.alcf.anl.gov/transfer_expanded.py --device cuda --source-host-name x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov --destination-host-name x4819c4s3b0n0.hsn4819.north.tara.alcf.anl.gov --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id host --destination-gpu-id host --direction bidirectional --host-memory both
```

### 8. local0_d2d_peer01_bidirectional

```bash
mpiexec --hosts x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov\,x4819c4s3b0n0.hsn4819.north.tara.alcf.anl.gov -n 2 -ppn 1 --cpu-bind none python -u /home/kaushikvelusamy/unified_20261205/canonical/outputs/20261205T034244Z-12000.tara-north-pbs-01.lab.alcf.anl.gov/transfer_expanded.py --device cuda --source-host-name x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov --destination-host-name x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id 0 --destination-gpu-id 1 --direction bidirectional --host-memory both
```

### 9. network_h2d_unidirectional

```bash
mpiexec --hosts x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov\,x4819c4s3b0n0.hsn4819.north.tara.alcf.anl.gov -n 2 -ppn 1 --cpu-bind none python -u /home/kaushikvelusamy/unified_20261205/canonical/outputs/20261205T034244Z-12000.tara-north-pbs-01.lab.alcf.anl.gov/transfer_expanded.py --device cuda --source-host-name x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov --destination-host-name x4819c4s3b0n0.hsn4819.north.tara.alcf.anl.gov --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id host --destination-gpu-id 2 --direction unidirectional --host-memory both
```

### 10. network_d2h_unidirectional

```bash
mpiexec --hosts x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov\,x4819c4s3b0n0.hsn4819.north.tara.alcf.anl.gov -n 2 -ppn 1 --cpu-bind none python -u /home/kaushikvelusamy/unified_20261205/canonical/outputs/20261205T034244Z-12000.tara-north-pbs-01.lab.alcf.anl.gov/transfer_expanded.py --device cuda --source-host-name x4819c4s2b1n0.hsn4819.north.tara.alcf.anl.gov --destination-host-name x4819c4s3b0n0.hsn4819.north.tara.alcf.anl.gov --source-cpu-id 4 --destination-cpu-id 4 --source-gpu-id 0 --destination-gpu-id host --direction unidirectional --host-memory both
```

