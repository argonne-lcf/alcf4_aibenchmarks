# Deep Learning I/O Benchmarks

## Overview

The [Deep Learning I/O (DLIO) Benchmark](https://github.com/argonne-lcf/dlio_benchmark)
emulates the storage access patterns of deep-learning workloads across configurable
data loaders, file formats, dataset layouts, and training parameters.

In ALCF-4, DLIO evaluates storage systems across three goals:

- **Dataset reads (compute/I/O overlap):** determine whether input I/O is fast
  enough to be hidden behind emulated computation, rather than evaluating raw
  filesystem throughput in isolation.
- **Checkpoint I/O (checkpointing overhead):** measure elapsed checkpoint write
  time and its contribution to total application time; checkpoint reads separately
  validate the recovery path.
- **Functional and software-stack validation:** verify that the full path through
  DLIO, the ML framework, MPI, storage client libraries, and the storage system
  works end to end without introducing excessive software overhead. Establish
  correctness with a small smoke run before collecting performance results.

## Code access and installation

- **ALCF-4 suite:** https://github.com/argonne-lcf/alcf4_aibenchmarks
- **DLIO source:** https://github.com/argonne-lcf/dlio_benchmark

These instructions target DLIO `main` at `6ab539d2ef964a718d8f55980575b7cfce227631`
(2026-12-14). Run in an environment that provides the target system's MPI, PyTorch
or TensorFlow, and storage libraries.

From this directory, install DLIO and invoke it through its installed
`dlio_benchmark` entry point:

```bash
cd dlio_benchmark
CC=mpicc CXX=mpicxx python -m pip install .
cd ..
```

For a controlled PyTorch CPU/CUDA/ROCm build, follow the hardware-specific
two-step installation in `dlio_benchmark/README.md` instead of mixing packages
from separate environments.

## Storage backends and non-POSIX interfaces

The command examples below assume POSIX-accessible paths visible to every MPI rank.
If you are evaluating a non-POSIX storage system, you must implement or select a
compatible DLIO data loader and data reader for that interface—and provide
corresponding checkpoint support when running checkpoint benchmarks. Do not treat
a POSIX-path run as validation of a non-POSIX backend.

## Running the benchmarks

### Common environment

Configure these variables for the target system before running either benchmark.
All paths must be absolute, visible to every rank, and outside the source checkout:

```bash
export NP=<total-ranks>
export PPN=<ranks-per-node>
export CPU_BIND=<launcher-specific-binding>
export DATASET_ROOT=/path/to/datasets
export CHECKPOINT_ROOT=/path/to/checkpoints
export RUN_ROOT=/path/to/run-outputs
```

Notes:
- Adapt `mpiexec` and `--cpu-bind` to the MPI launcher on the target system.
- Pass workload overrides with the `++workload.` Hydra prefix.
- Set a unique `hydra.run.dir` per run so output logs do not collide.

### Dataset-read benchmarks

Three A100 presets are provided:

| Preset | Framework | Format | Approx. full dataset | Target AU |
| --- | --- | --- | --- | --- |
| `resnet50_a100` | TensorFlow | TFRecord | ~147 GB | 0.90 |
| `unet3d_a100` | PyTorch | NPZ | ~25 GB | 0.90 |
| `cosmoflow_a100` | TensorFlow | TFRecord | ~1.5 TB | 0.70 |

Full datasets are large (sizes above exclude filesystem overhead). For an initial
correctness smoke test, override file counts, samples per file, and epochs to
small values; keep smoke results separate from full-preset runs.

The example below runs CosmoFlow; change `WORKLOAD` for the other presets.

1. Generate the dataset:

```bash
export WORKLOAD=cosmoflow_a100
mpiexec -np "$NP" --ppn "$PPN" --cpu-bind "$CPU_BIND" \
  dlio_benchmark workload="$WORKLOAD" \
  ++workload.workflow.generate_data=True \
  ++workload.workflow.train=False \
  ++workload.workflow.evaluation=False \
  ++workload.dataset.data_folder="$DATASET_ROOT/$WORKLOAD" \
  hydra.run.dir="$RUN_ROOT/$WORKLOAD-generate"
```

2. Run the read benchmark against the generated dataset:

```bash
mpiexec -np "$NP" --ppn "$PPN" --cpu-bind "$CPU_BIND" \
  dlio_benchmark workload="$WORKLOAD" \
  ++workload.workflow.generate_data=False \
  ++workload.workflow.train=True \
  ++workload.workflow.evaluation=False \
  ++workload.dataset.data_folder="$DATASET_ROOT/$WORKLOAD" \
  hydra.run.dir="$RUN_ROOT/$WORKLOAD-read"
```

### Checkpoint benchmarks

ALCF-4 uses Llama checkpoint presets covering 8B through 1T parameters:
`llama_8b_zero3`, `llama_70b`, `llama_70b_zero3`, `llama_405b`, and `llama_1t`
(there is no `llama_8b` preset in this revision).

Checkpoint counts are controlled with `num_checkpoints_write` and
`num_checkpoints_read` (do not use the retired `num_checkpoints` or
`recovery_after_steps` keys). Checkpoint-only mode writes and reads back
checkpoints without running a dataset-training phase:

```bash
export WORKLOAD=llama_8b_zero3
mpiexec -np "$NP" --ppn "$PPN" --cpu-bind "$CPU_BIND" \
  dlio_benchmark workload="$WORKLOAD" \
  ++workload.workflow.generate_data=False \
  ++workload.workflow.train=False \
  ++workload.workflow.checkpoint=True \
  ++workload.checkpoint.checkpoint_folder="$CHECKPOINT_ROOT/$WORKLOAD" \
  ++workload.checkpoint.num_checkpoints_write=1 \
  ++workload.checkpoint.num_checkpoints_read=1 \
  hydra.run.dir="$RUN_ROOT/$WORKLOAD-checkpoint"
```

Lowering the checkpoint count does **not** reduce the bytes per checkpoint. Choose
the model preset, tensor/pipeline/ZeRO parallelism, node count, and rank count
together. For full-scale 1T testing, use `WORKLOAD=llama_1t` (~17 TB per
checkpoint; the reference ALCF configuration uses 1,024 ranks at 8 ranks per node)
and treat it as a full-scale benchmark rather than a smoke test.

## Metrics and reporting

These workloads are microbenchmarks; no single composite figure of merit is
defined here. For every run, record:

- **Run metadata:** pass/fail status, exact DLIO commit, all Hydra overrides,
  node/rank/binding settings, storage backend and interface (POSIX or custom
  reader), and whether the run is a full preset or a reduced smoke test. Do not
  compare reduced smoke runs with full-preset results.
- **Dataset-read runs:** dataset size, read throughput, and compute-overlap
  metrics—accelerator utilization (AU), exposed I/O time, or training-step impact.
- **Checkpoint runs:** parallelism and sharding settings (tensor, pipeline, ZeRO),
  checkpoint count, bytes written and read, elapsed checkpoint I/O time, and
  checkpoint overhead as a share of total application time.
