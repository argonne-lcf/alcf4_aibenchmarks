# Expanded PyTorch / MPI transfer tests

## Files and output layout

- `transfer_expanded.py`: benchmark; PyTorch `copy_`/XPU synchronization and mpi4py (not DLcomm transfer APIs).
- `00RunMe`: PBS submission entry point, like `../1_simple_all_reduce/00RunMe`.
- `pbs-script`: environment setup and full representative test matrix.
- `ALCF4-AIComm.out`, `ALCF4-AIComm.err`: PBS launcher output.
- `outputs/<UTC timestamp>-<allocation>/`: isolated run generation; old results are retained.
  - `transfer_expanded.py`, `SHA256SUMS`: source snapshot and checksum.
  - `hosts`, `environment.txt`, `status.tsv`: placement, environment, each launch's exit status.
  - `<case>_<direction>/{command.txt,transfer.log,results.json}`: exact command, raw output, machine-readable results. A failed case may have no JSON; inspect its log.

## Submit the matrix

```bash
cd /lus/tegu/projects/datascience/kaushik/AI Communication Benchmark/2_simple_d2d_d2h_h2d
./00RunMe
```

Requests two nodes with `place=scatter:group=tier1`, project `datascience`, filesystem `tegu`. Change project/queue in `00RunMe` if your account requires different settings. The runner loads `frameworks/2026.1.0`

In an existing allocation, run `bash pbs-script` on the first compute node. It uses unique hosts from `PBS_NODEFILE` when present; its fallback hosts are `x1921c2s6b0n0` and `x1921c2s7b0n0`. Do not run the fallback outside an allocation holding those nodes. The script does not release an existing allocation.

## Single-case example (after runtime environment setup)

```bash
mkdir -p outputs/manual-example
cd outputs/manual-example
mpiexec --hosts x1921c2s6b0n0,x1921c2s7b0n0 -n 2 -ppn 1 --cpu-bind none \
  python -u ../../transfer_expanded.py \
  --source-host-name x1921c2s6b0n0 --source-cpu-id 4 --source-gpu-id 0 \
  --destination-host-name x1921c2s7b0n0 --destination-cpu-id 56 --destination-gpu-id 6 \
  --host-memory both --direction bidirectional > transfer.log 2>&1
```

Run `python transfer_expanded.py --help` for all arguments.

## Options

| Option | Meaning |
|---|---|
| `--source-host-name`, `--destination-host-name` | Hostnames in the MPI allocation, short or matching qualified names |
| `--source-host-id`, `--destination-host-id` | Alternative MPI world-rank indices; mutually exclusive with each endpoint's hostname |
| `--source-cpu-id`, `--destination-cpu-id` | Linux logical CPU IDs; actual affinity is recorded. Use launcher `--cpu-bind none` for script-managed binding |
| `--source-gpu-id`, `--destination-gpu-id` | Local XPU index, or `host` for CPU memory. Omitting selects CPU memory |
| `--host-memory pinned` | XPU-runtime pinned host allocation |
| `--host-memory pageable` | Ordinary host allocation |
| `--host-memory both` | Independently test both allocations (default), retain both in JSON |
| `--direction unidirectional` | Forward transfer only (default) |
| `--direction bidirectional` | Independent forward/reverse buffers; aggregate bytes count both directions |

Same source/destination host selects local copies. Examples: `host -> 0` H2D, `0 -> host` D2H, `0 -> 0` same-XPU D2D, `0 -> 1` or `0 -> 6` peer-XPU D2D, `host -> host` local H2H. Different hosts select MPI transfers, with optional D2H/H2D staging at XPU endpoints. Peer-XPU local tests fail closed if peer access cannot be confirmed.

## Full representative matrix

For each direction, run on both nodes: local H2H, H2D, D2H, same-XPU D2D, peer 0->1 D2D and peer 0->6 D2D. Also run cross-node host->host, host->XPU, XPU->host, and staged XPU->XPU. This is 32 launches / 64 buffer-type cases, not an exhaustive sweep of every XPU pair or CPU ID. Each case uses 1 GiB int32 buffers per direction.

## Interpretation and limitations

- Printed GB/s is decimal GB/s. Unidirectional counts one payload; bidirectional aggregate counts two payloads over a shared completion interval. Per-direction bidirectional throughput is one payload divided by that interval, not separately timed direction completion.
- Local unidirectional: ten timed copies, including the first; no separate warmups. Local bidirectional and cross-node: two warmups plus five measured iterations.
- Destination verification is outside timing; local unidirectional verifies after all ten copies. Allocation/fill is excluded.


### Consolidated results

`results_summary.csv` contains one row per launch, host-memory type and measured metric: endpoints, CPU affinity, direction, local/network scope, bytes, median/best milliseconds, per-direction bandwidth, bidirectional aggregate bandwidth when recorded, and verification. `results_samples.csv` contains every recorded timing sample including warmup flags where supplied. `status.tsv` remains the launch exit-status record. Stage timings and end-to-end pipeline timings are separate; hardware overlap is not inferred. Regenerate with `python summarize_results.py outputs/<run>`; PBS generates these CSVs automatically.

### One script for CUDA and XPU

`transfer_expanded.py` auto-selects the sole available CUDA/XPU backend. Override with `--device cuda` or `--device xpu`; unavailable or mixed backends fail explicitly. Payload sizes, host staging, timing and correctness semantics are unchanged. GPU IDs are local visible indices. The shared PBS runner uses peer GPU 6 when available, otherwise 2; override `PEER_GPU_ID`. On Sunspot use `00RunMe`; on Tara supply the site CUDA/MPI environment and project-local `AICOMM_INSTALL`, then run `pbs-script` inside a two-node allocation (optional `AICOMM_DEVICE=cuda`). The exact tested Tara wrapper is in `outputs/tara/wrapper.pbs`. `status.csv` is the result table; `status.tsv` records launch exit codes.

Unified-source validation: Tara job12000 (CUDA) and Sunspot job12486664 (XPU) each passed all 32 launches/64 cases, producing 88 verified metric rows and 520 samples. Both archived `transfer_expanded.py` files are byte-identical to the canonical source. Sunspot job12486663 exposed a PBS spool-directory lookup failure before the matrix; the runner now honors `PBS_O_WORKDIR`/`AICOMM_EXPERIMENT_DIR`. Tara rejected an explicit unavailable XPU backend (exit2, no results file). Five local backend regression tests pass.

## Current committed rerun evidence

Old curated outputs have been replaced by fresh five-scenario pinned-memory runs: Tara job **12043** and Sunspot job **12486976**. Each system contains three independent runs per scenario, five warmups and twenty timed iterations (60 timed samples per scenario). These are the single-flow reruns, not the separate concurrent-transfer study.

- `outputs/comparison.csv`: five-row Tara/Sunspot comparison; the requested `Aurora` header denotes **Sunspot**, not production Aurora.
- `outputs/tara/12043/` and `outputs/sunspot/12486976/`: exact commands, stdout logs, raw JSON, environment and topology evidence; each system also retains `qstat_xf.txt`.
- `outputs/five_transfers_30configs.csv`: all thirty individual configuration summaries.
- `outputs/wrappers/`: executed PBS wrappers and probes.
- `outputs/measured_transfer_expanded.py`: immutable measured source; timings differ from the historical canonical runner described above. Use this snapshot to reproduce the published reruns.
- `outputs/SHA256SUMS`: hashes of the committed rerun artifacts. Verify from `outputs/` with `sha256sum -c SHA256SUMS`.

All payloads are 1 GiB int32. Bandwidth is decimal per-direction GB/s, computed from the pooled median of sixty completed-copy timings. Network D2D includes D2H/MPI/H2D staging. Local D2D retains the legacy `local0_d2d_peer01_unidirectional` name but uses **Tara CUDA 0→1** and **Sunspot FLAT XPU 0→2**, verified distinct physical cards. Commands and raw JSON record the actual endpoints.

The frozen source prints some historical warmup labels incorrectly; raw JSON contains the correct twenty timed samples with five warmups excluded. Full-buffer verification passed. These measurements do not establish direct GPU-aware networking or an independently counter-verified fabric route.

## Scale-up and scale-out (Tara, experimental)

The original `transfer_expanded.py` interface is unchanged. New tools live in
`scaling/`; they integrate the separately tested experiment harnesses.

Requirements: four Hopper GPUs per Tara node; CUDA PyTorch, mpi4py built for
Cray MPI, CUDA 13 nvcc, libnuma development headers. If mpi4py is installed separately, set `SCALING_MPI4PY_PATH` and include it
in `qsub -v`; otherwise it must be importable in SCALING_PYTHON. Use existing site modules
and your isolated Python; no shared environment changes or sudo are needed.

```bash
cd aicomm-benchmark/2_simple_d2d_d2h_h2d/scaling
bash build.sh
export SCALING_ROOT="$PWD"
export SCALING_PYTHON=/absolute/path/to/cuda-python
qsub -A YOUR_ACCOUNT -q workq -l select=1 -v SCALING_ROOT,SCALING_PYTHON tara.pbs
qsub -A YOUR_ACCOUNT -q workq -l select=2 -v SCALING_ROOT,SCALING_PYTHON tara.pbs
qsub -A YOUR_ACCOUNT -q workq -l select=4 -v SCALING_ROOT,SCALING_PYTHON tara.pbs
```

Run a smoke gate first: add `SMOKE=1` to `qsub -v`. One-node jobs run local
D2D GPU0→1/2/3 and all-four-GPU/all-four-intended-Grace-domain D2H/H2D.
They use 48 GiB total: 3×16 GiB D2D or 16×3 GiB D2H/H2D, five warmups and
20 timed batches. No one-node H2H is claimed.

Two/four-node jobs enumerate every directed logical pair and one all-to-all
case per transfer kind. D2D/H2H exclude self-pairs; D2H/H2D include them.
Defaults: 256 MiB isolated edges (2 warmup, 5 timed), approximately 48 GiB
all-to-all (5 warmup, 20 timed). Each PBS submission runs one fresh process
repeat; submit `REPEAT=0`, `REPEAT=1`, `REPEAT=2` separately for three repeats.
Split long jobs by adding `KIND=d2d` and `SUITE=alltoall` or `SUITE=isolated`
to `qsub -v`. Do not shrink timeouts to force an entire matrix into an allocation.

Direct MPI usage permits explicit payloads:
```bash
mpiexec -n 8 --ppn 4 --cpu-bind none "$SCALING_PYTHON" scaleout.py \
  --kind d2d --suite alltoall --total-bytes 51539607552 \
  --output d2d.jsonl
python summarize.py d2d.jsonl --expected-timed 20 --output d2d.csv
```
Use 16 ranks for four nodes. Use `--isolated-bytes` for isolated tests.
The reducer rejects failed correctness, missing/duplicate epochs and wrong
timed sample counts; For a mixed isolated/all-to-all file, add `--isolated-timed 5`. Full pair coverage must also be checked against the run configuration.

**Interpretation:** cross-node GPU paths are host-staged MPI, not direct GPU
RDMA. Global endpoint i maps to node i//4 and GPU/host lane i%4. CPU affinity
is hard-coded to 1,73,145,217; confirm topology before using this Tara-specific
harness elsewhere. Actual pinned-page NUMA placement is unverified. In the
scale-out harness local H2H destinations are source-rank allocated: those
cells are not a certified Grace-to-Grace matrix. Local H2H copies execute
sequentially within a rank. GPU staging waits and MPI ordering limit overlap.
Do not interpret these tools as an optimized all-physical-link saturation test.
Bandwidth is logical bytes divided by the global release/completion envelope.

The corrected PDF in `scaling/reports/` explains mappings and all existing
plots; it contains no command appendix. Figure 8 uses explicitly labeled
2-node and 4-node bars: four-node H2H is faster, not slower.
