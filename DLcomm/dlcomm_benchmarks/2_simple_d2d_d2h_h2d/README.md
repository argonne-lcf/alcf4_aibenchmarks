# Expanded PyTorch / MPI transfer tests

## Files and output layout

- `transfer_expanded.py`: benchmark; PyTorch `copy_`/XPU synchronization and mpi4py (not DLcomm transfer APIs).
- `00RunMe`: PBS submission entry point, like `../1_simple_all_reduce/00RunMe`.
- `pbs-script`: environment setup and full representative test matrix.
- `ALCF4-DLComm.out`, `ALCF4-DLComm.err`: PBS launcher output.
- `outputs/<UTC timestamp>-<allocation>/`: isolated run generation; old results are retained.
  - `transfer_expanded.py`, `SHA256SUMS`: source snapshot and checksum.
  - `hosts`, `environment.txt`, `status.tsv`: placement, environment, each launch's exit status.
  - `<case>_<direction>/{command.txt,transfer.log,results.json}`: exact command, raw output, machine-readable results. A failed case may have no JSON; inspect its log.

## Submit the matrix

```bash
cd /lus/tegu/projects/datascience/kaushik/DLComm/2_simple_d2d_d2h_h2d
./00RunMe
```

Requests two nodes with `place=scatter:group=tier1`, project `datascience`, filesystem `tegu`. Change project/queue in `00RunMe` if your account requires different settings. The runner loads `frameworks/2026.1.0`, sets the paired OpenSSL preload, flat XPU visibility, and one OpenMP thread. It does not depend on Morozov's private installation.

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
- D2D copies within one XPU do not measure tile or GPU links. Physical PCIe/XeLink route is unknown unless independently mapped; peer-access capability alone is not route evidence.
- Bidirectional XPU copies use separate streams, and MPI uses Irecv/Isend/Waitall. Actual hardware overlap is not traced/verified. Pure CPU local copies are issued sequentially; pageable CPU/XPU copies may serialize. Do not treat these as certified full-duplex link bandwidth.
- A matrix launch error is retained in `status.tsv`; a nonzero code is not a passing or unsupported result without inspecting the log.
- GPU-triad bandwidth is not tested.
