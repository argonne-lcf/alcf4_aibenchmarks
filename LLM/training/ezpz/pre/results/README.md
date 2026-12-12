# ezpz fsdp_tp matrix — results (2026-12-12)

20-arm config-coverage matrix of `python3 -m ezpz.examples.fsdp_tp` run with **ezpz v0.41.0** on all four ALCF machines. See `matrix-spec.md` for arm definitions and `matrix-summary-2026-12-12.md` for the cross-machine table.

| Machine | File | Outcome |
|---|---|---|
| Sunspot | `sunspot-matrix-2026-12-12.md` | 20/20 exit 0 (`workq`, acct `datascience`) |
| Polaris | `polaris-matrix-2026-12-12.md` | 17 exit 0; arms 17/18 (agpt-20b, 2 nodes) CUDA OOM; arm 16 blocked (`small` denied, >10 nodes needs more than `debug-scaling`) |
| Sirius  | `sirius-matrix-2026-12-12.md`  | bring-up done; 17 exit 0; arms 17/18 OOM; arm 16 infeasible (14-node machine) |
| Aurora  | `aurora-matrix-2026-12-12.md`  | **20/20 exit 0** (debug for ≤2 nodes; `debug-scaling` for 4–16 nodes after `large` and `capacity` both failed) |

Arm numbering: 1–20 as in `matrix-spec.md`. Common settings: `--dataset random`, `--train-iters 3`, `--batch-size 1`, ezpz v0.41.0 via `PYTHONPATH=<staged tree>/src`.
