# ezpz fsdp_tp matrix — results (2026-12-12)

20-arm config-coverage matrix of `python3 -m ezpz.examples.fsdp_tp` run with **ezpz v0.41.0** on all four ALCF machines. See `matrix-spec.md` for arm definitions and `matrix-summary-2026-12-12.md` for the cross-machine table.

| Machine | File | Outcome |
|---|---|---|
| Sunspot | `sunspot-matrix-2026-12-12.md` | 20/20 exit 0 (`workq`, acct `datascience`) |
| Polaris | `polaris-matrix-2026-12-12.md` | 18 exit 0 (incl. arm 16 via `prod`→`small`); arms 17/18 (agpt-20b, 2 nodes) CUDA OOM |
| Sirius  | `sirius-matrix-2026-12-12.md`  | bring-up done; 17 exit 0; arms 17/18 OOM; arm 16 infeasible (14-node machine) |
| Aurora  | `aurora-matrix-2026-12-12.md`  | **20/20 exit 0** (debug for ≤2 nodes; `debug-scaling` for 4–16 nodes after `large` and `capacity` both failed) |

Arm numbering: 1–20 as in `matrix-spec.md`. Common settings: `--dataset random`, `--train-iters 3`, `--batch-size 1`, ezpz v0.41.0 via `PYTHONPATH=<staged tree>/src`.

## Throughput/MFU sweep (2026-12-14)

`throughput-sweep-2026-12-14.md` — agpt-2b steady-state throughput with `--train-iters 16` (warmup 1–2 discarded), `--activation-checkpoint block`, `--loss-impl compiled`, varying `--seq-len {2048,8192}`, `--compile {off,on}`, and node count on Sunspot, Aurora, Polaris, Sirius. Key result: single-node A100 ≈ 2–2.3× a PVC tile per GPU (PVC ahead per node); XPU scales across nodes while both A100 systems collapse ~19× at 2 nodes because NCCL falls back to sockets (no usable IB device). Collector: `scripts/collect_fsdp_tp.py`.

## Parallelism regimes (2026-12-14)

`parallelism-matrix-spec.md` — three-regime matrix (replicated DP; TP +
replicated DP; TP + PP + DP). The default `fsdp_tp` config is FSDP2
sharding, not replicated DDP, and has no pipeline parallelism, so these are
separate configs/tracks.

`parallelism-smoke-2026-12-14.md` — Sunspot bring-up results:

- Replicated DP (`xl`, 1 node, job 12487940): 4,044 tok/s/GPU, MFU 10.98%.
- TP=4 + replicated DP (`agpt-2b`, 1 node, job 12487942): 1,105 tok/s/GPU,
  MFU 3.47% — ~4.3× slower per GPU than flat FSDP sharding on the same
  model (4,738 tok/s/GPU). `[INFERENCE]` replicated 256K-vocab embedding
  and full-model gradient reduction dominate at this scale.
- TP+PP+DP (`agpt-20b`, torchtitan): blocked by a torch/fork mismatch —
  the fork passes `loss_kwarg_mbs` per microbatch, which the installed
  torch 2.16 dev does not support. The `release/0.4` compatibility shim
  targets exact torch 2.15.0 and refuses the dev build. See the report for
  unblock options.

Also records an `ezpz submit --remote` race: concurrent generated-command
submissions overwrite the fixed `~/.ezpz-remote-job.sh`; use per-job PBS
scripts or serialize.
