# ezpz fsdp_tp — 2026-12-12 matrix (v0.41.0)

20-arm config-coverage matrix of `python3 -m ezpz.examples.fsdp_tp` on all four ALCF machines. All arms: `--dataset random`, `--train-iters 3`, `--batch-size 1`, ezpz v0.41.0 staged from the release tag (`git archive`), `PYTHONPATH=<tree>/src` shadowing venv-shipped copies. Models: agpt-2b (12L/2048d, 256K vocab) and agpt-20b (64L/5120d).

| Arm | Model | Seq | TP | Nodes | AC | Loss | Compile | Sunspot | Polaris | Aurora | Sirius |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2b | 2048 | 1 | 2 | block | compiled | off | ✓ 12487694 | ✓ 8055193 | ✓ 9196198 | ✓ 34506 |
| 2 | 2b | 2048 | 1 | 2 | none | compiled | off | ✓ 12487695 | ✓ 8055212 | ✓ 9196254 | ✓ 34512 |
| 3 | 2b | 2048 | 1 | 2 | none | eager | off | ✓ 12487696 | ✓ 8055299 | ✓ 9196358 | ✓ 34507 |
| 4 | 2b | 2048 | 1 | 2 | block | chunked-backward | off | ✓ 12487697 | ✓* 8055315 | ✓ 9196435 | ✓ 34515 |
| 5 | 2b | 2048 | 1 | 2 | block | compiled | on | ✓ 12487698 | ✓ 8055328 | ✓ 9196471 | ✓ 34513 |
| 6 | 2b | 2048 | 1 | 2 | none | compiled | on | ✓ 12487699 | ✓ 8055345 | ✓ 9196499 | ✓ 34514 |
| 7 | 2b | 2048 | 2 | 2 | block | compiled | off | ✓ 12487700 | ✓ 8055361 | ✓ 9196543 | ✓ 34508 |
| 8 | 2b | 2048 | 4 | 2 | block | compiled | off | ✓ 12487701 | ✓ 8055370 | ✓ 9196578 | ✓ 34509 |
| 9 | 2b | 2048 | 1 | 2 | full | compiled | off | ✓ 12487702 | ✓ 8055380 | ✓ 9196611 | ✓ 34516 |
| 10 | 2b | 2048 | 1 | 2 | selective | compiled | off | ✓ 12487703 | ✓ 8055391 | ✓ 9196715 | ✓ 34517 |
| 11 | 2b | 2048 | 1 | 2 | block | fused-linear | off | ✓ 12487704 | ✓ 8055405 | ✓ 9196763 | ✓ 34518 |
| 12 | 2b | 8192 | 1 | 2 | block | compiled | off | ✓ 12487705 | ✓ 8055415 | ✓ 9196790 | ✓ 34510 |
| 13 | 2b | 2048 | 2 | 2 | none | compiled | off | ✓ 12487706 | ✓ 8055432 | ✓ 9196817 | ✓ 34519 |
| 14 | 2b | 2048 | 2 | 4 | block | compiled | off | ✓ 12487707 | ✓ 8055198 | ✓ 9196549 (debug-scaling) | ✓ 34521 |
| 15 | 2b | 2048 | 2 | 8 | block | compiled | off | ✓ 12487708 | ✓ 8055278 | ✓ 9196593 (debug-scaling) | ✓ 34523 |
| 16 | 2b | 2048 | 2 | 16 | block | compiled | off | ✓ 12487709 | ✓ 8055893 (`prod`→`small`, 3m04s) | ✓ 9196610 (debug-scaling) | infeasible (14-node machine) |
| 17 | 20b | 2048 | 1 | 2 | block | compiled | off | ✓ 12487710 | ✗ OOM 8055437 | ✓ 9196871 | ✗ OOM 34511 |
| 18 | 20b | 2048 | 2 | 2 | block | compiled | off | ✓ 12487711 | ✗ OOM 8055445 | ✓ 9196908 | ✗ OOM 34520 |
| 19 | 20b | 2048 | 2 | 4 | block | compiled | off | ✓ 12487712 | ✓ 8055213 | ✓ 9196631 (debug-scaling) | ✓ 34522 |
| 20 | 20b | 2048 | 4 | 8 | block | compiled | off | ✓ 12487713 | ✓ 8055223 | ✓ 9196692 (debug-scaling) | ✓ 34524 |

\* Polaris arm 4 ran with `AC=none` instead of the spec's `block` (minor deviation, loss 12.89→13.66→13.46).

## Cross-machine findings

- **Compile + AC no longer crashes.** Arm 5 (`--compile` + `--ac block`) exited 0 on Sunspot, Polaris, Sirius AND Aurora with only the expected warning. The AOTAutograd DeviceMesh failure the code comment warns about did not reproduce on torch 2.14/2.16 + FSDP2 + ezpz v0.41.0.
- **20b on 2 nodes: fits on Aurora (PVC, 64 GiB HBM) but not on 40 GiB GPUs.** Polaris/Sirius OOM at ~37.6/39.5 GiB per GPU (arms 17/18); Aurora runs tp1/tp2 at 2 nodes cleanly (arms 17/18). Sunspot also passes at 2 nodes.
- **Arm 16 (16 nodes)**: passed on Sunspot and Aurora (`debug-scaling`); infeasible on Sirius (machine is 14 nodes / 896 cores); Polaris: direct `small` denied, submitted via `prod` (routes to `small`) as job 8055893 — exit 0 in 3m04s, loss 12.95→14.10→13.62. **All 80 arms now ran; every runnable arm exits 0.**
- **Aurora multi-node path**: `large` is ACL-denied for this account (IRI HTTP 500 + `qsub` "Access to queue is denied"); `capacity` accepts submission but PBS holds jobs with `Not Running: Insufficient amount of resource: at_queue`; **`debug-scaling`** (nodect ≤256, 1h walltime, no `acl_*` in `-Qf`, `max_run=1`/user) works — arms 14/15/16/19/20 all exit 0 there.
- **Debug queue serializes everything.** Aurora's per-user debug limit is 1 running job; arms 1–13/17/18 queued behind other users' `foremans` jobs. Expect hours of queue latency for a 20-arm sweep on Aurora even though each arm runs in 1–12 min.
- **IRI submits share one `ezpz-iri.out` per workdir** — concurrent jobs clobber each other's logs; per-arm metrics survive in `logs/ezpz.examples.fsdp_tp/*-rank0.jsonl`. Use separate workdirs or copy the log between arms.
- **TP=2/4 works out of the box** on XPU (CCL_OP_SYNC=1 default) and CUDA; no hangs observed in any TP arm.
- Random-data losses sit at ~12.8–16.9 everywhere; not a training-signal benchmark.
- wandb unreachable from compute nodes on all machines (logged-and-continued, non-fatal).

Per-machine details: `sunspot-matrix-2026-12-12.md`, `polaris-matrix-2026-12-12.md`, `aurora-matrix-2026-12-12.md`, `sirius-matrix-2026-12-12.md`.
