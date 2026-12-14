# ezpz fsdp_tp agpt-2b throughput/MFU sweep (2026-12-14)

Design: `--model agpt-2b --dataset random --train-iters 16 --batch-size 1 --tp 1
--activation-checkpoint block --loss-impl compiled`, `{compile, seq_len, nodes}`
varied; metrics from `metrics-0.jsonl` (rank 0), **iters 3–16** (warmup 1–2
discarded). ezpz v0.41.0 (Sunspot v0.41.0 staged from release tag, torch
2.16.0.dev20261015+xpu). `--dataset random` keeps data I/O out of the measured
path; this is a compute-throughput number, not an end-to-end data-pipeline
number.

## Sunspot (12 XPU/node, PVC 64 GiB, workq, acct datascience)

| Seq | Compile | Nodes | dt_mean ± std (s) | tok/s/GPU | MFU (%) | TFLOPS/GPU | peak GiB |
|-----|---------|-------|-------------------|-----------|---------|------------|----------|
| 2048 | off | 1 | 0.4322 ± 0.0023 | 4738 ± 25 | 14.90 | 44.42 | 19.68 |
| 2048 | on | 1 | 0.4048 ± 0.0042 | 5060 ± 53 | 15.91 | 47.44 | 19.68 |
| 2048 | off | 2 | 0.5349 ± 0.0030 | 3829 ± 21 | 12.04 | 35.90 | 19.38 |
| 2048 | on | 2 | 0.5070 ± 0.0019 | 4040 ± 15 | 12.70 | 37.87 | 19.38 |
| 8192 | off | 1 | 1.3990 ± 0.0091 | 5856 ± 38 | 21.97 | 65.51 | 39.22 |
| 8192 | on | 1 | 1.2842 ± 0.0132 | 6380 ± 65 | 23.94 | 71.38 | 39.22 |
| 8192 | off | 2 | 1.5002 ± 0.0086 | 5461 ± 31 | 20.49 | 61.10 | 38.92 |
| 8192 | on | 2 | 1.3857 ± 0.0132 | 5912 ± 56 | 22.18 | 66.14 | 38.92 |
| 8192 | off | 4 | 1.5481 ± 0.0101 | 5292 ± 34 | 19.85 | 59.20 | 38.69 |
| 8192 | on | 4 | 1.4318 ± 0.0173 | 5722 ± 69 | 21.47 | 64.02 | 38.69 |

MFU/TFLOPS use ezpz's
`compute_mfu` with `_PEAK_FLOPS` auto-detected (PVC dynamic: 512 ops/cycle ×
max_compute_units × 1300 MHz) and the fake-tensor FlopCounterMode count, which
includes attention and backward.

### Sunspot findings

- **Compile helps 6–7%** at 2048/1n (4738→5060 tok/s/GPU), 7–10% at
  8192/4n (5292→5722). Consistent across node counts.
- **2B doesn't scale for free at this batch size**: at seq 8192, per-GPU
  throughput falls 6380 (1n) → 5912 (2n) → 5722 (4n). That's 90.5% scaling
  efficiency 1→2n and 89.7% 1→4n. Batch=1 per rank leaves no compute to hide
  the all-gather / reduce-scatter — real campaigns need a larger batch or
  grad accumulation to see these numbers improve.
- **Seq 8192 beats 2048 per-GPU** (6380 vs 5060 at 1n compiled, +26%) —
  the fixed-per-step overhead amortizes over 4× the tokens.
- MFU here is 15–24% (computed with exact fake-tensor FLOPs); our earlier
  sweep report said "TFLOPs ~60 at seq 8192" — that matches the 4n number.
  2B is small for PVC; multi-node efficiency needs larger per-rank batch.
- Peak memory at seq 8192 is ~39 GiB of 64 GiB per tile (61%). No OOM.
- **Caveat: batch size 1.** These scaling numbers are the worst case for
  strong-scaling efficiency; the same 2B model at a larger global batch or
  with gradient accumulation would hide more of the FSDP all-gather behind
  compute. Treat the per-GPU scaling curve as a lower bound and don't
  extrapolate it to a production batch.

## Polaris (4× A100-40GB/node, debug/debug-scaling, acct AuroraGPT)

| Seq | Compile | Nodes | dt_mean ± std (s) | tok/s/GPU | MFU (%) | TFLOPS/GPU | peak GiB |
|-----|---------|-------|-------------------|-----------|---------|------------|----------|
| 2048 | off | 1 | 0.2218 ± 0.0004 | 9234 ± 17 | 27.75 | 86.58 | 20.98 |
| 2048 | on | 1 | 0.1999 ± 0.0004 | 10243 ± 19 | 30.78 | 96.04 | 20.98 |
| 2048 | off | 2 | 4.1409 ± 0.2031 | 496 ± 21 | 1.49 | 4.65 | 20.03 |
| 2048 | on | 2 | 4.4864 ± 0.3405 | 459 ± 36 | 1.38 | 4.30 | 20.03 |
| 8192 | on | 1 | 0.5665 ± 0.0010 | 14461 ± 26 | 51.85 | 161.78 | 34.12 |
| 8192 | on | 2 | 4.6650 ± 0.0090 | 1756 ± 3 | 6.30 | 19.65 | 28.47 |

(4n rows still queued behind serial per-user debug-scaling slots; 1n/2n
complete)

### Cross-platform finding

- **Single node: A100 systems are ~1.9–2.3× a PVC tile per device, but
  PVC wins per node.** Polaris 1n does 9234 tok/s/GPU (2048) and 14461
  (8192) vs Aurora's 4767 and 6352; both A100 systems match each other
  and both XPU systems match each other within ~0.5%. FLOP counts are
  identical (1.920e13 at 2048), so the per-device gap is achieved
  efficiency (CUDA 13/torch 2.14 vs XPU/torch 2.16), not accounting.
  Yet a Polaris node has 4 GPUs and an Aurora/Sunspot node has 12 tiles:
  aggregate 2048/off is **36.9k tok/s/node (Polaris) vs 57.2k
  (Aurora/Sunspot)**. Always report per-GPU *and* per-node.
- **Multi-node separates cleanly by platform: XPU scales, A100 does not.**
  At 2 nodes, Aurora/Sunspot retain ~80–90% per-GPU throughput
  (Sunspot 4738→3829 at 2048/off; 5856→5461 at 8192/off), while Polaris
  and Sirius collapse ~19× (9234→496 and 9227→458 at 2048/off). This is
  a network-transport failure, not model scaling: on both A100 systems
  NCCL reports `Count not open libibverbs.so` / `NET/IB : No device
  found.` / `Using network Socket`, so FSDP collectives fall back to TCP
  over the management Ethernet. `[INFERENCE]` the stock
  `conda/2026-10-01`/`conda/2026-10-09` NCCL build is not finding the
  libfabric/verbs plugin path; the RDMA hardware and libibverbs are
  present on the nodes. Workarounds tested on Sirius (forcing
  `NCCL_IB_HCA=mlx5_0`) did not change the selected transport.
- **The 3-iteration smoke matrix's "~35–44 TFLOPS/GPU on every machine"
  was a startup artifact, not a benchmark result.** Per-step steady state
  is 0.22 s on Polaris and 0.43 s on Aurora/Sunspot, but the 3-iter
  average was dominated by 5–27 s init/compile iterations. For
  throughput, ≥16 iters with warmup discarded is the minimum useful
  measurement.

## Aurora (12 XPU/node, PVC 64 GiB, debug/debug-scaling, acct AuroraGPT)

| Seq | Compile | Nodes | dt_mean ± std (s) | tok/s/GPU | MFU (%) | TFLOPS/GPU | peak GiB |
|-----|---------|-------|-------------------|-----------|---------|------------|----------|
| 2048 | off | 1 | 0.4296 ± 0.0018 | 4767 ± 20 | 14.99 | 44.69 | 19.68 |
| 2048 | on | 1 | 0.4051 ± 0.0023 | 5055 ± 29 | 15.90 | 47.40 | 19.68 |
| 2048 | off | 2 | 0.5457 ± 0.0023 | 3753 ± 16 | 11.80 | 35.19 | 19.38 |
| 8192 | on | 1 | 1.2897 ± 0.0119 | 6352 ± 58 | 23.83 | 71.07 | 39.22 |
| 8192 | off | 4 | 1.5562 ± 0.0118 | 5264 ± 40 | 19.75 | 58.90 | 38.69 |
| 8192 | on | 4 | 1.4511 ± 0.0096 | 5646 ± 37 | 21.18 | 63.16 | 38.69 |

(2n compiled configs still queued; 1n/4n complete)

### Aurora findings so far

- **Aurora and Sunspot agree within ~0.5% at every matched point**
  (2048/off/1n 4767 vs 4738; 2048/on/1n 5055 vs 5060; 8192/on/1n 6352
  vs 6380; 8192/off/4n 5264 vs 5292; 8192/on/4n 5646 vs 5722). Same torch
  2.16 XPU stack + same physical PVC part — the measurement is
  reproducible across two different machines.
- **A100 systems agree with each other too** (Polaris vs Sirius 1n: 9234
  vs 9227 at 2048/off; 10243 vs 10260 at 2048/on; 14461 vs 14395 at
  8192/on), again the same stack (CUDA 13 + torch 2.14).
- **The A100 vs PVC gap is large and reproducible**: per GPU, Polaris is
  ~1.9× Aurora at 2048 and ~2.3× at 8192 (14461 vs 6352 tok/s/GPU).

## Sirius (4× A100-SXM4-40GB/node, workq, acct datascience)

SSH was transiently failing (`Permission denied
(keyboard-interactive,hostbased)` from both the laptop via `ProxyJump
polaris` and from polaris itself) at sweep start; it recovered without
changes on our side. Sweep jobs 34643–34650, IB A/B jobs 34652–34656.

| Seq | Compile | Nodes | dt_mean ± std (s) | tok/s/GPU | MFU (%) | TFLOPS/GPU | peak GiB |
|-----|---------|-------|-------------------|-----------|---------|------------|----------|
| 2048 | off | 1 | 0.2220 ± 0.0005 | 9227 ± 21 | 27.73 | 86.51 | 20.98 |
| 2048 | on | 1 | 0.1996 ± 0.0003 | 10260 ± 13 | 30.83 | 96.19 | 20.98 |
| 2048 | off | 2 | 4.5045 ± 0.3982 | 458 ± 40 | 1.38 | 4.29 | 20.03 |
| 2048 | off | 2 (IB) | 4.1910 ± 0.0199 | 489 ± 2 | 1.47 | 4.58 | 20.03 |
| 2048 | on | 2 | 4.0944 ± 0.1129 | 500 ± 13 | 1.50 | 4.69 | 20.03 |
| 2048 | on | 2 (IB) | 4.8758 ± 0.6552 | 428 ± 62 | 1.29 | 4.01 | 20.03 |
| 8192 | on | 1 | 0.5691 ± 0.0014 | 14395 ± 35 | 51.62 | 161.05 | 34.12 |
| 8192 | on | 2 | 4.2123 ± 0.0249 | 1945 ± 12 | 6.97 | 21.76 | 28.47 |
| 8192 | on | 2 (IB) | 4.2197 ± 0.0661 | 1942 ± 30 | 6.96 | 21.72 | 28.47 |
| 8192 | off | 4 | 4.8084 ± 0.3232 | 1711 ± 114 | 6.13 | 19.14 | 27.78 |
| 8192 | off | 4 (IB) | 4.4460 ± 0.0245 | 1843 ± 10 | 6.61 | 20.61 | 27.78 |
| 8192 | on | 4 | 4.4767 ± 0.0087 | 1830 ± 4 | 6.56 | 20.47 | 27.78 |
| 8192 | on | 4 (IB) | 4.9844 ± 0.2241 | 1647 ± 76 | 5.90 | 18.42 | 27.78 |

`(IB)` rows set `NCCL_IB_HCA=mlx5_0` (the active mlx5 device) with
`NCCL_DEBUG=INFO`; they are identical to the default within noise.

### Sirius findings

- **1 node matches Polaris almost exactly** (2048 off: 9227 vs 9234; comp:
  10260 vs 10243) — same A100-40GB + CUDA 13/torch 2.14 stack, so the
  single-node number is solid and reproducible across two A100 systems.
- **Multi-node is broken by transport, not by the model — and it is not
  Sirius-specific.** 2 nodes drops from 9227 to 458 tok/s/GPU (20×
  slowdown); Polaris shows the same 19× collapse (9234→496). `NCCL INFO`
  shows why: `Count not open libibverbs.so` → `NET/IB : No device found.`
  → `Using network Socket` on `bond0`, i.e. every collective falls back to
  TCP over the management Ethernet. Forcing `NCCL_IB_HCA=mlx5_0` does not
  change it (A/B above); Polaris has the same `hsn0`/`ib0` interfaces and
  the same failure mode.
- The host does have usable RDMA hardware: `ibv_devinfo` lists `mlx5_0`
  (PORT_ACTIVE), `/usr/lib64/libibverbs.so` is installed, and
  `/dev/infiniband/uverbs0`/`uverbs1` exist. So the hardware/driver and
  verbs library are present; NCCL's IB/net plugin in the `conda/2026-10-09`
  CUDA-13.3 stack is what fails to use them. `[INFERENCE]` likely a missing
  or mismatched NCCL net/env plugin (`libnccl-net.so` / `libnccl-env.so`
  were also absent from the plugin path) or an RDMA-namespace/permission
  issue on compute nodes. This needs ALCF or an NCCL-aware env fix; it is
  not something the benchmark config can route around.
- Practical consequence: **Sirius multi-node results from the 2026-12-12
  smoke matrix are not meaningful throughput numbers** — they all ran over
  the same degraded socket path (and 3-iter runs wouldn't have shown it
  clearly anyway). Single-node Sirius is fine.

## Reproduce

```
cd LLM/training/ezpz/pre
ezpz submit --remote <host> -N <n> -q <queue> -A <acct> -t 00:25:00 \
  --filesystems <fs> --workdir <machine scratch dir> --job-name <job> \
  --env-setup-script <machine env script> -- \
  python3 -m ezpz.examples.fsdp_tp --model agpt-2b --seq-len <s> \
    --dataset random --train-iters 16 --batch-size 1 --tp 1 \
    --activation-checkpoint block --loss-impl compiled [--compile] \
    --outdir outputs/<job>
# collect: python3 /tmp/tpf_collect.py (reads metrics-0.jsonl per outdir)
```
