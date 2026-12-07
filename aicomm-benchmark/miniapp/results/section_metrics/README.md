# Measured miniapp communication sections

Clean runs: Tara **12031**, Sunspot **12486920**, both completed F / exit 0. Two nodes, one rank/device per node; Tara GH200 CUDA/NCCL Simple with OFI/CXI (24 logs, no Socket); Sunspot Intel PVC XPU/native XCCL. Same source and model: sequence1024, hidden1024, batch1, two proxy layers, float32, five warmups then20 timed iterations, three repetitions on one node pair per system. No PyTorch distributed DETAIL debug during timing.

| Section | Tara latency ms ± repeat SD | Tara algorithm GB/s | Sunspot latency ms ± repeat SD | Sunspot algorithm GB/s |
|---|---:|---:|---:|---:|
| Tensor parallelism | 1.842 ± 0.032 | 9.110 | 2.599 ± 0.255 | 6.456 |
| Sequence parallelism | 2.113 ± 0.032 | 15.883 | 2.455 ± 0.001 | 13.670 |
| Ulysses sequence parallelism | 0.638 ± 0.009 | 13.140 | 1.404 ± 0.249 | 5.975 |
| DP gradient sync | 9.141 ± 0.045 | 9.177 | 13.688 ± 0.165 | 6.128 |
| Data parallelism — whole proxy step | 11.574 ± 0.066 | N/A | 16.510 ± 0.203 | N/A |

## What these mean
- Section latency is the mean over 60 steps of the slowest rank's **sum of completed communication calls** for that step, not one-call latency and not sum of operation-wise maxima. Includes device completion sync; excludes preceding compute and packing. Repeat SD is sample SD of three 20-step repeat means.
- Algorithm bandwidth = actual collective logical bytes divided by the pooled section time; decimal GB/s. These are not measured physical link utilization. Normalized bus bandwidth is also in CSV: allreduce factor2(n−1)/n, gather/scatter/alltoall factor(n−1)/n. For our two-rank groups SP/Ulysses bus bandwidth is half algorithm bandwidth, TP/DP is equal.
- TP: four allreduces per two-layer step, each4MiB; total16MiB/rank.
- SP: four allgathers plus four reduce-scatters, full tensor4MiB each; total32MiB/rank.
- Ulysses: four alltoalls, input2MiB each; total8MiB/rank. This is a proxy exchange of computed QKV and inverse exchange; no attention kernel or full training semantics.
- DP: twenty4MiB allreduce buckets; total80MiB/rank. Corrected exact parameter buckets replace legacy padded traffic; not an apples-to-apples comparison with old logs.
- DP overall is a separately timed proxy step including the four GEMMs per layer, communication, allocations and instrumentation. **No meaningful communication bandwidth for this mixed step.** No backward/optimizer, so this is not a real training iteration.
- Enabled collective outputs were numerically checked in a separate untimed pass; finite retained output buffers/proxy compute checked after timed steps. This is not full-model numerical validation or per-call verification of every timed result.
- Sunspot TP and Ulysses show repeat variation (about9.8% and17.7% CV respectively). Only three repeats on one node pair each; no peak hardware or cluster-wide performance claim. Tara NCCL INIT/NET INFO logging remains enabled for transport proof.
- Production Aurora login was unreachable; measured Intel results are **Sunspot**, not Aurora production nodes.
- Debug-enabled runs12030/12486919 are superseded, excluded from this report. Early wrapper failures are preserved in shared audit evidence.

## Files
`results_summary.csv` is the concise ten-row comparison (five/system). Per-repeat CSV, metadata, raw_rank JSONL, effective environments and completed PBS evidence are under `tara/` and `sunspot/`. `PROVENANCE.json` identifies immutable clean and superseded evidence. All24 config summaries were independently recomputed from raw records;252 clean-evidence files verified by top-level SHA256SUMS.
