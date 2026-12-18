#!/usr/bin/env python3
"""Collect steady-state throughput from ezpz fsdp_tp metric JSONLs.

Reads rank-0 ``metrics-0.jsonl`` under an ``--outdir`` tree produced by
``ezpz.examples.fsdp_tp`` and prints mean/std over iterations >= 3
(compile/warmup iterations 1-2 discarded) for dt, tokens/s/GPU, MFU and
peak reserved memory. Intended for A/B runs launched via ``ezpz submit``.
"""

import argparse
import glob
import json
import os
import re
import statistics


def iter_metrics(outdir: str):
    """Yield (iteration, metrics) for rank-0 metric JSONLs in an outdir tree."""
    pattern = os.path.join(outdir, "ezpz.examples.fsdp_tp", "*", "metrics-0.jsonl")
    for path in sorted(glob.glob(pattern)):
        with open(path) as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                metrics = row.get("metrics", row)
                yield metrics.get("train/iter"), metrics


def summarize(name: str, nodes: int, seq: int, compile_: str, outdir: str) -> str:
    dts, tps, mfu, tflops, mem = [], [], [], [], []
    for it, m in iter_metrics(outdir):
        if it is None or it < 3:
            continue
        if "train/dt" in m:
            dts.append(float(m["train/dt"]))
        if "train/tps_per_gpu" in m:
            tps.append(float(m["train/tps_per_gpu"]))
        if "train/mfu" in m:
            mfu.append(float(m["train/mfu"]))
        if "train/tflops" in m:
            tflops.append(float(m["train/tflops"]))
        if "train/mem_peak_reserved" in m:
            mem.append(float(m["train/mem_peak_reserved"]))
    if not dts:
        return f"{name}\tNO METRICS"
    std = lambda xs: statistics.stdev(xs) if len(xs) > 1 else 0.0  # noqa: E731
    return (
        f"{name}\t{nodes}\t{seq}\t{compile_}\t{statistics.mean(dts):.4f}\t"
        f"{std(dts):.4f}\t{statistics.mean(tps):.1f}\t{std(tps):.1f}\t"
        f"{statistics.mean(mfu):.2f}\t{statistics.mean(tflops):.2f}\t{max(mem):.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="directory containing per-config outdirs")
    parser.add_argument("prefix", help="config prefix, e.g. 's-' or 'ezpz-tpf-s-'")
    parser.add_argument(
        "--pattern",
        default=r"(\d+)-(comp|nocomp)-(\d+)n",
        help="regex applied after the prefix; groups: seq, compile, nodes",
    )
    args = parser.parse_args()
    print(
        "config\tnodes\tseq\tcompile\tdt_mean\tdt_std\t"
        "tps_gpu_mean\ttps_gpu_std\tmfu_mean\ttflops_mean\tpeak_mem_gib"
    )
    for outdir in sorted(glob.glob(os.path.join(args.base, args.prefix + "*"))):
        name = os.path.basename(outdir)
        match = re.match(re.escape(args.prefix) + args.pattern, name)
        if not match:
            continue
        seq, compile_, nodes = match.group(1), match.group(2), int(match.group(3))
        print(summarize(name, nodes, seq, compile_, outdir))


if __name__ == "__main__":
    main()
