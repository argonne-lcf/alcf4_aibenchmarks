#!/usr/bin/env python3
"""Summarize torchtitan metrics lines from a PBS/stdout log.

Steady-state windows default to steps 2-20 (step 1 is warmup) and 15-20.
Nonpositive throughputs and >max(3-MAD, 5% of median) low outliers are
excluded from each mean, with the excluded step numbers reported. The median
throughput is reported alongside the mean because torchtitan's windowed timer
occasionally emits a single large low outlier in an otherwise stable run.
"""

import argparse
import json
import re
import statistics
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*m")
STEP = re.compile(
    r"step:\s*(\d+)\s+loss:\s*([+-]?[\d.]+)\s+grad_norm:\s*([+-]?[\d.]+)\s+"
    r"memory:\s*([+-]?[\d.]+)GiB\(([+-]?[\d.]+)%\)\s+tps:\s*([+-]?[\d,]+)\s+"
    r"tflops:\s*([+-]?[\d.]+)\s+mfu:\s*([+-]?[\d.]+)%"
)
KEYS = ("loss", "tps", "tflops", "mfu", "memory_gib", "memory_pct")


def parse(path: Path) -> dict:
    rows = []
    for line in path.read_text(errors="replace").replace("\x00", "").splitlines():
        match = STEP.search(ANSI.sub("", line))
        if match is None:
            continue
        rows.append(
            {
                "step": int(match[1]),
                "loss": float(match[2]),
                "grad_norm": float(match[3]),
                "memory_gib": float(match[4]),
                "memory_pct": float(match[5]),
                "tps": float(match[6].replace(",", "")),
                "tflops": float(match[7]),
                "mfu": float(match[8]),
            }
        )

    out = {"log": str(path), "steps": len(rows)}
    for lo, hi in ((2, 20), (15, 20), (2, len(rows)), (max(2, len(rows) - 5), len(rows))):
        vals = [row for row in rows if lo <= row["step"] <= hi]
        if not vals:
            continue
        key = f"steps_{lo}_{hi}"
        excluded = [row["step"] for row in vals if row["tps"] <= 0]
        vals = [row for row in vals if row["tps"] > 0]
        if not vals:
            continue
        # A windowed throughput timer occasionally emits a large low outlier
        # while the rest of the run is stable (seen at 422 tps amid 1,290 tps).
        # Report the median alongside the mean and exclude low outliers from
        # the mean, naming every excluded step. The 5%-of-median floor keeps a
        # constant run with one large dip from having a zero MAD threshold.
        median_tps = statistics.median(row["tps"] for row in vals)
        mad = statistics.median(abs(row["tps"] - median_tps) for row in vals)
        threshold = max(3 * 1.4826 * mad, 0.05 * median_tps)
        outlier_steps = []
        kept = []
        for row in vals:
            if median_tps - row["tps"] > threshold:
                outlier_steps.append(row["step"])
            else:
                kept.append(row)
        vals = kept
        if not vals:
            continue
        out[key] = {k: sum(row[k] for row in vals) / len(vals) for k in KEYS}
        out[key]["median_tps"] = statistics.median(row["tps"] for row in vals)
        out[key]["excluded_nonpositive_tps_steps"] = excluded
        out[key]["excluded_low_outlier_steps"] = outlier_steps
        out[key]["n"] = len(vals)
        out[key]["tps_std"] = (
            statistics.stdev(row["tps"] for row in vals) if len(vals) > 1 else 0.0
        )
    out["first"] = rows[0] if rows else None
    out["final"] = rows[-1] if rows else None
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.logs:
        print(json.dumps(parse(path), indent=2))


if __name__ == "__main__":
    main()
