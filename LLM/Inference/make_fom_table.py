#!/usr/bin/env python3
"""Build the README "Figure of Merit on Aurora" table from benchmark summaries.

Reads the summary CSVs written by run_fom.sh (one row per server plus an
"aggregate" row) and by the older single-node run_fom_bench.sh (one row per
run), and prints a markdown table with the README columns:

    | Number of Nodes | Tiles per Node | Input Length | Output Length | Time to Solution | FOM |

Usage:
    python make_fom_table.py results-fom
    python make_fom_table.py results-fom results-vllm-bench -c 32
    python make_fom_table.py results-vllm-bench/summary.csv --time e2el -o table.md

Arguments may be summary CSV files or directories (searched recursively for
summary*.csv). If the selected rows cover more than one concurrency level, a
"Concurrent Requests" column is added so rows are not ambiguous; pass
-c/--concurrency to select one level and get exactly the README columns.
"""

import argparse
import csv
import glob
import math
import os
import sys

# Scenario order used in the README.
SCENARIO_ORDER = {(8192, 8192): 0, (8192, 1): 1, (512, 8192): 2}


def find_summaries(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(glob.glob(os.path.join(p, "**", "summary*.csv"), recursive=True))
        elif os.path.isfile(p):
            files.append(p)
        else:
            sys.exit(f"Not found: {p}")
    return files


def load_rows(path):
    """Return one normalized row per benchmark run in a summary CSV."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if "scope" in r:
                # Multinode summary: only the aggregate row describes the run.
                if r["scope"] != "aggregate":
                    continue
                nodes = int(r["num_nodes"])
                tiles_per_node = int(r["tiles"]) // nodes
                conc = int(r["max_concurrency_per_node"]) * nodes
            else:
                nodes = 1
                tiles_per_node = int(r["tp"])
                conc = int(r["max_concurrency"])
            rows.append({
                "source": path,
                "nodes": nodes,
                "tiles_per_node": tiles_per_node,
                "input_length": int(r["input_length"]),
                "output_length": int(r["output_length"]),
                "concurrency": conc,
                "completed": int(r["completed"]),
                "failed": int(r["failed"] or 0),
                "duration_s": float(r["duration_s"]),
                "mean_e2el_s": float(r["mean_e2el_ms"]) / 1000.0,
                "fom": float(r["FOM"]),
            })
    return rows


def fmt_fom(x):
    """Format like the README: 1.36 × 10^11."""
    if x == 0 or not math.isfinite(x):
        return str(x)
    exp = math.floor(math.log10(abs(x)))
    mant = round(x / 10 ** exp, 2)
    if abs(mant) >= 10:  # rounding carried over, e.g. 9.999 -> 10.0
        mant, exp = round(mant / 10, 2), exp + 1
    return f"{mant:g} × 10^{exp}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="summary CSV files or result directories")
    ap.add_argument("-c", "--concurrency", type=int, action="append",
                    help="only include this total concurrency (repeatable)")
    ap.add_argument("--time", choices=["duration", "e2el"], default="duration",
                    help="Time to Solution: wall-clock duration of the run (default, the "
                         "time the FOM is computed over) or mean end-to-end request latency")
    ap.add_argument("--include-failed", action="store_true",
                    help="keep runs that had failed requests (dropped by default)")
    ap.add_argument("-o", "--output", help="write the table to this file instead of stdout")
    args = ap.parse_args()

    files = find_summaries(args.paths)
    if not files:
        sys.exit("No summary*.csv files found")

    rows = [r for f in files for r in load_rows(f)]
    if args.concurrency:
        rows = [r for r in rows if r["concurrency"] in args.concurrency]
    dropped = [r for r in rows if r["failed"] and not args.include_failed]
    rows = [r for r in rows if r not in dropped]
    for r in dropped:
        print(f"warning: skipping run with {r['failed']} failed requests "
              f"(in={r['input_length']} out={r['output_length']} c={r['concurrency']}, {r['source']})",
              file=sys.stderr)
    if not rows:
        sys.exit("No rows left after filtering")

    rows.sort(key=lambda r: (r["nodes"], r["concurrency"],
                             SCENARIO_ORDER.get((r["input_length"], r["output_length"]), 99),
                             r["input_length"], r["output_length"]))

    show_conc = len({r["concurrency"] for r in rows}) > 1
    header = ["Number of Nodes", "Tiles per Node"]
    if show_conc:
        header.append("Concurrent Requests")
    header += ["Input Length", "Output Length", "Time to Solution", "FOM"]

    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        tts = r["duration_s"] if args.time == "duration" else r["mean_e2el_s"]
        cells = [r["nodes"], r["tiles_per_node"]]
        if show_conc:
            cells.append(r["concurrency"])
        cells += [r["input_length"], r["output_length"], f"{tts:.3f}", fmt_fom(r["fom"])]
        lines.append("|" + "|".join(str(c) for c in cells) + "|")
    table = "\n".join(lines) + "\n"

    if args.output:
        with open(args.output, "w") as f:
            f.write(table)
        print(f"Wrote {len(rows)} rows to {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(table)


if __name__ == "__main__":
    main()
