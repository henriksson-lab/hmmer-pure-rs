#!/usr/bin/env python3
"""Summarize completed paired comparison reports as Markdown."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(paths, rounds):
    samples = defaultdict(dict)
    for path in paths:
        with path.open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                case = row["case"]
                key = (row.get("round", path.parent.name.removeprefix("round")), row["impl"])
                if row.get("status", "0") != "0" or key in samples[case]:
                    raise ValueError(f"{path}: failed or duplicate result for {case} {key}")
                samples[case][key] = (float(row["wall_seconds"]), int(row["max_rss_kb"]))
    if not samples:
        raise ValueError("No results")
    expected = {(str(i), impl) for i in range(1, rounds + 1) for impl in ("rust", "c")}
    print("| Case | Rust ms | C ms | Rust/C | Rust MiB | C MiB |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for case, rows in samples.items():
        if rows.keys() != expected:
            raise ValueError(f"{case}: expected {rounds} paired rounds")
        rust, c = [
            [median(row[i] for (_, lang), row in rows.items() if lang == impl) for i in (0, 1)]
            for impl in ("rust", "c")
        ]
        ratio = f"{rust[0] / c[0]:.2f}" if min(rust[0], c[0]) > 0 else "—"
        print(f"| `{case}` | {rust[0]*1000:.2f} | {c[0]*1000:.2f} | {ratio} "
              f"| {rust[1]/1024:.1f} | {c[1]/1024:.1f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    summarize(args.reports, args.rounds)
