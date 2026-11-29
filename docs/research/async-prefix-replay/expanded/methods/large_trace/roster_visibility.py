"""Compare homogeneous release policies: fixed roster in advance vs known only at its final launch."""

import csv
import gzip
import json
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import numpy as np


def summarize(rows, roster_known_late):
    last_start = (
        np.array([int(r["launch_span_s"]) for r in rows]) if roster_known_late else 0
    )
    fifo, sparse, exact = [
        np.maximum(last_start, [int(r[key]) for r in rows])
        for key in ("fifo_s", "sparse_fifo_s", "envelope_s")
    ]
    return dict(
        panels=len(fifo),
        strict_exact_before_fifo=int((exact < fifo).sum()),
        median_paired_gain_over_fifo_s=float(median(fifo - exact)),
        p90_paired_gain_over_fifo_s=float(np.percentile(fifo - exact, 90)),
        strict_exact_before_sparse=int((exact < sparse).sum()),
        median_paired_gain_over_sparse_s=float(median(sparse - exact)),
        p90_paired_gain_over_sparse_s=float(np.percentile(sparse - exact, 90)),
        mean_peak_running_jobs=float(np.mean([int(r["peak_running"]) for r in rows])),
        median_peak_running_jobs=float(median(int(r["peak_running"]) for r in rows)),
        panels_with_overlap=sum(int(r["peak_running"]) > 1 for r in rows),
        exact_before_last_start=sum(
            int(r["envelope_s"]) < int(r["launch_span_s"]) for r in rows
        ),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    with gzip.open(args.input, "rt") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for mode in ("success", "adverse"):
        use = [r for r in rows if r["rule"] == mode]
        out[mode] = {}
        for site in ["all"] + sorted({r["site"] for r in use}):
            site_rows = use if site == "all" else [r for r in use if r["site"] == site]
            out[mode][site] = {
                "preassigned": summarize(site_rows, False),
                "last_start": summarize(site_rows, True),
            }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
