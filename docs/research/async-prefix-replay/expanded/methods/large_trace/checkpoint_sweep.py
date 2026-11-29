"""Latency frontier for exact fallback plus different predeclared histogram resolutions."""

import csv
import gzip
import hashlib
import json
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from analyze_hpc import SOURCES, N, boundaries, decision_times, read_jobs


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--panel-results", type=Path, required=True)
    args = parser.parse_args()
    hashes = json.loads((Path(__file__).parent / "source-sha256.json").read_text())
    with gzip.open(args.panel_results, "rt") as f:
        base = {(r["site"], int(r["panel"]), r["rule"]): r for r in csv.DictReader(f)}
    grids = {
        f"uniform_{c}": list(range(N // c, N + 1, N // c))
        for c in (1, 2, 4, 8, 16, 32, 64, 128)
    }
    grids["dyadic_5"] = [8, 16, 32, 64, 128]
    h = boundaries(N)
    allrows = defaultdict(list)
    for site, filename in SOURCES.items():
        path = args.data / filename
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[filename]
        arr, _, _ = read_jobs(path)
        for start in range(0, len(arr), 512):
            jobs = arr[start : start + 512]
            end = jobs[:, :, 2] - jobs[:, :1, 0]
            for rule, win in [
                ("success", jobs[:, :, 3] == 1),
                ("adverse", jobs[:, :, 3] != 1),
            ]:
                refs = [base[site, start + i, rule] for i in range(len(jobs))]
                f = np.array([int(r["fifo_s"]) for r in refs])
                e = np.array([int(r["envelope_s"]) for r in refs])
                for grid, cuts in grids.items():
                    s, _ = decision_times(end, win, h, "sparse", checkpoints=cuts)
                    s = np.minimum(s, f)
                    assert np.all(s >= e)
                    if grid == "uniform_128":
                        assert np.all(s == e)
                    if grid == "dyadic_5":
                        assert np.all(s == [int(r["sparse_fifo_s"]) for r in refs])
                    allrows[rule, grid].extend(zip(e.tolist(), s.tolist(), f.tolist()))
    receipts = []
    for (rule, grid), vals in allrows.items():
        e, s, f = np.array(vals).T
        gainable = e < f
        captured = (f[gainable] - s[gainable]) / (f[gainable] - e[gainable])
        receipts.append(
            dict(
                rule=rule,
                grid=grid,
                checkpoints=grids[grid],
                panels=len(vals),
                possible_improvement=int(gainable.sum()),
                exact_timestamp_ties=int((s == e).sum()),
                median_paired_extra_wait_s=float(np.median(s - e)),
                p90_paired_extra_wait_s=float(np.percentile(s - e, 90)),
                mean_fraction_of_possible_gain_on_gainable=float(np.mean(captured)),
                median_fraction_of_possible_gain_on_gainable=float(np.median(captured)),
            )
        )
    print(json.dumps(receipts, indent=2))


if __name__ == "__main__":
    main()
