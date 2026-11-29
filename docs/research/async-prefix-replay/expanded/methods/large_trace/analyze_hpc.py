"""Replay counterfactual binary stopping rules on pinned cluster job records.

Requires Python 3.10+ and numpy. From this directory:
  git clone https://github.com/DIR-LAB/deep-batch-scheduler.git /tmp/hpc-source
  git -C /tmp/hpc-source checkout cd433e3d62a01705f255bd48cb55b393862800e7
  python analyze_hpc.py --data /tmp/hpc-source/data --out results
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
from bisect import insort
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

CAPITAL = 20
N = 128
SOURCES = {
    "ANL Intrepid": "ANL-Intrepid-2009-1.swf",
    "CEA Curie": "CEA-Curie-2011-2.1-cln.swf",
    "Cornell SP2": "CTC-SP2-1996-3.1-cln.swf",
    "HPC2N Seth": "HPC2N-2002-2.2-cln.swf",
    "PIK iDataPlex": "PIK-IPLEX-2009-1.swf",
    "RIKEN RICC": "RICC-2010-2.swf",
    "SDSC Blue Horizon": "SDSC-BLUE-2000-4.2-cln.swf",
    "SDSC SP2": "SDSC-SP2-1998-4.2-cln.swf",
}
LIMIT = np.iinfo(np.int64).max


def boundaries(n):
    out, wins = [], 0
    for k in range(1, n + 1):
        while 3**wins < CAPITAL * (1 << k):
            wins += 1
        out.append(wins)
    return np.array(out, dtype=np.int64)


def read_jobs(path, offset=0, reverse_ties=False):
    counts, by_status = Counter(), Counter()
    rows, ids = [], set()
    with path.open() as src:
        for line in src:
            if line.startswith(";") or not line.strip():
                continue
            fields = line.split()
            assert len(fields) == 18, (path, fields)
            job, submit, wait, run = map(int, fields[:4])
            status = int(fields[10])
            by_status[status] += 1
            assert job not in ids, (path, job)
            ids.add(job)
            if status not in (0, 1, 5):
                counts["unknown_status"] += 1
            elif min(submit, wait, run) < 0:
                counts["missing_time"] += 1
            elif run == 0:
                counts["zero_runtime"] += 1
            else:
                start = submit + wait
                rows.append((start, job, start + run, status))
    rows.sort(key=lambda row: (row[0], -row[1]) if reverse_ties else row[:2])
    rows = rows[offset:]
    n = len(rows)
    counts.update(dict(raw=len(ids), eligible=n, tail=n % N, retained=n - n % N))
    return (
        np.array(rows[: n - n % N], dtype=np.int64).reshape(-1, N, 4),
        dict(counts),
        by_status,
    )


def classify(known, win, h):
    """Three-way decision at the instant indicated by each row's reveal mask."""
    wins = np.cumsum(known & win, axis=1)
    losses = np.cumsum(known & ~win, axis=1)
    yes = (wins >= h).any(axis=1)
    no = ((np.arange(1, len(h) + 1) - losses) < h).all(axis=1)
    assert not np.any(yes & no)
    return np.where(yes, 1, np.where(no, -1, 0))


def sparse_classify(known, win, h, checkpoints=None):
    """Tight YES/NO decision from resolved outcome counts at each checkpoint."""
    n = len(h)
    if checkpoints is None:
        checkpoints = sorted({c for c in (8, 16, 32, 64, n) if c <= n})
    points = np.asarray(checkpoints)
    wins = np.cumsum(known & win, axis=1)[:, points - 1]
    losses = np.cumsum(known & ~win, axis=1)[:, points - 1]
    prev = np.concatenate(
        [np.zeros((len(known), 1), dtype=int), losses[:, :-1]], axis=1
    )
    kink = points[None, :] - (losses - prev)
    h0 = 0
    while 3**h0 < CAPITAL:
        h0 += 1
    barriers = np.concatenate([[h0], h])
    yes = (wins >= h[points - 1]).any(axis=1)
    no = (kink - prev < barriers[kink]).all(axis=1)
    assert not np.any(yes & no)
    return np.where(yes, 1, np.where(no, -1, 0))


def decision_times(ends, win, h, method, reportable=None, checkpoints=None):
    """Search per-panel finish timestamps. Classification is monotone in the known set."""
    n = ends.shape[1]
    if reportable is None:
        reportable = np.ones_like(win)
    if method == "fifo":
        ends = np.maximum.accumulate(np.where(reportable, ends, LIMIT), axis=1)
    elif method not in ("envelope", "sparse"):
        raise ValueError(method)

    def classify_view(known, win, h):
        if method == "sparse":
            return sparse_classify(known, win, h, checkpoints)
        return classify(known, win, h)

    sorted_times = np.sort(ends, axis=1)
    rows = np.arange(len(ends))
    lo, hi = np.full(len(ends), -1), np.full(len(ends), n)
    while np.any(hi - lo > 1):
        active = hi - lo > 1
        mid = np.maximum(0, (lo + hi) // 2)
        t = sorted_times[rows, np.minimum(mid, n - 1)]
        known = (ends <= t[:, None]) & (ends < LIMIT) & reportable
        done = classify_view(known, win, h) != 0
        lo = np.where(active & ~done, mid, lo)
        hi = np.where(active & done, mid, hi)
    t = np.where(hi == n, LIMIT, sorted_times[rows, np.minimum(hi, n - 1)])
    known = (ends <= t[:, None]) & (ends < LIMIT) & reportable
    return t, classify_view(known, win, h)


def order_oracle(end, wins, h, visible):
    """Direct order-statistic derivation, with infinite times for unseen observations."""
    positives, negatives = [], []
    positive_time, negative_time = float("inf"), 0
    for k, (time, won, need, reportable) in enumerate(zip(end, wins, h, visible), 1):
        if reportable:
            insort(positives if won else negatives, time)
        if need <= len(positives):
            positive_time = min(positive_time, positives[need - 1])
        block = k - need + 1
        if block > 0:
            negative_time = max(
                negative_time,
                negatives[block - 1] if len(negatives) >= block else float("inf"),
            )
    if positive_time < float("inf"):
        return int(positive_time), 1
    if negative_time < float("inf"):
        return int(negative_time), -1
    return LIMIT, 0


def risk_comparison(start, end, win, h):
    order = np.argsort(end, axis=1, kind="stable")
    ce = np.take_along_axis(end, order, axis=1)
    cw = np.take_along_axis(win, order, axis=1)
    times, label = decision_times(ce, cw, h, "fifo")
    return times, label


def run_site(rows):
    h = boundaries(N)
    panels = []
    for beg in range(0, len(rows), 384):
        batch = rows[beg : beg + 384]
        start = batch[:, :, 0]
        end = batch[:, :, 2]
        status = batch[:, :, 3]
        offset = start[:, :1]
        end = end - offset
        start = start - offset
        for rule, win in [("success", status == 1), ("adverse", status != 1)]:
            et, el = decision_times(end, win, h, "envelope")
            ft, fl = decision_times(end, win, h, "fifo")
            arrival_t, arrival_l = risk_comparison(start, end, win, h)
            st, sl = decision_times(end, win, h, "sparse")
            assert np.all((sl == 0) | (sl == el))
            st = np.minimum(st, ft)
            assert np.all(et <= st) and np.all(st <= ft)
            assert np.all(el == fl) and np.all(et <= ft) and np.all(el != 0)
            # Scrub cancellations from the information available at every time while keeping
            # the original roster. A canceled job can then have either label forever.
            masked_t, masked_l = decision_times(end, win, h, "envelope", status != 5)
            assert np.all((masked_l == 0) | (masked_l == el))
            observed_t, observed_l = order_oracle(end[0], win[0], h, status[0] != 5)
            assert (int(masked_t[0]), int(masked_l[0])) == (observed_t, observed_l)
            for i in range(len(end)):
                # Check the first and last ten panels at every site, and each chunk end.
                if beg + i < 10 or beg + i >= len(rows) - 10 or i == len(end) - 1:
                    assert order_oracle(end[i], win[i], h, np.ones(N, bool)) == (
                        et[i],
                        el[i],
                    )
                panels.append(
                    dict(
                        panel=beg + i,
                        rule=rule,
                        outcome="YES" if el[i] == 1 else "NO",
                        wins=int(win[i].sum()),
                        fifo_s=int(ft[i]),
                        envelope_s=int(et[i]),
                        sparse_fifo_s=int(st[i]),
                        arrival_s=int(arrival_t[i]),
                        arrival_outcome="YES" if arrival_l[i] == 1 else "NO",
                        cancellation_hidden="PENDING"
                        if not masked_l[i]
                        else "YES"
                        if masked_l[i] == 1
                        else "NO",
                        last_report_s=int(end[i].max()),
                        launch_span_s=int(start[i, -1]),
                        known_at_decision=int((end[i] <= et[i]).sum()),
                        peak_running=int(
                            (
                                np.arange(1, N + 1)
                                - np.searchsorted(
                                    np.sort(end[i]), start[i], side="right"
                                )
                            ).max()
                        ),
                        tied_starts=int(N - len(np.unique(start[i]))),
                        tied_finishes=int(N - len(np.unique(end[i]))),
                    )
                )
    return panels


def summary(panels):
    if not panels:
        return dict(panels=0)
    e = np.array([p["envelope_s"] for p in panels])
    f = np.array([p["fifo_s"] for p in panels])
    gain = f - e
    sparse = np.array([p["sparse_fifo_s"] for p in panels])
    return dict(
        panels=len(panels),
        yes=sum(p["outcome"] == "YES" for p in panels),
        no=sum(p["outcome"] == "NO" for p in panels),
        arrival_disagrees=sum(p["arrival_outcome"] != p["outcome"] for p in panels),
        arrival_only_yes=sum(
            p["arrival_outcome"] == "YES" and p["outcome"] == "NO" for p in panels
        ),
        arrival_only_no=sum(
            p["arrival_outcome"] == "NO" and p["outcome"] == "YES" for p in panels
        ),
        hidden_pending=sum(p["cancellation_hidden"] == "PENDING" for p in panels),
        earlier=int((gain > 0).sum()),
        ties=int((gain == 0).sum()),
        later=int((gain < 0).sum()),
        median_envelope_s=float(np.median(e)),
        median_fifo_s=float(np.median(f)),
        median_saved_s=float(np.median(gain)),
        sparse_matches_exact=int((sparse == e).sum()),
        sparse_matches_fifo=int((sparse == f).sum()),
        median_exact_over_sparse_saved_s=float(np.median(sparse - e)),
        p90_exact_over_sparse_saved_s=float(np.percentile(sparse - e, 90)),
        median_peak_running=float(np.median([p["peak_running"] for p in panels])),
        median_paired_fifo_over_envelope=float(np.median(f / e)),
        p90_saved_s=float(np.percentile(gain, 90)),
        p95_saved_s=float(np.percentile(gain, 95)),
        panels_tied_starts=sum(bool(p["tied_starts"]) for p in panels),
        panels_tied_finishes=sum(bool(p["tied_finishes"]) for p in panels),
    )


def extract_example(rows, records, outcome):
    # Choose closest to median gain among improved panels for this named rule/outcome/site.
    elig = [
        p
        for p in records
        if p["rule"] == "success"
        and p["outcome"] == outcome
        and p["fifo_s"] > p["envelope_s"]
    ]
    if not elig:
        return None
    central = median([p["fifo_s"] - p["envelope_s"] for p in elig])
    p = min(
        elig, key=lambda r: (abs(r["fifo_s"] - r["envelope_s"] - central), r["panel"])
    )
    events = rows[p["panel"]]
    t0 = int(events[0, 0])
    return dict(
        **p,
        events=[
            [int(start) - t0, int(end) - t0, int(code == 1)]
            for start, _, end, code in events
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary_by_site, attrition, examples, allrows = {}, {}, {}, []
    hashes = json.loads(
        (Path(__file__).resolve().parent / "source-sha256.json").read_text()
    )
    for site, filename in SOURCES.items():
        path = args.data / filename
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[filename]
        jobs, counts, status = read_jobs(path)
        panels = run_site(jobs)
        for p in panels:
            p["site"] = site
        attrition[site] = dict(**counts, raw_status=dict(status))
        summary_by_site[site] = {
            key: summary([p for p in panels if p["rule"] == key])
            for key in ("success", "adverse")
        }
        examples[site] = [
            sample
            for y in ("YES", "NO")
            if (sample := extract_example(jobs, panels, y))
        ]
        allrows.extend(panels)
        print(site, counts["retained"], summary_by_site[site]["success"], flush=True)
    summary_by_site["all"] = {
        key: summary([p for p in allrows if p["rule"] == key])
        for key in ("success", "adverse")
    }
    summary_by_site["all_by_target_and_outcome"] = {
        key: {
            out: summary(
                [p for p in allrows if p["rule"] == key and p["outcome"] == out]
            )
            for out in ("YES", "NO")
        }
        for key in ("success", "adverse")
    }
    with (args.out / "panels.csv.gz").open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf8", newline="") as out:
                writer = csv.DictWriter(
                    out, fieldnames=list(allrows[0]), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(allrows)
    for name, data in [
        ("summary", summary_by_site),
        ("attrition", attrition),
        ("examples", examples),
    ]:
        (args.out / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
