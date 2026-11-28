"""Common ballots, timestamps, bet mixture and checkpoints for every comparator.

All 128 calls launch together. Times are synthetic, in arbitrary units. A finish
after the deadline counts as unreported. p50 values include only reported runs.
"""
from collections import Counter
import json
from random import Random
from statistics import median
from functools import lru_cache

from pessimistic import BinaryCompletionBound


def report(results):
    received = [(y, t) for y, t in results if y is not None]
    return dict(reports=len(received), zeros=sum(y == 0 for y, _ in received),
                median_report_time=round(median(t for _, t in received), 4) if received else None)


@lru_cache
def every_limit(n):
    full = BinaryCompletionBound(n, checkpoints=range(1,n+1))
    return (None, *full._limits)


def replay(votes, times):
    rule = BinaryCompletionBound(len(votes))
    sizes = set(rule.sizes)
    limits = dict(zip(rule.sizes, rule._limits))
    n = len(votes)
    results = dict.fromkeys(["ordered", "ordered_every", "bounds", "finite"], (None, None))
    ordered_ones = 0
    latest = 0
    for i, (y, t) in enumerate(zip(votes, times), 1):
        latest = max(latest, t)
        ordered_ones += y
        if latest <= 1 and results["ordered_every"][0] is None:
            for label, s in ((1, ordered_ones), (0, i - ordered_ones)):
                if s >= every_limit(n)[i]:
                    results["ordered_every"] = (label, latest)
        if i in sizes and latest <= 1 and results["ordered"][0] is None:
            for label, s in ((1, ordered_ones), (0, i - ordered_ones)):
                if s >= limits[i]:
                    results["ordered"] = (label, latest)
    counts = Counter()
    for i in sorted(range(n), key=times.__getitem__):
        t = times[i]
        if t > 1:
            break
        y = votes[i]
        receipt = rule.observe(i, y)
        if results["bounds"][0] is None and receipt.winner is not None:
            results["bounds"] = (receipt.winner, t)
        counts[y] += 1
        if results["finite"][0] is None and 2*counts[y] > n:
            results["finite"] = (y, t)
    return results


def run(trials=1000):
    scenarios = ("independent", "first_index_late", "minority_faster", "in_order")
    db = {}
    for p in (0.6, 0.85):
        rng = Random(90803)
        records = {s: {k: [] for k in ("ordered","ordered_every","bounds","finite")} for s in scenarios}
        for _ in range(trials):
            votes = [int(rng.random() < p) for _ in range(128)]
            jitter = [rng.random() for _ in votes]
            for scenario, times in zip(scenarios, (jitter, [2.0] + jitter[1:],
                        [t + 0.2*y for t,y in zip(jitter,votes)],
                        [(i+1)/len(votes) for i in range(len(votes))])):
                for k, r in replay(votes,times).items():
                    records[scenario][k].append(r)
        db[str(p)] = {s:{k: report(v) for k,v in a.items()} for s,a in records.items()}
    return dict(seed=90803, trials_per_cell=trials, budget=128, delta=.05, deadline=1, simulations=db)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
