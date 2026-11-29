"""Compare exact snapshot queries on identical synthetic panels. Requires NumPy.

Run: python scale_bench.py --output scale_results.json
The rows represent logical slots in one process. They do not simulate model
execution, networks, persistence or the quality of answers.
"""
import argparse
import gc
import hashlib
import itertools
import json
import os
import platform
import random
import statistics
import sys
import time
from collections import Counter
from heapq import heapify, heapreplace, nlargest
from pathlib import Path

import numpy as np

from panelcert import Panel


# (name, slots, domains, candidates, fault budget, local rival set)
CASES = [
    ("enumeration-check", 192, 8, 5, 3, False),
    ("four-choices", 100_000, 128, 4, 1, False),
    ("many-dense-choices", 200_000, 256, 64, 8, False),
    ("many-local-choices", 131_072, 2_048, 2_048, 8, True),
    ("large-fault-budget", 65_536, 1_024, 512, 512, True),
    ("million-slots", 1_000_000, 2_048, 8, 8, False),
    ("large-certified-margin", 65_536, 1_024, 512, 128, True),
]


def prepared_data(case, seed):
    _, n, d, c, f, local = case
    rng = np.random.default_rng(seed)
    names = [f"c{i:05}" for i in range(c)]
    domains = [f"d{i:05}" for i in range(d)]
    domain_idx = np.arange(n) % d
    if local:
        choice = 1 + (3 * domain_idx + rng.integers(0, 3, n)) % (c - 1)
    else:
        choice = rng.integers(1, c, n)
    choice[rng.random(n) < 0.42] = 0
    choice[rng.random(n) < 0.07] = -1

    slots = [str(i) for i in range(n)]
    roster = dict(zip(slots, (domains[i] for i in domain_idx)))
    clock = time.perf_counter_ns
    start = clock()
    panel = Panel(roster, names)
    made_panel = clock()
    for voter, value in zip(slots, choice):
        if value >= 0:
            panel.record(voter, names[value])
    ingested = clock()

    observed = choice >= 0
    pending = n - int(observed.sum())
    # Prepare both reference histograms independently from the same choices.
    matrix = np.bincount(choice[observed] * d + domain_idx[observed],
                         minlength=c*d).reshape(c, d)
    by_domain = matrix.sum(axis=0)
    by_candidate = matrix.sum(axis=1)
    dense_ready = clock()
    sparse = [{j: int(row[j]) for j in np.flatnonzero(row)} for row in matrix]
    totals = by_candidate.tolist()
    domain_totals = by_domain.tolist()
    sparse_ready = clock()
    return (panel, names, domains, f, sparse, totals, domain_totals, pending,
            matrix, by_domain, by_candidate,
            {"panel_constructor_ns": made_panel-start, "panel_record_loop_ns": ingested-made_panel,
             "dense_batch_histogram_ns": dense_ready-ingested,
             "sparse_conversion_from_dense_ns": sparse_ready-dense_ready})


def direct_python(names, domains, f, sparse, totals, nd, pending, enumerate_sets=False):
    l = max(range(len(names)), key=totals.__getitem__)
    base = [n + sparse[l].get(d, 0) for d, n in enumerate(nd)]
    bounds = []
    for r, name in enumerate(names):
        if r == l:
            continue
        get = sparse[r].get
        costs = [v - get(d, 0) for d, v in enumerate(base)]
        if enumerate_sets:
            # Costs are nonnegative, so maximizing over exact-size f includes
            # the at-most-f optimum. All domain subsets of that size are visited.
            loss = max(map(sum, itertools.combinations(costs, f)), default=0)
        else:
            loss = sum(nlargest(f, costs))
        bounds.append((name, totals[l] - totals[r] - pending - loss))
    rival, margin = min(bounds, key=lambda row: row[1])
    get = sparse[names.index(rival)].get
    costs = [v - get(i, 0) for i, v in enumerate(base)]
    worst = nlargest(f, (i for i, x in enumerate(costs) if x > 0),
                     key=lambda i: (costs[i], i))
    return names[l], rival, margin, tuple(bounds), tuple(domains[i] for i in worst)


def sorted_threshold(names, domains, f, sparse, totals, nd, pending):
    """A sparse exact baseline. Stop scanning once no outsider can enter.

    Different rivals share the domain ordering. A rival absent from the first
    f domains leaves the leader-only top-f loss unchanged.
    """
    l = max(range(len(names)), key=totals.__getitem__)
    base = [n + sparse[l].get(d, 0) for d, n in enumerate(nd)]
    order = sorted(range(len(nd)), key=base.__getitem__, reverse=True)
    head, tail = order[:f], order[f:]
    selected = set(head)
    default_loss = sum(base[d] for d in head)
    bounds = []
    for r, name in enumerate(names):
        if r == l:
            continue
        row = sparse[r]
        loss = default_loss
        if not selected.isdisjoint(row):
            heap = [base[d] - row.get(d, 0) for d in head]
            heapify(heap)
            for d in tail:
                if base[d] <= heap[0]:
                    break
                change = base[d] - row.get(d, 0)
                if change > heap[0]:
                    heapreplace(heap, change)
            loss = sum(heap)
        bounds.append((name, totals[l] - totals[r] - pending - loss))
    rival, margin = min(bounds, key=lambda item: item[1])
    get = sparse[names.index(rival)].get
    costs = [v - get(i, 0) for i, v in enumerate(base)]
    worst = nlargest(f, (i for i, x in enumerate(costs) if x > 0),
                     key=lambda i: (costs[i], i))
    return names[l], rival, margin, tuple(bounds), tuple(domains[i] for i in worst)


def direct_numpy(names, domains, f, matrix, nd, totals, pending):
    l = int(totals.argmax())
    c, d = matrix.shape
    base = nd + matrix[l]
    gaps = totals[l] - totals - pending
    chunk = max(1, (1 << 19) // d)  # bound transient work arrays
    if f > 0:
        for first in range(0, c, chunk):
            stop = min(c, first + chunk)
            losses = base - matrix[first:stop]
            losses.partition(d - f, axis=1)
            gaps[first:stop] -= losses[:, d-f:].sum(axis=1)
    gaps[l] = np.iinfo(gaps.dtype).max
    r = int(gaps.argmin())
    costs = base - matrix[r]
    # Obtain the same f witness domains, breaking ties by decreasing domain ID.
    worst = np.lexsort((-np.arange(d), -costs))[:f]
    bounds = tuple((name, int(gaps[i])) for i, name in enumerate(names) if i != l)
    return (names[l], names[r], int(gaps[r]), bounds,
            tuple(domains[i] for i in worst if costs[i] > 0))


def run_case(case, seed, reps):
    name, n, d, c, f, local = case
    (panel, names, domains, f, sparse, totals, nd, pending,
     matrix, nd_np, totals_np, prep) = prepared_data(case, seed)
    def kernel():
        q = panel.certify(f)
        assert q.winner == (q.leader if q.margin > 0 else None)
        return q.leader, q.rival, q.margin, q.bounds, q.domains
    methods = {
        "panel": kernel,
        "direct_python": lambda: direct_python(names, domains, f, sparse, totals, nd, pending),
        "sorted_threshold": lambda: sorted_threshold(names, domains, f, sparse, totals, nd, pending),
        "direct_numpy": lambda: direct_numpy(names, domains, f, matrix, nd_np, totals_np, pending),
    }
    if name == "enumeration-check":
        methods["subset_enumeration"] = lambda: direct_python(
            names, domains, f, sparse, totals, nd, pending, enumerate_sets=True)
    for calc in methods.values():
        calc()  # untimed warmup
    # Independent order in each block limits systematic ordering effects.
    order_rng = random.Random(seed)
    timings = {key: [] for key in methods}
    expected = methods["direct_python"]()
    for _ in range(reps):
        shuffled = list(methods)
        order_rng.shuffle(shuffled)
        for key in shuffled:
            before = time.perf_counter_ns()
            result = methods[key]()
            elapsed = time.perf_counter_ns() - before
            if result != expected:
                raise AssertionError(f"mismatch {name} {key}")
            timings[key].append(elapsed)
    return {
        "case": name, "slots": n, "domains": d, "candidates": c, "f": f,
        "observed": n - pending, "occupied_cells": sum(map(len, sparse)),
        "local_rivals": local, "leader": expected[0], "rival": expected[1],
        "worst_margin": expected[2], "queries_verified": reps * len(methods),
        "setup_ns": prep, "dense_histogram_bytes": matrix.nbytes,
        "query_ns": timings, "median_query_ns": {k: statistics.median(v) for k,v in timings.items()},
    }


def metadata():
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "unknown") if sys.platform.startswith("linux") else platform.processor()
    return {"cpu": cpu, "platform": platform.platform(), "python": sys.version, "numpy": np.__version__,
            "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "panel_sha256": hashlib.sha256(Path(__file__).with_name("panelcert.py").read_bytes()).hexdigest(),
            "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="scale_results.json")
    parser.add_argument("--reps", type=int, default=9)
    parser.add_argument("--seed", type=int, default=29471)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("at least one repetition is required")
    output = {
        "environment": metadata(), "seed": args.seed, "reps": args.reps,
        "method": "One warmed in-process snapshot per case. All report full rival bounds and one witness. "
                  "Randomized method order in each rep. Exact results checked after timing. "
                  "7% expected pending; leading label chosen with 42% probability; remaining choices "
                  "either global uniform or uniform among three labels tied to domain index. "
                  "Input generation excluded. Results do not measure latency of a distributed system.",
        "cases": [],
    }
    for i, case in enumerate(CASES):
        row = run_case(case, args.seed + i, args.reps)
        output["cases"].append(row)
        print(case[0], row["median_query_ns"], flush=True)
        gc.collect()
    Path(args.output).write_text(json.dumps(output, indent=2)+"\n")
