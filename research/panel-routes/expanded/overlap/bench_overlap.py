"""Compare two exact two-event kernels on the same warmed registry and snapshot."""
from itertools import combinations
import json
import os
import platform
from random import Random
from statistics import median
from time import perf_counter, process_time

from overlap import Registry


def baseline(faults, leader, nonrival, prune):
    rows = []
    for name, mask in faults.items():
        a, n = mask & leader, mask & nonrival
        rows.append((a.bit_count() + n.bit_count(), name, a, n))
    rows.sort(reverse=True)
    if len(rows) < 2:
        return (rows[0][0], (rows[0][1],)) if rows else (0, ())
    ceiling = rows[0][0] + rows[1][0]
    best, witness = rows[0][0], (rows[0][1],)
    if prune:
        for i, left in enumerate(rows[:-1]):
            if left[0] + rows[i + 1][0] <= best:
                break
            for j in range(i + 1, len(rows)):
                right = rows[j]
                if left[0] + right[0] <= best:
                    break
                loss = (left[2] | right[2]).bit_count() + (left[3] | right[3]).bit_count()
                if loss > best:
                    best, witness = loss, (left[1], right[1])
    else:
        for left, right in combinations(rows, 2):
            loss = (left[2] | right[2]).bit_count() + (left[3] | right[3]).bit_count()
            if loss > best:
                best, witness = loss, (left[1], right[1])
            if best == ceiling:
                break
    return best, witness


def baseline_query(snapshot, prune):
    leader = max(snapshot._counts, key=snapshot._counts.__getitem__)
    result = []
    for rival in snapshot._counts:
        if rival == leader:
            continue
        loss, witness = baseline(snapshot._registry._faults, snapshot._masks[leader],
                                 snapshot._resolved ^ snapshot._masks[rival], prune)
        result.append((rival, snapshot._counts[leader] - snapshot._counts[rival]
                       - snapshot.pending - loss, witness))
    return result


def workload(case, n, d):
    rng = Random(6127)
    voters = list(map(str, range(n)))
    answers = tuple('ABCDEF')
    faults = {f'd{j}': [] for j in range(d)}
    if case == 'three_partition_layers':
        width = d // 3
        for v in voters:
            for layer in range(3):
                faults[f'd{width*layer+rng.randrange(width)}'].append(v)
    elif case == 'few_large_sets':
        for v in voters:
            for j in range(4):
                if rng.random() < .28:
                    faults[f'd{j}'].append(v)
            faults[f'd{rng.randrange(4, d)}'].append(v)
    elif case in ('shared_core', 'near_shared_core'):
        core = voters[:n//8]
        for name, members in faults.items():
            if case == 'shared_core' or name != 'd0':
                members.extend(core)
        for v in voters[n//8:]:
            faults[f'd{rng.randrange(d)}'].append(v)
    else:
        raise ValueError(case)
    reports = [(v, rng.choice('AAAAAABCDEF')) for v in voters if rng.random() > .09]
    return Registry(voters, answers, faults).snapshot(reports)


def run():
    out = []
    for case in ('three_partition_layers', 'few_large_sets', 'shared_core', 'near_shared_core'):
        n, d = 8192, 96
        start = perf_counter()
        s = workload(case, n, d)
        setup = perf_counter() - start
        def pruned():
            return [(b.rival, b.margin, b.faults) for b in s.certify(2).bounds]
        methods = (pruned, lambda: baseline_query(s, True), lambda: baseline_query(s, False))
        results = [method() for method in methods]
        assert all([(r, m) for r, m, _ in rows] ==
                   [(r, m) for r, m, _ in results[0]] for rows in results)
        timings = [[], [], []]
        elapsed = [[], [], []]
        for k in range(12):
            for step in range(len(methods)):
                j = (step + k) % len(methods)
                start, wall = process_time(), perf_counter()
                methods[j]()
                timings[j].append((process_time() - start) * 1000)
                elapsed[j].append((perf_counter() - wall) * 1000)
        labels = ('certificate', 'bounded_direct_union', 'direct_union')
        out.append(dict(workload=case, voters=n, registry_sets=d, answers=6, budget=2,
                        setup_and_generation_wall_ms=round(setup*1000, 3), trials=12,
                        median_cpu_ms={lab: round(median(ts), 3) for lab, ts in zip(labels, timings)},
                        median_wall_ms={lab: round(median(ts), 3) for lab, ts in zip(labels, elapsed)},
                        cpu_trials_ms={lab: [round(t, 3) for t in ts] for lab, ts in zip(labels, timings)}))
    return dict(python=platform.python_version(), machine=platform.machine(),
                system=platform.system(), cpu_affinity_count=len(os.sched_getaffinity(0))
                if hasattr(os, 'sched_getaffinity') else None, results=out)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
