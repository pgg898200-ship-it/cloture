"""Reproduce the fixed-roster comparison from the twelve extracted TaskFlow CSVs."""
import argparse
import csv
from heapq import heapify, heappop, heappush
import json
from pathlib import Path
from random import Random

from anytime import AnytimeAudit, AnytimePlan


def simulate(plan, order, durations, votes, slots):
    """Use one event stream for every rule, freezing each result when it first stops."""
    n = plan.n
    starts = slots
    queue = [(durations[order[r]], r) for r in range(slots)]
    heapify(queue)
    audit = AnytimeAudit(plan, order)
    returned = bytearray(n)
    prefix = prefix_yes = total_yes = arrivals = 0
    results = {}
    while queue:
        elapsed, rank = heappop(queue)
        i = order[rank]
        vote = votes[i]
        returned[rank] = True
        total_yes += vote
        arrivals += 1
        exact = "UNRESOLVED"
        if total_yes > n // 2:
            exact = "YES"
        elif arrivals - total_yes >= n - n // 2:
            exact = "NO"

        partial = audit.record(i, vote)
        if partial != "UNRESOLVED":
            results.setdefault("partial", (starts, elapsed, partial))
        if exact != "UNRESOLVED":
            results.setdefault("exact", (starts, elapsed, exact))
            results.setdefault("complete", (starts, elapsed, exact))
        while prefix < n and returned[prefix] and "complete" not in results:
            prefix_yes += votes[order[prefix]]
            prefix += 1
            if prefix_yes >= plan.yes_cutoffs[prefix - 1]:
                results["complete"] = (starts, elapsed, "YES")
            elif prefix - prefix_yes >= plan.no_cutoffs[prefix - 1]:
                results["complete"] = (starts, elapsed, "NO")
        if len(results) == 3:
            return results
        if starts < n:
            heappush(queue, (elapsed + durations[order[starts]], starts))
            starts += 1
    raise AssertionError("a complete binary roster must decide")


def replay(folder, slots, seeds):
    files = sorted(folder.glob("*.csv"))
    if len(files) != 12 or not 1 <= slots <= 700 or seeds < 1:
        raise ValueError("supply 12 extracted panels, 1..700 slots and at least one seed")
    plan = AnytimePlan(700, range(1, 701))
    totals = {name: {"starts": 0, "seconds": 0.0, "wrong": 0}
              for name in ("exact", "complete", "partial")}
    for f in files:
        with f.open() as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 700 or {row["resolved"] for row in rows} - {"0", "1"}:
            raise ValueError(f"malformed roster in {f.name}")
        votes = [row["resolved"] == "1" for row in rows]
        durations = [float(row["elapsed_seconds"]) for row in rows]
        truth = "YES" if sum(votes) > 350 else "NO"
        for seed in range(seeds):
            order = Random(f"bounded-v1/{f.stem}/{seed}").sample(range(700), 700)
            for name, (starts, elapsed, verdict) in simulate(plan, order, durations, votes, slots).items():
                total = totals[name]
                total["starts"] += starts
                total["seconds"] += elapsed
                total["wrong"] += verdict != truth
    for total in totals.values():
        total["seconds"] = round(total["seconds"], 6)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--slots", type=int, default=32)
    parser.add_argument("--seeds", type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(replay(args.folder, args.slots, args.seeds), indent=2))
