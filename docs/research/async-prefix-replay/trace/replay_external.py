"""Replay fixed prefix witnesses using public agent records. Python standard library."""
import argparse
import csv
from collections import defaultdict
from contextlib import nullcontext
import hashlib
import heapq
import itertools
import json
from pathlib import Path
import sys
import urllib.request

SOURCES = {
    "metr": (
        "https://raw.githubusercontent.com/METR/eval-analysis-public/52cb829c7a2efb2d659285c4b1768d191d97f8d2/reports/time-horizon-1-1/data/raw/runs.jsonl",
        "609f904f4b6ae32129388da89d036e00bac511ad94223d2be1e58fc2b45b55cd",
    ),
    "search": (
        "https://huggingface.co/datasets/search-swe/trajectories/resolve/1f6142e13232a9fdcfac476b30f46b700b1dcf9a/releases/current/snapshot.json",
        "78b3e6f347c69ee360a8217af22f048f0800e30d098b8185d221a1ce1b8c7618",
    ),
}

def load_data(source, path):
    url, expected = SOURCES[source]
    if path is None:
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Input differs from pinned source")
    return data

def replay(terminals, wins):
    """Relative times in seconds, indexed by manifest order. Equal times are atomic."""
    n = len(wins)
    assert n == len(terminals)
    # Independent integer oracle. required[k] is the smallest win count that
    # makes a prefix of length k cross capital 20.
    required = [0]
    power = 1
    exponent = 0
    for k in range(1, n+1):
        while power < 20 << k:
            power *= 3
            exponent += 1
        required.append(exponent)
    by_time = sorted(range(n), key=lambda i:(terminals[i], i))
    observed = [False]*n
    arrivals = completed = arrival_wins = prefix_wins = 0
    t_arrival = t_prefix = t_envelope = None
    for t, group in itertools.groupby(by_time, key=terminals.__getitem__):
        for slot in group:
            observed[slot] = True
            arrivals += 1
            arrival_wins += wins[slot]
            if t_arrival is None and arrival_wins >= required[arrivals]:
                t_arrival = t
        while completed < n and observed[completed]:
            prefix_wins += wins[completed]
            completed += 1
            if t_prefix is None and prefix_wins >= required[completed]:
                t_prefix = t
        if t_envelope is None:
            known_wins = 0
            for i, (received, won) in enumerate(zip(observed, wins), 1):
                known_wins += received and won
                if known_wins >= required[i]:
                    t_envelope = t
                    break
    assert (t_prefix is None) == (t_envelope is None)
    assert t_prefix is None or t_envelope <= t_prefix
    return dict(n=n, wins=sum(wins), arrival_s=t_arrival, prefix_s=t_prefix, envelope_s=t_envelope,
                makespan_s=max(terminals))

def metr(data):
    groups = defaultdict(list)
    for line in data.splitlines():
        trial = json.loads(line)
        if trial["alias"] != "human":
            groups[(trial["alias"], trial["task_source"])].append(trial)
    out = []
    for (alias, suite), trials in sorted(groups.items()):
        group = dict(configuration=alias, suite=suite)
        if any(t["started_at"] is None or t["completed_at"] is None for t in trials):
            assert all(t["started_at"] is None and t["completed_at"] is None for t in trials)
            out.append(dict(**group, status="missing all times", n=len(trials), wins=sum(t["score_binarized"] for t in trials)))
            continue
        ordered = sorted(trials, key=lambda t:(t["started_at"], t["run_id"]))
        t0 = ordered[0]["started_at"]
        assert all(t["completed_at"]>t["started_at"] for t in trials)
        assert len({t["run_id"] for t in trials}) == len(trials)
        wins = [t["score_binarized"] for t in ordered]
        assert set(wins) <= {0,1}
        times = [(t["completed_at"]-t0)/1000 for t in ordered]
        out.append(dict(**group, status="timed", **replay(times, wins)))
    return out

def search(data):
    snapshot = json.loads(data)
    grouped = defaultdict(list)
    for trial in snapshot["trials"]:
        grouped[trial["entry"]].append(trial)
    out = []
    for entry, trials in sorted(grouped.items()):
        ordered = sorted(trials,key=lambda t:t["task"])
        assert len({t["task"] for t in ordered}) == len(snapshot["tasks"])
        assert all(t["valid"] and 0<=t["score"]<=100 and t["agent_seconds"]>0 for t in ordered)
        for workers in [1,8,47]:
            available = [(0,i) for i in range(workers)]
            times = []
            for t in ordered:
                start, worker = heapq.heappop(available)
                end = start + t["agent_seconds"]
                times.append(end)
                heapq.heappush(available,(end,worker))
            for grade, wins in [
                ("positive", [t["score"]>0 for t in ordered]),
                ("half", [t["score"]>=50 for t in ordered]),
                ("full", [t["score"]==100 for t in ordered]),
            ]:
                out.append(dict(configuration=entry, workers=workers, grade=grade, **replay(times,wins)))
    return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args=parser.parse_args()
    records = dict(metr=metr, search=search)[args.source](load_data(args.source, args.input))
    keys = list(dict.fromkeys(k for row in records for k in row))
    with args.output.open("w",newline="") if args.output else nullcontext(sys.stdout) as output:
        writer=csv.DictWriter(output, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

if __name__ == "__main__":
    main()
