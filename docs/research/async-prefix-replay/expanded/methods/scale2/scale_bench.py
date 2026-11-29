"""Time decision maintenance in one fresh process per method/trial (Linux)."""
import argparse
from collections import Counter
from math import gcd
import json
import os
import platform
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time


class Buffered:
    """Contiguous launch-prefix monitor with an all-win suffix futility check."""
    def __init__(self, size, threshold):
        from engine.gate import _barrier_steps, _initial_exponent

        self.size = size
        self.target = _initial_exponent(threshold)
        self.steps = bytearray(_barrier_steps(size, threshold))
        self.final_barrier = self.target + self.steps.count(1)
        self.slots = bytearray(size)
        self.next_slot = self.wins = self.surplus = 0
        self.status = "WAIT" if size >= self.final_barrier else "NO"

    def observe(self, slot, won):
        self.slots[slot] = 1 + won
        while self.next_slot < self.size and self.slots[self.next_slot]:
            w = self.slots[self.next_slot] - 1
            self.wins += w
            self.surplus += w - self.steps[self.next_slot]
            self.next_slot += 1
            if self.surplus >= self.target:
                self.status = "YES"
        if self.status == "WAIT" and self.wins + self.size - self.next_slot < self.final_barrier:
            self.status = "NO"
        return self.status

    def buffer_bytes(self):
        return len(self.slots) + len(self.steps)


class SparseBuffered:
    """A contiguous-prefix competitor with sparse buffering and lazy boundary evaluation."""
    def __init__(self, size, threshold):
        from scale2.sparse_gate import _Barrier

        self.h = _Barrier(threshold)
        self.final = self.h(size)
        self.size = size
        self.seen = {}
        self.next = self.wins = 0
        self.status = "NO" if size < self.final else "WAIT"

    def observe(self, slot, won):
        old = self.seen.get(slot)
        if old is not None and old is not won:
            raise ValueError("conflicting terminal outcomes")
        self.seen[slot] = won
        while self.next in self.seen:
            self.wins += self.seen[self.next]
            self.next += 1
            if self.wins >= self.h(self.next):
                self.status = "YES"
        if self.status == "WAIT" and self.wins + self.size - self.next < self.final:
            self.status = "NO"
        return self.status

    def buffer_bytes(self):
        return None


class Scan:
    """Direct exact counter scan, with early exit when both walks crossed."""
    def __init__(self, size, threshold):
        from engine.gate import _barrier_steps, _initial_exponent

        self.target = _initial_exponent(threshold)
        self.steps = bytearray(_barrier_steps(size, threshold))
        self.slots = bytearray(size)

    def observe(self, slot, won):
        self.slots[slot] = 1 + won
        lower = upper = 0
        possible = False
        for x, step in zip(self.slots, self.steps):
            lower += (x == 2) - step
            if lower >= self.target:
                return "YES"
            upper += (x != 1) - step
            possible |= upper >= self.target
        return "WAIT" if possible else "NO"

    def buffer_bytes(self):
        return len(self.slots) + len(self.steps)


def run(method, n, updates):
    # Fixed permutation (no repeated IDs). The first, middle and last events are
    # not special in the monitor. The arithmetic pattern need not resemble traffic.
    step = 2654435761 % n
    while gcd(step, n) != 1:
        step += 1
    start = process_time()
    wall = perf_counter()
    if method == "packed":
        from scale2.dual_gate import DualGate
        gate = DualGate(n)
        observe = gate.observe
        payload = gate.buffer_bytes()
    elif method == "sparse":
        from scale2.sparse_gate import SparseGate
        gate = SparseGate(n)
        observe = gate.observe
        payload = None  # Python objects: report measured whole-process RSS instead.
    elif method == "dense":
        from dual.gate import DualGate
        gate = DualGate(n)
        names = {True: "YES", False: "NO", None: "WAIT"}
        def observe(i, w):
            return names[gate.observe(i, w)]
        arrays = [a for t in (gate._lower, gate._upper) for a in (t.total, t.best)]
        payload = sum(a.itemsize * len(a) for a in arrays) + len(gate._steps) + len(gate._outcomes)
    else:
        gate = {"buffered": Buffered, "sparse_buffered": SparseBuffered, "scan": Scan}[method](n, 20)
        observe = gate.observe
        payload = gate.buffer_bytes()
    init_wall = perf_counter() - wall
    init_cpu = process_time() - start
    wall = perf_counter()
    start = process_time()
    count = Counter()
    for j in range(updates):
        i = (n // 3 + j * step) % n
        count[observe(i, bool(i & 1))] += 1
    run_cpu = process_time() - start
    run_wall = perf_counter() - wall
    return dict(method=method, roster_size=n, reports=updates, buffer_bytes=payload,
                maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                init_wall_s=init_wall, init_cpu_s=init_cpu, report_wall_s=run_wall,
                report_cpu_s=run_cpu, reports_per_wall_s=updates / run_wall, states=count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", choices=["dense", "packed", "buffered", "scan", "sparse", "sparse_buffered"])
    p.add_argument("--size", type=int, default=10_000_000)
    p.add_argument("--reports", type=int, default=100_000)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--scan-reports", type=int, default=3)
    p.add_argument("--out", type=Path)
    p.add_argument("--methods", nargs="+", default=["packed", "buffered", "sparse", "scan"])
    p.add_argument("--dense-size", type=int, default=1_000_000)
    opts = p.parse_args()
    if opts.worker:
        print(json.dumps(run(opts.worker, opts.size, min(opts.reports, opts.size))))
        return
    result = {"platform": platform.platform(), "python": sys.version, "trials": []}
    if hasattr(os, "sched_getaffinity"):
        result["cpus_visible"] = len(os.sched_getaffinity(0))
    for _ in range(opts.trials):
        for method in opts.methods:
            reports = opts.scan_reports if method == "scan" else opts.reports
            cmd = [sys.executable, "-m", "scale2.scale_bench", "--worker", method,
                   "--size", str(opts.dense_size if method == "dense" else opts.size),
                   "--reports", str(reports)]
            row = json.loads(subprocess.check_output(cmd))
            result["trials"].append(row)
            print(json.dumps(row), flush=True)
            if opts.out:
                opts.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
