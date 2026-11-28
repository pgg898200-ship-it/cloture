"""Measure the checker on a full million-slot tied panel, five times (Python 3.10+)."""
import json
import platform
import statistics
import time

from pessimistic import BinaryCompletionBound


def run(n=1_000_000, repeats=5):
    samples = []
    for _ in range(repeats):
        rule = BinaryCompletionBound(n)
        start = time.perf_counter()
        # Ascending alternating labels keep every checkpoint below threshold.
        for i in range(n):
            rule.observe(i, i % 2)
        samples.append(time.perf_counter() - start)
        assert rule.decision().winner is None
    return dict(slots=n, seconds=samples, median_seconds=statistics.median(samples),
                timed_scope="observe only", python=platform.python_version(),
                checkpoints=len(rule.sizes), slot_payload_bytes=len(rule._votes))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
