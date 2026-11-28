"""Reproduce label-dependent completion bias using the Cloture native wheel.

Install cloture==0.2.0 and run python evidence/audit_cloture.py. To test a
patched wrapper, put its python/ first on PYTHONPATH and point CLOTURE_LIB at
the stock wheel's libcloture_core.so. Only the async wrapper changes.
"""
import asyncio
from collections import Counter
from decimal import Decimal, localcontext
import hashlib
from importlib.metadata import version
import inspect
import json
import math
from pathlib import Path
import random

from cloture import CiteStopper, consensus


async def trial(seed):
    rng = random.Random(seed)
    labels = ["B" if rng.random() < 0.4 else "A" for _ in range(128)]
    release_majority = asyncio.Event()

    async def sample(index):
        if labels[index] == "A":
            await release_majority.wait()
        return labels[index]

    task = asyncio.create_task(consensus(
        sample, delta=0.05, max_calls=128, concurrency=128, deterministic_lock=False,
    ))
    # Allow all fast-B calls and the stock reducer to run; then unblock every A.
    for _ in range(8):
        await asyncio.sleep(0)
    release_majority.set()
    result = await task
    return result.winner or "abstain", result.n_samples


async def main():
    stopper = CiteStopper(delta=0.05)
    for n in range(1, 129):
        decision = stopper.update(1)
        if decision.certified:
            break
    assert decision.certified
    with localcontext() as ctx:
        ctx.prec = 80
        p = Decimal(2) / 5
        tail = sum(Decimal(math.comb(128, k)) * p**k * (1 - p)**(128-k) for k in range(n))
    counts = Counter()
    stop_counts = Counter()
    for seed in range(200):
        answer, steps = await trial(seed)
        counts[answer] += 1
        stop_counts[steps] += 1
    wrapper = Path(inspect.getsourcefile(consensus))
    print(json.dumps({
        "distribution_version": version("cloture"),
        "wrapper_sha256": hashlib.sha256(wrapper.read_bytes()).hexdigest(),
        "launches": 128, "delta": 0.05, "seeds": list(range(200)),
        "unanimous_certificate_n": n, "threshold": math.exp(decision.log_threshold),
        "unanimous_evidence": math.exp(decision.log_evidence),
        "probability_fewer_than_n_fast_votes": str(tail),
        "outcomes": counts, "steps": dict(sorted(stop_counts.items())),
    }, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
