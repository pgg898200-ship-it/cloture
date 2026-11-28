"""Replay adversarial delivery orders against two native Cloture stop rules.

Run with the patched cloture/python on PYTHONPATH and the native library from
cloture 0.2.0 available to that source tree, or point CLOTURE_LIB at its path.
"""
import asyncio
from collections import Counter
from itertools import permutations, product
import json

from cloture import AscdStopper, CiteStopper, consensus, consensus_dist


async def run(labels, arrival, mode, lock, weights=None):
    n = len(labels)
    pending = [asyncio.Event() for _ in labels]
    ack = [asyncio.Event() for _ in labels]

    async def issue(i):
        await pending[i].wait()
        return i

    def label(i):
        ack[i].set()
        return labels[i]

    def probs(i):
        v = label(i)
        return [float(v == j) for j in range(3)]

    if mode == 'label':
        task = asyncio.create_task(consensus(
            issue, extract_answer=label, extract_weight=(weights.__getitem__ if weights else None),
            concurrency=n, max_calls=n, deterministic_lock=lock))
        sequential = CiteStopper(max_budget=n if lock else None)
    else:
        task = asyncio.create_task(consensus_dist(
            issue, extract_probs=probs, k=3, concurrency=n, max_calls=n))
        sequential = AscdStopper(k=3, max_budget=n)

    for i in arrival:
        pending[i].set()
        # This keeps the intended permutation deterministic even if several completions tie.
        while not ack[i].is_set() and not task.done():
            await asyncio.sleep(0)
        if task.done():
            break
    got = await task
    assert got.n_samples == len(got.raw_outputs)
    if got.certified and got.scope == 'deterministic_budget':
        observed = Counter()
        for i in got.raw_outputs:
            observed[labels[i]] += weights[i] if weights else 1
        winner = got.winner
        others = max((observed[j] for j in range(3) if j != winner), default=0)
        assert observed[winner] > others + n - got.n_samples
        if got.raw_outputs != list(range(got.n_samples)):
            assert got.log_evidence == 0
            return 'out_of_order_lock'
        return 'prefix_lock'
    assert got.raw_outputs == list(range(got.n_samples))
    for i, answer in enumerate(labels):
        if mode == 'dist':
            decision = sequential.update([float(answer == j) for j in range(3)])
        elif weights:
            decision = sequential.update_weighted(answer, weights[i])
        else:
            decision = sequential.update(answer)
        if decision.certified:
            break
    assert (got.winner, got.n_samples, got.certified, got.log_evidence) == (
        decision.winner, decision.n_samples, decision.certified, decision.log_evidence)
    return 'statistical_cross' if got.certified else 'no_cross'


async def audit():
    counts = Counter()
    for labels in product((1,2), repeat=4):
        for arrival in permutations(range(4)):
            for mode, lock in (('label',False),('label',True),('dist',True)):
                counts[await run(labels,arrival,mode,lock)] += 1
    # Ensure measured equivalence also includes strong statistical crossings.
    for labels in ([2]*30+[1]*12,[0,1,2]*16,[0,1,2]+[2]*38):
        for arrival in (list(reversed(range(len(labels)))),list(range(len(labels)))):
            for mode,lock in (('label',False),('label',True),('dist',True)):
                counts[await run(labels,arrival,mode,lock)] += 1
            counts[await run(labels,arrival,'label',True,[0.5]*len(labels))] += 1
    assert all(counts[k] for k in ('no_cross','out_of_order_lock','statistical_cross'))
    return dict(counts)


if __name__ == '__main__':
    print(json.dumps(asyncio.run(audit()), indent=2))
