"""Replay one 128-call fan-out with explicit completion gates, or simulate many using native CITE.

Obtain the Linux 0.2.0 wheel (SHA-256 c8810e13a883c884bd9484545dad7121a12311bebfd5d09f24c598620fbbbf05)
and set CLOTURE_LIB to the extracted cloture/libcloture_core.so. Point PYTHONPATH at
the python directory of each source revision. The baseline revision is b00b70aceea73bda11d213f2eb504cbb69ea7135.
Sweep: python arrival_order.py --trials 2000
Async integration: python arrival_order.py --async-replay

Sweep outcomes refer to stochastic mode certificates (deterministic lock disabled).
The async ASC-D wrapper also exposes fixed-budget decisions. Inspect its scope field.
In the gated replays all calls start. Returned counts completed tasks and samples counts
evidence observations. Neither count estimates saved API calls or production latency.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random

from cloture import AscdStopper, CiteStopper, consensus, consensus_dist

N = 128
DELTA = .05
SHIFTS = (0., .05, .10, .20, .50, 1.)
SEED = 481516


def cohort(rng, p_b=.4):
    votes = [int(rng.random() < p_b) for _ in range(N)]
    jitter = [rng.random() for _ in range(N)]
    return votes, jitter


def completion_order(votes, jitter, shift):
    return sorted(range(len(votes)), key=lambda i: jitter[i] + (1-votes[i]) * shift)


def is_b(vote):
    return 'B' if vote else 'A'


def run_native(votes, order):
    stop = CiteStopper(delta=DELTA)
    for i in order:
        dec = stop.update(votes[i])
        if dec.certified:
            assert dec.scope == 'realized_unit' and not dec.deterministic_lock
            return is_b(dec.winner)
    return 'abstain'


def sweep(trials):
    rows = {str(shift): Counter() for shift in SHIFTS}
    ordered = Counter()
    gold = Counter()
    rng = random.Random(SEED)
    for trial in range(trials):
        votes, jitter = cohort(rng)
        ordered[run_native(votes, range(N))] += 1
        tally = sum(votes)
        gold['B' if tally>N/2 else 'tie' if tally==N/2 else 'A'] += 1
        for shift in SHIFTS:
            rows[str(shift)][run_native(votes, completion_order(votes, jitter, shift))] += 1
    cutoffs = {}
    for name,stop,one in [('CITE',CiteStopper(delta=DELTA),1), ('ASC-D',AscdStopper(k=2,delta=DELTA,max_budget=N),[0,1])]:
        for count in range(1,N+1):
            d = stop.update(one)
            if d.certified:
                assert d.scope == 'realized_unit'
                cutoffs[name] = {'identical_fast_votes':count, 'binomial_failure_of_sufficient_event':math.fsum(
                    math.comb(N,b)*.4**b*.6**(N-b) for b in range(count))}
                break
    # Before C slow draws occupy the window, quick draws return and the old wrapper refills.
    # Fast calls take one time unit, slow calls ten. Nine quick returns take at most nine units.
    # No cap binds the sufficient prefix since C+8 never exceeds 128 here.
    bounded = {str(c): math.fsum(math.comb(8+a,a)*.4**9*.6**a for a in range(c)) for c in (1,4,8,16,32)}
    return {'trials':trials, 'bounded_concurrency_wrong_lower_bound':bounded,
            'native_CITE_completion_order':rows, 'native_CITE_issue_order':ordered,
            'hindsight_finite_panel':gold, 'homogeneous_thresholds':cutoffs}


async def exercise(votes, order, engine):
    n = len(votes)
    gates = [asyncio.Event() for i in votes]
    all_launched = asyncio.Event()
    started = 0
    returned = 0

    async def item(i):
        nonlocal started, returned
        started += 1
        if started == n:
            all_launched.set()
        await gates[i].wait()
        returned += 1
        return is_b(votes[i])

    if engine == 'CITE':
        call = consensus(item,max_calls=n,concurrency=n,deterministic_lock=False,delta=DELTA)
    else:
        call = consensus_dist(item,max_calls=n,concurrency=n,labels=['A','B'],delta=DELTA,
                              extract_probs=lambda a:[float(a=='A'),float(a=='B')])
    task = asyncio.create_task(call)
    await asyncio.wait_for(all_launched.wait(),2)
    for i in order:
        gates[i].set()
        # Allow each released completion to reach FIRST_COMPLETED's consumer before the next.
        for _ in range(5):
            await asyncio.sleep(0)
        if task.done():
            break
    res = await asyncio.wait_for(task,2)
    return {'winner':res.winner,'scope':res.scope,'certified':res.certified,
            'samples':res.n_samples,'returned':returned,'deterministic_lock':res.deterministic_lock,
            'first_9_evidence':res.raw_outputs[:9]}


async def actual():
    votes,jitter = cohort(random.Random(SEED))
    rows = []
    for name, sample, order in [
        ('answer-independent',votes,completion_order(votes,jitter,0)),
        ('minority-always-first',votes,completion_order(votes,jitter,1)),
        ('exact-finite-tie-block-order',[0,1]*64,list(range(1,128,2))+list(range(0,128,2))),
        ('head-straggler',[1]+[0]*70+[1]*57,list(range(1,128))+[0]),
        ('all-A',[0]*128,list(reversed(range(128))))]:
        for engine in ('CITE','ASC-D'):
            result = await exercise(sample, order, engine)
            rows.append({'fixture':name,'engine':engine,'A_count':len(sample)-sum(sample),'B_count':sum(sample),**result})
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--trials',type=int,default=1000)
    p.add_argument('--async-replay',action='store_true')
    args = p.parse_args()
    out = {'n':N,'delta':DELTA,'seed':SEED,'minority_probability':.4,'delay_unit':'uniform jitter [0,1) plus A shift',
           'native_library_sha256':hashlib.sha256(Path(os.environ['CLOTURE_LIB']).read_bytes()).hexdigest()}
    if args.async_replay:
        out['replays'] = asyncio.run(actual())
    else:
        out.update(sweep(args.trials))
    print(json.dumps(out,indent=2))
