"""Independently verify exact residual crossings, directions and lane accounting."""
import argparse
import csv
from heapq import heapreplace
import json
from pathlib import Path
from random import Random

import numpy as np

from residual import decision


def witness(labels, hints, capacity):
    """All-prefix integer arithmetic, including zero-probability histories."""
    if sum(labels) > capacity:
        return True
    available = capacity - sum(hints)
    den = 1
    pieces = [1]*5
    for left,(label,hint) in enumerate(zip(labels,hints)):
        remaining = len(labels) - left
        residual = label-hint
        room = remaining + available
        if room < 0 or (room == 0 and residual > -1):
            return True
        if room > 0:
            divisor = min(2*remaining,room)
            numerator = remaining*(1+residual)
            for j,b in enumerate((1,4,8,16,28)):
                pieces[j] *= (32-b)*divisor + b*numerator
            den *= 32*divisor
            if sum(pieces) >= 500*den:
                return True
        available -= residual
    return False


def at(votes, hints, ranks, receipt):
    n = len(votes)
    for sign,limit in [(True,n//2),(False,(n-1)//2)]:
        visible = [int(v==sign and r<=receipt) for v,r in zip(votes,ranks)]
        prior = [int(h==sign) for h in hints]
        if witness(visible,prior,limit):
            return sign
    return None


def load(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==700 and all(int(row['instance_id'])==i for i,row in enumerate(rows))
    return [int(r['resolved']) for r in rows], [float(r['elapsed_seconds']) for r in rows]


def verify(data,target):
    expected = json.loads(target.read_text())
    slots = expected['slots']
    checks = 0
    for panel in expected['panels']:
        condition, key = panel['group'],panel['panel']
        votes,times = load(data/condition/(key+'.csv'))
        hints,_ = load(data/'single_prompt'/(key.split('-run')[0]+'-run1.csv'))
        truth=sum(votes)>len(votes)//2
        seeded = Random(f'hint-control/{condition}/{key}')
        shuffled=[hints[i] for i in seeded.sample(range(len(hints)),len(hints))]
        totals={}
        for s in range(expected['seeds']):
            order=Random(f'bounded-v1/{key}/{s}').sample(range(len(votes)),len(votes))
            v = [votes[i] for i in order]
            clocks = [0.]*slots
            complete = []
            for rank,i in enumerate(order):
                end=clocks[0]+times[i]
                heapreplace(clocks,end)
                complete.append((end,rank))
            complete.sort()
            arrival=[0]*len(order)
            for r,(_,rank) in enumerate(complete,1):
                arrival[rank]=r
            for name,p in [('residual',hints),('shuffled_residual',shuffled)]:
                h=[p[i] for i in order]
                count, sign = decision(np.asarray(v,dtype=bool),np.asarray(h),np.asarray(arrival))
                assert at(v,h,arrival,count)==sign
                if count>1: # Replay checks only after first receipt.
                    assert at(v,h,arrival,count-1) is None
                out=totals.setdefault(name,dict(starts=0,seconds=0.,wrong=0))
                out['starts']+=min(len(order),slots+count-1)
                out['seconds']+=complete[count-1][0]
                out['wrong']+=sign!=truth
                checks+=1
        assert panel['totals']==totals, (condition,key)
    print(f'{checks} exact first-issuance checks match both published statistics on every panel.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('results',type=Path)
    a=parser.parse_args()
    verify(a.data,a.results)
