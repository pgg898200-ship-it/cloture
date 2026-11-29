"""Test previous-run hints as frozen task strata, with an equal-prevalence shuffle control."""
import argparse
import csv
from bisect import bisect_right
from fractions import Fraction
from functools import lru_cache
import heapq
import json
from pathlib import Path
from random import Random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from roster import _cutoff
from anytime import AnytimePlan


def look_sizes(n):
    k = 8
    result = []
    while k < n:
        result.append(k)
        k *= 2
    return result


@lru_cache(None)
def lower_tables(n, risk):
    tables = {}
    for k in look_sizes(n):
        cut = [_cutoff(n, s, k, risk) for s in range(n+1)]
        assert all(a <= b for a,b in zip(cut,cut[1:]))
        tables[k] = np.array([bisect_right(cut, y) for y in range(k+1)])
    return tables


def schedule(durations, slots):
    queue = [(float(v),r) for r,v in enumerate(durations[:slots])]
    heapq.heapify(queue)
    rank_at, times = [], []
    for rank in range(slots, len(durations)+slots):
        t, done = heapq.heappop(queue)
        rank_at.append(done)
        times.append(t)
        if rank < len(durations):
            heapq.heappush(queue, (t+durations[rank],rank))
    return rank_at, times


def hint_decision(votes, hint, arrival):
    n=len(votes)
    halves=[np.flatnonzero(hint == label) for label in (False,True)]
    spending=sum(len(look_sizes(len(h))) for h in halves)
    def side_trace(ref):
        bounds=np.zeros((2,n+1),dtype=int)
        for j,h in enumerate(halves):
            a=arrival[h[ref[h]]]
            bounds[j]=np.bincount(a, minlength=n+1).cumsum()
            for k,table in lower_tables(len(h),Fraction(1,100*max(1,spending))).items():
                ids=h[:k]
                cum=np.bincount(arrival[ids[ref[ids]]], minlength=n+1).cumsum()
                bounds[j]=np.maximum(bounds[j],table[cum])
        return bounds.sum(axis=0)
    yes, no=side_trace(votes),side_trace(~votes)
    end=np.flatnonzero((2*yes>n) | (2*no>=n))[0]
    return int(end), bool(2*yes[end]>n)


def blind_decision(votes,arrival,plan):
    n=len(votes)
    def decide(k):
        recv = arrival <= k
        y=np.cumsum(recv & votes)
        z=np.cumsum(recv & ~votes)
        if 2*y[-1]>n:return True
        if 2*z[-1]>=n:return False
        yy=y>=plan[0]
        zz=z>=plan[1]
        at=np.flatnonzero(yy|zz)
        return bool(yy[at[0]]) if len(at) else None
    lo, hi=0,n
    while hi-lo>1:
        mid=(hi+lo)//2
        if decide(mid) is None:lo=mid
        else:hi=mid
    return hi,decide(hi)


def load(path):
    with path.open() as f:rows=list(csv.DictReader(f))
    assert [int(r['instance_id']) for r in rows]==list(range(700))
    return (np.array([r['resolved']=='1' for r in rows]),
            np.array([float(r['elapsed_seconds']) for r in rows]))


def run(folder,seeds,slots):
    n=700
    plan=AnytimePlan(n,range(1,n+1))
    thresholds=np.array(plan.yes_cutoffs),np.array(plan.no_cutoffs)
    panels=[]
    for path in sorted(folder.glob('*/*.csv')):
        group=path.parent.name
        if group=='single_prompt':continue
        model=path.stem.split('-run')[0]
        hints,_=load(folder/'single_prompt'/f'{model}-run1.csv')
        votes,times=load(path)
        shuffled=hints[Random(f'hint-control/{group}/{path.stem}').sample(range(n),n)]
        truth=2*sum(votes)>n
        totals={m:dict(starts=0,seconds=0.,wrong=0) for m in ['blind','prior','shuffled']}
        for seed in range(seeds):
            order=Random(f'bounded-v1/{path.stem}/{seed}').sample(range(n),n)
            v=votes[order]; ranks,ts=schedule(times[order],slots)
            a=np.empty(n,dtype=int);a[ranks]=np.arange(1,n+1)
            for name,(end,ans) in [('blind',blind_decision(v,a,thresholds)),('prior',hint_decision(v,hints[order],a)),('shuffled',hint_decision(v,shuffled[order],a))]:
                totals[name]['starts']+=min(n,slots+end-1)
                totals[name]['seconds']+=ts[end-1]
                totals[name]['wrong']+=int(ans!=truth)
        panels.append(dict(group=group,panel=path.stem,old_pass=int(hints.sum()),new_pass=int(votes.sum()),
            agreement=float(np.mean(votes==hints)),totals=totals))
    assert len(panels)==24
    return dict(slots=slots,seeds=seeds,panels=panels,totals={m:{k:sum(p['totals'][m][k] for p in panels)
        for k in totals[m]} for m in totals})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('data',type=Path)
    p.add_argument('--seeds',type=int,default=100);p.add_argument('--slots',type=int,default=32)
    args=p.parse_args();print(json.dumps(run(args.data,args.seeds,args.slots),indent=2))
