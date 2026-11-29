"""Exploratory delayed, finite-population comparison audit with fixed prior labels."""
import argparse
from math import prod
from pathlib import Path
from random import Random
import json
import numpy as np

from replay import load, schedule

STAKES = np.array([1,4,8,16,28],dtype=int)
DENOM = 32
LIMIT = 100  # One-sided e-value threshold, 1% round risk for the binary verdict.


def weights(favorable, hints, boundary):
    """Return the ingredients of (1-b)+b*A/D for each revealed-rank step."""
    n = len(hints)
    residual = favorable.astype(int) - hints
    remaining = np.arange(n,0,-1)
    prior_total = np.r_[0, np.cumsum(residual)[:-1]]
    d = np.minimum(2*remaining, remaining + boundary - hints.sum() - prior_total)
    a = (1+residual)*remaining
    impossible = (d<0) | ((d==0) & (a>0))
    # If d=a=0 the only null-supported residual is -1. Use unit growth.
    a = np.where(d==0,1,a)
    d = np.maximum(1,d)
    return a,d,impossible


def exact_at(a,d,k):
    products=[]
    for stake in STAKES:
        numer=(DENOM-stake)*d[:k]+stake*a[:k]
        products.append(prod(numer.tolist()))
    return sum(products)>=LIMIT*len(STAKES)*prod((DENOM*d[:k]).tolist())


def witness(favorable,hints,boundary,*,verify=True):
    """Return a certificate; verify=False is only a candidate screen for binary search."""
    if favorable.sum()>boundary:
        return True
    a,d,impossible = weights(favorable,hints,boundary)
    if impossible.any():
        return True
    # The float path locates promising prefixes only. On issuance check exact
    # integer evidence. If the screen misses an exact equality the rule waits.
    ratio=a/d
    acc=np.cumsum(np.log1p((STAKES[:,None]/DENOM)*(ratio-1)),axis=1)
    # A sum of products is positive. Threshold 100*5 is far inside float range.
    cross=np.flatnonzero(np.exp(np.minimum(acc,30)).sum(axis=0) >= LIMIT*len(STAKES)*(1-1e-11))
    return any(exact_at(a,d,int(k)+1) for k in cross) if verify else len(cross)>0


def decision(votes,hints,arrival):
    n=len(votes)
    def verdict(count,verify):
        mask=arrival<=count
        if witness(votes & mask,hints,n//2,verify=verify):
            return True
        if witness(~votes & mask,1-hints,(n-1)//2,verify=verify):
            return False
        return None
    lo,hi=0,n
    while hi-lo>1:
        mid=(hi+lo)//2
        if verdict(mid,False) is None:lo=mid
        else:hi=mid
    while hi<=n:
        answer=verdict(hi,True)
        if answer is not None:return hi,answer
        hi+=1
    raise AssertionError('complete receipt stream failed to resolve')


def run(root,seeds,slots):
    n=700; panels=[]
    for path in sorted(root.glob('*/*.csv')):
        group=path.parent.name
        if group=='single_prompt':continue
        model=path.stem.split('-run')[0]
        hints=load(root/'single_prompt'/f'{model}-run1.csv')[0].astype(int)
        votes,times=load(path)
        shuffled=hints[Random(f'hint-control/{group}/{path.stem}').sample(range(n),n)]
        truth=2*votes.sum()>n
        totals={m:dict(starts=0,seconds=0.,wrong=0) for m in ['residual','shuffled_residual']}
        for seed in range(seeds):
            order=Random(f'bounded-v1/{path.stem}/{seed}').sample(range(n),n)
            v=votes[order];ranks,ts=schedule(times[order],slots)
            arrival=np.empty(n,dtype=int);arrival[ranks]=np.arange(1,n+1)
            for name,h in [('residual',hints),('shuffled_residual',shuffled)]:
                k,ans=decision(v,h[order],arrival)
                totals[name]['starts']+=min(n,slots+k-1)
                totals[name]['seconds']+=ts[k-1]
                totals[name]['wrong']+=int(ans!=truth)
        panels.append(dict(group=group,panel=path.stem,totals=totals))
    assert len(panels)==24
    return dict(seeds=seeds,slots=slots,panels=panels,totals={m:{k:sum(p['totals'][m][k] for p in panels)
        for k in totals[m]} for m in totals})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('data',type=Path)
    p.add_argument('--seeds',type=int,default=100);p.add_argument('--slots',type=int,default=32)
    a=p.parse_args();print(json.dumps(run(a.data,a.seeds,a.slots),indent=2))
