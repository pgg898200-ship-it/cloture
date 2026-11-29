"""Check two-stratum hypergeometric inversion and selective disclosure risk."""
from collections import Counter
from fractions import Fraction
from math import comb
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay


def oracle_bound(n, k, observed, risk):
    # Find the smallest compatible population count. The denominator counts
    # placements of all s positive voters, dual to the library formulation.
    for s in range(n+1):
        tail = sum(comb(k,i)*comb(n-k,s-i) for i in range(max(observed,s-(n-k)), min(s,k)+1))
        if Fraction(tail, comb(n,s)) > risk:
            return s
    raise AssertionError('population of all positive voters is always compatible')


def histogram(n, risk):
    tables = replay.lower_tables(n,risk)
    hist = [Counter() for _ in range(n+1)]
    for mask in range(1 << n):
        count = mask.bit_count()
        high = max([count]+[int(tab[(mask & ((1 << k)-1)).bit_count()]) for k,tab in tables.items()])
        hist[count][high] += 1
    return hist


def check(n1,n2):
    lengths = (n1,n2)
    looks = sum(len(replay.look_sizes(n)) for n in lengths)
    risk = Fraction(1,100*max(1,looks))
    hist = [histogram(n,risk) for n in lengths]
    worst = Fraction()
    for a in range(n1+1):
        for b in range(n2+1):
            n = sum(lengths)
            # Count the probability of ever certifying the false side if the
            # scheduler exposes every favorable-to-that-side vote and no others.
            for strict in (True,False):
                quota = n//2+1 if strict else (n+1)//2
                if a+b>=quota:
                    continue
                rejects = sum(f*g for i,f in hist[0][a].items() for j,g in hist[1][b].items() if i+j>=quota)
                chance = Fraction(rejects,comb(n1,a)*comb(n2,b))
                assert chance <= Fraction(1,100)
                worst = max(worst,chance)
    return worst


def main():
    checked = 0
    for risk in (Fraction(1,200),Fraction(1,3),Fraction(1,1000)):
        for n in range(51):
            for k,tab in replay.lower_tables(n,risk).items():
                for y,value in enumerate(tab):
                    assert value == oracle_bound(n,k,y,risk), (n,k,y,risk)
                    checked += 1
    sizes = [(0,10),(7,9),(16,17),(17,18)]
    worst = [(a,b,check(a,b)) for a,b in sizes]
    assert max(x[2] for x in worst)>0
    # Check single-member and empty-stratum tie semantics through the public routine.
    for n in (1,2,8,9):
        for quota in range(n+1):
            v = np.arange(n)<quota
            order = np.arange(n,0,-1)
            receipt,result = replay.hint_decision(v,np.zeros(n,dtype=bool),order)
            if n<=8:
                assert result == (quota*2>n)
            assert 1 <= receipt <= n
    print(f'{checked} exact inversion cells match, including empty and tiny strata.')
    print('Worst-case false crossing by group sizes:', [(a,b,str(x),float(x)) for a,b,x in worst])


if __name__=='__main__':
    main()
