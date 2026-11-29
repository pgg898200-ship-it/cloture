"""Independent exact checks of the ranked residual test and erasure monotonicity."""
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import residual


def oracle(yes,hints,boundary,threshold):
    n=len(yes)
    if sum(yes)>boundary:
        return True
    wealth=[Fraction(1)]*5
    stakes=[Fraction(x,32) for x in (1,4,8,16,28)]
    budget=boundary-sum(hints)
    for t,(v,h) in enumerate(zip(yes,hints)):
        balance=v-h
        upper=min(Fraction(1),Fraction(budget,n-t))
        if upper < -1 or (upper == -1 and balance != -1):
            return True
        if upper > -1:
            for j,b in enumerate(stakes):
                factor=(1-b)+b*(1+balance)/(1+upper)
                wealth[j]*=factor
        budget-=balance
        if sum(wealth)>=threshold*len(wealth):
            return True
    return False


def check(n,threshold):
    ranked=[tuple((mask>>j)&1 for j in range(n)) for mask in range(1<<n)]
    inputs=[np.array(row,dtype=int) for row in ranked]
    tests=0; largest=Fraction()
    for boundary in set((n//2,(n-1)//2)):
        hit,all_paths=Counter(),Counter()
        for hi,h in enumerate(ranked):
            marks={}
            for vi,v in enumerate(ranked):
                expected=oracle(v,h,boundary,threshold)
                got=residual.witness(inputs[vi].astype(bool),inputs[hi],boundary)
                assert expected==got, (v,h,boundary,threshold,expected,got)
                marks[vi]=expected
                for bit in range(n):
                    if vi>>bit&1:
                        assert expected or not marks[vi^(1<<bit)], (v,h,bit)
                # All orderings of this fixed (hint,vote) multiset have equal mass.
                if sum(v)<=boundary:
                    key=sum(v),sum(h),sum(vj*hj for vj,hj in zip(v,h))
                    all_paths[key]+=1
                    hit[key]+=got
                tests+=1
        for key,total in all_paths.items():
            size=Fraction(hit[key],total)
            assert size<=Fraction(1,threshold), (n,key,size)
            largest=max(largest,size)
    return tests,largest


if __name__=='__main__':
    for n,threshold in [(6,100),(6,5),(7,5)]:
        residual.LIMIT=threshold
        tested,worst=check(n,threshold)
        print(f'N={n}, threshold={threshold}, {tested} ordered label/hint states, worst false crossing {worst}.')
