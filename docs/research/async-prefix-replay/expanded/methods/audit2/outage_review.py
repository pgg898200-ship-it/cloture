"""Independently count coupled crossing flags on the same completed reports."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from verdict_oracle import cutoffs
import json
import sys


def coupled_dp(n,mask,prior):
    h=cutoffs(n,20)
    weight={(0,False,False):1}
    holes=0
    a,b=prior.as_integer_ratio()
    for k in range(1,n+1):
        missing=k-1 in mask
        holes+=missing
        branches=((0,1),) if missing else ((0,b-a),(1,a))
        nxt=defaultdict(int)
        for (seen,lo,hi),count in weight.items():
            for win,m in branches:
                known=seen+win
                nxt[known,lo or known>=h[k],hi or known+holes>=h[k]]+=count*m
        weight=nxt
    opt=defaultdict(int)
    for (_,lo,hi),count in weight.items():
        assert not lo or hi
        opt['yes' if lo else 'ambiguous' if hi else 'no']+=count
    return {k:Fraction(opt[k],b**(n-len(mask))) for k in ('yes','ambiguous','no')}


def main():
    data=json.loads(Path(sys.argv[1]).read_text())
    n=data['slots']
    comparisons=0
    for row in data['cases']:
        p=Fraction(row['p'])
        for mask in row['masks'].values():
            vals=coupled_dp(n,set(mask['zero_based_ids']),p)
            for key in vals:
                assert vals[key]==Fraction(mask[key]['exact'])
                comparisons+=1
    # Counterexample to moving the missing *index* earlier on a fixed labeled world.
    # At N=8, crossing at T=20 is conjunction of all eight bits.
    h=cutoffs(8,20)
    assert h[8]==8 and all(h[k]>k for k in range(1,8))
    print(json.dumps({'exact_rational_masses_checked':comparisons,'masks_per_prevalence':7,
                      'prevalences':len(data['cases']),'fixed_world_counterexample':'11111110'},indent=2))


if __name__=='__main__':
    main()
