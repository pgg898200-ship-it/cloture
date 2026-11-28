"""Cross-check the combined binary-mixture monitor against exact rational arithmetic."""
import itertools
import json
from fractions import Fraction
from math import factorial
from functools import cache
from mixture_tree import MixtureGate, compile_boundary

GRID = (5,12,25,50,90,150,240,360,500,640,760,850,910,950,975,990)


@cache
def passes(n, s, delta):
    # Recompute the product formula directly, sharing no compiler recurrences.
    return (delta.numerator * sum((1000+b)**s*(1000-b)**(n-s) for b in GRID)
            >= 2*delta.denominator * len(GRID)*1000**n)


def main():
    boundaries = transitions = 0
    for budget in (1,7,129,257):
        for delta in (Fraction(1,20), Fraction(2,5), Fraction(9,10)):
            h = 1
            for n,v in enumerate(compile_boundary(budget,delta),1):
                h += v
                assert h==n+1 or passes(n,h,delta)
                assert not passes(n,h-1,delta)
                boundaries += 1
    d = Fraction(4,5)
    for n in range(1,7):
        for outcomes in itertools.product((0,1),repeat=n):
            for order in itertools.permutations(range(n)):
                t = MixtureGate(n,d)
                partial = [-1]*n
                sticky = None
                for i in order:
                    partial[i]=outcomes[i]
                    result = t.observe(i,outcomes[i])
                    for label in (0,1):
                        support = 0
                        witness = None
                        for j,x in enumerate(partial,1):
                            support += x == label
                            if passes(j,support,d):
                                witness=j
                                break
                        assert t.witness(label)==witness
                        if sticky is None and witness is not None:
                            sticky=label
                    assert result==sticky
                    assert t.observe(i,outcomes[i])==result
                    transitions+=1
    t = MixtureGate(128)
    for i in range(20):
        t.observe(i,0)
    assert t.witness(0)==8
    for f in (lambda:t.observe(0,1), lambda:t.witness(0), lambda:t.observe(20,0)):
        try:
            f()
        except ValueError:
            continue
        raise AssertionError('conflicting evidence must invalidate the monitor')
    print(json.dumps({'exact_size_thresholds':boundaries,
                      'outcome_schedules':sum(2**n*factorial(n) for n in range(1,7)),
                      'transition_checks':transitions,'first_unanimous_at_delta_05':8},indent=2))


if __name__ == '__main__':
    main()
