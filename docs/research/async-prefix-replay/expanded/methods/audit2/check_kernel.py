"""Compare each exported certainty and pivotal-slot result with possible worlds."""
import sys
from itertools import combinations, product
from pathlib import Path
from functools import cache
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dual.gate import DualGate
from verdict_oracle import crossing


def audit(n,threshold):
    @cache
    def possible(state):
        if None not in state:
            return frozenset([crossing(state,threshold)])
        i=state.index(None)
        return possible(state[:i]+(0,)+state[i+1:]) | possible(state[:i]+(1,)+state[i+1:])

    @cache
    def min_wins(state):
        if None not in state:
            return 0 if True in possible(state) else n+1
        i=state.index(None)
        return min(min_wins(state[:i]+(0,)+state[i+1:]),
                   1+min_wins(state[:i]+(1,)+state[i+1:]))

    observations=0
    for state in product((0,1,None),repeat=n):
        gate=DualGate(n,threshold)
        for i in reversed(range(n)):
            if state[i] is not None:
                gate.observe(i,bool(state[i]))
                gate.observe(i,bool(state[i]))
                observations+=2
        opts=possible(state)
        expected=next(iter(opts)) if len(opts)==1 else None
        assert gate.decision is expected
        diag=gate.diagnose()
        m=min_wins(state)
        assert diag.minimum_pending_wins==(m if m<=n else None)
        single_yes = single_no = ()
        if len(opts)>1:
            single_yes=tuple(i for i in range(n) if state[i] is None and
                             possible(state[:i]+(1,)+state[i+1:])=={True})
            single_no=tuple(i for i in range(n) if state[i] is None and
                            possible(state[:i]+(0,)+state[i+1:])=={False})
        assert diag.decisive_win_slots==single_yes
        assert diag.decisive_loss_slots==single_no
    return {'n':n,'threshold':threshold,'states':3**n,'deliveries_including_replay':observations}


if __name__=='__main__':
    print(json.dumps([audit(8,2),audit(9,3),audit(11,20),audit(6,7000)],indent=2))
