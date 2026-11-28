"""Independent exhaustive check for the binary prefix gate. Standard library only."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import permutations, product
from math import comb
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
from gate import PrefixGate


def first_full_crossing(bits, level):
    wealth = Fraction(1)
    for k, bit in enumerate(bits, 1):
        wealth *= Fraction(1 + 2 * bit, 2)
        if wealth >= level:
            return k
    return None


@lru_cache(maxsize=None)
def forced_deadline(partial, level):
    """Earliest k by which *every* compatible completed world must have crossed."""
    latest = 0
    for world in product(*[(0, 1) if bit is None else (bit,) for bit in partial]):
        first = first_full_crossing(world, level)
        if first is None:
            return None
        latest = max(latest, first)
    return latest


def check(size=6, levels=(2, 3, 5, 9)):
    schedules = 0
    updates = 0
    for level in levels:
        for world in product((False, True), repeat=size):
            for arrival in permutations(range(size)):
                gate = PrefixGate(size, level)
                received = [None] * size
                assert gate.witness() is None
                for i in arrival:
                    received[i] = world[i]
                    ref = forced_deadline(tuple(received), level)
                    got = gate.observe(i, world[i])
                    assert got == (ref is not None) and gate.witness() == ref, (world, arrival, i)
                    expected = (ref, sum(x is True for x in received[:ref])) if ref else None
                    assert gate.certificate() == expected
                    # Any incomplete prefix can also be a forever-missing delivery case.
                    assert gate.observe(i, world[i]) == got and gate.certificate() == expected
                    updates += 1
                schedules += 1
    return dict(exhaustive_size=size, levels=levels, schedules=schedules, updates=updates,
                distinct_partial_states_per_level=3**size)


def check_default(size=9):
    # Enumerate every partial assignment at the actual deployment threshold.
    # For efficiency, share the oracle across assignments via exhaustive branching.
    @lru_cache(maxsize=None)
    def latest(partial):
        if None not in partial:
            return first_full_crossing(partial, 20)
        i = partial.index(None)
        completions = [latest(partial[:i] + (x,) + partial[i+1:]) for x in (False, True)]
        return None if None in completions else max(completions)

    crossed = 0
    for partial in product((None, False, True), repeat=size):
        gate = PrefixGate(size, 20)
        for index in reversed(range(size)):
            if partial[index] is not None:
                gate.observe(index, partial[index])
        expected = latest(partial)
        assert gate.witness() == expected
        crossed += expected is not None
    return dict(size=size, threshold=20, states=3**size, forced_crossings=crossed)


def fair_null(size=32, level=20):
    # Surviving fair trajectories grouped by exact current capital; absorb at first hit.
    alive = Counter({Fraction(1): 1})
    hit = Counter()
    for t in range(1, size + 1):
        nxt = Counter()
        for wealth, multiplicity in alive.items():
            for growth in (Fraction(1,2), Fraction(3,2)):
                after = wealth * growth
                if after >= level:
                    hit[t] += multiplicity
                else:
                    nxt[after] += multiplicity
        alive = nxt
    first = min(k for k in range(1, size+1) if Fraction(3,2)**k >= level)
    honest = sum(count * 2**(size-t) for t, count in hit.items())
    biased = sum(comb(size, wins) for wins in range(first, size+1))
    total = 2**size
    assert honest + sum(alive.values()) == total
    return dict(slots=size, threshold=level, total_worlds=total,
                all_wins_first_needed=first, all_wins_first_cross=biased,
                fixed_order_cross=honest, fixed_order_p=honest/total, all_wins_first_p=biased/total)


if __name__ == '__main__':
    print(json.dumps(dict(exhaustion=check(), default_threshold=check_default(), null=fair_null()), indent=2))
