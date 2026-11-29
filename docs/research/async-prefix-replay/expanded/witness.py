"""Exact, smallest sufficient certificates for the prespecified binary prefix test."""
from functools import lru_cache
from itertools import accumulate

@lru_cache(maxsize=128)
def barriers(n, threshold=20):
    if type(n) is not int or n < 1 or type(threshold) is not int or threshold < 2:
        raise ValueError("positive horizon and integer threshold greater than one required")
    goal, power, exponent = threshold, 1, 0
    result = []
    for _ in range(n):
        goal *= 2
        while power < goal:
            power *= 3
            exponent += 1
        result.append(exponent)
    return tuple(result)

def receipt(slots, threshold=20):
    """Return ('yes'|'no', tuple of zero-based slot IDs), or ('wait', ())."""
    if any(x is not None and type(x) is not bool for x in slots):
        raise ValueError("slots must be True, False or None")
    h = barriers(len(slots), threshold)
    wins, losses = [], []
    possible = False
    for i, (v, needed) in enumerate(zip(slots, h)):
        if v is True:
            wins.append(i)
        elif v is False:
            losses.append(i)
        if len(wins) >= needed:
            return 'yes', tuple(wins)
        if i + 1 - len(losses) >= needed:
            possible = True
    if possible:
        return 'wait', ()
    return 'no', tuple(losses[:max(0, len(slots)-h[-1]+1)])

def verifies(n, answer, facts, threshold=20):
    """Check authenticated slot/value facts supplied to the verifier."""
    h = barriers(n, threshold)
    seen = set()
    mass = [0] * n
    if answer not in ('yes', 'no'):
        return False
    for i, value in facts:
        if type(i) is not int or i in seen or not 0 <= i < n or type(value) is not bool:
            return False
        if value != (answer == 'yes'):
            return False
        mass[i] = 1
        seen.add(i)
    if answer == 'yes':
        return any(c >= need for c, need in zip(accumulate(mass), h))
    return all(i-c < need for i,(c,need) in enumerate(zip(accumulate(mass),h),1))
