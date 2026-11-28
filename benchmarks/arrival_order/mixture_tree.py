"""All launch prefixes for the fixed binary ASC-D mixture with exact integer bounds.

Compilation uses growing integers. Reuse a compiled boundary across decisions at the
same budget and risk. A fresh monitor is required for each independent decision.
"""
from array import array
from fractions import Fraction
from functools import lru_cache

BET_NUMERATORS = (5,12,25,50,90,150,240,360,500,640,760,850,910,950,975,990)
UP = tuple(1000+x for x in BET_NUMERATORS)
DOWN = tuple(1000-x for x in BET_NUMERATORS)


def compile_boundary(budget, delta=.05):
    """Return unsigned increments of required support, with zero-slot cutoff h(0)=1."""
    if type(budget) is not int or not 1 <= budget < 2**31:
        raise ValueError("budget must be a positive integer below 2**31")
    d = Fraction(str(delta))
    if not 0 < d < 1:
        raise ValueError("delta must lie strictly between zero and one")
    return _compile_exact(budget, d)


@lru_cache(maxsize=8)
def _compile_exact(budget, d):
    # A full prefix of size n with s votes for a label has mixture wealth
    # sum_j up[j]**s * down[j]**(n-s) / (16 * 1000**n).
    # Keep exactly those 16 numerator terms at s=min(h(n),n).
    terms = [1] * len(UP)
    target = 2 * len(UP) * d.denominator
    previous = 1
    steps = bytearray()
    for n in range(1, budget + 1):
        target *= 1000
        at_maximum = previous == n
        factors = UP if at_maximum else DOWN
        terms = [value*factor for value, factor in zip(terms, factors)]
        rises = d.numerator * sum(terms) < target
        steps.append(rises)
        if rises and not at_maximum:
            # Move from s to s+1 by replacing one loss factor with a win.
            terms = [(value//down)*up for value,down,up in zip(terms,DOWN,UP)]
        previous += rises
    return bytes(steps)


class _Direction:
    def __init__(self, steps):
        w = 1 << (len(steps)-1).bit_length()
        self.width = w
        self.sums = array("i", [0])*(2*w)
        self.peaks = array("i", [0])*(2*w)
        for j, cost in enumerate(steps):
            self.sums[w+j] = -cost
        for j in range(w-1,0,-1):
            self.sums[j] = self.sums[j*2]+self.sums[j*2+1]
        # Initial scores are nonpositive, so the empty prefix maximizes each node.

    def reveal_win(self, slot):
        node = self.width+slot
        self.sums[node] += 1
        self.peaks[node] = self.sums[node]
        while node > 1:
            node //= 2
            left = 2*node
            self.sums[node] = self.sums[left]+self.sums[left+1]
            self.peaks[node] = max(self.peaks[left],self.sums[left]+self.peaks[left+1])

    def witness(self):
        if self.peaks[1] < 1:
            return None
        node = 1
        needed = 1
        while node < self.width:
            left = 2*node
            if self.peaks[left] >= needed:
                node = left
            else:
                needed -= self.sums[left]
                node = left+1
        return node-self.width+1


class MixtureGate:
    """Single consumer, immutable indexed binary outcomes; errors invalidate conflicting streams."""
    def __init__(self, budget, delta=.05):
        steps = compile_boundary(budget, delta)
        self._seen = bytearray(budget)
        self._directions = [_Direction(steps), _Direction(steps)]
        self._winner = None
        self._valid = True

    def observe(self, i, label):
        if not self._valid:
            raise ValueError("conflicting labels invalidated this run")
        if type(i) is not int or not 0 <= i < len(self._seen):
            raise ValueError("invalid index")
        if type(label) is not int or label not in (0,1):
            raise ValueError("binary integer label required")
        seen = self._seen[i]
        if seen and seen != label+1:
            self._valid = False
            raise ValueError("conflicting terminal labels")
        if not seen:
            self._seen[i] = label+1
            direction = self._directions[label]
            direction.reveal_win(i)
            if self._winner is None and direction.peaks[1] >= 1:
                self._winner = label
        return self._winner

    def witness(self, label):
        if not self._valid:
            raise ValueError("conflicting labels invalidated this run")
        if type(label) is not int or label not in (0,1):
            raise ValueError("binary integer label required")
        return self._directions[label].witness()
