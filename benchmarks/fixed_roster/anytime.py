"""Exact finite-roster likelihood-ratio boundaries with delayed votes."""
from bisect import bisect_right
from dataclasses import dataclass, field
from fractions import Fraction
from math import comb


DEFAULT_GRID = (51, 55, 65, 80, 95)


def _limits(n, looks, boundary, alternatives, alpha):
    def crosses(k, y):
        if y > boundary:
            return True  # Outside the null support on the favorable side.
        if k - y > n - boundary:
            return False  # Outside on the unfavorable side.
        def mass(count):
            return comb(count, y) * comb(n - count, k - y)
        return (alpha.numerator * sum(mass(alt) for alt in alternatives)
                >= alpha.denominator * len(alternatives) * mass(boundary))

    limits = []
    past_k, past_limit = 0, 1
    for k in looks:
        # Appending one failure decreases every LR. Appending one success
        # increases it. Each adjacent count boundary thus moves by 0 or 1.
        lo, hi = past_limit, min(boundary + 1, past_limit + k - past_k, k + 1)
        while lo < hi:
            mid = (lo + hi) // 2
            if crosses(k, mid):
                hi = mid
            else:
                lo = mid + 1
        limits.append(lo)
        past_k, past_limit = k, lo
    return tuple(limits)


@dataclass(frozen=True)
class AnytimePlan:
    """Choose the monitored prefix sizes and a fixed mixture before sampling."""
    n: int
    looks: tuple
    alpha: Fraction = Fraction(1, 100)
    grid: tuple = DEFAULT_GRID
    rounding: str = "nearest"
    yes_cutoffs: tuple = field(init=False)
    no_cutoffs: tuple = field(init=False)

    def __post_init__(self):
        if type(self.n) is not int or self.n < 1:
            raise ValueError("n must be a positive integer")
        looks = tuple(self.looks)
        if any(type(k) is not int or not 0 < k <= self.n for k in looks) or any(
            a >= b for a, b in zip(looks, looks[1:])
        ):
            raise ValueError("looks must increase strictly from 1 through n")
        grid = tuple(self.grid)
        if not grid or any(type(p) is not int or not 50 < p <= 100 for p in grid):
            raise ValueError("grid entries must be integer alternative percentages above 50")
        alpha = Fraction(str(self.alpha))
        if not 0 < alpha < 1 or self.rounding not in ("nearest", "ceil"):
            raise ValueError("need 0 < alpha < 1 and rounding 'nearest' or 'ceil'")
        object.__setattr__(self, "looks", looks)
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "alpha", alpha)
        if self.rounding == "nearest":
            # Systems benchmark uses equal weights on distinct rounded counts.
            counts = [round(Fraction(self.n * p, 100)) for p in grid]
        else:
            # Six-alternative sensitivity replay retains duplicate components.
            counts = [(self.n * p + 99) // 100 for p in grid]
        for name, boundary in (("yes_cutoffs", self.n // 2), ("no_cutoffs", (self.n - 1) // 2)):
            alts = [max(boundary + 1, c) for c in counts]
            if self.rounding == "nearest":
                alts = sorted(set(alts))
            object.__setattr__(self, name, _limits(self.n, looks, boundary, alts, alpha))


class _Margins:
    """Tree of confirmed counts minus thresholds, with suffix increments."""
    def __init__(self, cutoffs):
        self.width = 1 << (max(1, len(cutoffs)) - 1).bit_length()
        self.maximum = [float("-inf")] * (2 * self.width)
        self.increment = [0] * (2 * self.width)
        for j, cutoff in enumerate(cutoffs):
            self.maximum[self.width + j] = -cutoff
        for node in reversed(range(1, self.width)):
            self.maximum[node] = max(self.maximum[node * 2:node * 2 + 2])

    def arrive(self, first):
        node = self.width + first
        self.maximum[node] += 1
        # At each left turn the entire right sibling belongs to the suffix.
        while node > 1:
            if node % 2 == 0:
                self.maximum[node + 1] += 1
                self.increment[node + 1] += 1
            node //= 2
            self.maximum[node] = self.increment[node] + max(
                self.maximum[2 * node], self.maximum[2 * node + 1]
            )
        return self.maximum[1] >= 0


class AnytimeAudit:
    """One serialized, in-memory audit. Check after every verified arrival."""
    def __init__(self, plan, sample):
        self._plan = plan
        if len(sample) != max(plan.looks, default=0):
            raise ValueError("sample must end at the largest monitored prefix")
        self._first = {}
        for rank, voter in enumerate(sample):
            self._check(voter)
            if voter in self._first:
                raise ValueError("duplicate sample ID")
            self._first[voter] = bisect_right(plan.looks, rank)
        self._margins = [_Margins(plan.no_cutoffs), _Margins(plan.yes_cutoffs)]
        self._counts = [0, 0]
        self._votes = bytearray(plan.n)
        self._issued = "UNRESOLVED"
        self._conflict = False

    def _check(self, voter):
        if type(voter) is not int or not 0 <= voter < self._plan.n:
            raise ValueError("invalid roster member ID")

    def decision(self):
        if self._conflict:
            raise ValueError("round has conflicting votes")
        return self._issued

    def record(self, voter, vote):
        self._check(voter)
        if type(vote) is not bool:
            raise ValueError("vote must be boolean")
        if self._conflict:
            raise ValueError("round has conflicting votes")
        side = int(vote)
        old = self._votes[voter]
        if old:
            if old != side + 1:
                self._conflict = True
                raise ValueError("conflicting duplicate vote")
            return self._issued
        self._votes[voter] = side + 1
        if self._issued == "UNRESOLVED":
            self._counts[side] += 1
            exact = self._counts[side] >= (self._plan.n // 2 + 1 if vote else
                                           self._plan.n - self._plan.n // 2)
            first = self._first.get(voter)
            if exact or (first is not None and self._margins[side].arrive(first)):
                self._issued = "YES" if vote else "NO"
        return self._issued
