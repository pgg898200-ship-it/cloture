"""Risk-limited majority decisions for a fixed population of binary votes."""
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from math import comb
from random import SystemRandom


def _integer(value, label):
    if type(value) is not int:
        raise ValueError(f"{label} must be an integer")
    return value


def _exact_tail_passes(n, successes, draws, score, risk):
    """Integer comparison for a cutoff too close to resolve with bounds."""
    low = max(0, draws - (n - successes))
    high = min(draws, successes)
    if risk == Fraction(1, 2) and (2 * successes == n or 2 * draws == n):
        if (low + high) % 2 == 1 and 2 * score == low + high + 1:
            return True  # Exactly half in the upper tail by symmetry.
    total = comb(n, draws)
    term = comb(successes, score) * comb(n - successes, draws - score)
    tail = term
    for x in range(score, high):
        term = term * (successes - x) * (draws - x) // (
            (x + 1) * (n - successes - draws + x + 1)
        )
        tail += term
    return tail * risk.denominator <= total * risk.numerator


@lru_cache(maxsize=4096)
def _cutoff(n, successes, draws, risk):
    """Smallest x for which the exact hypergeometric upper tail is <= risk.

    Bound adjacent masses relative to a mode using outward-rounded integers.
    Past each truncated tail, monotonicity bounds all remaining masses. An
    integer combinatorial comparison resolves any ambiguous boundary.
    """
    low = max(0, draws - (n - successes))
    high = min(draws, successes)
    mode = min(high, (draws + 1) * (successes + 1) // (n + 2))
    scale = 1 << (96 + n.bit_length() + risk.denominator.bit_length())
    masses = deque([(mode, scale, scale)])
    left_remainder = right_remainder = 0
    for step, end in ((-1, low), (1, high)):
        x = mode
        lower = upper = scale
        while x != end:
            if step == 1:
                a = (successes - x) * (draws - x)
                b = (x + 1) * (n - successes - draws + x + 1)
            else:
                a = x * (n - successes - draws + x)
                b = (successes - x + 1) * (draws - x + 1)
            lower = lower * a // b
            upper = (upper * a + b - 1) // b
            x += step
            if step == 1:
                masses.append((x, lower, upper))
            else:
                masses.appendleft((x, lower, upper))
            if upper <= 2:
                remainder = abs(end - x) * upper
                if step == 1:
                    right_remainder = remainder
                else:
                    left_remainder = remainder
                break
    total_low = sum(entry[1] for entry in masses)
    total_high = sum(entry[2] for entry in masses) + left_remainder + right_remainder
    tail_low, tail_high = 0, right_remainder
    # scale is > n / risk, so all unrepresented scores above the window pass.
    for x, lower, upper in reversed(masses):
        tail_low += lower
        tail_high += upper
        if tail_high * risk.denominator <= total_low * risk.numerator:
            continue
        if tail_low * risk.denominator > total_high * risk.numerator:
            return x + 1
        if not _exact_tail_passes(n, successes, draws, x, risk):
            return x + 1
    raise ArithmeticError("upper-tail cutoff fell below the bounded support")


@dataclass(frozen=True)
class Plan:
    """One immutable look schedule, fixed before drawing the sample."""
    n: int
    looks: tuple
    alpha: Fraction = Fraction(1, 100)
    yes_cutoffs: tuple = field(init=False)
    no_cutoffs: tuple = field(init=False)

    def __post_init__(self):
        n = _integer(self.n, "n")
        if n < 1:
            raise ValueError("n must be positive")
        looks = tuple(_integer(x, "look") for x in self.looks)
        if any(not 0 < x < n for x in looks) or any(
            a >= b for a, b in zip(looks, looks[1:])
        ):
            raise ValueError("looks must increase strictly between 0 and n")
        alpha = Fraction(str(self.alpha))
        if not 0 < alpha < 1:
            raise ValueError("alpha must be strictly between 0 and 1")
        object.__setattr__(self, "looks", looks)
        object.__setattr__(self, "alpha", alpha)
        risk = alpha / max(1, len(looks))
        object.__setattr__(self, "yes_cutoffs", tuple(_cutoff(n, n // 2, k, risk) for k in looks))
        object.__setattr__(self, "no_cutoffs", tuple(_cutoff(n, (n - 1) // 2, k, risk) for k in looks))

    def decide(self, yes, no, *, totals=None):
        """Decide from nested per-look counts, optionally using all roster replies."""
        if len(yes) != len(self.looks) or len(no) != len(self.looks):
            raise ValueError("give one count per look in schedule order")
        previous_k = previous_y = previous_z = 0
        for k, y, z in zip(self.looks, yes, no):
            _integer(y, "yes count")
            _integer(z, "no count")
            if y < previous_y or z < previous_z or y + z - previous_y - previous_z > k - previous_k:
                raise ValueError("counts incompatible with the nested prefixes")
            previous_k, previous_y, previous_z = k, y, z
        if totals is None:
            totals = (previous_y, previous_z)
        y, z = totals
        _integer(y, "total yes")
        _integer(z, "total no")
        if y < previous_y or z < previous_z or y + z - previous_y - previous_z > self.n - previous_k:
            raise ValueError("totals incompatible with sampled counts")
        return self._decision(yes, no, y, z)

    def _decision(self, yes, no, total_yes, total_no):
        if total_yes > self.n // 2:
            return "YES"
        if total_no >= self.n - self.n // 2:
            return "NO"
        for y, z, y_limit, z_limit in zip(yes, no, self.yes_cutoffs, self.no_cutoffs):
            if y >= y_limit:
                return "YES"
            if z >= z_limit:
                return "NO"
        return "UNRESOLVED"


def draw_sample(n, k, rng=None):
    """Select an ordered random prefix. Inject a seeded RNG only for replay."""
    if rng is None:
        rng = SystemRandom()
    return rng.sample(range(n), k)


class Audit:
    """One in-memory audit. Serialize calls and use each instance for one decision."""
    def __init__(self, plan, sample):
        self.plan = plan
        expected = plan.looks[-1] if plan.looks else 0
        if len(sample) != expected:
            raise ValueError("sample must have the length of the largest look")
        self._first_look = {}
        for position, voter in enumerate(sample):
            self._validate_id(voter)
            if voter in self._first_look:
                raise ValueError("duplicate voter in sample")
            self._first_look[voter] = bisect_right(plan.looks, position)
        self._votes = bytearray(plan.n)
        self._counts = [0, 0]
        self._by_look = [[0] * len(plan.looks) for _ in range(2)]
        self._issued = "UNRESOLVED"

    def _validate_id(self, voter):
        if type(voter) is not int or not 0 <= voter < self.plan.n:
            raise ValueError("voter ID outside the roster")

    def record(self, voter, vote):
        self._validate_id(voter)
        if type(vote) is not bool:
            raise ValueError("each vote must be a bool")
        side = int(vote)
        old = self._votes[voter]
        if old:
            if old != side + 1:
                raise ValueError("conflicting duplicate vote")
            return
        self._votes[voter] = side + 1
        self._counts[side] += 1
        first = self._first_look.get(voter, len(self.plan.looks))
        for j in range(first, len(self.plan.looks)):
            self._by_look[side][j] += 1

    def decision(self):
        if self._issued == "UNRESOLVED":
            self._issued = self.plan._decision(
                self._by_look[1], self._by_look[0], self._counts[1], self._counts[0]
            )
        return self._issued
