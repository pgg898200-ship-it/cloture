"""A conservative statistical stopping rule for delayed, preassigned binary votes.

Use observe(i, y) once the fixed rollout at index i produces its label y in {0, 1}.
Delivery may depend arbitrarily on labels. The rollout distribution in index order
must still satisfy the conditional null for the candidate being tested. There is
one test per direction, each at delta/2. A result bounds the risk of ever making
a wrong statistical claim. It does not establish truth or finite-panel agreement.

For each prefix n, let s be observed support for candidate c. Treat every other
slot as voting against c. The resulting fixed-bet mixture is a pathwise lower
bound on the complete prefix's e-process. Crossing any such bound implies the
complete e-process crossed on some n. No allocation across prefixes is needed.
"""
from bisect import bisect_right
from dataclasses import dataclass
from decimal import Context, Decimal, ROUND_FLOOR, ROUND_HALF_EVEN, localcontext
from functools import lru_cache
import math

# These four binary-rational bets are fixed before any outcomes are seen.
BETS = (0.0625, 0.125, 0.25, 0.5)
PRECISION = 40


@dataclass(frozen=True)
class Receipt:
    winner: int | None = None
    prefix_size: int | None = None
    support: int | None = None
    missing: int | None = None
    log_lower_bound: float | None = None
    log_threshold: float | None = None


def _log_bound(n, support):
    terms = [support * math.log1p(b) + (n-support) * math.log1p(-b) for b in BETS]
    top = max(terms)
    return top + math.log(sum(math.exp(t-top) for t in terms) / len(terms))


def _log_constants():
    with localcontext(Context(prec=PRECISION, rounding=ROUND_HALF_EVEN)):
        one = Decimal(1)
        return tuple(((one + Decimal(b)).ln().next_minus(),
                      (one - Decimal(b)).ln().next_minus()) for b in BETS)


_LOG_FACTORS_BELOW = _log_constants()


@lru_cache(maxsize=1024)
def _required_support(n, delta):
    """Compile a conservative integer crossing threshold once per prefix.

    Decimal ln and exp round to nearest. Step down one representable value
    after each transcendental and round down the sums and products. The early
    exit uses an upper bound on log(2*len(BETS)/delta). Omitting sufficiently
    tiny positive terms is conservative. Receipt logarithms are display only.
    """
    target = Decimal(2 * len(BETS))
    with localcontext(Context(prec=PRECISION, rounding=ROUND_HALF_EVEN)):
        log_target = (target / delta).next_plus().ln().next_plus()

    def passes(s):
        with localcontext(Context(prec=PRECISION, rounding=ROUND_FLOOR)):
            mass = Decimal(0)
            for log_pos, log_neg in _LOG_FACTORS_BELOW:
                log_term = s * log_pos + (n-s) * log_neg
                if log_term >= log_target:
                    return True
                if log_term > -1000:
                    mass += log_term.exp().next_minus()
            return mass * delta >= target

    low, high = 0, n + 1
    while low < high:
        mid = (low + high) // 2
        if passes(mid):
            high = mid
        else:
            low = mid + 1
    return low


class BinaryCompletionBound:
    """Index a fixed cohort; checkpoints specify the prefix lengths to inspect.

    Defaults to powers of two plus the budget. With H checkpoints, each update
    costs O(log H + number of containing checkpoints); memory is O(budget + H).
    Passing [budget] gives O(1) updates and inspects only the complete horizon.
    """

    def __init__(self, budget, *, delta=0.05, checkpoints=None):
        if type(budget) is not int or budget <= 0:
            raise ValueError("budget must be a positive integer")
        risk = Decimal(str(delta))
        if not risk.is_finite() or not 0 < risk < 1:
            raise ValueError("delta must lie strictly between zero and one")
        if checkpoints is None:
            checkpoints = [1 << j for j in range(budget.bit_length())] + [budget]
        sizes = list(checkpoints)
        if not sizes or any(type(n) is not int or not 1 <= n <= budget for n in sizes):
            raise ValueError("each checkpoint must be an integer in [1, budget]")
        self.sizes = tuple(sorted(set(sizes)))
        self._limits = tuple(_required_support(n, risk) for n in self.sizes)
        self._votes = bytearray(budget)
        self._support = [[0, 0] for _ in self.sizes]
        self._result = Receipt()
        self._log_threshold = math.log(2) - float(risk.ln())

    def decision(self):
        return self._result

    def observe(self, index, label):
        if type(index) is not int or not 0 <= index < len(self._votes):
            raise ValueError("index outside this cohort")
        if type(label) is not int or label not in (0, 1):
            raise ValueError("expected a binary integer label")
        previous = self._votes[index]
        if previous and previous != label + 1:
            raise ValueError("conflicting deliveries for a fixed index")
        if previous:
            return self._result
        self._votes[index] = label + 1
        if self._result.winner is not None:
            return self._result
        for j in range(bisect_right(self.sizes, index), len(self.sizes)):
            counts = self._support[j]
            counts[label] += 1
            if counts[label] >= self._limits[j]:
                n = self.sizes[j]
                self._result = Receipt(label, n, counts[label], n - sum(counts),
                                       _log_bound(n, counts[label]), self._log_threshold)
                break
        return self._result
