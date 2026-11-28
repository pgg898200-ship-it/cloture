"""An exact asynchronous gate for a fixed, ordered manifest of binary outcomes.

Each logical trial owns one 0-based slot. Positive outcomes multiply capital
by 3/2 and negative outcomes by 1/2. At any time the gate considers every
unreported outcome a loss. It certifies when at least one prefix of this
pessimistic sequence reaches an integer threshold.

The caller binds a manifest, rule and run identity before observing outcomes
and serializes deliveries to one reducer. A duplicate refers to the same
logical trial, including across retries. A conflict must invalidate the run
at the caller, since an earlier irreversible action cannot be taken back.
"""
from array import array


def _initial_exponent(threshold):
    """Smallest exponent h such that 3**h >= threshold."""
    low, high = 0, threshold.bit_length()
    while low < high:
        mid = (low + high) // 2
        if 3 ** mid < threshold:
            low = mid + 1
        else:
            high = mid
    return low


def _barrier_steps(size, threshold, initial_exponent=None):
    """Yield h(k)-h(k-1), where h(k)=min{w: 3**w >= threshold * 2**k}.

    The ratio 3**h(k)/(threshold * 2**k) stays in [1, 3). If the old
    ratio is below 2, h rises by one. Track an enclosing interval scaled
    by 2**64, rounding both ends outward using integer arithmetic. When
    the interval straddles 2, decide from exact powers and reinitialize
    the interval. A threshold boundary never depends on floating point.
    """
    scale = 1 << 64
    one_step = 2 * scale
    h = _initial_exponent(threshold) if initial_exponent is None else initial_exponent
    lower, rem = divmod(3 ** h * scale, threshold)
    upper = lower + bool(rem)
    for k in range(1, size + 1):
        if upper < one_step:
            rises = True
        elif lower >= one_step:
            rises = False
        else:
            numerator = 3 ** h
            denominator = threshold << (k - 1)
            rises = numerator < 2 * denominator
            lower, rem = divmod(numerator * scale, denominator)
            upper = lower + bool(rem)
        if rises:
            h += 1
            lower = (3 * lower) >> 1
            upper = (3 * upper + 1) >> 1
            yield 1
        else:
            lower >>= 1
            upper = (upper + 1) >> 1
            yield 0


class PrefixGate:
    """A single-writer reducer. See the module contract before using it."""

    def __init__(self, size, threshold=20):
        if type(size) is not int or not 1 <= size < 1 << 31:
            raise ValueError("size must be a positive integer below 2**31")
        if type(threshold) is not int or threshold < 2:
            raise ValueError("threshold must be an integer greater than one")
        self._size = size
        self._threshold = threshold
        self._base = 1 << (size - 1).bit_length()
        self._outcome = bytearray(size)  # 0 pending, 1 loss, 2 win
        self._sum = array("i", [0]) * (2 * self._base)
        self._best = array("i", [0]) * (2 * self._base)
        self._valid = True
        self._target = _initial_exponent(threshold)

        # A leaf holds known_win[k] - (h(k)-h(k-1)). Its prefix sum
        # reaches h(0) exactly when 3**known_wins >= threshold * 2**k.
        steps = _barrier_steps(size, threshold, self._target)
        for pos, step in enumerate(steps, self._base):
            self._sum[pos] = self._best[pos] = -step
        for pos in range(self._base - 1, 0, -1):
            self._pull(pos)

    @property
    def size(self):
        return self._size

    @property
    def threshold(self):
        return self._threshold

    def _pull(self, pos):
        left = pos * 2
        right = left + 1
        subtotal = self._sum[left]
        self._sum[pos] = subtotal + self._sum[right]
        self._best[pos] = max(self._best[left], subtotal + self._best[right])

    def _require_valid(self):
        if not self._valid:
            raise ValueError("invalid run: conflicting terminal outcomes")

    @property
    def crossed(self):
        self._require_valid()
        return self._best[1] >= self._target

    def observe(self, slot, won):
        """Record the immutable terminal outcome of one slot. Return crossed."""
        self._require_valid()
        if type(slot) is not int or not 0 <= slot < self.size:
            raise ValueError("slot outside the fixed manifest")
        if type(won) is not bool:
            raise ValueError("won must be a terminal bool")
        code = 2 if won else 1
        old = self._outcome[slot]
        if old and old != code:
            self._valid = False
            raise ValueError("invalid run: conflicting terminal outcomes")
        if not old:
            self._outcome[slot] = code
            if won:
                pos = self._base + slot
                self._sum[pos] += 1
                self._best[pos] = self._sum[pos]
                pos //= 2
                while pos:
                    self._pull(pos)
                    pos //= 2
        return self.crossed

    def witness(self):
        """Return the length of the earliest currently certified prefix."""
        if not self.crossed:
            return None
        pos = 1
        needed = self._target
        while pos < self._base:
            left = pos * 2
            if self._best[left] >= needed:
                pos = left
            else:
                needed -= self._sum[left]
                pos = left + 1
        return pos - self._base + 1

    def certificate(self):
        """Return (prefix length, known wins) or None. Counting takes O(k)."""
        k = self.witness()
        if k is None:
            return None
        return k, self._outcome.count(2, 0, k)
