"""Exact binary prefix-crossing monitor with no allocation proportional to roster size."""
from decimal import Context, Decimal

from engine.gate import _initial_exponent


def _ceil(n, d):
    return -(-n // d)


def _log_bounds(value, ctx, shift):
    # Decimal's ln is correctly rounded to nearest. Bound it by adjacent
    # representable decimals, then round outwards to the fixed-point grid.
    value = ctx.ln(Decimal(value))
    a, b = ctx.next_minus(value).as_integer_ratio()
    c, d = ctx.next_plus(value).as_integer_ratio()
    return (a << shift) // b, _ceil(c << shift, d)


class _Barrier:
    def __init__(self, threshold):
        self.threshold = threshold
        self.zero = _initial_exponent(threshold)
        self._setup(50)

    def _setup(self, precision):
        ctx = Context(prec=precision)
        self.precision = precision
        self.t0, self.t1 = _log_bounds(self.threshold, ctx, 3 * precision)
        self.a0, self.a1 = _log_bounds(2, ctx, 3 * precision)
        self.b0, self.b1 = _log_bounds(3, ctx, 3 * precision)

    def __call__(self, k):
        if k == 0:
            return self.zero
        while True:
            low = _ceil(self.t0 + k * self.a0, self.b1)
            high = _ceil(self.t1 + k * self.a1, self.b0)
            if low == high:
                return low
            # For k>0, T*2**k is even, so it cannot equal an integer power
            # of three. Refinement eventually isolates one ceiling.
            self._setup(self.precision * 2)


class _Node:
    __slots__ = ("slot", "score", "peak", "count", "height", "left", "right")

    def __init__(self, slot, score):
        self.slot = slot
        self.score = self.peak = score
        self.count = self.height = 1
        self.left = self.right = None


def _height(node):
    return node.height if node is not None else 0


def _pull(node, sign):
    left, right = node.left, node.right
    left_count = left.count if left is not None else 0
    node.count = left_count + 1 + (right.count if right is not None else 0)
    node.height = 1 + max(_height(left), _height(right))
    peak = node.score + sign * left_count
    if left is not None:
        peak = max(peak, left.peak)
    if right is not None:
        peak = max(peak, sign * (left_count + 1) + right.peak)
    node.peak = peak


def _rotate_right(node, sign):
    top = node.left
    node.left, top.right = top.right, node
    _pull(node, sign)
    _pull(top, sign)
    return top


def _rotate_left(node, sign):
    top = node.right
    node.right, top.left = top.left, node
    _pull(node, sign)
    _pull(top, sign)
    return top


def _insert(node, slot, score, sign):
    if node is None:
        return _Node(slot, score)
    if slot < node.slot:
        node.left = _insert(node.left, slot, score, sign)
    else:
        node.right = _insert(node.right, slot, score, sign)
    _pull(node, sign)
    balance = _height(node.left) - _height(node.right)
    if balance > 1:
        if slot > node.left.slot:
            node.left = _rotate_left(node.left, sign)
        return _rotate_right(node, sign)
    if balance < -1:
        if slot < node.right.slot:
            node.right = _rotate_right(node.right, sign)
        return _rotate_left(node, sign)
    return node


class SparseGate:
    """For fixed rosters that may be much larger than the delivered event count."""
    def __init__(self, size, threshold=20):
        if type(size) is not int or not 1 <= size < 2**63:
            raise ValueError("size must be a positive integer below 2**63")
        if type(threshold) is not int or threshold < 2:
            raise ValueError("threshold must be an integer greater than one")
        self._size = size
        self._threshold = threshold
        self._h = _Barrier(threshold)
        self._end = size - self._h(size)
        self._wins = self._losses = None
        self._reports = {}
        self._valid = True

    @property
    def size(self):
        return self._size

    @property
    def threshold(self):
        return self._threshold

    def _require_valid(self):
        if not self._valid:
            raise ValueError("invalid run: conflicting terminal outcomes")

    @property
    def status(self):
        self._require_valid()
        if self._wins is not None and self._wins.peak >= 0:
            return "YES"
        if self._losses is None:
            possible = self._end >= 0
        else:
            possible = max(self._losses.peak, self._end - self._losses.count) >= 0
        return "WAIT" if possible else "NO"

    def observe(self, slot, won):
        self._require_valid()
        if type(slot) is not int or not 0 <= slot < self._size:
            raise ValueError("slot outside the fixed roster")
        if type(won) is not bool:
            raise ValueError("expected a terminal Boolean")
        old = self._reports.get(slot)
        if old is not None:
            if old is not won:
                self._valid = False
                self._require_valid()
            return self.status
        if won:
            self._wins = _insert(self._wins, slot, 1 - self._h(slot + 1), 1)
        else:
            self._losses = _insert(self._losses, slot, slot - self._h(slot), -1)
        self._reports[slot] = won
        return self.status

    def yes_witness(self):
        """Earliest forced crossing length and known win count."""
        if self.status != "YES":
            return None
        node = self._wins
        prior = 0
        while node is not None:
            if node.left is not None:
                if prior + node.left.peak >= 0:
                    node = node.left
                    continue
                prior += node.left.count
            if prior + node.score >= 0:
                return node.slot + 1, prior + 1
            prior += 1
            node = node.right
        raise AssertionError("inconsistent prefix index")
