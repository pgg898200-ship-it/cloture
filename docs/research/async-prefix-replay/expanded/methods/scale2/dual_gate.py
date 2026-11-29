"""Classify all completions of a fixed ordered binary evidence test.

Each prefix with k trials and w wins crosses iff 3**w >= threshold * 2**k.
The null assumptions that give this test a statistical interpretation live
outside the index. One single-writer instance belongs to one immutable roster.
"""
from array import array

from engine.gate import _barrier_steps, _initial_exponent


BLOCK_BYTES = 16  # 128 slots per tree leaf


def _byte_peaks():
    # Peak over ALL prefixes of one byte, least significant slot first.
    # Strip the final bit and either keep the old peak or take the new sum.
    peaks = bytearray(65536)
    for barrier in range(256):
        for wins in range(256):
            last = (wins | barrier).bit_length() - 1
            if last >= 0:
                earlier = (1 << last) - 1
                old = peaks[((barrier & earlier) << 8) | (wins & earlier)]
                peaks[(barrier << 8) | wins] = max(old, wins.bit_count() - barrier.bit_count())
    return peaks


_PEAK = _byte_peaks()


def _pack_barrier(size, threshold, target):
    bits = bytearray((size + 7) // 8)
    for slot, step in enumerate(_barrier_steps(size, threshold, target)):
        if step:
            bits[slot >> 3] |= 1 << (slot & 7)
    return bits


class _Index:
    def __init__(self, base):
        self.total = array("i", [0]) * (base * 2)
        self.peak = array("i", [0]) * (base * 2)

    def pull(self, node):
        left = 2 * node
        subtotal = self.total[left]
        self.total[node] = subtotal + self.total[left + 1]
        self.peak[node] = max(self.peak[left], subtotal + self.peak[left + 1])


class DualGate:
    """Use observe(slot, won) on one serialized stream. Conflicts invalidate a run."""

    def __init__(self, size, threshold=20):
        if type(size) is not int or not 1 <= size < 2**31:
            raise ValueError("size must be a positive integer below 2**31")
        if type(threshold) is not int or threshold < 2:
            raise ValueError("threshold must be an integer greater than one")
        self._size = size
        self._threshold = threshold
        self._target = _initial_exponent(threshold)
        self._barrier = _pack_barrier(size, threshold, self._target)
        self._wins = bytearray(len(self._barrier))
        self._possible = bytearray([255]) * len(self._barrier)
        if size % 8:
            self._possible[-1] = (1 << (size % 8)) - 1
        blocks = (len(self._barrier) + BLOCK_BYTES - 1) // BLOCK_BYTES
        self._base = 1 << (blocks - 1).bit_length()
        self._lower = _Index(self._base)
        self._upper = _Index(self._base)
        self._valid = True

        # Initially the lower walk only decreases, and the upper only increases.
        for block in range(blocks):
            node = self._base + block
            i = block * BLOCK_BYTES
            barrier = int.from_bytes(self._barrier[i:i+BLOCK_BYTES], "little").bit_count()
            count = min(size - 8 * i, 8 * BLOCK_BYTES)
            self._lower.total[node] = -barrier
            self._upper.total[node] = self._upper.peak[node] = count - barrier
        for node in range(self._base - 1, 0, -1):
            self._lower.pull(node)
            self._upper.pull(node)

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
        if self._lower.peak[1] >= self._target:
            return "YES"
        if self._upper.peak[1] < self._target:
            return "NO"
        return "WAIT"

    def observe(self, slot, won):
        self._require_valid()
        if type(slot) is not int or not 0 <= slot < self._size:
            raise ValueError("slot outside the fixed roster")
        if type(won) is not bool:
            raise ValueError("expected a terminal Boolean")
        i, bit_index = divmod(slot, 8)
        bit = 1 << bit_index
        if self._wins[i] & bit or not self._possible[i] & bit:
            if bool(self._wins[i] & bit) != won:
                self._valid = False
                self._require_valid()
            return self.status

        if won:
            bits, tree = self._wins, self._lower
            bits[i] |= bit
        else:
            bits, tree = self._possible, self._upper
            bits[i] ^= bit
        block = i // BLOCK_BYTES
        start = block * BLOCK_BYTES
        total = peak = 0
        for i in range(start, min(start + BLOCK_BYTES, len(bits))):
            w, b = bits[i], self._barrier[i]
            peak = max(peak, total + _PEAK[(b << 8) | w])
            total += w.bit_count() - b.bit_count()
        node = self._base + block
        tree.total[node] = total
        tree.peak[node] = peak
        node //= 2
        while node:
            tree.pull(node)
            node //= 2
        return self.status

    def yes_witness(self):
        """Return (length, known wins) at the earliest forced crossing, else None."""
        if self.status != "YES":
            return None
        tree = self._lower
        node = 1
        needed = self._target
        while node < self._base:
            left = 2 * node
            if tree.peak[left] >= needed:
                node = left
            else:
                needed -= tree.total[left]
                node = left + 1
        start = (node - self._base) * 8 * BLOCK_BYTES
        for slot in range(start, min(start + 8 * BLOCK_BYTES, self._size)):
            i, shift = divmod(slot, 8)
            needed += ((self._barrier[i] >> shift) & 1) - ((self._wins[i] >> shift) & 1)
            if needed <= 0:
                # This optional exact count scans only through the witness prefix.
                wins = sum(self._wins[j].bit_count() for j in range(i))
                wins += (self._wins[i] & ((2 << shift) - 1)).bit_count()
                return slot + 1, wins
        raise AssertionError("inconsistent prefix index")

    def buffer_bytes(self):
        """Per-instance byte storage for the bitmap and tree buffers."""
        trees = (self._lower, self._upper)
        return 3 * len(self._wins) + sum(
            len(a) * a.itemsize for t in trees for a in (t.peak, t.total)
        )
