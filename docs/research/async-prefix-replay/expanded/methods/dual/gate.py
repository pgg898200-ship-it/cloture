"""Certify either answer to a finite ordered binary prefix-crossing question."""
from array import array
from typing import NamedTuple

from engine.gate import _barrier_steps, _initial_exponent


class Diagnostics(NamedTuple):
    # None means no completion crosses. A settled crossing requires zero more wins.
    minimum_pending_wins: int | None
    decisive_win_slots: tuple[int, ...]
    decisive_loss_slots: tuple[int, ...]


class _Tree:
    """Maximum prefix sum of increments, including the empty prefix."""
    def __init__(self, base):
        self.total = array("i", [0]) * (2 * base)
        self.best = array("i", [0]) * (2 * base)

    def pull(self, pos):
        left = pos * 2
        subtotal = self.total[left]
        self.total[pos] = subtotal + self.total[left + 1]
        self.best[pos] = max(self.best[left], subtotal + self.best[left + 1])

    def change(self, pos, delta):
        self.total[pos] += delta
        self.best[pos] = max(0, self.total[pos])
        pos //= 2
        while pos:
            self.pull(pos)
            pos //= 2


class DualGate:
    """Single serialized reducer. Fix a manifest and its final size before use.

    True means some prefix must cross. False means all prefixes must miss.
    None means both completions still exist. The negative answer tests this
    finite run only. It does not establish a statistical null hypothesis.
    """
    def __init__(self, size, threshold=20):
        if type(size) is not int or not 1 <= size < (1 << 31):
            raise ValueError("size must be a positive integer below 2**31")
        if type(threshold) is not int or threshold < 2:
            raise ValueError("threshold must be an integer greater than one")
        self._outcomes = bytearray(size)
        self._base = base = 1 << (size - 1).bit_length()
        self._target = _initial_exponent(threshold)
        self._steps = bytearray(_barrier_steps(size, threshold, self._target))
        self._lower = _Tree(base)
        self._upper = _Tree(base)
        self._valid = True
        for pos, step in enumerate(self._steps, base):
            self._lower.total[pos] = -step
            self._upper.total[pos] = self._upper.best[pos] = 1 - step
        for pos in range(base - 1, 0, -1):
            self._lower.pull(pos)
            self._upper.pull(pos)

    def _check_valid(self):
        if not self._valid:
            raise ValueError("invalid run: conflicting terminal outcomes")

    @property
    def decision(self):
        self._check_valid()
        if self._lower.best[1] >= self._target:
            return True
        if self._upper.best[1] < self._target:
            return False
        return None

    def observe(self, slot, won):
        self._check_valid()
        if type(slot) is not int or not 0 <= slot < len(self._outcomes):
            raise ValueError("slot outside the fixed manifest")
        if type(won) is not bool:
            raise ValueError("terminal outcome must be bool")
        code = 2 if won else 1
        old = self._outcomes[slot]
        if old and old != code:
            self._valid = False
            self._check_valid()
        if not old:
            self._outcomes[slot] = code
            if won:
                self._lower.change(self._base + slot, 1)
            else:
                self._upper.change(self._base + slot, -1)
        return self.decision

    def diagnose(self):
        """O(n) query. List responses which alone would settle an unresolved run."""
        settled = self.decision
        if settled is not None:
            return Diagnostics(0 if settled else None, (), ())

        h = self._target
        known = possible = 0
        minimum = None
        last_one_short = 0
        first_feasible = None
        peak_surplus = 0
        for k, (code, step) in enumerate(zip(self._outcomes, self._steps), 1):
            h += step
            known += code == 2
            possible += code != 1
            if possible < h:
                continue
            if first_feasible is None:
                first_feasible = k
            peak_surplus = max(peak_surplus, possible - h)
            missing = h - known
            minimum = missing if minimum is None else min(missing, minimum)
            if missing == 1:
                last_one_short = k

        def pending_before(length):
            return tuple(i for i in range(length) if self._outcomes[i] == 0)

        decisive_losses = () if peak_surplus else pending_before(first_feasible)
        return Diagnostics(minimum, pending_before(last_one_short), decisive_losses)
