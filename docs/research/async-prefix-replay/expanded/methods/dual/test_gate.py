"""Exhaust the completion cube, including decisive slots and minimum future wins."""
from itertools import product
from random import Random
import unittest

from dual.gate import DualGate


def outcome(labels, threshold):
    wins = 0
    for k, b in enumerate(labels, 1):
        wins += b
        if 3**wins >= threshold * (2**k):
            return True
    return False


def oracle(state, threshold):
    holes = [j for j, b in enumerate(state) if b is None]
    good = []
    bad = []
    for bits in product((False, True), repeat=len(holes)):
        full = list(state)
        for j, b in zip(holes, bits):
            full[j] = b
        (good if outcome(full, threshold) else bad).append(bits)
    status = False if not good else (True if not bad else None)
    minimum = min((sum(bits) for bits in good), default=None)
    yes = no = ()
    if good and bad:
        yes = tuple(slot for j, slot in enumerate(holes) if all(not b[j] for b in bad))
        no = tuple(slot for j, slot in enumerate(holes) if all(b[j] for b in good))
    return status, (minimum, yes, no)


class TestDualGate(unittest.TestCase):
    def test_every_completion(self):
        rng = Random(1957)
        count = 0
        for n, thresholds in ((6, (2,3,5)), (8, (7,20))):
            for threshold in thresholds:
                for state in product((False, True, None), repeat=n):
                    gate = DualGate(n, threshold)
                    order = list(range(n))
                    rng.shuffle(order)
                    for slot in order:
                        if state[slot] is not None:
                            gate.observe(slot, state[slot])
                    status, diagnostics = oracle(state, threshold)
                    self.assertIs(gate.decision, status)
                    self.assertEqual(gate.diagnose(), diagnostics)
                    count += 1
        self.assertEqual(count, 15309)

    def test_initial_bound(self):
        self.assertIs(DualGate(7, 20).decision, False)
        self.assertIsNone(DualGate(8, 20).decision)

    def test_protection(self):
        gate = DualGate(1, 2)
        gate.observe(0, False)
        gate.observe(0, False)
        with self.assertRaises(ValueError):
            gate.observe(0, True)
        with self.assertRaises(ValueError):
            gate.diagnose()
        with self.assertRaises(ValueError):
            gate.observe(0, False)
        for n, threshold in ((0,20), (2, True), (2**31,20), (1,1)):
            with self.assertRaises(ValueError):
                DualGate(n, threshold)
        for slot, won in ((True, False), (2, True), (0, 1)):
            with self.assertRaises(ValueError):
                DualGate(2).observe(slot, won)


if __name__ == '__main__':
    unittest.main()
