import itertools
import random
import unittest

from scale2.dual_gate import DualGate, _PEAK


def crossing(bits, threshold):
    wins = 0
    for k, win in enumerate(bits, 1):
        wins += win
        if 3**wins >= threshold << k:
            return k, wins
    return None


class TestPackedDualGate(unittest.TestCase):
    def test_all_completions(self):
        for n in (3, 6, 8):
            threshold = 20 if n == 8 else 2
            for state in itertools.product((None, False, True), repeat=n):
                gate = DualGate(n, threshold)
                for i in reversed(range(n)):
                    if state[i] is not None:
                        gate.observe(i, state[i])
                completions = itertools.product(*[(False, True) if x is None else (x,) for x in state])
                results = {bool(crossing(x, threshold)) for x in completions}
                expected = "WAIT" if len(results) == 2 else ("YES" if True in results else "NO")
                self.assertEqual(expected, gate.status)
                self.assertEqual(crossing([bool(x) for x in state], threshold), gate.yes_witness())

    def test_byte_table(self):
        for b in range(256):
            for w in range(256):
                sums = [0]
                for shift in range(8):
                    sums.append(sums[-1] + ((w >> shift) & 1) - ((b >> shift) & 1))
                self.assertEqual(max(sums), _PEAK[(b << 8) | w])

    def test_blocks_padding_and_order(self):
        rng = random.Random(88201)
        for n in (7, 8, 9, 127, 128, 129, 256, 257, 450):
            for threshold in (2, 20, 2**50):
                gate = DualGate(n, threshold)
                low = [False] * n
                high = [True] * n
                slots = list(range(n))
                rng.shuffle(slots)
                for i in slots:
                    win = rng.random() < 0.7
                    low[i] = high[i] = win
                    expected_low = crossing(low, threshold)
                    status = "YES" if expected_low else ("WAIT" if crossing(high, threshold) else "NO")
                    self.assertEqual(gate.observe(i, win), status)
                    self.assertEqual(gate.observe(i, win), status)
                    self.assertEqual(gate.yes_witness(), expected_low)
                self.assertNotEqual(gate.status, "WAIT")

    def test_invalid(self):
        for size, threshold in [(0, 20), (3, True), (False, 2), (8, 1)]:
            with self.assertRaises(ValueError):
                DualGate(size, threshold)
        gate = DualGate(15)
        for slot, outcome in [(2, 1), (True, False), (-1, True), (15, True)]:
            with self.assertRaises(ValueError):
                gate.observe(slot, outcome)
        gate.observe(0, False)
        with self.assertRaises(ValueError):
            gate.observe(0, True)
        with self.assertRaises(ValueError):
            gate.yes_witness()
        with self.assertRaises(ValueError):
            gate.observe(1, True)


if __name__ == "__main__":
    unittest.main()
