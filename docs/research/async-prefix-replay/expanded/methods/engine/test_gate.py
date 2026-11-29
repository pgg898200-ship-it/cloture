import itertools
import random
import unittest

from gate import PrefixGate, _barrier_steps


def first_witness(values, threshold):
    wins = 0
    for k, value in enumerate(values, 1):
        wins += value is True
        if 3 ** wins >= threshold << k:
            return k, wins
    return None


class TestGate(unittest.TestCase):
    def test_every_partial_state(self):
        for threshold in (2, 3, 5, 20):
            for state in itertools.product((None, False, True), repeat=7):
                gate = PrefixGate(len(state), threshold)
                for slot in reversed(range(len(state))):
                    if state[slot] is not None:
                        gate.observe(slot, state[slot])
                self.assertEqual(gate.certificate(), first_witness(state, threshold))

    def test_random_order_stream(self):
        rng = random.Random(386)
        for size in [1, 2, 8, 15, 63, 100, 257]:
            for threshold in [2, 20, 1024]:
                seen = [None] * size
                slots = list(range(size))
                rng.shuffle(slots)
                gate = PrefixGate(size, threshold)
                for slot in slots:
                    seen[slot] = rng.random() < 0.9
                    expect = first_witness(seen, threshold)
                    self.assertEqual(gate.observe(slot, seen[slot]), expect is not None)
                    self.assertEqual(gate.certificate(), expect)
                    self.assertEqual(gate.observe(slot, seen[slot]), expect is not None)

    def test_barrier_exact(self):
        for threshold in [2, 20, 10**40, 3**60 - 1, 3**60, 3**60 + 1,
                          (3**800 >> 300) - 1, (3**800 >> 300) + 1]:
            power = 1
            while power < threshold:
                power *= 3
            for k, rise in enumerate(_barrier_steps(1500, threshold), 1):
                power *= 3 ** rise
                target = threshold << k
                self.assertLess(power // 3, target)
                self.assertGreaterEqual(power, target)

    def test_universal_completion(self):
        # Use independent complete trajectories, including all assignments
        # of missing wins. This checks the strongest forced-crossing claim.
        for st in itertools.product((None, False, True), repeat=5):
            missing = [i for i, x in enumerate(st) if x is None]
            gate = PrefixGate(len(st), 2)
            for i, x in enumerate(st):
                if x is not None:
                    gate.observe(i, x)
            crosses = []
            for assignment in itertools.product((False, True), repeat=len(missing)):
                full = list(st)
                for i, x in zip(missing, assignment):
                    full[i] = x
                crosses.append(first_witness(full, 2) is not None)
            self.assertEqual(gate.crossed, all(crosses))

    def test_inputs_and_conflicts(self):
        for size, threshold in [(0,20), (-1,20), (True,20), (1,1), (1,2.5)]:
            with self.assertRaises(ValueError):
                PrefixGate(size, threshold)
        gate = PrefixGate(9)
        for name in ["size", "threshold"]:
            with self.assertRaises(AttributeError):
                setattr(gate, name, 30)
        for slot, win in [(-1,True),(9,True),(1.0,True),(False,True),(1,1),(1,None)]:
            with self.assertRaises(ValueError):
                gate.observe(slot, win)
        for slot in range(8):
            gate.observe(slot, True)
        self.assertEqual(gate.certificate(), (8, 8))
        with self.assertRaisesRegex(ValueError, "conflicting"):
            gate.observe(4, False)
        for fn in [lambda: gate.crossed, gate.witness, gate.certificate, lambda: gate.observe(4,True)]:
            with self.assertRaisesRegex(ValueError, "conflicting"):
                fn()


if __name__ == "__main__":
    unittest.main()
