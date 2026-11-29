from itertools import product
from random import Random
import unittest

from scale2.sparse_gate import SparseGate, _Barrier
from scale2.test_dual_gate import crossing


class SparseTests(unittest.TestCase):
    def test_certified_barrier(self):
        for threshold in (2, 3, 20, 3**47, (3**800 >> 300)-1, (3**800 >> 300)+1):
            h = _Barrier(threshold)
            for k in (*range(400), 729, 2426, 3909, 10_000):
                e = h(k)
                exact = threshold << k
                self.assertLess(3**(e-1), exact)
                self.assertGreaterEqual(3**e, exact)
        # At k=300 this is much closer to an integer boundary than 50 digits.
        self.assertGreater(h.precision, 50)

    def test_states_and_trees(self):
        for st in product((None, False, True), repeat=7):
            g = SparseGate(len(st), 2)
            for i, x in enumerate(st):
                if x is not None:
                    g.observe(i, x)
            outcomes = {bool(crossing(xs,2))
                        for xs in product(*[(False,True) if x is None else (x,) for x in st])}
            expected = "WAIT" if len(outcomes)==2 else ("YES" if True in outcomes else "NO")
            self.assertEqual(g.status, expected)
            self.assertEqual(g.yes_witness(), crossing([bool(x) for x in st],2))

    def test_shuffled_inserts_and_witness(self):
        rng = Random(323925)
        for threshold in (2, 20, 1000):
            for size in (11, 79, 198, 1121):
                g = SparseGate(size, threshold)
                lo, hi = [False]*size, [True]*size
                ids = list(range(size))
                rng.shuffle(ids)
                for i in ids:
                    won = rng.random()<0.7
                    lo[i] = hi[i] = won
                    yes = crossing(lo, threshold)
                    expected = "YES" if yes else ("WAIT" if crossing(hi,threshold) else "NO")
                    self.assertEqual(g.observe(i, won), expected)
                    self.assertEqual(g.observe(i, won), expected)
                    self.assertEqual(g.yes_witness(), yes)

    def test_trillion_slots_and_conflict(self):
        size = 10**12
        g = SparseGate(size)
        self.assertEqual(g.observe(size-1, False), "WAIT")
        for i in range(1, 11):
            g.observe(i, True)
        self.assertEqual(g.yes_witness(), (11, 10))
        with self.assertRaises(ValueError):
            g.observe(size-1, True)
        with self.assertRaises(ValueError):
            g.yes_witness()
