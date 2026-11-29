"""Run with python -m unittest discover -s study -p test_roster.py."""
from fractions import Fraction
from itertools import combinations
from math import comb
from random import Random
import unittest

from roster import Audit, Plan, _cutoff, draw_sample


def oracle(n, s, k, alpha):
    denominator = comb(n, k)
    tail = 0
    for x in range(min(k, s), max(0, k - (n - s)) - 1, -1):
        tail += comb(s, x) * comb(n - s, k - x)
        if Fraction(tail, denominator) > alpha:
            return x + 1
    raise AssertionError("invalid alpha")


class CutoffTests(unittest.TestCase):
    def test_all_small_populations_with_equalities(self):
        for n in range(2, 19):
            for k in range(1, n):
                for s in range(n + 1):
                    p_all = Fraction(comb(s, min(k, s)) * comb(n - s, k - min(k, s)), comb(n, k))
                    levels = {Fraction(1, 100), Fraction(1, 3), Fraction(1, 2), Fraction(99, 100)}
                    if p_all < 1:
                        levels.update([p_all, p_all - Fraction(1, 10**80)])
                    for alpha in levels:
                        self.assertEqual(_cutoff(n, s, k, alpha), oracle(n, s, k, alpha))

    def test_large_and_near_census(self):
        n = 10**6
        for k in (32, 512, n - 128, n - 1):
            for s in (n // 2, n // 2 - 1):
                alpha = Fraction(1, 400)
                self.assertEqual(_cutoff(n, s, k, alpha), oracle(n, s, k, alpha))

    def test_adversarial_censoring_across_all_looks(self):
        n, looks, alpha = 10, (3, 6, 8), Fraction(1, 2)
        plan = Plan(n, looks, alpha)
        errors = 0
        for s in range(n + 1):
            mistaken = 0
            # A uniform permutation of a fixed roster induces uniform YES positions.
            for yes_positions in combinations(range(n), s):
                yes = [sum(i < k for i in yes_positions) for k in looks]
                no = [k - y for y, k in zip(yes, looks)]
                if s > n // 2:
                    worst_decision = plan.decide([0] * len(looks), no)
                    mistaken += worst_decision == "NO"
                else:
                    worst_decision = plan.decide(yes, [0] * len(looks))
                    mistaken += worst_decision == "YES"
            self.assertLessEqual(Fraction(mistaken, comb(n, s)), alpha)
            errors += mistaken
        self.assertGreater(errors, 0)  # Exercise a genuinely fallible statistical decision.


class ReceiptTests(unittest.TestCase):
    def test_plan_rejects_inconsistent_counts(self):
        p = Plan(21, [5, 10])
        for y, z, totals in [
            ([1], [0], (1, 0)),
            ([2, 1], [0, 0], (2, 0)),
            ([5, 9], [1, 1], (9, 1)),
            ([0, 3], [0, 3], (3, 3)),
            ([0, 3], [0, 0], (2, 1)),
            ([0, 3], [0, 0], (15, 0)),
        ]:
            with self.assertRaises(ValueError):
                p.decide(y, z, totals=totals)

    def test_retry_and_receipt_validation(self):
        audit = Audit(Plan(6, (2,)), [2, 4])
        audit.record(4, True)
        for _ in range(10):
            audit.record(4, True)
        self.assertEqual(audit.decision(), "UNRESOLVED")
        for voter, vote in [(4, False), (8, True), (-1, False), (True, True), (1, 1)]:
            with self.assertRaises(ValueError):
                audit.record(voter, vote)
        self.assertEqual(audit.decision(), "UNRESOLVED")

    def test_roster_validation_and_empty_looks(self):
        for n, looks in [(0, []), (2, [2]), (3, [2, 1]), (3, [1, 1]), (3, [True])]:
            with self.assertRaises(ValueError):
                Plan(n, looks)
        for sample in ([0, 0], [0], [0, 5], [True, 2]):
            with self.assertRaises(ValueError):
                Audit(Plan(5, [2]), sample)
        for n in (1, 2, 7, 8):
            z = n - n // 2
            a = Audit(Plan(n, []), [])
            for i in range(z - 1):
                a.record(i, False)
            self.assertEqual(a.decision(), "UNRESOLVED")
            a.record(z - 1, False)
            self.assertEqual(a.decision(), "NO")
            b = Audit(Plan(n, []), [])
            for i in range(n // 2):
                b.record(i, True)
            self.assertEqual(b.decision(), "UNRESOLVED")
            b.record(n // 2, True)
            self.assertEqual(b.decision(), "YES")

    def test_deterministic_replay_and_sample_indexing(self):
        p = Plan(50, (8, 20, 32), "0.1")
        for seed in range(30):
            rng = Random(seed)
            sample = draw_sample(50, 32, rng)
            self.assertEqual(sample, draw_sample(50, 32, Random(seed)))
            a = Audit(p, sample)
            arrived = {}
            order = list(range(50))
            rng.shuffle(order)
            for who in order:
                arrived[who] = rng.random() < 0.64
                a.record(who, arrived[who])
                y = [sum(arrived.get(v) is True for v in sample[:k]) for k in p.looks]
                z = [sum(arrived.get(v) is False for v in sample[:k]) for k in p.looks]
                yes = sum(arrived.values())
                expected = p.decide(y, z, totals=(yes, len(arrived) - yes))
                self.assertEqual(expected, a.decision())
                if expected != "UNRESOLVED":
                    break

    def test_statistical_issuance_is_sticky(self):
        a = Audit(Plan(100, [10]), list(range(10)))
        for i in range(10):
            a.record(i, True)
        self.assertEqual(a.decision(), "YES")
        for i in range(10, 100):
            a.record(i, False)
        self.assertEqual(a.decision(), "YES")


if __name__ == "__main__":
    unittest.main()
