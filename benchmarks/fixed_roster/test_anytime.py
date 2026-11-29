from fractions import Fraction
from itertools import combinations
from math import comb
from random import Random
import unittest

from anytime import AnytimePlan, AnytimeAudit, _Margins


def direct(n, null, draw, yes, alts, risk):
    if yes > null:
        return True
    if draw - yes > n - null:
        return False
    masses = [comb(k, yes) * comb(n - k, draw - yes) for k in (null, *alts)]
    return Fraction(sum(masses[1:]), len(alts) * masses[0]) * risk >= 1


class AnytimeTests(unittest.TestCase):
    def test_every_boundary_against_direct_integer_likelihoods(self):
        for n in range(1, 32):
            for looks in (range(1, n + 1), range(3, n + 1, 4)):
                for rounding in ("ceil", "nearest"):
                    p = AnytimePlan(n, looks, "0.2", (55, 65, 95), rounding)
                    for null, cuts in ((n // 2, p.yes_cutoffs), ((n-1) // 2, p.no_cutoffs)):
                        alts = [max(null + 1, (n*x+99)//100 if rounding == "ceil" else
                                    round(Fraction(n*x, 100))) for x in p.grid]
                        if rounding == "nearest":
                            alts = sorted(set(alts))
                        for k, cutoff in zip(p.looks, cuts):
                            for yes in range(k+1):
                                self.assertEqual(yes >= cutoff, direct(n, null, k, yes, alts, p.alpha))

    def test_suffix_tree_matches_dense_counts_with_padding(self):
        rng = Random(519)
        for m in range(1, 36):
            cuts = [rng.randint(0, 128) for _ in range(m)]
            tree = _Margins(cuts)
            scores = [-c for c in cuts]
            for _ in range(200):
                j = rng.randrange(m)
                for i in range(j, m):
                    scores[i] += 1
                self.assertEqual(tree.arrive(j), max(scores) >= 0)
                self.assertEqual(tree.maximum[1], max(scores))

    def test_exact_envelope_under_adversarial_delays(self):
        n = 12
        p = AnytimePlan(n, range(1, n+1), "0.2")
        all_errors = 0
        for total_yes in range(n+1):
            errors = 0
            truth = total_yes > n//2
            for yes_positions in combinations(range(n), total_yes):
                positives = set(yes_positions)
                # Reveal only the category that could cause an error. Revealing
                # fewer adverse votes can only shrink the false-certificate event.
                audit = AnytimeAudit(p, list(range(n)))
                for voter in reversed(range(n)):
                    vote = voter in positives
                    if vote != truth:
                        audit.record(voter, vote)
                if audit.decision() == ("NO" if truth else "YES"):
                    errors += 1
            self.assertLessEqual(Fraction(errors, comb(n, total_yes)), p.alpha)
            all_errors += errors
        self.assertGreater(all_errors, 0)

    def test_missing_or_repeated_receipts_and_tie(self):
        plan = AnytimePlan(30, (5, 10))
        audit = AnytimeAudit(plan, list(range(10)))
        for i in range(15):
            voter = 15 + i
            audit.record(voter, False)
            self.assertEqual(audit.record(voter, False), "NO" if i == 14 else "UNRESOLVED")
        with self.assertRaises(ValueError):
            audit.record(15, True)
        with self.assertRaises(ValueError):
            audit.decision()

    def test_delayed_crossing_matches_scan_of_confirmed_counts(self):
        rng = Random(267)
        for looks in ((), (2, 8, 13), tuple(range(1, 26))):
            plan = AnytimePlan(25, looks, "0.1")
            for _ in range(50):
                sample = rng.sample(range(25), max(looks, default=0))
                audit = AnytimeAudit(plan, sample)
                values = {}
                for i in rng.sample(range(25), 25):
                    values[i] = bool(rng.getrandbits(1))
                    y = sum(values.values())
                    z = len(values) - y
                    verdict = "YES" if y >= 13 else "NO" if z >= 13 else "UNRESOLVED"
                    if verdict == "UNRESOLVED":
                        for k, cy, cz in zip(looks, plan.yes_cutoffs, plan.no_cutoffs):
                            if sum(values.get(v) is True for v in sample[:k]) >= cy:
                                verdict = "YES"
                                break
                            if sum(values.get(v) is False for v in sample[:k]) >= cz:
                                verdict = "NO"
                                break
                    self.assertEqual(audit.record(i, values[i]), verdict)
                    if verdict != "UNRESOLVED":
                        break
