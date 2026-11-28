"""Run: python -m unittest -v test_pessimistic (Python 3.10+)."""
from fractions import Fraction
from functools import lru_cache
from itertools import product
import unittest

from pessimistic import BinaryCompletionBound


@lru_cache(maxsize=None)
def exact(n, support):
    # Independent integer-arithmetic oracle for the public four-bet mixture.
    return Fraction(sum((16+b)**support * (16-b)**(n-support) for b in (1,2,4,8)),
                    4 * 16**n)


class CompletionBoundTests(unittest.TestCase):
    def test_compiled_thresholds_against_exact_rationals(self):
        for delta in (0.05, 0.4, 0.9):
            target = 2 / Fraction(str(delta))
            rule = BinaryCompletionBound(128, delta=delta, checkpoints=range(1,129))
            for n, required in zip(rule.sizes, rule._limits):
                first = next((s for s in range(n+1) if exact(n,s)>=target), n+1)
                self.assertEqual(required, first)

    def test_every_partial_assignment_and_completion(self):
        # -1 is unresolved. Exhaust all 3**8 subsets/labels and all completions.
        n = 8
        for partial in product((-1,0,1), repeat=n):
            ones = partial.count(1)
            missing = partial.count(-1)
            upper = n-partial.count(0)
            lower_mass = exact(n,ones)
            for fill in product((0,1), repeat=missing):
                s = ones+sum(fill)
                self.assertGreaterEqual(exact(n,s), lower_mass)
                self.assertGreaterEqual(exact(n,n-s), exact(n,n-upper))
            rule = BinaryCompletionBound(n,delta=0.9,checkpoints=[n])
            for i, val in enumerate(partial):
                if val >= 0:
                    rule.observe(i,val)
            dec = rule.decision()
            if dec.winner is not None:
                self.assertGreaterEqual(exact(n,dec.support), Fraction(20,9))
                self.assertLessEqual(dec.missing,n-dec.support)
                self.assertEqual(dec.winner,1 if lower_mass>=Fraction(20,9) else 0)

    def test_anytime_null_over_all_outcome_sequences(self):
        # Two simultaneous adversarial schedules: reveal each possible candidate's
        # supporters first. Across all orders, a direction can be reported only
        # if some full-index prefix crosses; a supporters-first ordering attains
        # this bound for that direction. Under an IID fair coin, count all paths.
        n = 12
        delta = 0.2
        false_paths = 0
        for path in product((0,1), repeat=n):
            prefix_cross = any(exact(k,path[:k].count(c))>=10
                               for k in range(1,n+1) for c in (0,1))
            any_claim = False
            for c in (0,1):
                rule = BinaryCompletionBound(n,delta=delta,checkpoints=range(1,n+1))
                order = sorted(range(n),key=lambda i: path[i]!=c)
                for i in order:
                    d=rule.observe(i,path[i])
                    if d.winner is not None:
                        self.assertGreaterEqual(exact(d.prefix_size,path[:d.prefix_size].count(d.winner)),10)
                        any_claim=True
                        break
            self.assertEqual(any_claim,prefix_cross)
            false_paths += any_claim
        self.assertGreater(false_paths,0)
        self.assertLessEqual(Fraction(false_paths,2**n),Fraction(1,5))
        print(f"Fair-coin paths with any possible false crossing, N=12, delta=0.2: {false_paths}/4096")

    def test_default_checkpoints_exact_null_crossing_probability(self):
        # Track integer path counts for a fair coin. Removing paths at their
        # first full-prefix crossing counts the union over both directions and
        # every deadline or reveal order, including simultaneous inspection.
        rule = BinaryCompletionBound(128)
        cutoffs = dict(zip(rule.sizes, rule._limits))
        active = {0: 1}
        for n in range(1,129):
            following = {}
            for support, paths in active.items():
                for new_support in (support,support+1):
                    if n in cutoffs and max(new_support,n-new_support)>=cutoffs[n]:
                        continue
                    following[new_support] = following.get(new_support,0) + paths
            active = following
        risk = 1 - Fraction(sum(active.values()), 2**128)
        self.assertEqual(risk, Fraction(225980882981490829297853340317350683,
                                        42535295865117307932921825928971026432))
        self.assertLess(risk, Fraction(1,20))
        print(f"Fair-coin crossing probability over 2**128 index paths, delta=0.05: {float(risk):.9f}")

    def test_straggler_and_delivery_integrity(self):
        rule = BinaryCompletionBound(1024)
        for i in range(1,16):
            d = rule.observe(i,1)
            self.assertEqual(rule.observe(i,1),d)
        self.assertEqual((d.winner,d.prefix_size,d.support,d.missing),(1,16,15,1))
        with self.assertRaises(ValueError): rule.observe(1,0)
        for i,y in [(1024,0),(-1,1),(0,True),(1,2)]:
            with self.assertRaises(ValueError): rule.observe(i,y)


if __name__ == "__main__":
    unittest.main()
