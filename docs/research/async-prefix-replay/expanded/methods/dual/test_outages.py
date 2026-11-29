from fractions import Fraction
from itertools import combinations, product
import unittest

from bench.replay import boundaries
from dual.outages import probabilities
from dual.test_gate import oracle


class TestOutages(unittest.TestCase):
    def test_swap_and_probability(self):
        count = 0
        swaps = 0
        for n,threshold in ((5,2),(6,3),(7,7)):
            h = boundaries(n,threshold)
            p = Fraction(3,5)
            for m in range(1,n):
                for holes in combinations(range(n),m):
                    missing = set(holes)
                    seen = [i for i in range(n) if i not in missing]
                    mass = {True:Fraction(),False:Fraction(),None:Fraction()}
                    for labels in product((False,True), repeat=len(seen)):
                        state = [None]*n
                        for j,b in zip(seen,labels):
                            state[j] = b
                        answer,_ = oracle(state,threshold)
                        w = sum(labels)
                        mass[answer] += p**w * (1-p)**(len(labels)-w)
                        for j in holes:
                            for i in seen:
                                if i >= j:
                                    continue
                                swap = state.copy()
                                swap[i],swap[j] = swap[j],swap[i]
                                result,_ = oracle(swap,threshold)
                                self.assertFalse(answer is None and result is not None)
                                swaps += 1
                    dp = probabilities(n,h,missing,p)
                    self.assertEqual(mass, {True:dp['yes'],False:dp['no'],None:dp['ambiguous']})
                    count += 1
        self.assertEqual(count,218)
        self.assertGreater(swaps,1000)


if __name__ == '__main__':
    unittest.main()
