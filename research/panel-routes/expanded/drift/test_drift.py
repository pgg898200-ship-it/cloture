"""Small exhaustive checks by final-ballot enumeration, independent of mask bounds."""
from itertools import product
import unittest

from drift import certify, exposure, mask, precompute, shock_masks


class DriftTests(unittest.TestCase):

    def test_final_ballot_oracle(self):
        # Enumerate every partial ternary ballot on five voters, including missing
        # entries. Two moved voters share a passage through the new route.
        labels = "ABC"
        partial = list(product((*labels,"[invalid]"), repeat=5))
        completions = []
        for values in product(labels,repeat=5):
            counts = sorted(((values.count(l),l) for l in labels),reverse=True)
            winner = counts[0][1] if counts[0][0]>counts[1][0] else None
            completions.append((values,winner))
        rows = [{"votes":v,"target":"A"} for v in partial]
        safe,_=precompute(rows)
        domains = (mask((0,1)),mask((2,)),mask((3,4)))
        moved = mask((3,4))
        for k in range(3):
            got=certify(safe,domains,moved,k)
            for i,original in enumerate(partial):
                outcomes=set()
                for vals,winner in completions:
                    changed=mask(j for j,(prev,v) in enumerate(zip(original,vals))
                                 if prev!="[invalid]" and prev!=v)
                    # A completion is legal when there is some route outside
                    # which all changed observations are moved and at most k.
                    if any(not (changed & ~d & ~moved) and
                           (changed & ~d).bit_count()<=k for d in domains):
                        outcomes.add(winner)
                expect=len(outcomes)==1 and None not in outcomes
                self.assertEqual(bool(got>>i & 1),expect,(original,k,outcomes))

    def test_unanimous_exposure(self):
        for domains in ((15,48,192,768),(7,56,960),(3,12,48,192,768)):
            for moved in range(1024):
                for k in range(4):
                    e=exposure(domains,moved,k)
                    self.assertEqual(e,max(s.bit_count() for s in shock_masks(domains,moved,k)))


if __name__ == "__main__":
    unittest.main()
