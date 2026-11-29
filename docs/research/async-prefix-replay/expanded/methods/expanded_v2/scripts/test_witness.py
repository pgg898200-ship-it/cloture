from itertools import combinations, product
import unittest
from witness import receipt, verifies

def full(slots, threshold):
    pos=0
    for k,bit in enumerate(slots,1):
        pos+=bit
        if 3**pos >= threshold*2**k:
            return 'yes'
    return 'no'

class Receipts(unittest.TestCase):
    def test_minimality(self):
        for n,t in ((5,2),(6,3),(7,5),(8,20)):
            full_worlds = list(product((False,True),repeat=n))
            labels=[full(w,t) for w in full_worlds]
            # For every partial state, collect the complete decisions still possible.
            reference={}
            for slots in product((False,True,None),repeat=n):
                answers={lbl for w,lbl in zip(full_worlds,labels)
                         if all(x is None or x==y for x,y in zip(slots,w))}
                reference[slots]=answers.pop() if len(answers)==1 else 'wait'
            for slots,expected in reference.items():
                status,ids=receipt(slots,t)
                self.assertEqual(status,expected)
                if status=='wait': continue
                self.assertTrue(verifies(n,status,[(i,slots[i]) for i in ids],t))
                if ids:
                    fixed=[i for i,v in enumerate(slots) if v is not None]
                    for kept in combinations(fixed,len(ids)-1):
                        subset=tuple(s if i in kept else None for i,s in enumerate(slots))
                        self.assertEqual(reference[subset],'wait')

    def test_malformed_receipts(self):
        self.assertFalse(verifies(10,'yes',[(1,True)]*8))
        self.assertFalse(verifies(10,'no',[(-1, False)]))
        self.assertFalse(verifies(10,'no',[(4, True)]))
        self.assertTrue(verifies(3,'no',[]))
if __name__=='__main__':
    unittest.main()
