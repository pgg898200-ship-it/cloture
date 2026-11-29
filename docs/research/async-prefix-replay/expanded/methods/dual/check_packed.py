"""Cross-check the packed reducer against brute-force completion labels."""
from itertools import product
from pathlib import Path
from random import Random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dual.test_gate import oracle
from scale2.dual_gate import DualGate
from scale2.sparse_gate import SparseGate

rng = Random(5932)
checked = 0
for n, threshold in ((6,2), (6,3), (6,5), (8,7), (8,20)):
    for state in product((False, True, None), repeat=n):
        gate = DualGate(n, threshold)
        sparse = SparseGate(n, threshold)
        order = list(range(n))
        rng.shuffle(order)
        for slot in order:
            if state[slot] is not None:
                gate.observe(slot, state[slot])
                sparse.observe(slot, state[slot])
        truth, _ = oracle(state, threshold)
        if gate.status != {True:'YES', False:'NO', None:'WAIT'}[truth]:
            raise AssertionError((truth,gate.status))
        if sparse.status != gate.status:
            raise AssertionError((sparse.status,gate.status))
        checked += 1
print(f'{checked} partial states matched the independent completion oracle in both packed and sparse monitors.')
