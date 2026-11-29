"""Independent brute-force check of decision certainty with only binned counts.

For each 3-state partial assignment, enumerate all completing binary sequences,
then union their decisions across every permutation having the same within-bin
(win, loss) counts. A unanimous union is the exact decision from this summary.
"""

import json
from collections import defaultdict
from functools import lru_cache
from itertools import product

import numpy as np
from analyze_hpc import CAPITAL, boundaries, sparse_classify


def full(bits):
    score = denom = 1
    for bit in bits:
        denom *= 2
        if bit:
            score *= 3
        if score >= CAPITAL * denom:
            return 1
    return -1


def check(n, cuts):
    worlds = {tuple(w): full(w) for w in product([0, 1], repeat=n)}
    outcomes = defaultdict(set)
    samples = {}

    @lru_cache(None)
    def completions(w):
        if -1 not in w:
            return {worlds[w]}
        i = w.index(-1)
        return completions(w[:i] + (0,) + w[i + 1 :]) | completions(
            w[:i] + (1,) + w[i + 1 :]
        )

    for partial in product([-1, 0, 1], repeat=n):
        intervals = zip([0] + cuts[:-1], cuts)
        bins = tuple(
            (partial[l:r].count(1), partial[l:r].count(0)) for l, r in intervals
        )
        outcomes[bins].update(completions(partial))
        samples[bins] = partial
    keys = list(samples)
    a = np.array([samples[k] for k in keys])
    decisions = sparse_classify(a >= 0, a == 1, boundaries(n), cuts)
    for k, d in zip(keys, decisions):
        expected = next(iter(outcomes[k])) if len(outcomes[k]) == 1 else 0
        assert expected == d, (n, cuts, k, expected, d)
    return dict(n=n, cuts=cuts, partial_assignments=3**n, distinct_histograms=len(keys))


if __name__ == "__main__":
    print(
        json.dumps(
            [check(9, c) for c in ([9], [3, 6, 9], [4, 8, 9], list(range(1, 10)))],
            indent=2,
        )
    )
