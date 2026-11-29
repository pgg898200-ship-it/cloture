"""Independent spot checks by constructing entire counterfactual ballots."""
from collections import Counter
from itertools import combinations
import gzip
import json
from pathlib import Path
import random
import sys

from study import LABELS, MODEL_DOMAINS, Trace, menus


def winners(ballots):
    counts = Counter(ballots)
    if not counts:
        return set()
    high = max(counts.values())
    return {key for key,value in counts.items() if value == high}


def check(votes, failures, erase):
    possible = None
    for failure in failures:
        for rival in LABELS:
            total = []
            for i,v in enumerate(votes):
                if i in failure and erase:
                    continue
                total.append(rival if (i in failure or v == '[invalid]') else v)
            ws = winners(total)
            if len(ws) != 1:
                return False
            if possible is None:
                possible = ws
            elif possible != ws:
                return False
    return True


def run(path):
    data = json.loads(gzip.decompress(Path(path).read_bytes()))
    rng = random.Random(37072)
    # Half of each stratified sample prioritizes disagreement and invalid slots.
    rows = []
    for language in sorted({r['language'] for r in data['rows']}):
        subset = [r for r in data['rows'] if r['language'] == language]
        dissent = [r for r in subset if len(set(r['votes']))>1]
        rows.extend(rng.sample(subset,5)+rng.sample(dissent,5))
    models = data['models']
    trace = Trace(rows,models)
    domains = [[set(i for i,m in enumerate(models) if MODEL_DOMAINS[m][j]==name)
                for name in sorted({MODEL_DOMAINS[m][j] for m in models})] for j in [0,1]]
    old,dev = domains
    mask = lambda group: sum(1 << i for i in group)
    cases = [old, [{i} for i in range(10)], [{0,6}]+[{i} for i in range(10) if i not in (0,6)]]
    for _ in range(5):
        perm = rng.sample(range(10),10)
        cases.append([set(perm[i:i+2]) for i in range(0,10,2)])
    queries = 0
    for routes in cases:
        policies = {'route':routes, 'developer':dev, 'either':routes+dev,
                    'mixed':[a|b for a in routes+[set()] for b in dev+[set()]],
                    'any_two':[a|b for a,b in combinations(routes+dev+[set(),set()],2)]}
        vectormenu = menus(tuple(map(mask,routes)),tuple(map(mask,dev)))
        for fault,failures in policies.items():
            for erase in (True,False):
                cert = trace.test(vectormenu[fault],not erase)
                for i,row in enumerate(rows):
                    actual = bool(cert & (1<<i))
                    expected = check(row['votes'],[set()]+failures,erase)
                    if expected != actual:
                        raise AssertionError((fault,erase,routes,row))
                    queries+=1
    print(f"{queries} agreement checks on {len(rows)} sampled question-language entries, "
          f"{len(cases)} layouts, five fault policies, both erasure and rewrite")


if __name__=='__main__':
    run(sys.argv[1])
