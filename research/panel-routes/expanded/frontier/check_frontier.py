"""Independent replay check of stored frontier, using ordinary vote counters.

python check_frontier.py --fixture ../multilingual/votes.json.gz --out results
"""
import argparse
from collections import Counter
import csv
import gzip
from itertools import product
import json
from pathlib import Path
from random import Random

from frontier import LABELS, load_fixture


def stable(row, vector):
    votes = row["votes"]
    totals = Counter(v for v in votes if v != "[invalid]")
    if not totals:
        return False
    leader = min(totals, key=lambda c: -totals[c])
    for failed in set(vector):
        survived = Counter(v for v,g in zip(votes,vector) if g!=failed and v!="[invalid]")
        extra = len(vector) - sum(survived.values())
        if any(survived[leader] <= survived[c] + extra for c in LABELS if c != leader):
            return False
    return True


def check(fixture, out):
    models, rows, langs, keys, train, _ = load_fixture(fixture)
    meta=json.loads((out/"meta.json").read_text())
    # Independent layout combinatorics for every cost cell with labeled paths.
    counts=Counter()
    for v in product("0123",repeat=10):
        costs=sum(a!=b for a,b in zip(v,meta["original_vector"]))
        counts[costs,len(set(v)-set("01"))]+=1
    frontier=list(csv.DictReader((out/"frontier.csv").open()))
    for rec in frontier:
        new,moves=map(int,[rec["max_new"],rec["max_moves"]])
        assert int(rec["labeled_layouts"])==sum(n for (c,d),n in counts.items() if c<=moves and d<=new)
    tables=list(csv.DictReader((out/"transfer.csv").open()))
    for rec in tables:
        if rec["split"]!="heldout_ids":
            continue
        j=langs.index(rec["language"])
        selected=[rows[len(keys)*j+i] for i,k in enumerate(keys) if k not in train]
        for field, prefix in [("learned","train"),("balanced","blind")]:
            good=[r for r in selected if stable(r,meta[field])]
            assert len(good)==int(rec[prefix+"_certified"])
            assert sum(Counter(r["votes"]).most_common()[0][0]!=r["target"] for r in good)==int(rec[prefix+"_wrong"])

    # Choose partitions using a fixed RNG, then recompute every stored score on
    # several real-language slices by direct single-domain failure enumeration.
    with gzip.open(out/"partitions.csv.gz","rt") as f:
        raw=list(csv.DictReader(f))
    assert len(raw)==43947
    rng=Random(9388)
    sample=rng.sample(raw,20)
    sample.append(next(r for r in raw if r["shape"]=="3-3-2-2"))
    checked=0
    for rec in sample:
        masks=[int(rec["mask"+str(j)]) for j in range(1,5)]
        vec=''.join(str(next(j for j,m in enumerate(masks) if m>>i&1)) for i in range(10))
        for j,l in enumerate(langs):
            actual=sum(stable(r,vec) for r in rows[j*len(keys):(j+1)*len(keys)])
            assert actual==int(rec["all_"+l]),(vec,l,actual,rec)
            checked+=len(keys)
    print(f"All budget-cell layout counts verified independently. Both held-out designs checked in {len(langs)} languages. "
          f"{checked} row/partition stability checks agree.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    check(a.fixture,a.out)
