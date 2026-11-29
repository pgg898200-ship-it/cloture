"""Bound inference on recorded ballots when rerouted calls may answer differently.

python drift.py --fixture ../multilingual/votes.json.gz --output results.json
Requires NumPy for batch evaluation. All labels have equal weight, and the
winner must be strict in every admissible completion.
"""
import argparse
from collections import Counter
from functools import cache
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

GATEWAY = {"claude-haiku-5-5", "claude-sonnet-5-5", "gemini-3.8-flash",
           "gpt-6-luna", "gpt-6.1-sol"}
LABELS = tuple("ABCDEFGHIJ")
# Slots retained on original routes; sizes of new routes. All eligible
# assignments are checked; attachment of new route names has no effect.
LAYOUTS = [
    ((5,5), ()),
    ((4,4), (2,)),
    ((4,3), (3,)),
    ((3,3), (4,)),
    ((3,3), (2,2)),
    ((3,2), (3,2)),
    ((3,2), (2,2,1)),
    ((2,2), (2,2,2)),
    ((1,1), (1,)*8),
]


def mask(indices):
    return sum(1 << i for i in indices)


@cache
def subsets(eligible, k):
    ids = [i for i in range(eligible.bit_length()) if eligible >> i & 1]
    return tuple(mask(row) for row in combinations(ids, min(k,len(ids))))


def shock_masks(domains, moved, k):
    """One arbitrary route plus up to k other moved slots; all loss is monotone."""
    for domain in domains:
        for extra in subsets(moved & ~domain, k):
            yield domain | extra


def exposure(domains, moved, k):
    return max(d.bit_count() + min(k,(moved & ~d).bit_count()) for d in domains)


def new_partitions(ids, sizes):
    """Enumerate only distinct assignments of voters to unlabeled same-size groups."""
    if not sizes:
        yield ()
        return
    size = sizes[0]
    for group in combinations(ids, size):
        rest = tuple(i for i in ids if i not in group)
        # Groups are in nonincreasing size order. Order equal-size groups by
        # their least member. They otherwise represent the same partition.
        for tail in new_partitions(rest, sizes[1:]):
            if tail and sizes[1] == size and group[0] > tail[0][0]:
                continue
            yield (group,) + tail


def layouts(original, keep, new):
    indices = tuple(range(len(original)))
    first = tuple(i for i in indices if original[i] == 0)
    second = tuple(i for i in indices if original[i] == 1)
    for a,b in dict.fromkeys((keep,tuple(reversed(keep)))):
        for fixed_a in combinations(first,a):
            for fixed_b in combinations(second,b):
                moved_ids = tuple(i for i in indices if i not in fixed_a and i not in fixed_b)
                for groups in new_partitions(moved_ids,new):
                    route = list(original)
                    for label, members in enumerate(groups,2):
                        for i in members:
                            route[i] = label
                    yield "".join(map(str,route)), tuple(map(mask,(fixed_a,fixed_b)+groups)), mask(moved_ids)


def packed(flags):
    return int.from_bytes(np.packbits(flags,bitorder="little").tobytes(), "little")


def precompute(rows):
    """For each subset made free, compute which recorded leaders always win."""
    n = len(rows[0]["votes"])
    votes = np.array([r["votes"] for r in rows])
    if votes.shape != (len(rows),n) or not np.isin(votes, (*LABELS,"[invalid]")).all():
        raise ValueError("bad vote matrix")
    flags = votes[:,:,None] == np.array(LABELS)
    leaders = flags.sum(axis=1).argmax(axis=1)
    gold_wrong = packed(np.array(LABELS)[leaders] != [r["target"] for r in rows])
    safe = []
    for lost in range(1<<n):
        if 2*lost.bit_count() >= n:
            safe.append(0)
            continue
        retained = [i for i in range(n) if not lost >> i & 1]
        scores = flags[:,retained,:].sum(axis=1,dtype=np.int16)
        free = n-scores.sum(axis=1)
        lead = scores[np.arange(len(rows)),leaders].copy()
        scores[np.arange(len(rows)),leaders] = -1
        safe.append(packed(lead > free + scores.max(axis=1)))
    return safe,gold_wrong


def certify(safe, domains, moved, k):
    if 2*exposure(domains,moved,k) >= (sum(d.bit_count() for d in domains)):
        return 0
    result = safe[0]
    for affected in shock_masks(domains,moved,k):
        result &= safe[affected]
    return result


def span(values):
    return [min(values), max(values)]


def run(path):
    raw=path.read_bytes()
    data=json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)
    models=data["models"]
    if len(models) != 10 or len(GATEWAY.intersection(models))!=5 or models!=sorted(set(models)):
        raise ValueError("unexpected model roster")
    rows=data["rows"]
    language=np.array([r.get("language","en") for r in rows])
    languages={key:packed(language==key) for key in sorted(set(language))}
    all_items=(1<<len(rows))-1
    correct=Counter()
    for r in rows:
        correct[r.get("language","en")]+=1
    safe,wrong=precompute(rows)
    original=tuple(0 if m in GATEWAY else 1 for m in models)
    results=[]
    for keep,new in LAYOUTS:
        assignments=list(layouts(original,keep,new))
        assert len({s for s,_,_ in assignments})==len(assignments)
        result={"retained": list(keep),"new_domains":list(new),
                "assignments":len(assignments),"fixed_vector":assignments[0][0],"drift":[]}
        moved_count=sum(new)
        for k in sorted({0,1,2,3,moved_count} & set(range(moved_count+1))):
            limits=[]
            outputs=[]
            for vector,domains,moved in assignments:
                limits.append(exposure(domains,moved,k))
                outputs.append(certify(safe,domains,moved,k))
            assert len(set(limits))==1
            stats={}
            for name,slice_mask in {"all":all_items,**languages}.items():
                covered=[(o&slice_mask).bit_count() for o in outputs]
                errors=[(o&slice_mask&wrong).bit_count() for o in outputs]
                stats[name]={"covered_range":span(covered),"wrong_range":span(errors),
                             "fixed_covered":covered[0],"fixed_wrong":errors[0]}
            result["drift"].append({"k":k,"max_exposed":limits[0],"by_language":stats})
        results.append(result)
    return {"source_dataset":data["dataset"],"source_revision":data["revision"],
            "fixture_file_sha256":sha256(raw).hexdigest(),"matrix_rows":len(rows),
            "items_per_language":dict(sorted(correct.items())),"model_order":models,
            "base":"".join(map(str,original)),"results":results}


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixture",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    args.output.write_text(json.dumps(run(args.fixture),indent=2)+"\n")
