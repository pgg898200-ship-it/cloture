"""Independently recount the fixed assignments, using only the standard library.

For every rival and failed route, compute the margin among surviving resolved
votes and spend the extra drift budget on leader votes first (two margin
points), then other reported labels distinct from the rival (one point).
UNKNOWN and already failed slots do not receive a second contribution.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

CANDIDATES=tuple("ABCDEFGHIJ")


def encode(row):
    members={l:0 for l in CANDIDATES}
    unknown=0
    for i,label in enumerate(row["votes"]):
        if label=="[invalid]":
            unknown |= 1<<i
        else:
            members[label] |= 1<<i
    counts={l:m.bit_count() for l,m in members.items()}
    leader=max(counts,key=counts.get)
    return members,unknown,leader,row["target"],row.get("language","en")


def strict(row, groups, moved, k, all_slots):
    members,unknown,leader,_,_ = row
    a=members[leader]
    for failed in groups:
        retained=all_slots & ~(failed|unknown)
        free=(all_slots ^ retained).bit_count()
        seen_a=(retained & a).bit_count()
        can_change=retained & moved
        switched=min(k,(can_change & a).bit_count())
        for rival,b in members.items():
            if rival==leader:
                continue
            third=(can_change & ~(a|b)).bit_count()
            loss=2*switched+min(k-switched,third)
            if seen_a - (retained & b).bit_count() - free - loss <= 0:
                return False
    return True


def run(fixture,reference):
    raw=fixture.read_bytes()
    data=json.loads(gzip.decompress(raw) if fixture.suffix == ".gz" else raw)
    ref=json.loads(reference.read_text())
    panels=[encode(r) for r in data["rows"]]
    all_slots=(1<<len(data["models"]))-1
    total=0
    for row in ref["results"]:
        assignment=row["fixed_vector"]
        moved=sum(1<<i for i,(old,new) in enumerate(zip(ref["base"],assignment)) if old!=new)
        groups=[sum(1<<i for i,g in enumerate(assignment) if g==label) for label in set(assignment)]
        for d in row["drift"]:
            counts=defaultdict(Counter)
            for panel in panels:
                if strict(panel,groups,moved,d["k"],all_slots):
                    _,_,winner,key,lang=panel
                    for chunk in ("all",lang):
                        counts[chunk]["certified"]+=1
                        counts[chunk]["wrong"]+=winner!=key
                total+=1
            for lang,vals in d["by_language"].items():
                got=counts[lang]
                assert (got["certified"],got["wrong"]) == (vals["fixed_covered"],vals["fixed_wrong"]), (assignment,d["k"],lang)
    return total


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixture",type=Path,required=True)
    ap.add_argument("--reference",type=Path,default=Path(__file__).with_name("results.json"))
    args=ap.parse_args()
    print(f"Checked {run(args.fixture,args.reference):,} fixed-panel decisions.")
