"""All route partitions of ten labeled slots under simultaneous route+developer rewrite.

python nine_routes.py --output nine_routes.json

Any selected route and one developer may rewrite their union. Each slot has a
unit vote, with no assumed independence, ties uncertified, and >=2 choices.
"""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

# Labels are immaterial: the developer sets form four pairs and two singletons.
DEVELOPERS = ((0,1),(2,3),(4,5),(6,7),(8,),(9,))
MASKS = tuple(sum(1<<v for v in d) for d in DEVELOPERS)
N = 10
ALL = (1<<N)-1


def partitions(n):
    """Each new labeled slot may join any existing block or form the next block."""
    if not n:
        yield ()
        return
    slot = 1 << (n-1)
    for blocks in partitions(n-1):
        for i in range(len(blocks)):
            yield blocks[:i]+(blocks[i]|slot,)+blocks[i+1:]
        yield blocks+(slot,)


def survives(votes, failed):
    # Transfer all failed voter slots to one named rival, independently trying
    # each challenger. The vote strings always use L for the candidate tested.
    retained = Counter(v for slot,v in enumerate(votes) if not ((failed>>slot)&1))
    # Include unseen alternatives.
    best = max((n for v,n in retained.items() if v!='L'),default=0)
    return retained['L']>failed.bit_count()+best


def run():
    by_size={k:Counter(partitions=0,
                       partition_and_sole_dissent_assignments_certified=0,
                       partitions_certifying_some_sole_dissent=0,
                       partitions_certifying_every_sole_dissent=0)
             for k in range(1,N+1)}
    # A single route passes a given panel iff it passes for each developer.
    # Partition tests are exact intersections of these cached route tests.
    possible = {}
    for route in range(1,ALL+1):
        valid=0
        for s in range(N):
            ballot=['L']*N
            ballot[s]='A'
            if all(survives(ballot,route|developer) for developer in MASKS):
                valid |= 1<<s
        possible[route]=valid
    nine_pair_cases=Counter()
    for blocks in partitions(N):
        group=by_size[len(blocks)]
        group['partitions']+=1
        valid=ALL
        for route in blocks:
            valid &= possible[route]
        count=valid.bit_count()
        group['partition_and_sole_dissent_assignments_certified']+=count
        group['partitions_certifying_some_sole_dissent']+=(count>0)
        group['partitions_certifying_every_sole_dissent']+=(count==N)
        if len(blocks)==9:
            pair,=[b for b in blocks if b.bit_count()==2]
            assert valid==pair
            # Also check two dissents for every pair of dissent locations;
            # their labels either match or differ, up to relabeling.
            faults={r|d for r in blocks for d in MASKS}
            for i,j in combinations(range(N),2):
                for same in (True,False):
                    votes=['L']*N
                    votes[i],votes[j]='A','A' if same else 'B'
                    ok=all(survives(votes,f) for f in faults)
                    assert ok==((1<<i|1<<j)==pair and not same)
                    if ok: nine_pair_cases['different_labels_inside_shared_route']+=1
    assert sum(r['partitions'] for r in by_size.values())==115975
    assert all(by_size[k]['partition_and_sole_dissent_assignments_certified']==0 for k in range(1,9))
    assert by_size[9]['partition_and_sole_dissent_assignments_certified']==90
    assert by_size[10]['partition_and_sole_dissent_assignments_certified']==10
    return dict(developers=DEVELOPERS,by_route_count=by_size,
                total_partitions=115975, distinct_partition_and_sole_dissent_cases=1159750,
                nine_route_two_dissent_cases_checked=45*45*2,
                nine_route_two_dissent_cases_certified=nine_pair_cases)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('nine_routes.json'))
    args=parser.parse_args()
    args.output.write_text(json.dumps(run(),indent=2)+'\n')
