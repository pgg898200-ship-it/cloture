"""Trace-free feasibility of mixed route and developer rewrites.

A disjoint partition in each layer. At most one event of each type.
For a known set of dissenting or missing slots E on an otherwise unanimous
panel, the maximum vote total a rival can attain, allowing those slots to
favor that same rival, is max over route R and developer D of |E union R union D|.
"""
from itertools import combinations, product
import json


def dissent_capacity(n, routes, developers):
    """Return (unanimity margin, per-slot margins after any one dissent).

    Input groups are bit sets over voter indices 0 through n-1. Outputs are
    exact worst case strict margins for a unanimous panel and for a panel
    whose one off-consensus vote is placed at each slot in turn.
    """
    electorate = (1 << n) - 1
    for groups in (routes, developers):
        seen = 0
        for mask in groups:
            if not isinstance(mask,int) or mask < 1 or mask & ~electorate or mask & seen:
                raise ValueError("each layer must partition the roster")
            seen |= mask
        if seen != electorate:
            raise ValueError("incomplete layer")
    unions = {r|d for r,d in product(routes,developers)}
    largest = max((g.bit_count() for g in unions), default=0)
    # Adding one dissent costs exactly one extra slot unless it is contained
    # in every maximum-size union. A smaller union plus one never exceeds
    # the old maximum, so the intersection is sufficient.
    intersection = electorate
    for g in unions:
        if g.bit_count()==largest:
            intersection &= g
    margin = n - 2*largest
    return margin, tuple(margin if intersection & 1 << i else margin-2 for i in range(n))


def all_partitions(n, i=0, blocks=()):
    if i==n:
        yield blocks
        return
    bit = 1 << i
    for j,block in enumerate(blocks):
        yield from all_partitions(n, i+1, (*blocks[:j],bit|block,*blocks[j+1:]))
    yield from all_partitions(n, i+1, (*blocks,bit))


def min_reassign(original, layout):
    """Minimum moves when the two original route names may label any two blocks."""
    a,b = original
    padded = (*layout,0,0)
    return (a|b).bit_count() - max((a&r).bit_count()+(b&s).bit_count()
                                   for i,r in enumerate(padded)
                                   for j,s in enumerate(padded) if i!=j)


def main():
    # Same indices as the released ten-model file; no recorded answers used.
    original = (sum(1<<i for i in (0,1,3,7,8)), sum(1<<i for i in (2,4,5,6,9)))
    developers = (3,4,24,96,384,512)
    buckets = {}
    # Split any selected two-slot developer by moving one of its model slots
    # to a fresh developer. Those two slots are now distinct singleton groups.
    doubles = tuple(d for d in developers if d.bit_count()==2)
    split_frontier = {s: None for s in range(5)}
    remaining_groups = [(4-k, subset) for k in range(5)
                        for subset in combinations(doubles,k)]
    count = 0
    for layout in all_partitions(10):
        count += 1
        pairs = [group for group in layout if group.bit_count()==2]
        if all(group.bit_count() <= 2 for group in layout):
            moved = min_reassign(original,layout)
            for split, remaining in remaining_groups:
                if all(r & d for r,d in product(pairs, remaining)):
                    row = (len(layout),moved,layout,remaining)
                    if split_frontier[split] is None or row < split_frontier[split]:
                        split_frontier[split] = row
        margin, singles = dissent_capacity(10, layout, developers)
        if margin<=0:
            continue
        moves = min_reassign(original,layout)
        n_routes = len(layout)
        key=(moves,n_routes)
        bucket=buckets.setdefault(key,{'placements':0, 'min_tolerated_positions':10,
                                       'max_tolerated_positions':0,'example_max':[]})
        bucket['placements']+=1
        tol=sum(x>0 for x in singles)
        bucket['min_tolerated_positions']=min(bucket['min_tolerated_positions'],tol)
        if not bucket['example_max'] or tol > bucket['max_tolerated_positions']:
            bucket['max_tolerated_positions']=tol
            bucket['example_max']=layout
    assert count==115975
    result={'placements_examined':count,'feasible_by_min_moves_and_routes':[
               {'moves':m,'routes':r,**v} for (m,r),v in sorted(buckets.items())]}
    result['universal_one_dissent_with_developer_changes'] = [
        {'new_developers':s,'min_routes':value[0],'min_route_moves_at_min_routes':value[1],
         'example_layout':value[2],'example_unsplit_developer_pairs':value[3]}
        for s,value in split_frontier.items()]
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
