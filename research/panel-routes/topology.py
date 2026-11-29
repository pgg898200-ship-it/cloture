"""Feasibility of strict plurality under arbitrary whole-domain rewrites.

Every roster slot casts one vote from a fixed set of at least two candidates.
One voter belongs to one declared domain. Rerouting means reassigning a slot
before the round to another independently failing domain; the caller must
establish that independence in the deployment.
"""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from heapq import nlargest
from typing import Optional


@dataclass(frozen=True)
class Topology:
    n: int
    f: int
    largest_domain: int
    exposed: int
    best_margin: int
    possible: bool
    min_reroutes_one_fault: Optional[int]
    min_reroutes: Optional[int]
    reroute_threshold: Optional[int]


def preflight(roster: Mapping[str, str], f: int) -> Topology:
    """Return the best robust margin attainable if every slot votes.

    Rewriting the largest f domains to one challenger gives that challenger
    at least exposed votes. Everyone else can contribute at most n - exposed
    votes to the leader. An initially unanimous panel attains the resulting
    upper bound exactly. Positive margin means some ballot pattern can certify.

    min_reroutes counts the fewest slot moves that make certification possible
    at the requested budget f. Each moved slot may take a distinct fresh route.
    None means the panel is too small even with one independent route per slot.
    min_reroutes_one_fault reports the same design calculation for f=1.

    For f>0, K=floor((n-1)/2) bounds the sum of the largest f sizes. That sum
    equals min_t [f*t + sum(max(size-t,0))]. For integer t in [1,K//f],
    moving one excess slot to a fresh singleton subtracts exactly one from
    the bracket; any one-slot move can reduce it by at most one. The optimal
    t is the f-th largest size (padded with ones), clamped to this interval.
    reroute_threshold records this minimizer when the interval exists.
    """
    if type(f) is not int or f < 0:
        raise ValueError("f must be a nonnegative integer")
    counts: Counter[str] = Counter()
    for voter, domain in roster.items():
        if not isinstance(voter, str) or not voter or not isinstance(domain, str) or not domain:
            raise ValueError("voter IDs and domains must be nonempty strings")
        counts[domain] += 1

    n = len(roster)
    largest = nlargest(min(f, len(counts)), counts.values())
    exposed = sum(largest)
    margin = n - 2 * exposed
    limit = (n - 1) // 2
    one_fault = sum(max(0, s - limit) for s in counts.values()) if limit >= 1 else None
    threshold = None
    if not f:
        moves = 0 if n else None
    elif f > limit:
        moves = None
    else:
        kth_size = largest[-1] if len(largest) == f else 1
        threshold = min(kth_size, limit // f)
        above = sum(max(0, s - threshold) for s in counts.values())
        moves = max(0, f * threshold + above - limit)
    return Topology(n, f, max(counts.values(), default=0), exposed, margin,
                    margin > 0, one_fault, moves, threshold)


def reroute_witness(roster: Mapping[str, str], f: int) -> Optional[tuple[str, ...]]:
    """Return a shortest list of voter IDs to put on distinct, fresh domains."""
    plan = preflight(roster, f)
    if plan.min_reroutes is None:
        return None
    if not plan.min_reroutes:
        return ()
    assert plan.reroute_threshold is not None
    sizes = Counter(roster.values())
    moved = []
    for voter, domain in roster.items():
        if sizes[domain] > plan.reroute_threshold:
            moved.append(voter)
            sizes[domain] -= 1
            if len(moved) == plan.min_reroutes:
                return tuple(moved)
    raise AssertionError("insufficient excess slots for computed repair")
