"""Minimum moved slots with one full-route rewrite and possible reroute drift."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Repair:
    moves: int | None
    retained: tuple[int, ...]
    new_routes: tuple[int, ...]


def plan(sizes, k=0, dissent=0):
    """Protect an otherwise unanimous roster with up to dissent arbitrary votes.

    Up to k moved ballots may differ in addition to every vote on one route.
    Reroutes are chosen before observing answers. Each excess slot can be sent
    to a new independent route. The result minimizes the number of moved slots;
    the new-route packing is a witness and does not minimize new infrastructure.
    An infeasible request returns moves=None and empty assignment tuples.
    """
    sizes = tuple(sizes)
    if not sizes or any(type(s) is not int or s <= 0 for s in sizes):
        raise ValueError("sizes must be a nonempty collection of positive integers")
    if type(k) is not int or k < 0 or type(dissent) is not int or dissent < 0:
        raise ValueError("k and dissent must be nonnegative integers")
    cap = (sum(sizes) - 1) // 2 - dissent
    if max(sizes) <= cap:
        return Repair(0, sizes, ())
    keep = cap - k
    if keep < 1:
        return Repair(None, (), ())
    retained = tuple(min(s,keep) for s in sizes)
    moved = sum(sizes)-sum(retained)
    if moved <= cap:
        return Repair(moved, retained, (moved,))
    full, rest = divmod(moved,keep)
    return Repair(moved, retained, (keep,)*full + ((rest,) if rest else ()))
