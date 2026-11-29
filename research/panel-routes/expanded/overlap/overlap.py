"""Exact strict-plurality robustness for up to two overlapping failures (Python 3.10+)."""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass


def _names(values: Iterable[str], kind: str) -> tuple[str, ...]:
    if isinstance(values, str):
        raise ValueError(f"supply a collection of {kind} names")
    names = tuple(values)
    if any(not isinstance(s, str) or not s for s in names) or len(set(names)) != len(names):
        raise ValueError(f"{kind} names must be distinct nonempty strings")
    return names


def _mask(indices: Iterable[int], nbytes: int) -> int:
    buffer = bytearray(nbytes)
    for i in indices:
        buffer[i // 8] |= 1 << (i % 8)
    return int.from_bytes(buffer, 'little')


@dataclass(frozen=True)
class Bound:
    rival: str
    margin: int
    faults: tuple[str, ...]


@dataclass(frozen=True)
class Decision:
    leader: str
    winner: str | None
    worst: Bound
    bounds: tuple[Bound, ...]
    pending: int


class Registry:
    """Fixed voters, possible answers, and named subsets subject to a shared fault."""

    def __init__(self, voters: Iterable[str], answers: Iterable[str],
                 faults: Mapping[str, Iterable[str]]):
        self.voters = _names(voters, 'voter')
        self.answers = tuple(sorted(_names(answers, 'answer')))
        if len(self.answers) < 2:
            raise ValueError("at least two answers are required")
        self._ids = {v: i for i, v in enumerate(self.voters)}
        self._answer_set = frozenset(self.answers)
        self._nbytes = (len(self.voters) + 7) // 8
        self._faults = {}
        # An empty set, or an additional name for the same set, cannot extend a union.
        seen = {0}
        for name in sorted(_names(faults, 'fault')):
            members = faults[name]
            if isinstance(members, str):
                raise ValueError("fault members must be a collection of voter IDs")
            try:
                mask = _mask((self._ids[v] for v in members), self._nbytes)
            except KeyError as exc:
                raise ValueError(f"unknown voter in fault {name!r}: {exc}") from exc
            if mask not in seen:
                self._faults[name] = mask
                seen.add(mask)
        # For f >= 1 every nonempty union includes these slots exactly once.
        # Removing the common portion also tightens the pair upper bounds.
        mask_iter = iter(self._faults.values())
        self._common = next(mask_iter, 0)
        for mask in mask_iter:
            self._common &= mask
            if not self._common:
                break
        self._residual = ({name: mask ^ self._common for name, mask in self._faults.items()}
                          if self._common else self._faults)

    def snapshot(self, reports: Iterable[tuple[str, str]]) -> "Snapshot":
        votes = {}
        for voter, answer in reports:
            if voter not in self._ids or answer not in self._answer_set:
                raise ValueError("unknown voter or answer")
            if voter in votes and votes[voter] != answer:
                votes[voter] = None
            else:
                votes[voter] = answer
        return Snapshot(self, votes)


class Snapshot:
    """Resolved, missing, and disputed slots at one point in one round."""

    def __init__(self, registry: Registry, votes: dict[str, str | None]):
        self._registry = registry
        self._votes = votes
        members = {a: [] for a in registry.answers}
        for voter, answer in votes.items():
            if answer is not None:
                members[answer].append(registry._ids[voter])
        self._masks = {a: _mask(indices, registry._nbytes) for a, indices in members.items()}
        self._counts = {a: len(indices) for a, indices in members.items()}
        self._resolved = 0
        for mask in self._masks.values():
            self._resolved |= mask
        self.pending = len(registry.voters) - sum(self._counts.values())

    def certify(self, f: int) -> Decision:
        if type(f) is not int or f not in (0, 1, 2):
            raise ValueError("supported fault budgets are 0, 1, and 2")
        leader = max(self._counts, key=self._counts.__getitem__)
        bounds = []
        for rival, count in self._counts.items():
            if rival == leader:
                continue
            leader_mask = self._masks[leader]
            nonrival = self._resolved ^ self._masks[rival]
            loss, faults = _max_loss(self._registry._residual, leader_mask, nonrival, f)
            if f and self._registry._common:
                core = self._registry._common
                core_loss = (core & leader_mask).bit_count() + (core & nonrival).bit_count()
                loss += core_loss
                if core_loss and not faults:
                    faults = (next(iter(self._registry._faults)),)
            gap = self._counts[leader] - count - self.pending - loss
            bounds.append(Bound(rival, gap, faults))
        worst = min(bounds, key=lambda bound: bound.margin)
        return Decision(leader, leader if worst.margin > 0 else None, worst, tuple(bounds), self.pending)

    def completion(self, bound: Bound) -> dict[str, str]:
        """Realize a bound from this snapshot by filling gaps and rewriting its union."""
        affected = 0
        for name in bound.faults:
            affected |= self._registry._faults[name]
        # Convert once. Reading one bit via a shifted full-size integer per slot
        # would be quadratic in bit operations on a large panel.
        bits = affected.to_bytes(self._registry._nbytes, 'little')
        return {voter: (bound.rival if bits[i // 8] & (1 << (i % 8)) else
                        self._votes.get(voter) or bound.rival)
                for i, voter in enumerate(self._registry.voters)}


def _max_loss(faults: dict[str, int], leader: int, nonrival: int,
              f: int) -> tuple[int, tuple[str, ...]]:
    if not f:
        return 0, ()
    # Loss per resolved slot: leader=2, another nonrival=1, rival=0.
    def weight(mask: int) -> int:
        return (mask & leader).bit_count() + (mask & nonrival).bit_count()

    scores = [(weight(mask), name, mask) for name, mask in faults.items()]
    if not scores:
        return 0, ()
    best, name, _ = max(scores)
    witness = (name,) if best else ()
    if f == 1 or best == 0:
        return best, witness
    scores.sort(reverse=True)
    for i in range(len(scores) - 1):
        left, a, ma = scores[i]
        if left + scores[i + 1][0] <= best:
            break
        for j in range(i + 1, len(scores)):
            right, b, mb = scores[j]
            upper = left + right
            if upper <= best:
                break
            loss = upper - weight(ma & mb)
            if loss > best:
                best, witness = loss, (a, b)
    return best, witness
