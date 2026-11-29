"""Exact plurality certificates for a fixed roster of unit-weight voters.

A complete tally assigns every roster slot one candidate. Every missing or
disputed slot may take any candidate. In up to f declared domains, all slots
may also take any candidate. Domains partition the roster. Correlation and
arrival order are unrestricted.

For leader a and rival b, give every unresolved vote to b. Rewriting domain d
then reduces the a-minus-b margin by exactly n[d] + a[d] - b[d], where n[d]
counts its resolved slots. Disjoint domains add, so the f largest reductions
attain the worst case. The smallest such margin over rivals must be positive.

A certificate concerns the snapshot at the time of the query. Its use across
future deliveries assumes all later changes to already-counted slots are
covered by the declared fault model. The caller owns roster identity, domain
assignment, transport authentication, durable storage and final action policy.

Python 3.10+. No dependencies.
"""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from heapq import nlargest
from threading import RLock


@dataclass(frozen=True)
class Decision:
    winner: str | None
    leader: str
    rival: str
    margin: int
    pending: int
    f: int
    domains: tuple[str, ...]
    bounds: tuple[tuple[str, int], ...]


def _label(value: object) -> bool:
    return isinstance(value, str) and bool(value)


class Panel:
    """One round. Missing and permanently disputed voter IDs are unresolved."""

    def __init__(self, roster: Mapping[str, str], candidates: Iterable[str]):
        if isinstance(candidates, str):
            raise ValueError("supply a collection of candidates")
        names = tuple(candidates)
        if len(names) < 2 or not all(map(_label, names)) or len(set(names)) != len(names):
            raise ValueError("at least two distinct nonempty candidate names are required")
        self._roster = dict(roster)
        if any(not _label(v) or not _label(d) for v, d in self._roster.items()):
            raise ValueError("voter IDs and domains must be nonempty strings")
        self._names = tuple(sorted(names))
        self._reports: dict[str, str | None] = {}
        self._totals = dict.fromkeys(names, 0)
        self._cells = {name: Counter() for name in names}
        self._domain_counts: Counter[str] = Counter()
        self._pending = len(self._roster)
        self._lock = RLock()

    def record(self, voter: str, candidate: str) -> str:
        """Return 'recorded', 'duplicate', or 'conflict'. A dispute is sticky."""
        with self._lock:
            if voter not in self._roster or candidate not in self._totals:
                raise ValueError("unknown voter or candidate")
            domain = self._roster[voter]
            if voter in self._reports:
                previous = self._reports[voter]
                if previous == candidate:
                    return "duplicate"
                if previous is not None:
                    self._reports[voter] = None
                    self._totals[previous] -= 1
                    cells = self._cells[previous]
                    cells[domain] -= 1
                    if not cells[domain]:
                        del cells[domain]
                    self._domain_counts[domain] -= 1
                    if not self._domain_counts[domain]:
                        del self._domain_counts[domain]
                    self._pending += 1
                return "conflict"
            self._reports[voter] = candidate
            self._totals[candidate] += 1
            self._cells[candidate][domain] += 1
            self._domain_counts[domain] += 1
            self._pending -= 1
            return "recorded"

    def certify(self, f: int = 0) -> Decision:
        """Positive minimum gap means that the observed leader always wins.

        bounds records the exact minimum margin against each rival. domains
        gives one worst-case choice for the closest rival. A zero margin
        admits a tie. f may exceed the number of domains.
        """
        if type(f) is not int or f < 0:
            raise ValueError("f must be a nonnegative integer")
        with self._lock:
            leader = max(self._names, key=self._totals.__getitem__)
            base = {}
            if f:
                base = {d: n + self._cells[leader][d] for d, n in self._domain_counts.items()}
            ordered = sorted(base, key=lambda d: (base[d], d), reverse=True)
            selected = set(ordered[:f])
            outside = ordered[f:]
            base_loss = sum(base[d] for d in selected)
            bounds = []
            for rival in self._names:
                if rival == leader:
                    continue
                rival_cells = self._cells[rival]
                loss = base_loss
                if selected:
                    # Keep undiscounted top domains. Refill each vacated slot
                    # with a discounted incumbent or the best outsider.
                    affected = [d for d in rival_cells if d in selected]
                    slots = len(affected)
                    if slots:
                        loss -= sum(base[d] for d in affected)
                        options = [base[d] - rival_cells[d] for d in affected]
                        unpenalized = 0
                        for d in outside:
                            options.append(base[d] - rival_cells[d])
                            if d not in rival_cells:
                                unpenalized += 1
                                if unpenalized == slots:
                                    break
                        loss += sum(nlargest(slots, options))
                gap = self._totals[leader] - self._totals[rival] - self._pending - loss
                bounds.append((rival, gap))

            rival, margin = min(bounds, key=lambda pair: pair[1])
            cells = self._cells[rival]
            # Zero-gain domains are unnecessary for an at-most-f witness.
            useful = (d for d in base if base[d] > cells[d])
            domains = tuple(nlargest(min(f, len(base)), useful,
                                     key=lambda d: (base[d] - cells[d], d)))
            return Decision(leader if margin > 0 else None, leader, rival, margin,
                            self._pending, f, domains, tuple(bounds))

    def completion(self, decision: Decision) -> dict[str, str]:
        """Materialize a legal complete tally attaining the reported margin."""
        with self._lock:
            if self.certify(decision.f) != decision:
                raise ValueError("decision does not match this snapshot")
            domains = set(decision.domains)
            return {
                voter: decision.rival if domain in domains else
                self._reports.get(voter) or decision.rival
                for voter, domain in self._roster.items()
            }
