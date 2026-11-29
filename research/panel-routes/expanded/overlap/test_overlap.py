"""Independent complete-ballot oracle. Run with python -m unittest -v."""
from collections import Counter
from itertools import combinations, product
import random
import unittest

from overlap import Registry


def allowed_unions(events, budget):
    unions = [set()]
    for k in range(1, budget + 1):
        unions.extend(set().union(*group) for group in combinations(events.values(), k))
    return unions


def check(case, roster, choices, events, observed, reports):
    snapshot = Registry(roster, choices, events).snapshot(reports)
    all_finals = []
    for row in product(choices, repeat=len(roster)):
        # Known votes require a covering failure exactly when they change.
        changed = {v for v, value in zip(roster, row)
                   if observed[v] is not None and value != observed[v]}
        all_finals.append((changed, Counter(row)))
    for budget in (0, 1, 2):
        decision = snapshot.certify(budget)
        allowable = allowed_unions(events, budget)
        legal = [counts for changed, counts in all_finals
                 if any(changed <= union for union in allowable)]
        possible_winners = [a for a in choices
                            if all(all(c[a] > c[b] for b in choices if b != a) for c in legal)]
        case.assertEqual(decision.winner, next(iter(possible_winners), None))
        case.assertEqual(decision.pending, sum(x is None for x in observed.values()))
        for bound in decision.bounds:
            expect = min(c[decision.leader] - c[bound.rival] for c in legal)
            case.assertEqual(bound.margin, expect)
            tally = snapshot.completion(bound)
            case.assertEqual(set(tally), set(roster))
            changed = {v for v in roster if observed[v] is not None and observed[v] != tally[v]}
            case.assertLessEqual(len(bound.faults), budget)
            case.assertTrue(changed <= set().union(*(events[name] for name in bound.faults)))
            counts = Counter(tally.values())
            case.assertEqual(counts[decision.leader] - counts[bound.rival], expect)
        case.assertEqual(decision.worst, min(decision.bounds, key=lambda b: b.margin))


class OverlapTests(unittest.TestCase):
    def test_all_three_voter_event_registries_and_partial_panels(self):
        roster = ('x', 'y', 'z')
        choices = ('A', 'B', 'C')
        sets = [frozenset(subset) for k in (1, 2, 3) for subset in combinations(roster, k)]
        for selection in range(1 << len(sets)):
            events = {str(i): s for i, s in enumerate(sets) if selection & (1 << i)}
            for row in product((None,) + choices, repeat=3):
                observed = dict(zip(roster, row))
                reports = [(v, a) for v, a in observed.items() if a is not None]
                check(self, roster, choices, events, observed, reports)

    def test_seeded_partial_panels_aliases_retries_and_conflicts(self):
        rng = random.Random(72031)
        for _ in range(64):
            roster = tuple(map(str, range(rng.randrange(7))))
            choices = ('A', 'B', 'C')
            events = {str(j): {v for v in roster if rng.random() < .5}
                      for j in range(rng.randrange(11))}
            reports = [(v, rng.choice(choices)) for v in roster for _ in range(rng.randrange(4))]
            observed = {}
            for v in roster:
                answers = {a for slot, a in reports if slot == v}
                observed[v] = next(iter(answers)) if len(answers) == 1 else None
            rng.shuffle(reports)
            check(self, roster, choices, events, observed, reports)

    def test_mixed_pair_breaks_both_individually_safe_layers(self):
        voters = tuple(map(str, range(9)))
        providers = {'P': {'0', '1', '2'}, **{'p' + v: {v} for v in voters[3:]}}
        regions = {'R': {'2', '3', '4'}, **{'r' + v: {v} for v in voters if v not in {'2', '3', '4'}}}
        unanimous = [(v, 'A') for v in voters]
        for layer in (providers, regions):
            self.assertEqual(Registry(voters, ('A', 'B'), layer)
                             .snapshot(unanimous).certify(2).worst.margin, 1)
        snap = Registry(voters, ('A', 'B'), {**providers, **regions}).snapshot(unanimous)
        d = snap.certify(2)
        self.assertIsNone(d.winner)
        self.assertEqual(set(d.worst.faults), {'P', 'R'})
        self.assertEqual(d.worst.margin, -1)
        self.assertEqual(Counter(snap.completion(d.worst).values()), {'A': 4, 'B': 5})

    def test_bitmap_boundaries_and_dense_overlaps_against_set_oracle(self):
        rng = random.Random(94381)
        choices = ('A', 'B', 'C', 'D')
        for size in (31, 32, 33, 63, 64, 65, 127, 128, 129, 513):
            roster = list(map(str, range(size)))
            observed = {v: rng.choice((None,) + choices) for v in roster}
            reports = [(v, a) for v, a in observed.items() if a is not None]
            events = {str(i): {v for v in roster if rng.random() < .25} for i in range(12)}
            snapshot = Registry(roster, choices, events).snapshot(reports)
            for budget in (0, 1, 2):
                d = snapshot.certify(budget)
                unions = allowed_unions(events, budget)
                for b in d.bounds:
                    gaps = []
                    for u in unions:
                        tally = Counter(b.rival if v in u else observed[v] or b.rival for v in roster)
                        gaps.append(tally[d.leader] - tally[b.rival])
                    self.assertEqual(b.margin, min(gaps))
                    actual = Counter(snapshot.completion(b).values())
                    self.assertEqual(actual[d.leader] - actual[b.rival], b.margin)

    def test_validation(self):
        reg = Registry(['x'], ['B', 'A'], {'out': ['x'], 'same': ['x'], 'unused': []})
        snap = reg.snapshot([])
        for invalid in (3, True, -1, 1.5):
            with self.assertRaises(ValueError):
                snap.certify(invalid)
        with self.assertRaises(ValueError):
            reg.snapshot([('ghost', 'A')])
        with self.assertRaises(ValueError):
            reg.snapshot([('x', 'ghost')])
        with self.assertRaises(ValueError):
            Registry(['x'], ['A', 'B'], {'invalid': ['ghost']})


if __name__ == '__main__':
    unittest.main()
