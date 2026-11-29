"""Independent differential tests for panelcert. Run python -m unittest -v test_panelcert.

The small-state oracle enumerates final assignments, counts distinct domains
whose observed ballots differ, and records who won. It neither sorts domain
losses nor uses the certificate's formula. No external dependencies.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, permutations, product
from random import Random
import unittest

from panelcert import Panel


NAMES = ("A", "B", "C")


def partitions(n):
    """All set partitions, up to renaming of domains."""
    if n == 0:
        yield ()
        return
    for prefix in partitions(n - 1):
        for domain in range(max(prefix, default=-1) + 2):
            yield (*prefix, domain)


def panel_from(domains, observed, names=NAMES):
    panel = Panel({str(i): str(d) for i, d in enumerate(domains)}, names)
    for i, vote in enumerate(observed):
        if vote is not None:
            panel.record(str(i), vote)
    return panel


def all_ballots_oracle(domains, observed, names=NAMES):
    """Return strict winners and worst pairwise gaps for every fault budget."""
    max_budget = len(set(domains))
    leader = min(names, key=lambda name: (-observed.count(name), name))
    rivals = [name for name in names if name != leader]
    minima = [{rival: len(domains) + 1 for rival in rivals}
              for _ in range(max_budget + 1)]
    winners = [set() for _ in range(max_budget + 1)]
    for final in product(names, repeat=len(domains)):
        changed = {domain for domain, before, after in zip(domains, observed, final)
                   if before is not None and before != after}
        budget = len(changed)
        totals = Counter(final)
        leaders = [name for name in names if totals[name] == max(totals.values(), default=0)]
        winners[budget].add(leaders[0] if len(leaders) == 1 else None)
        for rival in rivals:
            minima[budget][rival] = min(minima[budget][rival], totals[leader] - totals[rival])
    for f in range(1, max_budget + 1):
        winners[f].update(winners[f - 1])
        for rival in rivals:
            minima[f][rival] = min(minima[f][rival], minima[f - 1][rival])
    return leader, winners, minima


def subset_oracle(domains, observed, names, f, leader):
    """Larger cases: try every permitted subset and direct all free slots to each rival."""
    unique = sorted(set(domains))
    minima = {rival: len(domains) + 1 for rival in names if rival != leader}
    for size in range(min(f, len(unique)) + 1):
        for affected in combinations(unique, size):
            for rival in minima:
                final = Counter(rival if d in affected or vote is None else vote
                                for d, vote in zip(domains, observed))
                minima[rival] = min(minima[rival], final[leader] - final[rival])
    return minima


class PanelAudit(unittest.TestCase):
    def check_witness(self, panel, decision, domains, observed, names):
        final = panel.completion(decision)
        self.assertEqual(set(final), {str(i) for i in range(len(domains))})
        self.assertLessEqual(len(set(decision.domains)), decision.f)
        self.assertTrue(set(decision.domains) <= {str(d) for d in domains})
        for i, (d, vote) in enumerate(zip(domains, observed)):
            self.assertIn(final[str(i)], names)
            if vote is not None and str(d) not in decision.domains:
                self.assertEqual(final[str(i)], vote)
        tally = Counter(final.values())
        self.assertEqual(tally[decision.leader] - tally[decision.rival], decision.margin)

    def test_exhaustive(self):
        for n in range(5):
            for domains in partitions(n):
                for observed in product((*NAMES, None), repeat=n):
                    panel = panel_from(domains, observed)
                    leader, winners, minima = all_ballots_oracle(domains, observed)
                    for f, possible in enumerate(winners):
                        d = panel.certify(f)
                        expected = next(iter(possible)) if len(possible) == 1 else None
                        context = (domains, observed, f)
                        self.assertEqual(d.winner, expected, context)
                        self.assertEqual(d.leader, leader, context)
                        self.assertEqual(dict(d.bounds), minima[f], context)
                        self.assertEqual(d.margin, min(minima[f].values()), context)
                        self.assertEqual(d.pending, observed.count(None), context)
                        self.check_witness(panel, d, domains, observed, NAMES)

    def test_sparse_dense_and_large_fault_budgets(self):
        rng = Random(48511)
        for _ in range(96):
            domain_count = rng.randrange(1, 9)
            names = [f'choice-{i}' for i in range(rng.randrange(2, 13))]
            n = rng.randrange(1, 36)
            domains = rng.choices(range(domain_count), k=n)
            observed = rng.choices([None, *names, names[-1]], k=n)
            panel = panel_from(domains, observed, reversed(names))
            for f in sorted({0, 1, rng.randrange(domain_count + 1), domain_count + 10}):
                d = panel.certify(f)
                expected = subset_oracle(domains, observed, names, f, d.leader)
                self.assertEqual(dict(d.bounds), expected, (domains, observed, names, f))
                self.check_witness(panel, d, domains, observed, names)

    def test_runner_up_can_be_wrong_adversary(self):
        domains = [0, 0, 0, 1, 2, 3, 4, 5]
        observed = list("ABBAAAAC")
        panel = panel_from(domains, observed)
        d = panel.certify(1)
        self.assertEqual(dict(d.bounds), {"B": 1, "C": 0})
        self.assertIsNone(d.winner)
        self.assertEqual(d.domains, ("0",))
        self.assertEqual(Counter(panel.completion(d).values()), {"A": 4, "C": 4})

    def test_conflicts_permanent_and_order_independent(self):
        domains = [0, 1, 2]
        for events in set(permutations(("A", "A", "B", "C"))):
            panel = panel_from(domains, ["A", None, None])
            for choice in events:
                panel.record("2", choice)
            for f in (0, 1, 2, 100):
                # A wholly disputed domain contributes only one unresolved ballot.
                reference = panel_from(domains, ["A", None, None])
                self.assertEqual(panel.certify(f), reference.certify(f))
            self.assertEqual(panel.record("2", "A"), "conflict")
            self.assertEqual(panel.record("0", "A"), "duplicate")
            self.assertEqual(panel.certify().pending, 2)

    def test_a_later_conflict_can_weaken_a_snapshot(self):
        panel = panel_from([0, 1, 2], ["A", "A", "A"])
        before = panel.certify(1)
        self.assertEqual((before.winner, before.margin), ("A", 1))
        panel.record("0", "B")
        after = panel.certify(1)
        self.assertEqual((after.winner, after.margin, after.pending), (None, -1, 1))
        self.check_witness(panel, after, [0, 1, 2], [None, "A", "A"], NAMES)

    def test_retry_storm_with_conflicting_replies(self):
        domains = list(range(10))
        panel = panel_from(domains, [None] * 10)
        events = [(str(i), "A") for i in range(10)] * 10 + [("0", "B")] * 10
        Random(611).shuffle(events)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda e: panel.record(*e), events))
        for f in (0, 3, 100):
            self.assertEqual(panel.certify(f), panel_from(domains, [None] + ["A"] * 9).certify(f))

    def test_unknown_inputs_and_stale_witness(self):
        panel = panel_from([0], [None])
        old = panel.certify()
        for voter, candidate in (("1", "A"), ("0", "D")):
            with self.assertRaises(ValueError):
                panel.record(voter, candidate)
            self.assertEqual(panel.certify(), old)
        for budget in (-1, True, 0.5):
            with self.assertRaises(ValueError):
                panel.certify(budget)
        panel.record("0", "A")
        with self.assertRaises(ValueError):
            panel.completion(old)


if __name__ == "__main__":
    unittest.main()
