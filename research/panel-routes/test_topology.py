"""Compare the topology preflight with exhaustive binary votes and repairs."""
import itertools
import unittest
from collections import Counter, deque

from topology import preflight, reroute_witness


def partitions(n, prefix=()):
    if len(prefix) == n:
        yield prefix
        return
    for domain in range(max(prefix, default=-1) + 2):
        yield from partitions(n, prefix + (domain,))


class TopologyTests(unittest.TestCase):
    def test_all_partitions_through_six_voters(self):
        for n in range(7):
            for domains in partitions(n):
                roster = {str(i): str(d) for i, d in enumerate(domains)}
                unique = sorted(set(domains))
                for f in range(len(unique) + 2):
                    masks = [
                        sum(1 << i for i, domain in enumerate(domains) if domain in failed)
                        for k in range(min(f, len(unique)) + 1)
                        for failed in itertools.combinations(unique, k)
                    ]
                    # One bits denote votes for the challenger. Forcing all
                    # failed slots to one maximizes its score for that subset.
                    best = max(
                        min(n - 2 * (ballot | failed).bit_count() for failed in masks)
                        for ballot in range(1 << n)
                    )
                    result = preflight(roster, f)
                    self.assertEqual((result.best_margin, result.possible), (best, best > 0))

                costs = []
                for mask in range(1 << n):
                    # Distinct fresh domains minimize the largest size for
                    # any given selection of moved slots.
                    repaired = [('new', i) if mask >> i & 1 else ('old', d)
                                for i, d in enumerate(domains)]
                    if 2 * max(Counter(repaired).values(), default=0) < n:
                        costs.append(mask.bit_count())
                self.assertEqual(preflight(roster, 1).min_reroutes_one_fault,
                                 min(costs, default=None))


    def test_all_fault_budgets_against_partition_graph_distances(self):
        # Edges are every possible single voter move, including moves to an
        # already occupied domain. BFS from all feasible partitions yields a
        # minimum over all possible assignments of voters to any domains.
        for n in range(8):
            states = list(partitions(n))
            neighbors = {}
            for state in states:
                adjacent = set()
                for i in range(n):
                    for dest in range(max(state) + 2):
                        after = state[:i] + (dest,) + state[i + 1:]
                        names = {}
                        adjacent.add(tuple(names.setdefault(v, len(names)) for v in after))
                neighbors[state] = adjacent
            for f in range(n + 2):
                valid = [state for state in states
                         if 2 * sum(sorted(Counter(state).values(), reverse=True)[:f]) < n]
                distance = dict.fromkeys(valid, 0)
                frontier = deque(valid)
                while frontier:
                    current = frontier.popleft()
                    for neighbor in neighbors[current]:
                        if neighbor not in distance:
                            distance[neighbor] = distance[current] + 1
                            frontier.append(neighbor)
                for state in states:
                    roster = {str(i): str(d) for i, d in enumerate(state)}
                    plan = preflight(roster, f)
                    self.assertEqual(plan.min_reroutes, distance.get(state))
                    moves = reroute_witness(roster, f)
                    if state not in distance:
                        self.assertIsNone(moves)
                    else:
                        self.assertEqual(len(set(moves)), distance[state])
                        self.assertEqual(len(moves), distance[state])
                        for voter in moves:
                            roster[voter] = 'fresh-' + voter
                        self.assertTrue(preflight(roster, f).possible)


if __name__ == '__main__':
    unittest.main()
