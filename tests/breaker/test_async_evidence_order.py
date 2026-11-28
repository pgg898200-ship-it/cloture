"""Timing controls for the public async consensus methods. Run with pytest or unittest."""
import asyncio
from fractions import Fraction
import math
import random
import unittest

from cloture import consensus, consensus_dist


async def run_votes(kind, spawn, *, limit, width, delta=0.05):
    options = dict(max_calls=limit, concurrency=width, delta=delta)
    if kind == "vectors":
        return await consensus_dist(
            spawn, labels=("A", "B"),
            extract_probs=lambda row: (1.0, 0.0) if row[1] == "A" else (0.0, 1.0),
            **options,
        )
    return await consensus(spawn, extract_answer=lambda row: row[1], **options)


class AsyncEvidenceOrderTests(unittest.IsolatedAsyncioTestCase):
    async def test_typed_labels_cannot_collapse_a_split_panel(self):
        for left, right in [
            ({"a": 1}, "{'a': 1}"), (True, 1), (1, 1.0), (None, "None"),
            (b"x", "x"), ([1], (1,)), ({"k": [True]}, {"k": [1]}),
        ]:
            with self.subTest(left=left, right=right):
                async def vote(i):
                    return left if i % 2 == 0 else right

                result = await consensus(vote, max_calls=60, concurrency=8)
                self.assertFalse(result.certified)
                self.assertEqual(result.n_samples, 60)

    async def test_equivalent_dicts_count_together(self):
        shared = [None, b"a", 3.0]
        first = {"a": (shared, shared), "b": [2]}
        second = {"b": [2], "a": ([None, b"a", 3.0], [None, b"a", 3.0])}

        async def vote(i):
            return first if i % 2 == 0 else second

        result = await consensus(vote, max_calls=60)
        self.assertTrue(result.certified)
        self.assertEqual(result.winner, first)
        self.assertLess(result.n_samples, 30)

    async def test_unsupported_answer_labels_fail_explicitly(self):
        cycle = []
        cycle.append(cycle)
        for value, error in [
            (cycle, ValueError), ({"a": float("nan")}, ValueError),
            (float("inf"), ValueError), (object(), TypeError),
        ]:
            with self.subTest(error=error):
                async def vote(i):
                    return value

                with self.assertRaises(error):
                    await consensus(vote, max_calls=4)
                mapped = await consensus(vote, extract_answer=lambda _: "valid", max_calls=4)
                self.assertEqual(mapped.winner, "valid")

    async def test_fast_minority_does_not_change_statistical_certificate(self):
        # The same preassigned 40 outputs in both runs, with every B returning first.
        async def in_order(i):
            return (i, "A" if i < 24 else "B")

        for kind in ("labels", "vectors"):
            with self.subTest(kind=kind):
                expected = await run_votes(kind, in_order, limit=40, width=1)
                release = asyncio.Event()
                minority_done = asyncio.Event()
                completed = 0

                async def out_of_order(i):
                    nonlocal completed
                    if i < 24:
                        await release.wait()
                    else:
                        completed += 1
                        if completed == 16:
                            minority_done.set()
                    return await in_order(i)

                run = asyncio.create_task(run_votes(kind, out_of_order, limit=40, width=40))
                try:
                    await asyncio.wait_for(minority_done.wait(), 5)
                    # The legacy implementation can now certify using only the 16 B calls.
                    await asyncio.wait({run}, timeout=0.05)
                finally:
                    release.set()
                got = await asyncio.wait_for(run, 5)
                self.assertTrue(got.certified)
                self.assertFalse(got.deterministic_lock)
                self.assertEqual(got.winner, "A")
                self.assertEqual(got.raw_outputs, expected.raw_outputs)
                self.assertEqual(got.n_samples, expected.n_samples)
                self.assertEqual(got.log_evidence, expected.log_evidence)

    async def test_finite_panel_lock_can_overtake_a_straggler(self):
        for kind in ("labels", "vectors"):
            with self.subTest(kind=kind):
                gate = asyncio.Event()
                cancelled = set()

                async def vote(i):
                    if i < 4:
                        try:
                            await gate.wait()
                        except asyncio.CancelledError:
                            cancelled.add(i)
                            raise
                    return (i, "A")

                got = await asyncio.wait_for(
                    run_votes(kind, vote, limit=9, width=9, delta=1e-10), 5
                )
                self.assertTrue(got.deterministic_lock)
                self.assertEqual(got.scope, "deterministic_budget")
                self.assertEqual(got.winner, "A")
                self.assertEqual(got.n_samples, 5)
                self.assertEqual({i for i, _ in got.raw_outputs}, set(range(4, 9)))
                self.assertEqual(cancelled, set(range(4)))
                self.assertEqual(got.n_cancelled, 4)

    async def test_blocked_first_index_bounds_launches_and_recovers(self):
        for kind in ("labels", "vectors"):
            with self.subTest(kind=kind):
                gate = asyncio.Event()
                window_started = asyncio.Event()
                over_window = asyncio.Event()
                started = set()

                async def vote(i):
                    started.add(i)
                    if i == 3:
                        window_started.set()
                    if i == 4:
                        over_window.set()
                    if i == 0:
                        await gate.wait()
                    return (i, "AB"[i % 2])

                run = asyncio.create_task(run_votes(kind, vote, limit=24, width=4))
                try:
                    await asyncio.wait_for(window_started.wait(), 5)
                    observer = asyncio.create_task(over_window.wait())
                    try:
                        await asyncio.wait({observer}, timeout=0.05)
                        self.assertEqual(started, set(range(4)))
                    finally:
                        observer.cancel()
                        await asyncio.gather(observer, return_exceptions=True)
                finally:
                    gate.set()
                    got = await asyncio.wait_for(run, 5)
                self.assertFalse(got.certified)
                self.assertEqual([i for i, _ in got.raw_outputs], list(range(24)))

    async def test_failed_call_aborts_without_skipping_or_leaking_workers(self):
        for kind in ("labels", "vectors"):
            with self.subTest(kind=kind):
                gate = asyncio.Event()
                all_started = asyncio.Event()
                alive = set()

                async def vote(i):
                    alive.add(i)
                    if len(alive) == 4:
                        all_started.set()
                    try:
                        if i == 1:
                            await all_started.wait()
                            raise LookupError("call 1 failed")
                        await gate.wait()
                        return (i, "B")
                    finally:
                        alive.remove(i)

                with self.assertRaisesRegex(LookupError, "call 1 failed"):
                    await asyncio.wait_for(run_votes(kind, vote, limit=64, width=4), 5)
                self.assertFalse(alive)

    async def test_external_cancellation_drains_all_launched_calls(self):
        for kind in ("labels", "vectors"):
            with self.subTest(kind=kind):
                all_started = asyncio.Event()
                gate = asyncio.Event()
                alive = set()

                async def vote(i):
                    alive.add(i)
                    if len(alive) == 3:
                        all_started.set()
                    try:
                        await gate.wait()
                        return (i, "A")
                    finally:
                        alive.remove(i)

                run = asyncio.create_task(run_votes(kind, vote, limit=64, width=3))
                await asyncio.wait_for(all_started.wait(), 5)
                run.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(run, 5)
                self.assertFalse(alive)


class FinitePanelArithmeticTests(unittest.TestCase):
    def test_fractional_certificates_survive_every_possible_challenger(self):
        from cloture.async_tools import _BudgetTally

        rng = random.Random(71233)
        values = [0.0, 1e-300, 0.1, math.nextafter(.5, 0.0), .5, .75, 1.0]
        certificates = 0
        for budget in range(2, 24):
            for _ in range(20):
                tally = _BudgetTally(budget, lambda _: 1.0)
                scores = [Fraction(0) for _ in range(3)]
                for count in range(1, budget + 1):
                    # Score vectors are in [0,1], the only bound used by the lock.
                    row = [rng.choice(values) for _ in scores]
                    row[rng.randrange(3)] = 1.0
                    scores = [total + Fraction(x) for total, x in zip(scores, row)]
                    decision = tally.update(enumerate(row))
                    if decision is None:
                        continue
                    certificates += 1
                    winner = decision.winner
                    for challenger in range(3):
                        if challenger != winner:
                            self.assertGreater(scores[winner], scores[challenger] + budget - count)
                    break
        self.assertGreater(certificates, 100)


if __name__ == "__main__":
    unittest.main()
