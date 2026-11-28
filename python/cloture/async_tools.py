"""Drop-in async multi-agent consensus stopping & adaptive racing wrappers.

Statistical evidence follows the preassigned call indices. A finite-budget tally
can also lock as soon as enough calls finish, in any order.
"""
from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, TypeVar

if TYPE_CHECKING:
    from ._native import ModeDecision

T = TypeVar("T")
V = TypeVar("V")


@dataclass(frozen=True)
class AsyncConsensusResult:
    certified: bool
    winner: Any
    leader: Any
    n_samples: int
    n_cancelled: int
    log_evidence: float
    log_threshold: float
    margin_estimate: float
    deterministic_lock: bool
    scope: str
    raw_outputs: List[Any]


class _BudgetTally:
    """Conservative fixed-panel lock using O(number of seen labels) extra scores."""

    # floor(x * 2**52) is a lower bound in exact binary units. Each ballot
    # contributes less than one missing unit to any one challenger's score.
    scale = 1 << 52

    def __init__(self, budget: int, threshold: Callable[[int], float]) -> None:
        self.budget = budget
        self.threshold = threshold
        self.scores: Dict[int, int] = {}
        self.count = 0

    def update(self, ballot: Iterable[Tuple[int, float]]) -> Optional[ModeDecision]:
        from ._native import ModeDecision

        for label, weight in ballot:
            if weight > 0:
                self.scores[label] = self.scores.get(label, 0) + int(weight * self.scale)
        self.count += 1
        # Even a unanimous completion cannot lock a panel at or before halfway.
        if 2 * self.count <= self.budget:
            return None
        leader = max(self.scores, key=self.scores.__getitem__)
        second = max((v for k, v in self.scores.items() if k != leader), default=0)
        margin = self.scores[leader] - second
        if margin <= (self.budget - self.count) * self.scale + self.count:
            return None
        return ModeDecision(
            certified=True, deterministic_lock=True, winner=leader, leader=leader,
            n_samples=self.count, log_evidence=0.0, log_threshold=self.threshold(leader),
            margin_estimate=margin / (self.scale * self.count), scope="deterministic_budget",
        )


def _distribution_ballot(row: Sequence[float], k: int) -> Iterable[Tuple[int, float]]:
    # Match ASC-D's clamping, sequential sum, and subnormal normalization.
    if len(row) != k:
        raise ValueError(f"Expected a consensus vector with {k} entries")
    total = 0.0
    for x in row:
        if not math.isfinite(x):
            raise ValueError("Consensus probabilities must be finite")
        total += max(x, 0.0)
    if total == 0 or not math.isfinite(total):
        raise ValueError("Consensus probabilities must have positive finite mass")
    inv = 1.0 / total
    for i, x in enumerate(row):
        if x > 0:
            yield i, min(1.0, x * inv if math.isfinite(inv) else x / total)


def _validate_window(max_calls: int, concurrency: int) -> None:
    if isinstance(max_calls, bool) or not isinstance(max_calls, int) or max_calls < 1 or max_calls >= 1 << 64:
        raise ValueError("max_calls must be a positive unsigned 64-bit integer")
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")


async def _collect_consensus(
    spawn: Callable[[int], Awaitable[T]],
    prepare: Callable[[T], V],
    update_prefix: Callable[[V], ModeDecision],
    update_arrivals: Optional[Callable[[V], Optional[ModeDecision]]],
    decode: Callable[[int], Any],
    max_calls: int,
    concurrency: int,
) -> AsyncConsensusResult:
    pending: Dict[asyncio.Future[T], int] = {}
    buffer: Dict[int, Tuple[T, V]] = {}
    prefix: List[T] = []
    arrivals: List[T] = []
    launched = cancelled = 0
    decision = None
    evidence = prefix

    # Charge both running calls and ready results behind a straggler to the window.
    try:
        while len(prefix) < max_calls:
            while launched < min(max_calls, len(prefix) + concurrency):
                future = asyncio.ensure_future(spawn(launched))
                if future in pending:
                    raise ValueError("spawn must return a fresh awaitable for each call")
                pending[future] = launched
                launched += 1
            done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for future in sorted(done, key=pending.__getitem__):
                index = pending.pop(future)
                out = future.result()
                vote = prepare(out)
                buffer[index] = (out, vote)

                lock = None
                if update_arrivals is not None:
                    arrivals.append(out)
                    lock = update_arrivals(vote)

                while len(prefix) in buffer:
                    item, next_vote = buffer.pop(len(prefix))
                    prefix.append(item)
                    decision = update_prefix(next_vote)
                    if decision.n_samples != len(prefix):
                        raise ValueError(f"Invalid consensus observation at call {len(prefix) - 1}")
                    if decision.certified:
                        break
                if decision is not None and decision.certified:
                    break
                if lock is not None:
                    decision = lock
                    evidence = arrivals
                    break
            if decision is not None and decision.certified:
                break
    finally:
        for future in pending:
            if future.cancel():
                cancelled += 1
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    assert decision is not None
    return AsyncConsensusResult(
        certified=decision.certified,
        winner=decode(decision.winner) if decision.winner is not None else None,
        leader=decode(decision.leader) if decision.leader is not None else None,
        n_samples=decision.n_samples,
        n_cancelled=cancelled,
        log_evidence=decision.log_evidence,
        log_threshold=decision.log_threshold,
        margin_estimate=decision.margin_estimate,
        deterministic_lock=decision.deterministic_lock,
        scope=decision.scope,
        raw_outputs=evidence,
    )


def _answer_key(answer: Any, ancestors: Optional[set] = None) -> Any:
    """Freeze a supported answer into a type-preserving, hashable value."""
    kind = type(answer)
    if kind is float and not math.isfinite(answer):
        raise ValueError("Consensus answer labels must contain only finite numbers")
    if answer is None or kind in (bool, int, float, str, bytes):
        return kind, answer
    if kind not in (dict, list, tuple):
        raise TypeError("Unsupported consensus label type; use extract_answer to return a supported label")

    if ancestors is None:
        ancestors = set()
    identity = id(answer)
    if identity in ancestors:
        raise ValueError("Consensus answer labels must be acyclic")
    ancestors.add(identity)
    try:
        if kind is dict:
            items = frozenset((_answer_key(k, ancestors), _answer_key(v, ancestors))
                              for k, v in answer.items())
        else:
            items = tuple(_answer_key(v, ancestors) for v in answer)
        return kind, items
    finally:
        ancestors.remove(identity)


async def consensus(
    spawn_fn: Callable[[int], Awaitable[T]],
    *,
    extract_answer: Optional[Callable[[T], Any]] = None,
    extract_weight: Optional[Callable[[T], float]] = None,
    delta: float = 0.05,
    max_calls: int = 32,
    concurrency: int = 4,
    deterministic_lock: bool = True,
) -> AsyncConsensusResult:
    """Run stochastic rollouts with at most `concurrency` calls ahead of the prefix.

    Statistical evidence consumes successive call indices starting at zero. Those
    observations must meet CiteStopper's sampling assumptions, e.g. independent
    identically distributed rollouts. Extractors must depend only on each output.
    Labels may be None, bool, int, finite float, str, bytes, or acyclic nested
    dicts, lists and tuples of these built-in types. Types and sequence order are
    significant. Dict insertion order is ignored. Use extract_answer for other
    types and keep returned outputs stable. Each call returns a fresh awaitable. A
    stalled early index can fill the window and block new launches. Errors
    propagate and outstanding tasks are cancelled.

    A fixed-budget lock may use any completed calls. For an out-of-order lock,
    raw_outputs contains the ballots used, scope is deterministic_budget, and
    log_evidence is neutral (0.0). A statistical result returns the consumed prefix.
    """
    from ._native import CiteStopper

    _validate_window(max_calls, concurrency)
    prefix = CiteStopper(delta=delta, max_budget=max_calls if deterministic_lock else None)
    tally = _BudgetTally(max_calls, lambda i: math.log((i + 1) * (i + 2)) - math.log(delta))
    answer_to_id: Dict[Any, int] = {}
    answers: List[Any] = []

    def prepare(out: T) -> Tuple[int, float]:
        ans = extract_answer(out) if extract_answer is not None else out
        key = _answer_key(ans)
        if key not in answer_to_id:
            answer_to_id[key] = len(answers)
            answers.append(ans)
        weight = float(extract_weight(out)) if extract_weight is not None else 1.0
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Consensus weights must be positive and finite")
        return answer_to_id[key], min(1.0, weight)

    def observe(vote: Tuple[int, float]) -> ModeDecision:
        if extract_weight is None:
            return prefix.update(vote[0])
        return prefix.update_weighted(*vote)

    return await _collect_consensus(
        spawn_fn, prepare, observe,
        (lambda vote: tally.update((vote,))) if deterministic_lock and concurrency > 1 else None,
        answers.__getitem__, max_calls, concurrency,
    )


async def consensus_dist(
    spawn_fn: Callable[[int], Awaitable[T]],
    *,
    extract_probs: Callable[[T], Sequence[float]],
    labels: Optional[Sequence[Any]] = None,
    k: Optional[int] = None,
    delta: float = 0.05,
    max_calls: int = 32,
    concurrency: int = 4,
) -> AsyncConsensusResult:
    """Apply ASC-D to score vectors with the sampling and ordering contract of consensus.

    extract_probs must be a deterministic function of the output. Malformed vectors
    raise ValueError. An out-of-order finite lock reports neutral log_evidence.
    """
    from ._native import AscdStopper

    if labels is not None:
        n_k = len(labels)
    elif k is not None:
        n_k = k
    else:
        raise ValueError("Provide either `labels` or `k`")

    _validate_window(max_calls, concurrency)
    prefix = AscdStopper(k=n_k, delta=delta, max_budget=max_calls)
    tally = _BudgetTally(max_calls, lambda _: math.log(n_k) - math.log(delta))
    return await _collect_consensus(
        spawn_fn, lambda out: [float(x) for x in extract_probs(out)], prefix.update,
        (lambda row: tally.update(_distribution_ballot(row, n_k))) if concurrency > 1 else None,
        labels.__getitem__ if labels is not None else int, max_calls, concurrency,
    )


def extract_logprob_distribution(
    top_logprobs: Dict[str, float],
    candidate_tokens: Sequence[str],
    temperature: float = 1.0,
) -> List[float]:
    """Convert OpenAI / vLLM / OpenRouter `top_logprobs` dict into a normalized simplex vector.

    Drop-in helper for feeding grey-box LLM logprobs directly into `AscdStopper`.
    """
    import math

    if not candidate_tokens:
        raise ValueError("candidate_tokens must be non-empty")
    inv_t = 1.0 / max(temperature, 1e-9)
    # Match exact or stripped uppercase tokens cleanly
    norm_map = {k.strip().upper(): v for k, v in top_logprobs.items()}
    raw: List[float] = []
    min_seen = min(top_logprobs.values()) - 10.0 if top_logprobs else -20.0
    for tok in candidate_tokens:
        if tok in top_logprobs:
            lp = top_logprobs[tok]
        else:
            lp = norm_map.get(tok.strip().upper(), min_seen)
        raw.append(lp * inv_t)
    m = max(raw)
    exps = [math.exp(v - m) for v in raw]
    total = sum(exps)
    if total <= 0.0:
        u = 1.0 / len(candidate_tokens)
        return [u] * len(candidate_tokens)
    return [v / total for v in exps]


async def race_agents(
    eval_fn: Callable[[int, Any], Awaitable[float]],
    n_arms: int,
    tasks: Sequence[Any],
    *,
    delta: float = 0.05,
    paired: bool = True,
    max_tasks: Optional[int] = None,
) -> Tuple[Optional[int], int, List[int]]:
    """Adaptively race `n_arms` agents/prompts across `tasks` and halt losers early.

    Returns `(winner_idx, evals_used, remaining_active_arms)`.
    """
    from ._native import AgentRace

    race = AgentRace(n_arms=n_arms, delta=delta, paired=paired)
    limit = min(len(tasks), max_tasks) if max_tasks is not None else len(tasks)
    evals = 0

    if paired:
        for t_idx in range(limit):
            task = tasks[t_idx]
            active = [a for a in range(n_arms) if race.is_active(a)]
            if len(active) <= 1:
                break
            scores = [float("nan")] * n_arms
            results = await asyncio.gather(*(eval_fn(a, task) for a in active))
            for a, s in zip(active, results):
                scores[a] = float(s)
                evals += 1
            winner = race.observe_paired(scores)
            if winner is not None:
                return winner, evals, [winner]
    else:
        cursors = [0] * n_arms
        while True:
            winner = race.winner()
            if winner is not None:
                return winner, evals, [winner]
            arm = race.next_arm_lucb()
            if cursors[arm] >= limit:
                # Try any active arm that still has remaining tasks
                fallback = next(
                    (a for a in range(n_arms) if race.is_active(a) and cursors[a] < limit),
                    None,
                )
                if fallback is None:
                    break
                arm = fallback
            score = float(await eval_fn(arm, tasks[cursors[arm]]))
            cursors[arm] += 1
            evals += 1
            race.observe_arm(arm, score)

    active = [a for a in range(n_arms) if race.is_active(a)]
    return race.winner(), evals, active
