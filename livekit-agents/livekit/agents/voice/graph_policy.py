"""Offline improvement of graph retrieval policies using evaluation callbacks."""
from __future__ import annotations

import math
import random
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalPolicy:
    """Bounded retrieval configuration; mix weights graph versus lexical rank."""

    hops: int
    results: int
    graph_weight: float

    def __post_init__(self) -> None:
        if not 1 <= self.hops <= 8 or not 1 <= self.results <= 64:
            raise ValueError("policy bounds exceeded")
        if not math.isfinite(self.graph_weight) or not 0 <= self.graph_weight <= 1:
            raise ValueError("graph weight must be in [0, 1]")


@dataclass(frozen=True)
class Score:
    """Aggregate scores computed over a frozen case set."""

    quality: float
    coverage: float
    p95_ms: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.quality, self.coverage, self.p95_ms)):
            raise ValueError("non-finite score")
        if not 0 <= self.quality <= 1 or not 0 <= self.coverage <= 1 or self.p95_ms < 0:
            raise ValueError("invalid score")


@dataclass(frozen=True)
class Recommendation:
    """Advisory report only; deployment requires separate approval."""

    version: str
    baseline: RetrievalPolicy
    candidate: RetrievalPolicy
    baseline_score: Score
    candidate_score: Score
    accepted: bool
    evaluated: int


Evaluator = Callable[[RetrievalPolicy, tuple[str, ...]], Awaitable[Score]]


async def improve_policy(
    baseline: RetrievalPolicy, *,
    train_cases: Sequence[str], heldout_cases: Sequence[str],
    evaluate: Evaluator, max_trials: int = 20, seed: int = 0,
    latency_budget_ms: float = 200.0, version: str = "v1",
) -> Recommendation:
    """Evolve around the training winner; evaluate only one held-out candidate.

    The caller supplies an offline evaluator and stable case IDs. Acceptance
    requires better held-out quality, no coverage regression and no latency
    regression beyond the baseline or absolute budget.
    """
    train, heldout = tuple(train_cases), tuple(heldout_cases)
    if not train or not heldout or set(train) & set(heldout):
        raise ValueError("training and held-out cases must be disjoint and nonempty")
    if not 1 <= max_trials <= 1000:
        raise ValueError("invalid trial budget")
    if not math.isfinite(latency_budget_ms) or latency_budget_ms <= 0:
        raise ValueError("invalid latency budget")
    rng = random.Random(seed)
    winner = baseline
    best = await evaluate(baseline, train)
    seen = {baseline}
    evaluated = 0
    for _ in range(max_trials):
        policy = RetrievalPolicy(
            max(1, min(8, winner.hops + rng.choice((-1, 0, 1)))),
            max(1, min(64, winner.results + rng.choice((-4, 0, 4)))),
            round(max(0, min(1, winner.graph_weight + rng.choice((-0.1, 0, 0.1)))), 4),
        )
        if policy in seen:
            continue
        seen.add(policy)
        score = await evaluate(policy, train)
        evaluated += 1
        if (score.p95_ms <= latency_budget_ms and score.coverage >= best.coverage
                and score.quality > best.quality):
            winner, best = policy, score
    old = await evaluate(baseline, heldout)
    new = old if winner == baseline else await evaluate(winner, heldout)
    accepted = (
        winner != baseline and new.quality > old.quality and new.coverage >= old.coverage
        and new.p95_ms <= min(old.p95_ms, latency_budget_ms)
    )
    return Recommendation(version, baseline, winner, old, new, accepted, evaluated)
