"""Opt-in offline configuration search; never mutates a running agent."""
from __future__ import annotations

import math
import random
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

Config = Mapping[str, float]


@dataclass(frozen=True)
class Evaluation:
    """Aggregate, redacted evaluation scores; higher quality is better."""

    quality: float
    latency_ms: float
    cost: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.quality, self.latency_ms, self.cost)):
            raise ValueError("evaluation scores must be finite")
        if not 0 <= self.quality <= 1 or min(self.latency_ms, self.cost) < 0:
            raise ValueError("invalid evaluation scores")


@dataclass(frozen=True)
class CandidateReport:
    """A proposed configuration, not an authorization to deploy."""

    version: str
    baseline: tuple[tuple[str, float], ...]
    candidate: tuple[tuple[str, float], ...]
    baseline_score: Evaluation
    candidate_score: Evaluation
    accepted: bool
    trials: int


def _within_ratio(value: float, baseline: float, max_ratio: float) -> bool:
    # Caps are decimal: 65.09 is within 1.15x of 56.6. Binary float products and
    # quotients round either way at the boundary, so compare the shortest decimal
    # representations exactly. A zero baseline only admits a zero value.
    def exact(number: float) -> Fraction:
        # bool is an int, and Evaluation already accepts it as a numeric score.
        return Fraction(number) if isinstance(number, int) else Fraction(str(number))

    return exact(value) <= exact(baseline) * exact(max_ratio)


Evaluator = Callable[[Config, Sequence[str]], Awaitable[Evaluation]]


async def optimize(
    baseline: Config,
    bounds: Mapping[str, tuple[float, float]],
    *,
    train_cases: Sequence[str],
    heldout_cases: Sequence[str],
    evaluate: Evaluator,
    seed: int = 0,
    max_trials: int = 10,
    max_latency_ratio: float = 1.0,
    max_cost_ratio: float = 1.0,
    version: str = "v1",
) -> CandidateReport:
    """Search training cases, then compare only the winner on held-out cases.

    Case IDs refer to caller-owned frozen datasets. The evaluator is supplied
    by the application; this function has no access to sessions or deployment.
    """
    train, heldout = tuple(train_cases), tuple(heldout_cases)
    if not train or not heldout or set(train) & set(heldout):
        raise ValueError("training and held-out cases must be nonempty and disjoint")
    if not 1 <= max_trials <= 1000:
        raise ValueError("max_trials must be in [1, 1000]")
    if not all(math.isfinite(x) and x > 0 for x in (max_latency_ratio, max_cost_ratio)):
        raise ValueError("ratios must be finite and positive")
    original = dict(baseline)
    ranges = dict(bounds)
    for key, value in original.items():
        if not math.isfinite(value):
            raise ValueError(f"non-finite baseline: {key}")
    for key, (low, high) in ranges.items():
        if key not in original or not (
            math.isfinite(low) and math.isfinite(high) and low <= original[key] <= high
        ):
            raise ValueError(f"invalid bounds: {key}")

    rng = random.Random(seed)
    winner = original.copy()
    best = await evaluate(winner.copy(), train)
    for _ in range(max_trials):
        candidate = original.copy()
        for key, (low, high) in sorted(ranges.items()):
            candidate[key] = rng.uniform(low, high)
        score = await evaluate(candidate.copy(), train)
        if score.quality > best.quality:
            winner, best = candidate, score

    old = await evaluate(original.copy(), heldout)
    new = old if winner == original else await evaluate(winner.copy(), heldout)
    accepted = (
        winner != original
        and new.quality > old.quality
        and _within_ratio(new.latency_ms, old.latency_ms, max_latency_ratio)
        and _within_ratio(new.cost, old.cost, max_cost_ratio)
    )
    return CandidateReport(
        version, tuple(sorted(original.items())), tuple(sorted(winner.items())),
        old, new, accepted, max_trials,
    )
