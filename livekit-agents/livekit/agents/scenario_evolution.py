"""Offline, bounded generation of synthetic scenario candidates."""
from __future__ import annotations

import hashlib
import random
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Literal

FailureClass = Literal["interruption", "silence", "tool_error", "multilingual"]
_CLASSES = ("interruption", "silence", "tool_error", "multilingual")


@dataclass(frozen=True)
class ScenarioVariant:
    """Synthetic perturbation of a caller-owned scenario ID."""

    parent_id: str
    failure_class: FailureClass
    delay_ms: int
    repetitions: int
    signature: str


async def evolve(
    baseline_ids: Sequence[str],
    failure_classes: Sequence[FailureClass],
    *,
    evaluate: Callable[[ScenarioVariant], Awaitable[bool]],
    seed: int = 0,
    max_evaluations: int = 20,
) -> tuple[ScenarioVariant, ...]:
    """Return unique failing variants for human review; never alter the corpus.

    The evaluator returns True for a pass. No conversation text is accepted.
    """
    ids, classes = tuple(baseline_ids), tuple(failure_classes)
    if not ids or not classes or any(c not in _CLASSES for c in classes):
        raise ValueError("nonempty baseline IDs and known failure classes required")
    if not 1 <= max_evaluations <= 1000:
        raise ValueError("max_evaluations must be in [1, 1000]")
    rng = random.Random(seed)
    seen: set[str] = set()
    failures: list[ScenarioVariant] = []
    for _ in range(max_evaluations):
        if failures and rng.random() < 0.5:
            parent = rng.choice(failures)
            source, category = parent.parent_id, parent.failure_class
            delay = max(0, min(5000, parent.delay_ms + rng.choice((-100, 100))))
            repetitions = max(1, min(5, parent.repetitions + rng.choice((-1, 1))))
        else:
            source, category = rng.choice(ids), rng.choice(classes)
            delay, repetitions = rng.randrange(0, 5001, 100), rng.randint(1, 5)
        key = repr((source, category, delay, repetitions))
        signature = hashlib.sha256(key.encode()).hexdigest()
        if signature in seen:
            continue
        seen.add(signature)
        variant = ScenarioVariant(source, category, delay, repetitions, signature)
        if not await evaluate(variant):
            failures.append(variant)
    return tuple(failures)
