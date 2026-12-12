"""Local, explicitly scoped conversation graph memory."""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryScope:
    """Application-authenticated tenant and subject identifiers."""

    tenant: str
    subject: str

    def __post_init__(self) -> None:
        if not self.tenant or not self.subject:
            raise ValueError("scope identifiers must not be empty")


@dataclass(frozen=True)
class GraphFact:
    """Caller-approved relation and provenance; not a raw transcript."""

    subject: str
    relation: str
    target: str
    source_id: str


class ConversationGraphMemory:
    """Single-event-loop local store; application owns identity and consent.

    All operations are synchronous and have no await points. Facts expire
    lazily on read/write. Capacity limits are global and per scope.
    """

    def __init__(
        self, *, max_scopes: int = 128, max_facts: int = 256,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if min(max_scopes, max_facts) <= 0:
            raise ValueError("positive capacity required")
        self._max_scopes = max_scopes
        self._max_facts = max_facts
        self._clock = clock
        self._data: dict[MemoryScope, dict[GraphFact, float]] = {}

    def _prune(self) -> None:
        now = self._clock()
        for scope, entries in list(self._data.items()):
            for fact, expires in list(entries.items()):
                if expires <= now:
                    del entries[fact]
            if not entries:
                del self._data[scope]

    def remember(
        self, scope: MemoryScope, facts: Iterable[GraphFact], *,
        consent: bool, ttl_seconds: float,
    ) -> None:
        """Atomically store approved facts, or reject the batch."""
        if consent is not True:
            raise PermissionError("explicit consent required")
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("positive finite TTL required")
        batch: set[GraphFact] = set()
        for fact in facts:
            if any(not v or len(v) > 512 for v in (
                fact.subject, fact.relation, fact.target, fact.source_id
            )):
                raise ValueError("invalid or oversized fact")
            batch.add(fact)
            if len(batch) > self._max_facts:
                raise OverflowError("fact capacity exceeded")
        self._prune()
        if not batch:
            return
        if scope not in self._data and len(self._data) >= self._max_scopes:
            raise OverflowError("scope capacity exceeded")
        current = self._data.get(scope, {}).copy()
        if len(current.keys() | batch) > self._max_facts:
            raise OverflowError("fact capacity exceeded")
        expires = self._clock() + ttl_seconds
        current.update((fact, expires) for fact in batch)
        self._data[scope] = current

    def recall(
        self, scope: MemoryScope, *, entity: str | None = None, limit: int | None = None,
    ) -> tuple[GraphFact, ...]:
        """Read live facts within the authorized scope in deterministic order."""
        if limit is None:
            limit = min(16, self._max_facts)
        if not 1 <= limit <= self._max_facts:
            raise ValueError("invalid recall limit")
        self._prune()
        facts = self._data.get(scope, {})
        return tuple(sorted(
            (f for f in facts if entity is None or entity in (f.subject, f.target)),
            key=lambda f: (f.subject, f.relation, f.target, f.source_id),
        )[:limit])

    def forget(self, scope: MemoryScope) -> None:
        """Delete all facts in a scope, e.g. when consent is withdrawn."""
        self._data.pop(scope, None)
