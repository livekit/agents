"""Opt-in durable conversational fact storage for HydraDB's Bolt API."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class DurableFact:
    """An immutable approved fact with a caller-allocated globally unique ID."""

    fact_id: int
    relation: str
    value: str
    source_id: str
    expires_at: int


def _identity(value: int) -> None:
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("expected nonnegative signed 64-bit ID")


class HydraDBMemory:
    """Persist approved structured facts in a dedicated HydraDB graph.

    Driver must be an application-owned neo4j.AsyncDriver. IDs are global
    within the graph: reserve disjoint IDs for scopes and facts. Callers must
    authorize scope and fact ownership and never reuse IDs for different data.
    Expiry controls recall, not physical retention. The app owns deletion
    policy and credentials. No automatic conversation recording.

    The operator must confirm that every serving node uses the legacy Cypher
    engine and run the documented disposable-graph deletion smoke test before
    deployment. DataFusion does not support DETACH DELETE. The Bolt client
    cannot attest the server's actual engine; recheck after configuration changes.
    """

    def __init__(self, driver: Any, *, graph_id: str, cypher_engine: Literal["legacy"]) -> None:
        if cypher_engine != "legacy":
            raise ValueError("HydraDB memory requires the legacy Cypher engine")
        if not graph_id:
            raise ValueError("graph ID required")
        self._driver = driver
        self._graph_id = graph_id

    async def remember(self, scope_id: int, fact: DurableFact, *, consent: bool) -> None:
        """Store an immutable fact using a parameterized, retry-safe MERGE."""
        if consent is not True:
            raise PermissionError("explicit consent required")
        _identity(scope_id)
        _identity(fact.fact_id)
        if scope_id == fact.fact_id:
            raise ValueError("scope and fact IDs must differ")
        if type(fact.expires_at) is not int or not time.time() < fact.expires_at < 2**63:
            raise ValueError("future expiry required")
        if any(
            not isinstance(x, str) or not x or len(x) > 512
            for x in (fact.relation, fact.value, fact.source_id)
        ):
            raise ValueError("invalid fact field")
        # HydraDB requires one-hop writes and explicit node IDs. MERGE is
        # idempotent for the same endpoint/type; immutable IDs are essential.
        query = (
            "MERGE (s:VoiceMemoryScope {id: $scope})-[:REMEMBERS]->"
            "(f:VoiceMemoryFact {id: $fact, relation: $relation, value: $value, "
            "source_id: $source, expires_at: $expires})"
        )
        async with self._driver.session(database=self._graph_id) as session:
            result = await session.run(
                query,
                scope=scope_id,
                fact=fact.fact_id,
                relation=fact.relation,
                value=fact.value,
                source=fact.source_id,
                expires=fact.expires_at,
            )
            await result.consume()

    async def recall(
        self,
        scope_id: int,
        *,
        limit: int = 16,
        now: int | None = None,
    ) -> tuple[DurableFact, ...]:
        """Read unexpired facts for an application-authorized scope."""
        _identity(scope_id)
        if type(limit) is not int or not 1 <= limit <= 64:
            raise ValueError("limit must be in [1, 64]")
        cutoff = int(time.time()) if now is None else now
        _identity(cutoff)
        query = (
            "MATCH (s:VoiceMemoryScope {id: $scope})-[:REMEMBERS]->(f:VoiceMemoryFact) "
            "WHERE f.expires_at > $now "
            "RETURN f.id AS fact_id, f.relation AS relation, f.value AS value, "
            "f.source_id AS source_id, f.expires_at AS expires_at "
            f"ORDER BY fact_id LIMIT {limit}"
        )
        async with self._driver.session(database=self._graph_id) as session:
            result = await session.run(query, scope=scope_id, now=cutoff)
            records = await result.data()
        return tuple(DurableFact(**row) for row in records[:limit])

    async def forget(self, scope_id: int, fact_id: int) -> None:
        """Delete a fact reachable from its authorized owning scope.

        Requires exclusive fact ownership (no shared fact nodes). Deleting
        an unknown ID is a no-op. External backups/retention are not erased.
        A server that rejects deletion raises; callers must not report success.
        """
        _identity(scope_id)
        _identity(fact_id)
        if scope_id == fact_id:
            raise ValueError("scope and fact IDs must differ")
        query = (
            "MATCH (s:VoiceMemoryScope {id: $scope})-[:REMEMBERS]->"
            "(f:VoiceMemoryFact {id: $fact}) DETACH DELETE f"
        )
        async with self._driver.session(database=self._graph_id) as session:
            result = await session.run(query, scope=scope_id, fact=fact_id)
            await result.consume()
