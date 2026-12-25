"""Opt-in graph evidence retrieval for voice turns."""
from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True)
class Edge:
    """A directed relation with caller-controlled source provenance."""

    subject: str
    relation: str
    target: str
    source_id: str


@dataclass(frozen=True)
class RetrievalResult:
    """Evidence, not instructions. Context budget is measured in UTF-8 bytes."""

    status: Literal["ok", "empty", "timeout", "unavailable"]
    context: str
    source_ids: tuple[str, ...]


_SEED_CHECKS_PER_YIELD = 256


def _words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", text.casefold()))


class GraphProvider(Protocol):
    async def retrieve(
        self, query: str, *, max_hops: int, max_edges: int
    ) -> Sequence[Edge]:
        """Return bounded graph evidence. Implementations must honor cancellation."""
        ...


class LocalGraph:
    """Small deterministic graph for local/offline applications.

    Entity lookup matches each normalized subject as a contiguous, ordered word
    sequence in the query; outgoing edges are traversed breadth first. This is
    not an embedding or database adapter.
    """

    def __init__(self, edges: Iterable[Edge]) -> None:
        self._adj: dict[str, list[Edge]] = defaultdict(list)
        for edge in sorted(set(edges), key=lambda e: (
            e.subject, e.relation, e.target, e.source_id
        )):
            self._adj[edge.subject].append(edge)
        # Normalize subjects once so a turn never tokenizes or sorts the graph.
        self._subjects: dict[str, list[tuple[tuple[str, ...], str]]] = defaultdict(list)
        for name in sorted(self._adj):
            words = _words(name)
            if words:
                self._subjects[words[0]].append((words, name))

    async def _seeds(self, query: str) -> list[str]:
        tokens = _words(query)
        found: set[str] = set()
        checked = 0
        for start, token in enumerate(tokens):
            for words, name in self._subjects.get(token, ()):
                if tokens[start : start + len(words)] == words:
                    found.add(name)
                checked += 1
                if checked % _SEED_CHECKS_PER_YIELD == 0:
                    await asyncio.sleep(0)
        return sorted(found)

    async def retrieve(
        self, query: str, *, max_hops: int, max_edges: int
    ) -> Sequence[Edge]:
        """Return unique reachable edges in deterministic breadth-first order."""
        if not 1 <= max_hops <= 8 or not 1 <= max_edges <= 256:
            raise ValueError("invalid traversal limits")
        seeds = await self._seeds(query)
        queue = deque((name, 0) for name in seeds)
        visited = set(seeds)
        result: list[Edge] = []
        seen: set[Edge] = set()
        while queue and len(result) < max_edges:
            node, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for edge in self._adj.get(node, ()):
                if edge not in seen:
                    seen.add(edge)
                    result.append(edge)
                    if len(result) == max_edges:
                        return result
                if edge.target not in visited:
                    visited.add(edge.target)
                    queue.append((edge.target, depth + 1))
            await asyncio.sleep(0)
        return result


async def retrieve_context(
    provider: GraphProvider,
    query: str,
    *,
    timeout: float = 0.2,
    max_hops: int = 2,
    max_edges: int = 16,
    max_bytes: int = 4096,
) -> RetrievalResult:
    """Fetch bounded evidence, failing open on provider errors or timeout.

    The timeout assumes a cooperative async provider. Cancellation of the
    caller is deliberately not swallowed. The result is untrusted JSON data.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    if not 1 <= max_hops <= 8 or not 1 <= max_edges <= 256 or max_bytes < 2:
        raise ValueError("invalid retrieval limits")
    deadline = time.monotonic() + timeout
    try:
        edges = await asyncio.wait_for(
            provider.retrieve(query, max_hops=max_hops, max_edges=max_edges),
            timeout=timeout,
        )
    except (TimeoutError, asyncio.TimeoutError):
        return RetrievalResult("timeout", "", ())
    except Exception:
        return RetrievalResult("unavailable", "", ())
    if time.monotonic() > deadline:
        # A provider that finished without yielding cannot be interrupted by the timer.
        return RetrievalResult("timeout", "", ())

    rows: list[str] = []
    sources: set[str] = set()
    size = 2  # JSON array brackets
    for edge in edges[:max_edges]:
        row = json.dumps(
            {"subject": edge.subject, "relation": edge.relation,
             "target": edge.target, "source_id": edge.source_id},
            ensure_ascii=True, separators=(",", ":"),
        )
        extra = len(row.encode("utf-8")) + bool(rows)
        if size + extra > max_bytes:
            continue
        rows.append(row)
        sources.add(edge.source_id)
        size += extra
    if not rows:
        return RetrievalResult("empty", "", ())
    return RetrievalResult("ok", "[" + ",".join(rows) + "]", tuple(sorted(sources)))
