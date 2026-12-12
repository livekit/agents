"""Opt-in HydraDB graph evidence retrieval using its native HTTP API."""

from __future__ import annotations

import asyncio
import json
import math
import re
import sys
from dataclasses import dataclass
from typing import Literal
from urllib.parse import quote, urlsplit

import aiohttp

if sys.version_info >= (3, 11):
    from asyncio import timeout as _timeout
else:
    from async_timeout import timeout as _timeout

# HydraDB scope components: ASCII alphanumerics plus "_", "-" and ".".
_COMPONENT_RE = re.compile(r"[A-Za-z0-9_.-]{1,128}")
_MAX_NAMESPACE_DEPTH = 8


def _is_component(value: str) -> bool:
    # "." and ".." are refused so URL normalization cannot rewrite the graph path.
    return _COMPONENT_RE.fullmatch(value) is not None and value not in (".", "..")


@dataclass(frozen=True)
class HydraEvidence:
    """Bounded graph evidence with source snapshot metadata."""

    status: Literal["ok", "empty", "timeout", "unavailable"]
    context: str = ""
    source_ids: tuple[str, ...] = ()
    read_epoch: int | None = None


class HydraDBRetriever:
    """Read application-owned Knowledge nodes via a fixed RELATES traversal.

    Caller owns the HTTP session, token, graph authorization and entity
    resolution. The server must be configured to authorize this graph/cell.
    """

    def __init__(
        self,
        session: aiohttp.ClientSession,
        *,
        endpoint: str,
        token: str,
        namespace: str,
        graph_id: str,
        cell_id: str,
        allow_local_http: bool = False,
    ) -> None:
        url = urlsplit(endpoint)
        local = url.hostname in ("localhost", "127.0.0.1", "::1")
        if not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("invalid HydraDB endpoint")
        if url.scheme != "https" and not (url.scheme == "http" and local and allow_local_http):
            raise ValueError("HTTPS required outside explicit loopback development")
        segments = namespace.split("/")
        if (
            not token
            or len(segments) > _MAX_NAMESPACE_DEPTH
            or not all(_is_component(v) for v in (*segments, graph_id, cell_id))
        ):
            raise ValueError("invalid routing configuration")
        self._session = session
        self._url = endpoint.rstrip("/") + "/v1/graphs/" + quote(graph_id, safe="") + "/query"
        self._headers = {
            "Authorization": "Bearer " + token,
            "X-Graph-Namespace": namespace,
            "Accept": "application/json",
        }
        self._cell = cell_id

    async def retrieve(
        self,
        entity_id: int,
        *,
        hops: int = 2,
        limit: int = 16,
        timeout: float = 0.2,
        max_context_bytes: int = 4096,
    ) -> HydraEvidence:
        """Fetch bounded evidence; a failed retrieval never fabricates context."""
        if type(entity_id) is not int or not 0 <= entity_id < 2**64:
            raise ValueError("entity ID must be an unsigned 64-bit integer")
        if type(hops) is not int or type(limit) is not int:
            raise ValueError("integer traversal limits required")
        if not 1 <= hops <= 3 or not 1 <= limit <= 64 or max_context_bytes < 2:
            raise ValueError("invalid retrieval limits")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("positive finite timeout required")
        # Only validated integer constants are interpolated. Entity IDs are bound.
        query = (
            f"MATCH (a:Knowledge {{id: $seed}})-[:RELATES*1..{hops}]->(b:Knowledge) "
            "RETURN DISTINCT b.id AS id, b.text AS text, b.source_id AS source_id "
            f"ORDER BY id LIMIT {limit}"
        )
        request = {
            "cell_id": self._cell,
            "query": query,
            "parameters": {"seed": entity_id},
            "page_size": limit,
        }

        async def fetch() -> HydraEvidence:
            async with self._session.post(
                self._url,
                headers=self._headers,
                json=request,
                allow_redirects=False,
            ) as response:
                if response.status != 200:
                    return HydraEvidence("unavailable")
                # Bound decoded response bytes even if transfer is compressed.
                body = bytearray()
                async for chunk in response.content.iter_chunked(8192):
                    body.extend(chunk)
                    if len(body) > 262144:
                        return HydraEvidence("unavailable")
                data = json.loads(body)
            if data.get("columns") != ["id", "text", "source_id"]:
                return HydraEvidence("unavailable")
            if data.get("next_cursor") is not None:
                # Unexpected pagination: don't present a partial snapshot as complete.
                return HydraEvidence("unavailable")
            rows: list[str] = []
            sources: set[str] = set()
            size = 2
            for row in data["rows"][:limit]:
                ident, text, source = row
                if (
                    ident.get("type") != "vertex_id"
                    or text.get("type") != "string"
                    or source.get("type") != "string"
                ):
                    continue
                if not isinstance(text.get("value"), str) or not isinstance(
                    source.get("value"), str
                ):
                    continue
                if not source["value"]:
                    continue
                evidence = json.dumps(
                    {"id": ident["value"], "text": text["value"], "source_id": source["value"]},
                    ensure_ascii=True,
                    separators=(",", ":"),
                )
                extra = len(evidence.encode()) + bool(rows)
                if size + extra > max_context_bytes:
                    continue
                rows.append(evidence)
                sources.add(source["value"])
                size += extra
            epoch = data.get("read_epoch")
            epoch = epoch if type(epoch) is int else None
            if not rows:
                return HydraEvidence("empty", read_epoch=epoch)
            return HydraEvidence("ok", "[" + ",".join(rows) + "]", tuple(sorted(sources)), epoch)

        try:
            # An in-task deadline: wait_for on Python 3.10 runs fetch in a second task
            # and can return its result instead of propagating caller cancellation.
            async with _timeout(timeout):
                return await fetch()
        except (TimeoutError, asyncio.TimeoutError):
            return HydraEvidence("timeout")
        except (aiohttp.ClientError, ValueError, KeyError, TypeError, AttributeError):
            return HydraEvidence("unavailable")
