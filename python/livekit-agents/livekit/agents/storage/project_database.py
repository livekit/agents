"""A project database in AgentDB (``DB_...``), opened by its id: plain statements, no threads.

Threads have their own databases, which the core opens for a thread's store. A project database
holds data that outlives every thread, such as what a deploy step prepares for all calls. This
module is the smallest client for it: ``create_project_database`` makes one through the Public
API, and ``ProjectDatabase`` runs one statement at a time on its data plane (``wsdb`` over a
WebSocket: ``Hello``, then ``Exec`` or ``Query``, each answered by request id). It has no
transactions, no reconnect and no connection pool; it suits a deploy step and a read at a call's
start. A token for the database alone is minted from the API key and secret for each connection.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlparse

from ..log import logger
from .context import SqlValue

__all__ = [
    "DbRow",
    "DbValue",
    "ProjectDatabase",
    "ProjectDatabaseError",
    "create_project_database",
    "public_api_url",
]

_STAGING_URL = "https://beta-api.staging.livekit.cloud"
_PRODUCTION_URL = "https://beta-api.livekit.cloud"
_TOKEN_TTL_S = 600
# answers that say the request applied nothing: redial (the database moved or was evicted), or
# send it again after a backoff (pressure, an owner not serving now, an expired snapshot)
_REDIAL = frozenset({"wrong_shard_server", "idle_evicted"})
_BACKOFF = frozenset({"retry", "unavailable", "snapshot_expired"})
_TIMEOUT_S = 20.0


DbValue = str | int | float | bytes | None
"""A value a project database returns: SQLite's classes, a blob as ``bytes``."""

DbRow = list[DbValue]


class ProjectDatabaseError(RuntimeError):
    """The database refused a statement, or the connection failed."""

    def __init__(self, message: str, code: str = "") -> None:
        super().__init__(f"{code}: {message}" if code else message)
        self.code = code


def public_api_url(project_url: str) -> str:
    """The Public API base URL of a project URL (``LIVEKIT_URL``): LiveKit Cloud projects use the
    Cloud Public API; any other host serves it itself."""
    http = project_url
    if http.startswith("wss://"):
        http = "https://" + http[len("wss://") :]
    elif http.startswith("ws://"):
        http = "http://" + http[len("ws://") :]
    host = urlparse(http).hostname or ""
    if host.endswith(".staging.livekit.cloud"):
        return _STAGING_URL
    if host.endswith(".livekit.cloud"):
        return _PRODUCTION_URL
    return http.rstrip("/")


@dataclass(frozen=True)
class _Credentials:
    url: str
    api_key: str
    api_secret: str

    @classmethod
    def from_env(cls, url: str | None, api_key: str | None, api_secret: str | None) -> _Credentials:
        url = url or os.environ.get("LIVEKIT_URL", "")
        api_key = api_key or os.environ.get("LIVEKIT_API_KEY", "")
        api_secret = api_secret or os.environ.get("LIVEKIT_API_SECRET", "")
        if not (url and api_key and api_secret):
            raise ProjectDatabaseError(
                "a project database needs LIVEKIT_URL, LIVEKIT_API_KEY and LIVEKIT_API_SECRET"
            )
        return cls(url, api_key, api_secret)

    def token(self, *, database_id: str | None = None, create: bool = False) -> str:
        from datetime import timedelta

        from livekit.api.access_token import AccessToken, AgentDatabaseGrants

        grants = AgentDatabaseGrants(
            database_ids=[database_id] if database_id else None,
            read=database_id is not None,
            write=database_id is not None,
            create=create,
        )
        token = AccessToken(self.api_key, self.api_secret).with_ttl(timedelta(seconds=_TOKEN_TTL_S))
        return token.with_agent_database_grants(grants).to_jwt()


async def create_project_database(
    *,
    url: str | None = None,
    api_key: str | None = None,
    api_secret: str | None = None,
) -> str:
    """Create a project database without an expiry; returns its id (``DB_...``). The project
    comes from the credentials (``LIVEKIT_URL``, ``LIVEKIT_API_KEY``, ``LIVEKIT_API_SECRET`` by
    default)."""
    import aiohttp

    credentials = _Credentials.from_env(url, api_key, api_secret)
    endpoint = f"{public_api_url(credentials.url)}/v0/projects/p_/databases"
    headers = {
        "Authorization": f"Bearer {credentials.token(create=True)}",
        "Accept": "application/json",
        "api-version": "v0",
    }
    timeout = aiohttp.ClientTimeout(total=_TIMEOUT_S)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(endpoint, json={}, headers=headers) as response:
            body = await response.json(content_type=None)
            if response.status != 200 or not isinstance(body, dict):
                raise ProjectDatabaseError(f"create database: HTTP {response.status}: {body!r}")
    database_id = body.get("database_id") or body.get("databaseId")
    if not isinstance(database_id, str) or not database_id:
        raise ProjectDatabaseError(f"create database: no database id in {body!r}")
    return database_id


class WireSocket(Protocol):
    """One WebSocket carrying binary frames; ``closed`` once either side closed it."""

    @property
    def closed(self) -> bool: ...

    async def send(self, data: bytes) -> None: ...

    async def recv(self) -> bytes: ...

    async def close(self) -> None: ...


Connect = Callable[[str, dict[str, str]], Awaitable[WireSocket]]
"""Opens the data plane's WebSocket at a URL with the upgrade's headers."""


class _AiohttpSocket:
    def __init__(self, session: Any, socket: Any) -> None:
        self._session = session
        self._socket = socket

    @property
    def closed(self) -> bool:
        return bool(self._socket.closed)

    async def send(self, data: bytes) -> None:
        await self._socket.send_bytes(data)

    async def recv(self) -> bytes:
        import aiohttp

        message = await self._socket.receive()
        if message.type == aiohttp.WSMsgType.BINARY:
            return bytes(message.data)
        raise ProjectDatabaseError(f"the database connection ended ({message.type.name})")

    async def close(self) -> None:
        await self._socket.close()
        await self._session.close()


async def _aiohttp_connect(url: str, headers: dict[str, str]) -> WireSocket:
    import aiohttp

    session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None))
    try:
        socket = await session.ws_connect(url, headers=headers)
    except BaseException:
        await session.close()
        raise
    return _AiohttpSocket(session, socket)


class ProjectDatabase:
    """One project database, by id. ``execute`` and ``fetch`` run one statement each, in order;
    the first call connects. Use it as an async context manager or call ``aclose``."""

    def __init__(
        self,
        database_id: str,
        *,
        url: str | None = None,
        api_key: str | None = None,
        api_secret: str | None = None,
        connect: Connect | None = None,
        timeout: float = _TIMEOUT_S,
        retry_delays: Sequence[float] = (0.1, 0.5),
    ) -> None:
        if not database_id.startswith("DB_"):
            raise ProjectDatabaseError(f"{database_id!r} is not a project database id (DB_...)")
        self.database_id = database_id
        self._credentials = (url, api_key, api_secret)
        self._connect = connect or _aiohttp_connect
        self._timeout = timeout
        self._retry_delays = tuple(retry_delays)
        self._socket: WireSocket | None = None
        self._next_id = 0
        self._lock = asyncio.Lock()

    async def __aenter__(self) -> ProjectDatabase:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        socket, self._socket = self._socket, None
        if socket is not None:
            await socket.close()

    async def execute(self, sql: str, params: Sequence[SqlValue] | None = None) -> int:
        """Run a statement that returns no rows; returns the rows it changed."""
        changed = 0

        async def attempt() -> None:
            nonlocal changed
            changed = 0
            for answer in await self._request("exec", sql, params):
                if answer.WhichOneof("message") == "exec_result":
                    changed = int(answer.exec_result.rows_affected)

        await self._with_retries(attempt)
        return changed

    async def fetch(self, sql: str, params: Sequence[SqlValue] | None = None) -> list[DbRow]:
        """Run a query; returns its rows."""
        rows: list[DbRow] = []

        async def attempt() -> None:
            nonlocal rows
            rows = []
            for answer in await self._request("query", sql, params):
                if answer.WhichOneof("message") == "column_batch":
                    rows += _rows(answer.column_batch)

        await self._with_retries(attempt)
        return rows

    async def _with_retries(self, attempt: Callable[[], Awaitable[None]]) -> None:
        """Run a request, sending it again when the server says it applied nothing: at once on a
        new socket for ``wrong_shard_server`` or ``idle_evicted`` (the database moved or was
        evicted; the old socket retires), after a backoff for ``retry``, ``unavailable`` or
        ``snapshot_expired``; at most ``len(retry_delays) + 1`` attempts. Other errors raise."""
        async with self._lock:
            for tried in range(len(self._retry_delays) + 1):
                try:
                    await attempt()
                    return
                except ProjectDatabaseError as e:
                    if tried == len(self._retry_delays):
                        raise
                    if e.code in _REDIAL:
                        await self._drop()
                        if tried == 0:
                            continue  # the first redial goes at once
                    elif e.code not in _BACKOFF:
                        raise
                    logger.debug(
                        "project database request sent again",
                        extra={"code": e.code, "attempt": tried + 2},
                    )
                    await asyncio.sleep(self._retry_delays[tried])

    async def _request(self, kind: str, sql: str, params: Sequence[SqlValue] | None) -> list[Any]:
        """One request's answers, up to its ``exec_result`` or ``done``; a query's row batches are
        credited as they arrive."""
        from livekit.protocol.agentdb import AgentDB

        wire = AgentDB.Wire
        request_id = self._request_id()
        statement = _statement(sql, params)
        message = (
            wire.ClientMessage(request_id=request_id, exec=statement)
            if kind == "exec"
            else wire.ClientMessage(request_id=request_id, query=statement)
        )
        socket = await self._sent(message.SerializeToString())
        answers = []
        while True:
            answer = await self._answer(socket, request_id)
            answers.append(answer)
            got = answer.WhichOneof("message")
            if got == "column_batch":
                credit = wire.ClientMessage(request_id=request_id, credit=wire.Credit(batches=1))
                await socket.send(credit.SerializeToString())
            elif got in ("exec_result", "done"):
                return answers

    async def _sent(self, data: bytes) -> WireSocket:
        """Send a request's first frame; returns the socket its answers come on.

        A socket the server closed while it sat idle (between a deploy's lookup and its write,
        say) is dropped and dialed again, with a fresh token, once. Only a frame that was never
        sent is sent again: a request whose answer is lost on the way is not repeated."""
        for attempt in range(2):
            socket = await self._socket_ready()
            if socket.closed:
                await self._drop()
                continue
            try:
                await socket.send(data)
                return socket
            except Exception as e:  # the frame did not leave: safe to send on a new socket
                await self._drop()
                if attempt:
                    raise ProjectDatabaseError(f"the database connection failed: {e}") from e
                logger.debug(
                    "project database socket closed; dialing again", extra={"error": str(e)}
                )
        raise ProjectDatabaseError("the database closed the connection as it opened")

    async def _drop(self) -> None:
        socket, self._socket = self._socket, None
        if socket is not None:
            try:
                await socket.close()
            except Exception:  # closing a socket that is already gone
                pass

    def _request_id(self) -> int:
        self._next_id += 1
        return self._next_id

    async def _socket_ready(self) -> WireSocket:
        if self._socket is not None:
            return self._socket
        from livekit.protocol.agentdb import AgentDB

        wire = AgentDB.Wire
        credentials = _Credentials.from_env(*self._credentials)
        base = public_api_url(credentials.url)
        url = "wss://" + base[len("https://") :] if base.startswith("https://") else base
        if url.startswith("http://"):
            url = "ws://" + url[len("http://") :]
        token = credentials.token(database_id=self.database_id)
        # the token rides the upgrade too, so the proxy in front of agent-db admits the socket; in a
        # header, never the URL, which proxies log
        upgrade = {"Authorization": f"Bearer {token}"}
        socket = await asyncio.wait_for(
            self._connect(f"{url}/v0/agentstore/db", upgrade), self._timeout
        )
        hello = wire.ClientMessage(
            request_id=0,
            hello=wire.Hello(token=token, database_id=self.database_id),
        )
        try:
            await socket.send(hello.SerializeToString())
            answer = await self._answer(socket, 0)
            if answer.WhichOneof("message") != "hello_ok":
                raise ProjectDatabaseError(f"the database answered hello with {answer!r}")
        except BaseException:
            await socket.close()
            raise
        logger.debug("project database connected", extra={"database_id": self.database_id})
        self._socket = socket
        return socket

    async def _answer(self, socket: WireSocket, request_id: int) -> Any:
        from livekit.protocol.agentdb import AgentDB

        while True:
            try:
                data = await asyncio.wait_for(socket.recv(), self._timeout)
            except Exception:
                # the next request dials again; this one's answer is lost, so it is not repeated
                if socket is self._socket:
                    await self._drop()
                raise
            answer = AgentDB.Wire.ServerMessage.FromString(data)
            kind = answer.WhichOneof("message")
            if kind == "pong" or (answer.request_id != request_id and kind != "error"):
                continue
            if kind == "error":
                raise ProjectDatabaseError(answer.error.message, answer.error.code)
            return answer


def _statement(sql: str, params: Sequence[SqlValue] | None) -> Any:
    from livekit.protocol.agentdb import AgentDB

    wire = AgentDB.Wire
    values = []
    for value in params or ():
        if value is None:
            values.append(wire.Value(null_value=True))
        elif isinstance(value, bool):
            values.append(wire.Value(int_value=int(value)))
        elif isinstance(value, int):
            values.append(wire.Value(int_value=value))
        elif isinstance(value, float):
            values.append(wire.Value(double_value=value))
        elif isinstance(value, bytes):
            values.append(wire.Value(blob_value=value))
        else:
            values.append(wire.Value(text_value=str(value)))
    return wire.Statement(sql=sql, params=values)


def _rows(batch: Any) -> list[DbRow]:
    """A column batch's rows: each column's values walked by their type tags."""
    columns: list[list[DbValue]] = []
    for column in batch.columns:
        values: list[DbValue] = []
        ints, doubles = iter(column.ints), iter(column.doubles)
        text_ends, blob_ends = iter(column.text_ends), iter(column.blob_ends)
        text_at = blob_at = 0
        for tag in bytes(column.types):
            if tag == 1:
                values.append(next(ints))
            elif tag == 2:
                values.append(next(doubles))
            elif tag == 3:
                end = next(text_ends)
                values.append(bytes(column.text_data[text_at:end]).decode())
                text_at = end
            elif tag == 4:
                end = next(blob_ends)
                values.append(bytes(column.blob_data[blob_at:end]))
                blob_at = end
            else:
                values.append(None)
        columns.append(values)
    return [list(row) for row in zip(*columns, strict=True)] if columns else []
