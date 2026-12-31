"""A realtime session must notice a websocket that goes silent without closing."""

from __future__ import annotations

import asyncio
from typing import Any

import aiohttp
import pytest

from livekit.agents import APIConnectionError, APIConnectOptions
from livekit.plugins import openai

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]


class _Socket:
    """A connection with no server events, which answers pings only when it is alive."""

    def __init__(self, *, alive: bool) -> None:
        self.alive = alive
        self.close_code: int | None = None
        self.closed = False
        self._incoming: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()

    async def receive(self) -> aiohttp.WSMessage:
        return await self._incoming.get()

    async def send_str(self, data: str) -> None:
        pass

    async def ping(self) -> None:
        if self.alive:
            self._incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.PONG, b"", None))

    def exception(self) -> BaseException | None:
        return None

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None))


class _HTTPSession:
    def __init__(self, socket: _Socket) -> None:
        self.socket = socket
        self.connect_kwargs: dict[str, Any] = {}

    async def ws_connect(self, **kwargs: Any) -> _Socket:
        self.connect_kwargs = kwargs
        return self.socket


def _model(http: _HTTPSession) -> openai.realtime.RealtimeModel:
    return openai.realtime.RealtimeModel(
        api_key="test-key",
        http_session=http,  # type: ignore[arg-type]
        conn_options=APIConnectOptions(max_retry=0),
    )


async def test_silent_socket_raises_connection_error() -> None:
    http = _HTTPSession(_Socket(alive=False))
    session = _model(http).session()
    failed: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
    session.on("error", lambda ev: failed.done() or failed.set_result(ev))

    ev = await asyncio.wait_for(failed, 30)

    assert isinstance(ev.error, APIConnectionError)
    assert "connection lost" in str(ev.error)
    assert not ev.recoverable
    assert http.connect_kwargs["autoping"] is False
    # the fatal error ends the session task, and aclose() re-raises it
    with pytest.raises(APIConnectionError):
        await session.aclose()


async def test_quiet_socket_that_answers_pings_stays_connected() -> None:
    http = _HTTPSession(_Socket(alive=True))
    session = _model(http).session()
    errors: list[object] = []
    session.on("error", errors.append)

    await asyncio.sleep(60)

    assert errors == []
    assert not http.socket.closed
    await session.aclose()


async def test_silent_reconnects_use_up_the_retries() -> None:
    # every handshake succeeds, so only server traffic may reset the retry count
    class _Reconnecting(_HTTPSession):
        connections = 0

        async def ws_connect(self, **kwargs: Any) -> _Socket:
            self.connections += 1
            return _Socket(alive=False)

    http = _Reconnecting(_Socket(alive=False))
    model = openai.realtime.RealtimeModel(
        api_key="test-key",
        http_session=http,  # type: ignore[arg-type]
        conn_options=APIConnectOptions(max_retry=2),
    )
    session = model.session()
    failed: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

    def on_error(ev: Any) -> None:
        if not ev.recoverable and not failed.done():
            failed.set_result(ev)

    session.on("error", on_error)

    await asyncio.wait_for(failed, 120)

    assert http.connections == 3
    with pytest.raises(APIConnectionError):
        await session.aclose()
