"""Tests for the Telnyx STT plugin: half-open socket detection.

Runs a real `SpeechStream` (its real `_run` loop, driven by `_main_task`) against
fake sockets handed out by a fake aiohttp session, so the connect kwargs and the
reconnect behaviour are assertable without a network. Same shape as the Deepgram
tests added in #7206.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import aiohttp
import pytest

from livekit.agents import APIConnectOptions, stt

pytestmark = pytest.mark.plugin("telnyx")

# Retry immediately so a reconnect shows up within the test timeout.
_FAST_RETRY = APIConnectOptions(max_retry=3, retry_interval=0.01, timeout=1.0)


async def _wait_until(predicate, *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting for the stream"
        await asyncio.sleep(0.01)


class _ParkedSocket:
    """A socket that accepts writes and never delivers anything: the half-open case
    from the client's point of view. `receive()` only returns once the socket is
    closed, and the test never lets that happen."""

    def __init__(self) -> None:
        self.closed = False
        self._closed = asyncio.Event()

    async def send_bytes(self, data: bytes) -> None:
        pass

    async def send_str(self, data: str) -> None:
        pass

    async def receive(self) -> aiohttp.WSMessage:
        await self._closed.wait()
        raise AssertionError("the test should never let recv_task resume")

    async def close(self) -> None:
        self.closed = True
        self._closed.set()


class _HeartbeatTimeoutSocket:
    """A socket in the state aiohttp leaves it in when a ping goes unanswered.

    The heartbeat closes the connection itself, so this arrives as WSMsgType.ERROR
    rather than as a close frame, and the reason lives only on `exception()`. After a
    few ERROR frames it reports CLOSED, which is what aiohttp does on the next pass;
    a recv loop that steps over the ERROR only recovers because of that.
    """

    def __init__(self) -> None:
        self.closed = False
        self.receives = 0

    async def send_bytes(self, data: bytes) -> None:
        pass

    async def send_str(self, data: str) -> None:
        pass

    def exception(self) -> BaseException:
        return aiohttp.ServerTimeoutError("No PONG received after 15.0 seconds")

    async def receive(self) -> aiohttp.WSMessage:
        self.receives += 1
        # yield, so a recv loop that steps over the error instead of ending fails the
        # receive-count assertion rather than starving the event loop
        await asyncio.sleep(0)
        if self.receives > 3:
            return aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None)
        return aiohttp.WSMessage(aiohttp.WSMsgType.ERROR, self.exception(), None)

    async def close(self) -> None:
        self.closed = True


class _FakeSession:
    """Stands in for the aiohttp session: records connect kwargs, hands out sockets."""

    def __init__(self, make_socket) -> None:
        self.closed = False
        self.kwargs: list[dict[str, Any]] = []
        self.sockets: list[Any] = []
        self._make_socket = make_socket

    async def ws_connect(self, url: str, **kwargs: Any) -> Any:
        self.kwargs.append(kwargs)
        ws = self._make_socket()
        self.sockets.append(ws)
        return ws

    async def close(self) -> None:
        self.closed = True


def _stream(session: _FakeSession, **stt_kwargs: Any):
    from livekit.plugins.telnyx import STT

    instance = STT(api_key="test-key", http_session=session, **stt_kwargs)  # type: ignore[arg-type]
    return instance.stream(conn_options=_FAST_RETRY)


async def test_socket_exposes_control_frames_to_monitor():
    """Control frames must reach the shared monitor to reset its silence deadline."""
    session = _FakeSession(_ParkedSocket)
    stream = _stream(session)
    try:
        await _wait_until(lambda: len(session.kwargs) == 1)
        assert session.kwargs[0].get("autoping") is False
    finally:
        await stream.aclose()


async def test_heartbeat_timeout_reconnects_without_spinning():
    """The ERROR frame has to end the recv loop and surface as a retryable error.
    Logging it and continuing only reconnected because aiohttp happened to report
    CLOSED next, and it threw away the one value that says why the socket went."""
    session = _FakeSession(_HeartbeatTimeoutSocket)
    stream = _stream(session)
    try:
        await _wait_until(lambda: len(session.sockets) > 1)
        assert session.sockets[0].receives == 1
    finally:
        await stream.aclose()


def _drive_transcripts(stream) -> list[stt.SpeechEventType]:
    stream._process_stream_event({"transcript": "hello wor", "is_final": False})
    stream._process_stream_event({"transcript": "hello world", "is_final": True})
    types = []
    while not stream._event_ch.empty():
        types.append(stream._event_ch.recv_nowait().type)
    return types


async def test_interim_results_false_drops_interim_transcripts():
    stream = _stream(_FakeSession(_ParkedSocket), interim_results=False)
    try:
        assert _drive_transcripts(stream) == [
            stt.SpeechEventType.START_OF_SPEECH,
            stt.SpeechEventType.FINAL_TRANSCRIPT,
            stt.SpeechEventType.END_OF_SPEECH,
        ]
    finally:
        await stream.aclose()


async def test_interim_results_default_emits_interim_transcripts():
    stream = _stream(_FakeSession(_ParkedSocket))
    try:
        assert _drive_transcripts(stream) == [
            stt.SpeechEventType.START_OF_SPEECH,
            stt.SpeechEventType.INTERIM_TRANSCRIPT,
            stt.SpeechEventType.FINAL_TRANSCRIPT,
            stt.SpeechEventType.END_OF_SPEECH,
        ]
    finally:
        await stream.aclose()
