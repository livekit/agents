"""Tests for the Telnyx STT plugin's transcript events.

Connection and error handling are covered by the STT protocol harness
(livekit-plugins/livekit-plugins-telnyx/tests/stt_protocol.py).
"""

from __future__ import annotations

import asyncio
from typing import Any

import aiohttp
import pytest

from livekit.agents import APIConnectOptions, stt

pytestmark = pytest.mark.plugin("telnyx")

_FAST_RETRY = APIConnectOptions(max_retry=3, retry_interval=0.01, timeout=1.0)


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


class _FakeSession:
    """Stands in for the aiohttp session: records connect kwargs, hands out sockets."""

    def __init__(self, make_socket) -> None:
        self.closed = False
        self.kwargs: list[dict[str, Any]] = []
        self.urls: list[str] = []
        self.sockets: list[Any] = []
        self._make_socket = make_socket

    async def ws_connect(self, url: str, **kwargs: Any) -> Any:
        self.urls.append(url)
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


async def _connect_url(**stt_kwargs: Any) -> str:
    session = _FakeSession(_ParkedSocket)
    stream = _stream(session, **stt_kwargs)
    try:
        for _ in range(100):
            if session.urls:
                break
            await asyncio.sleep(0.01)
        assert session.urls, "the stream never connected"
        return session.urls[0]
    finally:
        await stream.aclose()


async def test_interim_results_requested_from_server_by_default():
    url = await _connect_url(transcription_engine="deepgram")
    assert "interim_results=true" in url


async def test_interim_results_false_not_requested_from_server():
    url = await _connect_url(interim_results=False)
    assert "interim_results" not in url
