"""Tests for the Telnyx STT plugin's transcript events.

Connection and error handling are covered by the STT protocol harness
(livekit-plugins/livekit-plugins-telnyx/tests/stt_protocol.py).
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import MagicMock

import aiohttp
import pytest

from livekit import rtc
from livekit.agents import APIConnectOptions, LanguageCode, stt

pytestmark = pytest.mark.plugin("telnyx")

_FAST_RETRY = APIConnectOptions(max_retry=3, retry_interval=0.01, timeout=1.0)


@pytest.mark.parametrize(
    ("language", "finals", "expected"),
    [
        ("en", [], ""),
        ("en", ["call me back"], "call me back"),
        ("en", ["call", "me back"], "call me back"),
        ("en", ["Hello.", "How are you?"], "Hello. How are you?"),
        ("en", ["call ", "me", " back"], "call me back"),
        ("en", ["Hello", "!", "How are you?"], "Hello! How are you?"),
        ("ja", ["今日は", "晴れです"], "今日は晴れです"),
        ("zh-CN", ["你好", "世界"], "你好世界"),
    ],
)
async def test_recognize_preserves_final_transcript_boundaries(
    monkeypatch: pytest.MonkeyPatch, language: str, finals: list[str], expected: str
) -> None:
    from livekit.plugins.telnyx import STT

    recognizer = STT(api_key="test-key")
    stream = MagicMock(spec=stt.RecognizeStream)
    stream.__aiter__.return_value = [
        stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(language=LanguageCode(language), text=text)],
        )
        for text in finals
    ]
    monkeypatch.setattr(recognizer, "stream", lambda **kwargs: stream)
    try:
        audio = rtc.AudioFrame.create(sample_rate=16000, num_channels=1, samples_per_channel=160)
        result = await recognizer.recognize(audio, language=language)
        assert result.alternatives[0].text == expected
    finally:
        await recognizer.aclose()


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
