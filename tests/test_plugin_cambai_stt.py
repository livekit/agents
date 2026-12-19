"""Camb.ai STT: connection parameters, control messages, and speech events from real orderings."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import aiohttp
import numpy as np
import pytest
from aiohttp import web

from livekit import rtc
from livekit.agents import APIConnectOptions, APIError, APIStatusError, LanguageCode, stt
from livekit.plugins.cambai import STT

pytestmark = pytest.mark.unit

_CONN = APIConnectOptions(max_retry=0, timeout=5)


def _results(text: str, *, final: bool, speech_final: bool = False, words: Any = None) -> dict:
    return {
        "type": "Results",
        "is_final": final,
        "speech_final": speech_final,
        "start": 0.0,
        "duration": 1.0,
        "channel": {
            "alternatives": [{"transcript": text, "confidence": 0.9, "words": words or []}]
        },
        "metadata": {"request_id": "req-1", "model_info": {"name": "test"}},
    }


class _Server:
    """Local live-transcription endpoint that records the connection and replies by script.

    ``on_audio`` is sent after the first audio frame, ``on_finalize`` after the first Finalize and
    ``on_close`` after CloseStream, before the server closes the socket. With
    ``close_after_audio`` the server closes the socket with that code right after ``on_audio``.
    """

    def __init__(
        self,
        *,
        on_audio: list[dict] | None = None,
        on_finalize: list[dict] | None = None,
        on_close: list[dict] | None = None,
        close_after_audio: int | None = None,
        status: int | None = None,
    ) -> None:
        self.on_audio = on_audio or []
        self.on_finalize = on_finalize or []
        self.on_close = on_close or []
        self.close_after_audio = close_after_audio
        self.status = status
        self.requests: list[web.Request] = []
        # "audio" for each binary frame, otherwise the control message type
        self.received: list[str] = []
        self.audio = bytearray()
        self.socket_closed = asyncio.Event()

    async def _handler(self, request: web.Request) -> web.StreamResponse:
        self.requests.append(request)
        if self.status is not None:
            return web.json_response({"detail": "invalid api key"}, status=self.status)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json({"type": "Ready"})
        sent_audio_reply = False
        sent_finalize_reply = False
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.BINARY:
                self.received.append("audio")
                self.audio.extend(msg.data)
                if not sent_audio_reply:
                    sent_audio_reply = True
                    for event in self.on_audio:
                        await ws.send_json(event)
                    if self.close_after_audio is not None:
                        await ws.close(code=self.close_after_audio)
                        break
                continue
            kind = json.loads(msg.data)["type"]
            self.received.append(kind)
            if kind == "Finalize" and not sent_finalize_reply:
                sent_finalize_reply = True
                for event in self.on_finalize:
                    await ws.send_json(event)
            elif kind == "CloseStream":
                for event in self.on_close:
                    await ws.send_json(event)
                await ws.close()
        self.socket_closed.set()
        return ws

    async def __aenter__(self) -> _Server:
        app = web.Application()
        app.router.add_get("/streaming-transcription/listen", self._handler)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = self._runner.addresses[0][1]
        self.base_url = f"ws://127.0.0.1:{port}"
        self.session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.session.close()
        await self._runner.cleanup()


def _silence(seconds: float = 0.3) -> rtc.AudioFrame:
    samples = int(16000 * seconds)
    return rtc.AudioFrame(
        data=b"\x00\x00" * samples, sample_rate=16000, num_channels=1, samples_per_channel=samples
    )


async def _run(server: _Server, *, flush: bool = True, **stt_kwargs: Any) -> list[stt.SpeechEvent]:
    engine = STT(
        api_key="test-key", base_url=server.base_url, http_session=server.session, **stt_kwargs
    )
    stream = engine.stream(conn_options=_CONN)
    stream.push_frame(_silence())
    if flush:
        stream.flush()
        stream.push_frame(_silence(0.1))
    stream.end_input()
    events = [ev async for ev in stream]
    await stream.aclose()
    return [ev for ev in events if ev.type != stt.SpeechEventType.RECOGNITION_USAGE]


def _summary(events: list[stt.SpeechEvent]) -> list[tuple[str, str]]:
    return [(ev.type.name, ev.alternatives[0].text if ev.alternatives else "") for ev in events]


async def test_connects_with_header_auth_and_audio_format():
    """A wrong path, header or format makes the server reject the session or misread the audio."""
    async with _Server() as server:
        await _run(server, flush=False)

    request = server.requests[0]
    assert request.headers["x-api-key"] == "test-key"
    assert dict(request.query) == {
        "language": "en-us",
        "encoding": "linear16",
        "sample_rate": "16000",
        "channels": "1",
    }


@pytest.mark.parametrize(
    ("kwargs", "update", "expected"),
    [
        ({}, {}, {}),
        ({"mode": "slow"}, {}, {"mode": "slow"}),
        ({"mode": "fast", "model": "m1"}, {}, {"mode": "fast", "model": "m1"}),
        ({"mode": "slow"}, {"mode": None}, {}),
        ({}, {"language": "th-th", "mode": "fast"}, {"language": "th-th", "mode": "fast"}),
    ],
)
async def test_mode_and_model_sent_only_when_set(kwargs, update, expected):
    """An unset mode must leave the server default in charge rather than forcing one."""
    async with _Server() as server:
        engine = STT(
            api_key="test-key", base_url=server.base_url, http_session=server.session, **kwargs
        )
        engine.update_options(**update)
        stream = engine.stream(conn_options=_CONN)
        stream.push_frame(_silence())
        stream.end_input()
        async for _ in stream:
            pass
        await stream.aclose()

    query = dict(server.requests[0].query)
    for key in ("mode", "model"):
        assert query.get(key) == expected.get(key)
    assert query["language"] == expected.get("language", "en-us")


async def test_stream_language_overrides_default():
    """A per-stream language must reach the server, or speech is decoded as the wrong language."""
    async with _Server() as server:
        engine = STT(api_key="test-key", base_url=server.base_url, http_session=server.session)
        stream = engine.stream(language="vi-vn", conn_options=_CONN)
        stream.end_input()
        async for _ in stream:
            pass
        await stream.aclose()

    assert server.requests[0].query["language"] == "vi-vn"


async def test_flush_sends_finalize_and_end_input_sends_close_stream():
    """Without Finalize the server waits for its own silence timeout before the final."""
    async with _Server() as server:
        await _run(server)

    assert "Finalize" in server.received
    finalize_at = server.received.index("Finalize")
    assert finalize_at > 0 and server.received[finalize_at - 1] == "audio"
    assert server.received[-1] == "CloseStream"
    assert server.received.count("CloseStream") == 1


async def test_utterance_end_before_final_yields_one_turn():
    """Ordering seen on the production server: UtteranceEnd arrives before the final.

    Ending speech on UtteranceEnd would split one turn into two, with the final arriving
    after the agent already treated the user as silent.
    """
    server = _Server(
        on_audio=[_results("hello", final=False)],
        on_finalize=[
            {"type": "UtteranceEnd", "last_word_end": 1.0},
            _results("hello world", final=True, speech_final=True),
        ],
    )
    async with server:
        events = await _run(server)

    assert _summary(events) == [
        ("START_OF_SPEECH", ""),
        ("INTERIM_TRANSCRIPT", "hello"),
        ("FINAL_TRANSCRIPT", "hello world"),
        ("END_OF_SPEECH", ""),
    ]


async def test_server_segmented_finals_and_empty_final():
    """Ordering seen on the dev server: SpeechStarted, finals per segment, an empty final on close.

    An empty final must not reach the agent as a transcript, or it commits an empty user turn.
    """
    server = _Server(
        on_audio=[
            {"type": "SpeechStarted", "channel": [0], "timestamp": 0.0},
            _results("Hello.", final=True, speech_final=True),
            {"type": "SpeechStarted", "channel": [0], "timestamp": 0.6},
            _results("I would like", final=False),
            _results("I would like a table.", final=True, speech_final=True),
        ],
        on_close=[_results("", final=True, speech_final=True)],
    )
    async with server:
        events = await _run(server, flush=False)

    assert _summary(events) == [
        ("START_OF_SPEECH", ""),
        ("FINAL_TRANSCRIPT", "Hello."),
        ("END_OF_SPEECH", ""),
        ("START_OF_SPEECH", ""),
        ("INTERIM_TRANSCRIPT", "I would like"),
        ("FINAL_TRANSCRIPT", "I would like a table."),
        ("END_OF_SPEECH", ""),
    ]


async def test_utterance_end_without_pending_text_ends_speech():
    """When everything spoken is already final, UtteranceEnd is the only end-of-speech signal."""
    server = _Server(
        on_audio=[
            {"type": "SpeechStarted", "channel": [0], "timestamp": 0.0},
            _results("hi", final=True, speech_final=False),
            {"type": "UtteranceEnd", "last_word_end": 0.4},
        ],
    )
    async with server:
        events = await _run(server, flush=False)

    assert _summary(events) == [
        ("START_OF_SPEECH", ""),
        ("FINAL_TRANSCRIPT", "hi"),
        ("END_OF_SPEECH", ""),
    ]


async def test_repeated_interim_is_emitted_once():
    """The production server repeats unchanged interim results; each repeat is noise downstream."""
    server = _Server(
        on_audio=[
            _results("hello", final=False),
            _results("hello", final=False),
            _results("hello there", final=False),
            _results("hello there", final=True, speech_final=True),
        ],
    )
    async with server:
        events = await _run(server, flush=False)

    assert _summary(events) == [
        ("START_OF_SPEECH", ""),
        ("INTERIM_TRANSCRIPT", "hello"),
        ("INTERIM_TRANSCRIPT", "hello there"),
        ("FINAL_TRANSCRIPT", "hello there"),
        ("END_OF_SPEECH", ""),
    ]


async def test_final_words_carry_timings_and_language():
    """Word timings drive transcript alignment; wrong values misplace the user's words."""
    words = [
        {"word": "good", "start": 0.1, "end": 0.4, "confidence": 0.8},
        {"word": "morning", "start": 0.4, "end": 0.9, "confidence": 0.7},
    ]
    server = _Server(
        on_audio=[_results("good morning", final=True, speech_final=True, words=words)]
    )
    async with server:
        events = await _run(server, flush=False, language="ms-my")

    final = next(ev for ev in events if ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT)
    data = final.alternatives[0]
    assert final.request_id == "req-1"
    assert data.language == LanguageCode("ms-my")
    assert data.confidence == pytest.approx(0.9)
    assert data.start_time == pytest.approx(0.1, abs=0.05)
    assert data.end_time == pytest.approx(0.9, abs=0.05)
    assert [str(w) for w in data.words or []] == ["good", "morning"]
    assert (data.words or [])[1].end_time == pytest.approx(0.9, abs=0.05)


async def test_rejected_api_key_is_not_retried_and_not_leaked():
    """Retrying a bad key wastes the user's turn; the key must not appear in the error."""
    async with _Server(status=401) as server:
        engine = STT(api_key="secret-key", base_url=server.base_url, http_session=server.session)
        stream = engine.stream(conn_options=APIConnectOptions(max_retry=3, timeout=5))
        stream.push_frame(_silence())
        stream.end_input()
        with pytest.raises(APIStatusError) as raised:
            async for _ in stream:
                pass
        await stream.aclose()

    assert raised.value.status_code == 401
    assert not raised.value.retryable
    assert len(server.requests) == 1
    # the handshake error's request info holds the key header; a chained cause logs it
    error: BaseException | None = raised.value
    while error is not None:
        assert "secret-key" not in repr(error) and "secret-key" not in str(error)
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)


@pytest.mark.parametrize(
    ("error", "close_code"),
    [
        # production: transcripts first, then the error and a normal close
        (
            {"type": "Error", "description": "failed to start transcription session", "code": None},
            1000,
        ),
        # dev: the error and a policy close
        (
            {
                "type": "Error",
                "description": "This mode can't transcribe the requested language.",
                "code": "unsupported_settings",
            },
            1008,
        ),
    ],
)
async def test_server_error_ends_the_stream_without_reconnecting(error, close_code):
    """A rejected key or language fails the same way on every new session.

    Reconnecting would loop without end while audio keeps flowing, because each session's
    transcripts reset the retry count; the agent must get the server's reason instead.
    """
    server = _Server(on_audio=[_results("hello", final=False), error], close_after_audio=close_code)
    async with server:
        engine = STT(api_key="test-key", base_url=server.base_url, http_session=server.session)
        stream = engine.stream(conn_options=APIConnectOptions(max_retry=3, timeout=5))
        error_events: list[stt.STTError] = []
        engine.on("error", error_events.append)

        async def keep_talking() -> None:
            for _ in range(60):
                stream.push_frame(_silence(0.05))
                await asyncio.sleep(0.05)
            stream.end_input()

        talker = asyncio.create_task(keep_talking())
        with pytest.raises(APIError) as raised:
            async for _ in stream:
                pass
        talker.cancel()
        await stream.aclose()

    assert len(server.requests) == 1
    assert not raised.value.retryable
    assert error["description"] in str(raised.value)
    assert [ev.recoverable for ev in error_events] == [False]


def _stereo(left: int, right: int, *, sample_rate: int, seconds: float) -> rtc.AudioFrame:
    samples = int(sample_rate * seconds)
    data = np.tile(np.array([left, right], dtype=np.int16), samples).tobytes()
    return rtc.AudioFrame(
        data=data, sample_rate=sample_rate, num_channels=2, samples_per_channel=samples
    )


@pytest.mark.parametrize("sample_rate", [16000, 48000])
async def test_stereo_input_is_sent_as_mono(sample_rate):
    """The session is opened as mono; interleaved stereo would reach the server as audio
    twice as long, with the two channels' samples alternating."""
    async with _Server() as server:
        engine = STT(api_key="test-key", base_url=server.base_url, http_session=server.session)
        stream = engine.stream(conn_options=_CONN)
        stream.push_frame(_stereo(1000, 3000, sample_rate=sample_rate, seconds=0.5))
        stream.end_input()
        async for _ in stream:
            pass
        await stream.aclose()

    sent = np.frombuffer(bytes(server.audio), dtype=np.int16)
    # 0.5 s at the 16 kHz the session declares; the resampler may hold back a few samples
    assert len(sent) == pytest.approx(8000, rel=0.05)
    # away from the resampler's edges, every sample is the average of the two channels
    middle = sent[len(sent) // 4 : -len(sent) // 4]
    assert np.all(np.abs(middle.astype(np.int32) - 2000) <= 2)


async def test_aclose_closes_open_streams():
    """Closing the STT must end the sessions it opened, or their sockets and keepalives
    outlive the agent."""
    async with _Server() as server:
        engine = STT(api_key="test-key", base_url=server.base_url, http_session=server.session)
        stream = engine.stream(conn_options=_CONN)
        stream.push_frame(_silence(0.1))
        while not server.audio:
            await asyncio.sleep(0.01)

        await engine.aclose()

        await asyncio.wait_for(server.socket_closed.wait(), 1)


def test_requires_api_key(monkeypatch):
    monkeypatch.delenv("CAMB_API_KEY", raising=False)
    with pytest.raises(ValueError):
        STT()


def test_streaming_capabilities():
    """manual_flush lets the agent request a final as soon as it decides the turn is over."""
    caps = STT(api_key="k").capabilities
    assert caps.streaming and caps.interim_results and caps.manual_flush
    assert not caps.offline_recognize
