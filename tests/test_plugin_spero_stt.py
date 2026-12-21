"""Unit tests for the Spero Audio STT plugin against mocked aiohttp HTTP/WS sessions."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from typing import Any, cast
from urllib.parse import parse_qs, urlparse

import aiohttp
import pytest
from yarl import URL

from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError, stt
from livekit.plugins import spero

pytestmark = [pytest.mark.unit]

_NO_RETRY = APIConnectOptions(max_retry=0, retry_interval=0.0, timeout=5.0)
_ONE_RETRY = APIConnectOptions(max_retry=1, retry_interval=0.0, timeout=5.0)


class _FakeWS:
    """Mock aiohttp.ClientWebSocketResponse implementing the Spero WS STT protocol."""

    def __init__(self, *, ready: bool = True, auto_final_on_flush: bool = True) -> None:
        self.incoming: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()
        self.sent_texts: list[dict[str, Any]] = []
        self.sent_frames: list[tuple[str, Any]] = []
        self.audio = bytearray()
        self.binary_frames: list[bytes] = []
        self.closed = False
        self.close_code: int | None = None
        self.auto_final_on_flush = auto_final_on_flush
        self.fail_send_after_frames: int | None = None
        self._finalized_bytes = 0
        if ready:
            self.queue({"type": "ready", "session_id": "spero-sess-1"})

    def queue(self, message: dict[str, Any]) -> None:
        self.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(message), ""))

    def close_with(self, code: int, reason: str = "") -> None:
        self.close_code = code
        self.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, code, reason))

    def sent(self, kind: str) -> list[dict[str, Any]]:
        return [m for m in self.sent_texts if m.get("type") == kind]

    async def send_str(self, data: str) -> None:
        msg = json.loads(data)
        self.sent_texts.append(msg)
        self.sent_frames.append(("str", msg))
        if msg["type"] == "flush" and self.auto_final_on_flush:
            total_bytes = len(self.audio)
            turn_s = (total_bytes - self._finalized_bytes) / 32000
            total_s = total_bytes / 32000
            self._finalized_bytes = total_bytes
            self.queue(
                {
                    "type": "final",
                    "turn_id": 1,
                    "text": "Hello Spero",
                    "audio_s": turn_s,
                    "total_audio_s": total_s,
                    "latency_ms": 80,
                }
            )
        elif msg["type"] == "stop":
            self.queue({"type": "session_summary", "total_audio_s": len(self.audio) / 32000})
            self.close_with(1000)

    async def send_bytes(self, data: bytes) -> None:
        if self.fail_send_after_frames is not None and (
            len(self.binary_frames) >= self.fail_send_after_frames
        ):
            raise aiohttp.ClientConnectionResetError("simulated mid-frame write failure")
        self.sent_frames.append(("bytes", data))
        self.binary_frames.append(data)
        self.audio += data

    async def receive(self) -> aiohttp.WSMessage:
        return await self.incoming.get()

    async def ping(self, data: bytes = b"") -> None:
        self.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.PONG, data, ""))

    async def pong(self, data: bytes = b"") -> None:
        pass

    async def close(self, **kwargs: Any) -> bool:
        self.closed = True
        return True


class _FakeHTTPResponse:
    def __init__(
        self,
        status: int,
        body: Any,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status = status
        self._body = body if isinstance(body, str) else json.dumps(body)
        self.headers = headers or {}

    async def text(self) -> str:
        return self._body

    async def __aenter__(self) -> _FakeHTTPResponse:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


class _FakeHTTPSession:
    def __init__(
        self,
        *sessions: _FakeWS,
        post_response: _FakeHTTPResponse | None = None,
        post_responses: list[_FakeHTTPResponse] | None = None,
        ws_error: Exception | None = None,
    ) -> None:
        self.sessions = deque(sessions)
        self.post_responses = deque(post_responses or ([post_response] if post_response else []))
        self.ws_error = ws_error
        self.ws_connects: list[tuple[str, dict[str, Any]]] = []
        self.posts: list[dict[str, Any]] = []

    async def ws_connect(self, url: str, **kwargs: Any) -> _FakeWS:
        self.ws_connects.append((url, kwargs))
        if self.ws_error is not None:
            raise self.ws_error
        return self.sessions.popleft()

    def post(self, url: str, **kwargs: Any) -> _FakeHTTPResponse:
        self.posts.append({"url": url, **kwargs})
        return self.post_responses.popleft()


def _stt(http: _FakeHTTPSession, **kwargs: Any) -> spero.STT:
    return spero.STT(
        api_key="test-spero-key",
        http_session=cast(aiohttp.ClientSession, http),
        **kwargs,
    )


def _audio(seconds: float, *, sample_rate: int = 16000, num_channels: int = 1) -> rtc.AudioFrame:
    samples = int(sample_rate * seconds)
    return rtc.AudioFrame(
        data=b"\x01\x00" * (samples * num_channels),
        sample_rate=sample_rate,
        num_channels=num_channels,
        samples_per_channel=samples,
    )


async def _wait_for(predicate: Any, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        assert loop.time() < deadline, "timed out waiting for predicate"
        await asyncio.sleep(0.01)


async def _events(stream: spero.SpeechStream) -> list[stt.SpeechEvent]:
    return [event async for event in stream]


def test_construction_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPERO_API_KEY", raising=False)
    with pytest.raises(ValueError, match="SPERO_API_KEY"):
        spero.STT()

    monkeypatch.setenv("SPERO_API_KEY", "env-key")
    provider = spero.STT()
    assert provider.model == "odesa-1-pro"
    assert provider.provider == "Spero Audio"
    assert provider.capabilities == stt.STTCapabilities(
        streaming=True,
        interim_results=True,
        offline_recognize=True,
        manual_flush=True,
    )

    with pytest.raises(ValueError, match="vad_silence_ms"):
        spero.STT(api_key="k", vad_silence_ms=100)
    with pytest.raises(ValueError, match="partial_ms"):
        spero.STT(api_key="k", partial_ms=50)
    with pytest.raises(ValueError, match="vad_rms"):
        spero.STT(api_key="k", vad_rms=0.5)
    with pytest.raises(ValueError, match="max_turn_s"):
        spero.STT(api_key="k", max_turn_s=60.0)
    with pytest.raises(ValueError, match="transcription_mode"):
        spero.STT(api_key="k", transcription_mode="invalid")
    with pytest.raises(ValueError, match="base_url"):
        spero.STT(api_key="k", base_url="ftp://api.spero.audio/v1")


async def test_ws_stream_protocol_and_events() -> None:
    ws = _FakeWS()
    http = _FakeHTTPSession(ws)
    provider = _stt(
        http,
        model="odesa-1-fast",
        language="en",
        smart_format=False,
        transcription_mode="clean",
        vad_silence_ms=800,
        partial_ms=250,
        vad_rms=0.02,
        max_turn_s=12.0,
        zero_data_retention=True,
    )
    stream = provider.stream(conn_options=_NO_RETRY)
    stream.push_frame(_audio(0.2))
    await _wait_for(lambda: len(ws.audio) == 6400)

    ws.queue(
        {
            "type": "partial",
            "text": "Hello",
            "stable": "Hello",
            "audio_s": 0.2,
            "latency_ms": 60,
        }
    )
    await asyncio.sleep(0.02)
    stream.flush()
    await _wait_for(lambda: ws.sent("flush"))
    stream.end_input()
    events = await _events(stream)

    url, connect_kwargs = http.ws_connects[0]
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    assert parsed.scheme == "wss"
    assert parsed.netloc == "api.spero.audio"
    assert parsed.path == "/v1/audio/stream"
    assert "api_key" not in qs
    assert qs == {
        "model": ["odesa-1-fast"],
        "language": ["en"],
        "smart_format": ["false"],
        "transcription_mode": ["clean"],
        "vad_silence_ms": ["800"],
        "partial_ms": ["250"],
        "vad_rms": ["0.02"],
        "max_turn_s": ["12.0"],
    }
    assert connect_kwargs["headers"] == {
        "Authorization": "Bearer test-spero-key",
        "X-Data-Retention": "zero",
    }

    # Raw 16 kHz mono PCM16 without WAV header (20 ms chunks = 640 bytes)
    assert not ws.audio.startswith(b"RIFF")
    assert len(ws.audio) == 6400
    assert all(len(chunk) == 640 for chunk in ws.binary_frames)
    # One flush from stream.flush(), plus one from stream.end_input().
    assert ws.sent("flush") == [{"type": "flush"}, {"type": "flush"}]
    assert ws.sent("stop") == [{"type": "stop"}]

    summary = [
        (e.type.value, e.alternatives[0].text if e.alternatives else "")
        for e in events
        if e.type != stt.SpeechEventType.RECOGNITION_USAGE
    ]
    assert summary[:4] == [
        ("start_of_speech", ""),
        ("interim_transcript", "Hello"),
        ("final_transcript", "Hello Spero"),
        ("end_of_speech", ""),
    ]
    usage = [e for e in events if e.type == stt.SpeechEventType.RECOGNITION_USAGE]
    assert sum(
        e.recognition_usage.audio_duration for e in usage if e.recognition_usage
    ) == pytest.approx(0.2)


async def test_ws_resamples_and_downmixes_to_16khz_mono() -> None:
    ws = _FakeWS()
    http = _FakeHTTPSession(ws)
    stream = _stt(http).stream(conn_options=_NO_RETRY)
    stream.push_frame(_audio(0.2, sample_rate=48000, num_channels=2))
    stream.end_input()
    await _events(stream)

    # 0.2s * 16000 Hz * 2 bytes (mono int16) = 6400 bytes
    assert len(ws.audio) == 6400
    assert not ws.audio.startswith(b"RIFF")


@pytest.mark.parametrize(
    ("close_code", "expected_retryable"),
    [
        (4400, False),
        (4401, False),
        (4402, False),
        (4429, True),
        (4503, True),
    ],
)
async def test_ws_close_code_retryability(close_code: int, expected_retryable: bool) -> None:
    ws = _FakeWS(ready=False)
    ws.close_with(close_code, "server rejected")
    http = _FakeHTTPSession(ws)
    stream = _stt(http).stream(conn_options=_NO_RETRY)
    stream.end_input()

    with pytest.raises(APIStatusError) as exc_info:
        await _events(stream)

    assert exc_info.value.status_code == close_code
    assert exc_info.value.retryable is expected_retryable
    assert "test-spero-key" not in str(exc_info.value)


async def test_ws_transient_close_retries() -> None:
    first = _FakeWS(ready=False)
    first.close_with(4503, "unavailable")
    second = _FakeWS(ready=True)
    http = _FakeHTTPSession(first, second)

    stream = _stt(http).stream(conn_options=_ONE_RETRY)
    stream.push_frame(_audio(0.2))
    await _wait_for(lambda: len(second.audio) == 6400)
    stream.end_input()
    events = await _events(stream)

    assert len(http.ws_connects) == 2
    finals = [e for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT]
    assert finals[0].alternatives[0].text == "Hello Spero"


async def test_ws_handshake_error_does_not_leak_key() -> None:
    req_info = aiohttp.RequestInfo(
        url=URL("wss://api.spero.audio/v1/audio/stream"),
        method="GET",
        headers={"Authorization": "Bearer test-spero-key"},  # type: ignore[arg-type]
        real_url=URL("wss://api.spero.audio/v1/audio/stream"),
    )
    err = aiohttp.WSServerHandshakeError(
        req_info,
        (),
        status=401,
        message="Unauthorized",
    )
    http = _FakeHTTPSession(ws_error=err)
    stream = _stt(http).stream(conn_options=_ONE_RETRY)
    stream.end_input()

    with pytest.raises(APIStatusError) as exc_info:
        await _events(stream)

    assert exc_info.value.status_code == 401
    assert exc_info.value.retryable is False
    assert "test-spero-key" not in str(exc_info.value)
    assert len(http.ws_connects) == 1


async def test_batch_recognize_posts_multipart_and_parses_result() -> None:
    http = _FakeHTTPSession(
        post_response=_FakeHTTPResponse(
            200,
            {"text": "Transcribed batch text.", "language": "es"},
            headers={"x-request-id": "req-batch-1"},
        )
    )
    provider = _stt(
        http,
        model="odesa-1-mini",
        language="auto",
        smart_format=True,
        transcription_mode="verbatim_latin",
        prompt="Medical terms",
        temperature=0.0,
        zero_data_retention=True,
    )
    ev = await provider.recognize(_audio(0.2), conn_options=_NO_RETRY)

    assert ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT
    assert ev.request_id == "req-batch-1"
    assert ev.alternatives[0].text == "Transcribed batch text."
    assert ev.alternatives[0].language == "es"

    post = http.posts[0]
    assert post["url"] == "https://api.spero.audio/v1/audio/transcriptions"
    assert post["headers"] == {
        "Authorization": "Bearer test-spero-key",
        "X-Data-Retention": "zero",
    }
    form = post["data"]
    assert isinstance(form, aiohttp.FormData)
    fields = {opts["name"]: value for opts, _, value in form._fields}
    assert fields["model"] == "odesa-1-mini"
    assert fields["language"] == "auto"
    assert fields["response_format"] == "json"
    assert fields["smart_format"] == "true"
    assert fields["transcription_mode"] == "verbatim_latin"
    assert fields["prompt"] == "Medical terms"
    assert fields["temperature"] == "0.0"
    assert isinstance(fields["file"], bytes)
    assert fields["file"].startswith(b"RIFF")


async def test_batch_recognize_error_mapping() -> None:
    http = _FakeHTTPSession(
        post_responses=[
            _FakeHTTPResponse(401, {"error": {"message": "Invalid API key"}}),
        ]
    )
    provider = _stt(http)
    with pytest.raises(APIStatusError) as exc_info:
        await provider.recognize(_audio(0.1), conn_options=_ONE_RETRY)

    assert exc_info.value.status_code == 401
    assert exc_info.value.retryable is False
    assert "Invalid API key" in exc_info.value.message
    assert "test-spero-key" not in str(exc_info.value)
    assert len(http.posts) == 1

    retry_http = _FakeHTTPSession(
        post_responses=[
            _FakeHTTPResponse(429, {"error": {"message": "Rate limited"}}),
            _FakeHTTPResponse(200, {"text": "Recovered"}),
        ]
    )
    ev = await _stt(retry_http).recognize(_audio(0.1), conn_options=_ONE_RETRY)
    assert ev.alternatives[0].text == "Recovered"
    assert len(retry_http.posts) == 2


async def test_closing_provider_closes_open_streams() -> None:
    ws = _FakeWS()
    provider = _stt(_FakeHTTPSession(ws))
    stream = provider.stream(conn_options=_NO_RETRY)
    await _wait_for(lambda: ws.closed is False and len(provider._streams) == 1)
    await asyncio.sleep(0.01)
    await provider.aclose()
    assert ws.closed
    assert stream._task.done()


async def test_mixed_case_https_base_url_normalizes_for_ws_and_rest() -> None:
    ws = _FakeWS()
    http = _FakeHTTPSession(
        ws,
        post_response=_FakeHTTPResponse(200, {"text": "Ok", "language": "en"}),
    )
    provider = _stt(http, base_url="HTTPS://Api.Spero.Audio/v1/")
    assert provider._base_url == "https://Api.Spero.Audio/v1"

    stream = provider.stream(conn_options=_NO_RETRY)
    stream.push_frame(_audio(0.1))
    stream.end_input()
    await _events(stream)

    url, _ = http.ws_connects[0]
    assert url.startswith("wss://Api.Spero.Audio/v1/audio/stream?")

    await provider.recognize(_audio(0.1), conn_options=_NO_RETRY)
    assert http.posts[0]["url"] == "https://Api.Spero.Audio/v1/audio/transcriptions"


async def test_update_options_reconnects_active_stream_and_replays_pending_turn() -> None:
    ws1 = _FakeWS()
    ws2 = _FakeWS()
    http = _FakeHTTPSession(ws1, ws2)
    provider = _stt(http, language="en", vad_silence_ms=600)

    stream = provider.stream(conn_options=_NO_RETRY)
    stream.push_frame(_audio(0.2))
    await _wait_for(lambda: len(ws1.audio) == 6400)
    ws1.queue({"type": "partial", "text": "Hel", "audio_s": 0.2})

    events: list[stt.SpeechEvent] = []

    async def _collect() -> None:
        async for ev in stream:
            events.append(ev)

    collector = asyncio.create_task(_collect())
    await _wait_for(lambda: any(e.type == stt.SpeechEventType.INTERIM_TRANSCRIPT for e in events))

    provider.update_options(language="es", vad_silence_ms=900)
    await _wait_for(lambda: len(http.ws_connects) == 2 and len(ws2.audio) == 6400)

    assert ws1.closed
    assert ws1.sent("stop") == [{"type": "stop"}]
    assert ws2.audio == ws1.audio

    url2, _ = http.ws_connects[1]
    qs2 = parse_qs(urlparse(url2).query)
    assert qs2["language"] == ["es"]
    assert qs2["vad_silence_ms"] == ["900"]

    stream.push_frame(_audio(0.1))
    stream.end_input()
    await collector

    assert len(ws2.audio) == 9600
    starts = [e for e in events if e.type == stt.SpeechEventType.START_OF_SPEECH]
    finals = [e for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT]
    ends = [e for e in events if e.type == stt.SpeechEventType.END_OF_SPEECH]
    assert len(starts) == 1
    assert [e.alternatives[0].text for e in finals] == ["Hello Spero"]
    assert len(ends) == 1


async def test_unexpected_disconnect_does_not_commit_partial_and_replays_on_retry() -> None:
    # Without retry: unexpected close after partial must NOT emit FINAL_TRANSCRIPT or END_OF_SPEECH.
    ws_fail = _FakeWS()
    stream_no_retry = _stt(_FakeHTTPSession(ws_fail)).stream(conn_options=_NO_RETRY)
    stream_no_retry.push_frame(_audio(0.2))
    await _wait_for(lambda: len(ws_fail.audio) == 6400)
    ws_fail.queue({"type": "partial", "text": "Transfer fifty", "audio_s": 0.2})

    events_no_retry: list[stt.SpeechEvent] = []

    async def _consume(s: spero.SpeechStream, out: list[stt.SpeechEvent]) -> None:
        async for ev in s:
            out.append(ev)

    task = asyncio.create_task(_consume(stream_no_retry, events_no_retry))
    await _wait_for(
        lambda: any(e.type == stt.SpeechEventType.INTERIM_TRANSCRIPT for e in events_no_retry)
    )
    ws_fail.close_with(4503, "dropped")
    with pytest.raises(APIStatusError):
        await task

    assert not any(
        e.type in (stt.SpeechEventType.FINAL_TRANSCRIPT, stt.SpeechEventType.END_OF_SPEECH)
        for e in events_no_retry
    )
    assert stream_no_retry._in_turn is False
    assert stream_no_retry._last_interim == ""

    # With retry: replays unfinished-turn audio on new socket and only emits provider's final.
    ws1 = _FakeWS()
    ws2 = _FakeWS()
    http = _FakeHTTPSession(ws1, ws2)
    stream_retry = _stt(http).stream(conn_options=_ONE_RETRY)
    stream_retry.push_frame(_audio(0.2))
    await _wait_for(lambda: len(ws1.audio) == 6400)
    ws1.queue({"type": "partial", "text": "Transfer fifty", "audio_s": 0.2})

    events_retry: list[stt.SpeechEvent] = []
    retry_task = asyncio.create_task(_consume(stream_retry, events_retry))
    await _wait_for(
        lambda: any(e.type == stt.SpeechEventType.INTERIM_TRANSCRIPT for e in events_retry)
    )
    ws1.close_with(4503, "dropped")

    await _wait_for(lambda: len(http.ws_connects) == 2 and len(ws2.audio) == 6400)
    assert ws2.audio == ws1.audio
    ws2.queue({"type": "partial", "text": "Transfer fifteen", "audio_s": 0.2})
    stream_retry.end_input()
    await retry_task

    finals = [
        e.alternatives[0].text
        for e in events_retry
        if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT
    ]
    assert finals == ["Hello Spero"]
    assert "Transfer fifty" not in finals


async def test_replay_buffer_is_capped_and_cleared_on_final() -> None:
    ws1 = _FakeWS()
    ws2 = _FakeWS()
    ws3 = _FakeWS()
    provider = _stt(_FakeHTTPSession(ws1, ws2, ws3))
    stream = provider.stream(conn_options=_NO_RETRY)

    # Push 17 seconds (544,000 bytes > 512,000 byte cap) without finalizing.
    for _ in range(17):
        stream.push_frame(_audio(1.0))
    await _wait_for(lambda: len(ws1.audio) == 544_000)

    provider.update_options(language="fr")
    await _wait_for(lambda: len(ws2.audio) == 512_000)

    # Commit the turn on ws2, then reconnect again: already-finalized audio must not replay.
    stream.flush()
    await _wait_for(lambda: len(stream._replay_items) == 0 and stream._replay_bytes == 0)
    provider.update_options(language="de")
    await _wait_for(lambda: ws2.closed and not ws3.closed)
    stream.end_input()
    await _events(stream)
    assert len(ws3.audio) == 0


async def test_final_preserves_newer_audio_across_update_options_reconnect() -> None:
    ws1 = _FakeWS(auto_final_on_flush=False)
    ws2 = _FakeWS()
    http = _FakeHTTPSession(ws1, ws2)
    provider = _stt(http)
    stream = provider.stream(conn_options=_NO_RETRY)

    turn1_audio = b"\x01\x00" * 3200  # 0.2s
    turn2_audio = b"\x02\x00" * 1600  # 0.1s
    stream.push_frame(
        rtc.AudioFrame(
            data=turn1_audio, sample_rate=16000, num_channels=1, samples_per_channel=3200
        )
    )
    stream.flush()
    await _wait_for(lambda: len(ws1.audio) == 6400 and len(ws1.sent("flush")) == 1)

    stream.push_frame(
        rtc.AudioFrame(
            data=turn2_audio, sample_rate=16000, num_channels=1, samples_per_channel=1600
        )
    )
    await _wait_for(lambda: len(ws1.audio) == 9600)

    events: list[stt.SpeechEvent] = []

    async def _collect() -> None:
        async for ev in stream:
            events.append(ev)

    collector = asyncio.create_task(_collect())
    ws1.queue(
        {
            "type": "final",
            "turn_id": 1,
            "text": "Turn one",
            "audio_s": 0.2,
            "total_audio_s": 0.2,
        }
    )
    await _wait_for(lambda: any(e.type == stt.SpeechEventType.FINAL_TRANSCRIPT for e in events))
    assert stream._replay_bytes == 3200

    provider.update_options(language="es")
    await _wait_for(lambda: len(http.ws_connects) == 2 and len(ws2.audio) == 3200)
    assert bytes(ws2.audio) == turn2_audio
    assert ws2.sent("flush") == []

    stream.end_input()
    await collector
    finals = [
        e.alternatives[0].text for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT
    ]
    assert finals == ["Turn one", "Hello Spero"]


async def test_disconnect_after_flush_replays_audio_and_flush_boundary() -> None:
    ws1 = _FakeWS(auto_final_on_flush=False)
    ws2 = _FakeWS(auto_final_on_flush=True)
    http = _FakeHTTPSession(ws1, ws2)
    stream = _stt(http).stream(conn_options=_ONE_RETRY)

    turn1_audio = b"\x01\x00" * 3200  # 0.2s (10 chunks)
    turn2_audio = b"\x02\x00" * 1600  # 0.1s (5 chunks)
    stream.push_frame(
        rtc.AudioFrame(
            data=turn1_audio, sample_rate=16000, num_channels=1, samples_per_channel=3200
        )
    )
    stream.flush()
    stream.push_frame(
        rtc.AudioFrame(
            data=turn2_audio, sample_rate=16000, num_channels=1, samples_per_channel=1600
        )
    )
    await _wait_for(lambda: len(ws1.audio) == 9600 and len(ws1.sent("flush")) == 1)

    events: list[stt.SpeechEvent] = []

    async def _collect() -> None:
        async for ev in stream:
            events.append(ev)

    collector = asyncio.create_task(_collect())
    ws1.close_with(4503, "dropped before final")

    await _wait_for(
        lambda: (
            len(http.ws_connects) == 2 and len(ws2.audio) == 9600 and len(ws2.sent("flush")) == 1
        )
    )
    replayed_prefix = ws2.sent_frames[:16]
    assert all(kind == "bytes" for kind, _ in replayed_prefix[:10])
    assert b"".join(payload for _, payload in replayed_prefix[:10]) == turn1_audio
    assert replayed_prefix[10] == ("str", {"type": "flush"})
    assert all(kind == "bytes" for kind, _ in replayed_prefix[11:16])
    assert b"".join(payload for _, payload in replayed_prefix[11:16]) == turn2_audio

    stream.end_input()
    await collector
    finals = [
        e.alternatives[0].text for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT
    ]
    assert finals == ["Hello Spero", "Hello Spero"]


async def test_replayed_partials_do_not_reset_retry_limit() -> None:
    ws1 = _FakeWS(auto_final_on_flush=False)
    ws2 = _FakeWS(auto_final_on_flush=False)
    ws3 = _FakeWS(auto_final_on_flush=False)
    http = _FakeHTTPSession(ws1, ws2, ws3)
    stream = _stt(http).stream(conn_options=_ONE_RETRY)

    stream.push_frame(_audio(0.2))
    await _wait_for(lambda: len(ws1.audio) == 6400)
    ws1.queue({"type": "partial", "text": "Hel", "audio_s": 0.2})

    events: list[stt.SpeechEvent] = []

    async def _collect() -> None:
        async for ev in stream:
            events.append(ev)

    collector = asyncio.create_task(_collect())
    await _wait_for(lambda: any(e.type == stt.SpeechEventType.INTERIM_TRANSCRIPT for e in events))
    ws1.close_with(4503, "dropped 1")

    await _wait_for(lambda: len(http.ws_connects) == 2 and len(ws2.audio) == 6400)
    ws2.queue({"type": "partial", "text": "Hel", "audio_s": 0.2})
    ws2.queue({"type": "partial", "text": "Hello"})  # missing audio_s must also not reset retries
    await _wait_for(
        lambda: sum(1 for e in events if e.type == stt.SpeechEventType.INTERIM_TRANSCRIPT) >= 2
    )
    ws2.close_with(4503, "dropped 2")

    with pytest.raises(APIConnectionError):
        await collector

    assert len(http.ws_connects) == 2
    assert len(http.sessions) == 1  # ws3 was never consumed


async def test_mid_frame_write_failure_preserves_unsent_chunks_on_retry() -> None:
    ws1 = _FakeWS()
    ws1.fail_send_after_frames = 3
    ws2 = _FakeWS()
    http = _FakeHTTPSession(ws1, ws2)
    stream = _stt(http).stream(conn_options=_ONE_RETRY)

    frame_bytes = b"".join(bytes([i + 1]) * 640 for i in range(10))  # 200 ms = ten 20 ms chunks
    stream.push_frame(
        rtc.AudioFrame(
            data=frame_bytes, sample_rate=16000, num_channels=1, samples_per_channel=3200
        )
    )

    await _wait_for(lambda: len(http.ws_connects) == 2 and len(ws2.audio) == 6400)
    assert len(ws1.binary_frames) == 3
    assert bytes(ws2.audio) == frame_bytes

    stream.end_input()
    events = await _events(stream)
    finals = [e for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT]
    assert [e.alternatives[0].text for e in finals] == ["Hello Spero"]
