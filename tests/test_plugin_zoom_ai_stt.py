"""Hermetic tests for the Zoom AI (Zoom Scribe) STT plugin, against a local aiohttp Scribe."""

from __future__ import annotations

import asyncio
import gc
import io
import json
import logging
import time
import wave
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock, patch

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
)
from livekit.agents.stt import SpeechEvent, SpeechEventType
from livekit.plugins import zoom_ai
from livekit.plugins.zoom_ai import stt as zoom_stt

# the fake server and HTTP session are fixtures bound to a single task
pytestmark = [pytest.mark.unit, pytest.mark.no_concurrent]

API_KEY = "test-key"
FAST_RETRY = APIConnectOptions(max_retry=1, timeout=5)
NO_RETRY = APIConnectOptions(max_retry=0, timeout=5)
COMMIT = {"type": "input_audio_buffer.commit"}
CLOSE = {"type": "session.close"}
SAMPLE_RATE_BYTES = 16000 * 2  # 1 s of 16 kHz PCM16


@pytest.fixture(autouse=True)
def _no_retry_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    # the framework's first retry otherwise waits a fixed 0.1s
    monkeypatch.setattr(APIConnectOptions, "_interval_for_retry", lambda self, n: 0.0)


# ---------------------------------------------------------------------------
# Fake Zoom Scribe server
# ---------------------------------------------------------------------------


@dataclass
class LiveSession:
    headers: dict[str, str]
    protocol: str | None
    updates: list[dict[str, Any]] = field(default_factory=list)
    controls: list[dict[str, Any]] = field(default_factory=list)
    audio: bytearray = field(default_factory=bytearray)


LiveScript = Callable[[web.WebSocketResponse, LiveSession], Awaitable[None]]


class FakeScribe:
    """Records what the plugin sends and replays scripted Scribe behavior."""

    def __init__(self) -> None:
        self.sessions: list[LiveSession] = []
        self.fast_requests: list[dict[str, Any]] = []
        # hooks a test sets to script Scribe after audio, session.updated or a control message
        self.on_audio: LiveScript | None = None
        self.on_start: LiveScript | None = None
        self.on_control: LiveScript | None = None
        # runs after a session.close, before Scribe confirms it
        self.on_close: LiveScript | None = None
        # error events sent in place of session.updated (Scribe rejecting the settings)
        self.reject_update: list[dict[str, Any]] | None = None
        self.transcript = "Hi there, what is the capital of France?"
        self.fast_status = 200
        self.fast_body: dict[str, Any] = {
            "request_id": "req_1",
            "result": {
                "text_display": "Hi there! What is the capital of France?",
                "segments": [
                    {"start": 0.2, "end": 2.7, "speaker": "speaker_1", "text": "Hi there!"}
                ],
            },
        }

    async def live(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(protocols=("live-asr",))
        await ws.prepare(request)
        session = LiveSession(headers=dict(request.headers), protocol=ws.ws_protocol)
        self.sessions.append(session)
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.BINARY:
                session.audio.extend(msg.data)
                if self.on_audio:
                    await self.on_audio(ws, session)
                continue
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            event = json.loads(msg.data)
            if event["type"] == "session.update":
                session.updates.append(event)
                if self.reject_update is not None:
                    for error in self.reject_update:
                        await ws.send_json({"type": "error", "error": error})
                    await ws.close()
                    break
                await ws.send_json({"type": "session.updated"})
                if self.on_start:
                    await self.on_start(ws, session)
            elif event["type"] == "session.close":
                session.controls.append(event)
                if self.on_close:
                    await self.on_close(ws, session)
                await ws.send_json({"type": "session.closed", "reason": "client_close"})
                await ws.close()
            else:
                session.controls.append(event)
                if self.on_control:
                    await self.on_control(ws, session)
        return ws

    async def transcribe(self, request: web.Request) -> web.Response:
        form = await request.post()
        upload = form["file"]
        assert isinstance(upload, web.FileField)
        self.fast_requests.append(
            {
                "headers": dict(request.headers),
                "config": json.loads(str(form["config"])),
                "outputs": json.loads(str(form["outputs"])) if "outputs" in form else None,
                "fields": {k: json.loads(str(v)) for k, v in form.items() if k != "file"},
                "filename": upload.filename,
                "content_type": upload.content_type,
                "audio": upload.file.read(),
            }
        )
        # Zoom echoes the request's tracking ID
        tracking_id = request.headers.get("x-zm-trackingid", "")
        return web.json_response(
            self.fast_body, status=self.fast_status, headers={"x-zm-trackingid": tracking_id}
        )


async def speak_once(ws: web.WebSocketResponse, session: LiveSession, transcript: str) -> None:
    """Scribe's VAD: speech_started after the first audio, a final once 1 s of audio arrived."""
    if len(session.audio) >= 3200 and not getattr(session, "_started", False):
        session._started = True  # type: ignore[attr-defined]
        await ws.send_json(
            {
                "type": "input_audio_buffer.speech_started",
                "item_id": "item_1",
                "audio_start_ms": 100,
            }
        )
    if len(session.audio) >= 32000 and not getattr(session, "_done", False):
        session._done = True  # type: ignore[attr-defined]
        await ws.send_json(
            {"type": "input_audio_buffer.speech_stopped", "item_id": "item_1", "audio_end_ms": 900}
        )
        await ws.send_json(
            {
                "type": "transcription.completed",
                "item_id": "item_1",
                "transcript": transcript,
                "audio_start_ms": 100,
                "audio_end_ms": 900,
                "transcription_latency_ms": 180,
            }
        )


@pytest.fixture
async def scribe() -> AsyncIterator[tuple[FakeScribe, str, str]]:
    fake = FakeScribe()
    app = web.Application()
    app.router.add_get("/live", fake.live)
    app.router.add_post("/transcribe", fake.transcribe)
    server = TestServer(app)
    await server.start_server()
    base = str(server.make_url(""))
    try:
        yield fake, base.replace("http://", "ws://") + "/live", base + "/transcribe"
    finally:
        await server.close()


class MemorySession:
    """One Scribe Live session held in memory: what the plugin sent, and replies to it."""

    close_code = None

    def __init__(self, scribe: MemoryScribe) -> None:
        self._scribe = scribe
        self.audio = bytearray()
        self.controls: list[dict[str, Any]] = []
        self._incoming: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()

    def reply(self, event: dict[str, Any]) -> None:
        self._incoming.put_nowait(
            aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(event), None)
        )

    async def send_bytes(self, data: bytes) -> None:
        self.audio.extend(data)

    async def send_str(self, data: str) -> None:
        event = json.loads(data)
        self.controls.append(event)
        if self._scribe.on_control:
            await self._scribe.on_control(self, event)
        if event == CLOSE and self._scribe.confirm_close:
            self.reply({"type": "session.closed", "reason": "client_close"})

    async def receive(self) -> aiohttp.WSMessage:
        return await self._incoming.get()

    async def ping(self, message: bytes = b"") -> None:
        # answers the stream's liveness probe, as Scribe's socket does
        self._incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.PONG, message, None))

    async def close(self) -> None:
        pass


class MemoryScribe:
    """Scribe Live without a socket, for tests on virtual time.

    The virtual clock jumps to the next timer whenever no socket is readable, so a reply
    still in a real socket would lose the race against every timeout.
    """

    def __init__(self, stream: zoom_stt.SpeechStream) -> None:
        self.sessions: list[MemorySession] = []
        self.on_control: Callable[[MemorySession, dict[str, Any]], Awaitable[None]] | None = None
        self.confirm_close = True  # answer session.close with session.closed
        stream._connect_ws = self._connect  # type: ignore[method-assign]

    async def _connect(self) -> MemorySession:
        self.sessions.append(MemorySession(self))
        return self.sessions[-1]


def memory_stream(
    http: aiohttp.ClientSession, **kwargs: Any
) -> tuple[zoom_stt.SpeechStream, MemoryScribe]:
    """A stream connected to a MemoryScribe (its task has not run yet)."""
    conn_options = kwargs.pop("conn_options", NO_RETRY)
    stt = make_stt(http, ("ws://127.0.0.1:9/unused", "http://127.0.0.1:9/unused"), **kwargs)
    stream = stt.stream(conn_options=conn_options)
    return stream, MemoryScribe(stream)


@pytest.fixture
async def http() -> AsyncIterator[aiohttp.ClientSession]:
    session = aiohttp.ClientSession()
    try:
        yield session
    finally:
        await session.close()


def make_stt(http: aiohttp.ClientSession, urls: tuple[str, str], **kwargs: Any) -> zoom_ai.STT:
    live_url, fast_url = urls
    return zoom_ai.STT(
        api_key=API_KEY, live_url=live_url, fast_url=fast_url, http_session=http, **kwargs
    )


def frames(seconds: float, sample_rate: int = 16000, frame_ms: int = 20) -> list[rtc.AudioFrame]:
    """Silence at ``sample_rate`` (the fake server doesn't decode audio)."""
    per_frame = sample_rate * frame_ms // 1000
    count = int(seconds * 1000 / frame_ms)
    return [rtc.AudioFrame(bytes(per_frame * 2), sample_rate, 1, per_frame) for _ in range(count)]


def speech(seconds: float) -> list[rtc.AudioFrame]:
    """Non-silent 16 kHz frames."""
    per_frame = 16000 * 20 // 1000
    return [
        rtc.AudioFrame(b"\x01\x01" * per_frame, 16000, 1, per_frame)
        for _ in range(int(seconds * 50))
    ]


def collect_events(stream: zoom_stt.SpeechStream) -> tuple[list[SpeechEvent], asyncio.Task]:
    events: list[SpeechEvent] = []

    async def collect() -> None:
        async for ev in stream:
            events.append(ev)

    return events, asyncio.create_task(collect())


def commits_pending(stream: zoom_stt.SpeechStream) -> int:
    """Commits sent whose final hasn't arrived yet."""
    return sum(1 for kind in stream._flushes if kind == "commit")


def final_texts(events: list[SpeechEvent]) -> list[str]:
    return [e.alternatives[0].text for e in events if e.type == SpeechEventType.FINAL_TRANSCRIPT]


async def wait_until(condition: Callable[[], bool], what: str, timeout: float = 3.0) -> None:
    async def poll() -> None:
        while not condition():
            await asyncio.sleep(0.01)

    try:
        await asyncio.wait_for(poll(), timeout)
    except asyncio.TimeoutError:
        pytest.fail(f"timed out waiting for {what}")


async def run_stream(
    stream: zoom_stt.SpeechStream, audio: list[rtc.AudioFrame], *, end: bool = True
) -> list[SpeechEvent]:
    events, collector = collect_events(stream)
    for f in audio:
        stream.push_frame(f)
    if end:
        stream.end_input()
    try:
        await asyncio.wait_for(collector, 5)
    finally:
        await stream.aclose()
    return events


# ---------------------------------------------------------------------------
# Construction and options
# ---------------------------------------------------------------------------


def test_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ZOOM_AI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ZOOM_AI_API_KEY"):
        zoom_ai.STT()


def test_reads_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZOOM_AI_API_KEY", "env-key")
    assert zoom_ai.STT()._api_key == "env-key"


def test_capabilities_and_labels() -> None:
    live = zoom_ai.STT(api_key=API_KEY)
    fast = zoom_ai.STT(api_key=API_KEY, mode="fast", diarization=True)
    assert (live.provider, live.model, fast.model) == ("Zoom", "scribe-live", "scribe-fast")
    assert live.capabilities.streaming and not live.capabilities.interim_results
    assert not fast.capabilities.streaming and fast.capabilities.diarization
    assert not live.capabilities.diarization  # off by default
    assert zoom_ai.STT(api_key=API_KEY, diarization=True).capabilities.diarization
    # a chosen Scribe model is what metrics report.
    assert zoom_ai.STT(api_key=API_KEY, model="zoom-scribe-en-pro").model == "zoom-scribe-en-pro"


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("en", "en-US"),
        ("en-us", "en-US"),
        ("en_US", "en-US"),
        ("english", "en-US"),
        ("ja", "ja-JP"),
        ("pt-PT", "pt-PT"),
        ("ko", "ko-KR"),
        ("ko-KR", "ko-KR"),
        # whisper locales
        ("nl", "nl-NL"),
        ("fil", "tl-PH"),
        ("tl-PH", "tl-PH"),
        ("yue", "zh-HK"),
        ("zh-hk", "zh-HK"),
        # a regional variant Scribe doesn't list: its base language's locale.
        ("en-GB", "en-US"),
        ("fr-CA", "fr-FR"),
        ("es-MX", "es-ES"),
        # anything else is sent for Scribe to validate.
        ("xx", "xx"),
        ("xx-YY", "xx-YY"),
        ("sw-KE", "sw-KE"),
    ],
)
def test_language_mapping(given: str, expected: str) -> None:
    assert zoom_ai.STT(api_key=API_KEY, language=given)._opts.language == expected
    stt = zoom_ai.STT(api_key=API_KEY)
    stt.update_options(language=given)
    assert stt._opts.language == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[Speaker 1] Hi. [Speaker 2] Hello.", "Hi. Hello."),
        ("[speaker_1] Hi.", "Hi."),
        # channel-separated diarization tags each channel's speakers L and R.
        ("[Speaker 1L] Hi there. [Speaker 1R] Hello.", "Hi there. Hello."),
        ("[spk_0] Hi. [channel1] Hello.", "Hi. Hello."),
        (
            "Keep [brackets] and [Speaker] as they are.",
            "Keep [brackets] and [Speaker] as they are.",
        ),
    ],
)
def test_speaker_tags_are_removed(text: str, expected: str) -> None:
    assert zoom_stt._clean(text) == expected


def test_fast_mode_is_not_streaming() -> None:
    with pytest.raises(NotImplementedError):
        zoom_ai.STT(api_key=API_KEY, mode="fast").stream()


# ---------------------------------------------------------------------------
# Scribe Live
# ---------------------------------------------------------------------------


async def test_live_handshake_matches_docs(scribe, http) -> None:
    fake, live_url, fast_url = scribe
    stt = make_stt(http, (live_url, fast_url))
    await run_stream(stt.stream(), frames(0.2))

    [session] = fake.sessions
    assert session.protocol == "live-asr"
    assert session.headers["Authorization"] == f"Bearer {API_KEY}"
    assert session.headers["User-Agent"].startswith("livekit-plugins-zoom-ai/")
    assert session.headers["x-zm-trackingid"].startswith("zoom_ai_community_livekit_")
    # the documented session.update, plus the 350 ms end-of-turn silence.
    assert session.updates == [
        {
            "type": "session.update",
            "language": "en-US",
            "audio": {"format": "pcm16"},
            "turn_detection": {"silence_duration_ms": 350},
        }
    ]
    assert session.controls == [{"type": "session.close"}]


async def test_live_resamples_to_16k_pcm16(scribe, http) -> None:
    fake, live_url, fast_url = scribe
    stt = make_stt(http, (live_url, fast_url))
    await run_stream(stt.stream(), frames(1.0, sample_rate=48000))

    # 1 s of mono PCM16 at 16 kHz is 32000 bytes (allow for resampler latency).
    assert 30000 <= len(fake.sessions[0].audio) <= 32000


async def test_live_events_follow_livekit_order(scribe, http) -> None:
    fake, live_url, fast_url = scribe
    fake.on_audio = lambda ws, s: speak_once(ws, s, "[Speaker 1] " + fake.transcript)
    stt = make_stt(http, (live_url, fast_url))
    events = await run_stream(stt.stream(), frames(1.5))

    types = [e.type for e in events]
    assert types[:4] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.END_OF_SPEECH,
        SpeechEventType.RECOGNITION_USAGE,
    ]
    # audio sent after the final is reported when the session closes.
    assert set(types[4:]) <= {SpeechEventType.RECOGNITION_USAGE}
    final = events[1]
    assert final.request_id == "item_1"
    assert final.alternatives[0].text == fake.transcript  # speaker tag removed
    assert final.alternatives[0].language == "en-US"
    assert final.alternatives[0].start_time == pytest.approx(0.1, abs=0.01)
    assert final.alternatives[0].end_time == pytest.approx(0.9, abs=0.01)
    # END_OF_SPEECH carries Scribe's end of speech, so "stt" turn detection counts its
    # endpointing delay from when the user stopped, not from when the final arrived.
    end_of_speech = events[2]
    assert end_of_speech.speech_end_time == pytest.approx(final.speech_end_time)
    assert end_of_speech.speech_end_time is not None
    usage = [e.recognition_usage.audio_duration for e in events if e.recognition_usage]
    assert sum(usage) == pytest.approx(1.5, abs=0.01)  # every second sent is accounted for


def _completed(**fields: Any) -> dict[str, Any]:
    """A transcription.completed as production Scribe Live sends it."""
    return {
        "type": "transcription.completed",
        "item_id": "item_1",
        "transcript": "Hello there.",
        "audio_start_ms": 0,
        "audio_end_ms": 4200,
        **fields,
    }


async def _live_final(scribe, http, completed: dict[str, Any], **stt_kwargs: Any):
    fake, live_url, fast_url = scribe

    async def send_final(ws: web.WebSocketResponse, session: LiveSession) -> None:
        if len(session.audio) >= 3200 and not getattr(session, "_done", False):
            session._done = True  # type: ignore[attr-defined]
            await ws.send_json(completed)

    fake.on_audio = send_final
    stt = make_stt(http, (live_url, fast_url), **stt_kwargs)
    events = await run_stream(stt.stream(), frames(0.5))
    [final] = [e for e in events if e.type == SpeechEventType.FINAL_TRANSCRIPT]
    return fake.sessions[0].updates[0], final.alternatives[0]


@pytest.mark.parametrize("diarization", [False, True])
async def test_live_diarization(scribe, http, diarization: bool) -> None:
    update, alt = await _live_final(
        scribe,
        http,
        _completed(transcript="[Speaker 1] Hello there.", speaker="Speaker 1"),
        diarization=diarization,
    )

    assert update.get("config") == ({"diarization": True} if diarization else None)
    assert alt.text == "Hello there."
    assert alt.speaker_id == ("Speaker 1" if diarization else None)
    assert alt.metadata is None  # one speaker: no speaker_segments


async def test_live_recognition_options_are_requested_only_when_set(scribe, http) -> None:
    update, _ = await _live_final(
        scribe,
        http,
        _completed(),
        model="zoom-scribe-multilingual",
        language_detection="continuous",
        vocabulary=["Zoom Scribe", "LiveKit"],
        text_polishing=True,
        extra_kwargs={"config": {"profanity_filter": True}},
    )

    assert update["config"] == {
        "model": "zoom-scribe-multilingual",
        "language_detection": {"mode": "continuous"},
        "profanity_filter": True,
        "vocabulary": {"phrases": ["Zoom Scribe", "LiveKit"]},
    }
    assert update["outputs"] == {"text_polishing": {"enabled": True, "include_transcript": True}}


async def test_live_extra_kwargs_are_merged_into_the_session_update(scribe, http) -> None:
    extra = {
        "config": {"vocabulary_id": "acct_vocab_1", "diarization": False},
        "turn_detection": {"max_segment_duration_ms": 15000},
        "outputs": {"future_output": {"enabled": True}},
        "audio": {"format": "opus"},  # the plugin sends PCM16, so this is kept
    }
    update, _ = await _live_final(scribe, http, _completed(), diarization=True, extra_kwargs=extra)

    assert update["config"] == {"diarization": False, "vocabulary_id": "acct_vocab_1"}
    assert update["turn_detection"] == {
        "silence_duration_ms": 350,
        "max_segment_duration_ms": 15000,
    }
    assert update["outputs"] == {"future_output": {"enabled": True}}
    assert update["audio"] == {"format": "pcm16"}
    assert extra["audio"] == {"format": "opus"}  # the caller's dict isn't modified


async def test_live_acts_on_options_set_through_extra_kwargs(scribe, http) -> None:
    update, alt = await _live_final(
        scribe,
        http,
        _completed(
            transcript="[Speaker 1] Um, hello hello there.",
            speaker="Speaker 1",
            outputs={"text_polishing": {"text": "[Speaker 1] Hello there."}},
        ),
        extra_kwargs={
            "config": {"diarization": True},
            "outputs": {"text_polishing": {"enabled": True}},
        },
    )

    # the transcript is the fallback when polishing fails, so it is always requested.
    assert update["outputs"] == {"text_polishing": {"enabled": True, "include_transcript": True}}
    assert alt.text == "Hello there."
    assert alt.speaker_id == "Speaker 1"
    assert alt.metadata == {"transcript": "Um, hello hello there."}


def test_extra_kwargs_must_be_a_dict() -> None:
    with pytest.raises(ValueError, match="extra_kwargs"):
        zoom_ai.STT(api_key=API_KEY, extra_kwargs=[("config", {})])  # type: ignore[arg-type]
    stt = zoom_ai.STT(api_key=API_KEY, extra_kwargs={"config": {"diarization": True}})
    assert stt.capabilities.diarization


@pytest.mark.parametrize(("reported", "expected"), [({}, ""), ({"language": "es"}, "es")])
async def test_live_reports_the_detected_language(
    scribe, http, reported: dict[str, str], expected: str
) -> None:
    _, alt = await _live_final(
        scribe, http, _completed(**reported), language_detection="continuous"
    )
    assert alt.language == expected


@pytest.mark.parametrize(
    ("transcript", "polished", "text", "metadata"),
    [
        (
            "Um, hello hello there.",
            "Hello there.",
            "Hello there.",
            {"transcript": "Um, hello hello there."},
        ),
        # a failed polish falls back to the transcript
        ("Um, hello there.", "[polishing_failed: timeout]", "Um, hello there.", None),
        (
            "[Speaker 1] um, hi [Speaker 2] uh, hello",
            "[Speaker 1] Hi. [Speaker 2] Hello.",
            "Hi. Hello.",
            {"transcript": "um, hi uh, hello"},
        ),
    ],
)
async def test_live_text_polishing(
    scribe, http, transcript: str, polished: str, text: str, metadata: dict[str, str] | None
) -> None:
    _, alt = await _live_final(
        scribe,
        http,
        _completed(transcript=transcript, outputs={"text_polishing": {"text": polished}}),
        text_polishing=True,
    )
    assert alt.text == text
    assert alt.metadata == metadata


async def test_live_mixed_speakers_have_segments_and_no_speaker_id(scribe, http) -> None:
    spans = [
        {"speaker": "Speaker 1", "transcript": "Hi", "audio_start_ms": 0, "audio_end_ms": 500},
        {
            "speaker": "Speaker 2",
            "transcript": "I am fine, thanks for asking",
            "audio_start_ms": 500,
            "audio_end_ms": 3500,
        },
        {
            "speaker": "Speaker 1",
            "transcript": "Great",
            "audio_start_ms": 3500,
            "audio_end_ms": 4200,
        },
    ]
    _, alt = await _live_final(
        scribe, http, _completed(speaker="Speaker 1", speaker_segments=spans), diarization=True
    )

    # several speakers: no single speaker_id; the spans carry who said what.
    assert alt.speaker_id is None
    assert alt.metadata == {"speaker_segments": spans}


async def test_live_warns_when_scribe_cannot_diarize(
    scribe, http, caplog: pytest.LogCaptureFixture
) -> None:
    fake, live_url, fast_url = scribe

    async def cannot_diarize(ws: web.WebSocketResponse, session: LiveSession) -> None:
        await ws.send_json({"type": "session.updated", "diarization_enabled": False})

    fake.on_start = cannot_diarize
    stt = make_stt(http, (live_url, fast_url), diarization=True)
    with caplog.at_level(logging.WARNING):
        await run_stream(stt.stream(), frames(0.1))
    assert "can't label speakers" in caplog.text


async def test_live_final_without_speech_started_opens_the_turn(scribe, http) -> None:
    fake, live_url, fast_url = scribe

    async def final_only(ws: web.WebSocketResponse, session: LiveSession) -> None:
        if len(session.audio) >= 3200 and not getattr(session, "_done", False):
            session._done = True  # type: ignore[attr-defined]
            await ws.send_json(_completed())

    fake.on_audio = final_only
    stt = make_stt(http, (live_url, fast_url))
    events = await run_stream(stt.stream(), frames(0.5))

    assert [e.type for e in events][:3] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.END_OF_SPEECH,
    ]


async def test_live_handshake_rejection_is_a_status_error_without_the_key(http) -> None:
    tracking_ids: list[str] = []

    async def reject(request: web.Request) -> web.Response:
        tracking_ids.append(request.headers["x-zm-trackingid"])
        return web.json_response({"code": 124, "message": "Invalid Access token"}, status=401)

    app = web.Application()
    app.router.add_get("/live", reject)
    server = TestServer(app)
    await server.start_server()
    try:
        stt = make_stt(http, (str(server.make_url("/live")), "http://127.0.0.1:9/unused"))
        with pytest.raises(APIStatusError) as exc:
            await run_stream(stt.stream(conn_options=NO_RETRY), frames(0.1))
    finally:
        await server.close()

    assert exc.value.status_code == 401
    assert exc.value.message == "Zoom refused the connection (HTTP 401)"
    assert exc.value.request_id == tracking_ids[0]  # to match the failure in Zoom's logs
    assert exc.value.retryable is False
    assert exc.value.__cause__ is None and API_KEY not in repr(exc.value)


async def test_fast_connection_error_raises_connection_error(http) -> None:
    stt = make_stt(http, ("ws://127.0.0.1:9/unused", "http://127.0.0.1:9/transcribe"), mode="fast")
    with pytest.raises(APIConnectionError):
        await stt.recognize(frames(0.1), conn_options=NO_RETRY)


@pytest.mark.parametrize(
    ("silence_duration_ms", "expected"),
    [
        (500, {"silence_duration_ms": 500}),
        (None, None),  # Scribe's server default: exactly the documented session.update
    ],
)
async def test_live_silence_duration(
    scribe, http, silence_duration_ms: int | None, expected: Any
) -> None:
    fake, live_url, fast_url = scribe
    stt = make_stt(http, (live_url, fast_url), silence_duration_ms=silence_duration_ms)
    await run_stream(stt.stream(), frames(0.1))
    assert fake.sessions[0].updates[0].get("turn_detection") == expected


def test_urls_derive_from_base_url() -> None:
    default = zoom_ai.STT(api_key=API_KEY)
    assert default._live_url == "wss://api.zoom.us/v2/aiservices/scribe/live"
    assert default._fast_url == "https://api.zoom.us/v2/aiservices/scribe/transcribe"
    custom = zoom_ai.STT(api_key=API_KEY, base_url="http://localhost:8080/scribe/")
    assert custom._live_url == "ws://localhost:8080/scribe/live"
    assert custom._fast_url == "http://localhost:8080/scribe/transcribe"


@pytest.mark.parametrize(("silence_duration_ms", "expected"), [(350, 0.55), (None, 0.9)])
async def test_live_speech_end_excludes_scribes_silence_window(
    http, monkeypatch: pytest.MonkeyPatch, silence_duration_ms: int | None, expected: float
) -> None:
    # Scribe ends a segment after the silence window we set, so audio_end_ms (900 ms here)
    # is that much later than the end of speech. With None the window is Scribe's own, so
    # audio_end_ms is used as is.
    stream = idle_stream(http, silence_duration_ms=silence_duration_ms)
    clock = WallClock(monkeypatch)
    clock.read(stream, 1.0, captured_from=1000.0)

    stream._process_event(completed(100, 900))
    _, final, ended = (stream._event_ch.recv_nowait() for _ in range(3))
    assert final.speech_end_time == pytest.approx(1000.0 + expected, rel=0, abs=1e-6)
    assert ended.speech_end_time == pytest.approx(1000.0 + expected, rel=0, abs=1e-6)

    # a final without an end position reports no end of speech
    stream._process_event(completed(0, 0))
    _, final, ended = (stream._event_ch.recv_nowait() for _ in range(3))
    assert final.speech_end_time is None and ended.speech_end_time is None


def idle_stream(http: aiohttp.ClientSession, **kwargs: Any) -> zoom_stt.SpeechStream:
    """A stream that doesn't connect: its tasks are not started, events are handled by hand."""

    def discard(coro: Any, *args: Any, **kwargs: Any) -> MagicMock:
        coro.close()
        return MagicMock()

    stt = make_stt(http, ("ws://127.0.0.1:9/unused", "http://127.0.0.1:9/unused"), **kwargs)
    with patch("livekit.agents.stt.stt.asyncio.create_task", side_effect=discard):
        return stt.stream()


class WallClock:
    """The wall clock while audio is read by hand from the input of an idle stream."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 1000.0
        monkeypatch.setattr(time, "time", lambda: self.now)
        # the input clock measures elapsed time on the monotonic clock
        monkeypatch.setattr(time, "perf_counter", lambda: self.now)

    def read(self, stream: zoom_stt.SpeechStream, seconds: float, *, captured_from: float) -> None:
        """Read live audio as a session does (each 100 ms frame is pushed when its capture ends)."""
        frame = rtc.AudioFrame.create(16000, 1, 1600)
        for i in range(round(seconds / frame.duration)):
            self.now = captured_from + (i + 1) * frame.duration
            stream._input_ch.send_nowait(frame)
            stream._input_ch.recv_nowait()


def completed(start_ms: int, end_ms: int) -> dict[str, Any]:
    return {
        "type": "transcription.completed",
        "item_id": "item_1",
        "transcript": "Hello.",
        "audio_start_ms": start_ms,
        "audio_end_ms": end_ms,
    }


async def test_live_times_follow_the_audio_across_an_input_gap(
    http, monkeypatch: pytest.MonkeyPatch
) -> None:
    # After 1 s of input and a 5 s pause, audio resumes at wall time 1006. Nothing is
    # sent for the pause, so that audio is at Scribe time 1.0 s.
    stream = idle_stream(http, silence_duration_ms=300)
    clock = WallClock(monkeypatch)
    stream.start_time_offset = 7.0
    clock.read(stream, 1.0, captured_from=1000.0)
    clock.read(stream, 1.0, captured_from=1006.0)

    stream._process_event({"type": "input_audio_buffer.speech_started", "audio_start_ms": 1000})
    stream._process_event(completed(1000, 1800))
    started, final, ended = (stream._event_ch.recv_nowait() for _ in range(3))

    assert started.speech_start_time == pytest.approx(1006.0, rel=0, abs=1e-6)
    data = final.alternatives[0]
    assert (data.start_time, data.end_time) == pytest.approx((7.0 + 6.0, 7.0 + 6.8), abs=1e-6)
    # the end of speech is the end of the segment less Scribe's silence window
    assert final.speech_end_time == pytest.approx(1006.5, rel=0, abs=1e-6)
    assert ended.speech_end_time == pytest.approx(1006.5, rel=0, abs=1e-6)


async def test_live_times_restart_with_the_first_audio_of_each_session(
    http, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first session read 1 s of audio. The next one opens at 1010 and reads audio
    # that was captured from 1006 and waited unread. Scribe counts from that audio.
    stream = idle_stream(http, silence_duration_ms=None)
    clock = WallClock(monkeypatch)
    stream.start_time_offset = 7.0
    clock.read(stream, 1.0, captured_from=1000.0)
    stream._process_event(completed(200, 1000))
    _, first, _ = (stream._event_ch.recv_nowait() for _ in range(3))

    stream._restart_connection_clock()
    frame = rtc.AudioFrame.create(16000, 1, 1600)
    for i in range(10):  # pushed while no session reads the input
        clock.now = 1006.0 + (i + 1) * frame.duration
        stream._input_ch.send_nowait(frame)
    clock.now = 1010.0
    for _ in range(10):
        stream._input_ch.recv_nowait()

    stream._process_event({"type": "input_audio_buffer.speech_started", "audio_start_ms": 0})
    stream._process_event(completed(0, 800))
    started, final, _ = (stream._event_ch.recv_nowait() for _ in range(3))

    data = first.alternatives[0]
    assert (data.start_time, data.end_time) == pytest.approx((7.2, 8.0), abs=1e-6)
    assert started.speech_start_time == pytest.approx(1006.0, rel=0, abs=1e-6)
    data = final.alternatives[0]
    assert (data.start_time, data.end_time) == pytest.approx((7.0 + 6.0, 7.0 + 6.8), abs=1e-6)


def test_rejects_an_unknown_mode_or_url() -> None:
    with pytest.raises(ValueError, match="mode"):
        zoom_ai.STT(api_key=API_KEY, mode="Live")  # type: ignore[arg-type]
    for bad in ("wss://api.zoom.us/x", "api.zoom.us/x", "https"):
        with pytest.raises(ValueError, match="base_url"):
            zoom_ai.STT(api_key=API_KEY, base_url=bad)
    assert zoom_ai.STT(api_key=API_KEY, base_url="HTTPS://h/x")._live_url == "wss://h/x/live"


def test_plaintext_urls_warn_except_for_localhost(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        zoom_ai.STT(api_key=API_KEY, base_url="http://scribe.example.com/x")
    warned = [
        r.getMessage()
        for r in caplog.records
        if "endpoint uses an unencrypted transport" in r.getMessage()
    ]
    assert len(warned) == 3  # base_url, and the live_url and fast_url derived from it
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        zoom_ai.STT(api_key=API_KEY, base_url="http://localhost:8080/x")
        zoom_ai.STT(api_key=API_KEY)
    assert not [
        r for r in caplog.records if "endpoint uses an unencrypted transport" in r.getMessage()
    ]


async def test_live_empty_final_closes_the_turn_without_a_transcript(scribe, http) -> None:
    fake, live_url, fast_url = scribe

    async def speech_then_nothing(ws: web.WebSocketResponse, session: LiveSession) -> None:
        if len(session.audio) >= 3200 and not getattr(session, "_done", False):
            session._done = True  # type: ignore[attr-defined]
            await ws.send_json(
                {"type": "input_audio_buffer.speech_started", "item_id": "i", "audio_start_ms": 0}
            )
            await ws.send_json(_completed(transcript="", audio_end_ms=500))

    fake.on_audio = speech_then_nothing
    stt = make_stt(http, (live_url, fast_url))
    events = await run_stream(stt.stream(), frames(0.5))

    types = [e.type for e in events if e.type != SpeechEventType.RECOGNITION_USAGE]
    assert types == [SpeechEventType.START_OF_SPEECH, SpeechEventType.END_OF_SPEECH]


async def test_live_update_options_mid_turn_closes_the_session_for_its_final(scribe, http) -> None:
    """An options change stops the input at once; the close returns the turn's final."""
    fake, live_url, fast_url = scribe
    release = asyncio.Event()

    async def start_speech(ws: web.WebSocketResponse, session: LiveSession) -> None:
        if fake.sessions.index(session) == 0 and not getattr(session, "_started", False):
            session._started = True  # type: ignore[attr-defined]
            await ws.send_json(
                {"type": "input_audio_buffer.speech_started", "item_id": "i1", "audio_start_ms": 0}
            )

    async def final_on_close(ws: web.WebSocketResponse, session: LiveSession) -> None:
        if fake.sessions.index(session) == 0:
            await release.wait()
            await ws.send_json(_completed(transcript="Before the change.", audio_end_ms=300))

    fake.on_audio, fake.on_close = start_speech, final_on_close
    stt = make_stt(http, (live_url, fast_url))
    stream = stt.stream()
    events, collector = collect_events(stream)
    for f in frames(0.3):
        stream.push_frame(f)
    await wait_until(
        lambda: stream._speech_started and len(fake.sessions[0].audio) == 9600, "turn open"
    )
    stt.update_options(silence_duration_ms=600)  # mid-turn
    for f in frames(0.5):  # pushed before the stream's tasks run again
        stream.push_frame(f)
    await wait_until(lambda: fake.sessions[0].controls == [CLOSE], "session.close")
    # nothing was read for the old session after the change
    assert len(fake.sessions[0].audio) == 9600
    assert stream._input_ch.qsize() == 25
    assert len(fake.sessions) == 1  # the old session is still closing

    release.set()
    await wait_until(
        lambda: len(fake.sessions) == 2 and len(fake.sessions[1].audio) == 16000, "reconnect"
    )
    stream.end_input()
    await asyncio.wait_for(collector, 5)

    assert [e.type for e in events if e.type != SpeechEventType.RECOGNITION_USAGE] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.END_OF_SPEECH,
    ]
    assert final_texts(events) == ["Before the change."]
    assert fake.sessions[1].updates[0]["turn_detection"] == {"silence_duration_ms": 600}
    # each frame went to one session: 0.3 s to the old one, the queued 0.5 s to the new
    assert (len(fake.sessions[0].audio), len(fake.sessions[1].audio)) == (9600, 16000)


@pytest.mark.parametrize(
    ("change", "sent"),
    [
        ({"language": "ja-JP"}, [("language", "en-US"), ("language", "ja-JP")]),
        (
            {"silence_duration_ms": 500},
            [
                ("turn_detection", {"silence_duration_ms": 350}),
                ("turn_detection", {"silence_duration_ms": 500}),
            ],
        ),
    ],
)
async def test_live_update_options_reconnects(
    scribe, http, change: dict[str, Any], sent: list[tuple[str, Any]]
) -> None:
    fake, live_url, fast_url = scribe
    stt = make_stt(http, (live_url, fast_url))
    stream = stt.stream()
    for f in frames(0.2):
        stream.push_frame(f)
    await wait_until(lambda: bool(fake.sessions and fake.sessions[0].audio), "audio")
    stt.update_options(**change)
    await wait_until(
        lambda: len(fake.sessions) == 2 and bool(fake.sessions[1].updates), "reconnect"
    )
    await run_stream(stream, frames(0.2))

    assert [
        (key, s.updates[0][key]) for (key, _), s in zip(sent, fake.sessions, strict=True)
    ] == sent
    # each session has its own tracking ID
    first, second = (s.headers["x-zm-trackingid"] for s in fake.sessions)
    assert first != second and second.startswith("zoom_ai_community_livekit_")
    assert fake.sessions[1].audio


async def test_live_update_options_without_changes_keeps_the_session(scribe, http) -> None:
    fake, live_url, fast_url = scribe
    stt = make_stt(http, (live_url, fast_url))
    stream = stt.stream(language="de-DE")
    for f in frames(0.2):
        stream.push_frame(f)
    await wait_until(lambda: bool(fake.sessions and fake.sessions[0].audio), "audio")
    stt.update_options()  # nothing given: no reconnect, and the override stays
    await asyncio.sleep(0.05)
    await run_stream(stream, frames(0.1))

    assert [s.updates[0]["language"] for s in fake.sessions] == ["de-DE"]


async def test_live_timestamps_survive_a_reconnect_then_a_retry(
    scribe, http, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, live_url, fast_url = scribe
    # The input clock reads each push as the end of that frame's capture: push as live
    # audio, with a 0.8 s capture gap before the retry's audio.
    captured = time.perf_counter()
    monkeypatch.setattr(time, "perf_counter", lambda: captured)

    def push(frame: rtc.AudioFrame) -> None:
        nonlocal captured
        captured += frame.duration
        stream.push_frame(frame)

    async def on_start(ws: web.WebSocketResponse, session: LiveSession) -> None:
        if fake.sessions.index(session) == 1:  # the session opened by update_options
            await asyncio.sleep(0.05)
            await ws.send_json({"type": "session.closed", "reason": "idle_timeout"})
            await ws.close()

    async def on_audio(ws: web.WebSocketResponse, session: LiveSession) -> None:
        if fake.sessions.index(session) == 2 and not getattr(session, "_done", False):
            session._done = True  # type: ignore[attr-defined]
            await ws.send_json(
                {
                    "type": "transcription.completed",
                    "item_id": "item_1",
                    "transcript": "Hello.",
                    "audio_start_ms": 0,
                    "audio_end_ms": 100,
                }
            )

    fake.on_start, fake.on_audio = on_start, on_audio
    stt = make_stt(http, (live_url, fast_url))
    stream = stt.stream(conn_options=FAST_RETRY)
    finals: list[SpeechEvent] = []

    async def collect() -> None:
        async for ev in stream:
            if ev.type == SpeechEventType.FINAL_TRANSCRIPT:
                finals.append(ev)

    collector = asyncio.create_task(collect())
    for f in frames(0.2):
        push(f)
    await wait_until(lambda: bool(fake.sessions and fake.sessions[0].audio), "audio")
    await asyncio.sleep(0.05)
    stt.update_options(language="ja-JP")
    await wait_until(lambda: len(fake.sessions) == 3 and bool(fake.sessions[2].updates), "retry")
    captured += 0.8
    for f in frames(0.2):
        push(f)
    await wait_until(lambda: bool(finals), "final")
    stream.end_input()
    await asyncio.wait_for(collector, 5)
    await stream.aclose()

    # The final starts at 0 on the third session, the stream position 0.2 s, which was
    # captured after the 0.2 s before it and the 0.8 s gap.
    assert finals[0].alternatives[0].start_time == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(
    "before_close",
    [
        [],  # a dropped socket
        [{"type": "session.closed", "reason": "idle_timeout"}],
        [{"type": "error", "error": {"code": "internal_error", "message": "x", "fatal": True}}],
    ],
)
async def test_live_reconnects_when_the_session_ends(
    scribe, http, before_close: list[dict[str, Any]]
) -> None:
    fake, live_url, fast_url = scribe

    async def end_first_session(ws: web.WebSocketResponse, session: LiveSession) -> None:
        if len(fake.sessions) == 1:
            for event in before_close:
                await ws.send_json(event)
            await ws.close()

    fake.on_start = end_first_session
    stt = make_stt(http, (live_url, fast_url))
    stream = stt.stream(conn_options=FAST_RETRY)
    await wait_until(lambda: len(fake.sessions) == 2 and bool(fake.sessions[1].updates), "retry")
    await run_stream(stream, frames(0.1))

    assert len(fake.sessions) == 2
    assert fake.sessions[1].controls == [{"type": "session.close"}]


async def test_live_missing_session_closed_fails_within_the_final_response_budget(
    http,
) -> None:
    """Scribe ends a session.close with session.closed; without it the drain times out."""

    async def ignore_close(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(protocols=("live-asr",))
        await ws.prepare(request)
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT and json.loads(msg.data)["type"] == (
                "session.update"
            ):
                await ws.send_json({"type": "session.updated"})
        return ws

    app = web.Application()
    app.router.add_get("/live", ignore_close)
    server = TestServer(app)
    await server.start_server()
    try:
        url = str(server.make_url("/live")).replace("http://", "ws://")
        stt = make_stt(http, (url, "http://localhost/transcribe"))
        stream = stt.stream(
            conn_options=APIConnectOptions(max_retry=0, timeout=5, final_response_timeout=0.2)
        )
        started = time.monotonic()
        with pytest.raises(APITimeoutError):
            await run_stream(stream, frames(0.1))
        assert time.monotonic() - started < 2
    finally:
        await server.close()


async def test_live_rejected_settings_are_not_retried(
    scribe, http, caplog: pytest.LogCaptureFixture
) -> None:
    fake, live_url, fast_url = scribe
    # as production does for text polishing on an unsupported locale: a non-fatal
    # invalid_config, then a fatal missing_config, in place of session.updated.
    fake.reject_update = [
        {"code": "invalid_config", "message": "no polishing", "fatal": False},
        {"code": "missing_config", "message": "send config", "fatal": True},
    ]
    stt = make_stt(http, (live_url, fast_url))
    with caplog.at_level(logging.WARNING):
        with pytest.raises(APIStatusError) as exc:
            await run_stream(stt.stream(conn_options=FAST_RETRY), [], end=False)

    assert exc.value.message == "Zoom Scribe Live error missing_config: send config"
    assert exc.value.retryable is False
    assert exc.value.request_id == fake.sessions[0].headers["x-zm-trackingid"]
    assert len(fake.sessions) == 1  # a new session would be rejected the same way
    assert any(getattr(r, "error_code", None) == "invalid_config" for r in caplog.records)


async def test_live_non_fatal_error_keeps_the_session(
    scribe, http, caplog: pytest.LogCaptureFixture
) -> None:
    fake, live_url, fast_url = scribe

    async def warn(ws: web.WebSocketResponse, session: LiveSession) -> None:
        error = {"code": "audio_gap", "message": "late audio", "fatal": False}
        await ws.send_json({"type": "error", "error": error})

    fake.on_start = warn
    fake.on_audio = lambda ws, s: speak_once(ws, s, fake.transcript)
    stt = make_stt(http, (live_url, fast_url))
    events = await run_stream(stt.stream(), frames(1.2))

    assert any(e.type == SpeechEventType.FINAL_TRANSCRIPT for e in events)
    assert len(fake.sessions) == 1
    # Scribe's message stays out of the log text, under the lk.pii key telemetry filters.
    [record] = [r for r in caplog.records if getattr(r, "error_code", None) == "audio_gap"]
    assert record.tracking_id == fake.sessions[0].headers["x-zm-trackingid"]
    assert "late audio" not in record.getMessage()
    assert record.__dict__["lk.pii.message"] == "late audio"


async def test_live_input_gap_mid_turn_closes_the_session_for_its_final(
    scribe, http, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Input stopping mid-turn (e.g. a mute) closes the session, which returns the final."""
    fake, live_url, fast_url = scribe
    monkeypatch.setattr(zoom_stt, "INPUT_GAP_S", 0.02)

    async def start_speech(ws: web.WebSocketResponse, session: LiveSession) -> None:
        if not getattr(session, "_started", False):
            session._started = True  # type: ignore[attr-defined]
            await ws.send_json({"type": "input_audio_buffer.speech_started", "audio_start_ms": 0})

    async def final_on_close(ws: web.WebSocketResponse, session: LiveSession) -> None:
        await ws.send_json(completed(0, 200))

    fake.on_audio, fake.on_close = start_speech, final_on_close
    stt = make_stt(http, (live_url, fast_url))
    stream = stt.stream()
    events, collector = collect_events(stream)
    for f in frames(0.2):  # 6400 bytes, then the input stops
        stream.push_frame(f)
    await wait_until(lambda: bool(final_texts(events)), "final")
    await asyncio.sleep(0.08)
    await stream.aclose()
    collector.cancel()

    types = [e.type for e in events if e.type != SpeechEventType.RECOGNITION_USAGE]
    assert types == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.END_OF_SPEECH,
    ]
    # only the input was sent: audio that was not captured would shift Scribe's times
    assert len(fake.sessions[0].audio) == 6400
    assert fake.sessions[0].controls == [{"type": "session.close"}]
    assert len(fake.sessions) == 1  # no session while the input is quiet


@pytest.mark.virtual_time
async def test_live_final_ended_by_the_close_keeps_its_speech_end(
    http, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A final the close returns has no silence window after its speech."""
    monkeypatch.setattr(zoom_stt, "INPUT_GAP_S", 0.2)
    stream, scribe = memory_stream(http, silence_duration_ms=350)

    async def final_on_close(session: MemorySession, event: dict[str, Any]) -> None:
        if event == CLOSE:
            session.reply(completed(0, 200))

    scribe.on_control = final_on_close
    events, collector = collect_events(stream)
    for f in speech(0.2):
        stream.push_frame(f)
    await wait_until(
        lambda: len(scribe.sessions) == 1 and len(scribe.sessions[0].audio) == 6400, "audio"
    )
    scribe.sessions[0].reply({"type": "input_audio_buffer.speech_started", "audio_start_ms": 0})
    await wait_until(lambda: bool(final_texts(events)), "final")
    await stream.aclose()
    collector.cancel()

    [started] = [e for e in events if e.type == SpeechEventType.START_OF_SPEECH]
    [final] = [e for e in events if e.type == SpeechEventType.FINAL_TRANSCRIPT]
    assert scribe.sessions[0].controls == [CLOSE]  # the input gap closed the session
    assert started.speech_start_time is not None and final.speech_end_time is not None
    assert final.speech_end_time - started.speech_start_time == pytest.approx(0.2, abs=1e-6)


# ---------------------------------------------------------------------------
# turn_detection="none": LiveKit's VAD ends the turn, each flush commits
# ---------------------------------------------------------------------------


def commit_replies(transcripts: list[str]) -> LiveScript:
    """Scribe with its VAD off: each commit is acked, then its final (and the next turn opens)."""

    async def reply(ws: web.WebSocketResponse, session: LiveSession) -> None:
        if session.controls[-1] != COMMIT:
            return
        n = sum(1 for c in session.controls if c == COMMIT)
        end_ms = len(session.audio) * 1000 // SAMPLE_RATE_BYTES
        await ws.send_json({"type": "input_audio_buffer.committed", "item_id": f"item_{n}"})
        await ws.send_json(
            {
                "type": "transcription.completed",
                "item_id": f"item_{n}",
                "transcript": transcripts[n - 1] if n <= len(transcripts) else "",
                "audio_start_ms": 0,
                "audio_end_ms": end_ms,
            }
        )
        await ws.send_json({"type": "input_audio_buffer.speech_started", "audio_start_ms": end_ms})

    return reply


def test_turn_detection_none_with_fast_mode_warns(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        zoom_ai.STT(api_key=API_KEY, mode="fast", turn_detection="none")
    assert 'turn_detection="none" is ignored with mode="fast"' in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        zoom_ai.STT(api_key=API_KEY, turn_detection="none")
    assert "ignored" not in caplog.text


def test_turn_detection_none_capabilities() -> None:
    assert not zoom_ai.STT(api_key=API_KEY).capabilities.manual_flush
    assert zoom_ai.STT(api_key=API_KEY, turn_detection="none").capabilities.manual_flush
    fast = zoom_ai.STT(api_key=API_KEY, mode="fast", turn_detection="none")
    assert not fast.capabilities.manual_flush  # Fast is one request per utterance
    with pytest.raises(ValueError, match="turn_detection"):
        zoom_ai.STT(api_key=API_KEY, turn_detection="vad")  # type: ignore[arg-type]


async def test_live_turn_detection_none_turns_scribes_vad_off(scribe, http) -> None:
    fake, live_url, fast_url = scribe
    stt = make_stt(
        http,
        (live_url, fast_url),
        turn_detection="none",
        silence_duration_ms=600,
        extra_kwargs={"turn_detection": {"type": "server_vad", "silence_duration_ms": 500}},
    )
    await run_stream(stt.stream(), frames(0.2))

    # Scribe's VAD stays off whatever silence_duration_ms and extra_kwargs say.
    assert fake.sessions[0].updates[0]["turn_detection"] == {"type": "none"}


async def test_live_turn_detection_none_commits_on_each_flush(scribe, http) -> None:
    fake, live_url, fast_url = scribe
    fake.on_control = commit_replies(["First turn.", "Second turn."])
    stt = make_stt(http, (live_url, fast_url), turn_detection="none")
    stream = stt.stream()
    events, collector = collect_events(stream)
    for f in speech(0.5):
        stream.push_frame(f)
    stream.flush()  # LiveKit's VAD ended the user's speech
    await wait_until(
        lambda: any(e.type == SpeechEventType.FINAL_TRANSCRIPT for e in events), "first final"
    )
    for f in speech(0.5):
        stream.push_frame(f)
    stream.end_input()  # flushes too: the rest of the audio is committed before closing
    await asyncio.wait_for(collector, 5)

    assert fake.sessions[0].controls == [COMMIT, COMMIT, {"type": "session.close"}]
    finals = [e for e in events if e.type == SpeechEventType.FINAL_TRANSCRIPT]
    assert [e.alternatives[0].text for e in finals] == ["First turn.", "Second turn."]
    # LiveKit's VAD owns the turn: no start or end of speech from the STT, even though
    # Scribe opens its next turn (speech_started) after each commit.
    assert {e.type for e in events} == {
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.RECOGNITION_USAGE,
    }
    # the flush, after LiveKit's VAD silence, ends the segment, so Scribe's audio_end_ms
    # isn't the end of speech: no speech_end_time is reported (LiveKit's VAD has it).
    assert all(f.speech_end_time is None for f in finals)


async def test_live_server_turn_detection_ignores_flushes(scribe, http) -> None:
    fake, live_url, fast_url = scribe
    stt = make_stt(http, (live_url, fast_url))
    stream = stt.stream()
    for f in frames(0.2):
        stream.push_frame(f)
    stream.flush()
    await run_stream(stream, frames(0.2))

    assert fake.sessions[0].controls == [{"type": "session.close"}]  # Scribe's VAD ends turns


async def test_live_turn_detection_none_reports_an_empty_final(scribe, http) -> None:
    """A commit Scribe finds no words in still answers the flush, so LiveKit stops waiting."""
    fake, live_url, fast_url = scribe
    fake.on_control = commit_replies([""])
    stt = make_stt(http, (live_url, fast_url), turn_detection="none")
    events = await run_stream(stt.stream(), speech(0.3))

    finals = [e for e in events if e.type == SpeechEventType.FINAL_TRANSCRIPT]
    assert [e.alternatives[0].text for e in finals] == [""]
    assert fake.sessions[0].controls[0] == COMMIT


async def test_live_turn_detection_none_silence_only_flush_is_not_committed(scribe, http) -> None:
    """A flush after only digital silence gets an empty final without a commit.

    Scribe can return made-up text for a commit of long, pure digital silence (e.g.
    end_input() after the user was quiet); real audio, even very quiet, is committed.
    """
    fake, live_url, fast_url = scribe
    fake.on_control = commit_replies(["Hello."])
    stt = make_stt(http, (live_url, fast_url), turn_detection="none")
    stream = stt.stream()
    for f in speech(0.2):
        stream.push_frame(f)
    stream.flush()  # real audio: committed
    for f in frames(0.5):
        stream.push_frame(f)
    events = await run_stream(stream, [])  # end_input() flushes after only zeros

    assert fake.sessions[0].controls == [COMMIT, {"type": "session.close"}]
    assert final_texts(events) == ["Hello.", ""]


async def test_live_turn_detection_none_sends_no_gap_silence(
    scribe, http, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only Scribe's VAD needs silence to end a turn; with it off, the commit does."""
    fake, live_url, fast_url = scribe
    monkeypatch.setattr(zoom_stt, "INPUT_GAP_S", 0.02)

    async def start_speech(ws: web.WebSocketResponse, session: LiveSession) -> None:
        if not getattr(session, "_started", False):
            session._started = True  # type: ignore[attr-defined]
            await ws.send_json({"type": "input_audio_buffer.speech_started", "audio_start_ms": 0})

    fake.on_audio = start_speech
    stt = make_stt(http, (live_url, fast_url), turn_detection="none")
    stream = stt.stream()
    for f in frames(0.2):  # 6400 bytes, then the input stops
        stream.push_frame(f)
    await wait_until(lambda: bool(fake.sessions) and len(fake.sessions[0].audio) >= 6400, "audio")
    await asyncio.sleep(0.08)
    assert len(fake.sessions[0].audio) == 6400
    await stream.aclose()


async def test_live_turn_detection_none_update_options_closes_the_session_for_its_finals(
    scribe, http
) -> None:
    """Scribe sends the final a commit is owed before it confirms the close."""
    fake, live_url, fast_url = scribe
    after = commit_replies(["After the change."])

    async def reply_on_new_session(ws: web.WebSocketResponse, session: LiveSession) -> None:
        if fake.sessions.index(session) == 1:
            await after(ws, session)

    async def final_on_close(ws: web.WebSocketResponse, session: LiveSession) -> None:
        if fake.sessions.index(session) == 0:
            await ws.send_json(_completed(transcript="Before the change.", audio_end_ms=300))

    fake.on_control, fake.on_close = reply_on_new_session, final_on_close
    stt = make_stt(http, (live_url, fast_url), turn_detection="none")
    stream = stt.stream()
    events, collector = collect_events(stream)
    for f in speech(0.3):
        stream.push_frame(f)
    stream.flush()
    await wait_until(lambda: commits_pending(stream) == 1, "commit sent")
    stt.update_options(language="fr-FR")  # while the commit's final is outstanding
    for f in speech(0.2):
        stream.push_frame(f)
    stream.end_input()
    await asyncio.wait_for(collector, 5)

    assert final_texts(events) == ["Before the change.", "After the change."]
    old, new = fake.sessions
    assert old.controls == [COMMIT, CLOSE] and new.controls == [COMMIT, CLOSE]
    assert (len(old.audio), len(new.audio)) == (9600, 6400)
    assert new.updates[0]["language"] == "fr-FR"
    assert new.updates[0]["turn_detection"] == {"type": "none"}


def gated_commit_replies(fake: FakeScribe, gates: dict[tuple[int, int], asyncio.Event]):
    """Answer commit n of session k with "part k.n", once gates[(k, n)] (if any) is set."""
    tasks: list[asyncio.Task[None]] = []

    async def reply(ws: web.WebSocketResponse, session: LiveSession) -> None:
        if session.controls[-1] != COMMIT:
            return
        k = fake.sessions.index(session) + 1
        n = sum(1 for c in session.controls if c == COMMIT)

        async def send() -> None:
            gate = gates.get((k, n))
            if gate is not None:
                await gate.wait()
            if not ws.closed:
                await ws.send_json(
                    {
                        "type": "transcription.completed",
                        "item_id": f"item_{k}_{n}",
                        "transcript": f"part {k}.{n}",
                        "audio_start_ms": 0,
                        "audio_end_ms": len(session.audio) * 1000 // SAMPLE_RATE_BYTES,
                    }
                )

        tasks.append(asyncio.create_task(send()))

    return reply


async def test_live_turn_detection_none_options_change_mid_utterance_is_not_replayed(
    scribe, http
) -> None:
    """Audio the old session got without a commit is lost with it; the rest goes to the new."""
    fake, live_url, fast_url = scribe
    fake.on_control = commit_replies(["part 2.1", "part 2.2"])  # the old session commits none
    stt = make_stt(http, (live_url, fast_url), turn_detection="none")
    stream = stt.stream()
    events, collector = collect_events(stream)

    for f in speech(0.3):  # the user is mid-utterance: no flush yet
        stream.push_frame(f)
    await wait_until(
        lambda: bool(fake.sessions) and len(fake.sessions[0].audio) == 9600, "first part sent"
    )
    stt.update_options(language="fr-FR")
    for f in speech(0.3):  # the user keeps talking
        stream.push_frame(f)
    stream.flush()  # then LiveKit's VAD ends the speech
    for f in speech(0.2):  # the next utterance
        stream.push_frame(f)
    stream.end_input()
    await asyncio.wait_for(collector, 5)

    old, new = fake.sessions
    assert old.controls == [CLOSE] and len(old.audio) == 9600  # no commit, nothing more read
    assert new.updates[0]["language"] == "fr-FR"
    assert new.controls == [COMMIT, COMMIT, CLOSE] and len(new.audio) == 16000
    assert final_texts(events) == ["part 2.1", "part 2.2"]


async def test_live_dropped_session_audio_is_not_sent_again(scribe, http) -> None:
    """A retry starts at the input the dropped session had not read."""
    fake, live_url, fast_url = scribe
    stt = make_stt(http, (live_url, fast_url), turn_detection="none")
    stream = stt.stream(conn_options=FAST_RETRY)
    connect = stream._connect_ws
    connects = 0

    async def connect_failing_first() -> aiohttp.ClientWebSocketResponse:
        nonlocal connects
        ws = await connect()
        connects += 1
        if connects == 1:  # the first session drops on its 6th frame
            sent = 0
            send_bytes = ws.send_bytes

            async def flaky(data: bytes, *args: Any, **kwargs: Any) -> None:
                nonlocal sent
                sent += 1
                if sent > 5:
                    # a real drop closes the socket too
                    await ws.close()
                    raise ConnectionResetError("dropped")
                await send_bytes(data, *args, **kwargs)

            ws.send_bytes = flaky  # type: ignore[method-assign]
        return ws

    stream._connect_ws = connect_failing_first  # type: ignore[method-assign]
    # 20 frames, 0.4 s, each with its own samples
    marked = [rtc.AudioFrame(bytes([i, 1]) * 320, 16000, 1, 320) for i in range(1, 21)]
    events = await run_stream(stream, marked)

    assert len(fake.sessions) == 2
    # frames 1-5 reached the first session and frame 6 was lost with it; frames 7-20,
    # which it had not read, reached the retry
    assert fake.sessions[0].audio == b"".join(f.data.tobytes() for f in marked[:5])
    assert fake.sessions[1].audio == b"".join(f.data.tobytes() for f in marked[6:])
    usage = [e.recognition_usage.audio_duration for e in events if e.recognition_usage]
    assert sum(usage) == pytest.approx(19 * 0.02, abs=0.001)


async def test_live_turn_detection_none_options_change_answers_every_flush(scribe, http) -> None:
    """A flush whose final the closing session doesn't send gets an empty one."""
    fake, live_url, fast_url = scribe

    async def one_final_on_close(ws: web.WebSocketResponse, session: LiveSession) -> None:
        if fake.sessions.index(session) == 0:
            await ws.send_json(_completed(transcript="part 1.1", audio_end_ms=200))

    fake.on_close = one_final_on_close
    stt = make_stt(http, (live_url, fast_url), turn_detection="none")
    stream = stt.stream()
    events, collector = collect_events(stream)

    for _ in range(2):  # two utterances, flushed before either final arrives
        for f in speech(0.2):
            stream.push_frame(f)
        stream.flush()
    await wait_until(lambda: commits_pending(stream) == 2, "two commits")
    stt.update_options(language="fr-FR")
    await wait_until(lambda: len(fake.sessions) == 2, "reconnect")
    stream.end_input()
    await asyncio.wait_for(collector, 5)

    assert fake.sessions[0].controls == [COMMIT, COMMIT, CLOSE]
    # the closing session's final, an empty one for its unanswered commit, and an empty
    # one for the end_input() flush, which has no audio to commit
    assert final_texts(events) == ["part 1.1", "", ""]


async def test_live_turn_detection_none_digital_silence_is_not_committed_before_a_reconnect(
    scribe, http
) -> None:
    fake, live_url, fast_url = scribe
    stt = make_stt(http, (live_url, fast_url), turn_detection="none")
    stream = stt.stream()
    for f in frames(0.3):  # zeros only, e.g. a muted input
        stream.push_frame(f)
    await wait_until(
        lambda: bool(fake.sessions) and len(fake.sessions[0].audio) == 9600, "silence sent"
    )
    stt.update_options(language="fr-FR")
    await wait_until(lambda: len(fake.sessions) == 2, "reconnect")
    await run_stream(stream, [])

    # a commit covering only digital silence can make Scribe return made-up text.
    assert fake.sessions[0].controls == [CLOSE]


async def test_live_turn_detection_none_dropped_session_answers_its_commit(scribe, http) -> None:
    """A commit cut off by a reconnect gets an empty final, so a flush isn't left waiting."""
    fake, live_url, fast_url = scribe

    async def end_on_commit(ws: web.WebSocketResponse, session: LiveSession) -> None:
        if session.controls[-1] == COMMIT and len(fake.sessions) == 1:
            await ws.send_json({"type": "session.closed", "reason": "time_limit"})
            await ws.close()

    fake.on_control = end_on_commit
    stt = make_stt(http, (live_url, fast_url), turn_detection="none")
    stream = stt.stream(conn_options=FAST_RETRY)
    events, collector = collect_events(stream)
    for f in speech(0.2):
        stream.push_frame(f)
    stream.flush()
    await wait_until(lambda: len(fake.sessions) == 2, "retry")
    await wait_until(lambda: final_texts(events) == [""], "empty final")
    await stream.aclose()
    collector.cancel()


@pytest.mark.virtual_time
async def test_live_turn_detection_none_unconfirmed_close_answers_the_commit(http) -> None:
    """The wait for Scribe to finish a closing session ends with the final response timeout."""
    stream, scribe = memory_stream(http, turn_detection="none")
    scribe.confirm_close = False
    events, collector = collect_events(stream)
    for f in speech(0.2):
        stream.push_frame(f)
    stream.flush()
    await wait_until(lambda: commits_pending(stream) == 1, "commit sent")
    stream.update_options(language="fr-FR")
    await asyncio.sleep(DEFAULT_API_CONNECT_OPTIONS.final_response_timeout - 1)
    assert len(scribe.sessions) == 1 and final_texts(events) == []
    await asyncio.sleep(2)
    assert len(scribe.sessions) == 2 and final_texts(events) == [""]
    await stream.aclose()
    collector.cancel()


@pytest.mark.virtual_time
async def test_live_reconnect_bounds_a_blocked_close_write(http) -> None:
    """A close write that never returns times out like a missing final, and is retried."""
    stream, scribe = memory_stream(http, conn_options=FAST_RETRY)
    blocked = asyncio.Event()

    async def block_close(session: MemorySession, event: dict[str, Any]) -> None:
        if event == CLOSE:
            await blocked.wait()

    scribe.on_control = block_close
    for frame in frames(0.1):
        stream.push_frame(frame)
    await wait_until(
        lambda: bool(scribe.sessions) and bool(scribe.sessions[0].audio), "first audio"
    )
    stream.update_options(language="fr-FR")
    try:
        await asyncio.sleep(DEFAULT_API_CONNECT_OPTIONS.final_response_timeout + 1)
        assert len(scribe.sessions) == 2
        assert scribe.sessions[0].controls == [CLOSE]
    finally:
        blocked.set()
        await stream.aclose()


@pytest.mark.virtual_time
async def test_live_turn_detection_none_final_during_the_commit_send_answers_it_once(http) -> None:
    stream, scribe = memory_stream(http, turn_detection="none")
    events, collector = collect_events(stream)

    async def fast_final(session: MemorySession, event: dict[str, Any]) -> None:
        if event == COMMIT:  # the final is handled before the commit's send returns
            session.reply(_completed(transcript="Fast."))
            await wait_until(lambda: bool(final_texts(events)), "final")

    scribe.on_control = fast_final
    for f in speech(0.2):
        stream.push_frame(f)
    stream.end_input()
    await asyncio.wait_for(collector, 5)

    assert final_texts(events) == ["Fast."]


@pytest.mark.virtual_time
async def test_live_turn_detection_none_failed_commit_answers_the_flush(http) -> None:
    stream, scribe = memory_stream(http, turn_detection="none")
    events, collector = collect_events(stream)

    async def drop(session: MemorySession, event: dict[str, Any]) -> None:
        if event == COMMIT:
            raise ConnectionResetError("dropped")

    scribe.on_control = drop
    for f in speech(0.2):
        stream.push_frame(f)
    stream.flush()
    with pytest.raises(APIConnectionError):
        await asyncio.wait_for(collector, 5)

    assert final_texts(events) == [""]


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    ("ending", "error"),
    [("fatal_error", APIStatusError), ("abnormal_close", APIConnectionError)],
)
async def test_live_failed_close_write_is_raised(http, ending: str, error: type) -> None:
    stream, scribe = memory_stream(http, conn_options=FAST_RETRY)
    scribe.confirm_close = False

    async def fail_on_close(session: MemorySession, event: dict[str, Any]) -> None:
        if event == CLOSE:
            # the socket is gone before the write, after a fatal error or without one
            if ending == "fatal_error":
                session.reply(
                    {"type": "error", "error": {"code": "x", "message": "boom", "fatal": True}}
                )
            else:
                session._incoming.put_nowait(
                    aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None)
                )
            await asyncio.sleep(0)
            raise ConnectionResetError("Cannot write to closing transport")

    scribe.on_control = fail_on_close
    events, collector = collect_events(stream)
    for f in speech(0.2):
        stream.push_frame(f)
    await wait_until(lambda: len(scribe.sessions) == 1, "session")
    scribe.sessions[0].reply({"type": "session.updated"})  # a later fatal error is retryable
    stream.end_input()
    with pytest.raises(error) as exc:
        await asyncio.wait_for(collector, 5)
    if ending == "fatal_error":
        assert "boom" in exc.value.message

    # the input is used up: a retry would end a new session cleanly and hide the error
    assert exc.value.retryable is False
    assert len(scribe.sessions) == 1


@pytest.mark.virtual_time
async def test_live_transport_close_before_session_closed_is_an_error(http) -> None:
    """Once the input ended, a socket closed before session.closed loses the last finals."""
    stream, scribe = memory_stream(http)
    scribe.confirm_close = False

    async def close_without_confirming(session: MemorySession, event: dict[str, Any]) -> None:
        if event == CLOSE:
            session._incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None))

    scribe.on_control = close_without_confirming
    events, collector = collect_events(stream)
    for f in speech(0.2):
        stream.push_frame(f)
    stream.end_input()
    with pytest.raises(APIConnectionError, match="before confirming session.close"):
        await asyncio.wait_for(collector, 5)


@pytest.mark.virtual_time
async def test_live_input_ending_during_an_unconfirmed_idle_close_is_an_error(http) -> None:
    """No later session can return what the idle session owed, so its timeout surfaces."""
    stream, scribe = memory_stream(http)
    scribe.confirm_close = False
    events, collector = collect_events(stream)
    stream.push_frame(speech(0.02)[0])
    await asyncio.sleep(zoom_stt.IDLE_CLOSE_S + 1)
    assert scribe.sessions[0].controls == [CLOSE]  # the idle close is waiting for Scribe
    stream.end_input()
    with pytest.raises(APITimeoutError, match="did not confirm session.close"):
        await asyncio.wait_for(collector, DEFAULT_API_CONNECT_OPTIONS.final_response_timeout + 1)
    assert len(scribe.sessions) == 1


@pytest.mark.virtual_time
async def test_live_failed_close_with_only_the_last_flush_queued_is_not_retried(http) -> None:
    """A retry would read the end-of-input flush alone, end cleanly and hide the failure."""
    stream, scribe = memory_stream(http, conn_options=FAST_RETRY)
    scribe.confirm_close = False

    async def fail_on_close(session: MemorySession, event: dict[str, Any]) -> None:
        if event == CLOSE:
            raise ConnectionResetError("Cannot write to closing transport")

    scribe.on_control = fail_on_close
    events, collector = collect_events(stream)
    for f in speech(0.2):
        stream.push_frame(f)
    await wait_until(lambda: len(scribe.sessions) == 1 and bool(scribe.sessions[0].audio), "audio")
    stream.update_options(language="fr-FR")  # stops the reader; session.close follows
    stream.end_input()  # queues a flush behind it
    with pytest.raises(APIConnectionError) as exc:
        await asyncio.wait_for(collector, 5)
    assert exc.value.retryable is False
    assert len(scribe.sessions) == 1


@pytest.mark.virtual_time
async def test_live_usage_of_an_unconfirmed_session_is_reported(http) -> None:
    stream, scribe = memory_stream(http)
    scribe.confirm_close = False
    events, collector = collect_events(stream)
    for f in frames(0.2):
        stream.push_frame(f)
    await asyncio.sleep(zoom_stt.IDLE_CLOSE_S + 1)
    # the idle close gets no session.closed and times out
    await asyncio.sleep(DEFAULT_API_CONNECT_OPTIONS.final_response_timeout + 1)
    stream.end_input()
    await asyncio.wait_for(collector, 5)
    usage = [e.recognition_usage.audio_duration for e in events if e.recognition_usage]
    assert sum(usage) == pytest.approx(0.2)


def _reply_to_commits(scribe: MemoryScribe) -> None:
    """Answer each commit with a final spanning the session's audio after the last one."""
    committed_ms = 0

    async def reply(session: MemorySession, event: dict[str, Any]) -> None:
        nonlocal committed_ms
        if event == COMMIT:
            end_ms = len(session.audio) * 1000 // SAMPLE_RATE_BYTES
            session.reply(completed(committed_ms, end_ms))
            committed_ms = end_ms

    scribe.on_control = reply


@pytest.mark.virtual_time
async def test_live_turn_detection_none_keeps_uncommitted_speech_through_a_long_pause(
    http,
) -> None:
    """The session waits for the flush with keepalive silence, which no time includes."""
    stream, scribe = memory_stream(http, turn_detection="none")
    _reply_to_commits(scribe)
    events, collector = collect_events(stream)
    for f in speech(0.2):
        stream.push_frame(f)
    await wait_until(lambda: len(scribe.sessions) == 1 and bool(scribe.sessions[0].audio), "audio")
    await asyncio.sleep(25)  # past IDLE_CLOSE_S and Scribe's 30 s from the speech
    stream.flush()
    await wait_until(lambda: bool(final_texts(events)), "final")

    [session] = scribe.sessions
    assert session.controls == [COMMIT]  # the same session commits the speech
    assert len(session.audio) > 0.2 * SAMPLE_RATE_BYTES  # silence kept the session
    [final] = [e for e in events if e.type == SpeechEventType.FINAL_TRANSCRIPT]
    assert final.alternatives[0].text == "Hello."
    assert final.alternatives[0].end_time - final.alternatives[0].start_time == pytest.approx(
        0.2, abs=1e-6
    )
    await stream.aclose()
    collector.cancel()


@pytest.mark.virtual_time
async def test_live_turn_detection_none_times_after_keepalive_silence_are_not_shifted(
    http,
) -> None:
    stream, scribe = memory_stream(http, turn_detection="none")
    _reply_to_commits(scribe)
    events, collector = collect_events(stream)
    loop = asyncio.get_running_loop()
    for f in speech(0.2):
        stream.push_frame(f)
    first_at = loop.time()
    await wait_until(lambda: len(scribe.sessions) == 1 and bool(scribe.sessions[0].audio), "audio")
    await asyncio.sleep(5)  # keepalive silence while the speech waits for its flush
    for f in speech(0.2):
        stream.push_frame(f)
    second_at = loop.time()
    stream.flush()
    await wait_until(lambda: bool(final_texts(events)), "final")

    [session] = scribe.sessions
    assert len(session.audio) > 0.4 * SAMPLE_RATE_BYTES
    [final] = [e for e in events if e.type == SpeechEventType.FINAL_TRANSCRIPT]
    # one commit covers both pushes: from the first speech to the end of the second, with
    # the pause between them where the input had it, not where Scribe's silence put it
    assert final.alternatives[0].start_time == pytest.approx(0.0, abs=1e-6)
    assert final.alternatives[0].end_time == pytest.approx(second_at - first_at + 0.2, abs=1e-4)
    await stream.aclose()
    collector.cancel()


async def test_live_turn_detection_none_silence_duration_change_keeps_the_session(
    scribe, http, caplog: pytest.LogCaptureFixture
) -> None:
    fake, live_url, fast_url = scribe
    stt = make_stt(http, (live_url, fast_url), turn_detection="none")
    stream = stt.stream()
    for f in speech(0.2):
        stream.push_frame(f)
    await wait_until(lambda: bool(fake.sessions) and bool(fake.sessions[0].audio), "audio")
    with caplog.at_level(logging.WARNING):
        stt.update_options(silence_duration_ms=600)
    await asyncio.sleep(0.05)
    assert len(fake.sessions) == 1  # not sent in this mode, so nothing to reconnect for
    assert fake.sessions[0].controls == []  # and the utterance isn't committed early
    assert 'not used with turn_detection="none"' in caplog.text
    await stream.aclose()


async def test_stt_aclose_closes_open_streams(scribe, http) -> None:
    fake, live_url, fast_url = scribe
    stt = make_stt(http, (live_url, fast_url))
    stream = stt.stream()
    for f in frames(0.2):
        stream.push_frame(f)
    await wait_until(lambda: bool(fake.sessions and fake.sessions[0].audio), "audio")

    await stt.aclose()

    assert stream._task.done()
    assert not stt._streams


@pytest.mark.virtual_time
async def test_live_idle_session_closes_and_the_next_one_waits_for_input(
    http, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A quiet input neither gets silence sent for it nor uses up the retries."""
    loop = asyncio.get_running_loop()
    started_at = loop.time()
    stream, scribe = memory_stream(http, conn_options=FAST_RETRY)
    scribe.confirm_close = False
    errors: list[Any] = []
    stream._stt.on("error", errors.append)
    events, collector = collect_events(stream)
    for f in frames(0.1):
        stream.push_frame(f)
    await asyncio.sleep(zoom_stt.IDLE_CLOSE_S + 1)
    [first] = scribe.sessions
    assert first.controls == [CLOSE]
    assert len(first.audio) == 3200  # the input, with no silence after it

    # the session is closing: input pushed now waits unread for the next one
    pushed_at = loop.time()
    for f in frames(0.1):
        stream.push_frame(f)
    await asyncio.sleep(1)
    assert stream._input_ch.qsize() == 5 and len(scribe.sessions) == 1
    scribe.confirm_close = True
    first.reply({"type": "session.closed", "reason": "client_close"})
    await wait_until(lambda: len(scribe.sessions) == 2, "next session")
    second = scribe.sessions[1]
    await wait_until(lambda: len(second.audio) == 3200, "queued input")
    # Scribe counts from the new session's first audio, which was captured at pushed_at
    second.reply(completed(0, 100))
    await wait_until(lambda: bool(final_texts(events)), "final")
    [final] = [e for e in events if e.type == SpeechEventType.FINAL_TRANSCRIPT]
    assert final.alternatives[0].start_time == pytest.approx(pushed_at - started_at, abs=0.1)

    await asyncio.sleep(zoom_stt.IDLE_CLOSE_S + 1)
    assert second.controls == [CLOSE]
    # idle with no session: the stream waits for input without waking up
    timers = 0
    call_at = loop.call_at

    def count_timers(*args: Any, **kwargs: Any) -> asyncio.TimerHandle:
        nonlocal timers
        timers += 1
        return call_at(*args, **kwargs)

    monkeypatch.setattr(loop, "call_at", count_timers)
    await asyncio.sleep(600)
    assert timers == 1  # this test's sleep
    assert len(scribe.sessions) == 2 and not errors

    stream.end_input()  # nothing to send: no session is opened for it
    await asyncio.wait_for(collector, 5)
    assert len(scribe.sessions) == 2


@pytest.mark.virtual_time
async def test_live_session_error_leaves_unread_input_for_the_retry(http) -> None:
    stream, scribe = memory_stream(http, conn_options=FAST_RETRY)
    for f in frames(0.1):
        stream.push_frame(f)
    await wait_until(
        lambda: bool(scribe.sessions) and len(scribe.sessions[0].audio) == 3200, "audio"
    )
    first = scribe.sessions[0]
    # Scribe ends the session, and input arrives once the session stops reading it
    sender = stream._send_task
    assert sender is not None
    first.reply({"type": "session.closed", "reason": "time_limit"})
    await wait_until(sender.done, "the session stops reading input")
    for f in frames(0.1):
        stream.push_frame(f)
    await wait_until(lambda: len(scribe.sessions) == 2, "retry")
    await wait_until(lambda: len(scribe.sessions[1].audio) == 3200, "queued input")
    assert len(first.audio) == 3200
    await stream.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("interruption", ["connect_fails", "options_change"])
async def test_live_frame_that_wakes_an_idle_stream_is_not_carried_past_its_session(
    http, interruption: str
) -> None:
    """The next session starts with the next frame read: no audio is sent twice or late."""
    stream, scribe = memory_stream(http, conn_options=FAST_RETRY)

    def marked(value: int) -> rtc.AudioFrame:
        return rtc.AudioFrame(bytes([value, 0]) * 320, 16000, 1, 320)

    stream.push_frame(marked(1))
    await asyncio.sleep(zoom_stt.IDLE_CLOSE_S + 1)
    assert scribe.sessions[0].controls == [CLOSE]

    connect = stream._connect_ws
    attempts = 0

    async def interrupted_connect() -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1 and interruption == "connect_fails":
            raise APIConnectionError("failed to connect to Zoom Scribe Live")
        session = await connect()
        if attempts == 1:
            stream.update_options(language="fr-FR")
        return session

    stream._connect_ws = interrupted_connect  # type: ignore[method-assign]
    wake, *rest = [marked(value) for value in (2, 3, 4)]
    for f in (wake, *rest):
        stream.push_frame(f)
    expected = b"".join(f.data.tobytes() for f in rest)
    await wait_until(lambda: bool(scribe.sessions[-1].audio == expected), "audio after idle")

    if interruption == "options_change":
        # the session opened before the change was superseded without audio
        assert len(scribe.sessions) == 3
        assert not scribe.sessions[1].audio
    else:
        assert len(scribe.sessions) == 2  # the failed connect opened no session
    # the session's clock starts after the first frame and the dropped wake frame
    assert stream._connection_clock._start_position == pytest.approx(0.04)
    await stream.aclose()


async def test_live_reconnect_mid_speech_closes_the_utterance(scribe, http) -> None:
    """A session that drops mid-utterance must not leave the turn open forever."""
    fake, live_url, fast_url = scribe

    async def drop_after_speech(ws: web.WebSocketResponse, session: LiveSession) -> None:
        if len(fake.sessions) == 1 and len(session.audio) >= 3200:
            await ws.send_json(
                {"type": "input_audio_buffer.speech_started", "item_id": "a", "audio_start_ms": 0}
            )
            await ws.send_json({"type": "session.closed", "reason": "server_shutdown"})
            await ws.close()

    fake.on_audio = drop_after_speech
    stt = make_stt(http, (live_url, fast_url))
    stream = stt.stream(conn_options=FAST_RETRY)
    events, collector = collect_events(stream)
    for f in frames(0.3):
        stream.push_frame(f)
    await wait_until(lambda: len(fake.sessions) == 2 and bool(fake.sessions[1].updates), "retry")
    stream.end_input()
    await asyncio.wait_for(collector, 5)
    await stream.aclose()

    types = [e.type for e in events if e.type != SpeechEventType.RECOGNITION_USAGE]
    assert types == [SpeechEventType.START_OF_SPEECH, SpeechEventType.END_OF_SPEECH]
    assert len(fake.sessions) == 2


async def test_live_aclose_mid_session_is_clean(scribe, http) -> None:
    """Closing a stream while audio is flowing leaves no unretrieved errors behind."""
    fake, live_url, fast_url = scribe
    stt = make_stt(http, (live_url, fast_url))
    loop = asyncio.get_running_loop()
    errors: list[dict[str, Any]] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: errors.append(context))
    try:
        stream = stt.stream()
        for f in frames(0.3):
            stream.push_frame(f)
        await wait_until(lambda: bool(fake.sessions and fake.sessions[0].audio), "audio")
        await stream.aclose()
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous)
    assert errors == []


# ---------------------------------------------------------------------------
# Scribe Fast
# ---------------------------------------------------------------------------


async def test_fast_uploads_wav_and_config(scribe, http) -> None:
    fake, live_url, fast_url = scribe
    stt = make_stt(http, (live_url, fast_url), mode="fast")
    event = await stt.recognize(frames(0.5), conn_options=NO_RETRY)

    [request] = fake.fast_requests
    assert request["headers"]["Authorization"] == f"Bearer {API_KEY}"
    assert request["headers"]["User-Agent"].startswith("livekit-plugins-zoom-ai/")
    assert request["headers"]["x-zm-trackingid"].startswith("zoom_ai_community_livekit_")
    assert request["config"] == {"language": "en-US"}
    assert request["outputs"] is None
    assert request["content_type"] == "audio/wav"
    assert request["audio"][:4] == b"RIFF"

    assert event.type == SpeechEventType.FINAL_TRANSCRIPT
    assert event.request_id == "req_1"
    data = event.alternatives[0]
    assert data.text == "Hi there! What is the capital of France?"
    assert (data.start_time, data.end_time) == (0.2, 2.7)
    assert data.speaker_id is None  # diarization off


async def test_fast_diarization_and_language(scribe, http) -> None:
    fake, live_url, fast_url = scribe
    stt = make_stt(http, (live_url, fast_url), mode="fast", diarization=True)
    event = await stt.recognize(frames(0.5), language="fr-FR", conn_options=NO_RETRY)

    assert fake.fast_requests[0]["config"] == {"language": "fr-FR", "diarization": True}
    assert event.alternatives[0].speaker_id == "speaker_1"
    assert event.alternatives[0].language == "fr-FR"


async def test_fast_mixed_speakers_have_segments_and_no_speaker_id(scribe, http) -> None:
    fake, live_url, fast_url = scribe
    segments = [  # as production returns them
        {"start": 0.0, "end": 0.6, "speaker": "Speaker 1", "text": "Hi."},
        {"start": 0.6, "end": 4.8, "speaker": "Speaker 2", "text": "We built it in seven steps."},
    ]
    fake.fast_body = {
        "request_id": "req_2",
        "result": {
            "text_display": "[Speaker 1] Hi. [Speaker 2] We built it in seven steps.",
            "segments": segments,
        },
    }
    stt = make_stt(http, (live_url, fast_url), mode="fast", diarization=True)
    alt = (await stt.recognize(frames(0.5), conn_options=NO_RETRY)).alternatives[0]

    assert alt.text == "Hi. We built it in seven steps."
    assert alt.speaker_id is None  # several speakers: see speaker_segments
    assert alt.metadata == {
        "speaker_segments": [
            {"speaker": s["speaker"], "text": s["text"], "start": s["start"], "end": s["end"]}
            for s in segments
        ]
    }


async def test_fast_recognition_options_and_text_polishing(scribe, http) -> None:
    fake, live_url, fast_url = scribe
    fake.fast_body = {
        "request_id": "req_5",
        "result": {"text_display": "Um, hello hello there.", "segments": []},
        "outputs": {"text_polishing": {"text": "Hello there."}},
    }
    stt = make_stt(
        http,
        (live_url, fast_url),
        mode="fast",
        model="zoom-scribe-en-pro",
        language_detection="once",
        vocabulary=["Zoom Scribe"],
        text_polishing=True,
        extra_kwargs={"config": {"profanity_filter": True}},
    )
    alt = (await stt.recognize(frames(0.5), conn_options=NO_RETRY)).alternatives[0]

    [request] = fake.fast_requests
    assert request["config"] == {
        "language": "en-US",
        "model": "zoom-scribe-en-pro",
        "language_detection": {"mode": "once"},
        "profanity_filter": True,
        "vocabulary": {"phrases": ["Zoom Scribe"]},
    }
    # text polishing is its own multipart field, as `outputs` sits beside `config`.
    assert request["outputs"] == {"text_polishing": {"enabled": True}}
    assert alt.text == "Hello there."
    assert alt.metadata == {"transcript": "Um, hello hello there."}


async def test_fast_extra_kwargs_become_request_fields(scribe, http) -> None:
    fake, live_url, fast_url = scribe
    stt = make_stt(
        http,
        (live_url, fast_url),
        mode="fast",
        extra_kwargs={
            "config": {"segmentation_mode": "none"},
            "outputs": {"future_output": {"enabled": True}},
            "reference_id": "req-42",
            "file": "ignored",  # the plugin uploads the audio
        },
    )
    await stt.recognize(frames(0.5), conn_options=NO_RETRY)

    [request] = fake.fast_requests
    assert request["fields"] == {
        "config": {"language": "en-US", "segmentation_mode": "none"},
        "outputs": {"future_output": {"enabled": True}},
        "reference_id": "req-42",
    }
    assert request["audio"][:4] == b"RIFF"


async def test_fast_polished_text_has_no_word_timings(scribe, http) -> None:
    """Word timings belong to the recognized text, so they aren't paired with polished text."""
    fake, live_url, fast_url = scribe
    words = [{"word": "Um", "start": 0.0, "end": 0.2}, {"word": "hello", "start": 0.3, "end": 0.6}]
    fake.fast_body = {
        "request_id": "req_6",
        "result": {
            "text_display": "Um, hello.",
            "segments": [{"text": "Um, hello.", "words": words}],
        },
        "outputs": {"text_polishing": {"text": "Hello."}},
    }
    stt = make_stt(
        http, (live_url, fast_url), mode="fast", word_time_offsets=True, text_polishing=True
    )
    alt = (await stt.recognize(frames(0.5), conn_options=NO_RETRY)).alternatives[0]

    assert alt.text == "Hello."
    assert alt.words is None


@pytest.mark.parametrize(
    ("result", "detection", "expected"),
    [
        ({"language": "es-ES", "segments": []}, "once", "es-ES"),  # one-time detection
        # continuous detection: production reports no language, so it is empty; a
        # segment's language would be used if Scribe sent one.
        ({"segments": [{"text": "Hola."}]}, "continuous", ""),
        ({"segments": [{"text": "Hola.", "language": "es"}]}, "continuous", "es"),
        ({"segments": [{"text": "Hola."}]}, None, "en-US"),  # not detecting: the configured one
    ],
)
async def test_fast_reports_the_detected_language(
    scribe, http, result: dict[str, Any], detection: str | None, expected: str
) -> None:
    fake, live_url, fast_url = scribe
    fake.fast_body = {"request_id": "req_7", "result": {"text_display": "Hola.", **result}}
    stt = make_stt(http, (live_url, fast_url), mode="fast", language_detection=detection)
    alt = (await stt.recognize(frames(0.5), conn_options=NO_RETRY)).alternatives[0]

    assert alt.language == expected


@pytest.mark.parametrize("channel_separation", [False, True])
async def test_fast_channel_separation(scribe, http, channel_separation: bool) -> None:
    fake, live_url, fast_url = scribe
    fake.fast_body = {
        "request_id": "req_ch",
        "result": {
            "text_display": "Hi there. Hello.",
            "segments": [
                {"channel": 0, "start": 0.1, "end": 0.9, "speaker": "", "text": "Hi there."},
                {"channel": 1, "start": 1.2, "end": 1.8, "speaker": "", "text": "Hello."},
            ],
        },
    }
    stt = make_stt(http, (live_url, fast_url), mode="fast", channel_separation=channel_separation)
    stereo = [
        rtc.AudioFrame(
            b"\x00\x00" * 320 * 2, sample_rate=16000, num_channels=2, samples_per_channel=320
        )
        for _ in range(25)
    ]
    alt = (await stt.recognize(stereo, conn_options=NO_RETRY)).alternatives[0]

    assert ("channel_separation" in fake.fast_requests[0]["config"]) is channel_separation
    with wave.open(io.BytesIO(fake.fast_requests[0]["audio"])) as wav:
        assert wav.getnchannels() == 2  # the upload keeps the input's channels
    if channel_separation:
        assert alt.metadata == {
            "channel_segments": [
                {"channel": 0, "text": "Hi there.", "start": 0.1, "end": 0.9},
                {"channel": 1, "text": "Hello.", "start": 1.2, "end": 1.8},
            ]
        }
    else:
        assert alt.metadata is None
    assert alt.text == "Hi there. Hello."


@pytest.mark.parametrize("word_time_offsets", [False, True])
async def test_fast_word_time_offsets(scribe, http, word_time_offsets: bool) -> None:
    fake, live_url, fast_url = scribe
    fake.fast_body = {
        "request_id": "req_4",
        "result": {
            "text_display": "Hi there.",
            "segments": [
                {
                    "start": 0.1,
                    "end": 0.9,
                    "speaker": "",
                    "text": "Hi there.",
                    "words": [
                        {"word": "Hi", "start": 0.1, "end": 0.3},
                        {"word": "there.", "start": 0.4, "end": 0.9},
                    ],
                }
            ],
        },
    }
    stt = make_stt(http, (live_url, fast_url), mode="fast", word_time_offsets=word_time_offsets)
    alt = (await stt.recognize(frames(0.5), conn_options=NO_RETRY)).alternatives[0]

    assert ("word_time_offsets" in fake.fast_requests[0]["config"]) is word_time_offsets
    if word_time_offsets:
        assert alt.words is not None
        assert [(str(w), w.start_time, w.end_time) for w in alt.words] == [
            ("Hi", 0.1, 0.3),
            ("there.", 0.4, 0.9),
        ]
    else:
        assert alt.words is None


async def test_fast_http_error_raises_status_error(scribe, http) -> None:
    fake, live_url, fast_url = scribe
    fake.fast_status = 401
    fake.fast_body = {"code": 124, "message": "Invalid Access token"}
    stt = make_stt(http, (live_url, fast_url), mode="fast")

    with pytest.raises(APIStatusError) as exc:
        await stt.recognize(frames(0.2), conn_options=NO_RETRY)
    assert exc.value.message == "Zoom Scribe Fast error (HTTP 401): Invalid Access token"
    assert exc.value.status_code == 401
    assert exc.value.request_id == fake.fast_requests[0]["headers"]["x-zm-trackingid"]
    assert exc.value.retryable is False


async def test_fast_non_json_response_raises_status_error(scribe, http) -> None:
    _, live_url, _ = scribe

    async def garbage(request: web.Request) -> web.Response:
        return web.Response(text="<html>gateway error</html>", status=200)

    app = web.Application()
    app.router.add_post("/transcribe", garbage)
    server = TestServer(app)
    await server.start_server()
    try:
        stt = make_stt(http, (live_url, str(server.make_url("/transcribe"))), mode="fast")
        with pytest.raises(APIStatusError, match="non-JSON"):
            await stt.recognize(frames(0.2), conn_options=NO_RETRY)
    finally:
        await server.close()
