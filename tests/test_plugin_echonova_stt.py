"""Hermetic tests for the EchoNova STT plugin, against a local aiohttp EchoNova server."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit import rtc
from livekit.agents import APIConnectOptions, APIError, APIStatusError
from livekit.agents.stt import SpeechEvent, SpeechEventType, STTError
from livekit.plugins import echonova
from livekit.plugins.echonova import stt as echonova_stt

# the fake server and HTTP session are fixtures bound to a single task
pytestmark = [pytest.mark.unit, pytest.mark.no_concurrent]

API_KEY = "test-key"
CONN = APIConnectOptions(max_retry=2, timeout=2, final_response_timeout=1)
BYTES_PER_SECOND = 16000 * 2


@pytest.fixture(autouse=True)
def _no_retry_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    # the framework's first retry otherwise waits a fixed 0.1s
    monkeypatch.setattr(APIConnectOptions, "_interval_for_retry", lambda self, n: 0.0)


# ---------------------------------------------------------------------------
# Fake EchoNova server
# ---------------------------------------------------------------------------


@dataclass
class Session:
    request: web.Request
    ws: web.WebSocketResponse
    log: list[str] = field(default_factory=list)  # message kinds in arrival order
    messages: list[dict[str, Any]] = field(default_factory=list)
    frames: list[bytes] = field(default_factory=list)
    audio: bytearray = field(default_factory=bytearray)
    segment: bytearray = field(default_factory=bytearray)
    started: bool = False


class FakeEchoNova:
    def __init__(self) -> None:
        self.sessions: list[Session] = []
        self.texts: list[str] = []  # transcript text for each next segment
        self.max_session_seconds = 1500
        self.started_delay = 0.0
        self.corrected: str | None = None
        self.reject_terminology = False
        # session index -> close code sent instead of session.started
        self.reject: dict[int, int] = {}
        # session index -> close code sent right after the first transcript
        self.close_after_transcript: dict[int, int] = {}
        # session index -> session.ended reason sent (then 4008) after the first transcript
        self.end_after_transcript: dict[int, str] = {}
        self.uploads: list[dict[str, Any]] = []
        self.upload_status = 200
        self.upload_body: dict[str, Any] = {
            "success": True,
            "statusCode": 200,
            "errorMessage": None,
            "data": {
                "jobId": "job-1",
                "status": "completed",
                "transcription": "مرحبا",
                "durationSeconds": 1.0,
                "language": "ar",
            },
        }

    async def stream(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(autoping=True)
        await ws.prepare(request)
        index = len(self.sessions)
        session = Session(request, ws)
        self.sessions.append(session)
        if (code := self.reject.get(index)) is not None:
            await ws.send_json({"type": "error", "code": "rejected", "message": "secret text"})
            await ws.close(code=code)
            return ws
        if self.started_delay:
            await asyncio.sleep(self.started_delay)
        session.started = True
        await ws.send_json(
            {
                "type": "session.started",
                "sessionId": f"sess-{index}",
                "language": request.query.get("language"),
                "sampleRate": int(request.query["sample_rate"]),
                "maxSessionSeconds": self.max_session_seconds if index == 0 else 1500,
                "jobId": f"job-{index}",
            }
        )
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.BINARY:
                assert session.started, "audio before session.started"
                session.log.append("audio")
                session.frames.append(msg.data)
                session.audio.extend(msg.data)
                session.segment.extend(msg.data)
            elif msg.type == aiohttp.WSMsgType.TEXT:
                message = json.loads(msg.data)
                session.log.append(message["type"])
                session.messages.append(message)
                await self._on_message(index, session, message)
        return ws

    async def _on_message(self, index: int, session: Session, message: dict[str, Any]) -> None:
        kind = message["type"]
        ws = session.ws
        if kind == "end_segment":
            await self._transcribe(session)
            if (code := self.close_after_transcript.pop(index, None)) is not None:
                await ws.close(code=code)
            elif (reason := self.end_after_transcript.pop(index, None)) is not None:
                await ws.send_json({"type": "session.ended", "reason": reason})
                await ws.close(code=4008)
        elif kind == "stop":
            if session.segment:
                await self._transcribe(session)
            await ws.send_json(
                {
                    "type": "session.ended",
                    "reason": "stopped",
                    "totalSeconds": len(session.audio) / BYTES_PER_SECOND,
                }
            )
            await ws.send_json({"type": "session.saved", "jobId": "job", "status": "saved"})
            await ws.close()
        elif kind == "ping":
            await ws.send_json({"type": "pong"})
        elif kind == "terminology":
            if self.reject_terminology:
                await ws.send_json(
                    {"type": "error", "code": "validation_failed", "message": "bad terms"}
                )
            else:
                await ws.send_json({"type": "terminology.set"})

    async def _transcribe(self, session: Session) -> None:
        text = self.texts.pop(0) if self.texts else ""
        transcript: dict[str, Any] = {
            "type": "transcript",
            "segmentId": sum(1 for kind in session.log if kind == "end_segment"),
            "text": text,
            "language": "ar",
            "durationSeconds": len(session.segment) / BYTES_PER_SECOND,
            "creditsConsumed": 1,
            "isFinal": True,
        }
        if self.corrected is not None:
            transcript["terminology"] = {"raw": text, "corrected": self.corrected, "edits": []}
        session.segment.clear()
        await session.ws.send_json(transcript)

    async def upload(self, request: web.Request) -> web.Response:
        form = await request.post()
        upload = form["file"]
        assert isinstance(upload, web.FileField)
        self.uploads.append(
            {
                "headers": dict(request.headers),
                "content_type": upload.content_type,
                "audio": upload.file.read(),
                **{k: v for k, v in form.items() if k != "file"},
            }
        )
        return web.json_response(self.upload_body, status=self.upload_status)


@pytest.fixture
async def server() -> AsyncIterator[tuple[FakeEchoNova, str]]:
    fake = FakeEchoNova()
    app = web.Application()
    app.router.add_get(echonova_stt.STREAM_PATH, fake.stream)
    app.router.add_post(echonova_stt.SYNC_PATH, fake.upload)
    test_server = TestServer(app)
    await test_server.start_server()
    try:
        yield fake, str(test_server.make_url("")).rstrip("/")
    finally:
        await test_server.close()


@pytest.fixture
async def http() -> AsyncIterator[aiohttp.ClientSession]:
    session = aiohttp.ClientSession()
    try:
        yield session
    finally:
        await session.close()


def make_stt(
    http: aiohttp.ClientSession, server: tuple[FakeEchoNova, str], **kwargs: Any
) -> echonova.STT:
    return echonova.STT(api_key=API_KEY, base_url=server[1], http_session=http, **kwargs)


def speech(seconds: float) -> list[rtc.AudioFrame]:
    """Non-silent 16 kHz frames of 20 ms."""
    per_frame = 320
    return [
        rtc.AudioFrame(b"\x01\x02" * per_frame, 16000, 1, per_frame)
        for _ in range(round(seconds * 50))
    ]


def push(stream: echonova_stt.SpeechStream, seconds: float) -> None:
    for frame in speech(seconds):
        stream.push_frame(frame)


@dataclass
class Run:
    stream: echonova_stt.SpeechStream
    events: list[SpeechEvent]
    errors: list[STTError]
    task: asyncio.Task[None]

    def finals(self) -> list[str]:
        return [
            e.alternatives[0].text
            for e in self.events
            if e.type == SpeechEventType.FINAL_TRANSCRIPT
        ]


@asynccontextmanager
async def open_stream(stt: echonova.STT, **kwargs: Any) -> AsyncIterator[Run]:
    stream = stt.stream(conn_options=CONN, **kwargs)
    events: list[SpeechEvent] = []
    errors: list[STTError] = []
    stt.on("error", errors.append)

    async def collect() -> None:
        async for ev in stream:
            events.append(ev)

    task = asyncio.create_task(collect())
    try:
        yield Run(stream, events, errors, task)
    finally:
        await stream.aclose()
        await asyncio.gather(task, return_exceptions=True)
        stt.off("error", errors.append)


async def wait_until(condition: Callable[[], bool], what: str, timeout: float = 2.0) -> None:
    async def poll() -> None:
        while not condition():
            await asyncio.sleep(0.005)

    try:
        await asyncio.wait_for(poll(), timeout)
    except asyncio.TimeoutError:
        pytest.fail(f"timed out waiting for {what}")


# ---------------------------------------------------------------------------
# Construction and options
# ---------------------------------------------------------------------------


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ECHONOVA_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ECHONOVA_API_KEY"):
        echonova.STT()


def test_api_key_and_base_url_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ECHONOVA_API_KEY", "ek_env")
    monkeypatch.setenv("ECHONOVA_BASE_URL", "https://example.test/")
    stt = echonova.STT()
    assert stt._api_key == "ek_env"
    assert stt._base_url == "https://example.test"
    assert stt.model == "sada-asr" and stt.provider == "EchoNova"
    caps = stt.capabilities
    assert caps.streaming and not caps.interim_results and caps.manual_flush and caps.keyterms


@pytest.mark.parametrize(
    "keywords, match",
    [
        (["x"] * 501, "at most 500"),
        (["x" * 101], "at most 100"),
        ([{"term": "SWIFT", "variants": ["a"] * 11}], "variants"),
        ([{"term": "SWIFT", "spelling": "x"}], "unknown keyword fields"),
        ([""], "non-empty"),
        ("KYC", "not a single term"),
    ],
)
def test_keyword_limits_are_validated(keywords: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        echonova.STT(api_key=API_KEY, keywords=keywords)


@pytest.mark.parametrize("keywords", [["x" * 101], [f"term {i}" for i in range(501)]])
def test_invalid_keywords_update_changes_nothing(keywords: list[str]) -> None:
    stt = echonova.STT(api_key=API_KEY, keywords=["KYC"])
    stt._update_session_keyterms(["الرياض"])
    with pytest.raises(ValueError):
        stt.update_options(keywords=keywords)
    assert stt._opts.keywords == ["KYC"]


def test_sample_rate_is_validated() -> None:
    with pytest.raises(ValueError, match="sample_rate"):
        echonova.STT(api_key=API_KEY, sample_rate=4000)


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


async def test_audio_waits_for_session_started_and_is_sent_in_100ms_frames(
    server: tuple[FakeEchoNova, str], http: aiohttp.ClientSession
) -> None:
    fake, _ = server
    fake.started_delay = 0.05
    # any language form LiveKit understands is sent as EchoNova's code
    stt = make_stt(http, server, language="ar-EG")
    async with open_stream(stt) as run:
        push(run.stream, 0.56)
        run.stream.end_input()
        await asyncio.wait_for(run.task, 2)

    (session,) = fake.sessions
    assert session.request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert dict(session.request.query) == {
        "sample_rate": "16000",
        "language": "ar",
        "encoding": "pcm_s16le",
    }
    sizes = [len(frame) for frame in session.frames]
    assert sizes[:-1] == [3200] * (len(sizes) - 1)
    assert all(size % 2 == 0 for size in sizes)
    assert len(session.audio) == int(0.56 * BYTES_PER_SECOND)
    assert session.log[-2:] == ["end_segment", "stop"]
    assert not run.errors


async def test_stereo_input_is_mixed_down_to_mono(
    server: tuple[FakeEchoNova, str], http: aiohttp.ClientSession
) -> None:
    fake, _ = server
    stt = make_stt(http, server)
    left_right = b"\xe8\x03\xb8\x0b" * 320  # 20 ms at 16 kHz: left 1000, right 3000
    async with open_stream(stt) as run:
        for _ in range(10):
            run.stream.push_frame(rtc.AudioFrame(left_right, 16000, 2, 320))
        run.stream.end_input()
        await asyncio.wait_for(run.task, 2)
    audio = bytes(fake.sessions[0].audio)
    assert len(audio) == int(0.2 * BYTES_PER_SECOND)
    assert audio == b"\xd0\x07" * 3200  # 2000, the channels' average


async def test_flush_ends_the_segment_and_emits_one_final(
    server: tuple[FakeEchoNova, str], http: aiohttp.ClientSession
) -> None:
    fake, _ = server
    fake.texts = ["مرحبا بك", "شكرا"]
    stt = make_stt(http, server)
    async with open_stream(stt) as run:
        push(run.stream, 0.5)
        run.stream.flush()
        await wait_until(lambda: len(run.finals()) == 1, "the first final")
        # a flush with no new audio asks for nothing
        run.stream.flush()
        push(run.stream, 0.3)
        run.stream.end_input()
        await asyncio.wait_for(run.task, 2)

    (session,) = fake.sessions
    assert session.log.count("end_segment") == 2
    assert session.log[-1] == "stop"
    assert run.finals() == ["مرحبا بك", "شكرا"]
    first, second = (e for e in run.events if e.type == SpeechEventType.FINAL_TRANSCRIPT)
    assert first.request_id == "sess-0-1"
    assert first.alternatives[0].language == "ar"
    assert first.alternatives[0].end_time - first.alternatives[0].start_time == pytest.approx(0.5)
    assert second.alternatives[0].start_time == pytest.approx(first.alternatives[0].end_time)
    usage = [e for e in run.events if e.type == SpeechEventType.RECOGNITION_USAGE]
    assert sum(e.recognition_usage.audio_duration for e in usage) == pytest.approx(0.8)
    assert not any(
        e.type in (SpeechEventType.START_OF_SPEECH, SpeechEventType.END_OF_SPEECH)
        for e in run.events
    )


async def test_empty_segment_still_answers_the_flush(
    server: tuple[FakeEchoNova, str], http: aiohttp.ClientSession
) -> None:
    stt = make_stt(http, server)
    async with open_stream(stt) as run:
        push(run.stream, 0.2)
        run.stream.flush()
        await wait_until(lambda: len(run.finals()) == 1, "an empty final")
    assert run.finals() == [""]


async def test_terminology_is_sent_first_and_updated_live(
    server: tuple[FakeEchoNova, str], http: aiohttp.ClientSession
) -> None:
    fake, _ = server
    stt = make_stt(http, server, keywords=["KYC", {"term": "SWIFT", "variants": ["سويفت"]}])
    async with open_stream(stt) as run:
        await wait_until(lambda: bool(fake.sessions and fake.sessions[0].messages), "terminology")
        stt.update_options(keywords=["IBAN"])
        stt.update_options(keywords=None)
        push(run.stream, 0.2)
        run.stream.end_input()
        await asyncio.wait_for(run.task, 2)

    (session,) = fake.sessions
    terminology = [m["terminology"] for m in session.messages if m["type"] == "terminology"]
    assert terminology == [
        {"keywords": ["KYC", {"term": "SWIFT", "variants": ["سويفت"]}]},
        {"keywords": ["IBAN"]},
        None,
    ]
    assert session.log[0] == "terminology"
    assert not run.errors


async def test_session_keyterms_merge_with_user_keywords(
    server: tuple[FakeEchoNova, str], http: aiohttp.ClientSession
) -> None:
    fake, _ = server
    stt = make_stt(http, server, keywords=["KYC"])
    async with open_stream(stt) as run:
        await wait_until(lambda: bool(fake.sessions and fake.sessions[0].messages), "terminology")
        stt._update_session_keyterms(["KYC", "الرياض", "x" * 200])
        await wait_until(lambda: len(fake.sessions[0].messages) == 2, "the merged update")
        run.stream.end_input()
        await asyncio.wait_for(run.task, 2)
    assert fake.sessions[0].messages[1]["terminology"] == {"keywords": ["KYC", "الرياض"]}


async def test_corrected_text_replaces_the_raw_transcript(
    server: tuple[FakeEchoNova, str], http: aiohttp.ClientSession
) -> None:
    fake, _ = server
    fake.texts = ["kay why see"]
    fake.corrected = "KYC"
    stt = make_stt(http, server, keywords=["KYC"])
    async with open_stream(stt) as run:
        push(run.stream, 0.2)
        run.stream.end_input()
        await asyncio.wait_for(run.task, 2)
    assert run.finals() == ["KYC"]


async def test_rejected_terminology_keeps_the_session(
    server: tuple[FakeEchoNova, str], http: aiohttp.ClientSession
) -> None:
    fake, _ = server
    fake.reject_terminology = True
    fake.texts = ["نعم"]
    stt = make_stt(http, server, keywords=["KYC"])
    async with open_stream(stt) as run:
        push(run.stream, 0.2)
        run.stream.end_input()
        await asyncio.wait_for(run.task, 2)
    assert run.finals() == ["نعم"]
    assert len(fake.sessions) == 1 and not run.errors


async def test_keepalive_ping_when_nothing_is_sent(
    server: tuple[FakeEchoNova, str],
    http: aiohttp.ClientSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake, _ = server
    monkeypatch.setattr(echonova_stt, "_KEEPALIVE_INTERVAL", 0.02)
    stt = make_stt(http, server)
    async with open_stream(stt):
        await wait_until(lambda: bool(fake.sessions) and "ping" in fake.sessions[0].log, "a ping")


# ---------------------------------------------------------------------------
# Sessions, rotation and errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("code", [1001, 4008])
async def test_server_ended_session_reconnects_without_losing_input(
    server: tuple[FakeEchoNova, str], http: aiohttp.ClientSession, code: int
) -> None:
    fake, _ = server
    fake.texts = ["أولا", "ثانيا"]
    fake.close_after_transcript[0] = code
    stt = make_stt(http, server)
    async with open_stream(stt) as run:
        push(run.stream, 0.3)
        run.stream.flush()
        await wait_until(lambda: len(fake.sessions) == 2, "a new session")
        push(run.stream, 0.3)
        run.stream.end_input()
        await asyncio.wait_for(run.task, 2)
    assert run.finals() == ["أولا", "ثانيا"]
    assert len(fake.sessions[1].audio) == int(0.3 * BYTES_PER_SECOND)
    assert not run.errors


async def test_idle_session_end_reconnects(
    server: tuple[FakeEchoNova, str], http: aiohttp.ClientSession
) -> None:
    fake, _ = server
    fake.end_after_transcript[0] = "idle_timeout"
    stt = make_stt(http, server)
    async with open_stream(stt) as run:
        push(run.stream, 0.2)
        run.stream.flush()
        await wait_until(lambda: len(fake.sessions) == 2, "a new session")
        run.stream.end_input()
        await asyncio.wait_for(run.task, 2)
    assert not run.errors


async def test_upstream_error_retries(
    server: tuple[FakeEchoNova, str], http: aiohttp.ClientSession
) -> None:
    fake, _ = server
    fake.reject[0] = 1011
    fake.texts = ["تم"]
    stt = make_stt(http, server)
    async with open_stream(stt) as run:
        push(run.stream, 0.2)
        run.stream.end_input()
        await asyncio.wait_for(run.task, 2)
    assert run.finals() == ["تم"]
    assert len(fake.sessions) == 2
    assert [e.recoverable for e in run.errors] == [True]


@pytest.mark.parametrize("code", [1001, 4008])
async def test_server_restart_mid_turn_resends_the_open_segment(
    server: tuple[FakeEchoNova, str], http: aiohttp.ClientSession, code: int
) -> None:
    fake, _ = server
    fake.texts = ["أولا", "ثانيا"]
    stt = make_stt(http, server)
    async with open_stream(stt) as run:
        push(run.stream, 0.3)
        run.stream.flush()
        await wait_until(lambda: len(run.finals()) == 1, "the first final")
        # the user keeps talking: 0.2 s is sent, 0.06 s waits for a full 100 ms frame
        push(run.stream, 0.26)
        await wait_until(
            lambda: len(fake.sessions[0].audio) == int(0.5 * BYTES_PER_SECOND), "the open segment"
        )
        await fake.sessions[0].ws.close(code=code)
        await wait_until(lambda: len(fake.sessions) == 2 and fake.sessions[1].started, "a session")
        push(run.stream, 0.1)
        run.stream.flush()  # VAD ends the turn
        await wait_until(lambda: len(run.finals()) == 2, "the second final")

    second = fake.sessions[1]
    # the open segment again, without the segment already transcribed
    assert len(second.audio) == int(0.36 * BYTES_PER_SECOND)
    assert second.log.count("end_segment") == 1
    assert run.finals() == ["أولا", "ثانيا"]
    assert not run.errors


@pytest.mark.parametrize(
    "code, status, message",
    [(4002, 402, "insufficient balance"), (4029, 402, "spending limit"), (1008, 500, "rejected")],
)
async def test_fatal_close_codes_do_not_retry(
    server: tuple[FakeEchoNova, str],
    http: aiohttp.ClientSession,
    code: int,
    status: int,
    message: str,
) -> None:
    fake, _ = server
    fake.reject[0] = code
    stt = make_stt(http, server)
    async with open_stream(stt) as run:
        push(run.stream, 0.2)
        with pytest.raises(APIError) as failure:
            await asyncio.wait_for(run.task, 2)
    assert isinstance(failure.value, APIStatusError)
    assert failure.value.status_code == status and message in str(failure.value)
    assert not failure.value.retryable
    assert "secret text" not in str(failure.value)
    assert len(fake.sessions) == 1


async def test_language_change_drains_the_session_before_reconnecting(
    server: tuple[FakeEchoNova, str], http: aiohttp.ClientSession
) -> None:
    fake, _ = server
    fake.texts = ["hello", "مرحبا"]
    stt = make_stt(http, server, language="en")
    first_audio = int(0.3 * BYTES_PER_SECOND)
    async with open_stream(stt) as run:
        push(run.stream, 0.3)
        await wait_until(
            lambda: bool(fake.sessions) and len(fake.sessions[0].audio) == first_audio, "audio"
        )
        # switch while the stream is quiet, then speak at once: every new frame is
        # for the new session
        stt.update_options(language="ar")
        push(run.stream, 0.2)
        await wait_until(lambda: len(fake.sessions) == 2, "a new session")
        run.stream.end_input()
        await asyncio.wait_for(run.task, 2)

    first, second = fake.sessions
    assert first.log[-1] == "stop" and first.request.query["language"] == "en"
    assert second.request.query["language"] == "ar"
    assert len(first.audio) == first_audio
    assert len(second.audio) == int(0.2 * BYTES_PER_SECOND)
    assert run.finals() == ["hello", "مرحبا"]
    assert not run.errors


async def test_language_change_keeps_resampled_audio_in_its_session(
    server: tuple[FakeEchoNova, str], http: aiohttp.ClientSession
) -> None:
    fake, _ = server
    fake.texts = ["hello", "مرحبا"]
    stt = make_stt(http, server, language="en")

    def push_48k(stream: echonova_stt.SpeechStream, seconds: float) -> None:
        # resampled to 16 kHz; the resampler holds back part of the audio until flushed
        for _ in range(round(seconds * 50)):
            stream.push_frame(rtc.AudioFrame(b"\x01\x02" * 960, 48000, 1, 960))

    async with open_stream(stt) as run:
        await wait_until(lambda: bool(fake.sessions) and fake.sessions[0].started, "a session")
        push_48k(run.stream, 0.3)
        stt.update_options(language="ar")
        push_48k(run.stream, 0.2)
        await wait_until(lambda: len(fake.sessions) == 2, "a new session")
        run.stream.end_input()
        await asyncio.wait_for(run.task, 2)

    first, second = fake.sessions
    assert first.request.query["language"] == "en" and second.request.query["language"] == "ar"
    assert len(first.audio) == int(0.3 * BYTES_PER_SECOND)
    assert len(second.audio) == int(0.2 * BYTES_PER_SECOND)


async def test_session_rotates_at_a_segment_boundary_before_its_limit(
    server: tuple[FakeEchoNova, str],
    http: aiohttp.ClientSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake, _ = server
    # the limit is 1 s: rotate at a boundary after 0.05 s, unconditionally after 0.9 s
    fake.max_session_seconds = 1
    monkeypatch.setattr(echonova_stt, "_ROTATE_AT_BOUNDARY_BEFORE", 0.95)
    monkeypatch.setattr(echonova_stt, "_ROTATE_NOW_BEFORE", 0.1)
    fake.texts = ["one", "two"]
    stt = make_stt(http, server)
    async with open_stream(stt) as run:
        push(run.stream, 0.2)
        await asyncio.sleep(0.1)
        run.stream.flush()
        await wait_until(lambda: len(fake.sessions) == 2, "a new session")
        push(run.stream, 0.2)
        run.stream.end_input()
        await asyncio.wait_for(run.task, 2)
    assert fake.sessions[0].log[-2:] == ["end_segment", "stop"]
    assert run.finals() == ["one", "two"]
    assert not run.errors


# ---------------------------------------------------------------------------
# Batch recognition
# ---------------------------------------------------------------------------


async def test_recognize_uploads_wav_with_options(
    server: tuple[FakeEchoNova, str], http: aiohttp.ClientSession
) -> None:
    fake, _ = server
    fake.upload_body["data"]["terminology"] = {"raw": "مرحبا", "corrected": "مرحبًا KYC"}
    stt = make_stt(http, server, keywords=["KYC"], numbers_as_digits=False)
    event = await stt.recognize(speech(1.0), language="arabic")

    (upload,) = fake.uploads
    assert upload["headers"]["Authorization"] == f"Bearer {API_KEY}"
    assert upload["content_type"] == "audio/wav" and upload["audio"][:4] == b"RIFF"
    assert upload["language"] == "ar"
    assert upload["numbers_as_digits"] == "false"
    assert json.loads(upload["terminology"]) == {"keywords": ["KYC"]}
    assert event.type == SpeechEventType.FINAL_TRANSCRIPT
    assert event.request_id == "job-1"
    assert event.alternatives[0].text == "مرحبًا KYC"
    assert event.alternatives[0].language == "ar"


async def test_recognize_maps_error_envelopes(
    server: tuple[FakeEchoNova, str], http: aiohttp.ClientSession
) -> None:
    fake, _ = server
    fake.upload_status = 403
    fake.upload_body = {
        "success": False,
        "statusCode": 403,
        "errorMessage": "subscription expired",
        "data": None,
    }
    stt = make_stt(http, server)
    with pytest.raises(APIStatusError) as failure:
        await stt.recognize(speech(0.2), conn_options=APIConnectOptions(max_retry=0))
    assert failure.value.status_code == 403 and not failure.value.retryable
    assert "subscription expired" in str(failure.value)
