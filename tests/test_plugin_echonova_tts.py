"""Hermetic tests for the EchoNova TTS plugin, against a local aiohttp EchoNova server."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit import rtc
from livekit.agents import APIConnectOptions, APIStatusError
from livekit.plugins import echonova
from livekit.plugins.echonova import _utils, tts as echonova_tts

# the fake server and HTTP session are fixtures bound to a single task
pytestmark = [pytest.mark.unit, pytest.mark.no_concurrent]

API_KEY = "test-key"
CONN = APIConnectOptions(max_retry=1, timeout=2)
SAMPLES_PER_FRAME = 2400  # 100 ms at 24 kHz


@pytest.fixture(autouse=True)
def _no_retry_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(APIConnectOptions, "_interval_for_retry", lambda self, n: 0.0)


# ---------------------------------------------------------------------------
# Fake EchoNova server
# ---------------------------------------------------------------------------


@dataclass
class Connection:
    ws: web.WebSocketResponse
    request: web.Request
    messages: list[dict[str, Any]] = field(default_factory=list)
    active: str | None = None

    def synthesized(self) -> list[str]:
        return [m["text"] for m in self.messages if m["type"] == "synthesize"]


class FakeEchoNova:
    def __init__(self) -> None:
        self.connections: list[Connection] = []
        self.violations: list[str] = []
        self.sample_rate = 24000
        self.frames = 3
        self.frame_delay = 0.0
        self.ack_cancel = True
        self.stale_before_start = False
        # text -> scripted reply instead of audio: an error code or a close code
        self.actions: dict[str, str | int] = {}
        self.voices: list[dict[str, Any]] = []
        self.refuse_status: int | None = None

    async def stream(self, request: web.Request) -> web.StreamResponse:
        if self.refuse_status is not None:
            return web.json_response(
                {"success": False, "statusCode": self.refuse_status, "errorMessage": "refused"},
                status=self.refuse_status,
            )
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        conn = Connection(ws, request)
        self.connections.append(conn)
        generating: asyncio.Task[None] | None = None
        try:
            async for msg in ws:
                message = json.loads(msg.data)
                conn.messages.append(message)
                kind = message["type"]
                if kind == "synthesize":
                    if conn.active is not None:
                        self.violations.append("synthesize sent before the previous done")
                    conn.active = message["requestId"]
                    generating = asyncio.create_task(self._generate(conn, message))
                elif kind == "cancel":
                    if generating is not None:
                        generating.cancel()
                        await asyncio.gather(generating, return_exceptions=True)
                    if self.ack_cancel and conn.active is not None:
                        await ws.send_json(
                            {"type": "cancelled", "requestId": conn.active, "creditsConsumed": 1}
                        )
                        conn.active = None
                elif kind == "ping":
                    await ws.send_json({"type": "pong"})
        finally:
            if generating is not None:
                generating.cancel()
                await asyncio.gather(generating, return_exceptions=True)
        return ws

    async def _generate(self, conn: Connection, message: dict[str, Any]) -> None:
        ws, request_id = conn.ws, message["requestId"]
        action = self.actions.pop(message["text"], None)
        if isinstance(action, int):
            await ws.close(code=action)
            return
        if isinstance(action, str):
            conn.active = None
            await ws.send_json(
                {"type": "error", "code": action, "message": "rejected", "requestId": request_id}
            )
            return
        if self.stale_before_start:
            await ws.send_bytes(b"\x7f\x7f" * SAMPLES_PER_FRAME)
            await ws.send_json({"type": "done", "requestId": "stale"})
        await ws.send_json(
            {
                "type": "start",
                "requestId": request_id,
                "sampleRate": self.sample_rate,
                "encoding": "pcm_s16le",
                "channels": 1,
            }
        )
        for _ in range(self.frames):
            if self.frame_delay:
                await asyncio.sleep(self.frame_delay)
            await ws.send_bytes(b"\x01\x00" * (self.sample_rate // 10))
        conn.active = None
        await ws.send_json(
            {
                "type": "done",
                "requestId": request_id,
                "durationSeconds": self.frames / 10,
                "characters": len(message["text"]),
                "creditsConsumed": len(message["text"]),
            }
        )

    async def list_voices(self, request: web.Request) -> web.Response:
        assert request.headers["Authorization"] == f"Bearer {API_KEY}"
        return web.json_response(
            {
                "success": True,
                "statusCode": 200,
                "errorMessage": None,
                "data": {"items": self.voices, "total": len(self.voices)},
            }
        )


@pytest.fixture
async def server() -> AsyncIterator[tuple[FakeEchoNova, str]]:
    fake = FakeEchoNova()
    app = web.Application()
    app.router.add_get(echonova_tts.STREAM_PATH, fake.stream)
    app.router.add_get(echonova_tts.VOICES_PATH, fake.list_voices)
    test_server = TestServer(app)
    await test_server.start_server()
    try:
        yield fake, str(test_server.make_url("")).rstrip("/")
    finally:
        await test_server.close()


@pytest.fixture
async def tts(
    server: tuple[FakeEchoNova, str],
) -> AsyncIterator[echonova.TTS]:
    async with aiohttp.ClientSession() as http:
        engine = echonova.TTS(api_key=API_KEY, base_url=server[1], http_session=http, voice="v1")
        try:
            yield engine
        finally:
            await engine.aclose()


async def synthesize_stream(engine: echonova.TTS, text: str | list[str]) -> list[rtc.AudioFrame]:
    frames: list[rtc.AudioFrame] = []
    async with engine.stream(conn_options=CONN) as stream:
        for piece in [text] if isinstance(text, str) else text:
            stream.push_text(piece)
        stream.end_input()
        async for ev in stream:
            frames.append(ev.frame)
    return frames


async def wait_until(condition: Callable[[], bool], what: str, timeout: float = 2.0) -> None:
    async def poll() -> None:
        while not condition():
            await asyncio.sleep(0.005)

    try:
        await asyncio.wait_for(poll(), timeout)
    except asyncio.TimeoutError:
        pytest.fail(f"timed out waiting for {what}")


def duration(frames: list[rtc.AudioFrame]) -> float:
    return sum(f.duration for f in frames)


# ---------------------------------------------------------------------------
# Construction and options
# ---------------------------------------------------------------------------


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ECHONOVA_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ECHONOVA_API_KEY"):
        echonova.TTS()


@pytest.mark.parametrize(
    "option",
    [{"speed": 3.0}, {"cfg": 0.5}, {"num_steps": 20}, {"expressiveness": 4}, {"voice": ""}],
)
def test_invalid_options_are_rejected_atomically(option: dict[str, Any]) -> None:
    engine = echonova.TTS(api_key=API_KEY, voice="v1")
    with pytest.raises(ValueError):
        echonova.TTS(api_key=API_KEY, **option)
    with pytest.raises(ValueError):
        # a valid change alongside the invalid one is not applied either
        engine.update_options(**{"normalize": False, **option})
    assert engine._opts.normalize is True and engine._opts.voice == "v1"
    assert engine._opts.speed == 1.0 and engine._opts.cfg == 2.0


def test_split_text_keeps_requests_within_500_characters() -> None:
    sentence = "هذه جملة عربية طويلة تحتوي على كلمات كثيرة، " * 30
    chunks = _utils.split_text(sentence, max_characters=500)
    assert len(chunks) > 1 and all(len(c) <= 500 for c in chunks)
    assert " ".join(chunks).split() == sentence.split()
    # the cut prefers the Arabic comma at a clause boundary
    assert all(c.endswith("،") for c in chunks[:-1])
    assert _utils.split_text("   ", max_characters=500) == []
    assert _utils.split_text("x" * 1001, max_characters=500) == ["x" * 500, "x" * 500, "x"]


def test_default_tokenizer_splits_arabic_sentences() -> None:
    engine = echonova.TTS(api_key=API_KEY)
    text = "مرحبا بك في خدمة العملاء. كيف يمكنني مساعدتك اليوم؟ أنا هنا لمساعدتك في أي وقت!"
    assert len(engine._sentence_tokenizer.tokenize(text)) == 3


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


async def test_sentences_are_synthesized_one_at_a_time_on_one_socket(
    server: tuple[FakeEchoNova, str], tts: echonova.TTS
) -> None:
    fake, _ = server
    fake.frame_delay = 0.005
    tts.update_options(speed=1.2, num_steps=64, expressiveness=2, tashkeel=True)
    text = "مرحبا بك في خدمة العملاء. كيف يمكنني مساعدتك اليوم؟ أنا هنا لمساعدتك دائما."
    frames = await synthesize_stream(tts, [text[:20], text[20:]])

    assert fake.violations == []
    (conn,) = fake.connections
    assert conn.request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert len(conn.synthesized()) == 3
    first = conn.messages[0]
    assert first["voiceId"] == "v1" and first["speed"] == 1.2 and first["numSteps"] == 64
    assert first["expressiveness"] == 2 and first["tashkeel"] is True
    assert first["normalize"] is True and first["cfg"] == 2.0
    assert duration(frames) == pytest.approx(0.9)
    assert {f.sample_rate for f in frames} == {24000}


async def test_sample_rate_is_taken_from_start(
    server: tuple[FakeEchoNova, str], tts: echonova.TTS
) -> None:
    fake, _ = server
    fake.sample_rate = 22050
    frames = await synthesize_stream(tts, "مرحبا.")
    assert {f.sample_rate for f in frames} == {22050}
    assert duration(frames) == pytest.approx(0.3, abs=0.01)


async def test_long_sentence_is_split_into_500_character_requests(
    server: tuple[FakeEchoNova, str], tts: echonova.TTS
) -> None:
    fake, _ = server
    text = "كلمة " * 260 + "."
    await synthesize_stream(tts, text)
    sent = fake.connections[0].synthesized()
    assert len(sent) == 3 and all(len(t) <= 500 for t in sent)
    assert fake.violations == []


async def test_frames_of_other_requests_are_dropped(
    server: tuple[FakeEchoNova, str], tts: echonova.TTS
) -> None:
    fake, _ = server
    fake.stale_before_start = True
    frames = await synthesize_stream(tts, "مرحبا.")
    assert duration(frames) == pytest.approx(0.3)
    assert all(bytes(f.data)[:2] != b"\x7f\x7f" for f in frames)


async def test_interruption_cancels_and_reuses_the_socket(
    server: tuple[FakeEchoNova, str], tts: echonova.TTS
) -> None:
    fake, _ = server
    fake.frames, fake.frame_delay = 40, 0.02
    stream = tts.stream(conn_options=CONN)
    stream.push_text("جملة طويلة جدا للقراءة.")
    stream.end_input()
    await stream.__anext__()
    await asyncio.wait_for(stream.aclose(), 1)

    (conn,) = fake.connections
    assert conn.messages[-1]["type"] == "cancel"
    # the clean socket serves the next reply
    fake.frames, fake.frame_delay = 3, 0.0
    await synthesize_stream(tts, "التالي.")
    assert len(fake.connections) == 1 and fake.violations == []


async def test_unacknowledged_cancel_closes_the_socket_promptly(
    server: tuple[FakeEchoNova, str], tts: echonova.TTS, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, _ = server
    monkeypatch.setattr(echonova_tts, "_CANCEL_DRAIN_TIMEOUT", 0.05)
    fake.frames, fake.frame_delay, fake.ack_cancel = 40, 0.02, False
    stream = tts.stream(conn_options=CONN)
    stream.push_text("جملة طويلة جدا للقراءة.")
    stream.end_input()
    await stream.__anext__()
    await asyncio.wait_for(stream.aclose(), echonova_tts._CANCEL_DRAIN_TIMEOUT + 0.5)
    await wait_until(lambda: fake.connections[0].ws.closed, "the socket to close")

    fake.frames, fake.frame_delay = 3, 0.0
    await synthesize_stream(tts, "التالي.")
    assert len(fake.connections) == 2


async def test_upstream_error_sends_the_text_again(
    server: tuple[FakeEchoNova, str], tts: echonova.TTS
) -> None:
    fake, _ = server
    fake.actions["مرحبا."] = "upstream_error"
    frames = await synthesize_stream(tts, "مرحبا.")
    assert fake.connections[0].synthesized() == ["مرحبا.", "مرحبا."]
    assert duration(frames) == pytest.approx(0.3)


@pytest.mark.parametrize("code, status", [("voice_not_found", 404), ("voice_withdrawn", 410)])
async def test_rejected_voice_is_fatal_and_keeps_the_socket(
    server: tuple[FakeEchoNova, str], tts: echonova.TTS, code: str, status: int
) -> None:
    fake, _ = server
    fake.actions["مرحبا."] = code
    with pytest.raises(APIStatusError) as failure:
        await synthesize_stream(tts, "مرحبا.")
    assert failure.value.status_code == status and not failure.value.retryable
    await synthesize_stream(tts, "التالي.")
    assert len(fake.connections) == 1


@pytest.mark.parametrize("code", [4002, 4029])
async def test_billing_close_is_fatal(
    server: tuple[FakeEchoNova, str], tts: echonova.TTS, code: int
) -> None:
    fake, _ = server
    fake.actions["مرحبا."] = code
    with pytest.raises(APIStatusError) as failure:
        await synthesize_stream(tts, "مرحبا.")
    assert failure.value.status_code == 402 and not failure.value.retryable
    assert len(fake.connections) == 1


@pytest.mark.parametrize(
    "status, reason, retryable",
    [
        (401, "invalid API key", False),
        (402, "insufficient balance", False),
        (429, "rate limited", True),
    ],
)
async def test_refused_connection_names_the_reason(
    server: tuple[FakeEchoNova, str], tts: echonova.TTS, status: int, reason: str, retryable: bool
) -> None:
    fake, _ = server
    fake.refuse_status = status
    with pytest.raises(APIStatusError) as failure:
        await synthesize_stream(tts, "مرحبا.")
    assert failure.value.status_code == status and failure.value.retryable is retryable
    assert reason in failure.value.message and API_KEY not in str(failure.value)


async def test_stale_pooled_socket_reconnects(
    server: tuple[FakeEchoNova, str], tts: echonova.TTS
) -> None:
    fake, _ = server
    await synthesize_stream(tts, "الأولى.")
    # the server ends the idle session between replies
    fake.actions["الثانية."] = 4008
    frames = await synthesize_stream(tts, "الثانية.")
    assert len(fake.connections) == 2
    assert duration(frames) == pytest.approx(0.3)


async def test_chunked_synthesis_uses_the_websocket(
    server: tuple[FakeEchoNova, str], tts: echonova.TTS
) -> None:
    fake, _ = server
    frames = [ev.frame async for ev in tts.synthesize("مرحبا بك.", conn_options=CONN)]
    assert duration(frames) == pytest.approx(0.3)
    assert fake.connections[0].synthesized() == ["مرحبا بك."]


async def test_closing_the_engine_cancels_pending_chunked_synthesis(
    server: tuple[FakeEchoNova, str], tts: echonova.TTS
) -> None:
    fake, _ = server
    stream = tts.synthesize("مرحبا.", conn_options=CONN)
    await tts.aclose()
    await asyncio.sleep(0.05)
    assert not fake.connections
    assert [ev async for ev in stream] == []


async def test_list_voices(server: tuple[FakeEchoNova, str], tts: echonova.TTS) -> None:
    fake, _ = server
    fake.voices = [
        {
            "id": "66e5ef3a9c1d2b4f8a7e6c01",
            "name": "ae_ahmed",
            "displayName": "Ahmed",
            "language": "ar",
            "gender": "Male",
        },
        {"id": "2", "name": "eg_mona", "language": "ar", "gender": "Female"},
    ]
    voices = await tts.list_voices()
    assert voices == [
        echonova.Voice(
            id="66e5ef3a9c1d2b4f8a7e6c01",
            name="ae_ahmed",
            display_name="Ahmed",
            language="ar",
            gender="Male",
        ),
        echonova.Voice(
            id="2", name="eg_mona", display_name="eg_mona", language="ar", gender="Female"
        ),
    ]
