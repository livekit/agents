"""Offline unit tests for livekit-plugins-trelis (STT, TTS, and Voice Agent (cascaded))."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import time
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import aiohttp
import httpx
import pytest
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentSession,
    APIConnectOptions,
    APIStatusError,
    RunContext,
    function_tool,
    llm,
    stt as lk_stt,
    tts as lk_tts,
)
from livekit.agents.voice import io
from livekit.plugins.trelis import (
    STT,
    TTS,
    ChunkedStream,
    RecognizeStream,
    SpeechEventType,
    __version__,
    default_sample_rate_for_model,
    map_trelis_asr_event,
    realtime,
)

pytestmark = pytest.mark.unit

CHUNK = 1920  # 80 ms at 24 kHz, as the server sends it.


class _FakeWebSocket:
    """Minimal in-memory WebSocket double for testing RecognizeStream and stream_pcm16."""

    def __init__(self, script: list[dict[str, Any]]) -> None:
        self.sent: list[Any] = []
        self.closed = False
        self._incoming: asyncio.Queue[str | None] = asyncio.Queue()
        self._script = list(script)
        self._done_delivered = False

    async def send(self, data: Any) -> None:
        self.sent.append(data)
        if data == "done" and not self._done_delivered:
            self._done_delivered = True
            for item in self._script:
                await self._incoming.put(json.dumps(item))
            await self._incoming.put(None)

    send_bytes = send_str = send

    async def receive(self) -> aiohttp.WSMessage:
        return aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, await anext(self), "")

    async def close(self) -> None:
        self.closed = True
        await self._incoming.put(None)

    def __aiter__(self) -> _FakeWebSocket:
        return self

    async def __anext__(self) -> str:
        item = await self._incoming.get()
        if item is None:
            raise StopAsyncIteration
        return item


def _pcm_frame(samples: int = 1600, sample_rate: int = 16000) -> rtc.AudioFrame:
    return rtc.AudioFrame(
        data=b"\x01\x00" * samples,
        sample_rate=sample_rate,
        num_channels=1,
        samples_per_channel=samples,
    )


def test_stt_inheritance_url_and_event_mapping() -> None:
    stt = STT(
        api_key="tk_live_test",
        language="en",
        turn_detection="auto",
        script="hinglish",
        keywords=["Trelis", "LiveKit"],
    )
    assert isinstance(stt, lk_stt.STT)
    assert stt.model == "streaming-transcription-1"
    assert stt.provider == "trelis"
    assert stt.capabilities.streaming is True
    assert stt.capabilities.interim_results is True
    assert stt.capabilities.diarization is False
    assert stt.capabilities.offline_recognize is True
    assert stt.capabilities.manual_flush is False

    url = stt.build_ws_url()
    assert url.startswith("wss://api.trelis.com/v1/audio/transcriptions/stream?")
    assert "model=streaming-transcription-1" in url
    assert "language=en" in url
    assert "script=hinglish" in url
    assert "keywords=Trelis%2CLiveKit" in url

    ms_stt = STT(
        api_key="tk_live_test",
        model="streaming-multispeaker-transcription-1",
        mode="clean",
    )
    assert ms_stt.capabilities.diarization is True
    ms_url = ms_stt.build_ws_url()
    assert "model=streaming-multispeaker-transcription-1" in ms_url
    assert "mode=clean" in ms_url

    manual_stt = STT(api_key="tk_live_test", turn_detection="manual")
    assert manual_stt.capabilities.manual_flush is True

    ev_partial = map_trelis_asr_event({"type": "turn.eager_end", "text": "check my balance"})
    assert ev_partial is not None
    assert ev_partial.type is SpeechEventType.INTERIM_TRANSCRIPT
    assert ev_partial.is_eager_end is True

    ev_final = map_trelis_asr_event(
        {"type": "turn.end", "text": "Check my balance.", "language": "en"}
    )
    assert ev_final is not None
    assert ev_final.type is SpeechEventType.FINAL_TRANSCRIPT
    assert ev_final.text == "Check my balance."


async def test_stt_recognize_stream_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ws = _FakeWebSocket(
        [
            {"type": "connected", "request_id": "req_stream_1"},
            {"type": "turn.start"},
            {"type": "turn.update", "text": "check my", "language": "en"},
            {"type": "turn.eager_end", "text": "check my balance", "language": "en"},
            {"type": "turn.end", "text": "Check my balance.", "language": "en"},
            {"type": "done", "audio_s": 0.2},
        ]
    )
    stt = STT(api_key="tk_live_test", language="en", turn_detection="manual")
    connect = AsyncMock(return_value=fake_ws)
    monkeypatch.setattr(aiohttp.ClientSession, "ws_connect", connect)

    stream = stt.stream(conn_options=APIConnectOptions(max_retry=0))
    assert isinstance(stream, RecognizeStream)
    assert isinstance(stream, lk_stt.RecognizeStream)

    stream.push_frame(_pcm_frame(1600, 16000))
    stream.flush()
    stream.end_input()

    events = [ev async for ev in stream]
    await stream.aclose()

    connect.assert_awaited_once()
    assert connect.await_args.kwargs["headers"]["Authorization"] == "Bearer tk_live_test"
    assert connect.await_args.kwargs["autoping"] is False
    assert "finalize" in fake_ws.sent
    assert "done" in fake_ws.sent
    assert fake_ws.closed is True

    types = [ev.type for ev in events]
    assert types == [
        lk_stt.SpeechEventType.START_OF_SPEECH,
        lk_stt.SpeechEventType.INTERIM_TRANSCRIPT,
        lk_stt.SpeechEventType.PREFLIGHT_TRANSCRIPT,
        lk_stt.SpeechEventType.FINAL_TRANSCRIPT,
        lk_stt.SpeechEventType.END_OF_SPEECH,
        lk_stt.SpeechEventType.RECOGNITION_USAGE,
    ]
    assert events[1].alternatives[0].text == "check my"
    assert events[2].alternatives[0].text == "check my balance"
    assert events[3].alternatives[0].text == "Check my balance."
    assert str(events[3].alternatives[0].language) == "en"
    assert events[3].request_id == "req_stream_1"
    assert events[5].recognition_usage is not None
    assert events[5].recognition_usage.audio_duration == pytest.approx(0.2)


async def test_stt_sync_recognize_and_legacy_stream_pcm16(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_path: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured_path.append(req.url.path)
        assert req.headers["Authorization"] == "Bearer tk_live_test"
        return httpx.Response(
            200,
            json={
                "request_id": "req_sync_1",
                "model": "streaming-transcription-1",
                "language": "en",
                "text": "Hello Trelis.",
                "duration_s": 0.1,
                "cost_usd": 0.0001,
            },
        )

    http = httpx.AsyncClient(
        base_url="https://api.trelis.com", transport=httpx.MockTransport(handler)
    )
    stt = STT(api_key="tk_live_test", language="en", http_client=http)
    event = await stt.recognize(
        _pcm_frame(1600, 16000), conn_options=APIConnectOptions(max_retry=0)
    )
    assert captured_path == ["/v1/audio/transcriptions"]
    assert event.type is lk_stt.SpeechEventType.FINAL_TRANSCRIPT
    assert event.request_id == "req_sync_1"
    assert event.alternatives[0].text == "Hello Trelis."
    assert str(event.alternatives[0].language) == "en"

    fake_ws = _FakeWebSocket(
        [
            {"type": "turn.end", "text": "Legacy stream.", "language": "en"},
            {"type": "done"},
        ]
    )

    monkeypatch.setattr("livekit.plugins.trelis.stt.ws_connect", AsyncMock(return_value=fake_ws))

    async def _frames() -> AsyncIterator[bytes]:
        yield b"\x00\x01" * 160

    legacy_events = [ev async for ev in stt.stream_pcm16(_frames())]
    assert [ev.type for ev in legacy_events] == [
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.END_OF_SPEECH,
    ]
    assert legacy_events[0].text == "Legacy stream."
    await http.aclose()


async def test_stt_stream_pcm16_emits_before_input_ends_and_supports_base_url_free_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_urls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        return httpx.Response(
            200, json={"request_id": "req_sync_2", "text": "Hi.", "language": "en"}
        )

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    stt = STT(api_key="tk_live_test", http_client=http)
    ev = await stt.recognize(_pcm_frame(1600, 16000), conn_options=APIConnectOptions(max_retry=0))
    assert seen_urls == ["https://api.trelis.com/v1/audio/transcriptions"]
    assert ev.alternatives[0].text == "Hi."
    await http.aclose()

    release_input = asyncio.Event()
    incoming: asyncio.Queue[str | None] = asyncio.Queue()

    class _LiveFakeWS:
        async def send(self, data: Any) -> None:
            if isinstance(data, bytes):
                await incoming.put(json.dumps({"type": "turn.update", "text": "live partial"}))
            elif data == "done":
                await incoming.put(json.dumps({"type": "done"}))
                await incoming.put(None)

        async def close(self) -> None:
            await incoming.put(None)

        def __aiter__(self) -> _LiveFakeWS:
            return self

        async def __anext__(self) -> str:
            item = await incoming.get()
            if item is None:
                raise StopAsyncIteration
            return item

    monkeypatch.setattr(
        "livekit.plugins.trelis.stt.ws_connect", AsyncMock(return_value=_LiveFakeWS())
    )

    async def _live_frames() -> AsyncIterator[bytes]:
        yield b"\x00\x01" * 160
        await release_input.wait()

    got: list[SpeechEventType] = []
    async for item in stt.stream_pcm16(_live_frames()):
        got.append(item.type)
        if item.type is SpeechEventType.INTERIM_TRANSCRIPT:
            assert item.text == "live partial"
            release_input.set()
    assert got == [SpeechEventType.INTERIM_TRANSCRIPT, SpeechEventType.END_OF_SPEECH]


@pytest.mark.virtual_time
async def test_stt_pcm_input_failure_between_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    stt = STT(api_key="test-key")
    ws = _FakeWebSocket([])
    monkeypatch.setattr("livekit.plugins.trelis.stt.ws_connect", AsyncMock(return_value=ws))
    release = asyncio.Event()
    failed = asyncio.Event()

    async def frames() -> AsyncIterator[bytes]:
        yield b"\x00\x01"
        ws._incoming.put_nowait(json.dumps({"type": "turn.update", "text": "hello"}))
        await release.wait()
        failed.set()
        raise OSError("microphone disconnected")

    events = stt.stream_pcm16(frames())
    assert (await anext(events)).text == "hello"
    release.set()
    await failed.wait()
    with pytest.raises(OSError, match="microphone disconnected"):
        await asyncio.wait_for(anext(events), 1)
    assert ws.closed


@pytest.mark.virtual_time
async def test_stt_transcripts_keep_connection_alive_without_pongs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _FakeWebSocket([{"type": "done"}])
    ping = AsyncMock()
    monkeypatch.setattr(ws, "ping", ping, raising=False)
    monkeypatch.setattr(aiohttp.ClientSession, "ws_connect", AsyncMock(return_value=ws))
    stt = STT(api_key="test-key")
    options = APIConnectOptions(max_retry=0, liveness_timeout=6)
    async with stt.stream(conn_options=options) as stream:
        stream.push_frame(_pcm_frame())
        # No pong arrives. Each transcript comes after the idle probe but before
        # six seconds of silence, including one beyond the original deadline.
        for text in ("one", "two", "three"):
            await asyncio.sleep(3)
            ws._incoming.put_nowait(json.dumps({"type": "turn.update", "text": text}))
        stream.end_input()
        events = [event async for event in stream]
    assert ping.await_count == 3
    assert [event.alternatives[0].text for event in events if event.alternatives] == [
        "one",
        "two",
        "three",
    ]


@pytest.mark.parametrize(
    ("proxy", "bypass", "explicit", "expected"),
    [
        ("http://proxy.test:8080", False, False, "http://proxy.test:8080"),
        ("//proxy.test:8080", False, False, "http://proxy.test:8080"),
        ("//proxy.test:8080", True, False, None),
        ("http://proxy.test:8080", True, False, None),
        ("http://proxy.test:8080", False, True, None),
        ("socks5://proxy.test:1080", False, False, None),
    ],
)
async def test_stt_websocket_proxy(
    monkeypatch: pytest.MonkeyPatch, proxy: str, bypass: bool, explicit: bool, expected: str | None
) -> None:
    monkeypatch.setenv("wss_proxy", proxy)
    monkeypatch.setenv("no_proxy", "api.trelis.com" if bypass else "")
    if explicit:
        proc = SimpleNamespace(http_proxy="http://worker.test:8080", http_proxy_from_env=False)
        monkeypatch.setattr(
            "livekit.agents.job.get_job_context", lambda **kw: SimpleNamespace(proc=proc)
        )
    connect = AsyncMock(return_value=_FakeWebSocket([{"type": "done"}]))
    monkeypatch.setattr(aiohttp.ClientSession, "ws_connect", connect)
    stt = STT(api_key="test-key")
    async with stt.stream(conn_options=APIConnectOptions(max_retry=0)) as stream:
        stream.push_frame(_pcm_frame())
        stream.end_input()
        _ = [event async for event in stream]
    assert connect.await_args.args[0].startswith("wss://api.trelis.com/")
    # No per-request override lets the session retain its explicit worker proxy.
    assert connect.await_args.kwargs.get("proxy") == expected


def test_tts_model_aware_sample_rates_and_request_body() -> None:
    assert isinstance(__version__, str) and len(__version__) > 0

    for model_24k in (
        "streaming-text-to-speech-en",
        "streaming-text-to-speech-1-en",
        "streaming-tts-en",
        "streaming-tts-1-en",
        "tts-en",
        "tts-en-1",
    ):
        assert default_sample_rate_for_model(model_24k) == 24000

    for model_48k in (
        "tts",
        "tts-1",
        "multilingual-eu-tts",
        "text-to-speech",
        "text-to-speech-1",
        "tts-egyptian",
        "tts-egyptian-1",
        "egyptian-arabic-tts",
        "text-to-speech-egyptian",
        "text-to-speech-egyptian-1",
    ):
        assert default_sample_rate_for_model(model_48k) == 48000

    tts_en = TTS(api_key="tk_live_test", model="streaming-text-to-speech-en", voice="aoife")
    assert isinstance(tts_en, lk_tts.TTS)
    assert tts_en.sample_rate == 24000
    assert tts_en.num_channels == 1
    assert tts_en.model == "streaming-text-to-speech-en"
    assert tts_en.provider == "trelis"

    tts_eu = TTS(api_key="tk_live_test", model="multilingual-eu-tts", language="fr")
    assert tts_eu.sample_rate == 48000
    assert tts_eu.build_request_body("Bonjour!") == {
        "model": "multilingual-eu-tts",
        "voice": "default",
        "input": "Bonjour!",
        "response_format": "pcm",
        "stream": True,
        "language": "fr",
    }

    tts_override = TTS(api_key="tk_live_test", model="multilingual-eu-tts", sample_rate=24000)
    assert tts_override.sample_rate == 24000


async def test_tts_chunked_stream() -> None:
    seen_bodies: list[dict[str, Any]] = []
    pcm_payload = b"\x01\x02\x03\x04" * 240

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/audio/speech"
        assert req.headers["Authorization"] == "Bearer tk_live_test"
        seen_bodies.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            content=pcm_payload,
            headers={
                "X-Trelis-Request-Id": "req_tts_1",
                "X-Trelis-Sample-Rate": "24000",
            },
        )

    http = httpx.AsyncClient(
        base_url="https://api.trelis.com", transport=httpx.MockTransport(handler)
    )
    tts = TTS(
        api_key="tk_live_test",
        model="streaming-text-to-speech-en",
        voice="aoife",
        http_client=http,
    )
    stream = tts.synthesize("Hello from Trelis!", conn_options=APIConnectOptions(max_retry=0))
    assert isinstance(stream, ChunkedStream)
    assert isinstance(stream, lk_tts.ChunkedStream)

    audio_events = [ev async for ev in stream]
    await stream.aclose()

    assert len(seen_bodies) == 1
    assert seen_bodies[0]["model"] == "streaming-text-to-speech-en"
    assert seen_bodies[0]["voice"] == "aoife"
    assert seen_bodies[0]["input"] == "Hello from Trelis!"
    assert seen_bodies[0]["response_format"] == "pcm"
    assert seen_bodies[0]["stream"] is True

    combined = b"".join(bytes(ev.frame.data) for ev in audio_events)
    assert combined == pcm_payload
    assert all(ev.frame.sample_rate == 24000 for ev in audio_events)
    assert all(ev.frame.num_channels == 1 for ev in audio_events)
    assert audio_events[0].request_id == "req_tts_1"
    await http.aclose()


async def test_tts_shared_client_without_base_url() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        assert str(req.url) == "https://speech.example.test/gateway/v1/audio/speech"
        return httpx.Response(200, content=b"\x00\x01" * 480)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tts = TTS(
            api_key="test-key", base_url="https://speech.example.test/gateway/", http_client=client
        )
        async with tts.synthesize("Hi", conn_options=APIConnectOptions(max_retry=0)) as stream:
            assert (await stream.collect()).samples_per_channel == 480
        await tts.aclose()
        assert not client.is_closed


@pytest.mark.parametrize("rate_header", [None, "48000", "32000"])
async def test_tts_pcm_override_preserves_duration(rate_header: str | None) -> None:
    native_rate = int(rate_header or "48000")
    payload = b"\x01\x02" * (native_rate // 10)

    class SplitPCM(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            # HTTP chunks may split a 16-bit PCM sample.
            yield payload[:301]
            yield payload[301:]

    def handler(req: httpx.Request) -> httpx.Response:
        headers = {"X-Trelis-Sample-Rate": rate_header} if rate_header else {}
        return httpx.Response(200, headers=headers, stream=SplitPCM())

    async with httpx.AsyncClient(
        base_url="https://api.trelis.com", transport=httpx.MockTransport(handler)
    ) as client:
        tts = TTS(api_key="test-key", model="tts", sample_rate=24000, http_client=client)
        async with tts.synthesize("Hi", conn_options=APIConnectOptions(max_retry=0)) as stream:
            audio = await stream.collect()
        assert audio.sample_rate == tts.sample_rate
        assert audio.samples_per_channel == 2400


async def test_tts_http_error_raises_api_status_error() -> None:
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="Invalid API key.")

    http = httpx.AsyncClient(
        base_url="https://api.trelis.com", transport=httpx.MockTransport(handler)
    )
    tts = TTS(api_key="tk_live_bad", model="streaming-text-to-speech-en", http_client=http)
    stream = tts.synthesize("Hello", conn_options=APIConnectOptions(max_retry=0))
    with pytest.raises(APIStatusError) as exc_info:
        await stream.collect()
    await stream.aclose()
    assert exc_info.value.status_code == 401
    await http.aclose()


# --- Voice Agent (cascaded) offline tests ---


async def _until(condition: Callable[[], Any], timeout: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting for the condition"
        await asyncio.sleep(0.005)


class _FakeServer:
    """Speaks the server side of the protocol. Tests send the events and read what arrived."""

    def __init__(self) -> None:
        self.url = ""
        self.refusals: list[str] = []  # Error codes for the first calls, before one is accepted.
        self.reject_status: int | None = None
        self.attempts = 0
        self.headers: Any = {}
        self.messages: list[dict[str, Any]] = []
        self.audio = bytearray()
        self.socket: ServerConnection | None = None

    def process_request(self, connection: ServerConnection, request: Any) -> Any:
        self.attempts += 1
        self.headers = request.headers
        if self.reject_status:
            return connection.respond(self.reject_status, "")
        return None

    async def handle(self, socket: ServerConnection) -> None:
        if self.refusals:
            code = self.refusals.pop(0)
            await socket.send(
                json.dumps({"type": "error", "code": code, "detail": f"Reason for {code}."})
            )
            await socket.close(1013 if code == "backend_unavailable" else 1008)
            return
        await socket.send(json.dumps({"type": "ready"}))
        with contextlib.suppress(ConnectionClosed):
            async for message in socket:
                if isinstance(message, bytes):
                    self.audio += message
                    continue
                event = json.loads(message)
                self.messages.append(event)
                if event["type"] == "session.start":
                    await socket.send(json.dumps({"type": "session.started"}))
                    self.socket = socket
                elif event["type"] == "end":
                    await socket.send(json.dumps({"type": "done", "connected_seconds": 1.0}))
                    return

    async def send(self, kind: str, **fields: Any) -> None:
        assert self.socket
        await self.socket.send(json.dumps({"type": kind, **fields}))

    async def speak(self, text: str, level: int = 1) -> None:
        audio = base64.b64encode(level.to_bytes(2, "little") * CHUNK).decode()
        await self.send("agent.audio.delta", audio=audio, sample_rate=24000)
        await self.send("agent.text.delta", delta=text)

    async def end_reply(self) -> None:
        await self.send("agent.speech.pause", reason="turn_pause")

    async def caller_says(self, text: str) -> None:
        await self.send("user.text.delta", delta=text)
        await self.send("user.speech.pause")

    def received(self, kind: str) -> list[dict[str, Any]]:
        return [message for message in self.messages if message["type"] == kind]


class _Speaker(io.AudioOutput):
    """Plays in real time and records what it was given and when it was told to stop."""

    def __init__(self) -> None:
        super().__init__(
            label="test", capabilities=io.AudioOutputCapabilities(pause=False), sample_rate=24000
        )
        self.levels: list[int] = []
        self.cleared = 0
        self._played = 0.0
        self._ends = 0.0
        self._finish: asyncio.TimerHandle | None = None

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        now = time.monotonic()
        if not self._played:
            self.on_playback_started(created_at=time.time())
        if frame.data[0] not in self.levels:
            self.levels.append(frame.data[0])
        self._played += frame.duration
        self._ends = max(now, self._ends) + frame.duration

    def flush(self) -> None:
        super().flush()
        if self._played and not self._finish:
            delay = max(0.0, self._ends - time.monotonic())
            self._finish = asyncio.get_running_loop().call_later(delay, self._done, False)

    def clear_buffer(self) -> None:
        self.cleared += 1
        if self._played:
            self._done(True)

    def _done(self, interrupted: bool) -> None:
        if self._finish:
            self._finish.cancel()
            self._finish = None
        played, self._played, self._ends = self._played, 0.0, 0.0
        self.on_playback_finished(playback_position=played, interrupted=interrupted)


class _Microphone(io.AudioInput):
    def __init__(self) -> None:
        super().__init__(label="test")
        self.frames: asyncio.Queue[rtc.AudioFrame] = asyncio.Queue()

    async def __anext__(self) -> rtc.AudioFrame:
        return await self.frames.get()


class _Call:
    def __init__(self, server: _FakeServer, agent: Agent, **model: Any) -> None:
        self.speaker, self.microphone = _Speaker(), _Microphone()
        self.model = realtime.RealtimeModel(api_key="tk_test", base_url=server.url, **model)
        self.session: AgentSession = AgentSession(llm=self.model, aec_warmup_duration=None)
        self.session.input.audio, self.session.output.audio = self.microphone, self.speaker
        self.errors: list[Any] = []
        self.session.on("error", lambda event: self.errors.append(event.error))
        self.agent = agent

    def spoken(self) -> list[tuple[str, str, bool]]:
        return [
            (item.role, (item.text_content or "").strip(), item.interrupted)
            for item in self.session.history.items
            if item.type == "message"
        ]

    def outputs(self) -> list[str]:
        return [
            item.output
            for item in self.session.history.items
            if item.type == "function_call_output"
        ]


@pytest.fixture
async def server(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_FakeServer]:
    monkeypatch.setattr(realtime, "RETRY_DELAYS_S", (0.0, 0.0))
    fake = _FakeServer()
    async with serve(fake.handle, "127.0.0.1", 0, process_request=fake.process_request) as listener:
        fake.url = f"http://127.0.0.1:{listener.sockets[0].getsockname()[1]}"
        yield fake


@contextlib.asynccontextmanager
async def _running(
    server: _FakeServer, agent: Agent | None = None, **model: Any
) -> AsyncIterator[_Call]:
    call = _Call(server, agent or Agent(instructions="Be brief."), **model)
    await call.session.start(call.agent)
    try:
        yield call
    finally:
        await call.session.aclose()


async def test_realtime_whole_call_with_greeting_reply_interruption_and_clean_end(
    server: _FakeServer,
) -> None:
    async with _running(server, greeting="Hello.", voice="female") as call:
        await _until(lambda: server.socket)
        assert server.headers["Authorization"] == "Bearer tk_test"
        assert server.messages[0] == {
            "type": "session.start",
            "system_prompt": "Be brief.",
            "voice_preset": "female",
            "greeting": "Hello.",
        }
        await server.speak("Hello.")
        await server.end_reply()
        await _until(lambda: call.spoken() == [("assistant", "Hello.", False)])

        call.microphone.frames.put_nowait(rtc.AudioFrame(b"\x01\x00" * 1200, 24000, 1, 1200))
        call.microphone.frames.put_nowait(rtc.AudioFrame(b"\x01\x00" * 1200, 24000, 1, 1200))
        await _until(lambda: len(server.audio) > 1600)

        await server.caller_says("What can you do?")
        for _ in range(20):  # 1.6 s of speech, so that it is still playing when the caller cuts in.
            await server.speak("word ", level=2)
        await _until(lambda: 2 in call.speaker.levels)
        before = call.speaker.cleared
        await server.send("agent.speech.pause", reason="barge_in")
        await _until(lambda: call.speaker.cleared > before, timeout=0.5)

        await server.caller_says("Stop please.")
        await server.speak("Of course.", level=3)
        await server.end_reply()
        await _until(lambda: len(call.spoken()) == 5)
        assert [(role, interrupted) for role, _, interrupted in call.spoken()] == [
            ("assistant", False),
            ("user", False),
            ("assistant", True),
            ("user", False),
            ("assistant", False),
        ]
        assert call.spoken()[3:] == [
            ("user", "Stop please.", False),
            ("assistant", "Of course.", False),
        ]
    assert server.messages[-1] == {"type": "end"}
    assert call.errors == []


class _OrderAgent(Agent):
    def __init__(self, delay: float = 0.0) -> None:
        super().__init__(instructions="Be brief.")
        self.delay = delay
        self.seen: list[str] = []

    @function_tool
    async def find_order(self, context: RunContext, order_id: str) -> str:
        """Look up an order."""
        self.seen.append(order_id)
        await asyncio.sleep(self.delay)
        return "shipped"


@pytest.mark.parametrize("delay", [0.0, 0.2])
async def test_realtime_tool_result_is_sent_once_and_the_reply_continues(
    server: _FakeServer, delay: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(realtime, "TOOL_GAP_S", 0.05)
    agent = _OrderAgent(delay)
    async with _running(server, agent) as call:
        await _until(lambda: server.socket)
        assert [tool["function"]["name"] for tool in server.messages[0]["tools"]] == ["find_order"]
        await server.caller_says("Where is order seven?")
        await server.speak("Let me check.")
        await server.send(
            "agent.tool_call", call_id="c1", name="find_order", arguments={"order_id": "7"}
        )
        await _until(lambda: server.received("tool.result"))
        await server.speak("It has shipped.", level=2)
        await server.end_reply()
        await _until(lambda: any("It has shipped." in text for _, text, _ in call.spoken()))
        assert agent.seen == ["7"]
        assert server.received("tool.result") == [
            {"type": "tool.result", "call_id": "c1", "content": "shipped"}
        ]
        assert call.outputs() == ["shipped"]
        assert call.speaker.levels == [1, 2]
        assert server.received("user.text") == []


async def test_realtime_pause_in_speech_after_a_tool_does_not_split_the_reply(
    server: _FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(realtime, "TOOL_GAP_S", 0.05)
    async with _running(server, _OrderAgent()) as call:
        await _until(lambda: server.socket)
        await server.caller_says("Where is order seven?")
        await server.send(
            "agent.tool_call", call_id="c1", name="find_order", arguments={"order_id": "7"}
        )
        await _until(lambda: server.received("tool.result"))
        await server.speak("It has")
        await asyncio.sleep(realtime.TOOL_GAP_S + 0.05)
        await server.speak(" shipped.")
        await server.end_reply()
        await _until(lambda: len(call.spoken()) == 2)
        assert call.spoken()[1] == ("assistant", "It has shipped.", False)


async def test_realtime_interrupting_a_tool_call_still_answers_it(server: _FakeServer) -> None:
    agent = _OrderAgent(0.15)
    async with _running(server, agent) as call:
        await _until(lambda: server.socket)
        await server.caller_says("Where is order seven?")
        await server.speak("Let me check.")
        await server.send(
            "agent.tool_call", call_id="c1", name="find_order", arguments={"order_id": "7"}
        )
        await _until(lambda: agent.seen)
        await server.send("agent.speech.pause", reason="barge_in")
        await server.caller_says("Never mind.")
        await server.speak("All right.", level=2)
        await server.end_reply()
        await _until(lambda: server.received("tool.result"))
        await _until(lambda: any(text == "All right." for _, text, _ in call.spoken()))
        assert len(server.received("tool.result")) == 1


async def test_realtime_handoff_starts_a_new_call_that_carries_the_conversation(
    server: _FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(realtime, "TOOL_GAP_S", 0.05)

    class Billing(Agent):
        def __init__(self, chat_ctx: llm.ChatContext) -> None:
            super().__init__(instructions="You do billing.", chat_ctx=chat_ctx)

    class Reception(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="You greet people.")

        @function_tool
        async def to_billing(self, context: RunContext) -> Agent:
            """Pass the caller to billing."""
            return Billing(self.chat_ctx.copy(exclude_instructions=True))

    async with _running(server, Reception(), greeting="Hello."):
        await _until(lambda: server.socket)
        await server.caller_says("I have a billing question.")
        await server.send("agent.tool_call", call_id="c1", name="to_billing", arguments={})
        await _until(lambda: len(server.received("session.start")) == 2)
        start = server.received("session.start")[1]
        assert start["system_prompt"].startswith("You do billing.")
        assert "Caller: I have a billing question." in start["system_prompt"]
        assert "greeting" not in start


async def test_realtime_generate_reply_and_typed_input(server: _FakeServer) -> None:
    async with _running(server) as call:
        await _until(lambda: server.socket)
        handle = call.session.generate_reply(instructions="Say hello.")
        await _until(lambda: server.received("user.text"))
        assert "Say hello." in server.received("user.text")[0]["delta"]
        await server.speak("Hello.")
        await server.end_reply()
        await asyncio.wait_for(handle.wait_for_playout(), 5)
        assert call.spoken() == [("assistant", "Hello.", False)]

        call.session.generate_reply(user_input="What time is it?")
        await _until(lambda: len(server.received("user.text")) == 2)
        assert server.received("user.text")[1]["delta"] == "What time is it?"
        await server.speak("Noon.", level=2)
        await server.end_reply()
        await _until(lambda: len(call.spoken()) == 3)
        assert call.spoken()[1:] == [
            ("user", "What time is it?", False),
            ("assistant", "Noon.", False),
        ]


async def test_realtime_interruption_from_application_drops_rest_of_reply(
    server: _FakeServer,
) -> None:
    async with _running(server) as call:
        await _until(lambda: server.socket)
        await server.speak("One.", level=1)
        await _until(lambda: call.speaker.levels == [1])
        await call.session.interrupt()
        await server.speak("Two.", level=2)
        await server.send("agent.tool_call", call_id="c1", name="find_order", arguments={})
        await _until(lambda: server.received("tool.cancel"))

        # The server stops the old reply when it gets the new request. That is not the caller speaking.
        handle = call.session.generate_reply(instructions="Start over.")
        await _until(lambda: server.received("user.text"))
        await server.send("agent.speech.pause", reason="barge_in")
        await server.speak("Three.", level=3)
        await server.end_reply()
        await asyncio.wait_for(handle.wait_for_playout(), 5)
        assert not handle.interrupted
        assert call.speaker.levels == [1, 3]


async def test_realtime_cancelled_request_is_not_spoken(server: _FakeServer) -> None:
    async with _running(server) as call:
        await _until(lambda: server.socket)
        call.session.generate_reply(instructions="Say one.")
        await _until(lambda: server.received("user.text"))
        await call.session.interrupt()
        await server.speak("One.", level=1)
        await server.end_reply()
        await server.caller_says("Hello?")
        await server.speak("Two.", level=2)
        await server.end_reply()
        await _until(lambda: len(call.spoken()) == 2)
        assert call.speaker.levels == [2]


async def test_realtime_quiet_call_is_kept_open(
    server: _FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(realtime, "PING_AFTER_S", 0.05)
    async with _running(server):
        await _until(lambda: len(server.received("ping")) >= 2)


async def test_realtime_busy_server_is_retried(server: _FakeServer) -> None:
    server.refusals = ["backend_unavailable"] * 2
    async with _running(server) as call:
        await _until(lambda: server.socket)
        assert server.attempts == 3
    assert call.errors == []


async def test_realtime_refusal_gives_the_reason_and_is_not_retried(server: _FakeServer) -> None:
    server.refusals = ["not_available"]
    async with _running(server) as call:
        await _until(lambda: call.errors)
    assert server.attempts == 1
    assert "Reason for not_available." in [str(error.error) for error in call.errors][0]


async def test_realtime_refused_call_ends_the_session(server: _FakeServer) -> None:
    server.reject_status = 403
    async with _running(server) as call:
        await _until(lambda: call.errors)
    assert server.attempts == 1
    [error] = call.errors
    assert error.recoverable is False
    assert "HTTP 403" in str(error.error)
    assert "tk_test" not in str(error.error)


async def test_realtime_lost_connection_ends_the_session(server: _FakeServer) -> None:
    async with _running(server) as call:
        await _until(lambda: server.socket)
        await server.speak("One moment")
        await _until(lambda: call.speaker.levels)
        assert server.socket
        await server.socket.close(1011)
        await _until(lambda: call.errors)
    assert [error.recoverable for error in call.errors] == [False]


def test_realtime_long_history_keeps_its_latest_part() -> None:
    prompt = realtime.build_prompt(
        "Be brief.", ["Caller: " + "old " * 10_000, "Agent: the latest words"]
    )
    assert len(prompt) == realtime.MAX_PROMPT_CHARS
    assert prompt.startswith("Be brief.")
    assert prompt.endswith("the latest words")


async def test_realtime_messages_keep_connection_alive_without_pongs(
    server: _FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(realtime, "LIVENESS_TIMEOUT_S", 0.18)
    connect_kwargs: list[dict[str, Any]] = []
    real_connect = realtime.connect
    ping_calls = 0

    async def patched_connect(*args: Any, **kwargs: Any) -> Any:
        connect_kwargs.append(dict(kwargs))
        ws = await real_connect(*args, **kwargs)

        async def ignored_ping(*_pargs: Any, **_pkwargs: Any) -> asyncio.Future[float]:
            nonlocal ping_calls
            ping_calls += 1
            return asyncio.get_running_loop().create_future()

        monkeypatch.setattr(ws, "ping", ignored_ping)
        return ws

    monkeypatch.setattr(realtime, "connect", patched_connect)

    async with _running(server) as call:
        await _until(lambda: server.socket)
        # No pong ever resolves. Each server message arrives after the idle probe (0.06 s)
        # but before LIVENESS_TIMEOUT_S (0.18 s), keeping the call alive past the original deadline.
        for word in ("one", "two", "three"):
            await asyncio.sleep(0.09)
            await server.send("user.text.delta", delta=word)
        assert call.errors == []

    assert connect_kwargs
    assert connect_kwargs[0].get("ping_interval") is None
    assert connect_kwargs[0].get("ping_timeout") is None
    assert ping_calls >= 2


async def test_realtime_silent_dead_connection_times_out(
    server: _FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(realtime, "LIVENESS_TIMEOUT_S", 0.12)
    real_connect = realtime.connect
    ping_calls = 0

    async def patched_connect(*args: Any, **kwargs: Any) -> Any:
        ws = await real_connect(*args, **kwargs)

        async def ignored_ping(*_pargs: Any, **_pkwargs: Any) -> asyncio.Future[float]:
            nonlocal ping_calls
            ping_calls += 1
            return asyncio.get_running_loop().create_future()

        monkeypatch.setattr(ws, "ping", ignored_ping)
        return ws

    monkeypatch.setattr(realtime, "connect", patched_connect)

    async with _running(server) as call:
        await _until(lambda: server.socket)
        await _until(lambda: call.errors)

    assert ping_calls >= 1
    assert [error.recoverable for error in call.errors] == [False]
    assert "No messages received" in str(call.errors[0].error)
