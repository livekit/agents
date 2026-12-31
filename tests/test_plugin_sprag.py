from __future__ import annotations

import asyncio
import base64
import functools
import json
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any, TypeVar
from unittest.mock import Mock
from urllib.parse import parse_qsl, urlsplit

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit import rtc
from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    tokenize,
)
from livekit.agents.metrics import TTSMetrics
from livekit.agents.utils import http_context
from livekit.plugins.sprag import LLM, STT, TTS, __version__, tts as sprag_tts

pytestmark = pytest.mark.unit

ATTRIBUTION = f"livekit-agents/{__version__}"
NO_RETRY = APIConnectOptions(max_retry=0, timeout=5)
ONE_RETRY = APIConnectOptions(max_retry=1, retry_interval=0, timeout=5)
PCM = b"\x01\x00" * 2400  # 0.1 s of 24 kHz audio

F = TypeVar("F", bound=Callable[..., Awaitable[Any]])


def bounded(fn: F) -> F:
    """Fail a test that hangs, such as one waiting on a socket that was never closed."""

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        return await asyncio.wait_for(fn(*args, **kwargs), timeout=10)

    return wrapper  # type: ignore[return-value]


async def _until(condition: Callable[[], bool]) -> None:
    while not condition():
        await asyncio.sleep(0.01)


@pytest.fixture(autouse=True)
def _api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPRAG_API_KEY", "test-key")


@pytest.fixture
async def http() -> AsyncIterator[aiohttp.ClientSession]:
    async with aiohttp.ClientSession() as session:
        yield session


async def _serve(routes: dict[str, Any]) -> TestServer:
    app = web.Application()
    for path, handler in routes.items():
        app.router.add_route("*", path, handler)
    test_server = TestServer(app)
    await test_server.start_server()
    return test_server


@pytest.mark.parametrize("cls", [LLM, STT, TTS])
def test_missing_api_key_raises(cls: type, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPRAG_API_KEY", raising=False)
    with pytest.raises(ValueError, match="SPRAG_API_KEY"):
        cls()


@pytest.mark.parametrize(
    ("base_url", "ws_url"),
    [
        ("https://api.sprag.ai/v1", "wss://api.sprag.ai/v1"),
        ("https://api.sprag.ai/v1/", "wss://api.sprag.ai/v1"),
        ("http://localhost:8080/v1", "ws://localhost:8080/v1"),
    ],
)
def test_tts_derives_the_websocket_url(base_url: str, ws_url: str) -> None:
    assert TTS(base_url=base_url)._ws_url == ws_url


# -- LLM and STT --------------------------------------------------------------------------


@bounded
async def test_llm_sends_the_model_key_and_attribution() -> None:
    requests: list[tuple[web.Request, dict[str, Any]]] = []

    async def completions(request: web.Request) -> web.StreamResponse:
        requests.append((request, await request.json()))
        chunk = {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "symphony",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}}],
        }
        body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
        return web.Response(text=body, content_type="text/event-stream")

    from livekit.agents import llm as lk_llm

    test_server = await _serve({"/v1/chat/completions": completions})
    llm = LLM(base_url=str(test_server.make_url("/v1")))
    try:
        ctx = lk_llm.ChatContext.empty()
        ctx.add_message(role="user", content="Hello")
        text = ""
        async with llm.chat(chat_ctx=ctx) as stream:
            async for chunk in stream:
                if chunk.delta and chunk.delta.content:
                    text += chunk.delta.content
    finally:
        await llm.aclose()
        await test_server.close()

    assert text == "hi"
    request, body = requests[0]
    assert request.headers["Authorization"] == "Bearer test-key"
    assert request.headers["X-Sprag-Integration"] == ATTRIBUTION
    assert body["model"] == "symphony"
    assert llm.provider == "Sprag"


@bounded
async def test_stt_rest_sends_the_model_without_a_language() -> None:
    requests: list[tuple[web.Request, dict[str, Any]]] = []

    async def transcriptions(request: web.Request) -> web.Response:
        form = await request.post()
        requests.append((request, {k: v for k, v in form.items() if k != "file"}))
        return web.json_response({"text": "hello there"})

    test_server = await _serve({"/v1/audio/transcriptions": transcriptions})
    stt = STT(use_realtime=False, base_url=str(test_server.make_url("/v1")))
    try:
        frame = rtc.AudioFrame(
            data=PCM, sample_rate=24000, num_channels=1, samples_per_channel=2400
        )
        event = await stt.recognize(frame)
    finally:
        await stt.aclose()
        await test_server.close()

    assert event.alternatives[0].text == "hello there"
    request, form = requests[0]
    assert request.headers["Authorization"] == "Bearer test-key"
    assert request.headers["X-Sprag-Integration"] == ATTRIBUTION
    assert form["model"] == "rhythm"
    assert "language" not in form
    assert "languages" not in form


@bounded
async def test_stt_realtime_opens_a_transcription_session() -> None:
    handshakes: list[web.Request] = []
    first_event: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()

    async def realtime(request: web.Request) -> web.WebSocketResponse:
        handshakes.append(request)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for msg in ws:
            if not first_event.done():
                first_event.set_result(json.loads(msg.data))
        return ws

    test_server = await _serve({"/v1/audio/transcriptions": realtime})
    async with http_context.open():
        stt = STT(
            base_url=str(test_server.make_url("/v1")),
            turn_detection={"silence_duration_ms": 200},
        )
        stream = stt.stream()
        try:
            silence = b"\x00\x00" * 480
            stream.push_frame(
                rtc.AudioFrame(
                    data=silence, sample_rate=24000, num_channels=1, samples_per_channel=480
                )
            )
            update = await asyncio.wait_for(first_event, timeout=5)
        finally:
            await stream.aclose()
            await stt.aclose()
            await test_server.close()

    request = handshakes[0]
    assert request.query["model"] == "rhythm"
    assert request.headers["Authorization"] == "Bearer test-key"
    assert request.headers["X-Sprag-Integration"] == ATTRIBUTION
    assert update["type"] == "session.update"
    session = update["session"]
    assert session["type"] == "transcription"
    assert session["audio"]["input"]["transcription"] == {"model": "rhythm"}
    turn_detection = session["audio"]["input"]["turn_detection"]
    assert turn_detection["type"] == "server_vad"
    assert turn_detection["silence_duration_ms"] == 200


@bounded
async def test_stt_rest_sends_the_language() -> None:
    forms: list[dict[str, Any]] = []

    async def transcriptions(request: web.Request) -> web.Response:
        form = await request.post()
        forms.append({k: v for k, v in form.items() if k != "file"})
        return web.json_response({"text": "hola"})

    test_server = await _serve({"/v1/audio/transcriptions": transcriptions})
    stt = STT(language="es", use_realtime=False, base_url=str(test_server.make_url("/v1")))
    try:
        frame = rtc.AudioFrame(
            data=PCM, sample_rate=24000, num_channels=1, samples_per_channel=2400
        )
        await stt.recognize(frame)
    finally:
        await stt.aclose()
        await test_server.close()

    assert forms[0]["language"] == "es"


@bounded
async def test_stt_realtime_sends_the_language() -> None:
    first_event: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()

    async def realtime(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for msg in ws:
            if not first_event.done():
                first_event.set_result(json.loads(msg.data))
        return ws

    test_server = await _serve({"/v1/audio/transcriptions": realtime})
    async with http_context.open():
        stt = STT(language="es", base_url=str(test_server.make_url("/v1")))
        stream = stt.stream()
        try:
            silence = b"\x00\x00" * 480
            stream.push_frame(
                rtc.AudioFrame(
                    data=silence, sample_rate=24000, num_channels=1, samples_per_channel=480
                )
            )
            update = await asyncio.wait_for(first_event, timeout=5)
        finally:
            await stream.aclose()
            await stt.aclose()
            await test_server.close()

    transcription = update["session"]["audio"]["input"]["transcription"]
    assert transcription == {"model": "rhythm", "language": "es"}


@bounded
@pytest.mark.parametrize(("status", "attempts"), [(403, 1), (503, 2)])
async def test_stt_rejected_handshake_keeps_the_key_out_of_the_error(
    status: int, attempts: int
) -> None:
    handshakes = 0

    async def reject(request: web.Request) -> web.Response:
        nonlocal handshakes
        handshakes += 1
        return web.Response(status=status, text="refused")

    test_server = await _serve({"/v1/audio/transcriptions": reject})
    async with http_context.open():
        stt = STT(base_url=str(test_server.make_url("/v1")))
        stream = stt.stream(conn_options=ONE_RETRY)
        try:
            silence = b"\x00\x00" * 480
            stream.push_frame(
                rtc.AudioFrame(
                    data=silence, sample_rate=24000, num_channels=1, samples_per_channel=480
                )
            )
            stream.end_input()
            with pytest.raises(APIError) as streamed:
                async for _ in stream:
                    pass
            streamed_handshakes = handshakes
            # the stream re-raises inside the framework's own handlers, which replaces the
            # exception's context, so the connect step is checked where the error is built
            with pytest.raises(APIStatusError) as connected:
                await stt._connect_ws(timeout=5)
        finally:
            await stream.aclose()
            await stt.aclose()
            await test_server.close()

    assert streamed_handshakes == attempts
    assert connected.value.status_code == status
    assert not _holds(streamed.value, "test-key")
    assert not _holds(connected.value, "test-key")


# -- TTS against a fake speech session ---------------------------------------------------


class _SpeechServer:
    """Serves Sprag's streaming speech socket: responses queue and are spoken in order.

    ``script`` maps a response's index, counted across connections, to a behaviour:
    ``ok`` (the default), ``error:<code>`` (refused as it is asked for, or once the
    response ahead of it has begun to play), ``failed:<code>``,
    ``close:<code>``, ``cut:<code>`` (one audio delta, then the socket closes with the code),
    ``opened:<code>`` (``response.created``, then the socket closes with the code),
    ``stall`` (no reply), ``hang`` (one audio delta, then nothing), or
    ``slow`` (a pause mid-response), ``stale`` or ``stale:failed`` (a whole response
    tagged for another segment, then the requested one), or ``untagged`` (the response
    without its metadata).
    """

    BEHAVIOURS = {
        "ok",
        "error",
        "failed",
        "close",
        "cut",
        "opened",
        "stall",
        "hang",
        "slow",
        "stale",
        "untagged",
    }

    def __init__(
        self,
        *,
        reject_voice: bool = False,
        script: dict[int, str] | None = None,
        setup_failures: dict[int, str] | None = None,
    ):
        self.reject_voice = reject_voice
        self.script = script or {}
        self.setup_failures = setup_failures or {}
        self.connections: list[dict[str, str]] = []
        self.received: list[dict[str, Any]] = []
        self.spoken: list[tuple[int, str]] = []
        self.metadata: list[dict[str, str]] = []
        self.asked = 0
        self.asked_behind_another = 0
        self.closed_count = 0
        self.closed = asyncio.Event()
        self.first_audio = asyncio.Event()

    async def handle(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await self.serve(ws, request.query, request.headers)
        return ws

    async def serve(self, ws: Any, query: Mapping[str, str], headers: Mapping[str, str]) -> None:
        index = len(self.connections)
        self.connections.append(
            {
                "model": query.get("model", ""),
                "authorization": headers.get("Authorization", ""),
                "attribution": headers.get("X-Sprag-Integration", ""),
            }
        )
        await ws.send_json({"type": "session.created", "session": {}})
        pending: list[str] = []
        waiting: asyncio.Queue[tuple[str, str, dict[str, str]]] = asyncio.Queue()
        speaking = False

        async def speak_in_order() -> None:
            nonlocal speaking
            while True:
                behaviour, text, metadata = await waiting.get()
                self.spoken.append((index, text))
                self.metadata.append(metadata)
                speaking = True
                await self._respond(ws, behaviour, text, metadata)
                speaking = False

        speaker = asyncio.create_task(speak_in_order())
        async for msg in ws:
            event = json.loads(msg.data)
            self.received.append(event)
            if event["type"] == "session.update":
                if self.reject_voice:
                    error = {"code": "unknown_voice", "message": "unknown voice 'nobody'"}
                    await ws.send_json({"type": "error", "error": error})
                elif code := self.setup_failures.get(index):
                    if code == "stall":
                        continue
                    await ws.send_json({"type": "error", "error": {"code": code, "message": code}})
                else:
                    await ws.send_json({"type": "session.updated", "session": event["session"]})
            elif event["type"] == "conversation.item.create":
                item = event["item"]
                parts = item.get("content") or []
                if item.get("type") != "message" or not all(
                    p.get("type") in ("input_text", "text") for p in parts
                ):
                    error = {"code": "unsupported_item", "message": "a speech session accepts text"}
                    await ws.send_json({"type": "error", "error": error})
                    continue
                pending.append("".join(p["text"] for p in parts))
                await ws.send_json({"type": "conversation.item.added", "item": {"id": "item_1"}})
                await ws.send_json({"type": "conversation.item.done", "item": {"id": "item_1"}})
            elif event["type"] == "response.create":
                behaviour = self.script.get(self.asked, "ok")
                self.asked += 1
                kind, _, code = behaviour.partition(":")
                if kind == "error":
                    if speaking or not waiting.empty():
                        await self.first_audio.wait()
                    self.spoken.append((index, "".join(pending)))
                    await ws.send_json({"type": "error", "error": {"code": code, "message": code}})
                    continue
                metadata = (event.get("response") or {}).get("metadata") or {}
                if speaking or not waiting.empty():
                    self.asked_behind_another += 1
                waiting.put_nowait((behaviour, "".join(pending), metadata))
                pending.clear()
        speaker.cancel()
        self.closed_count += 1
        self.closed.set()

    async def _respond(self, ws: Any, behaviour: str, text: str, metadata: dict[str, str]) -> None:
        kind, _, arg = behaviour.partition(":")
        assert kind in self.BEHAVIOURS, f"unknown behaviour {behaviour!r}"
        if kind == "close":
            await ws.close(code=int(arg))
            return
        if kind == "stall":
            await asyncio.Event().wait()
        if kind == "stale":
            stale = "failed:backend_error" if arg == "failed" else "ok"
            await self._respond(ws, stale, "stale", {"segment_id": "another"})
        if kind == "untagged":
            metadata = {}
        response = {"id": "resp_1", "metadata": metadata}
        await ws.send_json({"type": "response.created", "response": response})
        if kind == "opened":
            await ws.close(code=int(arg))
            return
        await ws.send_json({"type": "response.output_item.added", "item": {"id": "item_2"}})
        await ws.send_json({"type": "response.content_part.added", "part": {"type": "audio"}})
        await ws.send_json({"type": "response.output_audio_transcript.delta", "delta": text})
        if kind == "failed":
            details = {"type": "failed", "error": {"type": "server_error", "code": arg}}
            failed = {**response, "status": "failed", "status_details": details}
            await ws.send_json({"type": "response.done", "response": failed})
            return
        halves = (PCM[: len(PCM) // 2], PCM[len(PCM) // 2 :])
        for i, half in enumerate(halves):
            delta = base64.b64encode(half).decode()
            await ws.send_json({"type": "response.output_audio.delta", "delta": delta})
            self.first_audio.set()
            if kind == "cut":
                await ws.close(code=int(arg))
                return
            if kind == "hang":
                await asyncio.Event().wait()
            if kind == "slow" and i == 0:
                await asyncio.sleep(0.3)
        for done in (
            "response.output_audio.done",
            "response.output_audio_transcript.done",
            "response.content_part.done",
            "response.output_item.done",
        ):
            await ws.send_json({"type": done})
        completed = {**response, "status": "completed"}
        await ws.send_json({"type": "response.done", "response": completed})

    @property
    def texts(self) -> list[str]:
        return [text for _, text in self.spoken]


_Socket = TypeVar("_Socket", bound="_MemorySocket")


class _MemorySocket:
    """One end of an in-memory WebSocket, covering what the plugin and the fake server use."""

    def __init__(self) -> None:
        self._inbox: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()
        self.peer: _MemorySocket = self
        self.close_code: int | None = None
        self.closed = False

    @classmethod
    def pair(cls: type[_Socket]) -> tuple[_Socket, _Socket]:
        client, server = cls(), cls()
        client.peer, server.peer = server, client
        return client, server

    async def send_str(self, data: str) -> None:
        if self.closed:
            raise ConnectionResetError("the socket is closed")
        self.peer._inbox.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, data, None))

    async def send_json(self, data: Any) -> None:
        await self.send_str(json.dumps(data))

    async def receive(self, timeout: float | None = None) -> aiohttp.WSMessage:
        return await asyncio.wait_for(self._inbox.get(), timeout)

    async def close(self, *, code: int = 1000) -> bool:
        if self.closed:
            return False
        for end in (self, self.peer):
            end.closed = True
            end.close_code = code
        self.peer._inbox.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, code, ""))
        self._inbox.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None))
        return True

    def __aiter__(self) -> _MemorySocket:
        return self

    async def __anext__(self) -> aiohttp.WSMessage:
        msg = await self.receive()
        if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED):
            raise StopAsyncIteration
        return msg


class _MemorySession:
    """Stands in for the aiohttp session: each ws_connect opens a socket to the fake server."""

    def __init__(
        self,
        server: _SpeechServer,
        *,
        answers: bool = True,
        handshake_statuses: dict[int, int] | None = None,
    ) -> None:
        self._server = server
        self._answers = answers
        self._handshake_statuses = handshake_statuses or {}
        self.handshakes = 0
        self._serving: set[asyncio.Task[None]] = set()

    async def ws_connect(
        self, url: str, *, headers: Mapping[str, str], **kwargs: Any
    ) -> _MemorySocket:
        status = self._handshake_statuses.get(self.handshakes)
        self.handshakes += 1
        if status is not None:
            raise aiohttp.WSServerHandshakeError(
                Mock(), (), status=status, message="handshake refused"
            )
        if not self._answers:
            await asyncio.Event().wait()
        client, server = _MemorySocket.pair()
        query = dict(parse_qsl(urlsplit(url).query))
        task = asyncio.create_task(self._server.serve(server, query, headers))
        self._serving.add(task)
        task.add_done_callback(self._serving.discard)
        return client

    async def aclose(self) -> None:
        tasks = list(self._serving)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.fixture
async def speech() -> AsyncIterator[Callable[..., tuple[_SpeechServer, Any]]]:
    sessions: list[_MemorySession] = []

    def start(
        *, answers: bool = True, handshake_statuses: dict[int, int] | None = None, **kwargs: Any
    ) -> tuple[_SpeechServer, Any]:
        server = _SpeechServer(**kwargs)
        sessions.append(
            _MemorySession(server, answers=answers, handshake_statuses=handshake_statuses)
        )
        return server, sessions[-1]

    yield start
    for session in sessions:
        await session.aclose()


class _PingableSocket(_MemorySocket):
    """Handles a pong the way aiohttp does: receive() sees it only when autoping is off."""

    autoping = True

    async def ping(self, message: bytes = b"") -> None:
        if not self.autoping:
            self._inbox.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.PONG, message, None))

    async def pong(self, message: bytes = b"") -> None:
        pass


class _SilentTranscription:
    """A transcription session that hears only silence, so it never sends an event."""

    def __init__(self) -> None:
        self.autoping: list[bool] = []

    async def ws_connect(self, url: str, *, autoping: bool = True, **kwargs: Any) -> _MemorySocket:
        self.autoping.append(autoping)
        client, _ = _PingableSocket.pair()
        client.autoping = autoping
        return client


@pytest.mark.virtual_time
@bounded
async def test_stt_realtime_stream_outlasts_server_silence(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _SilentTranscription()
    stt = STT()
    monkeypatch.setattr(stt, "_ensure_session", lambda: session)
    stream = stt.stream(conn_options=APIConnectOptions(max_retry=0, liveness_timeout=1.0))

    async def drain() -> None:
        async for _ in stream:
            pass

    reader = asyncio.create_task(drain())
    try:
        silence = b"\x00\x00" * 480
        for _ in range(150):
            if reader.done():
                reader.result()
            stream.push_frame(
                rtc.AudioFrame(
                    data=silence, sample_rate=24000, num_channels=1, samples_per_channel=480
                )
            )
            await asyncio.sleep(0.02)
        assert not reader.done()
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
        await stream.aclose()
        await stt.aclose()

    assert session.autoping == [False]


async def _speak(tts: TTS, *chunks: str, conn_options: APIConnectOptions = NO_RETRY) -> float:
    stream = tts.stream(conn_options=conn_options)
    for chunk in chunks:
        stream.push_text(chunk)
    stream.flush()
    stream.end_input()
    duration = 0.0
    try:
        async for audio in stream:
            duration += audio.frame.duration
    finally:
        await stream.aclose()
    return duration


@pytest.mark.skipif(sys.version_info < (3, 12), reason="eager tasks require Python 3.12+")
@pytest.mark.virtual_time
@bounded
async def test_tts_stream_supports_eager_tasks(speech: Any) -> None:
    server, session = speech()
    tts = TTS(http_session=session)
    loop = asyncio.get_running_loop()
    factory = loop.get_task_factory()
    loop.set_task_factory(asyncio.eager_task_factory)
    try:
        assert await _speak(tts, "Hello there.") == pytest.approx(0.1, abs=0.01)
    finally:
        loop.set_task_factory(factory)
        await tts.aclose()

    assert server.texts == ["Hello there."]


@pytest.mark.virtual_time
@bounded
async def test_tts_streams_one_response_per_sentence(speech: Any) -> None:
    server, session = speech()
    tts = TTS(http_session=session)
    try:
        duration = await _speak(
            tts, "It is lovely to meet you today. ", "How has your ", "week been going so far?"
        )
    finally:
        await tts.aclose()

    assert server.texts == [
        "It is lovely to meet you today.",
        "How has your week been going so far?",
    ]
    assert duration == pytest.approx(0.2, abs=0.01)


@bounded
async def test_tts_connects_with_the_key_attribution_and_voice(
    http: aiohttp.ClientSession,
) -> None:
    server = _SpeechServer()
    test_server = await _serve({"/v1/audio/speech": server.handle})
    tts = TTS(base_url=str(test_server.make_url("/v1")), voice="serena", http_session=http)
    try:
        await _speak(tts, "Hello there.")
    finally:
        await tts.aclose()
        await test_server.close()

    assert server.connections == [
        {"model": "chorus", "authorization": "Bearer test-key", "attribution": ATTRIBUTION}
    ]
    assert server.received[0]["session"]["audio"]["output"]["voice"] == "serena"


@pytest.mark.virtual_time
@bounded
async def test_tts_declares_its_sample_rate(speech: Any) -> None:
    server, session = speech()
    tts = TTS(sample_rate=16000, http_session=session)
    try:
        duration = await _speak(tts, "Hello there.")
    finally:
        await tts.aclose()

    output = server.received[0]["session"]["audio"]["output"]
    assert output["format"] == {"type": "audio/pcm", "rate": 16000}
    # the fake sends 2400 samples, which last 0.15 s at 16 kHz
    assert duration == pytest.approx(0.15, abs=0.01)


@pytest.mark.virtual_time
@bounded
async def test_tts_sends_each_sentence_without_waiting_for_the_last(speech: Any) -> None:
    server, session = speech(script={0: "slow"})
    tts = TTS(http_session=session)
    try:
        duration = await _speak(tts, "The first sentence is slow. ", "The second one waits.")
    finally:
        await tts.aclose()

    assert server.asked_behind_another == 1
    assert server.texts == ["The first sentence is slow.", "The second one waits."]
    assert duration == pytest.approx(0.2, abs=0.01)
    assert len({m["segment_id"] for m in server.metadata}) == 1


@pytest.mark.virtual_time
@bounded
async def test_tts_ignores_audio_tagged_for_another_segment(speech: Any) -> None:
    _, session = speech(script={0: "stale"})
    tts = TTS(http_session=session)
    try:
        duration = await _speak(tts, "Only this sentence is heard.")
    finally:
        await tts.aclose()

    assert duration == pytest.approx(0.1, abs=0.01)


@pytest.mark.virtual_time
@bounded
async def test_tts_ignores_a_failure_tagged_for_another_segment(speech: Any) -> None:
    _, session = speech(script={0: "stale:failed"})
    tts = TTS(http_session=session)
    try:
        duration = await _speak(tts, "Only this sentence is heard.")
    finally:
        await tts.aclose()

    assert duration == pytest.approx(0.1, abs=0.01)


@pytest.mark.virtual_time
@bounded
async def test_tts_reports_a_response_without_a_segment_tag(speech: Any) -> None:
    server, session = speech(script={0: "untagged"})
    tts = TTS(http_session=session)
    try:
        with pytest.raises(APIStatusError, match="segment_id") as exc_info:
            await _speak(tts, "Hello there.", conn_options=ONE_RETRY)
    finally:
        await tts.aclose()

    assert not exc_info.value.retryable
    assert len(server.connections) == 1


@pytest.mark.virtual_time
@bounded
async def test_tts_fails_the_turn_when_a_queued_sentence_is_refused(speech: Any) -> None:
    server, session = speech(script={0: "slow", 1: "error:response_queue_full"})
    tts = TTS(http_session=session)
    try:
        with pytest.raises(APIStatusError, match="response_queue_full") as exc_info:
            await _speak(
                tts,
                "The first sentence is speaking. ",
                "The second is refused.",
                conn_options=ONE_RETRY,
            )
    finally:
        await tts.aclose()

    assert not exc_info.value.retryable
    assert server.first_audio.is_set()
    assert len(server.connections) == 1


@pytest.mark.virtual_time
@bounded
async def test_tts_turn_after_an_interruption_uses_a_fresh_connection(speech: Any) -> None:
    server, session = speech(script={0: "hang"})
    tts = TTS(http_session=session)
    try:
        stream = tts.stream(conn_options=NO_RETRY)
        stream.push_text("The first sentence hangs. The second is queued.")
        stream.end_input()
        await _until(lambda: server.asked == 2)
        await server.first_audio.wait()
        await stream.aclose()
        await asyncio.wait_for(server.closed.wait(), timeout=2)
        duration = await _speak(tts, "The next turn.")
    finally:
        await tts.aclose()

    assert duration == pytest.approx(0.1, abs=0.01)
    assert server.spoken[-1] == (1, "The next turn.")


@pytest.mark.virtual_time
@bounded
async def test_tts_waits_out_a_pause_between_sentences(speech: Any) -> None:
    server, session = speech()
    tts = TTS(http_session=session)
    stream = tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=0.3))
    try:
        stream.push_text("The first sentence arrives at once. ")
        stream.push_text("The second sentence ")
        await _until(lambda: server.asked == 1)
        await asyncio.sleep(0.6)
        stream.push_text("comes after a pause longer than the timeout.")
        stream.end_input()
        duration = sum([audio.frame.duration async for audio in stream])
    finally:
        await stream.aclose()
        await tts.aclose()

    assert server.asked == 2
    assert duration == pytest.approx(0.2, abs=0.01)


@pytest.mark.virtual_time
@bounded
async def test_tts_synthesize_speaks_the_whole_text(speech: Any) -> None:
    server, session = speech()
    tts = TTS(http_session=session)
    try:
        text = "This is the first sentence to speak. This is the second one."
        async with tts.synthesize(text, conn_options=NO_RETRY) as stream:
            audio = b"".join([bytes(a.frame.data) async for a in stream])
    finally:
        await tts.aclose()

    assert server.texts == ["This is the first sentence to speak.", "This is the second one."]
    # the framework closes the clip with a short silence
    assert audio.startswith(PCM * 2)
    assert not audio[len(PCM) * 2 :].strip(b"\x00")


@pytest.mark.virtual_time
@bounded
@pytest.mark.parametrize("text", ["   ", ""])
async def test_tts_blank_input_opens_no_connection(speech: Any, text: str) -> None:
    server, session = speech()
    tts = TTS(http_session=session)
    try:
        assert await _speak(tts, text) == 0.0
    finally:
        await tts.aclose()
    assert server.connections == []


class _ChunkStream(tokenize.SentenceStream):
    def push_text(self, text: str) -> None:
        self._event_ch.send_nowait(tokenize.TokenData(token=text))

    def flush(self) -> None:
        pass

    def end_input(self) -> None:
        self._do_close()

    async def aclose(self) -> None:
        self._do_close()


class _ChunkTokenizer(tokenize.SentenceTokenizer):
    """Treats each pushed chunk as a sentence, blank chunks included."""

    def tokenize(self, text: str, *, language: str | None = None) -> list[str]:
        return [text]

    def stream(self, *, language: str | None = None) -> _ChunkStream:
        return _ChunkStream()


@pytest.mark.virtual_time
@bounded
async def test_tts_skips_blank_sentences_from_a_custom_tokenizer(speech: Any) -> None:
    server, session = speech()
    tts = TTS(tokenizer=_ChunkTokenizer(), http_session=session)
    try:
        assert await _speak(tts, "  ", "\n") == 0.0
        assert server.connections == []
        duration = await _speak(tts, "  ", "Hello there.", "\t", "How are you?")
    finally:
        await tts.aclose()

    assert server.texts == ["Hello there.", "How are you?"]
    assert duration == pytest.approx(0.2, abs=0.01)


@pytest.mark.virtual_time
@bounded
async def test_tts_reuses_the_connection_across_turns(speech: Any) -> None:
    server, session = speech()
    tts = TTS(http_session=session)
    try:
        await _speak(tts, "First turn.")
        await _speak(tts, "Second turn.")
    finally:
        await tts.aclose()

    assert server.spoken == [(0, "First turn."), (0, "Second turn.")]


@pytest.mark.virtual_time
@bounded
async def test_tts_voice_change_reconnects_with_the_new_voice(speech: Any) -> None:
    server, session = speech()
    tts = TTS(voice="wade", http_session=session)
    try:
        await _speak(tts, "First turn.")
        tts.update_options(voice="wade")
        await _speak(tts, "Same voice.")
        tts.update_options(voice="serena")
        await _speak(tts, "New voice.")
    finally:
        await tts.aclose()

    assert [conn for conn, _ in server.spoken] == [0, 0, 1]
    updates = [e for e in server.received if e["type"] == "session.update"]
    assert [u["session"]["audio"]["output"]["voice"] for u in updates] == ["wade", "serena"]


@pytest.mark.virtual_time
@bounded
async def test_tts_model_change_reconnects_with_the_new_model(speech: Any) -> None:
    server, session = speech()
    tts = TTS(http_session=session)
    try:
        await _speak(tts, "First turn.")
        tts.update_options(model="chorus-next")
        await _speak(tts, "Second turn.")
    finally:
        await tts.aclose()

    assert [conn for conn, _ in server.spoken] == [0, 1]
    assert [c["model"] for c in server.connections] == ["chorus", "chorus-next"]


@pytest.mark.virtual_time
@bounded
async def test_tts_reports_connection_reuse_in_its_metrics(speech: Any) -> None:
    _, session = speech()
    tts = TTS(http_session=session)
    metrics: list[TTSMetrics] = []
    tts.on("metrics_collected", metrics.append)
    try:
        await _speak(tts, "First turn.")
        await _speak(tts, "Second turn.")
    finally:
        await tts.aclose()

    assert [m.connection_reused for m in metrics] == [False, True]
    assert metrics[0].acquire_time > 0 and metrics[1].acquire_time == 0
    assert all(m.audio_duration == pytest.approx(0.1, abs=0.01) for m in metrics)
    assert metrics[0].characters_count == len("First turn.")


@pytest.mark.virtual_time
@bounded
async def test_tts_prewarmed_connection_serves_the_first_turn(speech: Any) -> None:
    server, session = speech()
    tts = TTS(http_session=session)
    metrics: list[TTSMetrics] = []
    tts.on("metrics_collected", metrics.append)
    try:
        tts.prewarm()
        await _until(lambda: bool(server.connections))
        await asyncio.sleep(0.05)
        await _speak(tts, "Hello there.")
    finally:
        await tts.aclose()

    assert len(server.connections) == 1
    assert metrics[0].connection_reused


@pytest.mark.virtual_time
@bounded
async def test_tts_concurrent_streams_use_separate_connections(speech: Any) -> None:
    server, session = speech()
    tts = TTS(http_session=session)
    try:
        durations = await asyncio.gather(
            _speak(tts, "The first speaker."), _speak(tts, "The second speaker.")
        )
    finally:
        await tts.aclose()

    assert durations == [pytest.approx(0.1, abs=0.01)] * 2
    assert len(server.connections) == 2
    assert sorted(server.spoken) in (
        [(0, "The first speaker."), (1, "The second speaker.")],
        [(0, "The second speaker."), (1, "The first speaker.")],
    )


@pytest.mark.virtual_time
@bounded
async def test_tts_replaces_an_idle_connection(
    speech: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sprag_tts, "IDLE_SOCKET_MAX_AGE", 0.3)
    server, session = speech()
    tts = TTS(http_session=session)
    try:
        # each gap is shorter than the idle limit, though together they outlast it
        for turn in ("First turn.", "Second turn.", "Third turn."):
            await _speak(tts, turn)
            await asyncio.sleep(0.15)
        await asyncio.sleep(0.35)
        await _speak(tts, "Fourth turn.")
    finally:
        await tts.aclose()

    assert [conn for conn, _ in server.spoken] == [0, 0, 0, 1]
    await asyncio.wait_for(_until(lambda: server.closed_count == 2), timeout=2)


@pytest.mark.virtual_time
@bounded
async def test_tts_replaces_a_connection_past_its_lifetime(
    speech: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sprag_tts, "SOCKET_MAX_LIFETIME", 1.0)
    server, session = speech()
    tts = TTS(http_session=session)
    try:
        await _speak(tts, "First turn.")
        await _speak(tts, "Second turn.")
        await asyncio.sleep(1.1)
        await _speak(tts, "Third turn.")
        await asyncio.wait_for(server.closed.wait(), timeout=2)
    finally:
        await tts.aclose()

    assert [conn for conn, _ in server.spoken] == [0, 0, 1]


@pytest.mark.virtual_time
@bounded
async def test_tts_voice_change_mid_turn_applies_to_the_next_turn(speech: Any) -> None:
    server, session = speech(script={0: "slow"})
    tts = TTS(http_session=session)
    try:
        turn = asyncio.create_task(_speak(tts, "A slow first turn."))
        await server.first_audio.wait()
        tts.update_options(voice="serena")
        assert await turn == pytest.approx(0.1, abs=0.01)
        await _speak(tts, "Second turn.")
        await asyncio.wait_for(server.closed.wait(), timeout=2)
    finally:
        await tts.aclose()

    assert [conn for conn, _ in server.spoken] == [0, 1]
    updates = [e for e in server.received if e["type"] == "session.update"]
    assert updates[-1]["session"]["audio"]["output"]["voice"] == "serena"


@pytest.mark.virtual_time
@bounded
async def test_tts_reports_a_refused_voice_without_retrying(speech: Any) -> None:
    server, session = speech(reject_voice=True)
    tts = TTS(voice="nobody", http_session=session)
    try:
        with pytest.raises(APIStatusError, match="unknown voice") as exc_info:
            await _speak(tts, "Hello.", conn_options=ONE_RETRY)
        await asyncio.wait_for(server.closed.wait(), timeout=2)
    finally:
        await tts.aclose()

    assert not exc_info.value.retryable
    assert len(server.connections) == 1


def _holds(exc: BaseException, secret: str) -> bool:
    """Whether the exception, or any it chains to, holds the secret in its attributes."""
    pending: list[BaseException | None] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if secret in repr(current) or secret in repr(vars(current)):
            return True
        pending += [current.__cause__, current.__context__]
    return False


@bounded
async def test_tts_rejected_handshake_keeps_the_key_out_of_the_error(
    http: aiohttp.ClientSession,
) -> None:
    async def reject(request: web.Request) -> web.Response:
        return web.Response(status=403, text="refused")

    test_server = await _serve({"/v1/audio/speech": reject})
    tts = TTS(base_url=str(test_server.make_url("/v1")), http_session=http)
    try:
        with pytest.raises(APIStatusError) as streamed:
            await _speak(tts, "Hello.")
        # the stream re-raises inside the framework's own handlers, which replaces the
        # exception's context, so the connect step is checked where the error is built
        with pytest.raises(APIStatusError) as connected:
            await tts._connect_ws(timeout=5)
    finally:
        await tts.aclose()
        await test_server.close()

    assert streamed.value.status_code == 403
    assert not streamed.value.retryable
    assert not _holds(streamed.value, "test-key")
    assert not _holds(connected.value, "test-key")


@bounded
async def test_tts_retries_a_failed_handshake(http: aiohttp.ClientSession) -> None:
    server = _SpeechServer()
    attempts = 0

    async def flaky(request: web.Request) -> web.StreamResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return web.Response(status=503, text="rolling out")
        return await server.handle(request)

    test_server = await _serve({"/v1/audio/speech": flaky})
    tts = TTS(base_url=str(test_server.make_url("/v1")), http_session=http)
    try:
        assert await _speak(tts, "Hello there.", conn_options=ONE_RETRY) == pytest.approx(
            0.1, abs=0.01
        )
    finally:
        await tts.aclose()
        await test_server.close()

    assert attempts == 2


@pytest.mark.virtual_time
@bounded
@pytest.mark.parametrize(
    ("behaviour", "retryable"),
    [
        ("error:input_too_long", False),
        ("failed:generation_timeout", False),
        ("failed:backend_error", True),
        ("error:model_at_capacity", True),
        ("error:model_not_running", False),
        ("close:1008", False),
        ("close:1011", True),
    ],
)
async def test_tts_retries_only_transient_failures(
    speech: Any, behaviour: str, retryable: bool
) -> None:
    server, session = speech(script={0: behaviour})
    tts = TTS(http_session=session)
    try:
        if retryable:
            duration = await _speak(tts, "Hello there.", conn_options=ONE_RETRY)
            assert duration == pytest.approx(0.1, abs=0.01)
        else:
            with pytest.raises(APIStatusError) as exc_info:
                await _speak(tts, "Hello there.", conn_options=ONE_RETRY)
            assert not exc_info.value.retryable
    finally:
        await tts.aclose()

    if retryable:
        assert [conn for conn, _ in server.spoken] == [0, 1]
    else:
        assert len(server.spoken) == 1


THREE_SENTENCES = (
    "The first sentence is right here. ",
    "The second sentence follows it. ",
    "The third sentence ends the reply.",
)


def _texts_on(server: Any, connection: int) -> list[str]:
    return [text for conn, text in server.spoken if conn == connection]


@pytest.mark.virtual_time
@bounded
async def test_tts_drop_mid_sentence_resends_only_the_unspoken_sentences(speech: Any) -> None:
    server, session = speech(script={0: "cut:1011"})
    tts = TTS(http_session=session)
    try:
        duration = await _speak(tts, *THREE_SENTENCES, conn_options=ONE_RETRY)
    finally:
        await tts.aclose()

    assert _texts_on(server, 1) == [
        "The second sentence follows it.",
        "The third sentence ends the reply.",
    ]
    assert duration == pytest.approx(0.25, abs=0.01)


@pytest.mark.virtual_time
@bounded
@pytest.mark.parametrize("failure", ["handshake", "session", "timeout"])
async def test_tts_retries_failed_reconnect_with_queued_sentences(
    speech: Any, failure: str
) -> None:
    server, session = speech(
        script={0: "cut:1011"},
        handshake_statuses={1: 503} if failure == "handshake" else None,
        setup_failures={"session": {1: "backend_error"}, "timeout": {1: "stall"}}.get(failure),
    )
    tts = TTS(http_session=session)
    try:
        duration = await _speak(
            tts,
            *THREE_SENTENCES,
            conn_options=APIConnectOptions(max_retry=2, retry_interval=0, timeout=0.3),
        )
    finally:
        await tts.aclose()

    assert session.handshakes == 3
    assert _texts_on(server, len(server.connections) - 1) == [
        "The second sentence follows it.",
        "The third sentence ends the reply.",
    ]
    assert duration == pytest.approx(0.25, abs=0.01)


@pytest.mark.virtual_time
@bounded
async def test_tts_does_not_retry_a_permanent_reconnect_failure(speech: Any) -> None:
    server, session = speech(script={0: "cut:1011"}, handshake_statuses={1: 403})
    tts = TTS(http_session=session)
    try:
        with pytest.raises(APIStatusError) as exc_info:
            await _speak(
                tts, *THREE_SENTENCES, conn_options=APIConnectOptions(max_retry=2, retry_interval=0)
            )
    finally:
        await tts.aclose()

    assert exc_info.value.status_code == 403
    assert not exc_info.value.retryable
    assert session.handshakes == 2
    assert len(server.connections) == 1


@pytest.mark.virtual_time
@bounded
async def test_tts_drop_before_a_sentence_plays_resends_it(speech: Any) -> None:
    server, session = speech(script={1: "close:1011"})
    tts = TTS(http_session=session)
    try:
        duration = await _speak(tts, *THREE_SENTENCES, conn_options=ONE_RETRY)
    finally:
        await tts.aclose()

    assert _texts_on(server, 0)[0] == "The first sentence is right here."
    assert _texts_on(server, 1) == [
        "The second sentence follows it.",
        "The third sentence ends the reply.",
    ]
    assert duration == pytest.approx(0.3, abs=0.01)


@pytest.mark.virtual_time
@bounded
async def test_tts_drop_on_the_last_sentence_reports_the_failure(speech: Any) -> None:
    server, session = speech(script={0: "cut:1011"})
    tts = TTS(http_session=session)
    try:
        with pytest.raises(APIStatusError):
            await _speak(tts, "Only one sentence here.", conn_options=ONE_RETRY)
    finally:
        await tts.aclose()

    assert len(server.connections) == 1


@pytest.mark.virtual_time
@bounded
async def test_tts_drop_on_the_last_sentence_before_input_ends_reports_failure(speech: Any) -> None:
    server, session = speech(script={0: "cut:1011"})
    tts = TTS(tokenizer=_ChunkTokenizer(), http_session=session)
    stream = tts.stream(conn_options=ONE_RETRY)
    try:
        stream.push_text("Only one sentence here.")
        await anext(aiter(stream))
        await _until(lambda: server.closed_count == 1)
        stream.end_input()
        with pytest.raises(APIStatusError) as exc_info:
            async for _ in stream:
                pass
    finally:
        await stream.aclose()
        await tts.aclose()

    assert exc_info.value.status_code == 1011
    assert session.handshakes == 1


@pytest.mark.virtual_time
@bounded
async def test_tts_drop_with_a_permanent_close_code_is_not_resent(speech: Any) -> None:
    server, session = speech(script={0: "cut:1008"})
    tts = TTS(http_session=session)
    try:
        with pytest.raises(APIStatusError) as exc_info:
            await _speak(tts, *THREE_SENTENCES, conn_options=ONE_RETRY)
    finally:
        await tts.aclose()

    assert not exc_info.value.retryable
    assert len(server.connections) == 1


@pytest.mark.virtual_time
@bounded
async def test_tts_drop_stops_resending_after_max_retry(speech: Any) -> None:
    server, session = speech(script=dict.fromkeys(range(10), "cut:1011"))
    tts = TTS(http_session=session)
    try:
        with pytest.raises(APIStatusError):
            await _speak(tts, *THREE_SENTENCES, conn_options=ONE_RETRY)
    finally:
        await tts.aclose()

    assert len(server.connections) == 2


@pytest.mark.virtual_time
@bounded
async def test_tts_drop_after_a_response_opens_without_audio_resends_it(speech: Any) -> None:
    server, session = speech(script={0: "opened:1011"})
    tts = TTS(http_session=session)
    try:
        duration = await _speak(tts, *THREE_SENTENCES, conn_options=ONE_RETRY)
    finally:
        await tts.aclose()

    assert _texts_on(server, 1) == [s.strip() for s in THREE_SENTENCES]
    assert duration == pytest.approx(0.3, abs=0.01)


@pytest.mark.virtual_time
@bounded
async def test_tts_drop_while_waiting_for_text_keeps_later_sentences(speech: Any) -> None:
    server, session = speech(script={0: "cut:1011"})
    tts = TTS(http_session=session)
    stream = tts.stream(conn_options=ONE_RETRY)
    try:
        stream.push_text("The first sentence arrives at once. ")
        stream.push_text("The second ")
        await _until(lambda: server.closed_count == 1)
        stream.push_text("sentence comes after the drop.")
        stream.end_input()
        duration = sum([audio.frame.duration async for audio in stream])
    finally:
        await stream.aclose()
        await tts.aclose()

    assert _texts_on(server, 1) == ["The second sentence comes after the drop."]
    assert duration == pytest.approx(0.15, abs=0.01)


@pytest.mark.virtual_time
@bounded
async def test_tts_interruption_during_the_reconnect_wait_stops_cleanly(speech: Any) -> None:
    server, session = speech(script={0: "cut:1011", **dict.fromkeys(range(1, 10), "close:1011")})
    tts = TTS(http_session=session)
    stream = tts.stream(conn_options=APIConnectOptions(max_retry=2, retry_interval=5.0, timeout=5))
    try:
        for sentence in THREE_SENTENCES:
            stream.push_text(sentence)
        stream.flush()
        await anext(aiter(stream))
        await _until(lambda: server.closed_count == 2)
    finally:
        await stream.aclose()
    await asyncio.sleep(6.0)
    await tts.aclose()

    assert len(server.connections) == 2


@pytest.mark.virtual_time
@bounded
async def test_tts_failures_before_any_audio_do_not_multiply_retries(speech: Any) -> None:
    server, session = speech(script=dict.fromkeys(range(20), "close:1011"))
    tts = TTS(http_session=session)
    try:
        with pytest.raises(APIStatusError):
            await _speak(tts, *THREE_SENTENCES, conn_options=ONE_RETRY)
    finally:
        await tts.aclose()

    assert len(server.connections) == 2


@pytest.mark.virtual_time
@bounded
async def test_tts_framework_retry_and_reconnect_share_the_retry_limit(speech: Any) -> None:
    server, session = speech(script={0: "cut:1011"}, handshake_statuses={0: 503})
    tts = TTS(http_session=session)
    try:
        with pytest.raises(APIStatusError) as exc_info:
            await _speak(tts, *THREE_SENTENCES, conn_options=ONE_RETRY)
    finally:
        await tts.aclose()

    assert exc_info.value.status_code == 1011
    assert session.handshakes == 2
    assert len(server.connections) == 1


@pytest.mark.virtual_time
@bounded
async def test_tts_framework_retry_leaves_remaining_reconnect_attempts(speech: Any) -> None:
    server, session = speech(script={0: "cut:1011"}, handshake_statuses={0: 503})
    tts = TTS(http_session=session)
    try:
        duration = await _speak(
            tts, *THREE_SENTENCES, conn_options=APIConnectOptions(max_retry=2, retry_interval=0)
        )
    finally:
        await tts.aclose()

    assert session.handshakes == 3
    assert _texts_on(server, 1) == [s.strip() for s in THREE_SENTENCES[1:]]
    assert duration == pytest.approx(0.25, abs=0.01)


@pytest.mark.virtual_time
@bounded
async def test_tts_stall_mid_sentence_resends_the_unspoken_sentences(speech: Any) -> None:
    server, session = speech(script={0: "hang"})
    tts = TTS(http_session=session)
    try:
        duration = await _speak(
            tts,
            *THREE_SENTENCES,
            conn_options=APIConnectOptions(max_retry=1, retry_interval=0, timeout=0.3),
        )
    finally:
        await tts.aclose()

    assert _texts_on(server, 1) == [
        "The second sentence follows it.",
        "The third sentence ends the reply.",
    ]
    assert duration == pytest.approx(0.25, abs=0.01)


@pytest.mark.virtual_time
@bounded
async def test_tts_backend_failure_mid_reply_after_audio(speech: Any) -> None:
    server, session = speech(script={1: "failed:backend_error"})
    tts = TTS(http_session=session)
    try:
        with pytest.raises(APIStatusError) as exc_info:
            await _speak(tts, *THREE_SENTENCES, conn_options=ONE_RETRY)
    finally:
        await tts.aclose()

    assert exc_info.value.retryable
    assert len(server.connections) == 1


@pytest.mark.virtual_time
@bounded
async def test_tts_times_out_a_stalled_response(speech: Any) -> None:
    server, session = speech(script={0: "stall"})
    tts = TTS(http_session=session)
    try:
        with pytest.raises(APITimeoutError):
            await _speak(tts, "Hello.", conn_options=APIConnectOptions(max_retry=0, timeout=0.3))
    finally:
        await tts.aclose()


@pytest.mark.virtual_time
@bounded
async def test_tts_reports_a_handshake_that_never_answers(speech: Any) -> None:
    _, session = speech(answers=False)
    tts = TTS(http_session=session)
    try:
        with pytest.raises(APIConnectionError) as exc_info:
            await _speak(tts, "Hello.", conn_options=APIConnectOptions(max_retry=0, timeout=0.3))
    finally:
        await tts.aclose()

    assert exc_info.value.retryable


@bounded
async def test_tts_reports_an_unreachable_server(http: aiohttp.ClientSession) -> None:
    test_server = await _serve({})
    base_url = str(test_server.make_url("/v1"))
    await test_server.close()
    tts = TTS(base_url=base_url, http_session=http)
    try:
        with pytest.raises(APIConnectionError) as exc_info:
            await _speak(tts, "Hello.")
    finally:
        await tts.aclose()

    assert exc_info.value.retryable
    assert not _holds(exc_info.value, "test-key")


@pytest.mark.virtual_time
@bounded
async def test_tts_aclose_closes_idle_and_active_connections(speech: Any) -> None:
    server, session = speech(script={2: "hang"})
    tts = TTS(http_session=session)
    await asyncio.gather(_speak(tts, "The first speaker."), _speak(tts, "The second speaker."))
    stream = tts.stream(conn_options=NO_RETRY)
    stream.push_text("A sentence still being spoken.")
    stream.flush()
    await server.first_audio.wait()
    await _until(lambda: server.asked == 3)
    await tts.aclose()

    await asyncio.wait_for(_until(lambda: server.closed_count == 2), timeout=2)
