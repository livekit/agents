from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import wave
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import aiohttp
import pytest
from aiohttp import web

from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError, stt
from livekit.agents.stt import SpeechEventType
from livekit.plugins import chariot

from .stt_reconnect import wait_until

pytestmark = pytest.mark.unit

PCM = b"\x01\x00" * 441  # 10 ms at 44.1 kHz
NO_RETRY = APIConnectOptions(max_retry=0, timeout=2.0)


@dataclass
class FakeChariot:
    """A minimal Chariot API: multi-context TTS and streaming ASR WebSockets, and the HTTP
    endpoints behind `synthesize()` and `recognize()`."""

    chunks: int = 3  # audio chunks per generated segment
    pcm: bytes = PCM  # each chunk's audio
    chunk_delay: float = 0.0
    refuse: dict[str, Any] | None = None  # sent instead of the session's first message
    context_error: dict[str, Any] | None = None  # ends the next context with this error
    session_error: dict[str, Any] | None = None  # ends the whole connection on the next text
    heartbeat: float | None = None  # ping every this often; close a connection that misses one
    start_delay: float = 0.0  # delay before the first ASR session starts
    asr_drop: bool = False  # drop the first ASR connection after its first transcript
    refuse_message: dict[str, Any] | None = None  # sent once after the first audio; stays open
    refuse_commit: bool = False  # refuse the next input.commit, keeping its audio uncommitted
    expiring_after: str | None = None  # announce the session's end once, after this event
    vad_commit_bytes: int = 0  # with commit_strategy=vad, commit after this much audio
    vad_commit_lag_bytes: int = 0  # delay the first commit until this much later audio arrived
    vad_lag_events: tuple[str, ...] = ("input_audio_buffer.speech_started", "transcript.delta")
    vad_overlap_once: bool = False  # report the next utterance starting before a commit
    # (connection, announced): that connection reaches its time limit once it starts
    limit_connection: tuple[int, bool] | None = None
    hold_done: asyncio.Event | None = None  # hold the next transcript.done until this is set
    # (code, reason, with an error event first): close the next ASR connection after its audio
    close_after_audio: tuple[int, str, bool] | None = None
    connections: int = 0
    queries: list[dict[str, str]] = field(default_factory=list)
    received: list[Any] = field(default_factory=list)
    flushed: list[str] = field(default_factory=list)  # each generated segment's text
    commits: int = 0
    asr_ended: int = 0  # ASR connections that have ended, either way
    connection_audio: list[int] = field(default_factory=list)  # audio bytes per ASR connection
    uploads: list[dict[str, Any]] = field(default_factory=list)

    async def _accept(self, request: web.Request) -> web.WebSocketResponse | None:
        ws = web.WebSocketResponse(heartbeat=self.heartbeat)
        await ws.prepare(request)
        self.connections += 1
        self.queries.append(dict(request.query))
        assert request.headers["chariotai-api-key"] == "key"
        if self.refuse:
            await ws.send_json({"type": "error", **self.refuse})
            await ws.close(code=self.refuse["code"], message=self.refuse["message"].encode())
            return None
        return ws

    async def tts_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = await self._accept(request)
        if ws is None:
            return web.WebSocketResponse()
        await ws.send_json({"type": "session.ready", "sample_rate": 44100})
        buffers: dict[str, str] = {}
        tasks: dict[str, asyncio.Task[None]] = {}

        async def generate(cid: str, text: str, *, close: bool) -> None:
            if text:
                self.flushed.append(text)
                await ws.send_json({"type": "audio.start", "context_id": cid, "segment": 0})
                for _ in range(self.chunks):
                    audio = base64.b64encode(self.pcm).decode()
                    await ws.send_json({"type": "audio.chunk", "context_id": cid, "audio": audio})
                    await asyncio.sleep(self.chunk_delay)
                await ws.send_json({"type": "audio.done", "context_id": cid, "error": False})
            if close:
                await ws.send_json(
                    {"type": "context.done", "context_id": cid, "reason": "completed"}
                )

        async def run_after(previous: asyncio.Task[None] | None, coro: Any) -> None:
            if previous is not None:  # a context's segments are generated in order
                with contextlib.suppress(asyncio.CancelledError):
                    await previous
            await coro

        async for msg in ws:
            event = json.loads(msg.data)
            self.received.append(event)
            kind, cid = event["type"], event.get("context_id", "")
            if kind == "ping":
                await ws.send_json({"type": "pong"})
            elif kind == "input.text":
                if event["text"] and self.session_error:
                    error, self.session_error = self.session_error, None
                    await ws.send_json({"type": "error", **error})
                    await ws.send_json(
                        {"type": "context.done", "context_id": cid, "reason": "session_closed"}
                    )
                    await ws.close(code=4402)
                    break
                if cid not in buffers and self.context_error:
                    error, self.context_error = self.context_error, None
                    await ws.send_json(
                        {"type": "context.done", "context_id": cid, "reason": "error", **error}
                    )
                    continue
                buffers[cid] = buffers.get(cid, "") + event["text"]
            elif kind in ("input.flush", "context.close"):
                text, buffers[cid] = buffers.get(cid, ""), ""
                tasks[cid] = asyncio.create_task(
                    run_after(tasks.get(cid), generate(cid, text, close=kind == "context.close"))
                )
            elif kind == "context.cancel" and cid in buffers:
                del buffers[cid]
                if (task := tasks.pop(cid, None)) is not None:
                    task.cancel()
                await ws.send_json(
                    {"type": "context.done", "context_id": cid, "reason": "cancelled"}
                )
        for task in tasks.values():
            task.cancel()
        return ws

    async def tts_http(self, request: web.Request) -> web.StreamResponse:
        self.received.append(await request.json())
        if self.refuse:
            return web.json_response(
                {"statusCode": 402, "message": self.refuse["message"]}, status=402
            )
        resp = web.StreamResponse(headers={"Content-Type": "audio/L16", "X-inference-id": "i-1"})
        await resp.prepare(request)
        for _ in range(self.chunks):
            await resp.write(PCM)
        return resp

    async def _announce_expiry(self, ws: web.WebSocketResponse, after: str) -> None:
        if self.expiring_after == after:
            self.expiring_after = None
            await ws.send_json({"type": "session.expiring", "seconds_remaining": 60})

    async def asr_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = await self._accept(request)
        if ws is None:
            return web.WebSocketResponse()
        if self.start_delay:
            delay, self.start_delay = self.start_delay, 0.0
            await asyncio.sleep(delay)
        await ws.send_json({"type": "session.started", "session_id": "s"})
        self.connection_audio.append(0)
        connection = len(self.connection_audio) - 1
        if self.limit_connection and self.connections == self.limit_connection[0]:
            if self.limit_connection[1]:
                await ws.send_json({"type": "session.expiring", "seconds_remaining": 0})
            message = "Maximum session duration reached. Open a new session to continue."
            await ws.send_json({"type": "error", "code": 4413, "message": message})
            await ws.close(code=4413, message=b"max session duration reached")
            return ws
        bytes_per_second = int(request.query["audio_format"].removeprefix("pcm_")) * 2
        heard = 0  # audio bytes since the last commit
        committed = 0.0  # session audio clock at the last commit
        speech_pending = False
        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.BINARY:
                    self.received.append(len(msg.data))
                    self.connection_audio[connection] += len(msg.data)
                    if self.close_after_audio:
                        code, reason, with_event = self.close_after_audio
                        self.close_after_audio = None
                        if with_event:
                            await ws.send_json({"type": "error", "code": code, "message": reason})
                        await ws.close(code=code, message=reason.encode())
                        break
                    if self.refuse_message:
                        await ws.send_json({"type": "error", **self.refuse_message})
                        self.refuse_message = None
                    if heard == 0:
                        speech_pending = True
                        if request.query.get("commit_strategy") == "vad":
                            await ws.send_json(
                                {"type": "input_audio_buffer.speech_started"}
                                | {"audio_start_ms": int(committed * 1000)}
                            )
                        await ws.send_json({"type": "transcript.delta", "text": "namaste"})
                        await self._announce_expiry(ws, "transcript.delta")
                        if self.asr_drop:
                            self.asr_drop = False
                            await ws.close(code=1011, message=b"upstream lost")
                            break
                    heard += len(msg.data)
                    if self.vad_commit_bytes and heard >= (
                        self.vad_commit_bytes + self.vad_commit_lag_bytes
                    ):
                        # the server's VAD ends the utterance
                        self.commits += 1
                        lag, self.vad_commit_lag_bytes = self.vad_commit_lag_bytes, 0
                        end = committed + (heard - lag) / bytes_per_second
                        if self.vad_overlap_once:
                            # the next utterance began during the silence before this commit
                            self.vad_overlap_once = False
                            await ws.send_json(
                                {"type": "input_audio_buffer.speech_started"}
                                | {"audio_start_ms": int(end * 1000) + 100}
                            )
                        await ws.send_json(
                            {"type": "transcript.committed", "text": f"segment {self.commits}"}
                            | {"start": committed, "end": end}
                        )
                        await self._announce_expiry(ws, "transcript.committed")
                        committed, heard = end, lag
                        speech_pending = bool(lag and self.vad_lag_events)
                        if lag:
                            # speech started in the later audio, but its report arrives after
                            # the previous utterance's delayed commit
                            for kind in self.vad_lag_events:
                                await ws.send_json(
                                    {"type": kind, "audio_start_ms": int(end * 1000) + 100}
                                    if kind == "input_audio_buffer.speech_started"
                                    else {"type": kind, "text": "next turn"}
                                )
                    continue
                event = json.loads(msg.data)
                self.received.append(event)
                if event["type"] == "input.commit":
                    if self.refuse_commit:
                        self.refuse_commit = False
                        await ws.send_json(
                            {"type": "error", "message": "unknown message type: input.commit"}
                        )
                        continue
                    self.commits += 1
                    text = f"segment {self.commits}"
                    end = committed + heard / bytes_per_second
                    words = [{"text": text, "start": committed + 0.05, "end": end - 0.05}]
                    await ws.send_json(
                        {"type": "transcript.committed", "text": text, "start": committed}
                        | {"end": end, "words": words}
                    )
                    await self._announce_expiry(ws, "transcript.committed")
                    committed, heard = end, 0
                    speech_pending = False
                elif event["type"] == "input.done":
                    if self.hold_done is not None:
                        held, self.hold_done = self.hold_done, None
                        await held.wait()
                    audio_seconds = committed + heard / bytes_per_second
                    await ws.send_json(
                        {"type": "transcript.done", "text": "the tail" if speech_pending else ""}
                        | {"audio_seconds": audio_seconds}
                    )
                    await ws.close()
        finally:
            self.asr_ended += 1
        return ws

    async def asr_http(self, request: web.Request) -> web.Response:
        upload: dict[str, Any] = {}
        async for part in await request.multipart():
            if part.name == "input_audio_file":
                with wave.open(io.BytesIO(await part.read())) as wav:
                    upload["wav"] = (wav.getframerate(), wav.getnchannels(), wav.getnframes())
            else:
                upload[part.name] = await part.text()
        self.uploads.append(upload)
        words = [{"text": "namaste", "start": 0.2, "end": 0.7}]
        return web.json_response(
            {"request_id": "r-1", "text": "namaste", "duration": 1.0, "words": words}
        )


@contextlib.asynccontextmanager
async def serve(fake: FakeChariot) -> AsyncIterator[tuple[str, aiohttp.ClientSession]]:
    app = web.Application()
    app.router.add_get("/v1/tts/ws-multi", fake.tts_ws)
    app.router.add_post("/v1/tts/stream", fake.tts_http)
    app.router.add_get("/v1/asr/ws", fake.asr_ws)
    app.router.add_post("/v1/asr/transcribe", fake.asr_http)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    async with aiohttp.ClientSession() as session:
        try:
            yield f"http://127.0.0.1:{port}", session
        finally:
            await runner.cleanup()


@contextlib.asynccontextmanager
async def tts_server(fake: FakeChariot, **kwargs: Any) -> AsyncIterator[chariot.TTS]:
    async with serve(fake) as (url, session):
        tts = chariot.TTS(api_key="key", base_url=url, http_session=session, **kwargs)
        try:
            yield tts
        finally:
            await tts.aclose()


@contextlib.asynccontextmanager
async def stt_server(fake: FakeChariot, **kwargs: Any) -> AsyncIterator[chariot.STT]:
    async with serve(fake) as (url, session):
        stt = chariot.STT(api_key="key", base_url=url, http_session=session, **kwargs)
        try:
            yield stt
        finally:
            await stt.aclose()


async def _speak_frames(tts: chariot.TTS, text: str) -> list[rtc.AudioFrame]:
    stream = tts.stream(conn_options=NO_RETRY)
    stream.push_text(text)
    stream.end_input()
    async with stream:
        return [ev.frame async for ev in stream]


async def _speak(tts: chariot.TTS, text: str) -> float:
    return sum(frame.duration for frame in await _speak_frames(tts, text))


def _without_usage(events: list[stt.SpeechEvent]) -> list[stt.SpeechEvent]:
    return [ev for ev in events if ev.type != SpeechEventType.RECOGNITION_USAGE]


def _frames(ms: int, rate: int = 16000) -> list[rtc.AudioFrame]:
    samples = rate // 100
    return [rtc.AudioFrame(b"\x00\x00" * samples, rate, 1, samples) for _ in range(ms // 10)]


async def test_tts_replies_share_one_connection_and_flush_each_sentence() -> None:
    fake = FakeChariot()
    async with tts_server(fake, voice="v-1", speed=1.25) as tts:
        assert await _speak(tts, "Hello there, good to talk again. How are you doing today?") > 0
        assert await _speak(tts, "नमस्ते, आज मौसम बहुत अच्छा है। आप आज कैसे हैं, मेरे दोस्त?") > 0
    assert fake.connections == 1
    assert fake.queries[0] == {"model_type": "chariot-multilingual-v1", "idle_timeout": "300"}
    opens = [m for m in fake.received if "voice_id" in m]
    assert [(m["voice_id"], m["speed"], m["text"]) for m in opens] == [("v-1", 1.25, "")] * 2
    # every sentence is generated as soon as it is complete, including after a danda
    assert fake.flushed == [
        "Hello there, good to talk again.",
        "How are you doing today?",
        "नमस्ते, आज मौसम बहुत अच्छा है।",
        "आप आज कैसे हैं, मेरे दोस्त?",
    ]
    assert sum(m["type"] == "context.close" for m in fake.received) == 2


async def test_tts_interruption_cancels_the_reply_and_keeps_the_connection() -> None:
    fake = FakeChariot(chunks=200, chunk_delay=0.001)
    async with tts_server(fake) as tts:
        stream = tts.stream(conn_options=NO_RETRY)
        stream.push_text("A long reply that the user interrupts.")
        stream.end_input()
        await stream.__anext__()
        await stream.aclose()
        await asyncio.gather(*tts._tasks)
        fake.chunks, fake.chunk_delay, fake.pcm = 3, 0.0, b"\x02\x00" * 441
        frames = await _speak_frames(tts, "The next reply.")
    # audio the cancelled reply had already sent is dropped, not played in the next one
    samples = {s for frame in frames for s in frame.data}
    assert samples <= {0, 2}
    assert sum(frame.duration for frame in frames) == pytest.approx(0.03, abs=0.02)
    cancels = [m for m in fake.received if m["type"] == "context.cancel"]
    assert len(cancels) == 1
    assert fake.connections == 1


@pytest.mark.parametrize(
    ("error", "status"),
    [
        ({"code": "voice_unavailable", "message": "voice is not available on this model"}, 422),
        # A Free workspace's cloned voice past its trial: retrying cannot succeed.
        ({"code": "free_clone_generation_limit", "message": "Upgrade to keep generating"}, 403),
    ],
)
async def test_tts_refused_reply_keeps_the_connection(error: dict[str, Any], status: int) -> None:
    fake = FakeChariot(context_error=error)
    async with tts_server(fake) as tts:
        with pytest.raises(APIStatusError) as exc:
            await _speak(tts, "Hello there.")
        assert await _speak(tts, "Hello again.") > 0
    assert (exc.value.status_code, exc.value.retryable) == (status, False)
    assert fake.connections == 1


@pytest.mark.parametrize(
    ("refuse", "status"),
    [
        ({"code": 1008, "message": "unauthorized: missing, invalid, or expired API key"}, 401),
        ({"code": 4402, "message": "Workspace has 0 credits"}, 402),
    ],
)
async def test_tts_refused_connection_is_not_retried(refuse: dict[str, Any], status: int) -> None:
    fake = FakeChariot(refuse=refuse)
    async with tts_server(fake) as tts:
        with pytest.raises(APIStatusError) as exc:
            await _speak(tts, "Hello there.")
    assert (exc.value.status_code, exc.value.retryable) == (status, False)


@pytest.mark.virtual_time
async def test_tts_idle_connection_answers_the_server_pings() -> None:
    # the server closes a connection that misses a ping; one waiting in the pool between
    # replies must still answer, or the next reply would find it dead
    fake = FakeChariot(heartbeat=0.02)
    async with tts_server(fake) as tts:
        assert await _speak(tts, "Hello there.") > 0
        await asyncio.sleep(0.06)  # three missed pings would close it
        assert await _speak(tts, "Hello again.") > 0
    assert fake.connections == 1


async def test_tts_session_ending_error_is_reported_and_the_connection_dropped() -> None:
    error = {"code": "insufficient_credits", "message": "Workspace has 0 credits"}
    fake = FakeChariot(session_error=error)
    async with tts_server(fake) as tts:
        with pytest.raises(APIStatusError) as exc:
            await _speak(tts, "Hello there.")
        assert await _speak(tts, "Hello again.") > 0
    assert (exc.value.status_code, exc.value.retryable) == (402, False)
    assert fake.connections == 2


@pytest.mark.virtual_time
async def test_tts_keepalive_while_the_llm_is_slow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(chariot.tts, "KEEPALIVE_INTERVAL", 0.01)
    fake = FakeChariot()
    async with tts_server(fake) as tts:
        stream = tts.stream(conn_options=NO_RETRY)
        stream.push_text("Let me check that")
        await wait_until(lambda: sum(m.get("text") == "" for m in fake.received) >= 3)
        stream.push_text(" for you.")
        stream.end_input()
        async with stream:
            assert sum([ev.frame.duration async for ev in stream]) > 0
    assert fake.flushed == ["Let me check that for you."]


async def test_tts_options_reach_the_connection_and_long_sentences_are_split() -> None:
    fake = FakeChariot()
    sentence = "word " * 150  # longer than one input.text may carry
    async with tts_server(fake, enable_logging=False, optimize_streaming_latency=2) as tts:
        await _speak(tts, sentence)
    assert fake.queries[0]["enable_logging"] == "false"
    assert fake.queries[0]["optimize_streaming_latency"] == "2"
    pieces = [m["text"] for m in fake.received if m["type"] == "input.text" and m["text"]]
    assert len(pieces) == 2 and max(map(len, pieces)) <= chariot.tts.MAX_FRAGMENT_CHARS
    assert "".join(pieces) == sentence.strip()


async def test_tts_synthesize_streams_pcm_over_http() -> None:
    fake = FakeChariot(chunks=50)
    async with tts_server(fake, voice="v-1", speed=0.75) as tts:
        frame = await tts.synthesize("Hello there.", conn_options=NO_RETRY).collect()
        fake.refuse = {"message": "Workspace has 0 credits"}
        with pytest.raises(APIStatusError) as exc:
            await tts.synthesize("Hello there.", conn_options=NO_RETRY).collect()
    assert frame.duration == pytest.approx(0.5, abs=0.02)
    assert fake.received[0] == {
        "voice_id": "v-1",
        "text": "Hello there.",
        "model_type": "chariot-multilingual-v1",
        "speed": 0.75,
    }
    assert (exc.value.status_code, exc.value.message) == (402, "Workspace has 0 credits")


async def test_stt_flush_commits_and_returns_the_final_transcript() -> None:
    fake = FakeChariot()
    async with stt_server(fake, language="hi-IN") as stt:
        assert stt.capabilities.manual_flush
        stream = stt.stream(conn_options=NO_RETRY)
        events: list[stt.SpeechEvent] = []

        async def read() -> None:
            async for ev in stream:
                events.append(ev)

        reader = asyncio.create_task(read())
        for frame in _frames(250):
            stream.push_frame(frame)
        stream.flush()
        stream.flush()  # nothing new while the commit is pending: its answer covers both
        finals = lambda: [  # noqa: E731
            ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT
        ]
        await wait_until(lambda: finals() == ["segment 1"])
        stream.flush()  # nothing new and nothing pending: answered at once, without a commit
        stream.end_input()  # flushes as it closes; input.done collects that audio instead
        await reader
    assert finals() == ["segment 1", ""]
    assert [ev.type for ev in _without_usage(events)][:2] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.INTERIM_TRANSCRIPT,
    ]
    assert fake.commits == 1
    assert fake.queries[0] == {
        "model_type": "chariot-1-asr-realtime",
        "audio_format": "pcm_16000",
        "mode": "balanced",
        "style": "codemix",
        "commit_strategy": "manual",
        "language": "hi",
    }
    # audio goes out in 100 ms chunks, the last one shorter
    sizes = [m for m in fake.received if isinstance(m, int)]
    assert sizes == [3200, 3200, 1600]
    assert fake.received[-1] == {"type": "input.done"}


async def test_stt_each_turn_gets_its_own_speech_events() -> None:
    # with manual flushes, each turn's final ends its speech, so the next turn starts anew
    fake = FakeChariot()
    async with stt_server(fake) as stt:
        stream = stt.stream(conn_options=NO_RETRY)
        events: list[stt.SpeechEvent] = []

        async def read() -> None:
            async for ev in stream:
                events.append(ev)

        reader = asyncio.create_task(read())
        finals = lambda: [  # noqa: E731
            ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT
        ]
        for frame in _frames(100):
            stream.push_frame(frame)
        stream.flush()
        await wait_until(lambda: finals() == ["segment 1"])
        for frame in _frames(100):
            stream.push_frame(frame)
        stream.flush()
        await wait_until(lambda: finals() == ["segment 1", "segment 2"])
        stream.end_input()
        await reader
    turn = [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.INTERIM_TRANSCRIPT,
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.END_OF_SPEECH,
    ]
    assert [ev.type for ev in _without_usage(events)] == turn + turn


async def test_stt_refused_message_keeps_the_stream_running() -> None:
    # a refused message has a text code and the connection stays open: logged, not raised
    error = {"code": "bad_request", "message": "unknown message type: x"}
    fake = FakeChariot(refuse_message=error)
    async with stt_server(fake) as stt:
        errors: list[Any] = []
        stt.on("error", errors.append)
        stream = stt.stream(conn_options=NO_RETRY)
        for frame in _frames(100):
            stream.push_frame(frame)
        stream.end_input()
        events = [ev async for ev in stream]
    finals = [
        ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT
    ]
    assert finals == ["the tail"]
    assert errors == []
    assert fake.connections == 1


async def test_stt_refused_commit_still_answers_its_flush() -> None:
    # a refused commit leaves its audio for the next one: the flush it was sent for gets an
    # empty final at once, and later flushes are answered as before
    fake = FakeChariot(refuse_commit=True)
    async with stt_server(fake) as stt:
        errors: list[Any] = []
        stt.on("error", errors.append)
        stream = stt.stream(conn_options=NO_RETRY)
        events: list[stt.SpeechEvent] = []

        async def read() -> None:
            async for ev in stream:
                events.append(ev)

        reader = asyncio.create_task(read())
        finals = lambda: [  # noqa: E731
            ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT
        ]
        for frame in _frames(100):
            stream.push_frame(frame)
        stream.flush()
        await wait_until(lambda: finals() == [""])
        for frame in _frames(100):
            stream.push_frame(frame)
        stream.flush()
        await wait_until(lambda: finals() == ["", "segment 1"])
        stream.flush()  # nothing new and nothing pending: answered at once, without a commit
        await wait_until(lambda: finals() == ["", "segment 1", ""])
        stream.end_input()
        await reader
    alts = [ev.alternatives[0] for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT]
    # the commit after the refused one covers the audio of both turns
    assert alts[1].end_time - alts[1].start_time == pytest.approx(0.2, abs=1e-3)
    assert fake.commits == 1
    assert errors == []


async def test_stt_server_vad_lets_the_server_split_utterances() -> None:
    fake = FakeChariot()
    vad: chariot.VADOptions = {"silence_duration_ms": 600}
    async with stt_server(fake, server_vad=vad) as stt:
        assert not stt.capabilities.manual_flush
        stream = stt.stream(conn_options=NO_RETRY)
        for frame in _frames(100):
            stream.push_frame(frame)
        stream.flush()  # no commit: the server decides where utterances end
        stream.end_input()
        events = _without_usage([ev async for ev in stream])
    assert fake.commits == 0
    assert events[0].type == SpeechEventType.START_OF_SPEECH
    finals = [
        ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT
    ]
    assert finals == ["the tail"]
    assert events[-1].type == SpeechEventType.END_OF_SPEECH
    query = fake.queries[0]
    assert (query["commit_strategy"], query["silence_duration_ms"], query["vad_events"]) == (
        "vad",
        "600",
        "true",
    )
    assert "language" not in query  # detected


async def test_stt_stream_flushes_by_its_own_server_vad_option() -> None:
    # the agent asks the stream whether to flush: server VAD set on the stream alone counts
    async with stt_server(FakeChariot()) as stt:
        stream = stt.stream(conn_options=NO_RETRY)
        assert stream.manual_flush
        stream.update_options(server_vad={})
        assert not stream.manual_flush
        assert stt.capabilities.manual_flush  # the STT keeps its own setting
        stream.update_options(server_vad=None)
        assert stream.manual_flush
        await stream.aclose()


async def test_stt_finals_carry_their_place_in_the_audio() -> None:
    fake = FakeChariot()
    async with stt_server(fake) as stt:
        stream = stt.stream(conn_options=NO_RETRY)
        stream.start_time_offset = 2.0
        for frame in _frames(300):
            stream.push_frame(frame)
        stream.flush()
        for frame in _frames(200):
            stream.push_frame(frame)
        stream.end_input()
        events = [ev async for ev in stream]
    finals = [ev.alternatives[0] for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT]
    assert [alt.text for alt in finals] == ["segment 1", "the tail"]
    # the closing transcript has no bounds of its own: it starts where the last commit ended
    offset = stream.start_time_offset
    assert offset > 1  # the offset is applied once, on the caller's timeline
    times = [t - offset for alt in finals for t in (alt.start_time, alt.end_time)]
    assert times == pytest.approx([0.0, 0.3, 0.3, 0.5], abs=1e-3)
    # an interim runs from the last commit to the audio sent so far
    interim = next(
        ev.alternatives[0] for ev in events if ev.type == SpeechEventType.INTERIM_TRANSCRIPT
    )
    assert interim.start_time - offset == pytest.approx(0.0, abs=1e-3)
    assert interim.end_time - offset >= 0.1 - 1e-3


async def test_stt_aclose_closes_its_open_streams() -> None:
    fake = FakeChariot()
    async with stt_server(fake) as stt:
        stream = stt.stream(conn_options=NO_RETRY)
        for frame in _frames(100):
            stream.push_frame(frame)
        await wait_until(lambda: bool(fake.received))
        await stt.aclose()
        await wait_until(lambda: fake.asr_ended == 1)


@pytest.mark.virtual_time
async def test_stt_dropped_connection_ends_the_utterance_and_keeps_its_words() -> None:
    fake = FakeChariot(asr_drop=True)
    async with stt_server(fake) as stt:
        stream = stt.stream(conn_options=APIConnectOptions(max_retry=1, retry_interval=0))
        for frame in _frames(100):
            stream.push_frame(frame)
        await wait_until(lambda: fake.connections == 2)
        for frame in _frames(100):
            stream.push_frame(frame)
        stream.end_input()
        events = _without_usage([ev async for ev in stream])
    start, interim = SpeechEventType.START_OF_SPEECH, SpeechEventType.INTERIM_TRANSCRIPT
    final, end = SpeechEventType.FINAL_TRANSCRIPT, SpeechEventType.END_OF_SPEECH
    # the cut-off utterance ends with what was heard before the next one starts
    assert [ev.type for ev in events] == [start, interim, final, end, start, interim, final, end]
    finals = [ev.alternatives[0].text for ev in events if ev.type == final]
    assert finals == ["namaste", "the tail"]


async def test_stt_expiring_session_is_renewed_at_the_turns_flush() -> None:
    # the turn's flush ends the expiring session with input.done: its closing transcript
    # answers the flush with the whole turn, and the next session takes the audio after it
    fake = FakeChariot(expiring_after="transcript.delta")
    async with stt_server(fake) as stt:
        errors: list[Any] = []
        stt.on("error", errors.append)
        stream = stt.stream(conn_options=NO_RETRY)
        events: list[stt.SpeechEvent] = []

        async def read() -> None:
            async for ev in stream:
                events.append(ev)

        reader = asyncio.create_task(read())
        for frame in _frames(140):  # one 100 ms chunk goes out, 40 ms stays buffered
            stream.push_frame(frame)
        await wait_until(lambda: stream._expiring)
        for frame in _frames(100):  # the turn goes on in the same session
            stream.push_frame(frame)
        stream.flush()  # the turn ends
        await wait_until(lambda: fake.connections == 2)
        for frame in _frames(100):
            stream.push_frame(frame)
        stream.end_input()
        await reader
    alts = [ev.alternatives[0] for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT]
    assert [alt.text for alt in alts] == ["the tail", "the tail"]
    # the flush's final covers the whole turn: 240 ms, the buffered 40 ms included
    assert alts[0].end_time - alts[0].start_time == pytest.approx(0.24, abs=1e-3)
    assert not any(m == {"type": "input.commit"} for m in fake.received)
    assert sum(m for m in fake.received if isinstance(m, int)) == 340 * 32
    assert errors == []


async def test_stt_expiring_flush_with_nothing_new_is_answered() -> None:
    # a flush with no audio since the last commit still ends the expiring session, and its
    # empty closing transcript answers the flush
    fake = FakeChariot(expiring_after="transcript.committed")
    async with stt_server(fake) as stt:
        stream = stt.stream(conn_options=NO_RETRY)
        events: list[stt.SpeechEvent] = []

        async def read() -> None:
            async for ev in stream:
                events.append(ev)

        reader = asyncio.create_task(read())
        for frame in _frames(100):
            stream.push_frame(frame)
        stream.flush()
        await wait_until(lambda: stream._expiring)
        stream.flush()  # nothing new: answered by the session's closing transcript
        await wait_until(lambda: fake.connections == 2)
        stream.end_input()
        await reader
    finals = [
        ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT
    ]
    assert finals == ["segment 1", ""]


async def test_stt_expiring_session_ends_normally_at_end_of_input() -> None:
    # the flush end_input() sends is no turn boundary to renew at: the stream just ends
    fake = FakeChariot(expiring_after="transcript.delta")
    async with stt_server(fake) as stt:
        stream = stt.stream(conn_options=NO_RETRY)
        for frame in _frames(100):
            stream.push_frame(frame)
        await wait_until(lambda: stream._expiring)
        stream.end_input()
        events = [ev async for ev in stream]
    finals = [
        ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT
    ]
    assert finals == ["the tail"]
    assert fake.connections == 1


async def test_stt_closing_transcript_can_arrive_before_the_last_write_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # a write can return late, as the transport drains its buffer, after the server has
    # already answered it: the closing transcript still ends the stream normally
    fake = FakeChariot()
    write_returns = asyncio.Event()
    send_str = aiohttp.ClientWebSocketResponse.send_str

    async def send_str_returning_late(
        self: aiohttp.ClientWebSocketResponse, data: str, compress: int | None = None
    ) -> None:
        await send_str(self, data, compress)
        if json.loads(data)["type"] == "input.done":
            await write_returns.wait()

    monkeypatch.setattr(aiohttp.ClientWebSocketResponse, "send_str", send_str_returning_late)
    async with stt_server(fake) as stt:
        errors: list[Any] = []
        stt.on("error", errors.append)
        stream = stt.stream(conn_options=NO_RETRY)
        events: list[stt.SpeechEvent] = []

        async def read() -> None:
            async for ev in stream:
                events.append(ev)

        reader = asyncio.create_task(read())
        for frame in _frames(100):
            stream.push_frame(frame)
        stream.end_input()
        await wait_until(lambda: any(ev.type == SpeechEventType.FINAL_TRANSCRIPT for ev in events))
        for _ in range(10):
            await asyncio.sleep(0)  # the receive loop has ended; the write has not returned
        write_returns.set()
        await reader
    finals = [
        ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT
    ]
    assert finals == ["the tail"]
    assert errors == []


async def test_stt_expiring_session_with_server_vad_is_renewed_after_an_utterance() -> None:
    # with server VAD, the expiring session ends when the server ends the next utterance
    fake = FakeChariot(expiring_after="transcript.committed", vad_commit_bytes=100 * 32)
    async with stt_server(fake, server_vad={}) as stt:
        errors: list[Any] = []
        stt.on("error", errors.append)
        stream = stt.stream(conn_options=NO_RETRY)
        for frame in _frames(100):  # an utterance, then the announcement
            stream.push_frame(frame)
        await wait_until(lambda: stream._expiring)
        for frame in _frames(100):  # the next utterance ends the session
            stream.push_frame(frame)
        await wait_until(lambda: fake.connections == 2)
        for frame in _frames(100):
            stream.push_frame(frame)
        stream.end_input()
        events = [ev async for ev in stream]
    finals = [
        ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT
    ]
    assert finals == ["segment 1", "segment 2", "segment 3"]
    assert sum(m for m in fake.received if isinstance(m, int)) == 300 * 32
    assert errors == []


async def test_stt_session_limit_reconnects_without_an_error() -> None:
    # no turn boundary came before the announced limit: the session's 4413 error and close
    # are a reconnect, not a failure
    fake = FakeChariot(limit_connection=(1, True))
    async with stt_server(fake) as stt:
        errors: list[Any] = []
        stt.on("error", errors.append)
        stream = stt.stream(conn_options=NO_RETRY)
        await wait_until(lambda: fake.connections == 2)  # with no retries allowed
        for frame in _frames(100):
            stream.push_frame(frame)
        stream.end_input()
        events = [ev async for ev in stream]
    finals = [
        ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT
    ]
    assert finals == ["the tail"]
    assert errors == []


async def test_stt_unannounced_session_limit_is_an_error() -> None:
    # a 4413 the server did not announce is not a renewal: reconnecting on it could loop
    fake = FakeChariot(limit_connection=(1, False))
    async with stt_server(fake) as stt:
        stream = stt.stream(conn_options=NO_RETRY)
        stream.end_input()
        with pytest.raises(APIConnectionError):
            async for _ in stream:
                pass
    assert fake.connections == 1


async def test_stt_server_vad_renewal_waits_out_an_utterance_that_already_began() -> None:
    # the server heard the next utterance start before the commit arrived: renewing there
    # would cut it in two, so the session ends at the commit after it instead
    fake = FakeChariot(
        expiring_after="transcript.delta", vad_commit_bytes=100 * 32, vad_overlap_once=True
    )
    async with stt_server(fake, server_vad={}) as stt:
        stream = stt.stream(conn_options=NO_RETRY)
        events: list[stt.SpeechEvent] = []

        async def read() -> None:
            async for ev in stream:
                events.append(ev)

        reader = asyncio.create_task(read())
        finals = lambda: [  # noqa: E731
            ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT
        ]
        for frame in _frames(100):
            stream.push_frame(frame)
        await wait_until(lambda: finals() == ["segment 1"])
        for frame in _frames(100):
            stream.push_frame(frame)
        await wait_until(lambda: fake.connections == 2)
        stream.end_input()
        await reader
    assert finals() == ["segment 1", "segment 2"]
    # the second utterance went to the old session in full, which then ended
    assert fake.received[:3] == [3200, 3200, {"type": "input.done"}]


@pytest.mark.parametrize(
    "signals",
    [
        ("input_audio_buffer.speech_started",),
        ("transcript.delta",),
        ("input_audio_buffer.speech_started", "transcript.delta"),
    ],
    ids=["speech-start", "transcript-text", "both"],
)
async def test_stt_vad_renewal_rechecks_speech_reported_after_commit(
    monkeypatch: pytest.MonkeyPatch,
    signals: tuple[str, ...],
) -> None:
    # the commit arrives late, after the next utterance began, and the server reports that
    # speech after the commit queued the renewal: the session stays until the next commit
    fake = FakeChariot(
        expiring_after="transcript.delta",
        vad_commit_bytes=100 * 32,
        vad_commit_lag_bytes=200 * 32,
        vad_lag_events=signals,
    )
    async with stt_server(fake, server_vad={}) as stt:
        stream = stt.stream(conn_options=NO_RETRY)
        speech_reported = asyncio.Event()
        process_event = stream._process_event
        input_recv = stream._input_ch.recv

        def observe_speech_report(event: dict[str, Any]) -> bool:
            done = process_event(event)
            if stream._renewing and event["type"] == signals[-1]:
                speech_reported.set()
            return done

        async def recv_after_speech_report() -> rtc.AudioFrame | stt.RecognizeStream._FlushSentinel:
            data = await input_recv()
            if isinstance(data, chariot.stt._SessionEnd):
                # this ordering, made deterministic: the commit queues the marker, the
                # receive loop handles the speech report, then the send loop reaches the
                # marker (a report after input.done is sent is past any recheck)
                await speech_reported.wait()
            return data

        monkeypatch.setattr(stream, "_process_event", observe_speech_report)
        monkeypatch.setattr(stream._input_ch, "recv", recv_after_speech_report)
        events: list[stt.SpeechEvent] = []

        async def read() -> None:
            async for ev in stream:
                events.append(ev)

        reader = asyncio.create_task(read())
        finals = lambda: [  # noqa: E731
            ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT
        ]
        for frame in _frames(300):
            stream.push_frame(frame)
        # the first commit covers 100 ms; another 200 ms already reached the server, but
        # the report of speech in it arrives after that commit
        await wait_until(
            lambda: bool(finals()) and stream._input_ch.empty() and not stream._renewing
        )
        assert fake.connections == 1
        assert {"type": "input.done"} not in fake.received
        assert finals() == ["segment 1"]
        assert sum(ev.type == SpeechEventType.END_OF_SPEECH for ev in events) == 1
        for frame in _frames(100):
            stream.push_frame(frame)
        await wait_until(lambda: fake.connections == 2)
        stream.end_input()
        await reader
    assert finals() == ["segment 1", "segment 2"]
    assert sum(m for m in fake.received if isinstance(m, int)) == 400 * 32


@pytest.mark.parametrize("lag_ms", [500, 2400])
async def test_stt_delayed_vad_commit_with_trailing_silence_still_renews(lag_ms: int) -> None:
    # the commit arrives late, with only silence after its utterance: the session renews
    fake = FakeChariot(
        expiring_after="transcript.delta",
        vad_commit_bytes=100 * 32,
        vad_commit_lag_bytes=lag_ms * 32,
        vad_lag_events=(),  # audio after the boundary is silence, with no speech reports
    )
    async with stt_server(fake, server_vad={}) as stt:
        stream = stt.stream(conn_options=NO_RETRY)
        for frame in _frames(100 + lag_ms):
            stream.push_frame(frame)
        # the commit ends at 100 ms though much more audio was sent: the silence streamed
        # while the server transcribed must not hold the renewal back
        await wait_until(lambda: fake.connections == 2)
        stream.end_input()
        events = [ev async for ev in stream]
    finals = [
        ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT
    ]
    assert finals == ["segment 1"]
    assert fake.received.count({"type": "input.done"}) == 2
    assert sum(m for m in fake.received if isinstance(m, int)) == (100 + lag_ms) * 32


async def test_stt_session_end_marker_from_another_connection_is_skipped() -> None:
    # a connection that fails before its send loop reaches its session-end marker leaves it
    # queued; the next connection skips it instead of ending its session on it
    fake = FakeChariot()
    async with stt_server(fake) as stt:
        stream = stt.stream(conn_options=NO_RETRY)
        stream._input_ch.send_nowait(chariot.stt._SessionEnd(0, 0.0))  # connections count from 1
        for frame in _frames(100):
            stream.push_frame(frame)
        stream.end_input()
        events = [ev async for ev in stream]
    finals = [
        ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT
    ]
    assert finals == ["the tail"]
    assert sum(m for m in fake.received if isinstance(m, int)) == 100 * 32
    assert fake.connections == 1


@pytest.mark.parametrize("server_vad", [None, {}], ids=["manual", "server-vad"])
async def test_stt_renewal_tail_comes_before_the_next_session_hears_queued_audio(
    monkeypatch: pytest.MonkeyPatch, server_vad: chariot.stt.VADOptions | None
) -> None:
    # A is a normal commit, after which the server announces the session's end. The expiring
    # session then ends at a turn boundary, and its closing transcript (the tail, B) is slow to
    # come. C is audio queued meanwhile: the next session must not hear it before B is emitted,
    # and neither A nor B is emitted twice
    tail_held = asyncio.Event()
    fake = FakeChariot(
        expiring_after="transcript.committed",
        hold_done=tail_held,
        vad_commit_bytes=0 if server_vad is None else 100 * 32,
    )
    async with stt_server(fake, server_vad=server_vad) as stt:
        errors: list[Any] = []
        stt.on("error", errors.append)
        stream = stt.stream(conn_options=NO_RETRY)
        finals: list[tuple[str, int]] = []  # each final, with the audio the next session had then
        send_event = stream._event_ch.send_nowait

        def record_finals(ev: stt.SpeechEvent) -> None:
            if ev.type == SpeechEventType.FINAL_TRANSCRIPT:
                finals.append((ev.alternatives[0].text, sum(fake.connection_audio[1:])))
            send_event(ev)

        monkeypatch.setattr(stream._event_ch, "send_nowait", record_finals)

        async def read() -> None:
            async for _ in stream:
                pass

        reader = asyncio.create_task(read())
        try:
            for frame in _frames(100):  # A
                stream.push_frame(frame)
            if server_vad is None:
                stream.flush()
            await wait_until(lambda: stream._expiring)
            # B: with manual flushes, the turn's flush ends the session. With server VAD, the
            # commit after 100 ms does, and the 50 ms after that commit is the tail
            b_ms = 100 if server_vad is None else 150
            for frame in _frames(b_ms):
                stream.push_frame(frame)
            if server_vad is None:
                stream.flush()
            await wait_until(lambda: {"type": "input.done"} in fake.received)
            for frame in _frames(100):  # C
                stream.push_frame(frame)
            assert fake.connections == 1  # no next session while the tail is outstanding
            tail_held.set()
            await wait_until(lambda: fake.connection_audio[1:] == [100 * 32])
            if server_vad is None:
                stream.flush()
            stream.end_input()
            await reader
        finally:
            tail_held.set()  # a failed check must not leave the server holding the tail
    if server_vad is None:
        assert finals == [("segment 1", 0), ("the tail", 0), ("segment 2", 100 * 32)]
    else:
        # the commit that ended the session is a final of its own
        assert finals == [("segment 1", 0), ("segment 2", 0), ("the tail", 0)] + [
            ("segment 3", 100 * 32)
        ]
    assert fake.connection_audio == [(100 + b_ms) * 32, 100 * 32]
    assert errors == []


@pytest.mark.virtual_time
async def test_stt_slow_session_start_is_retried() -> None:
    fake = FakeChariot(start_delay=0.06)
    async with stt_server(fake) as stt:
        options = APIConnectOptions(max_retry=1, retry_interval=0, timeout=0.03)
        stream = stt.stream(conn_options=options)
        for frame in _frames(100):
            stream.push_frame(frame)
        stream.end_input()
        events = [ev async for ev in stream]
    finals = [
        ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT
    ]
    assert finals == ["the tail"]
    assert fake.connections == 2


async def test_stt_refused_session_is_not_retried() -> None:
    fake = FakeChariot(refuse={"code": 4402, "message": "insufficient credits"})
    async with stt_server(fake) as stt:
        stream = stt.stream(conn_options=APIConnectOptions(max_retry=2, retry_interval=0))
        stream.end_input()
        with pytest.raises(APIStatusError) as exc:
            async for _ in stream:
                pass
    assert (exc.value.status_code, exc.value.retryable) == (402, False)
    assert fake.connections == 1


@pytest.mark.parametrize("with_event", [False, True], ids=["close", "error-then-close"])
@pytest.mark.parametrize(
    "reason",
    [
        "Idle timeout",
        "Pending audio limit exceeded. Wait for transcript.committed before sending more audio.",
    ],
    ids=["idle", "backlog"],
)
async def test_stt_policy_close_that_a_new_connection_clears_is_retried(
    reason: str, with_event: bool
) -> None:
    # 1008 also closes a refused session, which is not retried; its reason tells an idle
    # timeout or a backlog limit apart, and a new connection clears those
    fake = FakeChariot(close_after_audio=(1008, reason, with_event))
    async with stt_server(fake) as stt:
        errors: list[Any] = []
        stt.on("error", errors.append)
        stream = stt.stream(conn_options=APIConnectOptions(max_retry=1, retry_interval=0))
        for frame in _frames(100):
            stream.push_frame(frame)
        await wait_until(lambda: fake.connections == 2)
        for frame in _frames(100):
            stream.push_frame(frame)
        stream.end_input()
        events = [ev async for ev in stream]
    finals = [
        ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT
    ]
    assert finals == ["the tail"]
    assert [(err.recoverable, err.error.retryable) for err in errors] == [(True, True)]


@pytest.mark.parametrize("with_event", [False, True], ids=["close", "error-then-close"])
async def test_stt_unauthorized_close_is_not_retried(with_event: bool) -> None:
    reason = "unauthorized: missing, invalid, or expired credentials"
    fake = FakeChariot(close_after_audio=(1008, reason, with_event))
    async with stt_server(fake) as stt:
        stream = stt.stream(conn_options=APIConnectOptions(max_retry=2, retry_interval=0))
        for frame in _frames(100):
            stream.push_frame(frame)
        with pytest.raises(APIStatusError) as exc:
            async for _ in stream:
                pass
    assert (exc.value.status_code, exc.value.retryable) == (401, False)
    assert fake.connections == 1


async def test_stt_recognize_uploads_the_frames_as_wav(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeChariot()
    async with stt_server(fake, include_timestamps=True) as stt:
        event = await stt.recognize(_frames(1000, rate=48000), conn_options=NO_RETRY)
        monkeypatch.setattr(chariot.stt, "MAX_RECOGNIZE_SECONDS", 0.5)
        with pytest.raises(APIStatusError) as exc:
            await stt.recognize(_frames(1000), conn_options=NO_RETRY)
    alt = event.alternatives[0]
    assert (alt.text, alt.start_time, alt.end_time) == ("namaste", 0.2, 0.7)
    assert [str(w) for w in alt.words or []] == ["namaste"]
    assert fake.uploads == [
        {
            "wav": (48000, 1, 48000),  # sent at the frames' own rate
            "model_type": "chariot-1-asr-realtime",
            "mode": "high_accuracy",
            "style": "codemix",
            "language": "none",
            "include_timestamps": "true",
        }
    ]
    assert (exc.value.status_code, exc.value.retryable) == (413, False)


def test_stt_rejects_languages_it_does_not_transcribe() -> None:
    with pytest.raises(ValueError, match="does not support"):
        chariot.STT(api_key="key", language="fr")
    assert chariot.STT(api_key="key", language="ta-IN")._opts.language == "ta"
