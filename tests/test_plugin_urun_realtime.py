"""Offline tests for ``livekit.plugins.urun.RealtimeModel``.

Drive ``AgentSession(llm=RealtimeModel())`` against a local WebSocket server
that accepts microphone audio and streams a scripted reply:

- ``wss://…/v1/realtime?model=voice-agent`` with bearer auth at upgrade
  time (wrong key → 401, wrong model → 404, both before the upgrade);
- ``session.queued`` → ``session.created`` + ``conversation.created`` on
  connect, and ``session.updated`` for each ``session.update``;
- continuous ``input_audio_buffer.append`` from the client, silence
  included, and no client-side commit — the server's VAD owns the turn;
- the server replies with ``response.created`` →
  ``response.output_audio.delta`` … → ``response.output_audio_transcript.done``
  → ``response.done`` (status ``completed``), with
  ``input_audio_buffer.committed``, ``speech_stopped`` and the caller turn's
  ``conversation.item.done`` (its transcript) arriving around the reply and
  never a ``speech_started``;
- a function-call turn ends its response with a ``function_call`` output
  item, waits for the client's ``function_call_output`` and then speaks
  its reply in a new server-initiated response;
- a typed user message (``conversation.item.create`` with ``input_text``)
  fires the next scripted reply, as speech does.

The tests check the audio delivered to the session's output, the transcript
in its history, and closure of the WebSocket and generation streams.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import struct
from collections import deque
from types import SimpleNamespace

import aiohttp
import pytest
import pytest_asyncio
from aiohttp import WSMsgType, web

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentSession,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    function_tool,
    llm,
)
from livekit.agents.utils.aio import Chan, cancel_and_wait
from livekit.agents.voice import io
from livekit.plugins.urun import RealtimeModel
from livekit.plugins.urun.realtime import (
    RealtimeSession,
    _MessageGeneration,
    _ResponseGeneration,
)

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.usefixtures("job_process")]

SPEECH_THRESHOLD_RMS = 100.0
"""Above this an append counts as speech for the fake server's VAD."""

INPUT_SAMPLE_RATE = 48_000
"""The mic half runs at 48 kHz, so the adapter's resample to 24 kHz is exercised."""

REPLY_SAMPLE_RATE = 24_000

TRAILING_SILENCE_CHUNKS = 15
"""Silence chunks (20 ms each) after speech before the server fires its reply."""

INSTRUCTIONS = "Give short platform answers."


def _speech_pcm(seconds: float, sample_rate: int = INPUT_SAMPLE_RATE) -> bytes:
    """Deterministic speech: a 10-sample sawtooth period, well above the VAD gate."""
    count = int(sample_rate * seconds)
    return b"".join(struct.pack("<h", int(8000 * ((i % 100) - 50) / 50)) for i in range(count))


def _reply_pcm(seconds: float) -> bytes:
    """Deterministic reply audio: a 100-sample sawtooth period so the exact
    bytes can be matched at the session's audio output."""
    count = int(REPLY_SAMPLE_RATE * seconds)
    return b"".join(struct.pack("<h", int(3000 * ((i % 100) - 50) / 50)) for i in range(count))


def _rms(chunk: bytes) -> float:
    samples = [
        int.from_bytes(chunk[i : i + 2], "little", signed=True) for i in range(0, len(chunk), 2)
    ]
    return math.sqrt(sum(x * x for x in samples) / max(len(samples), 1))


#: The server's refusal of a response.create nothing asked it to answer. Like
#: the real one it nests under ``error`` and names no client event.
_OWNS_TURNS_ERROR = {
    "type": "error",
    "event_id": "event_1",
    "error": {
        "type": "invalid_request_error",
        "code": "duplex_engine_owns_turns",
        "message": "this model decides its own turns; response.create is not accepted",
        "param": "response.create",
    },
}


class FakeVoiceHub:
    """A local WebSocket server speaking uRun's realtime voice wire.

    Scripted turns fire off the appended audio itself: speech chunks arm
    the server's VAD, ``TRAILING_SILENCE_CHUNKS`` of trailing silence fire
    the next scripted reply. Everything binds loopback only.
    """

    def __init__(
        self,
        *,
        model: str = "voice-agent",
        api_key: str = "test-urun-key",
        turns: list[dict] | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.turns = list(
            turns
            or [
                {
                    "speech_seconds": 1.0,
                    "heard": "Which platform?",
                    "transcript": "Platform seven.",
                    "reply_seconds": 1.0,
                }
            ]
        )
        self.upgrades: list[dict] = []
        self.wire: list[dict] = []
        self.wire_by_conn: dict[int, list[dict]] = {}
        """Client events per connection index, in arrival order."""
        self.appended: list[bytes] = []
        self.replies: list[str] = []
        self.function_calls: list[dict] = []
        self.typed: list[str] = []
        """Text of the typed user turns the client sent."""
        self.ws_closed = False
        self.conn_closed: dict[int, bool] = {}
        """Handler finished for connection index — its socket is done."""
        # chaos controls for the failure-handling tests
        self.drop_connections: set[int] = set()
        """Connection indexes (0-based) aborted right after their first append."""
        self.drop_before_traffic: set[int] = set()
        """Connection indexes aborted right after the handshake hello, before any
        client event — a connection that dies without ever carrying traffic."""
        self.garbage_frames = 0
        """Malformed non-JSON text frames sent right after the handshake."""
        self.drop_mid_reply = False
        """Abort the transport two deltas into the first reply."""
        self.refuse_replies = False
        """Answer response.create the way a self-turning engine does: an error."""
        self.extra_response = False
        """Fire a complete second response before the first one finishes."""
        self._runner: web.AppRunner | None = None
        self._transport: asyncio.Transport | None = None
        self.v1_url = ""

    async def start(self) -> FakeVoiceHub:
        app = web.Application()
        app.router.add_get("/v1/realtime", self._handle)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        host, port = self._runner.addresses[0][:2]
        self.v1_url = f"http://{host}:{port}/v1"
        return self

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        auth = request.headers.get("Authorization")
        self.upgrades.append(
            {
                "auth": auth,
                "path": request.path,
                "model": request.query.get("model"),
                "intent": request.query.get("intent"),
            }
        )
        if auth != f"Bearer {self.api_key}":
            return web.Response(status=401, text="{}")
        if request.query.get("model") != self.model:
            return web.Response(status=404, text="{}")

        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self._transport = request.transport
        conn_index = len(self.upgrades) - 1
        speaking = False
        silence_chunks = 0
        turns = deque(self.turns)
        dropped = False

        try:
            await ws.send_str(json.dumps({"type": "session.queued"}))
            await asyncio.sleep(0.01)
            await ws.send_str(json.dumps({"type": "session.created", "session": {}}))
            await ws.send_str(json.dumps({"type": "conversation.created", "conversation": {}}))
            for _ in range(self.garbage_frames):
                await ws.send_str("{{not-json-at-all")
        except (aiohttp.ClientConnectionError, ConnectionError):
            # a client draining aclose() sends its last queued event and closes
            # right away, possibly mid-hello; a client gone before the hello
            # finishes is not a hub failure
            self.ws_closed = True
            self.conn_closed[conn_index] = True
            return ws

        if conn_index in self.drop_before_traffic:
            # abort before any client event: the receive side reports a closed
            # socket and the connection never carried a single send
            request.transport.abort()
            self.ws_closed = True
            self.conn_closed[conn_index] = True
            return ws

        awaiting_output: tuple[str, dict] | None = None
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                break
            event = json.loads(msg.data)
            self.wire.append(event)
            self.wire_by_conn.setdefault(conn_index, []).append(event)
            if event.get("type") == "session.update":
                await ws.send_str(json.dumps({"type": "session.updated", "session": {}}))
                continue
            if event.get("type") == "response.create" and self.refuse_replies:
                await ws.send_str(json.dumps(_OWNS_TURNS_ERROR))
                continue
            item = event.get("item") or {}
            if (
                event.get("type") == "conversation.item.create"
                and item.get("type") == "function_call_output"
                and awaiting_output is not None
                and item.get("call_id") == awaiting_output[0]
            ):
                # the engine continues its own turn with the result
                turn = awaiting_output[1]
                awaiting_output = None
                await self._fire_turn(ws, {**turn, "function_call": None})
                continue
            if (
                event.get("type") == "conversation.item.create"
                and item.get("type") == "message"
                and item.get("role") == "user"
            ):
                # a typed turn: the engine answers it like speech
                self.typed.append(item["content"][0]["text"])
                if turns:
                    await self._fire_turn(ws, turns.popleft())
                continue
            if event.get("type") != "input_audio_buffer.append":
                continue
            chunk = base64.b64decode(event["audio"])
            self.appended.append(chunk)
            if conn_index in self.drop_connections and not dropped:
                # an abrupt transport abort: the client's next send hits a
                # connection reset, its receive reports a closed socket
                dropped = True
                request.transport.abort()
                break
            loud = _rms(chunk) >= SPEECH_THRESHOLD_RMS
            if not speaking and loud and turns:
                speaking = True
                silence_chunks = 0
            elif speaking and not loud:
                silence_chunks += 1
                if silence_chunks >= TRAILING_SILENCE_CHUNKS:
                    speaking = False
                    silence_chunks = 0
                    turn = turns.popleft()
                    if turn.get("function_call"):
                        awaiting_output = (await self._fire_function_call(ws, turn), turn)
                    else:
                        await self._fire_turn(ws, turn)
        self.ws_closed = True
        self.conn_closed[conn_index] = True
        return ws

    async def _fire_function_call(self, ws: web.WebSocketResponse, turn: dict) -> str:
        """A response that ends with one function call; returns its call id."""
        call = turn["function_call"]
        index = len(self.function_calls) + 1
        rid, call_id = f"resp_call_{index}", f"call_{index}"
        self.function_calls.append(call)
        item = {
            "id": call_id,
            "object": "realtime.item",
            "type": "function_call",
            "call_id": call_id,
            "name": call["name"],
        }

        async def _send(event: dict) -> None:
            await ws.send_str(json.dumps(event))

        await _send({"type": "response.created", "response": {"id": rid, "status": "in_progress"}})
        await _send(
            {
                "type": "response.output_item.added",
                "response_id": rid,
                "output_index": 0,
                "item": {**item, "arguments": "", "status": "in_progress"},
            }
        )
        await _send({"type": "input_audio_buffer.committed", "item_id": f"item_call_{index}_user"})
        await _send({"type": "input_audio_buffer.speech_stopped"})
        await _send(
            {
                "type": "response.function_call_arguments.delta",
                "response_id": rid,
                "item_id": call_id,
                "call_id": call_id,
                "delta": call["arguments"],
            }
        )
        await _send(
            {
                "type": "response.function_call_arguments.done",
                "response_id": rid,
                "item_id": call_id,
                "call_id": call_id,
                "name": call["name"],
                "arguments": call["arguments"],
            }
        )
        done_item = {**item, "arguments": call["arguments"], "status": "completed"}
        await _send(
            {
                "type": "response.output_item.done",
                "response_id": rid,
                "output_index": 0,
                "item": done_item,
            }
        )
        await _send({"type": "conversation.item.done", "item": done_item})
        await _send(
            {
                "type": "response.done",
                "response": {"id": rid, "status": "completed", "output": [done_item]},
            }
        )
        return call_id

    async def _fire_turn(self, ws: web.WebSocketResponse, turn: dict) -> None:
        """Stream the events for one spoken reply."""
        rid = f"resp_{len(self.replies) + 1}"
        aid = f"item_{len(self.replies) + 1}_assistant"
        uid = f"item_{len(self.replies) + 1}_user"
        self.replies.append(turn["transcript"])

        pcm = _reply_pcm(turn["reply_seconds"])
        step = REPLY_SAMPLE_RATE // 10 * 2  # 100 ms deltas

        async def _send(event: dict) -> None:
            await ws.send_str(json.dumps(event))

        await _send({"type": "response.created", "response": {"id": rid, "status": "in_progress"}})
        await _send({"type": "response.in_progress", "response_id": rid})
        await _send(
            {
                "type": "response.output_item.added",
                "response_id": rid,
                "output_index": 0,
                "item": {"id": aid, "type": "message", "role": "assistant"},
            }
        )
        await _send(
            {
                "type": "conversation.item.added",
                "previous_item_id": None,
                "item": {"id": uid, "type": "message", "role": "user"},
            }
        )
        await _send(
            {
                "type": "response.content_part.added",
                "response_id": rid,
                "item_id": aid,
                "part": {"type": "audio"},
            }
        )
        await _send({"type": "input_audio_buffer.committed", "item_id": uid})
        if turn.get("heard"):
            # the server's transcript of the caller's turn, as the deployed wire sends it
            await _send(
                {
                    "type": "conversation.item.done",
                    "item": {
                        "id": uid,
                        "type": "message",
                        "role": "user",
                        "status": "completed",
                        "content": [{"type": "input_audio", "transcript": turn["heard"]}],
                    },
                }
            )
        await _send({"type": "input_audio_buffer.speech_stopped"})
        deltas_sent = 0
        for offset in range(0, len(pcm), step):
            await _send(
                {
                    "type": "response.output_audio.delta",
                    "response_id": rid,
                    "item_id": aid,
                    "delta": base64.b64encode(pcm[offset : offset + step]).decode(),
                }
            )
            deltas_sent += 1
            if self.drop_mid_reply and deltas_sent == 2:
                # kill the connection mid-reply, before transcript or done
                self._transport.abort()
                return
            if self.extra_response and deltas_sent == 1:
                # fire a full second response while the first never finishes
                await self._send_second_response(ws)
                return
        await _send(
            {
                "type": "response.output_audio_transcript.done",
                "response_id": rid,
                "item_id": aid,
                "transcript": turn["transcript"],
            }
        )
        await _send({"type": "response.output_audio.done", "response_id": rid, "item_id": aid})
        await _send({"type": "response.content_part.done", "response_id": rid, "item_id": aid})
        await _send(
            {
                "type": "conversation.item.done",
                "item": {"id": aid, "type": "message", "role": "assistant", "status": "completed"},
            }
        )
        await _send(
            {
                "type": "response.output_item.done",
                "response_id": rid,
                "output_index": 0,
                "item": {"id": aid, "type": "message", "role": "assistant", "status": "completed"},
            }
        )
        await _send({"type": "response.done", "response": {"id": rid, "status": "completed"}})

    async def _send_second_response(self, ws: web.WebSocketResponse) -> None:
        """A complete response fired while the first one is still in flight."""
        rid, aid = "resp_extra", "item_extra_assistant"
        pcm = _reply_pcm(0.3)
        step = REPLY_SAMPLE_RATE // 10 * 2

        async def _send(event: dict) -> None:
            await ws.send_str(json.dumps(event))

        await _send({"type": "response.created", "response": {"id": rid, "status": "in_progress"}})
        await _send(
            {
                "type": "response.output_item.added",
                "response_id": rid,
                "output_index": 0,
                "item": {"id": aid, "type": "message", "role": "assistant"},
            }
        )
        await _send(
            {
                "type": "response.content_part.added",
                "response_id": rid,
                "item_id": aid,
                "part": {"type": "audio"},
            }
        )
        for offset in range(0, len(pcm), step):
            await _send(
                {
                    "type": "response.output_audio.delta",
                    "response_id": rid,
                    "item_id": aid,
                    "delta": base64.b64encode(pcm[offset : offset + step]).decode(),
                }
            )
        await _send(
            {
                "type": "response.output_audio_transcript.done",
                "response_id": rid,
                "item_id": aid,
                "transcript": "Interrupting reply.",
            }
        )
        await _send(
            {
                "type": "response.output_item.done",
                "response_id": rid,
                "output_index": 0,
                "item": {
                    "id": aid,
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                },
            }
        )
        await _send({"type": "response.done", "response": {"id": rid, "status": "completed"}})


# -- the AgentSession harness (the offline recorded-turn pattern) ------------


class QueuedAudioInput(io.AudioInput):
    """A mic-shaped input the harness feeds recorded chunks into."""

    def __init__(self) -> None:
        super().__init__(label="scripted-mic", source=None)
        self._queue: asyncio.Queue[rtc.AudioFrame | None] = asyncio.Queue(maxsize=64)

    async def __anext__(self) -> rtc.AudioFrame:
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        return item

    def push(self, frame: rtc.AudioFrame) -> None:
        self._queue.put_nowait(frame)

    def end(self) -> None:
        self._queue.put_nowait(None)


class CapturingSink(io.AudioOutput):
    """An output sink that keeps every frame the session plays out."""

    def __init__(self) -> None:
        super().__init__(
            label="pcm-capture",
            capabilities=io.AudioOutputCapabilities(pause=False),
            next_in_chain=None,
            sample_rate=None,
        )
        self.frames: list[rtc.AudioFrame] = []
        self.segments: list[bytes] = []
        self._segment: list[bytes] = []
        self._segment_samples = 0
        self._segment_sample_rate = REPLY_SAMPLE_RATE

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        self.frames.append(frame)
        self._segment.append(frame.data.tobytes())
        self._segment_samples += frame.samples_per_channel
        self._segment_sample_rate = frame.sample_rate

    def flush(self) -> None:
        super().flush()
        self._finish_segment(interrupted=False)

    def clear_buffer(self) -> None:
        self._finish_segment(interrupted=True)

    def _finish_segment(self, *, interrupted: bool) -> None:
        if not self._segment_samples:
            return
        self.segments.append(b"".join(self._segment))
        self._segment = []
        self.on_playback_finished(
            playback_position=self._segment_samples / self._segment_sample_rate,
            interrupted=interrupted,
        )
        self._segment_samples = 0


class Recorder:
    """Session-event recorder with wait helpers for the harness's sequencing."""

    def __init__(self, session: AgentSession) -> None:
        self.finals: list[str] = []
        self.assistant_items: list[str] = []
        self.agent_states: list[str] = []
        self.errors: list[Exception] = []
        self.playouts = 0
        self._events: dict[str, asyncio.Event] = {}
        self._tasks: set[asyncio.Task[None]] = set()

        session.on("user_input_transcribed", self._on_final)
        session.on("conversation_item_added", self._on_item)
        session.on("agent_state_changed", self._on_state)
        session.on("speech_created", self._on_speech)
        session.on("error", self._on_error)

    def _event(self, name: str) -> asyncio.Event:
        if name not in self._events:
            self._events[name] = asyncio.Event()
        return self._events[name]

    async def wait(self, name: str, target: int, timeout: float) -> None:
        def _count() -> int:
            value = getattr(self, name)
            return len(value) if isinstance(value, list) else value

        async def _until() -> None:
            while _count() < target:
                await asyncio.wait_for(self._event(name).wait(), timeout)
                self._event(name).clear()

        await asyncio.wait_for(_until(), timeout)

    def _on_final(self, ev) -> None:  # noqa: ANN001 (pydantic event, not typed here)
        if ev.is_final:
            self.finals.append(ev.transcript)
            self._event("finals").set()

    def _on_item(self, ev) -> None:
        item = ev.item
        if getattr(item, "role", None) == "assistant" and getattr(item, "text_content", None):
            self.assistant_items.append(item.text_content)
            self._event("assistant_items").set()

    def _on_state(self, ev) -> None:
        self.agent_states.append(ev.new_state)

    def _on_error(self, ev) -> None:
        self.errors.append(ev.error)

    def _on_speech(self, ev) -> None:
        async def _playout() -> None:
            await ev.speech_handle.wait_for_playout()
            self.playouts += 1
            self._event("playouts").set()

        task = asyncio.create_task(_playout())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)


async def _feed_turn(
    mic: QueuedAudioInput, *, speech_seconds: float, lead_silence: float, tail_silence: float
) -> None:
    """One scripted turn: lead-in silence, speech, trailing silence for the
    server's VAD — chunked at 100 ms, at the mic's own 48 kHz."""
    chunk_samples = int(INPUT_SAMPLE_RATE * 0.1)
    speech = _speech_pcm(speech_seconds)

    async def _push(pcm: bytes) -> None:
        for offset in range(0, len(pcm), chunk_samples * 2):
            data = pcm[offset : offset + chunk_samples * 2]
            mic.push(rtc.AudioFrame(data, INPUT_SAMPLE_RATE, 1, len(data) // 2))
            await asyncio.sleep(0.01)

    await _push(b"\x00\x00" * int(INPUT_SAMPLE_RATE * lead_silence))
    await _push(speech)
    await _push(b"\x00\x00" * int(INPUT_SAMPLE_RATE * tail_silence))


@pytest_asyncio.fixture
async def hub():
    fake = await FakeVoiceHub().start()
    try:
        yield fake
    finally:
        await fake.stop()


@pytest.mark.asyncio
async def test_native_turn_and_closure(hub: FakeVoiceHub) -> None:
    """One scripted turn through the real AgentSession: continuous appends,
    the server's VAD boundary, the streamed reply audio and transcript, and
    a clean close."""
    model = RealtimeModel(model="voice-agent", api_key="test-urun-key", base_url=hub.v1_url)
    mic = QueuedAudioInput()
    sink = CapturingSink()
    session = AgentSession(llm=model)
    session.input.audio = mic
    session.output.audio = sink
    rec = Recorder(session)

    await session.start(agent=Agent(instructions=INSTRUCTIONS))

    turn = hub.turns[0]
    await _feed_turn(mic, speech_seconds=turn["speech_seconds"], lead_silence=0.3, tail_silence=0.6)
    await rec.wait("assistant_items", 1, timeout=30.0)
    await rec.wait("playouts", 1, timeout=30.0)

    mic.end()
    await session.aclose()
    await model.aclose()

    # -- the upgrade: bearer key, the model on the URL, no transcription intent
    assert hub.upgrades == [
        {
            "auth": "Bearer test-urun-key",
            "path": "/v1/realtime",
            "model": "voice-agent",
            "intent": None,
        }
    ], hub.upgrades

    # -- the agent's instructions went out once, first, in a session.update
    # that names no model (the URL bound it); after that only continuous
    # appends: no client-side commit or clear — the server's VAD owns the turn
    assert hub.wire[0] == {
        "type": "session.update",
        "session": {
            "type": "realtime",
            "instructions": INSTRUCTIONS,
            "tools": [],
            "tool_choice": "auto",
            "output_modalities": ["audio"],
        },
    }, hub.wire[0]
    kinds = {event.get("type") for event in hub.wire[1:]}
    assert kinds == {"input_audio_buffer.append"}, kinds

    # -- the append is continuous and includes silence: lead-in and trailing
    # silence reached the server alongside the speech
    assert hub.appended, "no audio reached the realtime session"
    chunk_bytes = REPLY_SAMPLE_RATE // 50 * 2  # 20 ms of 24 kHz mono PCM16
    assert all(len(chunk) == chunk_bytes for chunk in hub.appended), [
        len(chunk) for chunk in hub.appended
    ]
    silent = [chunk for chunk in hub.appended if _rms(chunk) < SPEECH_THRESHOLD_RMS]
    assert len(silent) >= 6, f"expected silence alongside speech, got {len(silent)} silent appends"
    assert _rms(hub.appended[0]) < SPEECH_THRESHOLD_RMS, (
        "the first append was not the lead-in silence"
    )

    # -- the native turn: exactly one server reply, its transcript reached the
    # session's history, and so did the server's transcript of the caller
    assert hub.replies == [turn["transcript"]], hub.replies
    assert rec.assistant_items == [turn["transcript"]], rec.assistant_items
    assert rec.finals == [turn["heard"]], rec.finals
    assert rec.errors == [], rec.errors

    # -- the reply audio: real 24 kHz mono frames, one segment, the exact
    # deterministic bytes the fake inference streamed
    assert sink.frames, "the session produced no audio output"
    assert all(frame.sample_rate == REPLY_SAMPLE_RATE for frame in sink.frames)
    assert all(frame.num_channels == 1 for frame in sink.frames)
    assert len(sink.segments) == 1, [len(s) for s in sink.segments]
    assert sink.segments[0].startswith(_reply_pcm(turn["reply_seconds"]))

    # -- closure: the adapter closed the WebSocket, and the session ran its
    # state machine through the turn
    assert hub.ws_closed
    assert rec.agent_states, rec.agent_states


@pytest.mark.asyncio
@pytest.mark.parametrize("what", ["key", "model"])
async def test_upgrade_refusal_surfaces_loudly(hub: FakeVoiceHub, what: str) -> None:
    """A refused upgrade (401 bad key, 404 unknown model) reaches the session
    as a non-retryable APIStatusError before any audio flows."""
    kwargs = {"api_key": "test-urun-key", "model": "voice-agent"}
    status = 401 if what == "key" else 404
    if what == "key":
        kwargs["api_key"] = "wrong-key"
    else:
        kwargs["model"] = "wrong-model"

    model = RealtimeModel(base_url=hub.v1_url, **kwargs)
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    got = asyncio.Event()
    session.on("error", lambda ev: (errors.append(ev), got.set()))
    try:
        await asyncio.wait_for(got.wait(), timeout=10.0)
    finally:
        assert len(errors) == 1, errors
        assert isinstance(errors[0].error, APIStatusError)
        assert errors[0].error.status_code == status
        assert not errors[0].recoverable
        assert hub.appended == [], "audio was sent to a refused session"
        with pytest.raises(APIStatusError):
            await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_context_sync_sends_only_the_session_configuration(hub: FakeVoiceHub) -> None:
    """Instructions and tools go out as a session.update, nothing at all
    while there is nothing to configure; chat history, interruption,
    truncation and commit never touch the wire."""
    model = RealtimeModel(api_key="test-urun-key", base_url=hub.v1_url)

    caps = model.capabilities
    assert caps.turn_detection and caps.audio_output
    assert caps.auto_tool_reply_generation
    assert caps.mutable_instructions and caps.mutable_tools
    assert caps.user_transcription
    assert not caps.message_truncation
    assert not caps.manual_function_calls
    assert not caps.can_disable_turn_detection

    session = model.session()
    try:
        for _ in range(100):
            if hub.upgrades:
                break
            await asyncio.sleep(0.01)
        assert hub.upgrades, "the session never connected"

        # nothing to configure yet: the endpoint's defaults hold, nothing sent
        await session.update_chat_ctx(llm.ChatContext.empty())
        await session.update_tools([])
        await session.update_instructions("")
        session.update_options(tool_choice="none")
        # the instructions configure the session, with the stored tool_choice
        await session.update_instructions(INSTRUCTIONS)
        # a choice the voice agent cannot honor is not sent
        session.update_options(tool_choice="required")

        # interruption, truncation and commit are inert no-ops
        session.interrupt()
        session.truncate(message_id="item_1_assistant", modalities=["audio"], audio_end_ms=500)
        session.commit_audio()
        session.clear_audio()

        silence = rtc.AudioFrame(b"\x00\x00" * 480, REPLY_SAMPLE_RATE, 1, 480)
        session.push_audio(silence)
        await asyncio.sleep(0.05)

        configured = {
            "type": "realtime",
            "instructions": INSTRUCTIONS,
            "tools": [],
            "output_modalities": ["audio"],
        }
        assert hub.wire == [
            {"type": "session.update", "session": {**configured, "tool_choice": "none"}},
            {"type": "session.update", "session": configured},
            {"type": "input_audio_buffer.append", "audio": hub.wire[-1].get("audio")},
        ], hub.wire
    finally:
        await session.aclose()
        await model.aclose()
    assert hub.ws_closed


@pytest.mark.asyncio
async def test_cleared_settings_are_reset_on_the_server(hub: FakeVoiceHub) -> None:
    """The server merges each session.update into the session, so clearing
    the instructions, the tools or the tool choice sends an explicit reset:
    null instructions, an empty tool list and the default tool choice."""

    @function_tool
    async def get_weather(city: str) -> str:
        """Look up the current weather for a city.

        Args:
            city: The city name.
        """
        return f"Sunny in {city}"

    model = RealtimeModel(api_key="test-urun-key", base_url=hub.v1_url)
    session = model.session()
    try:
        await session.update_instructions(INSTRUCTIONS)
        await session.update_tools([get_weather])
        session.update_options(tool_choice="none")
        await session.update_tools([])
        await session.update_instructions("")
        session.update_options(tool_choice=None)
        for _ in range(100):
            if len(hub.wire) >= 6:
                break
            await asyncio.sleep(0.01)

        sent = [event["session"] for event in hub.wire]
        assert [s["tool_choice"] for s in sent] == ["auto", "auto", "none", "none", "none", "auto"]
        assert [len(s["tools"]) for s in sent] == [0, 1, 1, 0, 0, 0]
        assert [s["instructions"] for s in sent] == [INSTRUCTIONS] * 4 + [None, None]
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_function_call_round_trip(hub: FakeVoiceHub) -> None:
    """The agent's instructions and tools configure the session; a server
    function call runs the agent's tool, its output goes back as a
    function_call_output, and the server's own follow-up reply is spoken —
    with no response.create from the client."""
    hub.turns = [
        {
            "speech_seconds": 1.0,
            "function_call": {"name": "get_weather", "arguments": '{"city": "Vienna"}'},
            "transcript": "It is sunny in Vienna.",
            "reply_seconds": 0.5,
        }
    ]
    calls: list[str] = []

    @function_tool
    async def get_weather(city: str) -> str:
        """Look up the current weather for a city.

        Args:
            city: The city name.
        """
        calls.append(city)
        return f"Sunny in {city}"

    model = RealtimeModel(api_key="test-urun-key", base_url=hub.v1_url)
    mic = QueuedAudioInput()
    sink = CapturingSink()
    session = AgentSession(llm=model)
    session.input.audio = mic
    session.output.audio = sink
    rec = Recorder(session)

    await session.start(agent=Agent(instructions=INSTRUCTIONS, tools=[get_weather]))
    await _feed_turn(mic, speech_seconds=1.0, lead_silence=0.3, tail_silence=0.6)
    await rec.wait("assistant_items", 1, timeout=30.0)
    await rec.wait("playouts", 1, timeout=30.0)

    mic.end()
    await session.aclose()
    await model.aclose()

    # -- one session.update, first, carrying the instructions and the tool
    first = hub.wire[0]
    assert first["type"] == "session.update", first
    assert "model" not in first["session"]
    assert first["session"]["instructions"] == INSTRUCTIONS
    (tool,) = first["session"]["tools"]
    assert tool["type"] == "function" and tool["name"] == "get_weather", tool
    assert tool["parameters"]["properties"]["city"]["type"] == "string", tool
    assert [e["type"] for e in hub.wire].count("session.update") == 1, hub.wire

    # -- the tool ran once with the server's arguments; its output went back
    assert calls == ["Vienna"], calls
    outputs = [e for e in hub.wire if e["type"] == "conversation.item.create"]
    output = {"type": "function_call_output", "call_id": "call_1", "output": "Sunny in Vienna"}
    assert outputs == [{"type": "conversation.item.create", "item": output}], outputs
    assert not any(e["type"] == "response.create" for e in hub.wire), hub.wire

    # -- the server's follow-up reply reached the history and the speaker
    assert hub.replies == ["It is sunny in Vienna."], hub.replies
    assert rec.assistant_items == ["It is sunny in Vienna."], rec.assistant_items
    assert sink.segments and sink.segments[-1].startswith(_reply_pcm(0.5))
    assert rec.errors == [], rec.errors


# -- failure handling: drops, malformed frames, generation closure ----------

_FAST_RETRY = APIConnectOptions(max_retry=1, retry_interval=0.2, timeout=5.0)


async def _push_speech(session) -> None:
    """One scripted utterance straight into a raw session: 1 s of speech and
    the 0.3 s of trailing silence the fake server's VAD waits for."""
    chunk_bytes = REPLY_SAMPLE_RATE // 10 * 2
    for pcm in (
        _speech_pcm(1.0, REPLY_SAMPLE_RATE),
        b"\x00\x00" * int(REPLY_SAMPLE_RATE * 0.3),
    ):
        for offset in range(0, len(pcm), chunk_bytes):
            data = pcm[offset : offset + chunk_bytes]
            session.push_audio(rtc.AudioFrame(data, REPLY_SAMPLE_RATE, 1, len(data) // 2))
            await asyncio.sleep(0.005)


async def _drain_audio(generation) -> int:
    """Consume a generation's audio to the end, counting the frames."""
    frames = 0
    async for message in generation.message_stream:
        async for _frame in message.audio_stream:
            frames += 1
    return frames


@pytest.mark.asyncio
async def test_drops_after_established_connections_are_retried(hub: FakeVoiceHub) -> None:
    """A connection reset on the send side is classified like the receive-side
    drop — retryable: two consecutive drops recover within max_retry=2 on the
    third connection, where the scripted turn then completes."""
    hub.drop_connections = {0, 1}
    conn_options = APIConnectOptions(max_retry=2, retry_interval=0.2, timeout=5.0)
    model = RealtimeModel(api_key="test-urun-key", base_url=hub.v1_url, conn_options=conn_options)
    mic = QueuedAudioInput()
    sink = CapturingSink()
    session = AgentSession(llm=model)
    session.input.audio = mic
    session.output.audio = sink
    rec = Recorder(session)

    await session.start(agent=Agent(instructions=INSTRUCTIONS))
    turn = hub.turns[0]
    await _feed_turn(mic, speech_seconds=turn["speech_seconds"], lead_silence=0.3, tail_silence=0.6)
    await rec.wait("assistant_items", 1, timeout=30.0)
    await rec.wait("playouts", 1, timeout=30.0)

    mic.end()
    await session.aclose()
    await model.aclose()

    # two drops, both retried; the third connection serves
    assert len(hub.upgrades) == 3, [u["model"] for u in hub.upgrades]
    # every connection is a fresh server session: each starts configured
    for conn_index in range(3):
        assert hub.wire_by_conn[conn_index][0] == {
            "type": "session.update",
            "session": {
                "type": "realtime",
                "instructions": INSTRUCTIONS,
                "tools": [],
                "tool_choice": "auto",
                "output_modalities": ["audio"],
            },
        }, (conn_index, hub.wire_by_conn[conn_index][:2])
    assert [error.recoverable for error in rec.errors] == [True, True], rec.errors
    # the turn still completed end to end after the recovery
    assert rec.assistant_items == [turn["transcript"]], rec.assistant_items
    assert len(sink.segments) == 1
    assert sink.segments[0].startswith(_reply_pcm(turn["reply_seconds"]))
    assert hub.ws_closed


@pytest.mark.asyncio
async def test_malformed_frames_are_dropped_without_logging_payloads(
    hub: FakeVoiceHub, caplog: pytest.LogCaptureFixture
) -> None:
    """A malformed server frame is skipped — the session lives on and the raw
    payload never reaches the logs."""
    hub.garbage_frames = 2
    model = RealtimeModel(api_key="test-urun-key", base_url=hub.v1_url)
    mic = QueuedAudioInput()
    sink = CapturingSink()
    session = AgentSession(llm=model)
    session.input.audio = mic
    session.output.audio = sink
    rec = Recorder(session)

    with caplog.at_level(logging.DEBUG, logger="livekit.plugins.urun"):
        await session.start(agent=Agent(instructions=INSTRUCTIONS))
        turn = hub.turns[0]
        await _feed_turn(
            mic, speech_seconds=turn["speech_seconds"], lead_silence=0.3, tail_silence=0.6
        )
        await rec.wait("assistant_items", 1, timeout=30.0)
        await rec.wait("playouts", 1, timeout=30.0)
        mic.end()
        await session.aclose()
        await model.aclose()

    # the session survived the malformed frames and completed the turn
    assert rec.assistant_items == [turn["transcript"]], rec.assistant_items
    assert rec.errors == [], rec.errors
    # the malformed frames were dropped loudly but payload-free
    payload = "not-json-at-all"
    for record in caplog.records:
        blob = record.getMessage() + "".join(str(arg) for arg in record.args)
        blob += json.dumps(record.__dict__, default=str)
        assert payload not in blob, f"payload leaked into a log record: {record.getMessage()}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [aiohttp.ClientConnectionResetError(), ConnectionError("Connection lost")]
)
async def test_send_side_reset_is_classified_retryable(hub: FakeVoiceHub, error: Exception) -> None:
    """A connection reset raised while sending surfaces as a retryable
    APIConnectionError — the same classification the receive side gets —
    instead of a fatal generic exception."""
    model = RealtimeModel(api_key="test-urun-key", base_url=hub.v1_url)

    class _ResetOnSend:
        """A socket that resets on send."""

        async def send_str(self, _data: str) -> None:
            raise error

    session = model.session()
    try:
        append = {"type": "input_audio_buffer.append", "audio": ""}
        with pytest.raises(APIConnectionError) as exc_info:
            await session._send_ws_event(_ResetOnSend(), append)
        assert exc_info.value.__cause__ is error
        assert exc_info.value.retryable
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_generation_closes_when_connection_drops_mid_reply(hub: FakeVoiceHub) -> None:
    """A drop two deltas into a reply ends the generation's streams instead of
    leaving them open forever."""
    hub.drop_mid_reply = True
    model = RealtimeModel(api_key="test-urun-key", base_url=hub.v1_url, conn_options=_FAST_RETRY)
    session = model.session()
    generations: list = []
    got_generation = asyncio.Event()
    session.on("generation_created", lambda ev: (generations.append(ev), got_generation.set()))
    try:
        await _push_speech(session)
        await asyncio.wait_for(got_generation.wait(), timeout=10.0)

        # the reply never completed: the drain must terminate on its own with
        # only the deltas that arrived before the drop
        frames = await asyncio.wait_for(_drain_audio(generations[0]), timeout=5.0)
        assert 0 < frames < 10, frames
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_a_new_response_closes_the_generation_it_replaces(hub: FakeVoiceHub) -> None:
    """A second response.created while the first reply is unfinished closes the
    first generation's streams, and the replacement completes normally."""
    hub.extra_response = True
    model = RealtimeModel(api_key="test-urun-key", base_url=hub.v1_url)
    session = model.session()
    generations: list = []
    session.on("generation_created", generations.append)
    try:
        await _push_speech(session)
        for _ in range(500):
            if len(generations) >= 2:
                break
            await asyncio.sleep(0.01)
        assert len(generations) == 2, len(generations)

        # the replaced generation's audio ends after the single delta that
        # arrived before the replacement, not at the reply's full length
        replaced_frames = await asyncio.wait_for(_drain_audio(generations[0]), timeout=5.0)
        assert 0 < replaced_frames < 10, replaced_frames
        # the replacement delivered its complete reply
        replacement_frames = await asyncio.wait_for(_drain_audio(generations[1]), timeout=5.0)
        assert replacement_frames == 3, replacement_frames
    finally:
        await session.aclose()
        await model.aclose()
    assert hub.ws_closed


@pytest.mark.asyncio
async def test_the_retry_budget_spends_when_connections_carry_no_traffic(
    hub: FakeVoiceHub,
) -> None:
    """A connection that dies before any event does not earn a fresh retry
    budget: repeated connect-and-die cycles exhaust max_retry and surface as an
    unrecoverable error instead of retrying forever."""
    hub.drop_before_traffic = {0, 1}
    model = RealtimeModel(api_key="test-urun-key", base_url=hub.v1_url, conn_options=_FAST_RETRY)
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    unrecoverable = asyncio.Event()
    session.on(
        "error",
        lambda ev: (errors.append(ev), None if ev.recoverable else unrecoverable.set()),
    )
    try:
        await asyncio.wait_for(unrecoverable.wait(), timeout=10.0)
    finally:
        assert len(hub.upgrades) == 2, hub.upgrades
        assert [error.recoverable for error in errors] == [True, False], errors
        assert hub.appended == [], "audio reached a connection that carried no traffic"
        with pytest.raises(APIConnectionError):
            await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_a_server_that_accepts_then_closes_exhausts_the_retry_budget(
    hub: FakeVoiceHub,
) -> None:
    """A server that takes each connection and its first audio, then closes it,
    serves nothing: the caller audio still streaming does not renew the retry
    budget, so max_retry ends the session."""
    hub.drop_connections = set(range(10))
    model = RealtimeModel(api_key="test-urun-key", base_url=hub.v1_url, conn_options=_FAST_RETRY)
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    unrecoverable = asyncio.Event()
    session.on(
        "error",
        lambda ev: (errors.append(ev), None if ev.recoverable else unrecoverable.set()),
    )

    async def _stream_caller_audio() -> None:
        while True:
            session.push_audio(rtc.AudioFrame(b"\x00\x00" * 480, REPLY_SAMPLE_RATE, 1, 480))
            await asyncio.sleep(0.02)

    caller = asyncio.create_task(_stream_caller_audio())
    try:
        await asyncio.wait_for(unrecoverable.wait(), timeout=10.0)
    finally:
        await cancel_and_wait(caller)
        assert len(hub.upgrades) == 2, len(hub.upgrades)
        assert [error.recoverable for error in errors] == [True, False], errors
        with pytest.raises(APIConnectionError):
            await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_a_connection_that_stayed_up_renews_the_retry_budget(
    hub: FakeVoiceHub,
) -> None:
    """Losing a connection that had been listening for a while starts the retry
    budget over: two such losses recover even with max_retry=1."""
    hub.drop_connections = {0, 1}
    model = RealtimeModel(api_key="test-urun-key", base_url=hub.v1_url, conn_options=_FAST_RETRY)
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    await session.update_instructions(INSTRUCTIONS)

    async def _configured(conn_index: int) -> None:
        while conn_index not in hub.wire_by_conn:
            await asyncio.sleep(0.01)

    for conn_index in range(2):
        await asyncio.wait_for(_configured(conn_index), timeout=10.0)
        await asyncio.sleep(10.0)
        # the server aborts the connection on this append
        session.push_audio(rtc.AudioFrame(b"\x00\x00" * 480, REPLY_SAMPLE_RATE, 1, 480))
    await asyncio.wait_for(_configured(2), timeout=10.0)

    assert [error.recoverable for error in errors] == [True, True], errors
    await session.aclose()
    await model.aclose()


@pytest.mark.asyncio
async def test_aclose_drains_queued_events_across_a_connection_loss(
    hub: FakeVoiceHub,
) -> None:
    """aclose() during a connection loss keeps the retry loop alive until the
    queued appends are delivered, instead of exiting with the queue unsent and
    hiding the loss from the aclose() caller."""
    hub.drop_connections = {0}
    model = RealtimeModel(api_key="test-urun-key", base_url=hub.v1_url, conn_options=_FAST_RETRY)
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    got_error = asyncio.Event()
    session.on("error", lambda ev: (errors.append(ev), got_error.set()))
    try:
        # the first append reaches the server, which then aborts the transport
        session.push_audio(rtc.AudioFrame(b"\x00\x00" * 480, REPLY_SAMPLE_RATE, 1, 480))
        await asyncio.wait_for(got_error.wait(), timeout=10.0)
        assert [error.recoverable for error in errors] == [True], errors
    finally:
        # appends queue up while the session is down, and aclose() lands inside
        # the retry sleep — only a reconnect can still deliver them
        for _ in range(4):
            session.push_audio(rtc.AudioFrame(b"\x00\x00" * 480, REPLY_SAMPLE_RATE, 1, 480))
        await session.aclose()
        # the graceful close handshake must be complete before the model tears
        # down; the server replies a moment after aclose() unblocks, so poll
        for _ in range(200):
            if hub.conn_closed.get(1):
                break
            await asyncio.sleep(0.01)
        replacement_closed = hub.conn_closed.get(1) is True
        await model.aclose()

    # the drain reconnected and delivered every queued append
    assert replacement_closed, hub.conn_closed
    assert len(hub.upgrades) == 2, hub.upgrades
    assert len(hub.appended) == 5, len(hub.appended)
    assert hub.ws_closed


@pytest.mark.asyncio
async def test_an_event_pulled_for_send_is_replayed_on_the_reconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An event the send task pulled off the channel right before the socket
    reset is replayed on the reconnect: the channel no longer holds it and the
    dead socket never took it, so without parking it the event vanishes."""
    attempts: list = []
    sent: list[dict] = []

    class _DyingFirstSocket:
        """The first connection resets on send; later ones record their sends."""

        async def send_str(self, data: str) -> None:
            if len(attempts) == 1:
                raise ConnectionError("reset")
            sent.append(json.loads(data))

        async def receive(self):
            await asyncio.get_running_loop().create_future()  # never resolves

        async def close(self) -> None:
            pass

    async def _fake_create_ws_conn(self) -> _DyingFirstSocket:
        socket = _DyingFirstSocket()
        attempts.append(socket)
        return socket

    monkeypatch.setattr(RealtimeSession, "_create_ws_conn", _fake_create_ws_conn)

    model = RealtimeModel(api_key="test-urun-key", conn_options=_FAST_RETRY)
    session = model.session()
    try:
        for _ in range(100):
            if attempts:
                break
            await asyncio.sleep(0.01)
        assert attempts, "the session never connected"

        # the append is pulled off the channel, the send resets, and the
        # reconnect must replay it rather than lose it
        session.push_audio(rtc.AudioFrame(b"\x00\x00" * 480, REPLY_SAMPLE_RATE, 1, 480))
        for _ in range(500):
            if len(sent) >= 1:
                break
            await asyncio.sleep(0.01)

        assert len(sent) == 1, sent
        assert sent[0]["type"] == "input_audio_buffer.append", sent
        assert len(attempts) == 2, "the failed send never triggered a reconnect"
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_aclose_is_bounded_when_the_server_stops_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A peer that stops reading without closing holds a send forever:
    aclose() gives the queued events the connection timeout to drain, then
    closes the connection, fails the pending replies and reports the loss."""
    stalled = asyncio.Event()

    class _StalledSocket:
        async def send_str(self, data: str) -> None:
            stalled.set()
            await asyncio.get_running_loop().create_future()  # backpressure forever

        async def receive(self):
            await asyncio.get_running_loop().create_future()  # never resolves

        async def close(self) -> None:
            await asyncio.get_running_loop().create_future()  # no close handshake

    async def _fake_create_ws_conn(self) -> _StalledSocket:
        return _StalledSocket()

    monkeypatch.setattr(RealtimeSession, "_create_ws_conn", _fake_create_ws_conn)

    options = APIConnectOptions(max_retry=1, retry_interval=0.2, timeout=1.0)
    model = RealtimeModel(api_key="test-urun-key", conn_options=options)
    session = model.session()
    try:
        session.push_audio(rtc.AudioFrame(b"\x00\x00" * 480, REPLY_SAMPLE_RATE, 1, 480))
        reply = session.generate_reply()
        await asyncio.wait_for(stalled.wait(), timeout=5)

        with pytest.raises(APIConnectionError, match="unsent"):
            await asyncio.wait_for(session.aclose(), timeout=5)
        assert session._main_atask.done()
        with pytest.raises(llm.RealtimeError, match="closed"):
            await reply
    finally:
        await model.aclose()


@pytest.mark.asyncio
async def test_typed_user_input_is_answered_as_a_turn(hub: FakeVoiceHub) -> None:
    """A typed user message reaches the server as an input_text item, which
    the server answers like speech. The history the agent starts with and the
    caller turns the server transcribed are not sent back."""
    hub.turns = [
        {
            "speech_seconds": 1.0,
            "heard": "Which platform?",
            "transcript": "Platform seven.",
            "reply_seconds": 0.5,
        },
        {"transcript": "At nine.", "reply_seconds": 0.5},
    ]
    model = RealtimeModel(api_key="test-urun-key", base_url=hub.v1_url)
    mic = QueuedAudioInput()
    sink = CapturingSink()
    session = AgentSession(llm=model)
    session.input.audio = mic
    session.output.audio = sink
    rec = Recorder(session)

    history = llm.ChatContext.empty()
    history.add_message(role="user", content="An earlier question.")
    history.add_message(role="assistant", content="An earlier answer.")
    agent = Agent(instructions=INSTRUCTIONS, chat_ctx=history)
    await session.start(agent=agent)

    # a spoken turn, then the whole chat context synced back: its history
    # and the server's own transcript of the caller stay off the wire
    turn = hub.turns[0]
    await _feed_turn(mic, speech_seconds=turn["speech_seconds"], lead_silence=0.3, tail_silence=0.6)
    await rec.wait("assistant_items", 1, timeout=30.0)
    await rec.wait("playouts", 1, timeout=30.0)
    await agent.update_chat_ctx(agent.chat_ctx.copy())

    # a typed turn: the server answers it like speech
    session.generate_reply(user_input="When does it leave?")
    await rec.wait("assistant_items", 2, timeout=30.0)
    await rec.wait("playouts", 2, timeout=30.0)

    mic.end()
    await session.aclose()
    await model.aclose()

    items = [e["item"] for e in hub.wire if e["type"] == "conversation.item.create"]
    assert items == [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "When does it leave?"}],
        }
    ], items
    assert hub.typed == ["When does it leave?"], hub.typed
    assert rec.assistant_items == ["Platform seven.", "At nine."], rec.assistant_items
    assert rec.errors == [], rec.errors


@pytest.mark.asyncio
async def test_an_agent_speaks_first_by_adding_a_user_message(hub: FakeVoiceHub) -> None:
    """The README's way to open a conversation: a user message added on enter
    reaches the server as a turn it answers, with no caller audio and no
    response.create."""
    hub.turns = [{"transcript": "Hello, how can I help?", "reply_seconds": 0.5}]

    class Greeter(Agent):
        async def on_enter(self) -> None:
            chat_ctx = self.chat_ctx.copy()
            chat_ctx.add_message(role="user", content="Greet the user.")
            await self.update_chat_ctx(chat_ctx)

    model = RealtimeModel(api_key="test-urun-key", base_url=hub.v1_url)
    sink = CapturingSink()
    session = AgentSession(llm=model)
    session.output.audio = sink
    rec = Recorder(session)

    await session.start(agent=Greeter(instructions=INSTRUCTIONS))
    await rec.wait("assistant_items", 1, timeout=30.0)
    await rec.wait("playouts", 1, timeout=30.0)

    await session.aclose()
    await model.aclose()

    assert hub.typed == ["Greet the user."], hub.typed
    assert [e["type"] for e in hub.wire] == ["session.update", "conversation.item.create"], hub.wire
    assert rec.assistant_items == ["Hello, how can I help?"], rec.assistant_items
    assert rec.errors == [], rec.errors


@pytest.mark.asyncio
async def test_reply_instructions_are_refused_and_nothing_is_sent(hub: FakeVoiceHub) -> None:
    """The server starts its replies on its own and takes no per-reply
    configuration, so generate_reply(instructions=...) fails at once."""
    model = RealtimeModel(api_key="test-urun-key", base_url=hub.v1_url)
    session = model.session()
    try:
        await asyncio.wait_for(session.wait_until_ready(), timeout=5)
        with pytest.raises(llm.RealtimeError, match="instructions"):
            await session.generate_reply(instructions="Greet the caller.")
        session.push_audio(rtc.AudioFrame(b"\x00\x00" * 480, REPLY_SAMPLE_RATE, 1, 480))
        for _ in range(100):
            if hub.wire:
                break
            await asyncio.sleep(0.01)
        assert [e["type"] for e in hub.wire] == ["input_audio_buffer.append"], hub.wire
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_a_refused_generate_reply_fails_at_once_with_the_servers_message(
    hub: FakeVoiceHub,
) -> None:
    """A server that decides its own turns refuses response.create: the waiting
    generate_reply() fails with that refusal instead of timing out."""
    hub.refuse_replies = True
    model = RealtimeModel(api_key="test-urun-key", base_url=hub.v1_url)
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    try:
        with pytest.raises(llm.RealtimeError, match="decides its own turns") as refused:
            # well inside the 10 s generate_reply gives a silent server
            await asyncio.wait_for(session.generate_reply(), timeout=5.0)
        assert refused.value.code == "duplex_engine_owns_turns"
        assert "add a user message with agent.update_chat_ctx()" in str(refused.value)
        assert [error.recoverable for error in errors] == [True], errors
    finally:
        await session.aclose()
        await model.aclose()


def _error_session(**futures: asyncio.Future) -> tuple[_SessionDouble, list]:
    errors: list[llm.RealtimeModelError] = []
    session = _SessionDouble(
        _generate_reply_futures=dict(futures),
        _realtime_model=SimpleNamespace(label="urun"),
        emit=lambda _, ev: errors.append(ev),
    )
    return session, errors


@pytest.mark.parametrize("nested", [True, False], ids=["nested", "top-level"])
def test_a_server_error_keeps_its_code_and_message(nested: bool) -> None:
    """The server nests an error under ``error``; a flat one reads the same."""
    body = {"code": "turn_lane_fault", "message": "the turn lane failed"}
    session, errors = _error_session()
    event = {"type": "error", "error": body} if nested else {"type": "error", **body}

    RealtimeSession._handle_event(session, event)

    (error,) = errors
    assert (error.error.code, str(error.error)) == ("turn_lane_fault", "the turn lane failed")


@pytest.mark.asyncio
async def test_a_refusal_fails_only_the_reply_request_it_answers() -> None:
    """A refusal naming its client event fails that request. The self-turning
    refusal names none and fails the newest pending one: an earlier request may
    still be waiting for the server's own reply. Other errors fail none."""
    loop = asyncio.get_running_loop()
    first, second, third = (loop.create_future() for _ in range(3))
    session, _ = _error_session(first=first, second=second, third=third)

    def _refuse(**body: str) -> None:
        RealtimeSession._handle_event(session, {"type": "error", "error": body})

    _refuse(code="turn_lane_fault", message="the turn lane failed")
    assert not any(f.done() for f in (first, second, third))
    _refuse(code="invalid_value", message="bad", event_id="second")
    assert second.done() and not first.done() and not third.done()
    _refuse(code="duplex_engine_owns_turns", message="not accepted")
    assert third.done() and not first.done()
    for future in (second, third):
        assert isinstance(future.exception(), llm.RealtimeError)


@pytest.mark.asyncio
@pytest.mark.parametrize("sample_rate", [REPLY_SAMPLE_RATE, INPUT_SAMPLE_RATE])
async def test_stereo_input_is_mixed_down_to_mono(hub: FakeVoiceHub, sample_rate: int) -> None:
    """A stereo input becomes 24 kHz mono, at the session's rate or resampled
    to it: 200 ms of input is at most 200 ms of appended audio."""
    model = RealtimeModel(api_key="test-urun-key", base_url=hub.v1_url)
    session = model.session()
    try:
        samples = sample_rate // 50  # 20 ms per channel
        frame_pcm = struct.pack("<hh", 1000, 3000) * samples
        out: list[rtc.AudioFrame] = []
        for _ in range(10):
            out.extend(session._resample_audio(rtc.AudioFrame(frame_pcm, sample_rate, 2, samples)))

        assert all(f.num_channels == 1 and f.sample_rate == REPLY_SAMPLE_RATE for f in out)
        total = sum(f.samples_per_channel for f in out)
        expected = REPLY_SAMPLE_RATE // 5
        assert expected * 0.8 <= total <= expected, total
        if sample_rate == REPLY_SAMPLE_RATE:
            # the channels averaged, sample for sample
            assert b"".join(f.data.tobytes() for f in out) == struct.pack("<h", 2000) * expected
    finally:
        await session.aclose()
        await model.aclose()


class _SessionDouble(SimpleNamespace):
    """A session shaped like the real one, with its handlers bound to this
    instance — the transcript events are unit-tested without a socket."""

    def __getattr__(self, name: str):
        return getattr(RealtimeSession, name).__get__(self, type(self))


def _reply_generation() -> tuple[_ResponseGeneration, _MessageGeneration]:
    generations = _ResponseGeneration(
        message_ch=Chan(), function_ch=Chan(), messages={}, _created_timestamp=0.0
    )
    item = _MessageGeneration(
        message_id="item_1",
        text_ch=Chan(),
        audio_ch=Chan(),
        modalities=asyncio.get_running_loop().create_future(),
    )
    generations.messages["item_1"] = item
    return generations, item


def _feed(session: SimpleNamespace, *events: dict) -> list[str]:
    for event in events:
        RealtimeSession._handle_event(session, event)
    pieces: list[str] = []
    item = session._current_generation.messages["item_1"]
    while not item.text_ch.empty():
        pieces.append(item.text_ch.recv_nowait())
    return pieces


@pytest.mark.asyncio
async def test_transcript_deltas_stream_the_interim_text_and_the_done_does_not_repeat_it() -> None:
    """The spoken transcript streams as interim deltas; the `.done` that
    follows carries the whole text and must not send it a second time."""
    generations, _item = _reply_generation()
    session = _SessionDouble(_current_generation=generations, _transcript_delta_items=set())

    pieces = _feed(
        session,
        {
            "type": "response.output_audio_transcript.delta",
            "item_id": "item_1",
            "delta": "Platform ",
        },
        {
            "type": "response.output_audio_transcript.delta",
            "item_id": "item_1",
            "delta": "seven.",
        },
        {
            "type": "response.output_audio_transcript.done",
            "item_id": "item_1",
            "transcript": "Platform seven.",
        },
    )

    assert pieces == ["Platform ", "seven."]


@pytest.mark.asyncio
async def test_a_done_only_reply_still_publishes_its_whole_text() -> None:
    """A server that sends only the final transcript (no deltas) keeps the
    original behaviour: the `.done` text is the reply's text."""
    generations, _item = _reply_generation()
    session = _SessionDouble(_current_generation=generations, _transcript_delta_items=set())

    pieces = _feed(
        session,
        {
            "type": "response.output_audio_transcript.done",
            "item_id": "item_1",
            "transcript": "Platform seven.",
        },
    )

    assert pieces == ["Platform seven."]


@pytest.mark.asyncio
async def test_the_reply_text_streamed_twice_by_the_server_is_published_once() -> None:
    """The deployed wire streams each reply's text twice, as
    `response.output_text.delta` and as `response.output_audio_transcript.delta`,
    interleaved; the reply's text is the audio transcript alone."""
    generations, _item = _reply_generation()
    session = _SessionDouble(_current_generation=generations, _transcript_delta_items=set())

    pieces = _feed(
        session,
        {"type": "response.output_text.delta", "item_id": "item_1", "delta": "Platform "},
        {
            "type": "response.output_audio_transcript.delta",
            "item_id": "item_1",
            "delta": "Platform ",
        },
        {"type": "response.output_text.delta", "item_id": "item_1", "delta": "seven."},
        {"type": "response.output_audio_transcript.delta", "item_id": "item_1", "delta": "seven."},
        {"type": "response.output_text.done", "item_id": "item_1", "text": "Platform seven."},
        {
            "type": "response.output_audio_transcript.done",
            "item_id": "item_1",
            "transcript": "Platform seven.",
        },
    )

    assert "".join(pieces) == "Platform seven."


@pytest.mark.asyncio
async def test_a_configured_session_is_ready_on_session_updated_not_session_created() -> None:
    """The server may queue a new session before it listens: a configured
    session is ready on the server's session.updated, an unconfigured one on
    its session.created."""

    def _session(instructions: str | None) -> _SessionDouble:
        return _SessionDouble(
            _ready=asyncio.Event(),
            _instructions=instructions,
            _tools=llm.ToolContext.empty(),
            _tool_choice=None,
            _configured=False,
        )

    configured, bare = _session(INSTRUCTIONS), _session(None)
    for session in (configured, bare):
        RealtimeSession._handle_event(session, {"type": "session.queued"})
        RealtimeSession._handle_event(session, {"type": "session.created", "session": {}})
    assert bare._ready.is_set()
    assert not configured._ready.is_set()

    RealtimeSession._handle_event(configured, {"type": "session.updated", "session": {}})
    await asyncio.wait_for(configured.wait_until_ready(), timeout=1)
