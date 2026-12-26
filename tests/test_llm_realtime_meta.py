"""Meta Muse Realtime Voice realtime model, against an in-memory fake of its WebSocket.

No sockets: a fake aiohttp session hands out in-memory WebSockets whose server side each
test plays, on a virtual-time loop.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections import deque
from collections.abc import Callable
from typing import Annotated, Any, Literal, cast
from urllib.parse import parse_qs, urlparse

import aiohttp
import jsonschema
import pytest
from multidict import CIMultiDict, CIMultiDictProxy
from pydantic import BaseModel, Field
from yarl import URL

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentSession,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    RunContext,
    function_tool,
    llm,
)
from livekit.agents.llm._realtime import meta as realtime_model, meta_api as proto
from livekit.agents.metrics import LLMMetrics, RealtimeModelMetrics
from livekit.agents.metrics.usage import ModelUsageCollector
from livekit.agents.voice.speech_handle import INTERRUPTION_TIMEOUT

from .fake_io import FakeAudioOutput

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]

API_KEY = "test-key"
FAST_RETRY = APIConnectOptions(max_retry=2, retry_interval=0.5, timeout=5)
NO_RETRY = APIConnectOptions(max_retry=0, retry_interval=0.5, timeout=5)
# 20 ms of 24 kHz PCM16
AUDIO_CHUNK = base64.b64encode(b"\x01\x00" * 480).decode()


# ---------------------------------------------------------------------------
# Fake Muse Realtime Voice
# ---------------------------------------------------------------------------


class FakeSocket:
    """The client end of one connection, as the plugin uses it; the test plays the server."""

    def __init__(self, server: FakeMuse, url: str, headers: dict[str, str]) -> None:
        self.server = server
        self.url = url
        self.headers = headers
        self.handshake: dict[str, Any] | None = None
        self.events: list[dict[str, Any]] = []  # client events after the handshake
        self.closed = False
        self.close_code: int | None = None
        # role of the newest conversation item, as the server sees it
        self.last_role: str | None = None
        # ids of the conversation's items, and the response in progress
        self.items: set[str] = set()
        self.active_response: str | None = None
        self._incoming: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()
        self._sent = 0

    async def send_str(self, data: str) -> None:
        if self.closed:
            raise ConnectionResetError("socket closed")
        payload = json.loads(data)
        if self.handshake is None:
            self.handshake = payload
            self.server.on_handshake(self)
            return
        # every client event uses the envelope
        assert payload["event_id"] and payload["type"] == payload["message"]["type"]
        self.events.append(payload)
        self.server.on_client_event(self, payload)

    async def receive(self, timeout: float | None = None) -> aiohttp.WSMessage:
        return await self._incoming.get()

    async def close(self, *, code: int = 1000, message: bytes = b"") -> bool:
        if not self.closed:
            self.closed = True
            self.close_code = code
            self._incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None))
        return True

    def emit(self, event_type: str, **payload: Any) -> None:
        """Send a server event."""
        self._sent += 1
        chunk = {
            "event_id": f"event_{self._sent}",
            "type": event_type,
            "message": {"type": event_type, **payload},
        }
        self._incoming.put_nowait(
            aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(chunk), None)
        )
        if event_type == "conversation.item.added":
            self.last_role = payload["item"].get("role")
            if item_id := payload["item"].get("id"):
                self.items.add(item_id)
        elif event_type == "response.created":
            self.active_response = payload["response"]["id"]
        elif event_type == "response.done":
            self.active_response = None

    def accept(self) -> None:
        """Answer a handshake held with FakeMuse.hold_handshakes."""
        self.emit("session.created", session={})

    def server_close(self, code: int) -> None:
        self.closed = True
        self.close_code = code
        self._incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, code, ""))

    def of_type(self, event_type: str) -> list[dict[str, Any]]:
        return [e["message"] for e in self.events if e["type"] == event_type]


class FakeMuse:
    """Stands in for the aiohttp session: hands out FakeSockets and answers handshakes."""

    def __init__(self) -> None:
        self.sockets: list[FakeSocket] = []
        self.connect_kwargs: list[dict[str, Any]] = []
        self.connect_errors: deque[BaseException] = deque()
        self.reject_handshake: dict[str, Any] | None = None
        self.handshake_errors: deque[dict[str, Any]] = deque()  # one per handshake
        self.close_after_handshake: int | None = None
        self.hold_handshakes = False  # answer them with FakeSocket.accept()
        # the RESPONSES backend model session.created reports, as the server does
        self.responses_model: str | None = None
        # like the server, refuse a response.create with nothing new since an assistant turn
        self.reject_empty_turns = True
        self.reject_next_response_creates = 0
        self.on_event: Callable[[FakeSocket, dict[str, Any]], None] | None = None

    async def ws_connect(self, url: str, **kwargs: Any) -> FakeSocket:
        self.connect_kwargs.append(kwargs)
        if self.connect_errors:
            raise self.connect_errors.popleft()
        ws = FakeSocket(self, url, dict(kwargs.get("headers") or {}))
        self.sockets.append(ws)
        return ws

    def on_handshake(self, ws: FakeSocket) -> None:
        error = self.handshake_errors.popleft() if self.handshake_errors else self.reject_handshake
        if error is not None:
            ws.emit("error", error=error)
            ws.server_close(1011 if error["type"] == "server_error" else 1008)
            return
        history = (ws.handshake or {})["session"].get("preseeded_history") or []
        ws.last_role = history[-1]["role"] if history else None
        if self.hold_handshakes:
            return
        created: dict[str, Any] = {"id": f"sess_{len(self.sockets)}"}
        if self.responses_model:
            created["delegation"] = {"responses": {"model": self.responses_model}}
        ws.emit("session.created", session=created)
        if self.close_after_handshake is not None:
            ws.server_close(self.close_after_handshake)

    def on_client_event(self, ws: FakeSocket, event: dict[str, Any]) -> None:
        message = event["message"]
        delegation = (ws.handshake or {})["session"].get("delegation") or {}
        if event["type"] == "conversation.item.delete" or (
            event["type"] == "conversation.item.create" and message["item"].get("type") == "message"
        ):
            # the launch API takes no user or assistant text items and no deletes
            ws.emit(
                "error",
                error={
                    "type": "invalid_request_error",
                    "message": f"{event['type']} isn't supported for this item",
                    "event_id": event["event_id"],
                },
            )
        elif (
            delegation.get("type") == "RESPONSES"
            and message.get("item", {}).get("role") == "delegation_output"
        ):
            # with RESPONSES delegation the server refuses a delegation result
            ws.emit(
                "error",
                error={
                    "type": "invalid_request_error",
                    "message": "refused with RESPONSES delegation",
                    "event_id": event["event_id"],
                },
            )
        elif event["type"] == "conversation.item.create":
            length = sum(len(part.get("text", "")) for part in message["item"]["content"])
            if length > 4000:
                ws.emit(
                    "error",
                    error={
                        "type": "invalid_request_error",
                        "code": "string_above_max_length",
                        "message": f"item.content is {length} characters; the limit is 4000",
                        "param": "item.content",
                        "event_id": event["event_id"],
                    },
                )
            else:
                # the server announces every item it adds, under the client's id if it gave one
                item = {"id": f"item_{len(ws.events)}", **message["item"]}
                ws.emit("conversation.item.added", item=item)
                ws.emit("conversation.item.done", item=item)
        elif event["type"] == "response.cancel":
            target = message.get("response_id")
            if ws.active_response is None or (target and target != ws.active_response):
                # refused without naming the client event
                ws.emit(
                    "error",
                    error={"type": "server_error", "message": "No active response to cancel"},
                )
        elif event["type"] == "response.create":
            refusal = None
            if self.reject_next_response_creates > 0:
                self.reject_next_response_creates -= 1
                refusal = "refused for the test"
            elif self.reject_empty_turns and ws.last_role == "assistant":
                refusal = (
                    "An assistant turn needs a user turn or non-thinking context since the "
                    "previous assistant turn"
                )
            if refusal:
                ws.emit(
                    "error",
                    error={
                        "type": "invalid_request_error",
                        "message": refusal,
                        "event_id": event["event_id"],
                    },
                )
        if self.on_event is not None:
            self.on_event(ws, event)

    @property
    def ws(self) -> FakeSocket:
        return self.sockets[-1]

    @property
    def handshakes(self) -> list[dict[str, Any]]:
        return [s.handshake for s in self.sockets if s.handshake is not None]


def user_turn(ws: FakeSocket, item_id: str, transcript: str) -> None:
    """A turn the server detected, with its transcript in two deltas, padded as the server does."""
    ws.emit("input_audio_buffer.speech_started", item_id=item_id, audio_start_ms=0)
    ws.emit("input_audio_buffer.speech_stopped", item_id=item_id, audio_end_ms=900)
    ws.emit(
        "conversation.item.added",
        item={"id": item_id, "type": "message", "role": "user", "content": []},
    )
    head, tail = transcript.split(" ", 1)
    for delta in (f" {head} ", tail):
        ws.emit("conversation.item.input_audio_transcription.delta", item_id=item_id, delta=delta)
    ws.emit(
        "conversation.item.input_audio_transcription.completed",
        item_id=item_id,
        content_index=0,
        transcript=f" {transcript} ",
    )


def reply(
    ws: FakeSocket,
    response_id: str,
    text: str,
    *,
    done: bool = True,
    usage: dict[str, int] | None = None,
) -> None:
    """A spoken reply: two audio chunks and its transcript."""
    where = {"response_id": response_id, "item_id": f"item_{response_id}"}
    ws.emit("response.created", response={"id": response_id, "status": "in_progress"})
    ws.emit(
        "conversation.item.added",
        item={"id": where["item_id"], "type": "message", "role": "assistant", "content": []},
    )
    for _ in range(2):
        ws.emit("response.output_audio.delta", **where, delta=AUDIO_CHUNK)
    ws.emit("response.output_audio_transcript.delta", **where, delta=text)
    if done:
        ws.emit(
            "response.done",
            response={"id": response_id, "status": "completed", "usage": usage or {}},
        )


class Recorder:
    def __init__(self, session: realtime_model.RealtimeSession) -> None:
        self.events: list[tuple[str, Any]] = []
        for name in (
            "input_speech_started",
            "input_speech_stopped",
            "input_audio_transcription_completed",
            "generation_created",
            "metrics_collected",
            "session_reconnected",
            "error",
        ):
            session.on(name, lambda ev, name=name: self.events.append((name, ev)))

    def of(self, name: str) -> list[Any]:
        return [ev for n, ev in self.events if n == name]

    @property
    def generations(self) -> list[llm.GenerationCreatedEvent]:
        return self.of("generation_created")

    @property
    def errors(self) -> list[llm.RealtimeModelError]:
        return self.of("error")

    @property
    def response_metrics(self) -> list[RealtimeModelMetrics]:
        # connection metrics carry no request id
        return [
            m
            for m in self.of("metrics_collected")
            if isinstance(m, RealtimeModelMetrics) and m.request_id
        ]

    @property
    def delegation_metrics(self) -> list[LLMMetrics]:
        return [m for m in self.of("metrics_collected") if isinstance(m, LLMMetrics)]


async def settle() -> None:
    """Let everything runnable run (virtual time stands still until the loop is idle)."""
    await asyncio.sleep(0.01)


async def drain(
    gen: llm.GenerationCreatedEvent,
) -> tuple[str, list[rtc.AudioFrame], list[llm.FunctionCall]]:
    async def _drain() -> tuple[str, list[rtc.AudioFrame], list[llm.FunctionCall]]:
        text, frames = "", []
        async for msg in gen.message_stream:
            text += "".join([t async for t in msg.text_stream])
            frames += [f async for f in msg.audio_stream]
        return text, frames, [c async for c in gen.function_stream]

    return await asyncio.wait_for(_drain(), 5)


def make_model(server: FakeMuse, **kwargs: Any) -> realtime_model.RealtimeModel:
    kwargs.setdefault("api_key", API_KEY)
    kwargs.setdefault("conn_options", FAST_RETRY)
    return realtime_model.RealtimeModel(http_session=cast(aiohttp.ClientSession, server), **kwargs)


async def start(
    server: FakeMuse,
    *,
    instructions: str = "You are a helpful assistant.",
    tools: list[llm.Tool] | None = None,
    chat_ctx: llm.ChatContext | None = None,
    turn_detection_disabled: bool = False,
    **kwargs: Any,
) -> tuple[realtime_model.RealtimeSession, Recorder]:
    """A session configured the way AgentActivity configures it."""
    session = make_model(server, **kwargs).session(turn_detection_disabled=turn_detection_disabled)
    rec = Recorder(session)
    await session._update_session(
        instructions=instructions,
        chat_ctx=chat_ctx or llm.ChatContext.empty(),
        tools=tools or [],
    )
    await settle()
    return session, rec


@function_tool
async def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return f"sunny in {city}"


@function_tool
async def get_time(city: str, unit: str | None = None) -> str:
    """Get the local time in a city."""
    return "noon"


@function_tool
async def delegate(request: str) -> str:
    """Hand the user's request to the order system."""
    return "order 42 ships tomorrow"


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_exports_defaults_and_capabilities() -> None:
    model = realtime_model.RealtimeModel(api_key=API_KEY)

    assert model.model == "muse-realtime-voice-1.0" and model.provider == "Meta"
    assert model._opts.url == realtime_model.DEFAULT_URL == "wss://api.meta.ai/v1/voice/realtime"
    caps = model.capabilities
    assert caps.turn_detection and caps.can_disable_turn_detection and caps.user_transcription
    assert caps.auto_tool_reply_generation and caps.audio_output
    assert caps.mutable_instructions and caps.mutable_tools and caps.mutable_chat_context
    assert caps.message_truncation and not caps.manual_function_calls
    assert not caps.per_response_tool_choice and not getattr(caps, "eager_tool_outputs", False)
    manual = realtime_model.RealtimeModel(api_key=API_KEY, turn_detection="manual_endpointing")
    assert manual.capabilities.turn_detection is False


def test_api_key_resolution_and_bare_form(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "model-key")
    monkeypatch.setenv("META_API_KEY", "meta-key")
    assert realtime_model.RealtimeModel(api_key=" explicit ")._opts.access_token == "explicit"
    assert realtime_model.RealtimeModel()._opts.access_token == "model-key"
    monkeypatch.setenv("MODEL_API_KEY", "  ")
    assert realtime_model.RealtimeModel()._opts.access_token == "meta-key"

    # sent bare: a leading Bearer prefix, whatever its case and spacing, is stripped
    assert realtime_model.RealtimeModel(api_key="bearer   k ")._opts.access_token == "k"
    with pytest.raises(ValueError, match="token after Bearer"):
        realtime_model.RealtimeModel(api_key="Bearer")


def test_explicit_empty_api_key_does_not_fall_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "model-key")
    monkeypatch.setenv("META_API_KEY", "meta-key")
    with pytest.raises(ValueError, match="MODEL_API_KEY or META_API_KEY"):
        realtime_model.RealtimeModel(api_key=" ")

    monkeypatch.delenv("MODEL_API_KEY")
    monkeypatch.delenv("META_API_KEY")
    with pytest.raises(ValueError, match="MODEL_API_KEY or META_API_KEY"):
        realtime_model.RealtimeModel()


async def test_access_token_is_sent_verbatim() -> None:
    server = FakeMuse()
    session, _ = await start(server, access_token="token  as-is")

    assert server.ws.handshake is not None
    assert server.ws.handshake["authorization"] == {"access_token": "token  as-is"}
    with pytest.raises(ValueError, match="access_token"):
        realtime_model.RealtimeModel(access_token=" ")
    await session.aclose()


@pytest.mark.parametrize(
    "url",
    [
        "ws://api.meta.ai/v1/voice/realtime",
        "https://api.meta.ai/v1/voice/realtime",
        "/v1/voice/realtime",
        "wss://user:secret@api.meta.ai/v1/voice/realtime",
        "wss://api.meta.ai/v1/voice/realtime#fragment",
    ],
)
def test_rejects_insecure_or_relative_urls(url: str) -> None:
    with pytest.raises(ValueError, match="wss://"):
        realtime_model.RealtimeModel(api_key=API_KEY, url=url)


def test_ws_is_accepted_for_localhost_only() -> None:
    for url in (
        "ws://localhost:8765/v1/voice/realtime",
        "ws://127.0.0.1:8765/v1/voice/realtime",
        "ws://[::1]:8765/v1/voice/realtime",
        "wss://muse.example.com/v1/voice/realtime",
    ):
        assert realtime_model.RealtimeModel(api_key=API_KEY, url=url)._opts.url == url
    with pytest.raises(ValueError, match="localhost only"):
        realtime_model.RealtimeModel(api_key=API_KEY, url="ws://localhost.example.com/realtime")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"voice": " "},
        {"endpointing_delay_ms": 300},
        {"endpointing_delay_ms": 1500},
        {"turn_detection": "manual_endpointing", "endpointing_delay_ms": 600},
        {"reasoning_effort": "minimal"},
    ],
    ids=[
        "voice",
        "endpointing-delay",
        "endpointing-delay-1500",
        "delay-without-native-vad",
        "reasoning-effort",
    ],
)
def test_invalid_session_values_fail_at_construction(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        realtime_model.RealtimeModel(api_key=API_KEY, **kwargs)


def test_any_voice_name_is_sent_as_is(caplog: pytest.LogCaptureFixture) -> None:
    # the server checks the voice name itself, so the plugin passes any name through without a
    # warning
    with caplog.at_level(logging.WARNING):
        model = realtime_model.RealtimeModel(api_key=API_KEY, voice="made-up-voice")
        realtime_model.RealtimeModel(api_key=API_KEY, voice="another-made-up-voice")
    assert model._opts.session.voice == "made-up-voice"
    assert caplog.text == ""


async def test_a_refused_unknown_voice_is_named_in_the_error() -> None:
    # the server refuses a voice it doesn't offer with a generic server_error
    server = FakeMuse()
    server.hold_handshakes = True
    session, rec = await start(server, voice="made-up-voice")
    assert server.ws.handshake is not None
    assert server.ws.handshake["session"]["audio"]["output"]["voice"] == "made-up-voice"
    server.ws.emit("error", error={"type": "server_error", "message": "could not open the session"})
    server.ws.server_close(1011)
    await asyncio.sleep(1)
    assert rec.errors
    assert "if Muse Realtime Voice doesn't offer voice 'made-up-voice'" in str(rec.errors[0].error)
    assert "could not open the session" in str(rec.errors[0].error)
    await session.aclose()


async def test_a_refused_voice_reports_the_servers_field_and_valid_voices() -> None:
    server = FakeMuse()
    server.hold_handshakes = True
    session, rec = await start(server, voice="made-up-voice", conn_options=NO_RETRY)
    server.ws.emit(
        "error",
        error={
            "type": "invalid_request_error",
            "param": "session.audio.output.voice",
            "message": "Unknown voice. Valid voices: rain, jade, flint",
        },
    )
    server.ws.server_close(1008)
    await asyncio.sleep(1)
    assert rec.errors
    message = str(rec.errors[0].error)
    assert "session.audio.output.voice: Unknown voice. Valid voices: rain, jade, flint" in message
    assert "doesn't offer voice" not in message
    await session.aclose()


async def test_a_handshake_that_times_out_names_an_unknown_voice() -> None:
    # the server can take longer to refuse a voice it doesn't offer than LiveKit's default
    # connection timeout, so the handshake may time out first
    server = FakeMuse()
    server.hold_handshakes = True
    session, rec = await start(server, voice="made-up-voice", conn_options=NO_RETRY)
    await asyncio.sleep(10)
    assert rec.errors
    message = str(rec.errors[0].error)
    assert "handshake timed out" in message
    assert "if Muse Realtime Voice doesn't offer voice 'made-up-voice'" in message
    await session.aclose()


# ---------------------------------------------------------------------------
# Wire protocol
# ---------------------------------------------------------------------------


def test_handshake_matches_the_contract() -> None:
    cfg = proto.SessionConfig(
        instructions="hi",
        voice="rain",
        turn_detection="manual_endpointing",
        create_response=False,
        max_output_tokens=512,
        delegation="RESPONSES",
        tools=[
            {
                "type": "function",
                "name": "f",
                "description": "does f",
                "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}},
            }
        ],
        responses_model="backend-model",
        responses_instructions="Be exact.",
        reasoning_effort="low",
        preseeded_history=[("user", "a"), ("assistant", "b")],
    )

    pcm = {"type": "audio/pcm", "rate": 24000}
    assert proto.build_handshake(cfg, "Bearer k") == {
        "model": "muse-realtime-voice-1.0",
        "session": {
            "audio": {
                "input": {
                    "format": pcm,
                    "turn_detection": {
                        "create_response": False,
                        "vad_settings": {"type": "manual_endpointing"},
                    },
                },
                "output": {"format": pcm, "voice": "rain"},
            },
            "instructions": "hi",
            "max_output_tokens": 512,
            "delegation": {
                "type": "RESPONSES",
                "responses": {
                    "model": "backend-model",
                    "instructions": "Be exact.",
                    "tools": [
                        {
                            "type": "function",
                            "name": "f",
                            "description": "does f",
                            "parameters": {
                                "type": "object",
                                "properties": {"x": {"type": "integer"}},
                            },
                        }
                    ],
                    "reasoning": {"effort": "low"},
                },
            },
            "preseeded_history": [
                {"role": "user", "text": "a"},
                {"role": "assistant", "text": "b"},
            ],
        },
        "authorization": {"access_token": "Bearer k"},
    }


def test_history_is_trimmed_to_the_newest_turns_that_fit() -> None:
    # 8,192 tokens of history, at three ASCII characters a token
    history = [("user", "x" * 20_000), ("assistant", "y" * 20_000), ("user", "z" * 10)]
    assert proto.trim_history(history) == [("assistant", "y" * 20_000), ("user", "z" * 10)]
    # history of 8,000 characters each: only the newest three fit
    long = [("user", str(i) * 8_000) for i in range(5)]
    assert proto.trim_history(long) == long[2:]
    # other scripts count a token a character
    cjk = [("user", "你" * 5_000), ("assistant", "好" * 5_000)]
    assert proto.trim_history(cjk) == cjk[1:]


def test_token_estimate_errs_high() -> None:
    # a token is about four English characters, and can be one character in other scripts
    assert proto.estimate_tokens("") == 0
    assert proto.estimate_tokens("abc") == 1 and proto.estimate_tokens("abcd") == 2
    assert proto.estimate_tokens("你好") == 2 and proto.estimate_tokens("é ok") == 2
    assert proto.truncate_to_tokens("x" * 10, 3) == "x" * 9
    assert proto.truncate_to_tokens("ab你好", 2) == "ab你"
    assert proto.truncate_to_tokens("short", 10) == "short"


def test_handshake_text_stays_within_the_server_token_limits() -> None:
    # the server allows 8,192 tokens of history, 16,384 of instructions and 4,096 of delegation
    # instructions
    assert proto.MAX_HISTORY_TOKENS == 8_192
    assert proto.MAX_INSTRUCTIONS_TOKENS == 16_384
    assert proto.MAX_DELEGATION_INSTRUCTIONS_TOKENS == 4_096

    hs = proto.build_handshake(
        proto.SessionConfig(
            preseeded_history=[("user", "x" * 13_000), ("assistant", "y" * 13_000)]
        ),
        "k",
    )
    assert hs["session"]["preseeded_history"] == [{"role": "assistant", "text": "y" * 13_000}]

    # within the old character caps, but over the token limits
    too_long = "字" * 5_000
    for kwargs in ({"delegation_instructions": too_long}, {"backend_description": too_long}):
        with pytest.raises(ValueError, match="limited to 4096 tokens"):
            proto.SessionConfig(delegation="CLIENT", **kwargs).validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="instructions are limited to 16384 tokens"):
        proto.SessionConfig(instructions="字" * 20_000).validate()
    proto.SessionConfig(instructions="x" * 40_000).validate()


def test_schema_is_reduced_to_the_supported_subset() -> None:
    schema = {
        "title": "Args",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "city": {"title": "City", "type": "string", "description": "where"},
            "unit": {
                "anyOf": [{"type": "string", "enum": ["c", "f"]}, {"type": "null"}],
                "default": None,
            },
            "days": {"type": "array", "items": {"type": "integer", "minimum": 1}},
        },
        "required": ["city", "ghost"],
    }
    assert proto.sanitize_schema(schema) == {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "where"},
            "unit": {"type": "string", "enum": ["c", "f"]},
            "days": {"type": "array", "items": {"type": "integer"}},
        },
        "required": ["city"],
    }


def test_schema_inlines_refs_and_keeps_enum_types() -> None:
    # pydantic puts nested models and enums in $defs; enum values keep their JSON type
    schema = {
        "$defs": {
            "Address": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
            "Color": {"enum": ["red", "blue"], "type": "string"},
        },
        "type": "object",
        "properties": {
            "address": {"$ref": "#/$defs/Address"},
            "color": {"anyOf": [{"$ref": "#/$defs/Color"}, {"type": "null"}]},
            "party": {"enum": [1, 2, 3], "type": "integer"},
            "vip": {"const": True, "type": "boolean"},
        },
        "required": ["address", "party"],
    }
    assert proto.sanitize_schema(schema) == {
        "type": "object",
        "properties": {
            "address": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
            "color": {"type": "string", "enum": ["red", "blue"]},
            "party": {"type": "integer", "enum": [1, 2, 3]},
            "vip": {"type": "boolean", "enum": [True]},
        },
        "required": ["address", "party"],
    }


class _Cat(BaseModel):
    kind: Literal["cat"]
    lives: int


class _Dog(BaseModel):
    kind: Literal["dog"]
    barks: int


def test_schema_flattens_one_of_discriminated_unions() -> None:
    @function_tool
    async def describe_pet(
        pet: Annotated[_Cat | _Dog, Field(discriminator="kind")],
    ) -> str:
        """Describe a pet."""
        return pet.kind

    tools = llm.ToolContext([describe_pet]).parse_function_tools("openai.responses", strict=False)
    params = tools[0]["parameters"]
    assert "oneOf" in params["properties"]["pet"]

    advertised = proto.sanitize_schema(params)
    assert advertised == {
        "type": "object",
        "properties": {
            "pet": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["cat", "dog"]},
                    "lives": {"type": "integer"},
                    "barks": {"type": "integer"},
                },
                "required": ["kind"],
            },
        },
        "required": ["pet"],
    }
    jsonschema.validate({"pet": {"kind": "cat", "lives": 9}}, advertised)
    jsonschema.validate({"pet": {"kind": "dog", "barks": 3}}, advertised)


def test_schema_preserves_shared_properties_with_one_of_required_constraints() -> None:
    schema = {
        "properties": {
            "email": {"type": "string"},
            "phone": {"type": "string"},
        },
        "oneOf": [
            {"required": ["email"]},
            {"required": ["phone"]},
        ],
    }

    assert proto.sanitize_schema(schema) == {
        "type": "object",
        "properties": {
            "email": {"type": "string"},
            "phone": {"type": "string"},
        },
    }


def test_schema_handles_array_enum_values_in_union_variants() -> None:
    coords = {"type": "array", "items": {"type": "integer"}}
    schema = {
        "$defs": {
            "Zero": {
                "type": "object",
                "properties": {"coords": {**coords, "enum": [[0, 0]]}},
                "required": ["coords"],
            },
            "One": {
                "type": "object",
                "properties": {"coords": {**coords, "enum": [[1, 1]]}},
                "required": ["coords"],
            },
        },
        "oneOf": [{"$ref": "#/$defs/Zero"}, {"$ref": "#/$defs/One"}],
    }

    assert proto.sanitize_schema(schema) == {
        "type": "object",
        "properties": {"coords": {"type": "array", "items": {"type": "integer"}}},
        "required": ["coords"],
    }


def test_schema_keeps_first_type_for_mixed_unions() -> None:
    schema = {
        "$defs": {
            "Address": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
        "anyOf": [{"type": "string"}, {"$ref": "#/$defs/Address"}],
        "description": "name or address",
    }

    assert proto.sanitize_schema(schema) == {
        "type": "string",
        "description": "name or address",
    }


def test_schema_keeps_one_variant_when_shared_fields_conflict() -> None:
    schema = {
        "$defs": {
            "Local": {
                "type": "object",
                "properties": {
                    "kind": {"const": "local", "type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["kind", "value"],
            },
            "Remote": {
                "type": "object",
                "properties": {
                    "kind": {"const": "remote", "type": "string"},
                    "value": {"$ref": "#/$defs/Endpoint"},
                },
                "required": ["kind", "value"],
            },
            "Endpoint": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
        "oneOf": [{"$ref": "#/$defs/Local"}, {"$ref": "#/$defs/Remote"}],
    }

    assert proto.sanitize_schema(schema) == {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["local"]},
            "value": {"type": "string"},
        },
        "required": ["kind", "value"],
    }


def test_schema_keeps_shared_properties_when_union_falls_back() -> None:
    schema = {
        "properties": {
            "email": {"type": "string"},
            "phone": {"type": "string"},
            "webhook": {"type": "string"},
        },
        "oneOf": [
            {"required": ["email"]},
            {
                "required": ["recipient"],
                "properties": {"recipient": {"type": "integer"}},
            },
            {
                "required": ["recipient"],
                "properties": {
                    "recipient": {
                        "type": "object",
                        "properties": {"url": {"type": "string"}},
                        "required": ["url"],
                    }
                },
            },
        ],
    }

    assert proto.sanitize_schema(schema) == {
        "type": "object",
        "properties": {
            "email": {"type": "string"},
            "phone": {"type": "string"},
            "webhook": {"type": "string"},
        },
        "required": ["email"],
    }


def test_schema_merges_variants_with_reordered_nested_required_fields() -> None:
    schema = {
        "$defs": {
            "Standard": {
                "type": "object",
                "properties": {
                    "kind": {"const": "standard", "type": "string"},
                    "address": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                        "required": ["city", "zip"],
                    },
                },
                "required": ["kind", "address"],
            },
            "Express": {
                "type": "object",
                "properties": {
                    "kind": {"const": "express", "type": "string"},
                    "address": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                        "required": ["zip", "city"],
                    },
                },
                "required": ["kind", "address"],
            },
        },
        "oneOf": [{"$ref": "#/$defs/Standard"}, {"$ref": "#/$defs/Express"}],
    }

    advertised = proto.sanitize_schema(schema)
    assert advertised == {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["standard", "express"]},
            "address": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                "required": ["city", "zip"],
            },
        },
        "required": ["kind", "address"],
    }
    jsonschema.validate({"kind": "standard", "address": {"city": "A", "zip": "1"}}, advertised)
    jsonschema.validate({"kind": "express", "address": {"zip": "2", "city": "B"}}, advertised)


def test_schema_resolves_chained_refs_in_unions() -> None:
    schema = {
        "$defs": {
            "Alias": {"$ref": "#/$defs/Address"},
            "Address": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
            "Other": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
        "oneOf": [{"$ref": "#/$defs/Alias"}, {"$ref": "#/$defs/Other"}],
    }

    assert proto.sanitize_schema(schema) == {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }


def test_schema_ignores_schema_keywords_inside_defaults() -> None:
    schema = {
        "$defs": {
            "First": {
                "type": "object",
                "properties": {
                    "kind": {"const": "first", "type": "string"},
                    "config": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "default": {"required": [{"field": "first"}]},
                    },
                },
                "required": ["kind", "config"],
            },
            "Second": {
                "type": "object",
                "properties": {
                    "kind": {"const": "second", "type": "string"},
                    "config": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "default": {"required": [{"field": "second"}]},
                    },
                },
                "required": ["kind", "config"],
            },
        },
        "oneOf": [{"$ref": "#/$defs/First"}, {"$ref": "#/$defs/Second"}],
    }

    assert proto.sanitize_schema(schema) == {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["first", "second"]},
            "config": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
            },
        },
        "required": ["kind", "config"],
    }


def test_schema_skips_null_alias_in_unions() -> None:
    schema = {
        "$defs": {
            "NullOr": {"type": "null"},
            "Address": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
        "oneOf": [{"$ref": "#/$defs/NullOr"}, {"$ref": "#/$defs/Address"}],
    }

    assert proto.sanitize_schema(schema) == {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }


def test_schema_keeps_shared_fields_for_object_constant_fallback() -> None:
    schema = {
        "properties": {"address": {"type": "string"}},
        "oneOf": [{"const": {"address": "home"}}, {"type": "integer"}],
    }

    assert proto.sanitize_schema(schema) == {
        "type": "object",
        "properties": {"address": {"type": "string"}},
    }


def test_schema_uses_first_non_null_type_for_fallback_branch() -> None:
    schema = {
        "properties": {"address": {"type": "string"}},
        "oneOf": [
            {"type": ["array", "object"], "items": {"type": "string"}},
            {"type": "integer"},
        ],
    }

    assert proto.sanitize_schema(schema) == {
        "type": "array",
        "items": {"type": "string"},
    }


def test_schema_keeps_scalar_branch_when_union_has_sibling_properties() -> None:
    address = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }
    schema = {
        "properties": {"address": address},
        "anyOf": [
            {"type": "string"},
            {
                "type": "object",
                "properties": {"address": address},
                "required": ["address"],
            },
        ],
    }

    assert proto.sanitize_schema(schema) == {"type": "string"}


def test_client_events_use_the_envelope() -> None:
    for event in (
        proto.build_audio_append(b"\x01\x02"),
        proto.build_commit(),
        proto.build_response_create(),
        proto.build_response_cancel(),
        proto.build_developer_instruction("be brief"),
        proto.build_delegation_output("d", "res"),
        proto.build_delegation_tool_output("c", "out"),
        proto.build_delegation_response_create(),
    ):
        assert event["event_id"] and event["type"] == event["message"]["type"]

    assert proto.build_audio_append(b"\x01\x02")["message"]["audio"] == "AQI="
    assert proto.build_response_create()["message"] == {"type": "response.create"}
    # it names no delegation: the server matches the outputs to their calls
    assert proto.build_delegation_response_create()["message"] == {
        "type": "delegation.response.create"
    }
    assert proto.build_delegation_tool_output("c", "out")["message"]["item"] == {
        "type": "function_call_output",
        "call_id": "c",
        "output": {"type": "text", "value": "out"},
    }
    assert proto.build_delegation_output("d1", "res")["message"]["item"] == {
        "type": "commentary",
        "role": "delegation_output",
        "delegation_id": "d1",
        "content": [{"type": "input_text", "text": "res"}],
    }


def _chunk(event_type: str, **message: Any) -> str:
    return json.dumps(
        {"event_id": "e", "type": event_type, "message": {"type": event_type, **message}}
    )


def test_parse_every_server_event() -> None:
    pcm = b"\x01\x00" * 4
    usage = {"input_tokens": 30, "output_tokens": 12, "total_tokens": 42}
    cases: list[tuple[str, type]] = [
        (_chunk("session.created", session={}), proto.SessionStarted),
        (_chunk("input_audio_buffer.speech_started", item_id="i"), proto.SpeechStarted),
        (_chunk("input_audio_buffer.speech_stopped", item_id="i"), proto.SpeechStopped),
        (
            _chunk("conversation.item.input_audio_transcription.delta", item_id="i", delta="he"),
            proto.InputTranscript,
        ),
        (
            _chunk(
                "conversation.item.input_audio_transcription.completed",
                item_id="i",
                transcript="hi",
            ),
            proto.InputTranscript,
        ),
        (_chunk("response.created", response={"id": "r"}), proto.ResponseStarted),
        (
            _chunk(
                "response.output_audio.delta",
                response_id="r",
                delta=base64.b64encode(pcm).decode(),
            ),
            proto.AudioDelta,
        ),
        (
            _chunk("response.output_audio_transcript.delta", response_id="r", delta="x"),
            proto.OutputTranscriptDelta,
        ),
        (
            _chunk(
                "response.done",
                response={
                    "id": "r",
                    "status": "failed",
                    "status_details": {"type": "failed", "error": {"message": "overloaded"}},
                    "usage": usage,
                },
            ),
            proto.ResponseDone,
        ),
        (_chunk("conversation.delegation.created", delegation_id="d"), proto.DelegationCreated),
        (
            _chunk(
                "delegation.tool_call",
                delegation_id="d",
                call_id="c",
                name="f",
                arguments={"x": 1},
            ),
            proto.DelegationToolCall,
        ),
        (
            _chunk("delegation.response.done", delegation_id="d", status="failed"),
            proto.DelegationDone,
        ),
        (_chunk("safety_violation", violation_type="PROMPT"), proto.SafetyViolation),
        (
            _chunk(
                "error", error={"type": "invalid_request_error", "message": "m", "event_id": "x"}
            ),
            proto.ErrorEvent,
        ),
        (_chunk("conversation.item.added", item={"role": "user"}), proto.ItemAdded),
        (_chunk("response.output_item.added", item={}), proto.UnknownEvent),
    ]
    events = [proto.parse_server_message(raw) for raw, _ in cases]
    assert [type(e) for e in events] == [cls for _, cls in cases]

    assert events[6] == proto.AudioDelta(response_id="r", audio=pcm)
    assert events[8] == proto.ResponseDone(
        response_id="r",
        status="failed",
        error="overloaded",
        usage=proto.Usage(input_tokens=30, output_tokens=12, total_tokens=42),
    )
    assert events[10] == proto.DelegationToolCall("d", "c", "f", '{"x": 1}')
    assert events[13] == proto.ErrorEvent("invalid_request_error", "m", event_id="x")
    assert events[14] == proto.ItemAdded(role="user")
    assert events[15] == proto.UnknownEvent(type="response.output_item.added")


def test_parse_item_ids_cancel_reasons_and_transcription_failures() -> None:
    # shapes seen live
    added = proto.parse_server_message(
        _chunk(
            "conversation.item.added",
            previous_item_id="msg-0",
            item={"type": "message", "id": "msg-1", "role": "assistant", "content": []},
        )
    )
    assert added == proto.ItemAdded(role="assistant", item_id="msg-1")
    deleted = proto.parse_server_message(_chunk("conversation.item.deleted", item_id="msg-1"))
    assert deleted == proto.ItemDeleted(item_id="msg-1")
    done = proto.parse_server_message(
        _chunk(
            "response.done",
            response={
                "id": "resp-1",
                "status": "cancelled",
                "status_details": {"type": "cancelled", "reason": "client_cancelled"},
                "usage": {"total_tokens": 0},
            },
        )
    )
    assert isinstance(done, proto.ResponseDone) and done.reason == "client_cancelled"
    failed = proto.parse_server_message(
        _chunk(
            "conversation.item.input_audio_transcription.failed",
            item_id="msg-2",
            content_index=0,
            error={"message": "asr failed"},
        )
    )
    assert failed == proto.InputTranscriptFailed(item_id="msg-2")
    assert proto.build_response_cancel("resp-1")["message"] == {
        "type": "response.cancel",
        "response_id": "resp-1",
    }


def test_parser_survives_null_messages_and_garbage() -> None:
    evt = proto.parse_server_message(
        json.dumps({"event_id": "e", "type": "response.output_audio.delta", "message": None})
    )
    assert evt == proto.AudioDelta(response_id=None, audio=b"")
    done = proto.parse_server_message(
        _chunk("response.done", response={"usage": {"total_tokens": "x"}})
    )
    assert done == proto.ResponseDone(response_id=None)
    for junk in ("nope", "[1]", "null", b"\x00\x01"):
        assert proto.parse_server_message(junk) == proto.UnknownEvent(type=None)


def test_responses_delegation_leaves_the_delegation_instructions_to_the_server() -> None:
    cfg = proto.SessionConfig(
        instructions="You are a storyteller.",
        delegation="RESPONSES",
        tools=[
            {
                "type": "function",
                "name": "roll_dice",
                "description": "Roll a die to decide an outcome.",
            }
        ],
    )
    session = proto.build_handshake(cfg, "Bearer k")["session"]
    # the server writes them from the tools; the instructions go out unchanged
    assert "delegation_instructions" not in session
    assert session["instructions"] == "You are a storyteller."

    no_delegation = proto.SessionConfig(instructions="Hi.", tools=cfg.tools)
    session = proto.build_handshake(no_delegation, "Bearer k")["session"]
    assert session["instructions"] == "Hi." and "delegation_instructions" not in session


@pytest.mark.parametrize(
    ("backend_description", "lines"),
    [
        (None, "- `delegate`: Look up information and take actions on the user's behalf."),
        (
            "Hand the request to the order system.",
            "- `delegate`: Hand the request to the order system.",
        ),
        (
            "- Check order status.\n- Explain the return policy.",
            "- Check order status.\n- Explain the return policy.",
        ),
    ],
    ids=["generic", "sentence", "lines"],
)
def test_client_delegation_sends_the_documented_template(
    backend_description: str | None, lines: str
) -> None:
    cfg = proto.SessionConfig(
        instructions="Be brief.", delegation="CLIENT", backend_description=backend_description
    )
    session = proto.build_handshake(cfg, "Bearer k")["session"]
    assert session["delegation_instructions"] == (
        "## Delegated Backend Capabilities\n\nThe backend can use these tools:\n" + lines
    )
    assert session["instructions"] == "Be brief."


def test_default_instructions_are_always_sent() -> None:
    # without instructions the server gives empty replies, and rejects preseeded history
    hs = proto.build_handshake(proto.SessionConfig(), "Bearer k")
    assert hs["session"]["instructions"] == proto.DEFAULT_INSTRUCTIONS
    hs = proto.build_handshake(proto.SessionConfig(delegation="CLIENT"), "Bearer k")
    assert hs["session"]["instructions"] == proto.DEFAULT_INSTRUCTIONS


@pytest.mark.parametrize(
    ("language", "name"),
    [
        ("es", "Spanish"),
        ("english", "English"),
        ("en_us", "English (en-US)"),
        ("pt-BR", "Portuguese (pt-BR)"),
        ("cmn", "Chinese"),
        ("fil", "fil"),  # LanguageCode has no name for it: used as given
    ],
)
async def test_language_goes_out_as_an_instructions_line(language: str, name: str) -> None:
    # the handshake has no language field (the server drops one), so the language is a line
    # after the instructions
    server = FakeMuse()
    session, _ = await start(server, instructions="Be a pirate.", language=language)
    assert server.ws.handshake is not None
    assert server.ws.handshake["session"]["instructions"] == (
        f"Be a pirate.\n\nSpeak {name}: respond only in {name}, whatever language the user speaks."
    )
    assert "language" not in server.ws.handshake["session"]
    await session.aclose()


def test_no_language_leaves_the_instructions_alone() -> None:
    hs = proto.build_handshake(proto.SessionConfig(instructions="Hi."), "Bearer k")
    assert hs["session"]["instructions"] == "Hi."
    with pytest.raises(ValueError, match="language must be non-empty"):
        make_model(FakeMuse(), language=" ")


def test_the_language_line_counts_toward_the_instructions_limit() -> None:
    at_limit = "字" * proto.MAX_INSTRUCTIONS_TOKENS
    proto.SessionConfig(instructions=at_limit).validate()
    with pytest.raises(ValueError, match="instructions are limited to 16384 tokens"):
        proto.SessionConfig(instructions=at_limit, language="Spanish").validate()


async def test_update_options_language_past_the_limit_keeps_the_connection() -> None:
    server = FakeMuse()
    model = make_model(server)
    session = model.session()
    await session._update_session(
        instructions="字" * proto.MAX_INSTRUCTIONS_TOKENS,
        chat_ctx=llm.ChatContext.empty(),
        tools=[],
    )
    await settle()
    assert len(server.sockets) == 1

    with pytest.raises(ValueError, match="instructions are limited"):
        model.update_options(language="es")
    await settle()
    assert len(server.sockets) == 1 and model._opts.session.language is None
    assert session._session_cfg.language is None
    await session.aclose()


async def test_update_options_language_reconnects_with_the_new_line() -> None:
    server = FakeMuse()
    model = make_model(server, language="es")
    session = model.session()
    await session._update_session(
        instructions="Be a pirate.", chat_ctx=llm.ChatContext.empty(), tools=[]
    )
    await settle()
    first = server.ws
    assert (
        first.handshake is not None
        and "Speak Spanish" in first.handshake["session"]["instructions"]
    )

    # the same language changes nothing
    model.update_options(language="spanish")
    await settle()
    assert len(server.sockets) == 1

    model.update_options(language="ja")
    await settle()
    assert len(server.sockets) == 2 and server.ws.handshake is not None
    assert server.ws.handshake["session"]["instructions"].endswith(
        "Speak Japanese: respond only in Japanese, whatever language the user speaks."
    )

    model.update_options(language=None)
    await settle()
    assert len(server.sockets) == 3 and server.ws.handshake is not None
    assert server.ws.handshake["session"]["instructions"] == "Be a pirate."
    await session.aclose()


def test_delegation_instructions_are_sent_verbatim_only_when_delegating() -> None:
    for mode in ("CLIENT", "RESPONSES"):
        cfg = proto.SessionConfig(
            delegation=mode,  # type: ignore[arg-type]
            delegation_instructions="Delegate orders.",
            backend_description="- Ignored when delegation_instructions are set.",
        )
        assert proto.build_handshake(cfg, "Bearer k")["session"]["delegation_instructions"] == (
            "Delegate orders."
        )
    cfg = proto.SessionConfig(delegation_instructions="Ignored without delegation.")
    assert "delegation_instructions" not in proto.build_handshake(cfg, "Bearer k")["session"]
    # a generated text over the limit fails the handshake rather than the server's
    cfg = proto.SessionConfig(delegation="CLIENT")
    cfg.backend_description = "x" * (proto.MAX_DELEGATION_INSTRUCTIONS_TOKENS * 3)
    with pytest.raises(ValueError, match="limited to 4096 tokens"):
        proto.build_handshake(cfg, "Bearer k")


def test_reply_nudge() -> None:
    assert proto.reply_nudge(None) == proto.START_INSTRUCTION
    assert proto.reply_nudge("assistant") == proto.CONTINUE_INSTRUCTION
    for role in ("user", "developer", "delegation_output"):
        assert proto.reply_nudge(role) is None


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------


async def test_connects_once_the_framework_configures_the_session() -> None:
    server = FakeMuse()
    session = make_model(server, voice="rain", endpointing_delay_ms=600).session()
    await session.update_instructions("You are a storyteller.")
    await settle()
    assert server.sockets == []  # not configured yet: no connection, no sleep

    ctx = llm.ChatContext.empty()
    ctx.add_message(role="user", content="Tell me about dragons.")
    ctx.add_message(role="assistant", content="Dragons hoard gold.")
    await session._update_session(instructions="You are a storyteller.", chat_ctx=ctx, tools=[])
    await settle()

    [ws] = server.sockets
    assert ws.url.split("?")[0] == "wss://api.meta.ai/v1/voice/realtime"
    assert ws.headers == {"User-Agent": "Meta/1.0 (integration=LiveKit)"}
    # pings keep a connection with no client traffic open
    assert server.connect_kwargs[0]["heartbeat"] == 15.0
    pcm = {"type": "audio/pcm", "rate": 24000}
    assert ws.handshake == {
        "model": "muse-realtime-voice-1.0",
        "session": {
            "audio": {
                "input": {
                    "format": pcm,
                    "turn_detection": {
                        "create_response": True,
                        "vad_settings": {"type": "native_vad", "endpointing_delay_ms": 600},
                    },
                },
                "output": {"format": pcm, "voice": "rain"},
            },
            "instructions": "You are a storyteller.",
            "preseeded_history": [
                {"role": "user", "text": "Tell me about dragons."},
                {"role": "assistant", "text": "Dragons hoard gold."},
            ],
        },
        "authorization": {"access_token": "test-key"},
    }
    assert ws.events == []  # the history went in the handshake
    await session.aclose()


async def test_generate_reply_starts_an_unconfigured_session() -> None:
    server = FakeMuse()
    session = make_model(server).session()

    fut = session.generate_reply()
    await settle()
    ws = server.ws
    assert ws.handshake is not None
    assert ws.handshake["session"]["instructions"] == proto.DEFAULT_INSTRUCTIONS
    # a reply into an empty conversation gets a developer instruction to start it
    assert [e["message"] for e in ws.events] == [
        {
            "type": "conversation.item.create",
            "item": {
                "type": "instruction",
                "role": "developer",
                "content": [{"type": "input_text", "text": proto.START_INSTRUCTION}],
            },
        },
        {"type": "response.create"},
    ]
    reply(ws, "resp_1", "Hello.")
    gen = await asyncio.wait_for(fut, 1)
    assert gen.user_initiated and gen.response_id == "resp_1"
    text, frames, calls = await drain(gen)
    assert text == "Hello." and frames and calls == []
    await session.aclose()


async def test_server_detected_turn_produces_transcripts_and_a_spoken_reply() -> None:
    server = FakeMuse()
    session, rec = await start(server)
    ws = server.ws

    # room audio at 48 kHz goes out as 24 kHz PCM16 in 50 ms appends
    for _ in range(4):
        session.push_audio(rtc.AudioFrame(b"\x00\x00" * 4800, 48000, 1, 4800))
    await settle()
    appends = [base64.b64decode(m["audio"]) for m in ws.of_type("input_audio_buffer.append")]
    assert len(appends) >= 6 and {len(a) for a in appends} == {2400}

    user_turn(ws, "item_u1", "what is the weather")
    reply(
        ws,
        "resp_1",
        "It is sunny.",
        usage={"input_tokens": 40, "output_tokens": 20, "total_tokens": 60},
    )
    await settle()

    assert len(rec.of("input_speech_started")) == len(rec.of("input_speech_stopped")) == 1
    transcripts = rec.of("input_audio_transcription_completed")
    assert [(t.transcript, t.is_final) for t in transcripts] == [
        ("what ", False),
        ("what is the weather", False),
        ("what is the weather", True),
    ]
    assert transcripts[-1].item_id == "item_u1" and transcripts[-1].turn_started_at is not None
    [gen] = rec.generations
    assert gen.user_initiated is False and gen.response_id == "resp_1"
    text, frames, calls = await drain(gen)
    assert text == "It is sunny." and calls == []
    assert [(f.sample_rate, f.samples_per_channel) for f in frames] == [(24000, 480)] * 2

    [metrics] = rec.response_metrics
    assert metrics.request_id == "resp_1" and metrics.cancelled is False
    assert (metrics.input_tokens, metrics.output_tokens, metrics.total_tokens) == (40, 20, 60)
    assert metrics.ttft >= 0 and metrics.metadata is not None
    assert metrics.metadata.model_provider == "Meta"
    assert [(i.role, i.text_content) for i in session.chat_ctx.messages()] == [
        ("user", "what is the weather"),
        ("assistant", "It is sunny."),
    ]
    await session.aclose()


async def test_stereo_input_is_downmixed_to_mono() -> None:
    server = FakeMuse()
    session, _ = await start(server)
    ws = server.ws
    # 400 ms of 24 kHz stereo, left 1000 and right 3000
    for _ in range(4):
        session.push_audio(rtc.AudioFrame(b"\xe8\x03\xb8\x0b" * 2400, 24000, 2, 2400))
    await settle()
    pcm = b"".join(base64.b64decode(m["audio"]) for m in ws.of_type("input_audio_buffer.append"))
    samples = {pcm[i : i + 2] for i in range(0, len(pcm), 2)}
    assert len(pcm) == 9600 * 2 and samples == {(2000).to_bytes(2, "little")}

    # 48 kHz stereo is downmixed, then resampled: about 400 ms again, less the filter delay
    for _ in range(4):
        session.push_audio(rtc.AudioFrame(b"\x00\x00" * 9600, 48000, 2, 4800))
    await settle()
    appended = sum(
        len(base64.b64decode(m["audio"])) for m in ws.of_type("input_audio_buffer.append")
    )
    assert 16000 <= appended - len(pcm) <= 19200
    await session.aclose()


# a delegation.response.done as the server sends it, with the backend's Responses API usage
_BACKEND_USAGE = {
    "input_tokens": 1013,
    "input_tokens_details": {"cached_tokens": 753, "cache_write_tokens": 0},
    "output_tokens": 202,
    "output_tokens_details": {"reasoning_tokens": 102},
    "total_tokens": 1215,
}


def test_parse_delegation_usage_and_backend_model() -> None:
    done = proto.parse_server_message(
        _chunk(
            "delegation.response.done",
            delegation_id="d",
            status="completed",
            usage=_BACKEND_USAGE,
        )
    )
    assert isinstance(done, proto.DelegationDone)
    assert done.usage == proto.Usage(
        input_tokens=1013,
        output_tokens=202,
        total_tokens=1215,
        cached_tokens=753,
        reasoning_tokens=102,
    )
    plain = proto.parse_server_message(
        _chunk("delegation.response.done", delegation_id="d", status="completed")
    )
    assert isinstance(plain, proto.DelegationDone) and plain.usage is None

    created = proto.parse_server_message(
        _chunk(
            "session.created",
            session={"delegation": {"responses": {"model": "muse-spark-1.3"}}},
        )
    )
    assert created == proto.SessionStarted(responses_model="muse-spark-1.3")
    assert proto.parse_server_message(_chunk("session.created", session={})) == (
        proto.SessionStarted()
    )


async def test_delegation_usage_is_reported_under_the_backend_model() -> None:
    server = FakeMuse()
    server.responses_model = "muse-spark-1.3"
    session, rec = await start(server, tools=[get_weather])
    ws = server.ws

    user_turn(ws, "item_u1", "weather in Paris")
    reply(ws, "resp_1", "Let me check.", done=False)
    ws.emit("conversation.delegation.created", delegation_id="dlg_1")
    await asyncio.sleep(1.5)
    # the step that made a call, then the step that answers
    ws.emit(
        "delegation.tool_call",
        delegation_id="dlg_1",
        call_id="call_1",
        name="get_weather",
        arguments='{"city": "Paris"}',
    )
    ws.emit(
        "delegation.response.done", delegation_id="dlg_1", status="completed", usage=_BACKEND_USAGE
    )
    ws.emit(
        "response.done",
        response={"id": "resp_1", "status": "completed", "usage": {"total_tokens": 1190}},
    )
    await settle()
    [first] = rec.delegation_metrics
    assert first.request_id == "dlg_1" and first.cancelled is False
    assert (first.prompt_tokens, first.prompt_cached_tokens, first.completion_tokens) == (
        1013,
        753,
        202,
    )
    assert (first.reasoning_tokens, first.total_tokens) == (102, 1215)
    assert first.duration == pytest.approx(1.5, abs=0.05) and first.ttft == -1
    assert first.metadata is not None
    assert (first.metadata.model_name, first.metadata.model_provider) == ("muse-spark-1.3", "Meta")

    # the tool's output starts the next step; its time runs from there
    chat_ctx = session.chat_ctx.copy()
    chat_ctx.insert(
        llm.FunctionCallOutput(call_id="call_1", name="get_weather", output="sunny", is_error=False)
    )
    await session.update_chat_ctx(chat_ctx)
    await asyncio.sleep(0.5)
    ws.emit(
        "delegation.response.done",
        delegation_id="dlg_1",
        status="completed",
        usage={"input_tokens": 1317, "output_tokens": 100, "total_tokens": 1417},
    )
    await settle()
    second = rec.delegation_metrics[1]
    assert (second.prompt_tokens, second.completion_tokens, second.total_tokens) == (
        1317,
        100,
        1417,
    )
    assert second.duration == pytest.approx(0.5, abs=0.05)

    # session usage counts the backend apart from the voice model, which reports only a total
    collector = ModelUsageCollector()
    for m in rec.of("metrics_collected"):
        collector.collect(m)
    backend = [u for u in collector.flatten() if getattr(u, "model", None) == "muse-spark-1.3"]
    assert len(backend) == 1
    assert (backend[0].input_tokens, backend[0].output_tokens) == (1013 + 1317, 202 + 100)
    assert backend[0].input_cached_tokens == 753 and backend[0].output_reasoning_tokens == 102
    [voice] = rec.response_metrics
    assert voice.total_tokens == 1190 and voice.metadata is not None
    assert voice.metadata.model_name == "muse-realtime-voice-1.0"
    await session.aclose()


async def test_delegation_usage_falls_back_to_the_configured_backend_model() -> None:
    server = FakeMuse()  # a session.created without the backend model
    session, rec = await start(server, tools=[get_weather], responses_model="muse-ember-1.1")
    ws = server.ws
    ws.emit(
        "delegation.response.done", delegation_id="dlg_1", status="cancelled", usage=_BACKEND_USAGE
    )
    # a step without usage reports nothing
    ws.emit("delegation.response.done", delegation_id="dlg_2", status="completed")
    await settle()
    [metrics] = rec.delegation_metrics
    assert metrics.metadata is not None and metrics.metadata.model_name == "muse-ember-1.1"
    assert metrics.cancelled is True and metrics.duration == 0.0
    await session.aclose()


async def test_tools_run_through_responses_delegation() -> None:
    server = FakeMuse()
    session, rec = await start(server, tools=[get_weather, get_time])
    ws = server.ws
    assert ws.handshake is not None
    assert ws.handshake["session"]["delegation"] == {
        "type": "RESPONSES",
        "responses": {
            "tools": [
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get the weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
                {
                    "type": "function",
                    "name": "get_time",
                    "description": "Get the local time in a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            ]
        },
    }

    # the backend's calls ride on the bridge reply
    user_turn(ws, "item_u1", "weather and time in Paris")
    reply(ws, "resp_1", "Let me check.", done=False)
    ws.emit(
        "delegation.tool_call",
        delegation_id="dlg_1",
        call_id="call_1",
        name="get_weather",
        arguments='{"city": "Paris"}',
    )
    ws.emit(
        "delegation.tool_call",
        delegation_id="dlg_1",
        call_id="call_2",
        name="get_time",
        arguments={"city": "Paris"},
    )
    # the backend step that made the calls ends
    ws.emit("delegation.response.done", delegation_id="dlg_1", status="completed")
    ws.emit("response.done", response={"id": "resp_1", "status": "completed"})
    await settle()
    [gen] = rec.generations
    text, _, calls = await drain(gen)
    assert text == "Let me check."
    assert [(c.call_id, c.name, json.loads(c.arguments)) for c in calls] == [
        ("call_1", "get_weather", {"city": "Paris"}),
        ("call_2", "get_time", {"city": "Paris"}),
    ]

    # the server pairs outputs with calls in the order they arrive, so outputs are held until
    # both are in, then go back in the order of the calls, before the next step
    ctx = session.chat_ctx
    ctx.items.append(
        llm.FunctionCallOutput(call_id="call_2", name="get_time", output="noon", is_error=False)
    )
    await session.update_chat_ctx(ctx)
    await settle()
    assert ws.of_type("delegation.item.create") == []
    assert ws.of_type("delegation.response.create") == []
    ctx = session.chat_ctx
    ctx.items.append(
        llm.FunctionCallOutput(
            call_id="call_1", name="get_weather", output="sunny in Paris", is_error=False
        )
    )
    await session.update_chat_ctx(ctx)
    await settle()
    assert ws.of_type("delegation.item.create") == [
        {
            "type": "delegation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": {"type": "text", "value": "sunny in Paris"},
            },
        },
        {
            "type": "delegation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": "call_2",
                "output": {"type": "text", "value": "noon"},
            },
        },
    ]
    assert [
        e["message"]["type"] for e in ws.events if e["message"]["type"].startswith("delegation.")
    ] == ["delegation.item.create", "delegation.item.create", "delegation.response.create"]
    # it names no delegation: the server matches the outputs to their calls
    assert ws.of_type("delegation.response.create") == [{"type": "delegation.response.create"}]

    # the voice model speaks the answer itself, as a reply of its own
    ws.emit("delegation.response.done", delegation_id="dlg_1", status="completed")
    reply(ws, "resp_2", "Sunny, and it's noon.")
    await settle()
    assert [g.user_initiated for g in rec.generations] == [False, False]
    assert (await drain(rec.generations[1]))[0] == "Sunny, and it's noon."
    assert rec.errors == []
    await session.aclose()


async def test_delegation_steps_once_its_step_ended_and_every_call_is_answered() -> None:
    # calls can arrive one by one; the step that made them ends with delegation.response.done,
    # and a step run before all are answered would give the late ones a placeholder
    server = FakeMuse()
    session, rec = await start(server, tools=[get_weather, get_time])
    ws = server.ws

    def call(call_id: str, name: str) -> None:
        ws.emit(
            "delegation.tool_call",
            delegation_id="dlg_1",
            call_id=call_id,
            name=name,
            arguments='{"city": "Oslo"}',
        )

    async def answer(call_id: str, name: str) -> None:
        ctx = session.chat_ctx
        ctx.items.append(
            llm.FunctionCallOutput(call_id=call_id, name=name, output="ok", is_error=False)
        )
        await session.update_chat_ctx(ctx)
        await settle()

    def steps() -> int:
        return len(ws.of_type("delegation.response.create"))

    call("call_1", "get_weather")
    await settle()
    await answer("call_1", "get_weather")  # answered before the second call arrives
    assert steps() == 0
    call("call_2", "get_time")
    ws.emit("delegation.response.done", delegation_id="dlg_1", status="completed")
    await settle()
    assert steps() == 0  # get_time still runs
    await answer("call_2", "get_time")
    assert steps() == 1

    # the next step makes one call, answered before the step's end arrives
    call("call_3", "get_weather")
    await settle()
    await answer("call_3", "get_weather")
    assert steps() == 1
    ws.emit("delegation.response.done", delegation_id="dlg_1", status="completed")
    await settle()
    assert steps() == 2

    # then the backend answers, which the voice model speaks: nothing more to send
    ws.emit("delegation.response.done", delegation_id="dlg_1", status="completed")
    await settle()
    assert steps() == 2
    assert [m["item"]["call_id"] for m in ws.of_type("delegation.item.create")] == [
        "call_1",
        "call_2",
        "call_3",
    ]
    assert rec.errors == []
    await session.aclose()


@pytest.mark.parametrize("status", ["cancelled", "superseded"])
async def test_outputs_for_an_ended_delegation_are_dropped(status: str) -> None:
    # a step with no new outputs would start a new delegation, so a late output sends nothing
    server = FakeMuse()
    session, rec = await start(server, tools=[get_weather])
    ws = server.ws
    ws.emit(
        "delegation.tool_call",
        delegation_id="dlg_1",
        call_id="call_1",
        name="get_weather",
        arguments="{}",
    )
    ws.emit("delegation.response.done", delegation_id="dlg_1", status="completed")
    ws.emit("delegation.response.done", delegation_id="dlg_1", status=status)  # e.g. a barge-in
    await settle()
    ctx = session.chat_ctx
    ctx.items.append(
        llm.FunctionCallOutput(call_id="call_1", name="get_weather", output="late", is_error=False)
    )
    await session.update_chat_ctx(ctx)
    await settle()
    assert ws.of_type("delegation.item.create") == []
    assert ws.of_type("delegation.response.create") == []
    assert rec.errors == []
    await session.aclose()


async def test_delegation_created_is_information_only_with_responses_delegation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # the contract: with RESPONSES delegation the server's backend runs the delegation, the
    # client hears of it for information only and the server refuses a delegation_output
    caplog.set_level(logging.WARNING, logger="livekit.agents")
    server = FakeMuse()
    session, rec = await start(server, tools=[get_weather])
    ws = server.ws
    user_turn(ws, "item_u1", "weather in Oslo")
    reply(ws, "resp_1", "Let me check.", done=False)
    ws.emit("conversation.delegation.created", delegation_id="dlg_1")
    ws.emit("response.done", response={"id": "resp_1", "status": "completed"})
    await settle()
    assert ws.events == [] and rec.errors == [] and caplog.records == []
    _, _, calls = await drain(rec.generations[0])
    assert calls == []
    await session.aclose()


async def test_web_search_goes_to_the_delegation_backend() -> None:
    server = FakeMuse()
    session, _ = await start(server, tools=[get_weather, realtime_model.WebSearch()])
    assert server.ws.handshake is not None
    tools = server.ws.handshake["session"]["delegation"]["responses"]["tools"]
    assert [t.get("name", t["type"]) for t in tools] == ["get_weather", "web_search"]
    assert tools[-1] == {"type": "web_search"}
    await session.aclose()

    # on its own it's enough for RESPONSES delegation; the server writes the delegation
    # instructions from it
    server = FakeMuse()
    session, _ = await start(server, tools=[realtime_model.WebSearch()])
    assert server.ws.handshake is not None
    assert server.ws.handshake["session"]["delegation"] == {
        "type": "RESPONSES",
        "responses": {"tools": [{"type": "web_search"}]},
    }
    assert "delegation_instructions" not in server.ws.handshake["session"]
    await session.aclose()


async def test_web_search_option_goes_to_the_delegation_backend() -> None:
    server = FakeMuse()
    session, _ = await start(server, tools=[get_weather], web_search=True)
    assert server.ws.handshake is not None
    tools = server.ws.handshake["session"]["delegation"]["responses"]["tools"]
    assert [t.get("name", t["type"]) for t in tools] == ["get_weather", "web_search"]
    await session.aclose()

    # with no tools, it turns on RESPONSES delegation on its own
    server = FakeMuse()
    session, _ = await start(server, web_search=True)
    assert server.ws.handshake is not None
    assert server.ws.handshake["session"]["delegation"] == {
        "type": "RESPONSES",
        "responses": {"tools": [{"type": "web_search"}]},
    }
    await session.aclose()

    # off by default
    server = FakeMuse()
    session, _ = await start(server, tools=[get_weather])
    assert server.ws.handshake is not None
    tools = server.ws.handshake["session"]["delegation"]["responses"]["tools"]
    assert [t["type"] for t in tools] == ["function"]
    await session.aclose()


async def test_web_search_option_is_off_with_client_delegation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="livekit.agents")
    server = FakeMuse()
    session, _ = await start(server, tools=[delegate], web_search=True)
    assert server.ws.handshake is not None
    assert server.ws.handshake["session"]["delegation"] == {"type": "CLIENT"}
    assert [r.getMessage() for r in caplog.records] == [
        "web search needs RESPONSES delegation; ignoring it in this session"
    ]
    await session.aclose()


async def test_each_connection_carries_a_session_id() -> None:
    server = FakeMuse()
    session = make_model(
        server, url="wss://api.meta.ai/v1/voice/realtime?session_id=x&a=1"
    ).session()
    rec = Recorder(session)
    await session._update_session(instructions="hi", chat_ctx=llm.ChatContext.empty(), tools=[])
    await settle()
    await session.update_instructions("hello")
    await settle()
    assert len(server.sockets) == 2 and not rec.errors
    ids = []
    for ws in server.sockets:
        query = parse_qs(urlparse(ws.url).query)
        assert query["a"] == ["1"]
        [session_id] = query["session_id"]
        assert session_id.startswith("lk_")
        ids.append(session_id)
    assert ids[0] != ids[1]
    await session.aclose()


def _inference_model(server: FakeMuse, **kwargs: Any) -> realtime_model.RealtimeModel:
    return realtime_model.RealtimeModel.with_livekit_inference(
        api_key="lk-key",
        api_secret="lk-secret-0123456789abcdef0123456789",
        http_session=cast(aiohttp.ClientSession, server),
        conn_options=FAST_RETRY,
        **kwargs,
    )


async def test_livekit_inference_routes_the_session_through_the_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    monkeypatch.delenv("META_API_KEY", raising=False)
    server = FakeMuse()
    model = _inference_model(
        server,
        base_url="https://agent-gateway.livekit.cloud/v1",
        provider="meta",
        region_restrictions="us",
        turn_detection="native_vad",
        endpointing_delay_ms=800,
        delegation="client",
    )
    assert model.provider == "livekit"
    session = model.session()
    rec = Recorder(session)
    await session._update_session(
        instructions="hi", chat_ctx=llm.ChatContext.empty(), tools=[delegate]
    )
    await settle()
    await session.update_instructions("hello")
    await settle()
    assert len(server.sockets) == 2 and not rec.errors

    tokens = []
    for ws in server.sockets:
        parsed = urlparse(ws.url)
        assert (parsed.scheme, parsed.netloc, parsed.path) == (
            "wss",
            "agent-gateway.livekit.cloud",
            "/v1/realtime",
        )
        assert parse_qs(parsed.query) == {"model": ["meta/muse-realtime-voice-1.0"]}
        assert ws.headers["X-LiveKit-Inference-Provider"] == "meta"
        assert ws.headers["X-LiveKit-Deployment-Tags"] == "us"
        assert ws.headers["User-Agent"].startswith("LiveKit Agents/")
        scheme, _, token = ws.headers["Authorization"].partition(" ")
        assert scheme == "Bearer" and token.count(".") == 2
        tokens.append(token)
        # the gateway supplies the Meta credential, and the session settings pass through
        assert ws.handshake is not None
        assert ws.handshake["authorization"] == {"access_token": "livekit-inference"}
        session_cfg = ws.handshake["session"]
        assert session_cfg["delegation"]["type"] == "CLIENT"
        turn = session_cfg["audio"]["input"]["turn_detection"]
        assert turn["vad_settings"] == {"type": "native_vad", "endpointing_delay_ms": 800}
    assert len(tokens) == 2
    await session.aclose()


async def test_livekit_inference_reports_a_refused_voice_and_its_field() -> None:
    # the gateway forwards Meta's handshake refusal unchanged
    server = FakeMuse()
    server.hold_handshakes = True
    session = realtime_model.RealtimeModel.with_livekit_inference(
        api_key="lk-key",
        api_secret="lk-secret-0123456789abcdef0123456789",
        http_session=cast(aiohttp.ClientSession, server),
        conn_options=NO_RETRY,
        voice="made-up-voice",
    ).session()
    rec = Recorder(session)
    await session._update_session(instructions="Hi.", chat_ctx=llm.ChatContext.empty(), tools=[])
    await settle()
    server.ws.emit(
        "error",
        error={
            "type": "invalid_request_error",
            "param": "session.audio.output.voice",
            "message": "Unknown voice. Valid voices: rain, jade, flint",
        },
    )
    server.ws.server_close(1008)
    await asyncio.sleep(1)
    assert rec.errors
    message = str(rec.errors[0].error)
    assert "session.audio.output.voice: Unknown voice. Valid voices: rain, jade, flint" in message
    await session.aclose()


def test_livekit_inference_rejects_a_1500_ms_endpointing_delay() -> None:
    with pytest.raises(ValueError):
        realtime_model.RealtimeModel.with_livekit_inference(
            api_key="lk-key",
            api_secret="lk-secret-0123456789abcdef0123456789",
            endpointing_delay_ms=1500,
        )


def test_livekit_inference_url_from_the_base_url() -> None:
    server = FakeMuse()
    local = _inference_model(server, base_url="http://localhost:8080/v1/")
    assert local._opts.url == "ws://localhost:8080/v1/realtime"
    with pytest.raises(ValueError):
        _inference_model(server, url="wss://api.meta.ai/v1/voice/realtime")
    with pytest.raises(ValueError):
        _inference_model(server, access_token="meta-key")


async def test_adding_web_search_reconnects() -> None:
    server = FakeMuse()
    session, _ = await start(server, tools=[get_weather])
    await session.update_tools([get_weather, realtime_model.WebSearch()])
    await settle()
    assert len(server.sockets) == 2 and server.ws.handshake is not None
    tools = server.ws.handshake["session"]["delegation"]["responses"]["tools"]
    assert tools[-1] == {"type": "web_search"}
    await session.aclose()


async def test_web_search_needs_responses_delegation(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="livekit.agents")
    server = FakeMuse()
    session, _ = await start(server, tools=[delegate, realtime_model.WebSearch()])
    assert server.ws.handshake is not None
    assert server.ws.handshake["session"]["delegation"] == {"type": "CLIENT"}
    # the ignored web search doesn't cost the voice model the delegate tool's description
    assert "the order system" in server.ws.handshake["session"]["delegation_instructions"]
    assert [r.getMessage() for r in caplog.records] == [
        "web search needs RESPONSES delegation; ignoring it in this session"
    ]
    await session.aclose()


async def test_documented_progress_events_are_ignored_quietly(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="livekit.agents")
    server = FakeMuse()
    session, rec = await start(server)
    ws = server.ws
    caplog.clear()
    for event_type in sorted(proto.IGNORED_EVENTS):
        ws.emit(event_type)
    ws.emit("response.something_new")
    await settle()
    assert [r.getMessage() for r in caplog.records] == [
        "unhandled Muse Realtime Voice event response.something_new"
    ]
    assert rec.errors == []
    await session.aclose()


async def test_no_deletes_with_responses_delegation_either() -> None:
    server = FakeMuse()
    session, rec = await start(server, tools=[get_weather])
    ws = server.ws
    user_turn(ws, "item_u1", "hello there")
    await settle()
    ctx = session.chat_ctx
    ctx.remove("item_u1")
    await session.update_chat_ctx(ctx)
    await settle()
    assert ws.events == [] and rec.errors == [] and session.chat_ctx.items == []
    await session.aclose()


async def test_delegated_call_outside_a_reply_gets_its_own_generation() -> None:
    server = FakeMuse()
    session, rec = await start(server, tools=[get_weather])

    server.ws.emit(
        "delegation.tool_call",
        delegation_id="dlg_1",
        call_id="call_1",
        name="get_weather",
        arguments='{"city": "Oslo"}',
    )
    await settle()
    [gen] = rec.generations
    text, frames, calls = await drain(gen)
    assert gen.user_initiated is False and text == "" and frames == []
    assert [c.call_id for c in calls] == ["call_1"]
    assert rec.response_metrics == []  # no response behind it
    await session.aclose()


async def test_client_delegation_surfaces_as_the_delegate_tool() -> None:
    server = FakeMuse()
    session, rec = await start(server, instructions="You are a shop assistant.", tools=[delegate])
    ws = server.ws
    assert ws.handshake is not None
    assert ws.handshake["session"]["delegation"] == {"type": "CLIENT"}
    # the delegate tool's description describes the backend, in the delegation instructions;
    # the agent's instructions go out unchanged
    assert ws.handshake["session"]["instructions"] == "You are a shop assistant."
    assert ws.handshake["session"]["delegation_instructions"] == (
        "## Delegated Backend Capabilities\n\nThe backend can use these tools:\n"
        "- `delegate`: Hand the user's request to the order system."
    )

    user_turn(ws, "item_u1", "where is my order")
    reply(ws, "resp_1", "Let me check.", done=False)
    ws.emit("conversation.delegation.created", delegation_id="dlg_1")
    ws.emit("response.done", response={"id": "resp_1", "status": "completed"})
    await settle()
    _, _, calls = await drain(rec.generations[0])
    assert [(c.call_id, c.name, json.loads(c.arguments)) for c in calls] == [
        ("dlg_1", "delegate", {"request": "where is my order"})
    ]

    ctx = session.chat_ctx
    ctx.items.append(
        llm.FunctionCallOutput(
            call_id="dlg_1", name="delegate", output="order 42 ships tomorrow", is_error=False
        )
    )
    await session.update_chat_ctx(ctx)
    await settle()
    assert [e["message"] for e in ws.events] == [
        {
            "type": "conversation.item.create",
            "item": {
                "type": "commentary",
                "role": "delegation_output",
                "delegation_id": "dlg_1",
                "content": [{"type": "input_text", "text": "order 42 ships tomorrow"}],
            },
        },
        {"type": "response.create"},
    ]
    await session.aclose()


async def test_client_delegation_request_uses_the_turn_in_progress() -> None:
    # the final transcript comes after response.created, so it can trail the delegation: the
    # request is the turn's final transcript, not the part transcribed when Muse delegated
    server = FakeMuse()
    session, rec = await start(server, tools=[delegate])
    ws = server.ws
    user_turn(ws, "item_u1", "where is my order")
    reply(ws, "resp_1", "It ships today.")
    ws.emit("input_audio_buffer.speech_started", item_id="item_u2", audio_start_ms=0)
    for delta in (" Cancel order ", "42"):
        ws.emit("conversation.item.input_audio_transcription.delta", item_id="item_u2", delta=delta)
    reply(ws, "resp_2", "Let me check.", done=False)
    ws.emit("conversation.delegation.created", delegation_id="dlg_1")
    ws.emit("response.done", response={"id": "resp_2", "status": "completed"})
    await settle()
    count = len(rec.generations)
    ws.emit(
        "conversation.item.input_audio_transcription.completed",
        item_id="item_u2",
        content_index=0,
        transcript=" Cancel order 42, actually order 24. ",
    )
    await settle()
    assert len(rec.generations) == count + 1
    _, _, calls = await drain(rec.generations[-1])
    assert [json.loads(c.arguments) for c in calls] == [
        {"request": "Cancel order 42, actually order 24."}
    ]

    # with no final transcript by the deadline, the turn's own partial one is the request
    ws.emit("input_audio_buffer.speech_started", item_id="item_u3", audio_start_ms=0)
    for delta in (" And my ", "refund?"):
        ws.emit("conversation.item.input_audio_transcription.delta", item_id="item_u3", delta=delta)
    ws.emit("conversation.delegation.created", delegation_id="dlg_2")
    await settle()
    count = len(rec.generations)
    await asyncio.sleep(realtime_model._DELEGATION_TRANSCRIPT_WAIT + 0.1)
    assert len(rec.generations) == count + 1
    _, _, calls = await drain(rec.generations[-1])
    assert [(c.call_id, json.loads(c.arguments)) for c in calls] == [
        ("dlg_2", {"request": "And my refund?"})
    ]
    await session.aclose()


async def test_long_text_items_are_cut_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    # the plugin cuts the text of a delegate result or reply instructions to 1,024 tokens
    caplog.set_level(logging.WARNING, logger="livekit.agents")
    server = FakeMuse()
    session, rec = await start(server, tools=[delegate])
    ws = server.ws
    ws.emit("conversation.delegation.created", delegation_id="dlg_1")
    await settle()
    ctx = session.chat_ctx
    ctx.items.append(
        llm.FunctionCallOutput(call_id="dlg_1", name="delegate", output="x" * 6000, is_error=False)
    )
    await session.update_chat_ctx(ctx)
    fut = session.generate_reply(instructions="z" * 4500)
    await settle()
    texts = [m["item"]["content"][0]["text"] for m in ws.of_type("conversation.item.create")]
    assert [(t[0], len(t)) for t in texts] == [("x", 3072), ("z", 3072)]
    assert rec.errors == []
    warnings = [r.getMessage() for r in caplog.records]
    assert len(warnings) == 2 and all("xxx" not in w and "zzz" not in w for w in warnings)
    fut.cancel()
    await session.aclose()


async def test_a_silent_client_delegation_result_asks_for_no_reply() -> None:
    server = FakeMuse()
    session, _ = await start(server, tools=[delegate])
    ws = server.ws
    for delegation_id, reply_required in (("dlg_1", False), ("dlg_2", True)):
        ws.emit("conversation.delegation.created", delegation_id=delegation_id)
        await settle()
        ctx = session.chat_ctx
        ctx.items.append(
            llm.FunctionCallOutput(
                call_id=delegation_id,
                name="delegate",
                output="done",
                is_error=False,
                reply_required=reply_required,
            )
        )
        await session.update_chat_ctx(ctx)
        await settle()
    outputs = [
        m["item"]["delegation_id"]
        for m in ws.of_type("conversation.item.create")
        if "delegation_id" in m["item"]
    ]
    assert outputs == ["dlg_1", "dlg_2"]
    assert len(ws.of_type("response.create")) == 1
    await session.aclose()


async def test_unheard_results_note_reaches_muse_until_a_reply_says_it() -> None:
    server = FakeMuse()
    model = make_model(server)
    session = model.session()
    await session._update_session(instructions="", chat_ctx=llm.ChatContext.empty(), tools=[])
    await settle()
    ws = server.ws
    agent_ctx = llm.ChatContext.empty()
    await session._send_unheard_results_note(agent_ctx, "the user didn't hear: booking ABC123")
    await settle()
    note = [
        m["item"]
        for m in ws.of_type("conversation.item.create")
        if m["item"].get("role") == "developer"
    ]
    assert [i["content"][0]["text"] for i in note] == ["the user didn't hear: booking ABC123"]
    assert [i.text_content for i in agent_ctx.messages() if i.role == "system"] == [
        "the user didn't hear: booking ABC123"
    ]

    # a reconnection before any reply sends it again
    model.update_options(language="es")
    await settle()
    assert len(server.sockets) == 2
    ws = server.ws
    assert [
        m["item"]["content"][0]["text"]
        for m in ws.of_type("conversation.item.create")
        if m["item"].get("role") == "developer"
    ] == ["the user didn't hear: booking ABC123"]

    # once a reply has been heard, this session is told so (the server deletes nothing), once,
    # and the next session doesn't get the note
    reply(ws, "resp_1", "Your booking is ABC123.")
    await settle()
    reply(ws, "resp_2", "Anything else?")
    await settle()
    assert [
        m["item"]["content"][0]["text"]
        for m in ws.of_type("conversation.item.create")
        if m["item"].get("role") == "developer"
    ] == [
        "the user didn't hear: booking ABC123",
        proto.UNHEARD_RESULTS_HEARD_INSTRUCTION,
    ]
    model.update_options(language="fr")
    await settle()
    assert len(server.sockets) == 3
    assert [
        m
        for m in server.ws.of_type("conversation.item.create")
        if m["item"].get("role") == "developer"
    ] == []
    await session.aclose()


async def test_delegation_mode_can_be_forced_or_turned_off() -> None:
    server = FakeMuse()
    off, _ = await start(server, tools=[get_weather], delegation=None)
    assert server.ws.handshake is not None
    assert "delegation" not in server.ws.handshake["session"]
    await off.aclose()

    # the delegate tool is never a backend tool
    responses, _ = await start(server, tools=[delegate], delegation="responses")
    assert server.ws.handshake is not None
    assert server.ws.handshake["session"]["delegation"] == {"type": "RESPONSES"}
    await responses.aclose()

    client, rec = await start(server, tools=[get_weather], delegation="client")
    ws = server.ws
    assert ws.handshake is not None and ws.handshake["session"]["delegation"] == {"type": "CLIENT"}
    # without a delegate tool, the delegation is answered that no backend is available
    ws.emit("conversation.delegation.created", delegation_id="dlg_1")
    await settle()
    assert rec.generations == []
    [item] = [m["item"] for m in ws.of_type("conversation.item.create")]
    assert item["delegation_id"] == "dlg_1"
    assert item["content"] == [{"type": "input_text", "text": "No backend is available."}]
    assert ws.of_type("response.create") == [{"type": "response.create"}]
    await client.aclose()


@pytest.mark.parametrize(
    ("tools", "options", "delegation_instructions"),
    [
        ([get_weather], {}, None),
        (
            [delegate],
            {},
            "- `delegate`: Hand the user's request to the order system.",
        ),
        (
            [delegate],
            {"backend_description": "- Weather for any city, live."},
            "- Weather for any city, live.",
        ),
    ],
    ids=["responses", "client-from-tool", "client-custom"],
)
async def test_backend_description_options(
    tools: list[Any], options: dict[str, Any], delegation_instructions: str | None
) -> None:
    server = FakeMuse()
    session, _ = await start(server, instructions="You are a weather bot.", tools=tools, **options)

    assert server.ws.handshake is not None
    sent = server.ws.handshake["session"]
    assert sent["instructions"] == "You are a weather bot."  # never changed
    if delegation_instructions is None:
        assert "delegation_instructions" not in sent  # the server writes them from the tools
    else:
        assert sent["delegation_instructions"] == (
            "## Delegated Backend Capabilities\n\nThe backend can use these tools:\n"
            + delegation_instructions
        )
    await session.aclose()


async def test_generate_reply_instructions_become_a_developer_instruction() -> None:
    server = FakeMuse()
    session, _ = await start(server)

    fut = session.generate_reply(instructions="Greet the user.", tool_choice="none")
    await settle()
    ws = server.ws
    assert [e["message"] for e in ws.events] == [
        {
            "type": "conversation.item.create",
            "item": {
                "type": "instruction",
                "role": "developer",
                "content": [{"type": "input_text", "text": "Greet the user."}],
            },
        },
        {"type": "response.create"},  # response.create takes no parameters
    ]
    reply(ws, "resp_1", "Hello there!")
    gen = await asyncio.wait_for(fut, 1)
    assert gen.user_initiated is True
    assert (await drain(gen))[0] == "Hello there!"
    await session.aclose()


async def test_generate_reply_waits_for_the_active_response() -> None:
    server = FakeMuse()
    session, rec = await start(server)
    ws = server.ws
    user_turn(ws, "item_u1", "tell me a story")
    reply(ws, "resp_1", "Once upon a time", done=False)  # the voice model's own reply, ongoing
    await settle()

    fut = session.generate_reply()
    await settle()
    assert ws.of_type("response.create") == []  # the server would refuse it mid-reply
    ws.emit("response.done", response={"id": "resp_1", "status": "completed"})
    await settle()
    assert ws.of_type("response.create") == [{"type": "response.create"}]
    reply(ws, "resp_2", "The end.")
    gen = await asyncio.wait_for(fut, 1)
    assert gen.user_initiated and gen.response_id == "resp_2"
    assert rec.errors == []
    await session.aclose()


async def test_generate_reply_times_out_ten_seconds_after_it_is_sent() -> None:
    server = FakeMuse()
    session, _ = await start(server)
    ws = server.ws
    reply(ws, "resp_1", "A long story", done=False)
    await settle()

    fut = session.generate_reply()
    await asyncio.sleep(30)  # waiting for the active response doesn't count
    assert not fut.done() and ws.of_type("response.create") == []
    ws.emit("response.done", response={"id": "resp_1", "status": "completed"})
    await settle()
    assert len(ws.of_type("response.create")) == 1
    await asyncio.sleep(9.9)
    assert not fut.done()
    await asyncio.sleep(0.2)
    with pytest.raises(llm.RealtimeError, match="timed out"):
        await fut
    await session.aclose()


async def test_interrupt_fails_a_queued_reply() -> None:
    server = FakeMuse()
    session, _ = await start(server)
    ws = server.ws
    reply(ws, "resp_1", "Talking", done=False)
    await settle()

    fut = session.generate_reply()
    session.interrupt()
    with pytest.raises(llm.RealtimeError, match="interrupted"):
        await asyncio.wait_for(fut, 1)
    await settle()
    assert len(ws.of_type("response.cancel")) == 1
    ws.emit("response.done", response={"id": "resp_1", "status": "cancelled"})
    await settle()
    assert ws.of_type("response.create") == []  # the queued request was dropped
    await session.aclose()


async def test_interrupt_cancels_the_active_response() -> None:
    server = FakeMuse()
    session, rec = await start(server)
    ws = server.ws
    fut = session.generate_reply()
    await settle()
    reply(ws, "resp_1", "A very long", done=False)
    gen = await asyncio.wait_for(fut, 1)

    session.interrupt()
    session.interrupt()  # one cancel is enough
    await settle()
    [cancel] = [e for e in ws.events if e["type"] == "response.cancel"]
    # naming the response: a cancel that arrives late can't cancel the next one
    assert cancel["message"] == {"type": "response.cancel", "response_id": "resp_1"}
    ws.emit(
        "response.done",
        response={
            "id": "resp_1",
            "status": "cancelled",
            "status_details": {"type": "cancelled", "reason": "client_cancelled"},
        },
    )
    await settle()
    _, frames, _ = await drain(gen)
    assert frames
    [metrics] = rec.response_metrics
    assert metrics.request_id == "resp_1" and metrics.cancelled is True
    assert rec.errors == []
    await session.aclose()


async def test_cancel_refused_after_the_response_ended_is_not_an_error() -> None:
    # a cancel that arrives after its response ended is refused with an error naming
    # no client event; it is neither surfaced nor taken as the answer to a reply request
    server = FakeMuse()
    session, rec = await start(server)
    ws = server.ws
    reply(ws, "resp_1", "Nearly done", done=False)
    await settle()
    ws.emit("response.done", response={"id": "resp_1", "status": "completed"})  # on its way
    session.interrupt()
    fut = session.generate_reply()
    await settle()
    assert len(ws.of_type("response.cancel")) == 1 and len(ws.of_type("response.create")) == 1
    assert not fut.done()
    reply(ws, "resp_2", "Next.")
    assert (await asyncio.wait_for(fut, 1)).response_id == "resp_2"
    assert rec.errors == []
    await session.aclose()


async def test_cancelled_reply_discards_its_response() -> None:
    server = FakeMuse()
    session, rec = await start(server)
    ws = server.ws
    fut = session.generate_reply()
    await settle()

    fut.cancel()  # the speech was interrupted before the server created the response
    reply(ws, "resp_1", "Too late", done=False)
    await settle()
    assert rec.generations == []
    assert len(ws.of_type("response.cancel")) == 1
    ws.emit("response.done", response={"id": "resp_1", "status": "cancelled"})
    await settle()

    fut2 = session.generate_reply()
    await settle()
    reply(ws, "resp_2", "Hi.")
    assert (await asyncio.wait_for(fut2, 1)).response_id == "resp_2"
    assert [m.request_id for m in rec.response_metrics] == ["resp_2"]
    await session.aclose()


async def test_bare_generate_reply_after_a_reply_adds_a_continue_instruction() -> None:
    server = FakeMuse()
    session, rec = await start(server)
    ws = server.ws
    first = session.generate_reply(instructions="Greet the user.")
    await settle()
    reply(ws, "resp_1", "Hello!")
    await asyncio.wait_for(first, 1)
    await settle()

    second = session.generate_reply()  # nothing new since the reply
    await settle()
    texts = [m["item"]["content"][0]["text"] for m in ws.of_type("conversation.item.create")]
    assert texts == ["Greet the user.", proto.CONTINUE_INSTRUCTION]
    reply(ws, "resp_2", "Anything else?")
    assert (await asyncio.wait_for(second, 1)).response_id == "resp_2"
    assert rec.errors == []  # the server took both requests
    await session.aclose()


async def test_rejected_reply_fails_fast_and_session_recovers() -> None:
    server = FakeMuse()
    server.reject_next_response_creates = 1
    session, rec = await start(server)
    ws = server.ws

    started_at = asyncio.get_running_loop().time()
    with pytest.raises(llm.RealtimeError, match="refused for the test"):
        await asyncio.wait_for(session.generate_reply(instructions="Say hello."), 5)
    assert asyncio.get_running_loop().time() - started_at < 1  # not the 10 s timeout
    [error] = rec.errors
    assert error.recoverable is True

    # an error that names no client event fails the request in flight too
    fut = session.generate_reply(instructions="Try again.")
    await settle()
    ws.emit("error", error={"type": "server_error", "code": "busy", "message": "server busy"})
    with pytest.raises(llm.RealtimeError, match="server busy") as exc_info:
        await asyncio.wait_for(fut, 5)
    assert exc_info.value.code == "busy"

    fut = session.generate_reply(instructions="Once more.")
    await settle()
    reply(ws, "resp_1", "Hello!")
    assert (await asyncio.wait_for(fut, 1)).response_id == "resp_1"
    await session.aclose()


async def test_delegation_instructions_option() -> None:
    server = FakeMuse()
    session, _ = await start(
        server, tools=[get_weather], delegation_instructions="Delegate weather questions."
    )
    assert server.ws.handshake is not None
    assert server.ws.handshake["session"]["delegation_instructions"] == (
        "Delegate weather questions."
    )
    await session.aclose()

    session, _ = await start(server, delegation_instructions="Delegate weather questions.")
    assert server.ws.handshake is not None
    assert "delegation_instructions" not in server.ws.handshake["session"]
    await session.aclose()


async def test_commit_audio_ends_turns_with_client_side_turn_detection() -> None:
    server = FakeMuse()
    session, _ = await start(server, turn_detection_disabled=True, endpointing_delay_ms=600)
    ws = server.ws
    assert ws.handshake is not None
    assert ws.handshake["session"]["audio"]["input"]["turn_detection"] == {
        "create_response": False,
        "vad_settings": {"type": "manual_endpointing"},
    }

    session.push_audio(rtc.AudioFrame(b"\x01\x00" * 1800, 24000, 1, 1800))  # 75 ms
    ws.emit("input_audio_buffer.speech_started", audio_start_ms=0, item_id="item_u1")
    await settle()
    session.commit_audio()
    await settle()
    assert [e["type"] for e in ws.events] == [
        "input_audio_buffer.append",
        "input_audio_buffer.append",
        "input_audio_buffer.commit",
    ]
    sizes = [len(base64.b64decode(m["audio"])) for m in ws.of_type("input_audio_buffer.append")]
    assert sizes == [2400, 1200]  # the buffered remainder goes out before the commit

    # with native_vad the server ends turns and refuses a commit, so none is sent
    vad_session, _ = await start(server)
    vad_session.commit_audio()
    await settle()
    assert server.ws.of_type("input_audio_buffer.commit") == []
    await session.aclose()
    await vad_session.aclose()


async def test_silence_keeps_an_idle_connection_open() -> None:
    # the server drops a client that sends nothing for about 2 minutes
    server = FakeMuse()
    session, _ = await start(server, turn_detection_disabled=True)
    ws = server.ws
    silence = b"\x00\x00" * 2400  # 100 ms

    def sent() -> list[bytes]:
        return [base64.b64decode(m["audio"]) for m in ws.of_type("input_audio_buffer.append")]

    session.push_audio(rtc.AudioFrame(b"\x01\x00" * 2400, 24000, 1, 2400))
    await asyncio.sleep(29)
    assert silence not in sent()  # input stopped less than 30 s ago
    await asyncio.sleep(2)
    # then silence in real time: 100 ms every 100 ms
    assert 5 <= sent().count(silence) <= 15

    # input resumes and the silence stops
    session.push_audio(rtc.AudioFrame(b"\x01\x00" * 2400, 24000, 1, 2400))
    await settle()
    count = len(sent())
    await asyncio.sleep(10)
    assert len(sent()) == count

    # silence never ends a push-to-talk turn or asks for a reply
    session.commit_audio()
    await settle()
    assert ws.of_type("input_audio_buffer.commit") == [] and ws.of_type("response.create") == []
    await session.aclose()


async def test_silence_starts_30s_after_connecting_without_audio() -> None:
    server = FakeMuse()
    session, _ = await start(server)
    ws = server.ws
    await asyncio.sleep(29)
    assert ws.of_type("input_audio_buffer.append") == []
    await asyncio.sleep(1.5)
    appends = ws.of_type("input_audio_buffer.append")
    assert appends and all(base64.b64decode(m["audio"]) == b"\x00\x00" * 2400 for m in appends)
    await session.aclose()
    count = len(ws.of_type("input_audio_buffer.append"))
    await asyncio.sleep(1)
    assert len(ws.of_type("input_audio_buffer.append")) == count  # stops on close


async def test_transcription_failure_releases_a_held_reply() -> None:
    server = FakeMuse()
    session, _ = await start(server, turn_detection_disabled=True)
    ws = server.ws
    session.push_audio(rtc.AudioFrame(b"\x01\x00" * 2400, 24000, 1, 2400))
    ws.emit("input_audio_buffer.speech_started", audio_start_ms=0, item_id="item_u1")
    await settle()
    session.commit_audio()
    fut = session.generate_reply()
    await settle()
    assert ws.of_type("response.create") == []
    ws.emit(
        "conversation.item.input_audio_transcription.failed",
        item_id="item_u1",
        content_index=0,
        error={"message": "transcription failed"},
    )
    await settle()
    assert len(ws.of_type("response.create")) == 1  # not after the 5 s fallback
    fut.cancel()
    await session.aclose()


async def test_reconnection_drops_a_pending_commit() -> None:
    server = FakeMuse()
    session, _ = await start(server, turn_detection_disabled=True)
    server.ws.emit("input_audio_buffer.speech_started", audio_start_ms=0, item_id="item_u1")
    await settle()
    session.commit_audio()
    server.ws.server_close(1011)  # the committed turn ends with the old session
    await asyncio.sleep(1)
    fut = session.generate_reply()
    await settle()
    assert len(server.sockets) == 2 and len(server.ws.of_type("response.create")) == 1
    fut.cancel()
    await session.aclose()


async def test_chat_ctx_changes_stay_local_until_the_next_handshake() -> None:
    server = FakeMuse()
    ctx = llm.ChatContext.empty()
    ctx.add_message(role="system", content="Instructions aren't history.")
    early = ctx.add_message(role="user", content="I live in Oslo.")
    ctx.add_message(role="assistant", content="Oslo is lovely.")
    session, rec = await start(server, chat_ctx=ctx, instructions="Be a pirate.")
    ws = server.ws
    assert ws.handshake is not None
    assert ws.handshake["session"]["preseeded_history"] == [
        {"role": "user", "text": "I live in Oslo."},
        {"role": "assistant", "text": "Oslo is lovely."},
    ]
    assert ws.events == []

    # the server takes no user or assistant text items and deletes nothing: added and
    # removed messages change only the local chat context, with no reconnection
    ctx = session.chat_ctx
    ctx.remove(early.id)
    ctx.add_message(role="user", content="I like tea.")
    ctx.add_message(role="assistant", content="Noted.")
    ctx.items.append(llm.FunctionCall(call_id="call_1", name="get_weather", arguments="{}"))
    await session.update_chat_ctx(ctx)
    await settle()
    assert ws.events == [] and len(server.sockets) == 1
    assert [i.text_content for i in session.chat_ctx.items if i.type == "message"] == [
        "Oslo is lovely.",
        "I like tea.",
        "Noted.",
    ]

    # the next handshake carries them
    await session.update_instructions("Be a robot.")
    await settle()
    assert len(server.sockets) == 2 and server.ws.handshake is not None
    assert server.ws.handshake["session"]["preseeded_history"] == [
        {"role": "assistant", "text": "Oslo is lovely."},
        {"role": "user", "text": "I like tea."},
        {"role": "assistant", "text": "Noted."},
    ]
    assert not ws.events and rec.errors == []
    await session.aclose()


async def test_a_pending_user_turn_is_preseeded_and_answered() -> None:
    # a restored conversation that ends with the user's question: the whole history goes in
    # the handshake, and the reply needs no instruction first, since the newest turn is the
    # user's (the delegation backend answers only a user turn that is new in the session, so
    # this one can't be delegated)
    server = FakeMuse()
    ctx = llm.ChatContext.empty()
    ctx.add_message(role="user", content="Hi there.")
    ctx.add_message(role="assistant", content="Hello! How can I help?")
    ctx.add_message(role="user", content="What's the weather in Paris?")
    session, rec = await start(server, chat_ctx=ctx, tools=[get_weather])
    ws = server.ws
    assert ws.handshake is not None
    assert ws.handshake["session"]["preseeded_history"] == [
        {"role": "user", "text": "Hi there."},
        {"role": "assistant", "text": "Hello! How can I help?"},
        {"role": "user", "text": "What's the weather in Paris?"},
    ]
    fut = session.generate_reply()
    await settle()
    assert [e["message"] for e in ws.events] == [{"type": "response.create"}]
    reply(ws, "resp_1", "I can't check live weather right now.")
    assert (await asyncio.wait_for(fut, 1)).response_id == "resp_1"
    assert rec.errors == []
    await session.aclose()


async def test_removed_messages_leave_the_server_at_the_next_handshake() -> None:
    server = FakeMuse()
    session, rec = await start(server, instructions="Be a pirate.")
    ws = server.ws
    user_turn(ws, "item_u1", "hello there")
    reply(ws, "resp_1", "Hi!")
    ctx = session.chat_ctx
    typed = ctx.add_message(role="user", content="I typed this.")
    await session.update_chat_ctx(ctx)
    await settle()

    # nothing is deleted on the server; the local chat context drops the messages
    ctx = session.chat_ctx
    for item_id in ("item_u1", typed.id):
        ctx.remove(item_id)
    await session.update_chat_ctx(ctx)
    await settle()
    assert ws.of_type("conversation.item.delete") == []
    assert ws.of_type("conversation.item.create") == []
    assert [i.id for i in session.chat_ctx.items] == ["resp_1"]

    # the next handshake preseeds the history without them
    await session.update_instructions("Be a robot.")
    await settle()
    assert len(server.sockets) == 2 and server.ws.handshake is not None
    assert server.ws.handshake["session"]["preseeded_history"] == [
        {"role": "assistant", "text": "Hi!"}
    ]
    assert rec.errors == []
    await session.aclose()


async def test_changing_instructions_or_tools_reconnects_with_the_history_preseeded() -> None:
    server = FakeMuse()
    session, rec = await start(server, instructions="Be a pirate.")
    ws = server.ws
    user_turn(ws, "item_u1", "hello there")
    reply(ws, "resp_1", "Ahoy!")
    await settle()

    await session.update_instructions("Be a pirate.")  # unchanged
    await session.update_tools([])
    await settle()
    assert len(server.sockets) == 1

    await session.update_instructions("Be a robot.")
    await settle()
    assert len(server.sockets) == 2 and ws.closed
    assert server.ws.handshake is not None
    assert server.ws.handshake["session"]["instructions"] == "Be a robot."
    assert server.ws.handshake["session"]["preseeded_history"] == [
        {"role": "user", "text": "hello there"},
        {"role": "assistant", "text": "Ahoy!"},
    ]
    assert len(rec.of("session_reconnected")) == 1 and rec.errors == []

    await session.update_tools([get_weather])
    await settle()
    assert len(server.sockets) == 3 and server.ws.handshake is not None
    assert server.ws.handshake["session"]["delegation"]["type"] == "RESPONSES"
    await session.aclose()


async def test_reply_requested_with_new_settings_goes_to_the_new_session() -> None:
    # e.g. the next agent's greeting, right after a handoff changed the instructions
    server = FakeMuse()
    session, _ = await start(server, instructions="Be a pirate.")
    old = server.ws
    await session.update_instructions("Be a robot.")
    fut = session.generate_reply()
    await settle()
    new = server.ws
    assert new is not old and old.of_type("response.create") == []
    assert len(new.of_type("response.create")) == 1
    reply(new, "resp_1", "Beep.")
    assert (await asyncio.wait_for(fut, 1)).response_id == "resp_1"
    await session.aclose()


async def test_reply_queued_while_settings_change_in_the_handshake_goes_to_the_new_session() -> (
    None
):
    # the reply waits for the reconnection the new settings need, rather than going out on the
    # session that is about to close
    server = FakeMuse()
    server.hold_handshakes = True
    session, _ = await start(server, instructions="Be a pirate.")
    old = server.ws
    fut = session.generate_reply()
    await session.update_instructions("Be a robot.")
    old.accept()
    await settle()
    new = server.ws
    assert new is not old and old.of_type("response.create") == []
    new.accept()
    await settle()
    assert new.handshake is not None and new.handshake["session"]["instructions"] == "Be a robot."
    assert len(new.of_type("response.create")) == 1
    reply(new, "resp_1", "Beep.")
    assert (await asyncio.wait_for(fut, 1)).response_id == "resp_1"
    await session.aclose()


async def test_settings_change_waits_for_the_active_reply() -> None:
    server = FakeMuse()
    session, rec = await start(server, instructions="Be a pirate.")
    ws = server.ws
    reply(ws, "resp_1", "Ahoy, a long tale", done=False)
    await settle()
    await session.update_instructions("Be a robot.")
    await settle()
    assert len(server.sockets) == 1 and not ws.closed  # the reply isn't cut off
    ws.emit("response.done", response={"id": "resp_1", "status": "completed"})
    await settle()
    assert len(server.sockets) == 2 and ws.closed
    assert server.ws.handshake is not None
    assert server.ws.handshake["session"]["instructions"] == "Be a robot."
    text, frames, _ = await drain(rec.generations[0])
    assert text == "Ahoy, a long tale" and len(frames) == 2
    assert [m.cancelled for m in rec.response_metrics] == [False]
    await session.aclose()


async def test_typed_user_input_fails_at_once_and_the_session_carries_on() -> None:
    # generate_reply(user_input=...), and room text chat: the framework adds the user's message
    # to the chat context, then asks for a reply. The server takes no user text item.
    server = FakeMuse()
    session, rec = await start(server, instructions="Be a pirate.")
    ws = server.ws
    user_turn(ws, "item_u1", "hello there")
    reply(ws, "resp_1", "Ahoy!")
    await settle()
    ctx = session.chat_ctx
    typed = ctx.add_message(role="user", content="My name is Zed.")
    await session.update_chat_ctx(ctx)
    fut = session.generate_reply()
    assert fut.done()
    with pytest.raises(llm.RealtimeError, match="takes the user's turns as speech"):
        fut.result()
    await settle()
    assert ws.events == [] and not ws.closed and rec.errors == []
    assert session.chat_ctx.get_by_id(typed.id) is not None  # it stays in the chat context

    # refused once: the next reply request goes out as usual
    fut = session.generate_reply(instructions="Ask how you can help.")
    await settle()
    texts = [m["item"]["content"][0]["text"] for m in ws.of_type("conversation.item.create")]
    assert texts == ["Ask how you can help."] and len(ws.of_type("response.create")) == 1
    reply(ws, "resp_2", "How can I help?")
    assert (await asyncio.wait_for(fut, 1)).response_id == "resp_2"

    # speech since the typed message: a reply answers that turn
    ctx = session.chat_ctx
    ctx.add_message(role="user", content="Another typed line.")
    await session.update_chat_ctx(ctx)
    user_turn(ws, "item_u2", "what time is it")
    await settle()
    fut = session.generate_reply()
    await settle()
    assert len(ws.of_type("response.create")) == 2
    fut.cancel()

    # the next handshake carries the typed messages as history
    await session.update_instructions("Be a robot.")
    await settle()
    assert server.ws.handshake is not None
    texts = [t["text"] for t in server.ws.handshake["session"]["preseeded_history"]]
    assert "My name is Zed." in texts and "Another typed line." in texts
    assert rec.errors == []
    await session.aclose()


async def test_typed_user_input_during_the_handshake_fails_too() -> None:
    # e.g. generate_reply(user_input=...) from on_enter, once the handshake has taken the
    # history: the message reaches the server only with the next handshake
    server = FakeMuse()
    server.hold_handshakes = True
    session, rec = await start(server)
    ws = server.ws
    assert ws.handshake is not None and "preseeded_history" not in ws.handshake["session"]
    ctx = session.chat_ctx
    ctx.add_message(role="user", content="My name is Zed. Greet me by name.")
    await session.update_chat_ctx(ctx)
    with pytest.raises(llm.RealtimeError, match="takes the user's turns as speech"):
        await session.generate_reply()
    ws.accept()
    await settle()
    assert ws.events == [] and rec.errors == []
    await session.aclose()


async def test_handshake_server_error_is_retried_with_what_changed_preseeded() -> None:
    # a session the server can't open gets server_error and 1011: retried with backoff, and
    # the retry's handshake carries what changed meanwhile
    server = FakeMuse()
    server.hold_handshakes = True
    session, rec = await start(server)
    first = server.ws
    ctx = session.chat_ctx
    ctx.add_message(role="user", content="I live in Oslo.")
    await session.update_chat_ctx(ctx)
    server.hold_handshakes = False
    first.emit("error", error={"type": "server_error", "message": "could not open the session"})
    first.server_close(1011)
    await asyncio.sleep(1)
    retry = server.ws
    assert retry is not first and retry.handshake is not None and not retry.closed
    assert retry.handshake["session"]["preseeded_history"] == [
        {"role": "user", "text": "I live in Oslo."}
    ]
    assert first.events == [] and retry.events == []
    assert [e.recoverable for e in rec.errors] == [True]
    await session.aclose()


async def test_session_limit_reconnects_with_the_history_preseeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # an hour with no input would stream an hour of silence; it isn't what this test is about
    monkeypatch.setattr(realtime_model, "_IDLE_SILENCE_AFTER", 1e9)
    server = FakeMuse()
    session, rec = await start(server)
    ws = server.ws
    user_turn(ws, "item_u1", "hello there")
    reply(ws, "resp_1", "Hi!")
    await asyncio.sleep(3600)

    ws.server_close(1008)  # maximum session duration reached
    await settle()
    assert len(server.sockets) == 2 and server.ws.handshake is not None
    assert len(server.ws.handshake["session"]["preseeded_history"]) == 2
    assert rec.errors == [] and len(rec.of("session_reconnected")) == 1

    fut = session.generate_reply()
    await settle()
    reply(server.ws, "resp_2", "Still here.")
    assert (await asyncio.wait_for(fut, 1)).response_id == "resp_2"
    await session.aclose()


async def test_server_failure_is_retried_with_backoff() -> None:
    server = FakeMuse()
    server.close_after_handshake = 1011
    session, rec = await start(server)
    assert len(server.sockets) == 1

    server.close_after_handshake = None
    await asyncio.sleep(0.2)
    assert len(server.sockets) == 2
    fut = session.generate_reply()
    await settle()
    reply(server.ws, "resp_1", "Back.")
    assert (await asyncio.wait_for(fut, 1)).user_initiated
    assert [e for e in rec.errors if not e.recoverable] == []
    await session.aclose()


async def test_sessions_closed_quickly_end_in_a_fatal_error_after_the_retry_limit() -> None:
    server = FakeMuse()
    server.close_after_handshake = 1000
    session, rec = await start(server)  # max_retry=2
    fut = session.generate_reply()

    await asyncio.sleep(5)
    assert len(server.sockets) == 3  # the first session and two retries
    [fatal] = [e for e in rec.errors if not e.recoverable]
    assert isinstance(fatal.error, APIConnectionError) and fatal.error.retryable is False
    assert "closed 3 sessions in a row within 30s" in str(fatal.error)
    with pytest.raises(llm.RealtimeError, match="session failed"):
        await fut
    await session.aclose()


async def test_rejected_handshake_is_fatal() -> None:
    server = FakeMuse()
    server.reject_handshake = {
        "type": "invalid_request_error",
        "message": "Missing or invalid access token",
        "param": "authorization.access_token",
    }
    session, rec = await start(server)

    [error] = rec.errors
    assert error.recoverable is False and isinstance(error.error, APIConnectionError)
    assert error.error.retryable is False
    assert str(error.error) == (
        "Muse Realtime Voice rejected the session (invalid_request_error): "
        "authorization.access_token: Missing or invalid access token"
    )
    assert len(server.sockets) == 1 and server.ws.closed
    await session.aclose()


async def test_unreachable_endpoint_retries_then_fails() -> None:
    server = FakeMuse()
    server.connect_errors.extend([aiohttp.ClientConnectionError("refused")] * 2)
    session, rec = await start(
        server, conn_options=APIConnectOptions(max_retry=1, retry_interval=0.5, timeout=5)
    )

    await asyncio.sleep(2)
    assert [e.recoverable for e in rec.errors] == [True, False]
    assert server.sockets == []
    await session.aclose()


async def test_connection_errors_hide_their_cause() -> None:
    url = URL("wss://api.meta.ai/v1/voice/realtime")
    headers = CIMultiDictProxy(CIMultiDict({"Authorization": f"Bearer {API_KEY}"}))
    server = FakeMuse()
    server.connect_errors.append(
        aiohttp.WSServerHandshakeError(
            request_info=aiohttp.RequestInfo(url, "GET", headers, url),
            history=(),
            status=401,
            message="Invalid response status",
            headers=CIMultiDict(),
        )
    )
    session, rec = await start(server, conn_options=NO_RETRY)
    [refused] = rec.errors
    assert isinstance(refused.error, APIStatusError) and refused.error.status_code == 401
    assert refused.recoverable is False and refused.error.retryable is False
    assert refused.error.__cause__ is None and refused.error.__suppress_context__
    await session.aclose()

    server.connect_errors.append(aiohttp.ClientConnectionError(f"upgrade failed: Bearer {API_KEY}"))
    session, rec = await start(server, conn_options=NO_RETRY)
    [failed] = rec.errors
    assert str(failed.error) == "Muse Realtime Voice connection failed (ClientConnectionError)"
    assert failed.error.__cause__ is None and failed.error.__suppress_context__
    for error in (refused.error, failed.error):
        assert API_KEY not in f"{error} {error!r}"
    await session.aclose()


async def test_logs_and_errors_never_include_transcripts_or_tool_content(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="livekit.agents")
    server = FakeMuse()
    session, rec = await start(server, tools=[get_weather])
    ws = server.ws
    secret = "account 9876"

    user_turn(ws, "item_u1", f"what is the balance of {secret}")
    reply(ws, "resp_1", f"Checking {secret}.", done=False)
    ws.emit(
        "delegation.tool_call",
        delegation_id="dlg_1",
        call_id="call_1",
        name="get_weather",
        arguments=json.dumps({"city": secret}),
    )
    ws.emit("response.done", response={"id": "resp_1", "status": "completed"})
    ws.emit(
        "response.output_item.added",
        item={"content": [{"type": "output_text", "text": secret}]},
    )
    ws.emit("safety_violation", violation_type="PROMPT")
    ws.emit("delegation.response.done", delegation_id="dlg_1", status="failed", output_text=secret)
    ws.emit("response.done", response={"id": "resp_2", "status": "failed"})
    await settle()
    ctx = session.chat_ctx
    ctx.items.append(
        llm.FunctionCallOutput(call_id="call_9", name="get_weather", output=secret, is_error=False)
    )
    await session.update_chat_ctx(ctx)
    session.update_options(tool_choice="required")
    await settle()

    assert len(rec.errors) == 2 and caplog.records  # failures were reported and logged
    reported = [str(r.__dict__) for r in caplog.records]
    reported += [f"{e.error} {e.error!r}" for e in rec.errors]
    assert [text for text in reported if "9876" in text] == []
    await session.aclose()


async def test_aclose_fails_pending_replies_and_ends_the_active_generation() -> None:
    server = FakeMuse()
    session, rec = await start(server)
    ws = server.ws
    reply(ws, "resp_1", "Talking", done=False)
    await settle()
    queued = session.generate_reply()

    await session.aclose()
    with pytest.raises(llm.RealtimeError, match="closed"):
        await queued
    assert ws.closed
    text, frames, _ = await drain(rec.generations[0])
    assert text == "Talking" and frames
    with pytest.raises(llm.RealtimeError, match="closed"):
        await session.generate_reply()
    await session.aclose()  # closing twice is fine


class _WeatherAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="You are a weather assistant.")
        self.cities: list[str] = []

    @function_tool
    async def get_weather(self, city: str) -> str:
        """Get the weather for a city."""
        self.cities.append(city)
        return f"sunny in {city}"


async def test_agent_session_runs_a_delegated_tool_and_plays_the_answer() -> None:
    server = FakeMuse()

    def backend(ws: FakeSocket, event: dict[str, Any]) -> None:
        # the delegation backend answers once the tool output is in
        if event["type"] == "delegation.response.create":
            ws.emit("delegation.response.done", delegation_id="dlg_1", status="completed")
            reply(ws, "resp_2", "It's sunny in Paris.")

    server.on_event = backend
    model = make_model(server)
    agent = _WeatherAgent()
    items: list[llm.ChatItem] = []
    async with AgentSession(llm=model) as session:
        session.output.audio = FakeAudioOutput()
        session.on("conversation_item_added", lambda ev: items.append(ev.item))
        await session.start(agent)
        await settle()
        assert len(server.sockets) == 1  # connected as soon as the agent configured it

        ws = server.ws
        user_turn(ws, "item_u1", "what's the weather in Paris")
        reply(ws, "resp_1", "Let me check.", done=False)
        ws.emit(
            "delegation.tool_call",
            delegation_id="dlg_1",
            call_id="call_1",
            name="get_weather",
            arguments='{"city": "Paris"}',
        )
        ws.emit("delegation.response.done", delegation_id="dlg_1", status="completed")
        ws.emit("response.done", response={"id": "resp_1", "status": "completed"})

        def answered() -> bool:
            return any(
                i.type == "message" and i.role == "assistant" and "sunny" in (i.text_content or "")
                for i in items
            )

        async with asyncio.timeout(10):
            while not answered():
                await asyncio.sleep(0.05)

    assert agent.cities == ["Paris"]
    [handshake] = server.handshakes  # configured once, no reconnection
    # the agent's instructions go out unchanged; the server writes the delegation instructions
    assert handshake["session"]["instructions"] == "You are a weather assistant."
    assert "delegation_instructions" not in handshake["session"]
    assert [t["name"] for t in handshake["session"]["delegation"]["responses"]["tools"]] == [
        "get_weather"
    ]
    [output] = ws.of_type("delegation.item.create")
    assert output["item"]["output"] == {"type": "text", "value": "sunny in Paris"}
    assert [i.text_content for i in items if i.type == "message" and i.role == "user"] == [
        "what's the weather in Paris"
    ]
    await model.aclose()


async def test_an_interrupted_slow_tool_sends_its_real_output_under_the_call_id() -> None:
    # a released tool's "still in progress" would be taken as the call's one result
    server = FakeMuse()
    started = asyncio.Event()

    class SlowAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="test")

        @function_tool
        async def check_table(self) -> str:
            """Check for a free table."""
            started.set()
            await asyncio.sleep(INTERRUPTION_TIMEOUT + 3)
            return "a table is free at seven thirty"

    def backend(ws: FakeSocket, event: dict[str, Any]) -> None:
        if event["type"] == "delegation.response.create":
            ws.emit("delegation.response.done", delegation_id="dlg_1", status="completed")
            reply(ws, "resp_3", "Seven thirty is free.")

    server.on_event = backend
    model = make_model(server)
    async with AgentSession(llm=model) as session:
        session.output.audio = FakeAudioOutput()
        await session.start(SlowAgent())
        await settle()
        ws = server.ws
        user_turn(ws, "item_u1", "a table at seven?")
        reply(ws, "resp_1", "Let me check.", done=False)
        ws.emit(
            "delegation.tool_call",
            delegation_id="dlg_1",
            call_id="call_1",
            name="check_table",
            arguments="{}",
        )
        ws.emit("delegation.response.done", delegation_id="dlg_1", status="completed")
        await asyncio.wait_for(started.wait(), 5)

        # the user talks over the acknowledgement; the tool outlives the interruption timeout
        ws.emit("input_audio_buffer.speech_started", audio_start_ms=0, item_id="item_u2")
        ws.emit("response.done", response={"id": "resp_1", "status": "cancelled"})
        await asyncio.sleep(INTERRUPTION_TIMEOUT + 1)
        assert ws.of_type("delegation.item.create") == []  # no placeholder
        await asyncio.sleep(3)

        [output] = ws.of_type("delegation.item.create")
        assert output["item"]["call_id"] == "call_1"
        assert output["item"]["output"] == {
            "type": "text",
            "value": "a table is free at seven thirty",
        }
        assert len(ws.of_type("delegation.response.create")) == 1
        # the framework records the progress output and the result, as for any model; the
        # reply it asks for after the result is an empty generation, with nothing sent
        assert [i.call_id for i in session.history.items if i.type == "function_call_output"] == [
            "call_1",
            "call_1_final",
        ]
        await asyncio.sleep(1)
        assert ws.of_type("conversation.item.create") == []
        assert len(ws.of_type("response.create")) == 0
        rt_session = session._activity.realtime_llm_session  # type: ignore[union-attr]
        assert not rt_session._absorbed_replies and not rt_session._held_calls
    await model.aclose()


@pytest.mark.parametrize("interrupted", [False, True])
async def test_a_progress_update_leaves_the_call_open_for_the_real_output(
    interrupted: bool,
) -> None:
    # an update sent as the output would be taken as the call's one result
    server = FakeMuse()
    started = asyncio.Event()

    class SlowAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="test")

        @function_tool
        async def check_table(self, context: RunContext) -> str:
            """Check for a free table."""
            await context.update("checking...")
            started.set()
            await asyncio.sleep(INTERRUPTION_TIMEOUT + 3)
            return "a table is free at seven thirty"

    def backend(ws: FakeSocket, event: dict[str, Any]) -> None:
        if event["type"] == "delegation.response.create":
            ws.emit("delegation.response.done", delegation_id="dlg_1", status="completed")
            reply(ws, "resp_3", "Seven thirty is free.")

    server.on_event = backend
    model = make_model(server)
    async with AgentSession(llm=model) as session:
        session.output.audio = FakeAudioOutput()
        await session.start(SlowAgent())
        await settle()
        ws = server.ws
        user_turn(ws, "item_u1", "a table at seven?")
        reply(ws, "resp_1", "Let me check.", done=False)
        ws.emit(
            "delegation.tool_call",
            delegation_id="dlg_1",
            call_id="call_1",
            name="check_table",
            arguments="{}",
        )
        ws.emit("delegation.response.done", delegation_id="dlg_1", status="completed")
        await asyncio.wait_for(started.wait(), 5)

        if interrupted:
            # the user talks over the acknowledgement; the tool outlives the interruption timeout
            ws.emit("input_audio_buffer.speech_started", audio_start_ms=0, item_id="item_u2")
            ws.emit("response.done", response={"id": "resp_1", "status": "cancelled"})
        else:
            ws.emit("response.done", response={"id": "resp_1", "status": "completed"})
        await asyncio.sleep(INTERRUPTION_TIMEOUT + 1)
        assert ws.of_type("delegation.item.create") == []  # the update is not the output
        await asyncio.sleep(3)

        [output] = ws.of_type("delegation.item.create")
        assert output["item"]["call_id"] == "call_1"
        assert output["item"]["output"] == {
            "type": "text",
            "value": "a table is free at seven thirty",
        }
        assert len(ws.of_type("delegation.response.create")) == 1
        # the framework records the progress output and the result, as for any model; the
        # reply it asks for after the result is an empty generation, with nothing sent
        assert [i.call_id for i in session.history.items if i.type == "function_call_output"] == [
            "call_1",
            "call_1_final",
        ]
        await asyncio.sleep(1)
        assert ws.of_type("conversation.item.create") == []
        assert len(ws.of_type("response.create")) == 0
        rt_session = session._activity.realtime_llm_session  # type: ignore[union-attr]
        assert not rt_session._absorbed_replies and not rt_session._held_calls
    await model.aclose()


async def test_a_tool_with_several_updates_answers_its_call_once() -> None:
    # every update stays off the wire; the result answers the call, and is spoken once
    server = FakeMuse()
    finished = asyncio.Event()

    class SlowAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="test")

        @function_tool
        async def check_table(self, context: RunContext) -> str:
            """Check for a free table."""
            await context.update("checking...")
            await asyncio.sleep(1)
            await context.update("still checking...")
            await asyncio.sleep(1)
            finished.set()
            return "a table is free at seven thirty"

    def backend(ws: FakeSocket, event: dict[str, Any]) -> None:
        if event["type"] == "delegation.response.create":
            ws.emit("delegation.response.done", delegation_id="dlg_1", status="completed")
            reply(ws, "resp_3", "Seven thirty is free.")

    server.on_event = backend
    model = make_model(server)
    async with AgentSession(llm=model) as session:
        session.output.audio = FakeAudioOutput()
        await session.start(SlowAgent())
        await settle()
        ws = server.ws
        user_turn(ws, "item_u1", "a table at seven?")
        reply(ws, "resp_1", "Let me check.", done=False)
        ws.emit(
            "delegation.tool_call",
            delegation_id="dlg_1",
            call_id="call_1",
            name="check_table",
            arguments="{}",
        )
        ws.emit("delegation.response.done", delegation_id="dlg_1", status="completed")
        ws.emit("response.done", response={"id": "resp_1", "status": "completed"})
        await asyncio.wait_for(finished.wait(), 5)
        await asyncio.sleep(2)

        [output] = ws.of_type("delegation.item.create")
        assert output["item"]["call_id"] == "call_1"
        assert output["item"]["output"]["value"] == "a table is free at seven thirty"
        assert len(ws.of_type("delegation.response.create")) == 1
        assert ws.of_type("conversation.item.create") == []
        assert ws.of_type("response.create") == []
    await model.aclose()


def _delegate_check_table(ws: FakeSocket, *, ack_done: bool) -> None:
    user_turn(ws, "item_u1", "a table at seven?")
    reply(ws, "resp_1", "Let me check.", done=False)
    ws.emit(
        "delegation.tool_call",
        delegation_id="dlg_1",
        call_id="call_1",
        name="check_table",
        arguments="{}",
    )
    ws.emit("delegation.response.done", delegation_id="dlg_1", status="completed")
    if ack_done:
        ws.emit("response.done", response={"id": "resp_1", "status": "completed"})


def _speak_the_result(ws: FakeSocket, event: dict[str, Any]) -> None:
    if event["type"] == "delegation.response.create":
        ws.emit("delegation.response.done", delegation_id="dlg_1", status="completed")
        reply(ws, "resp_3", "Seven thirty is free.")


async def test_a_result_that_lands_before_its_progress_update_answers_the_call() -> None:
    # the tool returns while the acknowledgement still plays: `call_1_final` reaches the model
    # before the progress output of `call_1`, which then stays off the wire
    server = FakeMuse()
    returned = asyncio.Event()

    class FastAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="test")

        @function_tool
        async def check_table(self, context: RunContext) -> str:
            """Check for a free table."""
            await context.update("checking...")
            await asyncio.sleep(0.1)
            returned.set()
            return "a table is free at seven thirty"

    server.on_event = _speak_the_result
    model = make_model(server)
    async with AgentSession(llm=model) as session:
        session.output.audio = FakeAudioOutput()
        await session.start(FastAgent())
        await settle()
        ws = server.ws
        _delegate_check_table(ws, ack_done=False)
        await asyncio.wait_for(returned.wait(), 5)
        await asyncio.sleep(0.5)
        # the result went out while the acknowledgement was still open
        [output] = ws.of_type("delegation.item.create")
        assert output["item"]["call_id"] == "call_1"
        assert output["item"]["output"]["value"] == "a table is free at seven thirty"

        ws.emit("response.done", response={"id": "resp_1", "status": "completed"})
        await asyncio.sleep(3)
        assert len(ws.of_type("delegation.item.create")) == 1  # the update never followed
        assert len(ws.of_type("delegation.response.create")) == 1
        assert ws.of_type("conversation.item.create") == []
        assert ws.of_type("response.create") == []
        rt_session = session._activity.realtime_llm_session  # type: ignore[union-attr]
        assert not rt_session._absorbed_replies and not rt_session._answered_calls
    await model.aclose()


async def test_a_silent_result_leaves_the_next_instructed_reply_alone() -> None:
    # a result of None asks for no reply, so nothing is absorbed: the app's own instructed
    # reply still reaches the model
    server = FakeMuse()
    returned = asyncio.Event()

    class QuietAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="test")

        @function_tool
        async def check_table(self, context: RunContext) -> None:
            """Check for a free table."""
            await context.update("checking...")
            await asyncio.sleep(1)
            returned.set()

    server.on_event = _speak_the_result
    model = make_model(server)
    async with AgentSession(llm=model) as session:
        session.output.audio = FakeAudioOutput()
        await session.start(QuietAgent())
        await settle()
        ws = server.ws
        _delegate_check_table(ws, ack_done=True)
        await asyncio.wait_for(returned.wait(), 5)
        await asyncio.sleep(3)
        rt_session = session._activity.realtime_llm_session  # type: ignore[union-attr]
        assert not rt_session._absorbed_replies

        session.generate_reply(instructions="Ask whether the caller needs anything else.")
        await asyncio.sleep(1)
        assert any("anything else" in json.dumps(e) for e in ws.of_type("conversation.item.create"))
    await model.aclose()


async def test_a_superseded_delegation_gets_no_reply_for_its_late_result() -> None:
    # a barge-in ends the delegation while the tool runs: its result has no call to answer,
    # and the reply the framework asks for after it is absorbed, not sent
    server = FakeMuse()
    started, returned = asyncio.Event(), asyncio.Event()

    class SlowAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="test")

        @function_tool
        async def check_table(self, context: RunContext) -> str:
            """Check for a free table."""
            await context.update("checking...")
            started.set()
            await asyncio.sleep(2)
            returned.set()
            return "a table is free at seven thirty"

    model = make_model(server)
    async with AgentSession(llm=model) as session:
        session.output.audio = FakeAudioOutput()
        await session.start(SlowAgent())
        await settle()
        ws = server.ws
        _delegate_check_table(ws, ack_done=True)
        await asyncio.wait_for(started.wait(), 5)
        await asyncio.sleep(0.5)
        ws.emit("delegation.response.done", delegation_id="dlg_1", status="superseded")
        await asyncio.wait_for(returned.wait(), 5)
        await asyncio.sleep(3)

        assert ws.of_type("delegation.item.create") == []
        assert ws.of_type("conversation.item.create") == []
        assert ws.of_type("response.create") == []
        rt_session = session._activity.realtime_llm_session  # type: ignore[union-attr]
        assert not rt_session._absorbed_replies and not rt_session._orphaned_calls
    await model.aclose()


async def test_closing_the_session_does_not_wait_for_a_cancellable_tool() -> None:
    # the caller hangs up during the acknowledgement: the tool is cancelled, not waited out
    server = FakeMuse()
    started, cancelled, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    long_tool = 70.0

    class SlowAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="test")

        @function_tool(flags=llm.ToolFlag.CANCELLABLE)
        async def book_table(self) -> str:
            """Book a table."""
            started.set()
            try:
                await asyncio.sleep(long_tool)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            finished.set()
            return "booked"

    model = make_model(server)
    session = AgentSession(llm=model)
    session.output.audio = FakeAudioOutput()
    await session.start(SlowAgent())
    await settle()
    ws = server.ws
    user_turn(ws, "item_u1", "book a table at seven")
    reply(ws, "resp_1", "Let me book that.", done=False)
    ws.emit(
        "delegation.tool_call",
        delegation_id="dlg_1",
        call_id="call_1",
        name="book_table",
        arguments="{}",
    )
    ws.emit("delegation.response.done", delegation_id="dlg_1", status="completed")
    await asyncio.wait_for(started.wait(), 5)

    loop = asyncio.get_running_loop()
    closing_at = loop.time()
    await asyncio.wait_for(session.aclose(), long_tool)
    assert cancelled.is_set() and not finished.is_set()
    assert loop.time() - closing_at < INTERRUPTION_TIMEOUT + 1
    assert ws.of_type("delegation.item.create") == []
    await model.aclose()


async def test_reply_after_a_commit_waits_for_the_committed_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the server ignores a response.create sent before it has transcribed the committed turn
    server = FakeMuse()
    session, _ = await start(server, turn_detection_disabled=True)
    ws = server.ws
    session.push_audio(rtc.AudioFrame(b"\x01\x00" * 2400, 24000, 1, 2400))
    ws.emit("input_audio_buffer.speech_started", audio_start_ms=0, item_id="item_u1")
    await settle()
    session.commit_audio()
    fut = session.generate_reply()
    await settle()
    assert ws.of_type("response.create") == []
    ws.emit(
        "conversation.item.input_audio_transcription.completed",
        item_id="item_u1",
        content_index=0,
        transcript=" hello ",
    )
    await settle()
    assert len(ws.of_type("response.create")) == 1
    # the committed user turn is new context: no greeting or continue instruction
    assert [e["message"]["item"]["role"] for e in ws.of_type("conversation.item.create")] == []
    fut.cancel()
    await session.aclose()

    # a turn the server never transcribes: the request goes out after the settle timeout
    monkeypatch.setattr(realtime_model, "_COMMIT_SETTLE_TIMEOUT", 0.05)
    server2 = FakeMuse()
    session2, _ = await start(server2, turn_detection_disabled=True)
    server2.ws.emit("input_audio_buffer.speech_started", audio_start_ms=0, item_id="item_u2")
    await settle()
    session2.commit_audio()
    fut2 = session2.generate_reply()
    await settle()
    assert server2.ws.of_type("response.create") == []
    await asyncio.sleep(0.2)
    assert len(server2.ws.of_type("response.create")) == 1
    fut2.cancel()
    await session2.aclose()


async def test_push_to_talk_release_with_no_speech_sends_nothing() -> None:
    # the server fails the session on a commit with no open turn (an error, then 1011)
    server = FakeMuse()
    session, _ = await start(server, turn_detection_disabled=True)
    ws = server.ws
    session.push_audio(rtc.AudioFrame(b"\x00\x00" * 2400, 24000, 1, 2400))  # silence only
    session.commit_audio()
    # the framework asks anyway; the release waits briefly for speech the server reports late
    gen = await asyncio.wait_for(session.generate_reply(), 5)
    await settle()
    assert ws.of_type("input_audio_buffer.commit") == []
    assert ws.of_type("response.create") == []
    assert [m async for m in gen.message_stream] == [] and [
        c async for c in gen.function_stream
    ] == []
    # the next real turn is committed and answered as usual
    ws.emit("input_audio_buffer.speech_started", audio_start_ms=0, item_id="item_u3")
    await settle()
    session.commit_audio()
    fut = session.generate_reply()
    ws.emit(
        "conversation.item.input_audio_transcription.completed",
        item_id="item_u3",
        content_index=0,
        transcript="hello",
    )
    await settle()
    assert len(ws.of_type("input_audio_buffer.commit")) == 1
    assert len(ws.of_type("response.create")) == 1
    fut.cancel()
    await session.aclose()


async def test_push_to_talk_release_before_speech_is_reported_still_commits() -> None:
    # the server reports speech once it has processed the audio, which can be after the release
    server = FakeMuse()
    session, rec = await start(server, turn_detection_disabled=True)
    ws = server.ws
    session.push_audio(rtc.AudioFrame(b"\x01\x00" * 2400, 24000, 1, 2400))
    session.commit_audio()
    fut = session.generate_reply()
    await settle()
    assert ws.of_type("input_audio_buffer.commit") == []
    ws.emit("input_audio_buffer.speech_started", audio_start_ms=0, item_id="item_u1")
    await settle()
    assert len(ws.of_type("input_audio_buffer.commit")) == 1
    # the agent already ended the turn: a speech start now would interrupt the reply it asked for
    assert rec.of("input_speech_started") == []
    ws.emit(
        "conversation.item.input_audio_transcription.completed",
        item_id="item_u1",
        content_index=0,
        transcript=" yes ",
    )
    await settle()
    assert len(ws.of_type("response.create")) == 1
    assert not fut.done()
    fut.cancel()
    await session.aclose()


async def test_client_delegation_waits_for_its_turns_transcript() -> None:
    # Muse can delegate before any of the turn is transcribed; the request is that turn's text,
    # not the turn before
    server = FakeMuse()
    session, rec = await start(server, tools=[delegate])
    ws = server.ws
    user_turn(ws, "item_u1", "where is my order")
    reply(ws, "resp_1", "It ships today.")
    ws.emit("input_audio_buffer.speech_started", item_id="item_u2", audio_start_ms=0)
    reply(ws, "resp_2", "Let me check.", done=False)
    ws.emit("conversation.delegation.created", delegation_id="dlg_1")
    ws.emit("response.done", response={"id": "resp_2", "status": "completed"})
    await settle()
    _, _, calls = await drain(rec.generations[-1])
    assert calls == []
    ws.emit(
        "conversation.item.input_audio_transcription.completed",
        item_id="item_u2",
        content_index=0,
        transcript=" and my refund? ",
    )
    await settle()
    _, _, calls = await drain(rec.generations[-1])
    assert [json.loads(c.arguments) for c in calls] == [{"request": "and my refund?"}]

    # with no transcript at all by the deadline, the tool isn't called with the turn before's
    # request: the delegation is answered that the request wasn't heard
    ws.emit("input_audio_buffer.speech_started", item_id="item_u3", audio_start_ms=0)
    ws.emit("conversation.delegation.created", delegation_id="dlg_2")
    await settle()
    count = len(rec.generations)
    creates = len(ws.of_type("response.create"))
    await asyncio.sleep(realtime_model._DELEGATION_TRANSCRIPT_WAIT + 0.1)
    assert len(rec.generations) == count
    [output] = [
        m["item"] for m in ws.of_type("conversation.item.create") if "delegation_id" in m["item"]
    ]
    assert output["delegation_id"] == "dlg_2" and "heard" in output["content"][0]["text"]
    assert len(ws.of_type("response.create")) == creates + 1

    # nor when transcription fails, which ends the wait at once
    ws.emit("input_audio_buffer.speech_started", item_id="item_u4", audio_start_ms=0)
    ws.emit("conversation.delegation.created", delegation_id="dlg_3")
    await settle()
    ws.emit(
        "conversation.item.input_audio_transcription.failed",
        item_id="item_u4",
        content_index=0,
        error={"message": "transcription failed"},
    )
    await settle()
    assert len(rec.generations) == count
    outputs = [
        m["item"]["delegation_id"]
        for m in ws.of_type("conversation.item.create")
        if "delegation_id" in m["item"]
    ]
    assert outputs == ["dlg_2", "dlg_3"]

    # nor a delegation that comes after the failure, once the turn has ended
    ws.emit("conversation.delegation.created", delegation_id="dlg_4")
    await settle()
    assert len(rec.generations) == count
    outputs = [
        m["item"]["delegation_id"]
        for m in ws.of_type("conversation.item.create")
        if "delegation_id" in m["item"]
    ]
    assert outputs == ["dlg_2", "dlg_3", "dlg_4"]
    await session.aclose()


async def test_late_final_transcript_keeps_its_place_in_the_history() -> None:
    # a final transcript after its answer: a reconnection still sends the question first
    server = FakeMuse()
    session, _ = await start(server)
    ws = server.ws
    ws.emit("input_audio_buffer.speech_started", item_id="item_u1", audio_start_ms=0)
    await asyncio.sleep(0.5)
    reply(ws, "resp_1", "Yes, it is.")
    await settle()
    ws.emit(
        "conversation.item.input_audio_transcription.completed",
        item_id="item_u1",
        content_index=0,
        transcript=" is it open? ",
    )
    await settle()
    assert session._history() == [("user", "is it open?"), ("assistant", "Yes, it is.")]
    await session.aclose()


async def test_truncate_keeps_only_what_the_user_heard() -> None:
    # the server trims an interrupted reply itself; the plugin's history, which a reconnection
    # replays, keeps only what was played
    server = FakeMuse()
    session, _ = await start(server)
    ws = server.ws
    reply(ws, "resp_1", "The entrance is on Main Street.")
    await settle()
    session.truncate(
        message_id="resp_1",
        modalities=["audio", "text"],
        audio_end_ms=800,
        audio_transcript="The entrance",
    )
    assert session._history() == [("assistant", "The entrance")]
    assert ws.events == []

    # a reply interrupted before its response.done: recorded when it ends
    reply(ws, "resp_2", "Opening hours are nine to five.", done=False)
    await settle()
    session.truncate(
        message_id="resp_2", modalities=["audio", "text"], audio_end_ms=0, audio_transcript=""
    )
    ws.emit("response.done", response={"id": "resp_2", "status": "cancelled"})
    await settle()
    assert session._history() == [("assistant", "The entrance")]
    await session.aclose()


async def test_turn_that_interrupts_a_reply_follows_it_in_the_history() -> None:
    # the reply starts, the user barges in, the reply ends, then the barge-in is transcribed
    server = FakeMuse()
    session, _ = await start(server)
    ws = server.ws
    reply(ws, "resp_1", "Our hours are nine to five.", done=False)
    await asyncio.sleep(0.5)
    ws.emit("input_audio_buffer.speech_started", item_id="item_u1", audio_start_ms=0)
    await asyncio.sleep(0.5)
    ws.emit("response.done", response={"id": "resp_1", "status": "cancelled"})
    await settle()
    ws.emit(
        "conversation.item.input_audio_transcription.completed",
        item_id="item_u1",
        content_index=0,
        transcript=" and on weekends? ",
    )
    await settle()
    assert session._history() == [
        ("assistant", "Our hours are nine to five."),
        ("user", "and on weekends?"),
    ]
    await session.aclose()
