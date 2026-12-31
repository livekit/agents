from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import time
from collections.abc import AsyncGenerator, Callable, Iterator
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentSession,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    inference,
    llm,
)
from livekit.agents.inference.realtime import gpt_live as inference_gpt_live
from livekit.agents.llm._realtime import gpt_live as gpt_live_model
from livekit.agents.metrics import LLMMetrics, RealtimeModelMetrics
from livekit.agents.telemetry import pii, set_tracer_provider, trace_types, tracer
from livekit.plugins.openai.realtime.gpt_live_model import (
    GPTLiveDelegation,
    GPTLiveModel,
    GPTLiveSession,
)
from livekit.plugins.openai.realtime.gpt_live_types import ServiceTier
from livekit.plugins.openai.tools import WebSearch

from .trace_schema import assert_trace_well_formed

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]


class _FakeWS:
    """A websocket that accepts everything and delivers nothing but, by default, the startup ack.

    Every command waits for ``session.started``, so a session that never hears it sends only
    ``session.start``; tests about that hold turn the ack off.
    """

    def __init__(self, *, auto_start: bool) -> None:
        self.sent: list[dict[str, Any]] = []
        self.auto_start = auto_start
        self.session: GPTLiveSession | None = None

    async def send_str(self, data: str) -> None:
        event = json.loads(data)
        self.sent.append(event)
        if self.session is None or not self.auto_start:
            return
        if event["type"] == "session.start":
            self.session._handle_event({"type": "session.started", "session": {"id": "live_test"}})
        elif event["type"] == "session.close":
            self.session._handle_event(
                {"type": "session.closed", "reason": "close_requested", "usage": {"seconds": 0}}
            )

    async def receive(self) -> None:
        await asyncio.Event().wait()

    async def close(self) -> None:
        pass


def _connect_hook(monkeypatch: pytest.MonkeyPatch, *, auto_start: bool = True) -> _FakeWS:
    """Replace the handshake before any session exists, so nothing can reach the network."""
    ws = _FakeWS(auto_start=auto_start)

    async def _create_ws_conn(self: GPTLiveSession) -> _FakeWS:
        ws.session = self
        return ws

    monkeypatch.setattr(GPTLiveSession, "_create_ws_conn", _create_ws_conn)
    return ws


class _LifecycleWS:
    def __init__(self, *, start: bool = True, disconnect_on_start: bool = False) -> None:
        self.start = start
        self.disconnect_on_start = disconnect_on_start
        self.sent: list[dict[str, Any]] = []
        self.incoming: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()
        self.started = asyncio.Event()
        self.close_requested = asyncio.Event()
        self.closed = asyncio.Event()

    def emit(self, event: dict[str, Any]) -> None:
        self.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(event), ""))

    async def send_str(self, data: str) -> None:
        event = json.loads(data)
        self.sent.append(event)
        if event["type"] == "session.start":
            if self.start:
                self.emit({"type": "session.started", "session": {"id": "live_test"}})
            self.started.set()
            if self.disconnect_on_start:
                await self.close()
        elif event["type"] == "session.close":
            self.close_requested.set()

    async def receive(self) -> aiohttp.WSMessage:
        return await self.incoming.get()

    async def close(self) -> None:
        self.closed.set()
        self.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, ""))


def _chat_ctx() -> llm.ChatContext:
    ctx = llm.ChatContext.empty()
    ctx.add_message(role="user", content="a prior turn", id="m1")
    return ctx


@llm.function_tool
async def _get_weather(location: str) -> str:
    """Get the weather."""
    return "rainy"


def _response_event(delegation_id: str, inner: dict[str, Any]) -> dict[str, Any]:
    return {"type": "response.event", "delegation_id": delegation_id, "event": inner}


def _function_call_done(call_id: str, name: str = "_get_weather") -> dict[str, Any]:
    return {
        "type": "response.output_item.done",
        "item": {
            "id": f"fc_{call_id}",
            "type": "function_call",
            "status": "completed",
            "call_id": call_id,
            "name": name,
            "arguments": '{"location": "Paris"}',
        },
    }


_FRAGMENT_MS = 200


def _transcript(role: str, text: str, start_ms: int) -> dict[str, Any]:
    return {
        "type": f"session.{'input' if role == 'user' else 'output'}_transcript.delta",
        "delta": text,
        "start_ms": start_ms,
        "end_ms": start_ms + _FRAGMENT_MS,
    }


def _quiet(session: GPTLiveSession, pause_ms: float = gpt_live_model._FALLBACK_SILENCE_MS) -> None:
    """Push the caller audio of a pause after their last fragment: the next one would arrive
    only once its own span ended too."""
    for _ in range(int(pause_ms + _FRAGMENT_MS) // 100):
        session.push_audio(_silence(100))


def _completed(response_id: str) -> dict[str, Any]:
    return {
        "type": "response.completed",
        "response": {
            "id": response_id,
            "model": "gpt-5.6-sol",
            "status": "completed",
            "output": [],
            "usage": {
                "input_tokens": 376,
                "input_tokens_details": {"cached_tokens": 100, "cache_write_tokens": 20},
                "output_tokens": 18,
                "output_tokens_details": {"reasoning_tokens": 5},
                "total_tokens": 394,
            },
        },
    }


async def test_a_session_awaiting_config_sends_nothing_until_it_arrives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The connection may win the race with the configuration, and must still wait for it: the
    adapter configures every session before use, and a session built directly is configured by
    the same call."""
    ws = _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    try:
        await asyncio.sleep(0.05)  # let the connection open well ahead of any configuration
        assert not ws.sent, "session.start went out before the configuration arrived"

        await session._update_session(
            instructions="Be concise.", chat_ctx=_chat_ctx(), tools=[_get_weather]
        )
        await asyncio.sleep(0.05)
        assert [e["type"] for e in ws.sent] == ["session.start"]
        assert ws.sent[0]["session"]["instructions"] == "Be concise."
    finally:
        await session.aclose()
        await model.aclose()


async def test_closing_releases_a_session_still_waiting_for_its_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A session closed before it was ever configured has to finish closing."""
    _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    await asyncio.sleep(0.05)

    # judged on elapsed time: aclose suppresses CancelledError, so a deadline never fails
    started = time.perf_counter()
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(session.aclose(), timeout=2)  # bounds a real hang
    elapsed = time.perf_counter() - started
    assert elapsed < 0.5, f"aclose blocked {elapsed:.2f}s on a configuration that never came"
    await model.aclose()


@pytest.mark.parametrize("healthy_attempt,expected_attempts", [(None, 3), (2, 4)])
async def test_startup_failures_exhaust_retries(
    monkeypatch: pytest.MonkeyPatch, healthy_attempt: int | None, expected_attempts: int
) -> None:
    sockets: list[_LifecycleWS] = []

    async def connect(self: GPTLiveSession) -> _LifecycleWS:
        ws = _LifecycleWS(start=len(sockets) + 1 == healthy_attempt, disconnect_on_start=True)
        sockets.append(ws)
        return ws

    monkeypatch.setattr(GPTLiveSession, "_create_ws_conn", connect)
    model = GPTLiveModel(
        api_key="sk-test", conn_options=APIConnectOptions(max_retry=2, retry_interval=0)
    )
    session = model.session()
    try:
        await session._update_session()
        with pytest.raises(APIConnectionError, match="failed after 2 attempts"):
            await asyncio.wait_for(asyncio.shield(session._main_atask), timeout=2)
        assert len(sockets) == expected_attempts
        assert all(ws.closed.is_set() for ws in sockets)
    finally:
        with contextlib.suppress(APIError):
            await session.aclose()
        await model.aclose()


@pytest.mark.parametrize("timed", [False, True])
@pytest.mark.parametrize("reason", ["expired", "connection_lost"])
async def test_reconnect_drains_and_waits_for_each_sessions_close(
    monkeypatch: pytest.MonkeyPatch, timed: bool, reason: str
) -> None:
    sockets = [_LifecycleWS(), _LifecycleWS()]
    connections = 0

    async def connect(self: GPTLiveSession) -> _LifecycleWS:
        nonlocal connections
        ws = sockets[connections]
        connections += 1
        return ws

    monkeypatch.setattr(GPTLiveSession, "_create_ws_conn", connect)
    monkeypatch.setattr(gpt_live_model, "_SESSION_CLOSE_TIMEOUT", 0.5)
    model = GPTLiveModel(api_key="sk-test", max_session_duration=0.1 if timed else None)
    session = model.session()
    metrics: list[RealtimeModelMetrics] = []
    session.on("metrics_collected", metrics.append)
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    close_task: asyncio.Task[None] | None = None
    try:
        await session._update_session()
        await asyncio.wait_for(sockets[0].started.wait(), timeout=1)
        await session._session_started_fut
        session._opts.max_session_duration = None
        await session._update_tools([_get_weather])
        session._update_options(tool_choice="none")
        await session._append_items(
            [
                llm.FunctionCallOutput(
                    call_id="call_1", name="_get_weather", output="rainy", is_error=False
                )
            ]
        )
        if timed:
            await asyncio.wait_for(sockets[0].close_requested.wait(), timeout=1)
            assert not sockets[0].closed.is_set()
            sockets[0].emit(
                {
                    "type": "session.output_audio.delta",
                    "delta": base64.b64encode(_pcm(0.2).data).decode(),
                }
            )
            audio = await asyncio.wait_for(anext(session.audio_stream.__aiter__()), timeout=1)
            assert audio.frame.duration == pytest.approx(0.1)
        sockets[0].emit({"type": "session.closed", "reason": reason, "usage": {"seconds": 5}})
        if not timed:
            await sockets[0].close()
        await asyncio.wait_for(sockets[1].started.wait(), timeout=1)
        await session._session_started_fut
        assert [m.session_duration for m in metrics] == [5]
        assert not errors
        restored = sockets[1].sent[0]["session"]
        responses = restored["delegation"]["responses"]
        assert responses["tool_choice"] == "none"
        assert [tool["name"] for tool in responses["tools"]] == ["_get_weather"]
        assert restored["input"] == [
            {
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": "Tool _get_weather returned rainy"}],
            }
        ]

        close_task = asyncio.create_task(session.aclose())
        await asyncio.wait_for(sockets[1].close_requested.wait(), timeout=1)
        await asyncio.sleep(0.01)
        assert not close_task.done()
        assert not sockets[1].closed.is_set()
        sockets[1].emit(
            {"type": "session.closed", "reason": "close_requested", "usage": {"seconds": 7}}
        )
        await asyncio.wait_for(close_task, timeout=1)
        assert [m.session_duration for m in metrics] == [5, 7]
    finally:
        if close_task is None:
            await session.aclose()
        else:
            await close_task
        await model.aclose()


@pytest.mark.parametrize("input_rate", [24000, 48000])
async def test_reconnect_discards_partial_input_audio(
    monkeypatch: pytest.MonkeyPatch, input_rate: int
) -> None:
    sockets = [_LifecycleWS(), _LifecycleWS()]
    connections = iter(sockets)

    async def connect(self: GPTLiveSession) -> _LifecycleWS:
        return next(connections)

    def frame(level: int, duration_ms: int) -> rtc.AudioFrame:
        samples = input_rate * duration_ms // 1000
        return rtc.AudioFrame(
            data=np.full(samples, level, dtype=np.int16).tobytes(),
            sample_rate=input_rate,
            num_channels=1,
            samples_per_channel=samples,
        )

    monkeypatch.setattr(GPTLiveSession, "_create_ws_conn", connect)
    model = GPTLiveModel(
        api_key="sk-test", conn_options=APIConnectOptions(max_retry=1, retry_interval=0)
    )
    session = model.session()
    try:
        await session._update_session()
        await asyncio.wait_for(sockets[0].started.wait(), timeout=1)
        await session._session_started_fut
        session.push_audio(frame(16000, 60))

        await sockets[0].close()
        await asyncio.wait_for(sockets[1].started.wait(), timeout=1)
        await session._session_started_fut

        session.push_audio(frame(0, 40))
        await asyncio.sleep(0.05)
        assert [event["type"] for event in sockets[1].sent] == ["session.start"]

        session.push_audio(frame(0, 200))
        await asyncio.sleep(0.05)
        audio = [
            base64.b64decode(event["audio"])
            for event in sockets[1].sent
            if event["type"] == "session.input_audio.append"
        ]
        assert audio
        for chunk in audio:
            samples = np.frombuffer(chunk, dtype=np.int16)
            assert len(samples) == gpt_live_model.SAMPLE_RATE // 10
            # Resampling silence can add one bit of quantization noise.
            assert np.max(np.abs(samples.astype(np.int32))) <= 1
    finally:
        for ws in sockets:
            ws.emit(
                {"type": "session.closed", "reason": "close_requested", "usage": {"seconds": 0}}
            )
        await session.aclose()
        await model.aclose()


# the replacement session starts unmuted: a standing mute is sent again before anything queued,
# and a mute the app already lifted is not resurrected
@pytest.mark.parametrize(
    "calls,resent",
    [
        (["mute_input"], ["session.input_audio.mute"]),
        (["mute_input", "unmute_input"], []),
    ],
)
async def test_the_mute_state_survives_a_reconnect(
    monkeypatch: pytest.MonkeyPatch, calls: list[str], resent: list[str]
) -> None:
    sockets = [_LifecycleWS(), _LifecycleWS()]
    connections = iter(sockets)

    async def connect(self: GPTLiveSession) -> _LifecycleWS:
        return next(connections)

    monkeypatch.setattr(GPTLiveSession, "_create_ws_conn", connect)
    model = GPTLiveModel(
        api_key="sk-test", conn_options=APIConnectOptions(max_retry=1, retry_interval=0)
    )
    session = model.session()
    try:
        await session._update_session()
        await asyncio.wait_for(sockets[0].started.wait(), timeout=1)
        await session._session_started_fut

        for call in calls:
            getattr(session, call)()
        await asyncio.sleep(0.05)
        assert [event["type"] for event in sockets[0].sent] == [
            "session.start",
            *(f"session.input_audio.{call.removesuffix('_input')}" for call in calls),
        ]

        await sockets[0].close()
        await asyncio.wait_for(sockets[1].started.wait(), timeout=1)
        await asyncio.sleep(0.05)
        assert [event["type"] for event in sockets[1].sent] == ["session.start", *resent]
    finally:
        for ws in sockets:
            ws.emit(
                {"type": "session.closed", "reason": "close_requested", "usage": {"seconds": 0}}
            )
        await session.aclose()
        await model.aclose()


async def test_provider_content_is_only_logged_under_pii_fields(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    ws = _connect_hook(monkeypatch)
    monkeypatch.setattr(gpt_live_model, "lk_oai_debug", 1)
    caplog.set_level(logging.DEBUG, logger=gpt_live_model.logger.name)
    private = "private-customer-payload"
    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    try:
        await session._update_session(instructions=private)
        await asyncio.sleep(0.05)
        await session._ws_send(ws, {"type": "session.thinking.append", "content": private})
        session._handle_event(_transcript("user", private, 0))
        session._handle_event(
            _response_event(
                "d1",
                {
                    "type": "response.failed",
                    "response": {
                        "error": {"message": private},
                        "incomplete_details": {"reason": private},
                    },
                },
            )
        )
        # call ids, function names and statuses are identifiers and are logged plain; the
        # arguments are the customer's content
        for status in ("incomplete", "in_progress"):
            event = _function_call_done("call_1")
            event["item"]["status"] = status
            event["item"]["arguments"] = private
            session._handle_event(_response_event("d1", event))
        event = _function_call_done("call_1")
        del event["item"]["arguments"]
        session._handle_event(_response_event("d1", event))
        session._handle_event({"type": "error", "error": {"message": private}})
        with pytest.raises(APIError) as fatal:
            session._handle_event(
                {"type": "error", "error": {"code": "invalid_api_key", "message": private}}
            )
        assert private not in repr(fatal.value)
        assert private not in repr(errors[-1].error)
        for record in caplog.records:
            assert private not in record.getMessage()
            for key, value in vars(record).items():
                if private in repr(value):
                    assert ".pii." in key
            assert private not in repr(pii.filter_attributes(vars(record)))
        assert any("lk.pii.event" in vars(record) for record in caplog.records)
    finally:
        await session.aclose()
        await model.aclose()


async def test_an_exhausted_credit_balance_is_not_recoverable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect_hook(monkeypatch)
    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    try:
        with pytest.raises(APIError) as fatal:
            session._handle_event(
                {
                    "type": "error",
                    "error": {
                        "type": "insufficient_quota",
                        "code": "credit_balance_exhausted",
                        "message": "You have no credits remaining.",
                    },
                }
            )
        assert not fatal.value.retryable
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.parametrize(
    ("code", "type_", "fatal"),
    [
        ("some_new_code", "insufficient_quota", True),
        ("insufficient_quota", "some_new_type", True),
        (None, "insufficient_quota", True),
        ("", "insufficient_quota", True),
        ("server_error", "server_error", False),
        ("", "", False),
        (None, None, False),
    ],
)
async def test_fatal_errors_match_either_code_or_type(
    monkeypatch: pytest.MonkeyPatch, code: str | None, type_: str | None, fatal: bool
) -> None:
    _connect_hook(monkeypatch)
    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    try:
        error = gpt_live_model.types.ErrorBody(type=type_, code=code)
        assert session._is_fatal_error(error) is fatal
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.parametrize("operation", ["connect", "send", "receive"])
@pytest.mark.parametrize("max_retry", [0, 1])
async def test_transport_errors_do_not_expose_provider_payloads(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    operation: str,
    max_retry: int,
) -> None:
    private = "private-transport-payload"
    ws = _LifecycleWS()

    async def fail(*args: Any, **kwargs: Any) -> Any:
        raise aiohttp.ClientConnectionError(private)

    async def connect(self: GPTLiveSession) -> _LifecycleWS:
        return ws

    model = GPTLiveModel(
        api_key="sk-test",
        conn_options=APIConnectOptions(max_retry=max_retry, retry_interval=0),
    )
    if operation == "connect":
        monkeypatch.setattr(model, "_ensure_http_session", lambda: SimpleNamespace(ws_connect=fail))
    else:
        monkeypatch.setattr(ws, "send_str" if operation == "send" else "receive", fail)
        monkeypatch.setattr(GPTLiveSession, "_create_ws_conn", connect)
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    try:
        await session._update_session()
        with pytest.raises(APIConnectionError):
            await asyncio.wait_for(asyncio.shield(session._main_atask), timeout=1)
        assert len(errors) == max_retry + 1
        assert all(private not in repr(event.error) for event in errors)
        assert private not in caplog.text
        if max_retry:
            assert any(
                "realtime provider connection failed; retrying" == record.getMessage()
                for record in caplog.records
            )
    finally:
        with contextlib.suppress(APIError):
            await session.aclose()
        await model.aclose()


@pytest.mark.parametrize(
    "voice",
    ["beacon", "cedar", "cinder", "marin", "stone", "vesper", "future-voice", {"id": "voice_test"}],
)
async def test_first_event_is_a_session_start_carrying_the_whole_configuration(
    monkeypatch: pytest.MonkeyPatch, voice: str | dict[str, Any]
) -> None:
    ws = _connect_hook(monkeypatch)

    model = GPTLiveModel(
        api_key="sk-test", voice=voice, responses_options={"parallel_tool_calls": False}
    )
    session = model.session()
    try:
        await session._update_session(
            instructions="Be concise.", chat_ctx=_chat_ctx(), tools=[_get_weather]
        )
        await asyncio.sleep(0.1)  # let the connection open and the send loop drain

        assert ws.sent, "nothing reached the wire"
        first = ws.sent[0]
        assert first["type"] == "session.start"
        config = first["session"]
        assert config["model"] == "gpt-live-1"
        assert config["instructions"] == "Be concise."
        assert config["audio"] == {
            "format": {"type": "audio/pcm", "rate": 24000},
            "output": {"voice": voice},
        }
        responses = config["delegation"]["responses"]
        assert responses["model"] == "gpt-5.6-luna"
        assert [t["name"] for t in responses["tools"]] == ["_get_weather"]
        assert responses["parallel_tool_calls"] is False
        assert config["input"] == [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "a prior turn"}],
            }
        ]
    finally:
        await session.aclose()
        await model.aclose()


async def test_the_backend_delegation_accepts_every_service_tier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gated tier the wire types don't list would raise while composing session.start."""
    ws = _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test", responses_options={"service_tier": "ultrafast"})
    session = model.session()
    try:
        await session._update_session(instructions="Be concise.")
        await asyncio.sleep(0.1)

        assert ws.sent[0]["session"]["delegation"]["responses"]["service_tier"] == "ultrafast"
    finally:
        await session.aclose()
        await model.aclose()


async def test_instructions_cannot_change_once_the_session_has_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agent.update_instructions promises a RealtimeError when the session cannot apply it."""
    _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    try:
        await session._update_session(instructions="Be concise.")
        await asyncio.sleep(0.05)
        await session._update_instructions("Be concise.")  # the same text is not a change
        with pytest.raises(llm.RealtimeError, match="immutable"):
            await session._update_instructions("Be verbose.")
    finally:
        await session.aclose()
        await model.aclose()


async def test_a_custom_voice_is_sent_as_an_object(monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test", voice={"id": "voice_123"})
    session = model.session()
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        assert ws.sent[0]["session"]["audio"]["output"]["voice"] == {"id": "voice_123"}
    finally:
        await session.aclose()
        await model.aclose()


class _OtherProviderTool(llm.ProviderTool):
    def __init__(self) -> None:
        super().__init__(id="other_search")

    def to_dict(self) -> dict[str, Any]:
        return {"type": "other_search"}


async def test_a_hosted_tool_is_delegated_to_the_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """An OpenAI provider tool goes to the backend as its own entry, next to the function tools;
    another provider's tool does not, though it serialises the same way."""
    ws = _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    try:
        await session._update_session(
            instructions="Be concise.",
            chat_ctx=llm.ChatContext.empty(),
            tools=[_get_weather, WebSearch(search_context_size="low"), _OtherProviderTool()],
        )
        await asyncio.sleep(0.1)

        tools = ws.sent[0]["session"]["delegation"]["responses"]["tools"]
        assert len(tools) == 2
        assert tools[0]["name"] == "_get_weather"
        assert tools[1] == {"type": "web_search", "search_context_size": "low"}
    finally:
        await session.aclose()
        await model.aclose()


async def test_a_running_session_only_updates_its_backend_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Later updates are sparse: the mode, model and startup fields are immutable."""
    ws = _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    try:
        await session._update_session(instructions="Be concise.", tools=[])
        await asyncio.sleep(0.05)
        assert "tools" not in ws.sent[0]["session"]["delegation"]["responses"]

        await session._update_tools([_get_weather])
        await asyncio.sleep(0.05)
        update = ws.sent[-1]
        assert update["type"] == "session.update"
        responses = update["session"]["delegation"]["responses"]
        assert [t["name"] for t in responses["tools"]] == ["_get_weather"]
        assert "model" not in responses
        assert update["session"] == {"delegation": {"type": "responses", "responses": responses}}

        session._update_options(tool_choice="required")
        await asyncio.sleep(0.05)
        assert ws.sent[-1]["session"]["delegation"]["responses"] == {"tool_choice": "required"}
    finally:
        await session.aclose()
        await model.aclose()


async def test_client_delegation_reaches_the_application_and_is_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test", delegation="client")
    assert model.capabilities.mutable_tools is False
    session = model.session()
    delegations: list[GPTLiveDelegation] = []
    session.on("delegation_created", delegations.append)
    try:
        await session._update_session(instructions="Be concise.")
        await asyncio.sleep(0.05)
        assert ws.sent[0]["session"]["delegation"] == {"type": "client"}

        # a responses-targeted delegation is the backend's: reported, but not the app's to answer
        session._handle_event(
            {
                "type": "session.delegation.created",
                "offset_ms": 1000,
                "delegation": {
                    "id": "item_1",
                    "type": "delegation",
                    "target": "responses",
                    "response_id": "resp_1",
                },
            }
        )
        assert [d.mode for d in delegations] == ["responses"]
        delegations.clear()

        # the model delegates before the caller's turn closes, so the words that triggered it
        # ride on the event rather than waiting a second for the chat context
        session._handle_event(_transcript("user", "What is the weather", 1000))
        session._handle_event(
            {
                "type": "session.delegation.created",
                "offset_ms": 2000,
                "delegation": {
                    "id": "item_delegation_123",
                    "type": "delegation",
                    "target": "client",
                },
            }
        )
        # a plugin type, not the wire event: the wire shape must not reach the application
        assert delegations == [
            GPTLiveDelegation(id="item_delegation_123", pending_transcript="What is the weather")
        ]

        session.append_commentary("62 and raining.", delegation_id=delegations[0].id)
        session.append_thinking("Still checking the forecast.", delegation_id=delegations[0].id)
        await asyncio.sleep(0.05)
        speak, think = ws.sent[-2], ws.sent[-1]
        assert speak["type"] == "session.commentary.append"
        assert speak["delegation_id"] == "item_delegation_123"
        assert speak["content"] == "62 and raining."
        assert think["type"] == "session.thinking.append"
        assert think["content"] == "Still checking the forecast."
    finally:
        await session.aclose()
        await model.aclose()


async def test_client_delegation_refuses_tools_it_could_never_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dropping them silently leaves an agent whose tools never run, which reads as a model fault."""
    _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test", delegation="client")
    session = model.session()
    try:
        with pytest.raises(llm.RealtimeError, match="no tool channel"):
            await session._update_session(instructions="Be concise.", tools=[_get_weather])

        # an agent with no tools is the supported shape, and the activity passes an empty list
        await session._update_session(instructions="Be concise.", tools=[])

        # responses delegation is the way to have tools at all, so it still takes them
        responses_model = GPTLiveModel(api_key="sk-test")
        responses_session = responses_model.session()
        try:
            await responses_session._update_session(tools=[_get_weather])
        finally:
            await responses_session.aclose()
            await responses_model.aclose()
    finally:
        await session.aclose()
        await model.aclose()


async def test_general_context_carries_an_explicit_null_delegation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The service requires ``delegation_id`` on every append, null included."""
    ws = _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session.append_thinking("The caller is a premium customer.")
        session.append_instructions("Speak slowly.")
        await asyncio.sleep(0.05)
        for event in ws.sent[-2:]:
            assert "delegation_id" in event and event["delegation_id"] is None
        assert ws.sent[-1]["type"] == "session.instructions.append"
    finally:
        await session.aclose()
        await model.aclose()


async def test_a_reply_is_asked_for_as_commentary_to_speak_now(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session._generate_reply(instructions="Greet the caller.")
        await asyncio.sleep(0.05)
        ask = ws.sent[-1]
        assert ask["type"] == "session.commentary.append"
        assert ask["delegation_id"] is None
        assert ask["content"] == f"{gpt_live_model._ASK_INSTRUCTED}\n\nGreet the caller."
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.parametrize("enabled", [True, False])
async def test_results_the_caller_missed_go_back_as_commentary_when_enabled(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    ws = _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test", resend_unheard_results=enabled)
    session = model.session()
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        sent = len(ws.sent)
        session._send_unheard_results_note("The cancellation failed.")
        await asyncio.sleep(0.05)
        appended = [
            e["content"] for e in ws.sent[sent:] if e["type"] == "session.commentary.append"
        ]
        assert appended == (["The cancellation failed."] if enabled else [])
    finally:
        await session.aclose()
        await model.aclose()


async def test_only_session_started_releases_the_queued_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A greeting queued at startup must not race session.start; only the acknowledgment lets it out."""
    ws = _connect_hook(monkeypatch, auto_start=False)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session._generate_reply(instructions="Greet the caller.")
        session._handle_event(
            {"type": "session.updated", "event_id": "e1", "session": {"id": "s1"}}
        )
        await asyncio.sleep(0.05)
        assert [e["type"] for e in ws.sent] == ["session.start"]  # an update receipt is no startup
        assert session.session_id is None

        session._handle_event({"type": "session.started", "session": {"id": "live_1"}})
        await asyncio.sleep(0.05)
        assert [e["type"] for e in ws.sent] == ["session.start", "session.commentary.append"]
        assert session.session_id == "live_1"
    finally:
        await session.aclose()
        await model.aclose()


def _numbered_frame(number: int) -> rtc.AudioFrame:
    samples = gpt_live_model.SAMPLE_RATE // 10
    return rtc.AudioFrame(
        data=np.full(samples, number, dtype=np.int16).tobytes(),
        sample_rate=gpt_live_model.SAMPLE_RATE,
        num_channels=1,
        samples_per_channel=samples,
    )


def _numbered_traffic(sent: list[dict[str, Any]]) -> list[int | str]:
    return [
        int(np.frombuffer(base64.b64decode(event["audio"]), dtype=np.int16)[0])
        if event["type"] == "session.input_audio.append"
        else event["type"]
        for event in sent
    ]


async def test_a_started_session_receives_only_the_newest_four_seconds_of_queued_audio(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    ws = _connect_hook(monkeypatch, auto_start=False)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    try:
        await session._update_session()
        for number in range(10):
            session.push_audio(_numbered_frame(number))
        session.append_commentary("The caller is on hold.")
        for number in range(10, 60):
            session.push_audio(_numbered_frame(number))
        session.append_thinking("The caller sounds rushed.")
        await asyncio.sleep(0.05)

        with caplog.at_level(logging.INFO, logger="livekit.agents"):
            session._handle_event({"type": "session.started", "session": {"id": "live_1"}})
            await asyncio.sleep(0.05)

        assert _numbered_traffic(ws.sent) == [
            "session.start",
            "session.commentary.append",
            *range(20, 60),
            "session.thinking.append",
        ]
        [drop] = [r for r in caplog.records if r.message.startswith("gpt-live dropped queued")]
        assert (drop.dropped_s, drop.kept_s) == (2.0, 4.0)
    finally:
        await session.aclose()
        await model.aclose()


async def test_a_reconnected_session_receives_only_the_newest_four_seconds_queued_before_it_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sockets = [_LifecycleWS(), _LifecycleWS(start=False)]
    connections = iter(sockets)

    async def connect(self: GPTLiveSession) -> _LifecycleWS:
        return next(connections)

    monkeypatch.setattr(GPTLiveSession, "_create_ws_conn", connect)
    model = GPTLiveModel(
        api_key="sk-test", conn_options=APIConnectOptions(max_retry=1, retry_interval=0)
    )
    session = model.session()
    try:
        await session._update_session()
        await asyncio.wait_for(sockets[0].started.wait(), timeout=1)

        await sockets[0].close()
        await asyncio.wait_for(sockets[1].started.wait(), timeout=1)
        for number in range(60):
            session.push_audio(_numbered_frame(number))
        await asyncio.sleep(0.05)
        sockets[1].emit({"type": "session.started", "session": {"id": "live_2"}})
        await asyncio.sleep(0.05)

        assert _numbered_traffic(sockets[1].sent) == ["session.start", *range(20, 60)]
    finally:
        for ws in sockets:
            ws.emit(
                {"type": "session.closed", "reason": "close_requested", "usage": {"seconds": 0}}
            )
        await session.aclose()
        await model.aclose()


class _AppendFailingWS(_LifecycleWS):
    async def send_str(self, data: str) -> None:
        if json.loads(data)["type"] == "session.input_audio.append":
            raise ConnectionError
        await super().send_str(data)


async def test_a_send_failure_in_the_backlog_leaves_the_rest_for_the_next_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sockets = [_AppendFailingWS(start=False), _LifecycleWS()]
    connections = iter(sockets)

    async def connect(self: GPTLiveSession) -> _LifecycleWS:
        return next(connections)

    monkeypatch.setattr(GPTLiveSession, "_create_ws_conn", connect)
    model = GPTLiveModel(
        api_key="sk-test", conn_options=APIConnectOptions(max_retry=1, retry_interval=0)
    )
    session = model.session()
    try:
        await session._update_session()
        await asyncio.wait_for(sockets[0].started.wait(), timeout=1)
        for number in range(60):
            session.push_audio(_numbered_frame(number))
        session.append_commentary("The caller is on hold.")
        sockets[0].emit({"type": "session.started", "session": {"id": "live_1"}})

        await asyncio.wait_for(sockets[1].started.wait(), timeout=1)
        await asyncio.sleep(0.05)
        assert _numbered_traffic(sockets[1].sent) == [
            "session.start",
            *range(21, 60),
            "session.commentary.append",
        ]
    finally:
        for ws in sockets:
            ws.emit(
                {"type": "session.closed", "reason": "close_requested", "usage": {"seconds": 0}}
            )
        await session.aclose()
        await model.aclose()


async def test_a_backlog_under_the_cap_is_sent_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _connect_hook(monkeypatch, auto_start=False)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    try:
        await session._update_session()
        for number in range(30):
            session.push_audio(_numbered_frame(number))
        await asyncio.sleep(0.05)

        session._handle_event({"type": "session.started", "session": {"id": "live_1"}})
        await asyncio.sleep(0.05)

        assert _numbered_traffic(ws.sent) == ["session.start", *range(30)]
    finally:
        await session.aclose()
        await model.aclose()


async def test_a_session_closed_before_it_started_sends_none_of_its_queued_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _connect_hook(monkeypatch, auto_start=False)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    await session._update_session()
    for number in range(60):
        session.push_audio(_numbered_frame(number))
    await asyncio.sleep(0.05)

    await asyncio.wait_for(session.aclose(), timeout=1)
    assert _numbered_traffic(ws.sent) == ["session.start", "session.close"]
    await model.aclose()


async def test_a_session_closed_as_it_starts_sends_its_backlog_and_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _connect_hook(monkeypatch, auto_start=False)
    monkeypatch.setattr(gpt_live_model, "_SESSION_CLOSE_TIMEOUT", 0.1)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    await session._update_session()
    for number in range(60):
        session.push_audio(_numbered_frame(number))
    await asyncio.sleep(0.05)

    session._handle_event({"type": "session.started", "session": {"id": "live_1"}})
    await asyncio.wait_for(session.aclose(), timeout=1)
    assert _numbered_traffic(ws.sent) == ["session.start", *range(60), "session.close"]
    await model.aclose()


async def test_output_audio_is_forwarded_as_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every delta reaches the stream, silence included; the framework decides what plays."""
    _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        hundred_ms = base64.b64encode(b"\x00" * 4800).decode()
        for _ in range(3):
            session._handle_event({"type": "session.output_audio.delta", "delta": hundred_ms})
        session._audio_ch.close()
        frames = [f async for f in session.audio_stream]
        assert [f.frame.duration for f in frames] == pytest.approx([0.1, 0.1, 0.1])
        assert all(f.frame.sample_rate == 24000 and f.start_ms is None for f in frames)
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.virtual_time
async def test_delayed_context_receipts_do_not_block_commands_or_finish_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _connect_hook(monkeypatch)
    model = GPTLiveModel(api_key="sk-test")
    adapted = llm.DuplexRealtimeAdapter(model).session()
    session = adapted.duplex_session
    assert isinstance(session, GPTLiveSession)
    generations: list[llm.GenerationCreatedEvent] = []
    errors: list[llm.RealtimeModelError] = []
    adapted.on("generation_created", generations.append)
    adapted.on("error", errors.append)
    next_audio: asyncio.Task[rtc.AudioFrame] | None = None
    try:
        await adapted._update_session()
        await asyncio.sleep(0.05)
        session.append_instructions("Be concise.")
        session.append_thinking("The caller is returning a chair.")
        session.append_commentary("Ask for the order number.")
        session.push_audio(_silence(100))

        # Context injection can outlast the connection timeout without holding later commands.
        await asyncio.sleep(model._opts.conn_options.timeout * 2)
        assert [event["type"] for event in ws.sent] == [
            "session.start",
            "session.instructions.append",
            "session.thinking.append",
            "session.commentary.append",
            "session.input_audio.append",
        ]
        assert not errors
        assert not generations

        speech = {
            "type": "session.output_audio.delta",
            "delta": base64.b64encode(_pcm(0.2).data).decode(),
        }
        session._handle_event(_transcript("assistant", "What is", 0))
        session._handle_event(speech)
        await asyncio.sleep(0.05)
        assert len(generations) == 1
        message = await anext(generations[0].message_stream.__aiter__())
        audio = message.audio_stream.__aiter__()
        assert (await anext(audio)).duration == pytest.approx(0.1)
        next_audio = asyncio.create_task(anext(audio))

        for append in ws.sent[1:4]:
            session._handle_event(
                {"type": f"{append['type']}ed", "client_event_id": append["event_id"]}
            )
            await asyncio.sleep(0.05)
            assert not next_audio.done()
            assert len(generations) == 1
            assert not adapted.chat_ctx.items

        session._handle_event(_transcript("assistant", " your order number?", 100))
        session._handle_event(speech)
        assert (await asyncio.wait_for(next_audio, timeout=1)).duration == pytest.approx(0.1)

        for _ in range(int(gpt_live_model._MIN_SILENCE_MS // 100)):
            session._handle_event(
                {
                    "type": "session.output_audio.delta",
                    "delta": base64.b64encode(_silence(100).data).decode(),
                }
            )
        async for _ in audio:
            pass
        assert "".join([text async for text in message.text_stream]) == "What is your order number?"
        assert len(generations) == 1
        assert not errors
    finally:
        if next_audio is not None:
            next_audio.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await next_audio
        await adapted.aclose()
        await model.aclose()


def _pcm(level: float, *, duration_ms: int = 100) -> rtc.AudioFrame:
    """A frame whose RMS is exactly ``level`` (0..1), from an alternating square wave."""
    num_samples = gpt_live_model.SAMPLE_RATE * duration_ms // 1000
    samples = np.empty(num_samples, dtype=np.int16)
    samples[0::2] = int(level * 32767)
    samples[1::2] = -int(level * 32767)
    return rtc.AudioFrame(
        data=samples.tobytes(),
        sample_rate=gpt_live_model.SAMPLE_RATE,
        num_channels=1,
        samples_per_channel=num_samples,
    )


def test_the_gate_holds_through_the_tick_each_connection_opens_with() -> None:
    """Measured against the alpha: silence is all zeros bar a 0.4 s tick reaching 0.0006 RMS."""
    gate = GPTLiveModel(api_key="sk-test").audio_gate()

    assert not gate.update(_pcm(0.000578))
    assert not any(gate.update(_pcm(level)) for level in (0.000093, 0.000027, 0.000013))
    assert not gate.update(_pcm(0.0))

    # the quietest speech frame the alpha produced was 0.005
    assert gate.update(_pcm(0.005))


def test_the_gate_rides_out_a_pause_between_sentences() -> None:
    """A sentence pause is ~0.5 s of true silence; closing on one would split the utterance."""
    gate = GPTLiveModel(api_key="sk-test").audio_gate()
    assert gate.update(_pcm(0.05))

    assert all(gate.update(_pcm(0.0)) for _ in range(5))
    assert gate.update(_pcm(0.05))

    # the turn itself still ends
    for _ in range(9):
        gate.update(_pcm(0.0))
    assert not gate.update(_pcm(0.0))


async def test_a_backend_function_call_is_answered_and_the_response_continued(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A result is queued at once, but response.create waits for the response to finish asking."""
    ws = _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    calls: list[llm.FunctionCall] = []
    session.on("function_call", calls.append)
    try:
        await session._update_session(instructions="Be concise.", tools=[_get_weather])
        await asyncio.sleep(0.05)

        session._handle_event(
            _response_event("item_d1", {"type": "response.created", "response": {"id": "resp_1"}})
        )
        session._handle_event(_response_event("item_d1", _function_call_done("call_1")))
        assert [c.call_id for c in calls] == ["call_1"]

        # the framework runs the tool and the adapter hands over the new output
        await session._append_items(
            [
                llm.FunctionCallOutput(
                    call_id="call_1", name="_get_weather", output="rainy", is_error=False
                )
            ]
        )
        await asyncio.sleep(0.05)
        assert ws.sent[-1]["type"] == "response.item.create"
        assert ws.sent[-1]["item"] == {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "rainy",
        }

        session._handle_event(_response_event("item_d1", _completed("resp_1")))
        await asyncio.sleep(0.05)
        assert ws.sent[-1]["type"] == "response.create"
        assert not session._backend_running_responses and not session._backend_open_calls
    finally:
        await session.aclose()
        await model.aclose()


async def test_a_refused_continuation_ends_the_background_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error for the continuation's response.create means no response is coming."""
    ws = _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    try:
        await session._update_session(instructions="Be concise.", tools=[_get_weather])
        await asyncio.sleep(0.05)
        session._handle_event(
            _response_event("item_d1", {"type": "response.created", "response": {"id": "resp_1"}})
        )
        session._handle_event(_response_event("item_d1", _function_call_done("call_1")))
        await session._append_items(
            [
                llm.FunctionCallOutput(
                    call_id="call_1", name="_get_weather", output="rainy", is_error=False
                )
            ]
        )
        session._handle_event(_response_event("item_d1", _completed("resp_1")))
        await asyncio.sleep(0.05)
        create = ws.sent[-1]
        assert create["type"] == "response.create" and session.background_work_running

        session._handle_event(
            {
                "type": "error",
                "error": {"code": "function_call_outputs_required", "client_event_id": "other"},
            }
        )
        assert session.background_work_running
        session._handle_event(
            {
                "type": "error",
                "error": {
                    "code": "function_call_outputs_required",
                    "client_event_id": create["event_id"],
                },
            }
        )
        assert not session.background_work_running
    finally:
        await session.aclose()
        await model.aclose()


async def test_a_response_continues_only_once_every_call_has_its_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A partial batch is rejected by the service, so the continuation waits for the last one."""
    ws = _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session._handle_event(
            _response_event("item_d1", {"type": "response.created", "response": {"id": "resp_1"}})
        )
        session._handle_event(_response_event("item_d1", _function_call_done("call_a")))
        session._handle_event(_response_event("item_d1", _function_call_done("call_b")))
        session._handle_event(_response_event("item_d1", _completed("resp_1")))

        await session._append_items(
            [llm.FunctionCallOutput(call_id="call_a", output="one", is_error=False)]
        )
        await asyncio.sleep(0.05)
        assert [e["type"] for e in ws.sent[1:]] == ["response.item.create"]

        await session._append_items(
            [llm.FunctionCallOutput(call_id="call_b", output="two", is_error=False)]
        )
        await asyncio.sleep(0.05)
        assert [e["type"] for e in ws.sent[1:]] == [
            "response.item.create",
            "response.item.create",
            "response.create",
        ]
    finally:
        await session.aclose()
        await model.aclose()


async def test_a_continuation_waits_for_every_open_call_in_the_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The backend is one chain: a fast response cannot continue while a slow one's call is open."""
    ws = _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session._handle_event(
            _response_event("item_d1", {"type": "response.created", "response": {"id": "resp_1"}})
        )
        session._handle_event(_response_event("item_d1", _function_call_done("call_slow")))
        session._handle_event(_response_event("item_d1", _completed("resp_1")))
        # the same delegation asks again before the first call is answered: the first call
        # stays in view
        session._handle_event(
            _response_event("item_d1", {"type": "response.created", "response": {"id": "resp_2"}})
        )
        session._handle_event(_response_event("item_d1", _function_call_done("call_fast")))
        session._handle_event(_response_event("item_d1", _completed("resp_2")))

        await session._append_items(
            [llm.FunctionCallOutput(call_id="call_fast", output="fast", is_error=False)]
        )
        await asyncio.sleep(0.05)
        assert [e["type"] for e in ws.sent[1:]] == ["response.item.create"]

        await session._append_items(
            [llm.FunctionCallOutput(call_id="call_slow", output="slow", is_error=False)]
        )
        await asyncio.sleep(0.05)
        assert [e["type"] for e in ws.sent[1:]] == [
            "response.item.create",
            "response.item.create",
            "response.create",
        ]
        assert not session._backend_running_responses and not session._backend_open_calls
    finally:
        await session.aclose()
        await model.aclose()


async def test_a_failed_response_releases_the_continuation_it_held_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A response that fails does not block an answered one, and its own calls are discarded."""
    ws = _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session._handle_event(
            _response_event("item_d1", {"type": "response.created", "response": {"id": "resp_1"}})
        )
        session._handle_event(_response_event("item_d1", _function_call_done("call_1")))
        session._handle_event(_response_event("item_d1", _completed("resp_1")))
        session._handle_event(
            _response_event("item_d2", {"type": "response.created", "response": {"id": "resp_2"}})
        )
        session._handle_event(_response_event("item_d2", _function_call_done("call_2")))

        await session._append_items(
            [llm.FunctionCallOutput(call_id="call_1", output="one", is_error=False)]
        )
        await asyncio.sleep(0.05)
        assert [e["type"] for e in ws.sent[1:]] == ["response.item.create"]

        session._handle_event(
            _response_event("item_d2", {"type": "response.failed", "response": {"id": "resp_2"}})
        )
        await asyncio.sleep(0.05)
        assert [e["type"] for e in ws.sent[1:]] == ["response.item.create", "response.create"]

        # the service refuses an output for a discarded call, so it is context for the voice model
        await session._append_items(
            [llm.FunctionCallOutput(call_id="call_2", output="two", is_error=False)]
        )
        await asyncio.sleep(0.05)
        assert ws.sent[-1]["type"] == "session.thinking.append"
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.parametrize(
    "edit",
    [
        {"status": None},
        {"status": "incomplete"},
        {"status": "in_progress"},
        {"status": "failed"},
        *({field: ...} for field in ("status", "call_id", "name", "arguments")),
    ],
)
async def test_incomplete_backend_calls_are_not_dispatched(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, edit: dict[str, Any]
) -> None:
    """A call done without a completed status or a required field is skipped until a complete one."""
    _connect_hook(monkeypatch)
    caplog.set_level(logging.DEBUG, logger=gpt_live_model.logger.name)
    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    calls: list[llm.FunctionCall] = []
    session.on("function_call", calls.append)
    try:
        await session._update_session()
        await session._session_started_fut
        session._handle_event(_response_event("item_d1", {"type": "response.created"}))
        event = _function_call_done("call_1")
        for key, value in edit.items():
            # ellipsis drops the field
            if value is ...:
                del event["item"][key]
            else:
                event["item"][key] = value
        session._handle_event(_response_event("item_d1", event))
        assert not calls
        assert not session._backend_running_responses["item_d1"]
        assert not [item for item in session._history.items if isinstance(item, llm.FunctionCall)]

        session._handle_event(_response_event("item_d1", _function_call_done("call_1")))
        assert [call.call_id for call in calls] == ["call_1"]
    finally:
        await session.aclose()
        await model.aclose()


async def test_duplicate_backend_calls_do_not_repeat_dispatch_or_block_continuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A duplicate must not run the tool twice or change the response's result barrier."""
    ws = _connect_hook(monkeypatch)
    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    calls: list[llm.FunctionCall] = []
    session.on("function_call", calls.append)
    try:
        await session._update_session()
        await session._session_started_fut
        session._handle_event(_response_event("item_d1", {"type": "response.created"}))
        for call_id in ("call_a", "call_a", "call_b", "call_b"):
            session._handle_event(_response_event("item_d1", _function_call_done(call_id)))
        assert [call.call_id for call in calls] == ["call_a", "call_b"]
        assert (
            len([item for item in session._history.items if isinstance(item, llm.FunctionCall)])
            == 2
        )

        await session._append_items(
            [llm.FunctionCallOutput(call_id="call_a", output="one", is_error=False)]
        )
        session._handle_event(_response_event("item_d1", _completed("resp_1")))
        await asyncio.sleep(0.05)
        assert not [event for event in ws.sent if event["type"] == "response.create"]
        await session._append_items(
            [llm.FunctionCallOutput(call_id="call_b", output="two", is_error=False)]
        )
        await asyncio.sleep(0.05)
        assert len([event for event in ws.sent if event["type"] == "response.create"]) == 1

        session._handle_event(_response_event("item_d1", {"type": "response.created"}))
        session._handle_event(_response_event("item_d1", _function_call_done("call_c")))
        assert [call.call_id for call in calls] == ["call_a", "call_b", "call_c"]
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.parametrize(
    "reason",
    ["close_requested", "expired", "content", "remote_hangup", "connection_lost", None],
)
async def test_a_delegated_model_is_billed_under_its_own_name(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, reason: str | None
) -> None:
    """The frontend is billed by duration; each backend response names the model that spent it."""
    _connect_hook(monkeypatch)
    caplog.set_level(logging.DEBUG, logger=gpt_live_model.logger.name)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    collected: list[Any] = []
    session.on("metrics_collected", collected.append)
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session._handle_event(
            {
                "type": "session.usage.updated",
                "usage": {"seconds": 14.0},
                "context_window": {"usage_ratio": 0.2},
            }
        )
        session._handle_event(_response_event("item_d1", _completed("resp_1")))
        closed: dict[str, Any] = {"type": "session.closed", "usage": {"seconds": 27.0}}
        if reason is not None:
            closed["reason"] = reason
        session._handle_event(closed)
        close_log = next(r for r in caplog.records if r.message == "gpt-live session closed")
        assert close_log.reason == reason

        backend = [m for m in collected if isinstance(m, LLMMetrics)]
        assert [m.metadata.model_name for m in backend] == ["gpt-5.6-sol"]
        assert backend[0].request_id == "resp_1"
        assert backend[0].prompt_tokens == 376
        assert backend[0].prompt_cached_tokens == 100
        assert backend[0].cache_creation_tokens == 20
        assert backend[0].completion_tokens == 18
        assert backend[0].reasoning_tokens == 5

        # the session's own rows carry the duration deltas and none of the delegated tokens
        frontend = [m for m in collected if isinstance(m, RealtimeModelMetrics)]
        assert [round(m.session_duration, 1) for m in frontend] == [14.0, 13.0]
        assert all(m.input_tokens == 0 and m.output_tokens == 0 for m in frontend)
        assert session._session_closed_fut.done()
    finally:
        await session.aclose()
        await model.aclose()


def _user_events(session: GPTLiveSession) -> list[tuple[str, Any]]:
    events: list[tuple[str, Any]] = []
    for name in (
        "input_speech_started",
        "input_audio_transcription_completed",
        "input_speech_stopped",
    ):
        session.on(name, lambda ev, name=name: events.append((name, ev)))
    return events


def _silence(duration_ms: int) -> rtc.AudioFrame:
    samples = 24000 * duration_ms // 1000
    return rtc.AudioFrame(
        data=b"\x00" * samples * 2, sample_rate=24000, num_channels=1, samples_per_channel=samples
    )


async def test_fragments_are_forwarded_and_mirrored_as_growing_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model's fragments go to the adapter as they are; the history a reconnect reseeds from
    still needs messages: the model's fragments extend one until a pause on its clock, the
    caller's until the model answers."""
    _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    deltas: list[llm.DuplexOutputTranscriptDelta] = []
    session.on("transcript_delta", deltas.append)
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        for role, text, start in (
            ("user", " What is", 7000),
            ("assistant", "Let me", 7400),
            ("user", " the weather", 7200),
            ("assistant", " check.", 7600),
            ("assistant", "Sixty-two.", 9000),
        ):
            session._handle_event(_transcript(role, text, start))

        assert [(d.text, d.start_ms, d.end_ms) for d in deltas] == [
            ("Let me", 7400, 7600),
            (" check.", 7600, 7800),
            ("Sixty-two.", 9000, 9200),
        ]
        history = session._session_start_event().session.input or []
        assert [(m.role, m.content[0].text) for m in history] == [
            ("user", " What is the weather"),
            ("assistant", "Let me check."),
            ("assistant", "Sixty-two."),
        ]
    finally:
        await session.aclose()
        await model.aclose()


async def test_the_callers_turn_ends_once_the_models_transcript_passes_their_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """There are no turn events: the caller's fragments accumulate however long they pause, and
    once the model answers, its transcript reaching past their pause ends the turn. Their last
    words, transcribed behind the model's answer, still join it."""
    _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    events = _user_events(session)
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        for _ in range(20):
            session.push_audio(_silence(100))  # audio already pushed must not count as quiet
        session._handle_event(_transcript("user", " What", 1800))
        session._handle_event(_transcript("user", " is the", 2000))

        assert [name for name, _ in events] == [
            "input_speech_started",
            "input_audio_transcription_completed",
            "input_audio_transcription_completed",
        ]
        interim = events[-1][1]
        assert isinstance(interim, llm.InputTranscriptionCompleted)
        assert (interim.transcript, interim.is_final) == (" What is the", False)

        for _ in range(int(gpt_live_model._FALLBACK_SILENCE_MS // 100) - 1):
            session.push_audio(_silence(100))
        assert len(events) == 3  # a pause short of the fallback limit is not the end of the turn

        session._handle_event(_transcript("assistant", "Let me", 2600))
        session._handle_event(_transcript("user", " weather", 2200))
        session._handle_event(_transcript("assistant", " check", 2800))
        assert len(events) == 4  # the model's transcript is not past the pause yet

        session._handle_event(_transcript("assistant", " the forecast", 3400))
        assert [name for name, _ in events[-2:]] == [
            "input_audio_transcription_completed",
            "input_speech_stopped",
        ]
        final = events[-2][1]
        assert isinstance(final, llm.InputTranscriptionCompleted)
        assert (final.transcript, final.is_final) == (" What is the weather", True)
        assert final.item_id == interim.item_id
        assert final.turn_started_at == interim.turn_started_at
    finally:
        await session.aclose()
        await model.aclose()


async def test_the_models_answer_splits_the_callers_turns_and_a_pause_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Everything the caller says before the model answers is one turn; speech the model began
    before the caller did is no answer to them."""
    _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    events = _user_events(session)
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session._handle_event(_transcript("user", "Hello", 1000))
        session._handle_event(_transcript("assistant", "So", 500))
        session._handle_event(_transcript("user", " again", 4000))
        session._handle_event(_transcript("assistant", "Hi", 4500))
        session._handle_event(_transcript("user", "Next", 6000))

        finals = [
            ev.transcript
            for name, ev in events
            if name == "input_audio_transcription_completed" and ev.is_final
        ]
        assert finals == ["Hello again"]
        assert [name for name, _ in events].count("input_speech_started") == 2
        history = session._session_start_event().session.input or []
        assert [(m.role, m.content[0].text) for m in history] == [
            ("user", "Hello again"),
            ("assistant", "So"),
            ("assistant", "Hi"),
            ("user", "Next"),
        ]
    finally:
        await session.aclose()
        await model.aclose()


async def test_the_model_finishing_a_sentence_it_began_first_does_not_answer_the_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller interrupts the model mid-sentence; the rest of that sentence is no answer, and
    the model's next message is."""
    _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    events = _user_events(session)
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session._handle_event(_transcript("assistant", "Your order", 0))
        session._handle_event(_transcript("assistant", " ships", 800))
        session._handle_event(_transcript("user", "Please", 900))
        session._handle_event(_transcript("assistant", " today.", 1600))
        session._handle_event(_transcript("user", " stop.", 1700))
        session._handle_event(_transcript("assistant", "Sure.", 3000))
        session._handle_event(_transcript("user", "Thanks", 4000))

        finals = [
            ev.transcript
            for name, ev in events
            if name == "input_audio_transcription_completed" and ev.is_final
        ]
        assert finals == ["Please stop."]
    finally:
        await session.aclose()
        await model.aclose()


async def test_an_answer_that_arrives_before_the_callers_words_still_ends_their_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller's transcript runs behind the model's, so a short question can be answered
    before its own fragment arrives."""
    _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    events = _user_events(session)
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session._handle_event(_transcript("assistant", "Yes.", 1500))
        session._handle_event(_transcript("user", "Can you hear me?", 1000))
        _quiet(session)

        assert [name for name, _ in events[-2:]] == [
            "input_audio_transcription_completed",
            "input_speech_stopped",
        ]
        assert events[-2][1].transcript == "Can you hear me?"
    finally:
        await session.aclose()
        await model.aclose()


async def test_each_caller_turn_takes_the_first_answer_after_it_began(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Answers are matched to turns on the model's clock, whatever order the two transcripts
    arrive in."""
    _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    events = _user_events(session)

    def finals() -> list[str]:
        return [
            ev.transcript
            for name, ev in events
            if name == "input_audio_transcription_completed" and ev.is_final
        ]

    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session._handle_event(_transcript("assistant", "Yes.", 2000))
        session._handle_event(_transcript("assistant", "Sure.", 5000))
        session._handle_event(_transcript("user", "Question one.", 1000))
        session._handle_event(_transcript("user", "Question two.", 3500))
        session._handle_event(_transcript("user", "Hello", 6000))
        assert finals() == ["Question one.", "Question two."]

        session._handle_event(_transcript("assistant", "Hi.", 7000))
        session._handle_event(_transcript("user", "Can you", 7200))
        session._handle_event(_transcript("user", " help me?", 7800))
        assert finals()[-1] == "Hello"

        def delegation(offset_ms: int) -> dict[str, Any]:
            return {
                "type": "session.delegation.created",
                "offset_ms": offset_ms,
                "delegation": {"id": "item_d1", "type": "delegation", "target": "client"},
            }

        session._handle_event(delegation(10000))
        _quiet(session)
        assert finals()[-1] == "Can you help me?"

        session._handle_event(delegation(12000))
        session._handle_event(_transcript("user", "Book it.", 11500))
        _quiet(session)
        assert finals()[-1] == "Book it."
    finally:
        await session.aclose()
        await model.aclose()


async def test_a_fragment_starting_with_the_reply_stays_in_the_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A delegation's offset can be the start of the caller's last fragment, which may arrive
    after the delegation does."""
    _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    events = _user_events(session)
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session._handle_event(_transcript("user", "What is the weather in", 2000))
        session._handle_event(
            {
                "type": "session.delegation.created",
                "offset_ms": 3000,
                "delegation": {"id": "item_d1", "type": "delegation", "target": "client"},
            }
        )
        session._handle_event(_transcript("user", " Paris", 3000))
        _quiet(session)
        finals = [ev.transcript for _, ev in events if getattr(ev, "is_final", False)]
        assert finals == ["What is the weather in Paris"]
    finally:
        await session.aclose()
        await model.aclose()


async def test_a_reply_the_caller_talks_through_is_no_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model may speak over the caller, a backchannel or a story it keeps telling; the
    caller carrying on without a pause shows it was no reply, so their turn stays open."""
    _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    events = _user_events(session)
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session._handle_event(_transcript("user", "As long as I", 1000))
        session._handle_event(_transcript("assistant", "Mm-hmm.", 1200))
        session._handle_event(_transcript("user", " can", 1200))
        session._handle_event(_transcript("user", " with a pause", 1600))
        session._handle_event(_transcript("user", " in between", 2800))
        _quiet(session)
        finals = [ev.transcript for _, ev in events if getattr(ev, "is_final", False)]
        assert finals == ["As long as I can with a pause in between"]
    finally:
        await session.aclose()
        await model.aclose()


async def test_a_manual_delegation_is_no_reply_to_the_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    events = _user_events(session)
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session._handle_event(_transcript("user", "Hmm", 1000))
        session._delegate_request_id = "req_1"
        session._handle_event(
            {
                "type": "session.delegation.created",
                "offset_ms": 2000,
                "client_event_id": "req_1",
                "delegation": {"id": "item_d1", "type": "delegation", "target": "client"},
            }
        )
        session._handle_event(_transcript("user", " let me think", 2400))
        _quiet(session)
        finals = [ev.transcript for _, ev in events if getattr(ev, "is_final", False)]
        assert finals == ["Hmm let me think"]
    finally:
        await session.aclose()
        await model.aclose()


async def test_an_answer_with_no_start_answers_the_open_turn_without_splitting_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    events = _user_events(session)

    def finals() -> list[str]:
        return [ev.transcript for _, ev in events if getattr(ev, "is_final", False)]

    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session._handle_event(_transcript("user", "Where is", 1000))
        session._handle_event({"type": "session.output_transcript.delta", "delta": "One moment."})
        session._handle_event(_transcript("user", " my order?", 5000))
        session._handle_event(_transcript("assistant", " Let me check.", 6100))
        assert [name for name, _ in events].count("input_speech_started") == 1
        assert finals() == ["Where is my order?"]

        # that answer is spent: the model talking on is no answer to the next turn
        session._handle_event(_transcript("assistant", " It ships", 6300))
        session._handle_event(_transcript("user", "Thanks", 6400))
        session._handle_event(_transcript("assistant", " today", 6900))
        session._handle_event(_transcript("assistant", " by noon.", 7500))
        assert finals() == ["Where is my order?"]
    finally:
        await session.aclose()
        await model.aclose()


async def test_a_quick_reply_answers_the_caller_and_a_barge_in_does_not_split_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller speaking within a silence of the model's ends the model's message, however
    short the silence, so its reply is an answer; speech overlapping the model's is no such
    silence."""
    _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    events = _user_events(session)

    def finals() -> list[str]:
        return [
            ev.transcript
            for name, ev in events
            if name == "input_audio_transcription_completed" and ev.is_final
        ]

    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session._handle_event(_transcript("assistant", "Ready?", 0))
        session._handle_event(_transcript("user", "Yes", 400))
        session._handle_event(_transcript("assistant", "Great.", 800))
        _quiet(session)
        assert finals() == ["Yes"]

        session._handle_event(_transcript("assistant", " Your order", 1000))
        session._handle_event(_transcript("user", "Wait", 1300))
        session._handle_event(_transcript("assistant", " ships", 1400))
        session._handle_event(_transcript("user", " stop", 1600))
        history = session._session_start_event().session.input or []
        assert [(m.role, m.content[0].text) for m in history] == [
            ("assistant", "Ready?"),
            ("user", "Yes"),
            ("assistant", "Great. Your order ships"),
            ("user", "Wait stop"),
        ]
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.parametrize("offset_ms", [2000, None])
async def test_a_tool_call_commits_the_callers_request_before_it_runs(
    monkeypatch: pytest.MonkeyPatch, offset_ms: int | None
) -> None:
    """The model may delegate without speaking, and the tool reads the request from the chat
    context; a request the caller began after the delegation is not the tool's to commit, even
    when the delegation has no offset."""
    _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    order: list[str] = []
    session.on(
        "input_audio_transcription_completed",
        lambda ev: order.append("final") if ev.is_final else None,
    )
    session.on("function_call", lambda call: order.append("call"))
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session._handle_event(_transcript("user", "What's the weather in Paris?", 1000))
        session._handle_event(
            {
                "type": "session.delegation.created",
                "offset_ms": offset_ms,
                "delegation": {"id": "item_d1", "type": "delegation", "target": "responses"},
            }
        )
        session._handle_event(_response_event("item_d1", {"type": "response.created"}))
        session._handle_event(_response_event("item_d1", _function_call_done("call_1")))
        assert order == ["final", "call"]

        # the caller starts their next request while the first one's tools still run, and the
        # model answers it before the caller's last words arrive
        session._handle_event(_transcript("user", "Also book", 3000))
        session._handle_event(_transcript("assistant", "Sure.", 4000))
        session._handle_event(_response_event("item_d1", _function_call_done("call_2")))
        session._handle_event(_transcript("user", " a table", 3800))
        assert order == ["final", "call", "call"]
        _quiet(session)
        assert order == ["final", "call", "call", "final"]
    finally:
        await session.aclose()
        await model.aclose()


async def test_closing_the_session_ends_the_callers_open_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller's last words reach the transcript even when the call ends before their turn."""
    _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    events = _user_events(session)
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session._handle_event(_transcript("user", " Goodbye", 1000))
    finally:
        await session.aclose()
        await model.aclose()

    assert [name for name, _ in events[-2:]] == [
        "input_audio_transcription_completed",
        "input_speech_stopped",
    ]
    final = events[-2][1]
    assert isinstance(final, llm.InputTranscriptionCompleted)
    assert (final.transcript, final.is_final) == (" Goodbye", True)


@pytest.mark.parametrize("delegation", ["responses", "client"])
async def test_a_typed_message_rides_in_the_ask_while_it_is_the_newest_thing_said(
    monkeypatch: pytest.MonkeyPatch, delegation: str
) -> None:
    """A typed message is context like any other item, and the ask that follows carries it: read
    from the history rather than tracked, and only once."""
    ws = _connect_hook(monkeypatch)

    model = GPTLiveModel(api_key="sk-test", delegation=delegation)
    session = model.session()
    try:
        await session._update_session(instructions="Be concise.", tools=[])
        await asyncio.sleep(0.05)
        sent_before = len(ws.sent)

        await session._append_items(
            [
                llm.ChatMessage(role="system", content=["Answer in French."], id="rule_1"),
                llm.ChatMessage(
                    role="user", content=["What is the weather in Paris?"], id="typed_1"
                ),
            ]
        )
        session._generate_reply()
        await asyncio.sleep(0.05)

        # a system message is a standing rule, everything else is context
        new = ws.sent[sent_before:]
        assert [e["type"] for e in new] == [
            "session.instructions.append",
            "session.thinking.append",
            "session.commentary.append",
        ]
        assert new[0]["content"] == "Answer in French."
        assert new[1]["content"] == "user: What is the weather in Paris?"
        assert new[2]["content"] == f"{gpt_live_model._ASK_TYPED}\n\nWhat is the weather in Paris?"

        session._generate_reply()  # the same message is not asked about twice
        await asyncio.sleep(0.05)
        assert ws.sent[-1]["content"] == gpt_live_model._ASK_BARE

        await session._append_items(
            [llm.ChatMessage(role="user", content=["Never mind."], id="typed_2")]
        )
        session._handle_event(_transcript("assistant", "Okay.", 1))
        session._generate_reply()  # speech has moved the conversation on since the typed message
        await asyncio.sleep(0.05)
        assert ws.sent[-1]["content"] == gpt_live_model._ASK_BARE
    finally:
        await session.aclose()
        await model.aclose()


# Azure


@dataclass
class _Handshake:
    """What a live server saw: the upgrade request and the first ``session.start``."""

    path: str = ""
    query: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    start: dict[str, Any] = field(default_factory=dict)
    started: asyncio.Event = field(default_factory=asyncio.Event)


@contextlib.asynccontextmanager
async def _live_server() -> AsyncGenerator[tuple[str, _Handshake], None]:
    """A loopback GPT-Live endpoint on any path, so the real handshake runs end to end."""
    seen = _Handshake()

    async def handle(request: web.Request) -> web.WebSocketResponse:
        seen.path = request.path
        seen.query = request.query_string
        seen.headers = dict(request.headers)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for msg in ws:
            event = json.loads(msg.data)
            if event["type"] == "session.start":
                seen.start = event
                await ws.send_json({"type": "session.started", "session": {"id": "live_test"}})
                seen.started.set()
            elif event["type"] == "session.close":
                await ws.send_json(
                    {"type": "session.closed", "reason": "close_requested", "usage": {"seconds": 0}}
                )
                await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/{tail:.*}", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        yield f"http://127.0.0.1:{runner.addresses[0][1]}", seen
    finally:
        await runner.cleanup()


async def _connect(model: GPTLiveModel, seen: _Handshake) -> None:
    session = model.session()
    try:
        await session._update_session(instructions="Be concise.")
        await asyncio.wait_for(seen.started.wait(), timeout=5)
    finally:
        await session.aclose()
        await model.aclose()


@pytest.fixture
def _no_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
    ):
        monkeypatch.delenv(name, raising=False)


_BACKEND_REQUIRED = (
    "Azure responses delegation needs responses_options['model'], the name of a "
    "Responses deployment in the same resource; or use delegation='client'"
)


@pytest.mark.usefixtures("_no_provider_env")
@pytest.mark.parametrize(
    "endpoint_path", ["", "/", "/openai", "/openai/", "/openai/v1", "/openai/v1/live/sessions"]
)
@pytest.mark.real_time
async def test_with_azure_connects_to_the_v1_sessions_path_with_an_api_key_header(
    endpoint_path: str,
) -> None:
    """Every endpoint form Azure hands out reaches /openai/v1/live/sessions: the service 404s
    /openai/live/sessions, and answers a bearer api key with a redirect aiohttp won't follow."""
    async with _live_server() as (base, seen):
        model = GPTLiveModel.with_azure(
            azure_deployment="my-live",
            azure_endpoint=f"{base}{endpoint_path}",
            api_key="azure-key",
            responses_options={"model": "my-backend"},
        )
        assert model.model == "my-live"
        assert model.provider == base.removeprefix("http://")
        await _connect(model, seen)

    assert seen.path == "/openai/v1/live/sessions"
    assert seen.query == ""
    assert seen.headers["api-key"] == "azure-key"
    assert "Authorization" not in seen.headers
    assert seen.start["session"]["model"] == "my-live"
    assert seen.start["session"]["delegation"] == {
        "type": "responses",
        "responses": {"model": "my-backend"},
    }


@pytest.mark.usefixtures("_no_provider_env")
@pytest.mark.real_time
async def test_with_azure_entra_token_is_a_bearer_and_ignores_the_env_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ambient AZURE_OPENAI_API_KEY must not ride along with a token the caller chose."""
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "env-key")
    async with _live_server() as (base, seen):
        model = GPTLiveModel.with_azure(
            azure_deployment="my-live",
            azure_endpoint=base,
            entra_token="entra-token",
            delegation="client",
        )
        await _connect(model, seen)

    assert seen.headers["Authorization"] == "Bearer entra-token"
    assert "api-key" not in seen.headers
    assert seen.start["session"]["delegation"] == {"type": "client"}


@pytest.mark.usefixtures("_no_provider_env")
@pytest.mark.real_time
async def test_with_azure_falls_back_to_the_azure_env_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _live_server() as (base, seen):
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", base)
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "env-key")
        model = GPTLiveModel.with_azure(azure_deployment="my-live", delegation="client")
        await _connect(model, seen)

    assert seen.path == "/openai/v1/live/sessions"
    assert seen.headers["api-key"] == "env-key"


@pytest.mark.usefixtures("_no_provider_env")
@pytest.mark.real_time
async def test_with_azure_base_url_keeps_a_gateway_path() -> None:
    async with _live_server() as (base, seen):
        model = GPTLiveModel.with_azure(
            azure_deployment="my-live",
            base_url=f"{base}/gateway",
            api_key="azure-key",
            delegation="client",
        )
        await _connect(model, seen)

    assert seen.path == "/gateway/live/sessions"
    assert seen.headers["api-key"] == "azure-key"


@pytest.mark.usefixtures("_no_provider_env")
@pytest.mark.parametrize(
    "base_path,expected_path", [("", "/live/sessions"), ("/v1", "/v1/live/sessions")]
)
@pytest.mark.real_time
async def test_openai_handshake_is_unchanged_by_azure_support(
    base_path: str, expected_path: str
) -> None:
    """OpenAI gets no /openai/v1 prefix and keeps its bearer key."""
    async with _live_server() as (base, seen):
        model = GPTLiveModel(api_key="sk-test", base_url=f"{base}{base_path}")
        await _connect(model, seen)

    assert seen.path == expected_path
    assert seen.headers["Authorization"] == "Bearer sk-test"
    assert "api-key" not in seen.headers
    assert seen.start["session"]["model"] == gpt_live_model.DEFAULT_MODEL
    assert "OpenAI-Service-Tier" not in seen.headers


@pytest.mark.usefixtures("_no_provider_env")
@pytest.mark.parametrize("service_tier", ["ultrafast", "priority"])
@pytest.mark.real_time
async def test_a_service_tier_rides_on_the_connection_header(service_tier: ServiceTier) -> None:
    """The tier is asked for at the handshake, not in the session configuration."""
    async with _live_server() as (base, seen):
        model = GPTLiveModel(api_key="sk-test", base_url=base, service_tier=service_tier)
        await _connect(model, seen)

    assert seen.headers["OpenAI-Service-Tier"] == service_tier
    assert "service_tier" not in seen.start["session"]


@pytest.mark.usefixtures("_no_provider_env")
@pytest.mark.real_time
async def test_azure_carries_the_service_tier_too() -> None:
    async with _live_server() as (base, seen):
        model = GPTLiveModel.with_azure(
            azure_deployment="my-live",
            azure_endpoint=base,
            api_key="azure-key",
            delegation="client",
            service_tier="ultrafast",
        )
        await _connect(model, seen)

    assert seen.headers["OpenAI-Service-Tier"] == "ultrafast"


@pytest.mark.usefixtures("_no_provider_env")
@pytest.mark.parametrize(
    "make_model,expected",
    [
        (lambda base: GPTLiveModel(api_key="sk-test", base_url=base), None),
        (
            lambda base: GPTLiveModel(api_key="sk-test", base_url=base, speech_eagerness="low"),
            "low",
        ),
        (
            lambda base: GPTLiveModel.with_azure(
                azure_deployment="my-live",
                azure_endpoint=base,
                api_key="azure-key",
                delegation="client",
                speech_eagerness="low",
            ),
            "low",
        ),
        (
            lambda base: _inference_model(
                base_url=f"{base}/v1", extra_kwargs={"speech_eagerness": "low"}
            ),
            "low",
        ),
    ],
    ids=["unset", "openai", "azure", "inference"],
)
@pytest.mark.real_time
async def test_speech_eagerness_is_sent_at_startup_only_when_set(
    make_model: Callable[[str], Any], expected: str | None
) -> None:
    async with _live_server() as (base, seen):
        await _connect(make_model(base), seen)

    assert seen.start["session"].get("speech_eagerness") == expected


@pytest.mark.parametrize(
    "base_url,is_azure,expected",
    [
        ("wss://http-gateway.example.com", False, "wss://http-gateway.example.com/live/sessions"),
        ("ws://localhost:8080/v1/", False, "ws://localhost:8080/v1/live/sessions"),
        (
            "https://r.openai.azure.com/openai?api-version=2025-01-01",
            True,
            "wss://r.openai.azure.com/openai/v1/live/sessions",
        ),
    ],
)
def test_live_sessions_url_swaps_only_the_scheme(
    base_url: str, is_azure: bool, expected: str
) -> None:
    """The scheme, not the first "http" anywhere in the URL, becomes ws; any query is dropped."""
    assert gpt_live_model._live_sessions_url(base_url, is_azure=is_azure) == expected


@pytest.mark.usefixtures("_no_provider_env")
@pytest.mark.parametrize(
    "kwargs,message",
    [
        (
            {"azure_endpoint": "https://r.openai.azure.com", "base_url": "https://gw"},
            "base_url and azure_endpoint are mutually exclusive",
        ),
        (
            {"azure_endpoint": "https://r.openai.azure.com", "entra_token": "t"},
            "api_key and entra_token are mutually exclusive",
        ),
        (
            {"azure_deployment": "", "azure_endpoint": "https://r.openai.azure.com"},
            "Azure needs azure_deployment, the voice model's deployment name",
        ),
        (
            {"api_key": None, "azure_endpoint": "https://r.openai.azure.com"},
            "Missing Azure credentials. Pass api_key or entra_token, "
            "or set the AZURE_OPENAI_API_KEY environment variable",
        ),
        (
            {"azure_endpoint": None},
            "Missing Azure endpoint. Pass azure_endpoint or base_url, "
            "or set the AZURE_OPENAI_ENDPOINT environment variable",
        ),
        (
            {"azure_endpoint": "https://r.openai.azure.com", "delegation": "responses"},
            _BACKEND_REQUIRED,
        ),
        (
            {
                "azure_endpoint": "https://r.openai.azure.com",
                "delegation": "responses",
                "responses_options": {"model": ""},
            },
            _BACKEND_REQUIRED,
        ),
    ],
)
def test_with_azure_rejects_incomplete_configuration(kwargs: dict[str, Any], message: str) -> None:
    args: dict[str, Any] = {"azure_deployment": "my-live", "api_key": "k", "delegation": "client"}
    args.update(kwargs)
    with pytest.raises(ValueError) as exc_info:
        GPTLiveModel.with_azure(**args)
    assert str(exc_info.value) == message


@pytest.mark.usefixtures("_no_provider_env")
def test_with_azure_does_not_accept_the_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """OPENAI_API_KEY belongs to api.openai.com and must never authenticate an Azure resource."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    with pytest.raises(ValueError) as exc_info:
        GPTLiveModel.with_azure(
            azure_deployment="my-live",
            azure_endpoint="https://r.openai.azure.com",
            delegation="client",
        )
    assert str(exc_info.value) == (
        "Missing Azure credentials. Pass api_key or entra_token, "
        "or set the AZURE_OPENAI_API_KEY environment variable"
    )


# LiveKit Inference

_LK_SECRET = "secret-with-at-least-32-bytes-for-jwt"


def _inference_model(**kwargs: Any) -> inference.DuplexModel:
    return inference.DuplexModel(
        "openai/gpt-live-1", api_key="lk-key", api_secret=_LK_SECRET, **kwargs
    )


@pytest.mark.parametrize("kwargs", [{}, {"provider": None}, {"provider": "openai"}])
def test_inference_provider_pinning_warns_only_when_explicitly_passed(
    kwargs: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="livekit.agents"):
        _inference_model(**kwargs)

    if kwargs:
        assert len(caplog.messages) == 1
        assert any(
            getattr(record, "options", None) == "provider"
            and "March 1, 2027" in record.removal
            and "Omit this argument" in record.hint
            for record in caplog.records
        )
    else:
        assert not caplog.messages


def test_the_plugin_and_inference_share_one_client() -> None:
    from livekit.plugins.openai.realtime import gpt_live_types

    assert issubclass(GPTLiveModel, gpt_live_model.GPTLiveModel)
    assert GPTLiveSession is gpt_live_model.GPTLiveSession
    assert gpt_live_types.ServiceTier is gpt_live_model.types.ServiceTier
    assert issubclass(inference.DuplexModel, gpt_live_model.GPTLiveModel)
    assert not issubclass(inference.DuplexModel, GPTLiveModel)
    assert (
        GPTLiveModel(api_key="sk-test").label
        == "livekit.plugins.openai.realtime.gpt_live_model.GPTLiveModel"
    )
    assert (
        GPTLiveModel.with_azure(
            azure_deployment="gpt-live-1",
            azure_endpoint="https://example.openai.azure.com",
            api_key="az-key",
            delegation="client",
        ).label
        == "livekit.plugins.openai.realtime.gpt_live_model.GPTLiveModel"
    )
    assert _inference_model().label == "livekit.agents.inference.realtime.gpt_live.DuplexModel"


def test_inference_requires_a_model() -> None:
    with pytest.raises(TypeError):
        inference.DuplexModel(api_key="lk-key", api_secret=_LK_SECRET)  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="provider-prefixed"):
        inference.DuplexModel("gpt-live-1", api_key="lk-key", api_secret=_LK_SECRET)


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"delegation": "decisions"}, "does not support decisions"),
        ({"triggers": [{"decisions": {}}]}, "does not support decisions"),
    ],
)
def test_inference_region_restriction_refuses_work_outside_it(
    options: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _inference_model(region_restrictions="eu", extra_kwargs=options)


@pytest.mark.parametrize("recovery", [True, {}, {"detector": None}, {"grace_period": 2.0}])
async def test_inference_region_restriction_reaches_the_default_detector(
    recovery: Any,
) -> None:
    model = _inference_model(
        base_url="https://gateway.test/v1",
        region_restrictions="eu",
        extra_kwargs={"delegation_recovery": recovery},
    )

    options = model._opts.delegation_recovery
    detector = options["detector"]
    detector_opts = detector.model._opts
    assert detector_opts.region_restriction == "eu"
    assert (detector_opts.api_key, detector_opts.api_secret) == ("lk-key", _LK_SECRET)
    assert detector_opts.base_url == "https://gateway.test/v1"
    assert options["grace_period"] == (2.0 if recovery == {"grace_period": 2.0} else 0.5)
    # the model made it, so the model closes it
    with patch.object(detector.model, "aclose", AsyncMock()) as aclose:
        await model.aclose()
    aclose.assert_awaited_once()


@pytest.mark.parametrize(
    ("region", "expected"),
    [
        ("eu", "google/gemma-4-31b-it"),
        ("us", "openai/gpt-6-luna"),
        ("india", "openai/gpt-6-luna"),
    ],
)
def test_inference_default_detector_model_is_served_in_the_region(
    region: Any, expected: str
) -> None:
    model = _inference_model(region_restrictions=region, extra_kwargs={"delegation_recovery": True})

    detector_llm = model._opts.delegation_recovery["detector"].model
    assert detector_llm.model == expected
    effort = detector_llm._opts.extra_kwargs.get("reasoning_effort")
    assert effort == (None if region == "eu" else "none")


def test_inference_region_restriction_allows_a_callers_own_detector() -> None:
    detector = llm.DelegationDetector(
        inference.LLM(
            "google/gemma-4-31b-it",
            api_key="lk-key",
            api_secret=_LK_SECRET,
            region_restrictions="eu",
        )
    )

    model = _inference_model(
        region_restrictions="eu", extra_kwargs={"delegation_recovery": {"detector": detector}}
    )

    assert model._opts.delegation_recovery["detector"] is detector
    assert model._owned_detector is None


@pytest.mark.usefixtures("_no_provider_env")
@pytest.mark.real_time
async def test_inference_connects_to_the_gateway_with_a_livekit_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gateway picks the deployment from ?model= and authenticates a LiveKit JWT."""
    tokens = iter(["token-one", "token-two"])
    monkeypatch.setattr(
        inference_gpt_live, "create_access_token", lambda key, secret: f"{next(tokens)}:{key}"
    )
    async with _live_server() as (base, seen):
        model = _inference_model(base_url=f"{base}/v1", provider="openai", region_restrictions="eu")
        assert model.provider == "livekit"
        await _connect(model, seen)

    assert seen.path == "/v1/live/sessions"
    assert parse_qs(seen.query) == {"model": ["openai/gpt-live-1"]}
    assert seen.headers["Authorization"] == "Bearer token-one:lk-key"
    assert seen.headers["X-LiveKit-Inference-Provider"] == "openai"
    assert seen.headers["X-LiveKit-Deployment-Tags"] == "eu"
    assert "OpenAI-Service-Tier" not in seen.headers
    assert seen.start["session"]["model"] == "openai/gpt-live-1"
    assert seen.start["session"]["delegation"]["responses"]["model"] == "gpt-5.6-luna"

    # a reconnect signs a fresh token rather than replaying one that may have expired
    _connect_hook(monkeypatch)
    session = model.session()
    try:
        _, headers = session._create_ws_url_and_headers()
        assert headers["Authorization"] == "Bearer token-two:lk-key"
    finally:
        await session.aclose()


async def test_failed_handshake_explains_exhausted_credits(
    quota_http_session: SimpleNamespace,
) -> None:
    model = _inference_model(
        http_session=quota_http_session,
        conn_options=APIConnectOptions(max_retry=0, timeout=1.0),
    )
    session = model.session()
    errors: asyncio.Queue[llm.RealtimeModelError] = asyncio.Queue()
    session.on("error", errors.put_nowait)
    try:
        event = await asyncio.wait_for(errors.get(), timeout=1.0)
        assert isinstance(event.error, APIStatusError)
        assert "Credit quota exhausted." in event.error.message
        assert event.error.status_code == 429
        assert event.error.retryable is False
        assert event.error.request_id == "quota-test-request"
        assert event.error.body == {"category": "MaxGatewayCredits"}
    finally:
        with contextlib.suppress(APIError):
            await session.aclose()
        await model.aclose()


async def test_inference_refuses_hosted_tools_the_gateway_cannot_meter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect_hook(monkeypatch)
    model = _inference_model()
    session = model.session()
    try:
        with pytest.raises(llm.RealtimeError, match="hosted tools"):
            await session._update_session(
                instructions="Be concise.", tools=[_get_weather, WebSearch()]
            )
    finally:
        await session.aclose()
        await model.aclose()


def test_inference_accepts_only_the_default_delegation_tier() -> None:
    _inference_model(extra_kwargs={"responses_options": {}})
    _inference_model(extra_kwargs={"responses_options": {"service_tier": "default"}})  # type: ignore[typeddict-unknown-key]

    with pytest.raises(ValueError, match="default tier"):
        _inference_model(extra_kwargs={"responses_options": {"service_tier": "priority"}})  # type: ignore[typeddict-unknown-key]


@pytest.mark.usefixtures("_no_provider_env")
@pytest.mark.real_time
async def test_inference_takes_gpt_live_options_through_extra_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _live_server() as (base, seen):
        model = _inference_model(
            base_url=f"{base}/v1",
            voice="cedar",
            extra_kwargs={
                "delegation": "responses",
                "responses_options": {"model": "gpt-4.1-mini", "instructions": "Be brief."},
            },
        )
        await _connect(model, seen)

    assert seen.start["session"]["audio"]["output"]["voice"] == "cedar"
    assert seen.start["session"]["delegation"]["responses"]["model"] == "gpt-4.1-mini"
    assert seen.start["session"]["delegation"]["responses"]["instructions"] == "Be brief."


def test_inference_defaults_voice_and_delegation() -> None:
    model = _inference_model()
    assert model._opts.voice == gpt_live_model.DEFAULT_VOICE
    assert model._opts.delegation == "responses"

    assert _inference_model(extra_kwargs={"delegation": "client"})._opts.delegation == "client"


def test_inference_rejects_unknown_extra_kwargs() -> None:
    with pytest.raises(ValueError, match="service_tier"):
        _inference_model(extra_kwargs={"service_tier": "priority"})  # type: ignore[typeddict-unknown-key]


@pytest.mark.parametrize(
    "code",
    [
        "invalid_model",
        "unsupported_server_tool",
        "unsupported_delegated_model",
        "invalid_triggers",
        "decisions_not_enabled",
        "decisions_not_available",
        "forbidden",
    ],
)
async def test_inference_does_not_retry_a_session_the_gateway_refused(
    monkeypatch: pytest.MonkeyPatch, code: str
) -> None:
    _connect_hook(monkeypatch)
    model = _inference_model()
    session = model.session()
    try:
        refusal = gpt_live_model.types.ErrorBody(type="invalid_request_error", code=code)
        assert session._is_fatal_error(refusal)
        assert not session._is_fatal_error(
            gpt_live_model.types.ErrorBody(type="server_error", code="server_error")
        )
        # the per-minute decisions budget refills, so a reconnect can succeed
        assert not session._is_fatal_error(
            gpt_live_model.types.ErrorBody(
                type="invalid_request_error", code="decisions_rate_limited"
            )
        )
    finally:
        await session.aclose()
        await model.aclose()


def test_inference_realtime_model_points_gpt_live_at_duplex_model() -> None:
    with pytest.raises(ValueError, match="inference.DuplexModel"):
        inference.RealtimeModel("openai/gpt-live-1", api_key="lk-key", api_secret=_LK_SECRET)


@pytest.mark.parametrize("hosted", [False, True])
async def test_decisions_delegation_and_manual_evaluation(
    monkeypatch: pytest.MonkeyPatch, hosted: bool
) -> None:
    ws = _connect_hook(monkeypatch)
    options = {
        "model": "gpt-6-luna",
        "questions": [
            {
                "type": "choice",
                "name": "mood",
                "instructions": "Mood?",
                "choices": [{"value": "happy"}, {"value": "sad"}],
            }
        ],
    }
    model = (
        _inference_model(extra_kwargs={"delegation": "decisions", "decisions_options": options})
        if hosted
        else GPTLiveModel(api_key="sk-test", delegation="decisions", decisions_options=options)
    )
    session = model.session()
    events = []
    session.on("decision_event", events.append)
    try:
        await session._update_session(
            instructions="Listen.", chat_ctx=llm.ChatContext.empty(), tools=[]
        )
        await session._session_started_fut
        event_id = session.create_decision()
        await asyncio.sleep(0.1)
        assert ws.sent[0]["session"]["delegation"] == {"type": "decisions", "decisions": options}
        assert {"type": "decision.create", "event_id": event_id} in ws.sent
        payload = {
            "type": "decision.completed",
            "decision": {
                "model": "gpt-6-luna",
                "answers": [{"name": "mood", "value": "happy"}],
                "usage": {"input_tokens": 10},
            },
        }
        session._handle_event({"type": "decision.event", "event_id": "result-1", "event": payload})
        assert events[0].event_id == "result-1"
        assert events[0].event == payload
        with pytest.raises(llm.RealtimeError, match="no tool channel"):
            await session._update_tools([_get_weather])
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.parametrize("azure", [False, True])
async def test_delegate_starts_backend_work_the_service_reports(
    monkeypatch: pytest.MonkeyPatch, azure: bool
) -> None:
    ws = _connect_hook(monkeypatch)
    model = (
        GPTLiveModel.with_azure(
            azure_deployment="gpt-live-1",
            azure_endpoint="https://x.openai.azure.com",
            api_key="k",
            responses_options={"model": "gpt-6.1-terra"},
        )
        if azure
        else GPTLiveModel(api_key="sk-test")
    )
    session = model.session()
    created: list[GPTLiveDelegation] = []
    session.on("delegation_created", created.append)

    def delegation_created(client_event_id: str | None) -> None:
        session._handle_event(
            {
                "type": "session.delegation.created",
                "delegation": {"id": f"d{len(created)}", "target": "responses"},
                "client_event_id": client_event_id,
            }
        )

    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session.delegate("Cancel the caller's 3pm appointment.")
        await asyncio.sleep(0.05)
        note, create = ws.sent[-2:]
        assert note["type"] == "response.item.create"
        assert note["item"]["role"] == "developer"
        assert create["type"] == "response.create"
        assert session.background_work_running
        # an id-less delegation is the model's own, except on Azure, which never echoes the id
        delegation_created(None)
        assert session.background_work_running is not azure
        if not azure:
            delegation_created(create["event_id"])
            assert not session.background_work_running
        assert [d.source for d in created] == (["model"] if azure else ["model", "manual"])
    finally:
        await session.aclose()
        await model.aclose()


async def test_the_final_transcript_says_whether_the_turn_was_delegated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect_hook(monkeypatch)
    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    finals: list[bool | None] = []
    session.on(
        "input_audio_transcription_completed",
        lambda ev: ev.is_final and finals.append(ev.delegated),
    )

    def turn(start_ms: int, *, delegation: str | None = None) -> None:
        session._handle_event(_transcript("user", " Cancel it.", start_ms))
        if delegation is not None:
            session._handle_event(
                {"type": "session.delegation.created", "delegation": {"id": delegation}}
            )
        _quiet(session, gpt_live_model._FALLBACK_SILENCE_MS)

    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        turn(1000, delegation="d1")
        turn(5000)
        # work running when the turn begins covers it: the model starts nothing for it
        session._handle_event(_response_event("d1", {"type": "response.created"}))
        turn(9000)
        assert finals == [True, False, True]
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.parametrize("delegation", ["client", "responses"])
@pytest.mark.parametrize("hosted", [False, True])
async def test_decisions_triggers_do_not_enable_manual_evaluation(
    monkeypatch: pytest.MonkeyPatch, delegation: str, hosted: bool
) -> None:
    ws = _connect_hook(monkeypatch)
    triggers = [
        {
            "type": "decisions",
            "event_type": "session.output_transcript.delta",
            "decisions": {
                "questions": [
                    {
                        "name": "mood",
                        "type": "choice",
                        "instructions": "Mood?",
                        "choices": [{"value": "happy"}],
                    }
                ]
            },
        }
    ]
    model = (
        _inference_model(extra_kwargs={"delegation": delegation, "triggers": triggers})
        if hosted
        else GPTLiveModel(api_key="sk-test", delegation=delegation, triggers=triggers)
    )
    session = model.session()
    try:
        await session._update_session(
            instructions="Listen.", chat_ctx=llm.ChatContext.empty(), tools=[]
        )
        await session._session_started_fut
        assert ws.sent[0]["session"]["triggers"] == triggers
        assert ws.sent[0]["session"]["delegation"]["type"] == delegation
        with pytest.raises(ValueError, match="Decisions delegation"):
            session.create_decision()
        await asyncio.sleep(0.1)
        assert not any(event["type"] == "decision.create" for event in ws.sent)
    finally:
        await session.aclose()
        await model.aclose()


async def test_delegate_is_refused_while_a_request_waits_or_a_function_call_is_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect_hook(monkeypatch)
    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session._handle_event(_response_event("d1", {"type": "response.created"}))
        # running backend work is no obstacle: the service queues the delegation behind it
        session.delegate()
        with pytest.raises(llm.RealtimeError):
            session.delegate()
        # a delegation answering another request leaves this one waiting
        session._handle_event(
            {
                "type": "session.delegation.created",
                "delegation": {"id": "d0", "target": "responses"},
                "client_event_id": "other",
            }
        )
        with pytest.raises(llm.RealtimeError):
            session.delegate()
        session._handle_event(
            {
                "type": "session.delegation.created",
                "delegation": {"id": "d2", "target": "responses"},
            }
        )
        session._handle_event(_response_event("d1", _function_call_done("call_1")))
        with pytest.raises(llm.RealtimeError):
            session.delegate()
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.parametrize("value", [False, True, {}])
def test_delegation_recovery_is_off_only_when_false_and_gets_the_default_detector(
    value: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVEKIT_API_KEY", "k")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "s" * 32)
    model = GPTLiveModel(api_key="sk-test", delegation_recovery=value)  # type: ignore[arg-type]
    opts = model._opts.delegation_recovery
    if value is False:
        assert opts is None
    else:
        assert opts is not None and isinstance(opts["detector"], llm.DelegationDetector)


def test_delegation_recovery_is_refused_under_decisions() -> None:
    with pytest.raises(ValueError, match="delegation_recovery"):
        GPTLiveModel(
            api_key="sk-test",
            delegation="decisions",
            decisions_options={"model": "gpt-6-luna"},
            delegation_recovery={},
        )


def test_decisions_delegation_requires_configuration() -> None:
    with pytest.raises(ValueError, match="decisions_options"):
        GPTLiveModel(api_key="sk-test", delegation="decisions")
    with pytest.raises(ValueError, match="decisions_options"):
        GPTLiveModel(api_key="sk-test", decisions_options={"model": "gpt-6-luna"})


async def test_a_client_delegate_is_answered_like_the_models_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _connect_hook(monkeypatch)
    model = GPTLiveModel(api_key="sk-test", delegation="client")
    session = model.session()
    created: list[GPTLiveDelegation] = []
    session.on("delegation_created", created.append)
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        session.delegate()
        assert [(d.source, d.mode) for d in created] == [("manual", "client")]
        session.append_commentary("It is cancelled.", delegation_id=created[0].id)
        await asyncio.sleep(0.05)
        # the service never issued the id, so the answer goes without one
        assert ws.sent[-1]["type"] == "session.commentary.append"
        assert ws.sent[-1].get("delegation_id") is None
    finally:
        await session.aclose()
        await model.aclose()


def _record_responses(session: GPTLiveSession) -> list[tuple[Any, ...]]:
    """Each backend response the engine reports, and whether it is its delegation's last."""
    record: list[tuple[Any, ...]] = []
    session.on(
        "_delegated_response", lambda r: record.append((r.response_id, r.text, r.error, r.final))
    )
    return record


async def _answer(session: GPTLiveSession, call_id: str) -> None:
    await session._append_items(
        [
            llm.FunctionCallOutput(
                call_id=call_id, name="_get_weather", output="rainy", is_error=False
            )
        ]
    )
    await asyncio.sleep(0.05)


_CREATED = {"type": "response.created", "response": {}}


async def test_a_delegation_is_done_once_its_answer_needs_no_continuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A response that calls a tool leaves the delegation open until a later one answers."""
    _connect_hook(monkeypatch)
    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    record = _record_responses(session)
    try:
        await session._update_session(tools=[_get_weather])
        await asyncio.sleep(0.05)
        for event in (_CREATED, _function_call_done("call_1"), _completed("resp_1")):
            session._handle_event(_response_event("item_d1", event))
        await _answer(session, "call_1")
        for event in (
            _CREATED,
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "message",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "It is rainy."}],
                },
            },
            _completed("resp_2"),
        ):
            session._handle_event(_response_event("item_d1", event))
    finally:
        await session.aclose()
        await model.aclose()

    assert record == [("resp_1", "", None, False), ("resp_2", "It is rainy.", None, True)]


async def test_a_failed_response_ends_its_delegation_unless_it_is_continued(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An output sent while a response ran still continues the chain after that response fails."""
    ws = _connect_hook(monkeypatch)
    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    record = _record_responses(session)
    failed = {"type": "response.failed", "response": {"error": {"code": "server_error"}}}
    try:
        await session._update_session(tools=[_get_weather])
        await asyncio.sleep(0.05)
        for event in (_CREATED, _function_call_done("call_1")):
            session._handle_event(_response_event("item_d1", event))
        await _answer(session, "call_1")
        session._handle_event(_response_event("item_d1", failed))
        await asyncio.sleep(0.05)
        assert ws.sent[-1]["type"] == "response.create"
        assert record == [(None, "", "server_error", False)]

        for event in (_CREATED, failed):
            session._handle_event(_response_event("item_d1", event))
    finally:
        await session.aclose()
        await model.aclose()

    assert record[1:] == [(None, "", "server_error", True)]


@pytest.fixture
def span_exporter() -> Iterator[InMemorySpanExporter]:
    original_provider = tracer._tracer_provider
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    set_tracer_provider(provider)
    try:
        yield exporter
    finally:
        set_tracer_provider(original_provider)
        provider.shutdown()


@pytest.mark.no_concurrent
async def test_a_delegation_and_the_session_usage_reach_the_trace(
    monkeypatch: pytest.MonkeyPatch, span_exporter: InMemorySpanExporter
) -> None:
    """The backend's requests nest in their delegation's span, which ends with its final response
    or with the session; the voice model's seconds, which no turn owns, are in the session usage at close."""
    ws = _connect_hook(monkeypatch)
    async with AgentSession(llm=GPTLiveModel(api_key="sk-test"), aec_warmup_duration=None) as s:
        await s.start(Agent(instructions="Be concise."))
        for _ in range(100):
            if ws.session is not None and ws.session.session_id == "live_test":
                break
            await asyncio.sleep(0.01)
        live = ws.session
        assert live is not None
        for event in (
            {"type": "session.usage.updated", "usage": {"seconds": 14.0}},
            {
                "type": "session.delegation.created",
                "offset_ms": 1000,
                "delegation": {"id": "item_d1", "type": "delegation", "target": "responses"},
            },
            _response_event("item_d1", {"type": "response.created", "response": {}}),
            _response_event("item_d1", _completed("resp_1")),
            _response_event("item_d2", {"type": "response.created", "response": {}}),
        ):
            live._handle_event(event)

    spans = span_exporter.get_finished_spans()
    (session_span,) = [s for s in spans if s.name == "agent_session"]
    (close_span,) = [s for s in spans if s.name == "session_close"]
    delegation, cut_off = [s for s in spans if s.name == "delegation"]
    request, _ = [s for s in spans if s.name == "llm_request"]
    assert delegation.parent and session_span.context
    assert delegation.parent.span_id == session_span.context.span_id
    assert request.parent and delegation.context
    assert request.parent.span_id == delegation.context.span_id
    assert delegation.attributes[trace_types.ATTR_DELEGATION_ID] == "item_d1"
    # a delegation still running when the session closes ends with it
    assert cut_off.attributes[trace_types.ATTR_DELEGATION_ID] == "item_d2"
    assert cut_off.attributes[trace_types.ATTR_ERROR_TYPE] == "session_closed"
    assert request.attributes[trace_types.ATTR_GEN_AI_RESPONSE_ID] == "resp_1"
    assert request.attributes[trace_types.ATTR_GEN_AI_USAGE_INPUT_TOKENS] == 376

    usage = {
        u["model"]: u
        for u in json.loads(str(close_span.attributes[trace_types.ATTR_SESSION_USAGE]))
    }
    assert usage["gpt-live-1"]["session_duration"] == 14.0
    assert usage["gpt-5.6-sol"]["input_tokens"] == 376
    assert_trace_well_formed(spans)


@pytest.mark.no_concurrent
async def test_a_delegation_keeps_its_span_across_a_handoff_that_reuses_the_session(
    monkeypatch: pytest.MonkeyPatch, span_exporter: InMemorySpanExporter
) -> None:
    """The next agent takes over the realtime session and, with it, the delegations it runs."""
    ws = _connect_hook(monkeypatch)
    async with AgentSession(llm=GPTLiveModel(api_key="sk-test"), aec_warmup_duration=None) as s:
        await s.start(Agent(instructions="Be concise."))
        for _ in range(100):
            if ws.session is not None and ws.session.session_id == "live_test":
                break
            await asyncio.sleep(0.01)
        live = ws.session
        assert live is not None
        # a superseded response is reported without ending its delegation
        for _ in range(2):
            live._handle_event(_response_event("item_d1", _CREATED))

        s.update_agent(Agent(instructions="Be concise."))
        assert s._update_activity_atask is not None
        await s._update_activity_atask
        assert ws.session is live

    spans = span_exporter.get_finished_spans()
    (delegation,) = [s for s in spans if s.name == "delegation"]
    requests = [s for s in spans if s.name == "llm_request"]
    assert [r.attributes[trace_types.ATTR_ERROR_TYPE] for r in requests] == [
        "superseded",
        "session_closed",
    ]
    assert all(r.parent and r.parent.span_id == delegation.context.span_id for r in requests)
    assert delegation.attributes[trace_types.ATTR_ERROR_TYPE] == "session_closed"
    assert_trace_well_formed(spans)


# the WebRTC transport


class _FakeDataChannel:
    def __init__(self, label: str) -> None:
        self.label = label
        self.readyState = "connecting"
        self.sent: list[dict[str, Any]] = []
        self.handlers: dict[str, Callable[..., None]] = {}

    def on(self, event: str, handler: Callable[..., None]) -> None:
        self.handlers[event] = handler

    def open(self) -> None:
        self.readyState = "open"
        if (handler := self.handlers.get("open")) is not None:
            handler()

    def send(self, data: str) -> None:
        self.sent.append(json.loads(data))

    def emit(self, event: dict[str, Any]) -> None:
        self.handlers["message"](json.dumps(event))


class _FakePeerConnection:
    """A peer connection that negotiates nothing.

    Given the answer, the channel opens and the service acknowledges; ``outcome`` stops it short
    of that.
    """

    def __init__(self, configuration: Any = None, outcome: str = "started") -> None:
        self.configuration = configuration
        self.outcome = outcome
        self.connectionState = "new"
        self.channel: _FakeDataChannel | None = None
        self.tracks: list[Any] = []
        self.localDescription: Any = None
        self.remoteDescription: Any = None
        self.handlers: dict[str, Callable[..., None]] = {}
        self.closed = False

    def createDataChannel(self, label: str) -> _FakeDataChannel:
        self.channel = _FakeDataChannel(label)
        return self.channel

    def on(self, event: str, handler: Callable[..., None]) -> None:
        self.handlers[event] = handler

    def addTrack(self, track: Any) -> None:
        self.tracks.append(track)

    async def createOffer(self) -> SimpleNamespace:
        return SimpleNamespace(sdp="offer-sdp", type="offer")

    async def setLocalDescription(self, description: Any) -> None:
        self.localDescription = description

    async def setRemoteDescription(self, description: Any) -> None:
        self.remoteDescription = description
        assert self.channel is not None
        if self.outcome == "failed":
            self.connectionState = "failed"
            self.handlers["connectionstatechange"]()
        elif self.outcome != "stalled":
            self.channel.open()
            if self.outcome == "started":
                self.channel.emit({"type": "session.started", "session": {"id": "live_test"}})

    async def close(self) -> None:
        # tearing a peer down takes a few trips round the loop
        await asyncio.sleep(0.01)
        self.closed = True


class _FakeHTTPResponse:
    def __init__(self, status: int, body: Any, delay: float) -> None:
        self.status = status
        self.headers = {"x-request-id": "req_test"}
        self._body = body
        self._delay = delay

    async def __aenter__(self) -> _FakeHTTPResponse:
        await asyncio.sleep(self._delay)
        return self

    async def __aexit__(self, *args: object) -> None:
        pass

    async def json(self) -> Any:
        return self._body


class _FakeHTTP:
    def __init__(self) -> None:
        self.status = 201
        self.failures: list[int] = []
        """Statuses answered first, one request each, before ``status``."""
        self.body: Any = {
            "session": {"id": "live_test"},
            "transport": {"type": "webrtc", "sdp": "answer-sdp"},
        }
        self.requests: list[dict[str, Any]] = []
        self.delay = 0.0
        """Seconds the service takes to answer."""

    def post(self, url: str, **kwargs: Any) -> _FakeHTTPResponse:
        self.requests.append({"url": url, **kwargs})
        status = self.failures.pop(0) if self.failures else self.status
        return _FakeHTTPResponse(status, self.body, self.delay)


@dataclass
class _WebRTC:
    http: _FakeHTTP
    peers: list[_FakePeerConnection] = field(default_factory=list)
    outcomes: list[str] = field(default_factory=list)
    """How the next peers end up, one each, before the rest start normally."""

    @property
    def peer(self) -> _FakePeerConnection:
        return self.peers[-1]

    @property
    def channel(self) -> _FakeDataChannel:
        assert self.peer.channel is not None
        return self.peer.channel


@pytest.fixture
def webrtc(monkeypatch: pytest.MonkeyPatch) -> _WebRTC:
    """Replace the peer connection and the HTTP session, so nothing can reach the network."""
    from livekit.agents.llm._realtime import gpt_live_webrtc

    fake = _WebRTC(http=_FakeHTTP())

    def _peer_connection(configuration: Any = None) -> _FakePeerConnection:
        outcome = fake.outcomes.pop(0) if fake.outcomes else "started"
        fake.peers.append(_FakePeerConnection(configuration, outcome))
        return fake.peer

    monkeypatch.setattr(gpt_live_webrtc, "RTCPeerConnection", _peer_connection)
    monkeypatch.setattr(GPTLiveModel, "_ensure_http_session", lambda self: fake.http)
    return fake


def test_standby_needs_the_webrtc_transport_and_a_wake_policy() -> None:
    with pytest.raises(ValueError, match="wake_policy requires transport='webrtc'"):
        GPTLiveModel(api_key="sk-test", wake_policy={"type": "speech"})
    with pytest.raises(ValueError, match="idle_timeout requires wake_policy"):
        GPTLiveModel(api_key="sk-test", transport="webrtc", idle_timeout=30)
    for seconds in (4, 61):
        with pytest.raises(ValueError, match="between 5 and 60 seconds"):
            GPTLiveModel(
                api_key="sk-test",
                transport="webrtc",
                wake_policy={"type": "speech"},
                idle_timeout=seconds,
            )


def test_azure_refuses_the_webrtc_transport() -> None:
    with pytest.raises(ValueError, match="not supported on Azure"):
        GPTLiveModel(
            azure_deployment="gpt-live-1",
            api_key="azure-key",
            base_url="https://resource.openai.azure.com",
            responses_options={"model": "backend"},
            transport="webrtc",
        )


async def test_a_webrtc_session_is_created_by_a_request_carrying_the_offer(
    webrtc: _WebRTC,
) -> None:
    model = GPTLiveModel(
        api_key="sk-test",
        transport="webrtc",
        service_tier="priority",
        wake_policy={"type": "speech", "vad_threshold": 0.6},
        idle_timeout=30,
    )
    session = model.session()
    acquired: list[RealtimeModelMetrics] = []
    session.on("metrics_collected", acquired.append)
    try:
        await session._update_session(instructions="Be concise.", chat_ctx=_chat_ctx())
        await asyncio.sleep(0.1)

        (request,) = webrtc.http.requests
        assert request["url"] == "https://api.openai.com/v1/live/sessions"
        assert request["headers"]["Authorization"] == "Bearer sk-test"
        assert request["headers"]["OpenAI-Service-Tier"] == "priority"
        assert request["json"]["transport"] == {"type": "webrtc", "sdp": "offer-sdp"}
        config = request["json"]["session"]
        assert config["model"] == "gpt-live-1"
        assert config["instructions"] == "Be concise."
        # the media transport negotiates the format, so the session does not name one
        assert config["audio"] == {"output": {"voice": "marin"}}
        assert config["wake_policy"] == {"type": "speech", "vad_threshold": 0.6}
        assert config["idle_timeout_s"] == 30
        assert config["input"][0]["content"] == [{"type": "input_text", "text": "a prior turn"}]

        peer = webrtc.peer
        assert peer.configuration.iceServers == []
        assert webrtc.channel.label == "oai-events"
        assert len(peer.tracks) == 1
        assert (peer.remoteDescription.type, peer.remoteDescription.sdp) == ("answer", "answer-sdp")
        # the request started the session; no session.start follows it on the channel
        assert webrtc.channel.sent == []
        assert session.session_id == "live_test"
        assert len(acquired) == 1
    finally:
        await session.aclose()
        await model.aclose()
    assert webrtc.channel.sent == [{"type": "session.close"}]
    assert webrtc.peer.closed


async def test_a_websocket_session_sends_no_standby_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _connect_hook(monkeypatch)
    model = GPTLiveModel(api_key="sk-test")
    session = model.session()
    try:
        await session._update_session()
        await asyncio.sleep(0.1)
        assert ws.sent[0]["session"].keys() == {"model", "audio", "delegation"}
    finally:
        await session.aclose()
        await model.aclose()


async def test_webrtc_commands_go_on_the_data_channel_and_audio_on_the_track(
    webrtc: _WebRTC,
) -> None:
    model = GPTLiveModel(api_key="sk-test", transport="webrtc")
    session = model.session()
    try:
        await session._update_session()
        await asyncio.sleep(0.1)

        session.mute_input()
        samples = np.arange(1, 481, dtype=np.int16)
        session.push_audio(
            rtc.AudioFrame(
                data=samples.tobytes(), sample_rate=24000, num_channels=1, samples_per_channel=480
            )
        )
        await asyncio.sleep(0.01)

        assert [e["type"] for e in webrtc.channel.sent] == ["session.input_audio.mute"]
        frame = await webrtc.peer.tracks[0].recv()
        assert (frame.sample_rate, frame.samples, frame.layout.name) == (24000, 480, "stereo")
        # both channels carry the caller, sample for sample
        assert np.array_equal(frame.to_ndarray().reshape(-1, 2), np.column_stack([samples] * 2))
    finally:
        await session.aclose()
        await model.aclose()


async def test_a_webrtc_input_track_keeps_real_time() -> None:
    """A track plays out a frame per frame duration: silence when starved, the newest when behind."""
    from livekit.agents.llm._realtime.gpt_live_webrtc import _InputTrack

    track = _InputTrack()
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    first, second = await track.recv(), await track.recv()
    assert not first.to_ndarray().any()
    assert (first.pts, second.pts) == (0, 480)
    assert loop.time() - t0 == pytest.approx(0.02)

    # a second of audio at once: only the newest 200 ms is still worth sending
    track.push(np.arange(24000, dtype=np.int16).tobytes())
    newest = await track.recv()
    assert newest.to_ndarray()[0, 0] == np.int16(24000 - 10 * 480)


class _FakeRemoteTrack:
    """A remote audio track that delivers its frames, then nothing more until it ends."""

    kind = "audio"

    def __init__(self, frames: list[Any]) -> None:
        self._frames = frames
        self.ended = asyncio.Event()

    async def recv(self) -> Any:
        if self._frames:
            return self._frames.pop(0)
        await self.ended.wait()
        from aiortc.mediastreams import MediaStreamError

        raise MediaStreamError


def _opus_frame(level: int) -> Any:
    """20 ms as an Opus decoder hands it over: 48 kHz stereo."""
    import av

    frame = av.AudioFrame(format="s16", layout="stereo", samples=960)
    frame.planes[0].update(np.full(960 * 2, level, dtype=np.int16).tobytes())
    frame.sample_rate = 48000
    return frame


async def test_webrtc_output_audio_joins_the_stream_at_the_sessions_rate(
    webrtc: _WebRTC,
) -> None:
    model = GPTLiveModel(api_key="sk-test", transport="webrtc")
    session = model.session()
    try:
        await session._update_session()
        await asyncio.sleep(0.1)

        track = _FakeRemoteTrack([_opus_frame(1000) for _ in range(5)])
        webrtc.peer.handlers["track"](track)
        await asyncio.sleep(0.01)
        track.ended.set()
        await asyncio.sleep(0)
        session._audio_ch.close()
        frames = [f.frame async for f in session.audio_stream]

        assert all(f.sample_rate == 24000 and f.num_channels == 1 for f in frames)
        assert sum(f.duration for f in frames) == pytest.approx(0.1, abs=0.01)
        # the tail still inside the resampler is all that is short of the level sent
        assert int(np.frombuffer(frames[0].data, dtype=np.int16).max()) == 1000
    finally:
        await session.aclose()
        await model.aclose()


async def test_a_webrtc_reply_reaches_the_framework_and_ends_when_its_audio_stops(
    webrtc: _WebRTC,
) -> None:
    """A track may stop sending when the model is quiet; the adapter reads that as its silence."""
    model = GPTLiveModel(api_key="sk-test", transport="webrtc")
    adapted = llm.DuplexRealtimeAdapter(model).session()
    generations: list[llm.GenerationCreatedEvent] = []
    errors: list[llm.RealtimeModelError] = []
    adapted.on("generation_created", generations.append)
    adapted.on("error", errors.append)
    try:
        await adapted._update_session()
        await asyncio.sleep(0.1)

        webrtc.channel.emit(_transcript("assistant", "What is your order number?", 0))
        track = _FakeRemoteTrack([_opus_frame(8000) for _ in range(25)])
        webrtc.peer.handlers["track"](track)
        await asyncio.sleep(0.05)

        assert len(generations) == 1
        message = await anext(generations[0].message_stream.__aiter__())
        heard = [frame async for frame in message.audio_stream]
        assert sum(frame.duration for frame in heard) == pytest.approx(0.5, abs=0.02)
        assert "".join([text async for text in message.text_stream]) == "What is your order number?"
        assert not errors
    finally:
        await adapted.aclose()
        await model.aclose()


async def test_a_refused_webrtc_session_is_not_retried_and_keeps_the_response_private(
    webrtc: _WebRTC, caplog: pytest.LogCaptureFixture
) -> None:
    private = "private-instructions-in-the-refusal"
    webrtc.http.status = 401
    webrtc.http.body = {"error": {"message": private}}
    model = GPTLiveModel(
        api_key="sk-test",
        transport="webrtc",
        conn_options=APIConnectOptions(max_retry=3, retry_interval=0),
    )
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    try:
        await session._update_session()
        with pytest.raises(APIStatusError) as refused:
            await asyncio.wait_for(asyncio.shield(session._main_atask), timeout=1)
        assert refused.value.status_code == 401
        assert refused.value.request_id == "req_test"
        assert len(webrtc.http.requests) == 1
        assert len(errors) == 1 and not errors[0].recoverable
        assert private not in repr(errors[0].error)
        assert private not in caplog.text
        # no session was started, so its configuration is still open to change
        await session._update_instructions("Be brief.")
    finally:
        with contextlib.suppress(APIError):
            await session.aclose()
        await model.aclose()


@pytest.mark.parametrize("outcome", ["stalled", "failed"])
async def test_a_webrtc_connection_that_does_not_open_is_retried(
    webrtc: _WebRTC, outcome: str
) -> None:
    """Opening covers the peer connection too: an answer is not yet a channel to talk on."""
    webrtc.outcomes = [outcome]
    model = GPTLiveModel(
        api_key="sk-test",
        transport="webrtc",
        conn_options=APIConnectOptions(max_retry=3, retry_interval=0, timeout=3),
    )
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    try:
        await session._update_session()
        await asyncio.sleep(0.05)
        assert len(webrtc.peers) == 1
        if outcome == "stalled":
            assert not errors, "gave up before the connection timeout"
        await asyncio.sleep(3.5)

        assert [peer.closed for peer in webrtc.peers] == [True, False]
        assert [error.recoverable for error in errors] == [True]
        assert isinstance(errors[0].error, APIConnectionError)
        assert session.session_id == "live_test"
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.parametrize("change", ["tools", "tool_choice", "developer_message", "user_message"])
async def test_a_change_made_while_a_webrtc_session_is_being_created_reaches_it(
    webrtc: _WebRTC, change: str
) -> None:
    """The request carries the configuration as it was; what changes after it is an update."""
    webrtc.http.delay = 0.05
    model = GPTLiveModel(api_key="sk-test", transport="webrtc")
    session = model.session()
    try:
        await session._update_session()
        await asyncio.sleep(0.01)
        assert len(webrtc.http.requests) == 1 and webrtc.peer.remoteDescription is None

        if change == "tools":
            await session._update_tools([_get_weather])
        elif change == "tool_choice":
            session._update_options(tool_choice="none")
        else:
            role = "developer" if change == "developer_message" else "user"
            await session._append_items(
                [llm.ChatMessage(role=role, content=["Speak French."], id="late")]  # type: ignore[arg-type]
            )
        await asyncio.sleep(0.2)

        (event,) = webrtc.channel.sent
        if change == "tools":
            assert event["type"] == "session.update"
            tools = event["session"]["delegation"]["responses"]["tools"]
            assert [tool["name"] for tool in tools] == ["_get_weather"]
        elif change == "tool_choice":
            assert event["type"] == "session.update"
            assert event["session"]["delegation"]["responses"]["tool_choice"] == "none"
        elif change == "developer_message":
            assert (event["type"], event["content"]) == (
                "session.instructions.append",
                "Speak French.",
            )
        else:
            assert (event["type"], event["content"]) == (
                "session.thinking.append",
                "user: Speak French.",
            )
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.parametrize("stage", ["being_created", "opening", "unacknowledged"])
async def test_closing_a_webrtc_session_before_it_starts_tears_the_peer_down_at_once(
    webrtc: _WebRTC, stage: str
) -> None:
    """However early the close comes, it does not wait for the connection, and leaves none."""
    webrtc.http.delay = 5.0 if stage == "being_created" else 0.0
    webrtc.outcomes = ["stalled" if stage == "opening" else "opened"]
    model = GPTLiveModel(api_key="sk-test", transport="webrtc")
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    loop = asyncio.get_running_loop()
    try:
        await session._update_session()
        await asyncio.sleep(0.01)
    finally:
        closing_at = loop.time()
        await session.aclose()
        await model.aclose()
    assert loop.time() - closing_at < 0.5, "the close waited for the connection to open"
    assert not errors
    assert [peer.closed for peer in webrtc.peers] == [True]
    assert len(webrtc.http.requests) == 1


def _input_texts(request: dict[str, Any]) -> list[str]:
    """The startup history a session-creating request carries."""
    return [
        part["text"]
        for item in request["json"]["session"].get("input") or []
        for part in item["content"]
    ]


@pytest.mark.parametrize("failure", ["refused", "never_opened"])
@pytest.mark.parametrize("change", ["tools", "tool_choice", "developer_message", "user_message"])
async def test_a_change_made_during_a_failed_webrtc_attempt_reaches_the_next_session_once(
    webrtc: _WebRTC, failure: str, change: str
) -> None:
    """The next request is composed from the state the change left, so nothing is sent after it."""
    if failure == "refused":
        webrtc.http.delay, webrtc.http.failures, failing_after = 0.05, [503], 0.05
    else:
        webrtc.outcomes, failing_after = ["stalled"], 1.0
    model = GPTLiveModel(
        api_key="sk-test",
        transport="webrtc",
        conn_options=APIConnectOptions(max_retry=3, retry_interval=0, timeout=1),
    )
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    try:
        await session._update_session()
        await asyncio.sleep(0.01)
        assert len(webrtc.http.requests) == 1 and not errors

        if change == "tools":
            await session._update_tools([_get_weather])
        elif change == "tool_choice":
            session._update_options(tool_choice="none")
        else:
            role = "developer" if change == "developer_message" else "user"
            await session._append_items(
                [llm.ChatMessage(role=role, content=["Speak French."], id="late")]  # type: ignore[arg-type]
            )
        await asyncio.sleep(failing_after + 0.02)
        assert len(errors) == 1 and len(webrtc.http.requests) == 1
        if change == "tool_choice":
            # put back once the attempt has failed: the setting of a session that never was
            # must not come back to override it
            session._update_options(tool_choice="auto")
        await asyncio.sleep(0.5)

        assert len(webrtc.http.requests) == 2 and session.session_id == "live_test"
        started = webrtc.http.requests[1]["json"]["session"]
        if change == "tools":
            tools = started["delegation"]["responses"]["tools"]
            assert [tool["name"] for tool in tools] == ["_get_weather"]
        elif change == "tool_choice":
            assert started["delegation"]["responses"]["tool_choice"] == "auto"
        else:
            assert _input_texts(webrtc.http.requests[1]) == ["Speak French."]
        assert webrtc.channel.sent == []
    finally:
        await session.aclose()
        await model.aclose()


async def test_a_command_given_during_a_failed_webrtc_attempt_still_reaches_the_next_session(
    webrtc: _WebRTC,
) -> None:
    """Only what the next request carries ends with a failed attempt; a command is still owed."""
    webrtc.http.delay, webrtc.http.failures = 0.05, [503]
    model = GPTLiveModel(
        api_key="sk-test",
        transport="webrtc",
        conn_options=APIConnectOptions(max_retry=3, retry_interval=0),
    )
    session = model.session()
    try:
        await session._update_session()
        await asyncio.sleep(0.01)
        session.mute_input()
        session.append_commentary("Greet the caller.")
        await asyncio.sleep(0.5)

        assert len(webrtc.http.requests) == 2
        sent = [(event["type"], event.get("content")) for event in webrtc.channel.sent]
        assert sent.count(("session.commentary.append", "Greet the caller.")) == 1
        assert ("session.input_audio.mute", None) in sent
    finally:
        await session.aclose()
        await model.aclose()


async def test_a_webrtc_session_being_created_cannot_delegate(webrtc: _WebRTC) -> None:
    """A delegation is asked of a session, and until one has started there is none to ask."""
    webrtc.http.delay = 0.05
    model = GPTLiveModel(api_key="sk-test", transport="webrtc")
    session = model.session()
    try:
        await session._update_session()
        await asyncio.sleep(0.01)
        with pytest.raises(llm.RealtimeError, match="before the session starts"):
            session.delegate()
        await asyncio.sleep(0.1)
        assert session.session_id == "live_test"
        session.delegate()
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.parametrize("change", ["tool_choice", "user_message"])
async def test_a_change_made_before_a_session_that_never_starts_reaches_the_next_one_once(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """On a websocket too: an update to a session that never acknowledged its start goes with it."""
    sockets = [_LifecycleWS(start=False), _LifecycleWS()]
    connections = iter(sockets)

    async def connect(self: GPTLiveSession) -> _LifecycleWS:
        return next(connections)

    monkeypatch.setattr(GPTLiveSession, "_create_ws_conn", connect)
    model = GPTLiveModel(
        api_key="sk-test", conn_options=APIConnectOptions(max_retry=3, retry_interval=0)
    )
    session = model.session()
    try:
        await session._update_session()
        await asyncio.sleep(0.01)
        assert [event["type"] for event in sockets[0].sent] == ["session.start"]
        with pytest.raises(llm.RealtimeError, match="before the session starts"):
            session.delegate()

        if change == "tool_choice":
            session._update_options(tool_choice="none")
        else:
            await session._append_items(
                [llm.ChatMessage(role="user", content=["Speak French."], id="late")]
            )
        await sockets[0].close()
        await asyncio.sleep(0.02)
        if change == "tool_choice":
            session._update_options(tool_choice="auto")
        await asyncio.sleep(0.5)

        start, *rest = sockets[1].sent
        assert start["type"] == "session.start"
        if change == "tool_choice":
            assert start["session"]["delegation"]["responses"]["tool_choice"] == "auto"
        else:
            assert _input_texts({"json": start}) == ["Speak French."]
        assert rest == []
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.parametrize("failed_requests", [0, 1])
async def test_a_tool_result_that_lands_during_a_webrtc_reconnect_is_context_for_the_new_session(
    webrtc: _WebRTC, failed_requests: int
) -> None:
    """The new session never issued the call, so it cannot take the result as an answer to it."""
    model = GPTLiveModel(
        api_key="sk-test",
        transport="webrtc",
        conn_options=APIConnectOptions(max_retry=3, retry_interval=0),
    )
    session = model.session()
    try:
        await session._update_session(tools=[_get_weather])
        await asyncio.sleep(0.1)
        session._handle_event(
            _response_event("item_d1", {"type": "response.created", "response": {"id": "resp_1"}})
        )
        session._handle_event(_response_event("item_d1", _function_call_done("call_1")))

        webrtc.http.delay = 0.2
        webrtc.http.failures = [503] * failed_requests
        webrtc.peer.connectionState = "failed"
        webrtc.peer.handlers["connectionstatechange"]()
        await asyncio.sleep(0.2)  # the first retry waits 0.1 s, so its request is now in flight
        assert len(webrtc.http.requests) == 2 and webrtc.peer.remoteDescription is None
        await session._append_items(
            [
                llm.FunctionCallOutput(
                    call_id="call_1", name="_get_weather", output="rainy", is_error=False
                )
            ]
        )
        await asyncio.sleep(0.7)

        assert session.session_id == "live_test"
        if failed_requests:
            # the request made after the result landed carries it, so it is not sent again
            carried = _input_texts(webrtc.http.requests[-1])
            assert carried.count("Tool _get_weather returned rainy") == 1
            assert webrtc.channel.sent == []
        else:
            (event,) = webrtc.channel.sent
            assert event["type"] == "session.thinking.append"
            assert "rainy" in event["content"]
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.parametrize("ending", ["connection_failed", "session_closed"])
async def test_a_webrtc_session_that_ends_is_replaced_by_a_new_one(
    webrtc: _WebRTC, ending: str
) -> None:
    """A failed peer connection is retried; an ended session leaves its connection to the client."""
    model = GPTLiveModel(
        api_key="sk-test",
        transport="webrtc",
        conn_options=APIConnectOptions(max_retry=3, retry_interval=0),
    )
    session = model.session()
    reconnected: list[Any] = []
    session.on("session_reconnected", reconnected.append)
    try:
        await session._update_session()
        await asyncio.sleep(0.1)
        first = webrtc.peer
        if ending == "connection_failed":
            first.connectionState = "failed"
            first.handlers["connectionstatechange"]()
        else:
            webrtc.channel.emit(
                {"type": "session.closed", "reason": "expired", "usage": {"seconds": 7200}}
            )
        await asyncio.sleep(0.3)  # the first retry waits 0.1 s

        assert first.closed
        assert len(webrtc.peers) == 2 and len(webrtc.http.requests) == 2
        assert len(reconnected) == 1
        assert session.session_id == "live_test"
    finally:
        await session.aclose()
        await model.aclose()


async def test_a_webrtc_reconnect_is_announced_once_however_many_requests_it_takes(
    webrtc: _WebRTC,
) -> None:
    """As on a websocket, a session is new once it is connected, not each time it is tried."""
    model = GPTLiveModel(
        api_key="sk-test",
        transport="webrtc",
        conn_options=APIConnectOptions(max_retry=3, retry_interval=0),
    )
    session = model.session()
    reconnected: list[Any] = []
    session.on("session_reconnected", reconnected.append)
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    try:
        await session._update_session()
        await asyncio.sleep(0.1)
        webrtc.http.failures = [503, 503]
        webrtc.peer.connectionState = "failed"
        webrtc.peer.handlers["connectionstatechange"]()
        await asyncio.sleep(0.5)

        assert len(webrtc.http.requests) == 4
        assert [error.recoverable for error in errors] == [True, True, True]
        assert len(reconnected) == 1
        assert [peer.closed for peer in webrtc.peers] == [True, True, True, False]
    finally:
        await session.aclose()
        await model.aclose()


async def test_standby_events_are_surfaced_and_change_nothing(webrtc: _WebRTC) -> None:
    model = GPTLiveModel(
        api_key="sk-test", transport="webrtc", wake_policy={"type": "speech"}, idle_timeout=5
    )
    session = model.session()
    seen: list[str] = []
    session.on("openai_server_event_received", lambda event: seen.append(event["type"]))
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    try:
        await session._update_session()
        await asyncio.sleep(0.1)
        webrtc.channel.emit({"type": "session.resumed", "event_id": "event_1"})
        webrtc.channel.emit({"type": "session.paused", "event_id": "event_2"})
        await asyncio.sleep(0.01)

        assert seen[-2:] == ["session.resumed", "session.paused"]
        assert not errors
        assert len(webrtc.peers) == 1
    finally:
        await session.aclose()
        await model.aclose()
