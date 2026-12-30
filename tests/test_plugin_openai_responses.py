from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import httpx2 as httpx
import pytest
from openai import AsyncOpenAI
from openai.types import Reasoning
from openai.types.responses import ResponseCreatedEvent, ResponseIncompleteEvent

from livekit import rtc
from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    function_tool,
    llm as agents_llm,
)
from livekit.agents.llm import _responses_engine as responses_engine
from livekit.plugins.openai import tools as openai_tools
from livekit.plugins.openai.responses.llm import (
    _WS_HEARTBEAT,
    LLM as ResponsesLLM,
    LLMStream,
    _ResponsesWebsocket,
)

pytestmark = pytest.mark.plugin("openai")

_get_files_client = ResponsesLLM._get_files_client


@pytest.fixture(autouse=True)
def fake_files(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The Files API the plugin uploads videos to; every upload gets file-abc123."""
    files = MagicMock()
    files.create = AsyncMock(return_value=MagicMock(id="file-abc123"))
    files.delete = AsyncMock()
    client = MagicMock(files=files)
    monkeypatch.setattr(ResponsesLLM, "_get_files_client", lambda self: client)
    return files


class _FakeWSMsg:
    def __init__(self, data: str) -> None:
        self.type = aiohttp.WSMsgType.TEXT
        self.data = data
        self.extra = None


class _RecordingWS:
    """Minimal aiohttp-websocket stand-in: records what was sent, then replays
    a single terminal frame so `generate_response` returns. When ``dead`` is set,
    send_str fails the way a socket closed while idle does (and ws.closed stays
    False, mirroring aiohttp)."""

    def __init__(self, reply: dict, *, dead: bool = False) -> None:
        self.sent: str | None = None
        self._reply = reply
        self._dead = dead
        self.closed = False
        self.receive_calls = 0

    async def send_str(self, data: str) -> None:
        if self._dead:
            raise ConnectionResetError("Cannot write to closing transport")
        self.sent = data

    async def receive(self, timeout: float | None = None) -> _FakeWSMsg:
        self.receive_calls += 1
        if self.receive_calls > 1:
            raise AssertionError("terminal response must not read another WebSocket frame")
        return _FakeWSMsg(json.dumps(self._reply))

    async def close(self) -> None:
        self.closed = True


def _make_transport() -> _ResponsesWebsocket:
    return _ResponsesWebsocket(api_key="test-key", timeout=1.0, model="gpt-4.1")


def _use_connections(transport: _ResponsesWebsocket, *conns: _RecordingWS) -> None:
    """Wire a connect callback that hands out ``conns`` in order (last one repeats)."""
    remaining = list(conns)

    async def _connect(_timeout: float) -> _RecordingWS:
        return remaining.pop(0) if len(remaining) > 1 else remaining[0]

    transport._pool._connect_cb = _connect  # type: ignore[assignment]


async def _capture_sent_payload(msg: dict) -> dict:
    """Run the real `_ResponsesWebsocket.generate_response` against a real
    ConnectionPool whose connect callback yields a recording websocket, and
    return the JSON that was actually put on the wire."""
    transport = _make_transport()
    rec = _RecordingWS({"type": "response.completed", "response": {"output": []}})
    _use_connections(transport, rec)
    async for _ in transport.generate_response(msg):
        pass
    assert rec.sent is not None
    return json.loads(rec.sent)


async def test_reasoning_object_serialized_without_null_fields() -> None:
    """The WS transport serializes request models itself (not via the openai
    SDK). It must drop unset/None fields, otherwise Optional fields default to
    an explicit `null` on the wire and the Responses API 400s — e.g. after
    openai-python added `Reasoning.mode` (default None), `Reasoning(effort=...)`
    began emitting `"mode": null`, rejected with 'expected one of standard or
    pro, but got null instead.' Regression guard for that class of bug."""
    payload = {
        "type": "response.create",
        "model": "gpt-5.4",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
        "reasoning": Reasoning(effort="none"),
    }

    sent = await _capture_sent_payload(payload)

    assert sent["reasoning"] == {"effort": "none"}
    # No serialized request model may carry an explicit null-valued key.
    assert None not in sent["reasoning"].values()


async def test_incomplete_response_is_a_terminal_websocket_event() -> None:
    """`response.incomplete` ends a request just like completed/failed/error.

    When the transport generator is fully consumed directly, it must yield the
    frame once, return without waiting for a second frame, and make the cleanly
    terminated socket available for reuse.
    """
    frame = {"type": "response.incomplete"}
    rec = _RecordingWS(frame)
    transport = _make_transport()
    _use_connections(transport, rec)

    events = [event async for event in transport.generate_response({"type": "response.create"})]

    assert events == [frame]
    assert rec.receive_calls == 1
    assert rec in transport._pool._available
    await transport.aclose()


def test_error_event_missing_sequence_number_parses_cleanly() -> None:
    """Top-level protocol error frames (e.g. a request-validation 400) don't
    carry `sequence_number`, which ResponseErrorEvent marks required. Parsing
    must not raise a pydantic ValidationError that masks the real API message —
    it should surface the message so it reaches the caller as an APIStatusError."""
    frame = {
        "type": "error",
        "message": "Invalid type for 'reasoning.mode': expected one of "
        "'standard' or 'pro', but got null instead.",
        "code": "invalid_type",
        "param": "reasoning.mode",
        "status": 400,
    }

    # `_parse_ws_event` does not read `self`; invoke it directly on the frame.
    parsed = LLMStream._parse_ws_event(object(), frame)  # type: ignore[arg-type]

    assert parsed is not None
    assert parsed.type == "error"
    assert parsed.message == frame["message"]
    assert parsed.param == "reasoning.mode"


async def test_stale_reused_ws_is_discarded_and_request_succeeds() -> None:
    """Regression for #6513: a pooled WebSocket that OpenAI (or an intermediary
    such as a NAT/proxy) closed while idle only fails on send when reused —
    aiohttp keeps ws.closed False until a read observes the close. The transport
    must discard the stale connection and reconnect in place, instead of raising
    a retryable error that costs a full outer LLM retry (with backoff) for every
    stale socket."""
    reply = {"type": "response.completed", "response": {"output": []}}
    fresh = _RecordingWS(reply)

    transport = _make_transport()
    _use_connections(transport, fresh)

    # two pooled connections dropped while idle: not expired, send fails, and
    # ws.closed is still False (so a `not ws.closed` validation would not help).
    stale = [_RecordingWS(reply, dead=True), _RecordingWS(reply, dead=True)]
    for ws in stale:
        transport._pool._connections[ws] = time.time()  # type: ignore[index]
        transport._pool._available.add(ws)  # type: ignore[arg-type]

    async for _ in transport.generate_response({"type": "response.create"}):
        pass

    assert all(s.sent is None for s in stale), "stale sockets must not carry the request"
    assert fresh.sent is not None, "request must be sent on a fresh connection"
    await transport.aclose()


async def test_fresh_ws_send_failure_is_raised() -> None:
    """A brand-new connection that fails to send is a genuine error and must be
    surfaced, not silently retried the way a stale reused connection is."""
    reply = {"type": "response.completed", "response": {"output": []}}
    dead_fresh = _RecordingWS(reply, dead=True)

    transport = _make_transport()
    _use_connections(transport, dead_fresh)

    with pytest.raises(APIConnectionError):
        async for _ in transport.generate_response({"type": "response.create"}):
            pass
    await transport.aclose()


async def test_send_cancellation_discards_socket() -> None:
    """A cancellation during send must discard the acquired socket, not leave it
    orphaned in the pool (never reused, never closed until aclose)."""
    ws = _RecordingWS({"type": "response.completed", "response": {"output": []}})

    async def _cancel(_data: str) -> None:
        raise asyncio.CancelledError

    ws.send_str = _cancel  # type: ignore[method-assign]

    transport = _make_transport()
    _use_connections(transport, ws)

    with pytest.raises(asyncio.CancelledError):
        await transport._acquire_and_send("{}")

    assert ws not in transport._pool._connections
    assert ws not in transport._pool._available
    await transport.aclose()


async def test_create_ws_enables_heartbeat() -> None:
    """Pooled Responses sockets set a ws heartbeat so idle connections stay warm
    and dead peers are detected instead of surfacing only on the next send."""
    transport = _make_transport()
    fake_ws = object()
    session = MagicMock()
    session.ws_connect = AsyncMock(return_value=fake_ws)
    transport._ensure_http_session = lambda: session  # type: ignore[method-assign]

    assert await transport._create_ws(timeout=1.0) is fake_ws
    _, kwargs = session.ws_connect.call_args
    assert kwargs["heartbeat"] == _WS_HEARTBEAT
    # a hosted video read's output frames run past aiohttp's 4 MiB default
    assert kwargs["max_msg_size"] > 4 * 1024 * 1024


async def test_responses_llm_prewarms_websocket_pool() -> None:
    llm_model = ResponsesLLM(model="gpt-4.1", api_key="test-key")
    assert llm_model._ws is not None
    llm_model._ws._pool.prewarm = prewarm = MagicMock()  # type: ignore[method-assign]

    try:
        await llm_model._prewarm_impl()
        prewarm.assert_called_once_with()
    finally:
        await llm_model.aclose()


@pytest.mark.parametrize("connect_timeout", [0.05, 1.0])
async def test_responses_prewarm_uses_configured_connect_timeout(connect_timeout: float) -> None:
    llm_model = ResponsesLLM(
        model="gpt-4.1", api_key="test-key", timeout=httpx.Timeout(connect_timeout)
    )
    assert llm_model._ws is not None
    transport = llm_model._ws
    ws = _RecordingWS({"type": "response.completed"})
    timeouts: list[float] = []

    async def connect(timeout: float) -> _RecordingWS:
        timeouts.append(timeout)
        return ws

    transport._pool._connect_cb = connect  # type: ignore[assignment]
    try:
        await llm_model._prewarm_impl()
        assert transport._pool._prewarm_task is not None
        prewarm_task = transport._pool._prewarm_task()
        assert prewarm_task is not None
        await asyncio.wait_for(asyncio.shield(prewarm_task), timeout=1.0)
        assert timeouts == [connect_timeout]
        assert await transport._acquire_and_send("{}") is cast(aiohttp.ClientWebSocketResponse, ws)
        assert timeouts == [connect_timeout], "the first turn should reuse the prewarmed socket"
        transport._pool.put(ws)  # type: ignore[arg-type]
    finally:
        await llm_model.aclose()
    assert ws.closed


@pytest.mark.parametrize("cancel_request", [False, True])
async def test_responses_acquisition_preserves_shared_prewarm(
    cancel_request: bool,
) -> None:
    transport = _ResponsesWebsocket(api_key="test-key", timeout=0.05, model="gpt-4.1")
    started = asyncio.Event()
    release = asyncio.Event()
    ws = _RecordingWS({"type": "response.completed"})

    async def connect(_timeout: float) -> _RecordingWS:
        started.set()
        await release.wait()
        return ws

    transport._pool._connect_cb = connect  # type: ignore[assignment]
    transport._pool.prewarm()
    request: asyncio.Task[aiohttp.ClientWebSocketResponse] | None = None
    try:
        await asyncio.wait_for(started.wait(), timeout=1.0)
        assert transport._pool._prewarm_task is not None
        prewarm_task = transport._pool._prewarm_task()
        assert prewarm_task is not None
        request = asyncio.create_task(transport._acquire_and_send("{}"))
        if cancel_request:
            await asyncio.sleep(0)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
        else:
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(request), timeout=0.1)
            assert not request.done(), "acquisition should wait for the shared prewarm"

        assert not prewarm_task.done(), "a request must not cancel the shared prewarm"
        assert ws.sent is None
        release.set()
        await asyncio.wait_for(asyncio.shield(prewarm_task), timeout=1.0)
        if cancel_request:
            acquired = await transport._acquire_and_send("{}")
        else:
            acquired = await asyncio.wait_for(request, timeout=1.0)
        assert acquired is cast(aiohttp.ClientWebSocketResponse, ws)
        assert transport._pool.last_connection_reused
        transport._pool.put(ws)  # type: ignore[arg-type]
    finally:
        if request is not None and not request.done():
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
        await transport.aclose()
    assert ws.closed


async def test_responses_llm_prewarms_http_client() -> None:
    client = MagicMock()
    client._base_url = httpx.URL("https://api.openai.com/v1")
    client.models.list = list_models = AsyncMock()
    llm_model = ResponsesLLM(model="gpt-4.1", client=client, use_websocket=False)

    try:
        await llm_model._prewarm_impl()
        list_models.assert_awaited_once_with()
    finally:
        await llm_model.aclose()


_RESPONSE_CREATED = {
    "type": "response.created",
    "sequence_number": 0,
    "response": {
        "id": "resp_1",
        "created_at": 0,
        "model": "gpt-4.1",
        "object": "response",
        "output": [],
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
    },
}
_TEXT_DELTA = {
    "type": "response.output_text.delta",
    "sequence_number": 1,
    "content_index": 0,
    "delta": "hello",
    "item_id": "msg_1",
    "output_index": 0,
    "logprobs": [],
}


def _response_incomplete(reason: str | None) -> dict:
    response = {
        **_RESPONSE_CREATED["response"],
        "status": "incomplete",
    }
    if reason is not None:
        response["incomplete_details"] = {"reason": reason}
    return {
        "type": "response.incomplete",
        "sequence_number": 2,
        "response": response,
    }


@pytest.mark.parametrize("reason", ["max_output_tokens", "content_filter"])
def test_incomplete_ws_event_parses_provider_reason(reason: str) -> None:
    parsed = LLMStream._parse_ws_event(  # type: ignore[arg-type]
        object(), _response_incomplete(reason)
    )

    assert isinstance(parsed, ResponseIncompleteEvent)
    assert parsed.response.incomplete_details is not None
    assert parsed.response.incomplete_details.reason == reason


class _ReplayResponsesWS:
    """Hermetic WebSocket LLM transport that ends after the supplied frames."""

    _base_url = "https://api.openai.com/v1"

    def __init__(self, frames: list[dict]) -> None:
        self._frames = frames
        self.attempts = 0

    def generate_response(  # noqa: ANN201
        self,
        payload: dict,
        *,
        receive_timeout: float | None = None,
        connect_timeout: float | None = None,
    ):
        self.attempts += 1

        async def _replay():  # noqa: ANN202
            for frame in self._frames:
                yield frame

        return _replay()

    async def aclose(self) -> None:
        pass


class _ReplayHTTPStream:
    """Minimal OpenAI AsyncStream stand-in for the HTTP Responses path."""

    def __init__(self, events: list[ResponseCreatedEvent | ResponseIncompleteEvent]) -> None:
        self._events = events

    async def __aenter__(self) -> _ReplayHTTPStream:
        return self

    async def __aexit__(self, *_args: object) -> None:
        pass

    def __aiter__(self):  # noqa: ANN204
        async def _replay():  # noqa: ANN202
            for event in self._events:
                yield event

        return _replay()


@pytest.mark.parametrize("transport_kind", ["websocket", "http"])
@pytest.mark.parametrize("reason", ["max_output_tokens", None])
async def test_incomplete_response_is_non_retryable_and_does_not_update_context(
    transport_kind: str, reason: str | None
) -> None:
    raw_events = [_RESPONSE_CREATED, _response_incomplete(reason)]

    if transport_kind == "websocket":
        llm_model = ResponsesLLM(model="gpt-4.1", api_key="test-key")
        transport = _ReplayResponsesWS(raw_events)
        llm_model._ws = transport  # type: ignore[assignment]
        request_counter = transport
    else:
        client = MagicMock()
        client._base_url = httpx.URL("https://api.openai.com/v1")
        parsed_events = [
            ResponseCreatedEvent.model_validate(raw_events[0]),
            ResponseIncompleteEvent.model_validate(raw_events[1]),
        ]
        client.responses.create = AsyncMock(
            side_effect=lambda **_kwargs: _ReplayHTTPStream(parsed_events)
        )
        llm_model = ResponsesLLM(model="gpt-4.1", client=client, use_websocket=False)
        request_counter = client.responses.create

    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="hi")

    try:
        with pytest.raises(APIStatusError) as exc_info:
            async with llm_model.chat(
                chat_ctx=chat_ctx,
                conn_options=APIConnectOptions(max_retry=2, retry_interval=0.0, timeout=5.0),
            ) as stream:
                async for _ in stream:
                    pass

        error = exc_info.value
        assert error.status_code == -1
        assert error.retryable is False
        if reason is None:
            assert "reason unavailable" in error.message
        else:
            assert reason in error.message
        attempts = (
            request_counter.attempts
            if isinstance(request_counter, _ReplayResponsesWS)
            else request_counter.await_count
        )
        assert attempts == 1
        assert llm_model._prev_resp_id == ""
        assert llm_model._prev_resp_items is None
    finally:
        await llm_model.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    ("frames", "attempts"),
    [([_RESPONSE_CREATED], 3), ([_RESPONSE_CREATED, _TEXT_DELTA], 1)],
    ids=["no-output", "after-text"],
)
async def test_http_stream_ending_before_a_terminal_event_is_an_error(
    frames: list[dict], attempts: int
) -> None:
    """An SSE body that ends without response.completed/failed/incomplete was cut short.
    It is retried only while nothing has reached the caller, as on the WebSocket path."""
    client = MagicMock()
    client._base_url = httpx.URL("https://api.openai.com/v1")
    events = [LLMStream._parse_ws_event(object(), f) for f in frames]  # type: ignore[arg-type]
    client.responses.create = AsyncMock(side_effect=lambda **_: _ReplayHTTPStream(events))
    llm_model = ResponsesLLM(model="gpt-4.1", client=client, use_websocket=False)
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="hi")

    text = ""
    try:
        with pytest.raises(APIConnectionError):
            async with llm_model.chat(
                chat_ctx=chat_ctx,
                conn_options=APIConnectOptions(max_retry=2, retry_interval=0.0, timeout=5.0),
            ) as stream:
                async for chunk in stream:
                    if chunk.delta and chunk.delta.content:
                        text += chunk.delta.content

        assert client.responses.create.await_count == attempts
        assert text == ("hello" if attempts == 1 else "")
        assert llm_model._prev_resp_id == ""
    finally:
        await llm_model.aclose()


class _StallingResponsesWS:
    """Replays raw response frames, then dies the way a socket going quiet does."""

    # read by LLM.provider
    _base_url = "https://api.openai.com/v1"

    def __init__(self, frames: list[dict]) -> None:
        self._frames = frames
        self.attempts = 0

    def generate_response(  # noqa: ANN201
        self,
        payload: dict,
        *,
        receive_timeout: float | None = None,
        connect_timeout: float | None = None,
    ):
        self.attempts += 1
        frames = self._frames

        async def _replay():  # noqa: ANN202
            for frame in frames:
                yield frame
            raise ConnectionResetError("stalled mid-stream")

        return _replay()

    async def aclose(self) -> None:
        pass


async def _attempts_until_stall(frames: list[dict], *, max_retry: int) -> int:
    from livekit.agents import APIConnectOptions, llm as agents_llm
    from livekit.plugins.openai.responses.llm import LLM as ResponsesLLM

    llm_model = ResponsesLLM(model="gpt-4.1", api_key="test-key")
    ws = _StallingResponsesWS(frames)
    llm_model._ws = ws  # type: ignore[assignment]

    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="hi")

    with pytest.raises(Exception):  # noqa: PT011, B017
        async with llm_model.chat(
            chat_ctx=chat_ctx,
            conn_options=APIConnectOptions(max_retry=max_retry, retry_interval=0.0, timeout=5.0),
        ) as stream:
            async for _ in stream:
                pass

    return ws.attempts


async def test_response_created_alone_stays_retryable() -> None:
    """`response.created` opens every stream and carries no output, so a stall
    right after it has surfaced nothing a retry could duplicate."""
    assert await _attempts_until_stall([_RESPONSE_CREATED], max_retry=2) == 3


async def test_generated_text_is_not_retried() -> None:
    """Text already delivered must not be regenerated."""
    assert await _attempts_until_stall([_RESPONSE_CREATED, _TEXT_DELTA], max_retry=2) == 1


def _response_completed_with_usage(**usage: dict) -> dict:
    return {
        "type": "response.completed",
        "sequence_number": 1,
        "response": {**_RESPONSE_CREATED["response"], "status": "completed", "usage": usage},
    }


class _UsageResponsesWS:
    """Records the chunk the stream sent for the frames it replays."""

    _base_url = "https://api.openai.com/v1"

    def __init__(self, frames: list[dict]) -> None:
        self._frames = frames
        self.receive_timeouts: list[float | None] = []

    def generate_response(  # noqa: ANN201
        self,
        payload: dict,
        *,
        receive_timeout: float | None = None,
        connect_timeout: float | None = None,
    ):
        self.receive_timeouts.append(receive_timeout)
        frames = self._frames

        async def _replay():  # noqa: ANN202
            for frame in frames:
                yield frame

        return _replay()

    async def aclose(self) -> None:
        pass


async def test_plugin_ws_receive_uses_conn_timeout() -> None:
    llm_model = ResponsesLLM(model="gpt-4.1", api_key="test-key")
    transport = _UsageResponsesWS(
        [
            _RESPONSE_CREATED,
            _response_completed_with_usage(
                input_tokens=1,
                output_tokens=1,
                total_tokens=2,
                input_tokens_details={"cached_tokens": 0, "cache_write_tokens": 0},
                output_tokens_details={"reasoning_tokens": 0},
            ),
        ]
    )
    llm_model._ws = transport  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="hi")

    try:
        async with llm_model.chat(
            chat_ctx=chat_ctx, conn_options=APIConnectOptions(timeout=0.05)
        ) as stream:
            async for _ in stream:
                pass
    finally:
        await llm_model.aclose()

    assert transport.receive_timeouts == [0.05]


async def test_plugin_ws_receive_uses_stream_idle_timeout() -> None:
    llm_model = ResponsesLLM(model="gpt-4.1", api_key="test-key", stream_idle_timeout=2.0)
    transport = _UsageResponsesWS(
        [
            _RESPONSE_CREATED,
            _response_completed_with_usage(
                input_tokens=1,
                output_tokens=1,
                total_tokens=2,
                input_tokens_details={"cached_tokens": 0, "cache_write_tokens": 0},
                output_tokens_details={"reasoning_tokens": 0},
            ),
        ]
    )
    llm_model._ws = transport  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="hi")

    try:
        async with llm_model.chat(
            chat_ctx=chat_ctx, conn_options=APIConnectOptions(timeout=0.05)
        ) as stream:
            async for _ in stream:
                pass
    finally:
        await llm_model.aclose()

    assert transport.receive_timeouts == [2.0]


def test_plugin_rejects_zero_stream_idle_timeout() -> None:
    with pytest.raises(ValueError, match="stream_idle_timeout"):
        ResponsesLLM(model="gpt-4.1", api_key="test-key", stream_idle_timeout=0)


async def _usage_from_frames(frames: list[dict]) -> agents_llm.CompletionUsage:
    llm_model = ResponsesLLM(model="gpt-4.1", api_key="test-key")
    llm_model._ws = _UsageResponsesWS(frames)  # type: ignore[assignment]

    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="hi")

    usage: agents_llm.CompletionUsage | None = None
    try:
        async with llm_model.chat(
            chat_ctx=chat_ctx, conn_options=APIConnectOptions(timeout=5.0)
        ) as stream:
            async for chunk in stream:
                if chunk.usage is not None:
                    usage = chunk.usage
    finally:
        await llm_model.aclose()

    assert usage is not None
    return usage


async def test_completed_response_reports_cache_write_tokens() -> None:
    """`response.usage.input_tokens_details.cache_write_tokens` is the Responses
    API's cache-write counterpart to the Chat Completions field of the same name.
    It is a subset of `input_tokens`, so it must not move any total."""
    usage = await _usage_from_frames(
        [
            _RESPONSE_CREATED,
            _response_completed_with_usage(
                input_tokens=2596,
                output_tokens=40,
                total_tokens=2636,
                input_tokens_details={"cached_tokens": 1024, "cache_write_tokens": 1536},
                output_tokens_details={"reasoning_tokens": 0},
            ),
        ]
    )

    assert usage.cache_creation_tokens == 1536
    assert usage.prompt_cached_tokens == 1024
    assert usage.prompt_tokens == 2596
    assert usage.total_tokens == 2636


async def test_completed_response_reports_reasoning_tokens() -> None:
    """`response.usage.output_tokens_details.reasoning_tokens` is the Responses API's
    counterpart to `completion_tokens_details.reasoning_tokens`. It is already part of
    `output_tokens`, so it must not move `completion_tokens` or `total_tokens`."""
    usage = await _usage_from_frames(
        [
            _RESPONSE_CREATED,
            _response_completed_with_usage(
                input_tokens=100,
                output_tokens=340,
                total_tokens=440,
                input_tokens_details={"cached_tokens": 0, "cache_write_tokens": 0},
                output_tokens_details={"reasoning_tokens": 300},
            ),
        ]
    )

    assert usage.reasoning_tokens == 300
    assert usage.completion_tokens == 340
    assert usage.total_tokens == 440


async def test_completed_response_without_cache_write_reports_zero() -> None:
    usage = await _usage_from_frames(
        [
            _RESPONSE_CREATED,
            _response_completed_with_usage(
                input_tokens=100,
                output_tokens=10,
                total_tokens=110,
                input_tokens_details={"cached_tokens": 0, "cache_write_tokens": 0},
                output_tokens_details={"reasoning_tokens": 0},
            ),
        ]
    )

    assert usage.cache_creation_tokens == 0


@pytest.mark.parametrize(
    ("input_details", "output_details", "cached", "written", "reasoning"),
    [
        ({"cached_tokens": None, "cache_write_tokens": None}, {"reasoning_tokens": None}, 0, 0, 0),
        (None, None, 0, 0, 0),
        ({"cached_tokens": 20, "cache_write_tokens": 30}, {"reasoning_tokens": 3}, 20, 30, 3),
    ],
    ids=["null-counters", "no-details", "reported"],
)
async def test_http_completed_response_normalizes_optional_usage_counters(
    input_details: dict[str, int | None] | None,
    output_details: dict[str, int | None] | None,
    cached: int,
    written: int,
    reasoning: int,
) -> None:
    """OpenAI-compatible providers can send null counters that the SDK leaves as None."""
    frames = [
        _RESPONSE_CREATED,
        _TEXT_DELTA,
        _response_completed_with_usage(
            input_tokens=100,
            output_tokens=10,
            total_tokens=110,
            input_tokens_details=input_details,
            output_tokens_details=output_details,
        ),
    ]
    wire = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
    requests = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            content=wire,
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        async with AsyncOpenAI(api_key="test-key", http_client=http_client) as client:
            llm_model = ResponsesLLM(model="gpt-4.1", client=client, use_websocket=False)
            chat_ctx = agents_llm.ChatContext.empty()
            chat_ctx.add_message(role="user", content="hi")
            text = ""
            usage = None
            try:
                async with asyncio.timeout(5):
                    async with llm_model.chat(
                        chat_ctx=chat_ctx, conn_options=APIConnectOptions(max_retry=0)
                    ) as stream:
                        async for chunk in stream:
                            if chunk.delta and chunk.delta.content:
                                text += chunk.delta.content
                            if chunk.usage is not None:
                                usage = chunk.usage
            finally:
                await llm_model.aclose()

    assert requests == 1
    assert text == _TEXT_DELTA["delta"]
    assert usage is not None
    assert usage.prompt_cached_tokens == cached
    assert usage.cache_creation_tokens == written
    assert usage.reasoning_tokens == reasoning
    assert usage.prompt_tokens == 100
    assert usage.completion_tokens == 10
    assert usage.total_tokens == 110


class _ScriptedResponsesWS:
    """Answers each request with its own scripted response and records the payloads."""

    _base_url = "https://api.openai.com/v1"

    def __init__(self, outputs: list[list[dict]]) -> None:
        self._outputs = outputs
        self.payloads: list[dict] = []

    def generate_response(  # noqa: ANN201
        self,
        payload: dict,
        *,
        receive_timeout: float | None = None,
        connect_timeout: float | None = None,
    ):
        self.payloads.append(payload)
        resp_id = f"resp_{len(self.payloads)}"
        output = self._outputs[len(self.payloads) - 1]
        response = {**_RESPONSE_CREATED["response"], "id": resp_id, "status": "completed"}
        frames = [
            {"type": "response.created", "sequence_number": 0, "response": response},
            *(
                frame
                for i, item in enumerate(output)
                for frame in [
                    *(
                        {**_TEXT_DELTA, "item_id": item["id"], "delta": part["text"]}
                        for part in item.get("content", [])
                        if item["type"] == "message"
                    ),
                    {"type": "response.output_item.done", "sequence_number": 1}
                    | {"output_index": i, "item": item},
                ]
            ),
            {
                "type": "response.completed",
                "sequence_number": 1,
                "response": {**response, "output": output},
            },
        ]

        async def _replay():  # noqa: ANN202
            for frame in frames:
                yield frame

        return _replay()

    async def aclose(self) -> None:
        pass


def _output_message(text: str) -> dict:
    return {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _output_function_call(call_id: str, name: str) -> dict:
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": name,
        "arguments": '{"city": "Paris"}',
        "status": "completed",
    }


async def test_chained_request_sends_only_items_after_previous_response() -> None:
    ws = _ScriptedResponsesWS(
        [
            [
                _output_function_call("call_1", "get_weather"),
                _output_message("Let me check."),
                _output_function_call("call_2", "get_time"),
            ],
            [_output_message("It's sunny and 3pm, and tomorrow looks fine.")],
            [_output_message("You're welcome.")],
            [],
        ]
    )
    llm_model = ResponsesLLM(model="gpt-4.1", api_key="test-key")
    llm_model._ws = ws  # type: ignore[assignment]

    async def _turn() -> None:
        async with llm_model.chat(
            chat_ctx=chat_ctx, conn_options=APIConnectOptions(max_retry=0, timeout=5.0)
        ) as stream:
            async for _ in stream:
                pass

    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="Weather and time in Paris?")
    await _turn()

    # stored the way the agent stores a generation: one message, calls sharing its id, and
    # each output right after its call
    chat_ctx.add_message(role="assistant", content="Let me check.", id="item_a")
    for i, (call_id, name, output) in enumerate(
        [("call_1", "get_weather", "sunny"), ("call_2", "get_time", "3pm")]
    ):
        chat_ctx.items.append(
            agents_llm.FunctionCall(
                id=f"item_a/fnc_{i}", call_id=call_id, name=name, arguments='{"city": "Paris"}'
            )
        )
        chat_ctx.items.append(
            agents_llm.FunctionCallOutput(call_id=call_id, name=name, output=output, is_error=False)
        )
    await _turn()

    # an interrupted reply differs from what the server holds
    chat_ctx.add_message(role="assistant", content="It's sunny and 3pm,", interrupted=True)
    chat_ctx.add_message(role="user", content="Thanks!")
    await _turn()

    chat_ctx.add_message(role="assistant", content="You're welcome.")
    chat_ctx.add_message(role="user", content="Bye")
    await _turn()
    await llm_model.aclose()

    first, tools, interrupted, last = ws.payloads
    assert "previous_response_id" not in first
    assert tools["previous_response_id"] == "resp_1"
    assert tools["input"] == [
        {"type": "function_call_output", "call_id": "call_1", "output": "sunny"},
        {"type": "function_call_output", "call_id": "call_2", "output": "3pm"},
    ]
    assert "previous_response_id" not in interrupted
    assert len(interrupted["input"]) == 8
    assert last["previous_response_id"] == "resp_3"
    assert last["input"] == [{"role": "user", "content": "Bye"}]


def _phase_message(item_id: str, phase: str | None, text: str) -> dict:
    content = [{"type": "output_text", "text": text, "annotations": []}] if text else []
    return {
        "type": "message",
        "id": item_id,
        "role": "assistant",
        "status": "completed",
        "phase": phase,
        "content": content,
    }


def _stream_frames(items: list[dict]) -> list[dict]:
    frames = [_RESPONSE_CREATED]
    for i, item in enumerate(items):
        frame = {"sequence_number": 0, "output_index": i, "item": item}
        frames.append({**frame, "type": "response.output_item.added"})
        for part in item.get("content", []):
            frames.append({**_TEXT_DELTA, "item_id": item["id"], "delta": part["text"]})
        frames.append({**frame, "type": "response.output_item.done"})
    response = {**_RESPONSE_CREATED["response"], "status": "completed", "output": items}
    frames.append({"type": "response.completed", "sequence_number": 0, "response": response})
    return frames


def _hosted_video_read_items() -> list[dict]:
    # what a hosted video_read leaves in the output ahead of the answer
    common = {"call_id": "vr_1", "execution": "server"}
    return [
        {**common, "type": "video_metadata_call", "id": "vm_1", "file_id": "file-abc123"},
        {
            **common,
            "type": "video_metadata_call_output",
            "id": "vmo_1",
            "status": "completed",
            "output": {"duration_seconds": 4, "width": 640, "height": 360, "has_audio": False},
        },
        {
            **common,
            "type": "video_read_call",
            "id": "vr_1",
            "status": "completed",
            "file_id": "file-abc123",
            "start_seconds": 0,
            "end_seconds": 4,
            "modalities": ["frames"],
            "frames": {"fps": 2, "size": {"width": 640, "height": 360}},
        },
        {
            **common,
            "type": "video_read_call_output",
            "id": "vro_1",
            "status": "completed",
            "output": {
                "frames": [{"timestamp_seconds": 0, "image_url": "data:image/jpeg;base64,AAAA"}]
            },
        },
    ]


async def test_hosted_video_read_is_spoken(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="livekit.agents")
    items = [*_hosted_video_read_items(), _phase_message("m", None, "It says HELLO.")]
    llm_model = ResponsesLLM(model="gpt-6.3-astra", api_key="test-key")
    llm_model._ws = _ReplayResponsesWS(_stream_frames(items))  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content=[agents_llm.VideoContent(video=b"video")])

    async with llm_model.chat(chat_ctx=chat_ctx, tools=[openai_tools.VideoRead()]) as stream:
        chunks = [c async for c in stream if c.delta]
    await llm_model.aclose()

    text = "".join(c.delta.content for c in chunks if c.delta and c.delta.content)
    assert text == "It says HELLO."
    # the reads ride on the first text, so a reply interrupted mid-stream still replays them,
    # and none reach the reply before the stream is past retrying
    first_text = next(c for c in chunks if c.delta and c.delta.content)
    assert first_text.delta and first_text.delta.extra
    assert len(first_text.delta.extra["openai"]["video_items"]) == 4
    assert not any(c.delta.extra for c in chunks[: chunks.index(first_text)] if c.delta)
    # the read results carry frames as data URLs; only the call id is logged
    logged = [r.__dict__["lk.pii.result"] for r in caplog.records if hasattr(r, "tool_type")]
    assert logged == [{"call_id": "vr_1"}] * 4


async def _video_turn(llm_model: ResponsesLLM, chat_ctx: agents_llm.ChatContext) -> dict:
    """Run one turn with VideoRead; return the extra the agent stores on the reply."""
    extra: dict = {}
    async with llm_model.chat(chat_ctx=chat_ctx, tools=[openai_tools.VideoRead()]) as stream:
        async for chunk in stream:
            if chunk.delta and chunk.delta.extra:
                extra.update(chunk.delta.extra)
    return extra


async def test_video_read_request_and_chained_follow_up() -> None:
    ws = _ScriptedResponsesWS(
        [
            [*_hosted_video_read_items(), _output_message("It says HELLO.")],
            [_output_message("A red square.")],
        ]
    )
    llm_model = ResponsesLLM(model="gpt-6.3-astra", api_key="test-key")
    llm_model._ws = ws  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    video = agents_llm.VideoContent(video=b"video")
    chat_ctx.add_message(role="user", content=[video, "What does it say?"])

    extra = await _video_turn(llm_model, chat_ctx)
    chat_ctx.add_message(role="assistant", content="It says HELLO.", extra=extra)
    chat_ctx.add_message(role="user", content="What shape is shown?")
    await _video_turn(llm_model, chat_ctx)
    await llm_model.aclose()

    first, follow_up = ws.payloads
    assert first["tools"] == [{"type": "video_read", "execution": "server"}]
    assert first["input"][0]["content"][0] == {
        "type": "input_video_reference",
        "execution": "server",
        "file_id": "file-abc123",
    }
    # the server holds the reads; the follow-up sends only the new turn
    assert follow_up["previous_response_id"] == "resp_1"
    assert follow_up["input"] == [{"role": "user", "content": "What shape is shown?"}]


async def test_video_follow_up_chains_when_only_the_answer_text_was_saved() -> None:
    ws = _ScriptedResponsesWS(
        [
            [*_hosted_video_read_items(), _output_message("It says HELLO.")],
            [_output_message("A red square.")],
        ]
    )
    llm_model = ResponsesLLM(model="gpt-6.3-astra", api_key="test-key")
    llm_model._ws = ws  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    video = agents_llm.VideoContent(video=b"video")
    chat_ctx.add_message(role="user", content=[video, "What does it say?"])

    await _video_turn(llm_model, chat_ctx)
    # saved without the replay metadata in `extra`
    chat_ctx.add_message(role="assistant", content="It says HELLO.")
    chat_ctx.add_message(role="user", content="What shape is shown?")
    await _video_turn(llm_model, chat_ctx)
    await llm_model.aclose()

    follow_up = ws.payloads[1]
    assert follow_up["previous_response_id"] == "resp_1"
    assert follow_up["input"] == [{"role": "user", "content": "What shape is shown?"}]


@pytest.mark.parametrize("resend", ["store_false", "interrupted"])
async def test_resent_history_replays_the_video_reads(resend: str) -> None:
    ws = _ScriptedResponsesWS(
        [
            [*_hosted_video_read_items(), _output_message("It says HELLO.")],
            [_output_message("A red square.")],
        ]
    )
    llm_model = ResponsesLLM(
        model="gpt-6.3-astra", api_key="test-key", store=False if resend == "store_false" else True
    )
    llm_model._ws = ws  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    video = agents_llm.VideoContent(video=b"video")
    chat_ctx.add_message(role="user", content=[video, "What does it say?"])

    extra = await _video_turn(llm_model, chat_ctx)
    answer = "It says" if resend == "interrupted" else "It says HELLO."
    chat_ctx.add_message(
        role="assistant", content=answer, interrupted=resend == "interrupted", extra=extra
    )
    chat_ctx.add_message(role="user", content="What shape is shown?")
    await _video_turn(llm_model, chat_ctx)
    await llm_model.aclose()

    follow_up = ws.payloads[1]
    assert "previous_response_id" not in follow_up
    # the reference, then the completed calls and results behind the answer, then the answer
    user, *replayed, assistant, question = follow_up["input"]
    assert user["content"][0]["type"] == "input_video_reference"
    assert [it["type"] for it in replayed] == [it["type"] for it in _hosted_video_read_items()]
    assert replayed[-1]["output"] == _hosted_video_read_items()[-1]["output"]
    assert assistant == {"role": "assistant", "content": answer}
    assert question == {"role": "user", "content": "What shape is shown?"}


async def test_resent_history_replays_a_video_read_diagnostic() -> None:
    items = _hosted_video_read_items()
    items[3]["output"] = "No frames could be decoded in this interval."
    ws = _ScriptedResponsesWS(
        [[*items, _output_message("I couldn't read it.")], [_output_message("No.")]]
    )
    llm_model = ResponsesLLM(model="gpt-6.3-astra", api_key="test-key", store=False)
    llm_model._ws = ws  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content=[agents_llm.VideoContent(video=b"video")])

    extra = await _video_turn(llm_model, chat_ctx)
    chat_ctx.add_message(role="assistant", content="I couldn't read it.", extra=extra)
    chat_ctx.add_message(role="user", content="Why not?")
    await _video_turn(llm_model, chat_ctx)
    await llm_model.aclose()

    _, *replayed, _, _ = ws.payloads[1]["input"]
    assert [it["type"] for it in replayed] == [it["type"] for it in items]
    assert replayed[-1]["output"] == "No frames could be decoded in this interval."


def _unfinished_read(items: list[dict]) -> None:
    items[2]["status"] = items[3]["status"] = "incomplete"


def _orphan_read(items: list[dict]) -> None:
    del items[3]  # the call finished, its result never came


def _read_without_interval(items: list[dict]) -> None:
    del items[2]["start_seconds"]  # a replayed read call requires it


async def test_replayed_video_reads_keep_only_input_fields() -> None:
    items = _hosted_video_read_items()
    items[2]["server_only"] = "x"  # a field the input schema doesn't take
    ws = _ScriptedResponsesWS([[*items, _output_message("It says HELLO.")]])
    llm_model = ResponsesLLM(model="gpt-6.3-astra", api_key="test-key")
    llm_model._ws = ws  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content=[agents_llm.VideoContent(video=b"video")])

    extra = await _video_turn(llm_model, chat_ctx)
    await llm_model.aclose()

    stored = extra["openai"]["video_items"]
    assert "server_only" not in stored[2]
    # a metadata result's input item has no status
    assert "status" not in stored[1]
    assert stored[2]["modalities"] == ["frames"]


def _read_without_execution(items: list[dict]) -> None:
    del items[2]["execution"]  # optional on the output item, required on the input


def _frame_without_url(items: list[dict]) -> None:
    del items[3]["output"]["frames"][0]["image_url"]  # optional on output, required on input


@pytest.mark.parametrize(
    "broken",
    [
        _unfinished_read,
        _orphan_read,
        _read_without_interval,
        _read_without_execution,
        _frame_without_url,
    ],
)
async def test_video_reads_that_cant_be_replayed_are_not_stored(broken) -> None:  # noqa: ANN001
    items = _hosted_video_read_items()
    for it in items[2:]:
        it["call_id"] = "vr_2"
    broken(items)
    ws = _ScriptedResponsesWS([[*items, _output_message("It says HELLO.")]])
    llm_model = ResponsesLLM(model="gpt-6.3-astra", api_key="test-key")
    llm_model._ws = ws  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content=[agents_llm.VideoContent(video=b"video")])

    extra = await _video_turn(llm_model, chat_ctx)
    await llm_model.aclose()

    stored = extra["openai"]["video_items"]
    assert [it["type"] for it in stored] == ["video_metadata_call", "video_metadata_call_output"]


async def test_video_reads_are_not_replayed_without_their_reference() -> None:
    ws = _ScriptedResponsesWS(
        [
            [*_hosted_video_read_items(), _output_message("It says HELLO.")],
            [_output_message("ok")],
        ]
    )
    llm_model = ResponsesLLM(model="gpt-6.3-astra", api_key="test-key", store=False)
    llm_model._ws = ws  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content=[agents_llm.VideoContent(video=b"video")])
    extra = await _video_turn(llm_model, chat_ctx)
    chat_ctx.add_message(role="assistant", content="It says HELLO.", extra=extra)
    chat_ctx.add_message(role="user", content="And then?")
    # e.g. a truncation cut the user turn that referenced the video
    chat_ctx.items.pop(0)
    await _video_turn(llm_model, chat_ctx)
    await llm_model.aclose()

    assert ws.payloads[1]["input"] == [
        {"role": "assistant", "content": "It says HELLO."},
        {"role": "user", "content": "And then?"},
    ]


async def test_video_read_requests_wait_longer_between_events() -> None:
    llm_model = ResponsesLLM(model="gpt-6.3-astra", api_key="test-key")
    chat_ctx = agents_llm.ChatContext.empty()
    stream = llm_model.chat(chat_ctx=chat_ctx, tools=[openai_tools.VideoRead()])
    try:
        assert stream._idle_timeout() == stream._conn_options.timeout
        stream._reads_video = True
        assert stream._idle_timeout() == responses_engine._VIDEO_READ_IDLE_TIMEOUT
    finally:
        await stream.aclose()
        await llm_model.aclose()


async def test_video_is_dropped_from_a_request_without_video_read() -> None:
    ws = _ScriptedResponsesWS([[_output_message("ok")]])
    llm_model = ResponsesLLM(model="gpt-6.3-astra", api_key="test-key")
    llm_model._ws = ws  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content=[agents_llm.VideoContent(video=b"video"), "hi"])

    async with llm_model.chat(chat_ctx=chat_ctx) as stream:
        async for _ in stream:
            pass
    await llm_model.aclose()

    assert ws.payloads[0]["input"] == [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    ("model", "sends_audio"),
    [
        ("gpt-6.3-astra", True),
        ("openai/gpt-6.3-astra", True),
        ("gpt-6.3-astra-mini", False),
        ("gpt-4.1", False),
    ],
)
async def test_audio_is_sent_only_to_models_that_read_it(model: str, sends_audio: bool) -> None:
    ws = _ScriptedResponsesWS([[_output_message("ok")]])
    llm_model = ResponsesLLM(model=model, api_key="test-key")
    llm_model._ws = ws  # type: ignore[assignment]
    frame = rtc.AudioFrame(
        data=b"\x00\x00", sample_rate=16000, num_channels=1, samples_per_channel=1
    )
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content=[agents_llm.AudioContent(frame=[frame]), "hi"])

    async with llm_model.chat(chat_ctx=chat_ctx) as stream:
        async for _ in stream:
            pass
    await llm_model.aclose()

    content = ws.payloads[0]["input"][0]["content"]
    if sends_audio:
        assert content[0]["type"] == "input_audio"
    else:
        assert content == "hi"


async def test_video_read_is_dropped_for_a_model_that_cant_read_video(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # e.g. a FallbackAdapter backup handed the primary's VideoRead and history
    monkeypatch.setattr(responses_engine, "_warned_video_read", set())
    ws = _ScriptedResponsesWS([[_output_message("ok")], [_output_message("ok")]])
    llm_model = ResponsesLLM(model="gpt-4.1", api_key="test-key")
    llm_model._ws = ws  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content=[agents_llm.VideoContent(video=b"video"), "hi"])

    for _ in range(2):
        async with llm_model.chat(
            chat_ctx=chat_ctx, tools=[openai_tools.VideoRead()], tool_choice="required"
        ) as stream:
            async for _ in stream:
                pass
    await llm_model.aclose()

    assert ws.payloads[0]["tools"] == []
    # "required" with no tools left is rejected
    assert "tool_choice" not in ws.payloads[0]
    assert ws.payloads[0]["input"] == [{"role": "user", "content": "hi"}]
    # once per model, not every turn
    assert caplog.text.count("model can't read video") == 1


async def test_video_reads_of_a_failed_attempt_are_not_stored() -> None:
    # the first attempt reads the video, then the socket drops before any text; the retry
    # answers without reading, so the reply must not carry the first attempt's reads
    read = _stream_frames(_hosted_video_read_items())[:-1]
    answer = _stream_frames([_phase_message("m", None, "It says HELLO.")])

    class _FlakyWS(_ReplayResponsesWS):
        def generate_response(self, payload: dict, **kwargs):  # noqa: ANN003, ANN201
            self._frames = read if self.attempts == 0 else answer
            return super().generate_response(payload, **kwargs)

    llm_model = ResponsesLLM(model="gpt-6.3-astra", api_key="test-key")
    llm_model._ws = _FlakyWS([])  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content=[agents_llm.VideoContent(video=b"video")])

    extra: dict = {}
    async with llm_model.chat(
        chat_ctx=chat_ctx,
        tools=[openai_tools.VideoRead()],
        conn_options=APIConnectOptions(max_retry=1, retry_interval=0, timeout=5.0),
    ) as stream:
        async for chunk in stream:
            if chunk.delta and chunk.delta.extra:
                extra.update(chunk.delta.extra)
    await llm_model.aclose()

    assert llm_model._ws.attempts == 2  # type: ignore[union-attr]
    assert "video_items" not in extra.get("openai", {})


@pytest.mark.parametrize(
    ("allowed", "expected_choice"),
    [
        (
            [{"type": "video_read"}, {"type": "web_search"}],
            {"type": "allowed_tools", "mode": "required", "tools": [{"type": "web_search"}]},
        ),
        ([{"type": "video_read"}], None),
    ],
    ids=["keeps-the-rest", "none-left"],
)
async def test_dropping_video_read_filters_allowed_tools(
    allowed: list[dict], expected_choice: dict | None
) -> None:
    ws = _ScriptedResponsesWS([[_output_message("ok")]])
    llm_model = ResponsesLLM(model="gpt-4.1", api_key="test-key")
    llm_model._ws = ws  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="hi")
    choice = {"type": "allowed_tools", "mode": "required", "tools": allowed}

    async with llm_model.chat(
        chat_ctx=chat_ctx,
        tools=[openai_tools.VideoRead(), openai_tools.WebSearch()],
        extra_kwargs={"tool_choice": choice},
    ) as stream:
        async for _ in stream:
            pass
    await llm_model.aclose()

    payload = ws.payloads[0]
    assert [t["type"] for t in payload["tools"]] == ["web_search"]
    assert payload.get("tool_choice") == expected_choice


async def test_video_read_with_function_tools_fails_before_sending() -> None:
    @function_tool
    async def lookup_order(order_id: str) -> str:
        """Look up an order."""
        return "shipped"

    ws = _ScriptedResponsesWS([[_output_message("ok")]])
    llm_model = ResponsesLLM(model="gpt-6.3-astra", api_key="test-key")
    llm_model._ws = ws  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content=[agents_llm.VideoContent(video=b"video"), "hi"])

    with pytest.raises(APIError, match="VideoRead can't be combined with function tools"):
        async with llm_model.chat(
            chat_ctx=chat_ctx,
            tools=[openai_tools.VideoRead(), lookup_order],
            conn_options=APIConnectOptions(max_retry=0, timeout=5.0),
        ) as stream:
            async for _ in stream:
                pass
    await llm_model.aclose()

    assert ws.payloads == []


_SAME = "Tell me about a project."


@pytest.mark.parametrize(
    ("items", "spoken"),
    [
        (
            [_phase_message("c", "commentary", _SAME), _phase_message("f", "final_answer", _SAME)],
            _SAME,
        ),
        (
            [_phase_message("c", "commentary", "Hmm."), _phase_message("f", "final_answer", _SAME)],
            _SAME,
        ),
        (
            [_phase_message("c", "commentary", _SAME), _phase_message("f", "final_answer", "")],
            _SAME,
        ),
        ([_phase_message("m", None, _SAME)], _SAME),
        (
            [
                _phase_message("c", "commentary", _SAME),
                _output_function_call("call_1", "lookup"),
                _phase_message("f", "final_answer", _SAME),
            ],
            _SAME,
        ),
    ],
    ids=["same", "different", "empty-final", "no-phase", "final-after-tool-call"],
)
async def test_one_message_per_response_is_spoken(items: list[dict], spoken: str) -> None:
    """A commentary message is spoken only when no final answer text follows it."""
    llm_model = ResponsesLLM(model="gpt-4.1", api_key="test-key")
    llm_model._ws = _ReplayResponsesWS(_stream_frames(items))  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="Hi")

    async with llm_model.chat(chat_ctx=chat_ctx) as stream:
        text = "".join([c.delta.content async for c in stream if c.delta and c.delta.content])
    await llm_model.aclose()

    assert text == spoken


async def test_chained_request_after_commentary_and_final_answer() -> None:
    """The stored reply matches the previous output, so the next request chains."""
    pair = [_phase_message("c", "commentary", _SAME), _phase_message("f", "final_answer", _SAME)]
    ws = _ScriptedResponsesWS([pair, []])
    llm_model = ResponsesLLM(model="gpt-4.1", api_key="test-key")
    llm_model._ws = ws  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="Hi")

    for reply in (_SAME, None):
        async with llm_model.chat(chat_ctx=chat_ctx) as stream:
            async for _ in stream:
                pass
        if reply:
            chat_ctx.add_message(role="assistant", content=reply)
            chat_ctx.add_message(role="user", content="A voice agent.")
    await llm_model.aclose()

    assert ws.payloads[1]["previous_response_id"] == "resp_1"


async def test_released_commentary_is_not_retried() -> None:
    """A failure after released commentary does not request the reply again."""

    class _FailAfterReplayWS(_ReplayResponsesWS):
        def generate_response(self, payload: dict, **kwargs: object):  # noqa: ANN202
            frames = super().generate_response(payload, **kwargs)  # type: ignore[arg-type]

            async def _replay():  # noqa: ANN202
                async for frame in frames:
                    yield frame
                raise aiohttp.ClientConnectionError("reset")

            return _replay()

    items = [_phase_message("c", "commentary", _SAME), _phase_message("f", "final_answer", "")]
    ws = _FailAfterReplayWS(_stream_frames(items))
    llm_model = ResponsesLLM(model="gpt-4.1", api_key="test-key")
    llm_model._ws = ws  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="Hi")

    with pytest.raises(APIConnectionError):
        async with llm_model.chat(
            chat_ctx=chat_ctx, conn_options=APIConnectOptions(max_retry=2, retry_interval=0)
        ) as stream:
            async for _ in stream:
                pass
    await llm_model.aclose()

    assert ws.attempts == 1


def _function_call_done(status: str | None, arguments: str) -> dict:
    item = {**_output_function_call("call_1", "set_temperature"), "arguments": arguments}
    if status is None:
        del item["status"]
    else:
        item["status"] = status
    return {
        "type": "response.output_item.done",
        "sequence_number": 1,
        "output_index": 0,
        "item": item,
    }


async def _replay_tool_calls(
    transport_kind: str, frames: list[dict]
) -> tuple[list[agents_llm.FunctionToolCall], Exception | None]:
    if transport_kind == "websocket":
        llm_model = ResponsesLLM(model="gpt-4.1", api_key="test-key")
        llm_model._ws = _ReplayResponsesWS(frames)  # type: ignore[assignment]
    else:
        client = MagicMock()
        client._base_url = httpx.URL("https://api.openai.com/v1")
        events = [LLMStream._parse_ws_event(object(), f) for f in frames]  # type: ignore[arg-type]
        client.responses.create = AsyncMock(side_effect=lambda **_: _ReplayHTTPStream(events))
        llm_model = ResponsesLLM(model="gpt-4.1", client=client, use_websocket=False)
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="Set the temperature to 21 degrees.")

    tool_calls: list[agents_llm.FunctionToolCall] = []
    error: Exception | None = None
    try:
        async with llm_model.chat(
            chat_ctx=chat_ctx, conn_options=APIConnectOptions(max_retry=0)
        ) as stream:
            async for chunk in stream:
                if chunk.delta:
                    tool_calls.extend(chunk.delta.tool_calls)
    except APIStatusError as e:
        error = e
    finally:
        await llm_model.aclose()
    return tool_calls, error


@pytest.mark.parametrize("transport_kind", ["websocket", "http"])
@pytest.mark.parametrize("status", ["incomplete", "in_progress"])
async def test_function_call_cut_off_by_incomplete_response_is_not_emitted(
    transport_kind: str, status: str
) -> None:
    """A call truncated by max_output_tokens must not reach the tool executor, where
    JSON repair would turn `{"temperature": 2` into a callable `{"temperature": 2}`."""
    frames = [
        _RESPONSE_CREATED,
        _function_call_done(status, '{"temperature": 2'),
        _response_incomplete("max_output_tokens"),
    ]

    tool_calls, error = await _replay_tool_calls(transport_kind, frames)

    assert tool_calls == []
    assert isinstance(error, APIStatusError)
    assert "max_output_tokens" in error.message


@pytest.mark.parametrize("transport_kind", ["websocket", "http"])
@pytest.mark.parametrize("status", ["completed", None], ids=["completed", "no-status"])
async def test_completed_function_call_is_emitted(transport_kind: str, status: str | None) -> None:
    frames = [
        _RESPONSE_CREATED,
        _function_call_done(status, '{"temperature": 21}'),
        {
            "type": "response.completed",
            "sequence_number": 2,
            "response": {**_RESPONSE_CREATED["response"], "status": "completed"},
        },
    ]

    tool_calls, error = await _replay_tool_calls(transport_kind, frames)

    assert error is None
    assert [(c.name, c.arguments) for c in tool_calls] == [
        ("set_temperature", '{"temperature": 21}')
    ]


async def test_a_video_path_is_uploaded_once_and_deleted_on_close(
    fake_files: MagicMock, tmp_path
) -> None:  # noqa: ANN001
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    ws = _ScriptedResponsesWS([[_output_message("A cat.")], [_output_message("Yes.")]])
    llm_model = ResponsesLLM(model="gpt-6.3-astra", api_key="test-key", store=False)
    llm_model._ws = ws  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content=[agents_llm.VideoContent(video=clip), "hi"])

    extra = await _video_turn(llm_model, chat_ctx)
    chat_ctx.add_message(role="assistant", content="A cat.", extra=extra)
    chat_ctx.add_message(role="user", content="Is it moving?")
    await _video_turn(llm_model, chat_ctx)

    # one upload, named and typed from the path, referenced by both requests
    fake_files.create.assert_awaited_once_with(
        file=("clip.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4"), purpose="user_data"
    )
    for payload in ws.payloads:
        assert payload["input"][0]["content"][0] == {
            "type": "input_video_reference",
            "execution": "server",
            "file_id": "file-abc123",
        }
    fake_files.delete.assert_not_awaited()
    await llm_model.aclose()
    fake_files.delete.assert_awaited_once_with("file-abc123")


async def test_a_missing_video_file_fails_before_sending(tmp_path) -> None:  # noqa: ANN001
    ws = _ScriptedResponsesWS([[_output_message("ok")]])
    llm_model = ResponsesLLM(model="gpt-6.3-astra", api_key="test-key")
    llm_model._ws = ws  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    missing = tmp_path / "missing.mp4"
    chat_ctx.add_message(role="user", content=[agents_llm.VideoContent(video=missing), "hi"])

    with pytest.raises(APIError, match="can't read video file") as exc_info:
        await _video_turn(llm_model, chat_ctx)
    await llm_model.aclose()

    assert exc_info.value.retryable is False
    assert ws.payloads == []


async def test_an_llm_that_cant_upload_sends_requests_without_the_video(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # e.g. the inference gateway, which shares the engine but has no file store
    monkeypatch.setattr(responses_engine, "_warned_video_upload", set())
    monkeypatch.setattr(ResponsesLLM, "_upload_video", None)
    ws = _ScriptedResponsesWS([[_output_message("ok")]])
    llm_model = ResponsesLLM(model="gpt-6.3-astra", api_key="test-key")
    llm_model._ws = ws  # type: ignore[assignment]
    chat_ctx = agents_llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content=[agents_llm.VideoContent(video=b"video"), "hi"])

    await _video_turn(llm_model, chat_ctx)
    await llm_model.aclose()

    assert ws.payloads[0]["input"] == [{"role": "user", "content": "hi"}]
    assert "this LLM can't upload videos; sending requests without them" in caplog.text


@pytest.mark.parametrize(
    ("ws_url", "rest_url"),
    [
        (None, "https://api.openai.com/v1/"),
        ("wss://proxy.example/v1/responses", "https://proxy.example/v1/"),
        ("ws://localhost:8080/v1/responses", "http://localhost:8080/v1/"),
    ],
)
async def test_videos_upload_to_the_rest_base_behind_the_websocket(
    ws_url: str | None, rest_url: str
) -> None:
    kwargs = {"base_url": ws_url} if ws_url else {}
    llm_model = ResponsesLLM(model="gpt-6.3-astra", api_key="test-key", **kwargs)
    try:
        client = _get_files_client(llm_model)
        assert str(client.base_url) == rest_url
        assert _get_files_client(llm_model) is client
    finally:
        await llm_model.aclose()
