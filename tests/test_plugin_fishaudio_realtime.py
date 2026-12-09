from __future__ import annotations

import asyncio
import base64
import contextlib
from collections.abc import AsyncIterator
from typing import Any

import aiohttp
import pytest
from multidict import CIMultiDict, CIMultiDictProxy
from openai.types.realtime import (
    ResponseAudioDeltaEvent,
    ResponseCreatedEvent,
    ResponseDoneEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
)
from yarl import URL

from livekit.agents import APIConnectOptions, APIStatusError, llm
from livekit.agents.utils.aio.channel import ChanEmpty
from livekit.plugins.fishaudio.realtime import RealtimeModel, RealtimeSession

pytestmark = pytest.mark.unit


class _NeverConnects:
    """An HTTP session whose socket never opens, so the session only queues events."""

    def __init__(self) -> None:
        self.connect_attempts = 0

    async def ws_connect(self, url: str, **_kwargs: Any) -> Any:
        self.connect_attempts += 1
        await asyncio.Event().wait()


class _RefusesKey:
    """An HTTP session that answers the handshake the way Fish Audio refuses a key."""

    def __init__(self) -> None:
        self.connect_attempts = 0

    async def ws_connect(self, url: str, **_kwargs: Any) -> Any:
        self.connect_attempts += 1
        request_info = aiohttp.RequestInfo(URL(url), "GET", CIMultiDictProxy(CIMultiDict()))
        headers = CIMultiDictProxy(CIMultiDict({"x-fish-error-code": "feature_required"}))
        raise aiohttp.WSServerHandshakeError(
            request_info,
            (),
            status=403,
            message="Invalid response status",
            headers=headers,
        )


@pytest.fixture
async def open_session() -> AsyncIterator[Any]:
    sessions: list[RealtimeSession] = []

    def _open(http: Any = None, **kwargs: Any) -> RealtimeSession:
        http_session = http if http is not None else _NeverConnects()
        model = RealtimeModel(api_key="fake", http_session=http_session, **kwargs)
        session = model.session()
        sessions.append(session)
        return session

    yield _open

    for session in sessions:
        # the socket never opens, so there is no connection attempt to wait out
        session._main_atask.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await session.aclose()


def _queued(session: RealtimeSession) -> list[dict[str, Any]]:
    events = []
    while True:
        try:
            event = session._msg_ch.recv_nowait()
        except ChanEmpty:
            return events
        if not isinstance(event, dict):
            event = event.model_dump(by_alias=True, exclude_unset=True)
        events.append(event)


def _response_created(session: RealtimeSession, response_id: str = "resp_1") -> None:
    session._handle_response_created(
        ResponseCreatedEvent.construct(
            type="response.created",
            event_id="evt",
            response={"id": response_id, "object": "realtime.response", "output": []},
        )
    )


def _arguments_done(session: RealtimeSession, call_id: str = "call_1") -> None:
    session._on_fish_server_event(
        {
            "type": "response.function_call_arguments.done",
            "item_id": "item_call",
            "call_id": call_id,
            "name": "get_weather",
            "arguments": '{"city": "Vancouver"}',
        }
    )


def _function_calls(generation: llm.GenerationCreatedEvent) -> list[llm.FunctionCall]:
    calls = []
    while True:
        try:
            calls.append(generation.function_stream.recv_nowait())  # type: ignore[attr-defined]
        except ChanEmpty:
            return calls


def test_capabilities() -> None:
    model = RealtimeModel(api_key="fake")
    capabilities = model.capabilities

    assert model.model == "fish-realtime-v1-mini"
    assert capabilities.turn_detection is True
    assert capabilities.can_disable_turn_detection is False
    assert capabilities.user_transcription is True
    # the server continues the reply after a tool result, so the framework must not ask
    assert capabilities.auto_tool_reply_generation is True
    assert capabilities.per_response_tool_choice is False


def test_api_key_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FISH_API_KEY", raising=False)
    with pytest.raises(ValueError, match="FISH_API_KEY"):
        RealtimeModel()


async def test_session_update_carries_the_fish_settings(open_session: Any) -> None:
    session = open_session()

    first = _queued(session)[0]

    assert first["type"] == "session.update"
    assert first["session"] == {
        "type": "realtime",
        "audio": {
            "input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "turn_detection": {"type": "server_vad"},
            },
            "output": {"format": {"type": "audio/pcm", "rate": 24000}},
        },
        "fish": {
            "input_transcription": True,
            "clock": "wall",
            "language": "en",
            "client_tool_fixes": True,
        },
    }


async def test_session_update_carries_the_options_given(open_session: Any) -> None:
    session = open_session(
        voice="0123456789abcdef0123456789abcdef",
        language="zh",
        clock="input",
        input_transcription=False,
        client_tool_fixes=False,
    )

    first = _queued(session)[0]

    assert first["session"]["audio"]["output"]["voice"] == "0123456789abcdef0123456789abcdef"
    assert first["session"]["fish"] == {
        "input_transcription": False,
        "clock": "input",
        "language": "zh",
        "client_tool_fixes": False,
    }
    assert session.capabilities.user_transcription is False


async def test_url_carries_the_model(open_session: Any) -> None:
    session = open_session()

    url, headers = session._create_ws_url_and_headers()

    assert url == "wss://api.fish.audio/v1/realtime?model=fish-realtime-v1-mini"
    assert headers["Authorization"] == "Bearer fake"


async def test_instructions_and_tools_updates_keep_only_what_the_server_reads(
    open_session: Any,
) -> None:
    @llm.function_tool
    async def get_weather(city: str) -> str:
        """Get the current weather for a city."""
        return "sunny"

    session = open_session()
    _queued(session)

    await session.update_instructions("Be brief.")
    await session.update_tools([get_weather])
    instructions_update, tools_update = _queued(session)

    assert set(instructions_update["session"]) == {"type", "instructions", "fish"}
    assert instructions_update["session"]["instructions"] == "Be brief."
    assert set(tools_update["session"]) == {"type", "tools", "fish"}
    tool = tools_update["session"]["tools"][0]
    assert tool["type"] == "function"
    assert tool["name"] == "get_weather"
    assert tool["parameters"]["required"] == ["city"]


async def test_function_call_runs_when_its_arguments_are_done(open_session: Any) -> None:
    session = open_session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    _response_created(session)

    _arguments_done(session)

    calls = _function_calls(generations[0])
    assert len(calls) == 1
    assert calls[0].call_id == "call_1"
    assert calls[0].name == "get_weather"
    assert calls[0].arguments == '{"city": "Vancouver"}'


async def test_function_call_announced_twice_runs_once(open_session: Any) -> None:
    session = open_session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    _response_created(session)

    _arguments_done(session)
    session._handle_response_output_item_done(
        ResponseOutputItemDoneEvent.construct(
            type="response.output_item.done",
            event_id="evt",
            response_id="resp_1",
            output_index=0,
            item={
                "type": "function_call",
                "id": "item_call",
                "call_id": "call_1",
                "name": "get_weather",
                "arguments": '{"city": "Vancouver"}',
            },
        )
    )

    assert len(_function_calls(generations[0])) == 1


async def test_function_call_outside_a_response_is_dropped(open_session: Any) -> None:
    session = open_session()

    _arguments_done(session)

    assert session._delivered_call_ids == set()


async def test_response_without_metadata_answers_the_waiting_generate_reply(
    open_session: Any,
) -> None:
    session = open_session()
    _queued(session)

    reply = session.generate_reply(instructions="Greet the user.")
    _response_created(session)

    generation = await asyncio.wait_for(reply, timeout=1.0)
    assert generation.user_initiated is True
    assert generation.response_id == "resp_1"
    sent = _queued(session)[0]
    assert sent["type"] == "response.create"


async def test_response_with_nothing_waiting_is_the_servers_own(open_session: Any) -> None:
    session = open_session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)

    _response_created(session)

    assert generations[0].user_initiated is False


async def test_refused_key_is_not_retried() -> None:
    http = _RefusesKey()
    conn_options = APIConnectOptions(max_retry=3, retry_interval=0.01, timeout=1.0)
    model = RealtimeModel(api_key="fake", http_session=http, conn_options=conn_options)  # type: ignore[arg-type]
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)

    with pytest.raises(APIStatusError):
        await asyncio.wait_for(session._main_atask, timeout=1.0)

    assert http.connect_attempts == 1
    assert len(errors) == 1
    assert errors[0].recoverable is False
    error = errors[0].error
    assert isinstance(error, APIStatusError)
    assert error.status_code == 403
    assert error.body == {"code": "feature_required"}
    with contextlib.suppress(APIStatusError):
        await session.aclose()


def _server_event(session: RealtimeSession, event: dict[str, Any]) -> None:
    """Deliver an event the way the socket reader does: the raw hook, then its handler."""
    session.emit("openai_server_event_received", event)
    event_type = event["type"]
    if event_type == "response.created":
        session._handle_response_created(ResponseCreatedEvent.construct(**event))
    elif event_type == "response.output_item.added":
        session._handle_response_output_item_added(ResponseOutputItemAddedEvent.construct(**event))
    elif event_type == "response.output_audio.delta":
        session._handle_response_audio_delta(ResponseAudioDeltaEvent.construct(**event))
    elif event_type == "response.output_item.done":
        session._handle_response_output_item_done(ResponseOutputItemDoneEvent.construct(**event))
    elif event_type == "response.done":
        session._handle_response_done(ResponseDoneEvent.construct(**event))


def _reply_events(response_id: str, item_id: str) -> list[dict[str, Any]]:
    message = {"id": item_id, "type": "message", "role": "assistant", "content": []}
    audio = base64.b64encode(bytes(480)).decode()
    return [
        {"type": "response.created", "event_id": "e", "response": {"id": response_id}},
        {
            "type": "response.output_item.added",
            "event_id": "e",
            "response_id": response_id,
            "output_index": 0,
            "item": message,
        },
        {
            "type": "response.output_audio.delta",
            "event_id": "e",
            "response_id": response_id,
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
            "delta": audio,
        },
        {
            "type": "response.output_item.done",
            "event_id": "e",
            "response_id": response_id,
            "output_index": 0,
            "item": message,
        },
        {
            "type": "response.done",
            "event_id": "e",
            "response": {"id": response_id, "status": "completed"},
        },
    ]


def _mirror(session: RealtimeSession) -> list[tuple[str, str]]:
    items = []
    for item in session.chat_ctx.items:
        items.append((item.id, item.type))
    return items


async def test_items_the_server_adds_are_mirrored_in_order(open_session: Any) -> None:
    # the server sends no conversation.item.added: the mirror is built from what it does send
    session = open_session()

    _server_event(session, {"type": "input_audio_buffer.committed", "item_id": "item_user"})
    for event in _reply_events("resp_1", "item_reply"):
        _server_event(session, event)

    assert _mirror(session) == [("item_user", "message"), ("item_reply", "message")]
    user_item = session.chat_ctx.items[0]
    assert isinstance(user_item, llm.ChatMessage)
    assert user_item.role == "user"


async def test_tool_result_keeps_the_call_id_and_is_confirmed_by_item_created(
    open_session: Any,
) -> None:
    session = open_session()
    _queued(session)
    call_id = "call_0532b63ae73d4a468bb2527320e72d0b"
    chat_ctx = llm.ChatContext.empty()
    chat_ctx.items.append(
        llm.FunctionCallOutput(
            id="item_result", call_id=call_id, name="get_weather", output="sunny", is_error=False
        )
    )

    update = asyncio.create_task(session.update_chat_ctx(chat_ctx))
    await asyncio.sleep(0)
    sent = _queued(session)[0]
    _server_event(session, {"type": "conversation.item.created", "item": sent["item"]})
    await asyncio.wait_for(update, timeout=1.0)

    assert sent["type"] == "conversation.item.create"
    # longer than OpenAI's 32 characters, and the server matches it exactly
    assert sent["item"]["call_id"] == call_id
    assert _mirror(session) == [("item_result", "function_call_output")]


async def test_items_are_never_deleted(open_session: Any) -> None:
    session = open_session()
    _server_event(session, {"type": "input_audio_buffer.committed", "item_id": "item_user"})
    _queued(session)

    await session.update_chat_ctx(llm.ChatContext.empty())
    session.truncate(message_id="item_user", modalities=["audio", "text"], audio_end_ms=0)

    assert _queued(session) == []
    assert _mirror(session) == [("item_user", "message")]


async def test_response_that_starts_early_waits_for_the_one_being_spoken(
    open_session: Any,
) -> None:
    # the reply to a tool result is created while the reply that called the tool still plays
    session = open_session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    first = _reply_events("resp_1", "item_1")
    second = _reply_events("resp_2", "item_2")

    for event in first[:3]:
        _server_event(session, event)
    for event in second[:3]:
        _server_event(session, event)
    assert len(generations) == 1

    for event in first[3:]:
        _server_event(session, event)
    assert len(generations) == 2
    assert generations[1].response_id == "resp_2"

    for event in second[3:]:
        _server_event(session, event)
    assert session._current_generation is None
    assert session._deferred_events == []

    message_ids = []
    for generation in generations:
        message = await asyncio.wait_for(generation.message_stream.__anext__(), timeout=1.0)
        frames = [frame async for frame in message.audio_stream]
        message_ids.append((message.message_id, len(frames)))
    assert message_ids == [("item_1", 1), ("item_2", 1)]
