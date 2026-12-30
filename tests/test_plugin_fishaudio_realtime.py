from __future__ import annotations

import asyncio
import base64
import contextlib
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import aiohttp
import pytest
from multidict import CIMultiDict, CIMultiDictProxy
from openai.types.realtime import (
    ConversationItemAdded,
    ConversationItemCreateEvent,
    ConversationItemDeletedEvent,
    ResponseAudioDeltaEvent,
    ResponseCreatedEvent,
    ResponseDoneEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseTextDeltaEvent,
)
from openai.types.realtime.realtime_audio_input_turn_detection import SemanticVad
from yarl import URL

from livekit.agents import APIConnectOptions, APIError, APIStatusError, llm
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

    def _open(
        http: Any = None, turn_detection_disabled: bool = False, **kwargs: Any
    ) -> RealtimeSession:
        http_session = http if http is not None else _NeverConnects()
        model = RealtimeModel(api_key="fake", http_session=http_session, **kwargs)
        session = model.session(turn_detection_disabled=turn_detection_disabled)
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

    assert model.model == "realtime-1-mini"
    assert capabilities.turn_detection is True
    assert capabilities.can_disable_turn_detection is True
    assert capabilities.user_transcription is True
    # the server continues the reply after a tool result, so the framework must not ask
    assert capabilities.auto_tool_reply_generation is True
    assert capabilities.per_response_tool_choice is False


def test_api_key_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FISH_API_KEY", raising=False)
    with pytest.raises(ValueError, match="FISH_API_KEY"):
        RealtimeModel()


def test_empty_api_key_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    # the base would fall back to OPENAI_API_KEY and send it to Fish Audio
    monkeypatch.setenv("FISH_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-for-fish")
    with pytest.raises(ValueError, match="FISH_API_KEY"):
        RealtimeModel()


async def test_azure_settings_in_the_environment_are_ignored(
    open_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_VERSION", "2024-10-01-preview")
    session = open_session()

    url, headers = session._create_ws_url_and_headers()

    assert url == "wss://api.fish.audio/v1/realtime?model=realtime-1-mini"
    assert headers["Authorization"] == "Bearer fake"
    assert "api-key" not in headers


def test_turn_detection_the_caller_set_is_not_turned_off() -> None:
    # detecting turns without answering them is a setting, not a request for manual turns
    detect_only = SemanticVad(type="semantic_vad", create_response=False)
    model = RealtimeModel(api_key="fake", turn_detection=detect_only)

    assert model.capabilities.can_disable_turn_detection is False


async def test_session_update_carries_the_fish_settings(open_session: Any) -> None:
    session = open_session()

    first = _queued(session)[0]

    assert first["type"] == "session.update"
    assert first["session"] == {
        "type": "realtime",
        "output_modalities": ["audio"],
        "audio": {
            "input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "turn_detection": {"type": "semantic_vad"},
                "transcription": {},
            },
            "output": {"format": {"type": "audio/pcm", "rate": 24000}},
        },
        "fish": {"clock": "wall"},
    }


async def test_session_update_carries_the_options_given(open_session: Any) -> None:
    session = open_session(
        voice="0123456789abcdef0123456789abcdef",
        language="ja",
        clock="input",
        input_transcription=False,
        turn_detection=SemanticVad(type="semantic_vad", eagerness="low"),
    )

    first = _queued(session)[0]

    assert first["session"]["audio"]["output"]["voice"] == "0123456789abcdef0123456789abcdef"
    audio_input = first["session"]["audio"]["input"]
    assert audio_input["turn_detection"] == {"type": "semantic_vad", "eagerness": "low"}
    # null turns transcripts off; leaving it out would keep the server's setting
    assert audio_input["transcription"] is None
    assert first["session"]["fish"] == {"clock": "input", "language": "ja"}
    assert session.capabilities.user_transcription is False


@pytest.mark.parametrize(("given", "sent"), [("en_us", "en-US"), ("english", "en")])
async def test_language_is_sent_as_a_bcp47_tag(open_session: Any, given: str, sent: str) -> None:
    session = open_session(language=given)

    first = _queued(session)[0]

    assert first["session"]["fish"]["language"] == sent


async def test_session_without_turn_detection_tells_the_server(open_session: Any) -> None:
    session = open_session(turn_detection_disabled=True)

    first = _queued(session)[0]

    assert first["session"]["audio"]["input"]["turn_detection"] is None
    assert session.capabilities.turn_detection is False


async def test_url_carries_the_model(open_session: Any) -> None:
    session = open_session()

    url, headers = session._create_ws_url_and_headers()

    assert url == "wss://api.fish.audio/v1/realtime?model=realtime-1-mini"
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


async def test_function_call_of_a_held_response_waits_for_the_one_speaking(
    open_session: Any,
) -> None:
    session = open_session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    _response_created(session, "resp_1")
    _response_created(session, "resp_2")

    session._handle_response_output_item_done(
        ResponseOutputItemDoneEvent.construct(
            type="response.output_item.done",
            event_id="evt",
            response_id="resp_2",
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

    assert len(generations) == 1
    assert _function_calls(generations[0]) == []


async def test_response_without_metadata_is_not_taken_for_a_waiting_generate_reply(
    open_session: Any,
) -> None:
    # the server echoes the metadata of response.create, so a response without it is its own
    session = open_session()
    _queued(session)
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)

    reply = session.generate_reply(instructions="Greet the user.")
    _response_created(session)

    assert generations[0].user_initiated is False
    assert reply.done() is False
    reply.cancel()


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
    if event_type == "conversation.item.added":
        session._handle_conversion_item_added(ConversationItemAdded.construct(**event))
    elif event_type == "conversation.item.deleted":
        session._handle_conversion_item_deleted(ConversationItemDeletedEvent.construct(**event))
    elif event_type == "response.created":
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


def _item_added(item_id: str, role: str) -> dict[str, Any]:
    item = {"id": item_id, "type": "message", "role": role, "content": []}
    return {
        "type": "conversation.item.added",
        "event_id": "evt",
        "item": item,
        "previous_item_id": None,
    }


async def test_items_without_a_previous_item_go_at_the_end(open_session: Any) -> None:
    # previous_item_id is always null, which the base reads as "first"
    session = open_session()

    _server_event(session, _item_added("item_user", "user"))
    _server_event(session, _item_added("item_reply", "assistant"))
    _server_event(session, _item_added("item_user_2", "user"))

    assert _mirror(session) == [
        ("item_user", "message"),
        ("item_reply", "message"),
        ("item_user_2", "message"),
    ]


async def test_tool_result_keeps_the_call_id(open_session: Any) -> None:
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
    added = {
        "type": "conversation.item.added",
        "event_id": "evt",
        "item": sent["item"],
        "previous_item_id": None,
    }
    _server_event(session, added)
    await asyncio.wait_for(update, timeout=1.0)

    assert sent["type"] == "conversation.item.create"
    # longer than OpenAI's 32 characters, and the server matches it exactly
    assert sent["item"]["call_id"] == call_id
    assert _mirror(session) == [("item_result", "function_call_output")]


async def test_item_removed_from_the_chat_context_is_deleted(open_session: Any) -> None:
    session = open_session()
    _server_event(session, _item_added("item_user", "user"))
    _queued(session)

    update = asyncio.create_task(session.update_chat_ctx(llm.ChatContext.empty()))
    await asyncio.sleep(0)
    sent = _queued(session)[0]
    deleted = {"type": "conversation.item.deleted", "event_id": "evt", "item_id": "item_user"}
    _server_event(session, deleted)
    await asyncio.wait_for(update, timeout=1.0)

    assert sent["type"] == "conversation.item.delete"
    assert sent["item_id"] == "item_user"
    assert _mirror(session) == []


async def test_reply_nobody_heard_is_left_for_the_server_to_cut(open_session: Any) -> None:
    session = open_session()
    for event in _reply_events("resp_1", "item_reply")[:3]:
        _server_event(session, event)
    _queued(session)

    session.truncate(message_id="item_reply", modalities=["audio", "text"], audio_end_ms=0)

    assert _queued(session) == []


async def test_reply_the_server_cancelled_is_left_for_it_to_cut(open_session: Any) -> None:
    session = open_session()
    events = _reply_events("resp_1", "item_reply")
    for event in events[:4]:
        _server_event(session, event)
    cancelled = {"id": "resp_1", "object": "realtime.response", "status": "cancelled"}
    _server_event(session, {"type": "response.done", "event_id": "evt", "response": cancelled})
    _queued(session)

    session.truncate(message_id="item_reply", modalities=["audio", "text"], audio_end_ms=0)

    assert _queued(session) == []


async def test_finished_reply_nobody_heard_is_deleted(open_session: Any) -> None:
    # the server keeps a reply it finished as said
    session = open_session()
    for event in _reply_events("resp_1", "item_reply"):
        _server_event(session, event)
    _queued(session)

    session.truncate(message_id="item_reply", modalities=["audio", "text"], audio_end_ms=0)

    sent = _queued(session)
    assert [event["type"] for event in sent] == ["conversation.item.delete"]
    assert sent[0]["item_id"] == "item_reply"


async def test_response_that_starts_before_the_tool_result_waits_for_it(
    open_session: Any,
) -> None:
    # the server starts the next response before the tool has returned; the session sends
    # tool results only once nothing is speaking, so that response must not start yet
    session = open_session()
    _queued(session)
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    call_id = "call_0532b63ae73d4a468bb2527320e72d0b"
    call = {
        "id": "item_call",
        "type": "function_call",
        "call_id": call_id,
        "name": "get_weather",
        "arguments": "{}",
    }
    done = {"id": "resp_1", "object": "realtime.response", "status": "completed", "output": []}

    _server_event(session, {"type": "response.created", "event_id": "evt", "response": done})
    _server_event(
        session,
        {
            "type": "response.output_item.done",
            "event_id": "evt",
            "response_id": "resp_1",
            "output_index": 0,
            "item": call,
        },
    )
    _server_event(session, {"type": "response.done", "event_id": "evt", "response": done})
    for event in _reply_events("resp_2", "item_reply")[:3]:
        _server_event(session, event)

    assert len(generations) == 1

    chat_ctx = llm.ChatContext.empty()
    chat_ctx.items.append(
        llm.FunctionCallOutput(
            id="item_result", call_id=call_id, name="get_weather", output="sunny", is_error=False
        )
    )
    update = asyncio.create_task(session.update_chat_ctx(chat_ctx))
    await asyncio.sleep(0)
    sent = _queued(session)[0]
    added = {
        "type": "conversation.item.added",
        "event_id": "evt",
        "item": sent["item"],
        "previous_item_id": None,
    }
    _server_event(session, added)
    await asyncio.wait_for(update, timeout=1.0)

    assert len(generations) == 2
    assert generations[1].response_id == "resp_2"


def _tool_call_response(session: RealtimeSession, call_id: str) -> None:
    """A response that only calls a tool, start to finish."""
    call = {
        "id": "item_call",
        "type": "function_call",
        "call_id": call_id,
        "name": "get_weather",
        "arguments": "{}",
    }
    done = {"id": "resp_1", "object": "realtime.response", "status": "completed", "output": []}
    _server_event(session, {"type": "response.created", "event_id": "evt", "response": done})
    item_done = {
        "type": "response.output_item.done",
        "event_id": "evt",
        "response_id": "resp_1",
        "output_index": 0,
        "item": call,
    }
    _server_event(session, item_done)
    _server_event(session, {"type": "response.done", "event_id": "evt", "response": done})


async def test_held_response_the_server_cancels_is_never_played(open_session: Any) -> None:
    # the caller cuts in while the tool runs: the server cancels the reply it had started
    # and answers the caller in a new one
    session = open_session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)

    _tool_call_response(session, "call_0532b63ae73d4a468bb2527320e72d0b")
    held = _reply_events("resp_2", "item_held")
    for event in held[:3]:
        _server_event(session, event)
    cancelled = {"id": "resp_2", "object": "realtime.response", "status": "cancelled"}
    _server_event(session, {"type": "response.done", "event_id": "evt", "response": cancelled})
    for event in _reply_events("resp_3", "item_answer")[:3]:
        _server_event(session, event)

    response_ids = []
    for generation in generations:
        response_ids.append(generation.response_id)
    assert response_ids == ["resp_1", "resp_3"]


async def test_requested_reply_does_not_wait_for_the_tool_result(open_session: Any) -> None:
    session = open_session()
    _queued(session)
    _tool_call_response(session, "call_0532b63ae73d4a468bb2527320e72d0b")

    reply = session.generate_reply(instructions="Read out the checklist.")
    sent = _queued(session)[0]
    client_event_id = sent["response"]["metadata"]["client_event_id"]
    created = {
        "id": "resp_2",
        "object": "realtime.response",
        "output": [],
        "metadata": {"client_event_id": client_event_id},
    }
    _server_event(session, {"type": "response.created", "event_id": "evt", "response": created})

    generation = await asyncio.wait_for(reply, timeout=1.0)
    assert generation.response_id == "resp_2"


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


async def test_reply_to_the_user_during_a_tool_call_is_not_held(open_session: Any) -> None:
    # the user speaks while the tool runs: the server answers them before it has the result
    session = open_session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)

    _tool_call_response(session, "call_0532b63ae73d4a468bb2527320e72d0b")
    _server_event(session, _item_added("item_user", "user"))
    for event in _reply_events("resp_2", "item_answer")[:3]:
        _server_event(session, event)

    response_ids = []
    for generation in generations:
        response_ids.append(generation.response_id)
    assert response_ids == ["resp_1", "resp_2"]


async def test_stray_response_done_does_not_end_the_reply_being_spoken(
    open_session: Any,
) -> None:
    session = open_session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)

    for event in _reply_events("resp_1", "item_1")[:3]:
        _server_event(session, event)
    for event in _reply_events("resp_2", "item_2")[:3]:
        _server_event(session, event)
    stray = {"id": "resp_old", "object": "realtime.response", "status": "cancelled"}
    _server_event(session, {"type": "response.done", "event_id": "evt", "response": stray})

    assert len(generations) == 1
    assert session._active_response_id == "resp_1"


async def test_tool_reply_held_before_the_user_spoke_still_waits_for_the_result(
    open_session: Any,
) -> None:
    # the tool reply starts while the reply that called the tool plays, then the user speaks:
    # the tool reply must not take the user's turn when it is replayed
    session = open_session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    call = {
        "id": "item_call",
        "type": "function_call",
        "call_id": "call_0532b63ae73d4a468bb2527320e72d0b",
        "name": "get_weather",
        "arguments": "{}",
    }
    done = {"id": "resp_1", "object": "realtime.response", "status": "completed", "output": []}

    _server_event(session, {"type": "response.created", "event_id": "evt", "response": done})
    item_done = {
        "type": "response.output_item.done",
        "event_id": "evt",
        "response_id": "resp_1",
        "output_index": 0,
        "item": call,
    }
    _server_event(session, item_done)
    for event in _reply_events("resp_2", "item_tool_reply")[:3]:
        _server_event(session, event)
    _server_event(session, _item_added("item_user", "user"))
    _server_event(session, {"type": "response.done", "event_id": "evt", "response": done})
    for event in _reply_events("resp_3", "item_answer")[:3]:
        _server_event(session, event)

    response_ids = []
    for generation in generations:
        response_ids.append(generation.response_id)
    assert response_ids == ["resp_1", "resp_3"]


async def test_turn_the_server_does_not_answer_does_not_release_the_tool_reply(
    open_session: Any,
) -> None:
    session = open_session(turn_detection=SemanticVad(type="semantic_vad", create_response=False))
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)

    _tool_call_response(session, "call_0532b63ae73d4a468bb2527320e72d0b")
    _server_event(session, _item_added("item_user", "user"))
    for event in _reply_events("resp_2", "item_tool_reply")[:3]:
        _server_event(session, event)

    assert len(generations) == 1


async def _send_tool_result(session: RealtimeSession, call_id: str) -> None:
    """Send a tool result the way the session does, and have the server add it."""
    chat_ctx = llm.ChatContext.empty()
    chat_ctx.items.append(
        llm.FunctionCallOutput(
            id="item_result", call_id=call_id, name="get_weather", output="sunny", is_error=False
        )
    )
    _queued(session)
    update = asyncio.create_task(session.update_chat_ctx(chat_ctx))
    await asyncio.sleep(0)
    sent = _queued(session)[0]
    added = {
        "type": "conversation.item.added",
        "event_id": "evt",
        "item": sent["item"],
        "previous_item_id": None,
    }
    _server_event(session, added)
    await asyncio.wait_for(update, timeout=1.0)


async def test_interrupt_cancels_a_held_reply(open_session: Any) -> None:
    # with turns the client ends, the server only hears of a cut from response.cancel
    session = open_session(turn_detection_disabled=True)
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    call_id = "call_0532b63ae73d4a468bb2527320e72d0b"

    _tool_call_response(session, call_id)
    held = _reply_events("resp_2", "item_held")
    for event in held[:3]:
        _server_event(session, event)
    _queued(session)
    session.interrupt()

    assert [event["type"] for event in _queued(session)] == ["response.cancel"]

    await _send_tool_result(session, call_id)
    for event in held[3:]:
        _server_event(session, event)
    for event in _reply_events("resp_3", "item_answer")[:3]:
        _server_event(session, event)

    response_ids = []
    for generation in generations:
        response_ids.append(generation.response_id)
    assert response_ids == ["resp_1", "resp_3"]


async def test_tool_call_of_a_discarded_response_does_not_hold_later_replies(
    open_session: Any,
) -> None:
    session = open_session()
    _queued(session)
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)

    reply = session.generate_reply(instructions="Read out the checklist.")
    client_event_id = _queued(session)[0]["response"]["metadata"]["client_event_id"]
    reply.cancel()
    await asyncio.sleep(0)
    discarded = {
        "id": "resp_1",
        "object": "realtime.response",
        "output": [],
        "metadata": {"client_event_id": client_event_id},
    }
    _server_event(session, {"type": "response.created", "event_id": "evt", "response": discarded})
    call = {
        "id": "item_call",
        "type": "function_call",
        "call_id": "call_0532b63ae73d4a468bb2527320e72d0b",
        "name": "get_weather",
        "arguments": "{}",
    }
    item_done = {
        "type": "response.output_item.done",
        "event_id": "evt",
        "response_id": "resp_1",
        "output_index": 0,
        "item": call,
    }
    _server_event(session, item_done)
    discarded["status"] = "cancelled"
    _server_event(session, {"type": "response.done", "event_id": "evt", "response": discarded})
    for event in _reply_events("resp_2", "item_answer")[:3]:
        _server_event(session, event)

    response_ids = []
    for generation in generations:
        response_ids.append(generation.response_id)
    assert response_ids == ["resp_2"]


@pytest.mark.virtual_time
async def test_reply_to_tool_results_is_not_discarded_for_an_ignored_generate_reply(
    open_session: Any,
) -> None:
    # the server ignores a response.create while it waits for tool results, then passes its
    # metadata onto the reply it continues with
    session = open_session()
    _queued(session)
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    call_id = "call_0532b63ae73d4a468bb2527320e72d0b"
    _tool_call_response(session, call_id)

    reply = session.generate_reply(instructions="Read out the checklist.")
    client_event_id = _queued(session)[0]["response"]["metadata"]["client_event_id"]
    await asyncio.sleep(10.5)
    with pytest.raises(llm.RealtimeError, match="timed out"):
        reply.result()
    await _send_tool_result(session, call_id)
    continuation = _reply_events("resp_2", "item_reply")
    continuation[0]["response"]["metadata"] = {"client_event_id": client_event_id}
    for event in continuation[:3]:
        _server_event(session, event)

    assert [generation.response_id for generation in generations] == ["resp_1", "resp_2"]
    assert _queued(session) == []


async def test_user_item_the_client_sent_does_not_release_the_tool_reply(
    open_session: Any,
) -> None:
    # a video frame arrives as a user item, but it is not a turn the server answers
    session = open_session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)

    _tool_call_response(session, "call_0532b63ae73d4a468bb2527320e72d0b")
    frame = {
        "type": "conversation.item.create",
        "item": {
            "id": "item_frame",
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "a frame"}],
        },
    }
    session.send_event(ConversationItemCreateEvent.model_validate(frame))
    _server_event(session, _item_added("item_frame", "user"))
    for event in _reply_events("resp_2", "item_tool_reply")[:3]:
        _server_event(session, event)

    assert len(generations) == 1


async def test_interrupt_forgets_a_held_reply_that_already_finished(open_session: Any) -> None:
    session = open_session()

    for event in _reply_events("resp_1", "item_1")[:3]:
        _server_event(session, event)
    for event in _reply_events("resp_2", "item_2"):
        _server_event(session, event)
    _queued(session)
    session.interrupt()

    # the server keeps a reply it finished as said, so the one nobody heard is deleted
    sent = _queued(session)
    assert [event["type"] for event in sent] == ["response.cancel", "conversation.item.delete"]
    assert sent[1]["item_id"] == "item_2"
    assert session._dropped_replies == {}
    assert "resp_2" not in session._skips_tool_wait
    assert session._deferred_events == []


async def test_fatal_error_of_a_held_reply_ends_the_session(open_session: Any) -> None:
    session = open_session()

    for event in _reply_events("resp_1", "item_1")[:3]:
        _server_event(session, event)
    for event in _reply_events("resp_2", "item_2")[:3]:
        _server_event(session, event)
    quota = SimpleNamespace(type="insufficient_quota", code="insufficient_quota")
    failed = ResponseDoneEvent.construct(
        type="response.done",
        event_id="evt",
        response=SimpleNamespace(
            id="resp_2",
            status="failed",
            status_details=SimpleNamespace(error=quota),
            usage=None,
            metadata=None,
            output=[],
        ),
    )
    session._handle_response_done(failed)

    with pytest.raises(APIError) as raised:
        _server_event(session, _reply_events("resp_1", "item_1")[-1])
    assert raised.value.retryable is False


async def test_interrupt_ends_a_generate_reply_waiting_on_a_held_reply(
    open_session: Any,
) -> None:
    session = open_session()
    _queued(session)
    for event in _reply_events("resp_1", "item_1")[:3]:
        _server_event(session, event)

    reply = session.generate_reply(instructions="Read out the checklist.")
    client_event_id = _queued(session)[0]["response"]["metadata"]["client_event_id"]
    created = {
        "id": "resp_2",
        "object": "realtime.response",
        "output": [],
        "metadata": {"client_event_id": client_event_id},
    }
    _server_event(session, {"type": "response.created", "event_id": "evt", "response": created})
    session.interrupt()
    await asyncio.sleep(0)

    with pytest.raises(llm.RealtimeError):
        reply.result()
    # one cancel: a second, with no response id, could cut a reply requested since
    assert [event["type"] for event in _queued(session)] == ["response.cancel"]
    assert session._discarded_event_ids == set()


async def test_text_of_a_held_reply_is_held_too(open_session: Any) -> None:
    session = open_session()
    _tool_call_response(session, "call_0532b63ae73d4a468bb2527320e72d0b")
    for event in _reply_events("resp_2", "item_held")[:2]:
        _server_event(session, event)

    session._handle_response_text_delta(
        ResponseTextDeltaEvent.construct(
            type="response.output_text.delta",
            event_id="evt",
            response_id="resp_2",
            item_id="item_held",
            output_index=0,
            content_index=0,
            delta="sunny",
        )
    )

    assert session._deferred_events[-1][2].delta == "sunny"


async def test_generate_reply_of_a_held_reply_the_server_cancels_ends(open_session: Any) -> None:
    session = open_session()
    _queued(session)
    for event in _reply_events("resp_1", "item_1")[:3]:
        _server_event(session, event)

    reply = session.generate_reply(instructions="Read out the checklist.")
    client_event_id = _queued(session)[0]["response"]["metadata"]["client_event_id"]
    created = {
        "id": "resp_2",
        "object": "realtime.response",
        "output": [],
        "metadata": {"client_event_id": client_event_id},
    }
    _server_event(session, {"type": "response.created", "event_id": "evt", "response": created})
    cancelled = {"id": "resp_2", "object": "realtime.response", "status": "cancelled"}
    _server_event(session, {"type": "response.done", "event_id": "evt", "response": cancelled})
    _server_event(session, _reply_events("resp_1", "item_1")[-1])

    with pytest.raises(llm.RealtimeError):
        reply.result()


async def test_interrupted_held_reply_finished_later_is_deleted(open_session: Any) -> None:
    session = open_session()
    for event in _reply_events("resp_1", "item_1")[:3]:
        _server_event(session, event)
    held = _reply_events("resp_2", "item_2")
    for event in held[:3]:
        _server_event(session, event)
    session.interrupt()
    _queued(session)

    for event in held[3:]:
        _server_event(session, event)

    sent = _queued(session)
    assert [event["type"] for event in sent] == ["conversation.item.delete"]
    assert sent[0]["item_id"] == "item_2"
    assert session._dropped_replies == {}


async def test_interrupted_held_reply_ending_keeps_the_tool_calls_pending(
    open_session: Any,
) -> None:
    session = open_session()
    call_id = "call_0532b63ae73d4a468bb2527320e72d0b"
    _tool_call_response(session, call_id)
    for event in _reply_events("resp_2", "item_held")[:3]:
        _server_event(session, event)
    session.interrupt()

    cancelled = {"id": "resp_2", "object": "realtime.response", "status": "cancelled"}
    _server_event(session, {"type": "response.done", "event_id": "evt", "response": cancelled})

    assert session._pending_call_ids == {call_id}


async def test_finished_reply_the_user_read_part_of_is_kept(open_session: Any) -> None:
    # with room audio off, the transcript can reach the user while no audio plays
    session = open_session()
    for event in _reply_events("resp_1", "item_reply"):
        _server_event(session, event)
    _queued(session)

    session.truncate(
        message_id="item_reply",
        modalities=["audio", "text"],
        audio_end_ms=0,
        audio_transcript="It's sunny",
    )

    assert _queued(session) == []


async def test_unheard_reply_that_finishes_after_the_cut_is_deleted(open_session: Any) -> None:
    # the cancel comes too late, and the server finishes the reply nobody heard
    session = open_session()
    events = _reply_events("resp_1", "item_reply")
    for event in events[:4]:
        _server_event(session, event)
    _queued(session)

    session.truncate(message_id="item_reply", modalities=["audio", "text"], audio_end_ms=0)
    assert _queued(session) == []
    _server_event(session, events[4])

    sent = _queued(session)
    assert [event["type"] for event in sent] == ["conversation.item.delete"]
    assert sent[0]["item_id"] == "item_reply"
