"""Hermetic tests for the LimOps realtime model, against a local WebSocket server."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError, llm
from livekit.plugins import limops
from livekit.plugins.limops.realtime import RealtimeSession, realtime_model

# The fake server and HTTP session are fixtures bound to a single task.
pytestmark = [pytest.mark.unit, pytest.mark.no_concurrent]

API_KEY = "test-key"


class FakeServer:
    """Records what the client sends, and confirms each conversation item like LimOps."""

    def __init__(self) -> None:
        self.status = 101
        self.sockets: list[web.WebSocketResponse] = []
        self.headers: list[dict[str, str]] = []
        self.queries: list[dict[str, str]] = []
        # the events of each connection
        self.events: list[list[dict[str, Any]]] = []
        # per connection, the calls that an output can answer
        self.call_ids: list[set[str]] = []
        self.refuse_code: str | None = None
        self.opens_sessions = True
        # cleared to keep the next handshakes waiting
        self.accepts = asyncio.Event()
        self.accepts.set()
        self._changed = asyncio.Condition()

    async def handler(self, request: web.Request) -> web.StreamResponse:
        if self.status != 101:
            return web.Response(status=self.status)
        await self.accepts.wait()
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.sockets.append(ws)
        self.headers.append(dict(request.headers))
        self.queries.append(dict(request.query))
        self.events.append(events := [])
        self.call_ids.append(set())
        if not self.opens_sessions:
            await self.error("session_unavailable")
            return ws
        await self.emit("session.created", session={"type": "realtime", "id": "sess"})
        async for msg in ws:
            event = msg.json()
            events.append(event)
            await self._answer(event)
            async with self._changed:
                self._changed.notify_all()
        return ws

    async def _answer(self, event: dict[str, Any]) -> None:
        if event["type"] == "conversation.item.create" and not event["item"].get("speak"):
            if self.refuse_code:
                await self.error(self.refuse_code, event["event_id"])
                return
            # as the API does: an output answers a call of this connection, and a call id is unique
            item, call_ids = event["item"], self.call_ids[-1]
            known = item.get("call_id") in call_ids
            if (item["type"] == "function_call_output" and not known) or (
                item["type"] == "function_call" and known
            ):
                await self.error("invalid_value", event["event_id"])
                return
            if item["type"] == "function_call":
                call_ids.add(item["call_id"])
            # the position that the client asked for, which isn't where the item goes
            await self.emit(
                "conversation.item.added",
                item=event["item"],
                previous_item_id=event.get("previous_item_id"),
            )
        elif event["type"] == "conversation.item.delete":
            await self.emit("conversation.item.deleted", item_id=event["item_id"])

    async def emit(self, event_type: str, **payload: Any) -> None:
        await self.sockets[-1].send_json({"type": event_type, "event_id": "ev", **payload})

    async def error(self, code: str, event_id: str | None = None) -> None:
        error = {"type": "invalid_request_error", "code": code, "message": code}
        await self.emit("error", error={**error, "event_id": event_id})

    async def response(self, event_type: str, id: str, status: str = "in_progress") -> None:
        await self.emit(event_type, response={"id": id, "status": status, "output": []})

    async def add_output_item(self, response_id: str, item: dict[str, Any]) -> None:
        if item["type"] == "function_call":
            self.call_ids[-1].add(item["call_id"])
        await self.emit(
            "response.output_item.added", response_id=response_id, output_index=0, item=item
        )
        await self.emit("conversation.item.added", item=item, previous_item_id=None)

    async def speak(self, response_id: str, item_id: str, text: str) -> None:
        """Send a whole spoken response."""
        ids = {"response_id": response_id, "item_id": item_id, "output_index": 0}
        item = {"id": item_id, "type": "message", "role": "assistant", "content": []}
        await self.response("response.created", response_id)
        await self.add_output_item(response_id, item)
        await self.emit("response.output_audio_transcript.delta", delta=text, **ids)
        await self.emit("response.output_item.done", item=item, **ids)
        await self.response("response.done", response_id, "completed")

    def items(self, connection: int = -1) -> list[dict[str, Any]]:
        return [
            e["item"] for e in self.events[connection] if e["type"] == "conversation.item.create"
        ]

    def sent_types(self) -> list[str]:
        return [e["type"] for e in self.events[-1] if e["type"] != "session.update"]

    async def wait_for(self, event_type: str, count: int = 1, connections: int = 1) -> None:
        def _received() -> bool:
            return (
                len(self.events) >= connections
                and [e["type"] for e in self.events[-1]].count(event_type) >= count
            )

        async with self._changed:
            await asyncio.wait_for(self._changed.wait_for(_received), 5)


@pytest.fixture
async def server() -> AsyncIterator[FakeServer]:
    fake = FakeServer()
    app = web.Application()
    app.router.add_get("/v1/realtime", fake.handler)
    async with TestServer(app) as test_server:
        fake.url = str(test_server.make_url("/v1/realtime"))  # type: ignore[attr-defined]
        yield fake


@pytest.fixture
async def http() -> AsyncIterator[aiohttp.ClientSession]:
    async with aiohttp.ClientSession() as session:
        yield session


@pytest.fixture
async def session(
    server: FakeServer, http: aiohttp.ClientSession
) -> AsyncIterator[RealtimeSession]:
    sess = _model(server, http).session()
    await server.wait_for("session.update")
    yield sess
    await sess.aclose()


def _model(
    server: FakeServer, http: aiohttp.ClientSession, **kwargs: Any
) -> limops.realtime.RealtimeModel:
    return limops.realtime.RealtimeModel(
        api_key=API_KEY,
        base_url=server.url,  # type: ignore[attr-defined]
        http_session=http,
        conn_options=APIConnectOptions(max_retry=2, retry_interval=0.01, timeout=5),
        **kwargs,
    )


def _ctx(*items: llm.ChatItem) -> llm.ChatContext:
    return llm.ChatContext(list(items))


def _message(id: str, role: llm.ChatRole, *content: llm.ChatContent) -> llm.ChatMessage:
    return llm.ChatMessage(id=id, role=role, content=list(content))


def _remote(session: RealtimeSession) -> list[str]:
    return [item.id for item in session.chat_ctx.items]


async def _text(generation: llm.GenerationCreatedEvent) -> str:
    text = ""
    async for message in generation.message_stream:
        async for chunk in message.text_stream:
            text += chunk
    return text


# -- model


def test_an_api_key_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LIMOPS_API_KEY", raising=False)
    with pytest.raises(ValueError, match="LIMOPS_API_KEY"):
        limops.realtime.RealtimeModel()

    monkeypatch.setenv("LIMOPS_API_KEY", API_KEY)
    assert limops.realtime.RealtimeModel()._opts.api_key == API_KEY


def test_capabilities() -> None:
    capabilities = limops.realtime.RealtimeModel(api_key=API_KEY).capabilities
    assert capabilities.supports_say
    assert capabilities.turn_detection
    assert capabilities.can_disable_turn_detection
    assert not capabilities.message_truncation

    manual = limops.realtime.RealtimeModel(api_key=API_KEY, turn_detection=None).capabilities
    assert not manual.turn_detection
    assert not manual.can_disable_turn_detection


async def test_the_session_is_configured(server: FakeServer, http: aiohttp.ClientSession) -> None:
    sess = _model(server, http, voice="marin", language="fr").session()
    await server.wait_for("session.update")
    await sess.aclose()

    assert server.headers[0]["Authorization"] == f"Bearer {API_KEY}"
    assert server.queries[0] == {"model": "limops-realtime"}
    audio = server.events[0][0]["session"]["audio"]
    assert audio["output"]["voice"] == "marin"
    assert audio["input"]["transcription"] == {"language": "fr"}
    assert audio["input"]["turn_detection"]["type"] == "server_vad"


async def test_turn_detection_can_be_off_for_one_session(
    server: FakeServer, http: aiohttp.ClientSession
) -> None:
    sess = _model(server, http).session(turn_detection_disabled=True)
    await server.wait_for("session.update")
    await sess.aclose()

    assert isinstance(sess, RealtimeSession)
    assert server.events[0][0]["session"]["audio"]["input"]["turn_detection"] is None


async def test_a_refused_key_is_not_retried(
    server: FakeServer, http: aiohttp.ClientSession
) -> None:
    server.status = 401
    sess = _model(server, http).session()
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)

    with pytest.raises(APIStatusError) as exc_info:
        await sess._main_atask
    assert exc_info.value.status_code == 401
    assert [e.recoverable for e in errors] == [False]


async def test_connections_that_open_no_session_run_out_of_retries(
    server: FakeServer, http: aiohttp.ClientSession
) -> None:
    server.opens_sessions = False
    sess = _model(server, http).session()
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)

    with pytest.raises(APIConnectionError):
        await asyncio.wait_for(sess._main_atask, 5)
    assert len(server.sockets) == 3
    assert not errors[-1].recoverable


async def test_closing_while_waiting_to_reconnect_opens_no_connection(
    server: FakeServer, http: aiohttp.ClientSession
) -> None:
    server.opens_sessions = False
    model = limops.realtime.RealtimeModel(
        api_key=API_KEY,
        base_url=server.url,  # type: ignore[attr-defined]
        http_session=http,
        conn_options=APIConnectOptions(max_retry=2, retry_interval=30, timeout=5),
    )
    sess = model.session()
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    while not errors:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.3)

    # the session now waits 30 s before a second connection
    await asyncio.wait_for(sess.aclose(), 2)
    assert len(server.sockets) == 1
    assert all(e.recoverable for e in errors)


async def test_the_language_is_normalized(server: FakeServer, http: aiohttp.ClientSession) -> None:
    sess = _model(server, http, language="english").session()
    await server.wait_for("session.update")
    await sess.aclose()

    assert server.events[0][0]["session"]["audio"]["input"]["transcription"] == {"language": "en"}


async def test_the_azure_openai_version_is_ignored(
    server: FakeServer, http: aiohttp.ClientSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_VERSION", "2024-10-01-preview")
    sess = _model(server, http).session()
    await server.wait_for("session.update")
    await sess.aclose()

    assert server.headers[0]["Authorization"] == f"Bearer {API_KEY}"
    assert server.queries[0] == {"model": "limops-realtime"}


# -- say


async def test_say_speaks_the_text_as_written(server: FakeServer, session: RealtimeSession) -> None:
    fut = session.say("Hello!")
    await server.wait_for("conversation.item.create")
    (item,) = server.items()
    assert (item["role"], item["speak"]) == ("assistant", True)
    assert item["content"] == [{"type": "output_text", "text": "Hello!"}]

    await server.speak("resp_1", item["id"], "Hello!")
    generation = await asyncio.wait_for(fut, 5)
    assert generation.user_initiated
    assert await _text(generation) == "Hello!"
    assert "response.create" not in server.sent_types()


async def test_say_takes_a_stream(server: FakeServer, session: RealtimeSession) -> None:
    async def _chunks() -> AsyncIterator[str]:
        yield "Hel"
        yield "lo!"

    fut = session.say(_chunks())
    await server.wait_for("conversation.item.create")
    (item,) = server.items()
    assert item["content"][0]["text"] == "Hello!"
    await server.speak("resp_1", item["id"], "Hello!")
    assert await _text(await asyncio.wait_for(fut, 5)) == "Hello!"


async def test_a_reply_that_starts_before_the_text_is_not_taken_for_it(
    server: FakeServer, session: RealtimeSession
) -> None:
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    fut = session.say("Hello!")
    await server.wait_for("conversation.item.create")

    await server.speak("resp_1", "item_reply", "A reply.")
    await server.speak("resp_2", server.items()[0]["id"], "Hello!")

    assert (await asyncio.wait_for(fut, 5)).response_id == "resp_2"
    assert [(g.response_id, g.user_initiated) for g in generations] == [
        ("resp_1", False),
        ("resp_2", True),
    ]


async def test_a_text_withdrawn_unspoken_ends_empty(
    server: FakeServer, session: RealtimeSession
) -> None:
    fut = session.say("Hello!")
    await server.wait_for("conversation.item.create")
    await server.response("response.created", "resp_1")
    await server.response("response.done", "resp_1", "cancelled")

    assert await _text(await asyncio.wait_for(fut, 5)) == ""


async def test_a_refused_text_fails(server: FakeServer, session: RealtimeSession) -> None:
    fut = session.say("")
    await server.wait_for("conversation.item.create")
    await server.error("invalid_value", server.events[0][-1]["event_id"])

    with pytest.raises(llm.RealtimeError):
        await asyncio.wait_for(fut, 5)
    assert not session.has_active_generation


async def test_a_cancelled_say_is_discarded_when_it_starts(
    server: FakeServer, session: RealtimeSession
) -> None:
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    fut = session.say("Hello!")
    await server.wait_for("conversation.item.create")
    fut.cancel()

    await server.speak("resp_1", server.items()[0]["id"], "Hello!")
    await server.wait_for("response.cancel")
    assert server.events[0][-1]["response_id"] == "resp_1"
    assert generations == []


async def test_cancelling_a_queued_text_leaves_the_reply_in_progress(
    server: FakeServer, session: RealtimeSession
) -> None:
    reply = {"id": "item_reply", "type": "message", "role": "assistant", "content": []}
    await server.response("response.created", "resp_1")
    await server.add_output_item("resp_1", reply)
    fut = session.say("Hello!")
    await server.wait_for("conversation.item.create")
    fut.cancel()

    await server.response("response.done", "resp_1", "completed")
    await server.speak("resp_2", server.items()[0]["id"], "Hello!")
    await server.wait_for("response.cancel")
    cancels = [e for e in server.events[0] if e["type"] == "response.cancel"]
    assert [e.get("response_id") for e in cancels] == ["resp_2"]


async def test_a_text_queued_during_a_reconnection_is_spoken(
    server: FakeServer, session: RealtimeSession
) -> None:
    lost = asyncio.Event()
    session.on("error", lambda _: lost.set())
    server.accepts.clear()
    await server.sockets[-1].close()
    await asyncio.wait_for(lost.wait(), 5)
    spoken, cancelled = session.say("Hello!"), session.say("Never mind.")
    cancelled.cancel()
    assert session.has_active_generation
    server.accepts.set()

    await server.wait_for("conversation.item.create", count=2, connections=2)
    first, second = server.items()
    await server.speak("resp_1", first["id"], "Hello!")
    assert await _text(await asyncio.wait_for(spoken, 5)) == "Hello!"
    await server.speak("resp_2", second["id"], "Never mind.")
    await server.wait_for("response.cancel", connections=2)
    assert server.events[-1][-1]["response_id"] == "resp_2"


async def test_a_text_never_sent_fails_with_the_session(
    server: FakeServer, http: aiohttp.ClientSession
) -> None:
    server.status = 401
    sess = _model(server, http).session()
    fut = sess.say("Hello!")
    with pytest.raises(llm.RealtimeError, match="closed"):
        await asyncio.wait_for(fut, 5)
    with pytest.raises(APIStatusError):
        await sess._main_atask


async def test_cancelling_a_say_stops_reading_its_text(
    server: FakeServer, session: RealtimeSession
) -> None:
    reading, stopped = asyncio.Event(), asyncio.Event()

    async def _never() -> AsyncIterator[str]:
        try:
            reading.set()
            yield "Hel"
            await asyncio.Event().wait()
        finally:
            stopped.set()

    fut = session.say(_never())
    await asyncio.wait_for(reading.wait(), 5)
    fut.cancel()
    await asyncio.wait_for(stopped.wait(), 5)
    assert server.items() == []


async def test_say_times_out(
    server: FakeServer, session: RealtimeSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(realtime_model, "SAY_TIMEOUT", 0.01)
    with pytest.raises(llm.RealtimeError, match="timed out"):
        await asyncio.wait_for(session.say("Hello!"), 5)


async def test_closing_cancels_a_say_still_collecting(
    server: FakeServer, http: aiohttp.ClientSession
) -> None:
    async def _never() -> AsyncIterator[str]:
        yield "Hel"
        await asyncio.Event().wait()

    sess = _model(server, http).session()
    await server.wait_for("session.update")
    fut = sess.say(_never())
    await asyncio.sleep(0)
    await sess.aclose()
    assert fut.cancelled()
    assert server.items() == []


# -- conversation


async def test_the_function_calls_of_a_history_go_in(
    server: FakeServer, session: RealtimeSession
) -> None:
    call = llm.FunctionCall(id="fc", call_id="call_1", name="book", arguments='{"size": 2}')
    output = llm.FunctionCallOutput(
        id="fco", call_id="call_1", name="book", output="booked", is_error=False
    )
    await session.update_chat_ctx(_ctx(_message("m1", "user", "Book a table."), call, output))

    m1, fc, fco = server.items()
    assert (m1["id"], m1["type"]) == ("m1", "message")
    assert (fc["id"], fc["type"], fc["call_id"], fc["name"], fc["arguments"]) == (
        "fc",
        "function_call",
        "call_1",
        "book",
        '{"size": 2}',
    )
    assert (fco["id"], fco["type"], fco["call_id"], fco["output"]) == (
        "fco",
        "function_call_output",
        "call_1",
        "booked",
    )
    while len(_remote(session)) < 3:
        await asyncio.sleep(0.01)
    assert [i.type for i in session.chat_ctx.items] == [
        "message",
        "function_call",
        "function_call_output",
    ]


async def test_the_output_of_a_call_with_a_long_id_names_the_call(
    server: FakeServer, session: RealtimeSession
) -> None:
    call_id = "call_" + "1" * 40
    call = {"id": "fc", "type": "function_call", "call_id": call_id, "name": "f", "arguments": "{}"}
    await server.response("response.created", "resp")
    await server.add_output_item("resp", call)
    await server.response("response.done", "resp", "completed")
    while "fc" not in _remote(session):
        await asyncio.sleep(0.01)

    chat_ctx = session.chat_ctx.copy()
    chat_ctx.items.append(
        llm.FunctionCallOutput(id="out", call_id=call_id, name="f", output="ok", is_error=False)
    )
    await session.update_chat_ctx(chat_ctx)

    [output] = server.items()
    assert (output["type"], output["call_id"]) == ("function_call_output", call_id)

    # a new connection gets the call and its output under the same id
    session._recycle_requested.set()
    await server.wait_for("conversation.item.create", count=2, connections=2)
    call_item, output_item = server.items()
    assert call_item["type"] == "function_call"
    assert call_item["call_id"] == output_item["call_id"]
    # and the API takes both
    while len(_remote(session)) < 2:
        await asyncio.sleep(0.01)


async def test_a_new_connection_gets_the_conversation(
    server: FakeServer, session: RealtimeSession
) -> None:
    item = {"id": "fc", "type": "function_call", "call_id": "call_1", "name": "book"}
    await server.response("response.created", "resp_1")
    await server.add_output_item("resp_1", {**item, "arguments": ""})
    await server.emit(
        "response.output_item.done",
        response_id="resp_1",
        output_index=0,
        item={**item, "arguments": "{}"},
    )
    await server.response("response.done", "resp_1", "completed")
    while not _remote(session):
        await asyncio.sleep(0.01)

    # a call that the model made on this connection takes its output as one
    output = llm.FunctionCallOutput(
        id="fco", call_id="call_1", name="book", output="booked", is_error=False
    )
    await session.update_chat_ctx(_ctx(*session.chat_ctx.items, output))
    assert [i["type"] for i in server.items()] == ["function_call_output"]

    # and goes in with it on the next ones
    for connections in (2, 3):
        session._recycle_requested.set()
        await server.wait_for("conversation.item.create", count=2, connections=connections)
        assert [(i["type"], i["call_id"]) for i in server.items()] == [
            ("function_call", "call_1"),
            ("function_call_output", "call_1"),
        ]
        assert server.items()[0]["arguments"] == "{}"
        while len(_remote(session)) < 2:
            await asyncio.sleep(0.01)


async def test_a_connection_that_opens_no_session_keeps_the_conversation(
    server: FakeServer, session: RealtimeSession
) -> None:
    await session.update_chat_ctx(_ctx(_message("m1", "user", "One.")))
    server.opens_sessions = False
    await server.sockets[-1].close()
    while len(server.sockets) < 2:
        await asyncio.sleep(0.001)
    server.opens_sessions = True

    await server.wait_for("conversation.item.create", connections=3)
    assert [i["id"] for i in server.items()] == ["m1"]
    while _remote(session) != ["m1"]:
        await asyncio.sleep(0.01)


async def test_a_message_refused_on_a_new_connection_can_be_sent_again(
    server: FakeServer, session: RealtimeSession
) -> None:
    chat_ctx = _ctx(_message("m1", "user", "One."))
    await session.update_chat_ctx(chat_ctx)
    refused = asyncio.Event()
    session.on("error", lambda _: refused.set() if len(server.sockets) == 2 else None)
    server.refuse_code = "invalid_value"
    await server.sockets[-1].close()
    await asyncio.wait_for(refused.wait(), 5)
    assert session.chat_ctx.items == []

    server.refuse_code = None
    await session.update_chat_ctx(chat_ctx)
    assert _remote(session) == ["m1"]


async def test_a_conversation_cleared_between_connections_stays_cleared(
    server: FakeServer, session: RealtimeSession
) -> None:
    await session.update_chat_ctx(_ctx(_message("m1", "user", "One.")))
    failed = asyncio.Event()

    def _on_error(ev: llm.RealtimeModelError) -> None:
        if isinstance(ev.error, APIConnectionError) and len(server.sockets) == 2:
            failed.set()

    session.on("error", _on_error)
    server.opens_sessions = False
    await server.sockets[-1].close()
    while len(server.sockets) < 2:
        await asyncio.sleep(0.001)
    server.opens_sessions = True
    await asyncio.wait_for(failed.wait(), 5)

    assert [item.id for item in session.chat_ctx.items] == ["m1"]
    await session.update_chat_ctx(_ctx())
    assert server.sent_types() == ["conversation.item.create", "conversation.item.delete"]
    assert _remote(session) == []


async def test_an_inserted_message_goes_at_the_end_once(
    server: FakeServer, session: RealtimeSession
) -> None:
    first, last = _message("m1", "user", "One."), _message("m3", "user", "Three.")
    await session.update_chat_ctx(_ctx(first, last))
    chat_ctx = _ctx(first, _message("m2", "system", "Two."), last)
    await session.update_chat_ctx(chat_ctx)
    assert _remote(session) == ["m1", "m3", "m2"]

    await session.update_chat_ctx(chat_ctx)
    assert server.sent_types() == ["conversation.item.create"] * 3


async def test_changes_to_the_conversation(server: FakeServer, session: RealtimeSession) -> None:
    await session.update_chat_ctx(
        _ctx(
            _message("m1", "user", "One."),
            _message("m2", "assistant", "Two, three, four."),
            _message("m3", "system", "Old note."),
        )
    )
    await session.update_chat_ctx(
        _ctx(_message("m2", "assistant", "Two,"), _message("m3", "system", "New note."))
    )

    assert server.sent_types()[3:] == [
        "conversation.item.delete",
        "conversation.item.delete",
        "conversation.item.create",
    ]
    assert [e["item_id"] for e in server.events[0] if "item_id" in e] == ["m1", "m3"]
    assert server.items()[-1]["content"][0]["text"] == "New note."
    assert _remote(session) == ["m2", "m3"]


async def test_a_refused_message_does_not_fail_the_update(
    server: FakeServer, session: RealtimeSession
) -> None:
    server.refuse_code = "invalid_value"
    await session.update_chat_ctx(_ctx(_message("m1", "user", "One.")))
    assert _remote(session) == []


async def test_images_are_ignored(server: FakeServer, session: RealtimeSession) -> None:
    image = llm.ImageContent(image="https://example.com/image.png")
    chat_ctx = _ctx(_message("m1", "user", "Look.", image), _message("m2", "user", image))
    await session.update_chat_ctx(chat_ctx)
    session.push_video(rtc.VideoFrame(2, 2, rtc.VideoBufferType.RGBA, bytes(16)))

    (item,) = server.items()
    assert item["content"] == [{"type": "input_text", "text": "Look."}]
    # the agent's own context is left as it is
    assert chat_ctx.items[0].content == ["Look.", image]  # type: ignore[union-attr]
