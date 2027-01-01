"""The context user Python runs in when the core calls it: the caller's event loop and
ContextVars, the application's own context object, and the span its own spans nest under."""

from __future__ import annotations

import asyncio
import base64
import contextvars
import gzip
import json
import logging
import threading
from collections.abc import AsyncIterable, AsyncIterator, Callable, Iterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from typing import TypedDict

import httpx
import pytest
from aiohttp import web
from google.protobuf.json_format import MessageToDict
from opentelemetry import trace
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel

from livekit import rtc
from livekit.agents import (
    Agent,
    APIError,
    DelegationOptions,
    JobContext,
    ModelSettings,
    RunContext,
    SessionState,
    TextSession,
    VoiceSession,
    _core,
    llm,
    persisted,
    telemetry,
)
from livekit.agents._generated.a2a_metadata import CHANNEL, KIND
from livekit.agents.a2a import A2ASessionContext, RemoteAgent
from livekit.agents.llm import ChatContext, ChatMessage
from livekit.agents.storage import ContextStore, Storage, Thread, TooLarge
from livekit.agents.types import FlushSentinel
from livekit.agents.voice import room_io
from livekit.agents.voice.events import ConversationItemAddedEvent
from livekit.protocol import agent as agent_proto
from tests.fakes import (
    FakeAudioInput,
    FakeAudioOutput,
    FakeDuplex,
    FakeLLM,
    FakeSTT,
    FakeTTS,
    FakeVAD,
    Hang,
    tool_call,
    until,
)

from .a2a_door import message_send
from .a2a_peer import Peer
from .conftest import A2AHandler, RunJob

request_label: contextvars.ContextVar[str] = contextvars.ContextVar("request_label")


def _span(trace_id: int, span_id: int) -> trace.NonRecordingSpan:
    return trace.NonRecordingSpan(trace.SpanContext(trace_id, span_id, False, trace.TraceFlags(1)))


# -- the caller's loop and ContextVars


async def test_callbacks_run_on_the_callers_loop_with_its_context_vars() -> None:
    """Instructions and tool callbacks run on the loop that called `agent.run`, each run with
    the ContextVars its caller set."""
    loop = asyncio.get_running_loop()
    seen: list[tuple[str, bool, str]] = []
    agent = Agent(
        instructions="Help.",
        llm=FakeLLM(lambda ctx: tool_call("lookup") if len(ctx.items) < 3 else "ok"),
    )

    @agent.instructions
    def instructions(ctx: RunContext) -> str:
        seen.append(("instructions", asyncio.get_running_loop() is loop, request_label.get()))
        return "Look it up."

    @agent.tool
    async def lookup(ctx: RunContext) -> str:
        """Look it up."""
        seen.append(("tool", asyncio.get_running_loop() is loop, request_label.get()))
        return "found"

    async def run(label: str) -> None:
        request_label.set(label)
        await agent.run("go")

    await asyncio.gather(run("first"), run("second"))

    assert sorted(seen) == sorted(
        (callback, True, label)
        for callback in ("instructions", "instructions", "tool")
        for label in ("first", "second")
    )


def test_a_duplex_model_built_with_no_running_loop_opens_in_the_starts_context() -> None:
    """A duplex model built with no running loop, as at import, opens its session on the loop
    that started the session."""
    model = FakeDuplex()
    agent = Agent(instructions="Help.", llm=model)

    async def start() -> None:
        async with VoiceSession() as session:
            await session.start(agent)

    asyncio.run(start())

    assert len(model.sessions) == 1


def test_a_handoff_to_an_agent_built_with_no_running_loop_opens_its_duplex_model() -> None:
    """An agent built with no running loop, as at import, takes the call it is handed."""
    model = FakeDuplex()
    second = Agent(instructions="Book.", llm=model)

    async def hand_off() -> None:
        async with VoiceSession() as session:
            await session.start(Agent(instructions="Help.", llm=FakeDuplex()))
            session.update_agent(second)
            await until(lambda: model.sessions, "the second agent's model never opened")

    asyncio.run(hand_off())


async def test_a_node_generator_is_pulled_in_the_context_its_node_ran_in() -> None:
    """A generator a `tts_node` returns is pulled on the session's loop, seeing what the node
    call set; an `llm_node` generator keeps its ContextVars across its yields."""
    loop = asyncio.get_running_loop()
    seen: list[tuple[str, bool, str]] = []
    session = VoiceSession(vad=None, llm=FakeLLM(["Hello there."]), tts=FakeTTS())
    session.output.audio = FakeAudioOutput()

    @session.llm_node
    async def think(
        ctx: RunContext, chat_ctx: ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
    ) -> AsyncIterator[llm.ChatChunk | str | FlushSentinel]:
        request_label.set("set before the first yield")
        async for chunk in session.default.llm_node(ctx, chat_ctx, tools, model_settings):
            yield chunk
        seen.append(("llm_node", asyncio.get_running_loop() is loop, request_label.get()))

    @session.tts_node
    def speak(
        ctx: RunContext, text: AsyncIterable[str], model_settings: ModelSettings
    ) -> AsyncIterator[rtc.AudioFrame]:
        request_label.set("set by the tts_node call")

        async def frames() -> AsyncIterator[rtc.AudioFrame]:
            seen.append(("tts_node", asyncio.get_running_loop() is loop, request_label.get()))
            async for frame in session.default.tts_node(ctx, text, model_settings):
                yield frame

        return frames()

    async with session:
        await session.start(Agent(instructions="Help."))
        await session.generate_reply(user_input="hello")

    assert sorted(seen) == [
        ("llm_node", True, "set before the first yield"),
        ("tts_node", True, "set by the tts_node call"),
    ]


async def test_each_a2a_request_runs_in_a_copy_of_the_servers_context(
    a2a_door: Callable[[A2AHandler], AbstractAsyncContextManager[httpx.AsyncClient]],
) -> None:
    """A handler sees the ContextVars the server started with; what one request sets is not
    what the next one sees."""
    seen: list[str] = []

    async def handler(ctx: A2ASessionContext) -> str:
        seen.append(request_label.get("missing"))
        request_label.set(ctx.message.text_content or "")
        return "ok"

    token = request_label.set("server")
    try:
        async with a2a_door(handler) as door:
            await door.post("/v1", json=message_send("first", "m1"))
            await door.post("/v1", json=message_send("second", "m2"))
    finally:
        request_label.reset(token)

    assert seen == ["server", "server"]


# -- the application's context object


@dataclass
class Booking:
    nights: int = 0


async def test_a_calls_tools_get_the_sessions_context_object_and_thread(
    thread_storage: Storage,
    collector: Collector,
) -> None:
    """A `VoiceSession`'s tools receive its very `context` object and its thread."""
    thread_id = (await thread_storage.threads.create_thread()).thread_id
    booking = Booking()
    seen: list[tuple[Booking, str]] = []
    agent = Agent(instructions="Help.", name="desk")

    @agent.tool
    async def note(ctx: RunContext[Booking]) -> str:
        """Note the booking."""
        assert ctx.thread is not None
        with collector.tracer.start_as_current_span("app.note"):
            seen.append((ctx.context, ctx.thread.id))
        return "noted"

    model = FakeLLM([tool_call("note"), "ok"])
    thread = Thread(thread_storage, thread_id, partition_key="desk")
    async with VoiceSession(llm=model, thread=thread, context=booking) as session:
        await session.start(agent)
        await session.generate_reply(user_input="go")

    [(context, seen_thread)] = seen
    assert context is booking
    assert seen_thread == thread_id
    await collector.exported("agent_session", "agent_turn", "function_tool", "app.note")
    for span in collector.spans.values():
        # A thread handle alone opens no partition, so no thread resolved.
        assert "lk.thread_id" not in {a["key"] for a in span.get("attributes", [])}, span["name"]


async def test_a_child_agent_shares_its_parents_context_object() -> None:
    """A child agent called as a tool works on the same context object as its parent."""
    nights = Booking()
    child = Agent(
        name="child",
        instructions="Record the nights.",
        output_type=str,
        llm=FakeLLM([tool_call("record", nights=3), "Recorded."]),
    )

    @child.tool
    async def record(ctx: RunContext[Booking], nights: int) -> str:
        """Record the nights."""
        ctx.context.nights = nights
        return "ok"

    parent = Agent(
        name="parent",
        instructions="Delegate.",
        tools=[child.as_tool()],
        llm=FakeLLM([tool_call("child"), "Booked for three nights."]),
    )

    await TextSession(agent=parent).run("Book three nights", context=nights)

    assert nights.nights == 3


@dataclass
class BoundApp:
    session: SessionState = persisted(default_factory=SessionState)
    count: int = persisted(default=0)


async def test_a_manual_save_persists_the_assigned_session_snapshot() -> None:
    """Saving a detached result with application fields makes both available to a new context."""
    store = ContextStore()
    app = await store.load_context(BoundApp())
    model = FakeLLM(["First.", "Second."])
    session = TextSession(agent=Agent(name="desk", instructions="Help.", llm=model))
    await session.run("hello", context=store.bind(app))
    snapshot = app.session.snapshot()
    app.session = snapshot
    app.count = 1
    await store.save_context(app)

    restored = await store.load_context(BoundApp())
    assert restored.count == 1
    assert restored.session.session_id == snapshot.session_id
    await session.run("again", context=store.bind(restored))
    assert [item.text_content for item in model.requests[1].items if item.type == "message"][
        -3:
    ] == [
        "hello",
        "First.",
        "again",
    ]


async def test_a_bound_run_updates_the_applications_own_session_state() -> None:
    """With `store.bind(app)`, tools get `app` itself and `app.session` follows the
    conversation in place; a snapshot loaded before does not."""
    store = ContextStore()
    app = await store.load_context(BoundApp())
    session_state = app.session
    snapshot = await store.load_session()
    agent = Agent(name="desk", instructions="Help.", llm=FakeLLM([tool_call("inspect"), "done"]))

    @agent.tool
    async def inspect(ctx: RunContext[BoundApp]) -> str:
        """Inspect the app."""
        assert ctx.context is app
        app.count += 1
        return "seen"

    await TextSession(agent=agent).run("start", context=store.bind(app))

    assert app.count == 1
    assert app.session is session_state
    assert session_state.current_agent is not None
    assert session_state.current_agent.agent_name == "desk"
    assert snapshot.kind == "empty"


async def test_a_bound_run_that_fails_to_set_up_leaves_the_store_bindable() -> None:
    """A run that fails before it starts (no LLM) releases its binding: the next run binds the
    same store and completes."""
    store = ContextStore()
    app = await store.load_context(BoundApp())

    with pytest.raises(RuntimeError, match="has no LLM"):
        await TextSession(agent=Agent(name="desk", instructions="Help.")).run(
            "start", context=store.bind(app)
        )
    agent = Agent(name="desk", instructions="Help.", llm=FakeLLM(["Hello."]))
    turn = await TextSession(agent=agent).run("start", context=store.bind(app))

    assert turn.status == "completed"
    assert app.session.current_agent is not None
    assert app.session.current_agent.agent_name == "desk"


async def test_a_bound_store_continues_one_conversation_across_runs() -> None:
    """Runs bound to the same store continue one conversation: the second run's model sees the
    first exchange."""
    store = ContextStore()
    app = await store.load_context(BoundApp())
    model = FakeLLM(["First.", "Second."])
    session = TextSession(agent=Agent(name="desk", instructions="Help.", llm=model))

    await session.run("hello", context=store.bind(app))
    identity = app.session.session_id
    await session.run("again", context=store.bind(app))

    assert app.session.session_id == identity
    said = [item.text_content for item in model.requests[1].items if item.type == "message"]
    assert said[-3:] == ["hello", "First.", "again"]


async def test_a_plain_context_starts_a_new_conversation_each_run() -> None:
    """Without `store.bind`, each run starts its own conversation and the store's session is
    left untouched."""
    store = ContextStore()
    app = await store.load_context(BoundApp())
    session = TextSession(
        agent=Agent(name="desk", instructions="Help.", llm=FakeLLM(["One.", "Two."]))
    )

    first = await session.run("same", context=app)
    second = await session.run("same", context=app)

    assert first.output == "One." and second.output == "Two."
    assert app.session.kind == "empty"
    assert (await store.load_session()).kind == "empty"


@pytest.mark.parametrize("durable", [True, False], ids=["durable_thread", "in_memory_store"])
async def test_a_second_call_restores_history_and_keeps_it_across_context_updates(
    thread_storage: Storage,
    durable: bool,
) -> None:
    """A bound call's `history` holds the earlier call's conversation once `start()` returns,
    survives live `update_chat_ctx` replacements, and continues without repeating it."""
    thread_id = (await thread_storage.threads.create_thread()).thread_id if durable else None
    memory_store = None if durable else ContextStore()
    model = FakeLLM(["First.", "Second."])

    @asynccontextmanager
    async def call() -> AsyncIterator[VoiceSession[None]]:
        if durable:
            assert thread_id is not None
            activation = await _core._core_ContextStores(thread_storage.threads).bound(
                thread_id, "desk"
            )
            thread = Thread(thread_storage, thread_id, partition_key="desk")
            store = ContextStore(activation=activation, thread=thread)
        else:
            assert memory_store is not None
            store = memory_store
        async with VoiceSession(llm=model, context=store.bind()) as session:
            await session.start(Agent(name="desk", instructions="Help."))
            yield session
        if durable:
            store._close()

    def said(history: llm.ChatContext) -> list[str | None]:
        return [m.text_content for m in history.messages() if m.role != "system"]

    async with call() as first:
        assert said(first.history) == []
        await first.generate_reply(user_input="hello")

    async with call() as second:
        assert said(second.history) == ["hello", "First."]

        # Updating the model context (keeping or trimming restored messages) must not erase them
        # from `session.history`.
        kept = list(second.history.items)
        second._running.update_chat_ctx(kept)
        await second.generate_reply(user_input="again")
        conversation = ["hello", "First.", "again", "Second."]
        assert said(second.history) == conversation

        # Trimming the model view to the latest turn still preserves earlier calls in history.
        trimmed = [
            m for m in second.history.items if m.type == "message" and m.text_content == "again"
        ]
        second._running.update_chat_ctx(trimmed)
        await until(
            lambda: (
                [m.text_content for m in second._agent_chat_ctx().messages() if m.role != "system"]
                == ["again"]
            ),
            "model context update did not apply",
        )
        assert said(second.history) == conversation

    assert said(model.requests[1]) == ["hello", "First.", "again"]
    if durable:
        assert thread_id is not None
        saved = await Thread(thread_storage, thread_id).partition("desk").history()
        assert said(saved) == conversation


async def test_an_explicit_start_history_survives_context_updates() -> None:
    """Messages supplied to `start(chat_ctx=...)` stay in `session.history` after a live model
    context update."""
    opening = ChatContext.empty()
    opening.add_message(role="user", content="carried over")
    opening.add_message(role="assistant", content="Welcome back.")

    def said(history: llm.ChatContext) -> list[str | None]:
        return [m.text_content for m in history.messages() if m.role != "system"]

    async with VoiceSession(llm=FakeLLM(["Done."])) as session:
        await session.start(Agent(name="desk", instructions="Help."), chat_ctx=opening)
        assert said(session.history) == ["carried over", "Welcome back."]
        session._running.update_chat_ctx(list(session.history.items))
        await session.generate_reply(user_input="next")
        assert said(session.history) == ["carried over", "Welcome back.", "next", "Done."]


async def test_a_returning_call_rebases_a_foreign_edit_made_before_its_first_turn(
    thread_storage: Storage,
) -> None:
    """A returning call's restored rows carry the partition's stored baseline, so a foreign edit
    committed between `start()` and the first turn rebases cleanly instead of conflicting."""
    thread_id = (await thread_storage.threads.create_thread()).thread_id
    model = FakeLLM(["First.", "Second."])

    def said(history: llm.ChatContext) -> list[str | None]:
        return [m.text_content for m in history.messages() if m.role != "system"]

    @asynccontextmanager
    async def open_bound() -> AsyncIterator[ContextStore]:
        activation = await _core._core_ContextStores(thread_storage.threads).bound(
            thread_id, "desk"
        )
        store = ContextStore(
            activation=activation, thread=Thread(thread_storage, thread_id, partition_key="desk")
        )
        try:
            yield store
        finally:
            store._close()

    async with open_bound() as store:
        async with VoiceSession(llm=model, context=store.bind()) as first:
            await first.start(Agent(name="desk", instructions="Help."))
            await first.generate_reply(user_input="hello")

    async with open_bound() as store:
        async with VoiceSession(llm=model, context=store.bind()) as second:
            await second.start(Agent(name="desk", instructions="Help."))
            assert said(second.history) == ["hello", "First."]

            # Before Call 2's first turn acquires the partition, another writer edits a Call 1 row.
            stored_items = list(
                (await Thread(thread_storage, thread_id).partition("desk").history()).items
            )
            edited_items = [
                item.model_copy(update={"content": ["hello (edited)"]})
                if item.type == "message" and item.text_content == "hello"
                else item
                for item in stored_items
            ]
            async with open_bound() as foreign_store:
                async with VoiceSession(
                    llm=FakeLLM(["Foreign."]), context=foreign_store.bind()
                ) as other:
                    await other.start(Agent(name="desk", instructions="Help."))
                    other._running.update_chat_ctx(edited_items)
                    await other.generate_reply(user_input="side note")

            assert said(await Thread(thread_storage, thread_id).partition("desk").history()) == [
                "hello (edited)",
                "First.",
                "side note",
                "Foreign.",
            ]

            # Call 2's first turn rebases cleanly onto the foreign edit and addition.
            await second.generate_reply(user_input="again")
            assert said(second.history) == [
                "hello (edited)",
                "First.",
                "side note",
                "Foreign.",
                "again",
                "Second.",
            ]


@pytest.mark.parametrize("application", [None, object()], ids=["no context", "plain object"])
async def test_a_binding_without_a_session_field_continues_the_conversation(
    application: object,
) -> None:
    """A store bound to no application object, or to one without a `SessionState` field, still
    carries the conversation from one run to the next."""
    store = ContextStore()
    session = TextSession(
        agent=Agent(name="desk", instructions="Help.", llm=FakeLLM(["One.", "Two."]))
    )
    binding = store.bind() if application is None else store.bind(application)

    await session.run("one", context=binding)
    identity = (await store.load_session()).session_id
    await session.run("two", context=binding)

    assert (await store.load_session()).session_id == identity


async def test_binding_a_context_that_was_never_loaded_fails_before_the_run() -> None:
    """`store.bind(app)` of an object `load_context` never hydrated is refused, and the model is
    never called."""
    model = FakeLLM()
    session = TextSession(agent=Agent(name="desk", instructions="Help.", llm=model))

    with pytest.raises(ValueError, match="hydrate"):
        await session.run("hello", context=ContextStore().bind(BoundApp()))

    assert model.requests == []


async def test_a_second_binding_while_a_run_holds_the_store_is_refused() -> None:
    """While one bound run is in progress, another run binding the same store fails at once."""
    store = ContextStore()
    app = await store.load_context(BoundApp())
    hang = Hang()
    session = TextSession(agent=Agent(name="desk", instructions="Help.", llm=FakeLLM([hang])))

    async with session.run_stream("hello", context=store.bind(app)):
        await hang.started.wait()
        with pytest.raises(ValueError, match="active session binding"):
            await session.run("again", context=store.bind(app))


# Catches: a session read while a tool ran (a worker that died inside the tool) leaving the
# conversation unusable, or the tool run again although it may have taken effect.
async def test_a_snapshot_taken_while_a_tool_runs_resumes_with_the_tool_settled_as_an_error() -> (
    None
):
    store = ContextStore()
    app = await store.load_context(BoundApp())
    entered = asyncio.Event()
    runs: list[None] = []
    agent = Agent(
        name="desk",
        instructions="Help.",
        llm=FakeLLM([tool_call("charge"), "The charge may not have gone through."]),
    )

    @agent.tool
    async def charge() -> str:
        """Charge the card."""
        runs.append(None)
        entered.set()
        await asyncio.Future()
        return "unreachable"

    async with TextSession(agent=agent).run_stream("start", context=store.bind(app)):
        await entered.wait()
        unknown = await store.load_session()

    fresh = ContextStore()
    restored = await fresh.load_context(BoundApp())
    restored.session = unknown
    await fresh.save_context(restored)
    result = await TextSession(agent=agent).run("continue", context=fresh.bind(restored))

    assert result.status == "completed"
    assert result.output == "The charge may not have gone through."
    assert len(runs) == 1
    settled = [
        (i.output, i.is_error)
        for i in result.all_messages()
        if i.type == "function_call_output" and i.name == "charge"
    ]
    assert settled == [("An internal error occurred", True)]


async def test_a_failed_turn_saves_none_of_the_context_its_tools_saved(
    a2a_door: Callable[[A2AHandler], AbstractAsyncContextManager[httpx.AsyncClient]],
) -> None:
    """A text turn that fails after a tool saved context fields commits none of them: the next
    request on the thread loads the fields as they were before."""
    model = FakeLLM(
        [tool_call("increment"), APIError("the provider failed", kind="invalid_request")]
    )
    agent = Agent(name="desk", instructions="Help.", llm=model)
    loaded: list[int] = []

    @agent.tool
    async def increment(ctx: RunContext[BoundApp]) -> str:
        """Count one more."""
        ctx.context.count += 1
        await ctx.store.save_context(ctx.context)
        return "counted"

    async def handler(ctx: A2ASessionContext) -> object:
        app = await ctx.store.load_context(BoundApp())
        loaded.append(app.count)
        if len(loaded) > 1:
            return "loaded"
        turn = await TextSession(agent=agent).run(ctx.message, context=ctx.store.bind(app))
        return turn

    async with a2a_door(handler) as door:
        failed = await door.post("/v1", json=message_send("count", "m1"))
        context_id = failed.json()["result"]["task"]["contextId"]
        await door.post("/v1", json=message_send("again", "m2", context_id=context_id))

    assert failed.json()["result"]["task"]["status"]["state"] == "TASK_STATE_FAILED"
    assert loaded == [0, 0]


@dataclass
class NotesApp:
    notes: str = persisted(default="")


# Catches: a context save over 64 KiB committed, or failing the turn instead of raising TooLarge.
async def test_a_context_save_over_64_kib_is_refused_and_commits_nothing(
    a2a_door: Callable[[A2AHandler], AbstractAsyncContextManager[httpx.AsyncClient]],
) -> None:
    refused: list[TooLarge] = []
    loaded: list[str] = []

    async def handler(ctx: A2ASessionContext) -> object:
        app = await ctx.store.load_context(NotesApp())
        loaded.append(app.notes)
        if len(loaded) > 1:
            return "loaded"
        app.notes = "small"
        await ctx.store.save_context(app)
        app.notes = "x" * (64 * 1024)
        try:
            await ctx.store.save_context(app)
        except TooLarge as error:
            refused.append(error)
        return "saved"

    async with a2a_door(handler) as door:
        saved = await door.post("/v1", json=message_send("save", "m1"))
        context_id = saved.json()["result"]["task"]["contextId"]
        await door.post("/v1", json=message_send("read", "m2", context_id=context_id))

    assert len(refused) == 1
    assert loaded == ["", "small"]


@dataclass
class ServiceApp:
    service: object = field(default_factory=object)
    seen: list[object] = field(default_factory=list)


class Reference(BaseModel):
    reference: str


async def test_a_resumed_session_gives_callbacks_the_new_requests_context() -> None:
    """A `TextSession` resumed from saved state calls the waiting child with the context of the
    request that resumed it, not the one that started it."""
    child = Agent(
        name="booking",
        instructions="Book.",
        output_type=Reference,
        llm=FakeLLM(["Which date?", tool_call("final_result", reference="R2")]),
    )

    @child.instructions
    def use_service(ctx: RunContext[ServiceApp]) -> str:
        ctx.context.seen.append(ctx.context.service)
        return "Use the supplied service."

    parent = Agent(
        name="desk",
        instructions="Help.",
        llm=FakeLLM([tool_call("book"), "Booked."]),
        tools=[child.as_tool(tool_name="book")],
    )
    first_app, second_app = ServiceApp(), ServiceApp()

    store = ContextStore()
    session = TextSession(
        agent=parent,
        delegation=DelegationOptions(
            routing_model=FakeLLM(
                [
                    tool_call("route_input_response", candidates=[0], unclear=False),
                ]
            )
        ),
    )
    first = await session.run("Book a room", context=store.bind(first_app))
    second = await session.run("Friday", context=store.bind(second_app))

    assert first.status == "input_required"
    assert second.status == "completed" and second.output == "Booked."
    assert first_app.seen == [first_app.service]
    assert second_app.seen == [second_app.service]


# -- spans the application opens in callbacks


async def test_concurrent_runs_nest_callback_spans_under_their_own_callers_trace() -> None:
    """Spans a callback opens with the OpenTelemetry SDK continue the trace of the run's
    caller, per run, and the caller's current span is unchanged after the run."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("customer")
    model = FakeLLM({"begin": tool_call("lookup"), "found": "Done"})
    agent = Agent[str, str](instructions="Help.", llm=model)

    @agent.tool
    async def lookup(ctx: RunContext[str]) -> str:
        """Look up the customer's record."""
        with tracer.start_as_current_span("tool", attributes={"job": ctx.context}):
            await asyncio.sleep(0)
        return "found"

    async def run(job: str, caller: trace.Span) -> bool:
        with trace.use_span(caller):
            await agent.run("begin", context=job)
            return trace.get_current_span() is caller

    restored = await asyncio.gather(run("one", _span(101, 11)), run("two", _span(202, 22)))
    provider.shutdown()

    assert all(restored)
    trace_of = {
        span.attributes["job"]: span.context.trace_id
        for span in exporter.get_finished_spans()
        if span.attributes
    }
    assert trace_of == {"one": 101, "two": 202}


async def test_an_a2a_turn_continues_the_callers_trace(
    a2a_door: Callable[[A2AHandler], AbstractAsyncContextManager[httpx.AsyncClient]],
) -> None:
    """A handler runs in the trace its request's `traceparent` names, so a slow brain's turn
    joins its fast brain's trace."""
    seen: list[int] = []

    async def handler(ctx: A2ASessionContext) -> str:
        seen.append(trace.get_current_span().get_span_context().trace_id)
        return "ok"

    traceparent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    async with a2a_door(handler) as door:
        await door.post("/v1", json=message_send("hello"), headers={"traceparent": traceparent})

    assert seen == [0x0AF7651916CD43DD8448EB211C80319C]


async def test_concurrent_jobs_continue_the_span_current_at_their_launch(run_job: RunJob) -> None:
    """Each job's entrypoint runs under a job root of its own, in the trace that was current
    when that job was launched."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("customer")

    async def entrypoint(ctx: JobContext) -> None:
        with tracer.start_as_current_span("customer", attributes={"job": ctx.job.id}):
            await asyncio.sleep(0)
        ctx.shutdown("done")

    async def launch(job_id: str, caller: trace.Span) -> None:
        with trace.use_span(caller):
            await run_job(entrypoint, agent_proto.Job(id=job_id))

    await asyncio.gather(launch("one", _span(101, 11)), launch("two", _span(202, 22)))
    provider.shutdown()

    spans = {s.attributes["job"]: s for s in exporter.get_finished_spans() if s.attributes}
    assert {job: span.context.trace_id for job, span in spans.items()} == {"one": 101, "two": 202}
    parents = {job: span.parent.span_id for job, span in spans.items() if span.parent}
    assert parents["one"] not in (11, parents["two"])


# -- application spans as the native exporter sends them to the application's endpoint


class OtlpAttribute(TypedDict):
    key: str
    value: dict[str, str]


class OtlpSpan(TypedDict, total=False):
    name: str
    traceId: str
    spanId: str
    parentSpanId: str
    attributes: list[OtlpAttribute]


class Collector:
    """An OTLP/HTTP endpoint keeping every span it receives, by hex span id."""

    def __init__(self, tracer: trace.Tracer) -> None:
        self.tracer = tracer
        """The application's tracer, on the framework's provider."""
        self.endpoint = ""
        self.spans: dict[str, OtlpSpan] = {}
        self.logs: list[ExportLogsServiceRequest] = []
        self.cloud_logs: list[ExportLogsServiceRequest] = []

    async def receive_logs(self, request: web.Request) -> web.Response:
        logs = self.logs if request.path == "/v1/logs" else self.cloud_logs
        logs.append(ExportLogsServiceRequest.FromString(await request.read()))
        return web.json_response({})

    async def traces(self, request: web.Request) -> web.Response:
        body = await request.read()
        if request.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
        export = MessageToDict(ExportTraceServiceRequest.FromString(body))
        for resource in export.get("resourceSpans", []):
            for scope in resource.get("scopeSpans", []):
                for span in scope.get("spans", []):
                    for key in ("spanId", "parentSpanId"):
                        if key in span:
                            span[key] = base64.b64decode(span[key]).hex()
                    self.spans[span["spanId"]] = span
        return web.json_response({})

    @staticmethod
    async def metrics(request: web.Request) -> web.Response:
        return web.json_response({})

    def parents_of(self, name: str) -> set[str]:
        """The names of the parents of every span named ``name``."""
        return {
            self.spans[span["parentSpanId"]]["name"]
            for span in self.spans.values()
            if span.get("name") == name and span.get("parentSpanId") in self.spans
        }

    async def exported(self, *names: str) -> None:
        """Flushes every span recorded so far to this endpoint; they include ``names``."""
        await telemetry._shutdown()
        missing = [n for n in names if not any(s.get("name") == n for s in self.spans.values())]
        assert not missing, f"spans never exported: {missing}"


@pytest.fixture
async def collector() -> AsyncIterator[Collector]:
    """The application's OTLP endpoint, with telemetry installed as a worker installs it."""
    app = web.Application()
    app.router.add_post(
        "/v1/traces", (sink := Collector(telemetry._TracerProvider().get_tracer("app"))).traces
    )
    app.router.add_post("/v1/metrics", Collector.metrics)
    app.router.add_post("/v1/logs", sink.receive_logs)
    app.router.add_post("/observability/logs/otlp/v0", sink.receive_logs)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    sink.endpoint = f"http://127.0.0.1:{runner.addresses[0][1]}"
    telemetry.configure(endpoint=sink.endpoint)
    telemetry._install()
    yield sink
    telemetry.configure()
    await telemetry._shutdown()
    await runner.cleanup()


@pytest.fixture
async def exported_call(collector: Collector) -> Collector:
    """One spoken call through every callback, each opening an `app.<callback>` span."""
    tracer = collector.tracer
    session = VoiceSession(
        vad=FakeVAD(),
        stt=FakeSTT(["look it up"]),
        llm=FakeLLM([tool_call("lookup"), "Here it is."]),
        tts=FakeTTS(),
        turn_handling={"turn_detection": None, "endpointing": {"min_delay": 0.1}},
        aec_warmup_duration=None,
    )
    audio = FakeAudioInput()
    session.input.audio = audio
    session.output.audio = FakeAudioOutput()
    agent = Agent(instructions="Help the caller.")
    replied = asyncio.Event()

    @agent.on_enter
    async def entered(session: VoiceSession) -> None:
        with tracer.start_as_current_span("app.on_enter"):
            await asyncio.sleep(0)

    @agent.on_exit
    async def exited(session: VoiceSession) -> None:
        with tracer.start_as_current_span("app.on_exit"):
            await asyncio.sleep(0)

    @agent.tool
    async def lookup(ctx: RunContext) -> str:
        """Look up the caller's record."""
        with tracer.start_as_current_span("app.tool"):
            await asyncio.sleep(0)
        return "found"

    @session.on_user_turn_completed
    async def turn_done(ctx: RunContext, turn_ctx: ChatContext, new_message: ChatMessage) -> None:
        with tracer.start_as_current_span("app.on_user_turn_completed"):
            await asyncio.sleep(0)

    @session.llm_node
    async def think(
        ctx: RunContext, chat_ctx: ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
    ) -> AsyncIterator[llm.ChatChunk | str | FlushSentinel]:
        # a span held across the generator's yields: every pull runs in one context
        with tracer.start_as_current_span("app.llm_node"):
            first = True
            async for chunk in session.default.llm_node(ctx, chat_ctx, tools, model_settings):
                yield chunk
                if first:
                    first = False
                    with tracer.start_as_current_span("app.llm_node.after_yield"):
                        pass

    @session.tts_node
    async def speak(
        ctx: RunContext, text: AsyncIterable[str], model_settings: ModelSettings
    ) -> AsyncIterator[rtc.AudioFrame]:
        with tracer.start_as_current_span("app.tts_node"):
            await asyncio.sleep(0)
        async for frame in session.default.tts_node(ctx, text, model_settings):
            yield frame

    @session.on("conversation_item_added")
    def on_item(event: ConversationItemAddedEvent) -> None:
        if event.item.type == "message" and event.item.text_content == "Here it is.":
            replied.set()

    async with session:
        await session.start(agent)
        audio.speak(0.4)
        await replied.wait()
    await collector.exported("app.on_exit", "app.tts_node", "user_turn", "agent_session")
    return collector


@pytest.mark.parametrize(
    ("span", "parent"),
    [
        ("app.on_enter", "on_enter"),
        ("app.on_user_turn_completed", "on_user_turn_completed"),
        ("app.llm_node", "llm_node"),
        ("app.llm_node.after_yield", "app.llm_node"),
        ("app.tool", "function_tool"),
        ("app.tts_node", "tts_node"),
        ("app.on_exit", "on_exit"),
    ],
)
async def test_a_callbacks_spans_nest_under_its_framework_span(
    exported_call: Collector, span: str, parent: str
) -> None:
    """A span a callback opens is exported as a child of the framework span of that callback."""
    assert exported_call.parents_of(span) == {parent}


async def test_stt_telemetry_is_exported_under_the_session(exported_call: Collector) -> None:
    """The user turn carrying the STT's events and model is exported inside the session's
    trace. https://github.com/livekit/agents/issues/3322"""
    turns = [s for s in exported_call.spans.values() if s.get("name") == "user_turn"]
    attributes = [{a["key"]: a["value"] for a in turn.get("attributes", [])} for turn in turns]
    events = [
        json.loads(a["lk.stt.events"]["stringValue"]) for a in attributes if "lk.stt.events" in a
    ]

    assert any(event["type"] == "final_transcript" for batch in events for event in batch)
    for turn in turns:
        ancestor = turn
        while ancestor.get("name") != "agent_session":
            assert ancestor.get("parentSpanId") in exported_call.spans, "no exported session"
            ancestor = exported_call.spans[ancestor["parentSpanId"]]


async def test_a_reply_asked_for_right_after_start_is_exported_in_the_sessions_trace(
    collector: Collector,
) -> None:
    """A greeting requested before any user turn belongs to the session's trace, not its own.

    https://github.com/livekit/agents/issues/3770
    """
    session = VoiceSession(llm=FakeLLM(["Welcome."]), tts=FakeTTS())
    session.output.audio = FakeAudioOutput()

    async with session:
        await session.start(Agent(instructions="Greet the caller."))
        await session.generate_reply(instructions="greet the caller")
    await collector.exported("agent_turn", "agent_session")

    traces = {s["name"]: s["traceId"] for s in collector.spans.values()}
    assert traces["agent_turn"] == traces["agent_session"]


async def test_a_jobs_callback_spans_nest_under_their_job_spans(
    collector: Collector, run_job: RunJob
) -> None:
    """Spans the entrypoint and `on_session_end` open are children of their job spans.

    https://github.com/livekit/agents/pull/3092 https://github.com/livekit/agents/issues/4416
    """

    async def entrypoint(ctx: JobContext) -> None:
        with collector.tracer.start_as_current_span("app.entrypoint"):
            await asyncio.sleep(0)
        ctx.shutdown("done")

    async def session_end(ctx: JobContext) -> None:
        with collector.tracer.start_as_current_span("app.on_session_end"):
            await asyncio.sleep(0)

    await run_job(entrypoint, agent_proto.Job(id="AJ_parent"), session_end=session_end)
    await collector.exported("app.entrypoint", "app.on_session_end")

    assert collector.parents_of("app.entrypoint") == {"job_entrypoint"}
    assert collector.parents_of("app.on_session_end") == {"on_session_end"}


async def test_framework_shutdown_leaves_the_applications_tracer_provider_open(
    collector: Collector, run_job: RunJob, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The framework exports through an application's own SDK provider without closing it,
    and adds the configured metadata to each job's spans.
    https://github.com/livekit/agents/pull/7428"""
    closed: list[bool] = []

    class ApplicationProvider(TracerProvider):
        def shutdown(self) -> None:
            closed.append(True)
            super().shutdown()

    provider = ApplicationProvider(shutdown_on_exit=False)
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: provider)
    monkeypatch.setattr(telemetry, "_provider_adopted", False)
    telemetry.configure(endpoint=collector.endpoint, metadata={"customer.label": "kept"})
    telemetry._install()

    async def entrypoint(ctx: JobContext) -> None:
        with provider.get_tracer("customer").start_as_current_span("customer.job"):
            pass
        ctx.shutdown("done")

    await run_job(entrypoint, agent_proto.Job(id="AJ_first"))
    await run_job(entrypoint, agent_proto.Job(id="AJ_second"))
    await collector.exported("customer.job")
    provider.shutdown()

    assert closed == [True], "the framework closed the application's provider"
    jobs = [s for s in collector.spans.values() if s.get("name") == "customer.job"]
    labels = [{a["key"]: a["value"] for a in span.get("attributes", [])} for span in jobs]
    assert len(jobs) == 2
    assert all(label["customer.label"]["stringValue"] == "kept" for label in labels)


# -- a call's thread: on its spans and log lines once resolved, omitted before and without one


class BrokenInput(FakeAudioInput):
    """An audio input whose first read fails, which the core reports with a warning of its own."""

    async def __anext__(self) -> rtc.AudioFrame:
        raise RuntimeError("input probe")


def _channel_of(span: OtlpSpan) -> str | None:
    fields = {a["key"]: a["value"] for a in span.get("attributes", [])}
    return fields["lk.channel"]["stringValue"] if "lk.channel" in fields else None


def _thread_of(span: OtlpSpan) -> str | None:
    fields = {a["key"]: a["value"] for a in span.get("attributes", [])}
    return fields["lk.thread_id"]["stringValue"] if "lk.thread_id" in fields else None


@pytest.mark.parametrize("resolved", [True, False])
async def test_a_jobs_spans_and_logs_carry_its_thread_once_resolved(
    collector: Collector,
    run_job: RunJob,
    thread_storage: Storage,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    resolved: bool,
) -> None:
    """Everything under a call inherits the job's thread: the entrypoint, the session it starts
    and that session's tools. What ran before the thread resolved carries none."""
    from livekit.agents.ipc import child

    logger = logging.getLogger("test.job_thread")
    thread_id = (await thread_storage.threads.create_thread()).thread_id

    async def resolve(
        storage: Storage, job: agent_proto.Job, *, partition_key: str
    ) -> Thread | None:
        assert job.thread_id == "AT_requested"
        logger.warning("resolving")
        with collector.tracer.start_as_current_span("app.resolving"):
            return Thread(storage, thread_id, partition_key=partition_key) if resolved else None

    async def entrypoint(ctx: JobContext) -> None:
        with collector.tracer.start_as_current_span("app.running"):
            logger.warning("running")
        agent = Agent(name="desk", instructions="Help.")

        @agent.tool
        async def hello() -> str:
            """Say hello."""
            with collector.tracer.start_as_current_span("app.hello"):
                logger.warning("in tool")
            return "hello"

        async with VoiceSession(llm=FakeLLM([tool_call("hello"), "ok"])) as session:
            await session.start(agent)
            await session.generate_reply(user_input="go")
        ctx.shutdown("done")

    from livekit.agents.log import _GlobalLogFieldsFilter

    monkeypatch.setattr(child, "_call_thread", resolve)
    job = agent_proto.Job(id="AJ_resolved", thread_id="AT_requested", agent_name="desk")
    log_filter = _GlobalLogFieldsFilter()
    caplog.handler.addFilter(log_filter)
    try:
        await run_job(entrypoint, job, storage=thread_storage)
    finally:
        caplog.handler.removeFilter(log_filter)

    before, running, in_tool = [r for r in caplog.records if r.name == logger.name]
    expected = thread_id if resolved else None
    # A dispatched job is on the voice channel before its thread resolves.
    assert [getattr(r, "lk.channel", None) for r in (before, running, in_tool)] == ["voice"] * 3
    assert not hasattr(before, "lk.thread_id")
    assert getattr(running, "lk.thread_id", None) == expected
    assert getattr(in_tool, "lk.thread_id", None) == expected
    await collector.exported(
        "app.resolving",
        "job_entrypoint",
        "app.running",
        "agent_session",
        "agent_turn",
        "llm_node",
        "function_tool",
        "app.hello",
    )
    for span in collector.spans.values():
        assert _channel_of(span) == "voice", span["name"]
        if span["name"] == "app.resolving":
            assert _thread_of(span) is None
        else:
            assert _thread_of(span) == expected, span["name"]


@pytest.mark.parametrize("bound", [True, False])
async def test_a_native_warning_carries_the_thread_the_sessions_storage_resolved(
    thread_storage: Storage, caplog: pytest.LogCaptureFixture, bound: bool
) -> None:
    """A warning the core logs from one of the session's tasks, forwarded from the core's own
    thread, carries the thread the session's start resolved; a thread handle alone resolves
    none."""
    thread_id = (await thread_storage.threads.create_thread()).thread_id
    thread = Thread(thread_storage, thread_id, partition_key="desk")
    store = None
    if bound:
        activation = await _core._core_ContextStores(thread_storage.threads).bound(
            thread_id, "desk"
        )
        store = ContextStore(activation=activation, thread=thread)
    async with VoiceSession(
        vad=FakeVAD(),
        stt=FakeSTT(["x"]),
        llm=FakeLLM(["ok"]),
        tts=FakeTTS(),
        aec_warmup_duration=None,
        thread=thread,
        context=store.bind() if store else None,
    ) as session:
        session.input.audio = BrokenInput()
        session.output.audio = FakeAudioOutput()
        await session.start(Agent(instructions="Help."))
        await until(lambda: "audio input failed" in caplog.text, "missing native warning")
    if store:
        store._close()
    record = next(r for r in caplog.records if "audio input failed" in r.getMessage())
    assert getattr(record, "lk.thread_id", None) == (thread_id if bound else None)
    # A session is a call with or without a job or a thread.
    assert getattr(record, "lk.channel", None) == "voice"


class ClosingProcessor(rtc.FrameProcessor[rtc.AudioFrame]):
    """An application's processor, logging as the session's closed callback closes it."""

    @property
    def enabled(self) -> bool:
        return True

    @enabled.setter
    def enabled(self, value: bool) -> None: ...

    def _process(self, frame: rtc.AudioFrame) -> rtc.AudioFrame:
        return frame

    def _close(self) -> None:
        logging.getLogger("test.session").warning("closing")


class BrokenToolset(llm.Toolset):
    async def setup(self) -> BrokenToolset:
        raise ValueError("setup probe")


@pytest.fixture
def thread_logs(caplog: pytest.LogCaptureFixture) -> Iterator[Callable[[], dict[str, object]]]:
    """The `lk.thread_id` of each line logged so far, by its message's first line."""
    from livekit.agents.log import _GlobalLogFieldsFilter

    def read() -> dict[str, object]:
        _core.flush_logs()
        return {
            r.getMessage().splitlines()[0]: getattr(r, "lk.thread_id", None) for r in caplog.records
        }

    fields = _GlobalLogFieldsFilter()
    caplog.handler.addFilter(fields)
    yield read
    caplog.handler.removeFilter(fields)


@pytest.mark.parametrize("caller", [None, "AT_caller"])
async def test_the_caller_of_start_continues_in_the_sessions_thread(
    collector: Collector,
    session_store: tuple[ContextStore, Thread],
    thread_logs: Callable[[], dict[str, object]],
    caller: str | None,
) -> None:
    """The code after `start()` runs under the session's span and in its thread, over the thread
    it called from. So does the session's closed callback."""
    store, thread = session_store
    logger = logging.getLogger("test.session")
    telemetry._activate(None, caller)
    session = VoiceSession(llm=FakeLLM(["ok"]), thread=thread, context=store.bind())
    logger.warning("before")
    await session.start(
        Agent(instructions="Help."),
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(noise_cancellation=ClosingProcessor())
        ),
    )
    logger.warning("after")
    with collector.tracer.start_as_current_span("app.after"):
        pass
    await session.aclose()

    logged = thread_logs()
    assert (logged["before"], logged["after"]) == (caller, thread.id)
    assert logged["closing"] == thread.id
    await collector.exported("app.after", "agent_session")
    [after] = [s for s in collector.spans.values() if s["name"] == "app.after"]
    assert _thread_of(after) == thread.id
    assert collector.parents_of("app.after") == {"agent_session"}


@pytest.mark.parametrize("caller", [None, "AT_caller"])
async def test_a_start_that_fails_after_its_storage_opened_logs_the_sessions_thread(
    session_store: tuple[ContextStore, Thread],
    thread_logs: Callable[[], dict[str, object]],
    caller: str | None,
) -> None:
    """The failure's own line and the cleanup it runs name the thread the storage resolved, not
    the caller's."""
    store, thread = session_store
    telemetry._activate(None, caller)
    session = VoiceSession(llm=FakeLLM(["ok"]), thread=thread, context=store.bind())
    with pytest.raises(Exception, match="setup probe"):
        await session.start(
            Agent(instructions="Help.", tools=[BrokenToolset(id="broken")]),
            room_options=room_io.RoomOptions(
                audio_input=room_io.AudioInputOptions(noise_cancellation=ClosingProcessor())
            ),
        )
    logged = thread_logs()
    [failure] = [m for m in logged if m.startswith("the session could not start")]
    assert logged[failure] == thread.id
    assert logged["closing"] == thread.id


async def test_a_native_warning_from_a_synchronously_started_task_carries_the_jobs_thread(
    run_job: RunJob, thread_storage: Storage, caplog: pytest.LogCaptureFixture
) -> None:
    """`VoiceSession.start` spawns the session's startup before the awaitable it returns is
    polled, so its tasks start outside any awaited `_core` future. A warning one of them logs
    still carries the job's thread. The job's log filter cannot add it: it skips the lines the
    core's own thread forwards for a job that shares its process."""
    thread_id = (await thread_storage.threads.create_thread()).thread_id

    async def entrypoint(ctx: JobContext) -> None:
        async with VoiceSession(
            vad=FakeVAD(),
            stt=FakeSTT(["x"]),
            llm=FakeLLM(["ok"]),
            tts=FakeTTS(),
            aec_warmup_duration=None,
        ) as session:
            session.input.audio = BrokenInput()
            session.output.audio = FakeAudioOutput()
            await session.start(Agent(instructions="Help."))
            await until(lambda: "audio input failed" in caplog.text, "missing native warning")
        ctx.shutdown("done")

    job = agent_proto.Job(id="AJ_native", thread_id=thread_id)
    await run_job(entrypoint, job, storage=thread_storage)
    record = next(r for r in caplog.records if "audio input failed" in r.getMessage())
    assert getattr(record, "lk.thread_id", None) == thread_id
    assert getattr(record, "lk.channel", None) == "voice"
    assert getattr(record, "job_id", None) == "AJ_native"


async def test_a_text_run_in_a_job_logs_the_jobs_id_without_joining_its_recording(
    collector: Collector,
    run_job: RunJob,
    thread_storage: Storage,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A run started inside a job logs for that job: a warning the core logs from the run's own
    task names the job and its thread. The job id is a log field only: the run's spans are not
    recorded for the job."""
    thread_id = (await thread_storage.threads.create_thread()).thread_id
    call = llm.FunctionToolCall(name="hello", arguments='{"name":"Sam",}', call_id="call_1")
    agent = Agent(name="desk", instructions="Help.", llm=FakeLLM([call, "ok"]))

    @agent.tool
    async def hello(name: str) -> str:
        """Say hello."""
        return name

    async def entrypoint(ctx: JobContext) -> None:
        await agent.run("go")
        ctx.shutdown("done")

    job = agent_proto.Job(id="AJ_text", thread_id=thread_id)
    job.room.sid = "RM_text"
    await run_job(entrypoint, job, storage=thread_storage)
    _core.flush_logs()
    [warning] = [
        r for r in caplog.records if "repaired malformed function-call JSON" in r.getMessage()
    ]
    assert getattr(warning, "job_id", None) == "AJ_text"
    assert getattr(warning, "lk.thread_id", None) == thread_id
    await collector.exported("job_entrypoint", "agent_run")
    stamped = {
        span["name"]: "job_id" in {a["key"] for a in span.get("attributes", [])}
        for span in collector.spans.values()
        if span["name"] in ("job_entrypoint", "agent_run")
    }
    assert stamped == {"job_entrypoint": True, "agent_run": False}


# -- an A2A turn's thread, and a text run's: its own store's, else its caller's


async def test_a2a_logs_and_spans_share_the_new_thread(
    a2a_door: Callable[[A2AHandler], AbstractAsyncContextManager[httpx.AsyncClient]],
    collector: Collector,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from livekit.agents.log import _GlobalLogFieldsFilter

    agent = Agent(name="desk", instructions="Help.", llm=FakeLLM(["ok"]))
    logger = logging.getLogger("test.thread")

    async def handler(ctx: A2ASessionContext) -> object:
        logger.warning("inside")
        return await TextSession(agent=agent).run(ctx.message)

    fields_filter = _GlobalLogFieldsFilter()
    caplog.handler.addFilter(fields_filter)
    try:
        async with a2a_door(handler) as door:
            response = await door.post("/v1", json=message_send("hello"))
            thread_id = response.json()["result"]["task"]["contextId"]
        logger.warning("outside")
    finally:
        caplog.handler.removeFilter(fields_filter)

    inside, outside = [r for r in caplog.records if r.name == logger.name]
    assert getattr(inside, "lk.thread_id", None) == thread_id
    assert not hasattr(outside, "lk.thread_id")
    await collector.exported("a2a_request", "agent_run")
    for span in collector.spans.values():
        if span["name"] in ("a2a_request", "agent_run"):
            fields = {a["key"]: a["value"] for a in span.get("attributes", [])}
            assert "thread_id" not in fields
            assert fields["lk.thread_id"] == {"stringValue": thread_id}


async def test_native_tool_warning_keeps_the_a2a_thread(
    a2a_door: Callable[[A2AHandler], AbstractAsyncContextManager[httpx.AsyncClient]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    call = llm.FunctionToolCall(name="hello", arguments='{"name":"Sam",}', call_id="call_1")
    agent = Agent(name="desk", instructions="Help.", llm=FakeLLM([call, "ok"]))

    @agent.tool
    async def hello(name: str) -> str:
        """Say hello."""
        return name

    async def handler(ctx: A2ASessionContext) -> object:
        return await TextSession(agent=agent).run(ctx.message)

    async with a2a_door(handler) as door:
        response = await door.post("/v1", json=message_send("hello"))
    _core.flush_logs()
    thread_id = response.json()["result"]["task"]["contextId"]
    [warning] = [
        r for r in caplog.records if "repaired malformed function-call JSON" in r.getMessage()
    ]
    assert not hasattr(warning, "thread_id")
    assert getattr(warning, "lk.thread_id", None) == thread_id
    assert getattr(warning, "lk.channel", None) == "a2a"


@pytest.mark.parametrize("session", [False, True])
async def test_nested_text_callbacks_inherit_only_the_a2a_telemetry_thread(
    a2a_door: Callable[[A2AHandler], AbstractAsyncContextManager[httpx.AsyncClient]],
    collector: Collector,
    caplog: pytest.LogCaptureFixture,
    session: bool,
) -> None:
    from livekit.agents.log import _GlobalLogFieldsFilter

    outer = Agent(name="desk", instructions="Help.", llm=FakeLLM([tool_call("child"), "ok"]))
    inner = Agent(name="inner", instructions="Help.", llm=FakeLLM([tool_call("note"), "ok"]))

    @inner.tool
    async def note() -> str:
        """Note the request."""
        with collector.tracer.start_as_current_span("app.inner"):
            logging.getLogger("test.nested").warning("nested")
        return "ok"

    @outer.tool
    async def child() -> str:
        """Ask the other agent."""
        if session:
            await TextSession(agent=inner).run("go")
        else:
            await inner.run("go")
        return "ok"

    async def handler(ctx: A2ASessionContext) -> object:
        return await TextSession(agent=outer).run(ctx.message)

    fields = _GlobalLogFieldsFilter()
    caplog.handler.addFilter(fields)
    try:
        async with a2a_door(handler) as door:
            response = await door.post("/v1", json=message_send("hello"))
    finally:
        caplog.handler.removeFilter(fields)
    thread_id = response.json()["result"]["task"]["contextId"]
    [record] = [r for r in caplog.records if r.name == "test.nested"]
    assert getattr(record, "lk.thread_id", None) == thread_id
    assert getattr(record, "lk.channel", None) == "a2a"
    await collector.exported("app.inner", "agent_run")
    for span in collector.spans.values():
        if span["name"] in ("app.inner", "agent_run", "function_tool"):
            attrs = {a["key"]: a["value"] for a in span.get("attributes", [])}
            assert "thread_id" not in attrs
            assert attrs["lk.thread_id"] == {"stringValue": thread_id}
            assert attrs["lk.channel"] == {"stringValue": "a2a"}


@pytest.mark.parametrize("exists", [True, False])
async def test_a2a_request_thread_on_invalid_delegation(
    a2a_door: Callable[[A2AHandler], AbstractAsyncContextManager[httpx.AsyncClient]],
    thread_storage: Storage,
    collector: Collector,
    exists: bool,
) -> None:
    async def handler(ctx: A2ASessionContext) -> object:
        pytest.fail("the request should not reach the handler")

    thread_id = (await thread_storage.threads.create_thread()).thread_id if exists else "AT_missing"
    request = message_send("hello", context_id=thread_id)
    params = request["params"]
    assert isinstance(params, dict)
    params["message"]["metadata"] = {"https://livekit.io/a2a/ext/agents/v1/partitionChain": "bad"}
    async with a2a_door(handler) as door:
        response = await door.post("/v1", json=request)
    if exists:
        assert "invalid delegation" in response.json()["error"]["message"]
    await collector.exported("a2a_request")
    [span] = [s for s in collector.spans.values() if s["name"] == "a2a_request"]
    attrs = {a["key"]: a["value"] for a in span.get("attributes", [])}
    assert "thread_id" not in attrs
    assert attrs.get("lk.thread_id") == ({"stringValue": thread_id} if exists else None)
    # The channel does not wait for the thread.
    assert attrs.get("lk.channel") == {"stringValue": "a2a"}


async def test_a2a_handler_failure_logs_keep_the_resolved_thread(
    a2a_door: Callable[[A2AHandler], AbstractAsyncContextManager[httpx.AsyncClient]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    from livekit.agents.log import _GlobalLogFieldsFilter

    threads: list[str] = []

    async def handler(ctx: A2ASessionContext) -> object:
        threads.append(ctx.thread.id)
        raise ValueError("handler failure")

    fields_filter = _GlobalLogFieldsFilter()
    caplog.handler.addFilter(fields_filter)
    try:
        async with a2a_door(handler) as door:
            await door.post("/v1", json=message_send("hello"))
        _core.flush_logs()
    finally:
        caplog.handler.removeFilter(fields_filter)

    [thread_id] = threads
    failures = [r for r in caplog.records if "the a2a_session handler raised" in r.getMessage()]
    assert any("ValueError: handler failure" in getattr(r, "lk.pii.error", "") for r in failures)
    assert all("handler failure" not in r.getMessage() for r in failures)
    assert all(getattr(r, "lk.thread_id", None) == thread_id for r in failures)
    assert all(getattr(r, "lk.channel", None) == "a2a" for r in failures)


async def test_job_uses_the_bound_runs_thread_for_logs_and_spans(
    run_job: RunJob,
    thread_storage: Storage,
    collector: Collector,
    caplog: pytest.LogCaptureFixture,
) -> None:
    job_id = (await thread_storage.threads.create_thread()).thread_id
    store_id = (await thread_storage.threads.create_thread()).thread_id
    stores: list[ContextStore] = []
    ready, done = threading.Event(), threading.Event()

    async def lend(ctx: JobContext) -> None:
        stores.append(ctx.store)
        ready.set()
        await asyncio.to_thread(done.wait, 5)
        ctx.shutdown("done")

    class Probe(llm.Toolset):
        def for_run(self, ctx: RunContext[object]) -> llm.Toolset:
            with pytest.raises(RuntimeError, match="no agent runs"):
                _ = ctx.agent.chat_ctx
            with collector.tracer.start_as_current_span("app.select"):
                logging.getLogger("test.bound").warning("select")
            return self

        async def setup(self) -> Probe:
            logging.getLogger("test.bound").warning("setup")
            return await super().setup()

    async def use(ctx: JobContext) -> None:
        agent = Agent(
            name="desk",
            instructions="Help.",
            llm=FakeLLM([tool_call("note"), "ok"]),
            tools=[Probe(id="probe")],
        )

        @agent.tool
        async def note() -> str:
            """Note the request."""
            with collector.tracer.start_as_current_span("app.bound"):
                logging.getLogger("test.bound").warning("bound")
            return "ok"

        try:
            assert await asyncio.to_thread(ready.wait, 5)
            await TextSession(agent=agent).run("go", context=stores[0].bind())
        finally:
            done.set()
        ctx.shutdown("done")

    await asyncio.gather(
        run_job(lend, agent_proto.Job(id="AJ_store", thread_id=store_id), storage=thread_storage),
        run_job(use, agent_proto.Job(id="AJ_job", thread_id=job_id), storage=thread_storage),
    )
    records = [r for r in caplog.records if r.name == "test.bound"]
    assert [r.getMessage() for r in records] == ["select", "setup", "bound"]
    got = {r.getMessage(): getattr(r, "lk.thread_id", None) for r in records}
    # `for_run` selects the toolsets in the caller's own code, before the run opens its store.
    assert got == {"select": job_id, "setup": store_id, "bound": store_id}
    await collector.exported("agent_run", "app.bound", "app.select")
    for span in collector.spans.values():
        if span["name"] in ("app.bound", "agent_run"):
            assert _thread_of(span) == store_id, span["name"]
        if span["name"] == "app.select":
            assert _thread_of(span) == job_id


@pytest.mark.parametrize("token", [None, "remote-token"])
async def test_a_bound_store_does_not_share_the_job_thread_with_a_remote_tool(
    peer: Peer, run_job: RunJob, thread_storage: Storage, token: str | None
) -> None:
    thread_id = (await thread_storage.threads.create_thread()).thread_id
    remote = RemoteAgent(
        peer.url, id="remote", name="flights", description="Book flights.", token=token
    )
    agent = Agent(
        name="desk",
        instructions="Help.",
        tools=[remote.as_tool()],
        llm=FakeLLM([tool_call("flights", request="go"), "ok"]),
    )

    async def entrypoint(ctx: JobContext) -> None:
        assert ctx.thread is not None and ctx.thread.id == thread_id
        await TextSession(agent=agent).run("go", context=ctx.store.bind())
        ctx.shutdown("done")

    await run_job(
        entrypoint,
        agent_proto.Job(id="AJ_bound", thread_id=thread_id),
        storage=thread_storage,
        env={"LIVEKIT_API_KEY": "devkey", "LIVEKIT_API_SECRET": "x" * 36},
    )
    [message] = peer.messages
    assert thread_id not in json.dumps(message)


async def test_a_thread_handle_does_not_resolve_an_in_memory_text_store(
    collector: Collector, thread_storage: Storage, caplog: pytest.LogCaptureFixture
) -> None:
    store = ContextStore(thread=Thread(thread_storage, "AT_missing"))
    call = llm.FunctionToolCall(name="hello", arguments='{"name":"Sam",}', call_id="call_1")
    agent = Agent(name="desk", instructions="Help.", llm=FakeLLM([call, "ok"]))

    @agent.tool
    async def hello(name: str) -> str:
        """Say hello."""
        with collector.tracer.start_as_current_span("app.hello"):
            return name

    await TextSession(agent=agent).run("go", context=store.bind())
    _core.flush_logs()
    [warning] = [
        r for r in caplog.records if "repaired malformed function-call JSON" in r.getMessage()
    ]
    assert not hasattr(warning, "lk.thread_id")
    await collector.exported("agent_run", "llm_request", "function_tool", "app.hello")
    for span in collector.spans.values():
        assert not {"thread_id", "lk.thread_id"}.intersection(
            a["key"] for a in span.get("attributes", [])
        )


@pytest.mark.parametrize("run", ["bound", "session", "agent"])
@pytest.mark.parametrize("resolved", [True, False])
async def test_job_reports_only_the_thread_returned_by_storage(
    collector: Collector,
    run_job: RunJob,
    thread_storage: Storage,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    resolved: bool,
    run: str,
) -> None:
    """A text run in a job reports the thread storage returned for the job, never the one the
    dispatch asked for: on its own spans, its tools' and the application's, and on log lines."""
    from livekit.agents.ipc import child

    logger = logging.getLogger("test.job_thread")
    thread_id = (await thread_storage.threads.create_thread()).thread_id

    async def resolve(
        storage: Storage, job: agent_proto.Job, *, partition_key: str
    ) -> Thread | None:
        assert job.thread_id == "AT_requested"
        logger.warning("resolving")
        with collector.tracer.start_as_current_span("app.resolving"):
            return Thread(storage, thread_id, partition_key=partition_key) if resolved else None

    async def entrypoint(ctx: JobContext) -> None:
        with collector.tracer.start_as_current_span("app.running"):
            logger.warning("running")
        agent = Agent(name="desk", instructions="Help.", llm=FakeLLM([tool_call("hello"), "ok"]))

        @agent.tool
        async def hello() -> str:
            """Say hello."""
            with collector.tracer.start_as_current_span("app.hello"):
                return "hello"

        if run == "agent":
            await agent.run("go")
        elif run == "session":
            await TextSession(agent=agent).run("go")
        else:
            await TextSession(agent=agent).run("go", context=ctx.store.bind())
        ctx.shutdown("done")

    monkeypatch.setattr(child, "_call_thread", resolve)
    job = agent_proto.Job(id="AJ_resolved", thread_id="AT_requested", agent_name="desk")
    await run_job(entrypoint, job, storage=thread_storage)
    before, during = [r for r in caplog.records if r.name == logger.name]
    assert not hasattr(before, "lk.thread_id")
    assert getattr(during, "lk.thread_id", None) == (thread_id if resolved else None)
    await collector.exported(
        "app.resolving",
        "job_entrypoint",
        "app.running",
        "agent_run",
        "llm_request",
        "function_tool",
        "app.hello",
    )
    for span in collector.spans.values():
        expected = thread_id if resolved and span["name"] != "app.resolving" else None
        assert _thread_of(span) == expected, span["name"]


# -- the channel a request arrived on


async def test_live_invocations_use_their_own_message_channel(
    a2a_door: Callable[..., AbstractAsyncContextManager[httpx.AsyncClient]],
    collector: Collector,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A message a live handler takes while another turn runs is on its own channel, not on the
    channel of the turn that opened the session."""
    from datetime import timedelta

    def request(text: str, channel: str, thread: str | None = None) -> dict[str, object]:
        body = message_send(text, message_id=channel, context_id=thread)
        params = body["params"]
        assert isinstance(params, dict)
        params["message"]["metadata"] = {CHANNEL: channel}
        return body

    def reply(chat: llm.ChatContext) -> str | llm.FunctionToolCall:
        if any(
            item.type == "function_call_output" and item.output == "Booked." for item in chat.items
        ):
            return "Booked."
        last = chat.items[-1]
        if last.type == "message" and last.role == "user":
            if last.text_content == "Reserve a room.":
                return tool_call("reserve")
            return llm.FunctionToolCall(
                name="check_in", arguments='{"day":"Friday",}', call_id="side"
            )
        return "Done."

    agent = Agent(name="desk", instructions="Help.", llm=FakeLLM(reply))
    started, release = asyncio.Event(), asyncio.Event()

    @agent.tool
    async def reserve(ctx: RunContext) -> str:
        """Reserve the room."""
        await ctx.update("Checking availability.")
        started.set()
        await release.wait()
        return "Booked."

    @agent.tool
    async def check_in(day: str) -> str:
        """Look up check-in time."""
        return "3pm"

    threads: list[str] = []

    async def handler(ctx: A2ASessionContext) -> object:
        threads.append(ctx.thread.id)
        if ctx.message.text_content == "Fail":
            raise ValueError("side request failed")
        return await agent.run(ctx.message, context=ctx.store.bind())

    async with a2a_door(handler, inbox="live", debounce=timedelta()) as door:
        first = request("Reserve a room.", "whatsapp")
        booking = asyncio.create_task(door.post("/v1", json=first))
        try:
            await until(started.is_set, "booking did not start")
            side = request("When is check-in?", "sms", threads[0])
            response = await door.post("/v1", json=side)
            assert response.json()["result"]["task"]["status"]["state"] == "TASK_STATE_COMPLETED"
            await door.post("/v1", json=request("Fail", "email", threads[0]))
        finally:
            release.set()
            await booking

    _core.flush_logs()
    [warning] = [
        r for r in caplog.records if "repaired malformed function-call JSON" in r.getMessage()
    ]
    [failure] = [
        r
        for r in caplog.records
        if "ValueError: side request failed" in getattr(r, "lk.pii.error", "")
    ]
    assert getattr(warning, "lk.channel") == "sms"
    assert getattr(failure, "lk.channel") == "email"
    await collector.exported("agent_run")
    runs = [span for span in collector.spans.values() if span["name"] == "agent_run"]
    assert {_channel_of(span) for span in runs} == {"whatsapp", "sms"}


class ChannelProbe(llm.Toolset):
    def __init__(self, collector: Collector) -> None:
        super().__init__(id="probe")
        self.tracer = collector.tracer

    async def setup(self) -> ChannelProbe:
        with self.tracer.start_as_current_span("app.setup"):
            return await super().setup()

    async def aclose(self) -> None:
        with self.tracer.start_as_current_span("app.close"):
            await super().aclose()


async def test_a2a_channel_follows_each_message_on_the_same_thread(
    a2a_door: Callable[[A2AHandler], AbstractAsyncContextManager[httpx.AsyncClient]],
    collector: Collector,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Each message of one thread is on its own channel: the one it names, `a2a` when it names
    none, and `delegation` for a delegation whatever it names."""
    from livekit.agents.log import _GlobalLogFieldsFilter

    logger = logging.getLogger("test.channel")
    # `text` is passed through as any name is: only a run no request started is `chat`.
    channels = ["sms", "whatsapp", "text", "a2a", "delegation"]

    async def handler(ctx: A2ASessionContext) -> object:
        logger.warning("handling")
        with collector.tracer.start_as_current_span("app.channel"):
            return await Agent(
                name="desk",
                instructions="Help.",
                llm=FakeLLM(["ok"]),
                tools=[ChannelProbe(collector)],
            ).run(ctx.message)

    fields = _GlobalLogFieldsFilter()
    caplog.handler.addFilter(fields)
    try:
        async with a2a_door(handler) as door:
            thread = None
            for channel in channels:
                body = message_send("hello", message_id=channel, context_id=thread)
                params = body["params"]
                assert isinstance(params, dict)
                metadata = {}
                if channel != "a2a":
                    metadata[CHANNEL] = channel
                if channel == "delegation":
                    metadata[CHANNEL] = "email"
                    metadata[KIND] = "delegation"
                params["message"]["metadata"] = metadata
                response = await door.post("/v1", json=body)
                resolved = response.json()["result"]["task"]["contextId"]
                assert thread is None or thread == resolved
                thread = resolved
        logger.warning("outside")
    finally:
        caplog.handler.removeFilter(fields)
    assert [getattr(r, "lk.channel", None) for r in caplog.records if r.name == logger.name] == [
        *channels,
        None,
    ]
    names = ("a2a_request", "agent_run", "llm_request", "app.channel", "app.setup", "app.close")
    await collector.exported(*names)
    for name in names:
        values = [_channel_of(s) for s in collector.spans.values() if s["name"] == name]
        assert sorted(str(value) for value in values) == sorted(channels), name


@pytest.mark.parametrize("standalone", ["agent", "session"])
async def test_standalone_text_has_a_channel_without_a_resolved_thread(
    standalone: str, collector: Collector, thread_storage: Storage, caplog: pytest.LogCaptureFixture
) -> None:
    """A run no request started is on the chat channel, with or without a thread."""
    store = ContextStore(thread=Thread(thread_storage, "AT_missing"))
    call = llm.FunctionToolCall(name="hello", arguments='{"name":"Sam",}', call_id="call_1")
    agent = Agent(
        name="desk",
        instructions="Help.",
        llm=FakeLLM([call, "ok"]),
        tools=[ChannelProbe(collector)],
    )

    @agent.tool
    async def hello(name: str) -> str:
        """Say hello."""
        with collector.tracer.start_as_current_span("app.hello"):
            return name

    if standalone == "agent":
        await agent.run("go")
    else:
        await TextSession(agent=agent).run("go", context=store.bind())
    _core.flush_logs()
    [warning] = [
        r for r in caplog.records if "repaired malformed function-call JSON" in r.getMessage()
    ]
    assert not hasattr(warning, "lk.thread_id")
    assert getattr(warning, "lk.channel") == "chat"
    await collector.exported(
        "agent_run", "llm_request", "function_tool", "app.hello", "app.setup", "app.close"
    )
    for span in collector.spans.values():
        assert _thread_of(span) is None
        assert _channel_of(span) == "chat", span["name"]


async def test_standalone_voice_start_sets_the_callers_channel(collector: Collector) -> None:
    async with VoiceSession(llm=FakeLLM(["Hello."]), tts=FakeTTS()) as session:
        session.output.audio = FakeAudioOutput()
        await session.start(Agent(instructions="Help."))
        with collector.tracer.start_as_current_span("app.after_start"):
            await Agent(name="desk", instructions="Help.", llm=FakeLLM(["ok"])).run("go")

    await collector.exported("agent_session", "app.after_start", "agent_run")
    for span in collector.spans.values():
        assert _channel_of(span) == "voice", span["name"]


async def test_a_jobs_channel_is_the_one_its_dispatch_names(
    collector: Collector,
    run_job: RunJob,
    thread_storage: Storage,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A job whose dispatch names the phone channel reports `phone`, not a call's default
    `voice`: before its thread resolves, in its own code, on a line the core logs, on its spans
    and on a run it starts."""
    from livekit.agents.ipc import child
    from livekit.agents.log import _GlobalLogFieldsFilter

    logger = logging.getLogger("test.job_channel")

    async def resolve(
        storage: Storage, job: agent_proto.Job, *, partition_key: str
    ) -> Thread | None:
        logger.warning("resolving")
        return None

    async def entrypoint(ctx: JobContext) -> None:
        logger.warning("running")
        await Agent(name="desk", instructions="Help.", llm=FakeLLM(["ok"])).run("go")
        async with VoiceSession(
            vad=FakeVAD(),
            stt=FakeSTT(["x"]),
            llm=FakeLLM(["ok"]),
            tts=FakeTTS(),
            aec_warmup_duration=None,
        ) as session:
            session.input.audio = BrokenInput()
            session.output.audio = FakeAudioOutput()
            await session.start(Agent(instructions="Help."))
            with collector.tracer.start_as_current_span("app.phone"):
                await until(lambda: "audio input failed" in caplog.text, "missing native warning")
        ctx.shutdown("done")

    monkeypatch.setattr(child, "_call_thread", resolve)
    # `Job.thread_session_channel = TSC_PHONE` (field 16, value 3), which the core reads; the
    # Python protocol package in use has no name for the field yet and keeps it as it is.
    phone = bytes([16 << 3 & 0x7F | 0x80, 16 << 3 >> 7, 3])
    job = agent_proto.Job.FromString(agent_proto.Job(id="AJ_phone").SerializeToString() + phone)
    log_filter = _GlobalLogFieldsFilter()
    caplog.handler.addFilter(log_filter)
    try:
        await run_job(entrypoint, job, storage=thread_storage)
    finally:
        caplog.handler.removeFilter(log_filter)

    before, running = [r for r in caplog.records if r.name == logger.name]
    native = next(r for r in caplog.records if "audio input failed" in r.getMessage())
    assert [getattr(r, "lk.channel", None) for r in (before, running, native)] == ["phone"] * 3
    await collector.exported("job_entrypoint", "agent_session", "agent_run", "app.phone")
    for span in collector.spans.values():
        assert _channel_of(span) == "phone", span["name"]


@pytest.mark.parametrize("allow_pii", [True, False])
async def test_job_logs_reach_the_application_with_its_own_policy(
    collector: Collector, run_job: RunJob, allow_pii: bool
) -> None:
    from livekit.agents import APIStatusError

    telemetry.configure(endpoint=collector.endpoint, allow_pii=allow_pii)
    logger = logging.getLogger("customer.logs")
    logger.warning("outside the job")

    async def entrypoint(ctx: JobContext) -> None:
        try:
            raise APIStatusError("private message", status_code=429, request_id="request-id")
        except APIStatusError:
            logger.exception("request failed", extra={"lk.pii.input": "private text"})
        logger.warning("retrying")
        ctx.init_recording({"logs": False})
        ctx.shutdown("done")

    await run_job(entrypoint, agent_proto.Job(id="AJ_logs"))
    await collector.exported()
    logs = [
        record
        for request in collector.logs
        for resource in request.resource_logs
        for scope in resource.scope_logs
        if scope.scope.name == "customer.logs"
        for record in scope.log_records
    ]
    # `WARN` is OpenTelemetry's name for the level Python calls `WARNING`
    assert [(r.body.string_value, r.severity_text, r.severity_number) for r in logs] == [
        ("request failed", "ERROR", 17),
        ("retrying", "WARN", 13),
    ]
    attrs = {a.key: a.value for a in logs[0].attributes}
    assert attrs["code.file.path"].string_value == __file__
    assert attrs["code.function.name"].string_value == "entrypoint"
    assert attrs["code.line.number"].int_value > 0
    assert attrs["job_id"].string_value == "AJ_logs"
    [version] = {
        a.value.string_value
        for request in collector.logs
        for resource in request.resource_logs
        for a in resource.resource.attributes
        if a.key == "lk.sdk.version"
    }
    assert version
    assert attrs["lk.channel"].string_value == "voice"
    assert attrs["request_id"].string_value == "request-id"
    assert attrs["status_code"].int_value == 429
    assert attrs["exception.type"].string_value == "APIStatusError"
    assert ("lk.pii.input" in attrs) == allow_pii
    assert ("private message" in str(logs)) == allow_pii


@pytest.mark.parametrize(
    ("requested", "hosted", "expected"), [(True, False, 1), (False, False, 0), (True, True, 0)]
)
async def test_job_ends_before_the_recording_decision(
    collector: Collector,
    run_job: RunJob,
    monkeypatch: pytest.MonkeyPatch,
    requested: bool,
    hosted: bool,
    expected: int,
) -> None:
    monkeypatch.setenv("LIVEKIT_OBSERVABILITY_URL", collector.endpoint)
    monkeypatch.setenv("LIVEKIT_HOSTED_LOGS_HANDED_OFF", "1" if hosted else "0")

    async def entrypoint(ctx: JobContext) -> None:
        logging.getLogger("early").warning("startup failed", extra={"lk.pii.error": "secret"})
        ctx.shutdown("done")

    await run_job(
        entrypoint,
        agent_proto.Job(id="AJ_early", enable_recording=requested, enable_redaction=True),
        fake_job=False,
        env={"LIVEKIT_API_KEY": "key", "LIVEKIT_API_SECRET": "a" * 32},
    )
    await collector.exported()
    assert len(collector.cloud_logs) == expected
    assert "secret" not in str(collector.cloud_logs)
    if expected:
        assert "startup failed" in str(collector.cloud_logs)
    assert "startup failed" in str(collector.logs)
