from __future__ import annotations

import asyncio
import gc
import weakref
from collections.abc import Iterator
from typing import Any

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from livekit.agents import (
    Agent,
    AgentSession,
    AgentTask,
    RunContext,
    StopResponse,
    function_tool,
)
from livekit.agents.llm import ChatContext, ChatMessage, FunctionToolCall
from livekit.agents.telemetry import otel_metrics, set_tracer_provider, trace_types, tracer

from .fake_session import FakeActions, create_session, run_session

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]

HANDOFF_CALL = FunctionToolCall(name="handoff", arguments="{}", call_id="call_1")


class Greeter(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="greeter")

    async def on_enter(self) -> None:
        self.session.generate_reply(instructions="greet")


async def _messages(
    actions: FakeActions,
    agent: Agent,
    *,
    drain_delay: float = 2.0,
    turn_handling: Any = None,
) -> list[ChatMessage]:
    session = create_session(actions, turn_handling=turn_handling)
    events: list = []
    session.on("conversation_item_added", events.append)
    await run_session(session, agent, drain_delay=drain_delay)
    return [ev.item for ev in events if ev.item.type == "message"]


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


def _agent_turn_spans(exporter: InMemorySpanExporter) -> list[ReadableSpan]:
    return [s for s in exporter.get_finished_spans() if s.name == "agent_turn"]


def _by_role(messages: list[ChatMessage], role: str) -> list[ChatMessage]:
    return [m for m in messages if m.role == role]


def _assert_answers(assistant: ChatMessage, user: ChatMessage) -> None:
    assert assistant.metrics["e2e_latency"] == pytest.approx(
        assistant.metrics["started_speaking_at"] - user.metrics["stopped_speaking_at"]
    )


async def test_handoff_reply_reports_e2e_latency() -> None:
    """A tool returning the next agent: its on_enter reply answers the user turn."""

    class Router(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="router")

        @function_tool
        async def handoff(self, ctx: RunContext) -> Agent:
            return Greeter()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "go")
    actions.add_llm("", tool_calls=[HANDOFF_CALL])
    actions.add_llm("hello from the greeter", input="greet")
    actions.add_tts(1.0)

    messages = await _messages(actions, Router())
    (user,) = _by_role(messages, "user")
    (greeting,) = _by_role(messages, "assistant")
    assert greeting.text_content == "hello from the greeter"
    _assert_answers(greeting, user)


async def test_update_agent_from_tool_reports_e2e_latency() -> None:
    """A tool calling update_agent itself is the same handoff."""

    class Router(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="router")

        @function_tool
        async def handoff(self, ctx: RunContext) -> None:
            self.session.update_agent(Greeter())

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "go")
    actions.add_llm("", tool_calls=[HANDOFF_CALL])
    actions.add_llm("hello from the greeter", input="greet")
    actions.add_tts(1.0)

    messages = await _messages(actions, Router())
    (user,) = _by_role(messages, "user")
    (greeting,) = _by_role(messages, "assistant")
    _assert_answers(greeting, user)


async def test_speech_before_handoff_answers_the_turn() -> None:
    """The LLM speaks and hands off in one step: the speech answers, the greeting does not."""

    class Router(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="router")

        @function_tool
        async def handoff(self, ctx: RunContext) -> Agent:
            return Greeter()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "go")
    actions.add_llm("let me transfer you", tool_calls=[HANDOFF_CALL])
    actions.add_tts(1.0)
    actions.add_llm("hello from the greeter", input="greet")
    actions.add_tts(1.0)

    messages = await _messages(actions, Router())
    (user,) = _by_role(messages, "user")
    transfer, greeting = _by_role(messages, "assistant")
    assert transfer.text_content == "let me transfer you"
    _assert_answers(transfer, user)
    assert "e2e_latency" not in greeting.metrics


async def test_tool_reply_before_handoff_answers_the_turn() -> None:
    """A tool returning (agent, text): the tool reply answers, the greeting does not."""

    class Router(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="router")

        @function_tool
        async def handoff(self, ctx: RunContext) -> tuple[Agent, str]:
            return Greeter(), "transferring"

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "go")
    actions.add_llm("", tool_calls=[HANDOFF_CALL])
    actions.add_llm("transferring you now", input="transferring")
    actions.add_tts(1.0)
    actions.add_llm("hello from the greeter", input="greet")
    actions.add_tts(1.0)

    messages = await _messages(actions, Router())
    (user,) = _by_role(messages, "user")
    tool_reply, greeting = _by_role(messages, "assistant")
    assert tool_reply.text_content == "transferring you now"
    _assert_answers(tool_reply, user)
    assert "e2e_latency" not in greeting.metrics


async def test_say_in_on_enter_answers_the_turn() -> None:
    """A say() greeting is the first thing the user hears; the reply after it is not."""

    class SayGreeter(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="say greeter")

        async def on_enter(self) -> None:
            await self.session.say("welcome")
            self.session.generate_reply(instructions="greet")

    class Router(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="router")

        @function_tool
        async def handoff(self, ctx: RunContext) -> Agent:
            return SayGreeter()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "go")
    actions.add_llm("", tool_calls=[HANDOFF_CALL])
    actions.add_tts(1.0, input="welcome")
    actions.add_llm("how can I help", input="greet")
    actions.add_tts(1.0)

    messages = await _messages(actions, Router())
    (user,) = _by_role(messages, "user")
    welcome, reply = _by_role(messages, "assistant")
    assert welcome.text_content == "welcome"
    _assert_answers(welcome, user)
    assert "e2e_latency" not in reply.metrics


async def test_concurrent_on_enter_speeches_answer_once() -> None:
    """say() and generate_reply() queued together from on_enter: only the first reports."""

    class DoubleGreeter(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="double greeter")

        async def on_enter(self) -> None:
            self.session.say("welcome")
            self.session.generate_reply(instructions="greet")

    class Router(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="router")

        @function_tool
        async def handoff(self, ctx: RunContext) -> Agent:
            return DoubleGreeter()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "go")
    actions.add_llm("", tool_calls=[HANDOFF_CALL])
    actions.add_tts(1.0, input="welcome")
    actions.add_llm("how can I help", input="greet")
    actions.add_tts(1.0)

    messages = await _messages(actions, Router())
    (user,) = _by_role(messages, "user")
    welcome, reply = _by_role(messages, "assistant")
    assert welcome.text_content == "welcome"
    _assert_answers(welcome, user)
    assert "e2e_latency" not in reply.metrics


async def test_unstored_say_in_on_enter_still_answers_the_turn() -> None:
    """say(add_to_chat_ctx=False) plays the answer; the reply after it reports nothing."""

    class QuietGreeter(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="quiet greeter")

        async def on_enter(self) -> None:
            await self.session.say("welcome", add_to_chat_ctx=False)
            self.session.generate_reply(instructions="greet")

    class Router(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="router")

        @function_tool
        async def handoff(self, ctx: RunContext) -> Agent:
            return QuietGreeter()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "go")
    actions.add_llm("", tool_calls=[HANDOFF_CALL])
    actions.add_tts(1.0, input="welcome")
    actions.add_llm("how can I help", input="greet")
    actions.add_tts(1.0)

    messages = await _messages(actions, Router())
    (reply,) = _by_role(messages, "assistant")
    assert reply.text_content == "how can I help"
    assert "e2e_latency" not in reply.metrics


async def test_nested_handoff_in_on_enter_reports_e2e_latency() -> None:
    """on_enter awaits an AgentTask: the task's own on_enter reply answers the user turn."""

    class AskName(AgentTask[None]):
        def __init__(self) -> None:
            super().__init__(instructions="ask name")

        async def on_enter(self) -> None:
            self.session.generate_reply(instructions="ask_name")

        @function_tool
        async def record_name(self, ctx: RunContext, name: str) -> str:
            """Called when the user provides their name."""
            self.complete(None)
            return "recorded"

    class Survey(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="survey")

        async def on_enter(self) -> None:
            await AskName()

    class Router(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="router")

        @function_tool
        async def handoff(self, ctx: RunContext) -> Agent:
            return Survey()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "go")
    actions.add_llm("", tool_calls=[HANDOFF_CALL])
    actions.add_llm("what is your name?", input="ask_name")
    actions.add_tts(1.0)
    actions.add_user_speech(6.0, 7.0, "Bob")
    actions.add_llm(
        "",
        tool_calls=[
            FunctionToolCall(name="record_name", arguments='{"name": "Bob"}', call_id="c2")
        ],
    )

    messages = await _messages(actions, Router())
    go, _bob = _by_role(messages, "user")
    (question,) = _by_role(messages, "assistant")
    assert question.text_content == "what is your name?"
    _assert_answers(question, go)


async def test_task_spawned_in_on_enter_speaks_after_the_turn() -> None:
    """on_enter returned without speaking; a speech from a task it spawned is a new utterance."""

    class LateGreeter(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="late greeter")
            self._task: asyncio.Task[None] | None = None

        async def on_enter(self) -> None:
            async def _greet_later() -> None:
                await asyncio.sleep(0.5)
                self.session.generate_reply(instructions="greet")

            self._task = asyncio.create_task(_greet_later())

    class Router(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="router")

        @function_tool
        async def handoff(self, ctx: RunContext) -> Agent:
            return LateGreeter()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "go")
    actions.add_llm("", tool_calls=[HANDOFF_CALL])
    actions.add_llm("hello from the greeter", input="greet")
    actions.add_tts(1.0)

    messages = await _messages(actions, Router())
    (greeting,) = _by_role(messages, "assistant")
    assert "e2e_latency" not in greeting.metrics


async def test_new_user_turn_supersedes_the_handoff_turn() -> None:
    """A user turn arriving before on_enter speaks is the one answered next; a late speech answers nothing."""

    class LateGreeter(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="late greeter")
            self._task: asyncio.Task[None] | None = None

        async def on_enter(self) -> None:
            async def _greet_later() -> None:
                await asyncio.sleep(4.0)
                self.session.generate_reply(instructions="greet")

            self._task = asyncio.create_task(_greet_later())

    class Router(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="router")

        @function_tool
        async def handoff(self, ctx: RunContext) -> Agent:
            return LateGreeter()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "go")
    actions.add_llm("", tool_calls=[HANDOFF_CALL])
    actions.add_user_speech(4.0, 4.5, "hello again")
    actions.add_llm("hi again")
    actions.add_tts(1.0)
    actions.add_llm("hello from the greeter", input="greet")
    actions.add_tts(1.0)

    messages = await _messages(actions, Router(), drain_delay=4.0)
    _go, again = _by_role(messages, "user")
    reply, greeting = _by_role(messages, "assistant")
    assert reply.text_content == "hi again"
    _assert_answers(reply, again)
    assert greeting.text_content == "hello from the greeter"
    assert "e2e_latency" not in greeting.metrics


async def test_inline_task_in_tool_answers_each_turn() -> None:
    """user -> tool -> await task -> task asks -> user answers -> task done -> tool reply."""

    class AskEmail(AgentTask[str]):
        def __init__(self) -> None:
            super().__init__(instructions="ask email")

        async def on_enter(self) -> None:
            self.session.generate_reply(instructions="ask_email")

        @function_tool
        async def record_email(self, ctx: RunContext, email: str) -> None:
            """Called when the user provides their email."""
            self.complete(email)

    class Booker(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="booker")

        @function_tool
        async def book(self, ctx: RunContext) -> str:
            """Book a room."""
            email = await AskEmail()
            return f"booked for {email}"

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "book a room")
    actions.add_llm("", tool_calls=[FunctionToolCall(name="book", arguments="{}", call_id="c1")])
    actions.add_llm("what is your email?", input="ask_email")
    actions.add_tts(1.0)
    actions.add_user_speech(6.0, 7.0, "a@b.com")
    actions.add_llm(
        "",
        tool_calls=[
            FunctionToolCall(name="record_email", arguments='{"email": "a@b.com"}', call_id="c2")
        ],
    )
    actions.add_llm("your room is booked", input="booked for a@b.com")
    actions.add_tts(1.0)

    messages = await _messages(actions, Booker(), drain_delay=4.0)
    book, email = _by_role(messages, "user")
    question, confirmation = _by_role(messages, "assistant")
    assert question.text_content == "what is your email?"
    _assert_answers(question, book)
    assert confirmation.text_content == "your room is booked"
    _assert_answers(confirmation, email)


def _handoff_later(session: AgentSession, delay: float) -> None:
    """A handoff nothing in the conversation caused, like a timer or an external event."""
    asyncio.get_event_loop().call_later(delay, session.update_agent, Greeter())


async def test_silent_tool_ends_the_turn() -> None:
    """A tool with no reply and no handoff ends the chain; a later unrelated handoff answers nothing."""

    class Router(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="router")

        @function_tool
        async def handoff(self, ctx: RunContext) -> None:
            _handoff_later(self.session, 2.0)

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "go")
    actions.add_llm("", tool_calls=[HANDOFF_CALL])
    actions.add_llm("hello from the greeter", input="greet")
    actions.add_tts(1.0)

    messages = await _messages(actions, Router(), drain_delay=4.0)
    (greeting,) = _by_role(messages, "assistant")
    assert "e2e_latency" not in greeting.metrics


async def test_silent_on_enter_ends_the_turn() -> None:
    """An on_enter that returns without speaking declines the turn; a later handoff answers nothing."""

    class Silent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="silent")

        async def on_enter(self) -> None:
            _handoff_later(self.session, 2.0)

    class Router(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="router")

        @function_tool
        async def handoff(self, ctx: RunContext) -> Agent:
            return Silent()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "go")
    actions.add_llm("", tool_calls=[HANDOFF_CALL])
    actions.add_llm("hello from the greeter", input="greet")
    actions.add_tts(1.0)

    messages = await _messages(actions, Router(), drain_delay=4.0)
    (greeting,) = _by_role(messages, "assistant")
    assert "e2e_latency" not in greeting.metrics


async def test_reply_after_awaited_task_in_on_enter_answers_the_last_turn() -> None:
    """on_enter awaits a task, then replies: the reply answers the turn the task left open."""

    class AskName(AgentTask[str]):
        def __init__(self) -> None:
            super().__init__(instructions="ask name")

        async def on_enter(self) -> None:
            self.session.generate_reply(instructions="ask_name")

        @function_tool
        async def record_name(self, ctx: RunContext, name: str) -> None:
            """Called when the user provides their name."""
            self.complete(name)

    class Survey(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="survey")

        async def on_enter(self) -> None:
            name = await AskName()
            self.session.generate_reply(instructions=f"thank {name}")

    class Router(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="router")

        @function_tool
        async def handoff(self, ctx: RunContext) -> Agent:
            return Survey()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "go")
    actions.add_llm("", tool_calls=[HANDOFF_CALL])
    actions.add_llm("what is your name?", input="ask_name")
    actions.add_tts(1.0)
    actions.add_user_speech(6.0, 7.0, "Bob")
    actions.add_llm(
        "",
        tool_calls=[
            FunctionToolCall(name="record_name", arguments='{"name": "Bob"}', call_id="c2")
        ],
    )
    actions.add_llm("thanks Bob", input="thank Bob")
    actions.add_tts(1.0)

    messages = await _messages(actions, Router(), drain_delay=4.0)
    go, bob = _by_role(messages, "user")
    question, thanks = _by_role(messages, "assistant")
    _assert_answers(question, go)
    assert thanks.text_content == "thanks Bob"
    _assert_answers(thanks, bob)


async def test_turn_committed_during_on_enter_survives_its_end() -> None:
    """The user speaks while on_enter still runs; that turn's tool-only handoff keeps its latency."""

    class Slow(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="slow")

        async def on_enter(self) -> None:
            await asyncio.sleep(3.0)

        @function_tool
        async def handoff(self, ctx: RunContext) -> Agent:
            return Greeter()

    class Router(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="router")

        @function_tool
        async def handoff(self, ctx: RunContext) -> Agent:
            return Slow()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "go")
    actions.add_llm("", tool_calls=[HANDOFF_CALL])
    actions.add_user_speech(3.5, 4.0, "support please")
    actions.add_llm("", tool_calls=[HANDOFF_CALL])
    actions.add_llm("hello from the greeter", input="greet")
    actions.add_tts(1.0)

    messages = await _messages(actions, Router(), drain_delay=4.0)
    _go, support = _by_role(messages, "user")
    (greeting,) = _by_role(messages, "assistant")
    _assert_answers(greeting, support)


async def test_say_in_on_user_turn_completed_with_stop_response_reports_e2e_latency(
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """say() + StopResponse inside on_user_turn_completed reports e2e_latency, span attr, and OTel sample."""
    stopped_speaking_at: float | None = None
    recorded_e2e: list[float] = []

    class _FakeHistogram:
        def record(self, value: float, attributes: Any = None) -> None:
            recorded_e2e.append(value)

    monkeypatch.setattr(otel_metrics, "_turn_e2e_latency", _FakeHistogram())

    class RuleAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="rule")

        async def on_user_turn_completed(
            self, turn_ctx: ChatContext, new_message: ChatMessage
        ) -> None:
            nonlocal stopped_speaking_at
            stopped_speaking_at = new_message.metrics["stopped_speaking_at"]
            self.session.say("confirmed")
            raise StopResponse()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "yes")
    actions.add_tts(1.0, input="confirmed")

    session = create_session(actions)
    events: list = []
    session.on("conversation_item_added", events.append)
    await run_session(session, RuleAgent(), drain_delay=3.0)

    (reply,) = [
        ev.item for ev in events if ev.item.type == "message" and ev.item.role == "assistant"
    ]
    assert reply.text_content == "confirmed"
    assert stopped_speaking_at is not None
    expected = reply.metrics["started_speaking_at"] - stopped_speaking_at
    assert reply.metrics["e2e_latency"] == pytest.approx(expected)

    turns_with_e2e = [
        s
        for s in _agent_turn_spans(span_exporter)
        if trace_types.ATTR_E2E_LATENCY in (s.attributes or {})
    ]
    assert len(turns_with_e2e) == 1
    attrs = turns_with_e2e[0].attributes or {}
    assert attrs[trace_types.ATTR_E2E_LATENCY] == pytest.approx(expected)
    assert trace_types.ATTR_END_OF_TURN_DELAY in attrs
    assert trace_types.ATTR_TRANSCRIPTION_DELAY in attrs
    assert trace_types.ATTR_ON_USER_TURN_COMPLETED_DELAY in attrs

    otel_metrics.flush_turn_metrics(session.history)
    assert len(recorded_e2e) == 1
    assert recorded_e2e[0] == pytest.approx(expected)


async def test_second_say_in_on_user_turn_completed_does_not_double_report() -> None:
    """Multiple say() calls in on_user_turn_completed: only the first reports e2e_latency."""
    stopped_speaking_at: float | None = None

    class DoubleRuleAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="rule")

        async def on_user_turn_completed(
            self, turn_ctx: ChatContext, new_message: ChatMessage
        ) -> None:
            nonlocal stopped_speaking_at
            stopped_speaking_at = new_message.metrics["stopped_speaking_at"]
            self.session.say("first")
            self.session.say("second")
            raise StopResponse()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "yes")
    actions.add_tts(1.0, input="first")
    actions.add_tts(1.0, input="second")

    messages = await _messages(actions, DoubleRuleAgent(), drain_delay=3.0)
    first, second = _by_role(messages, "assistant")
    assert first.text_content == "first"
    assert stopped_speaking_at is not None
    assert first.metrics["e2e_latency"] == pytest.approx(
        first.metrics["started_speaking_at"] - stopped_speaking_at
    )
    assert second.text_content == "second"
    assert "e2e_latency" not in second.metrics


@pytest.mark.parametrize("preemptive", [False, True])
async def test_say_in_on_user_turn_completed_followed_by_llm_reply_answers_once(
    preemptive: bool,
) -> None:
    """say() in on_user_turn_completed without StopResponse: say() answers, LLM reply does not."""

    class AckAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="ack")

        async def on_user_turn_completed(
            self, turn_ctx: ChatContext, new_message: ChatMessage
        ) -> None:
            self.session.say("one moment")

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "hello")
    actions.add_llm("here is your answer")
    actions.add_tts(1.0)
    actions.add_tts(0.5, input="one moment")

    messages = await _messages(
        actions,
        AckAgent(),
        drain_delay=3.0,
        turn_handling={"preemptive_generation": {"enabled": preemptive}},
    )
    (user,) = _by_role(messages, "user")
    ack, reply = _by_role(messages, "assistant")
    assert ack.text_content == "one moment"
    _assert_answers(ack, user)
    assert reply.text_content == "here is your answer"
    assert "e2e_latency" not in reply.metrics


async def test_unstored_say_in_on_user_turn_completed_suppresses_llm_e2e() -> None:
    """say(add_to_chat_ctx=False) in on_user_turn_completed still answers; the LLM reply does not."""

    class QuietAckAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="ack")

        async def on_user_turn_completed(
            self, turn_ctx: ChatContext, new_message: ChatMessage
        ) -> None:
            self.session.say("one moment", add_to_chat_ctx=False)

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "hello")
    actions.add_llm("here is your answer")
    actions.add_tts(1.0)
    actions.add_tts(0.5, input="one moment")

    messages = await _messages(actions, QuietAckAgent(), drain_delay=3.0)
    (reply,) = _by_role(messages, "assistant")
    assert reply.text_content == "here is your answer"
    assert "e2e_latency" not in reply.metrics


async def test_task_created_in_on_user_turn_completed_with_stop_response_claims_once() -> None:
    """A task spawned in on_user_turn_completed before StopResponse claims once and loses if superseded."""
    stopped_times: list[float] = []

    class CustomLLMAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="custom")
            self._tasks: list[asyncio.Task[None]] = []

        async def on_user_turn_completed(
            self, turn_ctx: ChatContext, new_message: ChatMessage
        ) -> None:
            stopped_times.append(new_message.metrics["stopped_speaking_at"])
            text = new_message.text_content

            async def _reply() -> None:
                if text == "slow":
                    await asyncio.sleep(3.0)
                    self.session.say("late answer")
                else:
                    await asyncio.sleep(0.2)
                    self.session.say("fast answer")
                    self.session.say("fast extra")

            self._tasks.append(asyncio.create_task(_reply()))
            raise StopResponse()

    actions = FakeActions()
    actions.add_user_speech(0.5, 1.5, "slow")
    actions.add_user_speech(2.5, 3.0, "fast")
    actions.add_tts(0.5, input="fast answer")
    actions.add_tts(0.5, input="fast extra")
    actions.add_tts(0.5, input="late answer")

    messages = await _messages(actions, CustomLLMAgent(), drain_delay=5.0)
    by_text = {m.text_content: m for m in _by_role(messages, "assistant")}
    assert len(stopped_times) == 2
    assert by_text["fast answer"].metrics["e2e_latency"] == pytest.approx(
        by_text["fast answer"].metrics["started_speaking_at"] - stopped_times[1]
    )
    assert "e2e_latency" not in by_text["fast extra"].metrics
    assert "e2e_latency" not in by_text["late answer"].metrics


async def test_update_agent_in_on_user_turn_completed_with_stop_response_reports_e2e_latency() -> (
    None
):
    """Handoff via update_agent() + StopResponse in on_user_turn_completed carries metrics to on_enter."""
    stopped_speaking_at: float | None = None

    class HookRouter(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="router")

        async def on_user_turn_completed(
            self, turn_ctx: ChatContext, new_message: ChatMessage
        ) -> None:
            nonlocal stopped_speaking_at
            stopped_speaking_at = new_message.metrics["stopped_speaking_at"]
            self.session.update_agent(Greeter())
            raise StopResponse()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "transfer")
    actions.add_llm("hello from the greeter", input="greet")
    actions.add_tts(1.0)

    messages = await _messages(actions, HookRouter(), drain_delay=3.0)
    (greeting,) = _by_role(messages, "assistant")
    assert greeting.text_content == "hello from the greeter"
    assert stopped_speaking_at is not None
    assert greeting.metrics["e2e_latency"] == pytest.approx(
        greeting.metrics["started_speaking_at"] - stopped_speaking_at
    )


async def test_say_in_function_tool_reports_e2e_latency(
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """say() inside a function tool answering an unanswered user turn reports e2e_latency."""
    recorded_e2e: list[float] = []

    class _FakeHistogram:
        def record(self, value: float, attributes: Any = None) -> None:
            recorded_e2e.append(value)

    monkeypatch.setattr(otel_metrics, "_turn_e2e_latency", _FakeHistogram())

    class ToolAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="tool")

        @function_tool
        async def lookup(self, ctx: RunContext) -> None:
            self.session.say("your order ships tomorrow")
            raise StopResponse()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "where is my order")
    actions.add_llm("", tool_calls=[FunctionToolCall(name="lookup", arguments="{}", call_id="c1")])
    actions.add_tts(1.0, input="your order ships tomorrow")

    session = create_session(actions)
    events: list = []
    session.on("conversation_item_added", events.append)
    await run_session(session, ToolAgent(), drain_delay=3.0)
    messages = [ev.item for ev in events if ev.item.type == "message"]
    (user,) = _by_role(messages, "user")
    (reply,) = _by_role(messages, "assistant")
    assert reply.text_content == "your order ships tomorrow"
    _assert_answers(reply, user)

    expected = reply.metrics["started_speaking_at"] - user.metrics["stopped_speaking_at"]
    turns_with_e2e = [
        s
        for s in _agent_turn_spans(span_exporter)
        if trace_types.ATTR_E2E_LATENCY in (s.attributes or {})
    ]
    assert len(turns_with_e2e) == 1
    assert (turns_with_e2e[0].attributes or {})[trace_types.ATTR_E2E_LATENCY] == pytest.approx(
        expected
    )
    otel_metrics.flush_turn_metrics(session.history)
    assert len(recorded_e2e) == 1
    assert recorded_e2e[0] == pytest.approx(expected)


async def test_second_say_and_followup_in_function_tool_do_not_double_report() -> None:
    """A tool calling say() twice and returning output: only the first say() reports e2e_latency."""

    class MultiSayToolAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="tool")

        @function_tool
        async def lookup(self, ctx: RunContext) -> str:
            self.session.say("checking now")
            self.session.say("almost done")
            return "order_123"

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "where is my order")
    actions.add_llm("", tool_calls=[FunctionToolCall(name="lookup", arguments="{}", call_id="c1")])
    actions.add_tts(0.5, input="checking now")
    actions.add_tts(0.5, input="almost done")
    actions.add_llm("it ships tomorrow", input="order_123")
    actions.add_tts(0.5)

    messages = await _messages(actions, MultiSayToolAgent(), drain_delay=4.0)
    (user,) = _by_role(messages, "user")
    first, second, followup = _by_role(messages, "assistant")
    assert first.text_content == "checking now"
    _assert_answers(first, user)
    assert second.text_content == "almost done"
    assert "e2e_latency" not in second.metrics
    assert followup.text_content == "it ships tomorrow"
    assert "e2e_latency" not in followup.metrics


@pytest.mark.parametrize("preamble_ttfb", [0.1, 0.8])
async def test_say_in_tool_after_spoken_preamble_does_not_report_e2e_latency(
    preamble_ttfb: float,
) -> None:
    """When the LLM emits a spoken preamble alongside a tool call, only the preamble reports e2e_latency."""

    class PreambleToolAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="tool")

        @function_tool
        async def lookup(self, ctx: RunContext) -> None:
            self.session.say("your order ships tomorrow")
            raise StopResponse()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "where is my order")
    actions.add_llm(
        "let me check that",
        tool_calls=[FunctionToolCall(name="lookup", arguments="{}", call_id="c1")],
        ttft=0.1,
        duration=0.3,
    )
    actions.add_tts(
        1.0, input="let me check that", ttfb=preamble_ttfb, duration=preamble_ttfb + 0.1
    )
    actions.add_tts(1.0, input="your order ships tomorrow")

    messages = await _messages(actions, PreambleToolAgent(), drain_delay=5.0)
    (user,) = _by_role(messages, "user")
    preamble, tool_say = _by_role(messages, "assistant")
    assert preamble.text_content == "let me check that"
    _assert_answers(preamble, user)
    assert tool_say.text_content == "your order ships tomorrow"
    assert "e2e_latency" not in tool_say.metrics


async def test_background_task_from_tool_and_external_nudge_do_not_report_e2e_latency() -> None:
    """Background task outliving a tool and external inactivity nudge must report no e2e_latency."""

    class BgToolAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="tool")
            self._bg_task: asyncio.Task[None] | None = None

        @function_tool
        async def lookup(self, ctx: RunContext) -> None:
            async def _later() -> None:
                await asyncio.sleep(0.5)
                self.session.say("background message")

            self._bg_task = asyncio.create_task(_later())

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "check")
    actions.add_llm("", tool_calls=[FunctionToolCall(name="lookup", arguments="{}", call_id="c1")])
    actions.add_tts(0.5, input="background message")
    actions.add_tts(0.5, input="are you still there")

    session = create_session(actions)
    events: list = []
    session.on("conversation_item_added", events.append)
    # schedule an external nudge outside any turn handler
    asyncio.get_event_loop().call_later(5.0, session.say, "are you still there")
    await run_session(session, BgToolAgent(), drain_delay=5.0)

    replies = [
        ev.item for ev in events if ev.item.type == "message" and ev.item.role == "assistant"
    ]
    assert {r.text_content for r in replies} == {"background message", "are you still there"}
    for r in replies:
        assert "e2e_latency" not in r.metrics


async def test_say_in_second_step_of_tool_chain_reports_e2e_latency() -> None:
    """A tool in a follow-up step of an unanswered chain still claims the user turn."""

    class ChainAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="chain")

        @function_tool
        async def step1(self, ctx: RunContext) -> str:
            return "step1_done"

        @function_tool
        async def step2(self, ctx: RunContext) -> None:
            self.session.say("all done")
            raise StopResponse()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "run chain")
    actions.add_llm("", tool_calls=[FunctionToolCall(name="step1", arguments="{}", call_id="c1")])
    actions.add_llm(
        "",
        tool_calls=[FunctionToolCall(name="step2", arguments="{}", call_id="c2")],
        input="step1_done",
    )
    actions.add_tts(1.0, input="all done")

    messages = await _messages(actions, ChainAgent(), drain_delay=4.0)
    (user,) = _by_role(messages, "user")
    (reply,) = _by_role(messages, "assistant")
    assert reply.text_content == "all done"
    _assert_answers(reply, user)


async def test_say_in_tool_after_awaited_inline_task_answers_last_turn() -> None:
    """Tool awaits an inline AgentTask then answers with say(): reports latency for task's last turn."""

    class AskEmail(AgentTask[str]):
        def __init__(self) -> None:
            super().__init__(instructions="ask email")

        async def on_enter(self) -> None:
            self.session.generate_reply(instructions="ask_email")

        @function_tool
        async def record_email(self, ctx: RunContext, email: str) -> None:
            self.complete(email)

    class SayBooker(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="booker")

        @function_tool
        async def book(self, ctx: RunContext) -> None:
            email = await AskEmail()
            self.session.say(f"booked for {email}")
            raise StopResponse()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "book a room")
    actions.add_llm("", tool_calls=[FunctionToolCall(name="book", arguments="{}", call_id="c1")])
    actions.add_llm("what is your email?", input="ask_email")
    actions.add_tts(1.0)
    actions.add_user_speech(6.0, 7.0, "a@b.com")
    actions.add_llm(
        "",
        tool_calls=[
            FunctionToolCall(name="record_email", arguments='{"email": "a@b.com"}', call_id="c2")
        ],
    )
    actions.add_tts(1.0, input="booked for a@b.com")

    messages = await _messages(actions, SayBooker(), drain_delay=4.0)
    book, email = _by_role(messages, "user")
    question, confirmation = _by_role(messages, "assistant")
    assert question.text_content == "what is your email?"
    _assert_answers(question, book)
    assert confirmation.text_content == "booked for a@b.com"
    _assert_answers(confirmation, email)


async def test_consecutive_hook_handoffs_do_not_retain_closed_activities() -> None:
    """Consecutive on_user_turn_completed handoffs must not retain closed activities via task context."""
    from livekit.agents.voice.agent_activity import (
        AgentActivity,
        _AgentActivityContextVar,
        _OnEnterContextVar,
        _SpeechHandleContextVar,
        _UserTurnContextVar,
    )
    from livekit.agents.voice.transcription.synchronizer import _SyncedAudioOutput

    from .fake_io import FakeAudioInput
    from .fake_stt import FakeSTT

    activity_refs: list[weakref.ref[AgentActivity]] = []
    stopped_times: list[float] = []

    class AgentD(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="agent d")

        async def on_enter(self) -> None:
            self.session.say("hello from D")

    class AgentC(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="agent c")

        async def on_enter(self) -> None:
            assert self._activity is not None
            activity_refs.append(weakref.ref(self._activity))

        async def on_user_turn_completed(
            self, turn_ctx: ChatContext, new_message: ChatMessage
        ) -> None:
            stopped_times.append(new_message.metrics["stopped_speaking_at"])
            self.session.update_agent(AgentD())
            raise StopResponse()

    class AgentB(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="agent b")

        async def on_enter(self) -> None:
            assert self._activity is not None
            activity_refs.append(weakref.ref(self._activity))

        async def on_user_turn_completed(
            self, turn_ctx: ChatContext, new_message: ChatMessage
        ) -> None:
            stopped_times.append(new_message.metrics["stopped_speaking_at"])
            self.session.update_agent(AgentC())
            raise StopResponse()

    class AgentA(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="agent a")

        async def on_user_turn_completed(
            self, turn_ctx: ChatContext, new_message: ChatMessage
        ) -> None:
            stopped_times.append(new_message.metrics["stopped_speaking_at"])
            self.session.update_agent(AgentB())
            raise StopResponse()

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.0, "to b")
    actions.add_user_speech(5.0, 6.5, "to c")
    actions.add_user_speech(9.5, 11.0, "to d")
    actions.add_tts(0.5, input="hello from D")

    session = create_session(
        actions,
        turn_handling={"preemptive_generation": {"enabled": False}},
    )
    transcription_sync = (
        session.output.audio._synchronizer
        if isinstance(session.output.audio, _SyncedAudioOutput)
        else None
    )
    events: list = []
    session.on("conversation_item_added", events.append)

    try:
        await session.start(AgentA())
        audio_input = session.input.audio
        assert isinstance(audio_input, FakeAudioInput)
        audio_input.push(0.1)

        stt = session.stt
        assert isinstance(stt, FakeSTT)
        await stt.fake_user_speeches_done
        await asyncio.sleep(3.0)

        assert session._update_activity_atask is not None
        await session._update_activity_atask
        assert session._activity is not None
        assert isinstance(session._activity.agent, AgentD)
        assert session._activity._on_enter_task is not None
        await session._activity._on_enter_task
        assert session._pending_hook_turn is None

        # Verify context vars were cleared before creating transition and on_enter tasks
        if hasattr(session._activity._on_enter_task, "get_context"):
            on_enter_ctx = session._activity._on_enter_task.get_context()
            assert on_enter_ctx.get(_UserTurnContextVar) is None
            assert on_enter_ctx.get(_OnEnterContextVar) is None
            assert on_enter_ctx.get(_SpeechHandleContextVar) is None

            transition_ctx = session._update_activity_atask.get_context()
            assert transition_ctx.get(_UserTurnContextVar) is None
            assert transition_ctx.get(_OnEnterContextVar) is None
            assert transition_ctx.get(_AgentActivityContextVar) is None
            assert transition_ctx.get(_SpeechHandleContextVar) is None

        # While session is still running on AgentD, both closed activities B and C must be collectible
        assert len(activity_refs) == 2
        gc.collect()
        assert activity_refs[0]() is None, "closed AgentB activity was retained after hook handoff"
        assert activity_refs[1]() is None, "closed AgentC activity was retained after hook handoff"

        # Verify handoff e2e_latency reporting still works through session._unanswered_user_metrics
        (reply,) = [
            ev.item for ev in events if ev.item.type == "message" and ev.item.role == "assistant"
        ]
        assert reply.text_content == "hello from D"
        assert len(stopped_times) == 3
        assert reply.metrics["e2e_latency"] == pytest.approx(
            reply.metrics["started_speaking_at"] - stopped_times[-1]
        )
    finally:
        await session.aclose()
        if transcription_sync is not None:
            await transcription_sync.aclose()
