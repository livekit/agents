"""A console call: what the ``lk agent console`` CLI is sent."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from livekit.agents import (
    Agent,
    AgentServer,
    DelegationOptions,
    InputRequired,
    RunContext,
    VoiceSession,
    _console_endpoint,
)
from livekit.agents.a2a import A2ASessionContext, Message
from livekit.agents.voice import SpeechHandle
from livekit.agents.voice.room_io import RoomOptions
from livekit.protocol.agent_pb.agent_session import (
    AS_LISTENING,
    AS_THINKING,
    ASSISTANT,
    SessionRequest,
)
from tests.e2e.resources import serving
from tests.fakes import FakeLLM, FakeTTS, tool_call

from .conftest import ConsolePeer

pytestmark = pytest.mark.usefixtures("no_logged_tracebacks")


async def test_text_only_console_replies_without_audio(console: ConsolePeer) -> None:
    """A console call with audio output off and no TTS answers in text and plays nothing.
    https://github.com/livekit/agents/issues/5439"""
    session = VoiceSession(llm=FakeLLM({"hello": "You said: hello"}))
    await session.start(Agent(instructions="Answer."), room_options=RoomOptions(audio_output=False))

    await session.generate_reply(user_input="hello")
    await session.aclose()

    assert console.assistant_texts() == ["You said: hello"]
    assert "audio_output" not in console.kinds()


async def test_a_message_typed_in_the_console_is_answered_in_its_response(
    console: ConsolePeer,
) -> None:
    """Text the CLI sends as a ``run_input`` request runs a turn, and the request's response
    carries the agent's reply."""
    session = VoiceSession(
        llm=FakeLLM({"hello there": "You said: hello there"}), tts=FakeTTS(streaming=False)
    )
    await session.start(Agent(instructions="Answer."))
    typed = SessionRequest(
        request_id="typed", run_input=SessionRequest.RunInput(text="hello there")
    )

    response = await console.request(typed)
    await session.aclose()

    assert not response.error
    replies = [
        "".join(c.text for c in item.message.content)
        for item in response.run_input.items
        if item.WhichOneof("item") == "message" and item.message.role == ASSISTANT
    ]
    assert replies == ["You said: hello there"]


def greeting_agent() -> tuple[Agent, asyncio.Future[SpeechHandle]]:
    """An agent that greets on enter, and the greeting's speech once it is said."""
    agent = Agent(instructions="Answer.")
    greeting: asyncio.Future[SpeechHandle] = asyncio.get_running_loop().create_future()

    @agent.on_enter
    async def greet(session: VoiceSession) -> None:
        greeting.set_result(session.say("Welcome to the desk."))

    return agent, greeting


def said(session: VoiceSession) -> list[str | None]:
    return [item.text_content for item in session.history.items if item.type == "message"]


async def test_agent_initiated_messages_reach_the_console_once(console: ConsolePeer) -> None:
    """The on_enter greeting and a later say() reach the history and the CLI exactly once each.
    https://github.com/livekit/agents/issues/6577"""
    session = VoiceSession(tts=FakeTTS(streaming=False))
    agent, greeting = greeting_agent()
    await session.start(agent)
    await (await greeting)

    await session.say("Are you still there?")
    await session.aclose()

    assert said(session) == ["Welcome to the desk.", "Are you still there?"]
    assert console.assistant_texts() == ["Welcome to the desk.", "Are you still there?"]


@pytest.mark.xfail(
    strict=True,
    reason="https://github.com/livekit/agents/issues/6577 reproduces: on a console call without "
    "TTS, say() completes but its message never enters the history nor reaches the CLI",
)
async def test_agent_initiated_messages_reach_a_text_only_console_once(
    console: ConsolePeer,
) -> None:
    """Without a TTS, the greeting and a later say() reach the history and the CLI once each.
    https://github.com/livekit/agents/issues/6577"""
    session = VoiceSession()
    agent, greeting = greeting_agent()
    await session.start(agent, room_options=RoomOptions(audio_output=False))
    await (await greeting)

    await session.say("Are you still there?")
    await session.aclose()

    assert said(session) == ["Welcome to the desk.", "Are you still there?"]
    assert console.assistant_texts() == ["Welcome to the desk.", "Are you still there?"]


async def test_endpoint_delivers_tool_announcement_and_final_reply_once(
    console: ConsolePeer, no_livekit_credentials: None
) -> None:
    announcement = "Your booking code is R-204."
    final = "Reservation confirmed."
    server = AgentServer(agent_name="desk")
    agent = Agent(instructions="Book the room.", llm=FakeLLM([tool_call("reserve"), final]))

    @agent.tool
    async def reserve(ctx: RunContext) -> str:
        """Reserve the room."""
        await ctx.say(announcement)
        return "booked"

    @server.a2a_session(endpoint="booking", description="Reservations")
    async def booking(ctx: A2ASessionContext) -> object:
        await ctx.update("Checking availability")
        return await agent.run(ctx.message)

    async with serving(server):
        session = asyncio.create_task(_console_endpoint.run_endpoint(booking, console.addr, "desk"))
        try:
            turn = await console.request(
                SessionRequest(request_id="book", run_input=SessionRequest.RunInput(text="book"))
            )
            assert not turn.error
            history = await console.request(
                SessionRequest(
                    request_id="history", get_chat_history=SessionRequest.GetChatHistory()
                )
            )
            assert not history.error
            assert console.assistant_texts() == [announcement, final]
            for items in (turn.run_input.items, history.get_chat_history.items):
                assert [
                    item.message.content[0].text
                    for item in items
                    if item.HasField("message") and item.message.role == ASSISTANT
                ] == [announcement, final]
        finally:
            await console.aclose()
            await session


@pytest.fixture
async def text_endpoint(
    console: ConsolePeer, no_livekit_credentials: None
) -> AsyncIterator[list[str]]:
    """Keep one loopback session open and record the task that receives each input."""
    server = AgentServer(agent_name="desk")
    tasks: list[str] = []
    agent = Agent(
        instructions="Check inventory, then ask for an email.",
        llm=FakeLLM(
            [
                tool_call("lookup", query="x" * 3000),
                tool_call("email"),
                "Confirmed",
            ]
        ),
    )

    @agent.tool
    async def lookup(query: str) -> str:
        """Check inventory."""
        return "available"

    @agent.tool
    async def email() -> InputRequired:
        """Ask for the confirmation email."""
        return InputRequired("Which email?", verbatim=True)

    @server.a2a_session(endpoint="chat", description="Inventory")
    async def chat(ctx: A2ASessionContext) -> object:
        tasks.append(ctx.task_id)
        if ctx.message.text_content == "ping":
            return "pong"
        routing = FakeLLM([tool_call("route_input_response", candidates=[0], unclear=False)])
        return await agent.run(ctx.message, delegation=DelegationOptions(routing_model=routing))

    async with serving(server):
        session = asyncio.create_task(_console_endpoint.run_endpoint(chat, console.addr, "desk"))
        try:
            yield tasks
        finally:
            await console.aclose()
            await session


async def test_console_resumes_the_question_and_reports_prior_tools_once(
    console: ConsolePeer, text_endpoint: list[str]
) -> None:
    for text, expected in [
        ("check", "Which email?"),
        ("alice@example.com", "Confirmed"),
        ("ping", "pong"),
    ]:
        reply = await console.request(
            SessionRequest(request_id=text, run_input=SessionRequest.RunInput(text=text))
        )
        assert not reply.error
        assert reply.run_input.items[-1].message.content[0].text == expected
        calls = [i.function_call.name for i in reply.run_input.items if i.HasField("function_call")]
        assert calls == (["lookup", "email"] if text == "check" else [])

    first, answer, fresh = text_endpoint
    assert first == answer != fresh
    assert sum(m.event.HasField("function_tools_executed") for m in console.messages) == 2


async def test_console_history_omits_whole_tool_pairs_and_keeps_recent_items(
    console: ConsolePeer, text_endpoint: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    reply = await console.request(
        SessionRequest(request_id="check", run_input=SessionRequest.RunInput(text="check"))
    )
    items = reply.run_input.items
    assert items[1].function_call.name == "lookup"
    assert items[2].function_call_output.output == "available"
    # The lookup arguments no longer fit. Its small output would fit alone.
    with monkeypatch.context() as patch:
        patch.setattr(_console_endpoint, "_MAX_FRAME", 2048)
        recent = await console.request(
            SessionRequest(request_id="short", get_chat_history=SessionRequest.GetChatHistory())
        )
        assert "omitted" in recent.error
        assert list(recent.get_chat_history.items) == items[3:]

    full = await console.request(
        SessionRequest(request_id="full", get_chat_history=SessionRequest.GetChatHistory())
    )
    assert not full.error
    assert list(full.get_chat_history.items) == list(items)


@pytest.mark.parametrize("failure", [KeyError("missing"), TimeoutError()])
async def test_console_adapter_failure_answers_the_request_and_accepts_the_next_turn(
    console: ConsolePeer,
    text_endpoint: list[str],
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception,
) -> None:
    async def fail(
        self: _console_endpoint._EndpointSession, writer: asyncio.StreamWriter, message: Message
    ) -> str:
        raise failure

    with monkeypatch.context() as patch:
        patch.setattr(_console_endpoint._EndpointSession, "_send", fail)
        reply = await console.request(
            SessionRequest(request_id="failed", run_input=SessionRequest.RunInput(text="first"))
        )
        assert reply.HasField("run_input")
        assert reply.error == (str(failure) or type(failure).__name__)
        states = [
            m.event.agent_state_changed.new_state
            for m in console.messages
            if m.event.HasField("agent_state_changed")
        ]
        assert states[-2:] == [AS_THINKING, AS_LISTENING]

    retry = await console.request(
        SessionRequest(request_id="retry", run_input=SessionRequest.RunInput(text="ping"))
    )
    assert not retry.error
    assert console.assistant_texts() == ["pong"]
