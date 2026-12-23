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
)
from livekit.agents.a2a import A2ASessionContext
from livekit.agents.voice import SpeechHandle
from livekit.agents.voice.room_io import RoomOptions
from livekit.protocol.agent_pb.agent_session import (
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
        session = asyncio.create_task(booking._run_console(console.addr, "desk"))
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
        text = ctx.message.text_content
        if text and text.startswith("repeat:"):
            return "🌍" * int(text.removeprefix("repeat:"))
        if text and text.startswith("echo:"):
            return text.removeprefix("echo:")
        if ctx.message.text_content == "ping":
            return "pong"
        routing = FakeLLM([tool_call("route_input_response", candidates=[0], unclear=False)])
        return await agent.run(ctx.message, delegation=DelegationOptions(routing_model=routing))

    async with serving(server):
        session = asyncio.create_task(chat._run_console(console.addr, "desk"))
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
    console: ConsolePeer, text_endpoint: list[str]
) -> None:
    first = await console.request(
        SessionRequest(request_id="check", run_input=SessionRequest.RunInput(text="check"))
    )
    items = first.run_input.items
    assert items[1].function_call.name == "lookup"
    assert items[2].function_call_output.output == "available"
    # Leave room for the small output but not its call with 3000 bytes of arguments.
    prompt = "echo:" + "x" * (512 * 1024 - 1024)
    answer = await console.request(
        SessionRequest(request_id="answer", run_input=SessionRequest.RunInput(text=prompt))
    )
    assert not answer.error
    history = await console.request(
        SessionRequest(request_id="history", get_chat_history=SessionRequest.GetChatHistory())
    )
    assert "omitted" in history.error
    assert list(history.get_chat_history.items) == [*items[3:], *answer.run_input.items]


@pytest.mark.parametrize("size", [400_000, 600_000])
async def test_console_large_success_returns_latest_message(
    console: ConsolePeer, text_endpoint: list[str], size: int
) -> None:
    text = "x" * size
    prompt = f"echo:{text}"
    answer = await console.request(
        SessionRequest(request_id="large", run_input=SessionRequest.RunInput(text=prompt))
    )
    assert not answer.error
    expected = [text] if size == 600_000 else [prompt, text]
    assert [item.message.content[0].text for item in answer.run_input.items] == expected
    assert console.assistant_texts() == [text]
    assert len(text_endpoint) == 1


@pytest.mark.parametrize("size", [1_048_460, 1_048_500])
@pytest.mark.parametrize("request_id", ["say-123", "78e14eb2-17fd-4c64-b514-1559c92e27bd"])
async def test_turn_and_history_keep_a_near_limit_answer(
    console: ConsolePeer, text_endpoint: list[str], size: int, request_id: str
) -> None:
    text = "🌍" * (size // 4)
    turn = await console.request(
        SessionRequest(
            request_id=request_id, run_input=SessionRequest.RunInput(text=f"repeat:{len(text)}")
        )
    )
    assert not turn.error
    assert console.assistant_texts() == [text]
    (reply,) = turn.run_input.items
    returned = reply.message.content[0].text
    if size == 1_048_500 and request_id != "say-123":
        assert returned.endswith("…")
        assert text.startswith(returned[:-1]) and len(returned) > len(text) - 100
    else:
        assert returned == text

    history = await console.request(
        SessionRequest(request_id="history-123", get_chat_history=SessionRequest.GetChatHistory())
    )
    (latest,) = history.get_chat_history.items
    assert latest.message.id == reply.message.id
    answer = latest.message.content[0].text
    if size == 1_048_460:
        assert "omitted" in history.error
        assert answer == text
    else:
        assert "truncated" in history.error
        assert answer.endswith("…")
        assert text.startswith(answer[:-1]) and len(answer) > len(text) - 100
    retry = await console.request(
        SessionRequest(request_id="ping", run_input=SessionRequest.RunInput(text="ping"))
    )
    assert not retry.error


async def test_oversized_announcement_stops_the_active_tool(
    console: ConsolePeer, no_livekit_credentials: None
) -> None:
    server = AgentServer(agent_name="desk")
    agent = Agent(instructions="Book.", llm=FakeLLM([tool_call("reserve"), "Booked"]))
    release = asyncio.Event()
    stopped = asyncio.Event()
    reservations = []

    @agent.tool
    async def reserve(ctx: RunContext) -> str:
        """Reserve a room."""
        try:
            await ctx.say("x" * (1 << 20))
            await release.wait()
            reservations.append("booked")
            return "booked"
        finally:
            stopped.set()

    @server.a2a_session(endpoint="booking", description="Reservations")
    async def booking(ctx: A2ASessionContext) -> object:
        if ctx.message.text_content == "ping":
            return "pong"
        return await agent.run(ctx.message)

    async with serving(server):
        session = asyncio.create_task(booking._run_console(console.addr, "desk"))
        try:
            async with asyncio.timeout(10):
                answer = await console.request(
                    SessionRequest(
                        request_id="book", run_input=SessionRequest.RunInput(text="book")
                    )
                )
                assert "exceeds 1 MiB" in answer.error
                assert "before retrying" in answer.error
                release.set()
                await stopped.wait()
                retry = await console.request(
                    SessionRequest(
                        request_id="ping", run_input=SessionRequest.RunInput(text="ping")
                    )
                )
                assert not retry.error
                assert console.assistant_texts() == ["pong"]
                assert not reservations
        finally:
            release.set()
            await console.aclose()
            await session
