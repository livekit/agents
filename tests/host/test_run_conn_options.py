"""An agent run's model connection options: the run's own, or the framework default."""

from __future__ import annotations

from typing import Any

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    Agent,
    APIConnectOptions,
    DelegationOptions,
    VoiceSession,
    llm,
)
from livekit.agents.a2a import RemoteAgent
from livekit.agents.storage import ContextStore
from livekit.agents.text_session import TextSession
from livekit.agents.voice.agent_session import SessionConnectOptions

from ..fakes import FakeLLM, tool_call, until
from .a2a_peer import Peer
from .test_delegation_tasks import clarification_route, routing_input, waiting_task

SLOW_MODEL = APIConnectOptions(max_retry=1, read_timeout=120.0)


class RecordingLLM(FakeLLM):
    """A ``FakeLLM`` that keeps the connection options of each request."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.conn_options: list[APIConnectOptions] = []

    def chat(self, *, chat_ctx: llm.ChatContext, **kwargs: Any) -> Any:
        self.conn_options.append(kwargs.get("conn_options", DEFAULT_API_CONNECT_OPTIONS))
        return super().chat(chat_ctx=chat_ctx, **kwargs)


# Catches: a reasoning model that needs longer than 10 s before its first byte timing out on
# every step, because a run always used the framework default.
async def test_an_agent_run_uses_its_connection_options() -> None:
    model = RecordingLLM(["Done."])
    agent = Agent(instructions="Help.", llm=model)

    result = await agent.run("Hi", conn_options=SLOW_MODEL)

    assert result.output == "Done."
    assert model.conn_options and all(o.read_timeout == 120.0 for o in model.conn_options)


async def test_an_agent_run_without_options_keeps_the_default() -> None:
    model = RecordingLLM(["Done."])
    await Agent(instructions="Help.", llm=model).run("Hi")
    assert [o.read_timeout for o in model.conn_options] == [
        DEFAULT_API_CONNECT_OPTIONS.read_timeout
    ]


async def test_a_text_session_uses_its_connection_options() -> None:
    model = RecordingLLM(["Done."])
    session = TextSession(agent=Agent(instructions="Help.", llm=model), conn_options=SLOW_MODEL)

    result = await session.run("Hi")

    assert result.output == "Done."
    assert model.conn_options and all(o.read_timeout == 120.0 for o in model.conn_options)


# Catches: the session's routing model classifying a proposed remote call under the remote
# endpoint's transport policy, so a slow classifier rejected a follow-up the session allowed for.
async def test_a_text_session_routes_remote_calls_under_its_connection_options(
    peer: Peer,
) -> None:
    peer.events = waiting_task
    remote = RemoteAgent(peer.url, name="flights", description="Book flights.")
    agent = Agent(
        name="desk",
        instructions="Help.",
        tools=[remote.as_tool()],
        llm=FakeLLM(
            [
                tool_call("flights", request="Book a flight"),
                "Which date?",
                tool_call("flights", request="Why do you need the date?", task_id="booking-42"),
                "Which date?",
            ]
        ),
    )
    router = RecordingLLM(clarification_route)
    store = ContextStore()
    session = TextSession(
        agent=agent,
        delegation=DelegationOptions(routing_model=router),
        conn_options=SLOW_MODEL,
    )

    await session.run("Book a flight", context=store.bind())
    await session.run("Why do you need the date?", context=store.bind())

    assert peer.messages[1]["taskId"] == "booking-42"
    calls = [
        options
        for request, options in zip(router.requests, router.conn_options, strict=True)
        if "proposed_call" in routing_input(request)
    ]
    assert calls, "the proposed call was not classified"
    assert [o.read_timeout for o in router.conn_options] == [120.0] * len(router.conn_options)


def voice_desk(history: llm.ChatContext) -> Any:
    """Delegates the person's latest request once and relays every question the remote asks.

    Keys on the latest user message rather than the last input: once the remote's question is
    open, the session adds a routing note after the person's message.
    """
    for item in reversed(history.items):
        if item.type in ("function_call", "function_call_output"):
            return "Which date?"
        if item.type == "message" and item.role == "user":
            if item.text_content == "Why do you need the date?":
                return tool_call("flights", request=item.text_content, task_id="booking-42")
            return tool_call("flights", request=item.text_content)
    raise AssertionError("no request to delegate")


async def test_a_voice_session_routes_remote_calls_under_its_model_options(peer: Peer) -> None:
    peer.events = waiting_task
    remote = RemoteAgent(peer.url, name="flights", description="Book flights.")
    agent = Agent(
        name="desk",
        instructions="Help.",
        tools=[remote.as_tool()],
        llm=FakeLLM(voice_desk),
    )
    router = RecordingLLM(clarification_route)
    store = ContextStore()
    async with VoiceSession(
        context=store.bind(),
        vad=None,
        delegation=DelegationOptions(routing_model=router),
        conn_options=SessionConnectOptions(llm_conn_options=SLOW_MODEL),
    ) as session:
        await session.start(agent)
        await session.generate_reply(user_input="Book a flight")
        await until(lambda: len(peer.messages) == 1, "the first request was not sent")
        await session.generate_reply(user_input="Why do you need the date?")
        await until(lambda: len(peer.messages) == 2, "the follow-up was not sent")

    assert peer.messages[1]["taskId"] == "booking-42"
    assert any("proposed_call" in routing_input(request) for request in router.requests)
    assert [o.read_timeout for o in router.conn_options] == [120.0] * len(router.conn_options)
