"""Whose connection options an LLM request runs under: the session's, else the LLM's own, else the
framework default."""

from __future__ import annotations

from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from pydantic import BaseModel

from livekit.agents import (
    AMD,
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    Agent,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    DelegationOptions,
    NotGivenOr,
    TextSession,
    VoiceSession,
    inference,
    llm,
)
from livekit.agents.a2a import RemoteAgent
from livekit.agents.storage import ContextStore
from livekit.agents.voice.agent_session import SessionConnectOptions
from tests.fakes import FakeAudioInput, FakeLLM, FakeSTT, FakeVAD, tool_call, until

from .a2a_peer import Peer
from .test_delegation_tasks import clarification_route, routing_input, waiting_task

SLOW = APIConnectOptions(read_timeout=90.0)
SESSION = APIConnectOptions(read_timeout=30.0)


class Request(BaseModel):
    nights: int


class Booking(BaseModel):
    reference: str


class RecordingLLM(FakeLLM):
    """A ``FakeLLM`` that keeps the read timeout of each request."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.read_timeouts: list[float | None] = []

    def chat(
        self, *, conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN, **kwargs: Any
    ) -> llm.LLMStream:
        assert isinstance(conn_options, APIConnectOptions), "the runtime must supply the policy"
        self.read_timeouts.append(conn_options.read_timeout)
        return super().chat(conn_options=conn_options, **kwargs)


@pytest.mark.parametrize(
    ("session_options", "own", "applied"),
    [(None, NOT_GIVEN, 10.0), (None, SLOW, 90.0), (SESSION, SLOW, 30.0)],
    ids=["default", "own", "session"],
)
async def test_a_voice_reply_runs_under_the_sessions_options_else_the_llms_own(
    session_options: APIConnectOptions | None, own: Any, applied: float
) -> None:
    model = RecordingLLM(["Hello."], conn_options=own)
    conn = SessionConnectOptions(llm_conn_options=session_options)
    async with VoiceSession(llm=model, vad=None, conn_options=conn) as session:
        await session.start(Agent(instructions="Help."))
        await session.generate_reply(user_input="Hi")
    assert model.read_timeouts == [applied]


@pytest.mark.parametrize(
    ("surface", "override", "applied"),
    [
        ("chat", None, 90.0),
        ("chat", DEFAULT_API_CONNECT_OPTIONS, 10.0),
        ("voice", None, 90.0),
        ("voice", SESSION, 30.0),
        ("node", None, 90.0),
    ],
)
async def test_fallback_uses_the_members_timeout_unless_overridden(
    surface: str, override: APIConnectOptions | None, applied: float
) -> None:
    model = RecordingLLM(["Hello."], conn_options=SLOW)
    async with llm.FallbackAdapter([model], attempt_timeout=120) as adapter:
        if surface == "chat":
            ctx = llm.ChatContext.empty()
            if override is None:
                await adapter.chat(chat_ctx=ctx).collect()
            else:
                await adapter.chat(chat_ctx=ctx, conn_options=override).collect()
        else:
            conn = SessionConnectOptions(llm_conn_options=override)
            async with VoiceSession(llm=adapter, vad=None, conn_options=conn) as session:
                if surface == "node":
                    session.llm_node(session.default.llm_node)
                await session.start(Agent(instructions="Help."))
                await session.generate_reply(user_input="Hi")
    assert model.read_timeouts == [applied]


# Catches: a slow model cut off at 10 s in a text session or run, which take no options.
@pytest.mark.parametrize("surface", ["text", "run"])
async def test_a_text_run_keeps_each_llms_own_options(surface: str) -> None:
    desk = RecordingLLM([tool_call("nights", nights=2), "Booked."], conn_options=SLOW)
    booked = tool_call("final_result", reference="B-9")
    clerk = RecordingLLM([booked], conn_options=APIConnectOptions(read_timeout=45.0))
    child = Agent(name="nights", instructions="Book.", output_type=Booking, llm=clerk)
    agent = Agent(instructions="Help.", llm=desk, tools=[child.as_tool(parameters=Request)])

    runner = TextSession(agent=agent) if surface == "text" else agent
    result = await runner.run("Book two nights")

    assert result.status == "completed" and result.output == "Booked."
    assert desk.read_timeouts == [90.0, 90.0]
    assert clerk.read_timeouts == [45.0]


async def test_an_agent_tool_in_a_call_keeps_its_llms_own_options() -> None:
    booked = tool_call("final_result", reference="B-9")
    clerk = RecordingLLM([booked], conn_options=APIConnectOptions(read_timeout=45.0))
    child = Agent(name="nights", instructions="Book.", output_type=Booking, llm=clerk)
    desk = Agent(instructions="Help.", tools=[child.as_tool(parameters=Request)])
    model = FakeLLM([tool_call("nights", nights=2), "Booked.", "Booked."])
    conn = SessionConnectOptions(llm_conn_options=SESSION)
    async with VoiceSession(llm=model, vad=None, conn_options=conn) as session:
        await session.start(desk)
        await session.generate_reply(user_input="Book two nights")
        await until(lambda: bool(clerk.read_timeouts), "the child was not asked")
    assert clerk.read_timeouts == [45.0]


def desk(ctx: llm.ChatContext) -> Any:
    """Sends each of the person's messages to the remote agent once, and relays its question."""
    for item in reversed(ctx.items):
        if item.type in ("function_call", "function_call_output"):
            return "Which date?"
        if item.type == "message" and item.role == "user":
            task = "booking-42" if item.text_content == "Why do you need the date?" else None
            return tool_call("flights", request=item.text_content, task_id=task)
    raise AssertionError("no request to delegate")


# Catches: a proposed remote call classified under the remote endpoint's transport options.
@pytest.mark.parametrize(
    ("surface", "applied"), [("text", 90.0), ("voice", 90.0), ("voice-session-options", 30.0)]
)
async def test_a_routing_model_runs_under_the_sessions_options_else_its_own(
    peer: Peer, surface: str, applied: float
) -> None:
    peer.events = waiting_task
    remote = RemoteAgent(
        peer.url,
        name="flights",
        description="Book flights.",
        conn_options=APIConnectOptions(read_timeout=20.0),
    )
    agent = Agent(name="desk", instructions="Help.", tools=[remote.as_tool()], llm=FakeLLM(desk))
    router = RecordingLLM(clarification_route, conn_options=SLOW)
    delegation = DelegationOptions(routing_model=router)
    messages = ["Book a flight", "Why do you need the date?"]
    store = ContextStore()
    if surface == "text":
        text = TextSession(agent=agent, delegation=delegation)
        for message in messages:
            await text.run(message, context=store.bind())
    else:
        conn = SessionConnectOptions(
            llm_conn_options=SESSION if surface == "voice-session-options" else None
        )
        async with VoiceSession(
            context=store.bind(), vad=None, delegation=delegation, conn_options=conn
        ) as session:
            await session.start(agent)
            for sent, message in enumerate(messages, start=1):
                await session.generate_reply(user_input=message)
                await until(lambda sent=sent: len(peer.messages) == sent, "nothing was sent")

    assert peer.messages[1]["taskId"] == "booking-42"
    routed = ["proposed_call" in routing_input(request) for request in router.requests]
    assert True in routed, "the proposed call was not classified"
    assert router.read_timeouts == [applied] * len(routed)


async def test_direct_plugin_chat_uses_the_models_options_unless_overridden() -> None:
    model = FakeLLM(
        [APIConnectionError("busy"), APIConnectionError("busy"), "Hello."],
        conn_options=APIConnectOptions(max_retry=0),
    )
    ctx = llm.ChatContext.empty()
    with pytest.raises(APIConnectionError):
        await model.chat(chat_ctx=ctx).collect()
    reply = await model.chat(chat_ctx=ctx, conn_options=DEFAULT_API_CONNECT_OPTIONS).collect()
    assert reply.text == "Hello."


@pytest.mark.parametrize(
    ("surface", "session_options", "expected"),
    [
        ("voice", None, 2),
        ("run", None, 2),
        ("chat", None, 2),
        ("amd", None, 2),
        ("amd", APIConnectOptions(max_retry=0), 1),
    ],
)
async def test_inference_llm_retries_follow_the_session_or_model(
    surface: str, session_options: APIConnectOptions | None, expected: int
) -> None:
    requests = 0

    async def refuse(_: web.Request) -> web.Response:
        nonlocal requests
        requests += 1
        return web.json_response({"error": "busy"}, status=503)

    app = web.Application()
    app.router.add_post("/v1/chat/completions", refuse)
    async with TestServer(app) as server:
        model = inference.LLM(
            "openai/gpt-4o-mini",
            base_url=str(server.make_url("/v1")),
            api_key="key",
            api_secret="secret",
            conn_options=APIConnectOptions(max_retry=1, retry_interval=0),
        )
        failures: list[llm.LLMError] = []
        model.on("error", failures.append)
        if surface == "voice":
            async with VoiceSession(llm=model, vad=None) as session:
                await session.start(Agent(instructions="Help."))
                session.generate_reply(user_input="Hi")
                await until(lambda: any(not e.recoverable for e in failures), "no final error")
        elif surface == "amd":
            conn = SessionConnectOptions(llm_conn_options=session_options)
            audio = FakeAudioInput()
            async with VoiceSession(
                vad=FakeVAD(),
                stt=FakeSTT(["Hello"]),
                llm=FakeLLM(["Hi"]),
                conn_options=conn,
                aec_warmup_duration=None,
            ) as session:
                session.input.audio = audio
                await session.start(Agent(instructions="Help."))
                async with AMD(session, llm=model, stt=None) as detector:
                    await until(lambda: detector.started, "AMD did not start")
                    audio.speak()
                    await until(lambda: any(not e.recoverable for e in failures), "no final error")
        elif surface == "run":
            with pytest.raises(APIError):
                await Agent(instructions="Help.", llm=model).run("Hi")
        else:
            with pytest.raises(APIError):
                await model.chat(chat_ctx=llm.ChatContext.empty()).collect()
        await model.aclose()
    assert requests == expected
