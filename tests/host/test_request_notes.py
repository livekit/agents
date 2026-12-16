"""What an `llm_node` adds to one model request: notes, sent after every hook ran and never saved,
and a reasoning effort, sent with the request without changing the model; and the session's
reasoning after a delegation's answer."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
from aiohttp import web
from pydantic import BaseModel

from livekit.agents import (
    Agent,
    ModelSettings,
    ReasoningOptions,
    RunContext,
    VoiceSession,
    inference,
    llm,
)
from livekit.agents.llm import ChatContext, function_tool
from livekit.agents.types import FlushSentinel
from tests.fakes import FakeLLM, tool_call, until

Chunks = AsyncIterator[llm.ChatChunk | str | FlushSentinel]

OK_STREAM = b"""data: {"id":"c","choices":[{"delta":{"content":"ok","role":"assistant"},"finish_reason":null,"index":0}],"created":0,"model":"m","object":"chat.completion.chunk"}

data: {"id":"c","choices":[{"delta":{},"finish_reason":"stop","index":0}],"created":0,"model":"m","object":"chat.completion.chunk"}

data: [DONE]

"""


@pytest.fixture
async def gateway() -> AsyncIterator[tuple[str, list[dict[str, Any]]]]:
    """An inference gateway answering every completion with "ok"; yields its base URL and the
    request bodies it received."""
    bodies: list[dict[str, Any]] = []

    async def complete(request: web.Request) -> web.Response:
        bodies.append(json.loads(await request.read()))
        return web.Response(body=OK_STREAM, content_type="text/event-stream")

    app = web.Application()
    app.router.add_post("/v1/chat/completions", complete)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    yield f"http://127.0.0.1:{runner.addresses[0][1]}/v1", bodies
    await runner.cleanup()


def _texts(chat_ctx: ChatContext) -> list[tuple[str, str | None]]:
    return [(i.role, i.text_content) for i in chat_ctx.items if i.type == "message"]


async def test_notes_reach_the_request_last_in_order_and_are_never_saved() -> None:
    model = FakeLLM(["Hello."])
    session = VoiceSession(llm=model, vad=None, turn_handling={"turn_detection": "manual"})
    inner_saw: list[list[tuple[str, str | None]]] = []

    async def inner(
        ctx: RunContext, chat_ctx: ChatContext, tools: list[llm.Tool], settings: ModelSettings
    ) -> Chunks:
        inner_saw.append(_texts(chat_ctx))
        settings.notes.append("second note")
        async for chunk in session.default.llm_node(ctx, chat_ctx, tools, settings):
            yield chunk

    @session.llm_node
    async def outer(
        ctx: RunContext, chat_ctx: ChatContext, tools: list[llm.Tool], settings: ModelSettings
    ) -> Chunks:
        settings.notes.append("first note")
        async for chunk in inner(ctx, chat_ctx, tools, settings):
            yield chunk

    async with session:
        await session.start(Agent(instructions="Help."))
        await session.generate_reply(user_input="hello")
        await until(lambda: model.requests, "the model was never asked")

    [request] = model.requests
    assert _texts(request)[-3:] == [
        ("user", "hello"),
        ("system", "first note"),
        ("system", "second note"),
    ]
    # the later hook sees the request's items, not the earlier hook's note
    assert inner_saw[0][-1] == ("user", "hello")
    saved = [text for _, text in _texts(session.history)]
    assert "first note" not in saved and "second note" not in saved


async def test_a_requests_reasoning_effort_is_sent_without_changing_the_model(
    gateway: tuple[str, list[dict[str, Any]]],
) -> None:
    base_url, bodies = gateway
    model = inference.LLM(
        "openai/gpt-5-mini",
        base_url=base_url,
        api_key="k",
        api_secret="s",
        extra_kwargs={"reasoning_effort": "high"},
    )
    session = VoiceSession(llm=model, vad=None, turn_handling={"turn_detection": "manual"})
    efforts = iter(["low", None])

    @session.llm_node
    async def think(
        ctx: RunContext, chat_ctx: ChatContext, tools: list[llm.Tool], settings: ModelSettings
    ) -> Chunks:
        settings.reasoning_effort = next(efforts)
        async for chunk in session.default.llm_node(ctx, chat_ctx, tools, settings):
            yield chunk

    async with session:
        await session.start(Agent(instructions="Help."))
        await session.generate_reply(user_input="first")
        await until(lambda: len(bodies) == 1, "the first request never arrived")
        await session.generate_reply(user_input="second")
        await until(lambda: len(bodies) == 2, "the second request never arrived")
    await model.aclose()

    assert [body["reasoning_effort"] for body in bodies] == ["low", "high"]


async def test_the_sessions_reasoning_reaches_the_request_without_a_hook(
    gateway: tuple[str, list[dict[str, Any]]],
) -> None:
    base_url, bodies = gateway
    model = inference.LLM("openai/gpt-5-mini", base_url=base_url, api_key="k", api_secret="s")
    session = VoiceSession(
        llm=model,
        vad=None,
        turn_handling={"turn_detection": "manual"},
        reasoning=ReasoningOptions(default="minimal", after_delegation="low"),
    )

    async with session:
        await session.start(Agent(instructions="Help."))
        await session.generate_reply(user_input="hello")
        await until(lambda: bodies, "the request never arrived")
    await model.aclose()

    assert bodies[0]["reasoning_effort"] == "minimal"


class Request(BaseModel):
    nights: int


class Booking(BaseModel):
    reference: str


def _last_turn(chat_ctx: ChatContext) -> str:
    """What the request answers: its last item that is not a system message."""
    items = [i for i in chat_ctx.items if not (i.type == "message" and i.role == "system")]
    last = items[-1]
    if last.type == "message":
        return last.text_content or ""
    return last.type


@pytest.mark.parametrize("default", [None, "minimal"])
async def test_reasoning_after_a_delegation_answer_and_the_default_otherwise(
    default: str | None,
) -> None:
    child = Agent(
        name="booking",
        instructions="Book the room.",
        output_type=Booking,
        llm=FakeLLM([tool_call("final_result", reference="B-9")]),
    )

    @function_tool
    async def lookup() -> str:
        """Look the booking up."""
        return "found"

    replies = {"Three nights": tool_call("booking", nights=3), "Look it up": tool_call("lookup")}
    model = FakeLLM(lambda ctx: replies.get(_last_turn(ctx), "Okay."))
    desk = Agent(
        instructions="Delegate.", name="desk", tools=[child.as_tool(parameters=Request), lookup]
    )
    session = VoiceSession(
        llm=model,
        vad=None,
        turn_handling={"turn_detection": "manual"},
        reasoning=ReasoningOptions(default=default, after_delegation="low"),
    )
    efforts: list[str | None] = []

    @session.llm_node
    async def think(
        ctx: RunContext, chat_ctx: ChatContext, tools: list[llm.Tool], settings: ModelSettings
    ) -> Chunks:
        # a note never counts as the request's last item
        settings.notes.append("a note")
        efforts.append(settings.reasoning_effort)
        async for chunk in session.default.llm_node(ctx, chat_ctx, tools, settings):
            yield chunk

    def replies_spoken(n: int) -> bool:
        messages = [i for i in session.history.items if i.type == "message"]
        return sum(i.role == "assistant" for i in messages) >= n

    async with session:
        await session.start(desk)
        await session.generate_reply(user_input="Three nights")
        # the reply to the call's start, then the reply presenting the booking
        await until(lambda: replies_spoken(2), f"the booking was not presented: {efforts}")
        delegation = list(efforts)
        await session.generate_reply(user_input="Look it up")
        await until(lambda: replies_spoken(3), f"no reply after lookup: {efforts}")
        lookup = efforts[len(delegation) :]

    # the person's turn; the delegation tool's output; its outcome presented
    assert delegation == [default, "low", "low"]
    # the person's turn; a plain tool's output
    assert lookup == [default, default]
