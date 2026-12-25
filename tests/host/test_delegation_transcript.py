"""A remote task sees the missing caller turns without changing the reserved answer."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from datetime import timedelta

import httpx
import pytest

from livekit.agents import Agent, InputRequired, RunResult, TextSession, ToolResult, VoiceSession
from livekit.agents._generated.a2a_metadata import KIND
from livekit.agents.a2a import A2ASessionContext, RemoteAgent
from livekit.agents.llm import ChatContext, FunctionToolCall
from livekit.agents.storage import ContextStore
from tests.fakes import FakeLLM, tool_call, until

from .a2a_peer import Peer
from .test_live_inbox import get_task, handler_for, send, streaming


@pytest.mark.parametrize("share", [True, False])
async def test_recent_caller_text_reaches_the_model_separately_from_the_request(
    a2a_door: Callable[..., AbstractAsyncContextManager[httpx.AsyncClient]], share: bool
) -> None:
    model = FakeLLM(["Searching."])
    backend = Agent(name="travel", instructions="Help with travel.", llm=model)
    received: list[str | None] = []
    transcripts: list[list[str | None]] = []

    async def travel(ctx: A2ASessionContext) -> RunResult[str]:
        received.append(ctx.message.text_content)
        transcripts.append(
            [m.text_content for m in ctx.caller_history.messages()] if ctx.caller_history else []
        )
        return await TextSession(agent=backend).run(ctx.message, context=ctx.store.bind())

    async with a2a_door(travel, inbox="queue") as door:
        url = str(door.base_url).rstrip("/")
        remote = (
            RemoteAgent(url, name="travel", token="t")
            if share
            else RemoteAgent(url, name="travel", token="t", share_transcript=False)
        )
        frontend = Agent(
            name="desk",
            instructions="Private desk policy",
            tools=[remote.as_tool()],
            llm=FakeLLM(
                [
                    "Anything else?",
                    "Where from?",
                    tool_call("travel", request="Find flights"),
                    "Done.",
                ]
            ),
        )
        store = ContextStore()
        await TextSession(agent=frontend).run("Earlier private topic", context=store.bind())
        await TextSession(agent=frontend).run("I need flights", context=store.bind())
        await TextSession(agent=frontend).run("Round trip from New York", context=store.bind())

    assert received == ["Find flights"]
    assert transcripts == [["I need flights", "Round trip from New York"] if share else []]
    prompt = str(model.requests[0].to_dict())
    assert ("Round trip from New York" in prompt) is share
    assert "Earlier private topic" not in prompt
    assert "Private desk policy" not in prompt


@pytest.mark.parametrize("share", [True, False])
async def test_a_live_task_gets_intervening_caller_words(peer: Peer, share: bool) -> None:
    peer.question = "Where to?"

    def desk(history: ChatContext) -> str | FunctionToolCall:
        user = [m.text_content for m in history.messages() if m.role == "user"][-1]
        calls = [i for i in history.items if i.type == "function_call"]
        if not calls:
            return tool_call("travel", request="Find flights")
        if user == "West Coast" and len(calls) == 1:
            return tool_call("travel", request="West Coast", task_id="remote-task")
        return "Where to?"

    async with VoiceSession(context=ContextStore().bind(), vad=None) as session:
        await session.start(
            Agent(
                name="desk",
                instructions="Help with travel.",
                tools=[RemoteAgent(peer.url, name="travel", share_transcript=share).as_tool()],
                llm=FakeLLM(desk),
            )
        )
        for text in ("Find flights", "From Newark", "West Coast"):
            await session.generate_reply(user_input=text)
            await session.wait_for_idle()
        await until(lambda: len(peer.messages) >= 2, "follow-up did not reach the peer")
        seen = list(peer.messages)
    assert seen[1]["taskId"] == "remote-task"
    if not share:
        assert seen[0]["parts"] == [{"text": "Find flights"}]
        assert seen[1]["parts"] == [{"text": "West Coast"}]
        return
    request, transcript = seen[1]["parts"]
    assert request == {"text": "West Coast"}
    assert [m["content"] for m in transcript["data"]["items"]] == [["From Newark"], ["West Coast"]]


@pytest.mark.parametrize(
    "refusal", [None, "a follow-up to a terminal task must start a new task", "thread busy"]
)
async def test_only_finished_task_starts_fresh_with_two_turns(
    peer: Peer, refusal: str | None
) -> None:
    if refusal:
        peer.question = "What date?"
        peer.follow_up_error = refusal
    desk = Agent(
        name="desk",
        instructions="Help with travel.",
        tools=[RemoteAgent(peer.url, name="travel").as_tool()],
        llm=FakeLLM(
            [
                "How can I help?",
                tool_call("travel", request="Find flights"),
                "Done.",
                tool_call("travel", request="Find hotels", task_id="remote-task"),
                "Done.",
            ]
        ),
    )
    store = ContextStore()
    await desk.run("An unrelated topic", context=store.bind())
    await desk.run("Flights to Seattle", context=store.bind())
    peer.question = None
    peer.new_task_id = "hotel"
    await desk.run("And a hotel there", context=store.bind())
    if refusal:
        assert peer.messages[1]["taskId"] == "remote-task"
    if refusal == "thread busy":
        assert len(peer.messages) == 2
        return
    assert len(peer.messages) == (3 if refusal else 2)
    follow_up = peer.messages[-1]
    assert "taskId" not in follow_up
    request, transcript = follow_up["parts"]
    assert request == {"text": "Find hotels"}
    assert [m["content"] for m in transcript["data"]["items"]] == [
        ["Flights to Seattle"],
        ["And a hotel there"],
    ]


@pytest.mark.parametrize("early", [True, False])
async def test_resuming_a_remote_question_gives_the_model_the_missing_departure(
    a2a_door: Callable[..., AbstractAsyncContextManager[httpx.AsyncClient]],
    early: bool,
) -> None:
    model = FakeLLM([tool_call("ask"), "Searching."])
    backend = Agent(name="travel", instructions="Help with travel.", llm=model)

    @backend.tool
    async def ask() -> InputRequired:
        """Ask for the destination."""
        return InputRequired("Where to?")

    tasks: list[str] = []
    requests: list[str | None] = []

    async def travel(ctx: A2ASessionContext) -> RunResult[str]:
        tasks.append(ctx.task_id)
        requests.append(ctx.message.text_content)
        return await TextSession(agent=backend).run(ctx.message, context=ctx.store.bind())

    async with a2a_door(travel, inbox="queue") as door:
        remote = RemoteAgent(str(door.base_url).rstrip("/"), name="travel", token="t")

        def frontend(history: ChatContext) -> str | FunctionToolCall:
            user = [m.text_content for m in history.messages() if m.role == "user"][-1]
            calls = [i for i in history.items if i.type == "function_call"]
            if not calls:
                return tool_call("travel", request="Find flights")
            if user == "West Coast" and len(calls) == 1:
                return tool_call("travel", request="West Coast", task_id=tasks[0])
            return "Where to?"

        desk = Agent(
            name="desk", instructions="Help.", tools=[remote.as_tool()], llm=FakeLLM(frontend)
        )
        store = ContextStore()
        if not early:
            await desk.run("Find flights", context=store.bind())
        await desk.run("From Newark", context=store.bind())
        await desk.run("West Coast", context=store.bind())

    assert requests == ["Find flights", "West Coast"]
    assert tasks[0] == tasks[1]
    assert ("From Newark" in str(model.requests[0].to_dict())) is early
    assert str(model.requests[-1].to_dict()).count("From Newark") == 1


def add_city(body: dict[str, object], text: str) -> None:
    history = {
        "items": [
            {
                "id": "city",
                "type": "message",
                "role": "user",
                "content": [text],
                "created_at": 1791322277.0,
            }
        ]
    }
    body["params"]["message"]["parts"].append(  # type: ignore[index]
        {"metadata": {KIND: "chat_ctx"}, "data": history}
    )


async def test_revised_caller_text_stays_private_to_the_task(
    a2a_door: Callable[..., AbstractAsyncContextManager[httpx.AsyncClient]],
) -> None:
    model = FakeLLM([tool_call("ask"), "Searching.", "Checking hotels."])
    agent = Agent(name="travel", instructions="Help.", llm=model)

    @agent.tool
    async def ask() -> InputRequired:
        """Ask for the destination."""
        return InputRequired("Where to?")

    async with a2a_door(handler_for(agent), inbox="live") as door:
        first = send("Find flights", "first", kind="delegation")
        add_city(first, "From New")
        task = (await door.post("/v1", json=first)).json()["result"]["task"]
        thread = task["contextId"]
        reply = send(
            "West Coast", "answer", kind="delegation", context_id=thread, task_id=task["id"]
        )
        add_city(reply, "From New York")
        await door.post("/v1", json=reply)
        saved = await get_task(door, task["id"], thread)
        assert "From New" not in str(saved)
        other = send("Find hotels", "other", kind="delegation", context_id=thread)
        await door.post("/v1", json=other)

    initial, resumed, unrelated = [str(req.to_dict()) for req in model.requests]
    assert "From New" in initial
    assert "From New York" in resumed and resumed.count("From New") == 1
    assert "From New" not in unrelated


async def test_batch_pairs_caller_text_with_its_request_even_if_the_last_has_none(
    a2a_door: Callable[..., AbstractAsyncContextManager[httpx.AsyncClient]],
) -> None:
    model = FakeLLM(["Okay."])
    agent = Agent(name="travel", instructions="Help.", llm=model)
    received: list[str | None] = []

    async def handler(ctx: A2ASessionContext) -> RunResult[str]:
        received.append(ctx.message.text_content)
        return await TextSession(agent=agent).run(ctx.message, context=ctx.store.bind())

    first = send("Find flights", "first", kind="delegation")
    add_city(first, "From Newark")
    async with a2a_door(handler, inbox="batch", debounce=timedelta(milliseconds=300)) as door:
        async with streaming(door, first) as one:
            await until(lambda: one.events, "first request was not admitted")
            thread = one.task["contextId"]
            assert isinstance(thread, str)
            second = send("Find hotels", "second", context_id=thread, kind="delegation")
            async with streaming(door, second) as two:
                await one.reader
                await two.reader
    assert received == ["Find flights\nFind hotels"]
    prompt = str(model.requests[0].to_dict())
    assert prompt.index("From Newark") < prompt.index("Find flights") < prompt.index("Find hotels")


async def test_silent_text_turns_still_count_toward_the_sharing_limit(peer: Peer) -> None:
    model = FakeLLM(
        [
            tool_call("record"),
            tool_call("record"),
            tool_call("travel", request="Find flights"),
            "Okay.",
        ]
    )
    agent = Agent(
        name="desk",
        instructions="Help.",
        llm=model,
        tools=[RemoteAgent(peer.url, name="travel").as_tool()],
    )

    @agent.tool
    async def record() -> ToolResult:
        """Record without a reply."""
        return ToolResult("Saved", reply_required=False)

    store = ContextStore()
    for text in ("Unrelated old topic", "From Newark", "West Coast"):
        await TextSession(agent=agent).run(text, context=store.bind())
    lines = peer.messages[0]["parts"][1]["data"]["items"]
    assert [m["content"] for m in lines] == [["From Newark"], ["West Coast"]]
