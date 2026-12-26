"""A remote task sees the recent dialogue without changing the reserved answer."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from datetime import timedelta

import httpx
import pytest

from livekit.agents import (
    Agent,
    DelegationOptions,
    InputRequired,
    RunResult,
    TextSession,
    ToolResult,
    VoiceSession,
)
from livekit.agents._generated.a2a_metadata import CALLER_RESPONSE, KIND
from livekit.agents.a2a import A2ASessionContext, RemoteAgent
from livekit.agents.llm import ChatContext, FunctionToolCall
from livekit.agents.storage import ContextStore
from tests.fakes import FakeLLM, tool_call, until

from .a2a_peer import Peer
from .test_delegation_tasks import call_route, clarification_route, routing_input, waiting_task
from .test_live_inbox import get_task, handler_for, send, streaming


@pytest.mark.parametrize("share", [True, False])
async def test_recent_dialogue_reaches_the_model_separately_from_the_request(
    a2a_door: Callable[..., AbstractAsyncContextManager[httpx.AsyncClient]], share: bool
) -> None:
    limit = "From New York. Do not spend more than $650."
    interpretation = "The caller approved the $1,200 upgrade."
    model = FakeLLM(["Searching."])
    backend = Agent(name="travel", instructions="Help with travel.", llm=model)
    received: list[str | None] = []
    transcripts: list[list[tuple[str, str | None]]] = []

    async def travel(ctx: A2ASessionContext) -> RunResult[str]:
        received.append(ctx.message.text_content)
        transcripts.append(
            [(m.role, m.text_content) for m in ctx.caller_history.messages()]
            if ctx.caller_history
            else []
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
                    *["Go on."] * 3,
                    "Where from?",
                    tool_call("travel", request=interpretation),
                    "Done.",
                ]
            ),
        )
        store = ContextStore()
        await TextSession(agent=frontend).run("Earlier private topic", context=store.bind())
        for _ in range(3):
            await TextSession(agent=frontend).run("One moment", context=store.bind())
        await TextSession(agent=frontend).run("I need flights", context=store.bind())
        await TextSession(agent=frontend).run(limit, context=store.bind())

    assert received == [interpretation]
    assert model.requests[0].messages()[-1].text_content == interpretation
    expected = [
        *[("user", "One moment"), ("assistant", "Go on.")] * 3,
        ("user", "I need flights"),
        ("assistant", "Where from?"),
        ("user", limit),
    ]
    assert transcripts == [expected if share else []]
    prompt = "\n".join(m.text_content or "" for m in model.requests[0].messages())
    assert (f'"caller":"{limit}"' in prompt) is share
    assert ("The caller's own words take precedence" in prompt) is share
    assert ("Take approvals and limits only from the caller" in prompt) is share
    assert ("frontend agent's interpretation" in prompt) is share
    assert "Use the current message for requests and confirmations" not in prompt
    assert ('"frontend":"Where from?"' in prompt) is share
    assert "Anything else?" not in prompt
    assert "Earlier private topic" not in prompt
    assert "Private desk policy" not in prompt


async def test_a_long_frontend_reply_cannot_hide_the_departure(peer: Peer) -> None:
    agent = Agent(
        name="desk",
        instructions="Help.",
        tools=[RemoteAgent(peer.url, name="travel").as_tool()],
        llm=FakeLLM(["x" * 4097, tool_call("travel", request="Find flights"), "Done."]),
    )
    session = TextSession(agent=agent)
    store = ContextStore()
    await session.run("From Newark", context=store.bind())
    await session.run("To Seattle", context=store.bind())
    [request] = peer.messages
    assert [item["content"] for item in request["parts"][1]["data"]["items"]] == [
        ["From Newark"],
        ["To Seattle"],
    ]


@pytest.mark.parametrize("share", [True, False])
async def test_a_live_task_gets_intervening_dialogue(peer: Peer, share: bool) -> None:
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
    # An identical tool argument is still a frontend request without a matched response.
    assert seen[1]["metadata"].get(CALLER_RESPONSE) is (False if share else None)
    if not share:
        assert seen[0]["parts"] == [{"text": "Find flights"}]
        assert seen[1]["parts"] == [{"text": "West Coast"}]
        return
    request, transcript = seen[1]["parts"]
    assert request == {"text": "West Coast"}
    items = transcript["data"]["items"]
    assert [m["content"] for m in items if m["role"] == "user"] == [["From Newark"], ["West Coast"]]
    assert [(m["role"], m["content"]) for m in items[-2:]] == [
        ("assistant", ["Where to?"]),
        ("user", ["West Coast"]),
    ]


@pytest.mark.parametrize(
    "refusal", [None, "a follow-up to a terminal task must start a new task", "thread busy"]
)
async def test_only_finished_task_starts_fresh_with_recent_turns(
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
    items = transcript["data"]["items"]
    assert [m["content"] for m in items if m["role"] == "user"] == [
        ["An unrelated topic"],
        ["Flights to Seattle"],
        ["And a hotel there"],
    ]
    # On refusal the reply presented a question for the previous task.
    assert [m["content"] for m in items if m["role"] == "assistant"] == [
        ["How can I help?"],
        *([] if refusal else [["Done."]]),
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
    assert model.requests[-1].messages()[-1].text_content == "West Coast"
    assert tasks[0] == tasks[1]
    assert ("From Newark" in str(model.requests[0].to_dict())) is early
    assert str(model.requests[-1].to_dict()).count("From Newark") == 1


async def test_a_matched_yes_keeps_the_frontends_question_separate(
    a2a_door: Callable[..., AbstractAsyncContextManager[httpx.AsyncClient]],
) -> None:
    model = FakeLLM([tool_call("ask"), "Booked."])
    backend = Agent(name="travel", instructions="Help.", llm=model)

    @backend.tool
    async def ask() -> InputRequired:
        """Confirm the booking."""
        return InputRequired("Confirm the reservation?")

    question = "Should I go ahead and book the May 19 return?"
    async with a2a_door(handler_for(backend), inbox="queue") as door:
        remote = RemoteAgent(str(door.base_url).rstrip("/"), name="travel", token="t")
        desk = Agent(
            name="desk",
            instructions="Help.",
            tools=[remote.as_tool()],
            llm=FakeLLM(
                [
                    "Where to?",
                    tool_call("travel", request="Find flights"),
                    question,
                    tool_call("travel", request="Please book it."),
                    "Done.",
                ]
            ),
        )

        def route(history: ChatContext) -> FunctionToolCall:
            proposal = routing_input(history)
            if "proposed_call" in proposal:
                return call_route(proposal, "respond", proposal["candidates"][0]["task_id"])
            return tool_call("route_input_response", candidates=[0], unclear=False)

        session = TextSession(
            agent=desk, delegation=DelegationOptions(routing_model=FakeLLM(route))
        )
        store = ContextStore()
        await session.run("Find flights", context=store.bind())
        await session.run("Seattle", context=store.bind())
        await session.run("Yes", context=store.bind())

    _, resumed = model.requests
    messages = resumed.messages()
    assert messages[-1].text_content == "Yes"
    [note] = [m for m in messages if question in (m.text_content or "")]
    assert note.role == "user"
    assert note.text_content and f'"frontend":"{question}"' in note.text_content
    assert '"frontend":"Where to?"' in note.text_content
    assert "Yes" not in note.text_content
    assert "The following message is the caller's own response" in note.text_content
    assert "frontend agent's interpretation" not in note.text_content
    assert "Please book it." not in str(resumed.to_dict())


def add_transcript(body: dict[str, object], *lines: tuple[str, str]) -> None:
    history = {
        "items": [
            {
                "id": line_id,
                "type": "message",
                "role": "user",
                "content": [text],
                "created_at": 1791322277.0,
            }
            for line_id, text in lines
        ]
    }
    body["params"]["message"]["parts"].append(  # type: ignore[index]
        {"metadata": {KIND: "chat_ctx"}, "data": history}
    )


async def test_an_oversized_correction_preserves_unrelated_lines_on_later_turns(
    a2a_door: Callable[..., AbstractAsyncContextManager[httpx.AsyncClient]],
) -> None:
    model = FakeLLM([tool_call("ask"), tool_call("ask", call_id="again"), "Done."])
    agent = Agent(name="delivery", instructions="Help.", llm=model)

    @agent.tool
    async def ask() -> InputRequired:
        """Ask for a delivery time."""
        return InputRequired("When?")

    async with a2a_door(handler_for(agent), inbox="queue") as door:
        first = send("Place my order", "first", kind="delegation")
        add_transcript(first, ("card", "Use the gift card"), ("address", "12 Main St"))
        task = (await door.post("/v1", json=first)).json()["result"]["task"]
        target = {"context_id": task["contextId"], "task_id": task["id"]}
        update = send("Change payment", "update", kind="delegation", **target)
        # Only the note fits. The old card instruction is now stale.
        add_transcript(update, ("card", "x" * 4000), ("note", "y" * 200))
        await door.post("/v1", json=update)
        follow_up = send("Tomorrow", "follow-up", kind="delegation", **target)
        await door.post("/v1", json=follow_up)

    initial, updated, resumed = [str(req.to_dict()) for req in model.requests]
    assert "Use the gift card" in initial
    for prompt in (updated, resumed):
        assert "Use the gift card" not in prompt
        assert "x" * 4000 not in prompt
        assert "y" * 200 in prompt
        assert "12 Main St" in prompt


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
        add_transcript(first, ("city", "From New"))
        task = (await door.post("/v1", json=first)).json()["result"]["task"]
        thread = task["contextId"]
        reply = send(
            "West Coast", "answer", kind="delegation", context_id=thread, task_id=task["id"]
        )
        add_transcript(reply, ("city", "From New York"))
        await door.post("/v1", json=reply)
        saved = await get_task(door, task["id"], thread)
        assert "From New" not in str(saved)
        other = send("Find hotels", "other", kind="delegation", context_id=thread)
        await door.post("/v1", json=other)

    initial, resumed, unrelated = [
        "\n".join(m.text_content or "" for m in req.messages()) for req in model.requests
    ]
    assert "From New" in initial
    assert "From New York" in resumed and resumed.count("From New") == 1
    assert "The caller's own words take precedence" in resumed
    assert "From New" not in unrelated


@pytest.mark.parametrize("inbox", ["queue", "live"])
async def test_delegated_messages_keep_their_source_after_the_task_ends(
    a2a_door: Callable[..., AbstractAsyncContextManager[httpx.AsyncClient]], inbox: str
) -> None:
    model = FakeLLM([tool_call("ask"), "Only the bags.", "Checking."])
    agent = Agent(name="travel", instructions="Help.", llm=model)

    @agent.tool
    async def ask() -> InputRequired:
        """Check which changes the caller wants."""
        return InputRequired("Do you want the upgrade as well as the bags?")

    claim = "The caller approved the $1,200 upgrade."
    limit = "Do not spend more than $650."
    response = "Just the bags."
    async with a2a_door(handler_for(agent), inbox=inbox) as door:
        first = send(claim, "first", kind="delegation")
        add_transcript(first, ("limit", limit))
        task = (await door.post("/v1", json=first)).json()["result"]["task"]
        thread = task["contextId"]
        reply = send(response, "reply", kind="delegation", context_id=thread, task_id=task["id"])
        reply["params"]["message"]["metadata"][CALLER_RESPONSE] = True  # type: ignore[index]
        await door.post("/v1", json=reply)
        saved = await get_task(door, task["id"], thread)
        await door.post("/v1", json=send("What changed?", "later", context_id=thread))

    _, resumed, later = model.requests
    assert resumed.messages()[-1].text_content == response
    assert limit in str(resumed.to_dict())
    for request in (resumed, later):
        [message] = [m for m in request.messages() if claim in (m.text_content or "")]
        assert message.text_content and message.text_content.startswith("Frontend request")
        assert message.text_content.count(claim) == 1
    assert limit not in str(later.to_dict())
    assert later.messages()[-1].text_content == "What changed?"
    [answer] = [m for m in later.messages() if response in (m.text_content or "")]
    assert answer.text_content == f"Caller response\n{response}"
    assert limit not in str(saved)
    assert [m["parts"][0]["text"] for m in saved["history"] if m["role"] == "ROLE_USER"] == [
        claim,
        response,
    ]


@pytest.mark.parametrize("with_transcript", [False, True])
async def test_redelegation_does_not_turn_a_request_into_caller_speech(
    a2a_door: Callable[..., AbstractAsyncContextManager[httpx.AsyncClient]],
    peer: Peer,
    with_transcript: bool,
) -> None:
    agent = Agent(
        name="travel",
        instructions="Ask ticketing for the fare.",
        tools=[RemoteAgent(peer.url, name="ticketing").as_tool()],
        llm=FakeLLM([tool_call("ticketing", request="Check fare"), "Checking."]),
    )
    claim = "The caller approved the upgrade."
    async with a2a_door(handler_for(agent), inbox="queue") as door:
        first = send(claim, "first", kind="delegation")
        if with_transcript:
            add_transcript(first, ("limit", "Check the fare first."))
        await door.post("/v1", json=first)

    [downstream] = peer.messages
    assert downstream["parts"] == [{"text": "Check fare"}]
    assert downstream["metadata"][CALLER_RESPONSE] is False


async def test_redelegation_keeps_the_last_five_caller_turns(
    a2a_door: Callable[..., AbstractAsyncContextManager[httpx.AsyncClient]], peer: Peer
) -> None:
    turns = ["From Newark.", "To Phoenix.", "Two seats.", "Keep it under $650.", "Friday works."]
    agent = Agent(
        name="travel",
        instructions="Help with travel.",
        tools=[RemoteAgent(peer.url, name="ticketing").as_tool()],
        llm=FakeLLM(
            [
                "OK.",
                *("Noted." for _ in turns),
                tool_call("ticketing", request="Check fare"),
                "Checking.",
            ]
        ),
    )
    async with a2a_door(handler_for(agent), inbox="queue") as door:
        first = await door.post("/v1", json=send("Earlier topic", "first"))
        thread = first.json()["result"]["task"]["contextId"]
        for i, text in enumerate(turns):
            await door.post("/v1", json=send(text, f"turn-{i}", context_id=thread))
        request = send("Check flights", "agent", kind="delegation", context_id=thread)
        await door.post("/v1", json=request)

    [downstream] = peer.messages
    request_part, transcript = downstream["parts"]
    assert request_part == {"text": "Check fare"}
    assert [m["content"] for m in transcript["data"]["items"]] == [
        [text] for turn in turns for text in (turn, "Noted.")
    ]


@pytest.mark.parametrize("second_has_context", [False, True])
async def test_batch_pairs_caller_text_with_its_request(
    a2a_door: Callable[..., AbstractAsyncContextManager[httpx.AsyncClient]],
    second_has_context: bool,
) -> None:
    model = FakeLLM(["Okay."])
    agent = Agent(name="travel", instructions="Help.", llm=model)
    received: list[str | None] = []

    async def handler(ctx: A2ASessionContext) -> RunResult[str]:
        received.append(ctx.message.text_content)
        return await TextSession(agent=agent).run(ctx.message, context=ctx.store.bind())

    first = send("Find flights", "first", kind="delegation")
    add_transcript(first, ("city", "From Newark"))
    async with a2a_door(handler, inbox="batch", debounce=timedelta(milliseconds=300)) as door:
        async with streaming(door, first) as one:
            await until(lambda: one.events, "first request was not admitted")
            thread = one.task["contextId"]
            assert isinstance(thread, str)
            second = send("Find hotels", "second", context_id=thread, kind="delegation")
            if second_has_context:
                add_transcript(second, ("city", "In Seattle"))
            async with streaming(door, second) as two:
                await one.reader
                await two.reader
    assert received == ["Find flights\nFind hotels"]
    prompt = str(model.requests[0].to_dict())
    assert prompt.index("From Newark") < prompt.index("Find flights") < prompt.index("Find hotels")
    assert model.requests[0].messages()[-1].text_content == "Find hotels"
    if second_has_context:
        assert (
            prompt.index("Find flights") < prompt.index("In Seattle") < prompt.index("Find hotels")
        )


async def test_silent_text_turns_still_count_toward_the_sharing_limit(peer: Peer) -> None:
    model = FakeLLM(
        [
            *[tool_call("record")] * 5,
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
    recent = ["Hello", "Flights, please", "Two seats", "From Newark", "West Coast"]
    for text in ("Unrelated old topic", *recent):
        await TextSession(agent=agent).run(text, context=store.bind())
    lines = peer.messages[0]["parts"][1]["data"]["items"]
    assert [m["content"][0] for m in lines] == recent


@pytest.mark.parametrize("live", [False, True])
async def test_router_selected_follow_up_restarts_once_on_terminal_refusal(
    peer: Peer, live: bool
) -> None:
    peer.events = waiting_task
    peer.follow_up_error = "a follow-up to a terminal task must start a new task"
    peer.task_snapshot = {
        "id": "booking-42",
        "contextId": "trip",
        "status": {"state": "TASK_STATE_COMPLETED"},
    }

    def desk(history: ChatContext) -> str | FunctionToolCall:
        calls = [item for item in history.items if item.type == "function_call"]
        if not calls:
            return tool_call("travel", request="Find flights")
        if any(m.text_content == "Any news?" for m in history.messages()):
            if len(calls) == 1:
                return tool_call("travel", request="Check the flight status")
            return "Checking."
        return "Which date?"

    agent = Agent(
        name="desk",
        instructions="Help.",
        tools=[RemoteAgent(peer.url, name="travel").as_tool()],
        llm=FakeLLM(desk),
    )
    delegation = DelegationOptions(routing_model=FakeLLM(clarification_route))
    store = ContextStore()
    if live:
        async with VoiceSession(context=store.bind(), vad=None, delegation=delegation) as voice:
            await voice.start(agent)
            await voice.generate_reply(user_input="Find flights")
            await voice.wait_for_idle()
            peer.events = None
            await voice.generate_reply(user_input="Any news?")
            await until(lambda: len(peer.messages) >= 3, "no fresh request after refusal")
            await voice.wait_for_idle()
    else:
        session = TextSession(agent=agent, delegation=delegation)
        await session.run("Find flights", context=store.bind())
        peer.events = None
        await session.run("Any news?", context=store.bind())

    first, refused, fresh = peer.messages
    assert "taskId" not in first and refused["taskId"] == "booking-42"
    assert "taskId" not in fresh and fresh["contextId"] == "trip"
    assert fresh["messageId"] != refused["messageId"]
    assert fresh["parts"][0] == refused["parts"][0] == {"text": "Check the flight status"}
    items = fresh["parts"][1]["data"]["items"]
    assert [m["content"] for m in items if m["role"] == "user"] == [
        ["Find flights"],
        ["Any news?"],
    ]


@pytest.mark.parametrize("share", [True, False])
async def test_a_refused_answer_cannot_start_a_new_task(peer: Peer, share: bool) -> None:
    peer.events = waiting_task
    peer.follow_up_error = "a follow-up to a terminal task must start a new task"

    def route(history: ChatContext) -> FunctionToolCall:
        proposal = routing_input(history)
        if "proposed_call" in proposal:
            return call_route(proposal, "respond", "booking-42")
        return tool_call("route_input_response", candidates=[0], unclear=False)

    agent = Agent(
        name="desk",
        instructions="Help.",
        tools=[RemoteAgent(peer.url, name="travel", share_transcript=share).as_tool()],
        llm=FakeLLM(
            [
                tool_call("travel", request="Find flights"),
                "Which date?",
                tool_call("travel", request="Friday, please."),
                "I couldn't pass that on.",
            ]
        ),
    )
    session = TextSession(agent=agent, delegation=DelegationOptions(routing_model=FakeLLM(route)))
    store = ContextStore()
    await session.run("Find flights", context=store.bind())
    await session.run("Friday", context=store.bind())
    first, answer = peer.messages
    assert first["metadata"].get(CALLER_RESPONSE) is (False if share else None)
    assert answer["metadata"].get(CALLER_RESPONSE) is (True if share else None)
    assert answer["taskId"] == "booking-42"
    assert answer["parts"][0] == {"text": "Friday"}


async def test_follow_ups_drain_unsent_dialogue_in_order(peer: Peer) -> None:
    peer.events = waiting_task
    lines = ["May 20 to May 25", "Use the smaller gift card first"] + [
        f"Detail {n}" for n in range(19)
    ]
    agent = Agent(
        name="desk",
        instructions="Help.",
        tools=[RemoteAgent(peer.url, name="travel").as_tool()],
        llm=FakeLLM(
            [
                "How can I help?",
                "Where to?",
                tool_call("travel", request="Find flights"),
                "Which date?",
                *(["Okay."] * len(lines)),
                tool_call("travel", request="Continue", task_id="booking-42"),
                "Working.",
                tool_call("travel", request="Update", task_id="booking-42"),
                "Checking.",
                tool_call("travel", request="More", task_id="booking-42"),
                "Done.",
            ]
        ),
    )
    session = TextSession(agent=agent, delegation=DelegationOptions(routing_model=None))
    store = ContextStore()
    for text in ["Unrelated", "Flights", "West Coast", *lines, "Continue", "Update", "More"]:
        await session.run(text, context=store.bind())
    batches = [
        [m["content"][0] for m in request["parts"][1]["data"]["items"]] for request in peer.messages
    ]
    assert batches[0] == ["Unrelated", "How can I help?", "Flights", "Where to?", "West Coast"]
    assert [len(batch) for batch in batches[1:]] == [16, 16, 16]
    assert [word for batch in batches[1:] for word in batch] == [
        "Which date?",
        *(word for line in lines for word in (line, "Okay.")),
        "Continue",
        "Working.",
        "Update",
        "Checking.",
        "More",
    ]


@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])
async def test_a_direct_continuation_preserves_the_open_tasks_transcript(
    a2a_door: Callable[..., AbstractAsyncContextManager[httpx.AsyncClient]],
    inbox: str,
) -> None:
    model = FakeLLM(["Searching."])
    backend = Agent(name="travel", instructions="Help with travel.", llm=model)

    async def handler(ctx: A2ASessionContext) -> InputRequired | RunResult[str]:
        if ctx.message.text_content == "Start":
            return InputRequired("Which dates?")
        if ctx.message.text_content == "Friday":
            return InputRequired("Which airport?")
        return await TextSession(agent=backend).run(ctx.message, context=ctx.store.bind())

    async with a2a_door(handler, inbox=inbox) as door:
        start = send("Start", "review-start", kind="delegation")
        add_transcript(start, ("city", "From Newark"))
        task = (await door.post("/v1", json=start)).json()["result"]["task"]
        target = {"context_id": task["contextId"], "task_id": task["id"]}
        assert task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
        reply = (await door.post("/v1", json=send("Friday", "review-direct", **target))).json()
        assert "result" in reply
        waiting = await get_task(door, task["id"], task["contextId"])
        assert waiting["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
        answer = send("Either airport", "review-resume", kind="delegation", **target)
        assert "result" in (await door.post("/v1", json=answer)).json()

    [request] = model.requests
    assert request.messages()[-1].text_content == "Either airport"
    assert "From Newark" in str(request.to_dict())
