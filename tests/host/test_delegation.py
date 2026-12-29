"""Agents that delegate: a child agent called as a tool during a call, and a remote A2A agent
called as a tool."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from livekit.agents import (
    Agent,
    AgentServer,
    APIConnectOptions,
    Completed,
    DelegationOptions,
    InputRequired,
    RunContext,
    TextSession,
    VoiceSession,
    VoiceTask,
)
from livekit.agents.a2a import (  # type: ignore[attr-defined]  # public through `__all__ +=`, which mypy does not follow
    A2ASessionContext,
    DataPart,
    Message,
    RemoteAgent,
    TextPart,
)
from livekit.agents.llm import ChatContext, ChatMessage, FunctionToolCall
from livekit.agents.storage import ContextStore
from tests.fakes import (
    FakeAudioInput,
    FakeLLM,
    FakeSTT,
    FakeVAD,
    Hang,
    last_input,
    tool_call,
    until,
)

from .a2a_door import message_send
from .a2a_peer import URI, Peer
from .conftest import A2AHandler


class Booking(BaseModel):
    reference: str


class Request(BaseModel):
    nights: int


def _results(session: VoiceSession) -> list[object]:
    """The JSON tool results on the call, past the in-progress updates."""
    outputs = [i.output for i in session.history.items if i.type == "function_call_output"]
    return [json.loads(o) for o in outputs if o.startswith("{")]


def _routing_prompt(history: ChatContext) -> dict[str, Any]:
    message = history.items[-1]
    assert message.type == "message" and message.text_content is not None
    return dict(json.loads(message.text_content))


# Catches: a child agent's accepted output lost on a call, or not handed back as the tool result.
async def test_on_a_call_a_child_agents_typed_result_reaches_the_call() -> None:
    child = Agent(
        name="booking",
        instructions="Book the room.",
        output_type=Booking,
        llm=FakeLLM([tool_call("final_result", reference="B-9")]),
    )
    desk = Agent(instructions="Delegate.", name="desk", tools=[child.as_tool(parameters=Request)])
    delegate = tool_call("booking", nights=3)
    model = FakeLLM(lambda ctx: delegate if last_input(ctx) == "Three nights" else "Okay.")
    async with VoiceSession(
        llm=model, vad=None, turn_handling={"turn_detection": "manual"}
    ) as session:
        await session.start(desk)
        await session.generate_reply(user_input="Three nights")
        await until(lambda: _results(session), "the child's result never reached the call")

        assert _results(session) == [{"reference": "B-9"}]


async def test_reused_provider_call_ids_do_not_resolve_a_later_child_with_the_earlier_output() -> (
    None
):
    child = Agent(
        name="booking",
        instructions="Book.",
        output_type=Booking,
        llm=FakeLLM(
            [
                tool_call("final_result", reference="B-1"),
                tool_call("final_result", reference="B-2"),
            ]
        ),
    )
    desk = Agent(
        name="desk",
        instructions="Help.",
        tools=[child.as_tool(parameters=Request)],
        llm=FakeLLM(
            [
                tool_call("booking", nights=1, call_id="reused"),
                "First booked.",
                tool_call("booking", nights=2, call_id="reused"),
                "Second booked.",
            ]
        ),
    )
    store = ContextStore()
    first = await desk.run("One night", context=store.bind())
    second = await desk.run("Two nights", context=store.bind())
    assert first.output == "First booked." and second.output == "Second booked."
    saved = await store.load_session()
    assert saved.root_agent is not None
    outputs = [
        item
        for item in saved.root_agent.chat_ctx.items
        if item.type == "function_call_output" and item.call_id == "reused"
    ]
    assert [json.loads(output.output) for output in outputs] == [
        {"reference": "B-1"},
        {"reference": "B-2"},
    ]
    assert outputs[0].id != outputs[1].id


# Catches: a side question resuming the child instead of waiting for its recognized response.
async def test_a_voice_child_waits_through_a_side_question_then_receives_the_recognized_response() -> (
    None
):
    child_model = FakeLLM([tool_call("ask_date"), tool_call("final_result", reference="B-6")])
    child = Agent(
        name="booking",
        instructions="Book the room.",
        output_type=Booking,
        llm=child_model,
    )

    @child.tool
    async def ask_date(ctx: RunContext) -> InputRequired:
        """Ask for the date."""
        return InputRequired("For which date?", verbatim=True)

    desk = Agent(instructions="Delegate.", name="desk", tools=[child.as_tool(parameters=Request)])
    delegate = tool_call("booking", nights=1)

    def frontend(history: ChatContext) -> str | FunctionToolCall:
        human = next(
            item.text_content
            for item in reversed(history.items)
            if item.type == "message" and item.role == "user"
        )
        if human == "One night" and not any(
            item.type == "function_call" and item.name == "booking" for item in history.items
        ):
            return delegate
        if human == "Why do you need the date?":
            return "To check the room's availability."
        return "Okay."

    def route(history: ChatContext) -> FunctionToolCall:
        prompt = _routing_prompt(history)
        assert prompt["latest_message"] in ("Why do you need the date?", "Friday")
        [candidate] = prompt["candidates"]
        assert candidate["question"] == "For which date?"
        return tool_call(
            "route_input_response",
            candidates=[candidate["index"]] if prompt["latest_message"] == "Friday" else [],
            unclear=False,
        )

    store = ContextStore()
    session = VoiceSession(
        context=store.bind(),
        delegation=DelegationOptions(routing_model=FakeLLM(route)),
        vad=FakeVAD(),
        stt=FakeSTT(["One night", "Why do you need the date?", "Friday"]),
        llm=FakeLLM(frontend),
        turn_handling={"turn_detection": None, "endpointing": {"min_delay": 0.1}},
        aec_warmup_duration=None,
    )
    microphone = FakeAudioInput()
    session.input.audio = microphone
    async with session:
        await session.start(desk)
        microphone.speak(0.4)
        await until(
            lambda: any(
                i.type == "message"
                and i.role == "assistant"
                and i.text_content == "For which date?"
                for i in session.history.items
            ),
            "the child's question was never asked",
        )
        microphone.speak(0.4)
        await until(
            lambda: any(
                item.type == "message"
                and item.role == "assistant"
                and item.text_content == "To check the room's availability."
                for item in session.history.items
            ),
            "the frontend did not answer the side question",
        )
        saved = await store.load_session()
        assert saved.current_agent is not None
        assert [request.state for request in saved.current_agent.input_requests.values()] == [
            "open"
        ]
        assert len(child_model.requests) == 1
        assert not _results(session)

        microphone.speak(0.4)
        await until(lambda: _results(session), "the child's result never reached the call")

        assert _results(session) == [{"reference": "B-6"}]
    answer = next(
        item
        for item in reversed(child_model.requests[1].items)
        if item.type == "message" and item.role == "user"
    )
    assert answer.text_content == "Friday"


# Catches: a failed remote task crashing the run instead of being the tool's error outcome.
async def test_a_remote_agents_failure_is_the_calling_tools_outcome(peer: Peer) -> None:
    peer.fail = "coverage unavailable"
    remote = RemoteAgent(
        peer.url,
        name="coverage_expert",
        description="Checks account coverage.",
        conn_options=APIConnectOptions(max_retry=0),
    )
    agent = Agent(
        instructions="Ask coverage_expert.",
        tools=[remote.as_tool()],
        llm=FakeLLM([tool_call("coverage_expert", request="Check"), "Coverage is down."]),
    )

    result = await agent.run("Check")

    assert result.status == "completed" and result.output == "Coverage is down."
    output = next(i for i in result.new_messages() if i.type == "function_call_output")
    assert output.is_error and output.output == "coverage unavailable"


def _turns_parts(sent: Any) -> list[Any]:
    return [p for p in sent["parts"] if p.get("metadata", {}).get(URI + "/kind") == "caller_turns"]


# Catches: the backend acting on the frontend model's summary with no record of what the
# caller actually said, or the summary itself being rewritten.
async def test_a_new_request_carries_the_callers_last_turns_beside_the_models_summary(
    peer: Peer,
) -> None:
    remote = RemoteAgent(
        peer.url,
        name="coverage_expert",
        description="Checks account coverage.",
        conn_options=APIConnectOptions(max_retry=0),
        caller_turns=2,
    )
    agent = Agent(
        instructions="Ask coverage_expert.",
        tools=[remote.as_tool()],
        llm=FakeLLM([tool_call("coverage_expert", request="Check Jon Smith's visit."), "Done."]),
    )
    history = [
        ChatMessage(role="user", content=["Hi."]),
        ChatMessage(role="assistant", content=["Hello, who am I speaking with?"]),
        ChatMessage(role="user", content=["Jon, J-O-N, Smyth with a Y."]),
    ]

    await agent.run("Is my visit on the 14th covered?", message_history=history)

    [sent] = peer.messages
    assert sent["parts"][0] == {"text": "Check Jon Smith's visit."}
    assert _turns_parts(sent) == [
        {
            "data": {
                "caller_turns": ["Jon, J-O-N, Smyth with a Y.", "Is my visit on the 14th covered?"]
            },
            "metadata": {URI + "/kind": "caller_turns"},
        }
    ]
    received = Message(
        parts=[DataPart(data=p["data"], metadata=p["metadata"]) for p in sent["parts"][1:]]
    )
    assert received.caller_turns == [
        "Jon, J-O-N, Smyth with a Y.",
        "Is my visit on the 14th covered?",
    ]


# Catches: an endpoint dropping the attached turns, or losing them from its model's view.
async def test_an_endpoint_reads_the_callers_turns_and_its_model_sees_them(
    a2a_door: Callable[[A2AHandler], AbstractAsyncContextManager[httpx.AsyncClient]],
) -> None:
    seen: list[tuple[list[str] | None, list[str]]] = []

    async def handler(ctx: A2ASessionContext) -> str:
        seen.append((ctx.caller_turns, [c for c in ctx.message.content if isinstance(c, str)]))
        return "ok"

    body = message_send("Check Jon Smith's visit.")
    turns = {"caller_turns": ["Jon, J-O-N, Smyth with a Y."]}
    part = {"data": turns, "metadata": {URI + "/kind": "caller_turns"}}
    body["params"]["message"]["parts"].append(part)  # type: ignore[index]
    async with a2a_door(handler) as door:
        response = await door.post("/v1", json=body)
        assert response.status_code == 200

    assert seen == [
        (
            ["Jon, J-O-N, Smyth with a Y."],
            ["Check Jon Smith's visit.", json.dumps(turns, separators=(",", ":"))],
        )
    ]


async def test_caller_turns_are_off_unless_asked_for(peer: Peer) -> None:
    remote = RemoteAgent(peer.url, name="coverage_expert", description="Checks account coverage.")
    agent = Agent(
        instructions="Ask coverage_expert.",
        tools=[remote.as_tool()],
        llm=FakeLLM([tool_call("coverage_expert", request="Check"), "Done."]),
    )

    await agent.run("Is my visit covered?")

    [sent] = peer.messages
    assert _turns_parts(sent) == []
    assert Message(parts=[TextPart(text="Check")]).caller_turns is None
    with pytest.raises(ValueError, match="caller_turns"):
        RemoteAgent(peer.url, name="x", description="y", caller_turns=-1)


@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize("change_agent", [None, "no-tool", "different-credentials"])
async def test_a_voice_side_question_leaves_the_remote_input_open_until_the_person_answers(
    peer: Peer,
    bound: bool,
    change_agent: str | None,
) -> None:
    peer.question = "Which date?"
    remote = RemoteAgent(
        peer.url,
        name="coverage_expert",
        description="Checks account coverage.",
        conn_options=APIConnectOptions(max_retry=0),
    )

    def frontend(history: ChatContext) -> str | FunctionToolCall:
        latest = next(
            (
                item.text_content
                for item in reversed(history.items)
                if item.type == "message" and item.role == "user"
            ),
            None,
        )
        if latest == "Why do you need the date?":
            return "To check which coverage applies."
        if any(
            item.type == "function_call_output" and "Confirmed" in item.output
            for item in history.items
        ):
            return "Confirmed."
        if latest == "Friday":
            # After a handoff the desk makes no further call. Otherwise deliberately
            # repeat the answer to check that it reaches the original task only once.
            if not change_agent and (
                sum(
                    item.type == "function_call" and "Friday" in item.arguments
                    for item in history.items
                )
                < 2
            ):
                return tool_call("coverage_expert", request="Friday, please.")
            return "I'll pass that on."
        if any(
            item.type == "function_call_output" and "Which date?" in item.output
            for item in history.items
        ):
            return "Which date?"
        if any(item.type == "function_call" for item in history.items):
            return "I'm checking."
        return tool_call("coverage_expert", request="Check coverage")

    store = ContextStore()
    agent = Agent(
        name="desk", instructions="Help.", tools=[remote.as_tool()], llm=FakeLLM(frontend)
    )
    root_entered = asyncio.Event()

    @agent.on_enter
    async def entered_root(session: VoiceSession) -> None:
        root_entered.set()

    def said(session: VoiceSession, text: str) -> bool:
        return any(
            item.type == "message" and item.role == "assistant" and item.text_content == text
            for item in session.history.items
        )

    def route(history: ChatContext) -> FunctionToolCall:
        prompt = _routing_prompt(history)
        if "proposed_call" in prompt:
            assert prompt["proposed_call"] == {"request": "Friday, please."}
            assert prompt["selected_task"] is None
            [candidate] = prompt["candidates"]
            assert candidate["task_id"] == "remote-task"
            [response] = candidate["responses"]
            assert response["question"] == "Which date?"
            assert response["held_response"] == "Friday"
            return tool_call(
                "route_remote_call",
                action="respond",
                candidate=candidate["index"],
                response=response["index"],
            )
        assert prompt["latest_message"] in ("Why do you need the date?", "Friday", "Are you there?")
        [candidate] = prompt["candidates"]
        assert candidate["question"] == "Which date?"
        return tool_call(
            "route_input_response",
            candidates=[candidate["index"]] if prompt["latest_message"] == "Friday" else [],
            unclear=False,
        )

    microphone = FakeAudioInput()
    async with VoiceSession(
        context=store.bind() if bound else None,
        delegation=DelegationOptions(routing_model=FakeLLM(route)),
        vad=FakeVAD(),
        stt=FakeSTT(["Check coverage", "Why do you need the date?", "Friday"]),
        turn_handling={"turn_detection": None, "endpointing": {"min_delay": 0.1}},
        aec_warmup_duration=None,
    ) as session:
        session.input.audio = microphone
        await session.start(agent)
        microphone.speak(0.4)
        await until(lambda: said(session, "Which date?"), "the remote question was not presented")

        microphone.speak(0.4)
        await until(
            lambda: said(session, "To check which coverage applies."),
            "the frontend did not answer the side question",
        )
        assert len(peer.messages) == 1, "a side question must not answer the remote task"
        if bound:
            state = await store.load_session()
            task = state.remote_agents[peer.url].tasks["remote-task"]
            assert [request.state for request in task.input_requests.values()] == ["open"]

        if change_agent:
            helper_entered = asyncio.Event()
            other = RemoteAgent(
                peer.url, name="other_desk", description="Checks coverage.", token="other"
            )
            helper = Agent(
                name="helper",
                instructions="Help.",
                tools=[other.as_tool()] if change_agent == "different-credentials" else [],
                llm=FakeLLM(["I'll keep that for the travel desk.", "Yes, I'm here."]),
            )

            @helper.on_enter
            async def entered_helper(session: VoiceSession) -> None:
                helper_entered.set()

            root_entered.clear()
            session.update_agent(helper)
            await until(helper_entered.is_set, "the helper never took over")

        microphone.speak(0.4)
        if change_agent:
            await until(
                lambda: said(session, "I'll keep that for the travel desk."),
                "the current agent did not handle the whole response",
            )
            await session.generate_reply(user_input="Are you there?")
            await session.wait_for_idle()
            assert len(peer.messages) == 1, "a response cannot dispatch through an ineligible agent"
            if bound:
                state = await store.load_session()
                task = state.remote_agents[peer.url].tasks["remote-task"]
                assert [request.state for request in task.input_requests.values()] == ["responding"]
            session.update_agent(agent)
            await until(root_entered.is_set, "the eligible agent never returned")
        await until(lambda: said(session, "Confirmed."), "the remote result was not presented")
        assert (
            sum(
                item.type == "message"
                and item.role == "assistant"
                and item.text_content == "Which date?"
                for item in session.history.items
            )
            == 1
        )
        assert len(peer.messages) == 2
        assert peer.messages[1]["taskId"] == "remote-task"
        assert peer.messages[1]["parts"] == [{"text": "Friday"}]


async def test_interrupting_voice_input_routing_keeps_the_remote_request_open(peer: Peer) -> None:
    peer.question = "Which date?"
    detector = Hang()

    def reply(history: ChatContext) -> str | FunctionToolCall:
        if any(
            item.type == "function_call_output" and "Which date?" in item.output
            for item in history.items
        ):
            return "Which date?"
        if any(item.type == "function_call" for item in history.items):
            return "I'm checking."
        return tool_call("travel", request="Book a flight")

    frontend = FakeLLM(reply)

    def route(history: ChatContext) -> Hang:
        prompt = _routing_prompt(history)
        assert "proposed_call" not in prompt
        assert prompt["latest_message"] == "Friday"
        [candidate] = prompt["candidates"]
        assert candidate["question"] == "Which date?"
        return detector

    agent = Agent(
        name="desk",
        instructions="Help.",
        llm=frontend,
        tools=[RemoteAgent(peer.url, name="travel").as_tool()],
    )
    store = ContextStore()
    async with VoiceSession(
        context=store.bind(),
        vad=None,
        delegation=DelegationOptions(routing_model=FakeLLM(route)),
    ) as session:
        await session.start(agent)
        session.generate_reply(user_input="Book a flight")
        await until(
            lambda: any(
                item.type == "message"
                and item.role == "assistant"
                and item.text_content == "Which date?"
                for item in session.history.items
            ),
            "the question was not presented",
        )
        requests_before_response = len(frontend.requests)
        speech = session.generate_reply(user_input="Friday")
        await until(detector.started.is_set, "the input detector never started")
        await session.interrupt()
        await speech
        await until(detector.ended.is_set, "interruption left the detector stream open")
        assert len(frontend.requests) == requests_before_response, (
            "a canceled detector must not start a frontend reply"
        )
        assert len(peer.messages) == 1, "the canceled verdict cannot authorize remote delivery"
        state = await store.load_session()
        task = state.remote_agents[peer.url].tasks["remote-task"]
        assert [request.state for request in task.input_requests.values()] == ["open"]


async def test_a_voice_task_keeps_its_answer_out_of_an_earlier_remote_question(peer: Peer) -> None:
    """A foreground collector owns the person's answer, even when an expert also needs a date."""
    peer.question = "Which date?"
    collector = Agent(
        name="callback",
        instructions="Collect a callback date.",
        output_type=str,
        llm=FakeLLM(["When should I call you?", tool_call("finish", date="Friday")]),
    )

    @collector.tool
    async def finish(ctx: RunContext, date: str) -> Completed[str]:
        """Complete the callback arrangement."""
        return Completed(date)

    def frontend(history: ChatContext) -> str | FunctionToolCall:
        human = next(
            item.text_content
            for item in reversed(history.items)
            if item.type == "message" and item.role == "user"
        )
        if any(
            item.type == "function_call_output"
            and item.name == "arrange_callback"
            and "Friday" in item.output
            for item in history.items
        ):
            return "I'll call on Friday."
        if human == "Call me":
            return tool_call("arrange_callback")
        if any(
            item.type == "function_call_output" and "Which date?" in item.output
            for item in history.items
        ):
            return "Which date?"
        if any(item.type == "function_call" for item in history.items):
            return "I'm checking."
        return tool_call("travel", request="Book a flight")

    agent = Agent(
        name="desk",
        instructions="Help.",
        llm=FakeLLM(frontend),
        tools=[RemoteAgent(peer.url, name="travel").as_tool()],
    )

    @agent.tool
    async def arrange_callback(ctx: RunContext) -> str:
        """Collect a convenient callback date."""
        return await VoiceTask(agent=collector).run()

    store = ContextStore()

    def route(history: ChatContext) -> FunctionToolCall:
        prompt = _routing_prompt(history)
        assert "proposed_call" not in prompt
        assert prompt["latest_message"] == "Call me"
        [candidate] = prompt["candidates"]
        assert candidate["question"] == "Which date?"
        return tool_call("route_input_response", candidates=[], unclear=False)

    routing = FakeLLM(route)
    async with VoiceSession(
        context=store.bind(), vad=None, delegation=DelegationOptions(routing_model=routing)
    ) as session:
        await session.start(agent)

        def said(text: str) -> bool:
            return any(
                item.type == "message" and item.role == "assistant" and item.text_content == text
                for item in session.history.items
            )

        session.generate_reply(user_input="Book a flight")
        await until(lambda: said("Which date?"), "the remote question was not presented")
        callback = session.generate_reply(user_input="Call me")
        await until(lambda: said("When should I call you?"), "the collector did not take the floor")
        await session.generate_reply(user_input="Friday")
        await callback
        await until(lambda: said("I'll call on Friday."), "the collector's output was lost")
        state = await store.load_session()
        task = state.remote_agents[peer.url].tasks["remote-task"]
        assert [request.state for request in task.input_requests.values()] == ["open"]
        assert len(peer.messages) == 1, "the callback answer also reached the unrelated remote task"
        assert len(routing.requests) == 1, "a VoiceTask's answer must stay with that collector"


def test_a_job_process_delegates_to_endpoints_its_worker_named_after_the_import(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A spawned job process imports the app, and builds its server, before the worker's
    environment reaches it."""
    for name in ("LIVEKIT_URL", "LIVEKIT_WORKER_TOKEN", "LIVEKIT_AGENT_ENDPOINTS_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LIVEKIT_AGENT_THREADS_DIR", str(tmp_path))
    server = AgentServer(agent_name="frontdesk")

    @server.a2a_session(endpoint="backend", description="Looks things up.")
    async def backend(ctx: A2ASessionContext) -> None: ...

    monkeypatch.setenv("LIVEKIT_AGENT_ENDPOINTS_URL", "http://127.0.0.1:9/agents/frontdesk/_")
    assert backend.delegation_url() == "http://127.0.0.1:9/agents/frontdesk/_/backend"


class Visit(BaseModel):
    name: str


# Catches: a local child's task, the parent model's tool arguments stored as a user message,
# reaching the backend as the caller's own words and displacing the person's latest turn.
@pytest.mark.parametrize("surface", ["text", "run"])
async def test_a_local_childs_task_is_not_a_caller_turn(peer: Peer, surface: str) -> None:
    remote = RemoteAgent(
        peer.url,
        name="coverage_expert",
        description="Checks account coverage.",
        conn_options=APIConnectOptions(max_retry=0),
        caller_turns=1,
    )
    child = Agent(
        name="verifier",
        instructions="Ask coverage_expert.",
        output_type=str,
        tools=[remote.as_tool()],
        llm=FakeLLM([tool_call("coverage_expert", request="Check John's visit."), "Covered."]),
    )
    parent = Agent(
        name="desk",
        instructions="Delegate to verifier.",
        tools=[child.as_tool(tool_name="verifier", parameters=Visit, chat_history="fork")],
        llm=FakeLLM([tool_call("verifier", name="John"), "It's covered."]),
    )

    if surface == "text":
        await TextSession(agent=parent).run("Jon, J-O-N.")
    else:
        await parent.run("Jon, J-O-N.")

    [sent] = peer.messages
    assert sent["parts"][0] == {"text": "Check John's visit."}
    assert [p["data"] for p in _turns_parts(sent)] == [{"caller_turns": ["Jon, J-O-N."]}]
