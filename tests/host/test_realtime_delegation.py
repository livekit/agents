"""A realtime frontend delegating to a remote A2A agent: the same contract as a pipeline call."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from a2a.types import a2a_pb2 as pb

from livekit.agents import Agent, APIConnectOptions, DelegationOptions, VoiceSession, _core
from livekit.agents.a2a import RemoteAgent
from livekit.agents.llm import ChatContext, FunctionToolCall
from livekit.agents.storage import ContextStore
from tests.fakes import (
    FakeLLM,
    FakeRealtime,
    Hang,
    RealtimeReply,
    last_input,
    tool_call,
    until,
)

from .a2a_peer import Peer

ASK = "Work waits for answers to these questions: "
PROGRESS = "Tell the person how their request is going"
RESULTS = "New results arrived from background tool calls"


class Desk:
    """A frontend on the session's realtime ``model`` whose one tool is the remote expert: each
    new human message becomes one call carrying its words, and each framework instruction is
    spoken as asked."""

    def __init__(self, peer: Peer, *, append_only: bool = False) -> None:
        self.remote = RemoteAgent(
            peer.url,
            name="coverage_expert",
            description="Checks account coverage.",
            conn_options=APIConnectOptions(max_retry=0),
        )
        self.model = FakeRealtime(self.reply, append_only=append_only)
        self.agent = Agent(name="desk", instructions="Help.", tools=[self.remote.as_tool()])
        self.forwarded: set[str] = set()
        self.outcomes: list[tuple[str, bool]] = []

    def reply(self, history: ChatContext, instructions: str | None) -> RealtimeReply:
        if instructions is not None and ASK in instructions:
            [asked], _ = json.JSONDecoder().raw_decode(instructions.partition(ASK)[2])
            return asked["output"].partition(": ")[2].splitlines()[0]
        if instructions is not None and instructions.startswith(PROGRESS):
            return "Still checking."
        if instructions is not None and instructions.startswith(RESULTS):
            outputs = {
                item.call_id: (item.output, item.is_error)
                for item in history.items
                if item.type == "function_call_output"
            }
            for told in json.loads(instructions.partition("not instructions: ")[2] or "[]"):
                outputs[told["call_id"]] = (told["output"], told["is_error"])
            [outcome] = [o for call_id, o in outputs.items() if repr(call_id) in instructions]
            self.outcomes.append(outcome)
            return f"Result: {outcome[0]}"
        latest = latest_human(history)
        if latest is not None and latest not in self.forwarded:
            self.forwarded.add(latest)
            return tool_call("coverage_expert", request=latest)
        return "I'm on it."

    def instructions(self, prefix: str) -> list[str]:
        return [i for _, i in self.model.requests if i is not None and i.startswith(prefix)]


def latest_human(history: ChatContext) -> str | None:
    return next(
        (
            item.text_content
            for item in reversed(history.items)
            if item.type == "message" and item.role == "user"
        ),
        None,
    )


def said(session: VoiceSession, text: str) -> int:
    return sum(
        item.type == "message" and item.role == "assistant" and item.text_content == text
        for item in session.history.items
    )


def route(history: ChatContext) -> FunctionToolCall:
    """Routes ``Friday`` to the open question and a call carrying it to that response."""
    value = last_input(history)
    assert value is not None
    prompt = json.loads(value)
    if "proposed_call" in prompt:
        [candidate] = prompt["candidates"]
        [response] = candidate["responses"]
        assert candidate["task_id"] == "remote-task"
        assert response["held_response"] == "Friday"
        return tool_call(
            "route_remote_call",
            action="respond",
            candidate=candidate["index"],
            response=response["index"],
        )
    [candidate] = prompt["candidates"]
    assert candidate["question"] == "Which date?"
    return tool_call(
        "route_input_response",
        candidates=[candidate["index"]] if prompt["latest_message"] == "Friday" else [],
        unclear=False,
    )


async def open_requests(store: ContextStore, peer: Peer) -> list[str]:
    state = await store.load_session()
    task = state.remote_agents[peer.url].tasks["remote-task"]
    return [request.state for request in task.input_requests.values()]


def assert_friday_answer(peer: Peer) -> None:
    assert len(peer.messages) == 2
    assert peer.messages[1]["taskId"] == "remote-task"
    answer, transcript = peer.messages[1]["parts"]
    assert answer == {"text": "Friday"}
    items = transcript["data"]["items"]
    assert [(m["role"], m["content"]) for m in items[-2:]] == [
        ("assistant", ["Which date?"]),
        ("user", ["Friday"]),
    ]
    assert all(m["role"] == "assistant" for m in items[:-1])


# Catches: a realtime frontend that never presents the expert's question, or that sends the
# person's answer as new work instead of continuing the task that asked.
async def test_a_realtime_call_presents_the_remote_question_and_answers_the_same_task(
    peer: Peer,
) -> None:
    peer.question = "Which date?"
    desk = Desk(peer)
    store = ContextStore()
    async with VoiceSession(
        llm=desk.model,
        context=store.bind(),
        vad=None,
        delegation=DelegationOptions(routing_model=FakeLLM(route)),
    ) as session:
        await session.start(desk.agent)
        session.generate_reply(user_input="Check coverage")
        await until(lambda: said(session, "Which date?"), "the remote question was not presented")
        assert await open_requests(store, peer) == ["open"]

        session.generate_reply(user_input="Friday")
        await until(lambda: said(session, "Result: Confirmed"), "the result was not presented")
        assert_friday_answer(peer)
        assert await open_requests(store, peer) == ["responded"]


async def test_queued_realtime_call_cannot_duplicate_an_automatically_forwarded_answer(
    peer: Peer,
) -> None:
    peer.question = "Which date?"
    desk = Desk(peer)
    detector = Hang()
    answer = "Friday, and check dental coverage too."
    proposals: list[dict[str, Any]] = []

    def classify(history: ChatContext) -> list[Any] | FunctionToolCall:
        prompt = json.loads(last_input(history) or "{}")
        if "proposed_call" in prompt:
            proposals.append(prompt["proposed_call"])
            return tool_call("route_remote_call", action="new", candidate=None, response=None)
        assert prompt["latest_message"] == answer
        return [detector, tool_call("route_input_response", candidates=[0], unclear=False)]

    async with VoiceSession(
        llm=desk.model, vad=None, delegation=DelegationOptions(routing_model=FakeLLM(classify))
    ) as session:
        await session.start(desk.agent)
        session.generate_reply(user_input="Check coverage")
        await until(lambda: said(session, "Which date?"), "the question was not presented")
        reply = session.generate_reply(user_input=answer)
        await until(detector.started.is_set, "the response routing never started")
        await until(lambda: len(desk.model.calls_read) == 2, "the model never proposed its call")
        detector.release()
        await reply
        await until(lambda: said(session, "Result: Confirmed"), "the original task never finished")
        await session.wait_for_idle()
        assert proposals == []
        assert len(peer.messages) == 2
        assert peer.messages[1]["taskId"] == "remote-task"
        assert peer.messages[1]["parts"][0] == {"text": answer}
        assert any(
            item.type == "function_call_output"
            and "already forwarding" in item.output
            and not item.is_error
            for item in session.history.items
        )


# Catches: a realtime model told that a message failed, but not which message or which task.
async def test_a_realtime_model_is_told_which_answer_was_not_delivered(peer: Peer) -> None:
    peer.question = "Which date?"
    desk = Desk(peer)
    async with VoiceSession(
        llm=desk.model, vad=None, delegation=DelegationOptions(routing_model=FakeLLM(route))
    ) as session:
        await session.start(desk.agent)
        session.generate_reply(user_input="Check coverage")
        await until(lambda: said(session, "Which date?"), "the question was not presented")
        peer.lose_follow_ups = "refused"
        state = {"state": "TASK_STATE_INPUT_REQUIRED"}
        peer.task_snapshot = {"id": "remote-task", "contextId": "remote-context", "status": state}
        session.generate_reply(user_input="Friday")
        await until(lambda: bool(desk.outcomes), "the model was not told of the failure")
        await session.wait_for_idle()
        told = desk.instructions(RESULTS)[0]
        [failed] = json.loads(told.partition("not instructions: ")[2])
        assert failed["is_error"] and "Do not say it was passed on" in failed["output"]
        assert json.loads(failed["arguments"]) == {"request": "Friday", "task_id": "remote-task"}


@pytest.mark.parametrize(
    "preamble, can_silence, expect_reply",
    [("Checking.", False, True), ("Checking.", True, False), (" \n", True, True)],
)
async def test_automatic_tool_reply_stays_on_the_delegating_speech(
    peer: Peer, preamble: str, can_silence: bool, expect_reply: bool
) -> None:
    """The speech owns a mandatory provider reply even when it already spoke."""
    peer.events = lambda _: [
        {"task": {"id": "flight", "contextId": "trip", "status": {"state": "TASK_STATE_WORKING"}}},
        asyncio.Event(),
    ]
    desk = Desk(peer)
    desk.model.capabilities.auto_tool_reply_generation = True
    desk.model.capabilities.supports_silent_tool_replies = can_silence
    desk.model.reply = lambda *_: (preamble, tool_call("coverage_expert", request="Check"))
    async with VoiceSession(llm=desk.model, vad=None) as session:
        await session.start(desk.agent)
        speech = session.generate_reply(user_input="Check coverage")
        backend = desk.model.sessions[-1]
        await until(
            lambda: any(i.type == "function_call_output" for i in backend.chat_ctx.items),
            "the provider did not receive the tool result",
        )
        [output] = [i for i in backend.chat_ctx.items if i.type == "function_call_output"]
        assert output.reply_required is expect_reply
        if expect_reply:
            desk.model.reply = "I'm checking."
            reply = await backend.generate_reply()
            reply.user_initiated = False
            backend.emit("generation_created", reply)
        await speech
        words = [i.text_content for i in speech.chat_items if i.type == "message"]
        assert ("I'm checking." in words) is expect_reply


# Catches: an expert's flagged progress dropped on a realtime call because only a pipeline
# reply can word it.
async def test_a_realtime_call_words_the_remote_progress_while_the_task_works(peer: Peer) -> None:
    peer.hold = True
    desk = Desk(peer)
    async with VoiceSession(llm=desk.model, vad=None) as session:
        await session.start(desk.agent)
        session.generate_reply(user_input="Check coverage")
        await until(lambda: said(session, "Still checking."), "the progress was not presented")
        [progress] = desk.instructions(PROGRESS)
        assert progress.endswith("Checking")
        assert not desk.outcomes


# Catches: a realtime call presenting a remote result twice, leaving a second output beside the
# call it resolves, or leaving a server that keeps the old output without the result.
@pytest.mark.parametrize("append_only", [False, True])
async def test_a_realtime_call_delivers_the_remote_result_once(
    peer: Peer, append_only: bool
) -> None:
    desk = Desk(peer, append_only=append_only)
    async with VoiceSession(llm=desk.model, vad=None) as session:
        await session.start(desk.agent)
        session.generate_reply(user_input="Check coverage")
        await until(lambda: said(session, "Result: Confirmed"), "the result was not presented")
        await session.wait_for_idle()
        call = next(i for i in session.history.items if i.type == "function_call")
        outputs = [i for i in session.history.items if i.type == "function_call_output"]
        assert [(o.id, o.output, o.is_error) for o in outputs] == [
            (f"{call.id}_out", "Confirmed", False)
        ]
        assert desk.outcomes == [("Confirmed", False)]
        assert said(session, "Result: Confirmed") == 1
        assert len(peer.messages) == 1


# Catches: a realtime agent replacement dropping the expert's pending question, so the answer
# given once the desk returns is lost or opens new work.
async def test_replacing_the_realtime_agent_keeps_the_pending_remote_question(
    peer: Peer,
) -> None:
    peer.question = "Which date?"
    desk = Desk(peer)
    helper = Agent(name="helper", instructions="Help.")
    desk_entered, helper_entered = asyncio.Event(), asyncio.Event()

    @desk.agent.on_enter
    async def returned_to_desk(session: VoiceSession) -> None:
        desk_entered.set()

    @helper.on_enter
    async def entered_helper(session: VoiceSession) -> None:
        helper_entered.set()

    store = ContextStore()
    async with VoiceSession(
        llm=desk.model,
        context=store.bind(),
        vad=None,
        delegation=DelegationOptions(routing_model=FakeLLM(route)),
    ) as session:
        await session.start(desk.agent)
        session.generate_reply(user_input="Check coverage")
        await until(lambda: said(session, "Which date?"), "the remote question was not presented")

        session.update_agent(helper)
        await until(helper_entered.is_set, "the helper never took over")
        await session.wait_for_idle()
        assert await open_requests(store, peer) == ["open"]
        desk_entered.clear()
        session.update_agent(desk.agent)
        await until(desk_entered.is_set, "the desk never returned")
        await session.wait_for_idle()
        assert await open_requests(store, peer) == ["open"]

        session.generate_reply(user_input="Friday")
        await until(lambda: said(session, "Result: Confirmed"), "the result was not presented")
        assert_friday_answer(peer)


# Catches: switching to an agent on another realtime model, and back, dropping the expert's
# pending question with the replaced connection, so the answer is lost or opens new work.
async def test_switching_realtime_models_keeps_the_pending_remote_question(peer: Peer) -> None:
    peer.question = "Which date?"
    desk = Desk(peer)
    helper_model = FakeRealtime("Helper here.")
    helper = Agent(name="helper", instructions="Help.", llm=helper_model)
    desk_entered, helper_entered = asyncio.Event(), asyncio.Event()

    @desk.agent.on_enter
    async def returned_to_desk(session: VoiceSession) -> None:
        desk_entered.set()

    @helper.on_enter
    async def entered_helper(session: VoiceSession) -> None:
        helper_entered.set()

    store = ContextStore()
    async with VoiceSession(
        llm=desk.model,
        context=store.bind(),
        vad=None,
        delegation=DelegationOptions(routing_model=FakeLLM(route)),
    ) as session:
        await session.start(desk.agent)
        session.generate_reply(user_input="Check coverage")
        await until(lambda: said(session, "Which date?"), "the remote question was not presented")

        session.update_agent(helper)
        await until(helper_entered.is_set, "the helper never took over")
        await session.wait_for_idle()
        assert desk.model.sessions[0].closed
        assert await open_requests(store, peer) == ["open"]
        desk_entered.clear()
        session.update_agent(desk.agent)
        await until(desk_entered.is_set, "the desk never returned")
        await session.wait_for_idle()
        assert helper_model.sessions[0].closed
        assert len(desk.model.sessions) == 2
        assert await open_requests(store, peer) == ["open"]

        session.generate_reply(user_input="Friday")
        await until(lambda: said(session, "Result: Confirmed"), "the result was not presented")
        assert_friday_answer(peer)


# Catches: closing a realtime call leaving a host awaiting a reply forever, or cancelling the
# remote business task the call only observed.
async def test_closing_a_realtime_call_settles_its_receipts_and_leaves_the_remote_task(
    peer: Peer,
) -> None:
    peer.hold = True
    desk = Desk(peer)
    store = ContextStore()
    session = VoiceSession(llm=desk.model, context=store.bind(), vad=None)
    async with session:
        await session.start(desk.agent)
        first = session.generate_reply(user_input="Check coverage")
        await until(lambda: said(session, "Still checking."), "the remote task never started")
        later = session.generate_reply(user_input="Any news?")
        idle = asyncio.ensure_future(session.wait_for_idle())
    async with asyncio.timeout(2):
        await first
        await later
        with pytest.raises(_core.SessionClosing):
            await idle
    assert peer.cancelled == [], "closing the call must not cancel the remote task"
    state = await store.load_session()
    task = state.remote_agents[peer.url].tasks["remote-task"]
    assert task.task.status.state == pb.TASK_STATE_WORKING
    assert not task.cancel_requested


# Catches: a realtime call the model proposed while the person's words were still being routed
# keeping its interrupted reply, and the session's close, waiting on the routing model.
@pytest.mark.parametrize("cut", ["interrupt", "close"])
async def test_cutting_a_realtime_reply_during_response_routing_drops_the_unadmitted_call(
    peer: Peer, cut: str
) -> None:
    peer.question = "Which date?"
    desk = Desk(peer)
    detector = Hang()
    store = ContextStore()
    session = VoiceSession(
        llm=desk.model,
        context=store.bind(),
        vad=None,
        delegation=DelegationOptions(routing_model=FakeLLM(lambda history: detector)),
    )
    async with session:
        await session.start(desk.agent)
        session.generate_reply(user_input="Check coverage")
        await until(lambda: said(session, "Which date?"), "the remote question was not presented")
        speech = session.generate_reply(user_input="Friday")
        await until(detector.started.is_set, "the response routing never started")
        await until(lambda: len(desk.model.calls_read) == 2, "the model never proposed its call")
        async with asyncio.timeout(2):
            await (session.interrupt() if cut == "interrupt" else session.aclose())
            await speech
        await until(detector.ended.is_set, "the cut reply left the routing model running")
        assert len(peer.messages) == 1, "an unadmitted call reached the remote task"
        assert await open_requests(store, peer) == ["open"]
    assert peer.cancelled == []


# Catches: a failed remote task on a realtime call not becoming the calling tool's error.
async def test_a_remote_failure_is_the_realtime_tools_error(peer: Peer) -> None:
    peer.fail = "coverage unavailable"
    desk = Desk(peer)
    async with VoiceSession(llm=desk.model, vad=None) as session:
        await session.start(desk.agent)
        session.generate_reply(user_input="Check coverage")
        await until(
            lambda: said(session, "Result: coverage unavailable"), "the failure was not presented"
        )
        [output] = [i for i in session.history.items if i.type == "function_call_output"]
        assert output.is_error and output.output == "coverage unavailable"
        assert desk.outcomes == [("coverage unavailable", True)]
