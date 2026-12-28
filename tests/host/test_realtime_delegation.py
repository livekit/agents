"""A realtime frontend delegating to a remote A2A agent: the same contract as a pipeline call."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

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

ASK = "Ask the person this, in your own words, as your whole reply, and add nothing else: "
READ_BACK = (
    "Read this confirmation back to the person in your own voice, "
    "keeping every detail intact, and ask them to confirm: "
)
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
        if instructions is not None and instructions.startswith(ASK):
            return instructions.removeprefix(ASK)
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
        assert len(peer.messages) == 2
        assert peer.messages[1]["taskId"] == "remote-task"
        assert peer.messages[1]["parts"] == [{"text": "Friday"}]
        assert await open_requests(store, peer) == ["responded"]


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
        assert len(peer.messages) == 2
        assert peer.messages[1]["taskId"] == "remote-task"
        assert peer.messages[1]["parts"] == [{"text": "Friday"}]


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
        assert len(peer.messages) == 2
        assert peer.messages[1]["taskId"] == "remote-task"
        assert peer.messages[1]["parts"] == [{"text": "Friday"}]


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


# Catches: `needs_approval` refusing on a realtime session with no TTS, or skipping exact TTS
# when a TTS provider is configured.
async def test_a_realtime_call_presents_needs_approval_without_tts() -> None:
    booked: list[str] = []

    def read_back(slot: str) -> str:
        return f"Please confirm: book {slot}. Yes or no?"

    def reply(history: ChatContext, instructions: str | None) -> RealtimeReply:
        if instructions is not None and instructions.startswith(READ_BACK):
            return instructions.removeprefix(READ_BACK)
        if any(i.type == "function_call_output" and i.output == "booked" for i in history.items):
            return "Booked."
        return tool_call("book", slot="Friday at 9")

    def approve(history: ChatContext) -> FunctionToolCall:
        prompt = json.loads(last_input(history) or "{}")
        [candidate] = prompt["candidates"]
        return tool_call(
            "route_input_response",
            candidates=[candidate["index"]] if prompt["latest_message"] == "Yes" else [],
            unclear=False,
        )

    agent = Agent(name="desk", instructions="Help.")

    @agent.tool(needs_approval=read_back)
    async def book(slot: str) -> str:
        """Book the slot."""
        booked.append(slot)
        return "booked"

    store = ContextStore()
    async with VoiceSession(
        llm=FakeRealtime(reply),
        context=store.bind(),
        vad=None,
        delegation=DelegationOptions(routing_model=FakeLLM(approve)),
    ) as session:
        await session.start(agent)
        session.generate_reply(user_input="Book Friday at 9.")
        await until(
            lambda: said(session, "Please confirm: book Friday at 9. Yes or no?"),
            "the approval read-back was not spoken by the realtime model",
        )
        await session.wait_for_idle()
        assert booked == []

        session.generate_reply(user_input="Yes")
        await until(lambda: said(session, "Booked."), "the approved booking did not run")
        assert booked == ["Friday at 9"]


async def test_a_realtime_call_with_tts_speaks_needs_approval_verbatim() -> None:
    from tests.fakes import FakeAudioOutput, FakeTTS

    booked: list[str] = []
    prompt_text = "Please confirm: book Friday at 9. Yes or no?"

    def read_back(slot: str) -> str:
        return prompt_text

    def reply(history: ChatContext, instructions: str | None) -> RealtimeReply:
        assert instructions is None or not instructions.startswith(READ_BACK)
        return tool_call("book", slot="Friday at 9")

    agent = Agent(name="desk", instructions="Help.")

    @agent.tool(needs_approval=read_back)
    async def book(slot: str) -> str:
        """Book the slot."""
        booked.append(slot)
        return "booked"

    tts = FakeTTS(streaming=False)
    async with VoiceSession(
        llm=FakeRealtime(reply), tts=tts, context=ContextStore().bind(), vad=None
    ) as session:
        session.output.audio = FakeAudioOutput()
        await session.start(agent)
        session.generate_reply(user_input="Book Friday at 9.")
        await until(
            lambda: said(session, prompt_text),
            "the approval read-back was not spoken verbatim via TTS",
        )
        await session.wait_for_idle()
        assert " ".join(tts.texts) == prompt_text
        assert booked == []


# Catches: a remote A2A backend's `needs_approval` read-back stalling on a realtime frontend
# without TTS because the approval marker did not cross A2A metadata.
async def test_a_realtime_call_presents_remote_needs_approval_without_tts(
    tmp_path: Path,
) -> None:
    from livekit.agents import AgentServer, TextSession
    from livekit.agents.a2a import A2ASessionContext
    from livekit.agents.storage import SQLiteStorage
    from tests.e2e.resources import serving

    booked: list[str] = []
    prompt_text = "Please confirm: book Friday at 9 for patient@example.com. Yes or no?"

    def read_back(slot: str) -> str:
        return prompt_text

    backend_model = FakeLLM(
        [
            tool_call("book", slot="Friday at 9"),
            tool_call("book", slot="Friday at 9"),
            "Booked.",
        ]
    )
    backend = Agent(name="back_office", instructions="Book.", llm=backend_model)

    @backend.tool(needs_approval=read_back)
    async def book(slot: str) -> str:
        """Book the slot."""
        booked.append(slot)
        return "booked"

    def route(history: ChatContext) -> FunctionToolCall:
        prompt = json.loads(last_input(history) or "{}")
        [candidate] = prompt["candidates"]
        if "proposed_call" in prompt:
            [response] = candidate["responses"]
            return tool_call(
                "route_remote_call",
                action="respond",
                candidate=candidate["index"],
                response=response["index"],
            )
        return tool_call("route_input_response", candidates=[candidate["index"]], unclear=False)

    server = AgentServer(agent_name="clinic", storage=SQLiteStorage(directory=tmp_path))

    @server.a2a_session(endpoint="backend", description="Books appointments.")
    async def handle(ctx: A2ASessionContext) -> object:
        return await TextSession(
            agent=backend, delegation=DelegationOptions(routing_model=FakeLLM(route))
        ).run(ctx.message, context=ctx.store.bind())

    forwarded: set[str] = set()

    def frontend_reply(history: ChatContext, instructions: str | None) -> RealtimeReply:
        if instructions is not None and instructions.startswith(READ_BACK):
            return instructions.removeprefix(READ_BACK)
        if instructions is not None and "Booked." in instructions:
            return "Booked."
        latest = latest_human(history)
        if latest is not None and latest not in forwarded:
            forwarded.add(latest)
            return tool_call("backend", request=latest)
        return "Checking."

    async with serving(server) as base_url:
        remote = RemoteAgent(
            f"{base_url}/backend",
            name="backend",
            description="Books appointments.",
            conn_options=APIConnectOptions(max_retry=0),
        )
        frontend = Agent(name="front_desk", instructions="Help.", tools=[remote.as_tool()])
        async with VoiceSession(
            llm=FakeRealtime(frontend_reply),
            context=ContextStore().bind(),
            vad=None,
            delegation=DelegationOptions(routing_model=FakeLLM(route)),
        ) as session:
            await session.start(frontend)
            session.generate_reply(user_input="Book Friday at 9.")
            await until(
                lambda: said(session, prompt_text),
                "the remote approval read-back was not spoken by the realtime model",
            )
            await session.wait_for_idle()
            assert booked == []

            session.generate_reply(user_input="Yes")
            await until(
                lambda: said(session, "Booked."),
                "the remote approval never completed after yes",
            )
            assert booked == ["Friday at 9"]
