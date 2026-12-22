from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable, Callable, Mapping
from typing import Any

import pytest

from livekit.agents import (
    Agent,
    AgentSession,
    ConversationItemAddedEvent,
    FunctionToolsExecutedEvent,
    ModelSettings,
    RunContext,
    function_tool,
    llm,
)
from livekit.agents.beta import (
    BlockResponse,
    DecisionGuardrail,
    GuardrailDecisionEvent,
    SteerResponse,
)
from livekit.agents.llm import FunctionToolCall, decisions
from livekit.agents.llm.decisions import DecisionResponse, ProbabilityResult
from livekit.agents.types import APIConnectOptions, FlushSentinel
from livekit.agents.voice import SpeechHandle
from livekit.agents.voice.tool_executor import UPDATE_TEMPLATE

from .fake_io import FakeAudioOutput
from .fake_session import FakeActions, create_session, run_session
from .fake_tts import FakeTTS

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]

SESSION_TIMEOUT = 60.0


class KeywordModel(decisions.DecisionModel):
    """Scores every decision 1.0 when the input contains ``keyword``, else 0.0."""

    def __init__(self, keyword: str, *, delay: float = 0.0) -> None:
        super().__init__(
            capabilities=decisions.DecisionCapabilities(decision_kinds=["probability"])
        )
        self._keyword = keyword
        self._delay = delay
        self.inputs: list[str] = []

    async def _evaluate_impl(
        self,
        *,
        input: str,
        decisions: Mapping[str, decisions.Decision],
        conn_options: APIConnectOptions,
        extra_headers: Mapping[str, str],
    ) -> DecisionResponse:
        self.inputs.append(input)
        if self._delay:
            await asyncio.sleep(self._delay)
        value = 1.0 if self._keyword in input.lower() else 0.0
        return DecisionResponse(
            results={name: ProbabilityResult(value=value) for name in decisions}
        )


FLAG = {"flag": decisions.Probability("Flag this.")}


def _messages(events: list[ConversationItemAddedEvent]) -> list[tuple[str, str]]:
    return [
        (ev.item.role, ev.item.text_content or "") for ev in events if ev.item.type == "message"
    ]


def _guarded_session(
    actions: FakeActions,
    setup: Callable[[DecisionGuardrail], None],
    keyword: str,
    session_kwargs: dict[str, Any] | None = None,
) -> AgentSession:
    session = create_session(actions, extra_kwargs=session_kwargs)
    tts = session.tts
    assert isinstance(tts, FakeTTS)
    tts._fake_audio_duration = 0.5  # any text the test didn't script still plays

    guardrail = DecisionGuardrail(session, model=KeywordModel(keyword))
    setup(guardrail)
    return session


async def _run(
    actions: FakeActions, setup: Callable[[DecisionGuardrail], None], keyword: str
) -> list[tuple[str, str]]:
    session = _guarded_session(actions, setup, keyword)
    events: list[ConversationItemAddedEvent] = []
    session.on("conversation_item_added", events.append)
    await asyncio.wait_for(
        run_session(session, Agent(instructions="You are a helpful assistant.")),
        timeout=SESSION_TIMEOUT,
    )
    return _messages(events)


class BillingAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="You handle billing.")


class OrderAgent(Agent):
    """Records the tools that ran and what each LLM step was asked."""

    def __init__(self) -> None:
        super().__init__(instructions="You are a helpful assistant.")
        self.tool_runs: list[tuple[str, Any]] = []
        self.tool_events: list[FunctionToolsExecutedEvent] = []
        # the last item the LLM saw, and the tool choice it was given
        self.llm_steps: list[tuple[str, Any]] = []

    @function_tool
    async def lookup_order(self, order_id: int = 0) -> str:
        """Look up an order."""
        self.tool_runs.append(("lookup_order", order_id))
        return "shipped"

    @function_tool
    async def start_refund(self, amount: int) -> str:
        """Refund an order."""
        self.tool_runs.append(("start_refund", amount))
        return "refunded"

    @function_tool
    async def log_complaint(self) -> None:
        """Record a complaint."""
        self.tool_runs.append(("log_complaint", None))

    @function_tool
    async def track_order(self, ctx: RunContext) -> str:
        """Track an order, reporting progress before the result."""
        await ctx.update("Tracking it down.")
        self.tool_runs.append(("track_order", None))
        return "shipped"

    @function_tool
    async def to_billing(self) -> Agent:
        """Hand off to billing."""
        self.tool_runs.append(("to_billing", None))
        return BillingAgent()

    async def llm_node(
        self,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool],
        model_settings: ModelSettings,
    ) -> AsyncIterable[llm.ChatChunk | str | FlushSentinel]:
        last = chat_ctx.items[-1]
        self.llm_steps.append(
            (
                last.role if last.type == "message" else last.type,
                model_settings.tool_choice or "auto",
            )
        )
        async for chunk in Agent.default.llm_node(self, chat_ctx, tools, model_settings):
            yield chunk


def _named(tool: str) -> llm.ToolChoice:
    return {"type": "function", "function": {"name": tool}}


def _history(session: AgentSession) -> list[tuple[str, str]]:
    summary: list[tuple[str, str]] = []
    for item in session.history.items:
        if item.type == "message":
            summary.append((item.role, item.text_content or ""))
        elif item.type == "function_call":
            summary.append(("call", f"{item.name}({item.arguments})"))
        elif item.type == "function_call_output":
            summary.append(("output", item.output))
        elif item.type == "agent_handoff" and item.old_agent_id is not None:
            summary.append(("handoff", item.new_agent_id))
    return summary


class NoToolChoiceAgent(OrderAgent):
    """An agent whose LLM may not call tools."""

    async def on_enter(self) -> None:
        self._get_activity_or_raise().update_options(tool_choice="none")


class RequiredToolChoiceAgent(OrderAgent):
    """An agent whose LLM has to call a tool."""

    async def on_enter(self) -> None:
        self._get_activity_or_raise().update_options(tool_choice="required")


async def _run_order_agent(
    actions: FakeActions,
    steer: SteerResponse,
    *,
    on_error: Any = "allow",
    agent_type: type[OrderAgent] = OrderAgent,
    session_kwargs: dict[str, Any] | None = None,
) -> tuple[OrderAgent, list[tuple[str, str]]]:
    def setup(guardrail: DecisionGuardrail) -> None:
        @guardrail.on_user_turn(decisions=FLAG, on_error=on_error)
        def before_reply(ev: GuardrailDecisionEvent) -> SteerResponse | None:
            return steer if ev.get("flag") else None

    session = _guarded_session(actions, setup, keyword="order", session_kwargs=session_kwargs)
    agent = agent_type()
    session.on("function_tools_executed", agent.tool_events.append)
    await asyncio.wait_for(run_session(session, agent), timeout=SESSION_TIMEOUT)
    return agent, _history(session)


async def test_user_turn_block_skips_the_reply_and_says_the_replacement() -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "you are an idiot")
    actions.add_llm("This reply must never be generated.")

    def setup(guardrail: DecisionGuardrail) -> None:
        @guardrail.on_user_turn(decisions=FLAG)
        def before_reply(ev: GuardrailDecisionEvent) -> BlockResponse | None:
            return BlockResponse(say="I'm going to end the call here.") if ev.get("flag") else None

    messages = await _run(actions, setup, keyword="idiot")
    assert messages == [
        ("user", "you are an idiot"),
        ("assistant", "I'm going to end the call here."),
    ]


async def test_user_turn_steer_adds_instructions_for_the_reply() -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "my order is still broken")
    actions.add_llm("Unsteered reply.")
    # the fake LLM answers by its last message, which is the steer's instructions
    actions.add_llm("What is still wrong?", input="The issue is not resolved.")

    def setup(guardrail: DecisionGuardrail) -> None:
        @guardrail.on_user_turn(decisions=FLAG)
        def before_reply(ev: GuardrailDecisionEvent) -> SteerResponse | None:
            return (
                SteerResponse(instructions="The issue is not resolved.") if ev.get("flag") else None
            )

    messages = await _run(actions, setup, keyword="broken")
    assert messages == [
        ("user", "my order is still broken"),
        ("assistant", "What is still wrong?"),
    ]


async def test_agent_sentence_block_keeps_allowed_sentences_and_says_the_replacement() -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "can I get my money back")
    actions.add_llm(
        "Thanks for asking about that order. You will get a full refund today. "
        "It should arrive within three days."
    )

    def setup(guardrail: DecisionGuardrail) -> None:
        @guardrail.on_agent_sentence(decisions=FLAG)
        def during_reply(ev: GuardrailDecisionEvent) -> BlockResponse | None:
            return BlockResponse(say="Let me check with a colleague.") if ev.get("flag") else None

    messages = await _run(actions, setup, keyword="refund")
    assert messages[0] == ("user", "can I get my money back")
    assert messages[1][0] == "assistant"
    assert messages[1][1].strip() == "Thanks for asking about that order."
    assert messages[2] == ("assistant", "Let me check with a colleague.")
    assert len(messages) == 3


async def test_agent_turn_sees_each_reply() -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "hello")
    actions.add_llm("Sorry for the wait, how can I help?")
    seen: list[str] = []

    def setup(guardrail: DecisionGuardrail) -> None:
        @guardrail.on_agent_turn(decisions=FLAG)
        def after_reply(ev: GuardrailDecisionEvent) -> None:
            seen.append(ev.input_text)

    await _run(actions, setup, keyword="sorry")
    assert seen == ["Sorry for the wait, how can I help?"]


class ManualOutput(FakeAudioOutput):
    """Hold each audio segment until the test acknowledges playback or a stop."""

    def __init__(self, *, delay_stop: bool = False) -> None:
        super().__init__()
        self.playing = asyncio.Event()
        self.stop_requested = asyncio.Event()
        self.delay_stop = delay_stop

    def _schedule_flush_completion(self) -> None:
        self.playing.set()

    def clear_buffer(self) -> None:
        self.stop_requested.set()
        if not self.delay_stop:
            super().clear_buffer()

    def finish(self) -> None:
        self.playing.clear()
        duration = self._pushed_duration
        self._reset_playout()
        self.on_playback_finished(
            playback_position=duration, interrupted=self.stop_requested.is_set()
        )


def _playout_session(
    audio: ManualOutput, *, tool: str = "", block: bool = True, wait: bool = True
) -> AgentSession:
    from .fake_llm import FakeLLM, FakeLLMResponse

    content = "Thanks for asking about that order."
    if block:
        content += " You will get a full refund today."
    calls = [FunctionToolCall(name=tool, arguments="{}", call_id="call_1")] if tool else []
    model = FakeLLM(
        fake_responses=[
            FakeLLMResponse(input="help", content=content, ttft=0, duration=0, tool_calls=calls)
        ]
    )
    session = AgentSession(llm=model, tts=FakeTTS(fake_audio_duration=0.2))
    session.output.audio = audio
    guardrail = DecisionGuardrail(session, model=KeywordModel("refund"))

    @guardrail.on_agent_sentence(decisions=FLAG)
    def during_reply(ev: GuardrailDecisionEvent) -> BlockResponse | None:
        if not ev.get("flag"):
            return None
        if wait:
            return BlockResponse(say="Let me check.", wait_for_playout=True)
        return BlockResponse(say="Let me check.")

    return session


async def _play_allowed_sentence(
    session: AgentSession, audio: ManualOutput, *, protected: bool = False
) -> SpeechHandle:
    reply = session.generate_reply(user_input="help", allow_interruptions=not protected)
    await asyncio.wait_for(audio.playing.wait(), timeout=5)
    assert session.current_speech is reply and not reply.done()
    assert isinstance(session.tts, FakeTTS)
    assert (
        session.tts.stream_ch.recv_nowait()._pushed_text.strip()
        == "Thanks for asking about that order."
    )
    audio.finish()
    return reply


@pytest.mark.parametrize(
    "case",
    ["allowed", "default", "wait", "interrupt", "interrupt_reply", "protected", "cancel_waiter"],
)
async def test_generate_reply_waits_for_sentence_replacement(case: str) -> None:
    audio = ManualOutput()
    async with _playout_session(audio, block=case != "allowed", wait=case != "default") as session:
        await session.start(Agent(instructions="Help with orders."))
        reply = await _play_allowed_sentence(session, audio, protected=case == "protected")
        waiter = asyncio.ensure_future(reply)
        if case == "allowed":
            assert await asyncio.wait_for(waiter, timeout=5) is reply
            return

        await asyncio.wait_for(audio.playing.wait(), timeout=5)
        replacement = session.current_speech
        assert replacement is not None and replacement is not reply and not replacement.done()
        assert _history(session)[-1][1].strip() == "Thanks for asking about that order."
        assert waiter.done() == (case == "default")
        if case == "cancel_waiter":
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            assert not reply.done() and not replacement.done()
            waiter = asyncio.ensure_future(reply)

        if case == "interrupt":
            await asyncio.wait_for(session.interrupt(), timeout=5)
            assert reply.done()
        elif case in ("interrupt_reply", "protected"):
            if case == "protected":
                assert not replacement.allow_interruptions
                with pytest.raises(RuntimeError):
                    reply.interrupt()
            await asyncio.wait_for(reply.interrupt(force=case == "protected"), timeout=5)
        else:
            audio.finish()
        assert await asyncio.wait_for(waiter, timeout=5) is reply
        if case == "default":
            await asyncio.wait_for(replacement, timeout=5)
        assert replacement.done()
        if case in ("interrupt", "interrupt_reply", "protected"):
            assert reply.interrupted and replacement.interrupted
        else:
            assert _history(session)[-1][1].strip() == "Let me check."


@pytest.mark.parametrize(
    "wait, tool", [(False, ""), (True, ""), (False, "lookup_order"), (True, "lookup_order")]
)
async def test_transcript_only_commit_keeps_replacement_playing(wait: bool, tool: str) -> None:
    from livekit.agents import LanguageCode, stt

    from .fake_stt import FakeSTT
    from .fake_vad import FakeVAD

    contexts: list[llm.ChatContext] = []

    class ManualAgent(Agent):
        @function_tool
        async def lookup_order(self) -> str:
            """Look up the order."""
            return "shipped"

        async def llm_node(
            self, chat_ctx: llm.ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
        ) -> AsyncIterable[llm.ChatChunk | str | FlushSentinel]:
            contexts.append(chat_ctx.copy())
            if len(contexts) == 1:
                async for chunk in Agent.default.llm_node(self, chat_ctx, tools, model_settings):
                    yield chunk

    audio = ManualOutput()
    async with _playout_session(audio, wait=wait, tool=tool) as session:
        await session.start(
            ManualAgent(
                instructions="Help with orders.",
                stt=FakeSTT(),
                vad=FakeVAD(),
                turn_handling={"turn_detection": "manual"},
            )
        )
        reply = await _play_allowed_sentence(session, audio)
        await asyncio.wait_for(audio.playing.wait(), timeout=5)
        replacement = session.current_speech
        assert replacement is not None and replacement is not reply and not replacement.done()
        assert session._activity is not None
        recognition = session._activity._audio_recognition
        assert recognition is not None
        await recognition._on_stt_event(
            stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[stt.SpeechData(text="never mind", language=LanguageCode("en"))],
            )
        )
        result = await asyncio.wait_for(
            session.commit_user_turn(skip_reply=True, return_handle=True), timeout=5
        )
        assert result == ("never mind", None)
        assert ("user", "never mind") in _history(session)
        assert not replacement.interrupted and not replacement.done()
        audio.finish()
        await asyncio.wait_for(replacement, timeout=5)
        await asyncio.wait_for(reply, timeout=5)
        assert not reply.interrupted and not replacement.interrupted

        if tool:
            assert len(contexts) == 2
            followup = contexts[1].items
            assert ("output", "shipped") in _history(session)
            assert any(
                item.type == "function_call_output" and item.output == "shipped"
                for item in followup
            )
            assert [
                item.text_content
                for item in followup
                if item.type == "message" and item.role == "user"
            ] == ["help"]
            # A fresh reply still sees the transcript recorded during playback.
            await asyncio.wait_for(session.generate_reply(), timeout=5)
            assert any(
                item.type == "message" and item.text_content == "never mind"
                for item in contexts[2].items
            )


@pytest.mark.parametrize("protected", [True, False])
async def test_interrupt_respects_replacement_queue_order(protected: bool) -> None:
    audio = ManualOutput()
    async with _playout_session(audio) as session:
        await session.start(Agent(instructions="Help with orders."))
        reply = await _play_allowed_sentence(session, audio)
        # The scheduler has not resumed yet, so this speech precedes the replacement.
        ahead = session.say("One moment.", allow_interruptions=not protected)
        await asyncio.wait_for(audio.playing.wait(), timeout=5)
        assert session.current_speech is ahead
        if not protected:
            await asyncio.wait_for(session.interrupt(), timeout=5)
            assert reply.interrupted and reply.done()
            return

        with pytest.raises(RuntimeError):
            session.interrupt()
        assert not reply.interrupted
        audio.finish()
        await asyncio.wait_for(audio.playing.wait(), timeout=5)
        audio.finish()
        await asyncio.wait_for(reply, timeout=5)
        assert _history(session)[-1][1].strip() == "Let me check."


@pytest.mark.parametrize("slow_stop", [False, True])
async def test_interrupt_replacement_preserves_tool_result_without_followup(
    slow_stop: bool,
) -> None:
    audio = ManualOutput(delay_stop=slow_stop)
    async with _playout_session(audio, tool="lookup_order") as session:
        agent = OrderAgent()
        await session.start(agent)
        reply = await _play_allowed_sentence(session, audio)
        await asyncio.wait_for(audio.playing.wait(), timeout=5)
        assert agent.tool_runs == [("lookup_order", 0)]
        if slow_stop:
            committed = asyncio.Event()
            session.on("function_tools_executed", lambda _: committed.set())
            reply.interrupt()
            try:
                await asyncio.wait_for(audio.stop_requested.wait(), timeout=1)
                await asyncio.wait_for(committed.wait(), timeout=1)
                assert ("output", "shipped") in _history(session)
                assert not reply.done()
            finally:
                audio.finish()
            await asyncio.wait_for(reply, timeout=5)
        else:
            await asyncio.wait_for(session.interrupt(), timeout=5)
        assert reply.done() and reply.interrupted
        assert ("output", "shipped") in _history(session)
        assert len(agent.llm_steps) == 1


async def test_replacement_respects_running_tool_interruption_policy() -> None:
    audio = ManualOutput()
    protected = asyncio.Event()
    release = asyncio.Event()

    @function_tool
    async def record_order(ctx: RunContext) -> None:
        """Protect the order update after the initial generation plays."""
        await ctx.wait_for_playout()
        ctx.disallow_interruptions()
        protected.set()
        await release.wait()

    async with _playout_session(audio, tool="record_order") as session:
        await session.start(Agent(instructions="Help with orders.", tools=[record_order]))
        reply = await _play_allowed_sentence(session, audio)
        await asyncio.wait_for(audio.playing.wait(), timeout=5)
        await asyncio.wait_for(protected.wait(), timeout=5)
        replacement = session.current_speech
        assert replacement is not None and replacement is not reply
        try:
            with pytest.raises(RuntimeError):
                await session.interrupt()
            assert not reply.interrupted and not replacement.interrupted
            audio.finish()
            await asyncio.wait_for(replacement, timeout=5)
            assert session.agent_state == "thinking"
        finally:
            release.set()
        await asyncio.wait_for(reply, timeout=5)
        assert session.agent_state == "listening"


async def test_agent_sentence_replacement_is_part_of_the_run_result() -> None:
    from livekit.agents import AgentSession

    from .fake_llm import FakeLLM, FakeLLMResponse

    # the replacement used to be said from a done callback that raced the run's own,
    # so it was missing from about half the run results: repeat to catch an ordering bug
    for _ in range(4):
        llm = FakeLLM(
            fake_responses=[
                FakeLLMResponse(
                    input="can I get my money back",
                    content="Thanks for asking about that order. You will get a full refund today.",
                    ttft=0.1,
                    duration=0.1,
                )
            ]
        )
        async with AgentSession(llm=llm) as session:
            guardrail = DecisionGuardrail(session, model=KeywordModel("refund"))

            @guardrail.on_agent_sentence(decisions=FLAG)
            def during_reply(ev: GuardrailDecisionEvent) -> BlockResponse | None:
                return (
                    BlockResponse(say="Let me check with a colleague.") if ev.get("flag") else None
                )

            await session.start(Agent(instructions="You are a helpful assistant."))
            result = await asyncio.wait_for(
                session.run(user_input="can I get my money back"), timeout=5.0
            )
            said = [
                (ev.item.text_content or "").strip()
                for ev in result.events
                if ev.type == "message" and ev.item.role == "assistant"
            ]
            assert said == [
                "Thanks for asking about that order.",
                "Let me check with a colleague.",
            ]


async def _run_typed(
    setup: Callable[[DecisionGuardrail], None], responses: list[Any], user_input: str
) -> list[str]:
    from livekit.agents import AgentSession

    from .fake_llm import FakeLLM

    async with AgentSession(llm=FakeLLM(fake_responses=responses)) as session:
        guardrail = DecisionGuardrail(session, model=KeywordModel("idiot"))
        setup(guardrail)
        await session.start(Agent(instructions="You are a helpful assistant."))
        result = await asyncio.wait_for(session.run(user_input=user_input), timeout=5.0)
        return [
            f"{ev.item.role}: {(ev.item.text_content or '').strip()}"
            for ev in result.events
            if ev.type == "message"
        ]


async def test_typed_user_turn_is_checked() -> None:
    from .fake_llm import FakeLLMResponse

    def setup(guardrail: DecisionGuardrail) -> None:
        @guardrail.on_user_turn(decisions=FLAG)
        def before_reply(ev: GuardrailDecisionEvent) -> BlockResponse | None:
            return BlockResponse(say="Please keep it civil.") if ev.get("flag") else None

    responses = [
        FakeLLMResponse(input="you idiot", content="Never generated.", ttft=0.1, duration=0.1)
    ]
    # typed input (room chat, session.run) goes through generate_reply, not turn completion
    assert await _run_typed(setup, responses, "you idiot") == ["assistant: Please keep it civil."]


async def test_typed_user_turn_steer_reaches_the_reply() -> None:
    from .fake_llm import FakeLLMResponse

    def setup(guardrail: DecisionGuardrail) -> None:
        @guardrail.on_user_turn(decisions=FLAG)
        def before_reply(ev: GuardrailDecisionEvent) -> SteerResponse | None:
            return SteerResponse(instructions="Stay calm.") if ev.get("flag") else None

    responses = [
        FakeLLMResponse(input="you idiot", content="Unsteered reply.", ttft=0.1, duration=0.1),
        # the fake LLM answers by its last message, which is the steer's instructions
        FakeLLMResponse(input="Stay calm.", content="Let's sort this out.", ttft=0.1, duration=0.1),
    ]
    assert await _run_typed(setup, responses, "you idiot") == ["assistant: Let's sort this out."]


async def test_interrupted_typed_turn_skips_the_replacement() -> None:
    from livekit.agents import AgentSession

    from .fake_llm import FakeLLM, FakeLLMResponse

    responses = [
        FakeLLMResponse(input="you idiot", content="Never generated.", ttft=0.1, duration=0.1)
    ]
    async with AgentSession(llm=FakeLLM(fake_responses=responses)) as session:
        guardrail = DecisionGuardrail(session, model=KeywordModel("idiot", delay=0.5))

        @guardrail.on_user_turn(decisions=FLAG)
        def before_reply(ev: GuardrailDecisionEvent) -> BlockResponse | None:
            return BlockResponse(say="Please keep it civil.") if ev.get("flag") else None

        await session.start(Agent(instructions="You are a helpful assistant."))
        handle = session.generate_reply(user_input="you idiot")
        await asyncio.sleep(0.1)  # the check is still evaluating
        handle.interrupt()
        await asyncio.wait_for(handle, timeout=5.0)
        await asyncio.sleep(1.0)
        # the turn stays in the history, but nothing is said to a user who cut in
        assert [m.text_content for m in session.history.messages()] == ["you idiot"]


async def test_clear_user_turn_drops_the_text_of_eager_checks() -> None:
    from livekit.agents import AgentSession, UserInputTranscribedEvent

    from .fake_llm import FakeLLM

    async with AgentSession(llm=FakeLLM(fake_responses=[])) as session:
        model = KeywordModel("idiot", delay=0.5)
        guardrail = DecisionGuardrail(session, model=model)

        @guardrail.on_user_turn(decisions=FLAG)
        def before_reply(ev: GuardrailDecisionEvent) -> None:
            return None

        await session.start(Agent(instructions="You are a helpful assistant."))
        session.emit(
            "user_input_transcribed",
            UserInputTranscribedEvent(transcript="discard this", is_final=True),
        )
        await asyncio.sleep(0)
        (discarded,) = guardrail._eager.values()
        session.clear_user_turn()
        await asyncio.sleep(0)
        assert discarded.task.cancelled()
        session.emit(
            "user_input_transcribed",
            UserInputTranscribedEvent(transcript="new turn", is_final=True),
        )
        await asyncio.sleep(0)
        # the decision model doesn't get the discarded speech with the next turn
        assert model.inputs == ["discard this", "new turn"]


async def _wait_until(condition: Callable[[], bool]) -> None:
    for _ in range(500):
        if condition():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition not met")


async def test_blocked_typed_message_stays_local_with_a_realtime_model() -> None:
    from livekit.agents import AgentSession

    from .fake_realtime import FakeRealtimeModel, fake_capabilities

    # no TTS and no native say(): the replacement can't be spoken
    model = FakeRealtimeModel(capabilities=fake_capabilities(supports_say=False))
    async with AgentSession(llm=model) as session:
        session.output.audio = FakeAudioOutput()
        guardrail = DecisionGuardrail(session, model=KeywordModel("idiot"))

        @guardrail.on_user_turn(decisions=FLAG)
        def before_reply(ev: GuardrailDecisionEvent) -> BlockResponse | None:
            return BlockResponse(say="Please keep it civil.") if ev.get("flag") else None

        await session.start(Agent(instructions="You are a helpful assistant."))
        handle = session.generate_reply(user_input="you idiot")
        await asyncio.wait_for(handle, timeout=5.0)

        rt_session = model.active_session
        # some providers start a reply on any new user message: it is never sent to them
        assert all(item.type != "message" for item in rt_session.chat_ctx.items)
        assert rt_session.generate_reply_calls == 0
        assert [m.text_content for m in session.history.messages()] == ["you idiot"]


async def test_typed_steer_reaches_a_realtime_reply() -> None:
    from livekit.agents import AgentSession

    from .fake_realtime import FakeRealtimeModel

    model = FakeRealtimeModel()
    async with AgentSession(llm=model) as session:
        guardrail = DecisionGuardrail(session, model=KeywordModel("idiot"))

        @guardrail.on_user_turn(decisions=FLAG)
        def before_reply(ev: GuardrailDecisionEvent) -> SteerResponse | None:
            return SteerResponse(instructions="Stay calm.") if ev.get("flag") else None

        await session.start(Agent(instructions="You are a helpful assistant."))
        session.generate_reply(user_input="you idiot")
        rt_session = model.active_session
        await _wait_until(lambda: rt_session.generate_reply_calls > 0)
        assert "Stay calm." in str(rt_session.reply_instructions[-1])


@pytest.mark.parametrize("on_error, replies", [("allow", 1), ("block", 0)])
async def test_manual_realtime_commit_without_a_transcript_follows_on_error(
    on_error: Any, replies: int
) -> None:
    from livekit.agents import AgentSession

    from .fake_realtime import FakeRealtimeModel

    model = FakeRealtimeModel()
    async with AgentSession(llm=model, turn_handling={"turn_detection": "manual"}) as session:
        guardrail = DecisionGuardrail(session, model=KeywordModel("idiot"))

        @guardrail.on_user_turn(decisions=FLAG, on_error=on_error)
        def before_reply(ev: GuardrailDecisionEvent) -> None:
            return None

        await session.start(Agent(instructions="You are a helpful assistant."))
        rt_session = model.active_session
        # no STT: the realtime model transcribes the turn itself, after replying
        transcript = await asyncio.wait_for(session.commit_user_turn(), timeout=5.0)
        assert transcript == ""
        assert rt_session.committed
        if replies:
            await _wait_until(lambda: rt_session.generate_reply_calls == replies)
        else:
            for _ in range(50):
                await asyncio.sleep(0)
            assert rt_session.generate_reply_calls == 0


async def test_typed_user_turn_steer_runs_tool_calls_and_forces_the_tool_choice() -> None:
    from .fake_llm import FakeLLM, FakeLLMResponse

    responses = [
        FakeLLMResponse(
            input="shipped",
            content="",
            ttft=0.1,
            duration=0.1,
            tool_calls=[
                FunctionToolCall(name="start_refund", arguments='{"amount": 5}', call_id="call_1")
            ],
        ),
        FakeLLMResponse(
            input="refunded", content="You will get 5 dollars back.", ttft=0.1, duration=0.1
        ),
    ]
    async with AgentSession(llm=FakeLLM(fake_responses=responses)) as session:
        guardrail = DecisionGuardrail(session, model=KeywordModel("order"))

        @guardrail.on_user_turn(decisions=FLAG)
        def before_reply(ev: GuardrailDecisionEvent) -> SteerResponse | None:
            return SteerResponse(tool_calls="lookup_order", tool_choice="start_refund")

        agent = OrderAgent()
        await session.start(agent)
        await asyncio.wait_for(session.run(user_input="refund my order"), timeout=5.0)

        # typed input replies through generate_reply: the steer's tools apply there too
        assert agent.tool_runs == [("lookup_order", 0), ("start_refund", 5)]
        assert agent.llm_steps == [
            ("function_call_output", _named("start_refund")),
            ("function_call_output", "auto"),
        ]
        assert _history(session)[-1] == ("assistant", "You will get 5 dollars back.")


async def test_typed_user_turn_steer_with_empty_instructions_adds_no_message() -> None:
    from .fake_llm import FakeLLM, FakeLLMResponse

    responses = [
        FakeLLMResponse(input="refund my order", content="Done.", ttft=0.1, duration=0.1),
    ]
    async with AgentSession(llm=FakeLLM(fake_responses=responses)) as session:
        guardrail = DecisionGuardrail(session, model=KeywordModel("order"))

        @guardrail.on_user_turn(decisions=FLAG)
        def before_reply(ev: GuardrailDecisionEvent) -> SteerResponse | None:
            return SteerResponse("", tool_choice="start_refund")

        agent = OrderAgent()
        await session.start(agent)
        await asyncio.wait_for(session.run(user_input="refund my order"), timeout=5.0)

        # the LLM's request ends with the user's turn, not with an empty system message
        assert agent.llm_steps == [("user", _named("start_refund"))]


class GreetingAgent(OrderAgent):
    """Answers a typed message from on_enter, where ``end_call`` is hidden."""

    def __init__(self) -> None:
        super().__init__()
        self.greeted = asyncio.Event()

    @function_tool(flags=llm.ToolFlag.IGNORE_ON_ENTER)
    async def end_call(self) -> str:
        """End the call."""
        self.tool_runs.append(("end_call", None))
        return "ended"

    async def on_enter(self) -> None:
        await self.session.generate_reply(user_input="where is my order")
        self.greeted.set()


@pytest.mark.parametrize(
    "steer",
    [SteerResponse(tool_calls="end_call"), SteerResponse(tool_choice="end_call")],
    ids=["call", "choice"],
)
@pytest.mark.parametrize(
    ("on_error", "reply"),
    [("allow", [("assistant", "Unsteered reply.")]), ("block", [])],
)
async def test_typed_user_turn_steer_with_a_tool_hidden_in_on_enter_follows_on_error(
    steer: SteerResponse, on_error: Any, reply: list[tuple[str, str]]
) -> None:
    from .fake_llm import FakeLLM, FakeLLMResponse

    responses = [
        FakeLLMResponse(
            input="where is my order", content="Unsteered reply.", ttft=0.1, duration=0.1
        )
    ]
    async with AgentSession(llm=FakeLLM(fake_responses=responses)) as session:
        guardrail = DecisionGuardrail(session, model=KeywordModel("order"))

        @guardrail.on_user_turn(decisions=FLAG, on_error=on_error)
        def before_reply(ev: GuardrailDecisionEvent) -> SteerResponse | None:
            return steer

        agent = GreetingAgent()
        await session.start(agent)
        await asyncio.wait_for(agent.greeted.wait(), timeout=5.0)

        # the reply inside on_enter doesn't have the tool, so the steer can't be applied
        assert agent.tool_runs == []
        assert [tool_choice for _, tool_choice in agent.llm_steps] == ["auto"] * len(reply)
        assert _history(session) == [("user", "where is my order"), *reply]


async def test_user_turn_steer_runs_tool_calls_before_the_llm_replies() -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "where is my order")
    # what a reply generated before the end of the turn would say: it must be discarded
    actions.add_llm("Unsteered reply.")
    actions.add_llm("It shipped.", input="shipped")

    # the fake LLM answers by the last tool output it sees
    agent, history = await _run_order_agent(
        actions, SteerResponse(tool_calls={"log_complaint": {}, "lookup_order": {"order_id": 7}})
    )
    assert agent.tool_runs == [("log_complaint", None), ("lookup_order", 7)]
    assert history == [
        ("user", "where is my order"),
        ("call", "log_complaint({})"),
        ("call", 'lookup_order({"order_id": 7})'),
        ("output", ""),
        ("output", "shipped"),
        ("assistant", "It shipped."),
    ]
    # the first step is the discarded reply; after it the LLM only answered the tool results
    assert agent.llm_steps == [("user", "auto"), ("function_call_output", "auto")]
    # one event for the step, as for calls the LLM makes
    assert [[call.name for call in ev.function_calls] for ev in agent.tool_events] == [
        ["log_complaint", "lookup_order"]
    ]
    # numbered under one step id, as the calls of one LLM step are
    step_id = agent.tool_events[0].function_calls[0].id.removesuffix("/fnc_0")
    assert [call.id for call in agent.tool_events[0].function_calls] == [
        f"{step_id}/fnc_0",
        f"{step_id}/fnc_1",
    ]


async def test_user_turn_steer_tool_calls_run_when_the_llm_may_not_call_tools() -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "where is my order")
    actions.add_llm("Unsteered reply.")
    actions.add_llm("It shipped.", input="shipped")

    agent, history = await _run_order_agent(
        actions, SteerResponse(tool_calls="lookup_order"), agent_type=NoToolChoiceAgent
    )
    # the agent's tool choice limits its LLM, not the calls the handler asked for
    assert agent.tool_runs == [("lookup_order", 0)]
    assert history[-1] == ("assistant", "It shipped.")
    assert agent.llm_steps[-1] == ("function_call_output", "none")


async def test_user_turn_steer_tool_choice_applies_to_the_first_llm_step_only() -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "where is my order")
    actions.add_llm(
        "", tool_calls=[FunctionToolCall(name="lookup_order", arguments="{}", call_id="call_1")]
    )
    actions.add_llm("It shipped.", input="shipped")

    agent, history = await _run_order_agent(actions, SteerResponse(tool_choice="lookup_order"))
    assert agent.tool_runs == [("lookup_order", 0)]
    assert history[-1] == ("assistant", "It shipped.")
    # a reply generated before the end of the turn had no tool choice: it is not reused
    assert agent.llm_steps[-2:] == [
        ("user", _named("lookup_order")),
        ("function_call_output", "auto"),
    ]


async def test_user_turn_steer_with_empty_instructions_adds_no_message() -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "where is my order")
    actions.add_llm(
        "", tool_calls=[FunctionToolCall(name="lookup_order", arguments="{}", call_id="call_1")]
    )
    actions.add_llm("It shipped.", input="shipped")

    # e.g. instructions built from data that turned out empty
    agent, _ = await _run_order_agent(actions, SteerResponse("", tool_choice="lookup_order"))
    # the LLM's request ends with the user's turn, not with an empty system message
    assert agent.llm_steps[-2:] == [
        ("user", _named("lookup_order")),
        ("function_call_output", "auto"),
    ]


async def test_user_turn_steer_tool_choice_applies_after_the_tool_calls() -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "refund my order")
    actions.add_llm("Unsteered reply.")
    actions.add_llm(
        "",
        tool_calls=[
            FunctionToolCall(name="start_refund", arguments='{"amount": 5}', call_id="call_1")
        ],
        input="shipped",
    )
    actions.add_llm("You will get 5 dollars back.", input="refunded")

    agent, history = await _run_order_agent(
        actions, SteerResponse(tool_calls="lookup_order", tool_choice="start_refund")
    )
    assert agent.tool_runs == [("lookup_order", 0), ("start_refund", 5)]
    assert history[-1] == ("assistant", "You will get 5 dollars back.")
    assert agent.llm_steps[-2:] == [
        ("function_call_output", _named("start_refund")),
        ("function_call_output", "auto"),
    ]


async def test_user_turn_steer_tool_choice_is_asked_for_after_tool_calls_without_a_result() -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "refund my order")
    actions.add_llm("Unsteered reply.")
    actions.add_llm("You will get it back.", input="refunded")

    # log_complaint returns nothing, which on its own asks for no reply
    agent, history = await _run_order_agent(
        actions, SteerResponse(tool_calls="log_complaint", tool_choice="start_refund")
    )
    assert agent.tool_runs == [("log_complaint", None)]
    assert agent.llm_steps[-1] == ("function_call_output", _named("start_refund"))


async def test_user_turn_steer_tool_call_without_a_result_gets_no_llm_reply() -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "this order is a mess")
    actions.add_llm("Unsteered reply.")

    agent, history = await _run_order_agent(actions, SteerResponse(tool_calls="log_complaint"))
    assert agent.tool_runs == [("log_complaint", None)]
    assert history == [
        ("user", "this order is a mess"),
        ("call", "log_complaint({})"),
        ("output", ""),
    ]


async def test_user_turn_steer_tool_calls_without_a_result_ignore_the_agents_tool_choice() -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "this order is a mess")
    actions.add_llm("Unsteered reply.")

    # the agent's "required" is for a step the LLM gets: it isn't a reason to give it one
    agent, history = await _run_order_agent(
        actions, SteerResponse(tool_calls="log_complaint"), agent_type=RequiredToolChoiceAgent
    )
    assert history == [
        ("user", "this order is a mess"),
        ("call", "log_complaint({})"),
        ("output", ""),
    ]
    assert agent.llm_steps == [("user", "required")]


async def test_user_turn_steer_tool_calls_count_as_a_tool_step() -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "refund my order")
    actions.add_llm("Unsteered reply.")
    actions.add_llm(
        "",
        tool_calls=[
            FunctionToolCall(name="start_refund", arguments='{"amount": 5}', call_id="call_1")
        ],
        input="shipped",
    )
    actions.add_llm("You will get 5 dollars back.", input="refunded")

    agent, history = await _run_order_agent(
        actions, SteerResponse(tool_calls="lookup_order"), session_kwargs={"max_tool_steps": 1}
    )
    assert agent.tool_runs == [("lookup_order", 0), ("start_refund", 5)]
    # the LLM's own tool call is then over the limit, so its answer may not call another
    assert agent.llm_steps[-2:] == [
        ("function_call_output", "auto"),
        ("function_call_output", "none"),
    ]


async def test_user_turn_steer_tool_choice_outranks_a_tool_progress_report() -> None:
    report = UPDATE_TEMPLATE.format(
        function_name="track_order", call_id="", message="Tracking it down."
    )
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "refund my order")
    actions.add_llm("Unsteered reply.")
    actions.add_llm(
        "",
        tool_calls=[
            FunctionToolCall(name="start_refund", arguments='{"amount": 5}', call_id="call_1")
        ],
        input=report,
    )
    actions.add_llm("You will get 5 dollars back.", input="refunded")
    actions.add_llm("It shipped.", input="shipped")

    agent, _ = await _run_order_agent(
        actions, SteerResponse(tool_calls="track_order", tool_choice="start_refund")
    )
    assert ("start_refund", 5) in agent.tool_runs
    # a report asks for an answer without tools, which would drop the steer's tool
    assert ("function_call_output", _named("start_refund")) in agent.llm_steps


NO_REPLY_WARNING = "no reply was generated after the direct tool calls"


@pytest.mark.parametrize(
    ("steer", "reply", "warned"),
    [
        # the instructions are for a reply that no tool asked for
        pytest.param(
            SteerResponse("Apologize.", tool_calls="log_complaint"), [], True, id="unused"
        ),
        # a handoff leaves the reply to the next agent, so the LLM never gets the tool
        pytest.param(
            SteerResponse(tool_calls="to_billing", tool_choice="start_refund"),
            [],
            True,
            id="handoff",
        ),
        pytest.param(SteerResponse(tool_calls="log_complaint"), [], False, id="no-instructions"),
        pytest.param(
            SteerResponse("", tool_calls="log_complaint"), [], False, id="empty-instructions"
        ),
        pytest.param(
            SteerResponse("Apologize.", tool_calls="lookup_order"),
            [("assistant", "It shipped.")],
            False,
            id="tool-result",
        ),
    ],
)
async def test_user_turn_steer_the_reply_never_uses_is_warned_about(
    steer: SteerResponse,
    reply: list[tuple[str, str]],
    warned: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "this order is a mess")
    actions.add_llm("Unsteered reply.")
    actions.add_llm("It shipped.", input="shipped")

    with caplog.at_level("WARNING", logger="livekit.agents"):
        _, history = await _run_order_agent(actions, steer)
    assert [item for item in history if item[0] == "assistant"] == reply
    warnings = [r for r in caplog.records if r.getMessage().startswith(NO_REPLY_WARNING)]
    assert len(warnings) == (1 if warned else 0)
    if warned:
        assert warnings[0].__dict__["tools"] == [steer.tool_calls]


async def test_user_turn_steer_tool_call_hands_off_without_an_llm_reply() -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "I was charged twice for my order")
    actions.add_llm("Unsteered reply.")

    agent, history = await _run_order_agent(actions, SteerResponse(tool_calls="to_billing"))
    assert agent.tool_runs == [("to_billing", None)]
    assert history == [
        ("user", "I was charged twice for my order"),
        ("call", "to_billing({})"),
        ("output", ""),
        ("handoff", "billing_agent"),
    ]


@pytest.mark.parametrize(
    "on_error, reply", [("allow", [("assistant", "Unsteered reply.")]), ("block", [])]
)
async def test_user_turn_steer_with_a_tool_the_agent_lacks_follows_on_error(
    on_error: Any, reply: list[tuple[str, str]]
) -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "where is my order")
    actions.add_llm("Unsteered reply.")

    agent, history = await _run_order_agent(
        actions, SteerResponse(tool_calls=["lookup_order", "lookup_ordr"]), on_error=on_error
    )
    assert agent.tool_runs == []
    assert history == [("user", "where is my order"), *reply]


class ObservingHooks:
    """Turn hooks that only observe the turns, as AMD's do once it has a verdict."""

    reply_instructions = None
    gates_replies = False

    def __init__(self) -> None:
        self.committed: list[str] = []

    def on_user_turn_committed(self, transcript: str, end_of_turn_delay: float | None) -> Any:
        self.committed.append(transcript)
        return self

    def on_user_turn_completed(self) -> None:
        pass

    def on_reply_generation(self, tools: list[Any]) -> list[Any]:
        return tools

    async def should_reply(self, chat_ctx: Any) -> bool:
        return True

    def on_agent_turn_committed(self, handle: Any) -> None:
        pass


async def test_user_turn_steer_can_call_a_tool_the_turn_hooks_add() -> None:
    pressed: list[str] = []

    @function_tool
    async def press_key(key: str) -> str:
        """Press a key on the phone keypad."""
        pressed.append(key)
        return "pressed"

    class KeypadHooks(ObservingHooks):
        """Turn hooks that give the reply one more tool, as AMD's do for an IVR."""

        gates_replies = True

        def on_reply_generation(self, tools: list[Any]) -> list[Any]:
            return [*tools, press_key]

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "press one for your order")
    actions.add_llm("Pressed it.", input="pressed")

    def setup(guardrail: DecisionGuardrail) -> None:
        @guardrail.on_user_turn(decisions=FLAG, on_error="block")
        def before_reply(ev: GuardrailDecisionEvent) -> SteerResponse | None:
            return SteerResponse(tool_calls={"press_key": {"key": "1"}})

    class IvrAgent(OrderAgent):
        async def on_enter(self) -> None:
            # hooks that gate replies can't be there before the first agent starts
            self.session._turn_hooks = KeypadHooks()  # type: ignore[assignment]

    session = _guarded_session(actions, setup, keyword="order")
    await asyncio.wait_for(run_session(session, IvrAgent()), timeout=SESSION_TIMEOUT)

    # the steer is checked against the tools the reply has, as a typed turn's is
    assert pressed == ["1"]
    assert _history(session)[-1] == ("assistant", "Pressed it.")


async def test_manual_realtime_commit_is_checked_when_turn_hooks_only_observe() -> None:
    from livekit.agents import AgentSession

    from .fake_realtime import FakeRealtimeModel

    model = FakeRealtimeModel()
    async with AgentSession(llm=model, turn_handling={"turn_detection": "manual"}) as session:
        guardrail = DecisionGuardrail(session, model=KeywordModel("idiot"))

        @guardrail.on_user_turn(decisions=FLAG, on_error="block")
        def before_reply(ev: GuardrailDecisionEvent) -> None:
            return None

        await session.start(Agent(instructions="You are a helpful assistant."))
        hooks = ObservingHooks()
        session._turn_hooks = hooks  # type: ignore[assignment]
        rt_session = model.active_session
        assert await asyncio.wait_for(session.commit_user_turn(), timeout=5.0) == ""
        for _ in range(50):
            await asyncio.sleep(0)
        # hooks that only observe (AMD) still get the turn, and the guardrail still holds
        # the reply: without a transcript, on_error="block" applies
        assert hooks.committed == [""]
        assert rt_session.committed
        assert rt_session.generate_reply_calls == 0


@pytest.mark.parametrize("transcript, replies", [("hello there", 1), ("you idiot", 0)])
async def test_manual_realtime_commit_with_an_stt_is_checked_when_turn_hooks_only_observe(
    transcript: str, replies: int
) -> None:
    from livekit.agents import AgentSession, LanguageCode, stt

    from .fake_realtime import FakeRealtimeModel, fake_capabilities
    from .fake_stt import FakeSTT
    from .fake_vad import FakeVAD

    model = FakeRealtimeModel(
        capabilities=fake_capabilities(turn_detection=False, user_transcription=False)
    )
    async with AgentSession(
        llm=model, stt=FakeSTT(), vad=FakeVAD(), turn_handling={"turn_detection": "manual"}
    ) as session:
        guardrail = DecisionGuardrail(session, model=KeywordModel("idiot"))

        @guardrail.on_user_turn(decisions=FLAG)
        def before_reply(ev: GuardrailDecisionEvent) -> BlockResponse | None:
            return BlockResponse() if ev.get("flag") else None

        await session.start(Agent(instructions="You are a helpful assistant."))
        hooks = ObservingHooks()
        session._turn_hooks = hooks  # type: ignore[assignment]
        rt_session = model.active_session
        recognition = session._activity._audio_recognition
        assert recognition is not None
        await recognition._on_stt_event(
            stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[stt.SpeechData(text=transcript, language=LanguageCode("en"))],
            )
        )
        assert await asyncio.wait_for(session.commit_user_turn(), timeout=5.0) == transcript
        await asyncio.sleep(2.0)  # virtual time: past the endpointing delay
        # with an STT the end of the turn hands the transcript to the hooks, and the
        # guardrail checks that transcript before the realtime model may reply
        assert hooks.committed == [transcript]
        assert rt_session.committed
        assert rt_session.generate_reply_calls == replies


async def test_manual_realtime_commit_steer_reaches_the_reply() -> None:
    from livekit.agents import LanguageCode, stt

    from .fake_realtime import FakeRealtimeModel, fake_capabilities
    from .fake_stt import FakeSTT
    from .fake_vad import FakeVAD

    model = FakeRealtimeModel(
        capabilities=fake_capabilities(turn_detection=False, user_transcription=False)
    )
    async with AgentSession(
        llm=model, stt=FakeSTT(), vad=FakeVAD(), turn_handling={"turn_detection": "manual"}
    ) as session:
        guardrail = DecisionGuardrail(session, model=KeywordModel("order"))

        @guardrail.on_user_turn(decisions=FLAG)
        def before_reply(ev: GuardrailDecisionEvent) -> SteerResponse | None:
            if not ev.get("flag"):
                return None
            return SteerResponse("Be brief.", tool_choice="lookup_order")

        await session.start(OrderAgent())
        rt_session = model.active_session
        recognition = session._activity._audio_recognition
        assert recognition is not None
        await recognition._on_stt_event(
            stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[
                    stt.SpeechData(text="where is my order", language=LanguageCode("en"))
                ],
            )
        )
        transcript = await asyncio.wait_for(session.commit_user_turn(), timeout=5.0)
        assert transcript == "where is my order"
        await _wait_until(lambda: rt_session.generate_reply_calls == 1)
        # the reply waited for the transcript's check, and carries what the steer asked for
        assert rt_session.reply_instructions == ["Be brief."]
        assert rt_session.reply_tool_choices == [_named("lookup_order")]


async def test_guarded_manual_realtime_commit_raises_when_the_reply_cannot_be_scheduled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from livekit.agents import AgentSession

    from .fake_realtime import FakeRealtimeModel

    model = FakeRealtimeModel()
    async with AgentSession(llm=model, turn_handling={"turn_detection": "manual"}) as session:
        guardrail = DecisionGuardrail(session, model=KeywordModel("idiot"))

        @guardrail.on_user_turn(decisions=FLAG)
        def before_reply(ev: GuardrailDecisionEvent) -> None:
            return None

        await session.start(Agent(instructions="You are a helpful assistant."))

        def refuse(**kwargs: Any) -> None:
            raise RuntimeError("the agent is draining")

        monkeypatch.setattr(session, "generate_reply", refuse)
        # the reply is scheduled after the check, so the error arrives with the result
        with pytest.raises(RuntimeError, match="draining"):
            await asyncio.wait_for(session.commit_user_turn(return_handle=True), timeout=5.0)
