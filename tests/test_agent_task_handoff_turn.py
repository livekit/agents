from __future__ import annotations

import asyncio
from collections.abc import Callable
from unittest.mock import patch

import pytest

from livekit.agents import (
    NOT_GIVEN,
    Agent,
    AgentSession,
    AgentTask,
    ConversationItemAddedEvent,
    EndpointingOptions,
    NotGivenOr,
    TurnHandlingOptions,
    function_tool,
    llm,
)
from livekit.agents.voice.audio_recognition import _EndOfTurnInfo, _EndOfTurnMetrics

from .fake_io import FakeAudioInput
from .fake_llm import FakeLLM, FakeLLMResponse
from .fake_session import FakeActions, create_session, run_session
from .fake_stt import FakeSTT, FakeUserSpeech
from .fake_vad import FakeVAD

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]


class _HandoffTask(AgentTask[None]):
    def __init__(self) -> None:
        super().__init__(instructions="handoff task")
        self.received_turn = asyncio.Event()
        self.user_turns: list[str | None] = []

    async def on_user_turn_completed(
        self, _turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        self.user_turns.append(new_message.raw_text_content)
        self.received_turn.set()


class _HandoffSource(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="handoff source")
        self.task = _HandoffTask()
        self.speech_created = asyncio.Event()
        self.begin_handoff = asyncio.Event()

    async def on_enter(self) -> None:
        self.session.generate_reply(instructions="hold the handoff open")
        self.speech_created.set()
        await self.begin_handoff.wait()
        await self.task


class _TurnRecorder(Agent):
    def __init__(
        self,
        instructions: str,
        *,
        history: str | None = None,
        model: NotGivenOr[FakeLLM] = NOT_GIVEN,
    ) -> None:
        ctx = llm.ChatContext.empty()
        if history:
            ctx.add_message(role="assistant", content=history)
        super().__init__(instructions=instructions, chat_ctx=ctx, llm=model)
        self.received_turn = asyncio.Event()
        self.user_turns: list[str | None] = []

    async def on_user_turn_completed(
        self, _turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        self.user_turns.append(new_message.raw_text_content)
        self.received_turn.set()


class _BlockingExitRecorder(_TurnRecorder):
    def __init__(self, instructions: str) -> None:
        super().__init__(instructions)
        self.exit_started = asyncio.Event()
        self.release_exit = asyncio.Event()

    async def on_exit(self) -> None:
        self.exit_started.set()
        await self.release_exit.wait()


class _FailingPrewarmLLM(FakeLLM):
    def prewarm(self, *, loop: asyncio.AbstractEventLoop | None = None) -> None:
        raise RuntimeError("successor prewarm failed")


class _CallbackHandoffSource(_TurnRecorder):
    def __init__(self, successor: Agent) -> None:
        super().__init__("callback handoff source", history="source history")
        self.successor = successor
        self.callback_started = asyncio.Event()
        self.release_callback = asyncio.Event()

    async def on_user_turn_completed(
        self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        await super().on_user_turn_completed(turn_ctx, new_message)
        new_message.content = ["rewritten by the source callback"]
        turn_ctx.add_message(role="system", content="source callback context")
        self.session.update_agent(self.successor)
        self.callback_started.set()
        await self.release_callback.wait()


async def _wait_for(predicate: Callable[[], bool], *, message: str) -> None:
    for _ in range(300):
        if predicate():
            return
        await asyncio.sleep(0.01)
    pytest.fail(message)


def _session_with_turn(
    transcript: str, *, model: FakeLLM | None = None, delay: float = 0.4, close_timeout: float = 2.0
) -> tuple[AgentSession, FakeAudioInput]:
    speech = FakeUserSpeech(start_time=0.05, end_time=0.10, transcript=transcript, stt_delay=0.0)
    session = AgentSession(
        stt=FakeSTT(fake_user_speeches=[speech]),
        vad=FakeVAD(
            fake_user_speeches=[speech], min_speech_duration=0.05, min_silence_duration=0.05
        ),
        llm=model or FakeLLM(),
        turn_handling=TurnHandlingOptions(
            turn_detection="vad",
            endpointing=EndpointingOptions(min_delay=delay, max_delay=delay),
        ),
        aec_warmup_duration=None,
        session_close_transcript_timeout=close_timeout,
    )
    audio_input = FakeAudioInput()
    session.input.audio = audio_input
    return session, audio_input


async def _start_turn(source: Agent, audio_input: FakeAudioInput) -> None:
    assert source._activity is not None
    recognition = source._activity._audio_recognition
    assert recognition is not None
    audio_input.push(0.1)
    await _wait_for(
        lambda: (
            recognition._end_of_turn_task is not None and not recognition._end_of_turn_task.done()
        ),
        message="the source activity never opened the end-of-turn decision",
    )


def _user_messages(ctx: llm.ChatContext) -> list[str | None]:
    return [m.raw_text_content for m in ctx.messages() if m.role == "user"]


async def test_agent_task_handoff_forwards_a_turn_arriving_while_scheduling_pauses() -> None:
    """The replacement activity owns one pipeline turn committed during its pause."""
    transcript = "the turn that crosses the handoff"
    session, audio_input = _session_with_turn(
        transcript,
        model=FakeLLM(
            fake_responses=[
                # Keep the old scheduler in its real pause/drain window long enough
                # for the VAD/STT end-of-turn task to commit the crossing turn.
                FakeLLMResponse(input="hold the handoff open", content="", ttft=2.0, duration=0.0),
                FakeLLMResponse(input=transcript, content="received", ttft=0.0, duration=0.0),
            ]
        ),
    )
    source = _HandoffSource()

    try:
        await session.start(source)
        await asyncio.wait_for(source.speech_created.wait(), timeout=2.0)
        await _wait_for(
            lambda: source._activity is not None and source._activity.current_speech is not None,
            message="the source reply never reached the real scheduler",
        )

        # Let the source recognition pipeline start a normal VAD/STT/EOU turn,
        # but leave its EOU timer pending while the AgentTask starts.
        await _start_turn(source, audio_input)

        source.begin_handoff.set()
        await _wait_for(
            lambda: source._activity is not None and source._activity.scheduling_paused,
            message="AgentTask handoff never paused the source scheduler",
        )

        await asyncio.wait_for(source.task.received_turn.wait(), timeout=4.0)
        await asyncio.wait_for(session.wait_for_idle(), timeout=4.0)

        assert source.task.user_turns == [transcript]
        assert _user_messages(source.task.chat_ctx) == [transcript]
        assert _user_messages(session.history) == [transcript]
    finally:
        if not source.task.done():
            source.task.complete(None)
        await asyncio.wait_for(session.aclose(), timeout=5.0)


async def test_consecutive_update_agent_handoffs_keep_a_crossing_turn_with_a_successor() -> None:
    """A turn queued before two serialized updates is never delivered to the old activity."""
    transcript = "the turn between two updates"
    session, audio_input = _session_with_turn(
        transcript,
        model=FakeLLM(
            fake_responses=[
                FakeLLMResponse(input=transcript, content="received", ttft=0.0, duration=0.0),
            ]
        ),
    )
    source = _TurnRecorder("source")
    first_successor = _TurnRecorder("first successor")
    second_successor = _TurnRecorder("second successor")

    try:
        await session.start(source)
        await _start_turn(source, audio_input)

        # update_agent() blocks the source synchronously. Holding the activity
        # lock only makes the otherwise tiny pre-replacement window deterministic;
        # the turn itself still arrives through normal VAD/STT/EOU processing.
        async with session._activity_lock:
            session.update_agent(first_successor)
            session.update_agent(second_successor)
            await _wait_for(
                lambda: source._activity is not None and bool(source._activity._handoff_user_turns),
                message="the blocked source did not retain its crossing turn",
            )

        await _wait_for(
            lambda: (
                first_successor.received_turn.is_set() or second_successor.received_turn.is_set()
            ),
            message="no successor received the crossing turn",
        )
        await asyncio.wait_for(session.wait_for_idle(), timeout=4.0)

        assert source.user_turns == []
        assert first_successor.user_turns + second_successor.user_turns == [transcript]
        assert _user_messages(session.history) == [transcript]
    finally:
        await asyncio.wait_for(session.aclose(), timeout=5.0)


async def test_handoff_turn_is_persisted_when_close_rejects_the_successor() -> None:
    """A queued turn becomes terminal history if close prevents its successor from starting."""
    transcript = "the turn closed during the handoff"
    session, audio_input = _session_with_turn(transcript, close_timeout=0.01)
    source = _BlockingExitRecorder("source")
    successor = _TurnRecorder("successor")
    update_task: asyncio.Task[None] | None = None
    close_task: asyncio.Task[None] | None = None

    try:
        await session.start(source)
        await _start_turn(source, audio_input)

        session.update_agent(successor)
        update_task = session._update_activity_atask
        assert update_task is not None
        await asyncio.wait_for(source.exit_started.wait(), timeout=2.0)
        await _wait_for(
            lambda: (
                session._next_activity is not None
                and bool(session._next_activity._handoff_user_turns)
            ),
            message="the handoff never queued the crossing turn on its successor",
        )

        close_task = asyncio.create_task(session.aclose())
        await _wait_for(lambda: session._closing, message="session close never started")
        source.release_exit.set()
        await asyncio.wait_for(close_task, timeout=5.0)
        await asyncio.wait_for(update_task, timeout=2.0)

        assert source.user_turns == []
        assert successor.user_turns == []
        assert _user_messages(successor.chat_ctx) == [transcript]
        assert _user_messages(session.history) == [transcript]
    finally:
        source.release_exit.set()
        if close_task is None:
            await asyncio.wait_for(session.aclose(), timeout=5.0)


async def test_handoff_turn_is_persisted_when_successor_start_fails() -> None:
    """A start failure writes a queued turn once instead of silently clearing it."""
    transcript = "the turn lost by a failing successor"
    session, audio_input = _session_with_turn(transcript)
    source = _TurnRecorder("source")
    successor = Agent(instructions="failing successor", llm=_FailingPrewarmLLM())
    update_task: asyncio.Task[None] | None = None

    try:
        await session.start(source)
        await _start_turn(source, audio_input)

        async with session._activity_lock:
            session.update_agent(successor)
            update_task = session._update_activity_atask
            assert update_task is not None
            await _wait_for(
                lambda: source._activity is not None and bool(source._activity._handoff_user_turns),
                message="the blocked source did not retain its crossing turn",
            )

        with pytest.raises(RuntimeError, match="successor prewarm failed"):
            await asyncio.wait_for(update_task, timeout=2.0)

        assert source.user_turns == []
        assert _user_messages(successor.chat_ctx) == [transcript]
        assert _user_messages(session.history) == [transcript]
    finally:
        await asyncio.wait_for(session.aclose(), timeout=5.0)


async def test_source_close_persists_a_turn_queued_before_update_starts() -> None:
    """Closing the source consumes its early-update queue exactly once."""
    transcript = "the turn queued before the update starts"
    session, audio_input = _session_with_turn(transcript, close_timeout=0.01)
    source = _TurnRecorder("source")
    successor = _TurnRecorder("successor")
    update_task: asyncio.Task[None] | None = None
    close_task: asyncio.Task[None] | None = None

    try:
        await session.start(source)
        await _start_turn(source, audio_input)

        async with session._activity_lock:
            session.update_agent(successor)
            update_task = session._update_activity_atask
            assert update_task is not None
            await _wait_for(
                lambda: source._activity is not None and bool(source._activity._handoff_user_turns),
                message="the blocked source did not retain its crossing turn",
            )
            close_task = asyncio.create_task(session.aclose())
            await _wait_for(lambda: session._closing, message="session close never started")
            await asyncio.wait_for(close_task, timeout=5.0)

        await asyncio.wait_for(update_task, timeout=2.0)

        assert _user_messages(source.chat_ctx) == [transcript]
        assert _user_messages(session.history) == [transcript]
    finally:
        if close_task is None:
            await asyncio.wait_for(session.aclose(), timeout=5.0)


async def test_callback_handoff_continues_without_invoking_the_callback_twice() -> None:
    """A callback-triggered handoff keeps its callback edits and does not rerun it."""
    original_transcript = "the original user turn"
    rewritten_transcript = "rewritten by the source callback"
    model = FakeLLM(
        fake_responses=[
            FakeLLMResponse(input=rewritten_transcript, content="reply", ttft=0.0, duration=0.0)
        ]
    )
    session, audio_input = _session_with_turn(original_transcript, delay=0.01)

    @function_tool
    async def check_balance() -> str:
        return "paid"

    class Billing(_TurnRecorder):
        async def on_enter(self) -> None:
            ctx = self.chat_ctx.copy()
            ctx.add_message(role="assistant", content="billing history")
            await self.update_chat_ctx(ctx)
            await self.update_tools([check_balance])

    successor = Billing("billing", model=model)
    source = _CallbackHandoffSource(successor)

    try:
        await session.start(source)
        with patch.object(model, "chat", wraps=model.chat) as chat:
            audio_input.push(0.1)
            await asyncio.wait_for(source.callback_started.wait(), timeout=2.0)
            source.release_callback.set()
            await _wait_for(
                lambda: session.current_agent is successor and chat.called,
                message="the callback-triggered handoff never continued the user turn",
            )
            await asyncio.wait_for(session.wait_for_idle(), timeout=3.0)

        assert source.user_turns == [original_transcript]
        assert successor.user_turns == []
        chat.assert_called_once()
        ctx = chat.call_args.kwargs["chat_ctx"]
        messages = [(m.role, m.raw_text_content) for m in ctx.messages()]
        assert ("system", "billing") in messages
        assert ("assistant", "billing history") in messages
        assert check_balance in chat.call_args.kwargs["tools"]
        assert ("system", "callback handoff source") not in messages
        assert ("assistant", "source history") not in messages
        assert messages.count(("system", "source callback context")) == 1
        assert messages.count(("user", rewritten_transcript)) == 1
        assert _user_messages(successor.chat_ctx) == [rewritten_transcript]
        assert _user_messages(session.history) == [rewritten_transcript]
    finally:
        await asyncio.wait_for(session.aclose(), timeout=5.0)


@pytest.mark.parametrize("start", [1.6, 1.7, 1.8, 1.9, 2.0])
async def test_turn_completed_during_tool_handoff_reaches_billing_once(start: float) -> None:
    """Move the second utterance across the old agent's slow exit in 100 ms steps."""
    question = "can you check my last payment"
    reply = "your payment arrived"
    billing = FakeLLM(
        fake_responses=[FakeLLMResponse(input=question, content=reply, ttft=0.1, duration=0.3)]
    )

    class Reception(Agent):
        @function_tool
        async def route(self) -> Agent:
            return Agent(instructions="billing", llm=billing)

        async def on_exit(self) -> None:
            await asyncio.sleep(1.5)

    actions = FakeActions()
    actions.add_user_speech(0.5, 1.5, "please transfer me to billing")
    actions.add_llm(
        "", tool_calls=[llm.FunctionToolCall(name="route", arguments="{}", call_id="route")]
    )
    actions.add_user_speech(start, start + 1.0, question)
    actions.add_tts(1.0, input=reply)
    session = create_session(actions)
    with patch.object(billing, "chat", wraps=billing.chat) as chat:
        await asyncio.wait_for(
            run_session(session, Reception(instructions="reception")), timeout=20
        )

    chat.assert_called_once()
    ctx = chat.call_args.kwargs["chat_ctx"]
    assert [m.text_content for m in ctx.messages() if m.role == "system"] == ["billing"]
    assert _user_messages(ctx) == [question]
    assert _user_messages(session.history).count(question) == 1
    assert [m.text_content for m in session.history.messages() if m.role == "assistant"] == [reply]


async def test_followup_during_a_handoff_supersedes_the_earlier_callback_turn() -> None:
    session, audio = _session_with_turn("please transfer me", delay=0.01)
    followup = "actually I need a refund"
    billing = FakeLLM(
        fake_responses=[
            FakeLLMResponse(input=followup, content="refund reply", ttft=0.1, duration=0.3),
            FakeLLMResponse(
                input="rewritten by the source callback",
                content="old reply",
                ttft=0.1,
                duration=0.3,
            ),
        ]
    )
    successor = _TurnRecorder("billing", model=billing)
    source = _CallbackHandoffSource(successor)
    committed: list[str | None] = []

    @session.on("conversation_item_added")
    def on_item(event: ConversationItemAddedEvent) -> None:
        if event.item.type == "message" and event.item.role == "user":
            committed.append(event.item.text_content)

    try:
        await session.start(source)
        assert source._activity is not None
        async with session._activity_lock:
            audio.push(0.1)
            await asyncio.wait_for(source.callback_started.wait(), timeout=2.0)
            # This second endpoint arrives before the first callback returns.
            assert source._activity.on_end_of_turn(
                _EndOfTurnInfo(
                    skip_reply=False,
                    new_transcript=followup,
                    transcript_confidence=1.0,
                    metrics=_EndOfTurnMetrics(None, None, None, None),
                )
            )
            source.release_callback.set()

        assert session._update_activity_atask is not None
        await asyncio.wait_for(session._update_activity_atask, timeout=3.0)
        await asyncio.wait_for(session.wait_for_idle(), timeout=3.0)
        assert committed == ["rewritten by the source callback", followup]
        assert _user_messages(successor.chat_ctx) == committed
        assert [m.text_content for m in session.history.messages() if m.role == "assistant"] == [
            "refund reply"
        ]
    finally:
        source.release_callback.set()
        await asyncio.wait_for(session.aclose(), timeout=5.0)
