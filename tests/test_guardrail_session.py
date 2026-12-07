from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from typing import Any

import pytest

from livekit.agents import Agent, ConversationItemAddedEvent
from livekit.agents.beta import (
    BlockResponse,
    DecisionGuardrail,
    GuardrailDecisionEvent,
    SteerResponse,
)
from livekit.agents.llm import decisions
from livekit.agents.llm.decisions import DecisionResponse, ProbabilityResult
from livekit.agents.types import APIConnectOptions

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


async def _run(
    actions: FakeActions, setup: Callable[[DecisionGuardrail], None], keyword: str
) -> list[tuple[str, str]]:
    session = create_session(actions)
    tts = session.tts
    assert isinstance(tts, FakeTTS)
    tts._fake_audio_duration = 0.5  # any text the test didn't script still plays

    guardrail = DecisionGuardrail(session, model=KeywordModel(keyword))
    setup(guardrail)

    events: list[ConversationItemAddedEvent] = []
    session.on("conversation_item_added", events.append)
    await asyncio.wait_for(
        run_session(session, Agent(instructions="You are a helpful assistant.")),
        timeout=SESSION_TIMEOUT,
    )
    return _messages(events)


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

    from .fake_io import FakeAudioOutput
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
