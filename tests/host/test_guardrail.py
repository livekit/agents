from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from typing import Annotated, Any

import pytest
from pydantic import AfterValidator

from livekit import rtc
from livekit.agents import Agent, VoiceSession, function_tool
from livekit.agents.beta import (
    BlockResponse,
    DecisionGuardrail,
    GuardrailDecisionEvent,
    SteerResponse,
)
from livekit.agents.llm import ChatContext, ChatMessage, DecisionModelFallbackAdapter, decisions
from livekit.agents.llm.decisions import DecisionResponse, ProbabilityResult
from livekit.agents.types import APIConnectOptions
from livekit.agents.voice.events import ConversationItemAddedEvent, UserInputTranscribedEvent
from tests.fakes import FakeLLM, FakeRealtime, Hang, until

ABUSIVE = {"abusive": decisions.Probability("The user is abusive.")}
OFF_POLICY = {"off_policy": decisions.Probability("The last sentence promises a refund.")}


class ScriptedModel(decisions.DecisionModel):
    """Scores each decision with ``score(input)``, optionally after a delay."""

    def __init__(self, score: Callable[[str], float], *, delay: float = 0.0) -> None:
        super().__init__(
            capabilities=decisions.DecisionCapabilities(decision_kinds=["probability"])
        )
        self._score = score
        self._delay = delay
        self.inputs: list[str] = []
        self.cancelled = asyncio.Event()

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
            try:
                await asyncio.sleep(self._delay)
            except asyncio.CancelledError:
                self.cancelled.set()
                raise
        value = self._score(input)
        return DecisionResponse(
            results={name: ProbabilityResult(value=value) for name in decisions}
        )


class FailingModel(ScriptedModel):
    async def _evaluate_impl(self, **kwargs: Any) -> DecisionResponse:  # type: ignore[override]
        raise RuntimeError("provider down")


class StubSession(rtc.EventEmitter[Any]):
    """The parts of VoiceSession a guardrail uses."""

    def __init__(self) -> None:
        super().__init__()
        self._core = None
        self._guardrail: DecisionGuardrail | None = None
        self.history = ChatContext()
        self.agent_chat_ctx: ChatContext | None = None
        self._rt_turn_detection_enabled = False
        self._floor_speech_id: str | None = None

        self.on("user_input_transcribed", self._transcribed)

    def _transcribed(self, ev: UserInputTranscribedEvent) -> None:
        if ev.is_final and self._guardrail is not None:
            history = self.agent_chat_ctx or self.history
            self._guardrail._native.transcribed(
                ev.transcript, history.items, self._rt_turn_detection_enabled
            )


def _contains(word: str) -> Callable[[str], float]:
    return lambda text: 1.0 if word in text.lower() else 0.0


def _user_message(text: str) -> ChatMessage:
    return ChatMessage(role="user", content=[text])


@function_tool
async def lookup_order(order_id: int, locale: str = "en") -> str:
    """Look up an order."""
    return "shipped"


@function_tool
async def end_call() -> None:
    """End the call."""


def _known_account(account: str) -> str:
    # quotes the value, as a hand-written validator often does
    raise ValueError(f"no such account: {account}")


@function_tool
async def set_account(account: Annotated[str, AfterValidator(_known_account)]) -> None:
    """Switch to another account."""


@function_tool(
    raw_schema={
        "name": "raw_lookup",
        "description": "Look up an order.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "integer"}},
            "required": ["order_id"],
        },
    }
)
async def raw_lookup(raw_arguments: dict[str, object]) -> str:
    return "shipped"


@function_tool(
    raw_schema={
        "name": "raw_cancel",
        "description": "Cancel an order.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "integer"}},
            "required": ["order_id"],
        },
    },
    on_duplicate="confirm",
)
async def raw_cancel(raw_arguments: dict[str, object]) -> str:
    return "cancelled"


@function_tool(
    raw_schema={
        "name": "raw_resend",
        "description": "Send a confirmation again.",
        "parameters": {
            "type": "object",
            # the tool's own parameter. It has the name of the one on_duplicate="confirm" adds
            "properties": {"lk_agents_confirm_duplicate": {"type": "boolean"}},
            "required": ["lk_agents_confirm_duplicate"],
        },
    }
)
async def raw_resend(raw_arguments: dict[str, object]) -> str:
    return "sent"


TOOLS = [lookup_order, end_call, set_account, raw_lookup, raw_cancel, raw_resend]


async def _check_turn(
    guardrail: DecisionGuardrail | None,
    *,
    chat_ctx: ChatContext,
    user_message: ChatMessage,
    direct_tool_calls: bool = True,
) -> BlockResponse | SteerResponse | None:
    assert guardrail is not None
    native = guardrail._native
    native.end_turn(1)
    realtime = None if direct_tool_calls else FakeRealtime().capabilities
    action = await native.check(1, chat_ctx.items, user_message, TOOLS, realtime)
    if action is None:
        return None
    if action.block:
        return BlockResponse(say=action.say)
    calls = {call.name: json.loads(call.arguments) for call in action.tool_calls}
    choice = action.tool_choice
    return SteerResponse(
        instructions=action.instructions,
        tool_calls=calls or None,
        tool_choice=choice["function"]["name"] if isinstance(choice, dict) else None,
    )


async def _run_user_turn(
    session: StubSession, text: str, *, direct_tool_calls: bool = True
) -> BlockResponse | SteerResponse | None:
    return await _check_turn(
        session._guardrail,
        chat_ctx=ChatContext(),
        user_message=_user_message(text),
        direct_tool_calls=direct_tool_calls,
    )


async def test_checks_combine_in_registration_order() -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 1.0))  # type: ignore[arg-type]
    guardrail.on_user_turn(decisions=ABUSIVE)(
        lambda _: SteerResponse(
            "First.", tool_calls={"lookup_order": {"order_id": 1}}, tool_choice="lookup_order"
        )
    )
    guardrail.on_user_turn(decisions=ABUSIVE)(
        lambda _: SteerResponse(
            "Second.",
            tool_calls={"lookup_order": {"order_id": 2}, "end_call": {}},
            tool_choice="end_call",
        )
    )
    assert await _run_user_turn(session, "hello") == SteerResponse(
        "First.\nSecond.",
        tool_calls={"lookup_order": {"order_id": 1}, "end_call": {}},
        tool_choice="lookup_order",
    )
    guardrail.on_user_turn(decisions=ABUSIVE)(lambda _: BlockResponse("first"))
    guardrail.on_user_turn(decisions=ABUSIVE)(lambda _: BlockResponse("second"))
    assert await _run_user_turn(session, "hello") == BlockResponse("first")
    await guardrail.aclose()


def test_steer_needs_something_to_change() -> None:
    with pytest.raises(ValueError, match="instructions, tool_calls or tool_choice"):
        SteerResponse()
    # a handler may build the instructions from data, so empty ones don't raise
    assert SteerResponse("") == SteerResponse(instructions="")


async def test_user_turn_steer_with_nothing_in_it_is_ignored_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 1.0))  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, eager=False)
    def no_instructions(ev: GuardrailDecisionEvent) -> SteerResponse:
        return SteerResponse("")

    @guardrail.on_user_turn(decisions=ABUSIVE, eager=False)
    def no_tools(ev: GuardrailDecisionEvent) -> SteerResponse:
        return SteerResponse("", tool_calls={})

    with caplog.at_level("WARNING", logger="livekit.agents"):
        assert await _run_user_turn(session, "hello") is None
    ignored = [r for r in caplog.records if "nothing in it" in r.getMessage()]
    handlers = [r.__dict__["handler"].rpartition(".")[2] for r in ignored]
    assert sorted(handlers) == ["no_instructions", "no_tools"]
    await guardrail.aclose()


@pytest.mark.parametrize(
    "steer",
    [
        SteerResponse(tool_calls="end_call"),
        SteerResponse(tool_calls=["end_call"], tool_choice="lookup_order"),
        SteerResponse(tool_calls={"lookup_order": {"order_id": 7}}),
        SteerResponse(tool_calls={"lookup_order": {"order_id": 7, "locale": "es"}, "end_call": {}}),
        SteerResponse(tool_calls={"raw_lookup": {"order_id": 7}}),
        # on_duplicate="confirm" adds a required parameter that is the LLM's to set
        SteerResponse(tool_calls={"raw_cancel": {"order_id": 7}}),
    ],
)
async def test_user_turn_steer_with_tools_the_agent_has_is_returned(steer: SteerResponse) -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 1.0))  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> SteerResponse:
        return steer

    assert await _run_user_turn(session, "hello") == SteerResponse(
        steer.instructions, steer._tool_call_arguments(), steer.tool_choice
    )
    await guardrail.aclose()


@pytest.mark.parametrize(
    "steer, direct_tool_calls, problem",
    [
        (SteerResponse(tool_calls="lookup_ordr"), True, "no function tool `lookup_ordr`"),
        (SteerResponse(tool_choice="lookup_ordr"), True, "no function tool `lookup_ordr`"),
        (SteerResponse(tool_calls="lookup_order"), True, "order_id: missing"),
        (
            SteerResponse(tool_calls={"lookup_order": {"order_id": "seven"}}),
            True,
            "order_id: int_parsing",
        ),
        (SteerResponse(tool_calls={"lookup_order": {"order_id": object()}}), True, "are not JSON"),
        (
            SteerResponse(tool_calls={"end_call": {"reason": "rude"}}),
            True,
            "unknown parameters reason",
        ),
        # a validator's own message is left out: it can repeat the value
        (
            SteerResponse(tool_calls={"set_account": {"account": "acct-777"}}),
            True,
            "account: value_error",
        ),
        # a raw schema is checked for what it requires
        (SteerResponse(tool_calls="raw_lookup"), True, "missing parameters order_id"),
        (SteerResponse(tool_calls="raw_cancel"), True, "missing parameters order_id"),
        # without on_duplicate="confirm" that parameter is the tool's own, so it stays required
        (
            SteerResponse(tool_calls="raw_resend"),
            True,
            "missing parameters lk_agents_confirm_duplicate",
        ),
        (SteerResponse(tool_calls="end_call"), False, "not supported with a realtime model"),
        # the wrong shape, which the type hints don't stop at run time
        (SteerResponse(tool_calls={"lookup_order": None}), True, "tool_calls has to be"),  # type: ignore[dict-item]
        (SteerResponse(tool_calls=["end_call", {"lookup_order": 1}]), True, "tool_calls has to be"),  # type: ignore[list-item]
    ],
)
@pytest.mark.parametrize("on_error, expected", [("allow", None), ("block", BlockResponse())])
async def test_user_turn_steer_the_reply_cannot_apply_follows_on_error(
    steer: SteerResponse,
    direct_tool_calls: bool,
    problem: str,
    on_error: Any,
    expected: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 1.0))  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, on_error=on_error, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> SteerResponse:
        return steer

    with caplog.at_level("ERROR", logger="livekit.agents"):
        verdict = await _run_user_turn(session, "hello", direct_tool_calls=direct_tool_calls)
    assert verdict == expected
    reasons = [record.__dict__["lk.pii.error"] for record in caplog.records]
    assert [problem in reason for reason in reasons] == [True]
    # the reason names tools and parameters, never an argument's value
    assert "seven" not in reasons[0] and "acct-777" not in reasons[0]
    await guardrail.aclose()


async def test_user_turn_block_and_steer() -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=ScriptedModel(_contains("idiot")))  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> BlockResponse | SteerResponse | None:
        assert ev.hook == "user_turn"
        if ev.get("abusive") > 0.5:
            return BlockResponse(say="Goodbye.")
        return SteerResponse(instructions="Be brief.")

    assert await _run_user_turn(session, "you idiot") == BlockResponse(say="Goodbye.")
    assert await _run_user_turn(session, "hello there") == SteerResponse(instructions="Be brief.")
    await guardrail.aclose()
    assert session._guardrail is None


async def test_guardrail_uses_the_answering_fallback_member_once() -> None:
    session = StubSession()
    secondary = ScriptedModel(lambda _: 1.0)
    adapter = DecisionModelFallbackAdapter([FailingModel(lambda _: 0.0), secondary])
    guardrail = DecisionGuardrail(session, model=adapter)  # type: ignore[arg-type]
    usage = []
    adapter.on("metrics_collected", usage.append)

    @guardrail.on_user_turn(decisions=ABUSIVE, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> BlockResponse | None:
        return BlockResponse(say="Goodbye.") if ev.get("abusive") else None

    try:
        assert await _run_user_turn(session, "hello") == BlockResponse(say="Goodbye.")
        assert secondary.inputs == ["hello"]
        assert [event.label for event in usage] == [secondary.label]
    finally:
        await guardrail.aclose()
        await adapter.aclose()


async def test_user_turn_history_input_includes_conversation() -> None:
    session = StubSession()
    model = ScriptedModel(lambda _: 0.0)
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, input="history", eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="assistant", content="How can I help?")
    await _check_turn(session._guardrail, chat_ctx=chat_ctx, user_message=_user_message("my order"))
    assert model.inputs == ["assistant: How can I help?\nuser: my order"]
    await guardrail.aclose()


@pytest.mark.parametrize("on_error, expected", [("allow", None), ("block", BlockResponse())])
async def test_user_turn_failure_follows_on_error(on_error: Any, expected: Any) -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=FailingModel(lambda _: 0.0))  # type: ignore[arg-type]
    called = False

    @guardrail.on_user_turn(decisions=ABUSIVE, on_error=on_error, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        nonlocal called
        called = True

    assert await _run_user_turn(session, "hello") == expected
    assert not called
    await guardrail.aclose()


async def test_user_turn_timeout_and_handler_error_follow_on_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 0.0, delay=1.0))  # type: ignore[arg-type]
    called = False

    @guardrail.on_user_turn(decisions=ABUSIVE, on_error="block", timeout=0.05, eager=False)
    def slow(ev: GuardrailDecisionEvent) -> None:
        nonlocal called
        called = True

    assert await _run_user_turn(session, "hello") == BlockResponse()
    assert "guardrail check timed out" in caplog.text
    assert any(getattr(record, "handler", "").endswith("slow") for record in caplog.records)
    # checked here: an assert in the handler would be caught and also end in a BlockResponse
    assert not called
    await guardrail.aclose()

    session = StubSession()
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 0.0))  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, on_error="block", eager=False)
    def broken(ev: GuardrailDecisionEvent) -> None:
        raise ValueError(ev.input_text)

    assert await _run_user_turn(session, "private words") == BlockResponse()
    failure = next(r for r in caplog.records if r.getMessage() == "guardrail handler failed")
    assert failure.__dict__["error_type"] == "ValueError"
    assert "private words" in failure.__dict__["lk.pii.error"]
    assert "error" not in failure.__dict__
    assert "private words" not in caplog.text
    await guardrail.aclose()


def test_async_handlers_are_rejected() -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 0.0))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="synchronous"):

        @guardrail.on_user_turn(decisions=ABUSIVE)  # type: ignore[arg-type]
        async def before_reply(ev: GuardrailDecisionEvent) -> None:
            return None


class PartialModel(ScriptedModel):
    async def _evaluate_impl(self, **kwargs: Any) -> DecisionResponse:  # type: ignore[override]
        return DecisionResponse(results={}, errors=dict.fromkeys(kwargs["decisions"], "no answer"))


@pytest.mark.parametrize("on_error, expected", [("allow", None), ("block", BlockResponse())])
async def test_failed_decision_fails_the_check(
    on_error: Any, expected: Any, caplog: pytest.LogCaptureFixture
) -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=PartialModel(lambda _: 0.0))  # type: ignore[arg-type]
    called = False

    @guardrail.on_user_turn(decisions=ABUSIVE, on_error=on_error, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        nonlocal called
        called = True

    assert await _run_user_turn(session, "hello") == expected
    assert not called
    await guardrail.aclose()
    assert any("abusive" in getattr(r, "failed_decisions", "") for r in caplog.records)


async def test_eager_history_is_reevaluated_when_the_context_changed() -> None:
    session = StubSession()
    session.agent_chat_ctx = ChatContext()
    session.agent_chat_ctx.add_message(role="assistant", content="Your order number?")
    model = ScriptedModel(lambda _: 0.0)
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, input="history")
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    session.emit(
        "user_input_transcribed", UserInputTranscribedEvent(transcript="it is 42", is_final=True)
    )
    await until(lambda: len(model.inputs) >= 1, "eager request never reached the provider")

    # unchanged context: the eager evaluation is reused
    await _check_turn(
        session._guardrail,
        chat_ctx=session.agent_chat_ctx.copy(),
        user_message=_user_message("it is 42"),
    )
    assert len(model.inputs) == 1

    session.emit(
        "user_input_transcribed", UserInputTranscribedEvent(transcript="it is 42", is_final=True)
    )
    await until(lambda: len(model.inputs) >= 2, "eager request never reached the provider")

    # on_user_turn_completed added a message: same transcript, different input
    edited = session.agent_chat_ctx.copy()
    edited.add_message(role="user", content="(order 42 was corrected to 43)")
    await _check_turn(session._guardrail, chat_ctx=edited, user_message=_user_message("it is 42"))
    assert len(model.inputs) == 3
    assert "corrected to 43" in model.inputs[-1]
    await guardrail.aclose()


@pytest.mark.parametrize("on_error, released", [("allow", True), ("block", False)])
async def test_result_its_hook_does_not_support_follows_on_error(
    on_error: Any, released: bool
) -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 1.0))  # type: ignore[arg-type]

    @guardrail.on_agent_sentence(decisions=OFF_POLICY, on_error=on_error)
    def sentence(ev: GuardrailDecisionEvent) -> Any:
        return SteerResponse(instructions="not allowed here")

    @guardrail.on_user_turn(decisions=ABUSIVE, on_error=on_error, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> Any:
        return BlockResponse  # the class, not an instance

    assert await _run_user_turn(session, "hello") == (None if released else BlockResponse())
    await guardrail.aclose()
    reply = "This is the first sentence of the reply."
    voice = VoiceSession(llm=FakeLLM([reply]))
    guard = DecisionGuardrail(voice, model=ScriptedModel(lambda _: 1.0))
    guard.on_agent_sentence(decisions=OFF_POLICY, on_error=on_error)(sentence)
    assert await _speak(voice) == ([reply] if released else [])


async def test_turn_hook_cannot_consume_the_next_turn_evaluation() -> None:
    session = StubSession()
    model = ScriptedModel(_contains("first"))
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE)
    def before(ev: GuardrailDecisionEvent) -> BlockResponse | None:
        return BlockResponse() if ev.get("abusive") else None

    session.emit(
        "user_input_transcribed", UserInputTranscribedEvent(transcript="first", is_final=True)
    )
    await until(lambda: model.inputs, "first check")
    native = guardrail._native
    first = 10
    native.end_turn(first)
    # Another final transcript arrives while the first turn's hook is suspended.
    session.emit(
        "user_input_transcribed", UserInputTranscribedEvent(transcript="second", is_final=True)
    )
    await until(lambda: len(model.inputs) == 2, "second check")
    action = await native.check(first, [], _user_message("first"), TOOLS, None)
    assert action is not None and action.block
    assert await _run_user_turn(session, "second") is None
    assert model.inputs == ["first", "second"]
    await guardrail.aclose()


@pytest.mark.parametrize("fallback", [False, True])
async def test_eager_evaluation_is_reused_when_transcript_matches(fallback: bool) -> None:
    session = StubSession()
    model = ScriptedModel(_contains("idiot"))
    provider = DecisionModelFallbackAdapter([model]) if fallback else model
    availability: list[bool] = []
    if isinstance(provider, DecisionModelFallbackAdapter):
        provider.on("decision_availability_changed", lambda ev: availability.append(ev.available))
    guardrail = DecisionGuardrail(session, model=provider)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE)
    def before_reply(ev: GuardrailDecisionEvent) -> BlockResponse | None:
        return BlockResponse() if ev.get("abusive") > 0.5 else None

    session.emit(
        "user_input_transcribed", UserInputTranscribedEvent(transcript="you", is_final=True)
    )
    session.emit(
        "user_input_transcribed", UserInputTranscribedEvent(transcript="idiot", is_final=True)
    )
    # interim transcripts don't start evaluations
    session.emit(
        "user_input_transcribed", UserInputTranscribedEvent(transcript="you id", is_final=False)
    )
    await until(lambda: "you idiot" in model.inputs, "missing combined transcript")

    assert await _run_user_turn(session, "you  idiot") == BlockResponse()
    # Both finals arrived in the same loop turn. Only the combined request should start.
    assert model.inputs == ["you idiot"]

    # a transcript the eager evaluation didn't see is evaluated again
    session.emit(
        "user_input_transcribed", UserInputTranscribedEvent(transcript="hello", is_final=True)
    )
    await until(lambda: len(model.inputs) >= 2, "eager request never reached the provider")
    assert await _run_user_turn(session, "hello idiot") == BlockResponse()
    assert model.inputs[-2:] == ["hello", "hello idiot"]
    await guardrail.aclose()
    await provider.aclose()
    assert availability == []


async def test_a_new_final_cancels_a_running_check_and_reuses_only_the_new_answer() -> None:
    class FirstPending(ScriptedModel):
        async def _evaluate_impl(self, **kwargs: Any) -> DecisionResponse:  # type: ignore[override]
            response = await super()._evaluate_impl(**kwargs)
            if kwargs["input"] == "do":
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    self.cancelled.set()
                    raise
            return response

    session = StubSession()
    model = FirstPending(_contains("stop"))
    guard = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]
    seen: list[str] = []

    @guard.on_user_turn(decisions=ABUSIVE)
    def check(ev: GuardrailDecisionEvent) -> BlockResponse | None:
        seen.append(ev.input_text)
        return BlockResponse() if ev.get("abusive") else None

    try:
        session.emit(
            "user_input_transcribed", UserInputTranscribedEvent(transcript="do", is_final=True)
        )
        await until(lambda: model.inputs, "first check did not start")
        session.emit(
            "user_input_transcribed", UserInputTranscribedEvent(transcript="stop", is_final=True)
        )
        await until(model.cancelled.is_set, "superseded check still running")
        await until(lambda: "do stop" in model.inputs, "combined check did not start")
        assert await _run_user_turn(session, "do stop") == BlockResponse()
        assert seen == ["do stop"]
        assert model.inputs == ["do", "do stop"]
    finally:
        await guard.aclose()


RESOLVED = {"resolved": decisions.Probability("The caller's issue is resolved.")}


async def test_handler_can_switch_the_decisions_it_checks() -> None:
    session = StubSession()
    model = ScriptedModel(_contains("idiot"))
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]
    seen: list[list[str]] = []

    @guardrail.on_user_turn(decisions=ABUSIVE, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> BlockResponse | None:
        seen.append(sorted(ev.response.results))
        if ev.get("abusive", 0.0) > 0.5:
            # warned once: from now on only check whether the issue got resolved
            guardrail.update_options(before_reply, decisions=RESOLVED)
            return BlockResponse(say="Please keep it civil.")
        return None

    assert await _run_user_turn(session, "you idiot") == BlockResponse(say="Please keep it civil.")
    assert await _run_user_turn(session, "you idiot again") is None
    assert seen == [["abusive"], ["resolved"]]
    await guardrail.aclose()


async def test_eager_evaluation_of_replaced_decisions_is_not_reused() -> None:
    session = StubSession()
    model = ScriptedModel(_contains("idiot"))
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]
    seen: list[list[str]] = []

    @guardrail.on_user_turn(decisions=ABUSIVE)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        seen.append(sorted(ev.response.results))

    session.emit(
        "user_input_transcribed", UserInputTranscribedEvent(transcript="hello", is_final=True)
    )
    await until(lambda: len(model.inputs) >= 1, "eager request never reached the provider")
    guardrail.update_options(before_reply, decisions=RESOLVED)

    await _run_user_turn(session, "hello")
    # the eager result covered the same transcript but the old decisions: evaluated again
    assert model.inputs == ["hello", "hello"]
    assert seen == [["resolved"]]
    await guardrail.aclose()


def test_update_options_needs_a_registered_handler_and_decisions() -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 0.0))  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    with pytest.raises(ValueError, match="at least one decision"):
        guardrail.update_options(before_reply, decisions={})
    with pytest.raises(ValueError, match="no guardrail check"):
        guardrail.update_options(lambda ev: None, decisions=RESOLVED)


async def test_update_options_disables_and_changes_a_check() -> None:
    session = StubSession()
    model = ScriptedModel(_contains("idiot"))
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> BlockResponse | None:
        return BlockResponse() if ev.get("abusive", 0.0) > 0.5 else None

    guardrail.update_options(before_reply, enabled=False)
    assert await _run_user_turn(session, "you idiot") is None
    assert model.inputs == []

    guardrail.update_options(before_reply, enabled=True, input="history", on_error="block")
    assert await _run_user_turn(session, "you idiot") == BlockResponse()
    # the history input sends the conversation as a transcript, not the bare turn
    assert model.inputs and model.inputs[-1] != "you idiot"


async def test_update_options_finds_a_bound_method() -> None:
    session = StubSession()
    model = ScriptedModel(_contains("idiot"))
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    class Checks:
        def before_reply(self, ev: GuardrailDecisionEvent) -> BlockResponse | None:
            return BlockResponse() if ev.get("abusive", 0.0) > 0.5 else None

    checks = Checks()
    guardrail.on_user_turn(decisions=ABUSIVE, eager=False)(checks.before_reply)
    # every access to checks.before_reply is a new object, equal to the registered one
    guardrail.update_options(checks.before_reply, enabled=False)
    assert await _run_user_turn(session, "you idiot") is None
    with pytest.raises(ValueError, match="no guardrail check"):
        guardrail.update_options(Checks().before_reply, enabled=True)


async def test_update_options_finds_a_built_in_method() -> None:
    session = StubSession()
    model = ScriptedModel(_contains("idiot"))
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    seen: list[GuardrailDecisionEvent] = []
    guardrail.on_user_turn(decisions=ABUSIVE, eager=False)(seen.append)
    # every access to seen.append is a new object too
    guardrail.update_options(seen.append, enabled=False)
    assert await _run_user_turn(session, "you idiot") is None
    assert not seen
    # an equal list is not the list the handler is bound to
    with pytest.raises(ValueError, match="no guardrail check"):
        guardrail.update_options([].append, enabled=True)
    guardrail.update_options(seen.append, enabled=True)
    assert await _run_user_turn(session, "you idiot") is None
    assert len(seen) == 1


async def test_update_options_leaves_an_equal_handler_alone() -> None:
    session = StubSession()
    model = ScriptedModel(_contains("idiot"))
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    class Check:
        def __init__(self, say: str) -> None:
            self.say = say

        def __eq__(self, other: object) -> bool:
            return isinstance(other, Check)

        def __hash__(self) -> int:
            return 0

        def __call__(self, ev: GuardrailDecisionEvent) -> BlockResponse | None:
            return BlockResponse(say=self.say) if ev.get("abusive", 0.0) > 0.5 else None

    first, second = Check("first"), Check("second")
    assert first == second
    guardrail.on_user_turn(decisions=ABUSIVE, eager=False)(first)
    guardrail.on_user_turn(decisions=ABUSIVE, eager=False)(second)
    guardrail.update_options(first, enabled=False)
    assert await _run_user_turn(session, "you idiot") == BlockResponse(say="second")


async def _speak(session: VoiceSession) -> list[str | None]:
    async with session:
        await session.start(Agent(instructions="Help."))
        await session.generate_reply(user_input="hello")
    return [m.text_content for m in session.history.messages() if m.role == "assistant"]


async def test_sentence_gate_releases_the_reply_unchanged() -> None:
    reply = "Sure, I can help with that.  Your order shipped yesterday!\nAnything else today?"
    chunks = [reply[i : i + 7] for i in range(0, len(reply), 7)]
    session = VoiceSession(llm=FakeLLM([chunks]))
    model = ScriptedModel(lambda _: 0.0)
    guardrail = DecisionGuardrail(session, model=model)
    seen: list[GuardrailDecisionEvent] = []
    guardrail.on_agent_sentence(decisions=OFF_POLICY)(seen.append)
    assert await _speak(session) == [reply]
    assert len(seen) >= 2
    assert seen[0].speech_id and len({e.speech_id for e in seen}) == 1
    assert reply in model.inputs and all(reply.startswith(i) for i in model.inputs)


async def test_sentence_history_uses_the_same_text_as_an_assistant_message() -> None:
    reply = '<expr value="warm"/>Thanks for waiting.'
    session = VoiceSession(llm=FakeLLM([[reply]]))
    model = ScriptedModel(lambda _: 0.0)
    guardrail = DecisionGuardrail(session, model=model)
    guardrail.on_agent_sentence(decisions=OFF_POLICY, input="history")(lambda _: None)
    await _speak(session)
    assert model.inputs == ["user: hello\nassistant: Thanks for waiting."]


async def test_sentence_gate_blocks_from_the_failing_sentence() -> None:
    session = VoiceSession(
        llm=FakeLLM(
            [
                [
                    "Thanks for waiting on the line. ",
                    "You will get a full refund today. ",
                    "It should arrive within three days.",
                ]
            ]
        )
    )
    guardrail = DecisionGuardrail(session, model=ScriptedModel(_contains("refund")))

    @guardrail.on_agent_sentence(decisions=OFF_POLICY)
    def during_reply(ev: GuardrailDecisionEvent) -> BlockResponse | None:
        return BlockResponse(say="Let me check.") if ev.get("off_policy") > 0.5 else None

    assert await _speak(session) == ["Thanks for waiting on the line.", "Let me check."]


async def test_a_block_cancels_later_checks_and_never_releases_their_text() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    class OutOfOrder(ScriptedModel):
        async def _evaluate_impl(self, **kwargs: Any) -> DecisionResponse:  # type: ignore[override]
            if kwargs["input"].endswith("Third."):
                started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled.set()
                    raise
            if kwargs["input"].endswith("Second."):
                await started.wait()
            return await super()._evaluate_impl(**kwargs)

    session = VoiceSession(llm=FakeLLM(["First. Second. Third."]))
    guardrail = DecisionGuardrail(session, model=OutOfOrder(_contains("second")))

    @guardrail.on_agent_sentence(decisions=OFF_POLICY)
    def check(ev: GuardrailDecisionEvent) -> BlockResponse | None:
        return BlockResponse("Replacement.") if ev.get("off_policy") else None

    assert await _speak(session) == ["First.", "Replacement."]
    await until(cancelled.is_set, "later sentence check was not cancelled")


async def test_sentence_gate_on_error_block(caplog: pytest.LogCaptureFixture) -> None:
    session = VoiceSession(llm=FakeLLM(["Nothing gets through when the check fails."]))
    guardrail = DecisionGuardrail(session, model=FailingModel(lambda _: 0.0))
    guardrail.on_agent_sentence(decisions=OFF_POLICY, on_error="block")(lambda _: None)
    assert await _speak(session) == []
    failure = next(r for r in caplog.records if r.getMessage() == "guardrail check failed")
    assert failure.__dict__["error_type"] == "RuntimeError"
    assert "provider down" in failure.__dict__["lk.pii.error"]
    assert "error" not in failure.__dict__
    assert "provider down" not in caplog.text


async def test_invalid_verdict_warns_without_logging_replacement_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = VoiceSession(llm=FakeLLM(["A first sentence."]))
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 0.0))
    guardrail.on_agent_sentence(decisions=OFF_POLICY, on_error="block")(
        lambda _: SteerResponse("private instructions")  # type: ignore[arg-type,return-value]
    )
    assert await _speak(session) == []
    assert "SteerResponse" in caplog.text
    assert "private instructions" not in caplog.text

    stub = StubSession()
    observer = DecisionGuardrail(stub, model=ScriptedModel(lambda _: 0.0))  # type: ignore[arg-type]
    observer.on_agent_turn(decisions=OFF_POLICY)(
        lambda _: BlockResponse("private replacement")  # type: ignore[arg-type,return-value]
    )
    stub.emit(
        "conversation_item_added",
        ConversationItemAddedEvent(item=ChatMessage(role="assistant", content=["ok"])),
    )
    await observer.aclose()
    assert "BlockResponse" in caplog.text
    assert "private replacement" not in caplog.text


async def test_agent_turn_runs_on_assistant_messages() -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=ScriptedModel(_contains("sorry")))  # type: ignore[arg-type]
    seen: list[tuple[str, float]] = []
    done = asyncio.Event()

    @guardrail.on_agent_turn(decisions={"empathetic": decisions.Probability("Apologized.")})
    def after_reply(ev: GuardrailDecisionEvent) -> None:
        seen.append((ev.input_text, ev.get("empathetic")))
        done.set()

    session.emit(
        "conversation_item_added",
        ConversationItemAddedEvent(item=ChatMessage(role="user", content=["hi"])),
    )
    session.emit(
        "conversation_item_added",
        ConversationItemAddedEvent(
            item=ChatMessage(role="assistant", content=["Sorry for the wait."])
        ),
    )
    await asyncio.wait_for(done.wait(), timeout=1.0)
    assert seen == [("Sorry for the wait.", 1.0)]
    await guardrail.aclose()


async def test_close_waits_for_a_pending_agent_turn_check() -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 0.0, delay=0.3))  # type: ignore[arg-type]
    seen: list[str] = []

    @guardrail.on_agent_turn(decisions=ABUSIVE)
    def after_reply(ev: GuardrailDecisionEvent) -> None:
        seen.append(ev.input_text)

    session.emit(
        "conversation_item_added",
        ConversationItemAddedEvent(item=ChatMessage(role="assistant", content=["Goodbye."])),
    )
    # the session closes right after its last reply, while the check is still evaluating
    await guardrail.aclose()
    assert seen == ["Goodbye."]


async def test_agent_turn_handler_can_close_the_guardrail() -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 0.0))  # type: ignore[arg-type]
    closed = asyncio.Event()

    @guardrail.on_agent_turn(decisions=ABUSIVE)
    def after_reply(ev: GuardrailDecisionEvent) -> None:
        async def _close() -> None:
            await guardrail.aclose()
            closed.set()

        asyncio.get_running_loop().create_task(_close())

    session.emit(
        "conversation_item_added",
        ConversationItemAddedEvent(item=ChatMessage(role="assistant", content=["Goodbye."])),
    )
    await asyncio.wait_for(closed.wait(), timeout=0.5)


def test_a_check_needs_decisions() -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError):

        @guardrail.on_user_turn(decisions={})
        def before_reply(ev: GuardrailDecisionEvent) -> None:
            return None


async def test_one_guardrail_per_session() -> None:
    session = StubSession()
    first = DecisionGuardrail(session, model=ScriptedModel(lambda _: 0.0))  # type: ignore[arg-type]
    assert session._guardrail is first
    with pytest.raises(RuntimeError, match="already has a DecisionGuardrail"):
        DecisionGuardrail(session, model=ScriptedModel(lambda _: 0.0))  # type: ignore[arg-type]
    assert session._guardrail is first

    # closing frees the slot for a new one
    await first.aclose()
    second = DecisionGuardrail(session, model=ScriptedModel(lambda _: 0.0))  # type: ignore[arg-type]
    assert session._guardrail is second
    await second.aclose()


async def test_eager_state_is_cleared_when_a_turn_ends_before_the_check() -> None:
    session = StubSession()
    model = ScriptedModel(lambda _: 0.0)
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    session.emit(
        "user_input_transcribed", UserInputTranscribedEvent(transcript="first", is_final=True)
    )
    await until(lambda: len(model.inputs) >= 1, "eager request never reached the provider")
    # the turn ends without reaching the check (StopResponse, an error, a cancelled turn)
    guardrail._native.end_turn(None)

    session.emit(
        "user_input_transcribed", UserInputTranscribedEvent(transcript="second", is_final=True)
    )
    await until(lambda: len(model.inputs) >= 2, "eager request never reached the provider")
    await _run_user_turn(session, "second")
    # the next turn's eager input doesn't carry the old text, so its result is reused
    assert model.inputs == ["first", "second"]
    await guardrail.aclose()


async def test_failed_eager_evaluation_is_evaluated_again() -> None:
    class FlakyModel(ScriptedModel):
        async def _evaluate_impl(self, **kwargs: Any) -> DecisionResponse:  # type: ignore[override]
            if not self.inputs:
                self.inputs.append(kwargs["input"])
                raise RuntimeError("provider down")
            return await super()._evaluate_impl(**kwargs)

    session = StubSession()
    model = FlakyModel(_contains("idiot"))
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, on_error="block")
    def before_reply(ev: GuardrailDecisionEvent) -> BlockResponse | None:
        return BlockResponse(say="Please keep it civil.") if ev.get("abusive") > 0.5 else None

    session.emit(
        "user_input_transcribed", UserInputTranscribedEvent(transcript="hello", is_final=True)
    )
    await until(lambda: model.inputs, "eager evaluation")
    # the eager request failed: on_error="block" would block a harmless turn
    assert await _run_user_turn(session, "hello") is None
    assert model.inputs == ["hello", "hello"]
    await guardrail.aclose()


def test_guardrail_checks_require_text_input() -> None:
    model = ScriptedModel(lambda _: 1.0)
    model.capabilities.input_modalities[:] = ["audio"]
    guard = DecisionGuardrail(StubSession(), model=model)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="text input"):
        guard.on_user_turn(decisions=ABUSIVE)(lambda _: None)
    assert not guard._native.enabled("user_turn")


def test_decisions_are_validated_against_the_model_capabilities() -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 0.0))  # type: ignore[arg-type]
    topic = {"topic": decisions.Choice("The topic.", options={"a": "A", "b": "B"})}

    with pytest.raises(ValueError, match="does not support 'choice'"):

        @guardrail.on_user_turn(decisions=topic)
        def before_reply(ev: GuardrailDecisionEvent) -> None:
            return None

    @guardrail.on_agent_turn(decisions=ABUSIVE)
    def after_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    with pytest.raises(ValueError, match="does not support 'choice'"):
        guardrail.update_options(after_reply, decisions=topic)


async def test_eager_checks_skip_realtime_server_turn_detection() -> None:
    session = StubSession()
    # the realtime model ends turns itself: on_user_turn checks never run
    session._rt_turn_detection_enabled = True
    model = ScriptedModel(lambda _: 0.0)
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    for text in ("first turn", "second turn"):
        session.emit(
            "user_input_transcribed", UserInputTranscribedEvent(transcript=text, is_final=True)
        )
    await asyncio.sleep(0)
    assert model.inputs == []
    session._rt_turn_detection_enabled = False
    session.emit(
        "user_input_transcribed", UserInputTranscribedEvent(transcript="next", is_final=True)
    )
    await until(lambda: model.inputs, "next transcript")
    assert model.inputs == ["next"]
    await guardrail.aclose()


async def test_agent_turn_reports_the_message_and_its_speech() -> None:
    session = StubSession()
    session._floor_speech_id = "speech_1"
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 0.0))  # type: ignore[arg-type]
    seen: list[tuple[str | None, str | None]] = []
    done = asyncio.Event()

    @guardrail.on_agent_turn(decisions=ABUSIVE)
    def after_reply(ev: GuardrailDecisionEvent) -> None:
        seen.append((ev.speech_id, ev.item_id))
        done.set()

    session.emit(
        "conversation_item_added",
        ConversationItemAddedEvent(
            item=ChatMessage(id="item_1", role="assistant", content=["Hello."])
        ),
    )
    await asyncio.wait_for(done.wait(), timeout=1.0)
    assert seen == [("speech_1", "item_1")]
    await guardrail.aclose()


async def test_sentence_gate_checks_short_sentences_on_their_own() -> None:
    session = VoiceSession(
        llm=FakeLLM(["Refund approved. Is there anything else I can help you with today?"])
    )
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 0.0))

    @guardrail.on_agent_sentence(decisions=OFF_POLICY)
    def during_reply(ev: GuardrailDecisionEvent) -> BlockResponse | None:
        last = ev.input_text.rstrip().rsplit(". ", 1)[-1]
        return BlockResponse() if last.startswith("Refund") else None

    assert await _speak(session) == []


@pytest.mark.parametrize("on_error, expected", [("allow", None), ("block", BlockResponse())])
async def test_user_turn_without_a_transcript_follows_on_error(
    on_error: Any, expected: Any
) -> None:
    session = StubSession()
    model = ScriptedModel(lambda _: 0.0)
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, on_error=on_error, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    # a realtime model without an STT: the turn reaches the check with no text
    assert await _run_user_turn(session, "") == expected
    assert model.inputs == []
    await guardrail.aclose()


async def test_sentence_gate_splits_streamed_abbreviations_like_the_whole_text() -> None:
    reply = "Okay. U.S. refunds are not permitted. Sorry."
    seen: list[list[str]] = []
    for chunks in ([reply], ["Okay. U", ".S", ". refunds are not permitted. Sorry."]):
        session = VoiceSession(llm=FakeLLM([chunks]))
        model = ScriptedModel(lambda _: 0.0)
        guardrail = DecisionGuardrail(session, model=model)
        guardrail.on_agent_sentence(decisions=OFF_POLICY)(lambda _: None)
        assert await _speak(session) == [reply]
        seen.append(sorted(model.inputs))
    assert seen[0] == seen[1] == ["Okay. U.S. refunds are not permitted.", reply]


@pytest.mark.parametrize(
    ("partial", "final", "expected"),
    [
        ("你好！LiveKit是一个平台。今天", "很好。", ["你好！", "你好！LiveKit是一个平台。"]),
        ("Stop! Okay. U", ".S. refunds are not permitted.", ["Stop!"]),
    ],
)
async def test_sentence_checks_start_before_the_provider_finishes(
    partial: str, final: str, expected: list[str]
) -> None:
    more = Hang()
    session = VoiceSession(llm=FakeLLM([[partial, more, final]]))
    model = ScriptedModel(lambda _: 0.0)
    guardrail = DecisionGuardrail(session, model=model)
    guardrail.on_agent_sentence(decisions=OFF_POLICY)(lambda _: None)
    async with session:
        await session.start(Agent(instructions="Help."))
        speech = session.generate_reply(user_input="hello")
        try:
            await until(lambda: len(model.inputs) >= len(expected), "complete sentence checks")
            assert sorted(model.inputs) == sorted(expected)
        finally:
            more.release()
        await speech
    assert model.inputs[-1] == partial + final
    assert session.history.messages()[-1].text_content == partial + final
