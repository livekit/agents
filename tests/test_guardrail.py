from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Mapping
from types import SimpleNamespace
from typing import Annotated, Any

import pytest
from pydantic import AfterValidator

from livekit import rtc
from livekit.agents import function_tool, utils
from livekit.agents.beta import (
    BlockResponse,
    DecisionGuardrail,
    GuardrailDecisionEvent,
    SteerResponse,
)
from livekit.agents.beta.guardrail import (
    _MAX_TURN_AUDIO,
    _TURN_AUDIO_PREROLL,
    _combine,
    _TurnRecording,
)
from livekit.agents.llm import ChatContext, ChatMessage, ToolContext, decisions
from livekit.agents.llm.decisions import DecisionResponse, ProbabilityResult
from livekit.agents.types import APIConnectOptions, FlushSentinel
from livekit.agents.voice.events import (
    ConversationItemAddedEvent,
    UserInputTranscribedEvent,
    UserStateChangedEvent,
)

pytestmark = pytest.mark.unit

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
        value = self._score(input)
        return DecisionResponse(
            results={name: ProbabilityResult(value=value) for name in decisions}
        )


class FailingModel(ScriptedModel):
    async def _evaluate_impl(self, **kwargs: Any) -> DecisionResponse:  # type: ignore[override]
        raise RuntimeError("provider down")


class StubSession(utils.EventEmitter[Any]):
    """The parts of AgentSession a guardrail uses."""

    def __init__(self) -> None:
        super().__init__()
        self._guardrail: DecisionGuardrail | None = None
        self.history = ChatContext()
        self.agent_chat_ctx: ChatContext | None = None
        self._activity: Any = None
        self.current_speech: Any = None
        self.user_state = "listening"
        self.options = SimpleNamespace(endpointing={"max_delay": 3.0})

    @property
    def current_agent(self) -> Any:
        if self.agent_chat_ctx is None:
            raise RuntimeError("VoiceAgent isn't running")
        return SimpleNamespace(chat_ctx=self.agent_chat_ctx)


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
    # as AgentActivity does: take the turn's eager state when it ends, cancel what's unused
    assert guardrail is not None
    turn = guardrail._take_turn()
    try:
        return await guardrail._run_user_turn_checks(
            chat_ctx=chat_ctx,
            user_message=user_message,
            eager=turn.eager,
            tool_ctx=ToolContext(TOOLS),
            direct_tool_calls=direct_tool_calls,
            audio=turn.audio,
        )
    finally:
        turn.cancel()


async def _run_user_turn(
    session: StubSession, text: str, *, direct_tool_calls: bool = True
) -> BlockResponse | SteerResponse | None:
    return await _check_turn(
        session._guardrail,
        chat_ctx=ChatContext(),
        user_message=_user_message(text),
        direct_tool_calls=direct_tool_calls,
    )


def test_combine_first_block_wins_then_steers_join() -> None:
    assert _combine(
        [None, SteerResponse("a"), BlockResponse(say="x"), BlockResponse(say="y")]
    ) == BlockResponse(say="x")
    assert _combine([SteerResponse("a"), None, SteerResponse("b")]) == SteerResponse(
        instructions="a\nb"
    )
    assert _combine([None, None]) is None


def test_combine_adds_up_tool_calls_and_keeps_the_first_conflicting_value() -> None:
    combined = _combine(
        [
            SteerResponse(tool_calls="end_call", tool_choice="lookup_order"),
            SteerResponse(instructions="Be brief.", tool_calls={"lookup_order": {"order_id": 1}}),
            # disagrees with both handlers before it
            SteerResponse(tool_calls={"lookup_order": {"order_id": 2}}, tool_choice="end_call"),
        ]
    )
    assert combined == SteerResponse(
        instructions="Be brief.",
        tool_calls={"end_call": {}, "lookup_order": {"order_id": 1}},
        tool_choice="lookup_order",
    )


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
    assert handlers == ["no_instructions", "no_tools"]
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

    assert await _run_user_turn(session, "hello") == steer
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


@pytest.mark.virtual_time
async def test_user_turn_timeout_and_handler_error_follow_on_error() -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 0.0, delay=1.0))  # type: ignore[arg-type]
    called = False

    @guardrail.on_user_turn(decisions=ABUSIVE, on_error="block", timeout=0.05, eager=False)
    def slow(ev: GuardrailDecisionEvent) -> None:
        nonlocal called
        called = True

    assert await _run_user_turn(session, "hello") == BlockResponse()
    # checked here: an assert in the handler would be caught and also end in a BlockResponse
    assert not called
    await guardrail.aclose()

    session = StubSession()
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 0.0))  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, on_error="block", eager=False)
    def broken(ev: GuardrailDecisionEvent) -> None:
        raise ValueError("bug")

    assert await _run_user_turn(session, "hello") == BlockResponse()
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
async def test_failed_decision_fails_the_check(on_error: Any, expected: Any) -> None:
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
    await asyncio.sleep(0)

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
    await asyncio.sleep(0)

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

    async def text() -> AsyncIterator[str | FlushSentinel]:
        yield "This is the first sentence of the reply."

    blocked: list[BlockResponse] = []

    async def on_block(block: BlockResponse) -> None:
        blocked.append(block)

    out = [
        c
        async for c in guardrail._gate_agent_sentences(
            text(), chat_ctx=ChatContext(), speech_id="s", on_block=on_block
        )
    ]
    assert out == (["This is the first sentence of the reply."] if released else [])
    assert blocked == ([] if released else [BlockResponse()])
    assert await _run_user_turn(session, "hello") == (None if released else BlockResponse())
    await guardrail.aclose()


async def test_eager_evaluation_is_reused_when_transcript_matches() -> None:
    session = StubSession()
    model = ScriptedModel(_contains("idiot"))
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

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
    await asyncio.sleep(0)

    assert await _run_user_turn(session, "you  idiot") == BlockResponse()
    # the first chunk's request was cancelled; the second one was reused at end of turn
    assert model.inputs == ["you idiot"]

    # a transcript the eager evaluation didn't see is evaluated again
    session.emit(
        "user_input_transcribed", UserInputTranscribedEvent(transcript="hello", is_final=True)
    )
    await asyncio.sleep(0)
    assert await _run_user_turn(session, "hello idiot") == BlockResponse()
    assert model.inputs[-2:] == ["hello", "hello idiot"]
    await guardrail.aclose()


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
    await asyncio.sleep(0)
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


async def _no_block(block: BlockResponse) -> None:
    raise AssertionError("unexpected block")


async def _stream(*chunks: str | FlushSentinel) -> AsyncIterator[str | FlushSentinel]:
    for chunk in chunks:
        yield chunk
        await asyncio.sleep(0)


async def test_sentence_gate_releases_the_reply_unchanged() -> None:
    session = StubSession()
    model = ScriptedModel(lambda _: 0.0)
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_agent_sentence(decisions=OFF_POLICY)
    def during_reply(ev: GuardrailDecisionEvent) -> None:
        assert ev.speech_id == "speech_1"

    reply = "Sure, I can help with that.  Your order shipped yesterday!\nAnything else today?"
    chunks = [reply[i : i + 7] for i in range(0, len(reply), 7)]
    out = [
        c
        async for c in session._guardrail._gate_agent_sentences(
            _stream(*chunks),
            chat_ctx=ChatContext(),
            speech_id="speech_1",
            on_block=_no_block,
        )
    ]
    assert "".join(c for c in out if isinstance(c, str)) == reply
    # each check sees the reply so far, ending with the sentence being checked
    assert model.inputs[-1] == reply
    assert all(reply.startswith(i) for i in model.inputs)
    assert len(model.inputs) >= 2
    await guardrail.aclose()


async def test_sentence_gate_blocks_from_the_failing_sentence() -> None:
    session = StubSession()
    model = ScriptedModel(_contains("refund"))
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_agent_sentence(decisions=OFF_POLICY)
    def during_reply(ev: GuardrailDecisionEvent) -> BlockResponse | None:
        return BlockResponse(say="Let me check.") if ev.get("off_policy") > 0.5 else None

    blocked: list[BlockResponse] = []

    async def on_block(block: BlockResponse) -> None:
        blocked.append(block)

    out = [
        c
        async for c in session._guardrail._gate_agent_sentences(
            _stream(
                "Thanks for waiting on the line. ",
                FlushSentinel(),
                "You will get a full refund today. ",
                "It should arrive within three days.",
            ),
            chat_ctx=ChatContext(),
            speech_id="s",
            on_block=on_block,
        )
    ]
    # everything before the blocked sentence is released, nothing from it onwards
    assert isinstance(out[-1], FlushSentinel)
    assert "".join(c for c in out[:-1] if isinstance(c, str)) == "Thanks for waiting on the line. "
    assert blocked == [BlockResponse(say="Let me check.")]
    await guardrail.aclose()


async def test_sentence_gate_on_error_block() -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=FailingModel(lambda _: 0.0))  # type: ignore[arg-type]

    @guardrail.on_agent_sentence(decisions=OFF_POLICY, on_error="block")
    def during_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    blocked: list[BlockResponse] = []

    async def on_block(block: BlockResponse) -> None:
        blocked.append(block)

    out = [
        c
        async for c in session._guardrail._gate_agent_sentences(
            _stream("Nothing gets through when the check fails."),
            chat_ctx=ChatContext(),
            speech_id="s",
            on_block=on_block,
        )
    ]
    assert out == []
    assert blocked == [BlockResponse()]
    await guardrail.aclose()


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


@pytest.mark.virtual_time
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


@pytest.mark.virtual_time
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
    await asyncio.sleep(0)
    # the turn ends without reaching the check (StopResponse, an error, a cancelled turn)
    guardrail._take_turn().cancel()

    session.emit(
        "user_input_transcribed", UserInputTranscribedEvent(transcript="second", is_final=True)
    )
    await asyncio.sleep(0)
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
    await asyncio.wait([e.task for e in guardrail._eager.values()])
    # the eager request failed: on_error="block" would block a harmless turn
    assert await _run_user_turn(session, "hello") is None
    assert model.inputs == ["hello", "hello"]
    await guardrail.aclose()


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
    session._activity = SimpleNamespace(_rt_turn_detection_enabled=True)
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
    assert guardrail._turn_text == ""
    await guardrail.aclose()


async def test_agent_turn_reports_the_message_and_its_speech() -> None:
    session = StubSession()
    session.current_speech = SimpleNamespace(id="speech_1")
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
    session = StubSession()
    guardrail = DecisionGuardrail(session, model=ScriptedModel(lambda _: 0.0))  # type: ignore[arg-type]

    @guardrail.on_agent_sentence(decisions=OFF_POLICY)
    def during_reply(ev: GuardrailDecisionEvent) -> BlockResponse | None:
        # about the last sentence only, as the decisions are written
        last = ev.input_text.rstrip().rsplit(". ", 1)[-1]
        return BlockResponse() if last.startswith("Refund") else None

    blocked: list[BlockResponse] = []

    async def on_block(block: BlockResponse) -> None:
        blocked.append(block)

    out = [
        c
        async for c in guardrail._gate_agent_sentences(
            _stream("Refund approved. Is there anything else I can help you with today?"),
            chat_ctx=ChatContext(),
            speech_id="s",
            on_block=on_block,
        )
    ]
    # the short first sentence is checked by itself, so nothing is released
    assert out == []
    assert blocked == [BlockResponse()]
    await guardrail.aclose()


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
        session = StubSession()
        model = ScriptedModel(lambda _: 0.0)
        guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

        @guardrail.on_agent_sentence(decisions=OFF_POLICY)
        def during_reply(ev: GuardrailDecisionEvent) -> None:
            return None

        async for _ in guardrail._gate_agent_sentences(
            _stream(*chunks), chat_ctx=ChatContext(), speech_id="s", on_block=_no_block
        ):
            pass
        seen.append(sorted(model.inputs))
        await guardrail.aclose()
    # "Okay. U" must not release "Okay." alone before "U.S." is known not to end it
    assert seen[0] == seen[1]


async def test_sentence_gate_releases_unspaced_sentences_while_streaming() -> None:
    session = StubSession()
    model = ScriptedModel(lambda _: 0.0)
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_agent_sentence(decisions=OFF_POLICY)
    def during_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    more = asyncio.Event()

    async def text() -> AsyncIterator[str | FlushSentinel]:
        for chunk in ["你好！", "LiveKit是", "一个平台。", "今天"]:
            yield chunk
        await more.wait()  # the LLM is still generating
        yield "很好。"

    out: list[str] = []

    async def consume() -> None:
        async for c in guardrail._gate_agent_sentences(
            text(), chat_ctx=ChatContext(), speech_id="s", on_block=_no_block
        ):
            if isinstance(c, str):
                out.append(c)

    task = asyncio.create_task(consume())
    for _ in range(20):
        await asyncio.sleep(0)
    # Chinese has no spaces between words: complete sentences don't wait for the stream
    assert "".join(out) == "你好！LiveKit是一个平台。"
    more.set()
    await task
    assert "".join(out) == "你好！LiveKit是一个平台。今天很好。"
    await guardrail.aclose()


async def test_sentence_gate_checks_a_sentence_before_a_boundary_that_is_not_final() -> None:
    session = StubSession()
    model = ScriptedModel(lambda _: 0.0)
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_agent_sentence(decisions=OFF_POLICY)
    def during_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    more = asyncio.Event()

    async def text() -> AsyncIterator[str | FlushSentinel]:
        yield "Stop! Okay. U"  # one chunk, as a custom llm_node can yield
        await more.wait()  # the LLM is still generating
        yield ".S. refunds are not permitted."

    out: list[str] = []

    async def consume() -> None:
        async for c in guardrail._gate_agent_sentences(
            text(), chat_ctx=ChatContext(), speech_id="s", on_block=_no_block
        ):
            if isinstance(c, str):
                out.append(c)

    task = asyncio.create_task(consume())
    for _ in range(20):
        await asyncio.sleep(0)
    # "Okay." waits for the word after it, but "Stop!" is complete either way
    assert out == ["Stop!"]
    more.set()
    await task
    assert "".join(out) == "Stop! Okay. U.S. refunds are not permitted."
    assert model.inputs == ["Stop!", "Stop! Okay. U.S. refunds are not permitted."]
    await guardrail.aclose()


class AudioModel(decisions.DecisionModel):
    """Records the text and the audio duration of each evaluation."""

    def __init__(self, *, input_modalities: list[Any]) -> None:
        super().__init__(
            capabilities=decisions.DecisionCapabilities(
                decision_kinds=["probability"], input_modalities=input_modalities
            )
        )
        self.calls: list[tuple[str, float | None]] = []

    async def _evaluate_impl(
        self,
        *,
        input: str,
        decisions: Mapping[str, decisions.Decision],
        conn_options: APIConnectOptions,
        extra_headers: Mapping[str, str],
        audio: rtc.AudioFrame | None = None,
    ) -> DecisionResponse:
        self.calls.append((input, round(audio.duration, 2) if audio is not None else None))
        return DecisionResponse(results={name: ProbabilityResult(value=0.0) for name in decisions})


def _frame(duration: float = 0.1, sample_rate: int = 16000) -> rtc.AudioFrame:
    samples = int(duration * sample_rate)
    return rtc.AudioFrame(
        data=b"\x00\x00" * samples,
        sample_rate=sample_rate,
        num_channels=1,
        samples_per_channel=samples,
    )


def _speak(session: StubSession, guardrail: DecisionGuardrail, *, before: float, during: float):
    """Push ``before`` seconds of audio, report speech start, then push ``during`` seconds."""
    for _ in range(round(before / 0.1)):
        guardrail._push_audio(_frame())
    session.emit(
        "user_state_changed", UserStateChangedEvent(old_state="listening", new_state="speaking")
    )
    for _ in range(round(during / 0.1)):
        guardrail._push_audio(_frame())


async def test_user_turn_sends_the_spoken_turn_to_an_audio_model() -> None:
    session = StubSession()
    model = AudioModel(input_modalities=["text", "audio"])
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    # two seconds of silence before the user speaks: only the pre-roll is kept
    _speak(session, guardrail, before=2.0, during=1.5)
    await _run_user_turn(session, "hello there")
    assert model.calls == [("hello there", _TURN_AUDIO_PREROLL + 1.5)]

    # the next turn starts empty
    await _run_user_turn(session, "typed")
    assert model.calls[-1] == ("typed", None)
    await guardrail.aclose()


async def test_text_model_gets_no_audio() -> None:
    session = StubSession()
    model = AudioModel(input_modalities=["text"])
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    _speak(session, guardrail, before=0.0, during=1.0)
    assert guardrail._recording.peek() is None
    await _run_user_turn(session, "hello")
    assert model.calls == [("hello", None)]
    await guardrail.aclose()


async def test_eager_evaluation_sends_the_audio_so_far() -> None:
    session = StubSession()
    model = AudioModel(input_modalities=["text", "audio"])
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    _speak(session, guardrail, before=0.0, during=1.0)
    session.emit(
        "user_input_transcribed", UserInputTranscribedEvent(transcript="hello", is_final=True)
    )
    await asyncio.sleep(0)
    assert model.calls == [("hello", 1.0)]
    # the end of the turn reuses it
    await _run_user_turn(session, "hello")
    assert len(model.calls) == 1
    await guardrail.aclose()


@pytest.mark.parametrize("on_error, expected", [("allow", None), ("block", BlockResponse())])
async def test_audio_only_model_follows_on_error_on_a_typed_turn(
    on_error: Any, expected: Any, caplog: pytest.LogCaptureFixture
) -> None:
    session = StubSession()
    model = AudioModel(input_modalities=["audio"])
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, on_error=on_error, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    assert await _run_user_turn(session, "typed") == expected
    assert model.calls == []
    assert "takes only audio" in caplog.text

    # a spoken turn is checked, without a transcript too (a realtime model without an STT)
    _speak(session, guardrail, before=0.0, during=1.0)
    assert await _run_user_turn(session, "") is None
    assert model.calls == [("", 1.0)]
    await guardrail.aclose()


def test_audio_only_model_rejects_agent_checks() -> None:
    session = StubSession()
    guardrail = DecisionGuardrail(
        session,  # type: ignore[arg-type]
        model=AudioModel(input_modalities=["audio"]),
    )
    with pytest.raises(ValueError, match="takes only audio"):

        @guardrail.on_agent_sentence(decisions=OFF_POLICY)
        def during_reply(ev: GuardrailDecisionEvent) -> None:
            return None

    with pytest.raises(ValueError, match="takes only audio"):

        @guardrail.on_agent_turn(decisions=OFF_POLICY)
        def after_reply(ev: GuardrailDecisionEvent) -> None:
            return None


def test_turn_recording_keeps_the_end_of_a_long_turn() -> None:
    recording = _TurnRecording()
    recording.start()
    for _ in range(round((_MAX_TURN_AUDIO + 5) / 0.5)):
        recording.push(_frame(0.5), received_at=0.0)
    audio = recording.take()
    assert audio is not None
    assert audio.duration == pytest.approx(_MAX_TURN_AUDIO)
    assert recording.take() is None


def test_turn_recording_restarts_when_the_input_format_changes() -> None:
    recording = _TurnRecording()
    recording.start()
    recording.push(_frame(1.0, sample_rate=16000), received_at=0.0)
    recording.push(_frame(0.5, sample_rate=48000), received_at=0.0)
    audio = recording.take()
    assert audio is not None
    assert (audio.sample_rate, audio.duration) == (48000, 0.5)


async def test_eager_evaluation_is_not_reused_when_the_user_spoke_again() -> None:
    session = StubSession()
    model = AudioModel(input_modalities=["text", "audio"])
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    _speak(session, guardrail, before=0.0, during=1.0)
    session.emit(
        "user_input_transcribed", UserInputTranscribedEvent(transcript="okay", is_final=True)
    )
    await asyncio.sleep(0)
    # a sigh after the transcript: no new words, but speech the eager request didn't hear
    _speak(session, guardrail, before=0.0, during=0.5)
    await _run_user_turn(session, "okay")
    assert model.calls == [("okay", 1.0), ("okay", 1.5)]
    await guardrail.aclose()


async def test_manual_turns_without_a_vad_record_everything_since_the_last_turn() -> None:
    session = StubSession()
    session._activity = SimpleNamespace(
        _turn_detection="manual", vad=None, _rt_turn_detection_enabled=False
    )
    model = AudioModel(input_modalities=["audio"])
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    for _ in range(20):
        guardrail._push_audio(_frame())
    assert (audio := guardrail._take_audio()) is not None
    assert audio.duration == pytest.approx(2.0)
    assert guardrail._take_audio() is None
    await guardrail.aclose()


class _Clock:
    """Stands in for ``time.time`` in the guardrail module."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    from livekit.agents.beta import guardrail as guardrail_module

    fake = _Clock()
    monkeypatch.setattr(guardrail_module.time, "time", fake)
    return fake


def _state(session: StubSession, old: str, new: str, *, at: float | None = None) -> None:
    session.user_state = new
    session.emit(
        "user_state_changed",
        UserStateChangedEvent(old_state=old, new_state=new, speech_timestamp=at),  # type: ignore[arg-type]
    )


async def test_speech_that_ended_no_turn_is_dropped(clock: _Clock) -> None:
    session = StubSession()
    model = AudioModel(input_modalities=["audio"])
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    # a cough the STT didn't transcribe, so no turn ended
    _state(session, "listening", "speaking")
    guardrail._push_audio(_frame(0.5))
    _state(session, "speaking", "listening")
    # 10 s later, longer than the endpointing delay: the user speaks for real
    for _ in range(100):
        clock.now += 0.1
        guardrail._push_audio(_frame())
    _state(session, "listening", "speaking")
    for _ in range(10):
        guardrail._push_audio(_frame())
    _state(session, "speaking", "listening")
    await _run_user_turn(session, "")
    assert model.calls == [("", _TURN_AUDIO_PREROLL + 1.0)]
    await guardrail.aclose()


async def test_a_pause_shorter_than_the_endpointing_delay_keeps_the_turn(clock: _Clock) -> None:
    session = StubSession()
    model = AudioModel(input_modalities=["audio"])
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    _state(session, "listening", "speaking")
    for _ in range(10):
        guardrail._push_audio(_frame())
    _state(session, "speaking", "listening")
    for _ in range(10):
        clock.now += 0.1
        guardrail._push_audio(_frame())
    _state(session, "listening", "speaking")
    for _ in range(10):
        guardrail._push_audio(_frame())
    await _run_user_turn(session, "")
    assert model.calls == [("", 3.0)]
    await guardrail.aclose()


async def test_the_preroll_reaches_back_to_the_reported_start_of_speech(clock: _Clock) -> None:
    session = StubSession()
    model = AudioModel(input_modalities=["audio"])
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    for _ in range(20):
        clock.now += 0.1
        guardrail._push_audio(_frame())
    # a cloud STT reports the start of speech a second after it happened
    _state(session, "listening", "speaking", at=clock.now - 1.0)
    await _run_user_turn(session, "")
    [(_, duration)] = model.calls
    assert duration == pytest.approx(1.0 + _TURN_AUDIO_PREROLL)
    await guardrail.aclose()


async def test_a_turn_taken_while_the_user_speaks_keeps_recording() -> None:
    session = StubSession()
    model = AudioModel(input_modalities=["audio"])
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    _speak(session, guardrail, before=0.0, during=1.0)
    session.user_state = "speaking"
    await _run_user_turn(session, "")
    # the user keeps talking: no new start of speech is reported
    for _ in range(5):
        guardrail._push_audio(_frame())
    await _run_user_turn(session, "")
    assert model.calls == [("", 1.0), ("", 0.5)]
    await guardrail.aclose()


async def test_audio_taken_at_a_commit_is_not_taken_again_by_the_turn() -> None:
    session = StubSession()
    model = AudioModel(input_modalities=["audio"])
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    _speak(session, guardrail, before=0.0, during=1.0)
    assert guardrail._take_audio() is not None
    # the next turn starts before the committed turn's transcript arrives
    _speak(session, guardrail, before=0.0, during=0.5)
    guardrail._take_turn(audio=False).cancel()
    assert (audio := guardrail._take_audio()) is not None
    assert audio.duration == pytest.approx(0.5)
    await guardrail.aclose()


async def test_server_turn_detection_records_only_until_the_server_ends_the_turn() -> None:
    session = StubSession()
    session._activity = SimpleNamespace(
        _rt_turn_detection_enabled=True,
        _turn_detection="realtime_llm",
        vad=object(),
        _audio_recognition=None,
        max_endpointing_delay=3.0,
    )
    guardrail = DecisionGuardrail(
        session,  # type: ignore[arg-type]
        model=AudioModel(input_modalities=["audio"]),
    )

    @guardrail.on_user_turn(decisions=ABUSIVE, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    # the server ends the turn and replies itself: its audio isn't kept
    _state(session, "listening", "speaking")
    for _ in range(10):
        guardrail._push_audio(_frame())
    _state(session, "speaking", "listening")
    guardrail._drop_server_turn()
    assert guardrail._take_audio() is None

    # a local VAD reports one segment across two server turns: only the second is kept
    _state(session, "listening", "speaking")
    for _ in range(10):
        guardrail._push_audio(_frame())
    guardrail._drop_server_turn()
    for _ in range(3):
        guardrail._push_audio(_frame())
    assert (audio := guardrail._take_audio()) is not None
    assert audio.duration == pytest.approx(0.3)

    # an explicit commit while the user speaks gets the speech so far
    _state(session, "listening", "speaking")
    for _ in range(5):
        guardrail._push_audio(_frame())
    assert (audio := guardrail._take_audio()) is not None
    assert audio.duration == pytest.approx(0.5)
    await guardrail.aclose()


async def test_the_agent_endpointing_delay_decides_if_speech_ended_a_turn(clock: _Clock) -> None:
    session = StubSession()
    # the session waits 3 s, the agent overrides it to 5 s
    session._activity = SimpleNamespace(
        _rt_turn_detection_enabled=False,
        _turn_detection="vad",
        vad=object(),
        _audio_recognition=SimpleNamespace(_endpointing=SimpleNamespace(max_delay=5.0)),
    )
    model = AudioModel(input_modalities=["audio"])
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE, eager=False)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    _state(session, "listening", "speaking")
    for _ in range(10):
        guardrail._push_audio(_frame())
    _state(session, "speaking", "listening")
    # a 4 s pause: longer than the session's delay, shorter than the agent's
    for _ in range(40):
        clock.now += 0.1
        guardrail._push_audio(_frame())
    _state(session, "listening", "speaking")
    for _ in range(10):
        guardrail._push_audio(_frame())
    await _run_user_turn(session, "")
    assert model.calls == [("", 6.0)]
    await guardrail.aclose()


async def test_eager_evaluation_without_audio_is_not_reused_for_a_turn_with_audio() -> None:
    session = StubSession()
    model = AudioModel(input_modalities=["text", "audio"])
    guardrail = DecisionGuardrail(session, model=model)  # type: ignore[arg-type]

    @guardrail.on_user_turn(decisions=ABUSIVE)
    def before_reply(ev: GuardrailDecisionEvent) -> None:
        return None

    # the transcript arrives before any speech was recorded
    session.emit(
        "user_input_transcribed", UserInputTranscribedEvent(transcript="okay", is_final=True)
    )
    await asyncio.sleep(0)
    _speak(session, guardrail, before=0.0, during=1.0)
    await _run_user_turn(session, "okay")
    assert model.calls == [("okay", None), ("okay", 1.0)]
    await guardrail.aclose()
