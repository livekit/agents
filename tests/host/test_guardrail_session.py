from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Literal

import pytest

from livekit import rtc
from livekit.agents import (
    AMD,
    Agent,
    ModelSettings,
    RunContext,
    ToolResult,
    VoiceSession,
    function_tool,
    llm,
    stt,
)
from livekit.agents.beta import (
    BlockResponse,
    DecisionGuardrail,
    GuardrailDecisionEvent,
    SteerResponse,
)
from livekit.agents.types import FlushSentinel
from tests.fakes import (
    FakeAudioInput,
    FakeAudioOutput,
    FakeLLM,
    FakeRealtime,
    FakeSTT,
    FakeTTS,
    FakeVAD,
    Hang,
    tool_call,
    until,
)
from tests.host.test_guardrail import ScriptedModel
from tests.host.test_stt_speech import EN, _Provider

CHECK = {"flag": llm.Probability("Should this turn be reviewed?")}


def messages(session: VoiceSession) -> list[str | None]:
    return [m.text_content for m in session.history.messages()]


async def test_typed_input_is_checked_once_and_observed_after_playout() -> None:
    model = FakeLLM(["Allowed."])
    session = VoiceSession(llm=model)
    guard = DecisionGuardrail(session, model=ScriptedModel(lambda text: float("block" in text)))
    seen: list[GuardrailDecisionEvent] = []

    @guard.on_user_turn(decisions=CHECK)
    def before(ev: GuardrailDecisionEvent) -> BlockResponse | None:
        return BlockResponse("No.") if ev.get("flag") else None

    guard.on_agent_turn(decisions=CHECK)(seen.append)
    async with session:
        await session.start(Agent(instructions="Help."))
        await session.generate_reply(user_input="block")
        await session.generate_reply(user_input="hello")
    assert messages(session) == ["block", "No.", "hello", "Allowed."]
    assert len(model.requests) == 1
    assert [ev.input_text for ev in seen] == ["No.", "Allowed."]
    assert [ev.item_id for ev in seen] == [
        m.id for m in session.history.messages() if m.role == "assistant"
    ]
    assert session.guardrail is None


async def test_sentence_block_releases_only_the_allowed_prefix_and_replacement() -> None:
    tts = FakeTTS()
    session = VoiceSession(llm=FakeLLM(["Hello! A refund is guaranteed. More."]), tts=tts)
    session.output.audio = FakeAudioOutput()
    guard = DecisionGuardrail(session, model=ScriptedModel(lambda text: float("refund" in text)))

    @guard.on_agent_sentence(decisions=CHECK)
    def sentence(ev: GuardrailDecisionEvent) -> BlockResponse | None:
        return BlockResponse("Let me check.") if ev.get("flag") else None

    async with session:
        await session.start(Agent(instructions="Help."))
        result = await session._run(user_input="hello")
        assert [m.text_content for m in result.new_messages() if m.type == "message"] == [
            "hello",
            "Hello!",
            "Let me check.",
        ]
    assert messages(session) == ["hello", "Hello!", "Let me check."]
    assert "".join(tts.texts) == "Hello!Let me check."


@pytest.mark.parametrize("replacement", [None, "Let me check."])
async def test_sentence_block_stops_tool_followup(replacement: str | None) -> None:
    called: list[str] = []

    @function_tool
    async def lookup() -> str:
        """Read the booking."""
        called.append("lookup")
        return "Booked."

    # The tool is already dispatched when the sentence verdict arrives.
    delta = llm.ChoiceDelta(
        role="assistant", content="Thanks. Refund guaranteed.", tool_calls=[tool_call("lookup")]
    )
    model = FakeLLM([llm.ChatChunk(id="reply", delta=delta), "Unexpected follow-up."])
    session = VoiceSession(llm=model)
    guard = DecisionGuardrail(session, model=ScriptedModel(lambda text: float("Refund" in text)))

    @guard.on_agent_sentence(decisions=CHECK)
    def check(ev: GuardrailDecisionEvent) -> BlockResponse | None:
        return BlockResponse(replacement) if ev.get("flag") else None

    async with session:
        await session.start(Agent(instructions="Help.", tools=[lookup]))
        await session.generate_reply(user_input="refund")
        await session.wait_for_idle()
    assert called == ["lookup"]
    assert len(model.requests) == 1
    assert messages(session) == ["refund", "Thanks.", *([replacement] if replacement else [])]
    [output] = [i for i in session.history.items if i.type == "function_call_output"]
    assert "Booked." in output.output
    assert not output.reply_required


@pytest.mark.parametrize("block", [False, True])
async def test_spoken_turn_checks_hook_edits_before_adopting_a_reply(block: bool) -> None:
    model = FakeLLM(lambda _: "Answer.")
    session = VoiceSession(
        vad=FakeVAD(),
        stt=FakeSTT(["hello"]),
        llm=model,
        tts=FakeTTS(),
        turn_handling={"turn_detection": None, "endpointing": {"min_delay": 0.1}},
        aec_warmup_duration=None,
    )
    audio = FakeAudioInput()
    session.input.audio = audio
    session.output.audio = FakeAudioOutput()
    guard = DecisionGuardrail(session, model=ScriptedModel(lambda _: 1.0))

    @session.on_user_turn_completed
    async def edit(ctx: RunContext, history: llm.ChatContext, message: llm.ChatMessage) -> None:
        message.content = ["edited"]

    @guard.on_user_turn(decisions=CHECK)
    def check(ev: GuardrailDecisionEvent) -> BlockResponse | SteerResponse:
        assert ev.input_text == "edited"
        return BlockResponse("No.") if block else SteerResponse("Only this turn.")

    async with session:
        await session.start(Agent(instructions="Help."))
        audio.speak(0.4)
        await until(lambda: len(messages(session)) >= 2, "no reply")
    assert messages(session) == ["edited", "No." if block else "Answer."]
    if not block:
        assert any(
            "Only this turn." in (m.text_content or "") for m in model.requests[-1].messages()
        )


@pytest.mark.parametrize(
    "during_hook, original, final",
    [
        pytest.param(True, "allow", "block", id="during_hook"),
        pytest.param(True, "block", "allow", id="stale_block"),
        pytest.param(False, "allow", "block", id="after_reply_started"),
    ],
)
async def test_corrected_words_are_checked_before_replying(
    during_hook: bool, original: str, final: str
) -> None:
    provider = _Provider()
    reply = Hang()
    model = FakeLLM(["Answer."] if during_hook else [reply, "Answer."])
    session = VoiceSession(
        llm=model,
        stt=provider,
        turn_handling={"turn_detection": "manual", "preemptive_generation": {"enabled": False}},
    )
    session.input.audio = FakeAudioInput()
    checker = ScriptedModel(lambda text: float("block" in text))
    guard = DecisionGuardrail(session, model=checker)
    heard: list[str] = []
    session.on("user_input_transcribed", lambda ev: heard.append(ev.transcript))
    hooks: list[str | None] = []
    release = asyncio.Event()

    @session.on_user_turn_completed
    async def on_turn(ctx: RunContext, history: llm.ChatContext, message: llm.ChatMessage) -> None:
        hooks.append(message.text_content)
        if during_hook:
            await release.wait()

    @guard.on_user_turn(decisions=CHECK, eager=False)
    def check(ev: GuardrailDecisionEvent) -> BlockResponse | None:
        return BlockResponse("No.") if ev.get("flag") else None

    async with session:
        await session.start(Agent(instructions="Help."))
        provider.reports.put_nowait(stt.SpeechStarted())
        provider.reports.put_nowait(stt.Transcript(original, EN))
        await until(lambda: original in heard, "no interim")
        await session._commit_user_turn(transcript_timeout=0, stt_flush_duration=0)
        try:
            await until(lambda: hooks if during_hook else reply.started.is_set(), "turn stalled")
            provider.reports.put_nowait(stt.Transcript(final, EN, final=True))
            if during_hook:
                # The next interim proves the final reached the driver while the hook was parked.
                provider.reports.put_nowait(stt.SpeechEnded())
                provider.reports.put_nowait(stt.SpeechStarted())
                provider.reports.put_nowait(stt.Transcript("next", EN))
                await until(lambda: "next" in heard, "final did not reach the driver")
                session._clear_user_turn()
        finally:
            release.set()
        await until(lambda: len(messages(session)) >= 2, "no reply")

    assert hooks == [original]
    assert checker.inputs == [original, final]
    assert messages(session) == [final, "No." if final == "block" else "Answer."]
    assert [
        next(m.text_content for m in request.messages() if m.role == "user")
        for request in model.requests
    ] == ([] if during_hook and final == "block" else ["allow"])


@pytest.mark.parametrize("case", ["history", "completed", "in_flight", "changed_args"])
async def test_corrected_reply_keeps_hook_history_and_direct_calls(case: str) -> None:
    calls: list[int] = []
    release = asyncio.Event()
    reply = Hang()

    @function_tool
    async def book(order: int) -> str:
        """Book the order."""
        calls.append(order)
        if case == "in_flight":
            await release.wait()
        return f"Booked order {order}."

    provider = _Provider()
    model = FakeLLM(["Answer."] if case == "in_flight" else [reply, "Answer."])
    session = VoiceSession(
        llm=model,
        stt=provider,
        turn_handling={"turn_detection": "manual", "preemptive_generation": {"enabled": False}},
    )
    session.input.audio = FakeAudioInput()
    heard: list[str] = []
    session.on("user_input_transcribed", lambda ev: heard.append(ev.transcript))
    checker = ScriptedModel(lambda text: float("verified" in text))
    guard = DecisionGuardrail(session, model=checker)
    hooks: list[str | None] = []

    @session.on_user_turn_completed
    async def edit(ctx: RunContext, history: llm.ChatContext, message: llm.ChatMessage) -> None:
        hooks.append(message.text_content)
        history.add_message(role="assistant", content="Order verified.")

    @guard.on_user_turn(decisions=CHECK, input="history", eager=False)
    def check(ev: GuardrailDecisionEvent) -> BlockResponse | SteerResponse | None:
        if case == "history":
            return None if ev.get("flag") else BlockResponse("Missing context.")
        return SteerResponse(tool_calls={"book": {"order": 43 if "43" in ev.input_text else 42}})

    final = "book 43" if case == "changed_args" else "book please"
    async with session:
        await session.start(Agent(instructions="Help.", tools=[book]))
        provider.reports.put_nowait(stt.SpeechStarted())
        provider.reports.put_nowait(stt.Transcript("book", EN))
        await until(lambda: "book" in heard, "no interim")
        await session._commit_user_turn(transcript_timeout=0, stt_flush_duration=0)
        try:
            if case == "in_flight":
                await until(lambda: calls, "tool never started")
            else:
                await until(reply.started.is_set, "first reply never started")
            provider.reports.put_nowait(stt.Transcript(final, EN, final=True))
            await until(lambda: final in messages(session), "no corrected turn")
            release.set()
            await until(lambda: len(messages(session)) >= 2, "no corrected reply")
        finally:
            release.set()
            reply.release()

    assert hooks == ["book"]
    assert calls == {"history": [], "changed_args": [42, 43]}.get(case, [42])
    assert checker.inputs == [
        f"assistant: Order verified.\nuser: {text}" for text in ("book", final)
    ]
    assert messages(session) == [final, "Answer."]
    if case == "history":
        assert any(m.text_content == "Order verified." for m in model.requests[-1].messages())
    else:
        outputs = [i.output for i in model.requests[-1].items if i.type == "function_call_output"]
        assert any("Booked order 42." in output for output in outputs)


@pytest.mark.parametrize(
    "case",
    [
        "foreground",
        "idle",
        "cancel",
        "interrupt",
        "protected",
        "force_interrupt",
        "silent",
        "no_reply",
        "forced",
    ],
)
async def test_corrected_turn_waits_for_direct_tools(case: str) -> None:
    protected = case in ("protected", "force_interrupt")
    provider = _Provider()
    model = FakeLLM(["Answer."])
    session = VoiceSession(
        llm=model,
        stt=provider,
        tts=FakeTTS(),
        turn_handling={
            "turn_detection": "manual",
            "preemptive_generation": {"enabled": False},
            "interruption": {"enabled": not protected},
        },
    )
    session.input.audio = FakeAudioInput()
    heard: list[str] = []
    speeches = []
    session.on("user_input_transcribed", lambda ev: heard.append(ev.transcript))
    session.on("speech_created", lambda ev: speeches.append(ev.speech_handle))
    release = asyncio.Event()
    calls: list[str] = []
    checker = ScriptedModel(lambda _: 1.0)
    guard = DecisionGuardrail(session, model=checker)

    @function_tool
    async def mark(ctx: RunContext) -> str | ToolResult | None:
        """Mark the request received."""
        calls.append("mark")
        await release.wait()
        if case == "idle":
            assert ctx.live_session is session
            await ctx.live_session.wait_for_idle()
            await ctx.live_session.say("Received.")
            return "Marked."
        if case == "foreground":
            async with ctx.foreground() as live:
                await live.say("Received.")
            return "Marked."
        if protected or case in ("cancel", "interrupt"):
            return "Marked."
        if case == "no_reply":
            return ToolResult("Marked.", reply_required=False)
        return None

    @guard.on_user_turn(decisions=CHECK, eager=False)
    def check(ev: GuardrailDecisionEvent) -> SteerResponse:
        force = (case == "forced" and ev.input_text == "mark it") or (
            case == "no_reply" and ev.input_text == "mark"
        )
        return SteerResponse(tool_calls=["mark"], tool_choice="mark" if force else None)

    async with session:
        await session.start(Agent(instructions="Help.", tools=[mark]))
        provider.reports.put_nowait(stt.SpeechStarted())
        provider.reports.put_nowait(stt.Transcript("mark", EN))
        await until(lambda: "mark" in heard, "no interim")
        await session._commit_user_turn(transcript_timeout=0, stt_flush_duration=0)
        try:
            await until(lambda: calls, "tool never started")
            provider.reports.put_nowait(stt.Transcript("mark it", EN, final=True))
            await until(lambda: len(speeches) == 2, "no replacement speech")
            corrected = speeches[1]
            if case in ("foreground", "idle"):
                # The host asks first, but only the tool can pass before the correction finishes.
                asyncio.get_running_loop().call_soon(release.set)
                async with asyncio.timeout(3):
                    await session.wait_for_idle()
                assert corrected.done()
            elif case == "cancel":
                corrected.interrupt()
            elif case == "protected":
                with pytest.raises(RuntimeError, match="does not allow interruptions"):
                    await session.interrupt()
            elif case in ("interrupt", "force_interrupt"):
                await session.interrupt(force=case == "force_interrupt")
        finally:
            release.set()
        async with asyncio.timeout(3):
            await corrected
            await speeches[0]

    assert calls == ["mark"]
    interrupted = case in ("cancel", "interrupt", "force_interrupt")
    assert corrected.interrupted == interrupted
    assert checker.inputs == (["mark"] if interrupted else ["mark", "mark it"])
    expected = {
        "foreground": ["Received.", "Answer."],
        "idle": ["Received.", "Answer."],
        "protected": ["Answer."],
        "forced": ["Answer."],
    }.get(case, [])
    assert messages(session) == ["mark it", *expected]
    assert len(model.requests) == int(bool(expected))


@pytest.mark.parametrize("required, returns", [(False, True), (False, False), (True, False)])
async def test_steered_calls_use_the_regular_executor(
    required: bool, returns: bool, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[int] = []

    @function_tool
    async def lookup(order: int) -> str | None:
        """Look up the order."""
        calls.append(order)
        return "Shipped." if returns else None

    model = FakeLLM(["Answer."])
    session = VoiceSession(llm=model)
    guard = DecisionGuardrail(session, model=ScriptedModel(lambda _: 1.0))

    @guard.on_user_turn(decisions=CHECK)
    def check(ev: GuardrailDecisionEvent) -> SteerResponse:
        return SteerResponse(
            "Be brief.",
            tool_calls={"lookup": {"order": 42}},
            tool_choice="lookup" if required else None,
        )

    async with session:
        await session.start(Agent(instructions="Help.", tools=[lookup]))
        await session.generate_reply(user_input="order")
    assert calls == [42]
    assert len(model.requests) == int(required or returns)
    assert ("no reply was generated after the direct tool calls" in caplog.text) == (
        not required and not returns
    )
    assert [
        m.type
        for m in session.history.items
        if m.type in ("message", "function_call", "function_call_output")
    ][:3] == [
        "message",
        "function_call",
        "function_call_output",
    ]
    if required or returns:
        assert any("Be brief." in (m.text_content or "") for m in model.requests[-1].messages())


async def test_a_steered_handoff_uses_the_new_agents_tools_on_the_next_turn() -> None:
    model = FakeLLM(["Your balance is zero."])
    desk = Agent(name="desk", instructions="Route calls.")
    billing = Agent(name="billing", instructions="Check balances.")
    calls: list[str] = []

    @desk.tool
    async def transfer(ctx: RunContext) -> None:
        """Transfer to billing."""
        calls.append("transfer")
        assert ctx.live_session is not None
        ctx.live_session.update_agent(billing)

    @billing.tool
    async def balance() -> str:
        """Look up the balance."""
        calls.append("balance")
        return "Zero."

    session = VoiceSession(llm=model)
    guard = DecisionGuardrail(session, model=ScriptedModel(lambda _: 1.0))

    @guard.on_user_turn(decisions=CHECK, on_error="block")
    def steer(ev: GuardrailDecisionEvent) -> SteerResponse:
        return SteerResponse(tool_calls=ev.input_text)

    async with session:
        await session.start(desk)
        await session.generate_reply(user_input="transfer")
        await until(lambda: session.current_agent is billing, "handoff never completed")
        await session.wait_for_idle()
        assert calls == ["transfer"]
        assert not model.requests
        # A removed tool is refused. A newly available tool can run on the same guardrail.
        await session.generate_reply(user_input="transfer")
        await session.generate_reply(user_input="balance")

    assert calls == ["transfer", "balance"]
    assert len(model.requests) == 1
    assert messages(session) == ["transfer", "transfer", "balance", "Your balance is zero."]
    assert [item.name for item in session.history.items if item.type == "function_call"] == calls


@pytest.mark.parametrize(
    "steer", [SteerResponse(tool_calls="lookup"), SteerResponse(tool_choice="lookup")]
)
@pytest.mark.parametrize("on_error", ["allow", "block"])
async def test_a_steer_cannot_use_a_tool_hidden_during_on_enter(
    steer: SteerResponse, on_error: Literal["allow", "block"]
) -> None:
    calls: list[str] = []
    greeted = asyncio.Event()

    @function_tool(flags=llm.ToolFlag.IGNORE_ON_ENTER)
    async def lookup() -> str:
        """Look up the balance."""
        calls.append("lookup")
        return "Zero."

    agent = Agent(instructions="Help.", tools=[lookup])

    @agent.on_enter
    async def greet(session: VoiceSession) -> None:
        await session.generate_reply(user_input="balance")
        greeted.set()

    model = FakeLLM(["Unsteered."])
    session = VoiceSession(llm=model)
    guard = DecisionGuardrail(session, model=ScriptedModel(lambda _: 1.0))

    @guard.on_user_turn(decisions=CHECK, on_error=on_error)
    def check(ev: GuardrailDecisionEvent) -> SteerResponse:
        return steer

    async with session:
        await session.start(agent)
        await until(greeted.is_set, "greeting never settled")

    assert calls == []
    assert messages(session) == (["balance", "Unsteered."] if on_error == "allow" else ["balance"])
    assert not any(item.type == "function_call" for item in session.history.items)


@pytest.mark.parametrize("on_error", ["allow", "block"])
async def test_reply_tool_filter_applies_to_the_entire_steer_for_one_turn(
    on_error: Literal["allow", "block"],
) -> None:
    calls: list[str] = []

    @function_tool
    async def lookup() -> str:
        """Look up the order."""
        calls.append("lookup")
        return "Shipped."

    @function_tool
    async def track() -> str:
        """Track the package."""
        calls.append("track")
        return "In transit."

    model = FakeLLM(lambda _: "Answer.")
    session = VoiceSession(llm=model)
    guard = DecisionGuardrail(session, model=ScriptedModel(lambda _: 1.0))

    @guard.on_user_turn(decisions=CHECK, on_error=on_error)
    def steer(ev: GuardrailDecisionEvent) -> SteerResponse:
        return SteerResponse(tool_calls=["lookup", "track"])

    async with session:
        await session.start(Agent(instructions="Help.", tools=[lookup, track]))
        await session.generate_reply(user_input="first", tools=["lookup"])
        assert calls == []
        assert messages(session) == (["first", "Answer."] if on_error == "allow" else ["first"])

        await session.generate_reply(user_input="second")
        assert sorted(calls) == ["lookup", "track"]
        assert messages(session)[-2:] == ["second", "Answer."]


async def test_interrupted_input_check_cannot_speak_a_replacement() -> None:
    session = VoiceSession(llm=FakeLLM(["Unexpected."]))
    model = ScriptedModel(lambda _: 1.0, delay=10)
    guard = DecisionGuardrail(session, model=model)

    @guard.on_user_turn(decisions=CHECK, on_error="block")
    def check(ev: GuardrailDecisionEvent) -> BlockResponse:
        return BlockResponse("Replacement.")

    async with session:
        await session.start(Agent(instructions="Help."))
        speech = session.generate_reply(user_input="blocked")
        await until(lambda: model.inputs, "no check")
        speech.interrupt()
        await speech
    assert messages(session) == ["blocked"]


@pytest.mark.parametrize(
    "supported, on_error", [(False, "block"), (False, "allow"), (True, "block")]
)
async def test_unsupported_realtime_tool_choice_follows_check_policy(
    supported: bool, on_error: Literal["block", "allow"], monkeypatch: pytest.MonkeyPatch
) -> None:
    @function_tool
    async def lookup() -> str:
        """Read the booking."""
        return "Booked."

    model = FakeRealtime("Answer.")
    model.capabilities.per_response_tool_choice = supported
    session = VoiceSession(llm=model, vad=None)
    session.output.audio = FakeAudioOutput()
    guard = DecisionGuardrail(session, model=ScriptedModel(lambda _: 1.0))

    @guard.on_user_turn(decisions=CHECK, on_error=on_error)
    def check(ev: GuardrailDecisionEvent) -> SteerResponse:
        return SteerResponse("Use the booking.", tool_choice="lookup")

    choices: list[object] = []
    async with session:
        await session.start(Agent(instructions="Help.", tools=[lookup]))
        original = model.sessions[0].generate_reply

        def capture(**kwargs: object) -> asyncio.Future[llm.GenerationCreatedEvent]:
            choices.append(kwargs.get("tool_choice"))
            return original(**kwargs)

        monkeypatch.setattr(model.sessions[0], "generate_reply", capture)
        await session.generate_reply(user_input="book")
        if supported:
            assert choices == [{"type": "function", "function": {"name": "lookup"}}]
            assert model.requests[0][1] == "Use the booking."
        elif on_error == "block":
            assert not model.requests
            assert not list(model.sessions[0].chat_ctx.messages())
        else:
            assert [instructions for _, instructions in model.requests] == [None]


async def test_realtime_checks_typed_text_before_sending_it_to_the_provider(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = FakeRealtime("Approved.")
    session = VoiceSession(llm=model, vad=None)
    session.output.audio = FakeAudioOutput()
    guard = DecisionGuardrail(session, model=ScriptedModel(lambda text: float("block" in text)))

    @guard.on_user_turn(decisions=CHECK)
    def check(ev: GuardrailDecisionEvent) -> BlockResponse | SteerResponse:
        return BlockResponse("No.") if ev.get("flag") else SteerResponse("Be brief.")

    async with session:
        await session.start(Agent(instructions="Help."))
        await session.generate_reply(user_input="block")
        assert not model.requests
        assert not list(model.sessions[0].chat_ctx.messages())
        assert messages(session) == ["block"]
        assert "guardrail replacement" in caplog.text
        await session.generate_reply(user_input="hello", instructions="Answer.")
        [(history, instructions)] = model.requests
        assert [m.text_content for m in history.messages()] == ["hello"]
        assert instructions == "Answer.\nBe brief."


@pytest.mark.parametrize("on_error", ["allow", "block"])
async def test_manual_realtime_commit_without_text_uses_the_check_error_policy(
    on_error: Literal["allow", "block"],
) -> None:
    model = FakeRealtime()
    session = VoiceSession(llm=model, vad=None, turn_handling={"turn_detection": "manual"})
    guard = DecisionGuardrail(session, model=ScriptedModel(lambda text: 1.0))

    @guard.on_user_turn(decisions=CHECK, on_error=on_error)
    def check(ev: GuardrailDecisionEvent) -> None:
        pytest.fail("no transcript to check")

    async with session:
        await session.start(Agent(instructions="Help."))
        assert await session._commit_user_turn(transcript_timeout=0, stt_flush_duration=0) == ""
        if on_error == "allow":
            await until(lambda: model.requests, "no reply")
        else:
            await session.wait_for_idle()
    assert len(model.requests) == int(on_error == "allow")


async def test_clearing_a_turn_discards_the_eager_transcript() -> None:
    session = VoiceSession(
        llm=FakeLLM([]),
        stt=FakeSTT(["discarded", "next"]),
        vad=FakeVAD(),
        turn_handling={"turn_detection": "manual"},
        aec_warmup_duration=None,
    )
    audio = FakeAudioInput()
    session.input.audio = audio
    model = ScriptedModel(lambda _: 1.0, delay=10)
    guard = DecisionGuardrail(session, model=model)

    @guard.on_user_turn(decisions=CHECK)
    def check(ev: GuardrailDecisionEvent) -> None:
        pass

    async with session:
        await session.start(Agent(instructions="Help."))

        audio.speak(0.4)
        await until(lambda: model.inputs, "first check")
        session._clear_user_turn()
        audio.speak(0.4)
        await until(lambda: len(model.inputs) == 2, "second check")
        await until(model.cancelled.is_set, "earlier eager check was not cancelled")
        assert model.inputs == ["discarded", "next"]


async def test_realtime_interruption_drops_a_pending_guardrail_result() -> None:
    model = FakeRealtime()
    session = VoiceSession(llm=model, vad=None)
    checker = ScriptedModel(lambda _: 1.0, delay=10)
    guard = DecisionGuardrail(session, model=checker)

    @guard.on_user_turn(decisions=CHECK, timeout=10)
    def check(ev: GuardrailDecisionEvent) -> None:
        pass

    async with session:
        await session.start(Agent(instructions="Help."))
        speech = session.generate_reply(user_input="discarded")
        await until(lambda: checker.inputs, "check not started")
        speech.interrupt()
        await speech
        assert speech.interrupted
    assert not model.requests


@pytest.mark.parametrize("realtime", [False, True])
async def test_guardrail_can_be_attached_and_closed_during_a_session(realtime: bool) -> None:
    model = FakeRealtime("Allowed.") if realtime else FakeLLM(["Allowed."])
    async with VoiceSession(llm=model, vad=None) as session:
        await session.start(Agent(instructions="Help."))
        guard = DecisionGuardrail(session, model=ScriptedModel(lambda _: 1.0))

        @guard.on_user_turn(decisions=CHECK)
        def check(ev: GuardrailDecisionEvent) -> BlockResponse:
            return BlockResponse()

        result = await session._run(user_input="block")
        assert [m.text_content for m in result.new_messages() if m.type == "message"] == ["block"]
        assert not model.requests
        await guard.aclose()
        await session.generate_reply(user_input="allow")
        assert len(model.requests) == 1


@pytest.mark.parametrize("direct", [False, True])
async def test_a_forced_tool_applies_to_the_first_model_step_only(direct: bool) -> None:
    calls = []

    @function_tool
    async def lookup() -> str:
        """Look up the order."""
        calls.append("lookup")
        return "Shipped."

    model = FakeLLM([llm.FunctionToolCall(name="lookup", arguments="{}", call_id="order"), "Sent."])
    session = VoiceSession(llm=model, max_tool_steps=1)
    guard = DecisionGuardrail(session, model=ScriptedModel(lambda _: 1.0))
    choices = []

    @session.llm_node
    def capture(
        ctx: RunContext, chat_ctx: llm.ChatContext, tools: list[llm.Tool], settings: ModelSettings
    ) -> AsyncIterator[llm.ChatChunk | str | FlushSentinel]:
        choices.append(settings.tool_choice)
        return session.default.llm_node(ctx, chat_ctx, tools, settings)

    @guard.on_user_turn(decisions=CHECK)
    def steer(ev: GuardrailDecisionEvent) -> SteerResponse:
        return SteerResponse(tool_calls="lookup" if direct else None, tool_choice="lookup")

    async with session:
        await session.start(Agent(instructions="Help.", tools=[lookup]))
        await session.generate_reply(user_input="order")
    assert calls == ["lookup"] * (2 if direct else 1)
    assert choices == [
        {"type": "function", "function": {"name": "lookup"}},
        "none" if direct else "auto",
    ]


async def test_manual_realtime_turns_check_each_transcript_once_before_replying() -> None:
    model = FakeRealtime("Done.")
    session = VoiceSession(
        llm=model,
        stt=FakeSTT(["block", "continue"]),
        vad=FakeVAD(),
        turn_handling={"turn_detection": "manual"},
        aec_warmup_duration=None,
    )
    audio = FakeAudioInput()
    session.input.audio = audio
    session.output.audio = FakeAudioOutput()
    checker = ScriptedModel(lambda text: float("block" in text))
    guard = DecisionGuardrail(session, model=checker)
    checked: list[str] = []

    @guard.on_user_turn(decisions=CHECK)
    def check(ev: GuardrailDecisionEvent) -> BlockResponse | SteerResponse:
        checked.append(ev.input_text)
        return BlockResponse() if ev.get("flag") else SteerResponse("Be brief.")

    async with session:
        await session.start(Agent(instructions="Help."))
        for index, text in enumerate(["block", "continue"], 1):
            audio.speak(0.4)
            await until(lambda index=index: len(checker.inputs) >= index, "no eager check")
            assert await session._commit_user_turn() == text
            await until(lambda index=index: len(checked) >= index, "no guardrail decision")
        await until(lambda: model.requests, "the allowed turn was lost")
    assert checked == checker.inputs == ["block", "continue"]
    assert [instructions for _, instructions in model.requests] == ["Be brief."]


@pytest.mark.parametrize("manual", [False, True])
async def test_guarded_realtime_scheduling_failure_settles_the_speech(
    manual: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = FakeRealtime("Next reply.")
    session = VoiceSession(
        llm=model,
        stt=FakeSTT(["first"]),
        vad=FakeVAD(),
        turn_handling={"turn_detection": "manual"},
        aec_warmup_duration=None,
    )
    audio = FakeAudioInput()
    session.input.audio = audio
    session.output.audio = FakeAudioOutput()
    checker = ScriptedModel(lambda _: 1.0)
    guard = DecisionGuardrail(session, model=checker)
    checked: list[str] = []

    @guard.on_user_turn(decisions=CHECK)
    def check(ev: GuardrailDecisionEvent) -> None:
        checked.append(ev.input_text)

    speeches = []
    session.on("speech_created", lambda ev: speeches.append(ev.speech_handle))

    def refuse(**kwargs: object) -> None:
        raise RuntimeError("the agent is draining")

    async with session:
        await session.start(Agent(instructions="Help."))
        with monkeypatch.context() as patch:
            patch.setattr(model.sessions[0], "generate_reply", refuse)
            if manual:
                # A manual commit returns the transcript. The scheduled speech owns the error.
                audio.speak(0.4)
                await until(lambda: checker.inputs, "no eager check")
                assert await session._commit_user_turn() == "first"
                await until(lambda: speeches, "no speech announced for the commit")
                failed = speeches[0]
            else:
                failed = session.generate_reply(user_input="first")
            await failed
            assert "the agent is draining" in str(failed.exception())

        next_reply = await session.generate_reply(user_input="next")
        assert next_reply.exception() is None

    assert checked == checker.inputs == ["first", "next"]
    assert len(model.requests) == 1
    assert messages(session)[-1] == "Next reply."


def test_amd_rejects_a_decision_model_instead_of_using_the_session_llm() -> None:
    session = VoiceSession(llm=FakeLLM([]))
    with pytest.raises(TypeError, match="DecisionModel"):
        AMD(session, llm=ScriptedModel(lambda _: 1.0))  # type: ignore[arg-type]


@pytest.mark.parametrize("case", ["skip", "uninterruptible", "realtime_skip"])
async def test_skipped_turn_does_not_prefix_the_next_eager_check(case: str) -> None:
    session = VoiceSession(
        llm=FakeRealtime("OK.") if case == "realtime_skip" else FakeLLM(["OK."]),
        tts=FakeTTS(),
        stt=FakeSTT(["first", "second"]),
        vad=FakeVAD(),
        turn_handling={"turn_detection": "manual", "endpointing": {"min_delay": 0.0}},
        aec_warmup_duration=None,
    )
    audio = FakeAudioInput()
    session.input.audio = audio
    checker = ScriptedModel(lambda _: 1.0)
    guard = DecisionGuardrail(session, model=checker)
    checked: list[str] = []

    @guard.on_user_turn(decisions=CHECK)
    def check(ev: GuardrailDecisionEvent) -> None:
        checked.append(ev.input_text)

    if case == "uninterruptible":
        release = asyncio.Event()

        class HeldOutput(FakeAudioOutput):
            async def capture_frame(self, frame: rtc.AudioFrame) -> None:
                await super().capture_frame(frame)
                await release.wait()

        output = HeldOutput()
        session.output.audio = output

    async with session:
        await session.start(Agent(instructions="Help."))
        audio.speak(0.4)
        await until(lambda: checker.inputs, "no eager check for first turn")
        if case == "uninterruptible":
            speech = session.say("One moment.", allow_interruptions=False)
            try:
                await until(output.captured.is_set, "speech did not start")
                assert await session._commit_user_turn() == "first"
            finally:
                release.set()
                await speech
        else:
            assert await session._commit_user_turn(skip_reply=True) == "first"
        audio.speak(0.4)
        await until(lambda: len(checker.inputs) >= 2, "no eager check for second turn")
        assert checker.inputs == ["first", "second"]
        assert await session._commit_user_turn() == "second"
        await until(lambda: checked, "second turn was never checked")
    assert checked == ["second"]
    assert checker.inputs == ["first", "second"]


@pytest.mark.parametrize("disabled", [False, True])
async def test_realtime_observers_do_not_gate_a_manual_commit(disabled: bool) -> None:
    model = FakeRealtime("Done.")
    session = VoiceSession(
        llm=model,
        stt=FakeSTT(["hello"]),
        vad=FakeVAD(),
        turn_handling={"turn_detection": "manual"},
        aec_warmup_duration=None,
    )
    audio = FakeAudioInput()
    session.input.audio = audio
    session.output.audio = FakeAudioOutput()
    guard = DecisionGuardrail(session, model=ScriptedModel(lambda _: 1.0))
    guard.on_agent_turn(decisions=CHECK)(lambda _: None)
    hooks: list[str | None] = []

    @session.on_user_turn_completed
    async def edit(ctx: RunContext, history: llm.ChatContext, message: llm.ChatMessage) -> None:
        hooks.append(message.text_content)

    async with session:
        await session.start(Agent(instructions="Help."))
        if disabled:

            @guard.on_user_turn(decisions=CHECK)
            def check(ev: GuardrailDecisionEvent) -> BlockResponse:
                return BlockResponse()

            guard.update_options(check, enabled=False)

        # The reply can start while the commit's transcript is still pending.
        commit = session._commit_user_turn(transcript_timeout=10, stt_flush_duration=0)
        await until(lambda: model.requests, "an observer held the reply for the transcript")
        assert not commit.done()
        audio.speak(0.4)
        assert await commit == "hello"
        assert not hooks

        if disabled:
            guard.update_options(check, enabled=True)
            await session.generate_reply(user_input="block")
            assert len(model.requests) == 1
