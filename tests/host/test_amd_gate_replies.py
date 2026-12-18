"""Ungated AMD (``gate_replies=False``, spec §17) through the Python host: the implementation's
development tests. ``tests/host/test_amd.py`` holds the ported suite."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from livekit.agents import (
    AMD,
    NOT_GIVEN,
    Agent,
    AMDCategory,
    AMDLifecycle,
    AMDReason,
    Completed,
    RunContext,
    VoiceSession,
    VoiceTask,
)
from tests.fakes import FakeLLM, FakeRealtime, FakeSTT, tool_call, until
from tests.host.test_amd import (
    AGENT_INSTRUCTIONS,
    VOICEMAIL_INSTRUCTIONS,
    Classifier,
    calling,
    handed_to,
    message_texts,
    refused,
)


async def test_ungated_amd_replies_before_the_prediction_and_completes_at_a_machine() -> None:
    """The agent replies as without AMD, and the first machine prediction completes the run
    with ``finished``; the reply is not cancelled."""
    greeting = "You've reached Sam, leave a message."
    classifier = Classifier({greeting: "machine-vm"})
    async with calling([greeting], classifier=classifier, gate_replies=False) as call:
        assert call.session.amd is call.amd
        call.speak()
        request = await call.replied(1)
        result = await call.result()
        assert (result.category, result.reason) == (AMDCategory.MACHINE_VM, AMDReason.FINISHED)
        assert [p.category for p in call.predictions] == [AMDCategory.MACHINE_VM]
        assert not any(VOICEMAIL_INSTRUCTIONS in text for text in message_texts(request))


async def test_ungated_amd_denies_no_reply_after_a_wait_prediction() -> None:
    async with calling(
        ["Please hold.", "Hello?"], {"Please hold.": "wait", "Hello?": "human"}, gate_replies=False
    ) as call:
        call.speak()
        await call.predicted(1)
        await call.replied(1)
        assert call.amd.lifecycle is AMDLifecycle.ACTIVE, "wait keeps the run listening"
        call.speak()
        result = await call.result()
        assert result.category is AMDCategory.HUMAN


async def test_ungated_amd_leaves_replies_and_handoffs_to_the_session() -> None:
    replacement = Agent(instructions="Take over.", name="replacement")
    async with calling(["Hello?"], {"Hello?": "uncertain"}, gate_replies=False) as call:
        await call.session.say("Hello there.")
        await call.session.generate_reply(instructions="Greet them.")
        call.session.update_agent(replacement)
        await until(lambda: handed_to(call.session, replacement), "the handoff never happened")
        assert call.session.amd is call.amd


async def test_ungated_amd_enters_while_an_agent_task_runs() -> None:
    outcome: list[BaseException | None] = []
    collector = Agent(
        instructions="Collect.",
        name="collector",
        output_type=str,
        llm=FakeLLM(lambda _: tool_call("collect")),
    )

    @collector.tool
    async def collect(ctx: RunContext) -> Completed[str]:
        """Collect the reference."""
        session = ctx.live_session
        assert session is not None
        try:
            detector = AMD(session, llm=Classifier(), stt=None, gate_replies=False)
            await detector.__aenter__()
            outcome.append(None)
            await detector.aclose()
        except BaseException as error:  # noqa: BLE001 - the refusal is the outcome under test
            outcome.append(error)
        return Completed("ref-7")

    front = Agent(instructions="Help.", name="front")

    @front.tool
    async def lookup(ctx: RunContext) -> str:
        """Find the reference."""
        return await VoiceTask(agent=collector).run()

    model = FakeLLM({"hello": tool_call("lookup"), "ref-7": "Found it."})
    async with VoiceSession(llm=model, vad=None, turn_handling={"turn_detection": "manual"}) as s:
        await s.start(front)
        await s.generate_reply(user_input="hello")
        await until(lambda: outcome, "the task never tried to enter AMD")
        assert outcome == [None]


@pytest.mark.parametrize(
    ("server", "transcription", "session_stt", "amd_stt", "error"),
    [
        (True, True, False, False, None),
        (True, False, True, False, None),
        (True, False, False, True, None),
        (True, False, False, False, "user transcription with server-side turn detection"),
        (False, True, False, False, "session STT or AMD STT"),
    ],
)
async def test_ungated_amd_needs_a_transcript_with_a_realtime_model(
    server: bool, transcription: bool, session_stt: bool, amd_stt: bool, error: str | None
) -> None:
    model = FakeRealtime()
    model._capabilities = replace(
        model.capabilities,
        turn_detection=server,
        user_transcription=transcription,
        auto_tool_reply_generation=True,
        per_response_tool_choice=False,
    )
    async with VoiceSession(
        llm=model,
        stt=FakeSTT() if session_stt else NOT_GIVEN,
        vad=None,
        turn_handling={"turn_detection": "manual"},
    ) as session:
        await session.start(Agent(instructions=AGENT_INSTRUCTIONS))
        stt = FakeSTT() if amd_stt else None
        if error is None:
            async with AMD(session, llm=Classifier(), stt=stt, gate_replies=False) as detector:
                assert session.amd is detector
        else:
            with refused(ValueError, error):
                await AMD(session, llm=Classifier(), stt=stt, gate_replies=False).__aenter__()
            assert session.amd is None
        # the gated refusal names the way out
        with refused(ValueError, "set gate_replies=False to only detect"):
            await AMD(session, llm=Classifier(), stt=FakeSTT()).__aenter__()


async def test_amd_cannot_enter_while_the_session_closes() -> None:
    exiting = asyncio.Event()
    release_exit = asyncio.Event()
    agent = Agent(instructions=AGENT_INSTRUCTIONS)

    @agent.on_exit
    async def on_exit(session: VoiceSession) -> None:
        exiting.set()
        await release_exit.wait()

    session = VoiceSession(llm=FakeLLM())
    await session.start(agent)
    closing = asyncio.create_task(session.aclose())
    try:
        await asyncio.wait_for(exiting.wait(), 2)
        detector = AMD(session, llm=None, stt=None)
        with refused(RuntimeError, "VoiceSession is closing"):
            await detector.__aenter__()
        assert session.amd is None
        assert detector.lifecycle is AMDLifecycle.INITIALIZED
    finally:
        release_exit.set()
        await closing
