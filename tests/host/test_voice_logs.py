"""Voice logs describe decisions without putting conversation content in messages."""

import asyncio
import logging

import pytest

from livekit.agents import Agent, RunContext, VoiceSession, _hosted_logs, llm, stt
from livekit.agents.llm.realtime import InputTranscriptionCompleted
from tests.fakes import FakeAudioInput, FakeLLM, FakeRealtime, FakeSTT, FakeVAD, tool_call, until
from tests.host.test_stt_speech import EN, _Provider


@pytest.mark.parametrize("final", [True, False])
async def test_transcript_logs_distinguish_receipt_from_commit(
    caplog: pytest.LogCaptureFixture, final: bool
) -> None:
    caplog.set_level(logging.DEBUG, logger="livekit.agents")
    provider = _Provider()
    session = VoiceSession(
        llm=FakeLLM(["Done."]),
        stt=provider,
        turn_handling={"turn_detection": "manual"},
        final_transcript_timeout=0.1,
    )
    session.input.audio = FakeAudioInput()
    heard: list[str] = []
    session.on("user_input_transcribed", lambda ev: heard.append(ev.transcript))
    async with session:
        await session.start(Agent(instructions="Help."))
        provider.reports.put_nowait(stt.SpeechStarted())
        provider.reports.put_nowait(stt.Transcript("private interim", EN))
        provider.reports.put_nowait(stt.Transcript("private preflight", EN, preflight=True))
        if final:
            provider.reports.put_nowait(stt.Transcript("private final", EN, final=True))
        provider.reports.put_nowait(stt.SpeechEnded())
        if final:
            await until(lambda: "private final" in heard, "missing final")
        else:
            await until(
                lambda: "final transcript not received after timeout" in caplog.messages,
                "missing timeout",
            )
        await session._commit_user_turn(transcript_timeout=0, stt_flush_duration=0)
        await session.wait_for_idle()

    assert caplog.messages.count("final transcript not received after timeout") == int(not final)
    assert caplog.messages.count("received user transcript") == int(final)
    assert caplog.messages.count("received user preflight transcript") == 1
    assert caplog.messages.count("user turn committed") == 1
    assert caplog.messages.count("session closed") == 1
    records = [r for r in caplog.records if "lk.pii.user_transcript" in vars(r)]
    assert [vars(r)["lk.pii.user_transcript"] for r in records] == (
        ["private preflight", "private final"] if final else ["private preflight"]
    )
    for record in records:
        assert record.levelno == logging.DEBUG
        assert vars(record)["language"] == "en"
        assert "private" not in repr(vars(_hosted_logs._redact(record)))


@pytest.mark.parametrize("enabled", [True, False])
async def test_preemptive_reply_and_tool_logs(
    caplog: pytest.LogCaptureFixture, enabled: bool
) -> None:
    caplog.set_level(logging.DEBUG, logger="livekit.agents")
    agent = Agent(instructions="Help.")

    @agent.tool
    async def lookup(ctx: RunContext, value: str) -> str:
        """Look up a value."""
        return "private output"

    session = VoiceSession(
        llm=FakeLLM([tool_call("lookup", call_id="c1", value="private argument"), "Done."]),
        vad=FakeVAD(),
        stt=FakeSTT(["hello"]),
        turn_handling={
            "turn_detection": None,
            "endpointing": {"min_delay": 0.1},
            "preemptive_generation": {"enabled": enabled},
        },
        aec_warmup_duration=None,
    )
    audio = FakeAudioInput()
    session.input.audio = audio
    async with session:
        await session.start(agent)
        audio.speak(0.4)
        await until(
            lambda: any(m.text_content == "Done." for m in session.history.messages()), "no reply"
        )

    assert caplog.messages.count("using preemptive generation") == int(enabled)
    assert [
        vars(r)["source"] for r in caplog.records if r.getMessage() == "user turn committed"
    ] == ["vad"]
    if enabled:
        reuse = next(r for r in caplog.records if r.getMessage() == "using preemptive generation")
        assert vars(reuse)["preemptive_lead_time"] >= 0
    calls = [r for r in caplog.records if getattr(r, "call_id", None) == "c1"]
    assert [r.getMessage() for r in calls] == ["executing tool", "tool execution completed"]
    assert vars(calls[0])["function"] == "lookup"
    assert all("private" not in repr(vars(r)) for r in calls)


async def test_close_cancels_a_tool_after_progress(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="livekit.agents")
    agent = Agent(instructions="Help.")
    started = asyncio.Event()

    @agent.tool
    async def lookup(ctx: RunContext) -> None:
        """Look up a value."""
        await ctx.update("private progress")
        started.set()
        await asyncio.Event().wait()

    model = FakeLLM([tool_call("lookup", call_id="pending"), "Checking."])
    async with VoiceSession(llm=model, vad=None) as session:
        await session.start(agent)
        session.generate_reply(user_input="Check.")
        await until(started.is_set, "tool did not report progress")

    calls = [r for r in caplog.records if getattr(r, "call_id", None) == "pending"]
    assert [r.getMessage() for r in calls] == ["executing tool", "tool cancelled"]
    assert all("private progress" not in repr(vars(r)) for r in calls)


@pytest.mark.parametrize("case", ["approval", "invalid", "error"])
async def test_only_admitted_tools_log_execution(
    caplog: pytest.LogCaptureFixture, case: str
) -> None:
    caplog.set_level(logging.DEBUG, logger="livekit.agents")
    agent = Agent(instructions="Help.")
    calls: list[str] = []

    @agent.tool(needs_approval=case == "approval")
    async def lookup(ctx: RunContext, value: str) -> str:
        """Look up a value."""
        calls.append(value)
        raise llm.ToolError("private detail")

    args = {} if case == "invalid" else {"value": "test"}
    model = FakeLLM([tool_call("lookup", call_id="request", **args), "Done."])
    async with VoiceSession(llm=model, vad=None) as session:
        await session.start(agent)
        await session.generate_reply(user_input="Check.")
        await session.wait_for_idle()

    assert calls == (["test"] if case == "error" else [])
    assert caplog.messages.count("executing tool") == int(case == "error")
    assert "tool execution completed" not in caplog.messages
    if case == "error":
        (warning,) = [
            r for r in caplog.records if r.getMessage() == "ToolError while executing tool"
        ]
        assert warning.levelno == logging.WARNING
        assert vars(warning)["function"] == "lookup"
        assert "private detail" not in repr(vars(_hosted_logs._redact(warning)))


@pytest.mark.parametrize("timeout", [0.0, 0.1])
async def test_manual_commit_with_interim_under_vad(
    caplog: pytest.LogCaptureFixture, timeout: float
) -> None:
    caplog.set_level(logging.DEBUG, logger="livekit.agents")
    provider = _Provider()
    session = VoiceSession(
        llm=FakeLLM(["Done."]), stt=provider, vad=FakeVAD(), turn_handling={"turn_detection": "vad"}
    )
    session.input.audio = FakeAudioInput()
    heard = asyncio.Event()
    session.on("user_input_transcribed", lambda ev: heard.set())
    async with session:
        await session.start(Agent(instructions="Help."))
        provider.reports.put_nowait(stt.SpeechStarted())
        provider.reports.put_nowait(stt.Transcript("interim", EN))
        await until(heard.is_set, "no interim")
        assert (
            await session._commit_user_turn(transcript_timeout=timeout, stt_flush_duration=0)
            == "interim"
        )
        await session.wait_for_idle()

    warnings = [
        r for r in caplog.records if r.getMessage() == "final transcript not received after timeout"
    ]
    assert [vars(r)["transcript_timeout"] for r in warnings] == ([timeout] if timeout else [])
    assert [
        vars(r)["source"] for r in caplog.records if r.getMessage() == "user turn committed"
    ] == ["manual"]


async def test_realtime_transcript_revisions(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="livekit.agents")
    model = FakeRealtime()
    async with VoiceSession(llm=model, vad=None) as session:
        await session.start(Agent(instructions="Help."))
        for text in ["first", "first", "corrected"]:
            model.sessions[0].emit(
                "input_audio_transcription_completed",
                InputTranscriptionCompleted(item_id="item1", transcript=text, is_final=True),
            )
        await until(
            lambda: any(m.text_content == "corrected" for m in session.history.messages()),
            "missing correction",
        )
    receipts = [vars(r) for r in caplog.records if r.getMessage() == "received user transcript"]
    assert [(r["source"], r["item_id"], r["lk.pii.user_transcript"]) for r in receipts] == [
        ("realtime", "item1", "first"),
        ("realtime", "item1", "corrected"),
    ]
