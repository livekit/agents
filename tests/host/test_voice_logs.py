"""Voice logs describe decisions without putting conversation content in messages."""

import asyncio
import logging

import pytest

from livekit.agents import Agent, RunContext, VoiceSession, _hosted_logs, stt
from tests.fakes import FakeAudioInput, FakeLLM, FakeSTT, FakeVAD, tool_call, until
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
