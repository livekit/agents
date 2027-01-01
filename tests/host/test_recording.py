"""A voice session's recording settings, at start and during the call."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from livekit.agents import (
    Agent,
    JobContext,
    VoiceSession,
    inference,
)
from livekit.agents.voice.agent_session import RecordingOptions
from livekit.protocol import agent as proto
from tests.fakes import FakeLLM, until

from .conftest import RunJob


@pytest.mark.parametrize("enabled", [True, False])
async def test_voice_job_limits_recording(run_job: RunJob, enabled: bool) -> None:
    reports: list[dict[str, bool]] = []

    async def entrypoint(ctx: JobContext) -> None:
        async with VoiceSession(vad=None) as session:
            await session.start(
                Agent(instructions="Help."), record={"audio": False, "logs": False, "traces": True}
            )
            options = ctx.make_session_report().options
            assert isinstance(options, dict)
            reports.append(options["recording_options"])
        ctx.shutdown("done")

    await run_job(entrypoint, proto.Job(id="AJ_record", enable_recording=enabled))
    assert reports == [
        {
            "audio": False,
            "logs": False,
            "traces": enabled,
            "transcript": enabled,
            "redaction": False,
        }
    ]


@pytest.mark.parametrize(("enabled", "audio"), [(True, True), (True, False), (False, True)])
async def test_voice_audio_upload_changes_without_affecting_local_capture(
    run_job: RunJob, enabled: bool, audio: bool
) -> None:
    seen: list[tuple[bool, bool, bool]] = []

    async def entrypoint(ctx: JobContext) -> None:
        async with VoiceSession(vad=None) as session:
            await session.start(Agent(instructions="Help."), record=audio)

            def snapshot() -> None:
                report = ctx.make_session_report()
                assert isinstance(report.options, dict)
                options = report.options["recording_options"]
                seen.append(
                    (
                        report.audio_recording_path is not None,
                        options["audio"],
                        options["transcript"],
                    )
                )

            snapshot()
            session.update_options(record={"audio": False})
            snapshot()
            session.update_options(record={"audio": True})
            snapshot()
            session.update_options(record=False)
            snapshot()
            session.update_options(record=True)
            snapshot()
        ctx.shutdown("done")

    await run_job(entrypoint, proto.Job(id="AJ_toggle", enable_recording=enabled))
    initially_on = enabled and audio
    # The job alone controls local capture. Only the requested upload signals change.
    assert seen == [
        (enabled, initially_on, initially_on),
        (enabled, False, initially_on),
        (enabled, enabled, initially_on),
        (enabled, False, False),
        (enabled, enabled, enabled),
    ]


@pytest.fixture
def hosted_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    from livekit.agents import _hosted_logs as hosted

    monkeypatch.setattr(hosted, "_handed_off", True)
    monkeypatch.setenv("LIVEKIT_HOSTED_LOGS", "true")
    monkeypatch.setenv("LIVEKIT_HOSTED_LOGS_HANDED_OFF", "1")
    monkeypatch.setenv("LIVEKIT_HOSTED_LOGS_JOBS_DIR", str(tmp_path))
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", list(root.handlers))
    for handler in root.handlers:
        monkeypatch.setattr(handler, "filters", list(handler.filters))

    return tmp_path


@pytest.mark.parametrize(
    ("simulation", "requested", "redacted"),
    [(False, False, True), (True, False, False), (True, True, True)],
)
async def test_project_redaction_and_simulation_opt_in(
    run_job: RunJob, hosted_dir: Path, simulation: bool, requested: bool, redacted: bool
) -> None:
    """The session report and hosted logs agree, including logs held before start."""
    reports: list[tuple[bool, bool]] = []

    async def entrypoint(ctx: JobContext) -> None:
        logger = logging.getLogger("test.hosted")
        logger.warning("starting", extra={"lk.pii.input": "early content"})
        async with VoiceSession(vad=None, llm=FakeLLM(["answer"])) as session:
            await session.start(Agent(instructions="Help."), record={"redaction": requested})
            await session.generate_reply(user_input="private question")
            report = ctx.make_session_report()
            assert isinstance(report.options, dict)
            reports.append(
                (
                    report.options["recording_options"]["redaction"],
                    "private question" in str(report.events),
                )
            )
            logger.warning("started", extra={"lk.pii.input": "session content"})
        ctx.shutdown("done")

    job = proto.Job(id="AJ_privacy", enable_recording=True, enable_redaction=True)
    if simulation:
        job.attributes["lk.simulator.dispatch"] = '{"simulationRunId":"SR_privacy"}'
    await run_job(entrypoint, job)
    assert reports == [(redacted, not redacted)]
    logs = (hosted_dir / "job-AJ_privacy.export.done.log").read_text()
    assert "starting" in logs and "started" in logs
    assert ("early content" in logs) != redacted
    assert ("session content" in logs) != redacted


@pytest.mark.parametrize(
    ("simulation", "primary_opt_in", "secondary_opt_in", "expected"),
    [
        (True, True, False, [False, True]),
        (True, False, True, [True, False]),
        (False, False, False, [False, False]),
    ],
)
async def test_session_reports_apply_redaction_independently(
    run_job: RunJob,
    simulation: bool,
    primary_opt_in: bool,
    secondary_opt_in: bool,
    expected: list[bool],
) -> None:
    """Only project policy is shared. Each session can redact its own report."""
    visible: list[bool] = []

    async def entrypoint(ctx: JobContext) -> None:
        async with (
            VoiceSession(vad=None, llm=FakeLLM(["first"])) as primary,
            VoiceSession(vad=None, llm=FakeLLM(["second"])) as secondary,
        ):
            await primary.start(Agent(instructions="Help."), record={"redaction": primary_opt_in})
            await secondary.start(
                Agent(instructions="Help."), record={"redaction": secondary_opt_in}
            )
            for session, text in ((primary, "first question"), (secondary, "second question")):
                await session.generate_reply(user_input=text)
                visible.append(text in str(ctx.make_session_report(session).events))
        ctx.shutdown("done")

    job = proto.Job(id="AJ_reports", enable_recording=True, enable_redaction=True)
    if simulation:
        job.attributes["lk.simulator.dispatch"] = '{"simulationRunId":"SR_reports"}'
    await run_job(entrypoint, job)
    assert visible == expected


@pytest.mark.parametrize("enabled", [True, False])
async def test_hosted_job_logs_follow_session_updates(
    run_job: RunJob, hosted_dir: Path, enabled: bool
) -> None:
    async def entrypoint(ctx: JobContext) -> None:
        logger = logging.getLogger("test.hosted")
        async with VoiceSession(vad=None) as session:
            await session.start(Agent(instructions="Help."), record=False)
            logger.warning("before opt-in")
            session.update_options(record={"logs": True})
            logger.warning("first enabled interval")
            session.update_options(record={"logs": False})
            logger.warning("private interval")
            session.update_options(record=True)
            logger.warning("second enabled interval")
        ctx.shutdown("done")

    await run_job(entrypoint, proto.Job(id="AJ_logs", enable_recording=enabled))
    private = (hosted_dir / "job-AJ_logs.private.done.log").read_text()
    assert "before opt-in" in private and "private interval" in private
    exported = hosted_dir / "job-AJ_logs.export.done.log"
    if enabled:
        logs = exported.read_text()
        assert "first enabled interval" in logs and "second enabled interval" in logs
        assert "before opt-in" not in logs and "private interval" not in logs
    else:
        assert not exported.exists()


@pytest.mark.parametrize("enabled", [True, False])
async def test_voice_recording_before_start(run_job: RunJob, enabled: bool) -> None:
    reports: list[dict[str, bool]] = []

    async def entrypoint(ctx: JobContext) -> None:
        async with VoiceSession(vad=None) as session:
            session.update_options(record=False)
            session.update_options(record={"traces": True, "audio": True})
            await session.start(Agent(instructions="Help."), record={"audio": False})
            options = ctx.make_session_report().options
            assert isinstance(options, dict)
            reports.append(options["recording_options"])
        ctx.shutdown("done")

    await run_job(entrypoint, proto.Job(id="AJ_early", enable_recording=enabled))
    assert reports == [
        {"audio": False, "traces": enabled, "logs": False, "transcript": False, "redaction": False}
    ]


async def test_invalid_running_update_keeps_recording_off(run_job: RunJob) -> None:
    reports: list[dict[str, bool]] = []

    async def entrypoint(ctx: JobContext) -> None:
        async with VoiceSession(vad=None) as session:
            await session.start(Agent(instructions="Help."), record=False)
            detector = inference.TurnDetector(
                api_key="test", api_secret="test", base_url="http://localhost:9999"
            )
            with pytest.raises(ValueError, match="takes a mode on a running session"):
                session.update_options(record=True, turn_handling={"turn_detection": detector})
            options = ctx.make_session_report().options
            assert isinstance(options, dict)
            reports.append(options["recording_options"])
        ctx.shutdown("done")

    await run_job(entrypoint, proto.Job(id="AJ_invalid", enable_recording=True))
    assert len(reports) == 1 and not any(reports[0].values())


async def test_hosted_log_switch_can_read_report(
    run_job: RunJob, hosted_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: list[bool] = []

    async def entrypoint(ctx: JobContext) -> None:
        async with VoiceSession(vad=None) as session:
            await session.start(Agent(instructions="Help."), record=False)
            output = ctx._hosted_output
            assert output is not None
            switch = output.update_logs

            def read_report(enabled: bool) -> None:
                options = ctx.make_session_report().options
                assert isinstance(options, dict)
                observed.append(options["recording_options"]["logs"])
                with pytest.raises(ValueError, match="recording change is in progress"):
                    session.update_options(record={"audio": True})
                switch(enabled)

            monkeypatch.setattr(output, "update_logs", read_report)
            session.update_options(record={"logs": True})
            session.update_options(record={"logs": False})
        ctx.shutdown("done")

    await run_job(entrypoint, proto.Job(id="AJ_callback", enable_recording=True))
    assert observed == [False, True]


async def test_a_refused_recording_update_changes_no_other_setting(run_job: RunJob) -> None:
    delays: list[float] = []

    async def entrypoint(ctx: JobContext) -> None:
        async with VoiceSession(vad=None) as session:
            await session.start(Agent(instructions="Help."), record=False)

            def delay() -> float:
                return session.options["min_consecutive_speech_delay"]

            session.update_options(min_consecutive_speech_delay=3.5, record={"transcript": True})
            await until(lambda: delay() == 3.5, "the accepted update never applied")
            refused: tuple[RecordingOptions, ...] = (
                {"redaction": True},
                {"audio": True, "transcript": False},
            )
            for record in refused:
                with pytest.raises(ValueError, match="redaction is"):
                    session.update_options(min_consecutive_speech_delay=7.5, record=record)
            # Updates apply in order: once this one has, a refused one would have too.
            session.update_options(turn_handling={"interruption": {"min_duration": 0.9}})
            await until(
                lambda: session.options["interruption"]["min_duration"] == 0.9,
                "the last update never applied",
            )
            delays.append(delay())
        ctx.shutdown("done")

    # The job redacts, so its audio cannot be uploaded without the transcript.
    job = proto.Job(id="AJ_refused", enable_recording=True, enable_redaction=True)
    await run_job(entrypoint, job)
    assert delays == [3.5]


async def test_a_refused_start_leaves_recording_settings_changeable(run_job: RunJob) -> None:
    refused: list[str] = []

    async def entrypoint(ctx: JobContext) -> None:
        session: VoiceSession[None] = VoiceSession(vad=None)
        with pytest.raises(Exception, match="requires transcript") as error:
            await session.start(
                Agent(instructions="Help."), record={"redaction": True, "transcript": False}
            )
        refused.append(str(error.value))
        session.update_options(record={"transcript": True})
        await session.aclose()
        ctx.shutdown("done")

    await run_job(entrypoint, proto.Job(id="AJ_start", enable_recording=True))
    assert len(refused) == 1
