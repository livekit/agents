"""Cloud recording at the A2A and RTC session boundaries."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx
import pytest
from aiohttp import web
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.logs.v1.logs_pb2 import LogRecord

from livekit.agents import Agent, AgentServer, JobContext, TextSession, VoiceSession
from livekit.agents.a2a import A2ASessionContext
from livekit.agents.storage import Storage
from livekit.agents.voice.agent_session import RecordingOptions
from livekit.protocol import agent as proto
from tests.fakes import FakeLLM

from .a2a_door import message_send, serving
from .conftest import RunJob


@pytest.fixture
async def uploads(
    no_project_env: None, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[dict[str, list[bytes]]]:
    received: dict[str, list[bytes]] = {}

    async def collect(request: web.Request) -> web.Response:
        body = await request.read()
        signal = request.match_info["signal"]
        received.setdefault(signal, []).append(body)
        return web.Response()

    app = web.Application()
    app.router.add_post("/observability/{signal}/{path:.*}", collect)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    monkeypatch.setenv("LIVEKIT_OBSERVABILITY_URL", f"http://127.0.0.1:{runner.addresses[0][1]}")
    try:
        yield received
    finally:
        await runner.cleanup()


def report_logs(uploads: dict[str, list[bytes]]) -> Iterator[LogRecord]:
    for body in uploads.get("logs", []):
        for resource in ExportLogsServiceRequest.FromString(body).resource_logs:
            for scope in resource.scope_logs:
                yield from scope.log_records


@pytest.mark.parametrize(
    ("server_record", "session_record", "signals", "mode"),
    [
        (None, None, {"recordings", "logs", "traces"}, "session"),
        (False, None, {"recordings", "logs"}, "enable"),
        (True, None, set(), "disable"),
        (False, None, {"traces", "logs"}, "enable_traces"),
        ({"redaction": True}, {"transcript": False}, {"logs", "traces"}, "session"),
        (True, None, {"recordings", "logs"}, "direct"),
        (True, None, {"recordings", "logs", "traces"}, "agent"),
        (True, None, {"recordings", "logs", "traces"}, "live"),
        (False, None, set(), "direct"),
        (True, False, set(), "session"),
        (False, True, {"recordings", "logs", "traces"}, "session"),
        ({"traces": False}, {"logs": False}, {"recordings", "logs"}, "session"),
        (True, {"transcript": False}, {"logs", "traces"}, "session"),
    ],
)
async def test_a2a_recording(
    thread_storage: Storage,
    uploads: dict[str, list[bytes]],
    server_record: bool | RecordingOptions | None,
    session_record: bool | RecordingOptions | None,
    signals: set[str],
    mode: str,
) -> None:
    server = AgentServer(
        storage=thread_storage,
        agent_name="front-desk",
        api_key="APItest",
        api_secret="secret-secret-secret-secret-secret",
        record=server_record,
    )

    @server.a2a_session(
        endpoint="desk",
        description="Answers questions.",
        inbox="live" if mode == "live" else "queue",
    )
    async def desk(ctx: A2ASessionContext) -> object:
        def reply(_: object) -> str:
            if mode == "enable":
                session.update_options(record={"transcript": True})
                session.update_options(record={"logs": True})
            if mode == "enable_traces":
                session.update_options(record={"traces": True})
            if mode == "disable":
                session.update_options(record=False)
            return "A recorded answer."

        agent = Agent(name="desk", instructions="Help.", llm=FakeLLM(reply))
        if mode == "direct":
            return "A recorded answer."
        if mode == "agent":
            return await agent.run(ctx.message)
        session = TextSession(agent=agent, record=session_record)
        return await session.run(ctx.message, context=ctx.store.bind())

    async with serving(server) as base_url, httpx.AsyncClient() as client:
        response = await client.post(f"{base_url}/desk/v1", json=message_send("A question."))
        assert "A recorded answer." in response.text

    report_records = [record.body.string_value for record in report_logs(uploads)]
    assert set(uploads) - {"metrics"} == signals
    if not signals:
        assert not uploads
    assert ("session report" in report_records) == ("logs" in signals)
    assert ("chat item" in report_records) == ("recordings" in signals)
    if "recordings" in signals:
        (body,) = uploads["recordings"]
        assert b"A question." in body and b"A recorded answer." in body
        assert b"audio/ogg" not in body


@pytest.mark.parametrize("mode", ["bound", "explicit", "live", "direct", "replay"])
async def test_a2a_reports_only_new_items_on_a_shared_thread(
    thread_storage: Storage, uploads: dict[str, list[bytes]], mode: str
) -> None:
    server = AgentServer(
        storage=thread_storage,
        agent_name="front-desk",
        api_key="APItest",
        api_secret="secret-secret-secret-secret-secret",
    )
    model = FakeLLM(["first reply", "second reply"])
    inputs: list[str] = []

    @server.a2a_session(
        endpoint="desk", description="Help.", inbox="live" if mode == "live" else "queue"
    )
    async def desk(ctx: A2ASessionContext) -> object:
        inputs.append(ctx.message.id)
        if mode == "direct":
            return "first reply" if len(inputs) == 1 else "second reply"
        agent = Agent(name="desk", instructions="Help.", llm=model)
        if mode == "replay" and len(inputs) == 2:
            previous = ctx.message_history.items[0]
            assert previous.type == "message" and previous.id == inputs[0]
            return await agent.run(previous)
        if mode == "explicit":
            return await agent.run(ctx.message, message_history=ctx.message_history)
        return await TextSession(agent=agent).run(ctx.message, context=ctx.store.bind())

    async with serving(server) as base_url, httpx.AsyncClient() as client:
        thread = None
        for turn in ("first", "second"):
            # Identical text with a new message ID is a new item.
            body = message_send("repeat", message_id=turn, context_id=thread)
            response = await client.post(f"{base_url}/desk/v1", json=body)
            assert f"{turn} reply" in response.text
            thread = response.json()["result"]["task"]["contextId"]

    if mode != "direct":
        assert inputs[0] in [item.id for item in model.requests[1].items]
    records = [
        r.SerializeToString() for r in report_logs(uploads) if r.body.string_value == "chat item"
    ]
    expected_inputs = inputs[:1] if mode == "replay" else inputs
    assert len(records) == len(expected_inputs) + 2
    transcripts = uploads["recordings"]
    assert len(transcripts) == 2
    for payloads in (records, transcripts):
        for marker in (*expected_inputs, "first reply", "second reply"):
            assert sum(marker.encode() in payload for payload in payloads) == 1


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
    ("enabled", "logs", "export"), [(True, None, True), (True, False, False), (False, True, False)]
)
async def test_hosted_logs_without_a_session(
    run_job: RunJob, hosted_dir: Path, enabled: bool, logs: bool | None, export: bool
) -> None:
    from livekit.agents._generated.telemetry import RecordingRequest

    async def entrypoint(ctx: JobContext) -> None:
        logging.getLogger("test.hosted").warning("early exit")
        ctx.shutdown("done")

    await run_job(
        entrypoint,
        proto.Job(id="AJ_early", enable_recording=enabled),
        record=RecordingRequest(logs=logs),
    )
    destination = "export" if export else "private"
    assert "early exit" in (hosted_dir / f"job-AJ_early.{destination}.done.log").read_text()
    assert (hosted_dir / "job-AJ_early.export.done.log").exists() is export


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
