"""Cloud recording at the A2A and RTC session boundaries."""

from __future__ import annotations

import logging
import re
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx
import pytest
from aiohttp import web
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.logs.v1.logs_pb2 import LogRecord
from opentelemetry.proto.trace.v1.trace_pb2 import Span

from livekit.agents import (
    Agent,
    AgentServer,
    DelegationOptions,
    JobContext,
    Rejected,
    TextSession,
    VoiceSession,
    Working,
    inference,
)
from livekit.agents.a2a import A2ASessionContext
from livekit.agents.llm import FunctionToolCall
from livekit.agents.storage import Storage
from livekit.agents.voice.agent_session import RecordingOptions
from livekit.protocol import agent as proto
from tests.fakes import FakeLLM, tool_call, until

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


def spans(uploads: dict[str, list[bytes]]) -> list[Span]:
    return [
        span
        for body in uploads.get("traces", [])
        for resource in ExportTraceServiceRequest.FromString(body).resource_spans
        for scope in resource.scope_spans
        for span in scope.spans
    ]


@pytest.mark.parametrize(
    ("server_record", "endpoint_record", "signals", "mode", "markers"),
    [
        (None, None, {"recordings", "logs", "traces"}, "session", {"handler", "model"}),
        (
            {"redaction": True},
            {"transcript": False},
            {"logs", "traces"},
            "session",
            {"handler", "model"},
        ),
        (True, None, {"recordings", "logs"}, "direct", {"handler"}),
        (True, None, {"recordings", "logs", "traces"}, "agent", {"handler", "model"}),
        (True, None, {"recordings", "logs", "traces"}, "live", {"handler", "model"}),
        (False, None, set(), "direct", set()),
        (True, False, set(), "session", set()),
        (False, True, {"recordings", "logs", "traces"}, "session", {"handler", "model"}),
        (False, {"transcript": True}, {"recordings", "logs"}, "session", set()),
        (False, {"audio": True}, set(), "session", set()),
        ({"traces": False}, {"logs": False}, {"recordings", "logs"}, "session", set()),
        (True, {"transcript": False}, {"logs", "traces"}, "session", {"handler", "model"}),
    ],
)
async def test_a2a_recording(
    thread_storage: Storage,
    uploads: dict[str, list[bytes]],
    server_record: bool | RecordingOptions | None,
    endpoint_record: bool | RecordingOptions | None,
    signals: set[str],
    mode: str,
    markers: set[str],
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
        record=endpoint_record,
    )
    async def desk(ctx: A2ASessionContext) -> object:
        logger = logging.getLogger("test.a2a")
        logger.warning("handler marker")

        def reply(_: object) -> str:
            logger.warning("model marker")
            return "A recorded answer."

        agent = Agent(name="desk", instructions="Help.", llm=FakeLLM(reply))
        if mode == "direct":
            return "A recorded answer."
        if mode == "agent":
            return await agent.run(ctx.message)
        return await TextSession(agent=agent).run(ctx.message, context=ctx.store.bind())

    async with serving(server) as base_url, httpx.AsyncClient() as client:
        logging.getLogger("test.a2a").warning("worker marker")
        response = await client.post(f"{base_url}/desk/v1", json=message_send("A question."))
        assert "A recorded answer." in response.text

    report_records = [record.body.string_value for record in report_logs(uploads)]
    for source in ("worker", "handler", "model"):
        assert report_records.count(f"{source} marker") == int(source in markers)
    assert set(uploads) - {"metrics"} == signals
    if not signals:
        assert not uploads
    assert ("session report" in report_records) == ("logs" in signals)
    assert ("chat item" in report_records) == ("recordings" in signals)
    if "recordings" in signals:
        (body,) = uploads["recordings"]
        assert b"A question." in body and b"A recorded answer." in body
        assert b"audio/ogg" not in body


@pytest.mark.parametrize("fails", [False, True])
async def test_a_session_with_two_runs_uploads_once(
    thread_storage: Storage, uploads: dict[str, list[bytes]], fails: bool
) -> None:
    server = AgentServer(
        storage=thread_storage,
        agent_name="front-desk",
        api_key="APItest",
        api_secret="secret-secret-secret-secret-secret",
    )

    @server.a2a_session(endpoint="desk", description="Help.")
    async def desk(ctx: A2ASessionContext) -> object:
        def say(reply: str) -> FakeLLM:
            def respond(_: object) -> str:
                logging.getLogger("test.a2a").warning("log %s", reply)
                return reply

            return FakeLLM(respond)

        first = Agent(name="triage", instructions="Route.", llm=say("triage reply"))
        second = Agent(name="billing", instructions="Bill.", llm=say("billing reply"))
        await first.run(ctx.message)
        result = await second.run(ctx.message)
        if fails:
            raise ValueError("after both runs")
        return result

    async with serving(server) as base_url, httpx.AsyncClient() as client:
        body = message_send("A question.")
        body["params"]["message"]["metadata"] = {
            "https://livekit.io/a2a/ext/agents/v1/channel": "sms"
        }  # type: ignore[index]
        response = await client.post(f"{base_url}/desk/v1", json=body)
        thread = response.json()["result"]["task"]["contextId"]

    (upload,) = uploads["recordings"]
    for marker in (b"A question.", b"triage reply", b"billing reply"):
        assert upload.count(marker) == 1
    (run_id,) = set(re.findall(rb"run_[A-Za-z0-9]{12}", upload))
    header = upload.split(b"\r\n\r\n", 1)[1].split(b"\r\n--", 1)[0]
    # Fields 12 to 14 of `MetricsRecordingHeader`, which the installed protocol lacks.
    assert header.endswith(b"\x62\x0f" + thread.encode() + b"\x6a\x03sms" + b"\x72\x10" + run_id)
    assert b"AJ_" not in upload

    assert [span.name for span in spans(uploads)].count("agent_run") == 2
    records = [*spans(uploads), *report_logs(uploads)]
    for reply in ("triage reply", "billing reply"):
        assert [r.body.string_value for r in report_logs(uploads)].count(f"log {reply}") == 1
    for record in records:
        attributes = {a.key: a.value.string_value for a in record.attributes}
        assert attributes["lk.a2a.run_id"] == run_id.decode()
        assert (attributes["lk.thread_id"], attributes["lk.channel"]) == (thread, "sms")
        assert not {"job_id", "lk.job_id", "room_id"} & attributes.keys()
    (usage,) = [
        a.value.array_value.values
        for r in report_logs(uploads)
        if r.body.string_value == "session report"
        for a in r.attributes
        if a.key == "usage"
    ]
    assert (
        sum(
            field.value.int_value
            for model in usage
            for field in model.kvlist_value.values
            if field.key == "requests"
        )
        == 2
    )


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
    assert len(records) == len(inputs) + 2
    transcripts = uploads["recordings"]
    assert len(transcripts) == 2
    for payloads in (records, transcripts):
        for marker in (*inputs, "first reply", "second reply"):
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


@pytest.mark.parametrize("status", [Working("private status"), Rejected("private status")])
async def test_direct_status_is_not_an_assistant_message(
    thread_storage: Storage, uploads: dict[str, list[bytes]], status: Working | Rejected
) -> None:
    server = AgentServer(
        storage=thread_storage,
        agent_name="desk",
        api_key="test",
        api_secret="secret-secret-secret-secret-secret",
    )

    @server.a2a_session(endpoint="desk", description="Help.")
    async def desk(ctx: A2ASessionContext) -> object:
        return status

    async with serving(server) as url, httpx.AsyncClient() as client:
        response = await client.post(f"{url}/desk/v1", json=message_send("Question"))
        assert "private status" in response.text
    (body,) = uploads["recordings"]
    assert b"Question" in body and b"private status" not in body
    (item,) = [r for r in report_logs(uploads) if r.body.string_value == "chat item"]
    assert b"Question" in item.SerializeToString()


async def test_live_recording_keeps_progress_with_its_own_request(
    thread_storage: Storage, uploads: dict[str, list[bytes]]
) -> None:
    from .test_live_inbox import BookingService, front_desk, send, streaming

    service = BookingService()
    server = AgentServer(
        storage=thread_storage,
        agent_name="desk",
        api_key="test",
        api_secret="secret-secret-secret-secret-secret",
    )
    agent = front_desk(service)

    @server.a2a_session(endpoint="desk", description="Help.", inbox="live")
    async def desk(ctx: A2ASessionContext) -> object:
        return await agent.run(ctx.message, context=ctx.store.bind())

    async with (
        serving(server) as url,
        httpx.AsyncClient(base_url=url + "/desk") as client,
        streaming(client, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(lambda: booking.progress(), "booking never reported progress")
        await client.post(
            "/v1",
            json=send("When is check-in?", "m-side", context_id=str(booking.task["contextId"])),
        )
        service.gate.set()
        await until(lambda: booking.reader.done(), "booking did not settle")

    booking_body, side_body = sorted(
        uploads["recordings"], key=lambda b: b"Reserve a room." not in b
    )
    for marker in (b"Reserve a room.", b"Booked reservation R1."):
        assert booking_body.count(marker) == 1 and marker not in side_body
    for marker in (b"When is check-in?", b"Check-in is at 3pm."):
        assert side_body.count(marker) == 1 and marker not in booking_body
    requests = [
        field.value.int_value
        for record in report_logs(uploads)
        if record.body.string_value == "session report"
        for attr in record.attributes
        if attr.key == "usage"
        for model in attr.value.array_value.values
        for field in model.kvlist_value.values
        if field.key == "requests"
    ]
    assert sorted(requests) == [1, 3]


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


async def test_failed_door_close_still_closes_thread_server(
    thread_storage: Storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, Mock

    from livekit.agents import telemetry

    server = AgentServer(storage=thread_storage, agent_name="desk")
    runtime = Mock(run=AsyncMock())
    thread_server = Mock(aclose=AsyncMock())
    door = Mock(aclose=AsyncMock(side_effect=RuntimeError("door close failed")))
    other = Mock(aclose=AsyncMock())
    shutdown = AsyncMock()
    monkeypatch.setattr(telemetry, "_install", Mock())
    monkeypatch.setattr(telemetry, "_shutdown", shutdown)
    monkeypatch.setattr(server, "_ensure_runtime", lambda: runtime)
    monkeypatch.setattr(server, "_thread_server", thread_server)
    monkeypatch.setattr(
        server,
        "_a2a_endpoints",
        {"desk": Mock(_door=lambda: door), "other": Mock(_door=lambda: other)},
    )

    with pytest.raises(RuntimeError, match="door close failed"):
        await server._run(unregistered=True)

    other.aclose.assert_awaited_once()
    thread_server.aclose.assert_awaited_once()
    shutdown.assert_awaited_once()
    assert server._thread_server is None


async def test_live_routing_records_under_the_side_request(
    thread_storage: Storage, uploads: dict[str, list[bytes]]
) -> None:
    from .test_live_inbox import BookingService, front_desk, send, streaming

    service = BookingService()
    agent = front_desk(service)

    def classify(_: object) -> FunctionToolCall:
        logging.getLogger("test.a2a").warning("routing marker")
        return tool_call("route_input_response", candidates=[], unclear=False)

    router = FakeLLM(classify, model="side-router")
    server = AgentServer(
        storage=thread_storage,
        agent_name="desk",
        api_key="test",
        api_secret="secret-secret-secret-secret-secret",
    )

    @server.a2a_session(endpoint="desk", description="Help.", inbox="live")
    async def desk(ctx: A2ASessionContext) -> object:
        session = TextSession(agent=agent, delegation=DelegationOptions(routing_model=router))
        return await session.run(ctx.message, context=ctx.store.bind())

    async with (
        serving(server) as url,
        httpx.AsyncClient(base_url=url + "/desk") as client,
        streaming(client, send("Reserve a room.", "m-booking")) as booking,
    ):
        try:
            await until(lambda: booking.progress(), "booking never reported progress")
            thread = booking.task["contextId"]
            assert isinstance(thread, str)
            asked = await client.post("/v1", json=send("Which room?", "m-ask", context_id=thread))
            assert "TASK_STATE_INPUT_REQUIRED" in asked.text
            side = await client.post(
                "/v1", json=send("When is check-in?", "m-side", context_id=thread)
            )
            assert "Check-in is at 3pm." in side.text
        finally:
            service.gate.set()
        await until(lambda: booking.reader.done(), "booking did not settle")

    assert len(router.requests) == 1

    def run_ids(marker: bytes) -> set[str]:
        return {
            attribute.value.string_value
            for record in [*spans(uploads), *report_logs(uploads)]
            if marker in record.SerializeToString()
            for attribute in record.attributes
            if attribute.key == "lk.a2a.run_id"
        }

    (side_body,) = [
        body
        for body in uploads["recordings"]
        if b"When is check-in?" in body and b"Reserve a room." not in body
    ]
    (side_run,) = run_ids(b"routing marker")
    assert side_run.encode() in side_body
    assert run_ids(b"side-router") == {side_run}
