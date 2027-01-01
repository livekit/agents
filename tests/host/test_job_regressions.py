"""A job's Python callbacks driven by the native job runner: shutdown order, the job's
credentials and headers, failures it must report, and the sessions it ends."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import os
import sys
import types
from collections.abc import AsyncIterator
from pathlib import Path

import jwt
import pytest
from aiohttp import web

from livekit import api, rtc
from livekit.agents import Agent, JobContext, Plugin, VoiceSession, _core, cli, telemetry
from livekit.agents.beta import EndCallTool, ToolCalledEvent
from livekit.agents.http import client as http
from livekit.agents.ipc import load_preload_modules
from livekit.agents.job import get_job_context
from livekit.agents.storage import Storage, _call_thread
from livekit.agents.voice import CloseEvent
from livekit.protocol import agent, models
from tests.fakes import (
    FakeAudioInput,
    FakeAudioOutput,
    FakeLLM,
    FakeSTT,
    FakeTTS,
    FakeVAD,
    tool_call,
)

from .conftest import RunJob
from .ipc import job_runner, running_job

KEY, SECRET = "server-key", "server-secret-at-least-32-bytes-long"


@pytest.mark.parametrize("resolved", [True, False])
async def test_job_logs_carry_only_the_resolved_thread(
    run_job: RunJob,
    thread_storage: Storage,
    caplog: pytest.LogCaptureFixture,
    resolved: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job's log lines carry `lk.thread_id` once its thread resolved, over a caller's own
    value for that key, and the SDK adds none for a thread that did not resolve."""
    thread_id = (
        (await thread_storage.threads.create_thread()).thread_id if resolved else "AT_missing"
    )

    async def entrypoint(ctx: JobContext) -> None:
        logging.getLogger("app").warning("plain")
        logging.getLogger("app").warning(
            "inside job", extra={"lk.thread_id": "AT_requested", "lk.channel": "stale"}
        )
        ctx.shutdown("done")

    job = agent.Job(id="AJ_logs", room=models.Room(name="logs"), thread_id=thread_id)
    output = io.StringIO()
    monkeypatch.setattr(sys, "stdout", output)
    handler = cli.setup_logging("info", "json")
    try:
        await run_job(entrypoint, job, storage=thread_storage)
        logging.getLogger("app").warning("outside job")
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
    [logged] = [json.loads(line) for line in output.getvalue().splitlines() if "plain" in line]
    assert "thread_id" not in logged
    assert logged.get("lk.thread_id") == (thread_id if resolved else None)
    assert logged["lk.channel"] == "voice"
    plain, inside, outside = [r for r in caplog.records if r.name == "app"]
    assert getattr(plain, "lk.thread_id", None) == (thread_id if resolved else None)
    # The SDK owns the key once it has a thread; without one it leaves a caller's value alone.
    assert getattr(inside, "lk.thread_id") == (thread_id if resolved else "AT_requested")
    assert getattr(inside, "lk.channel") == "voice"
    assert not hasattr(outside, "lk.thread_id") and not hasattr(outside, "lk.channel")


async def test_an_unresolved_call_thread_warns_with_the_requested_id(
    thread_storage: Storage, caplog: pytest.LogCaptureFixture
) -> None:
    job = agent.Job(id="AJ_missing", thread_id="AT_missing")
    assert await _call_thread(thread_storage, job) is None
    (record,) = [r for r in caplog.records if "could not be resolved" in r.message]
    assert record.levelno == logging.WARNING
    assert record.__dict__["requested_thread_id"] == "AT_missing"


@pytest.mark.parametrize(
    ("requested", "warned"),
    [("AT_alias", True), ("AT_canonical", False), ("", False)],
)
async def test_a_call_thread_warns_only_when_it_resolves_to_another_id(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, requested: str, warned: bool
) -> None:
    class Threads:
        async def _core_call_thread(self, job: agent.Job) -> object:
            return types.SimpleNamespace(thread_id="AT_canonical") if job.thread_id else None

    # The handle needs a native storage; only the resolved ID matters here.
    monkeypatch.setattr(
        "livekit.agents.storage.Thread",
        lambda storage, thread_id, partition_key: types.SimpleNamespace(id=thread_id),
    )
    storage: Storage = types.SimpleNamespace(threads=Threads())  # type: ignore[assignment]
    thread = await _call_thread(storage, agent.Job(id="AJ_alias", thread_id=requested))
    assert (thread.id if thread is not None else None) == ("AT_canonical" if requested else None)
    records = [r for r in caplog.records if "resolved to another ID" in r.message]
    assert len(records) == int(warned)
    if warned:
        assert records[0].levelno == logging.WARNING
        assert records[0].__dict__["requested_thread_id"] == "AT_alias"
        assert records[0].__dict__["lk.thread_id"] == "AT_canonical"


@pytest.fixture
async def livekit_api() -> AsyncIterator[tuple[str, list[tuple[str, str]]]]:
    """A LiveKit server API answering `DeleteRoom` with the server's key; yields its URL and
    each (signing key, room) it was asked to delete."""
    deleted: list[tuple[str, str]] = []

    async def delete(request: web.Request) -> web.Response:
        token = request.headers["Authorization"].removeprefix("Bearer ")
        claims = jwt.decode(token, SECRET, algorithms=["HS256"], issuer=KEY)
        deleted.append((claims["iss"], api.DeleteRoomRequest.FromString(await request.read()).room))
        return web.Response(
            body=api.DeleteRoomResponse().SerializeToString(), content_type="application/protobuf"
        )

    async def headers(request: web.Request) -> web.Response:
        return web.json_response(dict(request.headers))

    app = web.Application()
    app.router.add_post("/twirp/livekit.RoomService/DeleteRoom", delete)
    app.router.add_get("/headers", headers)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    yield f"http://127.0.0.1:{runner.addresses[0][1]}", deleted
    await runner.cleanup()


@pytest.mark.parametrize("entrypoint_raises", [False, True])
async def test_shutdown_runs_session_end_then_the_shutdown_callbacks(
    run_job: RunJob, entrypoint_raises: bool
) -> None:
    """`on_session_end` runs first, then every shutdown callback (with or without the
    reason), even when the entrypoint raised; the job's room has its assigned name though it
    never connected.

    https://github.com/livekit/agents/issues/1512 https://github.com/livekit/agents/pull/5741
    https://github.com/livekit/agents/pull/716
    """
    seen: list[str] = []

    async def close() -> None:
        seen.append("close")

    async def close_with_reason(reason: str) -> None:
        seen.append("close with a reason" if reason else "close with an empty reason")

    async def entrypoint(ctx: JobContext) -> None:
        ctx.add_shutdown_callback(close)
        ctx.add_shutdown_callback(close_with_reason)
        if entrypoint_raises:
            raise RuntimeError("entrypoint failed")
        ctx.shutdown("finished")

    async def session_end(ctx: JobContext) -> None:
        seen.append(f"session end in {ctx.room.name}")

    job = agent.Job(id="AJ_shutdown", room=models.Room(name="assigned-room"))
    await run_job(entrypoint, job, session_end=session_end, fake_job=False)

    assert seen[0] == "session end in assigned-room"
    assert sorted(seen[1:]) == ["close", "close with a reason"]


async def test_the_job_api_signs_with_the_servers_credentials_not_the_environment(
    run_job: RunJob,
    livekit_api: tuple[str, list[tuple[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`ctx.api` calls the server's URL signed with its key, over different LIVEKIT_*
    variables in the environment. https://github.com/livekit/agents/issues/2651"""
    url, deleted = livekit_api
    monkeypatch.setenv("LIVEKIT_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("LIVEKIT_API_KEY", "environment-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "environment-secret")

    async def entrypoint(ctx: JobContext) -> None:
        await ctx.api.room.delete_room(api.DeleteRoomRequest(room="assigned"))
        ctx.shutdown("done")

    server_env = {"LIVEKIT_URL": url, "LIVEKIT_API_KEY": KEY, "LIVEKIT_API_SECRET": SECRET}
    await run_job(entrypoint, agent.Job(id="AJ_credentials"), env=server_env, fake_job=False)

    assert deleted == [(KEY, "assigned")]


async def test_a_key_and_secret_sign_the_jobs_tokens_over_a_worker_token(
    run_job: RunJob,
    livekit_api: tuple[str, list[tuple[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A key mode job, with `LIVEKIT_TOKEN` also set in the environment and the settings.

    Catches a job that sends the worker token as its API credential, or that asks the server for
    a participant token that it can sign itself.
    """
    url, deleted = livekit_api
    monkeypatch.setenv("LIVEKIT_TOKEN", "worker-token")
    participant: list[str] = []

    async def entrypoint(ctx: JobContext) -> None:
        await ctx.api.room.delete_room(api.DeleteRoomRequest(room="assigned"))
        participant.append(await ctx.create_participant_token(identity="avatar", kind="agent"))
        ctx.shutdown("done")

    server_env = {
        "LIVEKIT_URL": url,
        "LIVEKIT_API_KEY": KEY,
        "LIVEKIT_API_SECRET": SECRET,
        "LIVEKIT_TOKEN": "worker-token",
    }
    job = agent.Job(id="AJ_keyed", room=models.Room(name="assigned"))
    await run_job(entrypoint, job, env=server_env, fake_job=False)

    assert deleted == [(KEY, "assigned")]
    [token] = participant
    claims = jwt.decode(token, SECRET, algorithms=["HS256"], issuer=KEY)
    assert (claims["sub"], claims["kind"], claims["video"]["room"]) == (
        "avatar",
        "agent",
        "assigned",
    )


async def test_a_console_job_connects_and_finds_its_user_without_a_server(run_job: RunJob) -> None:
    """A console job's concurrent `connect()` calls both complete and `wait_for_participant`
    returns the console's user, with no LiveKit server behind the job."""
    users: list[str] = []

    async def entrypoint(ctx: JobContext) -> None:
        await asyncio.gather(ctx.connect(), ctx.connect())
        users.append((await ctx.wait_for_participant()).identity)
        ctx.shutdown("done")

    await run_job(entrypoint, agent.Job(id="AJ_console", room=models.Room(name="console")))

    assert len(users) == 1 and users[0]


async def test_deleting_a_console_jobs_room_calls_no_server(
    run_job: RunJob, livekit_api: tuple[str, list[tuple[str, str]]]
) -> None:
    """`ctx.delete_room()` on a console job answers without calling the LiveKit server."""
    url, deleted = livekit_api
    answers: list[object] = []

    async def entrypoint(ctx: JobContext) -> None:
        answers.append(await ctx.delete_room())
        ctx.shutdown("done")

    server_env = {"LIVEKIT_URL": url, "LIVEKIT_API_KEY": KEY, "LIVEKIT_API_SECRET": SECRET}
    await run_job(
        entrypoint, agent.Job(id="AJ_console", room=models.Room(name="console")), env=server_env
    )

    assert [type(answer) for answer in answers] == [api.DeleteRoomResponse]
    assert deleted == []


@pytest.mark.parametrize("fake_job", [False, True])
async def test_inference_headers_name_the_room_and_job_but_no_unconnected_participant(
    run_job: RunJob, livekit_api: tuple[str, list[tuple[str, str]]], fake_job: bool
) -> None:
    """A job's inference headers carry its room and job ids, and no agent participant id
    before it joined a room. https://github.com/livekit/agents/pull/5943"""
    url, _ = livekit_api
    received: list[object] = []

    async def entrypoint(ctx: JobContext) -> None:
        # the identity the job's inference requests carry, as the core reads it
        headers = dict(_core.inference_identity_headers())
        async with http.http_session().get(f"{url}/headers", headers=headers) as r:
            received.append(await r.json())
        ctx.shutdown("sent")

    job = agent.Job(id="AJ_headers", room=models.Room(sid="RM_headers"))
    await run_job(entrypoint, job, fake_job=fake_job)

    [headers] = received
    assert isinstance(headers, dict)
    assert (headers["X-LiveKit-Room-ID"], headers["X-LiveKit-Job-ID"]) == (
        "RM_headers",
        "AJ_headers",
    )
    assert "X-LiveKit-Agent-ID" not in headers


async def test_an_entrypoint_failure_is_logged_with_its_exception(
    run_job: RunJob, caplog: pytest.LogCaptureFixture
) -> None:
    """An exception escaping the entrypoint is logged with its message.
    https://github.com/livekit/agents/pull/244"""

    async def entrypoint(ctx: JobContext) -> None:
        raise RuntimeError("unhandled-entrypoint-regression")

    await run_job(entrypoint, agent.Job(id="AJ_unhandled"), fake_job=False)

    assert "unhandled exception while running the job task" in caplog.text
    assert "unhandled-entrypoint-regression" in caplog.text


async def test_an_unawaited_job_api_failure_is_logged(
    run_job: RunJob, caplog: pytest.LogCaptureFixture, no_livekit_credentials: None
) -> None:
    """A `delete_room` the entrypoint never awaits still reports its failure, before garbage
    collection would. https://github.com/livekit/agents/pull/5961"""
    pending: list[asyncio.Future[None]] = []

    async def entrypoint(ctx: JobContext) -> None:
        pending.append(ctx.delete_room("assigned-room"))
        while not pending[0].done():
            await asyncio.sleep(0)
        ctx.shutdown("done")

    await run_job(entrypoint, agent.Job(id="AJ_detached"), fake_job=False)

    assert "unknown error while deleting room" in caplog.text
    assert "url must be set" in caplog.text
    pending[0].exception()


async def test_session_events_shutdown_callbacks_and_session_end_see_the_job(
    run_job: RunJob, no_livekit_credentials: None
) -> None:
    """A session event handler, a shutdown callback and `on_session_end` each run in the job's
    context, so `get_job_context()` (and `delete_room_on_close`, which needs it) reach the job."""
    seen: list[tuple[str, str | None]] = []

    def job_id() -> str | None:
        ctx = get_job_context(required=False)
        return ctx.job.id if ctx is not None else None

    async def entrypoint(ctx: JobContext) -> None:
        async def shutdown(reason: str) -> None:
            seen.append(("shutdown", job_id()))

        ctx.add_shutdown_callback(shutdown)
        session = VoiceSession(llm=FakeLLM())
        session.on("close", lambda _: seen.append(("session event", job_id())))
        await session.start(Agent(instructions="Help."))
        await session.aclose()
        ctx.shutdown("done")

    async def session_end(ctx: JobContext) -> None:
        seen.append(("session end", job_id()))

    await run_job(entrypoint, agent.Job(id="AJ_context"), session_end=session_end)

    assert sorted(seen) == [
        ("session end", "AJ_context"),
        ("session event", "AJ_context"),
        ("shutdown", "AJ_context"),
    ]


async def test_an_end_call_tool_closes_the_session_and_shuts_the_job_down(
    run_job: RunJob, caplog: pytest.LogCaptureFixture, no_livekit_credentials: None
) -> None:
    """`EndCallTool` called inside the job's own call ends the reply, the session and the job,
    in that order, without deadlocking; the tool sees the job's context.

    https://github.com/livekit/agents/issues/3391 https://github.com/livekit/agents/issues/3969
    """
    seen: list[tuple[str, str | None]] = []
    replies: list[str | None] = []

    async def called(event: ToolCalledEvent) -> None:
        seen.append(("tool", get_job_context().job.id))

    async def entrypoint(ctx: JobContext) -> None:
        async def shutdown(reason: str) -> None:
            seen.append(("shutdown", reason))

        ctx.add_shutdown_callback(shutdown)
        closed = asyncio.Event()
        session = VoiceSession(llm=FakeLLM([tool_call("end_call"), "goodbye"]))

        @session.on("close")
        def on_close(event: CloseEvent) -> None:
            # The handle must settle before close; its Python waiter may resume later.
            assert reply.done()
            assert session.history.messages()[-1].text_content == "goodbye"
            seen.append(("close", event.reason.value))
            closed.set()

        await session.start(Agent(instructions="Help.", tools=[EndCallTool(on_tool_called=called)]))
        reply = session.generate_reply(user_input="bye")
        await reply
        replies.append(session.history.messages()[-1].text_content)
        await closed.wait()

    await run_job(entrypoint, agent.Job(id="AJ_end_call"))

    assert seen == [
        ("tool", "AJ_end_call"),
        ("close", "user_initiated"),
        ("shutdown", "user_initiated"),
    ]
    assert replies == ["goodbye"]
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


async def test_job_shutdown_closes_the_jobs_session_with_the_job_shutdown_reason(
    run_job: RunJob, no_livekit_credentials: None
) -> None:
    """The job closes both its primary and secondary sessions as `job_shutdown`.
    https://github.com/livekit/agents/pull/8039"""
    reasons: list[tuple[str, str]] = []

    async def entrypoint(ctx: JobContext) -> None:
        primary = VoiceSession(llm=FakeLLM())
        secondary = VoiceSession(llm=FakeLLM())
        primary.on("close", lambda ev: reasons.append(("primary", ev.reason.value)))
        secondary.on("close", lambda ev: reasons.append(("secondary", ev.reason.value)))
        await primary.start(Agent(instructions="Help."))
        await secondary.start(Agent(instructions="Help."))
        ctx.shutdown("done")

    await run_job(entrypoint, agent.Job(id="AJ_job_shutdown"))

    assert sorted(reasons) == [("primary", "job_shutdown"), ("secondary", "job_shutdown")]


def test_reserved_outcome_tags_cannot_disagree_with_the_outcome() -> None:
    """The reported outcome always matches its tags and reason.
    https://github.com/livekit/agents/issues/7486"""
    tagger = _core.Tagger()  # what `JobContext.tagger` is
    tagger.fail(reason="booking failed")
    tagger.add("lk.success")
    assert tagger.tags == {"lk.success"}
    assert tagger.outcome == "success"
    assert tagger.outcome_reason is None

    tagger.add("lk.fail")
    assert tagger.tags == {"lk.fail"}
    assert tagger.outcome == "fail"
    assert tagger.outcome_reason is None


def test_only_removing_the_active_outcome_tag_clears_its_reason() -> None:
    tagger = _core.Tagger()
    tagger.success(reason="done")
    tagger.add("voicemail:true")
    tagger.remove("voicemail:true")
    tagger.remove("lk.fail")
    assert tagger.tags == {"lk.success"}
    assert tagger.outcome == "success"
    assert tagger.outcome_reason == "done"

    tagger.remove("lk.success")
    assert tagger.tags == set()
    assert tagger.outcome is None
    assert tagger.outcome_reason is None


def test_a_plugin_listing_a_name_it_never_defines_still_lets_jobs_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job process preloads every registered plugin's exports before it is ready. A published
    plugin whose `__all__` names something it never defines (livekit-plugins-ai-coustics 0.3.5's
    `LiveKitCloud`) must not stop every job process from starting; its real exports still load."""
    package = tmp_path / "stale_plugin"
    package.mkdir()
    (package / "__init__.py").write_text(
        "import importlib\n"
        "__all__ = ['Enhancer', 'LiveKitCloud']\n"
        "def __getattr__(name):\n"
        "    if name != 'Enhancer':\n"
        "        raise AttributeError(name)\n"
        "    return importlib.import_module('.enhancer', __name__).Enhancer\n"
    )
    (package / "enhancer.py").write_text("class Enhancer: ...\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(
        Plugin, "registered_plugins", [types.SimpleNamespace(package="stale_plugin")]
    )
    try:
        load_preload_modules([])
        assert "stale_plugin.enhancer" in sys.modules
    finally:
        for name in [m for m in sys.modules if m.split(".")[0] == "stale_plugin"]:
            del sys.modules[name]


# -- a job in a process of its own


class _BrokenInput(FakeAudioInput):
    async def __anext__(self) -> rtc.AudioFrame:
        raise RuntimeError("input probe")


async def _process_entrypoint(ctx: JobContext) -> None:
    telemetry.configure(endpoint=os.environ["LK_TEST_OTLP_ENDPOINT"])
    logging.getLogger("app").warning("python line")
    failed = asyncio.Event()
    async with VoiceSession(
        vad=FakeVAD(), stt=FakeSTT(["x"]), llm=FakeLLM(["ok"]), tts=FakeTTS()
    ) as session:
        session.input.audio = _BrokenInput()
        session.output.audio = FakeAudioOutput()
        session.on("close", lambda _: failed.set())
        await session.start(Agent(instructions="Help."))
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(failed.wait(), 2)
    await telemetry._shutdown()
    ctx.shutdown("done")


async def test_a_process_jobs_log_lines_and_spans_carry_its_thread_and_job(
    thread_storage: Storage, capfd: pytest.CaptureFixture[str]
) -> None:
    """In a job process, a Python log line, a line the core logs and a span of the job all carry
    the job's id and its resolved thread."""
    spans: list[dict[str, object]] = []

    async def traces(request: web.Request) -> web.Response:
        from google.protobuf.json_format import MessageToDict
        from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
            ExportTraceServiceRequest,
        )

        body = await request.read()
        if request.headers.get("Content-Encoding") == "gzip":
            import gzip

            body = gzip.decompress(body)
        export = MessageToDict(ExportTraceServiceRequest.FromString(body))
        for resource in export.get("resourceSpans", []):
            for scope in resource.get("scopeSpans", []):
                spans.extend(scope.get("spans", []))
        return web.json_response({})

    app = web.Application()
    app.router.add_post("/v1/traces", traces)
    app.router.add_post("/v1/metrics", lambda _: web.json_response({}))
    server = web.AppRunner(app)
    await server.setup()
    await web.TCPSite(server, "127.0.0.1", 0).start()
    endpoint = f"http://127.0.0.1:{server.addresses[0][1]}"

    thread_id = (await thread_storage.threads.create_thread()).thread_id
    job = agent.Job(id="AJ_process", thread_id=thread_id)
    runner = job_runner(
        _process_entrypoint,
        thread=False,
        storage=thread_storage,
        env={"LK_TEST_OTLP_ENDPOINT": endpoint},
    )
    try:
        await runner.start()
        await runner.initialize()
        await runner.launch_job(running_job(job))
        await runner.join()
    finally:
        async with asyncio.timeout(10):
            await runner.aclose()
            await runner.join()
        await server.cleanup()

    lines = []
    for line in capfd.readouterr().out.splitlines():
        with contextlib.suppress(ValueError):
            lines.append(json.loads(line))
    for message in ("python line", "audio input failed"):
        [logged] = [line for line in lines if message in line.get("message", "")]
        assert logged.get("job_id") == "AJ_process", message
        assert logged.get("lk.thread_id") == thread_id, message
        assert logged.get("lk.channel") == "voice", message
    [session] = [span for span in spans if span["name"] == "agent_session"]
    fields = {a["key"]: a["value"] for a in session["attributes"]}  # type: ignore[union-attr]
    assert fields["job_id"] == {"stringValue": "AJ_process"}
    assert fields["lk.thread_id"] == {"stringValue": thread_id}
    assert fields["lk.channel"] == {"stringValue": "voice"}
