from __future__ import annotations

from multiprocessing import current_process

if current_process().name == "job_proc":
    import signal

    # Before any other import: the parent handles signals and asks the process to shut down.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

import asyncio
import contextlib
import contextvars
import logging
import os
import socket
import sys
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar, cast

from livekit import rtc

from .. import _core, _hosted_logs, telemetry
from .._generated.cli import LogLevel, LogStyle
from .._generated.telemetry import RecordingRequest
from .._generated.worker_ipc import StartJob
from ..http import client as http_client
from ..job import (
    JobContext,
    JobExecutorType,
    JobProcess,
    RunningJobInfo,
    SessionReport,
    _JobContextVar,
    callable_name,
)
from ..log import _LogFieldsFilter, logger
from ..storage import DEFAULT_PARTITION_KEY, Storage, _call_thread
from ..utils import aio, log_exceptions

_T = TypeVar("_T")


@dataclass
class JobArgs:
    job_entrypoint_fnc: Callable[[JobContext], Any]
    session_end_fnc: Callable[[JobContext], Awaitable[None]] | None
    simulation_end_fnc: Callable[[Any], Any] | None
    session_end_timeout: float
    preload_modules: tuple[str, ...] = ()
    user_arguments: Any | None = None
    mp_cch: socket.socket | PipeEnd | None = None
    log_config: tuple[LogLevel, LogStyle] | None = None
    logger_levels: dict[str, int] = field(default_factory=dict)
    env: tuple[tuple[str, str], ...] = ()
    # The server's storage, where the call's thread resolves.
    storage: Storage | None = None
    record: RecordingRequest | None = None
    partition_key: str = DEFAULT_PARTITION_KEY


def job_main(args: JobArgs) -> None:
    # A forkserver child inherits the forkserver's core; re-init it as a job process.
    _core.init(_core.Role.Job)
    os.environ.update(args.env)
    job_proc = _JobProc(args, JobExecutorType.PROCESS)
    log_to_stdout(args.log_config, args.logger_levels, job_proc.log_filter)
    serve_parent(cast("socket.socket | PipeEnd", args.mp_cch), job_proc)

    import traceback

    for t in threading.enumerate():
        if threading.main_thread() == t:
            continue

        if threading.current_thread() == t:
            continue

        if t.daemon:
            continue

        from concurrent.futures.thread import _threads_queues

        if t in _threads_queues:
            continue

        t.join(timeout=0.25)

        frames = sys._current_frames()
        frame = frames.get(t.ident)  # type: ignore

        logger.warning(
            f"non-daemon thread `{t.name}` may prevent the process from exiting",
            extra={"thread_id": t.native_id, "thread_name": t.name},
        )

        if frame is not None:
            logger.warning("stack for `%s`:\n%s", t.name, "".join(traceback.format_stack(frame)))


class _JobProc:
    def __init__(self, args: JobArgs, executor_type: JobExecutorType) -> None:
        self._args = args
        self._executor_type = executor_type
        self._server_env = dict(args.env)
        self._tasks = aio.TaskSet()
        self.log_filter = _LogFieldsFilter({"pid": os.getpid()})
        self._client: _core.IpcClient
        self._loop_monitor = telemetry._LoopMonitor()

    def initialize(self, http_proxy: str | None) -> None:
        self._job_proc = JobProcess(
            executor_type=self._executor_type,
            user_arguments=self._args.user_arguments,
            http_proxy=http_proxy,
        )
        from . import _preload, load_preload_modules

        load_preload_modules(self._args.preload_modules)
        # After the preloads, so a tracer provider an application installs there is kept.
        telemetry._install()
        _preload._step("the livekit-rtc runtime", _preload._rtc_runtime)
        _preload._step("the local inference models", _preload._local_inference_models)

    async def _core_start_job(self, job: StartJob) -> _core.JobRun:
        token = telemetry._starting.set(
            telemetry._TelemetryContext(telemetry._process.native.for_call())
        )
        try:
            run = self._start_job(job.info)
            if self._args.storage is not None:
                self._job_ctx._thread = await _call_thread(
                    self._args.storage, job.info.job, partition_key=self._args.partition_key
                )
            thread = self._job_ctx.thread
            if thread is not None:
                self._job_ctx._telemetry = self._job_ctx._telemetry.with_thread(thread.id)
                self.log_filter.context = self._job_ctx._telemetry
                telemetry._starting.set(telemetry._job_context().with_thread(thread.id))
            await self._job_ctx._prepare_store(self._args.partition_key)
        finally:
            telemetry._starting.reset(token)
        # The root span must exist before the job task can run.
        run.start_trace(
            job, thread.id if thread is not None else None, *self._job_ctx._early_log_options()
        )
        job_task = self._tasks.spawn(self._run_job_task(), name="job_task")
        job_task.add_done_callback(lambda _: self._client.stop())
        return run

    def _core_update_hosted_logs(self, enabled: bool) -> None:
        if (output := self._job_ctx._hosted_output) is not None:
            output.update_logs(enabled)

    async def _core_ping(self) -> None:
        # Empty on purpose: the pong measures the loop's responsiveness.
        ...

    async def aclose(self) -> None:
        try:
            await self._tasks.aclose()
        finally:
            # Storage setup can fail before the job task takes over cleanup.
            if ctx := getattr(self, "_job_ctx", None):
                ctx._close_hosted_output()

    def _start_job(self, info: RunningJobInfo) -> _core.JobRun:
        attribution = telemetry._TelemetryContext(
            telemetry._job_context().native.for_job(
                info.job, telemetry._process_fields().sdk_version
            )
        )
        self.log_filter.context = attribution
        if info.fake_job:
            self._room = cast(rtc.Room, _mock_room())
        else:
            self._room = rtc.Room()
        self._room._info.name = info.job.room.name

        self._run = _core.JobRun(
            fake_job=info.fake_job,
            session_end_timeout=self._args.session_end_timeout,
            redaction=info.job.enable_redaction,
            url=info.url,
            session_end=callable_name(self._args.session_end_fnc)
            if self._args.session_end_fnc
            else None,
            api_key=self._server_env.get("LIVEKIT_API_KEY") or "",
            api_secret=self._server_env.get("LIVEKIT_API_SECRET") or "",
        )
        self._room.on("disconnected", lambda *_: self._run.room_disconnected())
        self._job_ctx = JobContext(
            proc=self._job_proc,
            info=info,
            attribution=attribution,
            room=self._room,
            run=self._run,
            server_env=self._server_env,
            record=self._args.record,
        )
        self._job_ctx._simulation_end_fnc = self._args.simulation_end_fnc
        if _hosted_logs.logs_handed_off():
            job = info.job
            fields = {**self.log_filter.fields, "job_id": job.id, "agent_name": job.agent_name}
            if self._executor_type == JobExecutorType.THREAD:
                _hosted_logs.install_thread_router()
                output = _hosted_logs.thread_job_output
            else:
                output = _hosted_logs.redirect_job_output
            self._job_ctx._hosted_output = output(job.id, fields, redaction=job.enable_redaction)

        return self._run

    async def _run_job_task(self) -> None:
        self._job_ctx._on_setup()

        job_ctx_token = _JobContextVar.set(self._job_ctx)
        output_token = _hosted_logs.current_job_output.set(self._job_ctx._hosted_output)
        http_client._new_session_ctx()
        # The core calls the steps below from its own tasks; _in_job restores this context.
        self._http_session = http_client._ContextVar.get()

        try:
            await self._run.run(self)
        finally:
            await self._run.close_tasks()
            self._loop_monitor.stop()

            await self._job_ctx._on_cleanup()
            await http_client._close_http_ctx()
            _hosted_logs.current_job_output.reset(output_token)
            _JobContextVar.reset(job_ctx_token)

    def _in_job(self, awaitable: Awaitable[_T], name: str) -> asyncio.Task[_T]:
        ctx = contextvars.copy_context()
        ctx.run(_JobContextVar.set, self._job_ctx)
        ctx.run(_hosted_logs.current_job_output.set, self._job_ctx._hosted_output)
        ctx.run(http_client._ContextVar.set, self._http_session)

        async def run() -> _T:
            return await awaitable

        return self._tasks.spawn(run(), name=name, context=ctx)

    async def _core_start_entrypoint(self) -> asyncio.Task[None]:
        # Here so stalls are parented under the entrypoint's span, current at this point.
        self._loop_monitor.start(
            self._job_ctx._telemetry.native,
            whole_process=self._executor_type == JobExecutorType.PROCESS,
        )
        return self._in_job(self._args.job_entrypoint_fnc(self._job_ctx), "job_user_entrypoint")

    async def _core_close_session(self) -> None:
        if sessions := self._job_ctx._sessions:
            await self._in_job(asyncio.gather(*(s.aclose() for s in sessions)), "job_close_session")
            await self._in_job(self._job_ctx._snapshot_session(), "job_snapshot_session")

    async def _core_session_end(self) -> None:
        assert self._args.session_end_fnc is not None
        await self._in_job(self._args.session_end_fnc(self._job_ctx), "job_session_end")

    async def _core_session_report(self) -> SessionReport | None:
        ctx = self._job_ctx
        if ctx._primary_agent_session is None:
            return None
        return ctx.make_session_report()

    async def _core_shutdown_callback(
        self, callback: Callable[..., Awaitable[None]], reason: str | None
    ) -> None:
        args = () if reason is None else (reason,)
        await self._in_job(_awaited(callback, args), "job_shutdown_callback")


async def _awaited(callback: Callable[..., Awaitable[None]], args: tuple[str, ...]) -> None:
    # Wraps any awaitable (e.g. a lambda returning a future) in a coroutine for create_task.
    await callback(*args)


def thread_main(args: JobArgs) -> None:
    serve_parent(
        cast("socket.socket | PipeEnd", args.mp_cch), _JobProc(args, JobExecutorType.THREAD)
    )


def log_to_stdout(
    config: tuple[LogLevel, LogStyle] | None, levels: dict[str, int], log_filter: _LogFieldsFilter
) -> None:
    from ..cli import setup_logging

    setup_logging(*(config or ("warn", "json"))).addFilter(log_filter)
    for name, level in levels.items():
        logging.getLogger(name).setLevel(level)


class PipeEnd:
    # Windows named-pipe handle, duplicated into the job process when pickled.

    def __init__(self, handle: int) -> None:
        self._handle: int | None = handle

    def __reduce__(self) -> tuple[type[PipeEnd], tuple[int]]:
        from multiprocessing.context import get_spawning_popen

        popen: Any = get_spawning_popen()
        return (PipeEnd, (popen.duplicate_for_child(self._handle),))

    def dup(self) -> PipeEnd:
        if sys.platform != "win32":
            raise NotImplementedError("a pipe end exists only on Windows")
        import _winapi

        process = _winapi.GetCurrentProcess()
        return PipeEnd(
            _winapi.DuplicateHandle(
                process, self._handle, process, 0, False, _winapi.DUPLICATE_SAME_ACCESS
            )
        )

    def detach(self) -> int:
        handle, self._handle = self._handle, None
        assert handle is not None, "the pipe end was already detached"
        return handle

    def close(self) -> None:
        if sys.platform == "win32" and self._handle is not None:
            import _winapi

            _winapi.CloseHandle(self.detach())


def serve_parent(mp_cch: socket.socket | PipeEnd, host: Any) -> None:
    client = _core.IpcClient(
        mp_cch.detach(), host.initialize, process=host._executor_type == JobExecutorType.PROCESS
    )
    host._client = client

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.set_debug(client.asyncio_debug)
    loop.slow_callback_duration = 0.1

    try:
        task = loop.create_task(_serve(client, host), name="proc_client_main")  # noqa: TID251 the loop's root task, joined by close_loop
        while not task.done():
            # The parent drives shutdown through IPC, not signals.
            with contextlib.suppress(KeyboardInterrupt):
                loop.run_until_complete(task)
    finally:
        # Full asyncio.run()-style teardown: a thread runner reuses the process.
        try:
            aio.close_loop(loop)
        finally:
            asyncio.set_event_loop(None)


@log_exceptions(logger=logger)
async def _serve(client: _core.IpcClient, host: Any) -> None:
    try:
        await client.serve(host)
    finally:
        await host.aclose()
        # A thread runner shares the server's exporter.
        if host._executor_type == JobExecutorType.PROCESS:
            await telemetry._shutdown()
        await client.aclose()


def _mock_room() -> Any:
    from unittest.mock import AsyncMock, create_autospec

    MockRoom = create_autospec(rtc.Room, instance=True)
    MockRoom.local_participant = create_autospec(rtc.LocalParticipant, instance=True)
    # Autospec attributes are truthy mocks; pin real values so they don't leak into headers.
    MockRoom.local_participant.sid = ""
    MockRoom.local_participant.identity = "agent"
    MockRoom.local_participant.kind = rtc.ParticipantKind.PARTICIPANT_KIND_AGENT
    MockRoom._info = create_autospec(rtc.room.proto_room.RoomInfo, instance=True)  # type: ignore
    MockRoom.isconnected.return_value = True
    MockRoom.name = "console"
    MockRoom.metadata = ""
    MockRoom.num_participants = 2
    MockRoom.num_publishers = 2
    MockRoom.connection_state = rtc.ConnectionState.CONN_CONNECTED
    MockRoom.departure_timeout = 0
    MockRoom.empty_timeout = 0

    MockRoom.sid = AsyncMock(return_value="RM_mock_sid")

    mock_remote_participant = create_autospec(rtc.RemoteParticipant, instance=True)
    mock_remote_participant.identity = "mock_user"
    mock_remote_participant.sid = "PA_mock_user"
    mock_remote_participant.kind = rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD
    mock_remote_participant.state = rtc.ParticipantState.PARTICIPANT_STATE_ACTIVE
    MockRoom.remote_participants = {mock_remote_participant.identity: mock_remote_participant}
    return MockRoom
