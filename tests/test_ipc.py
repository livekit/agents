from __future__ import annotations

import asyncio
import ctypes
import io
import json
import logging
import multiprocessing as mp
import os
import pickle
import socket
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import timedelta
from multiprocessing.context import BaseContext
from typing import ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import psutil
import pytest

from livekit import api
from livekit.agents import JobContext, JobProcess, ipc, job, utils
from livekit.agents.ipc.log_queue import LogQueueHandler, LogQueueListener
from livekit.agents.llm import LLMError
from livekit.agents.utils.aio import duplex_unix
from livekit.agents.voice.events import CloseReason
from livekit.protocol import agent, models

pytestmark = [pytest.mark.unit, pytest.mark.concurrent]


@dataclass
class EmptyMessage:
    MSG_ID: ClassVar[int] = 0


@dataclass
class SomeDataMessage:
    MSG_ID: ClassVar[int] = 1
    string: str = ""
    number: int = 0
    double: float = 0.0
    data: bytes = b""

    def write(self, b: io.BytesIO) -> None:
        ipc.channel.write_string(b, self.string)
        ipc.channel.write_int(b, self.number)
        ipc.channel.write_double(b, self.double)
        ipc.channel.write_bytes(b, self.data)

    def read(self, b: io.BytesIO) -> None:
        self.string = ipc.channel.read_string(b)
        self.number = ipc.channel.read_int(b)
        self.double = ipc.channel.read_double(b)
        self.data = ipc.channel.read_bytes(b)


IPC_MESSAGES = {
    EmptyMessage.MSG_ID: EmptyMessage,
    SomeDataMessage.MSG_ID: SomeDataMessage,
}


def _start_echo_peer(sock: socket.socket) -> threading.Thread:
    async def _pong() -> None:
        cch = await utils.aio.duplex_unix._AsyncDuplex.open(sock)
        while True:
            try:
                msg = await ipc.channel.arecv_message(cch, IPC_MESSAGES)
                await ipc.channel.asend_message(cch, msg)
            except utils.aio.duplex_unix.DuplexClosed:
                break

    thread = threading.Thread(target=asyncio.run, args=(_pong(),), daemon=True)
    thread.start()
    return thread


async def test_async_channel():
    mp_pch, mp_cch = socket.socketpair()
    pch = await utils.aio.duplex_unix._AsyncDuplex.open(mp_pch)
    peer = _start_echo_peer(mp_cch)

    await ipc.channel.asend_message(pch, EmptyMessage())
    assert await ipc.channel.arecv_message(pch, IPC_MESSAGES) == EmptyMessage()

    await ipc.channel.asend_message(
        pch, SomeDataMessage(string="hello", number=42, double=3.14, data=b"world")
    )
    assert await ipc.channel.arecv_message(pch, IPC_MESSAGES) == SomeDataMessage(
        string="hello", number=42, double=3.14, data=b"world"
    )

    await pch.aclose()
    await asyncio.to_thread(peer.join)


def test_sync_channel():
    mp_pch, mp_cch = socket.socketpair()
    pch = utils.aio.duplex_unix._Duplex.open(mp_pch)
    peer = _start_echo_peer(mp_cch)

    ipc.channel.send_message(pch, EmptyMessage())
    assert ipc.channel.recv_message(pch, IPC_MESSAGES) == EmptyMessage()

    ipc.channel.send_message(
        pch, SomeDataMessage(string="hello", number=42, double=3.14, data=b"world")
    )
    assert ipc.channel.recv_message(pch, IPC_MESSAGES) == SomeDataMessage(
        string="hello", number=42, double=3.14, data=b"world"
    )

    pch.close()
    peer.join()


def _generate_fake_job() -> job.RunningJobInfo:
    return job.RunningJobInfo(
        job=agent.Job(id="fake_job_" + str(uuid.uuid4().hex), type=agent.JobType.JT_ROOM),
        url="fake_url",
        token="fake_token",
        accept_arguments=job.JobAcceptArguments(name="", identity="", metadata=""),
        worker_id="fake_id",
        fake_job=True,
    )


@dataclass
class _StartArgs:
    initialize_counter: mp.Value
    entrypoint_counter: mp.Value
    shutdown_counter: mp.Value
    initialize_simulate_work_time: float
    entrypoint_simulate_work_time: float
    shutdown_simulate_work_time: float
    update_ev: mp.Condition


def _new_start_args(mp_ctx: BaseContext) -> _StartArgs:
    return _StartArgs(
        initialize_counter=mp_ctx.Value(ctypes.c_uint),
        entrypoint_counter=mp_ctx.Value(ctypes.c_uint),
        shutdown_counter=mp_ctx.Value(ctypes.c_uint),
        initialize_simulate_work_time=0.0,
        entrypoint_simulate_work_time=0.0,
        shutdown_simulate_work_time=0.0,
        update_ev=mp_ctx.Condition(),
    )


def _initialize_proc(proc: JobProcess) -> None:
    start_args: _StartArgs = proc.user_arguments

    # incrementing isn't atomic (the lock should be reentrant by default)
    with start_args.initialize_counter.get_lock():
        start_args.initialize_counter.value += 1

    time.sleep(start_args.initialize_simulate_work_time)

    with start_args.update_ev:
        start_args.update_ev.notify()


def _failing_initialize_proc(proc: JobProcess) -> None:
    raise RuntimeError("simulated init failure")


async def _job_entrypoint(job_ctx: JobContext) -> None:
    start_args: _StartArgs = job_ctx.proc.user_arguments

    async def _job_shutdown() -> None:
        with start_args.shutdown_counter.get_lock():
            start_args.shutdown_counter.value += 1

        await asyncio.sleep(start_args.shutdown_simulate_work_time)

        with start_args.update_ev:
            start_args.update_ev.notify()

    job_ctx.add_shutdown_callback(_job_shutdown)

    with start_args.entrypoint_counter.get_lock():
        start_args.entrypoint_counter.value += 1

    await asyncio.sleep(start_args.entrypoint_simulate_work_time)

    job_ctx.shutdown(
        "calling shutdown inside the test to avoid a warning when neither shutdown nor connect is called."  # noqa: E501
    )

    with start_args.update_ev:
        start_args.update_ev.notify()


async def _job_entrypoint_session_aclose_hangs(job_ctx: JobContext) -> None:
    start_args: _StartArgs = job_ctx.proc.user_arguments

    async def _job_shutdown() -> None:
        with start_args.shutdown_counter.get_lock():
            start_args.shutdown_counter.value += 1

    job_ctx.add_shutdown_callback(_job_shutdown)

    class _HangingSession:
        async def _aclose_impl(self, *, reason: CloseReason) -> None:
            await asyncio.Event().wait()  # never resolves

    job_ctx._primary_agent_session = _HangingSession()  # type: ignore[assignment]

    # _on_session_end needs a real session's history
    async def _noop_session_end() -> None:
        return None

    job_ctx._on_session_end = _noop_session_end  # type: ignore[method-assign]

    with start_args.entrypoint_counter.get_lock():
        start_args.entrypoint_counter.value += 1

    job_ctx.shutdown("trigger hang in session.aclose()")


async def _job_entrypoint_raises_after_shutdown(job_ctx: JobContext) -> None:
    """Shut down (like a room disconnect), then raise from a pending await."""
    start_args: _StartArgs = job_ctx.proc.user_arguments

    async def _job_shutdown() -> None:
        with start_args.shutdown_counter.get_lock():
            start_args.shutdown_counter.value += 1

    job_ctx.add_shutdown_callback(_job_shutdown)

    with start_args.entrypoint_counter.get_lock():
        start_args.entrypoint_counter.value += 1

    fut: asyncio.Future[None] = asyncio.Future()

    async def _trigger() -> None:
        job_ctx.shutdown("simulated room disconnect")
        await asyncio.sleep(0)
        fut.set_exception(RuntimeError("room disconnected while waiting for participant"))

    trigger_task = asyncio.create_task(_trigger())
    try:
        await fut
    finally:
        trigger_task.cancel()


async def _job_entrypoint_raises(job_ctx: JobContext) -> None:
    start_args: _StartArgs = job_ctx.proc.user_arguments

    async def _job_shutdown() -> None:
        with start_args.shutdown_counter.get_lock():
            start_args.shutdown_counter.value += 1

    job_ctx.add_shutdown_callback(_job_shutdown)
    raise RuntimeError("entrypoint failed before connecting")


async def _poll_until(
    condition_fn: Callable[[], bool], *, timeout: float = 10.0, poll_interval: float = 0.05
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition_fn():
            return
        await asyncio.sleep(poll_interval)
    raise TimeoutError(f"Timed out after {timeout}s waiting for condition")


async def _wait_for_elements(q: asyncio.Queue, num_elements: int) -> None:
    for _ in range(num_elements):
        await q.get()


async def test_proc_pool():
    mp_ctx = mp.get_context("spawn")
    loop = asyncio.get_running_loop()
    num_idle_processes = 1
    pool = ipc.proc_pool.ProcPool(
        initialize_process_fnc=_initialize_proc,
        job_entrypoint_fnc=_job_entrypoint,
        session_end_fnc=None,
        simulation_end_fnc=None,
        num_idle_processes=num_idle_processes,
        job_executor_type=job.JobExecutorType.PROCESS,
        initialize_timeout=20.0,
        close_timeout=20.0,
        session_end_timeout=300.0,
        inference_executor=None,
        memory_warn_mb=0,
        memory_limit_mb=0,
        http_proxy=None,
        mp_ctx=mp_ctx,
        loop=loop,
    )

    start_args = _new_start_args(mp_ctx)
    created_q = asyncio.Queue()
    start_q = asyncio.Queue()
    ready_q = asyncio.Queue()
    close_q = asyncio.Queue()

    pids = []
    exitcodes = []

    @pool.on("process_created")
    def _process_created(proc: ipc.job_proc_executor.ProcJobExecutor):
        created_q.put_nowait(None)
        proc.user_arguments = start_args

    @pool.on("process_started")
    def _process_started(proc: ipc.job_proc_executor.ProcJobExecutor):
        start_q.put_nowait(None)
        pids.append(proc.pid)

    @pool.on("process_ready")
    def _process_ready(proc: ipc.job_proc_executor.ProcJobExecutor):
        ready_q.put_nowait(None)

    @pool.on("process_closed")
    def _process_closed(proc: ipc.job_proc_executor.ProcJobExecutor):
        close_q.put_nowait(None)
        exitcodes.append(proc.exitcode)

    await pool.start()

    await _wait_for_elements(created_q, num_idle_processes)
    await _wait_for_elements(start_q, num_idle_processes)
    await _wait_for_elements(ready_q, num_idle_processes)

    assert start_args.initialize_counter.value == num_idle_processes

    jobs_to_start = 1

    for _ in range(jobs_to_start):
        await pool.launch_job(_generate_fake_job()).wait_for_launch()

    await _wait_for_elements(created_q, jobs_to_start)
    await _wait_for_elements(start_q, jobs_to_start)
    await _wait_for_elements(ready_q, jobs_to_start)

    await pool.aclose()

    assert start_args.entrypoint_counter.value == jobs_to_start
    assert start_args.shutdown_counter.value == jobs_to_start

    await _wait_for_elements(close_q, num_idle_processes + jobs_to_start)

    for pid in pids:
        assert not psutil.pid_exists(pid)

    for exitcode in exitcodes:
        assert exitcode == 0, f"process did not exit cleanly: {exitcode}"


async def test_slow_initialization():
    mp_ctx = mp.get_context("spawn")
    loop = asyncio.get_running_loop()
    num_idle_processes = 1
    pool = ipc.proc_pool.ProcPool(
        job_executor_type=job.JobExecutorType.PROCESS,
        initialize_process_fnc=_initialize_proc,
        job_entrypoint_fnc=_job_entrypoint,
        session_end_fnc=None,
        simulation_end_fnc=None,
        num_idle_processes=num_idle_processes,
        initialize_timeout=0.5,
        close_timeout=20.0,
        session_end_timeout=300.0,
        inference_executor=None,
        memory_warn_mb=0,
        memory_limit_mb=0,
        http_proxy=None,
        mp_ctx=mp_ctx,
        loop=loop,
    )

    start_args = _new_start_args(mp_ctx)
    start_args.initialize_simulate_work_time = 10.0
    start_q = asyncio.Queue()
    close_q = asyncio.Queue()

    pids = []
    exitcodes = []

    @pool.on("process_created")
    def _process_created(proc: ipc.job_proc_executor.ProcJobExecutor):
        proc.user_arguments = start_args
        start_q.put_nowait(None)

    @pool.on("process_closed")
    def _process_closed(proc: ipc.job_proc_executor.ProcJobExecutor):
        close_q.put_nowait(None)
        if proc.pid is not None:
            pids.append(proc.pid)
        exitcodes.append(proc.exitcode)

    await pool.start()

    await _wait_for_elements(start_q, num_idle_processes)
    await _wait_for_elements(close_q, num_idle_processes)

    # retry batch should also timeout and be killed
    await _wait_for_elements(start_q, num_idle_processes)
    await _wait_for_elements(close_q, num_idle_processes)

    await pool.aclose()

    for pid in pids:
        assert not psutil.pid_exists(pid)

    for exitcode in exitcodes:
        assert exitcode != 0, "process should have been killed"


async def test_cancel_job_launch_before_task_starts():
    pool = ipc.proc_pool.ProcPool(
        job_executor_type=job.JobExecutorType.PROCESS,
        initialize_process_fnc=_initialize_proc,
        job_entrypoint_fnc=_job_entrypoint,
        session_end_fnc=None,
        simulation_end_fnc=None,
        num_idle_processes=0,
        initialize_timeout=10.0,
        close_timeout=20.0,
        session_end_timeout=300.0,
        inference_executor=None,
        memory_warn_mb=0,
        memory_limit_mb=0,
        http_proxy=None,
        mp_ctx=mp.get_context("spawn"),
        loop=asyncio.get_running_loop(),
    )
    proc = MagicMock(launch_job=AsyncMock())
    pool.processes.append(proc)
    pool._warmed_proc_queue.put_nowait(proc)

    handle = pool.launch_job(_generate_fake_job())
    assert handle.cancel()
    await handle.wait_for_launch()

    proc.launch_job.assert_not_awaited()
    assert pool._warmed_proc_queue.get_nowait() is proc
    assert not handle.cancel()


async def test_proc_pool_launch_job_raises_when_all_spawns_fail():
    """launch_job raises instead of hanging when every spawn fails to initialize."""
    mp_ctx = mp.get_context("spawn")
    loop = asyncio.get_running_loop()
    pool = ipc.proc_pool.ProcPool(
        job_executor_type=job.JobExecutorType.PROCESS,
        initialize_process_fnc=_failing_initialize_proc,
        job_entrypoint_fnc=_job_entrypoint,
        session_end_fnc=None,
        simulation_end_fnc=None,
        num_idle_processes=0,
        initialize_timeout=10.0,
        close_timeout=20.0,
        session_end_timeout=300.0,
        inference_executor=None,
        memory_warn_mb=0,
        memory_limit_mb=0,
        http_proxy=None,
        mp_ctx=mp_ctx,
        loop=loop,
    )
    await pool.start()

    try:
        with pytest.raises(RuntimeError, match="no process became available"):
            await pool.launch_job(_generate_fake_job()).wait_for_launch()

        assert not pool._jobs_waiting_for_process
        assert len(pool.processes) == 0
    finally:
        await pool.aclose()


@pytest.mark.no_concurrent  # SIGKILLs real children; keep it off the shared concurrent loop
async def test_proc_pool_replaces_dead_idle_process():
    """An idle process that dies is replaced and never handed to a job."""
    num_idle_processes = 1
    mp_ctx = mp.get_context("spawn")
    loop = asyncio.get_running_loop()
    pool = ipc.proc_pool.ProcPool(
        initialize_process_fnc=_initialize_proc,
        job_entrypoint_fnc=_job_entrypoint,
        session_end_fnc=None,
        simulation_end_fnc=None,
        num_idle_processes=num_idle_processes,
        job_executor_type=job.JobExecutorType.PROCESS,
        initialize_timeout=20.0,
        close_timeout=20.0,
        session_end_timeout=300.0,
        inference_executor=None,
        memory_warn_mb=0,
        memory_limit_mb=0,
        http_proxy=None,
        mp_ctx=mp_ctx,
        loop=loop,
    )

    start_args = _new_start_args(mp_ctx)
    ready_q: asyncio.Queue[None] = asyncio.Queue()
    launched: list[ipc.job_executor.JobExecutor] = []

    @pool.on("process_created")
    def _process_created(proc: ipc.job_proc_executor.ProcJobExecutor):
        proc.user_arguments = start_args

    @pool.on("process_ready")
    def _process_ready(proc: ipc.job_proc_executor.ProcJobExecutor):
        ready_q.put_nowait(None)

    @pool.on("process_job_launched")
    def _process_job_launched(proc: ipc.job_executor.JobExecutor):
        launched.append(proc)

    await pool.start()
    try:
        await _wait_for_elements(ready_q, num_idle_processes)
        dead = list(pool.processes)
        assert len(dead) == num_idle_processes
        for proc in dead:
            assert proc.pid is not None
            psutil.Process(proc.pid).kill()

        def _replenished() -> bool:
            idle = list(pool._warmed_proc_queue._queue)
            return len(idle) == num_idle_processes and all(
                p not in dead and p.exitcode is None for p in idle
            )

        await _poll_until(_replenished, timeout=20.0)
        replacements = list(pool._warmed_proc_queue._queue)

        await pool.launch_job(_generate_fake_job()).wait_for_launch()
        assert len(launched) == 1
        assert launched[0] in replacements
    finally:
        await pool.aclose()


def _create_proc(
    *,
    close_timeout: float,
    mp_ctx: BaseContext,
    initialize_timeout: float = 20.0,
    job_entrypoint_fnc: Callable[[JobContext], object] = _job_entrypoint,
) -> tuple[ipc.job_proc_executor.ProcJobExecutor, _StartArgs]:
    start_args = _new_start_args(mp_ctx)
    loop = asyncio.get_running_loop()
    proc = ipc.job_proc_executor.ProcJobExecutor(
        initialize_process_fnc=_initialize_proc,
        job_entrypoint_fnc=job_entrypoint_fnc,
        session_end_fnc=None,
        simulation_end_fnc=None,
        initialize_timeout=initialize_timeout,
        close_timeout=close_timeout,
        session_end_timeout=300.0,
        memory_warn_mb=0,
        memory_limit_mb=0,
        ping_interval=2.5,
        ping_timeout=10.0,
        high_ping_threshold=1.0,
        inference_executor=None,
        http_proxy=None,
        mp_ctx=mp_ctx,
        loop=loop,
    )
    proc.user_arguments = start_args
    return proc, start_args


async def test_aclose_after_cancelled_start():
    """When start() is cancelled mid-flight, the shielded _start() keeps running;
    aclose() must still tear down the supervise task and the child process."""
    mp_ctx = mp.get_context("spawn")
    proc, _ = _create_proc(close_timeout=10.0, mp_ctx=mp_ctx)

    start_task = asyncio.create_task(proc.start())
    await asyncio.sleep(0)  # let start() enter the shielded _start()
    start_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start_task

    # mimics ProcPool._proc_spawn_task's cleanup after swallowing the cancellation
    await proc.aclose()

    assert proc._supervise_atask is not None, "start() should have completed under the shield"
    assert proc._supervise_atask.done()
    assert proc.pid is not None
    assert not psutil.pid_exists(proc.pid)


async def test_job_slow_shutdown():
    mp_ctx = mp.get_context("spawn")
    proc, start_args = _create_proc(close_timeout=0.3, mp_ctx=mp_ctx)
    start_args.shutdown_simulate_work_time = 10.0

    await proc.start()
    await proc.initialize()

    fake_job = _generate_fake_job()
    await proc.launch_job(fake_job)
    await _poll_until(lambda: start_args.entrypoint_counter.value >= 1)
    await proc.aclose()

    # process is killed when there is a job with slow timeout
    assert proc.exitcode != 0, "process should have been killed"
    assert proc.killed


@pytest.mark.parametrize(
    "entrypoint", [_job_entrypoint_session_aclose_hangs, _job_entrypoint_raises_after_shutdown]
)
async def test_shutdown_callback_runs(
    entrypoint: Callable[[JobContext], object], monkeypatch: pytest.MonkeyPatch
):
    """Shutdown callbacks run even when session.aclose() hangs or the entrypoint raises."""
    from livekit.agents.ipc import job_proc_lazy_main

    monkeypatch.setattr(job_proc_lazy_main, "_SESSION_ACLOSE_TIMEOUT", 0.05)
    proc, start_args = _create_thread_proc(close_timeout=10.0, job_entrypoint_fnc=entrypoint)
    await proc.start()
    await proc.initialize()

    await proc.launch_job(_generate_fake_job())
    await _poll_until(lambda: start_args.entrypoint_counter.value >= 1)
    await asyncio.wait_for(proc.aclose(), timeout=30.0)

    assert proc.status == ipc.job_executor.JobStatus.SUCCESS
    assert start_args.shutdown_counter.value == 1


async def _job_entrypoint_failing_shutdown_callback(job_ctx: JobContext) -> None:
    """One shutdown callback raises while another is still running."""
    start_args: _StartArgs = job_ctx.proc.user_arguments

    async def _failing_shutdown() -> None:
        raise RuntimeError("simulated shutdown callback failure")

    async def _slow_shutdown() -> None:
        await asyncio.sleep(0.5)
        with start_args.shutdown_counter.get_lock():
            start_args.shutdown_counter.value += 1

    job_ctx.add_shutdown_callback(_failing_shutdown)
    job_ctx.add_shutdown_callback(_slow_shutdown)

    with start_args.entrypoint_counter.get_lock():
        start_args.entrypoint_counter.value += 1

    job_ctx.shutdown("trigger shutdown callbacks with one failing")


@pytest.mark.parametrize("executor_type", [job.JobExecutorType.PROCESS, job.JobExecutorType.THREAD])
async def test_failing_shutdown_callback_does_not_cut_off_others(
    executor_type: job.JobExecutorType,
):
    """Every shutdown callback runs to completion even when another one raises."""
    if executor_type == job.JobExecutorType.PROCESS:
        proc, start_args = _create_proc(
            close_timeout=10.0,
            mp_ctx=mp.get_context("spawn"),
            job_entrypoint_fnc=_job_entrypoint_failing_shutdown_callback,
        )
    else:
        proc, start_args = _create_thread_proc(
            close_timeout=10.0,
            job_entrypoint_fnc=_job_entrypoint_failing_shutdown_callback,
        )

    try:
        await proc.start()
        await proc.initialize()
        await proc.launch_job(_generate_fake_job())
        await _poll_until(lambda: start_args.entrypoint_counter.value >= 1)
        await asyncio.wait_for(proc.join(), timeout=30.0)

        assert start_args.shutdown_counter.value == 1, (
            "the healthy callback was cut off by a sibling callback raising"
        )
        assert proc.status == ipc.job_executor.JobStatus.SUCCESS
    finally:
        await proc.aclose()


@pytest.mark.parametrize("executor_type", [job.JobExecutorType.PROCESS, job.JobExecutorType.THREAD])
async def test_entrypoint_error_reports_failure(executor_type: job.JobExecutorType):
    if executor_type == job.JobExecutorType.PROCESS:
        proc, start_args = _create_proc(
            close_timeout=10.0,
            mp_ctx=mp.get_context("spawn"),
            job_entrypoint_fnc=_job_entrypoint_raises,
        )
    else:
        proc, start_args = _create_thread_proc(
            close_timeout=10.0,
            job_entrypoint_fnc=_job_entrypoint_raises,
        )

    try:
        await proc.start()
        await proc.initialize()
        await proc.launch_job(_generate_fake_job())
        await asyncio.wait_for(proc.join(), timeout=20.0)

        assert start_args.shutdown_counter.value == 1
        assert proc.status == ipc.job_executor.JobStatus.FAILED
        if executor_type == job.JobExecutorType.PROCESS:
            assert proc.exitcode != 0
            assert not proc.killed
    finally:
        await proc.aclose()


async def test_job_setup_error_reports_failure():
    """A job that crashes in its setup, before the entrypoint task exists, is a failed job."""
    proc, start_args = _create_thread_proc(close_timeout=10.0)

    fake_job = _generate_fake_job()
    fake_job.received_at = float("inf")  # the job's root span cannot start at this time

    try:
        await proc.start()
        await proc.initialize()
        await proc.launch_job(fake_job)
        await asyncio.wait_for(proc.join(), timeout=20.0)

        assert start_args.entrypoint_counter.value == 0
        assert proc.status == ipc.job_executor.JobStatus.FAILED
        # the thread shares the root logger: the failed job must not leave its filter on it
        assert not [
            f
            for handler in logging.getLogger().handlers
            for f in handler.filters
            if isinstance(f, job._ContextLogFieldsFilter) and f.job_ctx.job.id == fake_job.job.id
        ]
    finally:
        await asyncio.wait_for(proc.aclose(), timeout=30.0)


async def test_start_job_error_reports_failure_and_exits():
    """A StartJobRequest that cannot be started fails the job and ends the runner, instead of
    leaving it without a reader for the ShutdownRequest."""
    from livekit.agents.ipc import job_proc_lazy_main, proto

    class _FailingJobProc(job_proc_lazy_main._JobProc):
        def _start_job(self, msg: proto.StartJobRequest) -> None:
            raise RuntimeError("cannot start the job")

    class _Client:
        async def send(self, msg: object) -> None:
            pass

    job_proc = _FailingJobProc(
        _initialize_proc,
        _job_entrypoint,
        None,
        session_end_timeout=300.0,
        executor_type=job.JobExecutorType.THREAD,
    )
    job_proc._client = _Client()  # type: ignore[assignment]
    job_proc._inf_client = job_proc_lazy_main._InfClient(job_proc._client)

    start_req = proto.StartJobRequest()
    start_req.running_job = _generate_fake_job()
    cch = utils.aio.Chan[ipc.channel.Message]()
    cch.send_nowait(start_req)

    await asyncio.wait_for(job_proc.entrypoint(cch), timeout=5.0)
    assert job_proc.failed


@pytest.mark.virtual_time
@pytest.mark.no_concurrent
@pytest.mark.parametrize(
    ("connect_delay", "warns"),
    [
        (None, True),
        (1.0, True),
        (0.0, False),
    ],
    ids=["no-attempt", "pending-attempt", "connected"],
)
async def test_job_room_connection_warning(
    connect_delay: float | None,
    warns: bool,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from livekit.agents.ipc import job_proc_lazy_main, proto

    async def entrypoint(ctx: JobContext) -> None:
        if connect_delay is not None:
            await asyncio.sleep(9.5)
            await ctx.connect()
        await asyncio.sleep(11)
        ctx.shutdown()

    async def connect_room(*args: object, **kwargs: object) -> None:
        assert connect_delay is not None
        await asyncio.sleep(connect_delay)

    room = MagicMock(
        remote_participants={}, connect=AsyncMock(side_effect=connect_room), disconnect=AsyncMock()
    )
    room.local_participant.sid = "PA_agent"
    room.local_participant.identity = "agent"
    monkeypatch.setattr(job_proc_lazy_main.rtc, "Room", lambda: room)
    monkeypatch.setattr(time, "monotonic", asyncio.get_running_loop().time)
    monkeypatch.delenv("LIVEKIT_TOKEN", raising=False)

    job_proc = job_proc_lazy_main._JobProc(
        _initialize_proc,
        entrypoint,
        None,
        session_end_timeout=1,
        executor_type=job.JobExecutorType.THREAD,
    )
    job_proc._client = MagicMock(send=AsyncMock())
    job_proc._inf_client = job_proc_lazy_main._InfClient(job_proc._client)
    job_proc._job_token_client = job_proc_lazy_main._JobTokenClient(job_proc._client)
    job_proc._job_proc = MagicMock()

    start_req = proto.StartJobRequest()
    start_req.running_job = _generate_fake_job()
    start_req.running_job.fake_job = False
    cch = utils.aio.Chan[ipc.channel.Message]()
    cch.send_nowait(start_req)
    await job_proc.entrypoint(cch)

    warnings = [
        record
        for record in caplog.records
        if record.getMessage().startswith(
            "the room connection was not established within 10 seconds"
        )
    ]
    assert not job_proc.failed
    if not warns:
        assert not warnings
    else:
        assert len(warnings) == 1
        warning = warnings[0]
        assert warning.msg == (
            "the room connection was not established within 10 seconds "
            "after the job entrypoint started"
        )
        assert not warning.args
        if connect_delay is None:
            assert warning.__dict__["connect_started"] is False
            assert "connect_elapsed_s" not in warning.__dict__
            assert warning.__dict__["hint"] == (
                "check whether the entrypoint reached job_ctx.connect() or started an "
                "AgentSession with RoomIO"
            )
        else:
            assert warning.__dict__["connect_started"] is True
            assert warning.__dict__["connect_elapsed_s"] == 0.5
            assert warning.__dict__["hint"] == "check the logs for connection timeouts or retries"


def _create_thread_proc(
    *,
    close_timeout: float,
    job_entrypoint_fnc: Callable[[JobContext], object] = _job_entrypoint,
    create_job_token: Callable[[str, str], Awaitable[agent.CreateJobTokenResponse]] | None = None,
) -> tuple[ipc.job_thread_executor.ThreadJobExecutor, _StartArgs]:
    # the runner is a thread of the test process, so the mp primitives of _StartArgs are plain
    # in-process synchronization here
    start_args = _new_start_args(mp.get_context("spawn"))
    loop = asyncio.get_running_loop()
    proc = ipc.job_thread_executor.ThreadJobExecutor(
        initialize_process_fnc=_initialize_proc,
        job_entrypoint_fnc=job_entrypoint_fnc,
        session_end_fnc=None,
        simulation_end_fnc=None,
        inference_executor=None,
        initialize_timeout=20.0,
        close_timeout=close_timeout,
        session_end_timeout=300.0,
        ping_interval=2.5,
        high_ping_threshold=1.0,
        http_proxy=None,
        loop=loop,
        create_job_token=create_job_token,
    )
    proc.user_arguments = start_args
    return proc, start_args


async def test_thread_shutdown_no_job():
    proc, start_args = _create_thread_proc(close_timeout=10.0)
    await proc.start()
    await proc.initialize()
    # bounded: a thread runner can't be killed, so a regression here would otherwise hang
    await asyncio.wait_for(proc.aclose(), timeout=30.0)

    assert proc.status == ipc.job_executor.JobStatus.SUCCESS
    assert start_args.shutdown_counter.value == 0, "shutdown_cb isn't called when there is no job"


async def test_thread_launch_send_failure_clears_the_running_job():
    proc, _ = _create_thread_proc(close_timeout=10.0)
    proc._initialize_fut.set_result(None)

    with (
        patch.object(proc, "_pch", create=True),
        patch.object(ipc.channel, "asend_message", side_effect=duplex_unix.DuplexClosed),
        pytest.raises(duplex_unix.DuplexClosed),
    ):
        await proc.launch_job(_generate_fake_job())

    assert proc.running_job is None
    with pytest.raises(RuntimeError, match="job status not available"):
        _ = proc.status


async def test_thread_shutdown_no_job_join_before_ack_is_read():
    """Regression test: an idle thread runner acks the ShutdownRequest, sends ShuttingDown
    and exits at once. When the loop is busy at that moment, the join is observed before those
    two messages are read, and aclose() used to cancel their only reader: the ack was reported
    missing after close_timeout, and the wait for ShuttingDown never returned."""
    proc, start_args = _create_thread_proc(close_timeout=2.0)
    await proc.start()
    await proc.initialize()

    close_task = asyncio.create_task(proc.aclose())
    await asyncio.sleep(0)  # aclose() has sent the ShutdownRequest and awaits the ack
    time.sleep(0.5)  # block the loop while the runner acks, sends ShuttingDown and exits

    started_at = time.monotonic()
    await asyncio.wait_for(close_task, timeout=5.0)
    assert time.monotonic() - started_at < 1.0, "aclose() waited for an ack that was sent"
    assert proc.status == ipc.job_executor.JobStatus.SUCCESS
    assert start_args.shutdown_counter.value == 0


async def test_thread_job_graceful_shutdown():
    proc, start_args = _create_thread_proc(close_timeout=10.0)
    start_args.shutdown_simulate_work_time = 0.3
    await proc.start()
    await proc.initialize()

    fake_job = _generate_fake_job()
    await proc.launch_job(fake_job)
    await _poll_until(lambda: start_args.entrypoint_counter.value >= 1)
    await asyncio.wait_for(proc.aclose(), timeout=30.0)

    assert proc.status == ipc.job_executor.JobStatus.SUCCESS
    assert start_args.shutdown_counter.value == 1


_job_loops: list[asyncio.AbstractEventLoop] = []


async def _job_entrypoint_records_loop(job_ctx: JobContext) -> None:
    _job_loops.append(asyncio.get_running_loop())
    await _job_entrypoint(job_ctx)


_close_reasons: list[CloseReason] = []


async def _job_entrypoint_records_close_reason(job_ctx: JobContext) -> None:
    start_args: _StartArgs = job_ctx.proc.user_arguments

    class _Session:
        async def aclose(self) -> None:
            await self._aclose_impl(reason=CloseReason.USER_INITIATED)

        async def _aclose_impl(self, *, reason: CloseReason) -> None:
            _close_reasons.append(reason)

    job_ctx._primary_agent_session = _Session()  # type: ignore[assignment]

    async def _noop_session_end() -> None:
        return None

    job_ctx._on_session_end = _noop_session_end  # type: ignore[method-assign]

    with start_args.entrypoint_counter.get_lock():
        start_args.entrypoint_counter.value += 1

    job_ctx.shutdown("close the session from the job shutdown")


async def test_thread_job_shutdown_closes_session_as_job_shutdown():
    """_shutdown_job must close the session with JOB_SHUTDOWN, not aclose()'s USER_INITIATED."""
    _close_reasons.clear()
    proc, start_args = _create_thread_proc(
        close_timeout=10.0, job_entrypoint_fnc=_job_entrypoint_records_close_reason
    )
    await proc.start()
    await proc.initialize()

    await proc.launch_job(_generate_fake_job())
    await _poll_until(lambda: start_args.entrypoint_counter.value >= 1)
    await asyncio.wait_for(proc.aclose(), timeout=30.0)

    assert proc.status == ipc.job_executor.JobStatus.SUCCESS
    assert _close_reasons == [CloseReason.JOB_SHUTDOWN]


async def test_thread_job_loop_is_closed_after_the_runner_exits():
    """The thread runner owns its job loop, so it must close it the way asyncio.run() does.
    An unclosed loop keeps its selector, self-pipe sockets and scheduled handles until the
    next full garbage collection of the worker process."""
    _job_loops.clear()
    proc, start_args = _create_thread_proc(
        close_timeout=10.0, job_entrypoint_fnc=_job_entrypoint_records_loop
    )
    await proc.start()
    await proc.initialize()

    await proc.launch_job(_generate_fake_job())
    await _poll_until(lambda: start_args.entrypoint_counter.value >= 1)
    await asyncio.wait_for(proc.aclose(), timeout=30.0)

    assert proc.status == ipc.job_executor.JobStatus.SUCCESS
    assert len(_job_loops) == 1
    assert _job_loops[0].is_closed()


def test_log_queue_preserves_exception_text_and_later_records() -> None:
    class BrokenError(Exception):
        def __str__(self) -> str:
            raise ValueError("cannot format error")

    class LocalValue:
        def __str__(self) -> str:
            raise ValueError("cannot format value")

    received: list[logging.LogRecord] = []
    parent, child = socket.socketpair()
    listener = LogQueueListener(duplex_unix._Duplex.open(parent), received.append)
    listener.start()
    handler = LogQueueHandler(duplex_unix._Duplex.open(child))
    logger = logging.Logger("test_ipc_extras")
    logger.addHandler(handler)
    error = api.TwirpError("unavailable", "failed to dial", status=503)
    model_error = LLMError(timestamp=0, label="test", error=error, recoverable=False)
    lock = threading.Lock()
    try:
        logger.error("dial", extra={"error": error, "details": [model_error], "attempt": 2})
        logger.info("lock", extra={"lock": lock, "attempt": 3})
        logger.info("unprintable", extra={"errors": [BrokenError()], "value": LocalValue()})
        logger.info("after")
    finally:
        handler.close()
        handler.thread.join(timeout=2)
        listener.stop()

    assert [r.msg for r in received] == ["dial", "lock", "unprintable", "after"]
    assert received[0].error == str(error)
    assert received[0].details[0].error == str(error)
    assert received[0].attempt == 2
    assert model_error.error is error
    assert received[1].lock == str(lock)
    assert received[1].attempt == 3
    assert received[2].errors == ["<BrokenError>"]
    assert received[2].value == "<LocalValue>"


@pytest.mark.parametrize(
    ("bad_records", "first_error"),
    [
        ([], None),
        (["handle"], "ValueError"),
        (["decode", "handle"], "UnpicklingError"),
        (["handle", "decode", "handle"], "ValueError"),
    ],
)
def test_log_listener_reports_first_failure_and_summarizes_repeated_failures(
    bad_records: list[str], first_error: str | None, capsys: pytest.CaptureFixture[str]
) -> None:
    received = threading.Event()

    def prepare(record: logging.LogRecord) -> None:
        if record.msg == "handle":
            raise ValueError("cannot prepare record")
        received.set()

    parent, child = socket.socketpair()
    listener = LogQueueListener(duplex_unix._Duplex.open(parent), prepare)
    sender = duplex_unix._Duplex.open(child)
    for msg in [*bad_records, "after"]:
        if msg == "decode":
            sender.send_bytes(b"invalid pickle")
        else:
            record = logging.LogRecord("test", logging.INFO, __file__, 1, msg, (), None)
            sender.send_bytes(pickle.dumps(record))
    listener.start()
    try:
        assert received.wait(timeout=2)
        stderr = capsys.readouterr().err
        if first_error is None:
            assert not stderr
        else:
            assert stderr.count("ipc_log_listener") == 1
            assert first_error in stderr
    finally:
        sender.close()
        listener.stop()

    summary = capsys.readouterr().err
    if len(bad_records) > 1:
        assert (
            summary == f"ipc_log_listener: failed to process {len(bad_records)} records in total.\n"
        )
    else:
        assert not summary


def test_log_queue_drains_before_stop():
    """All log records must be received by the listener even when stop() is
    called right after the sender closes its end.  This reproduces a race where
    LogQueueListener.stop() used to close the socket *before* joining the
    monitor thread, dropping buffered records."""
    NUM_LOGS = 200
    received: list[str] = []

    parent_sock, child_sock = socket.socketpair()
    parent_dup = duplex_unix._Duplex.open(parent_sock)
    child_dup = duplex_unix._Duplex.open(child_sock)

    # -- parent (listener) side --
    class _CapturingListener(LogQueueListener):
        def handle(self, record: logging.LogRecord) -> None:
            received.append(record.getMessage())
            # slow down processing so the buffer is not fully drained
            # before stop() is called
            time.sleep(0.001)

    listener = _CapturingListener(parent_dup, lambda r: None)
    listener.start()

    # -- child (handler) side --
    handler = LogQueueHandler(child_dup)
    test_logger = logging.getLogger("test_log_queue_drain")
    test_logger.addHandler(handler)
    test_logger.setLevel(logging.DEBUG)
    test_logger.propagate = False

    for i in range(NUM_LOGS):
        test_logger.info("msg %d", i)

    # simulate the child process shutting down: close handler then its thread
    handler.close()
    handler.thread.join()
    # child duplex is now closed by _forward_logs

    # simulate supervised_proc._sync_run: proc.join() returned, now stop listener
    listener.stop()

    test_logger.removeHandler(handler)

    assert len(received) == NUM_LOGS, (
        f"Expected {NUM_LOGS} records, got {len(received)}. "
        f"Lost {NUM_LOGS - len(received)} tail log records."
    )


def test_inference_executor_is_alive_after_proc_closed() -> None:
    from livekit.agents.ipc.inference_proc_executor import InferenceProcExecutor

    # after the supervise task exits it closes the process object; is_alive must
    # report dead instead of raising (the health check endpoint relies on this)
    executor = InferenceProcExecutor.__new__(InferenceProcExecutor)
    proc = mp.get_context("spawn").Process(target=None)
    proc.close()
    executor._proc = proc

    assert executor.is_alive() is False


# -- CreateJobToken: a job asks its worker for a token (token mode)


class _TokenWorker:
    """Answers the requests of a _JobTokenClient the way the worker relays the server's."""

    def __init__(self, *, ttl: int = 600, error: str = "") -> None:
        self.claims: list[str] = []
        self._ttl = ttl
        self._error = error
        self.client = ipc.job_proc_lazy_main._JobTokenClient(self)  # type: ignore[arg-type]

    async def send(self, msg: ipc.proto.CreateJobTokenRequest) -> None:
        self.claims.append(msg.claims)
        resp = ipc.proto.CreateJobTokenResponse(
            request_id=msg.request_id,
            token=f"token-{len(self.claims)}",
            expires_at=int(time.time()) + self._ttl,
            error=self._error,
        )
        asyncio.get_running_loop().call_soon(self.client._on_response, resp)


@pytest.mark.virtual_time
@pytest.mark.no_concurrent
async def test_job_token_is_cached_and_renewed_at_half_life() -> None:
    worker = _TokenWorker(ttl=600)
    claims = '{"video": {"roomList": true}}'

    assert await worker.client.create_token(claims) == "token-1"
    await asyncio.sleep(290)
    assert await worker.client.create_token(claims) == "token-1"
    assert await worker.client.create_token('{"video": {"roomCreate": true}}') == "token-2"

    await asyncio.sleep(20)  # past half of the first token's 600s
    assert await worker.client.create_token(claims) == "token-3"
    assert worker.claims == [claims, '{"video": {"roomCreate": true}}', claims]


@pytest.mark.virtual_time
@pytest.mark.no_concurrent
async def test_job_tokens_are_kept_current_in_the_background() -> None:
    """What a job in token mode runs for its inference and telemetry tokens: both are in the
    cache after the first renew, and each is replaced at half of its lifetime."""
    from livekit.agents._token_mode import INFERENCE_CLAIMS, OBSERVABILITY_CLAIMS

    worker = _TokenWorker(ttl=1800)
    client = worker.client
    assert client.cached_token(INFERENCE_CLAIMS) is None

    delay = await client.renew(INFERENCE_CLAIMS, OBSERVABILITY_CLAIMS)
    assert delay == pytest.approx(900, abs=1)
    assert client.cached_token(INFERENCE_CLAIMS) == "token-1"
    assert client.cached_token(OBSERVABILITY_CLAIMS) == "token-2"

    task = asyncio.create_task(client.keep_current(delay, INFERENCE_CLAIMS, OBSERVABILITY_CLAIMS))
    await asyncio.sleep(890)
    assert len(worker.claims) == 2
    await asyncio.sleep(20)  # past half of the 1800s
    assert client.cached_token(INFERENCE_CLAIMS) == "token-3"
    assert client.cached_token(OBSERVABILITY_CLAIMS) == "token-4"
    await utils.aio.cancel_and_wait(task)

    # the job ended: its last tokens are good until they expire
    await asyncio.sleep(1780)
    assert client.cached_token(INFERENCE_CLAIMS) == "token-3"
    await asyncio.sleep(30)
    assert client.cached_token(INFERENCE_CLAIMS) is None


@pytest.mark.virtual_time
@pytest.mark.no_concurrent
async def test_job_token_renewal_retries_after_an_error() -> None:
    worker = _TokenWorker(error="the connection to the LiveKit server was lost")
    client = worker.client

    delay = await client.renew("{}")  # does not raise: the job starts without the token
    assert delay == ipc.job_proc_lazy_main._JOB_TOKEN_RETRY_DELAY
    assert client.cached_token("{}") is None

    task = asyncio.create_task(client.keep_current(delay, "{}"))
    worker._error = ""
    await asyncio.sleep(delay + 1)
    assert client.cached_token("{}") == "token-2"
    await utils.aio.cancel_and_wait(task)


@pytest.mark.virtual_time
@pytest.mark.no_concurrent
async def test_job_token_error_is_raised_and_not_cached() -> None:
    worker = _TokenWorker(error="the LiveKit server refused the job token: claim not allowed")

    for _ in range(2):
        with pytest.raises(RuntimeError, match="refused the job token: claim not allowed"):
            await worker.client.create_token('{"sha256": "x"}')
    assert len(worker.claims) == 2


@pytest.mark.virtual_time
@pytest.mark.no_concurrent
async def test_job_token_request_times_out_when_the_worker_never_answers() -> None:
    silent = MagicMock(send=AsyncMock())
    client = ipc.job_proc_lazy_main._JobTokenClient(silent)

    with pytest.raises(RuntimeError, match="worker did not answer the job token request"):
        await client.create_token("{}")
    assert not client._active_requests


# -- JobContext.create_participant_token: signed here, or by the server in token mode

_TOKEN_MODE_ENV = {"LIVEKIT_API_KEY": "", "LIVEKIT_API_SECRET": "", "LIVEKIT_TOKEN": "worker-token"}
_KEY_MODE_ENV = {
    "LIVEKIT_API_KEY": "devkey",
    "LIVEKIT_API_SECRET": "secret" * 6,
    "LIVEKIT_TOKEN": "",
}
_AVATAR_TOKEN_ARGS = {
    "identity": "avatar",
    "name": "Avatar",
    "kind": "agent",
    "attributes": {"lk.publish_on_behalf": "agent"},
}


def _participant_token_ctx(worker: _TokenWorker) -> JobContext:
    info = job.RunningJobInfo(
        job=agent.Job(id="AJ_avatar", room=models.Room(name="avatar-room")),
        url="",
        token="",
        accept_arguments=job.JobAcceptArguments(name="", identity="agent", metadata=""),
        worker_id="AW_test",
        fake_job=True,
    )
    return JobContext(
        proc=MagicMock(),
        info=info,
        room=MagicMock(),
        on_connect=lambda: None,
        on_shutdown=lambda _: None,
        inference_executor=MagicMock(),
        job_token_client=worker.client,
    )


@pytest.mark.no_concurrent  # patches os.environ
async def test_job_api_signs_with_the_key_when_a_worker_token_is_also_set() -> None:
    """Key mode with LIVEKIT_TOKEN in the environment: ctx.api must not send that token."""
    ctx = _participant_token_ctx(_TokenWorker())
    with (
        patch.dict(os.environ, {**_KEY_MODE_ENV, "LIVEKIT_TOKEN": "worker-token"}),
        patch.dict(os.environ, {"LIVEKIT_URL": "http://localhost:7880"}),
        patch("livekit.agents.job.http_context.http_session", return_value=MagicMock()),
    ):
        room = ctx.api.room

    assert getattr(room, "_token", None) is None
    assert room.api_key == "devkey"


@pytest.mark.no_concurrent  # patches os.environ
async def test_participant_token_is_signed_with_the_worker_credentials() -> None:
    worker = _TokenWorker()
    ctx = _participant_token_ctx(worker)
    with patch.dict(os.environ, _KEY_MODE_ENV):
        token = await ctx.create_participant_token(**_AVATAR_TOKEN_ARGS)  # type: ignore[arg-type]
        short = await ctx.create_participant_token(identity="avatar", ttl=timedelta(minutes=5))

    payload = jwt.decode(token, "secret" * 6, algorithms=["HS256"])
    assert payload["iss"] == "devkey"
    assert payload["sub"] == "avatar"
    assert payload["name"] == "Avatar"
    assert payload["kind"] == "agent"
    assert payload["attributes"] == {"lk.publish_on_behalf": "agent"}
    assert payload["video"]["roomJoin"] is True
    assert payload["video"]["room"] == "avatar-room"
    assert payload["exp"] - payload["nbf"] == 6 * 3600  # the AccessToken default
    short_payload = jwt.decode(short, "secret" * 6, algorithms=["HS256"])
    assert short_payload["exp"] - short_payload["nbf"] == 300
    assert worker.claims == []


@pytest.mark.no_concurrent  # patches os.environ
async def test_participant_token_comes_from_create_job_token_in_token_mode() -> None:
    worker = _TokenWorker()
    ctx = _participant_token_ctx(worker)
    grants = api.VideoGrants(room_join=True, room="avatar-room", can_subscribe=False)
    with patch.dict(os.environ, _TOKEN_MODE_ENV):
        token = await ctx.create_participant_token(
            **_AVATAR_TOKEN_ARGS,  # type: ignore[arg-type]
            grants=grants,
            ttl=timedelta(hours=4),  # the server sets the lifetime
        )

    assert token == "token-1"
    assert [json.loads(c) for c in worker.claims] == [
        {
            "identity": "avatar",
            "name": "Avatar",
            "kind": "agent",
            "video": {
                "roomJoin": True,
                "room": "avatar-room",
                "canPublish": True,
                "canSubscribe": False,
                "canPublishData": True,
            },
            "attributes": {"lk.publish_on_behalf": "agent"},
        }
    ]


@pytest.mark.no_concurrent  # patches os.environ
async def test_participant_token_with_a_given_key_is_signed_here_in_token_mode() -> None:
    worker = _TokenWorker()
    ctx = _participant_token_ctx(worker)
    with patch.dict(os.environ, _TOKEN_MODE_ENV):
        token = await ctx.create_participant_token(
            identity="avatar", api_key="otherkey", api_secret="other" * 8
        )

    assert jwt.decode(token, "other" * 8, algorithms=["HS256"])["iss"] == "otherkey"
    assert worker.claims == []


@pytest.mark.no_concurrent  # patches os.environ
async def test_participant_token_without_credentials_raises() -> None:
    ctx = _participant_token_ctx(_TokenWorker())
    with (
        patch.dict(os.environ, {**_KEY_MODE_ENV, "LIVEKIT_API_SECRET": ""}),
        pytest.raises(ValueError, match="api_key and api_secret are required"),
    ):
        await ctx.create_participant_token(identity="avatar")


_job_token_results: list[str] = []


async def _job_entrypoint_creates_tokens(job_ctx: JobContext) -> None:
    client = job_ctx._job_token_client
    assert client is not None
    claims = '{"video": {"roomList": true}}'
    _job_token_results.append(await client.create_token(claims))
    _job_token_results.append(await client.create_token(claims))
    try:
        await client.create_token('{"sha256": "x"}')
    except RuntimeError as e:
        _job_token_results.append(str(e))

    await _job_entrypoint(job_ctx)


async def test_job_token_round_trip_through_ipc() -> None:
    """The job's request reaches the worker callback with the job's id, and the token or the
    error comes back to the job."""
    _job_token_results.clear()
    requests: list[tuple[str, str]] = []

    async def create_job_token(job_id: str, claims: str) -> agent.CreateJobTokenResponse:
        requests.append((job_id, claims))
        if "sha256" in claims:
            raise RuntimeError("the LiveKit server refused the job token: sha256")
        return agent.CreateJobTokenResponse(token="job-token", expires_at=int(time.time()) + 600)

    proc, start_args = _create_thread_proc(
        close_timeout=10.0,
        job_entrypoint_fnc=_job_entrypoint_creates_tokens,
        create_job_token=create_job_token,
    )
    await proc.start()
    await proc.initialize()

    fake_job = _generate_fake_job()
    await proc.launch_job(fake_job)
    await _poll_until(lambda: start_args.entrypoint_counter.value >= 1)
    await asyncio.wait_for(proc.aclose(), timeout=30.0)

    assert _job_token_results == [
        "job-token",
        "job-token",  # cached
        "the LiveKit server refused the job token: sha256",
    ]
    assert requests == [
        (fake_job.job.id, '{"video": {"roomList": true}}'),
        (fake_job.job.id, '{"sha256": "x"}'),
    ]


class _NullClient:
    async def send(self, msg: object) -> None:
        pass


async def _run_job_in_process(entrypoint: Callable[[JobContext], object]) -> None:
    """Run one job through _JobProc on the test loop, from StartJobRequest to cleanup."""
    from livekit.agents.ipc import job_proc_lazy_main, proto

    job_proc = job_proc_lazy_main._JobProc(
        _initialize_proc,
        entrypoint,
        None,
        session_end_timeout=5.0,
        executor_type=job.JobExecutorType.THREAD,
    )
    job_proc._client = _NullClient()  # type: ignore[assignment]
    job_proc._inf_client = job_proc_lazy_main._InfClient(job_proc._client)
    job_proc._job_token_client = job_proc_lazy_main._JobTokenClient(job_proc._client)
    job_proc._job_proc = JobProcess(
        executor_type=job.JobExecutorType.THREAD, user_arguments=None, http_proxy=None
    )

    start_req = proto.StartJobRequest()
    start_req.running_job = _generate_fake_job()
    cch = utils.aio.Chan[ipc.channel.Message]()
    cch.send_nowait(start_req)
    await asyncio.wait_for(job_proc.entrypoint(cch), timeout=5.0)


def _record_session_close(job_ctx: JobContext, events: list[str]) -> None:
    class _Session:
        async def _aclose_impl(self, *, reason: CloseReason) -> None:
            events.append("session_close")

    job_ctx._primary_agent_session = _Session()  # type: ignore[assignment]

    async def _noop_session_end() -> None:
        return None

    job_ctx._on_session_end = _noop_session_end  # type: ignore[method-assign]


async def test_job_task_is_cancelled_before_session_close_and_shutdown_callbacks():
    events: list[str] = []

    async def _entrypoint(job_ctx: JobContext) -> None:
        _record_session_close(job_ctx, events)

        async def _watchdog() -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                events.append("task_cancelled")
                raise

        async def _on_shutdown() -> None:
            events.append("shutdown_callback")

        job_ctx.add_shutdown_callback(_on_shutdown)
        job_ctx.create_task(_watchdog(), name="watchdog")
        await asyncio.sleep(0)
        job_ctx.shutdown("done")

    await _run_job_in_process(_entrypoint)
    assert events == ["task_cancelled", "session_close", "shutdown_callback"]


async def test_job_task_waits_for_the_entrypoint_to_return():
    """A task the entrypoint is still awaiting keeps running during the entrypoint's grace."""
    results: list[str] = []

    async def _entrypoint(job_ctx: JobContext) -> None:
        async def _prefetch() -> str:
            # yield a few times so the shutdown request is seen before the task finishes
            for _ in range(3):
                await asyncio.sleep(0)
            return "fetched"

        task = job_ctx.create_task(_prefetch(), name="prefetch")
        job_ctx.shutdown("early shutdown")
        results.append(await task)

    await _run_job_in_process(_entrypoint)
    assert results == ["fetched"]


async def test_job_task_exception_is_logged(caplog: pytest.LogCaptureFixture):
    async def _entrypoint(job_ctx: JobContext) -> None:
        async def _save_stats() -> None:
            raise RuntimeError("stats backend down")

        task = job_ctx.create_task(_save_stats(), name="save_stats")
        await asyncio.wait([task])
        job_ctx.shutdown("done")

    with caplog.at_level(logging.ERROR, logger="livekit.agents"):
        await _run_job_in_process(_entrypoint)

    records = [r for r in caplog.records if r.getMessage() == "error in save_stats"]
    assert len(records) == 1
    assert records[0].exc_info is not None
    assert str(records[0].exc_info[1]) == "stats backend down"


async def test_job_task_without_name_is_logged_with_coroutine_name(
    caplog: pytest.LogCaptureFixture,
):
    async def _entrypoint(job_ctx: JobContext) -> None:
        async def _save_stats() -> None:
            raise RuntimeError("stats backend down")

        task = job_ctx.create_task(_save_stats())
        assert task.get_name().endswith("_save_stats")
        await asyncio.wait([task])
        job_ctx.shutdown("done")

    with caplog.at_level(logging.ERROR, logger="livekit.agents"):
        await _run_job_in_process(_entrypoint)

    records = [r for r in caplog.records if r.getMessage().startswith("error in ")]
    assert len(records) == 1
    assert records[0].getMessage().endswith("._save_stats")


async def test_finished_job_task_is_no_longer_tracked():
    tracked: list[int] = []

    async def _entrypoint(job_ctx: JobContext) -> None:
        async def _noop() -> None:
            return None

        task = job_ctx.create_task(_noop())
        tracked.append(len(job_ctx._user_tasks))
        await task
        tracked.append(len(job_ctx._user_tasks))
        job_ctx.shutdown("done")

    await _run_job_in_process(_entrypoint)
    assert tracked == [1, 0]


@pytest.mark.no_concurrent  # patches a module-level timeout
async def test_job_task_ignoring_cancel_does_not_block_shutdown(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    from livekit.agents.ipc import job_proc_lazy_main

    monkeypatch.setattr(job_proc_lazy_main, "_USER_TASKS_CANCEL_TIMEOUT", 0.0)
    events: list[str] = []
    release = asyncio.Event()

    async def _entrypoint(job_ctx: JobContext) -> None:
        async def _stubborn() -> None:
            # swallows every cancel on purpose; ends only once the test is done checking
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    pass

        async def _on_shutdown() -> None:
            events.append("shutdown_callback")

        job_ctx.add_shutdown_callback(_on_shutdown)
        job_ctx.create_task(_stubborn(), name="stubborn")
        await asyncio.sleep(0)
        job_ctx.shutdown("done")

    try:
        with caplog.at_level(logging.WARNING, logger="livekit.agents"):
            await _run_job_in_process(_entrypoint)
    finally:
        release.set()
        await asyncio.sleep(0)

    assert events == ["shutdown_callback"]
    # one warning: once given up on, the task is not waited for again at cleanup
    warnings = [r for r in caplog.records if "did not stop within" in r.getMessage()]
    assert len(warnings) == 1
    assert warnings[0].tasks == ["stubborn"]  # type: ignore[attr-defined]


_stubborn_release = threading.Event()


async def _job_entrypoint_stubborn_task(job_ctx: JobContext) -> None:
    start_args: _StartArgs = job_ctx.proc.user_arguments

    async def _stubborn() -> None:
        while not _stubborn_release.is_set():
            try:
                await asyncio.sleep(0.01)
            except asyncio.CancelledError:
                pass  # swallows every cancel, including the one at loop teardown

    async def _job_shutdown() -> None:
        with start_args.shutdown_counter.get_lock():
            start_args.shutdown_counter.value += 1

    job_ctx.add_shutdown_callback(_job_shutdown)
    job_ctx.create_task(_stubborn(), name="stubborn")

    with start_args.entrypoint_counter.get_lock():
        start_args.entrypoint_counter.value += 1

    job_ctx.shutdown("done")


@pytest.mark.no_concurrent  # patches a module-level timeout
async def test_thread_job_joins_with_a_job_task_ignoring_cancel(monkeypatch: pytest.MonkeyPatch):
    """The runner's final drain of the job loop must not wait for a task the job already gave
    up on, or the thread never joins and the executor's aclose() never returns."""
    from livekit.agents.ipc import job_proc_lazy_main

    monkeypatch.setattr(job_proc_lazy_main, "_USER_TASKS_CANCEL_TIMEOUT", 0.0)
    _stubborn_release.clear()
    proc, start_args = _create_thread_proc(
        close_timeout=10.0, job_entrypoint_fnc=_job_entrypoint_stubborn_task
    )
    await proc.start()
    await proc.initialize()

    try:
        await proc.launch_job(_generate_fake_job())
        await _poll_until(lambda: start_args.entrypoint_counter.value >= 1)
        await asyncio.wait_for(proc.aclose(), timeout=5.0)

        assert proc.status == ipc.job_executor.JobStatus.SUCCESS
        assert start_args.shutdown_counter.value == 1
    finally:
        # on failure the thread is still in the drain: let the task end so the run can finish
        _stubborn_release.set()
        if proc._thread is not None and proc._thread.is_alive():
            await asyncio.wait_for(proc.aclose(), timeout=10.0)


async def test_job_task_started_during_shutdown_is_cancelled_at_cleanup():
    events: list[str] = []

    async def _entrypoint(job_ctx: JobContext) -> None:
        async def _late() -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                events.append("late_task_cancelled")
                raise

        async def _on_shutdown() -> None:
            job_ctx.create_task(_late(), name="late")
            await asyncio.sleep(0)
            events.append("shutdown_callback")

        job_ctx.add_shutdown_callback(_on_shutdown)
        job_ctx.shutdown("done")

    await _run_job_in_process(_entrypoint)
    assert events == ["shutdown_callback", "late_task_cancelled"]


async def test_framework_tasks_are_not_cancelled_with_job_tasks():
    """delete_room() and friends go through _pending_tasks and must outlive the early cancel."""
    events: list[str] = []

    shutdown_started = asyncio.Event()
    framework_done = asyncio.Event()

    async def _entrypoint(job_ctx: JobContext) -> None:
        async def _framework_request() -> None:
            # still running when the shutdown callbacks start, i.e. after job tasks are cancelled
            await shutdown_started.wait()
            events.append("framework_task_finished")
            framework_done.set()

        async def _user_task() -> None:
            await asyncio.Event().wait()

        async def _on_shutdown() -> None:
            shutdown_started.set()
            await framework_done.wait()
            events.append("shutdown_callback")

        job_ctx.add_shutdown_callback(_on_shutdown)
        job_ctx._track_pending_task(asyncio.create_task(_framework_request()), name="framework")
        job_ctx.create_task(_user_task(), name="user")
        await asyncio.sleep(0)
        job_ctx.shutdown("done")

    await _run_job_in_process(_entrypoint)
    assert events == ["framework_task_finished", "shutdown_callback"]
