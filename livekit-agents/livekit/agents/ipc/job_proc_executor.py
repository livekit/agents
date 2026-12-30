from __future__ import annotations

import asyncio
import ctypes
import logging
import multiprocessing as mp
import socket
from collections.abc import Awaitable, Callable
from multiprocessing.context import BaseContext
from typing import Any

from livekit.protocol import agent

from .. import _hosted_logs
from ..job import JobContext, JobProcess, RunningJobInfo, _JoinStep
from ..log import logger
from ..telemetry import metrics
from ..utils import aio, log_exceptions, shortuuid
from . import channel, proto
from .inference_executor import InferenceExecutor
from .job_executor import JobStatus
from .job_proc_lazy_main import ProcStartArgs, proc_main
from .supervised_proc import SupervisedProc, SupervisedProcKind


class ProcJobExecutor(SupervisedProc):
    def __init__(
        self,
        *,
        initialize_process_fnc: Callable[[JobProcess], Any],
        job_entrypoint_fnc: Callable[[JobContext], Awaitable[None]],
        session_end_fnc: Callable[[JobContext], Awaitable[None]] | None,
        simulation_end_fnc: Callable[[Any], Any] | None,
        inference_executor: InferenceExecutor | None,
        initialize_timeout: float,
        close_timeout: float,
        session_end_timeout: float,
        memory_warn_mb: float,
        memory_limit_mb: float,
        ping_interval: float,
        ping_timeout: float,
        high_ping_threshold: float,
        http_proxy: str | None,
        mp_ctx: BaseContext,
        loop: asyncio.AbstractEventLoop,
        http_proxy_from_env: bool = False,
        on_join_timing: Callable[[agent.JobJoinTiming], None] | None = None,
        create_job_token: Callable[[str, str], Awaitable[agent.CreateJobTokenResponse]]
        | None = None,
    ) -> None:
        super().__init__(
            initialize_timeout=initialize_timeout,
            close_timeout=close_timeout,
            memory_warn_mb=memory_warn_mb,
            memory_limit_mb=memory_limit_mb,
            ping_interval=ping_interval,
            ping_timeout=ping_timeout,
            high_ping_threshold=high_ping_threshold,
            mp_ctx=mp_ctx,
            loop=loop,
            http_proxy=http_proxy,
            http_proxy_from_env=http_proxy_from_env,
        )

        # One child writes this byte. The parent reads only after exit, even on SIGKILL.
        # A lock could stay held forever if the child dies while updating the step.
        self._join_step: ctypes.c_ubyte | None = None
        try:
            self._join_step = mp_ctx.RawValue(ctypes.c_ubyte, _JoinStep.UNKNOWN)
        except (OSError, MemoryError, ImportError):
            # A diagnostic must never prevent a worker from starting.
            logger.debug("shared memory unavailable for job progress", exc_info=True)
        self._user_args: Any | None = None
        self._job_status: JobStatus | None = None
        self._running_job: RunningJobInfo | None = None
        self._initialize_process_fnc = initialize_process_fnc
        self._job_entrypoint_fnc = job_entrypoint_fnc
        self._session_end_fnc = session_end_fnc
        self._simulation_end_fnc = simulation_end_fnc
        self._session_end_timeout = session_end_timeout
        self._inference_executor = inference_executor
        self._on_join_timing = on_join_timing
        self._inference_tasks: set[asyncio.Task[None]] = set()
        self._create_job_token = create_job_token
        self._job_token_tasks: set[asyncio.Task[None]] = set()
        self._id = shortuuid("PCEXEC_")

    @property
    def id(self) -> str:
        return self._id

    @property
    def process_kind(self) -> SupervisedProcKind:
        return SupervisedProcKind.JOB

    @property
    def status(self) -> JobStatus:
        if self._job_status is None:
            raise RuntimeError("job status not available")

        return self._job_status

    @property
    def user_arguments(self) -> Any | None:
        return self._user_args

    @user_arguments.setter
    def user_arguments(self, value: Any | None) -> None:
        self._user_args = value

    @property
    def running_job(self) -> RunningJobInfo | None:
        return self._running_job

    def prejoin_error(self) -> str:
        if not self.exitcode or self._join_step is None:
            return ""
        step = _JoinStep(self._join_step.value)
        if step not in (_JoinStep.ENTRYPOINT, _JoinStep.CONNECT):
            return ""
        return f"Job process exited (last step: {step.name.lower()}, exit code: {self.exitcode})"

    def _create_process(self, cch: socket.socket, log_cch: socket.socket) -> mp.Process:
        levels = {}
        root = logging.getLogger()
        levels["root"] = root.level
        children = logging.Logger.manager.loggerDict.values()
        for child in children:
            if isinstance(child, logging.Logger):
                levels[child.name] = child.level

        proc_args = ProcStartArgs(
            initialize_process_fnc=self._initialize_process_fnc,
            job_entrypoint_fnc=self._job_entrypoint_fnc,
            session_end_fnc=self._session_end_fnc,
            simulation_end_fnc=self._simulation_end_fnc,
            session_end_timeout=self._session_end_timeout,
            log_cch=log_cch,
            mp_cch=cch,
            user_arguments=self._user_args,
            logger_levels=levels,
            join_step=self._join_step,
        )

        return self._mp_ctx.Process(  # type: ignore
            target=proc_main, args=(proc_args,), name="job_proc"
        )

    @log_exceptions(logger=logger)
    async def _main_task(self, ipc_ch: aio.ChanReceiver[channel.Message]) -> None:
        try:
            async for msg in ipc_ch:
                if isinstance(msg, proto.InferenceRequest):
                    task = asyncio.create_task(self._do_inference_task(msg))
                    self._inference_tasks.add(task)
                    task.add_done_callback(self._inference_tasks.discard)
                if isinstance(msg, proto.JoinTiming) and self._on_join_timing:
                    self._on_join_timing(msg.timing)
                if isinstance(msg, proto.CreateJobTokenRequest):
                    token_task = asyncio.create_task(self._do_create_job_token(msg))
                    self._job_token_tasks.add(token_task)
                    token_task.add_done_callback(self._job_token_tasks.discard)
        finally:
            await aio.cancel_and_wait(*self._inference_tasks, *self._job_token_tasks)

    @log_exceptions(logger=logger)
    async def _supervise_task(self) -> None:
        try:
            await super()._supervise_task()
        finally:
            if self._running_job:
                metrics.job_ended()
                self._job_status = JobStatus.SUCCESS if self.exitcode == 0 else JobStatus.FAILED
            if self._running_job and self.exitcode is not None:
                _hosted_logs.mark_process_done(self._running_job.job.id)

    async def _do_inference_task(self, inf_req: proto.InferenceRequest) -> None:
        if self._inference_executor is None:
            logger.warning("inference request received but no inference executor")
            await channel.asend_message(
                self._pch,
                proto.InferenceResponse(
                    request_id=inf_req.request_id, error="no inference executor"
                ),
            )
            return

        try:
            inf_res = await self._inference_executor.do_inference(inf_req.method, inf_req.data)
            await channel.asend_message(
                self._pch,
                proto.InferenceResponse(request_id=inf_req.request_id, data=inf_res),
            )
        except Exception as e:
            await channel.asend_message(
                self._pch,
                proto.InferenceResponse(request_id=inf_req.request_id, error=str(e)),
            )

    async def _do_create_job_token(self, req: proto.CreateJobTokenRequest) -> None:
        resp = proto.CreateJobTokenResponse(request_id=req.request_id)
        try:
            if self._create_job_token is None or self._running_job is None:
                raise RuntimeError("cannot create a job token: no running job")

            res = await self._create_job_token(self._running_job.job.id, req.claims)
            resp.token, resp.expires_at = res.token, res.expires_at
        except Exception as e:
            resp.error = str(e)

        await channel.asend_message(self._pch, resp)

    async def launch_job(self, info: RunningJobInfo) -> None:
        """start/assign a job to the process"""
        if self._running_job is not None:
            raise RuntimeError("process already has a running job")

        if not self._initialize_fut.done():
            raise RuntimeError("process not initialized")

        metrics.job_started()
        self._job_status = JobStatus.RUNNING
        self._running_job = info

        start_req = proto.StartJobRequest()
        start_req.running_job = info
        try:
            await channel.asend_message(self._pch, start_req)
        except Exception:
            self._running_job = None
            self._job_status = None
            metrics.job_ended()
            raise

    def logging_extra(self) -> dict[str, Any]:
        extra = super().logging_extra()

        if self._running_job:
            extra["job_id"] = self._running_job.job.id
            extra["room"] = self._running_job.job.room.name
            extra["room_id"] = self._running_job.job.room.sid
            if self._running_job.job.agent_name:
                extra["agent_name"] = self._running_job.job.agent_name

        return extra
