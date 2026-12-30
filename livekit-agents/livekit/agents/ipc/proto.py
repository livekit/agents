from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import ClassVar

from livekit.protocol import agent

from ..job import JobAcceptArguments, RunningJobInfo
from . import channel


@dataclass
class InitializeRequest:
    """sent by the main process to the subprocess to initialize it. this is going to call initialize_process_fnc"""  # noqa: E501

    MSG_ID: ClassVar[int] = 0

    asyncio_debug: bool = False
    ping_interval: float = 0
    ping_timeout: float = 0  # if no response, process is considered dead
    # if ping is higher than this, process is considered unresponsive
    high_ping_threshold: float = 0
    http_proxy: str = ""  # empty = None
    http_proxy_from_env: bool = False

    def write(self, b: io.BytesIO) -> None:
        channel.write_bool(b, self.asyncio_debug)
        channel.write_float(b, self.ping_interval)
        channel.write_float(b, self.ping_timeout)
        channel.write_float(b, self.high_ping_threshold)
        channel.write_string(b, self.http_proxy)
        channel.write_bool(b, self.http_proxy_from_env)

    def read(self, b: io.BytesIO) -> None:
        self.asyncio_debug = channel.read_bool(b)
        self.ping_interval = channel.read_float(b)
        self.ping_timeout = channel.read_float(b)
        self.high_ping_threshold = channel.read_float(b)
        self.http_proxy = channel.read_string(b)
        self.http_proxy_from_env = channel.read_bool(b)


@dataclass
class InitializeResponse:
    """mark the process as initialized"""

    MSG_ID: ClassVar[int] = 1
    error: str = ""

    def write(self, b: io.BytesIO) -> None:
        channel.write_string(b, self.error)

    def read(self, b: io.BytesIO) -> None:
        self.error = channel.read_string(b)


@dataclass
class PingRequest:
    """sent by the main process to the subprocess to check if it is still alive"""

    MSG_ID: ClassVar[int] = 2
    timestamp: int = 0

    def write(self, b: io.BytesIO) -> None:
        channel.write_long(b, self.timestamp)

    def read(self, b: io.BytesIO) -> None:
        self.timestamp = channel.read_long(b)


@dataclass
class PongResponse:
    """response to a PingRequest"""

    MSG_ID: ClassVar[int] = 3
    last_timestamp: int = 0
    timestamp: int = 0

    def write(self, b: io.BytesIO) -> None:
        channel.write_long(b, self.last_timestamp)
        channel.write_long(b, self.timestamp)

    def read(self, b: io.BytesIO) -> None:
        self.last_timestamp = channel.read_long(b)
        self.timestamp = channel.read_long(b)


@dataclass
class StartJobRequest:
    """sent by the main process to the subprocess to start a job, the subprocess will only
    receive this message if the process is fully initialized (after sending a InitializeResponse)."""  # noqa: E501

    MSG_ID: ClassVar[int] = 4
    running_job: RunningJobInfo = field(init=False)

    def write(self, b: io.BytesIO) -> None:
        accept_args = self.running_job.accept_arguments
        channel.write_bytes(b, self.running_job.job.SerializeToString())
        channel.write_string(b, accept_args.name)
        channel.write_string(b, accept_args.identity)
        channel.write_string(b, accept_args.metadata)
        channel.write_string(b, self.running_job.url)
        channel.write_string(b, self.running_job.token)
        channel.write_string(b, self.running_job.worker_id)
        channel.write_bool(b, self.running_job.fake_job)
        # unix timestamps: a 32-bit float only resolves ~128 s at this magnitude
        channel.write_double(b, self.running_job.received_at)
        channel.write_double(b, self.running_job.accepted_at)
        channel.write_double(b, self.running_job.assigned_at)
        channel.write_double(b, self.running_job.launched_at)
        channel.write_double(b, self.running_job.received_mono)
        channel.write_double(b, self.running_job.accepted_mono)
        channel.write_double(b, self.running_job.assigned_mono)
        channel.write_double(b, self.running_job.launched_mono)
        channel.write_bool(b, self.running_job.launched_warm)

    def read(self, b: io.BytesIO) -> None:
        job = agent.Job()
        job.ParseFromString(channel.read_bytes(b))
        self.running_job = RunningJobInfo(
            accept_arguments=JobAcceptArguments(
                name=channel.read_string(b),
                identity=channel.read_string(b),
                metadata=channel.read_string(b),
            ),
            job=job,
            url=channel.read_string(b),
            token=channel.read_string(b),
            worker_id=channel.read_string(b),
            fake_job=channel.read_bool(b),
            received_at=channel.read_double(b),
            accepted_at=channel.read_double(b),
            assigned_at=channel.read_double(b),
            launched_at=channel.read_double(b),
            received_mono=channel.read_double(b),
            accepted_mono=channel.read_double(b),
            assigned_mono=channel.read_double(b),
            launched_mono=channel.read_double(b),
            launched_warm=channel.read_bool(b),
        )


@dataclass
class ShutdownRequest:
    """sent by the main process to the subprocess to indicate that it should shut down
    gracefully. the subprocess will follow with a ExitInfo message"""

    MSG_ID: ClassVar[int] = 5
    reason: str = ""

    def write(self, b: io.BytesIO) -> None:
        channel.write_string(b, self.reason)

    def read(self, b: io.BytesIO) -> None:
        self.reason = channel.read_string(b)


@dataclass
class Exiting:
    """sent by the subprocess to the main process to indicate that it is exiting"""

    MSG_ID: ClassVar[int] = 6
    reason: str = ""

    def write(self, b: io.BytesIO) -> None:
        channel.write_string(b, self.reason)

    def read(self, b: io.BytesIO) -> None:
        self.reason = channel.read_string(b)


@dataclass
class InferenceRequest:
    """sent by a subprocess to the main process to request inference"""

    MSG_ID: ClassVar[int] = 7
    method: str = ""
    request_id: str = ""
    data: bytes = b""

    def write(self, b: io.BytesIO) -> None:
        channel.write_string(b, self.method)
        channel.write_string(b, self.request_id)
        channel.write_bytes(b, self.data)

    def read(self, b: io.BytesIO) -> None:
        self.method = channel.read_string(b)
        self.request_id = channel.read_string(b)
        self.data = channel.read_bytes(b)


@dataclass
class InferenceResponse:
    """response to an InferenceRequest"""

    MSG_ID: ClassVar[int] = 8
    request_id: str = ""
    data: bytes | None = None
    error: str = ""

    def write(self, b: io.BytesIO) -> None:
        channel.write_string(b, self.request_id)
        channel.write_bool(b, self.data is not None)
        if self.data is not None:
            channel.write_bytes(b, self.data)
        channel.write_string(b, self.error)

    def read(self, b: io.BytesIO) -> None:
        self.request_id = channel.read_string(b)
        has_data = channel.read_bool(b)
        if has_data:
            self.data = channel.read_bytes(b)
        self.error = channel.read_string(b)


@dataclass
class DumpStackTraceRequest:
    """sent by the main process to request a stack trace dump before killing"""

    MSG_ID: ClassVar[int] = 9

    def write(self, b: io.BytesIO) -> None:
        pass

    def read(self, b: io.BytesIO) -> None:
        pass


@dataclass
class ShutdownRequestAck:
    MSG_ID: ClassVar[int] = 10

    def write(self, b: io.BytesIO) -> None:
        pass

    def read(self, b: io.BytesIO) -> None:
        pass


@dataclass
class ShuttingDown:
    MSG_ID: ClassVar[int] = 11

    def write(self, b: io.BytesIO) -> None:
        pass

    def read(self, b: io.BytesIO) -> None:
        pass


@dataclass
class JoinTiming:
    """sent by the subprocess once the job connected to the room: the worker-side join
    instants, which the main process forwards to the server in its job status update"""

    MSG_ID: ClassVar[int] = 12
    timing: agent.JobJoinTiming = field(default_factory=agent.JobJoinTiming)

    def write(self, b: io.BytesIO) -> None:
        channel.write_bytes(b, self.timing.SerializeToString())

    def read(self, b: io.BytesIO) -> None:
        self.timing = agent.JobJoinTiming()
        self.timing.ParseFromString(channel.read_bytes(b))


@dataclass
class CreateJobTokenRequest:
    """sent by the subprocess to the main process to get a token for its job with the
    given claims (JSON); the main process asks the server with CreateJobTokenRequest"""

    MSG_ID: ClassVar[int] = 13
    request_id: str = ""
    claims: str = ""

    def write(self, b: io.BytesIO) -> None:
        channel.write_string(b, self.request_id)
        channel.write_string(b, self.claims)

    def read(self, b: io.BytesIO) -> None:
        self.request_id = channel.read_string(b)
        self.claims = channel.read_string(b)


@dataclass
class CreateJobTokenResponse:
    """response to a CreateJobTokenRequest; error is set when no token was created"""

    MSG_ID: ClassVar[int] = 14
    request_id: str = ""
    token: str = ""
    expires_at: int = 0  # unix seconds
    error: str = ""

    def write(self, b: io.BytesIO) -> None:
        channel.write_string(b, self.request_id)
        channel.write_string(b, self.token)
        channel.write_long(b, self.expires_at)
        channel.write_string(b, self.error)

    def read(self, b: io.BytesIO) -> None:
        self.request_id = channel.read_string(b)
        self.token = channel.read_string(b)
        self.expires_at = channel.read_long(b)
        self.error = channel.read_string(b)


@dataclass
class JobProgress:
    MSG_ID: ClassVar[int] = 15
    step: int = 0  # 1 = calling entrypoint, 2 = starting connect

    def write(self, b: io.BytesIO) -> None:
        channel.write_int(b, self.step)

    def read(self, b: io.BytesIO) -> None:
        self.step = channel.read_int(b)


IPC_MESSAGES = {
    JobProgress.MSG_ID: JobProgress,
    InitializeRequest.MSG_ID: InitializeRequest,
    InitializeResponse.MSG_ID: InitializeResponse,
    PingRequest.MSG_ID: PingRequest,
    PongResponse.MSG_ID: PongResponse,
    StartJobRequest.MSG_ID: StartJobRequest,
    ShutdownRequest.MSG_ID: ShutdownRequest,
    Exiting.MSG_ID: Exiting,
    InferenceRequest.MSG_ID: InferenceRequest,
    InferenceResponse.MSG_ID: InferenceResponse,
    DumpStackTraceRequest.MSG_ID: DumpStackTraceRequest,
    ShutdownRequestAck.MSG_ID: ShutdownRequestAck,
    ShuttingDown.MSG_ID: ShuttingDown,
    JoinTiming.MSG_ID: JoinTiming,
    CreateJobTokenRequest.MSG_ID: CreateJobTokenRequest,
    CreateJobTokenResponse.MSG_ID: CreateJobTokenResponse,
}
