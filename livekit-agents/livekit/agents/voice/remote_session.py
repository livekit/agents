from __future__ import annotations

import asyncio
import contextlib
import struct
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from typing import TYPE_CHECKING, Any, Literal

from google.protobuf.duration_pb2 import Duration
from google.protobuf.timestamp_pb2 import Timestamp

from livekit import rtc
from livekit.protocol.agent_pb import agent_session as agent_pb

from .. import llm, utils
from .._proto import encode_chat_item, encode_session_usage
from ..llm import (
    AgentConfigUpdate,
    AgentHandoff,
    ChatMessage,
    FunctionCall,
    FunctionCallOutput,
    FunctionTool,
    RawFunctionTool,
    Toolset,
)
from ..llm.chat_context import Instructions
from ..log import logger
from ..version import __version__
from ..voice.amd import AMDCategory, AMDCompletedEvent, AMDPredictionEvent
from .events import (
    AgentFalseInterruptionEvent,
    AgentState,
    AgentStateChangedEvent,
    CloseEvent,
    CloseReason,
    ConversationItemAddedEvent,
    EotPredictionEvent,
    ErrorEvent,
    FunctionToolsExecutedEvent,
    SessionUsageUpdatedEvent,
    ToolCallEnded,
    ToolCallStarted,
    ToolCallUpdated,
    ToolExecutionUpdatedEvent,
    ToolReplyUpdated,
    UserInputTranscribedEvent,
    UserState,
    UserStateChangedEvent,
)
from .run_result import RunResult

if TYPE_CHECKING:
    from ..cli.tcp_console import TcpAudioInput, TcpAudioOutput
    from ..inference.interruption import OverlappingSpeechEvent
    from .agent_session import AgentSession, AgentSessionOptions


TOPIC_SESSION_MESSAGES = "lk.agent.session"

# How long SessionHost.aclose waits for in-flight request handlers to finish
# before cancelling them. Stays well under the worker's shutdown_process_timeout
# (10s by default), which has to cover this plus the rest of session cleanup.
_SHUTDOWN_DRAIN_TIMEOUT = 3.0


async def _drain(tasks: set[asyncio.Task[Any]], deadline: float) -> set[asyncio.Task[Any]]:
    """Wait for ``tasks`` until ``deadline``, then cancel and return the stragglers."""
    if not tasks:
        return set()

    remaining = max(0.0, deadline - asyncio.get_event_loop().time())
    _, pending = await asyncio.wait(tasks, timeout=remaining)
    if pending:
        await utils.aio.cancel_and_wait(*pending)
    return pending


class _SessionTransportUnavailable(RuntimeError):
    """The transport cannot currently deliver a notification or request."""


class SessionTransport(ABC):
    @abstractmethod
    async def start(self) -> None: ...
    @abstractmethod
    async def send_message(self, msg: agent_pb.AgentSessionMessage) -> None: ...
    @abstractmethod
    async def close(self) -> None: ...
    @abstractmethod
    def __aiter__(self) -> AsyncIterator[agent_pb.AgentSessionMessage]: ...
    @abstractmethod
    async def __anext__(self) -> agent_pb.AgentSessionMessage: ...


class RoomSessionTransport(SessionTransport):
    def __init__(self, room: rtc.Room, remote_identity: str | None = None) -> None:
        self._room = room
        self._remote_identity = remote_identity
        self._recv_ch: utils.aio.Chan[agent_pb.AgentSessionMessage] = utils.aio.Chan()
        self._handler_registered = False
        self._send_lock = asyncio.Lock()
        # inbound streams queue here for a single reader. A task per stream costs
        # one per message, and lets two streams finish out of order and deliver
        # their messages swapped.
        self._incoming_ch: utils.aio.Chan[rtc.ByteStreamReader] = utils.aio.Chan()
        self._read_task: asyncio.Task[None] | None = None

    @property
    def remote_identity(self) -> str | None:
        return self._remote_identity

    @remote_identity.setter
    def remote_identity(self, value: str | None) -> None:
        self._remote_identity = value

    async def start(self) -> None:
        if self._handler_registered:
            return
        self._read_task = asyncio.create_task(
            self._read_loop(), name="RoomSessionTransport._read_loop"
        )
        self._room.register_byte_stream_handler(TOPIC_SESSION_MESSAGES, self._on_byte_stream)
        self._handler_registered = True

    def _on_byte_stream(self, reader: rtc.ByteStreamReader, participant_identity: str) -> None:
        if self._remote_identity and participant_identity != self._remote_identity:
            return
        with contextlib.suppress(utils.aio.ChanClosed):
            self._incoming_ch.send_nowait(reader)

    @utils.log_exceptions(logger=logger)
    async def _read_loop(self) -> None:
        # sequential, so messages reach _recv_ch in the order they were sent
        async for reader in self._incoming_ch:
            await self._read_stream(reader)

    async def _read_stream(self, reader: rtc.ByteStreamReader) -> None:
        try:
            chunks: list[bytes] = []
            async for chunk in reader:
                chunks.append(chunk)
            data = b"".join(chunks)
            msg = agent_pb.AgentSessionMessage()
            msg.ParseFromString(data)
            self._recv_ch.send_nowait(msg)
        except utils.aio.ChanClosed:
            pass
        except Exception as e:
            logger.warning("failed to read binary stream message", exc_info=e)

    async def send_message(self, msg: agent_pb.AgentSessionMessage) -> None:
        # a dropped message is a request the caller waits out in full, so failures
        # are raised rather than logged: only the caller knows whether anyone is
        # waiting on this one
        self._check_connected()

        data = msg.SerializeToString()
        dest = [self._remote_identity] if self._remote_identity else None
        # one send at a time, so messages reach the receiver in the order they were sent
        async with self._send_lock:
            # The room may have disconnected while a previous send held the lock.
            self._check_connected()
            try:
                await self._room.local_participant.send_bytes(
                    data,
                    name=utils.shortuuid("AS_"),
                    topic=TOPIC_SESSION_MESSAGES,
                    destination_identities=dest,
                )
            except Exception as e:
                if self._recv_ch.closed or not self._room.isconnected():
                    raise _SessionTransportUnavailable("room session transport is closed") from e
                raise RuntimeError(f"failed to send binary stream message: {e}") from e

    def _check_connected(self) -> None:
        """Let request callers detect an unavailable room without dropping their response."""
        if self._recv_ch.closed or not self._room.isconnected():
            raise _SessionTransportUnavailable("room session transport is closed")

    async def close(self) -> None:
        if self._recv_ch.closed:
            return
        self._recv_ch.close()
        self._incoming_ch.close()
        if self._read_task is not None:
            await utils.aio.cancel_and_wait(self._read_task)
            self._read_task = None
        if self._handler_registered:
            try:
                self._room.unregister_byte_stream_handler(TOPIC_SESSION_MESSAGES)
            except (ValueError, AttributeError):
                pass
            self._handler_registered = False

    def __aiter__(self) -> AsyncIterator[agent_pb.AgentSessionMessage]:
        return self._recv_ch.__aiter__()

    async def __anext__(self) -> agent_pb.AgentSessionMessage:
        return await self._recv_ch.__anext__()


_TCP_HEADER_SIZE = 4
_TCP_MAX_MESSAGE_SIZE = 1 << 20


class TcpSessionTransport(SessionTransport):
    def __init__(self, host: str, port: int) -> None:
        self._host = host
        self._port = port
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._closed = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._send_lock = asyncio.Lock()

    async def start(self) -> None:
        reader, writer = await asyncio.open_connection(self._host, self._port)
        sock = writer.transport.get_extra_info("socket")
        if sock is not None:
            import socket

            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._reader = reader
        self._writer = writer
        self._loop = asyncio.get_running_loop()

    async def send_message(self, msg: agent_pb.AgentSessionMessage) -> None:
        if self._closed or self._writer is None:
            raise RuntimeError("tcp session transport is closed")

        data = msg.SerializeToString()
        header = struct.pack(">I", len(data))
        # the drain below yields, so without the lock a second sender can splice
        # its frame between this header and its payload
        async with self._send_lock:
            if self._closed or self._writer is None:
                raise RuntimeError("tcp session transport is closed")
            self._writer.write(header + data)
            if self._writer.transport.get_write_buffer_size() > 64 * 1024:
                await self._writer.drain()

    def send_message_threadsafe(self, msg: agent_pb.AgentSessionMessage) -> None:
        if self._closed or self._writer is None or self._loop is None:
            return
        data = msg.SerializeToString()
        payload = struct.pack(">I", len(data)) + data
        self._loop.call_soon_threadsafe(self._writer.write, payload)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._writer is not None:
            try:
                self._writer.close()
                await self._writer.wait_closed()
            except (ConnectionError, OSError):
                pass

    def __aiter__(self) -> AsyncIterator[agent_pb.AgentSessionMessage]:
        return self

    async def __anext__(self) -> agent_pb.AgentSessionMessage:
        if self._closed or self._reader is None:
            raise StopAsyncIteration

        try:
            header = await self._reader.readexactly(_TCP_HEADER_SIZE)
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            raise StopAsyncIteration from None

        length = struct.unpack(">I", header)[0]
        if length > _TCP_MAX_MESSAGE_SIZE:
            logger.error(
                "TCP session message exceeded its size limit", extra={"message_bytes": length}
            )
            raise StopAsyncIteration

        try:
            data = await self._reader.readexactly(length)
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            raise StopAsyncIteration from None

        msg = agent_pb.AgentSessionMessage()
        msg.ParseFromString(data)
        return msg


_AGENT_STATE_MAP: dict[AgentState, agent_pb.AgentState] = {
    "initializing": agent_pb.AS_INITIALIZING,
    "idle": agent_pb.AS_IDLE,
    "listening": agent_pb.AS_LISTENING,
    "thinking": agent_pb.AS_THINKING,
    "speaking": agent_pb.AS_SPEAKING,
}

_USER_STATE_MAP: dict[UserState, agent_pb.UserState] = {
    "speaking": agent_pb.US_SPEAKING,
    "listening": agent_pb.US_LISTENING,
    "away": agent_pb.US_AWAY,
}

_TOOL_CALL_STATUS_MAP: dict[str, agent_pb.ToolCallStatus] = {
    "done": agent_pb.TC_DONE,
    "error": agent_pb.TC_ERROR,
    "cancelled": agent_pb.TC_CANCELLED,
}

_TOOL_REPLY_STATUS_MAP: dict[str, agent_pb.ToolReplyStatus] = {
    "scheduled": agent_pb.TR_SCHEDULED,
    "completed": agent_pb.TR_COMPLETED,
    "interrupted": agent_pb.TR_INTERRUPTED,
    "skipped": agent_pb.TR_SKIPPED,
}

_AMD_CATEGORY_MAP: dict[AMDCategory, agent_pb.AmdCategory] = {
    AMDCategory.HUMAN: agent_pb.AmdCategory.AMD_HUMAN,
    AMDCategory.MACHINE_IVR: agent_pb.AmdCategory.AMD_MACHINE_IVR,
    AMDCategory.MACHINE_SCREENING: agent_pb.AmdCategory.AMD_MACHINE_SCREENING,
    AMDCategory.MACHINE_VM: agent_pb.AmdCategory.AMD_MACHINE_VM,
    AMDCategory.MACHINE_UNAVAILABLE: agent_pb.AmdCategory.AMD_MACHINE_UNAVAILABLE,
    AMDCategory.UNCERTAIN: agent_pb.AmdCategory.AMD_UNCERTAIN,
    AMDCategory.WAIT: agent_pb.AmdCategory.AMD_WAIT,
}

_CLOSE_REASON_MAP: dict[CloseReason, agent_pb.CloseReason] = {
    CloseReason.ERROR: agent_pb.CloseReason.CR_ERROR,
    CloseReason.JOB_SHUTDOWN: agent_pb.CloseReason.CR_JOB_SHUTDOWN,
    CloseReason.PARTICIPANT_DISCONNECTED: agent_pb.CloseReason.CR_PARTICIPANT_DISCONNECTED,
    CloseReason.USER_INITIATED: agent_pb.CloseReason.CR_USER_INITIATED,
    CloseReason.TASK_COMPLETED: agent_pb.CloseReason.CR_COMPLETED,
}


def _encode_amd_prediction(event: AMDPredictionEvent) -> agent_pb.AgentSessionEvent.AmdPrediction:
    prediction = agent_pb.AgentSessionEvent.AmdPrediction(
        category=_AMD_CATEGORY_MAP[event.category],
        reason=event.reason.value,
        transcript=event.transcript,
        turn_id=event.turn_id,
        stage=_AMD_CATEGORY_MAP[event.stage],
    )
    prediction.speech_duration.FromNanoseconds(int(event.speech_duration * 1e9))
    prediction.delay.FromNanoseconds(int(event.delay * 1e9))
    if event.inference_duration is not None:
        prediction.inference_duration.FromNanoseconds(int(event.inference_duration * 1e9))
    return prediction


def _tool_names(tools: Sequence[llm.Tool | Toolset]) -> list[str]:
    result: list[str] = []
    for tool in tools:
        if isinstance(tool, FunctionTool | RawFunctionTool):
            result.append(tool.info.name)
        elif isinstance(tool, Toolset):
            result.extend(_tool_names(tool.tools))
    return result


def _serialize_options(opts: AgentSessionOptions) -> dict[str, str]:
    return {
        "endpointing": str(dict(opts.endpointing)),
        "interruption": str(dict(opts.interruption)),
        "max_tool_steps": str(opts.max_tool_steps),
        "user_away_timeout": str(opts.user_away_timeout),
        "transcription_timeout": str(opts.transcription_timeout),
        "preemptive_generation": str(dict(opts.preemptive_generation)),
        "min_consecutive_speech_delay": str(opts.min_consecutive_speech_delay),
        "use_tts_aligned_transcript": str(opts.use_tts_aligned_transcript),
        "ivr_detection": str(opts.ivr_detection),
    }


NO_ACTIVE_SESSION_ERROR = "no active session"


class SessionHost:
    """Serves a ``RemoteSession`` client for the whole job.

    The host outlives any one ``AgentSession``: at most one session is attached at a
    time, and none once it has closed. A session's close is sent as a ``session_closed``
    event, after which none of its events follow. Session requests go to the attached
    session and fail with ``NO_ACTIVE_SESSION_ERROR`` while none is;
    ``finalize_simulation`` needs only the job, so it is answered either way.
    """

    def __init__(
        self,
        transport: SessionTransport,
        audio_input: TcpAudioInput | None = None,
        audio_output: TcpAudioOutput | None = None,
    ) -> None:
        self._transport = transport
        self._audio_input = audio_input
        self._audio_output = audio_output
        self._started = False
        self._recv_task: asyncio.Task[None] | None = None
        self._tasks = utils.aio.TaskSet()
        # the attached session is exactly the one whose events are subscribed
        self._session: AgentSession | None = None
        # events are emitted from sync callbacks and nobody awaits them, so they
        # queue here and one long-lived writer drains them in emission order.
        # Built here rather than in start() so events emitted between
        # register_session() and start() queue up instead of being dropped.
        self._event_ch = utils.aio.Chan[agent_pb.AgentSessionMessage]()
        self._write_task: asyncio.Task[None] | None = None
        self._simulation_finalized = asyncio.Event()

    @property
    def session(self) -> AgentSession | None:
        """The session this host currently serves, if any."""
        return self._session

    def register_session(self, session: AgentSession) -> None:
        """Serve ``session``: forward its events and route session requests to it."""
        self.unregister_session()
        self._session = session
        session.on("agent_state_changed", self._on_agent_state_changed)
        session.on("user_state_changed", self._on_user_state_changed)
        session.on("conversation_item_added", self._on_conversation_item_added)
        session.on("user_input_transcribed", self._on_user_input_transcribed)
        session.on("function_tools_executed", self._on_function_tools_executed)
        session.on("tool_execution_updated", self._on_tool_execution_updated)
        session.on("session_usage_updated", self._on_session_usage_updated)
        session.on("overlapping_speech", self._on_overlapping_speech)
        session.on("agent_false_interruption", self._on_agent_false_interruption)
        session.on("error", self._on_error)
        session.on("debug_message", self._on_debug_message)
        session.on("close", self._on_close)

    def unregister_session(self) -> None:
        """Stop serving the attached session; the host itself stays up."""
        if self._session:
            self._session.off("agent_state_changed", self._on_agent_state_changed)
            self._session.off("user_state_changed", self._on_user_state_changed)
            self._session.off("conversation_item_added", self._on_conversation_item_added)
            self._session.off("user_input_transcribed", self._on_user_input_transcribed)
            self._session.off("function_tools_executed", self._on_function_tools_executed)
            self._session.off("tool_execution_updated", self._on_tool_execution_updated)
            self._session.off("session_usage_updated", self._on_session_usage_updated)
            self._session.off("overlapping_speech", self._on_overlapping_speech)
            self._session.off("agent_false_interruption", self._on_agent_false_interruption)
            self._session.off("error", self._on_error)
            self._session.off("debug_message", self._on_debug_message)
            self._session.off("close", self._on_close)
        self._session = None

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        await self._transport.start()
        self._write_task = asyncio.create_task(
            self._write_loop(self._event_ch), name="SessionHost._write_loop"
        )
        self._recv_task = asyncio.create_task(self._recv_loop())

    async def aclose(self) -> None:
        if not self._started:
            return
        self._started = False

        self.unregister_session()

        if self._recv_task:
            await utils.aio.cancel_and_wait(self._recv_task)
            self._recv_task = None

        # one budget for the whole drain, so aclose cannot stack two full grace
        # periods and eat the worker's shutdown allowance
        deadline = asyncio.get_event_loop().time() + _SHUTDOWN_DRAIN_TIMEOUT

        # let in-flight handlers finish. Cancelling here drops the response of a
        # request that already did its work — the caller then waits out its full
        # timeout for an answer the session had ready.
        if cancelled := await _drain(self._tasks.tasks, deadline):
            # the type is what can be acted on: it says what was in flight when the
            # session went away. Reporting the request ids too would not help — a
            # client shutting down alongside the host cancels its pending requests
            # rather than waiting out the timeout that would log them to match.
            logger.warning(
                "cancelled in-flight session requests while closing",
                extra={"request_types": sorted({t.get_name() for t in cancelled})},
            )

        # closing the channel lets the writer flush what the handlers queued on
        # their way out, then exit
        self._event_ch.close()
        if self._write_task is not None:
            await _drain({self._write_task}, deadline)
            self._write_task = None

        await self._transport.close()

    async def _recv_loop(self) -> None:
        try:
            async for msg in self._transport:
                if msg.HasField("request"):
                    # the task name is the request type verbatim, which is what
                    # aclose reports when it gives up on one
                    self._tasks.create_task(
                        self._handle_request_safe(msg.request),
                        name=msg.request.WhichOneof("request") or "unknown",
                    )
                else:
                    msg_type = msg.WhichOneof("message")
                    if msg_type:
                        self._dispatch_transport_message(msg_type, msg)
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.warning("error processing session message", exc_info=True)

    def _dispatch_transport_message(self, msg_type: str, msg: agent_pb.AgentSessionMessage) -> None:
        if msg_type == "audio_input" and self._audio_input is not None:
            self._audio_input.push_frame(msg.audio_input)
        elif msg_type == "audio_playback_finished" and self._audio_output is not None:
            self._audio_output.notify_playout_finished()

    def _send_event(
        self, event: agent_pb.AgentSessionEvent, created_at: float | None = None
    ) -> None:
        ts = Timestamp()
        ts.FromNanoseconds(int((created_at if created_at is not None else time.time()) * 1e9))
        event.created_at.CopyFrom(ts)
        msg = agent_pb.AgentSessionMessage(event=event)
        with contextlib.suppress(utils.aio.ChanClosed):
            self._event_ch.send_nowait(msg)

    @utils.log_exceptions(logger=logger)
    async def _write_loop(self, event_ch: utils.aio.Chan[agent_pb.AgentSessionMessage]) -> None:
        # nobody awaits an event, so a failed one is logged rather than raised.
        # Draining them from a single task keeps their emission order and avoids
        # spawning a task per event.
        async for msg in event_ch:
            try:
                await self._transport.send_message(msg)
            except _SessionTransportUnavailable:
                # Notifications have no waiting caller. Discard those with no
                # connected recipient and keep draining if the room reconnects.
                continue
            except Exception:
                logger.warning("failed to send session event", exc_info=True)

    def _on_agent_state_changed(self, event: AgentStateChangedEvent) -> None:
        old_pb = _AGENT_STATE_MAP.get(event.old_state, agent_pb.AS_IDLE)
        new_pb = _AGENT_STATE_MAP.get(event.new_state, agent_pb.AS_IDLE)
        self._send_event(
            agent_pb.AgentSessionEvent(
                agent_state_changed=agent_pb.AgentSessionEvent.AgentStateChanged(
                    old_state=old_pb,
                    new_state=new_pb,
                )
            )
        )

    def _on_user_state_changed(self, event: UserStateChangedEvent) -> None:
        old_pb = _USER_STATE_MAP.get(event.old_state, agent_pb.US_LISTENING)
        new_pb = _USER_STATE_MAP.get(event.new_state, agent_pb.US_LISTENING)
        # use the original timestamp which is adjusted for VAD latency
        self._send_event(
            agent_pb.AgentSessionEvent(
                user_state_changed=agent_pb.AgentSessionEvent.UserStateChanged(
                    old_state=old_pb,
                    new_state=new_pb,
                )
            ),
            # keep the wire timestamp backdated to the speech boundary; the session event
            # used to set created_at to this value and now carries it in speech_timestamp
            created_at=(
                event.speech_timestamp if event.speech_timestamp is not None else event.created_at
            ),
        )

    def _on_user_input_transcribed(self, event: UserInputTranscribedEvent) -> None:
        self._send_event(
            agent_pb.AgentSessionEvent(
                user_input_transcribed=agent_pb.AgentSessionEvent.UserInputTranscribed(
                    transcript=event.transcript,
                    is_final=event.is_final,
                )
            )
        )

    def _on_conversation_item_added(self, event: ConversationItemAddedEvent) -> None:
        if not isinstance(
            event.item,
            ChatMessage | FunctionCall | FunctionCallOutput | AgentHandoff | AgentConfigUpdate,
        ):
            return
        chat_item = encode_chat_item(event.item)
        self._send_event(
            agent_pb.AgentSessionEvent(
                conversation_item_added=agent_pb.AgentSessionEvent.ConversationItemAdded(
                    item=chat_item,
                )
            )
        )

    def _on_function_tools_executed(self, event: FunctionToolsExecutedEvent) -> None:
        # encoded as the chat history encodes them, so a consumer can match each
        # item to the history by id
        pb_calls = [encode_chat_item(fc).function_call for fc in event.function_calls]
        pb_outputs = [
            encode_chat_item(fco).function_call_output for fco in event.function_call_outputs
        ]
        self._send_event(
            agent_pb.AgentSessionEvent(
                function_tools_executed=agent_pb.AgentSessionEvent.FunctionToolsExecuted(
                    function_calls=pb_calls,
                    function_call_outputs=pb_outputs,
                )
            )
        )

    def _on_tool_execution_updated(self, event: ToolExecutionUpdatedEvent) -> None:
        pb = agent_pb.AgentSessionEvent.ToolExecutionUpdated
        updated: agent_pb.AgentSessionEvent.ToolExecutionUpdated
        if isinstance(event.update, ToolCallStarted):
            fc = event.update.function_call
            updated = pb(
                started=pb.Started(
                    function_call=agent_pb.FunctionCall(
                        id=fc.id,
                        call_id=fc.call_id,
                        name=fc.name,
                        arguments=fc.arguments,
                    )
                )
            )
        elif isinstance(event.update, ToolCallUpdated):
            updated = pb(
                call_updated=pb.CallUpdated(
                    id=event.update.id,
                    call_id=event.update.call_id,
                    message=event.update.message,
                )
            )
        elif isinstance(event.update, ToolCallEnded):
            ended = pb.Ended(
                id=event.update.id,
                call_id=event.update.call_id,
                status=_TOOL_CALL_STATUS_MAP[event.update.status],
            )
            if event.update.message is not None:
                ended.message = event.update.message
            updated = pb(ended=ended)
        elif isinstance(event.update, ToolReplyUpdated):
            updated = pb(
                reply_updated=pb.ReplyUpdated(
                    update_ids=event.update.update_ids,
                    status=_TOOL_REPLY_STATUS_MAP[event.update.status],
                    speech_id=event.update.speech_id,
                )
            )
        else:
            return

        self._send_event(
            agent_pb.AgentSessionEvent(tool_execution_updated=updated),
            created_at=event.created_at,
        )

    def _on_overlapping_speech(self, event: OverlappingSpeechEvent) -> None:
        detected_at = Timestamp()
        detected_at.FromNanoseconds(int(event.detected_at * 1e9))

        overlap_started_at: Timestamp | None = None
        if event.overlap_started_at is not None:
            overlap_started_at = Timestamp()
            overlap_started_at.FromNanoseconds(int(event.overlap_started_at * 1e9))

        # TODO(AGT-3180): Forward agent_ended when the remote-session protocol supports it.
        pb = agent_pb.AgentSessionEvent.OverlappingSpeech(
            is_interruption=event.is_interruption,
            detection_delay=event.detection_delay,
            detected_at=detected_at,
        )
        if overlap_started_at is not None:
            pb.overlap_started_at.CopyFrom(overlap_started_at)

        self._send_event(agent_pb.AgentSessionEvent(overlapping_speech=pb))

    def _on_agent_false_interruption(self, event: AgentFalseInterruptionEvent) -> None:
        self._send_event(
            agent_pb.AgentSessionEvent(
                agent_false_interruption=agent_pb.AgentSessionEvent.AgentFalseInterruption(
                    resumed=event.resumed,
                )
            ),
            created_at=event.created_at,
        )

    def _on_amd_prediction(self, event: AMDPredictionEvent) -> None:
        self._send_event(agent_pb.AgentSessionEvent(amd_prediction=_encode_amd_prediction(event)))

    def _on_amd_completed(self, event: AMDCompletedEvent) -> None:
        completed = agent_pb.AgentSessionEvent.AmdCompleted(
            category=_AMD_CATEGORY_MAP[event.category],
            reason=event.reason.value,
            voicemail_message_played=event.voicemail_message_played,
        )
        if event.last_prediction is not None:
            completed.prediction.CopyFrom(_encode_amd_prediction(event.last_prediction))
        self._send_event(agent_pb.AgentSessionEvent(amd_completed=completed))

    def _on_eot_prediction(self, event: EotPredictionEvent) -> None:
        inference_duration = Duration()
        inference_duration.FromNanoseconds(int(event.inference_duration * 1e9))

        delay = Duration()
        delay.FromNanoseconds(int(event.delay * 1e9))

        self._send_event(
            agent_pb.AgentSessionEvent(
                eot_prediction=agent_pb.AgentSessionEvent.EotPrediction(
                    probability=event.probability,
                    threshold=event.threshold,
                    inference_duration=inference_duration,
                    delay=delay,
                )
            )
        )

    def _on_session_usage_updated(self, event: SessionUsageUpdatedEvent) -> None:
        self._send_event(
            agent_pb.AgentSessionEvent(
                session_usage_updated=agent_pb.AgentSessionEvent.SessionUsageUpdated(
                    usage=encode_session_usage(event.usage),
                )
            )
        )

    def _on_error(self, event: ErrorEvent) -> None:
        self._send_event(
            agent_pb.AgentSessionEvent(
                error=agent_pb.AgentSessionEvent.Error(
                    message=str(event.error) if event.error else "Unknown error",
                )
            )
        )

    def _on_debug_message(self, event: agent_pb.DebugMessage) -> None:
        self._send_event(agent_pb.AgentSessionEvent(debug_message=event))

    def _on_close(self, event: CloseEvent) -> None:
        closed = agent_pb.AgentSessionEvent.SessionClosed(reason=_CLOSE_REASON_MAP[event.reason])
        if event.error is not None:
            closed.error = str(event.error)
        self._send_event(
            agent_pb.AgentSessionEvent(session_closed=closed), created_at=event.created_at
        )

    async def _handle_request_safe(self, req: agent_pb.SessionRequest) -> None:
        try:
            await self._handle_request(req)
        except Exception:
            logger.warning(
                "error handling session request",
                exc_info=True,
                extra={"request_id": req.request_id},
            )
            try:
                resp = agent_pb.AgentSessionMessage(
                    response=agent_pb.SessionResponse(
                        request_id=req.request_id,
                        error="internal error",
                    )
                )
                await self._transport.send_message(resp)
            except Exception:
                pass

    async def _handle_request(self, req: agent_pb.SessionRequest) -> None:
        if req.HasField("finalize_simulation"):
            await self._finalize_simulation(req)
            return

        # an unregister_session() while this request is in flight must not swap its session out
        session = self._session
        if session is None:
            await self._transport.send_message(
                agent_pb.AgentSessionMessage(
                    response=agent_pb.SessionResponse(
                        request_id=req.request_id, error=NO_ACTIVE_SESSION_ERROR
                    )
                )
            )
            return

        if req.HasField("ping"):
            resp = agent_pb.AgentSessionMessage(
                response=agent_pb.SessionResponse(
                    request_id=req.request_id,
                    pong=agent_pb.SessionResponse.Pong(),
                )
            )
            await self._transport.send_message(resp)

        elif req.HasField("get_chat_history"):
            items = [encode_chat_item(item) for item in session.history.items]
            resp = agent_pb.AgentSessionMessage(
                response=agent_pb.SessionResponse(
                    request_id=req.request_id,
                    get_chat_history=agent_pb.SessionResponse.GetChatHistoryResponse(
                        items=items,
                    ),
                )
            )
            await self._transport.send_message(resp)

        elif req.HasField("get_agent_info"):
            agent = session.current_agent
            items = [encode_chat_item(item) for item in agent.chat_ctx.items]
            # collapse modality variants for the report; audio-first matches the
            # update_instructions default for voice sessions
            agent_instructions = (
                agent.instructions.render(modality="audio")
                if isinstance(agent.instructions, Instructions)
                else agent.instructions
            )
            resp = agent_pb.AgentSessionMessage(
                response=agent_pb.SessionResponse(
                    request_id=req.request_id,
                    get_agent_info=agent_pb.SessionResponse.GetAgentInfoResponse(
                        id=agent.id,
                        instructions=agent_instructions,
                        tools=_tool_names(agent.tools),
                        chat_ctx=items,
                    ),
                )
            )
            await self._transport.send_message(resp)

        elif req.HasField("run_input"):
            items_list: list[agent_pb.ChatContext.ChatItem] = []
            error: str | None = None
            text = req.run_input.text
            if not text:
                error = "empty run_input text"
            else:
                try:
                    await session.interrupt(force=True)
                except RuntimeError:
                    pass

                try:
                    result: RunResult[None] = session.run(user_input=text)
                    await result
                    # an empty list is a turn the agent chose to stay silent on, not a
                    # failure: a tool may have told it to say nothing (a close-the-call
                    # tool that already delivered its goodbye is the common case). Report
                    # the silence and let the caller decide what it means.
                    items_list = [encode_chat_item(ev.item) for ev in result.events]
                except Exception as e:
                    error = str(e)

            resp = agent_pb.AgentSessionMessage(
                response=agent_pb.SessionResponse(
                    request_id=req.request_id,
                    error=error,
                    run_input=agent_pb.SessionResponse.RunInputResponse(
                        items=items_list,
                    ),
                )
            )
            # queued behind the session's events, so a client hears session_closed before
            # the run that the close cut short fails
            with contextlib.suppress(utils.aio.ChanClosed):
                self._event_ch.send_nowait(resp)

        elif req.HasField("get_session_state"):
            agent = session.current_agent
            created_at = Timestamp()
            started_at = session._started_at or time.time()
            created_at.FromNanoseconds(int(started_at * 1e9))

            resp = agent_pb.AgentSessionMessage(
                response=agent_pb.SessionResponse(
                    request_id=req.request_id,
                    get_session_state=agent_pb.SessionResponse.GetSessionStateResponse(
                        agent_state=_AGENT_STATE_MAP.get(
                            session.agent_state,
                            agent_pb.AS_IDLE,
                        ),
                        user_state=_USER_STATE_MAP.get(
                            session.user_state,
                            agent_pb.US_LISTENING,
                        ),
                        agent_id=agent.id,
                        options=_serialize_options(session.options),
                        created_at=created_at,
                    ),
                )
            )
            await self._transport.send_message(resp)

        elif req.HasField("get_rtc_stats"):
            from google.protobuf.struct_pb2 import Struct

            rtc_stats = (
                await session._room_io.room.get_rtc_stats()
                if session._room_io is not None
                else None
            )
            publisher_stats: list[Struct] = []
            subscriber_stats: list[Struct] = []
            if rtc_stats:
                from google.protobuf.json_format import MessageToDict

                for s in rtc_stats.publisher_stats:
                    d = MessageToDict(s)
                    st = Struct()
                    st.update(d)
                    publisher_stats.append(st)
                for s in rtc_stats.subscriber_stats:
                    d = MessageToDict(s)
                    st = Struct()
                    st.update(d)
                    subscriber_stats.append(st)

            resp = agent_pb.AgentSessionMessage(
                response=agent_pb.SessionResponse(
                    request_id=req.request_id,
                    get_rtc_stats=agent_pb.SessionResponse.GetRTCStatsResponse(
                        publisher_stats=publisher_stats,
                        subscriber_stats=subscriber_stats,
                    ),
                )
            )
            await self._transport.send_message(resp)

        elif req.HasField("get_session_usage"):
            created_at = Timestamp()
            created_at.FromNanoseconds(int(time.time() * 1e9))

            resp = agent_pb.AgentSessionMessage(
                response=agent_pb.SessionResponse(
                    request_id=req.request_id,
                    get_session_usage=agent_pb.SessionResponse.GetSessionUsageResponse(
                        usage=encode_session_usage(session.usage),
                        created_at=created_at,
                    ),
                )
            )
            await self._transport.send_message(resp)

        elif req.HasField("get_framework_info"):
            resp = agent_pb.AgentSessionMessage(
                response=agent_pb.SessionResponse(
                    request_id=req.request_id,
                    get_framework_info=agent_pb.SessionResponse.GetFrameworkInfoResponse(
                        sdk="python",
                        sdk_version=__version__,
                    ),
                )
            )
            await self._transport.send_message(resp)

        elif req.HasField("update_io"):
            # Honor the remote control's mute/unmute toggles for audio /
            # video / transcription. Only fields actually set in the proto
            # are applied (presence-tracked booleans), so the client can
            # send a partial update without clobbering the other channels.
            io = req.update_io
            input_io = session.input
            output_io = session.output
            if io.HasField("input"):
                if io.input.HasField("audio_enabled"):
                    input_io.set_audio_enabled(io.input.audio_enabled)
                if io.input.HasField("video_enabled"):
                    input_io.set_video_enabled(io.input.video_enabled)
            if io.HasField("output"):
                if io.output.HasField("audio_enabled"):
                    output_io.set_audio_enabled(io.output.audio_enabled)
                if io.output.HasField("video_enabled"):
                    output_io.set_video_enabled(io.output.video_enabled)
                if io.output.HasField("transcription_enabled"):
                    output_io.set_transcription_enabled(io.output.transcription_enabled)
            resp = agent_pb.AgentSessionMessage(
                response=agent_pb.SessionResponse(
                    request_id=req.request_id,
                    update_io=agent_pb.SessionResponse.UpdateIOResponse(),
                )
            )
            await self._transport.send_message(resp)

    async def wait_for_simulation_finalized(self) -> None:
        await self._simulation_finalized.wait()

    async def _finalize_simulation(self, req: agent_pb.SessionRequest) -> None:
        # The simulator's verdict is passed in so on_simulation_end can read it
        # (ctx.simulator_verdict); the agent records its OWN verdict via
        # ctx.success()/fail(). Both are reported; this is not an override.
        user_verdict: (
            agent_pb.SessionResponse.FinalizeSimulationResponse.SimulationVerdict | None
        ) = None  # noqa: E501
        sim_error: str | None = None
        try:
            from livekit.protocol import agent_simulation as sim_pb

            from ..job import get_job_context
            from ..simulation import SimulationVerdict

            jc = get_job_context(required=False)
            sim_ctx = jc.simulation_context() if jc is not None else None
            if sim_ctx is not None:
                sim_ctx._begin_finalize(
                    simulator_verdict=SimulationVerdict(
                        success=req.finalize_simulation.provisional_success,
                        reason=req.finalize_simulation.provisional_reason,
                    ),
                    run=sim_pb.SimulationRun(id=sim_ctx._dispatch.simulation_run_id),
                )
                fnc = jc._simulation_end_fnc if jc is not None else None
                if fnc is not None:
                    cb_res = fnc(sim_ctx)
                    if asyncio.iscoroutine(cb_res):
                        await cb_res
                if (uv := sim_ctx.user_verdict) is not None:
                    user_verdict = (
                        agent_pb.SessionResponse.FinalizeSimulationResponse.SimulationVerdict(
                            success=uv.success, reason=uv.reason
                        )
                    )
        except Exception as e:
            sim_error = str(e)
            logger.exception("error while executing the on_simulation_end callback")

        resp = agent_pb.AgentSessionMessage(
            response=agent_pb.SessionResponse(
                request_id=req.request_id,
                error=sim_error,
                finalize_simulation=agent_pb.SessionResponse.FinalizeSimulationResponse(
                    user_verdict=user_verdict,
                ),
            )
        )
        try:
            await self._transport.send_message(resp)
        finally:
            # the simulator has had its one answer, delivered or not; the job's shutdown
            # must not keep waiting for one
            self._simulation_finalized.set()


RemoteSessionEventTypes = Literal[
    "agent_state_changed",
    "user_state_changed",
    "conversation_item_added",
    "user_input_transcribed",
    "function_tools_executed",
    "tool_execution_updated",
    "session_usage_updated",
    "agent_false_interruption",
    "error",
    "session_closed",
]


class RemoteSession(rtc.EventEmitter[RemoteSessionEventTypes]):
    def __init__(self, transport: SessionTransport) -> None:
        super().__init__()
        self._transport = transport
        self._started = False
        self._pending_requests: dict[str, asyncio.Future[agent_pb.SessionResponse]] = {}
        self._recv_task: asyncio.Task[None] | None = None

    @classmethod
    def from_room(cls, room: rtc.Room, agent_identity: str) -> RemoteSession:
        transport = RoomSessionTransport(room, agent_identity)
        return cls(transport)

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        await self._transport.start()
        self._recv_task = asyncio.create_task(self._recv_loop())

    async def aclose(self) -> None:
        if not self._started:
            return
        self._started = False

        for future in self._pending_requests.values():
            future.cancel()
        self._pending_requests.clear()

        if self._recv_task:
            await utils.aio.cancel_and_wait(self._recv_task)

        await self._transport.close()

    async def _recv_loop(self) -> None:
        try:
            async for msg in self._transport:
                if msg.HasField("response"):
                    self._dispatch_response(msg.response)
                elif msg.HasField("event"):
                    event_field = msg.event.WhichOneof("event")
                    if event_field:
                        self.emit(event_field, msg.event)
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.warning("error processing session message", exc_info=True)
        finally:
            for future in self._pending_requests.values():
                if not future.done():
                    future.set_exception(RuntimeError("remote session transport closed"))
            self._pending_requests.clear()

    def _dispatch_response(self, response: agent_pb.SessionResponse) -> None:
        future = self._pending_requests.pop(response.request_id, None)
        if future and not future.done():
            future.set_result(response)

    async def _send_request(
        self,
        request: agent_pb.SessionRequest,
        timeout: float = 60.0,
    ) -> agent_pb.SessionResponse:
        if self._recv_task is None:
            raise RuntimeError("remote session not started")
        if self._recv_task.done():
            raise RuntimeError("remote session transport closed")

        req_type = request.WhichOneof("request")
        future: asyncio.Future[agent_pb.SessionResponse] = asyncio.Future()
        self._pending_requests[request.request_id] = future

        try:
            msg = agent_pb.AgentSessionMessage(request=request)
            await self._transport.send_message(msg)
            resp = await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning(
                "remote session request timed out",
                extra={"request_id": request.request_id, "type": req_type, "timeout": timeout},
            )
            raise
        finally:
            self._pending_requests.pop(request.request_id, None)
            if future.done() and not future.cancelled():
                future.exception()

        if resp.error:
            raise RuntimeError(f"session request {req_type} failed: {resp.error}")

        return resp

    async def wait_for_ready(self, timeout: float = 5.0, retry_interval: float = 0.5) -> None:
        deadline = asyncio.get_event_loop().time() + timeout
        # a transport that never came up is the useful answer; a bare timeout
        # would say only that no pong arrived
        send_error: Exception | None = None
        while True:
            remaining = deadline - asyncio.get_event_loop().time()
            if remaining <= 0:
                if send_error is not None:
                    raise send_error
                raise TimeoutError("wait_for_ready timed out")
            req = agent_pb.SessionRequest(
                request_id=utils.shortuuid("req_"),
                ping=agent_pb.SessionRequest.Ping(),
            )
            try:
                await self._send_request(req, timeout=min(retry_interval, remaining))
                return
            except (TimeoutError, asyncio.TimeoutError):
                if asyncio.get_event_loop().time() >= deadline:
                    raise TimeoutError("wait_for_ready timed out") from None
            except Exception as e:
                if self._recv_task is None or self._recv_task.done():
                    raise
                # the transport reports that it is not up yet instead of dropping
                # the ping, and that state is exactly what this call polls
                # through. The request timeout paced the retries before; pace
                # them here, since the failure is now immediate.
                send_error = e
                if asyncio.get_event_loop().time() >= deadline:
                    raise
                await asyncio.sleep(
                    min(retry_interval, max(0.0, deadline - asyncio.get_event_loop().time()))
                )

    async def get_chat_history(self) -> agent_pb.SessionResponse.GetChatHistoryResponse:
        req = agent_pb.SessionRequest(
            request_id=utils.shortuuid("req_"),
            get_chat_history=agent_pb.SessionRequest.GetChatHistory(),
        )
        resp = await self._send_request(req)
        return resp.get_chat_history

    async def get_agent_info(self) -> agent_pb.SessionResponse.GetAgentInfoResponse:
        req = agent_pb.SessionRequest(
            request_id=utils.shortuuid("req_"),
            get_agent_info=agent_pb.SessionRequest.GetAgentInfo(),
        )
        resp = await self._send_request(req)
        return resp.get_agent_info

    async def get_framework_info(self) -> agent_pb.SessionResponse.GetFrameworkInfoResponse:
        req = agent_pb.SessionRequest(
            request_id=utils.shortuuid("req_"),
            get_framework_info=agent_pb.SessionRequest.GetFrameworkInfo(),
        )
        resp = await self._send_request(req)
        return resp.get_framework_info

    async def get_session_state(self) -> agent_pb.SessionResponse.GetSessionStateResponse:
        req = agent_pb.SessionRequest(
            request_id=utils.shortuuid("req_"),
            get_session_state=agent_pb.SessionRequest.GetSessionState(),
        )
        resp = await self._send_request(req)
        return resp.get_session_state

    async def run(
        self, text: str, timeout: float = 60.0
    ) -> agent_pb.SessionResponse.RunInputResponse:
        req = agent_pb.SessionRequest(
            request_id=utils.shortuuid("req_"),
            run_input=agent_pb.SessionRequest.RunInput(text=text),
        )
        resp = await self._send_request(req, timeout=timeout)
        return resp.run_input

    async def update_io(
        self,
        *,
        input_audio_enabled: bool | None = None,
        input_video_enabled: bool | None = None,
        output_audio_enabled: bool | None = None,
        output_video_enabled: bool | None = None,
        output_transcription_enabled: bool | None = None,
        timeout: float = 60.0,
    ) -> agent_pb.SessionResponse.UpdateIOResponse:
        """Toggle the agent's I/O channels remotely.

        Only the channels passed (non-None) are applied; the rest are left
        untouched. Simulators use this to disable the agent's audio I/O instead
        of relying on a room attribute.
        """
        update = agent_pb.SessionRequest.UpdateIO()
        if input_audio_enabled is not None:
            update.input.audio_enabled = input_audio_enabled
        if input_video_enabled is not None:
            update.input.video_enabled = input_video_enabled
        if output_audio_enabled is not None:
            update.output.audio_enabled = output_audio_enabled
        if output_video_enabled is not None:
            update.output.video_enabled = output_video_enabled
        if output_transcription_enabled is not None:
            update.output.transcription_enabled = output_transcription_enabled

        req = agent_pb.SessionRequest(
            request_id=utils.shortuuid("req_"),
            update_io=update,
        )
        resp = await self._send_request(req, timeout=timeout)
        return resp.update_io

    async def finalize_simulation(
        self,
        *,
        provisional_success: bool,
        provisional_reason: str = "",
        timeout: float = 60.0,
    ) -> agent_pb.SessionResponse.FinalizeSimulationResponse:
        """Hand the agent under test the simulator's provisional verdict and return the
        agent's own verdict from its on_simulation_end callback. The response's
        ``user_verdict`` is unset when the agent has no handler (or times out) or sets
        no verdict of its own; both verdicts are reported, neither overrides the other."""
        req = agent_pb.SessionRequest(
            request_id=utils.shortuuid("req_"),
            finalize_simulation=agent_pb.SessionRequest.FinalizeSimulation(
                provisional_success=provisional_success,
                provisional_reason=provisional_reason,
            ),
        )
        resp = await self._send_request(req, timeout=timeout)
        return resp.finalize_simulation
