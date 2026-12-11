from __future__ import annotations

import asyncio
import json
import math
import time
import weakref
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, dataclass
from typing import Any

from livekit import rtc

from ... import utils
from ...log import logger
from ...types import NOT_GIVEN, NotGivenOr
from ..io import AudioOutput, AudioOutputCapabilities, PlaybackFinishedEvent, _CaptureCancelledEvent
from ._types import AudioReceiver, AudioSegmentEnd

RPC_CLEAR_BUFFER = "lk.clear_buffer"
RPC_PLAYBACK_FINISHED = "lk.playback_finished"
RPC_PLAYBACK_STARTED = "lk.playback_started"
AUDIO_STREAM_TOPIC = "lk.audio_stream"

# Fallback for the last segment: with no chunk or trailer for this long, assume the
# trailer was lost and end the segment. Generous — audio is pushed faster than realtime.
STREAM_IDLE_TIMEOUT = 10.0


@dataclass
class _PlaybackStartedEvent:
    pass


class DataStreamAudioOutput(AudioOutput):
    """
    AudioOutput implementation that streams audio to a remote avatar worker using LiveKit DataStream.
    """  # noqa: E501

    _playback_finished_handlers: dict[
        tuple[object, str], Callable[[rtc.RpcInvocationData], str]
    ] = {}
    _playback_started_handlers: dict[
        tuple[object, str], Callable[[rtc.RpcInvocationData], str]
    ] = {}
    _playback_finished_rpc_handlers: dict[object, Callable[[rtc.RpcInvocationData], str]] = {}
    _playback_started_rpc_handlers: dict[object, Callable[[rtc.RpcInvocationData], str]] = {}
    _owner_release_hooks: dict[object, Callable[[rtc.ConnectionState.ValueType], None]] = {}

    def __init__(
        self,
        room: rtc.Room,
        *,
        destination_identity: str,
        sample_rate: int | None = None,
        wait_remote_track: rtc.TrackKind.ValueType | None = None,
        clear_buffer_timeout: float | None = 2.0,
        wait_playback_start: bool = False,
    ):
        super().__init__(
            label="DataStreamIO",
            next_in_chain=None,
            sample_rate=sample_rate,
            capabilities=AudioOutputCapabilities(pause=False),
        )
        self._room = room
        self._destination_identity = destination_identity
        self._wait_remote_track = wait_remote_track
        self._wait_playback_start = wait_playback_start
        self._stream_writer: rtc.ByteStreamWriter | None = None
        self._pushed_duration: float = 0.0
        self._tasks: set[asyncio.Task[Any]] = set()
        self._capturing = False
        # the avatar left mid-segment; finish it at flush(), once every wrapper counted it
        self._finish_on_flush = False

        self._started = False
        self._playback_owner: object | None = None
        self._lock = asyncio.Lock()
        self._start_atask: asyncio.Task | None = None

        # a playback finished event is expected after the clear buffer rpc is performed
        # if not received after the timeout, we still mark the playout is done to avoid deadlock
        self._clear_buffer_timeout = clear_buffer_timeout
        # Also includes completion of captures canceled behind the clear.
        self._clear_buffer_atask: asyncio.Task[None] | None = None

        def _on_room_connected(fut: asyncio.Future[None]) -> None:
            if not self._start_atask and not fut.cancelled() and not fut.exception():
                # register the rpc method right after the room is connected
                self._register_playback_finished_rpc(
                    self._room,
                    caller_identity=self._destination_identity,
                    handler=self._handle_playback_finished,
                )
                if self._wait_playback_start:
                    self._register_playback_started_rpc(
                        self._room,
                        caller_identity=self._destination_identity,
                        handler=self._handle_playback_started,
                    )
                self._playback_owner = self._handler_owner(self._room.local_participant)
                self._start_atask = asyncio.create_task(self._start_task())

        self._room_connected_fut = asyncio.Future[None]()
        self._room_connected_fut.add_done_callback(_on_room_connected)

        self._room.on("connection_state_changed", self._handle_connection_state_changed)
        self._room.on("participant_disconnected", self._handle_participant_disconnected)
        if self._room.isconnected():
            self._room_connected_fut.set_result(None)

    @utils.log_exceptions(logger=logger)
    async def _start_task(self) -> None:
        async with self._lock:
            if self._started:
                return

            await self._room_connected_fut

            self._register_playback_finished_rpc(
                self._room,
                caller_identity=self._destination_identity,
                handler=self._handle_playback_finished,
            )
            if self._wait_playback_start:
                self._register_playback_started_rpc(
                    self._room,
                    caller_identity=self._destination_identity,
                    handler=self._handle_playback_started,
                )
            self._playback_owner = self._handler_owner(self._room.local_participant)
            logger.debug(
                "waiting for the remote participant",
                extra={"identity": self._destination_identity},
            )
            await utils.wait_for_participant(room=self._room, identity=self._destination_identity)
            if self._wait_remote_track:
                logger.debug(
                    "waiting for the remote track",
                    extra={
                        "identity": self._destination_identity,
                        "kind": rtc.TrackKind.Name(self._wait_remote_track),
                    },
                )
                await utils.wait_for_track_publication(
                    room=self._room,
                    identity=self._destination_identity,
                    kind=self._wait_remote_track,
                )
            logger.debug("remote participant ready", extra={"identity": self._destination_identity})

            self._started = True

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        """Capture and stream audio frame to remote worker"""
        # TODO(theomonnom): this class should be encapsuled somewhere else
        # to allow for a clean close
        if self._start_atask is None:
            self._start_atask = asyncio.create_task(self._start_task())

        # TODO(theomonnom): what to do if start takes a while?
        # we want to avoid OOM & outdated speech?
        await asyncio.shield(self._start_atask)

        # Callers must serialize capture calls, including awaiting their cancellation.
        # Finish the interrupted playback before newer audio can be queued.
        while self._clear_buffer_atask is not None and not self._clear_buffer_atask.done():
            try:
                await asyncio.shield(self._clear_buffer_atask)
            except asyncio.CancelledError:
                task = asyncio.create_task(self._finish_cancelled_capture(self._clear_buffer_atask))
                self._clear_buffer_atask = task
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
                raise

        await super().capture_frame(frame)
        self._capturing = True

        if not self._stream_writer:
            self._stream_writer = await self._room.local_participant.stream_bytes(
                name=utils.shortuuid("AUDIO_"),
                topic=AUDIO_STREAM_TOPIC,
                destination_identities=[self._destination_identity],
                attributes={
                    "sample_rate": str(frame.sample_rate),
                    "num_channels": str(frame.num_channels),
                },
            )
            self._pushed_duration = 0.0
            if not self._wait_playback_start:
                # approximate the playback_started time; the frame isn't actually playing yet,
                # used when the remote avatar doesn't send lk.playback_started notifications
                self.on_playback_started(created_at=time.time())

        await self._stream_writer.write(bytes(frame.data))
        self._pushed_duration += frame.duration

    async def _finish_cancelled_capture(self, clear_task: asyncio.Task[None]) -> None:
        """Finish the zero-audio segment reserved by wrappers for a canceled capture."""
        await asyncio.shield(clear_task)
        self._dispatch_playback_finished(
            _CaptureCancelledEvent(playback_position=0, interrupted=True)
        )

    async def _aclose_writer(self, writer: rtc.ByteStreamWriter) -> None:
        """Close an avatar audio stream and log failures without propagating them."""
        try:
            await writer.aclose()
        except Exception as e:
            if self._room.isconnected():
                logger.warning("failed to close the avatar audio stream", exc_info=e)
            else:
                logger.debug("failed to close the avatar audio stream", exc_info=e)

    def flush(self) -> None:
        """Mark end of current audio segment"""
        self._end_segment()
        if self._stream_writer is None or not self._started:
            return

        # close the stream marking the end of the segment
        task = asyncio.create_task(self._aclose_writer(self._stream_writer))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

        self._stream_writer = None

    def _end_segment(self) -> None:
        """``flush()`` without closing the stream, for subclasses that close it themselves."""
        super().flush()
        self._capturing = False
        avatar_gone = self._destination_identity not in self._room.remote_participants
        if self._pending_playback_count and (self._finish_on_flush or avatar_gone):
            # on the next iteration, once the wrappers have finished their own flush()
            asyncio.get_running_loop().call_soon(
                self._finish_segments, self.captured_playout_segments, self._pushed_duration
            )
        self._finish_on_flush = False

    def _finish_segments(self, segments: int, playback_position: float) -> None:
        """Finish the pending segments up to ``segments``, as the avatar can't report them."""
        for _ in range(self._pending_playback_count - (self.captured_playout_segments - segments)):
            self.on_playback_finished(playback_position=playback_position, interrupted=True)

    def clear_buffer(self) -> None:
        if not self._started or not self._pending_playback_count:
            return
        if self._clear_buffer_atask is not None and not self._clear_buffer_atask.done():
            return

        task = asyncio.create_task(
            self._clear_buffer_task(self._pushed_duration, self.captured_playout_segments)
        )
        # With no fallback, later captures must not wait for remote completion.
        if self._clear_buffer_timeout is not None:
            self._clear_buffer_atask = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def resume(self) -> None:
        super().resume()

    def pause(self) -> None:
        super().pause()
        logger.warning(
            "pause is not supported by DataStreamAudioOutput, "
            "disable `AgentSession.resume_false_interruption` if you are using an avatar plugin"
        )

    async def _clear_buffer_task(self, pushed_duration: float, captured_segments: int) -> None:
        timeout = self._clear_buffer_timeout
        try:
            await self._room.local_participant.perform_rpc(
                destination_identity=self._destination_identity,
                method=RPC_CLEAR_BUFFER,
                payload="",
            )
        except Exception as e:
            logger.error("failed to perform clear buffer rpc", exc_info=e)
            timeout = 0  # mark playout done immediately if clear buffer rpc fails

        if timeout is None or not self._pending_playback_count:
            return

        try:
            await asyncio.wait_for(self.wait_for_playout(), timeout)
        except asyncio.TimeoutError:
            logger.warning(
                "didn't receive playback finished event after clear buffer, marking playout as done arbitrarily"
            )
            finished_segments = self.captured_playout_segments - self._pending_playback_count
            for _ in range(captured_segments - finished_segments):
                self.on_playback_finished(playback_position=pushed_duration, interrupted=True)

    def _handle_playback_finished(self, data: rtc.RpcInvocationData) -> str:
        if data.caller_identity != self._destination_identity:
            logger.warning(
                "playback finished event received from unexpected participant",
                extra={
                    "caller_identity": data.caller_identity,
                    "expected_identity": self._destination_identity,
                },
            )
            return "reject"

        logger.info(
            "playback finished event received",
            extra={"caller_identity": data.caller_identity},
        )

        event = PlaybackFinishedEvent(**json.loads(data.payload))
        self.on_playback_finished(
            playback_position=event.playback_position,
            interrupted=event.interrupted,
        )
        return "ok"

    def _handle_playback_started(self, data: rtc.RpcInvocationData) -> str:
        if data.caller_identity != self._destination_identity:
            logger.warning(
                "playback started event received from unexpected participant",
                extra={
                    "caller_identity": data.caller_identity,
                    "expected_identity": self._destination_identity,
                },
            )
            return "reject"

        self.on_playback_started(created_at=time.time())
        return "ok"

    def _handle_connection_state_changed(self, state: rtc.ConnectionState) -> None:
        if self._room.isconnected() and not self._room_connected_fut.done():
            self._room_connected_fut.set_result(None)

    def _handle_participant_disconnected(self, participant: rtc.RemoteParticipant) -> None:
        if (
            participant.identity != self._destination_identity
            or not self._pending_playback_count
            # a rejoined session already replaced it
            or participant.identity in self._room.remote_participants
        ):
            return

        logger.warning(
            "avatar left with audio pending, marking playout as done",
            extra={"identity": self._destination_identity},
        )
        self._finish_on_flush = self._capturing
        while self._pending_playback_count > int(self._capturing):
            self.on_playback_finished(playback_position=self._pushed_duration, interrupted=True)

    @staticmethod
    def _handler_owner(participant: object) -> object:
        try:
            hash(participant)
        except TypeError:
            return id(participant)
        return participant

    @classmethod
    def _register_playback_finished_rpc(
        cls,
        room: rtc.Room,
        *,
        caller_identity: str,
        handler: Callable[[rtc.RpcInvocationData], str],
    ) -> None:
        owner = cls._handler_owner(room.local_participant)
        cls._watch_owner_release(room, owner)
        cls._playback_finished_handlers[(owner, caller_identity)] = handler
        rpc_handler = cls._playback_finished_rpc_handlers.get(owner)
        if rpc_handler is None:

            def rpc_handler(data: rtc.RpcInvocationData, owner: object = owner) -> str:
                if found := cls._playback_finished_handlers.get((owner, data.caller_identity)):
                    return found(data)
                logger.warning(
                    "playback finished event received from unexpected participant",
                    extra={
                        "caller_identity": data.caller_identity,
                        "expected_identities": [
                            identity
                            for registered_owner, identity in cls._playback_finished_handlers
                            if registered_owner == owner
                        ],
                    },
                )
                return "reject"

            cls._playback_finished_rpc_handlers[owner] = rpc_handler

        if room.local_participant._rpc_handlers.get(RPC_PLAYBACK_FINISHED) == rpc_handler:
            return

        room.local_participant.register_rpc_method(RPC_PLAYBACK_FINISHED, rpc_handler)

    @classmethod
    def _register_playback_started_rpc(
        cls,
        room: rtc.Room,
        *,
        caller_identity: str,
        handler: Callable[[rtc.RpcInvocationData], str],
    ) -> None:
        owner = cls._handler_owner(room.local_participant)
        cls._watch_owner_release(room, owner)
        cls._playback_started_handlers[(owner, caller_identity)] = handler
        rpc_handler = cls._playback_started_rpc_handlers.get(owner)
        if rpc_handler is None:

            def rpc_handler(data: rtc.RpcInvocationData, owner: object = owner) -> str:
                if found := cls._playback_started_handlers.get((owner, data.caller_identity)):
                    return found(data)
                logger.warning(
                    "playback started event received from unexpected participant",
                    extra={
                        "caller_identity": data.caller_identity,
                        "expected_identities": [
                            identity
                            for registered_owner, identity in cls._playback_started_handlers
                            if registered_owner == owner
                        ],
                    },
                )
                return "reject"

            cls._playback_started_rpc_handlers[owner] = rpc_handler

        if room.local_participant._rpc_handlers.get(RPC_PLAYBACK_STARTED) == rpc_handler:
            return

        room.local_participant.register_rpc_method(RPC_PLAYBACK_STARTED, rpc_handler)

    @classmethod
    def _release_owner(cls, owner: object) -> None:
        for key in [key for key in cls._playback_finished_handlers if key[0] == owner]:
            cls._playback_finished_handlers.pop(key, None)
        for key in [key for key in cls._playback_started_handlers if key[0] == owner]:
            cls._playback_started_handlers.pop(key, None)
        cls._playback_finished_rpc_handlers.pop(owner, None)
        cls._playback_started_rpc_handlers.pop(owner, None)

    @classmethod
    def _watch_owner_release(cls, room: rtc.Room, owner: object) -> None:
        if owner in cls._owner_release_hooks:
            return
        room_ref = weakref.ref(room)

        def _on_state(state: rtc.ConnectionState.ValueType) -> None:
            if state != rtc.ConnectionState.CONN_DISCONNECTED:
                return
            cls._release_owner(owner)
            current = room_ref()
            if current is not None:
                current.off("connection_state_changed", _on_state)
            cls._owner_release_hooks.pop(owner, None)

        cls._owner_release_hooks[owner] = _on_state
        room.on("connection_state_changed", _on_state)

    async def aclose(self) -> None:
        owner = self._playback_owner
        if owner is None:
            return
        finished_key = (owner, self._destination_identity)
        if self._playback_finished_handlers.get(finished_key) == self._handle_playback_finished:
            self._playback_finished_handlers.pop(finished_key, None)
        started_key = (owner, self._destination_identity)
        if self._playback_started_handlers.get(started_key) == self._handle_playback_started:
            self._playback_started_handlers.pop(started_key, None)
        if self._room.isconnected():
            if not any(
                registered_owner == owner
                for registered_owner, _ in self._playback_finished_handlers
            ):
                self._playback_finished_rpc_handlers.pop(owner, None)
                self._room.local_participant.unregister_rpc_method(RPC_PLAYBACK_FINISHED)
            if not any(
                registered_owner == owner for registered_owner, _ in self._playback_started_handlers
            ):
                self._playback_started_rpc_handlers.pop(owner, None)
                self._room.local_participant.unregister_rpc_method(RPC_PLAYBACK_STARTED)
        self._playback_owner = None


class DataStreamAudioReceiver(AudioReceiver):
    """
    Audio receiver that receives streamed audio from a sender participant using LiveKit DataStream.
    If the sender_identity is provided, subscribe to the specified participant. If not provided,
    subscribe to the first agent participant in the room.
    """

    def __init__(
        self,
        room: rtc.Room,
        *,
        sender_identity: str | None = None,
        frame_size_ms: NotGivenOr[int] = NOT_GIVEN,
        rpc_max_retries: int = 3,
    ):
        super().__init__()
        self._room = room
        self._sender_identity = sender_identity
        self._remote_participant: rtc.RemoteParticipant | None = None
        self._frame_size_ms = frame_size_ms or 100

        self._stream_readers: list[rtc.ByteStreamReader] = []
        self._stream_reader_changed: asyncio.Event = asyncio.Event()
        self._data_ch = utils.aio.Chan[rtc.AudioFrame | AudioSegmentEnd]()

        self._current_reader: rtc.ByteStreamReader | None = None
        self._current_reader_cleared: bool = False
        # Set when the current reader's trailer no longer matters: a new stream header
        # arrived with a reader still open (the sender never overlaps streams, so the
        # trailer was lost — the "avatar stops receiving audio" wedge), or clear_buffer
        # discarded the segment. Ends the reader instead of blocking forever.
        self._current_reader_superseded: asyncio.Event = asyncio.Event()

        self._rpc_send_ch = utils.aio.Chan[PlaybackFinishedEvent | _PlaybackStartedEvent]()
        self._rpc_max_retries = rpc_max_retries

        self._main_atask: asyncio.Task | None = None
        self._exception: Exception | None = None
        self._closing: bool = False
        self._registered: bool = False

    async def start(self) -> None:
        # wait for the target participant or first agent participant to join
        self._remote_participant = await utils.wait_for_participant(
            room=self._room,
            identity=self._sender_identity,
            kind=rtc.ParticipantKind.PARTICIPANT_KIND_AGENT if not self._sender_identity else None,
        )

        def _handle_clear_buffer(data: rtc.RpcInvocationData) -> str:
            assert self._remote_participant is not None
            if data.caller_identity != self._remote_participant.identity:
                logger.warning(
                    "clear buffer event received from unexpected participant",
                    extra={
                        "caller_identity": data.caller_identity,
                        "expected_identity": self._remote_participant.identity,
                    },
                )
                return "reject"

            if self._current_reader:
                self._current_reader_cleared = True
                # post-clear data is discarded, so don't wait for a trailer that may be lost
                self._current_reader_superseded.set()

            # clear the audio internal buffer
            while not self._data_ch.empty():
                self._data_ch.recv_nowait()

            self.emit("clear_buffer")
            return "ok"

        def _handle_stream_received(
            reader: rtc.ByteStreamReader, remote_participant_id: str
        ) -> None:
            if (
                not self._remote_participant
                or remote_participant_id != self._remote_participant.identity
            ):
                return

            self._stream_readers.append(reader)
            if self._current_reader is not None:
                # new segment started → the open reader's trailer is not coming
                self._current_reader_superseded.set()
            self._stream_reader_changed.set()

        # The stream topic permits one receiver per room. Claim it before the RPC.
        self._room.register_byte_stream_handler(AUDIO_STREAM_TOPIC, _handle_stream_received)
        try:
            self._room.local_participant.register_rpc_method(RPC_CLEAR_BUFFER, _handle_clear_buffer)
        except Exception:
            self._room.unregister_byte_stream_handler(AUDIO_STREAM_TOPIC)
            raise
        self._registered = True
        self._main_atask = asyncio.create_task(self._main_task())

    def notify_playback_finished(self, playback_position: float, interrupted: bool) -> None:
        self._rpc_send_ch.send_nowait(
            PlaybackFinishedEvent(playback_position=playback_position, interrupted=interrupted)
        )

    def notify_playback_started(self) -> None:
        self._rpc_send_ch.send_nowait(_PlaybackStartedEvent())

    async def _main_task(self) -> None:
        tasks = [
            asyncio.create_task(self._recv_task()),
            asyncio.create_task(self._send_task()),
        ]
        try:
            await asyncio.gather(*tasks)
        except Exception as error:
            self._exception = error
        finally:
            self._rpc_send_ch.close()
            self._data_ch.close()
            await utils.aio.cancel_and_wait(*tasks)

    @utils.log_exceptions(logger=logger)
    async def _send_task(self) -> None:
        async for event in self._rpc_send_ch:
            assert self._remote_participant is not None

            if isinstance(event, PlaybackFinishedEvent):
                method = RPC_PLAYBACK_FINISHED
                payload = json.dumps(asdict(event))
            else:
                method = RPC_PLAYBACK_STARTED
                payload = ""

            retry_count = 0  # TODO: use retry logic in rust
            while retry_count < self._rpc_max_retries:
                logger.debug("sending avatar playback notification", extra={"rpc_method": method})
                try:
                    await self._room.local_participant.perform_rpc(
                        destination_identity=self._remote_participant.identity,
                        method=method,
                        payload=payload,
                    )
                    break
                except rtc.RpcError as e:
                    if e.code == rtc.RpcError.ErrorCode.UNSUPPORTED_METHOD:
                        # remote participant didn't register this method; skip retry
                        if method == RPC_PLAYBACK_STARTED:
                            logger.error(
                                "remote participant didn't register lk.playback_started RPC"
                            )
                            break

                    if retry_count == self._rpc_max_retries - 1:
                        raise
                    retry_count += 1
                    logger.warning(
                        "failed to send avatar playback notification; retrying",
                        extra={
                            "rpc_method": method,
                            "attempt": retry_count,
                            "max_attempts": self._rpc_max_retries,
                        },
                        exc_info=e,
                    )
                    await asyncio.sleep(0.1)

    @utils.log_exceptions(logger=logger)
    async def _recv_task(self) -> None:
        while not self._data_ch.closed:
            await self._stream_reader_changed.wait()

            while self._stream_readers:
                self._current_reader = self._stream_readers.pop(0)
                self._current_reader_superseded.clear()

                if (
                    not (attrs := self._current_reader.info.attributes)
                    or "sample_rate" not in attrs
                    or "num_channels" not in attrs
                ):
                    raise ValueError("sample_rate or num_channels not found in byte stream")

                sample_rate = int(attrs["sample_rate"])
                num_channels = int(attrs["num_channels"])
                bstream = utils.audio.AudioByteStream(
                    sample_rate=sample_rate,
                    num_channels=num_channels,
                    samples_per_channel=int(math.ceil(sample_rate * self._frame_size_ms / 1000)),
                )

                try:
                    async for data in self._iter_reader(self._current_reader):
                        if self._current_reader_cleared:
                            # ignore the rest data of the current reader if clear_buffer was called
                            while not self._data_ch.empty():
                                self._data_ch.recv_nowait()
                            bstream.clear()
                            break

                        for frame in bstream.push(data):
                            self._data_ch.send_nowait(frame)

                    if not self._current_reader_cleared:
                        for frame in bstream.flush():
                            self._data_ch.send_nowait(frame)

                    interrupted = self._current_reader_cleared
                    self._current_reader = None
                    self._current_reader_cleared = False
                    self._data_ch.send_nowait(AudioSegmentEnd(interrupted=interrupted))

                except utils.aio.ChanClosed:
                    if self._closing:
                        return
                    raise

            self._stream_reader_changed.clear()

    async def _iter_reader(self, reader: rtc.ByteStreamReader) -> AsyncIterator[bytes]:
        """Yield the reader's chunks, but end the segment if its trailer is lost.

        A queued chunk or trailer always wins the race, so a healthy segment is
        unchanged. The segment ends early only when the reader is superseded by a newer
        stream or a clear_buffer, or stays idle for ``STREAM_IDLE_TIMEOUT``
        (the last-segment case).
        """
        superseded = asyncio.ensure_future(self._current_reader_superseded.wait())
        try:
            while True:
                next_chunk = asyncio.ensure_future(reader.__anext__())
                try:
                    done, _ = await asyncio.wait(
                        {next_chunk, superseded},
                        timeout=STREAM_IDLE_TIMEOUT,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                except asyncio.CancelledError:
                    next_chunk.cancel()
                    raise

                if next_chunk in done:
                    try:
                        yield next_chunk.result()
                    except StopAsyncIteration:
                        return
                    continue

                next_chunk.cancel()
                if self._current_reader_cleared:
                    # expected after clear_buffer: the rest of the stream is discarded anyway
                    logger.debug(
                        "audio stream ended early after clear_buffer",
                        extra={"stream_id": reader.info.stream_id},
                    )
                    return
                reason = (
                    "superseded by a newer stream"
                    if superseded in done
                    else (f"idle for {STREAM_IDLE_TIMEOUT:g}s")
                )
                logger.warning(
                    "audio stream ended before its trailer arrived",
                    extra={"stream_id": reader.info.stream_id, "reason": reason},
                )
                return
        finally:
            superseded.cancel()

    def __aiter__(self) -> AsyncIterator[rtc.AudioFrame | AudioSegmentEnd]:
        return self

    async def __anext__(self) -> rtc.AudioFrame | AudioSegmentEnd:
        try:
            return await self._data_ch.recv()
        except utils.aio.ChanClosed as e:
            if self._exception:
                raise self._exception from e

            raise StopAsyncIteration from None

    async def aclose(self) -> None:
        self._closing = True
        if self._registered:
            self._registered = False
            self._room.unregister_byte_stream_handler(AUDIO_STREAM_TOPIC)
            self._room.local_participant.unregister_rpc_method(RPC_CLEAR_BUFFER)
        self._rpc_send_ch.close()
        self._data_ch.close()
        self._stream_reader_changed.set()
        if self._main_atask:
            await utils.aio.cancel_and_wait(self._main_atask)
