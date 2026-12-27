from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import numpy as np
from opentelemetry import context as otel_context

from livekit import api, rtc

from ... import utils
from ...job import get_job_context
from ...log import logger
from ...telemetry import rpc as rpc_tracing, trace_types, tracer, utils as telemetry_utils
from ...types import (
    ATTRIBUTE_AGENT_STATE,
    ATTRIBUTE_PUBLISH_ON_BEHALF,
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    TOPIC_CHAT,
    NotGivenOr,
)
from ..events import AgentStateChangedEvent, CloseEvent, CloseReason, UserInputTranscribedEvent
from ..io import AudioInput, AudioOutput, TextOutput, VideoInput
from ..transcription import TranscriptSynchronizer
from ._pre_connect_audio import PreConnectAudioHandler

if TYPE_CHECKING:
    from ..agent_session import AgentSession


from ...job import DEFAULT_PARTICIPANT_KINDS
from ._input import _ParticipantAudioInputStream, _ParticipantVideoInputStream
from ._output import _ParticipantAudioOutput, _ParticipantTranscriptionOutput
from .types import (
    DEFAULT_CLOSE_ON_DISCONNECT_REASONS,
    AudioOutputOptions,
    RoomInputOptions,
    RoomOptions,
    RoomOutputOptions,
    TextInputCallback,
    TextInputEvent,
)


def _convert_frame_channels(frame: rtc.AudioFrame, target_channels: int) -> rtc.AudioFrame:
    """Convert PCM16 audio frame to ``target_channels``, preserving sample count and duration."""
    in_channels = frame.num_channels
    if in_channels == target_channels:
        return frame

    samples = np.frombuffer(frame.data, dtype=np.int16).reshape(-1, in_channels)
    if in_channels == 1:
        converted = np.repeat(samples, target_channels, axis=1)
    else:
        mono = np.clip(samples.astype(np.int32).mean(axis=1), -32768, 32767).astype(np.int16)
        converted = (
            mono
            if target_channels == 1
            else np.repeat(mono[:, np.newaxis], target_channels, axis=1)
        )
    return rtc.AudioFrame(
        data=converted.tobytes(),
        sample_rate=frame.sample_rate,
        num_channels=target_channels,
        samples_per_channel=frame.samples_per_channel,
    )


class _FallbackParticipantAudioOutput(_ParticipantAudioOutput):
    """Lazily published participant audio output that handles channel/rate conversion,
    publish failure, and detach/cancellation during the initial subscriber wait.
    """

    def __init__(
        self,
        room: rtc.Room,
        *,
        sample_rate: int,
        num_channels: int,
        track_publish_options: rtc.TrackPublishOptions,
        track_name: str = "roomio_audio",
    ) -> None:
        super().__init__(
            room,
            sample_rate=sample_rate,
            num_channels=num_channels,
            track_publish_options=track_publish_options,
            track_name=track_name,
        )
        self._target_sample_rate = sample_rate
        self._target_num_channels = num_channels
        self._resampler: rtc.AudioResampler | None = None
        self._resampler_key: tuple[int, int] | None = None
        self._publish_failed = False
        self._detached_event = asyncio.Event()
        # None when not awaiting subscription; False while awaiting; True if flush() ran mid-wait
        self._sub_wait_flushed: bool | None = None
        self._aborted_segment = False

    def on_attached(self) -> None:
        self._detached_event.clear()
        self._aborted_segment = False
        super().on_attached()

    def on_detached(self) -> None:
        self._detached_event.set()
        super().on_detached()

    async def aclose(self) -> None:
        self._detached_event.set()
        self._resampler = None
        self._resampler_key = None
        await super().aclose()

    def _settle_unplayed_segments(self, interrupted: bool) -> None:
        self._aborted_segment = False
        while self._pending_playback_count > 0:
            self.on_playback_finished(playback_position=0.0, interrupted=interrupted)

    async def _mark_publish_failed(self) -> None:
        self._publish_failed = True
        await self.aclose()
        if not self._subscribed_fut.done():
            self._subscribed_fut.set_result(None)
        self._settle_unplayed_segments(True)

    async def _wait_subscribed_or_detached(self) -> bool:
        if self._publish_failed:
            return False
        if self._subscribed_fut.done():
            return True
        if self._detached_event.is_set():
            return False
        sub_task: asyncio.Future[Any] = asyncio.ensure_future(asyncio.shield(self._subscribed_fut))
        det_task = asyncio.create_task(self._detached_event.wait())
        try:
            await asyncio.wait([sub_task, det_task], return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in (sub_task, det_task):
                if not t.done():
                    t.cancel()
            await asyncio.gather(sub_task, det_task, return_exceptions=True)
        return self._subscribed_fut.done() and not self._publish_failed

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        if not self._publish_failed and not self._aborted_segment:
            self._sub_wait_flushed = False
            try:
                subscribed = await self._wait_subscribed_or_detached()
            except asyncio.CancelledError:
                flushed_mid_wait = self._sub_wait_flushed is True
                self._sub_wait_flushed = None
                if not flushed_mid_wait:
                    await super(_ParticipantAudioOutput, self).capture_frame(frame)
                    super(_ParticipantAudioOutput, self).flush()
                    asyncio.get_running_loop().call_soon(self._settle_unplayed_segments, True)
                raise
            flushed_mid_wait = self._sub_wait_flushed is True
            self._sub_wait_flushed = None
            if not subscribed and not self._publish_failed:
                if flushed_mid_wait:
                    # Detached via _AudioSinkProxy.set_next_in_chain; proxy owns the segment
                    return
                self._aborted_segment = True

        # Register the segment on the first accepted frame even if the resampler buffers all
        # output until flush() or emits no frames at all.
        await super(_ParticipantAudioOutput, self).capture_frame(frame)

        if self._publish_failed or self._aborted_segment:
            return

        if frame.sample_rate != self._target_sample_rate:
            key = (frame.sample_rate, frame.num_channels)
            if self._resampler is None or self._resampler_key != key:
                self._resampler = rtc.AudioResampler(
                    input_rate=frame.sample_rate,
                    output_rate=self._target_sample_rate,
                    num_channels=frame.num_channels,
                )
                self._resampler_key = key
            for resampled in self._resampler.push(frame):
                await super().capture_frame(
                    _convert_frame_channels(resampled, self._target_num_channels)
                )
            return
        await super().capture_frame(_convert_frame_channels(frame, self._target_num_channels))

    def flush(self) -> None:
        if self._sub_wait_flushed is not None:
            self._sub_wait_flushed = True
            return

        aborted = self._publish_failed or self._aborted_segment
        self._aborted_segment = False
        if aborted:
            self._resampler = None
            self._resampler_key = None
            super(_ParticipantAudioOutput, self).flush()
            if self._pending_playback_count > 0:
                asyncio.get_running_loop().call_soon(self._settle_unplayed_segments, True)
            return

        if self._resampler is not None:
            for resampled in self._resampler.flush():
                converted = _convert_frame_channels(resampled, self._target_num_channels)
                for f in self._audio_bstream.push(converted.data):
                    self._audio_buf.send_nowait(f)
                    self._pushed_duration += f.duration
            self._resampler = None
            self._resampler_key = None

        super().flush()
        if self._pending_playback_count > 0 and not self._pushed_duration:
            asyncio.get_running_loop().call_soon(self._settle_unplayed_segments, False)

    def clear_buffer(self) -> None:
        self._resampler = None
        self._resampler_key = None
        aborted = self._publish_failed or self._aborted_segment
        self._aborted_segment = False
        if aborted or (self._pending_playback_count > 0 and not self._pushed_duration):
            super(_ParticipantAudioOutput, self).flush()
            self._settle_unplayed_segments(True)
            return
        super().clear_buffer()


class RoomIO:
    def __init__(
        self,
        agent_session: AgentSession,
        room: rtc.Room,
        *,
        participant: rtc.RemoteParticipant | str | None = None,
        options: NotGivenOr[RoomOptions] = NOT_GIVEN,
        # deprecated
        input_options: NotGivenOr[RoomInputOptions] = NOT_GIVEN,
        output_options: NotGivenOr[RoomOutputOptions] = NOT_GIVEN,
        _fallback_audio_output_options: AudioOutputOptions | None = None,
    ) -> None:
        self._options = RoomOptions._ensure_options(
            options, room_input_options=input_options, room_output_options=output_options
        )
        self._fallback_audio_output_options = _fallback_audio_output_options

        self._agent_session, self._room = agent_session, room
        # self._input_options = input_options
        # self._output_options = output_options
        self._participant_identity = (
            participant.identity if isinstance(participant, rtc.RemoteParticipant) else participant
        )
        if self._participant_identity is None and utils.is_given(
            self._options.participant_identity
        ):
            self._participant_identity = self._options.participant_identity

        self._audio_input: _ParticipantAudioInputStream | None = None
        self._video_input: _ParticipantVideoInputStream | None = None
        self._audio_output: _ParticipantAudioOutput | None = None
        self._user_tr_output: _ParticipantTranscriptionOutput | None = None
        self._agent_tr_output: _ParticipantTranscriptionOutput | None = None
        self._tr_synchronizer: TranscriptSynchronizer | None = None

        self._participant_available_fut = asyncio.Future[rtc.RemoteParticipant]()
        self._room_connected_fut = asyncio.Future[None]()

        self._ready_fut: asyncio.Future[None] = asyncio.Future()
        self._init_atask: asyncio.Task[None] | None = None
        self._audio_output_started = False
        self._fallback_audio_output_start_atask: asyncio.Task[None] | None = None
        self._closing = False
        self._user_transcript_ch: utils.aio.Chan[UserInputTranscribedEvent] | None = None
        self._user_transcript_atask: asyncio.Task[None] | None = None
        self._tasks: set[asyncio.Task[Any] | asyncio.Future[Any]] = set()
        self._update_state_atask: asyncio.Task[None] | None = None
        self._close_session_atask: asyncio.Task[None] | None = None
        self._delete_room_task: asyncio.Future[api.DeleteRoomResponse] | None = None

        self._pre_connect_audio_handler: PreConnectAudioHandler | None = None
        self._text_input_cb: TextInputCallback | None = None
        self._chat_handler_registered = False

    def register_text_input(self, text_input_cb: TextInputCallback) -> None:
        self._text_input_cb = text_input_cb

        if not self._chat_handler_registered:
            try:
                self._room.register_text_stream_handler(TOPIC_CHAT, self._on_chat_text_stream)
                self._chat_handler_registered = True
            except ValueError:
                logger.warning(
                    "text stream handler already exists; skipping registration",
                    extra={"topic": TOPIC_CHAT},
                )

    async def start(self, *, trace_context: otel_context.Context | None = None) -> None:
        """``trace_context`` is the parent for the startup spans (``wait_for_participant``,
        ``wait_for_audio_track``, ``publish_audio_output``); it is never made current here,
        since the tasks started below live for the whole session."""
        self._start_trace_context = trace_context
        # -- create inputs --
        input_audio_options = self._options.get_audio_input_options()
        if input_audio_options and input_audio_options.pre_connect_audio:
            self._pre_connect_audio_handler = PreConnectAudioHandler(
                room=self._room,
                timeout=input_audio_options.pre_connect_audio_timeout,
            )
            self._pre_connect_audio_handler.register()

        input_video_options = self._options.get_video_input_options()
        if input_video_options:
            self._video_input = _ParticipantVideoInputStream(self._room)

        if input_audio_options:
            self._audio_input = _ParticipantAudioInputStream(
                self._room,
                sample_rate=input_audio_options.sample_rate,
                num_channels=input_audio_options.num_channels,
                frame_size_ms=input_audio_options.frame_size_ms,
                noise_cancellation=input_audio_options.noise_cancellation,
                auto_gain_control=(
                    input_audio_options.auto_gain_control
                    if utils.is_given(input_audio_options.auto_gain_control)
                    else (
                        input_audio_options.noise_cancellation is None
                        or callable(input_audio_options.noise_cancellation)
                    )
                ),
                pre_connect_audio_handler=self._pre_connect_audio_handler,
            )

        # -- create outputs --
        output_audio_options = self._options.get_audio_output_options()
        if output_audio_options:
            self._audio_output = _ParticipantAudioOutput(
                self._room,
                sample_rate=output_audio_options.sample_rate,
                num_channels=output_audio_options.num_channels,
                track_publish_options=output_audio_options.track_publish_options,
                track_name=(
                    output_audio_options.track_name
                    if utils.is_given(output_audio_options.track_name)
                    else "roomio_audio"
                ),
            )

        output_text_options = self._options.get_text_output_options()
        if output_text_options:
            self._user_tr_output = _ParticipantTranscriptionOutput(
                room=self._room, is_delta_stream=False, participant=self._participant_identity
            )
            self._user_transcript_ch = utils.aio.Chan[UserInputTranscribedEvent]()
            self._user_transcript_atask = asyncio.create_task(
                self._forward_user_transcript(self._user_transcript_ch)
            )

            self._agent_tr_output = _ParticipantTranscriptionOutput(
                room=self._room,
                is_delta_stream=True,
                participant=None,
                next_in_chain=output_text_options.next_in_chain,
                json_format=output_text_options.json_format,
            )

            # use the RoomIO's audio output if available, otherwise use the agent's audio output
            # (e.g the audio output isn't using RoomIO with our avatar datastream impl)
            if output_text_options.sync_transcription is not False and (
                audio_output := self._audio_output or self._agent_session.output.audio
            ):
                self._tr_synchronizer = TranscriptSynchronizer(
                    next_in_chain_audio=audio_output,
                    next_in_chain_text=self._agent_tr_output,
                    speed=output_text_options.transcription_speed_factor,
                )

        # -- set the room event handlers --
        self._room.on("participant_connected", self._on_participant_connected)
        self._room.on("connection_state_changed", self._on_connection_state_changed)
        self._room.on("participant_disconnected", self._on_participant_disconnected)
        self._room.on("sip_dtmf_received", self._on_sip_dtmf_received)
        if self._room.isconnected():
            self._on_connection_state_changed(rtc.ConnectionState.CONN_CONNECTED)

        self._init_atask = asyncio.create_task(self._init_task())

        # -- attach to the agent session --
        if self.audio_input:
            self._agent_session.input.audio = self.audio_input

        if self.video_input:
            self._agent_session.input.video = self.video_input

        if self.audio_output:
            self._agent_session.output.audio = self.audio_output

        if self.transcription_output:
            self._agent_session.output.transcription = self.transcription_output

        self._agent_session.on("agent_state_changed", self._on_agent_state_changed)
        self._agent_session.on("user_input_transcribed", self._on_user_input_transcribed)
        self._agent_session.on("close", self._on_agent_session_close)

    @property
    def room(self) -> rtc.Room:
        return self._room

    async def aclose(self) -> None:
        self._closing = True
        self._room.off("participant_connected", self._on_participant_connected)
        self._room.off("connection_state_changed", self._on_connection_state_changed)
        self._room.off("participant_disconnected", self._on_participant_disconnected)
        self._room.off("sip_dtmf_received", self._on_sip_dtmf_received)
        self._agent_session.off("agent_state_changed", self._on_agent_state_changed)
        self._agent_session.off("user_input_transcribed", self._on_user_input_transcribed)
        self._agent_session.off("close", self._on_agent_session_close)

        if self._chat_handler_registered:
            self._chat_handler_registered = False
            try:
                self._room.unregister_text_stream_handler(TOPIC_CHAT)
            except ValueError:
                pass

        if self._fallback_audio_output_start_atask:
            await utils.aio.cancel_and_wait(self._fallback_audio_output_start_atask)
            self._fallback_audio_output_start_atask = None

        if self._init_atask:
            await utils.aio.cancel_and_wait(self._init_atask)

        if self._user_transcript_ch:
            self._user_transcript_ch.close()
        if self._user_transcript_atask:
            await utils.aio.cancel_and_wait(self._user_transcript_atask)

        if self._update_state_atask:
            await utils.aio.cancel_and_wait(self._update_state_atask)

        if self._pre_connect_audio_handler:
            await self._pre_connect_audio_handler.aclose()

        if self._audio_input:
            await self._audio_input.aclose()
        if self._video_input:
            await self._video_input.aclose()

        if self._tr_synchronizer:
            await self._tr_synchronizer.aclose()

        if self._user_tr_output:
            await self._user_tr_output.aclose()
        if self._agent_tr_output:
            await self._agent_tr_output.aclose()

        if self._audio_output:
            await self._audio_output.aclose()

        if (task := self._delete_room_task) is not None:
            try:
                await asyncio.wait_for(task, timeout=DEFAULT_API_CONNECT_OPTIONS.timeout)
            except asyncio.TimeoutError:
                logger.warning(
                    "automatic room deletion timed out",
                    extra={"room": self._room.name},
                )
                self._tasks.add(task)

        # cancel and wait for all pending tasks
        await utils.aio.cancel_and_wait(*self._tasks)
        self._tasks.clear()

    @property
    def audio_output(self) -> AudioOutput | None:
        if self._tr_synchronizer:
            return self._tr_synchronizer.audio_output

        return self._audio_output

    @property
    def transcription_output(self) -> TextOutput | None:
        if self._tr_synchronizer:
            return self._tr_synchronizer.text_output

        return self._agent_tr_output

    @property
    def audio_input(self) -> AudioInput | None:
        return self._audio_input

    @property
    def video_input(self) -> VideoInput | None:
        return self._video_input

    @property
    def linked_participant(self) -> rtc.RemoteParticipant | None:
        if not self._participant_available_fut.done():
            return None

        return self._participant_available_fut.result()

    async def _wait_for_linked_participant(self) -> rtc.RemoteParticipant:
        # shielded: a cancelled waiter must not cancel the link itself
        return await asyncio.shield(self._participant_available_fut)

    def _can_ensure_participant_audio_output(self) -> bool:
        if self._closing or getattr(self._agent_session, "_is_closing", lambda: False)():
            return False
        if getattr(self._agent_session, "_text_only", False):
            return False
        if self._audio_output is not None:
            return True
        return (
            self._options.get_audio_output_options() is not None
            or self._fallback_audio_output_options is not None
        )

    def _ensure_participant_audio_output(self) -> _ParticipantAudioOutput | None:
        if self._closing or getattr(self._agent_session, "_is_closing", lambda: False)():
            return None
        if getattr(self._agent_session, "_text_only", False):
            return None
        if self._audio_output is not None:
            return self._audio_output

        output_audio_options = (
            self._options.get_audio_output_options() or self._fallback_audio_output_options
        )
        if output_audio_options is None:
            return None

        fallback_output = _FallbackParticipantAudioOutput(
            self._room,
            sample_rate=output_audio_options.sample_rate,
            num_channels=output_audio_options.num_channels,
            track_publish_options=output_audio_options.track_publish_options,
            track_name=(
                output_audio_options.track_name
                if utils.is_given(output_audio_options.track_name)
                else "roomio_audio"
            ),
        )
        self._audio_output = fallback_output
        self._audio_output_started = True
        self._fallback_audio_output_start_atask = asyncio.create_task(
            self._start_fallback_audio_output(fallback_output)
        )
        return fallback_output

    async def _start_fallback_audio_output(self, output: _FallbackParticipantAudioOutput) -> None:
        try:
            await asyncio.shield(self._room_connected_fut)
            if self._closing:
                return
            await output.start()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("failed to publish fallback participant audio output")
            await output._mark_publish_failed()

    @property
    def subscribed_fut(self) -> asyncio.Future[None] | None:
        if self._audio_output:
            return self._audio_output.subscribed
        return None

    def set_participant(self, participant_identity: str | None) -> None:
        """Switch audio and video streams to specified participant"""
        if participant_identity is None:
            self.unset_participant()
            return

        linked = self.linked_participant
        if linked is None or linked.identity != participant_identity:
            if self._participant_available_fut.done():
                self._participant_available_fut = asyncio.Future[rtc.RemoteParticipant]()
            self._agent_session._cancel_user_away_timer()

            # check if new participant is already connected
            for participant in self._room.remote_participants.values():
                if participant.identity == participant_identity:
                    self._participant_available_fut.set_result(participant)
                    self._agent_session._on_room_io_participant_linked(participant)
                    break

        # update participant identity and handlers
        self._participant_identity = participant_identity
        if self._audio_input:
            self._audio_input.set_participant(participant_identity)
        if self._video_input:
            self._video_input.set_participant(participant_identity)

        if self._user_tr_output:
            self._user_tr_output.set_participant(participant_identity)

        logger.info(
            "RoomIO linked to participant",
            extra={
                trace_types.ATTR_PARTICIPANT_IDENTITY: participant_identity,
                trace_types.ATTR_ROOM_NAME: self._room.name,
            },
        )

    def unset_participant(self) -> None:
        self._participant_identity = None
        self._participant_available_fut = asyncio.Future[rtc.RemoteParticipant]()
        self._agent_session._cancel_user_away_timer()
        if self._audio_input:
            self._audio_input.set_participant(None)
        if self._video_input:
            self._video_input.set_participant(None)

        if self._user_tr_output:
            self._user_tr_output.set_participant(None)

    @utils.log_exceptions(logger=logger)
    async def _init_task(self) -> None:
        await self._room_connected_fut

        with tracer.detached_span(
            "wait_for_participant",
            context=self._start_trace_context,
            attributes={
                trace_types.ATTR_ROOM_IO_PARTICIPANT_FILTER: self._participant_identity is not None
            },
        ) as wait_span:
            # check existing participants
            for participant in self._room.remote_participants.values():
                self._on_participant_connected(participant)

            participant = await self._participant_available_fut
            wait_span.set_attributes(telemetry_utils.participant_attributes(participant))

        # the initial track wait belongs to the startup bar; later participant switches don't
        for stream in (self._audio_input, self._video_input):
            if stream is not None:
                stream.set_trace_context(self._start_trace_context)
        try:
            self.set_participant(participant.identity)
        finally:
            for stream in (self._audio_input, self._video_input):
                if stream is not None:
                    stream.set_trace_context(None)

        # init outputs
        if self._agent_tr_output:
            self._agent_tr_output.set_participant(self._room.local_participant.identity)

        if self._audio_output and not self._audio_output_started:
            self._audio_output_started = True
            await self._audio_output.start(trace_context=self._start_trace_context)
        self._start_trace_context = None

        if not self._ready_fut.done():
            self._ready_fut.set_result(None)

    async def wait_for_ready(self) -> None:
        """Wait until participant detection and audio setup are complete."""
        await self._ready_fut

    @utils.log_exceptions(logger=logger)
    async def _forward_user_transcript(
        self, event_ch: utils.aio.Chan[UserInputTranscribedEvent]
    ) -> None:
        async for ev in event_ch:
            if self._user_tr_output is None:
                continue

            await self._user_tr_output.capture_text(ev.transcript)
            if ev.is_final:
                self._user_tr_output.flush()

    def _emit_session_event(self, name: str, attributes: dict[str, Any]) -> None:
        """Timestamped marker on the agent_session span (the tests' session stand-ins have none)."""
        add_event = getattr(self._agent_session, "_add_session_event", None)
        if add_event is not None:
            add_event(name, attributes)

    def _on_connection_state_changed(self, state: rtc.ConnectionState.ValueType) -> None:
        self._emit_session_event(
            "connection_state_changed",
            {trace_types.ATTR_CONNECTION_STATE: rtc.ConnectionState.Name(state)},
        )
        if self._room.isconnected():
            # on every connect and reconnect; install is idempotent (one interceptor
            # instance, deduped by the SDK), so JobContext.connect() installing too is fine
            rpc_tracing.install(self._room.local_participant)
            if not self._room_connected_fut.done():
                self._room_connected_fut.set_result(None)

    def _on_participant_connected(self, participant: rtc.RemoteParticipant) -> None:
        if self._participant_available_fut.done():
            return

        if self._participant_identity is not None:
            if participant.identity != self._participant_identity:
                return
        # otherwise, skip participants that are marked as publishing for this agent
        elif (
            participant.attributes.get(ATTRIBUTE_PUBLISH_ON_BEHALF)
            == self._room.local_participant.identity
        ):
            return

        accepted_kinds = self._options.participant_kinds or DEFAULT_PARTICIPANT_KINDS
        if participant.kind not in accepted_kinds:
            # not an accepted participant kind, skip
            return

        self._participant_available_fut.set_result(participant)
        self._agent_session._on_room_io_participant_linked(participant)

    def _on_participant_disconnected(self, participant: rtc.RemoteParticipant) -> None:
        if not (linked := self.linked_participant) or participant.identity != linked.identity:
            return
        self._emit_session_event(
            "participant_disconnected",
            {
                **telemetry_utils.participant_attributes(participant),
                trace_types.ATTR_DISCONNECT_REASON: rtc.DisconnectReason.Name(
                    participant.disconnect_reason or rtc.DisconnectReason.UNKNOWN_REASON
                ),
            },
        )
        self._participant_available_fut = asyncio.Future[rtc.RemoteParticipant]()
        self._agent_session._cancel_user_away_timer()

        if (
            self._options.close_on_disconnect
            and participant.disconnect_reason in DEFAULT_CLOSE_ON_DISCONNECT_REASONS
            and not self._close_session_atask
            and not self._delete_room_task
        ):
            logger.info(
                "closing agent session due to participant disconnect "
                "(disable via `RoomInputOptions.close_on_disconnect=False`)",
                extra={
                    "room": self._room.name,
                    "participant": participant.identity,
                    "reason": rtc.DisconnectReason.Name(
                        participant.disconnect_reason or rtc.DisconnectReason.UNKNOWN_REASON
                    ),
                },
            )
            self._agent_session._close_soon(reason=CloseReason.PARTICIPANT_DISCONNECTED)

    def _on_sip_dtmf_received(self, ev: rtc.SipDTMF) -> None:
        linked = self.linked_participant
        if linked is None or ev.participant is None or ev.participant.identity != linked.identity:
            return

        self._agent_session.reset_away_timer()

    def _on_user_input_transcribed(self, ev: UserInputTranscribedEvent) -> None:
        if self._user_transcript_ch:
            self._user_transcript_ch.send_nowait(ev)

    def _on_agent_state_changed(self, ev: AgentStateChangedEvent) -> None:
        @utils.log_exceptions(logger=logger)
        async def _set_state() -> None:
            if self._room.isconnected():
                await self._room.local_participant.set_attributes(
                    {ATTRIBUTE_AGENT_STATE: ev.new_state}
                )

        if self._update_state_atask is not None:
            self._update_state_atask.cancel()

        self._update_state_atask = asyncio.create_task(_set_state())

    def _on_chat_text_stream(self, reader: rtc.TextStreamReader, participant_identity: str) -> None:
        linked = self.linked_participant
        expected_identity = linked.identity if linked else self._participant_identity
        if expected_identity is not None and participant_identity != expected_identity:
            return

        participant = self._room.remote_participants.get(participant_identity)
        if not participant:
            logger.warning("participant not found, ignoring text input")
            return

        if self._text_input_cb is None:
            logger.error("text input callback is not set, ignoring text input")
            return

        text_input_cb = self._text_input_cb
        session = self._agent_session

        async def _read_text() -> None:
            try:
                text = await reader.read_all()
                result = text_input_cb(
                    session,
                    TextInputEvent(text=text, info=reader.info, participant=participant),
                )
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                logger.warning("failed to handle chat text stream", exc_info=True)

        task = asyncio.create_task(_read_text())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _on_agent_session_close(self, ev: CloseEvent) -> None:
        def _on_delete_room_task_done(task: asyncio.Future[api.DeleteRoomResponse]) -> None:
            self._delete_room_task = None

        if self._options.delete_room_on_close and self._delete_room_task is None:
            job_ctx = get_job_context()
            if job_ctx.simulation_context() is not None and self._room is job_ctx.room:
                # the simulator asks for on_simulation_end over this room after the session
                # closes; the job deletes it only once that wait is over
                async def _delete_room_on_shutdown() -> None:
                    await job_ctx.delete_room(room_name=self._room.name)

                job_ctx.add_shutdown_callback(_delete_room_on_shutdown)
                job_ctx.shutdown(reason=ev.reason.value)
                return

            logger.info(
                "deleting room on agent session close (disable via `RoomInputOptions.delete_room_on_close=False`)",
                extra={"room": self._room.name},
            )
            self._delete_room_task = job_ctx.delete_room(room_name=self._room.name)
            self._delete_room_task.add_done_callback(_on_delete_room_task_done)
