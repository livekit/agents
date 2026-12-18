# Copyright 2026 Atmanity
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from collections import deque
from collections.abc import Awaitable
from datetime import timedelta
from typing import Any, Literal

import aiohttp

from livekit import api, rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    Agent,
    AgentSession,
    APIConnectOptions,
    ConversationItemAddedEvent,
    NotGivenOr,
    SpeechCreatedEvent,
    get_job_context,
    utils,
)
from livekit.agents.telemetry.trace_types import ATTR_ERROR_TYPE
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession, DataStreamAudioOutput
from livekit.agents.voice.io import AudioOutput, PlaybackFinishedEvent, PlaybackStartedEvent
from livekit.agents.voice.room_io import ATTRIBUTE_PUBLISH_ON_BEHALF

from ._face import (
    PLAYBACK_ACK,
    AgentPlaybacks,
    Emotion,
    FaceConnection,
    PromptRelay,
    emotion_event,
    gesture_event,
)
from .api import (
    DEFAULT_MAX_DURATION_SECONDS,
    AtmeeAPI,
    AtmeeException,
    AtmeeNoCapacityError,
    AtmeeStatusError,
    AvatarSessionInfo,
    WaitFor,
    _check_wait_for,
    _pause,
    _warn_avatar_version,
)
from .log import logger
from .tts import TTS

# The renderer does not resample: it expects 16 kHz mono PCM over the data stream.
SAMPLE_RATE = 16000
_AVATAR_AGENT_IDENTITY = "atmee-avatar-agent"
_AVATAR_AGENT_NAME = "atmee-avatar-agent"
# The avatar's token outlives the session ceiling so a slow start never joins expired.
_TOKEN_TTL_SLACK = timedelta(minutes=10)
# The renderer sends a heartbeat every second on this topic, and a notice before it retires.
_STATUS_TOPIC = "atmanity-avatar_status"
# set by a renderer on itself before it leaves (preempted, or shutting down)
_GOING_AWAY_ATTRIBUTE = "atmanity.going_away"
# how long a replacement waits for a free renderer, asking again after the server's
# hint (bounded) or the default
_NO_CAPACITY_WAIT = 120.0
_NO_CAPACITY_RETRY = 5.0
_NO_CAPACITY_RETRY_BOUNDS = (1.0, 30.0)
# a renderer silent this long is lost (a hard-killed one can stay in the room for tens of
# seconds)
_HEARTBEAT_TIMEOUT = 5.0
# each replacement is billed as its own render
_MAX_REPLACEMENTS = 3
_REPLACEMENT_WINDOW = 600.0
_MIN_REPLACEMENT_SECONDS = 60.0


class _AvatarAudioOutput(DataStreamAudioOutput):
    """Sends the avatar 16 kHz audio and handles the avatar going away.

    A reply already in progress when the avatar takes over the agent's voice
    keeps the rate it started with, so it is resampled here.

    After :meth:`avatar_lost`, pending segments finish as interrupted at an
    estimated position and later segments count as played on flush, so the agent
    never waits for a playback event that cannot arrive.
    """

    def __init__(self, room: rtc.Room, *, destination_identity: str) -> None:
        super().__init__(
            room,
            destination_identity=destination_identity,
            sample_rate=SAMPLE_RATE,
            wait_remote_track=rtc.TrackKind.KIND_VIDEO,
            wait_playback_start=True,
        )
        self._resampler: rtc.AudioResampler | None = None
        self._resampler_input_rate = 0
        self._resampler_channels = 0
        self._segment_started_at: float | None = None
        self._lost = False
        self._lost_event = asyncio.Event()
        # state of the segment open when the avatar was lost (position is None for a
        # segment started after the loss)
        self._lost_position: float | None = None
        self._lost_pushed = 0.0
        self._lost_cleared = False
        # playback_finished events received, and those still owed for segments a
        # timed-out clear already finished, which must not count against the next one
        self._receipts = 0
        self._stale_receipts = 0
        # a renderer reported playing audio it was never sent; its receipts carry no
        # id to match, so the finished receipt that closes that playback is ignored too
        self._stray_playback = False
        # set while the renderer's own finished receipt is reported, rather than an
        # estimate (a clear it did not answer, or a lost renderer)
        self.renderer_reported = False

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        if not self._lost:
            await self._wait_started()
        if self._lost:
            await self._capture_lost(frame)
            return
        if not self._capturing:
            self._segment_started_at = None
        for resampled in self._to_sample_rate(frame):
            await super().capture_frame(resampled)

    async def _start_task(self) -> None:
        # The room-connected callback can run after avatar_lost() in the same loop turn.
        if not self._lost:
            await super()._start_task()

    async def _wait_started(self) -> None:
        # The base waits for the renderer's video before sending anything; a
        # renderer lost first never publishes it, so the wait also ends on the loss.
        if self._start_atask is None:
            self._start_atask = asyncio.create_task(self._start_task())
        if self._start_atask.done():
            return
        lost = asyncio.create_task(self._lost_event.wait())
        try:
            await asyncio.wait({self._start_atask, lost}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            lost.cancel()

    def _to_sample_rate(self, frame: rtc.AudioFrame) -> list[rtc.AudioFrame]:
        resampler = self._resampler
        if frame.sample_rate == SAMPLE_RATE and resampler is None:
            return [frame]
        frames: list[rtc.AudioFrame] = []
        if resampler is not None and (
            frame.sample_rate != self._resampler_input_rate
            or frame.num_channels != self._resampler_channels
        ):
            frames.extend(resampler.flush())
            resampler = self._resampler = None
        if frame.sample_rate == SAMPLE_RATE:
            return [*frames, frame]
        if resampler is None:
            resampler = self._resampler = rtc.AudioResampler(
                frame.sample_rate, SAMPLE_RATE, num_channels=frame.num_channels
            )
            self._resampler_input_rate = frame.sample_rate
            self._resampler_channels = frame.num_channels
        frames.extend(resampler.push(frame))
        return frames

    def flush(self) -> None:
        tail = self._resampler.flush() if self._resampler is not None else []
        self._resampler = None
        if self._lost:
            self._flush_lost()
            return
        writer = self._stream_writer
        if not tail or writer is None:
            super().flush()
            return
        # write the resampler's tail before closing the stream
        self._stream_writer = None
        self._pushed_duration += sum(f.duration for f in tail)
        self._end_segment()
        task = asyncio.create_task(self._write_tail(writer, tail))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _write_tail(self, writer: rtc.ByteStreamWriter, frames: list[rtc.AudioFrame]) -> None:
        try:
            for frame in frames:
                await writer.write(bytes(frame.data))
        finally:
            await self._aclose_writer(writer)

    def clear_buffer(self) -> None:
        self._resampler = None
        if self._lost:
            if self._capturing:
                self._lost_cleared = True
            return
        super().clear_buffer()

    def on_playback_started(self, *, created_at: float) -> None:
        self._segment_started_at = created_at
        super().on_playback_started(created_at=created_at)

    def _played_estimate(self) -> float:
        """Estimate how much of the current segment the avatar has played."""
        if self._segment_started_at is None:
            return 0.0
        return max(0.0, min(self._pushed_duration, time.time() - self._segment_started_at))

    def avatar_lost(self) -> None:
        """Finish the pending segments as interrupted and stop sending audio."""
        if self._lost:
            return
        self._lost = True
        self._lost_event.set()
        self._resampler = None
        # a lost output never sends again: release what ties it to the room
        self._room.off("connection_state_changed", self._handle_connection_state_changed)
        self._room.off("participant_disconnected", self._handle_participant_disconnected)
        if self._start_atask is not None:
            self._start_atask.cancel()
        position = self._played_estimate()
        self._drop_writer()
        # the open segment is finished on its flush, in _flush_lost()
        flushed = self._pending_playback_count - (1 if self._capturing else 0)
        if self._capturing:
            self._lost_position, self._lost_pushed, self._lost_cleared = position, 0.0, False
        for _ in range(max(flushed, 0)):
            self.on_playback_finished(playback_position=position, interrupted=True)

    def _drop_writer(self) -> None:
        writer, self._stream_writer = self._stream_writer, None
        if writer is not None:
            task = asyncio.create_task(self._close_lost_stream(writer))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _close_lost_stream(self, writer: rtc.ByteStreamWriter) -> None:
        # not _aclose_writer(): closing the stream of a lost avatar is expected to fail
        try:
            await writer.aclose()
        except Exception:
            logger.debug("could not close the audio stream of a lost atmee avatar", exc_info=True)

    async def _capture_lost(self, frame: rtc.AudioFrame) -> None:
        # AudioOutput's capture_frame only counts the frame: the base would wait
        # for the lost avatar and stream to it
        if not self._capturing:
            # nothing plays a segment started after the loss; report it as played
            self._capturing = True
            self._lost_position, self._lost_pushed, self._lost_cleared = None, 0.0, False
            await AudioOutput.capture_frame(self, frame)
            self.on_playback_started(created_at=time.time())
        else:
            await AudioOutput.capture_frame(self, frame)
        self._lost_pushed += frame.duration

    def _flush_lost(self) -> None:
        # AudioOutput's flush only ends the segment, which is finished below
        # rather than by the base's avatar-gone handling
        AudioOutput.flush(self)
        self._drop_writer()  # a capture in progress at the loss may have opened one
        if not self._capturing:
            return
        self._capturing = False
        if self._lost_position is not None:
            self.on_playback_finished(playback_position=self._lost_position, interrupted=True)
        else:
            self.on_playback_finished(
                playback_position=self._lost_pushed, interrupted=self._lost_cleared
            )

    def _handle_playback_started(self, data: rtc.RpcInvocationData) -> str:
        if self._lost:
            return "ok"
        if data.caller_identity == self._destination_identity:
            if not self._pending_playback_count and not self._stale_receipts:
                # nothing was sent to it: a renderer that just joined may play audio
                # of its own first
                self._stray_playback = True
                return "ok"
            self._stray_playback = False
            # a newer segment started, so no older playback_finished is still coming
            self._stale_receipts = 0
        return super()._handle_playback_started(data)

    def _handle_playback_finished(self, data: rtc.RpcInvocationData) -> str:
        if self._lost:
            return "ok"
        if data.caller_identity == self._destination_identity:
            if self._stray_playback:
                self._stray_playback = False
                return "ok"  # for the audio it was never sent
            if self._stale_receipts:
                self._stale_receipts -= 1
                return "ok"  # for a segment the clear already finished
            self._receipts += 1
            self.renderer_reported = True
        try:
            return super()._handle_playback_finished(data)
        finally:
            self.renderer_reported = False

    async def _clear_buffer_task(self, pushed_duration: float, captured_segments: int) -> None:
        # Audio is sent far ahead of playback, so a clear the avatar does not
        # answer ends the segments at the estimated play position.
        owed, receipts = self._pending_playback_count, self._receipts
        await super()._clear_buffer_task(self._played_estimate(), captured_segments)
        self._stale_receipts += max(0, owed - (self._receipts - receipts))


class AvatarSession(
    BaseAvatarSession[Literal["avatar_disconnected", "avatar_replaced", "avatar_lost"]]
):
    """An Atmee avatar session: render an Atmee avatar into your agent's room.

    Any Atmee avatar renders by its id: a **v1 avatar** is a talking head
    generated from a single portrait; a **v2 avatar** moves as a whole. The
    avatar joins the room as its own participant publishing on behalf of your
    agent, and your agent's audio output is replaced by a data stream to it.
    Billing runs while the avatar is in the room and stops when your agent
    leaves, the room closes, or :meth:`aclose` runs; a ceiling of
    ``max_duration_seconds`` bounds it.

    A lost renderer is replaced under the same identity (``avatar_replaced``,
    with the new :class:`AvatarSessionInfo`), each replacement billed as its
    own render within what is left of ``max_duration_seconds``, at most 3
    times in 10 minutes; when none can be started,
    ``avatar_lost`` is emitted with the error, if any. Without a renderer the
    agent speaks with its previous audio output; if the avatar started before
    ``agent_session.start`` there is none, so handle ``avatar_lost`` to end
    the call. ``avatar_disconnected`` is emitted when the avatar participant
    leaves, except for a renderer leaving once its replacement took over.

    :meth:`set_emotion` and :meth:`gesture` direct the avatar's face through
    an Atmee speech session opened on first use, which is not billed. When the
    agent speaks with an Atmee :class:`~livekit.plugins.atmee.TTS` of the same
    avatar, its speech session drives the face instead. A TTS of another avatar
    only drives lip-sync.
    """

    def __init__(
        self,
        *,
        avatar_id: str,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_identity: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_name: NotGivenOr[str] = NOT_GIVEN,
        max_duration_seconds: int = DEFAULT_MAX_DURATION_SECONDS,
        metadata: dict[str, Any] | None = None,
        wait_for: WaitFor = "initializing",
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        http_session: aiohttp.ClientSession | None = None,
        avatar_version: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """
        Args:
            avatar_id: the Atmee avatar to render, v1 or v2.
            api_key: your ``sk_atmee_...`` key; defaults to ``ATMEE_API_KEY``.
            api_url: API base; defaults to ``ATMEE_API_URL`` or the Atmee cloud.
            avatar_participant_identity: identity the avatar joins with
                (``atmee-avatar-agent``). Set it when one room hosts several
                avatars.
            avatar_participant_name: display name of the avatar participant.
            max_duration_seconds: hard ceiling of the session (default 3600).
            metadata: free-form JSON attached to the session on the Atmee side.
            wait_for: ``"initializing"`` (default) returns from :meth:`start`
                once Atmee acknowledged the start; ``"avatar_joined"``
                blocks until the avatar is in the room, which needs the agent
                connected to the room first: the avatar starts publishing only
                once the agent is there.
            conn_options: timeout and retries of the API calls; see :class:`AtmeeAPI`.
            http_session: an aiohttp session to reuse; the job's shared one by
                default, or a private one outside a job (released by
                :meth:`aclose`).
            avatar_version: deprecated and ignored; the avatar's own engine
                decides how it renders.

        Raises:
            AtmeeException: if ``avatar_id`` or the Atmee API key is missing.
            ValueError: if ``wait_for`` or ``max_duration_seconds`` is invalid.
        """
        _check_wait_for(wait_for)
        _warn_avatar_version(avatar_version)
        if not avatar_id:
            raise AtmeeException("avatar_id is required")
        if int(max_duration_seconds) <= 0:
            raise ValueError(
                f"max_duration_seconds must be a positive number of seconds, "
                f"got {max_duration_seconds!r}"
            )
        super().__init__()
        self._avatar_id = avatar_id
        self._max_duration_seconds = int(max_duration_seconds)
        self._metadata = metadata
        self._wait_for: WaitFor = wait_for
        self._conn_options = conn_options
        self._api = AtmeeAPI(
            api_key=api_key,
            api_url=api_url,
            conn_options=conn_options,
            session=http_session,
        )

        self._avatar_participant_identity = avatar_participant_identity or _AVATAR_AGENT_IDENTITY
        self._avatar_participant_name = avatar_participant_name or _AVATAR_AGENT_NAME

        self.session_id: str | None = None
        """The Atmee avatar session id once :meth:`start` returned."""
        self.session_info: AvatarSessionInfo | None = None
        """The full start response once :meth:`start` returned."""

        self._end_task: asyncio.Task[None] | None = None
        self._end_lock = asyncio.Lock()
        self._close_lock = asyncio.Lock()
        self._ended = False
        self._started = False
        self._render_requested = False
        # Set by aclose(). A pending start request is never cancelled, since the
        # session it may open could not be ended without the id in its answer.
        self._closed = False
        self._stop_start = asyncio.Event()
        self._start_request: asyncio.Future[AvatarSessionInfo] | None = None
        self._settle_tasks: set[asyncio.Task[bool]] = set()
        self._room_for_events: rtc.Room | None = None
        self._agent_session_for_events: AgentSession[Any] | None = None
        self._aclose_task: asyncio.Task[None] | None = None
        self._audio_output: _AvatarAudioOutput | None = None
        self._audio_agent_session: AgentSession[Any] | None = None
        # restored if the avatar is lost
        self._previous_audio: AudioOutput | None = None
        self._previous_audio_tail: AudioOutput | None = None
        # kept from start() to request replacement renders
        self._livekit_url = ""
        self._livekit_api_key = ""
        self._livekit_api_secret = ""
        self._room_name = ""
        self._agent_identity = ""
        self._render_started_at = 0.0
        self._replace_task: asyncio.Task[None] | None = None
        self._replacement_requested = False
        self._previous_end_task: asyncio.Task[None] | None = None
        self._replacing_retiring = False
        self._replacements: deque[float] = deque()
        # a renderer evicted by its replacement may be reported as leaving after
        # the replacement joined, so replaced sids are remembered
        self._renderer_sid: str | None = None
        self._outgoing_sid: str | None = None
        self._replaced_sids: set[str] = set()
        self._last_beat: float | None = None
        self._beat_heard = asyncio.Event()
        self._watch_task: asyncio.Task[None] | None = None
        self._relay: PromptRelay | None = None
        # render-only speech session for set_emotion() and gesture(), opened on first use
        self._face: FaceConnection | None = None
        self._closing_faces: set[asyncio.Task[None]] = set()
        self._playbacks: AgentPlaybacks | None = None
        self._emotion: Emotion | None = None
        self._observed_output: _AvatarAudioOutput | None = None
        self._voice: TTS | None = None
        # the agent's voice while it is one warned about, so a handoff keeping it is quiet
        self._warned_voice: object | None = None
        self._face_stop_logged = False
        # lost with no replacement
        self._avatar_lost = False

    @property
    def avatar_identity(self) -> str:
        return self._avatar_participant_identity

    @property
    def provider(self) -> str:
        return "atmee"

    def set_emotion(self, emotion: Emotion) -> None:
        """Set the avatar's emotion until the next call.

        The change shows about 2 seconds after the call. Called before
        :meth:`start`, it applies once the avatar has started. Needs a v2
        avatar: a v1 avatar's face follows the conversation on its own and
        ignores it.

        Args:
            emotion: one of ``atmee.EMOTIONS`` (``neutral``, ``calm``,
                ``amused``, ``happy``, ``sad``, ...).

        Raises:
            ValueError: if ``emotion`` is not in ``atmee.EMOTIONS``.
        """
        event = emotion_event(emotion)
        self._emotion = emotion
        self._send_face_event(event)

    def gesture(self, gesture: str, *, seconds: float | None = None) -> None:
        """Make the avatar perform a gesture.

        The gesture shows about 2 seconds after the call. Before :meth:`start`
        or after :meth:`aclose`, the gesture is dropped. Needs a v2 avatar: a
        v1 avatar ignores it.

        Args:
            gesture: a short free-form description such as ``"waves hello"``
                or ``"nods slowly"``, at most 200 characters.
            seconds: duration, more than 0 and at most 20; 3 by default.

        Raises:
            ValueError: if ``gesture`` is empty or too long, or ``seconds`` is
                out of range.
        """
        event = gesture_event(gesture, seconds)
        if self.session_id is None or self._closed:
            logger.debug("no atmee avatar to show a gesture on; it is dropped")
            return
        self._send_face_event(event)

    def _plays_voice(self) -> bool:
        """Return whether the agent's audio currently goes to this avatar."""
        return self._audio_output is not None

    def _send_face_event(self, event: dict[str, Any]) -> None:
        if self._closed:
            return
        if self._voice is not None:
            self._voice._send_event(event)
            return
        # App events target this renderer even when the voice belongs to another avatar.
        opened = self._face is None
        face = self._ensure_face()
        if face is None:
            return
        if opened and self._emotion is not None and "emotion" not in event:
            # a new session starts neutral: keep the emotion set earlier
            face.send(emotion_event(self._emotion))
        face.send(event)

    def _ensure_face(self) -> FaceConnection | None:
        """Return the render-only speech session, opening it once the render has started."""
        face = self._face
        if face is not None:
            if not face.stopped:
                return face
            if not self._face_stop_logged:
                self._face_stop_logged = True
                logger.warning(
                    "the atmee speech session for emotions and gestures stopped; they are dropped"
                )
            return None
        if self.session_id is None or self._relay is None:
            return None  # not started yet
        face = self._face = FaceConnection(
            self._api,
            avatar_id=self._avatar_id,
            mode="render",
            link=lambda: self.session_id,
            relay=self._relay,
            conn_options=self._conn_options,
            on_connected=self._face_connected,
        )
        self._playbacks = AgentPlaybacks(face)
        face.start()
        return face

    def _face_connected(self, reconnect: bool) -> None:
        if self._playbacks is not None:
            self._playbacks.reset()
        if reconnect and self._face is not None:
            # playback acks for the previous session mean nothing to the new one
            self._face.drop_queued(lambda m: m.get("type") == PLAYBACK_ACK)

    def _find_voice(self, agent_session: AgentSession[Any]) -> None:
        """Attach to the agent's atmee TTS, if it speaks with one of this avatar."""
        if self._avatar_lost:
            return  # its render is ended: the voice goes on alone
        try:
            agent: Agent | None = agent_session.current_agent
        except RuntimeError:  # the agent session has not started yet
            agent = None
        # the agent session's own rule: the agent's TTS, if it has one, else the session's
        voice = agent.tts if agent is not None and utils.is_given(agent.tts) else agent_session.tts
        if voice is not None and voice is self._warned_voice:
            return  # still the voice already warned about: warn once, not on every handoff
        self._warned_voice = None
        if voice is not None and not isinstance(voice, TTS):
            if voice.provider == "atmee":
                self._warned_voice = voice
                logger.warning(
                    "the agent's atmee TTS is wrapped (by a FallbackAdapter, for example); the "
                    "avatar only lip-syncs it and won't receive its expressions"
                )
            voice = None
        if voice is self._voice:
            return
        if self._voice is not None:
            self._voice._detach(self)
            self._voice = None
        if voice is None:
            return
        if voice.avatar_id != self._avatar_id:
            self._warned_voice = voice
            logger.warning(
                "the agent speaks with the atmee voice of another avatar; this avatar only "
                "lip-syncs it and won't receive its expressions",
                extra={"voice_avatar_id": voice.avatar_id, "avatar_id": self._avatar_id},
            )
            return
        self._retire_face()
        self._voice = voice
        voice._attach(self)
        if self._emotion is not None:
            voice._send_event(emotion_event(self._emotion))

    def _retire_face(self) -> None:
        """Stop render-only prompts and receipts before the matching voice takes over."""
        if self._face is None:
            return
        face, self._face = self._face, None
        face.relay = None
        self._playbacks = None
        self._face_stop_logged = False
        task = asyncio.create_task(face.aclose())
        self._closing_faces.add(task)
        task.add_done_callback(self._closing_faces.discard)

    def _on_conversation_item(self, ev: ConversationItemAddedEvent) -> None:
        if ev.item.type == "agent_handoff" and self._agent_session_for_events:
            self._find_voice(self._agent_session_for_events)

    def _on_speech_created(self, _: SpeechCreatedEvent) -> None:
        # update_options() can swap the agent's TTS without a handoff
        if self._agent_session_for_events:
            self._find_voice(self._agent_session_for_events)

    # Playback events go to the agent's atmee TTS when it voices the replies, otherwise to the
    # render-only speech session, as numbered deliveries.

    def _observe_output(self, output: _AvatarAudioOutput | None) -> None:
        previous = self._observed_output
        if previous is not None:
            previous.off("playback_started", self._on_playback_started)
            previous.off("playback_finished", self._on_playback_finished)
        self._observed_output = output
        if output is not None:
            output.on("playback_started", self._on_playback_started)
            output.on("playback_finished", self._on_playback_finished)

    def _on_playback_started(self, _: PlaybackStartedEvent) -> None:
        if self._voice is not None:
            self._voice._segment_started()
            return
        if self._playbacks is not None:
            self._playbacks.started()

    def _on_playback_finished(self, ev: PlaybackFinishedEvent) -> None:
        position, interrupted = max(0.0, ev.playback_position), ev.interrupted
        output = self._observed_output
        reported = output is not None and output.renderer_reported
        if self._voice is not None:
            self._voice._segment_finished(position, interrupted, reported=reported)
        elif self._playbacks is not None:
            self._playbacks.finished(position, interrupted, reported=reported)

    async def start(
        self,
        agent_session: AgentSession[Any],
        room: rtc.Room,
        *,
        livekit_url: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_key: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_secret: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """Start rendering the avatar into ``room`` for ``agent_session``.

        Mints a LiveKit token for the avatar participant with your project's
        credentials, asks Atmee to render into the room, and routes the
        agent's audio to the avatar. Called before ``agent_session.start``, the
        avatar speaks from the agent's first word. The first v2 session after a
        quiet period can take a few minutes to start. Inside a job, with
        ``wait_for="initializing"``, this can be called before the room is
        connected, so a slow start overlaps connecting.

        Each call creates a separately billed render, so a second call raises;
        after a failed start, create a new ``AvatarSession``. If this call is
        cancelled, the render it opens is ended in the background.

        Args:
            agent_session: the agent session whose audio the avatar plays.
            room: the room to render the avatar into.
            livekit_url: defaults to ``LIVEKIT_URL``.
            livekit_api_key: defaults to ``LIVEKIT_API_KEY``.
            livekit_api_secret: defaults to ``LIVEKIT_API_SECRET``.

        Raises:
            AtmeeException: if the start fails, if ``start()`` was already
                called, or with ``code="closed"`` if :meth:`aclose` runs while
                the start is still waiting.
        """
        if self._started:
            raise AtmeeException(
                "AvatarSession.start() was already called; create a new AvatarSession "
                "for another render"
            )
        self._started = True
        await super().start(agent_session, room)
        try:
            await self._start_render(
                agent_session,
                room,
                livekit_url=livekit_url,
                livekit_api_key=livekit_api_key,
                livekit_api_secret=livekit_api_secret,
            )
        except BaseException:
            # Once the render was requested, a session may exist: close fully.
            # Before that, removing the participant could disconnect another
            # session's avatar that uses the same identity.
            try:
                if self._render_requested:
                    await self.aclose()
                else:
                    await self._release_without_removing_participant()
            except Exception:
                # never let a teardown error replace the real start failure
                logger.warning("cleanup after a failed atmee avatar start failed", exc_info=True)
            raise

    async def _release_without_removing_participant(self) -> None:
        async with self._close_lock:
            room = self._room
            if room is not None:
                room.off("connection_state_changed", self._on_connection_state_changed)
                # without a room, the base aclose() leaves the participant alone
                self._room = None
            await super().aclose()
            await self._api.aclose()

    async def _start_render(
        self,
        agent_session: AgentSession[Any],
        room: rtc.Room,
        *,
        livekit_url: NotGivenOr[str],
        livekit_api_key: NotGivenOr[str],
        livekit_api_secret: NotGivenOr[str],
    ) -> None:
        livekit_url = livekit_url or (os.getenv("LIVEKIT_URL") or NOT_GIVEN)
        livekit_api_key = livekit_api_key or (os.getenv("LIVEKIT_API_KEY") or NOT_GIVEN)
        livekit_api_secret = livekit_api_secret or (os.getenv("LIVEKIT_API_SECRET") or NOT_GIVEN)
        job_ctx = get_job_context(required=False)
        if not livekit_url or (job_ctx is None and (not livekit_api_key or not livekit_api_secret)):
            raise AtmeeException(
                "livekit_url, livekit_api_key, and livekit_api_secret must be set "
                "by arguments or environment variables"
            )

        local_participant_identity = (
            job_ctx.local_participant_identity
            if job_ctx is not None
            else room.local_participant.identity
        )
        # the job knows the room name before the room connects, so a slow render
        # start can overlap connecting
        room_name = room.name or (job_ctx.job.room.name if job_ctx is not None else "")
        if not room_name:
            raise AtmeeException(
                "the room has no name yet: connect it before starting the avatar, or start "
                "the avatar inside a LiveKit job"
            )
        self._livekit_url = livekit_url
        self._livekit_api_key = livekit_api_key or ""
        self._livekit_api_secret = livekit_api_secret or ""
        self._room_name = room_name
        self._agent_identity = local_participant_identity
        livekit_token = await self._token(self._max_duration_seconds)

        logger.debug(
            "starting atmee avatar session",
            extra={"avatar_id": self._avatar_id, "lk.pii.room": room_name},
        )
        if self._closed:
            # closed before the render was requested: never open a billed render
            raise AtmeeException("the avatar session was closed before it started", code="closed")
        self._render_requested = True
        # the agent session can close without the job shutting down; the render
        # would otherwise bill until max_duration_seconds
        self._agent_session_for_events = agent_session
        agent_session.on("close", self._on_agent_session_close)
        request = asyncio.ensure_future(
            self._api.create_avatar_session(
                self._avatar_id,
                livekit_url=livekit_url,
                livekit_token=livekit_token,
                agent_identity=local_participant_identity,
                max_duration_seconds=self._max_duration_seconds,
                metadata=self._metadata,
                wait_for=self._wait_for,
                stop=self._stop_start,
            )
        )
        self._start_request = request
        try:
            # waits without cancelling the request when start() itself is cancelled
            await asyncio.wait({request})
        except asyncio.CancelledError:
            # let the request finish and end what it opens
            self._closed = True
            self._stop_start.set()
            task = asyncio.ensure_future(self._settle_closed_start(request))
            self._settle_tasks.add(task)
            task.add_done_callback(self._settle_tasks.discard)
            raise
        if self._closed:
            # aclose() ran while the request was in flight and left the teardown to us
            opened = await self._settle_closed_start(request)
            raise AtmeeException(
                "the avatar session was closed while it was starting"
                + ("; its render was ended" if opened else ""),
                code="closed",
            )
        info = request.result()
        self.session_info = info
        self.session_id = info.session_id
        if 0 < info.max_duration_seconds < self._max_duration_seconds:
            # the account granted less; replacements share the same ceiling
            self._max_duration_seconds = info.max_duration_seconds
        logger.info(
            "atmee avatar session started",
            extra={
                "session_id": info.session_id,
                "status": info.status,
                "max_duration_seconds": info.max_duration_seconds,
            },
        )

        self._render_started_at = asyncio.get_running_loop().time()

        self._room_for_events = room
        room.on("participant_connected", self._on_participant_connected)
        room.on("participant_disconnected", self._on_participant_disconnected)
        room.on("data_received", self._on_data_received)
        room.on("participant_attributes_changed", self._on_attributes_changed)
        self._renderer_sid = self._sid_in(room)  # with wait_for="avatar_joined", it is in
        self._watch_task = asyncio.create_task(self._watch_heartbeat())
        self._relay = PromptRelay(room, self._avatar_participant_identity)

        previous = agent_session.output.audio
        if not isinstance(_last_sink(previous), DataStreamAudioOutput):
            # the agent's own output, to fall back to; never another avatar's, which
            # was closed before this one started
            self._previous_audio, self._previous_audio_tail = previous, _last_sink(previous)
        self._route_audio_to_avatar(agent_session, room)
        agent_session.on("conversation_item_added", self._on_conversation_item)
        agent_session.on("speech_created", self._on_speech_created)
        self._find_voice(agent_session)
        if self._emotion is not None and self._voice is None:
            # set before start()
            self._send_face_event(emotion_event(self._emotion))

    async def _token(self, ttl_seconds: float) -> str:
        """Create the avatar participant's join token."""
        # the agent's audio arrives over a data stream, so the renderer subscribes to nothing
        grants = api.VideoGrants(
            room_join=True,
            room=self._room_name,
            can_publish=True,
            can_publish_data=True,
            can_subscribe=False,
            # to announce that it is going away, ahead of leaving
            can_update_own_metadata=True,
        )
        # allow the avatar to publish audio and video on behalf of your local agent
        attributes = {ATTRIBUTE_PUBLISH_ON_BEHALF: self._agent_identity}
        ttl = timedelta(seconds=ttl_seconds) + _TOKEN_TTL_SLACK
        job_ctx = get_job_context(required=False)
        if job_ctx is not None:
            return await job_ctx.create_participant_token(
                kind="agent",
                identity=self._avatar_participant_identity,
                name=self._avatar_participant_name,
                grants=grants,
                attributes=attributes,
                ttl=ttl,
                api_key=self._livekit_api_key or None,
                api_secret=self._livekit_api_secret or None,
            )
        return (
            api.AccessToken(
                api_key=self._livekit_api_key or None, api_secret=self._livekit_api_secret or None
            )
            .with_kind("agent")
            .with_identity(self._avatar_participant_identity)
            .with_name(self._avatar_participant_name)
            .with_grants(grants)
            .with_attributes(attributes)
            .with_ttl(ttl)
            .to_jwt()
        )

    def _route_audio_to_avatar(self, agent_session: AgentSession[Any], room: rtc.Room) -> None:
        output = _AvatarAudioOutput(room, destination_identity=self._avatar_participant_identity)
        if self._audio_output is not None:
            self._audio_output.avatar_lost()
        self._audio_output, self._audio_agent_session = output, agent_session
        self._observe_output(output)
        agent_session.output.replace_audio_tail(output)
        if self._voice is not None:
            self._voice._set_receipts(True)

    def _restore_agent_audio(self) -> None:
        """Restore the agent's previous audio output, if it had one, after the avatar is lost."""
        output, agent_session = self._audio_output, self._audio_agent_session
        if output is None or agent_session is None:
            return
        output.avatar_lost()
        if self._playbacks is not None:
            self._playbacks.reset()
        if self._voice is not None:
            # no renderer reports where the voice's replies stop, until a replacement
            self._voice._set_receipts(False)
        audio = agent_session.output.audio
        if audio is output and self._previous_audio is not None:
            # the avatar's output replaced the whole chain
            agent_session.output.audio = self._previous_audio
        elif self._previous_audio_tail is not None and _last_sink(audio) is output:
            agent_session.output.replace_audio_tail(self._previous_audio_tail)
        else:
            return
        self._audio_output = self._audio_agent_session = None
        logger.info("atmee avatar renderer gone; restored the agent's audio output")

    def _sid_in(self, room: rtc.Room) -> str | None:
        """Return the avatar participant's sid in ``room``, if it is there."""
        participant = room.remote_participants.get(self._avatar_participant_identity)
        return participant.sid if participant is not None else None

    def _on_participant_connected(self, participant: rtc.RemoteParticipant) -> None:
        if participant.identity == self._avatar_participant_identity:
            self._renderer_sid = participant.sid

    def _on_participant_disconnected(self, participant: rtc.RemoteParticipant) -> None:
        if participant.identity != self._avatar_participant_identity or self._closed:
            return
        sid = participant.sid
        if sid and (
            sid in self._replaced_sids or (self._renderer_sid and sid != self._renderer_sid)
        ):
            return  # a renderer evicted by its replacement
        logger.warning(
            "atmee avatar participant left the room",
            extra={"session_id": self.session_id, "lk.pii.identity": participant.identity},
        )
        self.emit("avatar_disconnected", participant)
        self._renderer_lost("left the room")

    def _on_data_received(self, packet: rtc.DataPacket) -> None:
        sender = packet.participant
        if sender is None or sender.identity != self._avatar_participant_identity:
            return
        if packet.topic != _STATUS_TOPIC or sender.sid in self._replaced_sids:
            return  # also ignores a replaced renderer still in the room
        try:
            event = json.loads(packet.data).get("event")
        except (TypeError, ValueError, AttributeError) as e:
            logger.debug("ignoring a malformed atmee renderer status message", exc_info=e)
            return
        if event == "avatar_worker_heartbeat":
            self._last_beat = asyncio.get_running_loop().time()
            self._beat_heard.set()
        elif event == "avatar_worker_going_away":
            self._renderer_lost("going away", retiring=True, sid=sender.sid)

    def _on_attributes_changed(self, changed: dict[str, str], participant: rtc.Participant) -> None:
        # comes ahead of the renderer's departure, where its going-away event may be lost
        if participant.identity == self._avatar_participant_identity and changed.get(
            _GOING_AWAY_ATTRIBUTE
        ):
            self._renderer_lost("going away", retiring=True, sid=participant.sid)

    async def _watch_heartbeat(self) -> None:
        """Treat a renderer whose heartbeat stops as lost.

        The watch is armed only after the first heartbeat, so a renderer that
        sends none is never treated as lost.
        """
        loop = asyncio.get_running_loop()
        while not self._closed:
            last = self._last_beat
            if last is None:
                self._beat_heard.clear()
                await self._beat_heard.wait()
                continue
            silent_for = loop.time() - last
            if silent_for < _HEARTBEAT_TIMEOUT:
                await asyncio.sleep(_HEARTBEAT_TIMEOUT - silent_for)
                continue
            self._last_beat = None  # the next renderer's first heartbeat re-arms the watch
            self._renderer_lost("stopped its heartbeat")

    def _renderer_lost(self, why: str, *, retiring: bool = False, sid: str | None = None) -> None:
        """Replace a lost or retiring renderer, or continue without it."""
        if self._closed or self._avatar_lost:
            # already handled, e.g. it left the room after its heartbeat stopped
            return
        if sid is not None and sid in self._replaced_sids:
            return  # a late retiring notice from a renderer already replaced
        if not retiring:
            self._last_beat = None
        replacing = self._replace_task is not None and not self._replace_task.done()
        if replacing:
            if not retiring and self._replacing_retiring:
                # the retiring renderer left before its replacement joined: if the
                # replacement fails, no renderer is left
                self._replacing_retiring = False
                self._restore_agent_audio()
            return
        if not retiring:
            self._restore_agent_audio()
        if not self._may_replace():
            if not retiring:  # a retiring renderer keeps playing until it leaves
                logger.warning(
                    "atmee avatar renderer lost; continuing without the avatar",
                    extra={"session_id": self.session_id, "reason": why},
                )
                self._continue_without_avatar(None)
            return
        logger.warning(
            "atmee avatar renderer lost; starting a replacement",
            extra={"session_id": self.session_id, "reason": why},
        )
        self._replacing_retiring = retiring
        self._outgoing_sid = sid or self._renderer_sid
        agent_session, room = self._agent_session_for_events, self._room_for_events
        assert agent_session is not None and room is not None  # _may_replace checked
        self._replace_task = asyncio.create_task(
            self._replace(agent_session, room, retiring=retiring)
        )

    def _continue_without_avatar(self, error: Exception | None) -> None:
        self._schedule_end()
        self._avatar_lost = True
        if self._voice is not None:
            # the ended render refuses speech sessions linked to it: the voice goes on alone
            self._voice._detach(self)
            self._voice = None
        self.emit("avatar_lost", error)

    def _ceiling_left(self) -> float:
        elapsed = asyncio.get_running_loop().time() - self._render_started_at
        return self._max_duration_seconds - elapsed

    def _may_replace(self) -> bool:
        if self._agent_session_for_events is None or self._room_for_events is None:
            return False
        if self._ceiling_left() < _MIN_REPLACEMENT_SECONDS:
            return False
        now = asyncio.get_running_loop().time()
        while self._replacements and now - self._replacements[0] > _REPLACEMENT_WINDOW:
            self._replacements.popleft()
        return len(self._replacements) < _MAX_REPLACEMENTS

    async def _replace(
        self, agent_session: AgentSession[Any], room: rtc.Room, *, retiring: bool
    ) -> None:
        try:
            await self._start_replacement(agent_session, room, retiring=retiring)
        except Exception as e:
            extra = {"lk.pii.error": str(e), ATTR_ERROR_TYPE: type(e).__name__}
            if retiring and self._replacing_retiring:
                # it still plays, and its departure triggers another attempt
                logger.warning(
                    "could not replace the retiring atmee avatar renderer; it keeps playing "
                    "until it leaves",
                    extra=extra,
                )
                return
            logger.warning(
                "could not replace the lost atmee avatar; continuing without it", extra=extra
            )
            self._continue_without_avatar(e)  # a retiring render that left is not ended yet

    async def _start_replacement(
        self, agent_session: AgentSession[Any], room: rtc.Room, *, retiring: bool
    ) -> None:
        """Start a replacement render and move the agent's audio to it once it joins."""
        self._replacement_requested = False
        if self._closed:
            return
        previous_session_id = self.session_id
        if not retiring:
            # end the dead render, which stops its billing
            await self._end_session()
        previous_ended = self._ended
        if self._closed:
            return
        self._replacements.append(asyncio.get_running_loop().time())
        # a linked replacement continues the lost renderer's emotions and gestures; if the
        # lost session was already replaced (a start whose answer never arrived), it can't be
        linked = bool(previous_session_id)
        loop = asyncio.get_running_loop()
        wait_until = loop.time() + _NO_CAPACITY_WAIT
        while True:
            ceiling = int(self._ceiling_left())
            livekit_token = await self._token(ceiling)
            if self._closed:
                return
            request = asyncio.ensure_future(
                self._api.create_avatar_session(
                    self._avatar_id,
                    livekit_url=self._livekit_url,
                    livekit_token=livekit_token,
                    agent_identity=self._agent_identity,
                    max_duration_seconds=ceiling,
                    metadata=self._metadata,
                    wait_for="avatar_joined",
                    stop=self._stop_start,
                    replaces_session_id=previous_session_id if linked else None,
                )
            )
            self._start_request, self._replacement_requested = request, True
            # never cancelled: the render it may open could not be ended otherwise
            await asyncio.wait({request})
            if self._closed:
                # aclose() removed the avatar and ended the live render unless that failed
                await self._end_session()
                if not request.cancelled() and request.exception() is None:
                    # its renderer joined after the avatar was removed
                    await self._remove_renderer(room)
                await self._settle_closed_start(request)  # ends the render it opened
                return
            error = request.exception()
            if (
                linked
                and isinstance(error, AtmeeStatusError)
                and error.code == "avatar_session_replaced"
            ):
                logger.warning(
                    "the replacement atmee renderer cannot continue the lost one's emotions and "
                    "gestures; starting it on its own",
                    extra={"code": error.code},
                )
                linked = False
                continue
            if isinstance(error, AtmeeNoCapacityError):
                # renderers run on preemptible machines: one frees up within minutes
                pause = error.retry_after if error.retry_after is not None else _NO_CAPACITY_RETRY
                pause = min(max(pause, _NO_CAPACITY_RETRY_BOUNDS[0]), _NO_CAPACITY_RETRY_BOUNDS[1])
                if (
                    loop.time() + pause <= wait_until
                    and self._ceiling_left() - pause >= _MIN_REPLACEMENT_SECONDS
                ):
                    logger.info(
                        "no atmee renderer free for the replacement; asking again",
                        extra={"retry_in": pause},
                    )
                    if retiring and not self._replacing_retiring and not previous_ended:
                        # the retiring renderer left meanwhile: its render ends now
                        await self._end_session()
                        previous_ended = self._ended
                    await _pause(self._stop_start, pause)
                    continue  # a close meanwhile is seen once the token is minted
            break
        info = request.result()
        self.session_info, self.session_id, self._ended = info, info.session_id, False
        if self._outgoing_sid:
            self._replaced_sids.add(self._outgoing_sid)
        self._last_beat = None  # the new renderer's first heartbeat arms the watch
        joined = self._sid_in(room)
        if joined and joined not in self._replaced_sids:
            self._renderer_sid = joined
        elif self._renderer_sid in self._replaced_sids:
            self._renderer_sid = None  # set when its join is reported
        self._route_audio_to_avatar(agent_session, room)
        if self._relay is not None:
            if linked:
                self._relay.renderer_replaced()
            else:
                # this renderer can't continue the lost one's emotions and gestures,
                # and speech sessions must be linked to it again
                self._relay.forget()
                if self._face is not None and not self._face.stopped:
                    self._face.reconnect()
                if self._voice is not None:
                    self._voice._relink()
        if previous_session_id and not previous_ended:
            # a retiring render, or a dead one whose end failed; aclose() waits for it
            self._previous_end_task = asyncio.create_task(
                self._end_session_quietly(previous_session_id)
            )
        logger.info(
            "atmee avatar replaced",
            extra={"session_id": info.session_id, "previous_session_id": previous_session_id},
        )
        self.emit("avatar_replaced", info)

    async def _remove_renderer(self, room: rtc.Room) -> None:
        """Remove the avatar participant from ``room``, as the base ``aclose()`` does."""
        job_ctx = get_job_context(required=False)
        if job_ctx is None or not room.isconnected():
            return
        try:
            await job_ctx.api.room.remove_participant(
                api.RoomParticipantIdentity(room=room.name, identity=self.avatar_identity)
            )
        except Exception as e:
            if isinstance(e, api.TwirpError) and e.code == "not_found":
                return
            logger.warning(
                "failed to remove the atmee avatar participant; it leaves once its render ends",
                extra={"lk.pii.error": str(e), ATTR_ERROR_TYPE: type(e).__name__},
            )

    async def _end_session_quietly(self, session_id: str) -> None:
        try:
            await self._api.end_avatar_session(session_id)
        except Exception as e:
            logger.warning(
                "failed to end a replaced atmee avatar session; it ends when its renderer leaves "
                "the room or at the session's max duration",
                extra={
                    "session_id": session_id,
                    "lk.pii.error": str(e),
                    ATTR_ERROR_TYPE: type(e).__name__,
                },
            )

    def _on_agent_session_close(self, _: Any) -> None:
        if self._aclose_task is None:
            self._aclose_task = asyncio.create_task(self.aclose())

    def _schedule_end(self) -> None:
        if self._end_task is None or self._end_task.done():
            self._end_task = asyncio.create_task(self._end_session())

    async def _settle_closed_start(self, request: asyncio.Future[AvatarSessionInfo]) -> bool:
        """End the session a start closed mid-request opened, once its answer is in.

        Returns:
            Whether the request opened a session.
        """
        await asyncio.wait({request})
        info = None
        if not request.cancelled() and request.exception() is None:
            info = request.result()  # failed or stopped requests opened nothing
        if info is not None:
            self.session_id, self._ended = info.session_id, False
        async with self._close_lock:
            await self._aclose_locked()
        return info is not None

    async def _end_session(self) -> None:
        """Best-effort ``POST /v1/avatar_sessions/{id}/end``.

        Serialized, and marked done only once the API confirmed the end (the
        call is idempotent), so a failed or cancelled attempt can be retried
        by a later :meth:`aclose`.
        """
        async with self._end_lock:
            if self._ended or not self.session_id:
                return
            try:
                await self._api.end_avatar_session(self.session_id)
            except Exception as e:  # never let a failed end break teardown
                if isinstance(e, AtmeeStatusError) and not e.retryable:
                    # unknown or already settled; a retry would not help
                    self._ended = True
                logger.warning(
                    "failed to end atmee avatar session; it ends when the avatar leaves the room "
                    "or at the session's max duration",
                    extra={
                        "session_id": self.session_id,
                        "lk.pii.error": str(e),
                        ATTR_ERROR_TYPE: type(e).__name__,
                    },
                )
                return
            self._ended = True
            logger.debug("atmee avatar session ended", extra={"session_id": self.session_id})

    async def _finish_end(self) -> None:
        # finish an end already in progress before the HTTP client is released
        if self._end_task is not None and not self._end_task.done():
            with contextlib.suppress(Exception):
                await self._end_task
        await self._end_session()

    async def aclose(self) -> None:
        """End the Atmee session and remove the avatar from the room.

        Registered as a job shutdown callback by :meth:`start`; call it
        yourself when running outside a job. Safe to call more than once and
        concurrently (the agent session's ``close`` event also triggers it):
        calls are serialized, so the HTTP session is never closed while
        another call is still ending the render.
        """
        self._closed = True
        self._stop_start.set()
        async with self._close_lock:
            await self._aclose_locked()

    def _requesting(self) -> bool:
        return self._start_request is not None and not self._start_request.done()

    async def _aclose_locked(self) -> None:
        if self._room_for_events is not None:
            self._room_for_events.off("participant_connected", self._on_participant_connected)
            self._room_for_events.off("participant_disconnected", self._on_participant_disconnected)
            self._room_for_events.off("data_received", self._on_data_received)
            self._room_for_events.off("participant_attributes_changed", self._on_attributes_changed)
            self._room_for_events = None
        if self._watch_task is not None:
            await utils.aio.cancel_and_wait(self._watch_task)
            self._watch_task = None
        if self._agent_session_for_events is not None:
            self._agent_session_for_events.off("close", self._on_agent_session_close)
            self._agent_session_for_events.off(
                "conversation_item_added", self._on_conversation_item
            )
            self._agent_session_for_events.off("speech_created", self._on_speech_created)
            self._agent_session_for_events = None
        if self._voice is not None:
            self._voice._detach(self)
            self._voice = None
        if self._audio_output is not None:
            self._audio_output.avatar_lost()
        self._observe_output(None)
        face, self._face = self._face, None
        relay, self._relay = self._relay, None
        if relay is not None:
            await relay.aclose()
        replacing = self._replace_task is not None and not self._replace_task.done()
        if self._requesting() and not replacing:
            # nothing is up before the start's request returns (the face needs the relay);
            # _settle_closed_start() finishes the teardown once the start's request returns
            return
        # in parallel, so the avatar leaves at once even when the end call is slow:
        # at job shutdown the process has only a few seconds
        steps: list[Awaitable[None]] = [super().aclose(), self._finish_end()]
        steps.extend(self._closing_faces)
        if face is not None:
            steps.append(face.aclose())
        if self._previous_end_task is not None:
            steps.append(self._previous_end_task)  # a replaced render's end
        results = await asyncio.gather(*steps, return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                logger.warning("atmee avatar session cleanup step failed", exc_info=result)
        if self._requesting():
            # a replacement's request: the render it opens is ended by _settle_closed_start()
            return
        replacement = self._replace_task
        if replacement is not None and not replacement.done() and not self._replacement_requested:
            # not requested yet: it stops at its next step without asking for a render
            await asyncio.wait({replacement})
        await self._api.aclose()


def _last_sink(audio: AudioOutput | None) -> AudioOutput | None:
    """Return the last sink of an audio output chain."""
    while audio is not None and audio.next_in_chain is not None:
        audio = audio.next_in_chain
    return audio
