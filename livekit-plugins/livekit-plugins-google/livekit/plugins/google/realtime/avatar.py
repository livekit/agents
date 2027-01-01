from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from livekit import rtc
from livekit.agents import utils
from livekit.agents.voice.agent_activity import _SpeechHandleContextVar
from livekit.agents.voice.avatar import AvatarSession as _BaseAvatarSession
from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities

from ..log import logger
from ._avatar_stream import (
    AVATAR_AUDIO_CHANNELS,
    AVATAR_AUDIO_SAMPLE_RATE,
    is_avatar_frame,
    is_speech,
    silent_like,
)
from .realtime_api import RealtimeModel

if TYPE_CHECKING:
    from livekit.agents.voice.agent_session import AgentSession
    from livekit.agents.voice.speech_handle import SpeechHandle

AVATAR_VIDEO_FPS = 24
_MAX_IDLE_BACKLOG = 4
_IDLE_LOOP_FRAMES = AVATAR_VIDEO_FPS
_QUIET_VIDEO_FRAMES = 6
# an audio chunk lasts about one video frame, so a pause counts as idle after as many
_QUIET_AUDIO_FRAMES = _QUIET_VIDEO_FRAMES
_INTERRUPT_TIMEOUT = 5.0
_PUBLISH_RETRY_MIN = 0.5
_PUBLISH_RETRY_MAX = 10.0


class AvatarSession(_BaseAvatarSession[Any]):
    """Publishes the Live Avatar that Gemini Live renders for a `RealtimeModel`.

    With `avatar_config` set, the model streams a lip-synced talking-head video with its
    speech, including idle frames while it listens. This session decodes that stream and
    publishes it from the agent participant as a camera track and a microphone track.

    Example:
        ```python
        model = google.realtime.RealtimeModel(
            model="gemini-3.8-live",
            vertexai=True,
            avatar_config=types.AvatarConfig(avatar_name="Kira"),
        )
        session = AgentSession(llm=model)
        avatar = google.realtime.AvatarSession(model)
        await avatar.start(session, room=ctx.room)
        await session.start(agent=MyAgent(), room=ctx.room)
        ```
    """

    def __init__(
        self,
        model: RealtimeModel,
        *,
        video_queue_size_ms: int = 100,
    ) -> None:
        """
        Args:
            model: The realtime model whose avatar to publish. It must have `avatar_config` set.
            video_queue_size_ms: Size of the video queue of the audio/video synchronizer.
        """
        super().__init__()
        if not utils.is_given(model._opts.avatar_config):
            raise ValueError("the RealtimeModel has no avatar_config")

        self._model = model
        self._video_queue_size_ms = video_queue_size_ms
        # (frame, idle, sequence number)
        self._frame_ch = utils.aio.Chan[tuple[rtc.VideoFrame | rtc.AudioFrame, bool, int]]()
        self._forward_atask: asyncio.Task[None] | None = None
        self._audio_source: rtc.AudioSource | None = None
        self._video_source: rtc.VideoSource | None = None
        self._av_sync: rtc.AVSynchronizer | None = None
        self._audio_muted = False
        self._output_detached = False
        self._quiet_frames = _QUIET_VIDEO_FRAMES
        self._quiet_audio_frames = _QUIET_AUDIO_FRAMES
        self._recent_quiet: deque[rtc.VideoFrame] = deque(maxlen=_QUIET_VIDEO_FRAMES)
        self._idle_frames: deque[rtc.VideoFrame] = deque(maxlen=_IDLE_LOOP_FRAMES)
        self._held_frames: list[rtc.VideoFrame] | None = None
        self._held_index = 0
        # speech queued before this sequence number was cut off by an interruption or detach
        self._push_seq = 0
        self._discard_before = 0
        self._clear_published = False
        # speech that did not come from the avatar stream (say() with a TTS model or supplied
        # audio), as 16-bit mono PCM at the avatar's sample rate, mixed into the published audio
        self._local_audio = bytearray()
        self._local_resampler: rtc.AudioResampler | None = None
        # (sample rate, channels) the resampler was built for
        self._local_format: tuple[int, int] | None = None
        # every session of the model is closed, so no stream carries scripted speech
        self._model_stopped = False
        self._warned_model_stopped = False
        self._streams_started = 0
        self._publications: list[rtc.LocalTrackPublication] = []
        self._playout: _AvatarPlayoutOutput | None = None
        self._previous_audio_tail: AudioOutput | None = None

    @property
    def avatar_identity(self) -> str:
        # the avatar is published by the agent participant itself
        if self._room is None:
            raise RuntimeError("AvatarSession has not been started")
        return self._room.local_participant.identity

    @property
    def provider(self) -> str:
        return "google"

    async def start(self, agent_session: AgentSession, room: rtc.Room) -> None:
        """Attach to the model and route the session's audio output through the avatar.

        Call it before `AgentSession.start()`. The tracks are published when the first video
        frame arrives.

        Args:
            agent_session: The session that runs the model passed to the constructor.
            room: The room to publish the avatar to.
        """
        if self._model._avatar_session not in (None, self):
            raise RuntimeError("another AvatarSession is already publishing this model")
        if self._forward_atask is not None:
            raise RuntimeError("AvatarSession has already been started")

        await super().start(agent_session, room)
        self._model._avatar_session = self
        self._forward_atask = asyncio.create_task(
            self._forward_frames(room), name="gemini-avatar-forward"
        )
        self._previous_audio_tail = _audio_tail(agent_session.output.audio)
        if getattr(agent_session, "_started", False) and self._previous_audio_tail is not None:
            logger.warning(
                "the Gemini avatar was started after AgentSession.start(); the session's own "
                "audio track stays published next to the avatar's and is silent while the "
                "avatar runs. Start the avatar first, or start the session with "
                "RoomOptions(audio_output=False)"
            )
        self._playout = _AvatarPlayoutOutput(self)
        agent_session.output.replace_audio_tail(self._playout)

    async def aclose(self) -> None:
        """Detach from the model and stop publishing the avatar."""
        if self._model._avatar_session is self:
            self._model._avatar_session = None
        self._frame_ch.close()
        if self._forward_atask:
            await utils.aio.cancel_and_wait(self._forward_atask)
            self._forward_atask = None
        playout, self._playout = self._playout, None
        agent_session = self._agent_session
        if playout and agent_session and _audio_tail(agent_session.output.audio) is playout:
            hand_back = _once(lambda: self._hand_back_audio(agent_session, playout))
            deferred = False
            if playout._started_at is not None:
                # a reply the avatar is playing ends with it, like an interruption, so the
                # next output only ever starts at a new reply
                deferred = await self._end_reply(agent_session, playout, hand_back)
            if not deferred:
                hand_back()
        if self._room and self._room.isconnected():
            for publication in self._publications:
                await self._room.local_participant.unpublish_track(publication.sid)
        self._publications.clear()
        # the playout output can stay in the session's chain, so it must not reach these again
        av_sync, self._av_sync = self._av_sync, None
        audio_source, self._audio_source = self._audio_source, None
        video_source, self._video_source = self._video_source, None
        if av_sync:
            await av_sync.aclose()
        if audio_source:
            await audio_source.aclose()
        if video_source:
            await video_source.aclose()
        # the base class removes avatar_identity from the room, which here is the agent itself
        room, self._room = self._room, None
        if room:
            room.off("connection_state_changed", self._on_connection_state_changed)
        await super().aclose()

    def _restore_audio_output(self) -> None:
        # Audio restoration is handled by _hand_back_audio() (including deferred hand-back
        # from _end_reply() when closing mid-reply from a tool call).
        pass

    def _hand_back_audio(self, agent_session: AgentSession, playout: _AvatarPlayoutOutput) -> None:
        """Route the session's audio back to where it went before the avatar started."""
        output = agent_session.output
        if _audio_tail(output.audio) is not playout:
            return
        if self._previous_audio_tail:
            # the model's speech still reaches the generation, so the session can play it
            output.replace_audio_tail(self._previous_audio_tail)
        else:
            # the session had no audio output: its room audio was off, or it started after
            # the avatar and so published none
            output.audio = None

    async def _end_reply(
        self,
        agent_session: AgentSession,
        playout: _AvatarPlayoutOutput,
        hand_back: Callable[[], None],
    ) -> bool:
        """Interrupt the reply playing on the avatar and hand the audio back as it ends.

        Only that reply is interrupted, so speech queued behind it still plays. The audio is
        handed back the moment the reply's playout ends, before the queued speech can start,
        so the queued speech starts on the restored output and none of the reply follows it.

        Returns True when the hand back waits for the reply to stop sending audio.
        """
        speech = playout._speech or agent_session.current_speech
        # closed from a function tool of that speech, which cannot wait on itself
        own = speech is not None and speech is _SpeechHandleContextVar.get(None)
        if own and playout._capturing:
            # the speech goes on to the tool's reply and keeps sending the rest of this one
            # (on Vertex the call comes about 2 s before the end of its sentence). The rest
            # is dropped here, and the audio is handed back once the speech stops sending
            # it, so none of it reaches the restored output
            playout._drop_rest_of_segment(hand_back)
            return True

        ended = asyncio.get_running_loop().create_future()

        def _on_reply_ended() -> None:
            hand_back()
            if not ended.done():
                ended.set_result(None)

        playout._on_segment_finished = _on_reply_ended
        try:
            if speech is not None and not speech.done() and not own:
                speech.interrupt(force=True)
                try:
                    await asyncio.wait_for(asyncio.shield(ended), _INTERRUPT_TIMEOUT)
                except asyncio.TimeoutError:
                    logger.warning("the reply did not stop in time while closing the avatar")
            if not ended.done():
                # no speech to interrupt, or it did not stop in time: end the playout here
                playout.clear_buffer()
        finally:
            playout._on_segment_finished = None
        return False

    def _push_frame(self, frame: rtc.VideoFrame | rtc.AudioFrame) -> None:
        if self._frame_ch.closed:
            return
        silenced = self._audio_muted or self._output_detached
        if isinstance(frame, rtc.AudioFrame):
            if is_speech(frame):
                self._quiet_frames = 0
                self._quiet_audio_frames = 0
                self._recent_quiet.clear()
            else:
                self._quiet_audio_frames += 1
            # like video, audio is idle only after a run of quiet frames, so a pause between
            # words is kept in the audio whenever its video is
            idle = self._quiet_audio_frames > _QUIET_AUDIO_FRAMES
            if silenced:
                frame = silent_like(frame)
        else:
            self._quiet_frames += 1
            idle = self._quiet_frames > _QUIET_VIDEO_FRAMES
            if idle:
                # a frame joins the idle loop only once quiet frames follow it too, so the
                # first frames of a reply never do
                if len(self._recent_quiet) == _QUIET_VIDEO_FRAMES:
                    self._idle_frames.append(self._recent_quiet[0])
                self._recent_quiet.append(frame)
            if silenced and not idle and self._idle_frames:
                # the server keeps rendering speech it was asked to stop, so show the
                # avatar listening instead of mouthing words nobody can hear
                frame = self._next_held_frame()
            else:
                self._held_frames = None
        self._frame_ch.send_nowait((frame, idle, self._push_seq))
        self._push_seq += 1

    def _next_held_frame(self) -> rtc.VideoFrame:
        if self._held_frames is None:
            self._held_frames = list(self._idle_frames)
            self._held_index = 0
        frames = self._held_frames
        period = max(2 * len(frames) - 2, 1)
        position = self._held_index % period
        self._held_index += 1
        return frames[position if position < len(frames) else period - position]

    def _set_audio_muted(self, muted: bool) -> None:
        self._audio_muted = muted

    def _set_output_detached(self, detached: bool) -> None:
        self._output_detached = detached

    def _discard_queued_speech(self) -> None:
        """Silence the speech that is queued but not yet heard, keeping the idle stream."""
        self._discard_before = self._push_seq
        self._local_audio.clear()
        self._local_resampler = None
        self._local_format = None
        if self._audio_source:
            self._audio_source.clear_queue()
        # the synchronizer's video queue is cleared by the forwarding task
        self._clear_published = True

    def _push_local_audio(self, frame: rtc.AudioFrame) -> None:
        if self._frame_ch.closed:
            return
        if self._model_stopped:
            # scripted speech is only ever carried by frames of the model's stream
            if not self._warned_model_stopped:
                self._warned_model_stopped = True
                logger.warning(
                    "the Gemini avatar's model has no running session, so this speech is not "
                    "heard. Every agent of an AgentSession with a Gemini avatar must use the "
                    "avatar's RealtimeModel"
                )
            return
        if frame.sample_rate == AVATAR_AUDIO_SAMPLE_RATE:
            self._flush_local_resampler()
            self._append_local_audio([frame])
            return
        audio_format = (frame.sample_rate, frame.num_channels)
        if self._local_resampler is None or self._local_format != audio_format:
            # a resampler is set up for one input format
            self._flush_local_resampler()
            self._local_resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate,
                output_rate=AVATAR_AUDIO_SAMPLE_RATE,
                num_channels=frame.num_channels,
            )
            self._local_format = audio_format
        self._append_local_audio(self._local_resampler.push(frame))

    def _flush_local_resampler(self) -> None:
        """Queue what the resampler still holds of the scripted speech, and drop it."""
        resampler, self._local_resampler = self._local_resampler, None
        self._local_format = None
        if resampler is not None:
            self._append_local_audio(resampler.flush())

    def _append_local_audio(self, frames: list[rtc.AudioFrame]) -> None:
        for f in frames:
            samples = np.frombuffer(f.data, dtype=np.int16)
            if f.num_channels > 1:
                samples = samples.reshape(-1, f.num_channels).mean(axis=1).astype(np.int16)
            self._local_audio += samples.tobytes()

    def _on_stream_started(self) -> None:
        """A Live connection starts a new avatar stream, which shares no state with the last."""
        self._streams_started += 1
        self._quiet_frames = _QUIET_VIDEO_FRAMES
        self._quiet_audio_frames = _QUIET_AUDIO_FRAMES
        self._recent_quiet.clear()
        self._held_frames = None
        if self._streams_started > 1:
            # scripted speech waits for stream frames to carry it. The part its playout clock
            # already passed during the reconnect must not be heard late, over what follows
            remaining = self._playout._remaining() if self._playout else 0.0
            keep = int(remaining * AVATAR_AUDIO_SAMPLE_RATE) * 2
            if keep < len(self._local_audio):
                del self._local_audio[: len(self._local_audio) - keep]

    def _on_model_session_opened(self) -> None:
        self._model_stopped = False
        self._warned_model_stopped = False

    def _on_model_sessions_closed(self) -> None:
        # after a handoff to an agent that uses another model, nothing can carry speech
        self._model_stopped = True
        self._local_audio.clear()
        self._local_resampler = None
        self._local_format = None

    def _mix_local_audio(self, frame: rtc.AudioFrame) -> rtc.AudioFrame:
        size = min(len(frame.data) * 2, len(self._local_audio))
        local = np.frombuffer(bytes(self._local_audio[:size]), dtype=np.int16)
        del self._local_audio[:size]
        samples = np.frombuffer(frame.data, dtype=np.int16).astype(np.int32)
        samples[: local.size] += local
        return rtc.AudioFrame(
            data=np.clip(samples, -32768, 32767).astype(np.int16).tobytes(),
            sample_rate=frame.sample_rate,
            num_channels=frame.num_channels,
            samples_per_channel=frame.samples_per_channel,
        )

    @utils.log_exceptions(logger=logger)
    async def _forward_frames(self, room: rtc.Room) -> None:
        # a failed publish or push must not end the avatar for the rest of the session
        publish_retry = 0.0
        publish_at = 0.0
        push_failed = False
        try:
            async for frame, idle, seq in self._frame_ch:
                if self._clear_published:
                    self._clear_published = False
                    if self._av_sync:
                        await self._av_sync.clear_queue()
                if seq < self._discard_before and not idle:
                    # queued before an interruption or detach, which already ended its playout
                    if isinstance(frame, rtc.AudioFrame):
                        frame = silent_like(frame)
                    elif self._idle_frames:
                        frame = self._next_held_frame()
                    # nothing of it is left to play, so it must not delay what follows
                    idle = True
                # scripted speech rides on the idle stream, video included, so neither half
                # of it may be dropped from a backlog while the speech plays
                local_speech = bool(self._local_audio)
                if self._av_sync is None:
                    if not isinstance(frame, rtc.VideoFrame) or time.monotonic() < publish_at:
                        # nothing is published before the first video frame sets the size
                        continue
                    if not room.isconnected():
                        # AgentSession.start() can connect the room after the first frame
                        # decodes; the frames wait in the channel until it is connected
                        await _wait_until_connected(room)
                    try:
                        await self._publish_tracks(room, frame.width, frame.height)
                    except Exception:
                        if publish_retry == 0.0:
                            logger.exception("failed to publish the Gemini avatar, retrying")
                        publish_retry = min(
                            max(publish_retry * 2, _PUBLISH_RETRY_MIN), _PUBLISH_RETRY_MAX
                        )
                        publish_at = time.monotonic() + publish_retry
                        continue
                    if publish_retry:
                        logger.info("published the Gemini avatar after retrying")
                    publish_retry = 0.0
                elif idle and not local_speech and self._frame_ch.qsize() > _MAX_IDLE_BACKLOG:
                    # the synchronizer plays in real time, so a burst (such as the decoder's
                    # probe window) would otherwise remain as a permanent delay
                    continue
                if local_speech and isinstance(frame, rtc.AudioFrame):
                    frame = self._mix_local_audio(frame)
                assert self._av_sync is not None
                try:
                    await self._av_sync.push(frame)
                except Exception:
                    if not push_failed:
                        logger.exception("failed to push a Gemini avatar frame")
                    push_failed = True
                else:
                    push_failed = False
        finally:
            self._frame_ch.close()

    async def _publish_tracks(self, room: rtc.Room, width: int, height: int) -> None:
        audio_source = rtc.AudioSource(
            sample_rate=AVATAR_AUDIO_SAMPLE_RATE,
            num_channels=AVATAR_AUDIO_CHANNELS,
            queue_size_ms=self._video_queue_size_ms,
        )
        video_source = rtc.VideoSource(width=width, height=height)
        av_sync = rtc.AVSynchronizer(
            audio_source=audio_source,
            video_source=video_source,
            video_fps=AVATAR_VIDEO_FPS,
            video_queue_size_ms=self._video_queue_size_ms,
        )
        publications: list[rtc.LocalTrackPublication] = []
        try:
            audio_track = rtc.LocalAudioTrack.create_audio_track("avatar_audio", audio_source)
            publications.append(
                await room.local_participant.publish_track(
                    audio_track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
                )
            )
            video_track = rtc.LocalVideoTrack.create_video_track("avatar_video", video_source)
            publications.append(
                await room.local_participant.publish_track(
                    video_track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_CAMERA)
                )
            )
        except BaseException:
            # a retry publishes both tracks again, so none of this attempt may stay
            for publication in publications:
                try:
                    await room.local_participant.unpublish_track(publication.sid)
                except Exception:
                    logger.debug("failed to unpublish a Gemini avatar track", exc_info=True)
            await av_sync.aclose()
            await audio_source.aclose()
            await video_source.aclose()
            raise
        self._audio_source, self._video_source, self._av_sync = audio_source, video_source, av_sync
        self._publications.extend(publications)


class _AvatarPlayoutOutput(AudioOutput):
    """Tracks playout of the model's speech for the AgentSession.

    The model's speech is already part of the avatar stream, which `AvatarSession` publishes
    as it arrives. This output reports when each segment plays and how far it got, so that
    transcripts, agent state, and interruptions keep working. Other speech, such as
    `session.say()` with a TTS model or supplied audio, is not in the avatar stream, so it is
    mixed into the avatar's audio track (the avatar does not lip-sync it).
    """

    def __init__(self, avatar: AvatarSession) -> None:
        super().__init__(
            label="GeminiLiveAvatar",
            capabilities=AudioOutputCapabilities(pause=False),
            sample_rate=AVATAR_AUDIO_SAMPLE_RATE,
        )
        self._avatar = avatar
        self._started_at: float | None = None
        self._pushed_duration = 0.0
        self._finish_handle: asyncio.TimerHandle | None = None
        # the speech playing the current segment, and a call to make once that segment ends
        self._speech: SpeechHandle | None = None
        self._on_segment_finished: Callable[[], None] | None = None
        # whether a segment is being captured, and a call to make once its source stops
        # sending it, while the rest of it is dropped
        self._capturing = False
        self._on_dropped: Callable[[], None] | None = None

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        self._capturing = True
        if self._on_dropped is not None:
            # the avatar closed during this segment, which already ended
            return
        from_avatar = is_avatar_frame(frame)
        if not from_avatar and not self._avatar._output_detached:
            # the forwarder keeps sending to a detached sink, which must stay silent
            self._avatar._push_local_audio(frame)
        if self._started_at is None:
            if from_avatar:
                # scripted speech is mixed in after the mute, so it plays either way.
                # Unmuting for it would bring back a reply the server is still rendering
                # after it was interrupted here
                self._avatar._set_audio_muted(False)
            self._started_at = time.time()
            self._speech = _SpeechHandleContextVar.get(None)
            self.on_playback_started(created_at=self._started_at)
        self._pushed_duration += frame.duration

    def flush(self) -> None:
        super().flush()
        self._capturing = False
        if self._end_drop():
            return
        # the end of the segment's scripted speech is still in the resampler
        self._avatar._flush_local_resampler()
        if self._started_at is None:
            return
        remaining = self._started_at + self._pushed_duration - time.time()
        if self._finish_handle:
            self._finish_handle.cancel()
        self._finish_handle = asyncio.get_running_loop().call_later(
            max(remaining, 0.0), self._finish, self._pushed_duration, False
        )

    def clear_buffer(self) -> None:
        # the server keeps rendering the reply until it detects the interruption itself,
        # so silence it locally until the next reply plays
        self._avatar._set_audio_muted(True)
        self._avatar._discard_queued_speech()
        if self._started_at is not None:
            position = min(time.time() - self._started_at, self._pushed_duration)
            self._finish(position, True)
        # an interruption stops the speech sending the dropped segment
        self._end_drop()

    def _drop_rest_of_segment(self, on_dropped: Callable[[], None]) -> None:
        """End the segment being captured now, drop the rest of it, and call on_dropped once
        its source stops sending it (flushes or clears)."""
        self.clear_buffer()
        self._on_dropped = on_dropped

    def _end_drop(self) -> bool:
        if self._on_dropped is None:
            return False
        on_dropped, self._on_dropped = self._on_dropped, None
        on_dropped()
        return True

    def on_attached(self) -> None:
        super().on_attached()
        self._avatar._set_output_detached(False)

    def on_detached(self) -> None:
        super().on_detached()
        self._avatar._set_output_detached(True)
        self._avatar._discard_queued_speech()

    def _remaining(self) -> float:
        """How much of the playing segment its clock has still to play, in seconds."""
        if self._started_at is None:
            return 0.0
        return max(self._started_at + self._pushed_duration - time.time(), 0.0)

    def _finish(self, position: float, interrupted: bool) -> None:
        if self._finish_handle:
            self._finish_handle.cancel()
            self._finish_handle = None
        self._started_at = None
        self._pushed_duration = 0.0
        self._speech = None
        self.on_playback_finished(playback_position=position, interrupted=interrupted)
        if self._on_segment_finished:
            # the segment is over and the next one cannot have started yet
            on_finished, self._on_segment_finished = self._on_segment_finished, None
            on_finished()


def _once(fn: Callable[[], None]) -> Callable[[], None]:
    called = False

    def _call() -> None:
        nonlocal called
        if not called:
            called = True
            fn()

    return _call


async def _wait_until_connected(room: rtc.Room) -> None:
    connected = asyncio.Event()

    def _on_state_changed(_: Any) -> None:
        if room.isconnected():
            connected.set()

    room.on("connection_state_changed", _on_state_changed)
    try:
        if not room.isconnected():
            await connected.wait()
    finally:
        room.off("connection_state_changed", _on_state_changed)


def _audio_tail(output: AudioOutput | None) -> AudioOutput | None:
    while output is not None and output.next_in_chain is not None:
        output = output.next_in_chain
    return output
