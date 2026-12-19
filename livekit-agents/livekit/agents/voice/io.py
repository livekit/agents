from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Literal

from livekit import rtc

from .. import llm, stt
from ..log import logger
from ..types import FlushSentinel, TimedString as TimedString
from .agent import ModelSettings

# TODO(theomonnom): can those types be simplified?
STTNode = Callable[
    [AsyncIterable[rtc.AudioFrame], ModelSettings],
    AsyncIterable[stt.SpeechEvent | str]
    | None
    | Awaitable[AsyncIterable[stt.SpeechEvent | str] | None],
]
LLMNode = Callable[
    [
        llm.ChatContext,
        list[llm.Tool],
        ModelSettings,
    ],
    AsyncIterable[llm.ChatChunk | str | FlushSentinel]
    | str
    | llm.ChatChunk
    | None
    | Awaitable[AsyncIterable[llm.ChatChunk | str | FlushSentinel] | str | llm.ChatChunk | None],
]
TTSNode = Callable[
    [AsyncIterable[str], ModelSettings],
    AsyncIterable[rtc.AudioFrame] | None | Awaitable[AsyncIterable[rtc.AudioFrame] | None],
]


class AudioInput:
    def __init__(self, *, label: str, source: AudioInput | None = None) -> None:
        self.__label = label
        self.__source = source

    def __aiter__(self) -> AsyncIterator[rtc.AudioFrame]:
        return self

    @property
    def label(self) -> str:
        return self.__label

    @property
    def source(self) -> AudioInput | None:
        return self.__source

    async def __anext__(self) -> rtc.AudioFrame:
        if self.source:
            return await self.source.__anext__()

        raise NotImplementedError

    def on_attached(self) -> None:
        if self.source:
            self.source.on_attached()

    def on_detached(self) -> None:
        if self.source:
            self.source.on_detached()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(label={self.label!r}, source={self.source!r})"


class VideoInput:
    def __init__(self, *, label: str, source: VideoInput | None = None) -> None:
        self.__source = source
        self.__label = label

    def __aiter__(self) -> AsyncIterator[rtc.VideoFrame]:
        return self

    @property
    def label(self) -> str:
        return self.__label

    @property
    def source(self) -> VideoInput | None:
        return self.__source

    async def __anext__(self) -> rtc.VideoFrame:
        if self.source:
            return await self.source.__anext__()

        raise NotImplementedError

    def on_attached(self) -> None:
        if self.source:
            self.source.on_attached()

    def on_detached(self) -> None:
        if self.source:
            self.source.on_detached()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(label={self.label!r}, source={self.source!r})"


@dataclass
class PlaybackFinishedEvent:
    playback_position: float
    """How much of the audio was played back"""
    interrupted: bool
    """Interrupted is True if playback was interrupted (clear_buffer() was called)"""
    synchronized_transcript: str | None = None
    """Transcript synced with playback; may be partial if the audio was interrupted
    When None, the transcript is not synchronized with the playback"""


class _CaptureCancelledEvent(PlaybackFinishedEvent):
    """A capture canceled before the sink accepted any audio."""


@dataclass
class PlaybackStartedEvent:
    created_at: float
    """The timestamp (time.time())when the playback started"""


@dataclass
class PlaybackProgressedEvent:
    """A stretch of the current segment that has played.

    Reported once the audio can no longer be discarded, so it is never revised.
    """

    started_at: float
    """The timestamp (time.time()) at which this stretch began to play"""
    offset: float
    """Where it starts in the audio captured for the current segment"""
    duration: float
    """How much of it played"""


@dataclass
class AudioOutputCapabilities:
    pause: bool


class AudioOutput(
    ABC, rtc.EventEmitter[Literal["playback_finished", "playback_started", "playback_progressed"]]
):
    def __init__(
        self,
        *,
        label: str,
        capabilities: AudioOutputCapabilities,
        next_in_chain: AudioOutput | None = None,
        sample_rate: int | None = None,
    ) -> None:
        """
        Args:
            sample_rate: The sample rate required by the audio sink, if None, any sample rate is accepted
        """  # noqa: E501
        super().__init__()
        self._sample_rate = sample_rate
        self.__label = label
        self.__capturing = False
        self.__playback_finished_event = asyncio.Event()
        self._capabilities = capabilities

        self.__playback_segments_count = 0
        self.__playback_finished_count = 0
        self.__last_playback_ev: PlaybackFinishedEvent = PlaybackFinishedEvent(
            playback_position=0, interrupted=False
        )

        # auto-wrap a bare leaf with a _AudioSinkProxy so the leaf can be
        # hot-swapped later without disturbing wrappers above
        if (
            next_in_chain is not None
            and next_in_chain.next_in_chain is None
            and not isinstance(next_in_chain, _AudioSinkProxy)
        ):
            next_in_chain = _AudioSinkProxy(next_in_chain)

        self._next_in_chain: AudioOutput | None = next_in_chain
        if next_in_chain is not None:
            next_in_chain.on("playback_finished", self._dispatch_playback_finished)
            next_in_chain.on("playback_started", self._forward_next_playback_started)
            next_in_chain.on("playback_progressed", self._forward_next_playback_progressed)

    def _dispatch_playback_finished(self, ev: PlaybackFinishedEvent) -> None:
        if isinstance(ev, _CaptureCancelledEvent):
            # Wrappers can count a capture before or after handing it to the sink.
            # Carry the cancellation through wrappers that never counted it.
            self.__record_playback_finished(ev)
            self.emit("playback_finished", ev)
            return
        self._forward_next_playback_finished(ev)

    def _forward_next_playback_finished(self, ev: PlaybackFinishedEvent) -> None:
        self.on_playback_finished(
            interrupted=ev.interrupted,
            playback_position=ev.playback_position,
            synchronized_transcript=ev.synchronized_transcript,
        )

    def _forward_next_playback_started(self, ev: PlaybackStartedEvent) -> None:
        self.on_playback_started(created_at=ev.created_at)

    def _forward_next_playback_progressed(self, ev: PlaybackProgressedEvent) -> None:
        self.on_playback_progressed(
            started_at=ev.started_at, offset=ev.offset, duration=ev.duration
        )

    @property
    def label(self) -> str:
        return self.__label

    @property
    def next_in_chain(self) -> AudioOutput | None:
        return self._next_in_chain

    def on_playback_started(self, *, created_at: float) -> None:
        self.emit("playback_started", PlaybackStartedEvent(created_at=created_at))

    def on_playback_progressed(self, *, started_at: float, offset: float, duration: float) -> None:
        """Report a stretch of the current segment that has played.

        Sinks that own their playback device report one run at a time; one that reports
        nothing is described by its segment endpoints instead.
        """
        self.emit(
            "playback_progressed",
            PlaybackProgressedEvent(started_at=started_at, offset=offset, duration=duration),
        )

    def on_playback_finished(
        self,
        *,
        playback_position: float,
        interrupted: bool,
        synchronized_transcript: str | None = None,
    ) -> None:
        """
        Developers building audio sinks must call this method when a playback/segment is finished.
        Segments are segmented by calls to flush() or clear_buffer()
        """

        ev = PlaybackFinishedEvent(
            playback_position=playback_position,
            interrupted=interrupted,
            synchronized_transcript=synchronized_transcript,
        )
        if not self.__record_playback_finished(ev):
            logger.warning(
                "playback_finished called more times than playback segments were captured"
            )
            return

        self.emit("playback_finished", ev)

    def __record_playback_finished(self, ev: PlaybackFinishedEvent) -> bool:
        if self.__playback_finished_count >= self.__playback_segments_count:
            return False
        self.__playback_finished_count += 1
        self.__playback_finished_event.set()
        self.__last_playback_ev = ev
        return True

    def _mark_input_truncated(self) -> None:
        """Mark the segment about to be flushed as cut short by its source, not by the user."""
        if self._next_in_chain is not None:
            self._next_in_chain._mark_input_truncated()

    async def wait_for_playout(self) -> PlaybackFinishedEvent:
        """
        Wait for the past audio segments to finish playing out.

        Returns:
            PlaybackFinishedEvent: The event that was emitted when the audio finished playing out
            (only the last segment information)
        """
        target = self.__playback_segments_count

        while self.__playback_finished_count < target:
            await self.__playback_finished_event.wait()
            self.__playback_finished_event.clear()

        return self.__last_playback_ev

    def _reset_playback_count(self) -> None:
        self.__playback_segments_count = 0
        self.__playback_finished_count = 0

    @property
    def _pending_playback_count(self) -> int:
        """Number of captured segments that haven't reported playback_finished yet."""
        return self.__playback_segments_count - self.__playback_finished_count

    @property
    def captured_playout_segments(self) -> int:
        """Number of playback segments accepted by ``capture_frame``."""
        return self.__playback_segments_count

    @property
    def sample_rate(self) -> int | None:
        """The sample rate required by the audio sink, if None, any sample rate is accepted"""
        return self._sample_rate

    @property
    def can_pause(self) -> bool:
        return self._capabilities.pause and (not self.next_in_chain or self.next_in_chain.can_pause)

    @abstractmethod
    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        """Capture an audio frame for playback, frames can be pushed faster than real-time"""
        if not self.__capturing:
            self.__capturing = True
            self.__playback_segments_count += 1

    @abstractmethod
    def flush(self) -> None:
        """Flush any buffered audio, marking the current playback/segment as complete"""
        self.__capturing = False

    @abstractmethod
    def clear_buffer(self) -> None:
        """Clear the buffer, stopping playback immediately"""

    def on_attached(self) -> None:
        if self.next_in_chain:
            self.next_in_chain.on_attached()

    def on_detached(self) -> None:
        if self.next_in_chain:
            self.next_in_chain.on_detached()

    def pause(self) -> None:
        """Pause the audio playback"""
        if self.next_in_chain:
            self.next_in_chain.pause()

    def resume(self) -> None:
        """Resume the audio playback"""
        if self.next_in_chain:
            self.next_in_chain.resume()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(label={self.label!r}, next={self.next_in_chain!r})"


class _AudioSinkProxy(AudioOutput):
    """Stable swap point at the bottom of an audio wrapper chain.

    Wrappers above hold a reference to the proxy; the actual sink lives in
    ``next_in_chain`` and can be replaced via :meth:`set_next_in_chain` without
    disturbing them.
    """

    def __init__(self, next_in_chain: AudioOutput) -> None:
        super().__init__(
            label="AudioSinkProxy",
            capabilities=AudioOutputCapabilities(pause=True),
            next_in_chain=None,
        )
        # whether the wrapper above us has attached the proxy; set_next_in_chain
        # uses this to decide if a new/old downstream should be notified
        self._attached = False
        self._capturing = False
        self._pushed_duration: float = 0.0
        # the current sink counts from its own zero; these place its runs in the segment
        self._offset_base: float = 0.0
        # how far the current sink said it played, None while it has reported nothing
        self._sink_played: float | None = None
        self._sink_started_at: float | None = None
        self._segment_playback_position: float = 0.0
        # whether the current sink received frames for the open capture, and how many
        # pending proxy segments it owns (flushed or open)
        self._sink_capturing = False
        self._sink_pending_segments = 0

        self.set_next_in_chain(next_in_chain)

    @property
    def next_in_chain(self) -> AudioOutput | None:
        return self._next_in_chain

    def on_attached(self) -> None:
        self._attached = True
        super().on_attached()

    def on_detached(self) -> None:
        self._attached = False
        super().on_detached()

    def set_next_in_chain(self, new: AudioOutput | None) -> None:
        """Replace the downstream sink, transferring playback listeners
        and on_attached/on_detached state. Pass ``None`` to detach the
        current sink while keeping the proxy parked for a later swap.
        """
        if new is self._next_in_chain:
            return

        old = self._next_in_chain
        old_capturing = self._sink_capturing
        old_pending = self._sink_pending_segments
        played = 0.0
        prev_offset_base = self._offset_base
        flushed_to_finish = 0
        flushed_finish_pos = 0.0

        if old is not None:
            # a clear can finish a segment that is not over, and that call is the proxy's
            old.off("playback_finished", self._dispatch_playback_finished)
            old.off("playback_started", self._forward_next_playback_started)
            if old_capturing:
                # a sink ends a segment when it is flushed, and nothing flushes this one
                # once it is detached, so a clear alone leaves it open and holding audio
                old.flush()
            if old_pending > 0:
                old.clear_buffer()
            # progress only observes, so the clear is still the sink's last word
            old.off("playback_progressed", self._forward_next_playback_progressed)

            if old_pending > 0:
                # where the old sink got to: what it reported, else what it was given capped by how
                # long it has been playing; a sink that never said playback started played nothing
                if self._sink_played is not None:
                    played = self._sink_played
                elif self._sink_started_at is not None:
                    played = max(
                        0.0,
                        min(
                            self._pushed_duration - self._offset_base,
                            time.time() - self._sink_started_at,
                        ),
                    )
                    # it cannot be asked once detached, so the assumed run is placed for it, unless
                    # the recorder has the whole segment to place
                    if self._pending_playback_count > 0 and (self._capturing or self._offset_base):
                        self._report_run(played)

                if played > 0:
                    self._segment_playback_position = prev_offset_base + played

                # already-flushed segments owned by the old sink will never be reported by the
                # new one; finish them as interrupted so wait_for_playout() doesn't hang.
                # An open segment is left to finish on flush() (or continue on the new sink).
                open_owned = 1 if (self._capturing and old_capturing) else 0
                max_flushed = (
                    max(0, self._pending_playback_count - 1)
                    if self._capturing
                    else self._pending_playback_count
                )
                flushed_to_finish = min(old_pending - open_owned, max_flushed)
                if open_owned == 0 and flushed_to_finish > 0:
                    flushed_finish_pos = self._segment_playback_position
                    self._segment_playback_position = 0.0

            self._sink_capturing = False
            self._sink_pending_segments = 0
            self._sink_played = None
            self._sink_started_at = None
            if self._capturing:
                # the new sink counts from its own zero, this far into the segment
                self._offset_base = self._pushed_duration

            if self._attached:
                old.on_detached()

        self._next_in_chain = new

        if new is not None:
            if old is None and self._capturing:
                self._offset_base = self._pushed_duration
                self._sink_played = None
                self._sink_started_at = None
            new.on("playback_finished", self._dispatch_playback_finished)
            new.on("playback_started", self._forward_next_playback_started)
            new.on("playback_progressed", self._forward_next_playback_progressed)
            if self._attached:
                new.on_attached()

        if flushed_to_finish > 0:
            for idx in range(flushed_to_finish):
                pos = flushed_finish_pos if idx == flushed_to_finish - 1 else 0.0
                self.on_playback_finished(playback_position=pos, interrupted=True)

    def _report_run(self, duration: float) -> None:
        """Report a run the current sink played but never reported itself.

        A sink that never said playback started has nothing to place: nothing reached it.
        """
        if duration <= 0 or self._sink_started_at is None:
            return

        self.on_playback_progressed(
            started_at=self._sink_started_at, offset=self._offset_base, duration=duration
        )

    def _dispatch_playback_finished(self, ev: PlaybackFinishedEvent) -> None:
        if self._pending_playback_count > 0 and self._sink_pending_segments > 0:
            self._sink_pending_segments -= 1
        super()._dispatch_playback_finished(ev)

    def _forward_next_playback_started(self, ev: PlaybackStartedEvent) -> None:
        self._sink_started_at = ev.created_at
        super()._forward_next_playback_started(ev)

    def _forward_next_playback_progressed(self, ev: PlaybackProgressedEvent) -> None:
        self._sink_played = ev.offset + ev.duration
        super()._forward_next_playback_progressed(replace(ev, offset=self._offset_base + ev.offset))

    def _forward_next_playback_finished(self, ev: PlaybackFinishedEvent) -> None:
        if self._offset_base and self._sink_played is None:
            # all it said is how much played; the offset is the segment's to supply
            self._report_run(ev.playback_position)

        super()._forward_next_playback_finished(ev)

    @property
    def sample_rate(self) -> int | None:
        return self._next_in_chain.sample_rate if self._next_in_chain is not None else None

    @property
    def can_pause(self) -> bool:
        return self._next_in_chain.can_pause if self._next_in_chain is not None else False

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        if not self._capturing:
            self._capturing = True
            self._pushed_duration = 0.0
            self._offset_base = 0.0
            self._sink_played = None
            self._sink_started_at = None
            self._segment_playback_position = 0.0

        await super().capture_frame(frame)
        # counted before the handover, so a swap during it keeps the frame on the old sink
        self._pushed_duration += frame.duration
        sink = self._next_in_chain
        if sink is None:
            return
        if not self._sink_capturing:
            self._sink_capturing = True
            if self._pending_playback_count > self._sink_pending_segments:
                self._sink_pending_segments += 1
        await sink.capture_frame(frame)

    def flush(self) -> None:
        was_capturing = self._capturing
        sink_was_capturing = self._sink_capturing
        super().flush()
        self._capturing = False
        self._sink_capturing = False

        if sink_was_capturing and self._next_in_chain is not None:
            self._next_in_chain.flush()
        elif self._pending_playback_count > self._sink_pending_segments:
            pos = self._segment_playback_position
            self._segment_playback_position = 0.0
            self.on_playback_finished(playback_position=pos, interrupted=True)
        elif (
            not was_capturing
            and self._next_in_chain is not None
            and self._sink_pending_segments == 0
        ):
            self._next_in_chain.flush()

    def clear_buffer(self) -> None:
        if self._next_in_chain is not None and self._sink_pending_segments > 0:
            self._next_in_chain.clear_buffer()
        elif self._pending_playback_count > self._sink_pending_segments:
            pos = self._segment_playback_position
            self._segment_playback_position = 0.0
            self.on_playback_finished(playback_position=pos, interrupted=True)
        elif self._next_in_chain is not None:
            self._next_in_chain.clear_buffer()


class TextOutput(ABC):
    def __init__(self, *, label: str, next_in_chain: TextOutput | None) -> None:
        self.__label = label
        self.__next_in_chain = next_in_chain

    @property
    def label(self) -> str:
        return self.__label

    @property
    def next_in_chain(self) -> TextOutput | None:
        return self.__next_in_chain

    @abstractmethod
    async def capture_text(self, text: str) -> None:
        """Capture a text segment (Used by the output of LLM nodes)"""

    @abstractmethod
    def flush(self) -> None:
        """Mark the current text segment as complete (e.g LLM generation is complete)."""

    def on_attached(self) -> None:
        if self.next_in_chain:
            self.next_in_chain.on_attached()

    def on_detached(self) -> None:
        if self.next_in_chain:
            self.next_in_chain.on_detached()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(label={self.label!r}, next={self.next_in_chain!r})"


# TODO(theomonnom): Add documentation to VideoSink
class VideoOutput(ABC):
    def __init__(self, *, label: str, next_in_chain: VideoOutput | None) -> None:
        self.__label = label
        self.__next_in_chain = next_in_chain

    @property
    def label(self) -> str:
        return self.__label

    @property
    def next_in_chain(self) -> VideoOutput | None:
        return self.__next_in_chain

    @abstractmethod
    async def capture_frame(self, text: rtc.VideoFrame) -> None: ...

    @abstractmethod
    def flush(self) -> None: ...

    def on_attached(self) -> None:
        if self.next_in_chain:
            self.next_in_chain.on_attached()

    def on_detached(self) -> None:
        if self.next_in_chain:
            self.next_in_chain.on_detached()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(label={self.label!r}, next={self.next_in_chain!r})"


class AgentInput:
    def __init__(
        self,
        video_changed: Callable[[], None],
        audio_changed: Callable[[], None],
        audio_enabled_cb: Callable[[bool], None] | None = None,
    ) -> None:
        self._video_stream: VideoInput | None = None
        self._audio_stream: AudioInput | None = None
        self._video_changed = video_changed
        self._audio_changed = audio_changed
        self._audio_enabled_cb = audio_enabled_cb

        # enabled by default
        self._audio_enabled = True
        self._video_enabled = True

    def set_audio_enabled(self, enable: bool) -> None:
        if enable and not self._audio_stream:
            logger.warning("cannot enable audio input when it's not set")

        if enable == self._audio_enabled:
            return

        self._audio_enabled = enable

        if self._audio_enabled_cb is not None:
            self._audio_enabled_cb(enable)

        if not self._audio_stream:
            return

        if enable:
            self._audio_stream.on_attached()
        else:
            self._audio_stream.on_detached()

    def set_video_enabled(self, enable: bool) -> None:
        if enable and not self._video_stream:
            logger.warning("cannot enable video input when it's not set")

        if enable == self._video_enabled:
            return

        self._video_enabled = enable

        if not self._video_stream:
            return

        if enable:
            self._video_stream.on_attached()
        else:
            self._video_stream.on_detached()

    @property
    def audio_enabled(self) -> bool:
        return self._audio_enabled

    @property
    def video_enabled(self) -> bool:
        return self._video_enabled

    @property
    def video(self) -> VideoInput | None:
        return self._video_stream

    @video.setter
    def video(self, stream: VideoInput | None) -> None:
        if stream is self._video_stream:
            return

        if self._video_stream:
            self._video_stream.on_detached()

        self._video_stream = stream
        self._video_changed()

        if self._video_stream:
            if self._video_enabled:
                self._video_stream.on_attached()
            else:
                self._video_stream.on_detached()

    @property
    def audio(self) -> AudioInput | None:
        return self._audio_stream

    @audio.setter
    def audio(self, stream: AudioInput | None) -> None:
        if stream is self._audio_stream:
            return

        if self._audio_stream:
            self._audio_stream.on_detached()

        self._audio_stream = stream
        self._audio_changed()

        if self._audio_stream:
            if self._audio_enabled:
                self._audio_stream.on_attached()
            else:
                self._audio_stream.on_detached()


class AgentOutput:
    def __init__(
        self,
        video_changed: Callable[[], None],
        audio_changed: Callable[[], None],
        transcription_changed: Callable[[], None],
    ) -> None:
        self._video_sink: VideoOutput | None = None
        self._audio_sink: AudioOutput | None = None
        self._parked_audio_sink: AudioOutput | None = None
        self._transcription_sink: TextOutput | None = None
        self._video_changed = video_changed
        self._audio_changed = audio_changed
        self._transcription_changed = transcription_changed

        self._audio_enabled = True
        self._video_enabled = True
        self._transcription_enabled = True

    def set_video_enabled(self, enabled: bool) -> None:
        if enabled and not self._video_sink:
            logger.warning("cannot enable video output when it's not set")

        if enabled == self._video_enabled:
            return

        self._video_enabled = enabled

        if not self._video_sink:
            return

        if enabled:
            self._video_sink.on_attached()
        else:
            self._video_sink.on_detached()

    def set_audio_enabled(self, enabled: bool) -> None:
        if enabled and not self._audio_sink:
            logger.warning("cannot enable audio output when it's not set")

        if enabled == self._audio_enabled:
            return

        self._audio_enabled = enabled

        if not self._audio_sink:
            return

        if enabled:
            self._audio_sink.on_attached()
        else:
            self._audio_sink.on_detached()

    def set_transcription_enabled(self, enabled: bool) -> None:
        if enabled and not self._transcription_sink:
            logger.warning("cannot enable transcription output when it's not set")

        if enabled == self._transcription_enabled:
            return

        self._transcription_enabled = enabled

        if not self._transcription_sink:
            return

        if enabled:
            self._transcription_sink.on_attached()
        else:
            self._transcription_sink.on_detached()

    @property
    def audio_enabled(self) -> bool:
        return self._audio_enabled

    @property
    def video_enabled(self) -> bool:
        return self._video_enabled

    @property
    def transcription_enabled(self) -> bool:
        return self._transcription_enabled

    @property
    def video(self) -> VideoOutput | None:
        return self._video_sink

    @video.setter
    def video(self, sink: VideoOutput | None) -> None:
        if sink is self._video_sink:
            return

        if self._video_sink:
            self._video_sink.on_detached()

        self._video_sink = sink
        self._video_changed()

        if self._video_sink:
            if self._video_enabled:
                self._video_sink.on_attached()
            else:
                self._video_sink.on_detached()

    @property
    def audio(self) -> AudioOutput | None:
        return self._audio_sink

    @audio.setter
    def audio(self, sink: AudioOutput | None) -> None:
        self._parked_audio_sink = None
        if sink is self._audio_sink:
            return

        prev_audio = self._audio_sink
        prev_tail = _audio_tail(prev_audio) if sink is not None else None
        try:
            if self._audio_sink:
                self._audio_sink.on_detached()

            self._audio_sink = sink
            self._audio_changed()

            if self._audio_sink:
                if self._audio_enabled:
                    self._audio_sink.on_attached()
                else:
                    self._audio_sink.on_detached()
        finally:
            if (
                sink is not None
                and self._audio_sink is sink
                and (hook := _audio_output_bind_hook.get()) is not None
            ):
                hook(self, prev_audio, prev_tail, sink)

    def _detach_audio_tail(self, *, expected_tail: AudioOutput | None = None) -> bool:
        """Detach the tail sink under a :class:`_AudioSinkProxy` while parking the outer
        wrapper chain so a subsequent :meth:`replace_audio_tail` call reattaches it.

        Leaves ``self.audio`` as ``None`` when parked. Returns ``False`` if no matching
        wrapper chain with a proxy is currently installed.
        """
        head = self._audio_sink
        if head is None:
            return False

        proxy = _find_audio_sink_proxy(head)
        if proxy is None:
            return False
        if expected_tail is not None and proxy.next_in_chain is not expected_tail:
            return False

        proxy.set_next_in_chain(None)
        try:
            head.on_detached()
        finally:
            self._audio_sink = None
            self._parked_audio_sink = head
        self._audio_changed()
        return True

    def replace_audio_tail(self, sink: AudioOutput) -> None:
        """Switch the tail sink at the bottom of the chain, keeping wrappers attached.

        Walks the chain looking for a :class:`_AudioSinkProxy` and swaps its
        downstream — leaving wrappers like :class:`TranscriptSynchronizer` and
        :class:`RecorderAudioOutput` in place. Also reattaches a parked wrapper chain
        whose previous tail was detached (e.g. across an avatar close and replacement
        avatar start). Falls back to ``self.audio = sink`` when no proxy is present
        (no wrappers, or the chain hasn't been set up yet).

        Use ``self.audio = sink`` instead to replace the entire chain.
        """
        if self._audio_sink is None and self._parked_audio_sink is not None:
            parked = self._parked_audio_sink
            proxy = _find_audio_sink_proxy(parked)
            if proxy is not None and not _audio_chain_contains(sink, proxy):
                self._parked_audio_sink = None
                try:
                    proxy.set_next_in_chain(sink)
                    self._audio_sink = parked
                    self._audio_changed()

                    if self._audio_enabled:
                        self._audio_sink.on_attached()
                    else:
                        self._audio_sink.on_detached()
                except BaseException:
                    if self._audio_sink is None:
                        if proxy.next_in_chain is not None:
                            proxy.set_next_in_chain(None)
                        self._parked_audio_sink = parked
                    raise
                finally:
                    if (
                        self._audio_sink is parked
                        and proxy.next_in_chain is sink
                        and (hook := _audio_output_bind_hook.get()) is not None
                    ):
                        hook(self, None, None, sink)
                return

        proxy = _find_audio_sink_proxy(self._audio_sink)
        if proxy is not None:
            if proxy.next_in_chain is sink:
                return
            prev_audio = self._audio_sink
            prev_tail = proxy.next_in_chain
            try:
                proxy.set_next_in_chain(sink)
            finally:
                if (
                    proxy.next_in_chain is sink
                    and (hook := _audio_output_bind_hook.get()) is not None
                ):
                    hook(self, prev_audio, prev_tail, sink)
            return
        self.audio = sink

    @property
    def transcription(self) -> TextOutput | None:
        return self._transcription_sink

    @transcription.setter
    def transcription(self, sink: TextOutput | None) -> None:
        if sink is self._transcription_sink:
            return

        if self._transcription_sink:
            self._transcription_sink.on_detached()

        self._transcription_sink = sink
        self._transcription_changed()

        if self._transcription_sink:
            if self._transcription_enabled:
                self._transcription_sink.on_attached()
            else:
                self._transcription_sink.on_detached()


def _audio_tail(output: AudioOutput | None) -> AudioOutput | None:
    seen: set[int] = set()
    while isinstance(output, AudioOutput) and id(output) not in seen:
        seen.add(id(output))
        next_sink = output.next_in_chain
        if not isinstance(next_sink, AudioOutput):
            break
        output = next_sink
    return output


def _find_audio_sink_proxy(output: AudioOutput | None) -> _AudioSinkProxy | None:
    seen: set[int] = set()
    cur = output
    while isinstance(cur, AudioOutput) and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, _AudioSinkProxy):
            return cur
        cur = cur.next_in_chain
    return None


def _audio_chain_contains(output: AudioOutput | None, target: AudioOutput) -> bool:
    seen: set[int] = set()
    cur = output
    while isinstance(cur, AudioOutput) and id(cur) not in seen:
        seen.add(id(cur))
        if cur is target:
            return True
        cur = cur.next_in_chain
    return False


_AudioOutputBindHook = Callable[
    [AgentOutput, AudioOutput | None, AudioOutput | None, AudioOutput], None
]
_audio_output_bind_hook: ContextVar[_AudioOutputBindHook | None] = ContextVar(
    "_audio_output_bind_hook", default=None
)
