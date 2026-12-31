from __future__ import annotations

import time
from bisect import bisect_right
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ..types import NOT_GIVEN, TimedString
from ..utils import is_given

if TYPE_CHECKING:
    from .stt import SpeechData, SpeechEvent

# Maximum timing difference treated as jitter, in seconds.
_INPUT_GAP_TOLERANCE = 0.1
# Retain completed runs for late results for this many seconds.
_INPUT_RUN_HISTORY = 300.0
# Allow floating-point error in summed frame durations, below one audio sample.
_INPUT_RUN_BOUNDARY_TOLERANCE = 1e-6


def _translate_speech_data(
    speech_data: SpeechData,
    translate: Callable[[float | None, float | None], tuple[float | None, float | None]],
    start_time_offset: float,
) -> SpeechData:
    """Copy ``speech_data`` with segment and word bounds passed through ``translate``.

    ``translate`` takes and returns a span; ``None`` is an unknown bound. A segment end
    of 0 is unknown; when its start is also 0, both bounds are unknown. Word bounds use
    ``NOT_GIVEN`` for unknown times, and words get ``start_time_offset``. Other fields
    are preserved, and the source data and words are left unchanged.
    """
    start_time, end_time = translate(
        speech_data.start_time if speech_data.start_time or speech_data.end_time else None,
        speech_data.end_time or None,
    )
    words = speech_data.words
    if words is not None:
        translated_words = []
        for word in words:
            word_start, word_end = translate(
                word.start_time if is_given(word.start_time) else None,
                word.end_time if is_given(word.end_time) else None,
            )
            translated_words.append(
                TimedString(
                    str(word),
                    start_time=NOT_GIVEN if word_start is None else word_start,
                    end_time=NOT_GIVEN if word_end is None else word_end,
                    confidence=word.confidence,
                    start_time_offset=start_time_offset,
                    speaker_id=word.speaker_id,
                )
            )
        words = translated_words
    return replace(speech_data, start_time=start_time or 0.0, end_time=end_time or 0.0, words=words)


@dataclass(frozen=True)
class _SessionStart:
    """Session start as monotonic and wall-clock timestamps of the same instant."""

    monotonic_timestamp: float
    wall_timestamp: float

    @classmethod
    def from_wall_timestamp(cls, wall_timestamp: float) -> _SessionStart:
        """Pair ``wall_timestamp`` with the monotonic timestamp it has right now."""
        return cls(
            monotonic_timestamp=wall_timestamp - (time.time() - time.perf_counter()),
            wall_timestamp=wall_timestamp,
        )


@dataclass
class _InputRun:
    """A contiguous audio run on the input stream.

    ``pushed_duration`` is the stream position at this run's start.
    ``started_at`` is the estimated monotonic timestamp of its first frame.
    ``ended_at`` is the monotonic timestamp where the run's clock stops. Later
    stream positions in this run share that timestamp.

    Buffered audio can move a new run's start time earlier. Once later frames
    arrive at normal playback speed, or the run is used to translate a timestamp,
    its start time is fixed. The run is then settled: later frames cannot shift
    timestamps already assigned to earlier audio.
    """

    pushed_duration: float
    started_at: float
    settled: bool = False
    ended_at: float | None = None


class _SessionClock:
    """Translate stream positions to session timestamps.

    A stream position is the audio duration from the stream's first frame, in
    seconds, excluding input gaps; it is continuous. A session timestamp is the
    elapsed time since the session start, including gaps. Runs estimate audio
    timing from frame enqueue times. Use this clock on the stream's event loop.

    When audio arrives faster than normal playback speed, an unsettled run can
    move its start earlier, bounded by the end of the preceding audio. A settled
    run keeps its start. If it gets ahead of real time beyond the jitter tolerance,
    its clock stops without moving already assigned timestamps. Later positions
    share that stop time until frames resume at normal playback speed.

    Run timestamps are compared with the session start's monotonic timestamp, so
    wall-clock changes do not affect gap detection. Its wall-clock timestamp is
    used only for translating speech bounds.
    """

    def __init__(self, start_position: float = 0.0) -> None:
        """``start_position`` is the stream position of the stream's first frame."""
        self._session_start: _SessionStart | None = None
        self._start_time_offset = 0.0

        self._runs: deque[_InputRun] = deque()
        # Whether a run was pruned: the oldest retained run then follows audio that no
        # retained run maps.
        self._pruned = False
        self._enqueued_duration = start_position
        self._dequeued_duration = start_position

    def set_session_timeline(self, offset: float) -> None:
        """Set the session start to ``offset`` seconds ago, replacing any earlier value."""
        self.session_start = _SessionStart(
            monotonic_timestamp=time.perf_counter() - offset,
            wall_timestamp=time.time() - offset,
        )

    @property
    def session_start(self) -> _SessionStart | None:
        """Monotonic and wall-clock timestamps of the session start.

        ``None`` before the session start is known. Assign another stream's value
        to continue its session on this stream.
        """
        return self._session_start

    @session_start.setter
    def session_start(self, value: _SessionStart) -> None:
        self._session_start = value
        self._start_time_offset = max(time.perf_counter() - value.monotonic_timestamp, 0.0)

    @property
    def dequeued_duration(self) -> float:
        """Cumulative audio duration dequeued from the input stream, in seconds."""
        return self._dequeued_duration

    def start_connection(self, *, unsent_duration: float = 0.0) -> _ConnectionClock:
        """Create a connection clock starting at the next frame to be dequeued.

        It starts ``unsent_duration`` seconds of audio earlier when the connection is first
        sent that much audio already dequeued.
        If the session start is unknown, use the first frame's estimated timestamp.
        """
        start_position = self.dequeued_duration - unsent_duration
        if self._session_start is None:
            # The session start bounds this run's start without settling it.
            monotonic_start = self._stream_to_monotonic_timestamp(
                start_position, after_gap=True, settle=False
            )
            self._session_start = _SessionStart(
                monotonic_timestamp=monotonic_start,
                wall_timestamp=time.time() + (monotonic_start - time.perf_counter()),
            )
        return _ConnectionClock(self, start_position)

    def on_audio_dequeued(self, duration: float) -> None:
        """Record ``duration`` seconds of audio dequeued from the input stream."""
        self._dequeued_duration += duration

    def on_audio_enqueued(
        self,
        duration: float,
        pushed_at: float,
        connection_clock: _ConnectionClock,
        *,
        continues_previous: bool = False,
    ) -> None:
        """Record ``duration`` seconds of audio enqueued at monotonic timestamp ``pushed_at``.

        ``continues_previous`` marks audio captured right after the audio enqueued
        before it, such as a resampler's tail released on flush: it continues that
        audio's run however late it is enqueued.

        A run is pruned only once all of its audio has been dequeued. Save the current
        connection's first-frame timestamp before pruning its run.
        """
        position = self._enqueued_duration
        self._enqueued_duration += duration
        if continues_previous and self._runs:
            # the audio extends the newest run and carries no timing of its own
            return
        # Estimate the frame's start from its enqueue time and duration.
        started_at = pushed_at - duration
        settled = False
        while self._runs:
            run = self._runs[-1]
            run_time = run.started_at + (position - run.pushed_duration)
            if run.ended_at is not None:
                run_time = min(run_time, run.ended_at)
            # Positive lead means the run's clock is ahead of this frame's estimated start.
            lead = run_time - started_at
            if lead < -_INPUT_GAP_TOLERANCE:
                break

            if run.settled:
                if lead > _INPUT_GAP_TOLERANCE:
                    if run.ended_at is None:
                        # Stop the clock without moving already pushed positions.
                        run.ended_at = max(pushed_at, run_time)
                    return
                if run.ended_at is None:
                    return
                # Real time caught up with the burst: continue from its end.
                started_at = max(started_at, run.ended_at)
                settled = True
                break

            if lead <= 0:
                run.settled = True
                return

            # The opening burst of a run is buffered audio: its start is earlier.
            run_started_at = started_at - (position - run.pushed_duration)
            if len(self._runs) == 1:
                # Keep audio at or after the session start.
                session_start = self._session_start
                run.started_at = (
                    run_started_at
                    if session_start is None
                    else max(run_started_at, session_start.monotonic_timestamp)
                )
                return

            previous_ended_at = self._run_ended_at(len(self._runs) - 2)
            if run_started_at > previous_ended_at or self._runs[-2].ended_at is not None:
                # no audio precedes the end of a burst on the previous run
                run.started_at = max(run_started_at, previous_ended_at)
                return
            # Catch-up audio closes this gap; merge it into the previous run.
            self._runs.pop()

        self._runs.append(
            _InputRun(pushed_duration=position, started_at=started_at, settled=settled)
        )
        while (
            len(self._runs) > 1
            and self._runs[1].started_at < started_at - _INPUT_RUN_HISTORY
            # keep a run until all of its audio has been dequeued
            and self._runs[1].pushed_duration - self._dequeued_duration
            <= _INPUT_RUN_BOUNDARY_TOLERANCE
        ):
            start_position = connection_clock._start_position
            if (
                connection_clock._first_frame_at is None
                and self._runs[1].pushed_duration - start_position > _INPUT_RUN_BOUNDARY_TOLERANCE
            ):
                # Preserve the first frame's monotonic time before pruning its run.
                connection_clock._first_frame_at = self._stream_to_monotonic_timestamp(
                    start_position, after_gap=True
                )
            self._runs.popleft()
            self._pruned = True

    def _stream_to_session_timestamp(self, position: float, *, after_gap: bool) -> float | None:
        """Session timestamp of a stream position; requires a session start and audio.

        ``None`` when the position's run was pruned: no retained run maps it. An end at
        the oldest retained run's start belongs to the pruned run before it.
        """
        assert self._session_start is not None
        history_start = self._runs[0].pushed_duration
        if position < history_start - _INPUT_RUN_BOUNDARY_TOLERANCE or (
            self._pruned
            and not after_gap
            and position <= history_start + _INPUT_RUN_BOUNDARY_TOLERANCE
        ):
            return None
        return (
            self._stream_to_monotonic_timestamp(position, after_gap=after_gap)
            - self._session_start.monotonic_timestamp
        )

    def _stream_to_session_timestamps(
        self, start: float | None, end: float | None
    ) -> tuple[float | None, float | None]:
        """Convert a span of stream positions to session timestamps.

        ``None`` means an unknown bound. At a gap, starts belong to the following
        audio and ends to the preceding audio; see ``_ConnectionClock`` for examples.
        Positions before the retained input history are unknown. Before audio can be
        placed, positions count from the declared session offset.
        """
        if self._session_start is None or not self._runs:
            offset = self._start_time_offset
            return (
                None if start is None else offset + start,
                None if end is None else offset + end,
            )
        has_length = start is None or end is None or end - start > _INPUT_RUN_BOUNDARY_TOLERANCE
        start_time = (
            None
            if start is None
            else self._stream_to_session_timestamp(start, after_gap=has_length)
        )
        end_time = None if end is None else self._stream_to_session_timestamp(end, after_gap=False)
        if (
            start is not None
            and start_time is not None
            and end_time is not None
            and end_time < start_time
        ):
            # both bounds are within the tolerance of a gap: place both before it
            start_time = self._stream_to_session_timestamp(start, after_gap=False)
        return start_time, end_time

    def stream_to_session_timestamps(self, speech_data: SpeechData) -> SpeechData:
        """Copy segment and word bounds from stream positions to the session timeline."""
        # words carry their connection's first stream position; it is placed as a start
        start_time_offset, _ = self._stream_to_session_timestamps(
            speech_data.words[0].start_time_offset
            if speech_data.words and is_given(speech_data.words[0].start_time_offset)
            else None,
            None,
        )
        return _translate_speech_data(
            speech_data, self._stream_to_session_timestamps, start_time_offset or 0.0
        )

    def translate_event_timestamps(self, event: SpeechEvent) -> SpeechEvent:
        """Copy ``event`` from stream positions to session timestamps.

        Speech bounds become wall-clock timestamps.
        """
        speech_start_time, speech_end_time = self._wall_clock_speech_bounds(
            *self._stream_to_session_timestamps(event.speech_start_time, event.speech_end_time)
        )
        return replace(
            event,
            alternatives=[self.stream_to_session_timestamps(alt) for alt in event.alternatives],
            speech_start_time=speech_start_time,
            speech_end_time=speech_end_time,
        )

    def _wall_clock_speech_bounds(
        self, start: float | None, end: float | None
    ) -> tuple[float | None, float | None]:
        """Speech bounds as wall-clock timestamps; unknown without a session start."""
        if self._session_start is None:
            return None, None
        wall_start = self._session_start.wall_timestamp
        return (
            None if start is None else wall_start + start,
            None if end is None else wall_start + end,
        )

    def _run_ended_at(self, index: int) -> float:
        """Monotonic timestamp of the last stream position in the run at ``index``."""
        runs = self._runs
        run = runs[index]
        end = runs[index + 1].pushed_duration if index + 1 < len(runs) else self._enqueued_duration
        ended_at = run.started_at + (end - run.pushed_duration)
        return ended_at if run.ended_at is None else min(ended_at, run.ended_at)

    def _stream_to_monotonic_timestamp(
        self, position: float, *, after_gap: bool, settle: bool = True
    ) -> float:
        """Estimated monotonic timestamp of a stream position.

        A gap has two timestamps at the same stream position; ``after_gap`` selects
        the later timestamp. The tolerance covers floating-point error in summed
        audio durations. Using a run fixes its start time unless ``settle`` is false.
        """
        runs = self._runs
        index = max(0, bisect_right(runs, position, key=lambda run: run.pushed_duration) - 1)
        if after_gap:
            if (
                index + 1 < len(runs)
                and runs[index + 1].pushed_duration - position <= _INPUT_RUN_BOUNDARY_TOLERANCE
            ):
                index += 1
                position = runs[index].pushed_duration
        elif index > 0 and position - runs[index].pushed_duration <= _INPUT_RUN_BOUNDARY_TOLERANCE:
            position = runs[index].pushed_duration
            index -= 1

        run = runs[index]
        if settle:
            run.settled = True
        timestamp = run.started_at + (position - run.pushed_duration)
        return timestamp if run.ended_at is None else min(timestamp, run.ended_at)


class _ConnectionClock:
    """Translate connection timestamps to stream positions and session timestamps.

    A connection timestamp counts audio seconds from the connection's first frame.
    ``start_position`` is that frame's stream position, so a connection timestamp
    plus ``start_position`` is a stream position.

    Example:
        | Event                  | Wall clock | Stream position | Connection's start_position |
        |------------------------|------------|-----------------|-----------------------------|
        | RecognizeStream starts | t0         | 0               | —                           |
        | Connection 1 starts    | t0         | 0               | 0                           |
        | Gap starts             | t1         | t1 - t0         | —                           |
        | Connection 2 starts    | t2         | t1 - t0         | t1 - t0                     |

    Once audio is available, the first use caches the first frame's monotonic
    timestamp. If its run was already pruned, the estimate uses the oldest retained
    run. The current connection's timestamp is also saved before pruning, even if
    unused.
    """

    def __init__(self, session_clock: _SessionClock, start_position: float) -> None:
        self._session_clock = session_clock
        self._start_position = start_position
        self._first_frame_at: float | None = None

    @property
    def start_time_offset(self) -> float:
        """Session timestamp of this connection's first audio frame, in seconds."""
        session_clock = self._session_clock
        start_position = self._start_position
        session_start = session_clock.session_start
        if session_start is None or not session_clock._runs:
            # Use the declared offset until audio can be placed.
            return session_clock._start_time_offset
        if (first_frame_at := self._first_frame_at) is None:
            first_frame_at = session_clock._stream_to_monotonic_timestamp(
                start_position, after_gap=True
            )
            if session_clock._enqueued_duration - start_position > _INPUT_RUN_BOUNDARY_TOLERANCE:
                self._first_frame_at = first_frame_at
        return first_frame_at - session_start.monotonic_timestamp

    def _connection_to_session_timestamps(
        self, start: float | None, end: float | None
    ) -> tuple[float | None, float | None]:
        """Convert connection timestamps to session timestamps.

        ``None`` means an unknown bound.

        At a gap, starts belong to the following audio and ends to the preceding
        audio. A zero-length span, or one whose bounds both fall within the boundary
        tolerance of a gap, uses the preceding side for both bounds. A lone start uses
        the following side; a lone end uses the preceding side. Positions before the
        retained input history are unknown.

        Example:
            | Timeline   | Audio before gap | Input gap | Audio after gap |
            |------------|------------------|-----------|-----------------|
            | Stream     | [0, 2]           | —         | [2, 4]          |
            | Connection | [0, 2]           | —         | [2, 4]          |
            | Session    | [0, 2]           | [2, 7]    | [7, 9]          |

            | Case                        | Connection bounds | Session bounds |
            |-----------------------------|-------------------|----------------|
            | Span ends at gap            | [1, 2]            | [1, 2]         |
            | Span starts at gap          | [2, 3]            | [7, 8]         |
            | Span crosses gap            | [1, 3]            | [1, 8]         |
            | Zero-length span at gap     | [2, 2]            | [2, 2]         |
            | Only a start is known       | [2, None]         | [7, None]      |
            | Only an end is known        | [None, 2]         | [None, 2]      |
        """
        if start is None and end is None:
            return None, None
        session_clock = self._session_clock
        start_position = self._start_position
        session_start = session_clock.session_start
        start_time_offset = self.start_time_offset
        if session_start is None or not session_clock._runs:
            return (
                None if start is None else start_time_offset + start,
                None if end is None else start_time_offset + end,
            )

        has_length = start is None or end is None or end - start > _INPUT_RUN_BOUNDARY_TOLERANCE

        def place(connection_time: float | None, *, after_gap: bool) -> float | None:
            if connection_time is None:
                return None
            if connection_time <= _INPUT_RUN_BOUNDARY_TOLERANCE:
                # Connection timestamp 0 belongs to its first frame, after any input gap.
                return start_time_offset + connection_time
            return session_clock._stream_to_session_timestamp(
                start_position + connection_time, after_gap=after_gap
            )

        start_time = place(start, after_gap=has_length)
        end_time = place(end, after_gap=False)
        if start_time is not None and end_time is not None and end_time < start_time:
            # both bounds are within the tolerance of a gap: place both before it
            start_time = place(start, after_gap=False)
        return start_time, end_time

    def connection_to_session_timestamps(self, speech_data: SpeechData) -> SpeechData:
        """Copy segment and word bounds from the connection timeline to the session timeline."""
        return _translate_speech_data(
            speech_data, self._connection_to_session_timestamps, self.start_time_offset
        )

    def _connection_to_stream_timestamps(
        self, start: float | None, end: float | None
    ) -> tuple[float | None, float | None]:
        start_position = self._start_position

        def position(connection_time: float | None) -> float | None:
            if connection_time is None:
                return None
            # Connection time 0 belongs to the connection's first frame, after any input
            # gap. At the gap's stream position an end would take the preceding side, so
            # the position moves just past it, where the session clock keeps that frame.
            return start_position + max(connection_time, 2 * _INPUT_RUN_BOUNDARY_TOLERANCE)

        return position(start), position(end)

    def connection_to_stream_timestamps(self, speech_data: SpeechData) -> SpeechData:
        """Copy segment and word bounds from the connection timeline to stream positions."""
        return _translate_speech_data(
            speech_data, self._connection_to_stream_timestamps, self._start_position
        )

    def translate_event_timestamps(self, event: SpeechEvent) -> SpeechEvent:
        """Copy ``event`` with translated transcript timestamps and wall-clock speech bounds."""
        speech_start_time, speech_end_time = self._session_clock._wall_clock_speech_bounds(
            *self._connection_to_session_timestamps(event.speech_start_time, event.speech_end_time)
        )
        return replace(
            event,
            alternatives=[self.connection_to_session_timestamps(alt) for alt in event.alternatives],
            speech_start_time=speech_start_time,
            speech_end_time=speech_end_time,
        )

    def translate_event_to_stream_positions(self, event: SpeechEvent) -> SpeechEvent:
        """Copy ``event`` with transcript timestamps and speech bounds as stream positions."""
        speech_start_time, speech_end_time = self._connection_to_stream_timestamps(
            event.speech_start_time, event.speech_end_time
        )
        return replace(
            event,
            alternatives=[self.connection_to_stream_timestamps(alt) for alt in event.alternatives],
            speech_start_time=speech_start_time,
            speech_end_time=speech_end_time,
        )
