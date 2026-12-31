from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Iterable

from ..tts._provider_format import TranscriptMarkupStripper
from ..types import TimedString
from ..utils import is_given
from . import io

# Words that come due this close together share a message, so character timings do not
# become a message each.
_MIN_INTERVAL = 0.05

# No spoken word lasts this long, in seconds; a longer span covers a sentence.
_MAX_WORD_DURATION = 2.0


def _word_start(text: TimedString) -> float | None:
    """When the user hears a word, or None if the timing is not a word's. A start with no end is
    how `tts.StreamAdapter` marks a sentence, which does not say when its words are heard."""
    if not is_given(text.start_time) or not is_given(text.end_time):
        return None
    if text.end_time - text.start_time > _MAX_WORD_DURATION:
        return None
    return text.start_time


class _PlaybackClock:
    """How far into one segment of agent speech the user has heard, in seconds.

    An output says how far it got only when a run of audio ends, so the time since then is
    counted here. The count stops at the end of the audio captured so far, where an output
    that runs dry stands still.
    """

    def __init__(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._position = 0.0
        self._counting_since: float | None = None
        self._paused = False
        self.started = False
        self.captured = 0.0

    @property
    def running(self) -> bool:
        return self._counting_since is not None

    def position(self) -> float:
        if self._counting_since is None:
            return self._position
        elapsed = self._loop.time() - self._counting_since
        return max(self._position, min(self._position + elapsed, self.captured))

    def start(self) -> None:
        self.started = True
        self._count_from(0.0)

    def pause(self) -> None:
        position = self.position()
        self._paused = True
        self._count_from(position)

    def resume(self) -> None:
        self._paused = False
        self._count_from(self.position())

    def capture(self, duration: float) -> None:
        position = self.position()
        self.captured += duration
        self._count_from(position)

    def report(self, position: float) -> None:
        self._count_from(position)

    def _count_from(self, position: float) -> None:
        self._position = position
        counting = self.started and not self._paused
        self._counting_since = self._loop.time() if counting else None


class AgentTextPacer:
    """Sends the words of one segment of agent speech shortly before the user hears them.

    Each word goes to ``send`` once playback is within ``lead`` seconds of its start, and the
    segment ends when its playback does. An interruption drops the words not sent yet, which
    the user did not hear. Text without a word timing waits for the next word that has one, or
    for the end of the segment. A segment without any word timings sends nothing.
    """

    def __init__(
        self,
        *,
        audio_output: io.AudioOutput,
        send: Callable[[str, bool], None],
        lead: float,
    ) -> None:
        self._audio_output = audio_output
        self._send = send
        self._lead = lead
        self._clock = _PlaybackClock()
        self._stripper = TranscriptMarkupStripper()
        self._pending: deque[tuple[float, str]] = deque()
        self._last_start = 0.0
        # text without a word timing, waiting for the next word that has one
        self._untimed = ""
        self._timed = False
        self._capturing = False
        self._closed = False
        self._timer: asyncio.TimerHandle | None = None
        self.sent = False
        """Whether any of the segment's words were sent."""

        audio_output.on("playback_started", self._on_started)
        audio_output.on("playback_progressed", self._on_progressed)
        audio_output.on("playback_paused", self._on_paused)
        audio_output.on("playback_resumed", self._on_resumed)
        audio_output.on("playback_finished", self._on_finished)

    def push_words(self, words: Iterable[str]) -> None:
        """Take the words that arrived with the next audio, before the output gets it."""
        self._capturing = True
        for word in words:
            if not isinstance(word, TimedString):
                continue
            self._untimed += self._stripper.push(word)
            if (start := _word_start(word)) is None:
                continue
            self._timed = True
            self._last_start = max(self._last_start, start)
            if self._untimed:
                self._pending.append((self._last_start, self._untimed))
                self._untimed = ""
        self._send_due()

    def on_captured(self, duration: float) -> None:
        """Count audio handed to the output, which playback cannot get ahead of."""
        self._clock.capture(duration)
        self._send_due()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._cancel_timer()
        self._pending.clear()
        self._audio_output.off("playback_started", self._on_started)
        self._audio_output.off("playback_progressed", self._on_progressed)
        self._audio_output.off("playback_paused", self._on_paused)
        self._audio_output.off("playback_resumed", self._on_resumed)
        self._audio_output.off("playback_finished", self._on_finished)

    def _on_started(self, ev: io.PlaybackStartedEvent) -> None:
        if not self._capturing:
            return  # late, from the segment before: an avatar reports over the network
        self._clock.start()
        self._send_due()

    def _on_progressed(self, ev: io.PlaybackProgressedEvent) -> None:
        self._clock.report(ev.offset + ev.duration)
        self._send_due()

    def _on_paused(self) -> None:
        self._clock.pause()
        self._cancel_timer()

    def _on_resumed(self) -> None:
        self._clock.resume()
        self._send_due()

    def _on_finished(self, ev: io.PlaybackFinishedEvent) -> None:
        rest = ""
        if self._timed and self._clock.started and not ev.interrupted:
            rest = self._take_until(float("inf")) + self._untimed + self._stripper.flush()
        if rest or self.sent:
            self.sent = True
            self._send(rest, True)
        self.close()

    def _send_due(self) -> None:
        self._cancel_timer()
        if self._closed or not self._timed or not self._clock.running:
            return
        if text := self._take_until(self._clock.position() + self._lead):
            self.sent = True
            self._send(text, False)
        if not self._pending:
            return
        due = self._pending[0][0] - self._lead
        if due > self._clock.captured:
            return  # playback cannot get there until more audio is captured
        delay = max(due - self._clock.position(), _MIN_INTERVAL)
        self._timer = asyncio.get_running_loop().call_later(delay, self._send_due)

    def _take_until(self, position: float) -> str:
        text = ""
        while self._pending and self._pending[0][0] <= position:
            text += self._pending.popleft()[1]
        return text

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
