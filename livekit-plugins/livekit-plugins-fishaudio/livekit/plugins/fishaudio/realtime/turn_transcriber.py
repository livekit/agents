"""The words of a Converse turn, from an STT other than Fish Audio's.

With transcription off, Fish Audio still decides when a turn starts and ends, but reports
only where the turn is in the audio it was sent, in milliseconds from the first sample.
"""

from __future__ import annotations

import asyncio
import contextlib
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, replace

from livekit import rtc
from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APITimeoutError,
    stt,
    utils,
)
from livekit.agents.utils import is_given

from ..log import logger
from ..stt import STT as FishAudioSTT

# The copy of the user's audio goes back this far, which bounds how long a turn can be.
_KEPT_AUDIO_MS = 120_000
# A streaming STT can be this late with the last word; after that the turn goes without it.
_CATCH_UP_TIMEOUT = 0.8
# Fish Audio ends a turn at least this long after the last word, so the STT need not have
# heard the very end of it.
_TURN_END_SLACK_MS = 160
# An STT that ended the speech this close to the end of the turn has all of its words.
_SPEECH_END_SLACK_MS = 1500
# Fish Audio can place the start of a turn this late into its first word.
_TURN_START_SLACK_MS = 160
# This many turns in a row without a word from the STT, and its stream is replaced. One is no
# sign that it stalled, since Fish Audio can take a cough for a turn.
_MAX_SILENT_TURNS = 2


class SilentSTTError(APIConnectionError):
    """An STT stream reported nothing in several turns.

    Either it stalled, or there was nothing to report: STTs ignore coughs and noise.
    """


class TurnTranscriber(ABC):
    @abstractmethod
    def restart(self) -> None:
        """Start over with a new connection to Fish Audio, whose audio counts from zero."""

    @abstractmethod
    def push_audio(self, data: bytes) -> None:
        """Take audio as it is sent to Fish Audio, silence included."""

    @abstractmethod
    async def transcribe(self, start_ms: int, end_ms: int) -> str:
        """The words of a turn, or an empty string if there are none.

        Raises if the STT failed to transcribe it.
        """

    def latest(self, start_ms: int, end_ms: int) -> str | None:
        """The words of a turn as known now, if they can change once transcribed."""
        return None

    def end_turn(self, end_ms: int) -> None:
        """The turn was committed: audio up to here belongs to no later turn."""
        return None

    async def aclose(self) -> None:
        return None


def create_turn_transcriber(
    user_stt: stt.STT,
    *,
    sample_rate: int,
    conn_options: APIConnectOptions,
    on_error: Callable[[Exception], None],
) -> TurnTranscriber:
    # a stream has the words ready when the turn ends, so it is used wherever it can be
    if _can_stream_turns(user_stt):
        return _StreamTranscriber(
            user_stt, sample_rate=sample_rate, conn_options=conn_options, on_error=on_error
        )
    return _RecognizeTranscriber(user_stt, sample_rate=sample_rate, conn_options=conn_options)


def can_transcribe_turns(user_stt: stt.STT) -> bool:
    return _can_stream_turns(user_stt) or user_stt.capabilities.offline_recognize


def _can_stream_turns(user_stt: stt.STT) -> bool:
    capabilities = user_stt.capabilities
    if not capabilities.streaming or capabilities.aligned_transcript != "word":
        return False
    if not capabilities.interim_results and capabilities.offline_recognize:
        # its words come once it ends the utterance, which can be too late for the turn, while
        # a request with the audio of the turn always gets them
        return False
    if isinstance(user_stt, FishAudioSTT):
        # it can always be flushed, but waits for that in one mode only
        return user_stt._opts.turn_detection_mode != "manual"
    # an STT that waits for a flush may never finish a transcript without one
    return not capabilities.manual_flush


def same_words(first: str, second: str) -> bool:
    """Whether two transcripts differ in punctuation, spacing and case at most.

    Punctuation that belongs to a number counts as a word: 1.5 is not 15.
    """
    return _without_punctuation(first) == _without_punctuation(second)


def _without_punctuation(text: str) -> str:
    text = text.casefold()
    kept = []
    for index, char in enumerate(text):
        if char.isspace():
            continue
        is_punctuation = unicodedata.category(char).startswith("P")
        next_char = text[index + 1 : index + 2]
        in_number = next_char.isdigit() or char == "%"
        if not is_punctuation or in_number:
            kept.append(char)
    return "".join(kept)


class _RecognizeTranscriber(TurnTranscriber):
    """Cuts each turn out of a copy of the user's audio and sends it to the STT."""

    def __init__(
        self,
        user_stt: stt.STT,
        *,
        sample_rate: int,
        conn_options: APIConnectOptions,
    ) -> None:
        self._stt = user_stt
        self._sample_rate = sample_rate
        self._conn_options = conn_options
        self._bytes_per_ms = sample_rate * 2 // 1000
        self._audio = bytearray()
        self._audio_start_ms = 0

    def restart(self) -> None:
        self._audio.clear()
        self._audio_start_ms = 0

    def push_audio(self, data: bytes) -> None:
        self._audio.extend(data)
        extra_ms = len(self._audio) // self._bytes_per_ms - _KEPT_AUDIO_MS
        if extra_ms > 0:
            del self._audio[: extra_ms * self._bytes_per_ms]
            self._audio_start_ms += extra_ms

    async def transcribe(self, start_ms: int, end_ms: int) -> str:
        first_ms = start_ms - _TURN_START_SLACK_MS
        first_byte = max(first_ms - self._audio_start_ms, 0) * self._bytes_per_ms
        last_byte = max(end_ms - self._audio_start_ms, 0) * self._bytes_per_ms
        data = bytes(self._audio[first_byte:last_byte])
        if not data:
            return ""

        frame = rtc.AudioFrame(data, self._sample_rate, 1, len(data) // 2)
        # the user is waiting for an answer, so all attempts together get the time of one
        timeout = self._conn_options.timeout
        try:
            event = await asyncio.wait_for(
                self._stt.recognize(frame, conn_options=self._conn_options), timeout
            )
        except asyncio.TimeoutError:
            raise APITimeoutError(f"the STT took more than {timeout:g}s for a turn") from None
        if not event.alternatives:
            return ""
        return event.alternatives[0].text.strip()


@dataclass
class _Word:
    text: str
    # the middle of the word in the user's audio
    at_ms: float


@dataclass
class _Utterance:
    """What the STT heard in one go, by its own turn detection."""

    speech: stt.SpeechData
    # how much of it belongs to turns that were committed, by the clock and in words
    taken_to_ms: float = 0.0
    taken_words: int = 0

    @property
    def has_times(self) -> bool:
        # some STTs give the times with the final transcript only
        return self.speech.end_time > 0 or bool(self._timed_words())

    @property
    def end_ms(self) -> float:
        end_ms = self.speech.end_time * 1000
        for word in self.words():
            end_ms = max(end_ms, word.at_ms)
        return end_ms

    def words(self) -> list[_Word]:
        words = self._timed_words()
        if words:
            return words
        # a transcript without them: each word is somewhere in it
        middle_ms = (self.speech.start_time + self.speech.end_time) / 2 * 1000
        for text in self.speech.text.split():
            words.append(_Word(text, middle_ms))
        return words

    def _timed_words(self) -> list[_Word]:
        words: list[_Word] = []
        for word in self.speech.words or []:
            if not is_given(word.start_time):
                continue
            end = word.end_time if is_given(word.end_time) else word.start_time
            words.append(_Word(word.strip(), (word.start_time + end) / 2 * 1000))
        return words

    def text_before(self, end_ms: int) -> str:
        words = self.words()
        first = self._count_taken(words)
        last = _count_before(words, end_ms)
        if first == 0 and last == len(words):
            # the STT's own text has its spacing, which not every language has
            return self.speech.text.strip()
        return " ".join(word.text for word in words[first:last])

    def take(self, end_ms: int) -> None:
        self.taken_to_ms = end_ms
        self.taken_words = max(self.taken_words, _count_before(self.words(), end_ms))

    @property
    def all_taken(self) -> bool:
        words = self.words()
        return self._count_taken(words) >= len(words)

    def _count_taken(self, words: list[_Word]) -> int:
        # a later transcript can have fewer or more words for the same speech, so the clock
        # is the better measure, if the words have times of their own
        if len({word.at_ms for word in words}) > 1:
            return _count_before(words, self.taken_to_ms)
        return self.taken_words


def _count_before(words: list[_Word], end_ms: float) -> int:
    count = 0
    for word in words:
        if word.at_ms < end_ms:
            count += 1
    return count


class _HeardWords:
    """What an STT stream heard in the audio of one connection to Fish Audio.

    A turn is given the utterances it overlaps. Single words are not matched to its start:
    STTs have put the first word of an utterance more than a second early, and some give all
    of its words the same times.
    """

    def __init__(self) -> None:
        # the last one can be interim: every transcript replaces it until the final one
        self._utterances: list[_Utterance] = []
        self._last_is_final = True
        self._speaking = False
        self._heard_to_ms = 0.0
        self._speech_ended_ms: float | None = None
        self._heard_since_turn = False
        self.silent_turns = 0
        self._progress = asyncio.Event()

    def on_stream_ended(self) -> None:
        # the next stream knows nothing of the words of this one, which stay as they are
        self._speaking = False
        self._last_is_final = True

    def on_speech_event(self, event: stt.SpeechEvent) -> None:
        # a start of speech without words counts too: it is how some STTs report a noise
        self._heard_since_turn = True
        if event.type == stt.SpeechEventType.START_OF_SPEECH:
            self._speaking = True
        elif event.type == stt.SpeechEventType.END_OF_SPEECH:
            self._speaking = False
            self._speech_ended_ms = self._heard_to_ms
        elif event.alternatives:
            self._on_transcript(event.type, event.alternatives[0])
        self._progress.set()

    def _on_transcript(self, event_type: stt.SpeechEventType, speech: stt.SpeechData) -> None:
        utterance = _Utterance(speech)
        if self._last_is_final:
            # it can begin before the end of the last turn, if the STT was too late for that:
            # no turn has had those words, so the next one gets them rather than none
            self._utterances.append(utterance)
        else:
            current = self._utterances[-1]
            is_preflight = event_type == stt.SpeechEventType.PREFLIGHT_TRANSCRIPT
            if is_preflight and _starts_later(utterance, current):
                # only the newest part of the utterance, which the interim has in full
                return
            current.speech = speech
        self._last_is_final = event_type == stt.SpeechEventType.FINAL_TRANSCRIPT
        self._heard_to_ms = max(self._heard_to_ms, utterance.end_ms)

    async def wait_for_turn(self, start_ms: int, end_ms: int) -> None:
        loop = asyncio.get_running_loop()
        give_up_at = loop.time() + _CATCH_UP_TIMEOUT
        while not self._has_turn(start_ms, end_ms):
            time_left = give_up_at - loop.time()
            if time_left <= 0:
                return
            self._progress.clear()
            try:
                await asyncio.wait_for(self._progress.wait(), time_left)
            except asyncio.TimeoutError:
                return

    def _has_turn(self, start_ms: int, end_ms: int) -> bool:
        if self._heard_to_ms >= end_ms - _TURN_END_SLACK_MS:
            return True
        # an STT with its own turn detection reports nothing after the speech, so it can
        # have every word without having reported audio up to the end of the turn
        if self._speaking or self._speech_ended_ms is None:
            return False
        ended_in_turn = self._speech_ended_ms >= start_ms - _TURN_START_SLACK_MS
        ended_late = self._speech_ended_ms >= end_ms - _SPEECH_END_SLACK_MS
        return ended_in_turn and ended_late

    def turn_text(self, start_ms: int, end_ms: int) -> str:
        parts: list[str] = []
        for utterance in self._utterances:
            # over before the turn began: a sound Fish Audio did not take for the user
            if utterance.has_times and utterance.end_ms < start_ms - _TURN_START_SLACK_MS:
                continue
            text = utterance.text_before(end_ms)
            if text:
                parts.append(text)
        return " ".join(parts)

    def end_turn(self, end_ms: int) -> None:
        kept: list[_Utterance] = []
        for utterance in self._utterances:
            utterance.take(end_ms)
            can_grow = utterance is self._utterances[-1] and not self._last_is_final
            if can_grow or not utterance.all_taken:
                kept.append(utterance)
        self._utterances = kept

        if self._heard_since_turn:
            self.silent_turns = 0
        else:
            self.silent_turns += 1
        self._heard_since_turn = False


def _starts_later(utterance: _Utterance, other: _Utterance) -> bool:
    words = utterance.words()
    other_words = other.words()
    if not words or not other_words or not other.has_times:
        return False
    return words[0].at_ms > other_words[0].at_ms


class _StreamTranscriber(TurnTranscriber):
    """Streams the user's audio to the STT and picks each turn's words from what it heard."""

    def __init__(
        self,
        user_stt: stt.STT,
        *,
        sample_rate: int,
        conn_options: APIConnectOptions,
        on_error: Callable[[Exception], None],
    ) -> None:
        self._stt = user_stt
        self._sample_rate = sample_rate
        self._conn_options = conn_options
        self._on_error = on_error

        self._words = _HeardWords()
        self._stream: stt.RecognizeStream | None = None
        self._silent_stream: stt.RecognizeStream | None = None
        self._stream_has_audio = False
        self._pushed_samples = 0
        self._tasks: set[asyncio.Task[None]] = set()

    def restart(self) -> None:
        for old_task in self._tasks:
            old_task.cancel()

        self._words = _HeardWords()
        self._stream = None
        self._pushed_samples = 0
        task = asyncio.create_task(self._stream_task(self._words))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    @utils.log_exceptions(logger=logger)
    async def _stream_task(self, words: _HeardWords) -> None:
        # a stream that reconnects by itself does not say so, and what it hears from then on
        # would be taken for a correction of what it heard before
        conn_options = replace(self._conn_options, max_retry=0)
        failures = 0
        while True:
            stream: stt.RecognizeStream | None = None
            error: Exception = APIConnectionError("the STT stream ended")
            try:
                stream = self._stt.stream(conn_options=conn_options)
                self._stream = stream
                self._stream_has_audio = False
                async for event in stream:
                    if event.type == stt.SpeechEventType.RECOGNITION_USAGE:
                        # counted from the audio sent, whether or not the STT answers
                        continue
                    failures = 0
                    words.on_speech_event(event)
            except Exception as e:
                error = e
            finally:
                if self._stream is stream:
                    self._stream = None
                if stream is not None:
                    await stream.aclose()

            words.on_stream_ended()
            retry_interval = self._conn_options._interval_for_retry(failures)
            if stream is not None and stream is self._silent_stream:
                error = SilentSTTError(f"the STT heard nothing in {_MAX_SILENT_TURNS} turns")
                # the connection was fine, and the user may be about to speak
                retry_interval = 0.0
            failures += 1
            retryable = not isinstance(error, APIError) or error.retryable
            if failures > self._conn_options.max_retry or not retryable:
                self._on_error(error)
            else:
                logger.warning(
                    "STT stream failed, opening another in %.1fs", retry_interval, exc_info=error
                )
            await asyncio.sleep(retry_interval)

    def push_audio(self, data: bytes) -> None:
        frame = rtc.AudioFrame(data, self._sample_rate, 1, len(data) // 2)
        self._pushed_samples += frame.samples_per_channel
        if self._stream is None:
            return
        if not self._stream_has_audio:
            # the STT counts from the first frame it is given, Fish Audio from the first of
            # the connection; the offset is as of now, when this frame has just ended
            self._stream.start_time_offset = self._pushed_samples / self._sample_rate
            self._stream_has_audio = True
        # a stream that just failed refuses audio until _stream_task replaces it
        with contextlib.suppress(RuntimeError):
            self._stream.push_frame(frame)

    async def transcribe(self, start_ms: int, end_ms: int) -> str:
        # the words of this connection, even if the next one starts in the meantime
        words = self._words
        await words.wait_for_turn(start_ms, end_ms)
        return words.turn_text(start_ms, end_ms)

    def latest(self, start_ms: int, end_ms: int) -> str:
        return self._words.turn_text(start_ms, end_ms)

    def end_turn(self, end_ms: int) -> None:
        self._words.end_turn(end_ms)
        if self._words.silent_turns < _MAX_SILENT_TURNS or self._stream is None:
            return
        self._words.silent_turns = 0
        # once it is closed, _stream_task opens another
        self._silent_stream = self._stream
        close_task = asyncio.create_task(self._stream.aclose())
        self._tasks.add(close_task)
        close_task.add_done_callback(self._tasks.discard)

    async def aclose(self) -> None:
        await utils.aio.cancel_and_wait(*self._tasks)
