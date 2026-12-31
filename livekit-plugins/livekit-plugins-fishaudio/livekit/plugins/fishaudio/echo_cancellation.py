"""Removes the agent's own voice from the user's audio, for lines that echo.

The voice to remove is taken from the session's audio output, so audio that an interruption or
a pause threw away is not in it. WebRTC's echo canceller, which comes with ``livekit.rtc``, does
the removing. It was made for a speaker and a microphone in one device, and here the echo comes
back over a network, so two things are added to it:

- The echo is several hundred milliseconds late, more than the canceller looks for. Its delay is
  measured, and the agent's voice is held back by most of it before the canceller gets it.
- The canceller needs a few seconds to learn an echo, learns again when the delay changes, and
  leaves some of a loud one. So audio that is only the agent's voice is turned down as well.
"""

from __future__ import annotations

import collections
import time
from typing import Literal

import numpy as np

from livekit import rtc
from livekit.agents import AgentSession
from livekit.agents.utils.audio import downmix_to_mono
from livekit.agents.voice import io

from .log import logger

_DEFAULT_SAMPLE_RATE = 24000
# WebRTC's canceller takes audio in steps of this length.
_STEP_MS = 10
# The sound of a voice is matched at this rate, which user audio has to be a multiple of.
_MATCH_RATE = 8000
_MATCH_STEP = _MATCH_RATE * _STEP_MS // 1000

# -- the agent's voice as it plays --
# User audio is the clock the voice is read on. When it stops (a muted track, lost frames) for
# longer than this, the voice skips ahead to what is playing now.
_MAX_BEHIND_S = 0.4
# The room input's frames are this long, so user audio that has just arrived started this long ago.
_USER_FRAME_S = 0.05
# User audio that was only late then comes in a burst, and the voice waits for it to pass.
_MAX_AHEAD_S = 0.1
# How much of the skipped voice is kept. The echo of the last of it can still be on its way.
_MAX_SKIPPED_S = 2.0
# A pause drops what the room output has queued. As long as there is more to play, that is 200 ms
# and up to one more frame of 50 ms.
_OUTPUT_QUEUE_S = 0.225

# -- holding the voice back --
# The canceller finds an echo by itself when it trails the voice by up to about 400 ms. Over
# WebRTC the echo is at least 350 ms late, and over a phone line 650 to 950 ms, so this is where
# the hold starts until the delay is measured.
_START_HOLD_MS = 250
_START_HOLD_PHONE_MS = 550
# The hold changes only when the echo trails the held voice by less or more than this, because
# the canceller has to learn the echo again after every change.
_MIN_TRAIL_MS = 10
_MAX_TRAIL_MS = 380
# The first measured delay is held to a tighter limit: delays creep up during a phone call, and
# one early change costs less than one in the middle of it.
_MAX_FIRST_TRAIL_MS = 250
# How far the echo trails the voice after a change, and what the canceller is told to expect.
_TRAIL_AFTER_CHANGE_MS = 150
_EXPECTED_TRAIL_MS = 120

# -- finding the echo and its delay --
_DETECT_MIC_MS = 400
_DETECT_MAX_DELAY_MS = 1500
_DETECT_EVERY_STEPS = 5
# How alike the user's audio and the agent's voice are, from 0 to 1, when one may echo the other.
# Two people talking at once are that much alike for a moment too, and matches 50 ms apart share
# most of their audio and can be wrong together. So a line is known to echo, and the delay counts,
# only once most of the last second of matches agree on the delay.
_ECHO_LIKENESS = 0.4
_DELAY_MATCHES = 20
_DELAY_MIN_AGREEING = 15
_DELAY_TOLERANCE_MS = 30
# After this much of the agent's voice, with time for its echo, a line without a match is clean.
_CLEAN_AFTER_STEPS = 100

# -- turning down what the canceller leaves --
_GATE_MIC_MS = 300
_GATE_MAX_TRAIL_MS = 500
_GATE_EVERY_STEPS = 2
_GATE_LIKENESS = 0.3
# That much audio still matches for a while after the echo has ended. So the last of it also has
# to be no louder than this many times the echo it would be. The room blurs an echo, which makes
# it last a little longer than the voice did.
_GATE_LAST_MS = 60
_GATE_BLUR_MS = 60
_GATE_MAX_LOUDER = 2.5
# -30 dB. An echo turned down by 20 dB could still interrupt the agent.
_GATE_GAIN = 0.03

# Audio below this level, as the RMS of 16-bit samples, is taken for silence.
_SILENCE_RMS = 30.0


def enable_echo_cancellation(session: AgentSession) -> None:
    """Remove the agent's own voice from the user's audio before the session hears it.

    Use it when the user's side does not cancel echo, as on speakerphones and some phone lines,
    and the agent interrupts or answers itself. It does nothing to a line without echo.

    Call it when the session has its audio input and output and before the agent speaks: after
    ``await session.start(...)``, or first thing in ``Agent.on_enter`` if the agent greets the
    user there. It lasts for the whole session, and calling it again does nothing. It works with
    any model.

    Noise cancellation in the room input runs before this and alters the echo, which makes the
    echo harder to remove.

    Args:
        session (AgentSession): The session to remove the echo from.

    Raises:
        RuntimeError: If the session has no audio input or output yet.
    """
    audio_input = session.input.audio
    audio_output = session.output.audio
    if audio_input is None or audio_output is None:
        raise RuntimeError(
            "the session has no audio input or output yet, enable echo cancellation after "
            "session.start()"
        )
    if _is_enabled(audio_input):
        return
    if session.current_speech is not None:
        # a speech keeps the audio output it started with
        logger.warning(
            "echo cancellation was enabled after the agent started to reply, so the echo of this "
            "reply is not removed"
        )

    played = _PlayedVoice()
    session.output.audio = _PlayedVoiceOutput(next_in_chain=audio_output, played=played)
    session.input.audio = _EchoCancellingInput(session, source=audio_input, played=played)


def _is_enabled(audio_input: io.AudioInput) -> bool:
    current: io.AudioInput | None = audio_input
    while current is not None:
        if isinstance(current, _EchoCancellingInput):
            return True
        current = current.source
    return False


class _PlayedVoice:
    """The agent's voice as it plays, read one step at a time as user audio arrives."""

    def __init__(self) -> None:
        self._sample_rate = _DEFAULT_SAMPLE_RATE
        self._resampler: rtc.AudioResampler | None = None
        self._unplayed = bytearray()
        # what played while there was no user audio to read it for
        self._skipped = bytearray()
        # when the first unplayed sample plays
        self._playhead_at = 0.0
        self._paused = False
        # paused while the last of the audio was queued, which plays on unless more comes
        self._pauses_on_more = False

    def set_sample_rate(self, sample_rate: int) -> None:
        if sample_rate == self._sample_rate:
            return
        self._catch_up()
        self.end_segment()
        self._unplayed = _resample(self._unplayed, self._sample_rate, sample_rate)
        self._skipped.clear()
        self._sample_rate = sample_rate

    def add(self, frame: rtc.AudioFrame) -> None:
        self._catch_up()
        if self._pauses_on_more:
            # the room output drops its queue when it gets more to play while paused
            self._pauses_on_more = False
            self._paused = True
            self._unplayed.clear()
        if not self._unplayed:
            self._playhead_at = time.time()

        frame = downmix_to_mono(frame)
        if frame.sample_rate == self._sample_rate:
            self._unplayed.extend(frame.data.tobytes())
            return
        if self._resampler is None:
            self._resampler = rtc.AudioResampler(frame.sample_rate, self._sample_rate)
        for resampled in self._resampler.push(frame):
            self._unplayed.extend(resampled.data.tobytes())

    def end_segment(self) -> None:
        if self._resampler is None:
            return
        for resampled in self._resampler.flush():
            self._unplayed.extend(resampled.data.tobytes())
        # the next segment can have another rate
        self._resampler = None

    def drop_unplayed(self) -> None:
        self._catch_up()
        self._unplayed.clear()
        self._resampler = None

    def pause(self) -> None:
        if self._paused:
            return
        self._catch_up()
        # the queue begins at what plays now, and the voice was last read a moment ago
        unread_s = max(time.time() - self._playhead_at, 0.0)
        queued_samples = int((unread_s + _OUTPUT_QUEUE_S) * self._sample_rate)
        queued_bytes = queued_samples * 2
        if len(self._unplayed) <= queued_bytes:
            self._pauses_on_more = True
            return
        self._paused = True
        del self._unplayed[:queued_bytes]

    def resume(self) -> None:
        self._pauses_on_more = False
        # the session also resumes outputs that were not paused
        if not self._paused:
            return
        self._paused = False
        self._playhead_at = time.time()

    def read_step(self) -> bytes:
        silence = bytes(self._step_bytes)
        self._catch_up()
        ahead_s = self._playhead_at - time.time()
        if self._paused or ahead_s > _MAX_AHEAD_S:
            return silence
        step = bytes(self._unplayed[: self._step_bytes])
        del self._unplayed[: self._step_bytes]
        self._playhead_at += _STEP_MS / 1000
        # silence after the last of it
        return step + silence[len(step) :]

    def take_skipped_steps(self) -> list[bytes]:
        """The last of what was skipped since the previous call."""
        self._catch_up()
        steps = []
        for start in range(0, len(self._skipped), self._step_bytes):
            steps.append(bytes(self._skipped[start : start + self._step_bytes]))
        self._skipped.clear()
        return steps

    @property
    def _step_bytes(self) -> int:
        return self._sample_rate * _STEP_MS // 1000 * 2

    def _catch_up(self) -> None:
        """Skip what played while there was no user audio to read it for."""
        if self._paused or not self._unplayed:
            return
        behind_s = time.time() - self._playhead_at
        if behind_s <= _MAX_BEHIND_S:
            return
        behind_steps = int((behind_s - _USER_FRAME_S) * 1000 / _STEP_MS)
        behind_bytes = behind_steps * self._step_bytes
        # silence after the last of it
        self._skipped.extend(self._unplayed[:behind_bytes].ljust(behind_bytes, b"\x00"))
        max_skipped_steps = int(_MAX_SKIPPED_S * 1000 / _STEP_MS)
        del self._skipped[: -max_skipped_steps * self._step_bytes]
        del self._unplayed[:behind_bytes]
        self._playhead_at += behind_steps * _STEP_MS / 1000


class _PlayedVoiceOutput(io.AudioOutput):
    """Passes the agent's audio on unchanged, and keeps a copy of what plays."""

    def __init__(self, *, next_in_chain: io.AudioOutput, played: _PlayedVoice) -> None:
        super().__init__(
            label="FishAudioEchoCancellation",
            next_in_chain=next_in_chain,
            capabilities=io.AudioOutputCapabilities(pause=True),
        )
        self._played = played

    @property
    def sample_rate(self) -> int | None:
        return self.next_in_chain.sample_rate if self.next_in_chain else None

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        if self.next_in_chain:
            await self.next_in_chain.capture_frame(frame)
        await super().capture_frame(frame)
        self._played.add(frame)

    def flush(self) -> None:
        super().flush()
        if self.next_in_chain:
            self.next_in_chain.flush()
        self._played.end_segment()

    def clear_buffer(self) -> None:
        if self.next_in_chain:
            self.next_in_chain.clear_buffer()
        self._played.drop_unplayed()

    def pause(self) -> None:
        super().pause()
        self._played.pause()

    def resume(self) -> None:
        super().resume()
        self._played.resume()


class _EchoCancellingInput(io.AudioInput):
    """The user's audio without the agent's voice in it."""

    def __init__(
        self, session: AgentSession, *, source: io.AudioInput, played: _PlayedVoice
    ) -> None:
        super().__init__(label="FishAudioEchoCancellation", source=source)
        self._session = session
        self._source = source
        self._played = played
        self._canceller: _EchoCanceller | None = None
        # user audio short of a step waits here for the next frame
        self._unprocessed = bytearray()
        self._warned_format = False

    async def __anext__(self) -> rtc.AudioFrame:
        while True:
            frame = await self._source.__anext__()
            if frame.num_channels != 1 or frame.sample_rate % _MATCH_RATE != 0:
                self._warn_format(frame)
                return frame

            cleaned = self._process(frame)
            if cleaned:
                return rtc.AudioFrame(
                    data=cleaned,
                    sample_rate=frame.sample_rate,
                    num_channels=1,
                    samples_per_channel=len(cleaned) // 2,
                    userdata=frame.userdata,
                )

    def _process(self, frame: rtc.AudioFrame) -> bytes:
        canceller = self._canceller
        if canceller is None or canceller.sample_rate != frame.sample_rate:
            # only now is it known who the user is and what their audio is like
            hold_ms = _START_HOLD_PHONE_MS if _is_phone_call(self._session) else _START_HOLD_MS
            canceller = _EchoCanceller(frame.sample_rate, hold_ms=hold_ms)
            self._canceller = canceller
            self._played.set_sample_rate(frame.sample_rate)
            self._unprocessed.clear()

        step_bytes = frame.sample_rate * _STEP_MS // 1000 * 2
        for skipped_voice in self._played.take_skipped_steps():
            # there was no user audio, which is as good as silence
            canceller.process(bytes(step_bytes), skipped_voice)

        self._unprocessed.extend(frame.data.tobytes())
        cleaned = bytearray()
        while len(self._unprocessed) >= step_bytes:
            mic = bytes(self._unprocessed[:step_bytes])
            del self._unprocessed[:step_bytes]
            voice = self._played.read_step()
            cleaned.extend(canceller.process(mic, voice))
        return bytes(cleaned)

    def _warn_format(self, frame: rtc.AudioFrame) -> None:
        if self._warned_format:
            return
        self._warned_format = True
        logger.warning(
            "echo is not cancelled: the user's audio has to be mono, at a multiple of 8 kHz",
            extra={"sample_rate": frame.sample_rate, "num_channels": frame.num_channels},
        )


def _is_phone_call(session: AgentSession) -> bool:
    try:
        user = session.room_io.linked_participant
    except RuntimeError:
        # the session's audio does not come from a room
        return False
    return user is not None and user.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP


class _EchoCanceller:
    """Subtracts the agent's voice from the user's audio, one step at a time."""

    def __init__(self, sample_rate: int, *, hold_ms: int) -> None:
        self.sample_rate = sample_rate
        self._bytes_per_ms = sample_rate * 2 // 1000
        self._apm = rtc.AudioProcessingModule(echo_cancellation=True, high_pass_filter=True)
        self._apm.set_stream_delay_ms(_EXPECTED_TRAIL_MS)
        self._detector = _EchoDetector()
        self._gate = _ResidualEchoGate()

        self._hold_ms = hold_ms
        self._held_voice = bytearray(hold_ms * self._bytes_per_ms)
        self._max_trail_ms = _MAX_FIRST_TRAIL_MS

    def process(self, mic: bytes, voice: bytes) -> bytes:
        mic_match = self._for_matching(mic)
        voice_match = self._for_matching(voice)
        self._detector.push(mic_match, voice_match)
        self._follow_delay()

        self._held_voice.extend(voice)
        held_voice = bytes(self._held_voice[: len(voice)])
        del self._held_voice[: len(voice)]

        cleaned = self._cancel(mic, held_voice)
        cleaned = self._gate.process(cleaned, mic_match, voice_match, hold_ms=self._hold_ms)
        if self._detector.line == "clean":
            # Cancelling dulls a user who talks over the agent a little, so audio without an
            # echo is left alone. The canceller still ran, and is ready if one turns up.
            return mic
        return cleaned

    def _cancel(self, mic: bytes, held_voice: bytes) -> bytes:
        samples = len(mic) // 2
        voice_frame = rtc.AudioFrame(bytearray(held_voice), self.sample_rate, 1, samples)
        mic_frame = rtc.AudioFrame(bytearray(mic), self.sample_rate, 1, samples)
        self._apm.process_reverse_stream(voice_frame)
        # in place
        self._apm.process_stream(mic_frame)
        return mic_frame.data.tobytes()

    def _follow_delay(self) -> None:
        """Hold the voice back so that the echo trails it by what the canceller handles."""
        delay_ms = self._detector.delay_ms
        if delay_ms is None:
            return
        trail_ms = delay_ms - self._hold_ms
        in_reach = _MIN_TRAIL_MS <= trail_ms <= self._max_trail_ms
        self._max_trail_ms = _MAX_TRAIL_MS
        if in_reach:
            return

        hold_ms = max(delay_ms - _TRAIL_AFTER_CHANGE_MS, 0)
        change_bytes = (hold_ms - self._hold_ms) * self._bytes_per_ms
        if change_bytes > 0:
            self._held_voice[0:0] = bytes(change_bytes)
        else:
            del self._held_voice[:-change_bytes]
        if hold_ms != self._hold_ms:
            logger.debug("echo delay changed", extra={"delay_ms": delay_ms, "hold_ms": hold_ms})
        self._hold_ms = hold_ms

    def _for_matching(self, data: bytes) -> np.ndarray:
        samples = np.frombuffer(data, dtype=np.int16).astype(np.float64)
        return samples.reshape(_MATCH_STEP, -1).mean(axis=1)


class _EchoDetector:
    """Tells whether the agent's voice comes back in the user's audio, and how late."""

    def __init__(self) -> None:
        self.line: Literal["unknown", "echo", "clean"] = "unknown"
        self.delay_ms: int | None = None
        self._mic = _silence(_DETECT_MIC_MS)
        self._voice = _silence(_DETECT_MIC_MS + _DETECT_MAX_DELAY_MS)
        self._steps = 0
        # steps of the agent's voice whose echo, if there is one, has had time to come back
        self._echoable_steps = 0
        self._recent_delays_ms: collections.deque[int] = collections.deque(maxlen=_DELAY_MATCHES)

    def push(self, mic: np.ndarray, voice: np.ndarray) -> None:
        self._mic = _slide(self._mic, mic)
        self._voice = _slide(self._voice, voice)
        self._steps += 1
        longest_ago = self._voice[len(self._mic) - _MATCH_STEP : len(self._mic)]
        if _rms(longest_ago) > _SILENCE_RMS:
            self._echoable_steps += 1
        if self._steps % _DETECT_EVERY_STEPS != 0:
            return

        match = _find_voice(self._voice, self._mic)
        if match is None:
            # a silent user does not make the line clean: they may be muted, and echo later
            return
        likeness, delay_samples = match
        if likeness >= _ECHO_LIKENESS:
            delay_ms = delay_samples * 1000 // _MATCH_RATE
            self._recent_delays_ms.append(delay_ms)
            self._update_delay()

        if self.delay_ms is not None:
            self.line = "echo"
        elif likeness >= _ECHO_LIKENESS:
            # also when it was clean, as an echo can start in the middle of a call
            self.line = "unknown"
        elif self._echoable_steps >= _CLEAN_AFTER_STEPS:
            self.line = "clean"

    def _update_delay(self) -> None:
        if len(self._recent_delays_ms) < _DELAY_MATCHES:
            return
        median_ms = sorted(self._recent_delays_ms)[_DELAY_MATCHES // 2]
        agreeing = 0
        for delay_ms in self._recent_delays_ms:
            if abs(delay_ms - median_ms) <= _DELAY_TOLERANCE_MS:
                agreeing += 1
        if agreeing >= _DELAY_MIN_AGREEING:
            self.delay_ms = median_ms


class _ResidualEchoGate:
    """Turns the user's audio down while it is only the agent's echo.

    This is told from the audio as it came in. What the canceller leaves of an echo is too
    distorted to match the agent's voice, while a raw echo matches it well, until the user
    talks over it.
    """

    def __init__(self) -> None:
        self._mic = _silence(_GATE_MIC_MS)
        # the voice is never held back for longer than the longest delay
        self._voice = _silence(_GATE_MIC_MS + _GATE_MAX_TRAIL_MS + _DETECT_MAX_DELAY_MS)
        self._steps = 0
        self._gain = 1.0
        self._next_gain = 1.0

    def process(self, cleaned: bytes, mic: np.ndarray, voice: np.ndarray, *, hold_ms: int) -> bytes:
        samples = np.frombuffer(cleaned, dtype=np.int16)
        # gliding from one gain to the next makes no click
        gain = np.linspace(self._gain, self._next_gain, len(samples))
        self._gain = self._next_gain
        gated = (samples * gain).astype(np.int16).tobytes()

        self._mic = _slide(self._mic, mic)
        self._voice = _slide(self._voice, voice)
        self._steps += 1
        if self._steps % _GATE_EVERY_STEPS == 0:
            self._next_gain = _GATE_GAIN if self._is_only_echo(hold_ms) else 1.0
        return gated

    def _is_only_echo(self, hold_ms: int) -> bool:
        # The voice as the canceller has it, held back. Taken from what played, it is right
        # as soon as the hold changes, which is when the canceller misses the most.
        held_until = len(self._voice) - _match_samples(hold_ms)
        held_from = held_until - _match_samples(_GATE_MIC_MS + _GATE_MAX_TRAIL_MS)
        match = _find_voice(self._voice[held_from:held_until], self._mic)
        if match is None:
            return False
        likeness, trail_samples = match
        if likeness < _GATE_LIKENESS:
            return False

        # the part of the voice that the user's audio matched
        matched_until = held_until - trail_samples
        matched = self._voice[matched_until - len(self._mic) : matched_until]
        echo_gain = _rms(self._mic) / _rms(matched)
        last_echo = echo_gain * _rms(matched[-_match_samples(_GATE_LAST_MS + _GATE_BLUR_MS) :])
        last_mic = _rms(self._mic[-_match_samples(_GATE_LAST_MS) :])
        return last_mic <= max(_GATE_MAX_LOUDER * last_echo, _SILENCE_RMS)


def _find_voice(voice: np.ndarray, mic: np.ndarray) -> tuple[float, int] | None:
    """Look for the part of ``voice`` that ``mic`` sounds most like.

    Both end now, and ``voice`` starts earlier.

    Returns:
        How alike the two are, from 0 to 1, and how many samples later ``mic`` has it.
        None if either is silent.
    """
    mic = mic - mic.mean()
    if _rms(mic) < _SILENCE_RMS:
        return None
    # the energy of every stretch of the voice as long as the mic audio
    energy_until = np.concatenate([[0.0], np.cumsum(voice**2)])
    voice_energy = energy_until[len(mic) :] - energy_until[: -len(mic)]
    # a stretch with hardly any voice in it is like anything
    voiced = voice_energy > len(mic) * _SILENCE_RMS**2
    if not voiced.any():
        return None

    # normalized cross-correlation, by FFT
    fft_size = 2 ** int(np.ceil(np.log2(len(voice))))
    spectrum = np.fft.rfft(voice, fft_size) * np.conj(np.fft.rfft(mic, fft_size))
    correlation = np.abs(np.fft.irfft(spectrum, fft_size)[: len(voice_energy)])
    mic_energy = float(mic @ mic)
    likeness = np.zeros(len(voice_energy))
    likeness[voiced] = correlation[voiced] / np.sqrt(voice_energy[voiced] * mic_energy)

    best = int(np.argmax(likeness))
    return float(likeness[best]), len(voice) - len(mic) - best


def _resample(samples: bytearray, from_rate: int, to_rate: int) -> bytearray:
    resampler = rtc.AudioResampler(from_rate, to_rate)
    resampled = bytearray()
    for frame in [*resampler.push(samples), *resampler.flush()]:
        resampled.extend(frame.data.tobytes())
    return resampled


def _match_samples(duration_ms: int) -> int:
    return _MATCH_RATE * duration_ms // 1000


def _silence(duration_ms: int) -> np.ndarray:
    return np.zeros(_match_samples(duration_ms))


def _slide(window: np.ndarray, newest: np.ndarray) -> np.ndarray:
    return np.concatenate([window[len(newest) :], newest])


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples**2)))
