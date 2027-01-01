"""RecorderIO places both channels on one absolute timeline.

The user's audio goes where it arrived, the agent's where the sink reported it played, and
whatever nothing was written over stays silent.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import av
import numpy as np
import pytest

from livekit import rtc
from livekit.agents.types import USERDATA_SYNTHETIC_SILENCE
from livekit.agents.utils.audio import silence_frame_like
from livekit.agents.voice import io
from livekit.agents.voice.recorder_io import recorder_io as recorder_module
from livekit.agents.voice.recorder_io.recorder_io import (
    RecorderAudioOutput,
    RecorderIO,
    _Captured,
    _Track,
)

pytestmark = pytest.mark.unit

RATE = 48000
_CLOCK = "livekit.agents.voice.recorder_io.recorder_io.time.time"


def _tone(
    seconds: float, *, sample_rate: int = RATE, channels: int = 1, level: int = 0
) -> rtc.AudioFrame:
    """Silence, or a 1kHz tone that survives the opus encoder."""
    n = round(seconds * sample_rate)
    if level:
        phase = 2 * np.pi * 1000 * np.arange(n) / sample_rate
        wave = (level * np.sin(phase)).astype(np.int16)
    else:
        wave = np.zeros(n, dtype=np.int16)
    data = np.repeat(wave, channels) if channels > 1 else wave
    return rtc.AudioFrame(data.tobytes(), sample_rate, channels, n)


# ---------------------------------------------------------------------------
# RecorderAudioOutput: audio goes where the sink says it played
# ---------------------------------------------------------------------------


def _placing_output() -> tuple[RecorderAudioOutput, list[tuple[float, rtc.AudioFrame]]]:
    placed: list[tuple[float, rtc.AudioFrame]] = []
    output = RecorderAudioOutput(
        recording_io=MagicMock(recording=True),
        audio_output=None,
        on_played=lambda started_at, frame: placed.append((started_at, frame)),
    )
    return output, placed


async def test_reports_place_audio_at_the_time_it_played() -> None:
    """A gap between two reports is a gap in the recording, not silence moved to the front."""
    output, placed = _placing_output()
    await output.capture_frame(_tone(1.0))
    output.flush()

    output.on_playback_progressed(started_at=100.0, offset=0.0, duration=0.4)
    output.on_playback_progressed(started_at=101.0, offset=0.4, duration=0.6)
    output.on_playback_finished(playback_position=1.0, interrupted=False)

    assert [t for t, _ in placed] == [100.0, 101.0]
    assert [round(f.duration, 3) for _, f in placed] == [0.4, 0.6]


async def test_a_report_skips_the_audio_that_never_played() -> None:
    """Audio dropped from the sink's queue is a hole in the middle, not a shortened end."""
    output, placed = _placing_output()
    await output.capture_frame(_tone(1.0))
    output.flush()

    # 0.2s of the segment was discarded on pause, so the next run resumes past it
    output.on_playback_progressed(started_at=100.0, offset=0.0, duration=0.3)
    output.on_playback_progressed(started_at=100.8, offset=0.5, duration=0.5)
    output.on_playback_finished(playback_position=0.8, interrupted=False)

    assert [t for t, _ in placed] == [100.0, 100.8]
    assert [round(f.duration, 3) for _, f in placed] == [0.3, 0.5]


async def test_a_sink_that_reports_nothing_is_anchored_at_playback_started() -> None:
    """The fallback is the shape a remote sink sends: one report for the whole segment."""
    output, placed = _placing_output()
    await output.capture_frame(_tone(1.0))
    output.flush()

    output.on_playback_started(created_at=100.0)
    now = 105.0  # noticed long after the audio really stopped
    with patch(_CLOCK, side_effect=lambda: now):
        output.on_playback_finished(playback_position=1.0, interrupted=False)

    assert len(placed) == 1
    started_at, frame = placed[0]
    assert started_at == 100.0  # not 105.0 - 1.0, which is where the old recorder put it
    assert round(frame.duration, 3) == 1.0


async def test_a_sink_with_no_start_of_its_own_falls_back_to_the_segment_end() -> None:
    """Last resort for a remote sink that never reports a start: date it from the finish."""
    output, placed = _placing_output()
    await output.capture_frame(_tone(1.0))
    output.flush()

    now = 105.0
    with patch(_CLOCK, side_effect=lambda: now):
        output.on_playback_finished(playback_position=1.0, interrupted=False)

    assert len(placed) == 1
    assert placed[0][0] == pytest.approx(104.0)


async def test_the_fallback_truncates_an_interrupted_segment() -> None:
    output, placed = _placing_output()
    await output.capture_frame(_tone(1.0))
    output.flush()

    output.on_playback_started(created_at=100.0)
    output.on_playback_finished(playback_position=0.4, interrupted=True)

    assert len(placed) == 1
    assert round(placed[0][1].duration, 3) == 0.4


class _RemoteSink(io.AudioOutput):
    """A leaf shaped like a remote avatar worker: no runs, a position only at the end."""

    def __init__(self, started_at: float = 100.0) -> None:
        super().__init__(label="test", capabilities=io.AudioOutputCapabilities(pause=True))
        self._started_at = started_at
        self._received = 0.0

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        if not self._received:
            self.on_playback_started(created_at=self._started_at)
        self._received += frame.duration

    def flush(self) -> None:
        super().flush()

    def clear_buffer(self) -> None:
        pass

    def finish_segment(self) -> None:
        self.on_playback_finished(playback_position=self._received, interrupted=False)


class _ReportingSink(_RemoteSink):
    """A leaf with a local playhead, which reports it as it is cleared."""

    def __init__(self, played: float = 0.0, started_at: float = 100.0) -> None:
        super().__init__(started_at=started_at)
        self._played = played

    def clear_buffer(self) -> None:
        self.on_playback_progressed(started_at=self._started_at, offset=0.0, duration=self._played)


async def test_a_detached_sink_places_only_the_audio_it_played() -> None:
    """A swap mid-playout must not record what the old sink still held."""
    placed: list[tuple[float, rtc.AudioFrame]] = []
    output = RecorderAudioOutput(
        recording_io=MagicMock(recording=True),
        audio_output=_ReportingSink(played=0.4),
        on_played=lambda started_at, frame: placed.append((started_at, frame)),
    )
    proxy = output.next_in_chain
    assert isinstance(proxy, io._AudioSinkProxy)

    await output.capture_frame(_tone(1.0))
    output.flush()
    output.on_playback_started(created_at=100.0)

    proxy.set_next_in_chain(_ReportingSink())  # 0.6s of the segment never played

    assert len(placed) == 1
    started_at, frame = placed[0]
    assert started_at == 100.0
    assert round(frame.duration, 3) == 0.4


def _second(frame: rtc.AudioFrame) -> int:
    """Which second of the marked segment a placed frame holds."""
    data = np.frombuffer(frame.data, dtype=np.int16)
    return int(np.unique(data)[0]) // 100 - 1


def _marked(second: int) -> rtc.AudioFrame:
    """One second of audio whose samples name their place in the segment."""
    data = np.full(RATE, (second + 1) * 100, dtype=np.int16)
    return rtc.AudioFrame(data.tobytes(), RATE, 1, RATE)


async def _swap_mid_segment(
    old: _RemoteSink, new: _RemoteSink
) -> list[tuple[float, rtc.AudioFrame]]:
    """A 10s segment whose sink is replaced after 5s, and where the recorder puts it."""
    placed: list[tuple[float, rtc.AudioFrame]] = []
    output = RecorderAudioOutput(
        recording_io=MagicMock(recording=True),
        audio_output=old,
        on_played=lambda started_at, frame: placed.append((started_at, frame)),
    )
    proxy = output.next_in_chain
    assert isinstance(proxy, io._AudioSinkProxy)

    for s in range(5):
        await output.capture_frame(_marked(s))
    proxy.set_next_in_chain(new)
    for s in range(5, 10):
        await output.capture_frame(_marked(s))
    output.flush()
    new.finish_segment()
    return placed


async def test_a_sink_taking_over_a_segment_places_its_own_half() -> None:
    """It counts from its own zero, so only the segment knows where its audio belongs."""
    placed = await _swap_mid_segment(
        _ReportingSink(played=2.0, started_at=100.0), _RemoteSink(started_at=105.0)
    )

    assert [(t, _second(f), round(f.duration, 3)) for t, f in placed] == [
        (100.0, 0, 2.0),  # what the old sink reported playing
        (105.0, 5, 5.0),  # the rest, which the new sink reports only as a position
    ]


async def test_a_detached_sink_that_reports_nothing_keeps_its_half() -> None:
    """Everything it was given counts as played, the same as when a segment ends on it."""
    placed = await _swap_mid_segment(_RemoteSink(started_at=100.0), _RemoteSink(started_at=105.0))

    assert [(t, _second(f), round(f.duration, 3)) for t, f in placed] == [
        (100.0, 0, 5.0),
        (105.0, 5, 5.0),
    ]


async def test_each_sink_of_a_segment_places_the_stretch_it_was_given() -> None:
    placed: list[tuple[float, rtc.AudioFrame]] = []
    output = RecorderAudioOutput(
        recording_io=MagicMock(recording=True),
        audio_output=_RemoteSink(started_at=100.0),
        on_played=lambda started_at, frame: placed.append((started_at, frame)),
    )
    proxy = output.next_in_chain
    assert isinstance(proxy, io._AudioSinkProxy)
    second, third = _RemoteSink(started_at=104.0), _RemoteSink(started_at=107.0)

    for s in range(4):
        await output.capture_frame(_marked(s))
    proxy.set_next_in_chain(second)
    for s in range(4, 7):
        await output.capture_frame(_marked(s))
    proxy.set_next_in_chain(third)
    for s in range(7, 10):
        await output.capture_frame(_marked(s))
    output.flush()
    third.finish_segment()

    assert [(t, _second(f), round(f.duration, 3)) for t, f in placed] == [
        (100.0, 0, 4.0),
        (104.0, 4, 3.0),
        (107.0, 7, 3.0),
    ]


async def test_a_segment_in_flight_holds_the_timeline() -> None:
    """The writer cannot settle a window whose agent audio has not been reported yet."""
    output, _ = _placing_output()
    assert output.pending_since is None

    await output.capture_frame(_tone(1.0))
    assert output.pending_since is not None

    output.on_playback_progressed(started_at=100.0, offset=0.0, duration=1.0)
    output.on_playback_finished(playback_position=1.0, interrupted=False)
    assert output.pending_since is None


async def test_finishing_output_marks_its_recorder_run_ended() -> None:
    recorder = MagicMock(recording=True)
    output = RecorderAudioOutput(
        recording_io=recorder,
        audio_output=None,
        on_played=lambda _started_at, _frame: None,
    )

    await output.capture_frame(_tone(0.1))
    output.on_playback_finished(playback_position=0.1, interrupted=False)

    recorder._end_run.assert_called_once_with(channel=1)


# ---------------------------------------------------------------------------
# _Track: the absolute timeline
# ---------------------------------------------------------------------------


def _loud(samples: int, sample_rate: int = 1000, channels: int = 1) -> rtc.AudioFrame:
    data = np.full(samples * channels, 1000, dtype=np.int16)
    return rtc.AudioFrame(data.tobytes(), sample_rate, channels, samples)


def test_placed_audio_lands_at_its_own_timestamp() -> None:
    track = _Track(sample_rate=1000, t0=0.0)
    track.push(2.0, _loud(100))

    block = track.take(0, 3000)
    assert np.all(block[:2000] == 0.0)  # unwritten time is silence
    assert np.all(block[2000:2100] > 0.0)
    assert np.all(block[2100:] == 0.0)


def test_a_gap_between_runs_stays_a_gap() -> None:
    track = _Track(sample_rate=1000, t0=0.0)
    track.push(0.0, _loud(100))
    track.push(0.5, _loud(100))

    block = track.take(0, 1000)
    assert np.all(block[:100] > 0.0)
    assert np.all(block[100:500] == 0.0)
    assert np.all(block[500:600] > 0.0)


def test_audio_arriving_after_its_window_was_written_is_dropped_and_counted() -> None:
    track = _Track(sample_rate=1000, t0=0.0)
    track.take(0, 2000)  # the first two seconds have already gone to the encoder
    track.push(0.5, _loud(100))

    assert np.all(track.take(2000, 3000) == 0.0)
    assert track.dropped_samples == 100


def test_a_run_is_re_anchored_when_its_clock_drifts() -> None:
    track = _Track(sample_rate=1000, t0=0.0)
    track.push(0.0, _loud(100))
    track.push(0.1, _loud(100))  # contiguous, extends the run
    track.push(5.0, _loud(100))  # beyond tolerance, anchors on its own timestamp

    assert [pos for pos, _ in track._placed] == [0, 100, 5000]


@pytest.mark.parametrize("source_rate", [48000, 24000])
def test_a_backlog_is_placed_when_it_was_captured(source_rate: int) -> None:
    """Frames held up by a blocked event loop all arrive at once, behind the audio before them."""

    def frame(level: int) -> rtc.AudioFrame:
        n = round(0.05 * source_rate)
        return rtc.AudioFrame(np.full(n, level, dtype=np.int16).tobytes(), source_rate, 1, n)

    track = _Track(sample_rate=48000, t0=0.0)
    for i in range(4):  # 200ms on time
        track.push(i * 0.05, frame(1000 * (i + 1)))
    for i in range(4, 16):  # 600ms captured during the block, delivered at 0.83s
        track.push(0.83 - 0.05, frame(1000 * (i + 1)))
    for i in range(16, 20):  # on time again
        track.push(i * 0.05, frame(1000 * (i + 1)))
    track.end_run()

    centers = track.take(0, 48000)[1200::2400]  # the middle of every 50ms
    assert np.round(centers * 32768 / 1000).tolist() == list(range(1, 21))


def test_a_backlog_from_before_the_recording_is_cut_at_its_start() -> None:
    """A client can send the seconds it captured before the agent joined in one go."""
    track = _Track(sample_rate=1000, t0=0.0)
    for level in range(1, 11):  # one second of audio, delivered 0.3s into the recording
        data = np.full(100, 1000 * level, dtype=np.int16)
        track.push(0.2, rtc.AudioFrame(data.tobytes(), 1000, 1, 100))
    track.push(0.3, _loud(100))

    centers = track.take(0, 400)[50::100]
    assert np.round(centers * 32768 / 1000).tolist() == [8, 9, 10, 1]
    assert track.dropped_samples == 0  # it was never part of the recording


def test_a_run_that_is_catching_up_is_not_settled_yet() -> None:
    track = _Track(sample_rate=1000, t0=0.0)
    for i in range(10):
        track.push(i * 0.1, _loud(100))
    assert track.settled_through(1.0) == 1000

    for _ in range(3):
        track.push(1.9, _loud(100))  # held up until 2.0s, and there may be more
    assert track.settled_through(2.0) == 1000
    assert track.settled_through(0.9) == 900
    assert track.settled_through(2.5) == 2500  # the source went quiet instead

    track.push(2.0, _loud(100))  # back to real time
    assert track.settled_through(2.1) == 2100


def test_a_source_below_the_recording_rate_is_resampled_in_place() -> None:
    track = _Track(sample_rate=48000, t0=0.0)
    track.push(1.0, _loud(2400, sample_rate=24000))  # 100ms at 24kHz
    track.push(9.0, _loud(2400, sample_rate=24000))  # a new run, so the first one is complete

    block = track.take(0, 48000 * 2)
    assert np.all(block[:48000] == 0.0)
    # 100ms of audio, twice as many samples at the recording rate; the samples the resampler
    # still held when the run ended are part of it
    assert np.count_nonzero(block[48000:]) == pytest.approx(4800, abs=50)


def test_ending_a_run_places_the_resampler_tail_before_the_writer_advances() -> None:
    track = _Track(sample_rate=48000, t0=0.0)
    track.push(1.0, _loud(2400, sample_rate=24000))  # 100ms at 24kHz
    track.end_run()

    block = track.take(0, 48000 * 2)
    assert np.all(block[:48000] == 0.0)
    assert np.count_nonzero(block[48000:]) == pytest.approx(4800, abs=50)


def test_ending_a_run_reanchors_the_next_segment_after_a_short_gap() -> None:
    track = _Track(sample_rate=1000, t0=0.0)
    track.push(0.0, _loud(100))
    track.end_run()
    track.push(0.15, _loud(100))  # the 50ms gap is below the drift tolerance

    assert [pos for pos, _ in track._placed] == [0, 150]


def test_ending_a_resampled_run_twice_is_idempotent() -> None:
    track = _Track(sample_rate=48000, t0=0.0)
    track.push(1.0, _loud(2400, sample_rate=24000))
    track.end_run()  # output playback ended
    track.end_run()  # RecorderIO closed before another run began

    block = track.take(0, 48000 * 2)
    assert np.count_nonzero(block[48000:]) == pytest.approx(4800, abs=50)


def test_the_writer_waits_for_samples_the_resampler_still_holds() -> None:
    """A resampler reports its input as arrived before it emits it, so a cursor placed at
    the arrival time would write silence over audio that is still on its way."""
    track = _Track(sample_rate=48000, t0=0.0)
    for i in range(10):  # 500ms of continuous 24kHz input, as room_io delivers it
        track.push(i * 0.05, _loud(1200, sample_rate=24000))

    arrived = round(0.5 * 48000)
    assert track.placed_through is not None
    assert track.placed_through < arrived  # the resampler is still holding the difference

    block = track.take(0, track.placed_through)
    track.push(0.5, _loud(1200, sample_rate=24000))
    block = np.concatenate([block, track.take(track.placed_through, arrived)])
    assert np.count_nonzero(block) == len(block)  # no gap where the held-back samples belong


def test_ending_a_stalled_run_leaves_its_tail_where_the_cursor_can_reach_it() -> None:
    """When a source stops, the writer ends its run before it moves past it, so the samples
    the resampler still holds land at the cursor instead of behind it."""
    track = _Track(sample_rate=48000, t0=0.0)
    for i in range(10):  # 500ms of 24kHz input, then the source goes quiet
        track.push(i * 0.05, _loud(1200, sample_rate=24000))

    cursor = track.placed_through
    assert cursor is not None
    written = track.take(0, cursor)  # the writer has written everything placed so far
    track.end_run()
    tail = track.take(cursor, cursor + 48000)

    # all 500ms survives: what was placed, plus the tail the resampler was holding
    assert np.count_nonzero(written) + np.count_nonzero(tail) == pytest.approx(24000, abs=50)
    assert track.dropped_samples == 0


def test_a_track_holding_nothing_back_does_not_hold_the_writer() -> None:
    track = _Track(sample_rate=48000, t0=0.0)
    assert track.placed_through is None  # nothing pushed yet

    track.push(0.0, _loud(4800, sample_rate=48000))  # recording rate, so no resampler
    assert track.placed_through is None


def test_a_stereo_source_is_mixed_down() -> None:
    track = _Track(sample_rate=1000, t0=0.0)
    track.push(0.0, _loud(100, channels=2))

    block = track.take(0, 200)
    assert np.count_nonzero(block) == 100  # samples, not interleaved values
    assert block[0] == pytest.approx(1000 / 32768, abs=1e-4)


# ---------------------------------------------------------------------------
# RecorderIO end to end: a file whose channels sit where the audio happened
# ---------------------------------------------------------------------------


class _Source(io.AudioInput):
    """Hands over pre-made frames, one per pull."""

    def __init__(self) -> None:
        super().__init__(label="test")
        self.frames: list[rtc.AudioFrame] = []

    async def __anext__(self) -> rtc.AudioFrame:
        if not self.frames:
            raise StopAsyncIteration
        return self.frames.pop(0)


class _Sink(io.AudioOutput):
    """A leaf that accepts audio and reports nothing of its own."""

    def __init__(self) -> None:
        super().__init__(label="test", capabilities=io.AudioOutputCapabilities(pause=False))

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)

    def flush(self) -> None:
        super().flush()

    def clear_buffer(self) -> None:
        pass


def _decode(path: Path) -> tuple[np.ndarray, int]:
    with av.open(str(path)) as container:
        rate = container.streams.audio[0].rate
        blocks = [f.to_ndarray() for f in container.decode(audio=0)]
    pcm = np.concatenate(blocks, axis=1)
    return (pcm.reshape(-1, 2).T if pcm.shape[0] == 1 else pcm), rate


def _energy_bins(channel: np.ndarray, rate: int, width: float = 0.25) -> list[bool]:
    step = int(rate * width)
    return [
        bool(np.max(np.abs(channel[i : i + step])) > 0.01) for i in range(0, len(channel), step)
    ]


async def test_a_recording_matches_when_each_channel_happened(tmp_path: Path) -> None:
    """A stalled agent and a muted microphone both record as themselves.

    The agent speaks 0.5s, goes quiet for 0.5s, speaks 0.5s. The microphone delivers for the
    first second, then stops. Neither hole may be filled by moving the audio around it.
    """
    now = 1000.0
    path = tmp_path / "session.ogg"

    with patch(_CLOCK, side_effect=lambda: now):
        source, sink = _Source(), _Sink()
        recorder = RecorderIO(agent_session=MagicMock(), sample_rate=RATE)
        audio_in = recorder.record_input(source)
        audio_out = recorder.record_output(sink)
        await recorder.start(output_path=path)
        t0 = now

        # a microphone that delivers for one second, then goes quiet
        for _ in range(10):
            now += 0.1
            source.frames.append(_tone(0.1, level=8000))
            await audio_in.__anext__()

        # the agent speaks, stalls, then speaks again
        await audio_out.capture_frame(_tone(1.0, level=8000))
        audio_out.flush()
        audio_out.on_playback_started(created_at=t0 + 1.5)
        audio_out.on_playback_progressed(started_at=t0 + 1.5, offset=0.0, duration=0.5)
        audio_out.on_playback_progressed(started_at=t0 + 2.5, offset=0.5, duration=0.5)
        now = t0 + 3.0
        audio_out.on_playback_finished(playback_position=1.0, interrupted=False)

        await recorder.aclose()

    pcm, rate = _decode(path)
    assert pcm.shape[1] / rate == pytest.approx(3.0, abs=0.1)

    # the microphone's first second is there, and its silence is silence
    assert _energy_bins(pcm[0], rate) == [
        True,
        True,
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ]
    # the agent's two utterances sit either side of the stall, not packed together
    assert _energy_bins(pcm[1], rate) == [
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
        False,
        False,
        True,
        True,
    ]


class _LiveSource(io.AudioInput):
    """A microphone in a room: each frame is there once its audio was captured, however late it
    is read, after passing through ``hops`` tasks, and RoomIO ends the track with silence."""

    def __init__(self, frames: list[rtc.AudioFrame], *, hops: int) -> None:
        super().__init__(label="test")
        self._frames = iter(frames)
        self._hops = hops
        self._captured_at = time.time()
        self._closed = False

    async def __anext__(self) -> rtc.AudioFrame:
        if (frame := next(self._frames, None)) is not None:
            self._captured_at += frame.duration
            await asyncio.sleep(max(0.0, self._captured_at - time.time()))
            for _ in range(self._hops):
                await asyncio.sleep(0)
            return frame

        if self._closed:
            raise StopAsyncIteration
        self._closed = True
        silence = silence_frame_like(_tone(0.5))
        silence.userdata[USERDATA_SYNTHETIC_SILENCE] = True
        return silence


def _block_event_loop(seconds: float) -> None:
    asyncio.get_running_loop()._virtual_clock.advance(seconds)  # type: ignore[attr-defined]


TONES = [400 + 200 * i for i in range(16)]  # another one every 250ms


def _tones(rate: int = 24000) -> list[rtc.AudioFrame]:
    t = np.arange(rate // 4) / rate
    pcm = np.concatenate([8000 * np.sin(2 * np.pi * hz * t) for hz in TONES]).astype(np.int16)
    return [
        rtc.AudioFrame(chunk.tobytes(), rate, 1, len(chunk))
        for chunk in pcm.reshape(-1, rate // 20)
    ]


def _tones_heard(path: Path) -> list[int]:
    """The tone in the middle of every 250ms of the caller's channel."""
    decoded, rate = _decode(path)
    window = rate // 10
    heard = []
    for i in range(len(TONES)):
        middle = round((i + 0.5) * 0.25 * rate)
        spectrum = np.abs(np.fft.rfft(decoded[0][middle - window // 2 : middle + window // 2]))
        heard.append(round(float(np.argmax(spectrum)) * rate / window))
    return heard


@pytest.mark.virtual_time
@pytest.mark.parametrize("hops", [0, 5])  # the writer wakes up amid the held-up audio or before it
@pytest.mark.parametrize(
    ("blocked_for", "blocked_until"),
    [(0.6, 1.5), (0.6, 2.55), (2.0, 2.55), (0.6, 3.15), (0.6, 4.02)],
)
async def test_a_blocked_event_loop_leaves_the_recording_in_place(
    tmp_path: Path,
    blocked_for: float,
    blocked_until: float,
    hops: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A sync call holds up the microphone and the writer alike; neither may lose the audio."""
    path = tmp_path / "session.ogg"
    recorder = RecorderIO(agent_session=MagicMock(), sample_rate=RATE)
    audio_in = recorder.record_input(_LiveSource(_tones(), hops=hops))
    recorder.record_output(_Sink())
    await recorder.start(output_path=path)

    async def listen() -> None:
        async for _ in audio_in:
            pass

    listening = asyncio.create_task(listen())
    # the writer is due at 2.5s, away from the block, during it or right before it, and the
    # caller leaves at 4s
    await asyncio.sleep(blocked_until - blocked_for)
    _block_event_loop(blocked_for)
    await listening
    await recorder.aclose()

    assert _tones_heard(path) == TONES
    assert not caplog.records


@pytest.mark.virtual_time
@pytest.mark.parametrize("hops", [0, 5])
async def test_a_constantly_blocked_event_loop_still_writes(
    tmp_path: Path, hops: int, caplog: pytest.LogCaptureFixture
) -> None:
    """The writer can't wait for a quiet moment, nor write past audio still on its way."""
    path = tmp_path / "session.ogg"
    recorder = RecorderIO(agent_session=MagicMock(), sample_rate=RATE)
    audio_in = recorder.record_input(_LiveSource(_tones(), hops=hops))
    recorder.record_output(_Sink())

    async def block() -> None:
        while True:
            await asyncio.sleep(0.01)
            _block_event_loop(0.25)

    with patch.object(_Track, "take", autospec=True, side_effect=_Track.take) as take:
        await recorder.start(output_path=path)
        blocking = asyncio.create_task(block())
        async for _ in audio_in:
            pass
        blocking.cancel()
        await recorder.aclose()
        assert take.call_count > 2  # closing writes both channels once

    # the batches fit together to within a frame, which can blur a tone by one 10 Hz bin
    assert _tones_heard(path) == pytest.approx(TONES, abs=10)
    assert not caplog.records


async def test_the_writer_waits_on_the_agent_but_not_on_a_quiet_source() -> None:
    """A segment in flight holds the timeline; a microphone that went quiet does not."""
    now = 1000.0
    with patch(_CLOCK, side_effect=lambda: now):
        recorder = RecorderIO(agent_session=MagicMock(), sample_rate=RATE)
        recorder.record_input(_Source())
        audio_out = recorder.record_output(_Sink())
        recorder._t0 = recorder._input_settled = now
        recorder._started = True

        flushed: list[float] = []
        recorder._q.put_nowait = lambda item: flushed.append(item.until)  # type: ignore[method-assign]

        with patch.object(recorder_module, "WRITE_INTERVAL", 0):
            task = asyncio.create_task(recorder._write_task())

            now += 5.0  # the source has delivered nothing for five seconds
            for _ in range(3):
                await asyncio.sleep(0)
            assert flushed[-1] == pytest.approx(now - recorder_module.INPUT_STALL_TIMEOUT)

            await audio_out.capture_frame(_tone(0.2))  # a segment opens
            segment_began = audio_out.pending_since
            now += 5.0
            for _ in range(3):
                await asyncio.sleep(0)
            assert flushed[-1] == pytest.approx(segment_began)

            task.cancel()


async def _packet_sizes(path: Path, **options: object) -> list[int]:
    """Record a second of silence then a second of tone, and return the encoded packet sizes."""
    now = 1000.0
    with patch(_CLOCK, side_effect=lambda: now):
        source = _Source()
        recorder = RecorderIO(agent_session=MagicMock(), sample_rate=RATE, **options)  # type: ignore[arg-type]
        audio_in = recorder.record_input(source)
        recorder.record_output(_Sink())
        await recorder.start(output_path=path)

        for i in range(20):
            now += 0.1
            source.frames.append(_tone(0.1, level=8000 if i >= 10 else 0))
            await audio_in.__anext__()

        await recorder.aclose()

    with av.open(str(path)) as container:
        sizes = [p.size for p in container.demux(audio=0) if p.size]
    # the last packet holds the encoder's padding
    return sizes[:-1]


def _has_libopus() -> bool:
    try:
        av.Codec("libopus", "w")
    except av.codec.codec.UnknownCodecError:
        return False
    return True


requires_libopus = pytest.mark.skipif(not _has_libopus(), reason="libopus is not available")


@requires_libopus
async def test_the_default_encoding_packs_silence_into_smaller_packets(tmp_path: Path) -> None:
    sizes = await _packet_sizes(tmp_path / "vbr.ogg")
    assert min(sizes) < max(sizes)


@requires_libopus
async def test_a_constant_bit_rate_encodes_every_packet_at_the_same_size(tmp_path: Path) -> None:
    """At 128 kb/s, a 20 ms packet is 320 bytes, silent or not, as in Egress recordings."""
    sizes = await _packet_sizes(tmp_path / "cbr.ogg", bit_rate=128_000, constant_bit_rate=True)
    assert set(sizes) == {320}


@pytest.mark.parametrize("bit_rate", [499, 512_001, -1, True, 128_000.0, "128000"])
async def test_a_bit_rate_the_encoder_would_reject_fails_at_construction(bit_rate: object) -> None:
    """The encoder opens on its own thread, where a bad bit rate would cost the recording."""
    with pytest.raises(ValueError, match="bit_rate"):
        RecorderIO(agent_session=MagicMock(), bit_rate=bit_rate)  # type: ignore[arg-type]


async def test_constant_bit_rate_without_libopus_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def no_libopus(name: str, mode: str) -> av.Codec:
        if name == "libopus":
            raise av.codec.codec.UnknownCodecError(name)
        return av.Codec(name, mode)

    with (
        patch.object(recorder_module.av, "Codec", side_effect=no_libopus),
        caplog.at_level("WARNING"),
    ):
        await _packet_sizes(tmp_path / "native.ogg", constant_bit_rate=True)

    assert "constant_bit_rate requires libopus" in caplog.text


async def _start_unwritable(
    tmp_path: Path,
) -> tuple[RecorderIO, io.AudioInput, _Source, RecorderAudioOutput]:
    """A recorder whose output directory cannot be created, so its encode thread fails."""
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")

    source = _Source()
    recorder = RecorderIO(agent_session=MagicMock(), sample_rate=RATE)
    audio_in = recorder.record_input(source)
    audio_out = recorder.record_output(_Sink())
    await recorder.start(output_path=blocker / "audio.ogg")
    return recorder, audio_in, source, audio_out


async def test_a_failed_encoder_setup_does_not_hang_close(tmp_path: Path) -> None:
    """The thread that would have resolved the close is the one that failed."""
    recorder, _, _, _ = await _start_unwritable(tmp_path)
    await asyncio.wait_for(recorder.aclose(), timeout=5)


async def test_a_failed_encoder_stops_buffering_audio(tmp_path: Path) -> None:
    """Nothing drains the queue once the encode thread has exited."""
    recorder, audio_in, source, audio_out = await _start_unwritable(tmp_path)
    await asyncio.wait_for(asyncio.shield(recorder._close_fut), timeout=5)

    queued = recorder._q.qsize()
    for _ in range(10):
        source.frames.append(_tone(0.1))
        await audio_in.__anext__()
    assert recorder._q.qsize() == queued

    # the agent's side holds a segment's audio until playback finishes; it must not start one
    await audio_out.capture_frame(_tone(1.0))
    assert audio_out.pending_since is None
    await recorder.aclose()


async def test_a_restart_does_not_record_audio_left_over_from_a_failed_run(
    tmp_path: Path,
) -> None:
    """Audio queued before an encoder failed must not land on the next run's timeline."""
    now = 1000.0
    path = tmp_path / "retry.ogg"

    with patch(_CLOCK, side_effect=lambda: now):
        recorder, _, _, _ = await _start_unwritable(tmp_path)
        await asyncio.wait_for(asyncio.shield(recorder._close_fut), timeout=5)
        # a frame that reached the queue just before the encoder failed
        leftover = _Captured(channel=0, started_at=now + 0.5, frame=_tone(0.5, level=8000))
        recorder._q.put_nowait(leftover)
        await recorder.aclose()

        await recorder.start(output_path=path)
        now += 2.0
        await recorder.aclose()

    pcm, rate = _decode(path)
    assert not any(_energy_bins(pcm[0], rate))
