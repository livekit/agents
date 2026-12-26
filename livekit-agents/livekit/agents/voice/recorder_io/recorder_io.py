from __future__ import annotations

import asyncio
import contextlib
import queue
import threading
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import av
import numpy as np

from livekit import rtc

from ... import utils
from ...log import logger
from ...types import USERDATA_SYNTHETIC_SILENCE
from .. import io

if TYPE_CHECKING:
    from ..agent_session import AgentSession

# Both channels sit on one absolute timeline: the user's audio where it arrived, the agent's
# where the device reports it played. Silence is whatever nothing was written over.

WRITE_INTERVAL = 2.5
FFMPEG_STRICT_LEVEL = "experimental"

# the range libopus accepts for a stereo stream
MIN_BIT_RATE = 500
MAX_BIT_RATE = 512_000


def _validate_bit_rate(bit_rate: int | None) -> None:
    if bit_rate is not None and not (
        isinstance(bit_rate, int) and MIN_BIT_RATE <= bit_rate <= MAX_BIT_RATE
    ):
        raise ValueError(
            f"bit_rate must be an int between {MIN_BIT_RATE} and {MAX_BIT_RATE}, got {bit_rate!r}"
        )


# how long the writer waits on a source that stopped delivering before taking the silence as real
INPUT_STALL_TIMEOUT = 1.0

# a run continues while its own clock stays this close to the timestamps coming in; re-anchoring
# beyond it keeps a drifting capture clock from sliding the channel
RESYNC_TOLERANCE = 0.1

# a resampler reports its input as arrived before it emits it, so the writer waits this long for
# the samples it still holds rather than writing silence over their place
MAX_RESAMPLER_LAG = 0.1


@dataclass
class _Captured:
    channel: int
    started_at: float
    frame: rtc.AudioFrame


@dataclass
class _Flush:
    until: float


@dataclass
class _EndRun:
    channel: int


class _Track:
    """One channel of the recording, holding runs of audio placed on the absolute timeline."""

    def __init__(self, *, sample_rate: int, t0: float) -> None:
        self._sample_rate = sample_rate
        self._t0 = t0
        self._placed: list[tuple[int, np.ndarray]] = []  # (start sample, mono float32)
        self._resampler: rtc.AudioResampler | None = None
        self._source_rate: int | None = None
        self._run_start: float | None = None
        self._run_samples = 0
        # a new run may be a backlog, held up until now, as long as it outpaces real time
        self._catching_up = False
        self._last_arrival = 0.0
        self._last_run_end = 0
        self.dropped_samples = 0

    def _resample(self, frame: rtc.AudioFrame) -> list[rtc.AudioFrame]:
        """Mono frames at the recording rate, of which the resampler may still hold some back."""
        mono_frame = utils.audio.downmix_to_mono(frame)
        if frame.sample_rate == self._sample_rate:
            return [mono_frame]

        if self._resampler is None or self._source_rate != frame.sample_rate:
            self._source_rate = frame.sample_rate
            self._resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate, output_rate=self._sample_rate, num_channels=1
            )

        return self._resampler.push(mono_frame)

    def push(self, started_at: float, frame: rtc.AudioFrame) -> None:
        """Add audio that began at ``started_at``, extending the open run where it fits."""
        expected = (
            None
            if self._run_start is None
            else self._run_start + self._run_samples / self._sample_rate
        )
        arrived_at = started_at + frame.duration
        outpaces = arrived_at - self._last_arrival < frame.duration
        self._last_arrival = arrived_at

        if expected is None or not (self._catching_up and outpaces):
            self._catching_up = expected is None or abs(started_at - expected) > RESYNC_TOLERANCE
            if self._catching_up:
                self.end_run()
                self._run_start, self._run_samples = started_at, 0
        elif expected > started_at:
            self._backdate_run(expected - started_at)

        self._place(self._resample(frame))

    def _backdate_run(self, seconds: float) -> None:
        """Move the open run back, along with what is placed but not written yet."""
        assert self._run_start is not None
        moved_from = self._position(self._run_start)
        self._run_start -= seconds
        shift = moved_from - self._position(self._run_start)
        self._placed = [
            (pos - shift if pos >= moved_from else pos, samples) for pos, samples in self._placed
        ]

    def end_run(self) -> None:
        """Place the resampler tail while its run can still be written."""
        if self._resampler is not None:
            self._place(self._resampler.flush())
            self._resampler = None
            self._source_rate = None
        if self._run_start is not None:
            self._last_run_end = self._position(self._run_start) + self._run_samples
        self._run_start = None
        self._run_samples = 0

    def _position(self, at: float) -> int:
        return round((at - self._t0) * self._sample_rate)

    @property
    def placed_through(self) -> int | None:
        """How far the open run reaches, or None when the resampler holds nothing back."""
        if self._resampler is None or self._run_start is None:
            return None
        return self._position(self._run_start) + self._run_samples

    def settled_through(self, until: float) -> int:
        """How far the channel stays put, up to ``until``."""
        through = self._position(until)
        if self._catching_up and until <= self._last_arrival:
            # the run may still move back, as far as the end of the one before it
            through = min(through, self._last_run_end)
        return through

    def _place(self, frames: list[rtc.AudioFrame]) -> None:
        if not frames:
            return

        assert self._run_start is not None
        joined = np.concatenate([np.frombuffer(f.data, dtype=np.int16) for f in frames])
        samples = joined.astype(np.float32) / 32768.0
        start = self._position(self._run_start) + self._run_samples
        self._placed.append((start, samples))
        self._run_samples += len(samples)

    def take(self, start: int, end: int) -> np.ndarray:
        """The channel over ``[start, end)``, silent wherever nothing was placed."""
        block = np.zeros(max(0, end - start), dtype=np.float32)
        keep: list[tuple[int, np.ndarray]] = []
        for pos, samples in self._placed:
            stop = pos + len(samples)
            if stop <= start:
                if stop > 0:  # audio from before the recording was never part of it
                    self.dropped_samples += len(samples)
                continue
            if pos >= end:
                keep.append((pos, samples))
                continue

            lo, hi = max(pos, start), min(stop, end)
            block[lo - start : hi - start] += samples[lo - pos : hi - pos]
            if stop > end:
                keep.append((end, samples[end - pos :]))
        self._placed = keep
        return block


class RecorderIO:
    def __init__(
        self,
        *,
        agent_session: AgentSession,
        sample_rate: int = 48000,
        bit_rate: int | None = None,
        constant_bit_rate: bool = False,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        """
        Args:
            agent_session: The session whose audio is recorded.
            sample_rate: Sample rate of the recording, in Hz.
            bit_rate: Target bit rate of the Opus encoder, in bits per second, between 500 and
                512000. ``None`` keeps the encoder's default.
            constant_bit_rate: Encode at a constant bit rate instead of a variable one. Players
                that estimate an Ogg Opus duration from the file size (e.g. macOS Finder and
                QuickLook) only get it right on a constant bit rate. Applies to libopus only;
                the native FFmpeg fallback encoder has no such option.
            loop: Event loop the recorder runs on. Defaults to the current one.
        """
        # the encoder opens on its own thread, where a rejected bit rate would only be logged
        _validate_bit_rate(bit_rate)

        self._in_record: RecorderAudioInput | None = None
        self._out_record: RecorderAudioOutput | None = None

        self._q: queue.Queue[_Captured | _Flush | _EndRun | None] = queue.Queue()
        self._session = agent_session
        self._sample_rate = sample_rate
        self._bit_rate = bit_rate
        self._constant_bit_rate = constant_bit_rate
        self._started = False
        self._loop = loop or asyncio.get_event_loop()
        self._lock = asyncio.Lock()
        self._close_fut: asyncio.Future[None] = self._loop.create_future()
        self._output_path: Path | None = None
        self._write_atask: asyncio.Task[None] | None = None

        self._t0: float | None = None
        self._input_settled: float = 0.0

    async def start(self, *, output_path: str | Path) -> None:
        async with self._lock:
            if self._started:
                return

            if not self._in_record or not self._out_record:
                raise RuntimeError(
                    "RecorderIO not properly initialized: both `record_input()` and "
                    "`record_output()` must be called before starting the recorder."
                )

            self._output_path = Path(output_path)
            self._started = True
            # a fresh queue per run: a run whose encoder failed can leave audio behind
            self._q = queue.Queue()
            self._close_fut = self._loop.create_future()
            self._t0 = self._input_settled = time.time()
            self._write_atask = asyncio.create_task(self._write_task())

            thread = threading.Thread(
                target=self._encode_thread, daemon=True, name="recorder_io_encode_thread"
            )
            thread.start()

    async def aclose(self) -> None:
        async with self._lock:
            if not self._started:
                return

            if self._write_atask is not None:
                await utils.aio.cancel_and_wait(self._write_atask)
                self._write_atask = None

            self._end_run(channel=0)
            self._end_run(channel=1)
            self._put(_Flush(until=time.time()))
            self._put(None)
            await asyncio.shield(self._close_fut)
            self._started = False

    def record_input(self, audio_input: io.AudioInput) -> RecorderAudioInput:

        def on_frame(started_at: float, frame: rtc.AudioFrame) -> None:
            # a contiguous stream, so what has arrived is exactly what is settled
            self._input_settled = started_at + frame.duration
            self._put(_Captured(channel=0, started_at=started_at, frame=frame))

        self._in_record = RecorderAudioInput(
            recording_io=self, source=audio_input, on_frame=on_frame
        )
        return self._in_record

    def record_output(self, audio_output: io.AudioOutput) -> RecorderAudioOutput:

        def on_played(started_at: float, frame: rtc.AudioFrame) -> None:
            self._put(_Captured(channel=1, started_at=started_at, frame=frame))

        self._out_record = RecorderAudioOutput(
            recording_io=self, audio_output=audio_output, on_played=on_played
        )
        return self._out_record

    def _end_run(self, *, channel: int) -> None:
        self._put(_EndRun(channel=channel))

    @property
    def _encoding(self) -> bool:
        # once the encode thread has exited nothing consumes audio, so it would pile up
        return not self._close_fut.done()

    def _put(self, item: _Captured | _Flush | _EndRun | None) -> None:
        if self._encoding:
            self._q.put_nowait(item)

    @property
    def recording(self) -> bool:
        return self._started

    @property
    def output_path(self) -> Path | None:
        return self._output_path

    @property
    def recording_started_at(self) -> float | None:
        return self._t0

    async def _write_task(self) -> None:
        assert self._out_record is not None

        while True:
            await asyncio.sleep(WRITE_INTERVAL)
            # a blocked event loop holds up the source too: let in what it captured meanwhile
            await asyncio.sleep(WRITE_INTERVAL / 25)

            # a source gone quiet would hold the writer forever, so it is only waited on so long
            settled = max(self._input_settled, time.time() - INPUT_STALL_TIMEOUT)
            if pending := self._out_record.pending_since:
                # a segment in flight has not said where its audio went
                settled = min(settled, pending)

            self._put(_Flush(until=settled))

    def _encode_thread(self) -> None:
        assert self._output_path is not None and self._t0 is not None
        tracks = [_Track(sample_rate=self._sample_rate, t0=self._t0) for _ in range(2)]
        cursor = 0

        # setup failures go through the same handler, so aclose() is never left waiting
        try:
            # prefer libopus; fallback to native opus only if necessary
            try:
                av.Codec("libopus", "w")
                codec_name = "libopus"
            except av.codec.codec.UnknownCodecError:
                logger.trace("libopus codec is not available, using opus")
                codec_name = "opus"

            self._output_path.parent.mkdir(parents=True, exist_ok=True)
            with av.open(self._output_path, mode="w", format="ogg") as container:
                stream: av.AudioStream = container.add_stream(  # type: ignore
                    codec_name,
                    rate=self._sample_rate,
                    layout="stereo",
                )

                # native ffmpeg opus encoder is experimental
                if codec_name == "opus":
                    stream.codec_context.options["strict"] = FFMPEG_STRICT_LEVEL

                if self._bit_rate is not None:
                    stream.codec_context.bit_rate = self._bit_rate
                if self._constant_bit_rate:
                    if codec_name == "libopus":
                        stream.codec_context.options["vbr"] = "off"
                    else:
                        logger.warning("constant_bit_rate requires libopus, which is not available")

                while (item := self._q.get()) is not None:
                    if isinstance(item, _Captured):
                        tracks[item.channel].push(item.started_at, item.frame)
                        continue

                    if isinstance(item, _EndRun):
                        tracks[item.channel].end_run()
                        continue

                    end = min(track.settled_through(item.until) for track in tracks)
                    held = end - round(MAX_RESAMPLER_LAG * self._sample_rate)
                    for track in tracks:
                        if (through := track.placed_through) is None:
                            continue
                        if through >= held:
                            end = min(end, through)
                        else:
                            # the source stopped delivering; place what it holds before
                            # the cursor moves past the run it belongs to
                            track.end_run()
                    if end <= cursor:
                        continue

                    block = np.stack([t.take(cursor, end) for t in tracks])
                    cursor = end

                    av_frame = av.AudioFrame.from_ndarray(block, format="fltp", layout="stereo")
                    av_frame.sample_rate = self._sample_rate
                    for packet in stream.encode(av_frame):
                        container.mux(packet)

                for packet in stream.encode(None):
                    container.mux(packet)
        except Exception:
            logger.exception("recorder encode thread failed; recording may be incomplete")
        finally:
            for label, track in zip(("input", "output"), tracks, strict=True):
                if track.dropped_samples:
                    logger.warning(
                        "recorder dropped audio that reached it after its place in the timeline "
                        "had been written",
                        extra={"channel": label, "samples": track.dropped_samples},
                    )

            def resolve_close_fut() -> None:
                if not self._close_fut.done():
                    self._close_fut.set_result(None)

            with contextlib.suppress(RuntimeError):
                self._loop.call_soon_threadsafe(resolve_close_fut)


class RecorderAudioInput(io.AudioInput):
    def __init__(
        self,
        *,
        recording_io: RecorderIO,
        source: io.AudioInput,
        on_frame: Callable[[float, rtc.AudioFrame], None],
    ) -> None:
        super().__init__(label="RecorderIO", source=source)
        self.__audio_input = source
        self.__recording_io = recording_io
        self.__on_frame = on_frame

    def __aiter__(self) -> AsyncIterator[rtc.AudioFrame]:
        return self

    async def __anext__(self) -> rtc.AudioFrame:
        frame = await self.__audio_input.__anext__()

        if self.__recording_io.recording and USERDATA_SYNTHETIC_SILENCE not in frame.userdata:
            # frames carry no capture timestamp, so arrival is the clock
            self.__on_frame(time.time() - frame.duration, frame)

        return frame


class RecorderAudioOutput(io.AudioOutput):
    def __init__(
        self,
        *,
        recording_io: RecorderIO,
        audio_output: io.AudioOutput | None = None,
        on_played: Callable[[float, rtc.AudioFrame], None],
    ) -> None:
        super().__init__(
            label="RecorderIO",
            next_in_chain=audio_output,
            capabilities=io.AudioOutputCapabilities(pause=True),
        )
        self.__recording_io = recording_io
        self.__on_played = on_played
        self.__acc: list[rtc.AudioFrame] = []
        self.__pcm: np.ndarray | None = None  # the segment's frames, joined on first slice
        self.__segment_since: float | None = None
        self.__started_at: float | None = None
        self.__reported = False

    @property
    def sample_rate(self) -> int | None:
        if self._sample_rate is not None:
            return self._sample_rate
        return self.next_in_chain.sample_rate if self.next_in_chain else None

    @property
    def pending_since(self) -> float | None:
        """Wall time from which the agent channel is unsettled, while a segment is in flight."""
        return self.__segment_since

    def on_playback_started(self, *, created_at: float) -> None:
        super().on_playback_started(created_at=created_at)
        if self.__started_at is None:
            self.__started_at = created_at

    def on_playback_progressed(self, *, started_at: float, offset: float, duration: float) -> None:
        super().on_playback_progressed(started_at=started_at, offset=offset, duration=duration)

        if self.__recording_io.recording:
            self.__reported = True
            self.__place(started_at=started_at, offset=offset, duration=duration)

    def on_playback_finished(
        self,
        *,
        playback_position: float,
        interrupted: bool,
        synchronized_transcript: str | None = None,
    ) -> None:
        super().on_playback_finished(
            playback_position=playback_position,
            interrupted=interrupted,
            synchronized_transcript=synchronized_transcript,
        )

        if self.__recording_io.recording and not self.__reported and self.__acc:
            # the sink reports nothing of its own, so its endpoints describe the segment
            self.__place(
                started_at=self.__started_at
                if self.__started_at is not None
                else time.time() - playback_position,
                offset=0.0,
                duration=playback_position,
            )

        if self.__recording_io.recording:
            self.__recording_io._end_run(channel=1)

        self.__acc = []
        self.__pcm = None
        self.__segment_since = None
        self.__started_at = None
        self.__reported = False

    def __place(self, *, started_at: float, offset: float, duration: float) -> None:
        """Hand the recorder the captured audio a report covers, at the time it played."""
        if not self.__acc or duration <= 0:
            return

        rate, channels = self.__acc[0].sample_rate, self.__acc[0].num_channels
        if self.__pcm is None:
            self.__pcm = np.concatenate([np.frombuffer(f.data, dtype=np.int16) for f in self.__acc])

        lo = round(offset * rate) * channels
        hi = min(round((offset + duration) * rate) * channels, len(self.__pcm))
        if hi <= lo:
            return

        chunk = self.__pcm[lo:hi]
        self.__on_played(
            started_at,
            rtc.AudioFrame(
                data=chunk.tobytes(),
                sample_rate=rate,
                num_channels=channels,
                samples_per_channel=len(chunk) // channels,
            ),
        )

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        if self.next_in_chain:
            await self.next_in_chain.capture_frame(frame)

        await super().capture_frame(frame)

        if self.__recording_io.recording and self.__recording_io._encoding:
            if not self.__acc:
                self.__segment_since = time.time()
            self.__acc.append(frame)
            self.__pcm = None

    def flush(self) -> None:
        super().flush()

        if self.next_in_chain:
            self.next_in_chain.flush()

    def clear_buffer(self) -> None:
        if self.next_in_chain:
            self.next_in_chain.clear_buffer()
