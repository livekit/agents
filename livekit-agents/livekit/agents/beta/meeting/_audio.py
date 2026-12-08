from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from collections.abc import AsyncIterable

import numpy as np

from livekit import rtc

from ... import utils
from ...log import logger
from ...utils.audio import AudioByteStream
from ...voice.io import AudioInput, AudioOutput, AudioOutputCapabilities
from .connection import MeetingConnection, MeetingParticipant

_BLOCK = 0.02
"""Mixer block, in seconds."""
_JITTER = 0.06
"""How long a block waits for participants who haven't delivered it yet."""
_MAX_QUEUED = 1.0
"""Per-participant backlog past which the oldest audio is dropped, in seconds."""
_MAX_LAG = 1.0
"""How far the mixer may fall behind before its clock resets instead of catching up."""


class _ParticipantTrack:
    def __init__(self, participant: MeetingParticipant) -> None:
        self.participant = participant
        self.blocks: deque[np.ndarray] = deque()
        self.open = True
        self.overrun_logged = False


class _MeetingAudioInput(AudioInput):
    """Mixes the meeting's per-participant audio into the one stream the agent hears.

    The mix runs on its own clock: once audio has arrived, a 20 ms block comes out every 20 ms
    until the input closes, silent or not, so VAD and STT see time pass when nobody talks. A block
    is mixed as soon as every open participant has delivered it, or ``_JITTER`` after it was due
    without whoever is late.
    """

    def __init__(
        self,
        connection: MeetingConnection,
        *,
        sample_rate: int,
        exclude: set[str],
    ) -> None:
        super().__init__(label="MeetingIO")
        self._conn = connection
        self._sample_rate = sample_rate
        self._samples_per_block = int(sample_rate * _BLOCK)
        self._exclude = exclude
        self._tracks: dict[str, _ParticipantTrack] = {}
        self._data_ev = asyncio.Event()
        self._out_ch = utils.aio.Chan[rtc.AudioFrame]()
        self._attached = True
        self._tasks: set[asyncio.Task[None]] = set()
        self._main_tasks: list[asyncio.Task[None]] = []

    def start(self) -> None:
        self._main_tasks = [
            asyncio.create_task(self._read_participants(), name="MeetingIO.read_participants"),
            asyncio.create_task(self._mix(), name="MeetingIO.mix"),
        ]

    async def aclose(self) -> None:
        await utils.aio.cancel_and_wait(*self._main_tasks, *self._tasks)
        self._out_ch.close()

    async def __anext__(self) -> rtc.AudioFrame:
        try:
            return await self._out_ch.recv()
        except utils.aio.ChanClosed:
            raise StopAsyncIteration from None

    def on_attached(self) -> None:
        self._attached = True

    def on_detached(self) -> None:
        self._attached = False

    async def _read_participants(self) -> None:
        async for pa in self._conn.participant_audio():
            if pa.participant.id in self._exclude:
                coro = self._discard(pa.frames)
            else:
                track = _ParticipantTrack(pa.participant)
                self._tracks[pa.participant.id] = track
                coro = self._ingest(track, pa.frames)
            task = asyncio.create_task(coro, name=f"MeetingIO.ingest_{pa.participant.id}")
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _discard(self, frames: AsyncIterable[rtc.AudioFrame]) -> None:
        # keep the provider's stream moving even though nobody listens to it
        async for _ in frames:
            pass

    async def _ingest(
        self, track: _ParticipantTrack, frames: AsyncIterable[rtc.AudioFrame]
    ) -> None:
        bstream = AudioByteStream(self._sample_rate, 1, samples_per_channel=self._samples_per_block)
        resampler: rtc.AudioResampler | None = None
        in_rate = 0
        max_blocks = int(_MAX_QUEUED / _BLOCK)

        def _push(frame: rtc.AudioFrame) -> None:
            for block in bstream.push(frame.data):
                track.blocks.append(np.frombuffer(block.data, dtype=np.int16).copy())
            while len(track.blocks) > max_blocks:
                track.blocks.popleft()
                if not track.overrun_logged:
                    track.overrun_logged = True
                    logger.warning(
                        "meeting audio backlog over %.1fs, dropping the oldest audio",
                        _MAX_QUEUED,
                        extra={"participant": track.participant.id},
                    )
            self._data_ev.set()

        try:
            async for frame in frames:
                frame = _downmix(frame)
                if frame.sample_rate != self._sample_rate:
                    if resampler is None or frame.sample_rate != in_rate:
                        in_rate = frame.sample_rate
                        resampler = rtc.AudioResampler(in_rate, self._sample_rate, num_channels=1)
                    for f in resampler.push(frame):
                        _push(f)
                else:
                    _push(frame)
        finally:
            for block in bstream.flush():
                data = np.frombuffer(block.data, dtype=np.int16)
                padded = np.zeros(self._samples_per_block, dtype=np.int16)
                padded[: len(data)] = data[: self._samples_per_block]
                track.blocks.append(padded)
            track.open = False
            self._data_ev.set()

    def _ready(self) -> bool:
        """Some audio is waiting and nobody still open is missing from the next block."""
        tracks = self._tracks.values()
        return any(t.blocks for t in tracks) and all(t.blocks or not t.open for t in tracks)

    async def _wait_data(self, deadline: float) -> None:
        loop = asyncio.get_running_loop()
        while not self._ready() and (remaining := deadline - loop.time()) > 0:
            self._data_ev.clear()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._data_ev.wait(), remaining)

    async def _mix(self) -> None:
        loop = asyncio.get_running_loop()

        # the clock starts with the first audio, so a meeting nobody has spoken in costs nothing
        while not any(t.blocks for t in self._tracks.values()):
            self._data_ev.clear()
            await self._data_ev.wait()

        anchor = loop.time()
        k = 0
        while True:
            due = anchor + (k + 1) * _BLOCK + _JITTER
            await self._wait_data(due)

            acc = np.zeros(self._samples_per_block, dtype=np.int32)
            for pid, track in list(self._tracks.items()):
                if track.blocks:
                    acc += track.blocks.popleft()
                elif not track.open:
                    del self._tracks[pid]
            mixed = np.clip(acc, -32768, 32767).astype(np.int16)
            k += 1

            if loop.time() - due > _MAX_LAG:
                anchor, k = loop.time(), 0

            if self._attached:
                self._out_ch.send_nowait(
                    rtc.AudioFrame(
                        data=mixed.tobytes(),
                        sample_rate=self._sample_rate,
                        num_channels=1,
                        samples_per_channel=self._samples_per_block,
                    )
                )


def _downmix(frame: rtc.AudioFrame) -> rtc.AudioFrame:
    if frame.num_channels == 1:
        return frame
    data = np.frombuffer(frame.data, dtype=np.int16).reshape(-1, frame.num_channels)
    mono = data.mean(axis=1).astype(np.int16)
    return rtc.AudioFrame(
        data=mono.tobytes(),
        sample_rate=frame.sample_rate,
        num_channels=1,
        samples_per_channel=frame.samples_per_channel,
    )


class _Segment:
    __slots__ = ("sent", "started", "interrupted")

    def __init__(self) -> None:
        self.sent = 0.0
        self.started = False
        self.interrupted = False


class _MeetingAudioOutput(AudioOutput):
    """Plays the agent's speech into the meeting, paced in real time.

    Frames are sent no more than ``lead`` seconds ahead of the playhead, so an interruption cuts
    the agent off within ``lead`` even when the provider can't drop audio it has queued. The
    provider reports no playback, so the playhead is estimated from what was sent; an interrupted
    segment reports what was sent minus what can't have played yet, which errs short.
    """

    def __init__(self, connection: MeetingConnection, *, lead: float) -> None:
        fmt = connection.output_format
        super().__init__(
            label="MeetingIO",
            next_in_chain=None,
            sample_rate=fmt.sample_rate,
            capabilities=AudioOutputCapabilities(pause=False),
        )
        self._conn = connection
        self._lead = lead
        self._bstream: AudioByteStream | None = None
        self._bstream_fmt: tuple[int, int] = (0, 0)
        # (segment, frame); frame None marks the segment's end (flush)
        self._queue: deque[tuple[_Segment, rtc.AudioFrame | None]] = deque()
        self._queue_ev = asyncio.Event()
        self._capturing_seg: _Segment | None = None
        self._playing_seg: _Segment | None = None
        self._playout_end = 0.0  # loop time at which everything sent so far has played
        self._task: asyncio.Task[None] | None = None
        self._clear_tasks: set[asyncio.Task[None]] = set()
        self._send_error_logged = False

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="MeetingIO.playout")

    async def aclose(self) -> None:
        tasks = [self._task] if self._task else []
        await utils.aio.cancel_and_wait(*tasks, *self._clear_tasks)

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        if self._capturing_seg is None:
            self._capturing_seg = _Segment()
        seg = self._capturing_seg
        if seg.interrupted:
            return

        if self._bstream is None or self._bstream_fmt != (frame.sample_rate, frame.num_channels):
            self._bstream_fmt = (frame.sample_rate, frame.num_channels)
            self._bstream = AudioByteStream(
                frame.sample_rate,
                frame.num_channels,
                samples_per_channel=int(frame.sample_rate * _BLOCK),
            )
        for f in self._bstream.push(frame.data):
            self._queue.append((seg, f))
        self._queue_ev.set()

    def flush(self) -> None:
        super().flush()
        seg, self._capturing_seg = self._capturing_seg, None
        if seg is None:
            return
        if self._bstream is not None and not seg.interrupted:
            for f in self._bstream.flush():
                self._queue.append((seg, f))
        self._queue.append((seg, None))
        self._queue_ev.set()

    def clear_buffer(self) -> None:
        if self._bstream is not None:
            self._bstream.clear()

        segs = {id(s): s for s, _ in self._queue}
        for s in (self._capturing_seg, self._playing_seg):
            if s is not None:
                segs[id(s)] = s
        if not segs:
            return

        for s in segs.values():
            s.interrupted = True
        # keep the end markers: the sender reports each segment, even one that never played
        ends = [item for item in self._queue if item[1] is None]
        self._queue.clear()
        self._queue.extend(ends)
        self._queue_ev.set()

        task = asyncio.create_task(self._clear_provider(), name="MeetingIO.clear_audio")
        self._clear_tasks.add(task)
        task.add_done_callback(self._clear_tasks.discard)

    async def _clear_provider(self) -> None:
        try:
            await self._conn.clear_audio()
        except Exception:
            logger.exception("failed to clear the meeting's queued audio")

    async def _sleep_until(self, deadline: float, seg: _Segment) -> None:
        loop = asyncio.get_running_loop()
        while not seg.interrupted and (remaining := deadline - loop.time()) > 0:
            self._queue_ev.clear()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._queue_ev.wait(), remaining)

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            if not self._queue:
                self._queue_ev.clear()
                await self._queue_ev.wait()
                continue

            seg, frame = self._queue.popleft()
            self._playing_seg = seg

            if frame is None:
                await self._sleep_until(self._playout_end, seg)
                self._finish(seg)
                continue

            if seg.interrupted:
                continue
            await self._sleep_until(self._playout_end - self._lead, seg)
            if seg.interrupted:
                continue

            if not seg.started:
                seg.started = True
                self.on_playback_started(created_at=time.time())

            try:
                await self._conn.play_audio(frame)
            except Exception:
                if not self._send_error_logged:
                    self._send_error_logged = True
                    logger.exception("failed to send audio to the meeting")
                continue

            self._playout_end = max(loop.time(), self._playout_end) + frame.duration
            seg.sent += frame.duration

    def _finish(self, seg: _Segment) -> None:
        self._playing_seg = None
        position = seg.sent
        if seg.interrupted:
            now = asyncio.get_running_loop().time()
            position -= max(0.0, self._playout_end - now)
            # whatever the provider still holds no longer counts against the next segment
            self._playout_end = now
        self.on_playback_finished(playback_position=max(0.0, position), interrupted=seg.interrupted)
