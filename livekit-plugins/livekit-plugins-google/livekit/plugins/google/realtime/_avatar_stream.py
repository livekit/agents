from __future__ import annotations

import asyncio
import functools
import threading
from collections.abc import Callable
from typing import TypeVar

import av
import av.container
import numpy as np

from livekit import rtc
from livekit.agents.utils.codecs.decoder import StreamBuffer

from ..log import logger

AVATAR_AUDIO_SAMPLE_RATE = 24000
AVATAR_AUDIO_CHANNELS = 1
# the idle stream carries near-silent audio; speech peaks well above this int16 level
_SPEECH_PEAK = 300
# marks audio that belongs to the avatar stream, which AvatarSession already publishes
_AVATAR_FRAME_KEY = "lk.google.avatar_stream"
# where an avatar audio frame starts in the stream, in seconds
_AVATAR_TIME_KEY = "lk.google.avatar_stream_time"

_FrameT = TypeVar("_FrameT", rtc.VideoFrame, rtc.AudioFrame)


class AvatarStreamDecoder:
    """Decodes the fragmented MP4 stream that Gemini Live sends in avatar mode.

    One decoder covers one Live connection: the server sends a single init segment when
    the session opens, then a `moof`/`mdat` pair per video frame and per audio chunk.
    Decoding runs on a dedicated thread, and frames are handed back to the event loop.
    """

    def __init__(
        self,
        *,
        on_video: Callable[[rtc.VideoFrame], None],
        on_audio: Callable[[rtc.AudioFrame], None],
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self._on_video = on_video
        self._on_audio = on_audio
        self._on_error = on_error
        self._loop = asyncio.get_running_loop()
        self._buffer = StreamBuffer()
        self._lock = threading.Lock()
        # signalled when data is pushed, a drain is requested or the decoder closes
        self._wakeup = threading.Condition(self._lock)
        self._written = 0
        self._read = 0
        self._drain_waiters: list[tuple[int, Callable[[], None]]] = []
        # how far into the stream, in seconds, the frames decoded so far reach
        self._media_end = 0.0
        # av.open() reads ahead to probe the streams, and dispatches nothing of what it read
        # until it returns, so no drain is due before then
        self._probing = True
        self._closed = False
        self._thread = threading.Thread(
            target=self._decode_loop, name="gemini-avatar-decoder", daemon=True
        )
        self._thread.start()

    def push(self, data: bytes) -> None:
        if not self._closed:
            with self._wakeup:
                self._buffer.write(data)
                self._written += len(data)
                self._wakeup.notify_all()

    def call_when_drained(self, callback: Callable[[], None]) -> None:
        """Run `callback` on the event loop once every frame pushed so far is dispatched."""
        with self._wakeup:
            if not self._closed:
                self._drain_waiters.append((self._written, callback))
                self._wakeup.notify_all()
                return
        callback()

    def call_with_media_end_when_drained(self, callback: Callable[[float], None]) -> None:
        """Like `call_when_drained`, passing how far into the stream (in seconds) the frames
        dispatched by then reach.

        A codec can emit the last samples of what was pushed so far in data pushed later;
        those frames start before this point in the stream.
        """
        waiter = _MediaEndWaiter(callback)
        with self._wakeup:
            if not self._closed:
                self._drain_waiters.append((self._written, waiter))
                self._wakeup.notify_all()
                return
            waiter.media_end = self._media_end
        waiter()

    async def aclose(self) -> None:
        if self._closed:
            return
        with self._wakeup:
            self._closed = True
            self._wakeup.notify_all()
        self._buffer.close()
        try:
            await asyncio.to_thread(self._thread.join)
        finally:
            for callback in self._take_waiters():
                callback()

    def _take_waiters(self) -> list[Callable[[], None]]:
        with self._lock:
            self._closed = True
            waiters, self._drain_waiters = self._drain_waiters, []
            for _, callback in waiters:
                if isinstance(callback, _MediaEndWaiter):
                    callback.media_end = self._media_end
        return [callback for _, callback in waiters]

    def _decoded(self, end: float) -> None:
        with self._lock:
            self._media_end = max(self._media_end, end)

    def read(self, size: int = -1) -> bytes:
        # the demuxer reads again only after it has yielded every packet it already read, so
        # a drain requested up to here is due. A read never crosses a pending drain, and one
        # requested while the reader waits runs before the data pushed after it is read
        with self._wakeup:
            while True:
                self._run_due_waiters()
                if self._closed:
                    return b""
                if self._written > self._read:
                    break
                self._wakeup.wait()
            limit = min(
                (target for target, _ in self._drain_waiters if target > self._read),
                default=self._written,
            )
            count = limit - self._read if size < 0 else min(size, limit - self._read)
        data = self._buffer.read(count)
        with self._lock:
            self._read += len(data)
        return data

    def _run_due_waiters(self) -> None:
        # called with the lock held. While probing, only a drain requested before any data
        # is due: what was read since is not dispatched yet
        done = 0 if self._probing else self._read
        ready = [cb for target, cb in self._drain_waiters if target <= done]
        if not ready:
            return
        self._drain_waiters = [w for w in self._drain_waiters if w[0] > done]
        for callback in ready:
            if isinstance(callback, _MediaEndWaiter):
                callback.media_end = self._media_end
            self._schedule(callback)

    def _schedule(self, callback: Callable[[], None]) -> None:
        try:
            self._loop.call_soon_threadsafe(callback)
        except RuntimeError:
            self._closed = True

    def _dispatch(self, callback: Callable[[_FrameT], None], frame: _FrameT) -> None:
        if self._closed:
            return
        try:
            self._loop.call_soon_threadsafe(callback, frame)
        except RuntimeError:
            # the event loop is closed
            self._closed = True

    def _decode_loop(self) -> None:
        container: av.container.InputContainer | None = None
        try:
            # default probing holds back about the first second of the stream, which is
            # idle frames; a smaller probe size loses the first keyframe instead
            container = av.open(self, mode="r", format="mp4", buffer_size=4096)
            with self._lock:
                self._probing = False
            streams = [*container.streams.video[:1], *container.streams.audio[:1]]
            for stream in container.streams.video[:1]:
                # frame threading adds one frame of latency per thread
                stream.codec_context.thread_type = "SLICE"

            resampler = av.AudioResampler(
                format="s16", layout="mono", rate=AVATAR_AUDIO_SAMPLE_RATE
            )
            for packet in container.demux(*streams):
                if self._closed:
                    break
                if packet.pts is not None and packet.duration:
                    # a codec can hold a packet's samples until the next packet, which may be
                    # read only after a drain point; the packet still counts as before it
                    self._decoded(float((packet.pts + packet.duration) * packet.time_base))
                for frame in packet.decode():
                    if isinstance(frame, av.VideoFrame):
                        start = float(frame.time or 0.0)
                        duration = packet.duration * packet.time_base if packet.duration else 0
                        self._decoded(start + float(duration))
                        self._dispatch(
                            self._on_video,
                            rtc.VideoFrame(
                                frame.width,
                                frame.height,
                                rtc.VideoBufferType.I420,
                                frame.to_ndarray(format="yuv420p").tobytes(),
                            ),
                        )
                    elif isinstance(frame, av.AudioFrame):
                        start = float(frame.time or 0.0)
                        self._decoded(start + frame.samples / frame.sample_rate)
                        for resampled in resampler.resample(frame):
                            audio = rtc.AudioFrame(
                                data=resampled.to_ndarray().tobytes(),
                                sample_rate=AVATAR_AUDIO_SAMPLE_RATE,
                                num_channels=AVATAR_AUDIO_CHANNELS,
                                samples_per_channel=resampled.samples,
                            )
                            audio.userdata[_AVATAR_TIME_KEY] = start
                            self._dispatch(self._on_audio, audio)
        except Exception as e:
            if not self._closed:
                logger.exception("failed to decode the Gemini avatar stream")
                if self._on_error is not None:
                    # nothing more of this stream can be decoded; its owner has to restart it
                    self._schedule(functools.partial(self._on_error, e))
        finally:
            if container is not None:
                container.close()
            for callback in self._take_waiters():
                self._schedule(callback)


class _MediaEndWaiter:
    def __init__(self, callback: Callable[[float], None]) -> None:
        self._callback = callback
        self.media_end = 0.0

    def __call__(self) -> None:
        self._callback(self.media_end)


def avatar_frame_time(frame: rtc.AudioFrame) -> float | None:
    """Where the avatar audio frame starts in the stream, in seconds."""
    time = frame.userdata.get(_AVATAR_TIME_KEY)
    return float(time) if time is not None else None


def is_speech(frame: rtc.AudioFrame) -> bool:
    samples = np.frombuffer(frame.data, dtype=np.int16)
    return samples.size > 0 and int(np.abs(samples.astype(np.int32)).max()) > _SPEECH_PEAK


def mark_avatar_frame(frame: rtc.AudioFrame) -> None:
    frame.userdata[_AVATAR_FRAME_KEY] = True


def is_avatar_frame(frame: rtc.AudioFrame) -> bool:
    return bool(frame.userdata.get(_AVATAR_FRAME_KEY))


def silent_like(frame: rtc.AudioFrame) -> rtc.AudioFrame:
    return rtc.AudioFrame(
        data=bytes(len(frame.data) * 2),
        sample_rate=frame.sample_rate,
        num_channels=frame.num_channels,
        samples_per_channel=frame.samples_per_channel,
    )
