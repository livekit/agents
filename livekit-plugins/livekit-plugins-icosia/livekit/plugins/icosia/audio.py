# Copyright 2026 LiveKit, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import sys
from array import array

from livekit import rtc

ICOSIA_SAMPLE_RATE = 24_000
ICOSIA_NUM_CHANNELS = 1
ICOSIA_SAMPLE_WIDTH_BYTES = 2


def downmix_int16_to_mono(pcm_bytes: bytes | bytearray | memoryview, num_channels: int) -> bytes:
    """Downmix interleaved 16-bit signed little-endian PCM to mono."""
    if num_channels <= 1:
        return bytes(pcm_bytes)

    samples = array("h")
    samples.frombytes(bytes(pcm_bytes))
    if sys.byteorder != "little":
        samples.byteswap()

    frame_count = len(samples) // num_channels
    mono = array("h", [0] * frame_count)
    for i in range(frame_count):
        acc = 0
        base = i * num_channels
        for ch in range(num_channels):
            acc += samples[base + ch]
        mono[i] = int(acc // num_channels)

    if sys.byteorder != "little":
        mono.byteswap()
    return mono.tobytes()


class Pcm24kMonoResampler:
    """Converts arbitrary LiveKit ``AudioFrame`` objects to 24 kHz int16le mono PCM bytes."""

    def __init__(self, target_rate: int = ICOSIA_SAMPLE_RATE) -> None:
        self._target_rate = target_rate
        self._input_rate: int | None = None
        self._resampler: rtc.AudioResampler | None = None

    def push(self, frame: rtc.AudioFrame) -> bytes:
        """Resample one frame and return any immediately available PCM bytes."""
        mono_bytes = downmix_int16_to_mono(frame.data, frame.num_channels)
        if not mono_bytes:
            return b""

        if frame.sample_rate == self._target_rate:
            return mono_bytes

        if self._resampler is None or self._input_rate != frame.sample_rate:
            self._input_rate = frame.sample_rate
            self._resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate,
                output_rate=self._target_rate,
                num_channels=ICOSIA_NUM_CHANNELS,
            )

        out_frames = self._resampler.push(bytearray(mono_bytes))
        if not out_frames:
            return b""
        return b"".join(bytes(f.data) for f in out_frames)

    def flush(self) -> bytes:
        """Flush buffered samples from the resampler."""
        if self._resampler is None:
            return b""
        out_frames = self._resampler.flush()
        if not out_frames:
            return b""
        return b"".join(bytes(f.data) for f in out_frames)

    def reset(self) -> None:
        """Discard resampler state between playback segments."""
        self._resampler = None
        self._input_rate = None
