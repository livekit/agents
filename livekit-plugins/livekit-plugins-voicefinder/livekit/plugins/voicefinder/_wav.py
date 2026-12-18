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

"""Incremental WAV parsing for the Voicefinder HTTP response.

The API returns a complete RIFF/WAVE file. Besides `fmt ` and `data` it carries a `C2PA` chunk
with the audio's Content Credentials, usually after the samples, so a fixed 44-byte header strip
would play that manifest as noise. The parser walks the chunks and only returns the bytes inside
`data`.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

_RIFF_HEADER = 12
_CHUNK_HEADER = 8
_WAVE_FORMAT_PCM = 1
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE
# WAVE_FORMAT_EXTENSIBLE carries the real codec in its SubFormat GUID; this one is integer PCM
# (KSDATAFORMAT_SUBTYPE_PCM, 00000001-0000-0010-8000-00aa00389b71).
_KSDATAFORMAT_SUBTYPE_PCM = bytes.fromhex("0100000000001000800000aa00389b71")
_EXTENSIBLE_FMT_SIZE = 40
# A `data` size of 0 or 0xFFFFFFFF means "unknown": read until the end of the body.
_UNKNOWN_SIZES = (0, 0xFFFFFFFF)


class WavFormatError(ValueError):
    """The response is not a 16-bit PCM WAV file."""


class WavTruncatedError(ValueError):
    """The body ended before the end of the audio it announced."""


@dataclass(frozen=True)
class WavFormat:
    sample_rate: int
    num_channels: int


class WavParser:
    """Turns a WAV byte stream into raw 16-bit PCM, chunk by chunk."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._header_done = False
        self._data_left: int | None = None  # bytes of `data` still to return
        self._data_size_known = False
        self._skip_left = 0  # bytes of a non-audio chunk still to drop
        self._done = False
        self.format: WavFormat | None = None

    def feed(self, chunk: bytes) -> bytes:
        """Add the next bytes of the body and return the PCM they complete (possibly empty)."""
        if self._done:
            return b""
        self._buf.extend(chunk)
        out = bytearray()

        while True:
            if not self._header_done:
                if len(self._buf) < _RIFF_HEADER:
                    break
                if self._buf[0:4] != b"RIFF" or self._buf[8:12] != b"WAVE":
                    raise WavFormatError("response is not a RIFF/WAVE file")
                del self._buf[:_RIFF_HEADER]
                self._header_done = True
                continue

            if self._data_left is not None:
                take = min(self._data_left, len(self._buf))
                out.extend(self._buf[:take])
                del self._buf[:take]
                self._data_left -= take
                if self._data_left == 0:
                    # whatever follows the samples (the C2PA manifest…) is metadata
                    self._done = True
                    self._buf.clear()
                break

            if self._skip_left:
                take = min(self._skip_left, len(self._buf))
                del self._buf[:take]
                self._skip_left -= take
                if self._skip_left:
                    break
                continue

            if len(self._buf) < _CHUNK_HEADER:
                break
            chunk_id = bytes(self._buf[0:4])
            (size,) = struct.unpack("<I", self._buf[4:8])
            padded = size + (size & 1)

            if chunk_id == b"fmt ":
                if size < 16:
                    raise WavFormatError("WAV fmt chunk is too short")
                if len(self._buf) < _CHUNK_HEADER + padded:
                    break
                tag, channels, rate, _, _, bits = struct.unpack("<HHIIHH", self._buf[8:24])
                if tag == _WAVE_FORMAT_EXTENSIBLE:
                    (ext_size,) = struct.unpack("<H", self._buf[24:26]) if size >= 18 else (0,)
                    if size < _EXTENSIBLE_FMT_SIZE or ext_size < 22:
                        raise WavFormatError("WAV extensible fmt chunk is incomplete")
                    if bytes(self._buf[32:48]) != _KSDATAFORMAT_SUBTYPE_PCM:
                        raise WavFormatError("WAV audio is not PCM")
                elif tag != _WAVE_FORMAT_PCM:
                    raise WavFormatError("WAV audio is not PCM")
                if bits != 16:
                    raise WavFormatError("WAV audio is not 16-bit PCM")
                self.format = WavFormat(sample_rate=rate, num_channels=channels)
                del self._buf[: _CHUNK_HEADER + padded]
                continue

            if chunk_id == b"data":
                if self.format is None:
                    raise WavFormatError("WAV data chunk comes before the fmt chunk")
                del self._buf[:_CHUNK_HEADER]
                self._data_size_known = size not in _UNKNOWN_SIZES
                self._data_left = size if self._data_size_known else 1 << 62
                continue

            del self._buf[:_CHUNK_HEADER]
            self._skip_left = padded

        return bytes(out)

    def finish(self) -> None:
        """Check, once the body has ended, that all the announced audio arrived.

        Raises:
            WavTruncatedError: the body ended before the `data` chunk, or inside a `data` chunk
                of known size.
        """
        if self._done:
            return
        if self._data_left is None:
            raise WavTruncatedError("WAV body ended before its audio")
        if self._data_size_known and self._data_left > 0:
            raise WavTruncatedError(
                f"WAV body ended {self._data_left} bytes before the end of its audio"
            )
