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

"""Spero Audio text-to-speech via OpenAI-compatible ``POST /v1/audio/speech``."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, replace
from typing import Any

import aiohttp
import numpy as np

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    create_api_error_from_http,
    tts,
    utils,
)
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from .models import TTSModels, TTSResponseFormats, TTSSampleRates, TTSVoices

DEFAULT_BASE_URL = "https://api.spero.audio/v1"
DEFAULT_MODEL: TTSModels = "spero-v1"
DEFAULT_VOICE: TTSVoices = "spero-f1"
DEFAULT_SAMPLE_RATE: TTSSampleRates = 24000
NUM_CHANNELS = 1
MAX_STREAM_CHARS = 600

_VALID_SAMPLE_RATES = frozenset({8000, 16000, 24000})
_STREAM_FORMATS = frozenset({"pcm", "wav"})
_FILE_FORMATS = frozenset({"mp3", "wav", "flac", "opus", "pcm", "ulaw"})
_FORMAT_TO_MIME = {
    "pcm": "audio/pcm",
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
    "opus": "audio/opus",
    "ulaw": "audio/x-mulaw",
}


def _validate_base_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    scheme, sep, rest = cleaned.partition("://")
    if not sep or scheme.lower() not in ("http", "https") or not rest:
        raise ValueError(f"base_url must be an http(s) URL, got {base_url!r}")
    return f"{scheme.lower()}://{rest}"


def _build_ulaw_lut() -> np.ndarray:
    u = np.arange(256, dtype=np.int32) ^ 0xFF
    sign = u & 0x80
    exp = (u >> 4) & 0x07
    mant = u & 0x0F
    mag = (((mant << 3) + 0x84) << exp) - 0x84
    return np.where(sign != 0, -mag, mag).astype("<i2")


_ULAW_TO_PCM16_LUT = _build_ulaw_lut()


def _decode_ulaw(data: bytes) -> bytes:
    """Decode ITU-T G.711 mu-law bytes into signed 16-bit little-endian PCM."""
    return _ULAW_TO_PCM16_LUT[np.frombuffer(data, dtype=np.uint8)].tobytes()


class _WavHeaderStripper:
    """Strip a RIFF/WAVE container header from a streamed audio piece."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._pos = 12
        self._done = False

    def feed(self, chunk: bytes) -> bytes:
        if self._done:
            return chunk
        self._buf.extend(chunk)
        if len(self._buf) < 12:
            return b""
        if self._buf[:4] != b"RIFF" or self._buf[8:12] != b"WAVE":
            self._done = True
            out = bytes(self._buf)
            self._buf.clear()
            return out

        while len(self._buf) >= self._pos + 8:
            chunk_id = self._buf[self._pos : self._pos + 4]
            chunk_size = int.from_bytes(self._buf[self._pos + 4 : self._pos + 8], "little")
            if chunk_id == b"data":
                self._done = True
                out = bytes(self._buf[self._pos + 8 :])
                self._buf.clear()
                return out
            self._pos += 8 + chunk_size + (chunk_size & 1)
        return b""


def _resolve_tts_options(
    *,
    response_format: str,
    stream: NotGivenOr[bool],
    speed: NotGivenOr[float],
    sample_rate: int,
) -> bool:
    if response_format not in _FILE_FORMATS:
        raise ValueError(
            f"response_format must be one of {sorted(_FILE_FORMATS)}, got {response_format!r}"
        )
    if sample_rate not in _VALID_SAMPLE_RATES:
        raise ValueError(
            f"sample_rate must be one of {sorted(_VALID_SAMPLE_RATES)}, got {sample_rate}"
        )
    if is_given(speed) and not 0.9 <= speed <= 1.1:
        raise ValueError(f"speed must be between 0.9 and 1.1, got {speed}")

    if is_given(stream):
        resolved_stream = bool(stream)
        if resolved_stream:
            if response_format not in _STREAM_FORMATS:
                raise ValueError(
                    f"stream=True only supports {sorted(_STREAM_FORMATS)} response_format, "
                    f"got {response_format!r}"
                )
            if is_given(speed):
                raise ValueError("speed is only supported when stream=False")
            if sample_rate != DEFAULT_SAMPLE_RATE:
                raise ValueError(
                    f"sample_rate must be {DEFAULT_SAMPLE_RATE} when stream=True, got {sample_rate}"
                )
        return resolved_stream

    return (
        response_format in _STREAM_FORMATS
        and not is_given(speed)
        and sample_rate == DEFAULT_SAMPLE_RATE
    )


def _split_streaming_text(text: str, limit: int = MAX_STREAM_CHARS) -> list[str]:
    """Split text into single-paragraph chunks of at most ``limit`` characters."""
    pieces: list[str] = []
    for raw_para in text.splitlines():
        para = raw_para.strip()
        if not para:
            continue
        while len(para) > limit:
            cut = -1
            for sep in (". ", "! ", "? "):
                idx = para.rfind(sep, 0, limit)
                if idx > cut:
                    cut = idx + 1
            if cut <= 0:
                cut = para.rfind(" ", 0, limit + 1)
            if cut <= 0:
                cut = limit
            pieces.append(para[:cut].strip())
            para = para[cut:].lstrip()
        if para:
            pieces.append(para)
    return pieces


def _extract_error_message(body: str) -> str:
    try:
        parsed = json.loads(body)
    except ValueError:
        return body
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("detail") or err.get("code")
            if msg:
                return str(msg)
        if isinstance(err, str) and err:
            return err
        for key in ("detail", "message"):
            val = parsed.get(key)
            if val:
                return str(val)
    return body


@dataclass
class _TTSOptions:
    model: TTSModels | str
    voice: TTSVoices | str
    response_format: TTSResponseFormats | str
    stream: bool
    speed: NotGivenOr[float]
    sample_rate: int
    zero_data_retention: bool
    base_url: str


class TTS(tts.TTS):
    """Text-to-Speech service using the Spero Audio API (``POST /v1/audio/speech``)."""

    def __init__(
        self,
        *,
        model: TTSModels | str = DEFAULT_MODEL,
        voice: TTSVoices | str = DEFAULT_VOICE,
        response_format: TTSResponseFormats | str = "pcm",
        stream: NotGivenOr[bool] = NOT_GIVEN,
        speed: NotGivenOr[float] = NOT_GIVEN,
        sample_rate: TTSSampleRates | int = DEFAULT_SAMPLE_RATE,
        zero_data_retention: bool = False,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: str = DEFAULT_BASE_URL,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a new instance of Spero Audio TTS.

        By default, requests stream 24 kHz mono 16-bit signed LE PCM chunks
        (``stream=True``, ``response_format="pcm"``) for low-latency playback.
        When using file mode (``stream=False``), ``speed`` (0.9-1.1), ``sample_rate``
        (8000, 16000, or 24000), and ``mp3``/``wav``/``flac``/``opus``/``pcm``/``ulaw``
        formats are supported.

        Args:
            model: Spero TTS model ID. Defaults to ``"spero-v1"``.
            voice: Public Spero voice ID (``"spero-f1"`` or ``"spero-m1"``).
                Defaults to ``"spero-f1"``.
            response_format: Output audio format. Defaults to ``"pcm"``.
            stream: Enable HTTP chunked audio streaming. Defaults to ``True`` when
                ``response_format`` is ``"pcm"`` or ``"wav"``, ``speed`` is unset, and
                ``sample_rate`` is ``24000``; otherwise ``False``.
            speed: Speaking rate multiplier for file mode (0.9-1.1). Not allowed when
                ``stream=True``.
            sample_rate: Audio sample rate in Hz (8000, 16000, or 24000). Defaults to
                ``24000``.
            zero_data_retention: Send ``X-Data-Retention: zero`` header on all requests.
                Defaults to ``False``.
            api_key: Spero Audio API key. Defaults to the ``SPERO_API_KEY`` environment
                variable.
            base_url: Spero Audio REST API base URL. Defaults to
                ``"https://api.spero.audio/v1"``.
            http_session: Optional aiohttp ClientSession to use for requests.
        """
        resolved_stream = _resolve_tts_options(
            response_format=response_format,
            stream=stream,
            speed=speed,
            sample_rate=sample_rate,
        )

        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=sample_rate,
            num_channels=NUM_CHANNELS,
        )

        spero_api_key = api_key if is_given(api_key) else os.environ.get("SPERO_API_KEY")
        if not spero_api_key:
            raise ValueError(
                "Spero Audio API key is required, either as argument or set "
                "SPERO_API_KEY environment variable"
            )

        self._api_key = spero_api_key
        self._session = http_session
        self._stream_override: bool | None = bool(stream) if is_given(stream) else None
        self._opts = _TTSOptions(
            model=model,
            voice=voice,
            response_format=response_format,
            stream=resolved_stream,
            speed=speed,
            sample_rate=sample_rate,
            zero_data_retention=zero_data_retention,
            base_url=_validate_base_url(base_url),
        )

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "Spero Audio"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self._opts.zero_data_retention:
            headers["X-Data-Retention"] = "zero"
        return headers

    def update_options(
        self,
        *,
        model: NotGivenOr[TTSModels | str] = NOT_GIVEN,
        voice: NotGivenOr[TTSVoices | str] = NOT_GIVEN,
        response_format: NotGivenOr[TTSResponseFormats | str] = NOT_GIVEN,
        stream: NotGivenOr[bool] = NOT_GIVEN,
        speed: NotGivenOr[float | None] = NOT_GIVEN,
        sample_rate: NotGivenOr[TTSSampleRates | int] = NOT_GIVEN,
        zero_data_retention: NotGivenOr[bool] = NOT_GIVEN,
    ) -> None:
        """Update TTS options for subsequent ``synthesize()`` calls."""
        new_format = response_format if is_given(response_format) else self._opts.response_format
        new_sample_rate = sample_rate if is_given(sample_rate) else self._opts.sample_rate
        new_speed: NotGivenOr[float]
        if is_given(speed):
            new_speed = NOT_GIVEN if speed is None else speed
        else:
            new_speed = self._opts.speed

        new_stream_override = bool(stream) if is_given(stream) else self._stream_override
        resolved_stream = _resolve_tts_options(
            response_format=new_format,
            stream=NOT_GIVEN if new_stream_override is None else new_stream_override,
            speed=new_speed,
            sample_rate=new_sample_rate,
        )

        if is_given(model):
            self._opts.model = model
        if is_given(voice):
            self._opts.voice = voice
        self._opts.response_format = new_format
        self._stream_override = new_stream_override
        self._opts.stream = resolved_stream
        self._opts.speed = new_speed
        self._opts.sample_rate = new_sample_rate
        self._sample_rate = new_sample_rate
        if is_given(zero_data_retention):
            self._opts.zero_data_retention = zero_data_retention

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> ChunkedStream:
        """Synthesize ``text`` to speech using Spero Audio.

        Args:
            text: Input text to synthesize.
            conn_options: Connection and retry options.

        Returns:
            A :class:`ChunkedStream` yielding synthesized audio frames.
        """
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)


class ChunkedStream(tts.ChunkedStream):
    """HTTP-based synthesis stream for Spero Audio TTS."""

    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    def _payload(self, text: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._opts.model,
            "input": text,
            "voice": self._opts.voice,
            "response_format": self._opts.response_format,
            "stream": self._opts.stream,
        }
        if not self._opts.stream:
            payload["sample_rate"] = self._opts.sample_rate
            if is_given(self._opts.speed):
                payload["speed"] = self._opts.speed
        return payload

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        request_id = utils.shortuuid()
        is_ulaw = self._opts.response_format == "ulaw"
        strip_wav_header = self._opts.stream and self._opts.response_format == "wav"
        if is_ulaw or strip_wav_header:
            mime_type = "audio/pcm"
        else:
            mime_type = _FORMAT_TO_MIME[self._opts.response_format]
        sample_rate = DEFAULT_SAMPLE_RATE if self._opts.stream else (self._opts.sample_rate or 8000)

        output_emitter.initialize(
            request_id=request_id,
            sample_rate=sample_rate,
            num_channels=NUM_CHANNELS,
            mime_type=mime_type,
        )

        if self._opts.stream:
            pieces = _split_streaming_text(self._input_text)
        elif self._input_text.strip():
            pieces = [self._input_text]
        else:
            pieces = []

        if not pieces:
            output_emitter.flush()
            return

        url = f"{self._opts.base_url}/audio/speech"
        headers = self._tts._headers()

        try:
            for piece in pieces:
                wav_stripper = _WavHeaderStripper() if strip_wav_header else None
                async with self._tts._ensure_session().post(
                    url,
                    json=self._payload(piece),
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(
                        total=max(30.0, self._conn_options.timeout),
                        sock_connect=self._conn_options.timeout,
                    ),
                ) as resp:
                    if resp.status >= 400:
                        body = await resp.text()
                        raise create_api_error_from_http(
                            _extract_error_message(body),
                            status=resp.status,
                            request_id=resp.headers.get("x-request-id") or request_id,
                            body=body,
                        )

                    async for chunk in resp.content.iter_any():
                        if not chunk:
                            continue
                        if wav_stripper is not None:
                            chunk = wav_stripper.feed(chunk)
                        elif is_ulaw:
                            chunk = _decode_ulaw(chunk)
                        if chunk:
                            output_emitter.push(chunk)

            output_emitter.flush()
        except asyncio.TimeoutError:
            raise APITimeoutError("Spero Audio TTS request timed out") from None
        except APIStatusError:
            raise
        except aiohttp.ClientResponseError as e:
            raise create_api_error_from_http(e.message, status=e.status) from None
        except aiohttp.ClientPayloadError as e:
            raise APIConnectionError("Spero Audio TTS stream ended early") from e
        except aiohttp.ClientError as e:
            raise APIConnectionError("Spero Audio TTS request failed") from e
