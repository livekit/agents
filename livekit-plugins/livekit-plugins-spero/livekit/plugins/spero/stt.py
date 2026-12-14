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

"""Spero Audio speech-to-text (streaming WebSocket and batch REST)."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import weakref
from collections import deque
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import aiohttp
import numpy as np

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    create_api_error_from_http,
    stt,
    utils,
)
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import AudioBuffer, is_given

from .log import logger
from .models import STTModels, TranscriptionMode

SAMPLE_RATE = 16000
"""Spero streaming STT expects 16 kHz mono signed 16-bit LE PCM; other rates are resampled."""

_CHUNK_SAMPLES = SAMPLE_RATE // 50  # 20 ms = 320 samples = 640 bytes (32,000 B/s)
_CHUNK_BYTES = _CHUNK_SAMPLES * 2
_MAX_REPLAY_BYTES = 512_000  # 16 s of 16 kHz mono 16-bit PCM
_DEFAULT_BASE_URL = "https://api.spero.audio/v1"

_VALID_TRANSCRIPTION_MODES = frozenset({"verbatim", "clean", "verbatim_latin"})
_RETRYABLE_CLOSE_CODES = frozenset({4429, 4503})
_NON_RETRYABLE_CLOSE_CODES = frozenset({4400, 4401, 4402})
_NON_RETRYABLE_ERROR_CODES = frozenset(
    {
        400,
        401,
        402,
        403,
        404,
        422,
        4400,
        4401,
        4402,
        "bad_request",
        "invalid_request",
        "invalid_parameter",
        "unauthorized",
        "forbidden",
        "payment_required",
        "insufficient_credits",
        "insufficient_balance",
        "quota_exceeded",
        "invalid_model",
        "invalid_language",
        "unsupported_model",
    }
)


def _validate_base_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    scheme, sep, rest = cleaned.partition("://")
    if not sep or scheme.lower() not in ("http", "https") or not rest:
        raise ValueError(f"base_url must be an http(s) URL, got {base_url!r}")
    return f"{scheme.lower()}://{rest}"


def _to_ws_base_url(base_url: str) -> str:
    scheme, _, rest = base_url.partition("://")
    ws_scheme = "wss" if scheme.lower() == "https" else "ws"
    return f"{ws_scheme}://{rest}"


def _validate_stt_options(
    *,
    transcription_mode: str,
    vad_silence_ms: int,
    partial_ms: int,
    vad_rms: float,
    max_turn_s: float,
) -> None:
    if transcription_mode not in _VALID_TRANSCRIPTION_MODES:
        raise ValueError(
            f"transcription_mode must be one of {sorted(_VALID_TRANSCRIPTION_MODES)}, "
            f"got {transcription_mode!r}"
        )
    if not 200 <= vad_silence_ms <= 3000:
        raise ValueError(f"vad_silence_ms must be between 200 and 3000, got {vad_silence_ms}")
    if not 150 <= partial_ms <= 2000:
        raise ValueError(f"partial_ms must be between 150 and 2000, got {partial_ms}")
    if not 0.001 <= vad_rms <= 0.2:
        raise ValueError(f"vad_rms must be between 0.001 and 0.2, got {vad_rms}")
    if not 3.0 <= max_turn_s <= 30.0:
        raise ValueError(f"max_turn_s must be between 3.0 and 30.0, got {max_turn_s}")


def _apply_stt_options(
    opts: STTOptions,
    *,
    model: NotGivenOr[STTModels | str] = NOT_GIVEN,
    language: NotGivenOr[str] = NOT_GIVEN,
    smart_format: NotGivenOr[bool] = NOT_GIVEN,
    transcription_mode: NotGivenOr[TranscriptionMode | str] = NOT_GIVEN,
    vad_silence_ms: NotGivenOr[int] = NOT_GIVEN,
    partial_ms: NotGivenOr[int] = NOT_GIVEN,
    vad_rms: NotGivenOr[float] = NOT_GIVEN,
    max_turn_s: NotGivenOr[float] = NOT_GIVEN,
    prompt: NotGivenOr[str] = NOT_GIVEN,
    temperature: NotGivenOr[float] = NOT_GIVEN,
    zero_data_retention: NotGivenOr[bool] = NOT_GIVEN,
) -> None:
    new_mode = transcription_mode if is_given(transcription_mode) else opts.transcription_mode
    new_vad_silence = vad_silence_ms if is_given(vad_silence_ms) else opts.vad_silence_ms
    new_partial_ms = partial_ms if is_given(partial_ms) else opts.partial_ms
    new_vad_rms = vad_rms if is_given(vad_rms) else opts.vad_rms
    new_max_turn_s = max_turn_s if is_given(max_turn_s) else opts.max_turn_s

    _validate_stt_options(
        transcription_mode=new_mode,
        vad_silence_ms=new_vad_silence,
        partial_ms=new_partial_ms,
        vad_rms=new_vad_rms,
        max_turn_s=new_max_turn_s,
    )

    if is_given(model):
        opts.model = model
    if is_given(language):
        opts.language = language
    if is_given(smart_format):
        opts.smart_format = smart_format
    opts.transcription_mode = new_mode
    opts.vad_silence_ms = new_vad_silence
    opts.partial_ms = new_partial_ms
    opts.vad_rms = new_vad_rms
    opts.max_turn_s = new_max_turn_s
    if is_given(prompt):
        opts.prompt = prompt
    if is_given(temperature):
        opts.temperature = temperature
    if is_given(zero_data_retention):
        opts.zero_data_retention = zero_data_retention


def _to_mono_frame(frame: rtc.AudioFrame) -> rtc.AudioFrame:
    if frame.num_channels == 1:
        return frame
    samples = np.frombuffer(frame.data, dtype=np.int16).reshape(-1, frame.num_channels)
    mono = samples.mean(axis=1).astype(np.int16)
    return rtc.AudioFrame(
        data=mono.tobytes(),
        sample_rate=frame.sample_rate,
        num_channels=1,
        samples_per_channel=frame.samples_per_channel,
    )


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


def _ws_close_error(close_code: int | None, reason: str = "") -> APIStatusError:
    code = close_code if close_code is not None else -1
    if code in _NON_RETRYABLE_CLOSE_CODES:
        retryable = False
    elif code in _RETRYABLE_CLOSE_CODES:
        retryable = True
    else:
        retryable = not (400 <= code < 500 and code not in (408, 429, 499))

    msg = f"Spero Audio WebSocket closed (code={code})"
    if reason:
        msg = f"{msg}: {reason}"
    return APIStatusError(msg, status_code=code, body=reason or None, retryable=retryable)


def _ws_event_error(data: dict[str, Any], close_code: int | None) -> APIStatusError:
    code = data.get("code")
    if code is None:
        code = data.get("status_code")
    message = str(data.get("message") or data.get("detail") or "unknown error")

    status_code = close_code if close_code is not None else -1
    if isinstance(code, int):
        status_code = code

    if code in _NON_RETRYABLE_ERROR_CODES or status_code in _NON_RETRYABLE_CLOSE_CODES:
        retryable = False
    elif code in _RETRYABLE_CLOSE_CODES or status_code in _RETRYABLE_CLOSE_CODES:
        retryable = True
    elif 400 <= status_code < 500 and status_code not in (408, 429, 499):
        retryable = False
    else:
        retryable = True

    return APIStatusError(
        f"Spero Audio error ({code if code is not None else status_code}): {message}",
        status_code=status_code,
        body=data,
        retryable=retryable,
    )


@dataclass
class STTOptions:
    model: STTModels | str
    language: str
    smart_format: bool
    transcription_mode: TranscriptionMode | str
    vad_silence_ms: int
    partial_ms: int
    vad_rms: float
    max_turn_s: float
    prompt: NotGivenOr[str] = NOT_GIVEN
    temperature: NotGivenOr[float] = NOT_GIVEN
    zero_data_retention: bool = False


class STT(stt.STT):
    """Speech-to-Text service using the Spero Audio API (streaming WebSocket and batch REST)."""

    def __init__(
        self,
        *,
        model: STTModels | str = "odesa-1-pro",
        language: str = "en",
        smart_format: bool = True,
        transcription_mode: TranscriptionMode | str = "verbatim",
        vad_silence_ms: int = 600,
        partial_ms: int = 320,
        vad_rms: float = 0.012,
        max_turn_s: float = 16.0,
        prompt: NotGivenOr[str] = NOT_GIVEN,
        temperature: NotGivenOr[float] = NOT_GIVEN,
        zero_data_retention: bool = False,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: str = _DEFAULT_BASE_URL,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a new instance of Spero Audio STT.

        Args:
            model: Spero STT model to use (``"odesa-1-pro"``, ``"odesa-1-fast"``,
                or ``"odesa-1-mini"``). Defaults to ``"odesa-1-pro"``.
            language: ISO language code (e.g. ``"en"``, ``"es"``, ``"fr"``) or ``"auto"``.
                Defaults to ``"en"``.
            smart_format: Enable punctuation and formatting normalization. Defaults to ``True``.
            transcription_mode: Output mode: ``"verbatim"`` (default), ``"clean"``, or
                ``"verbatim_latin"``.
            vad_silence_ms: Silence duration in milliseconds to finalize a turn (200-3000).
                Defaults to ``600``.
            partial_ms: Interval in milliseconds between partial transcripts (150-2000).
                Defaults to ``320``.
            vad_rms: RMS energy threshold for voice activity detection (0.001-0.2).
                Defaults to ``0.012``.
            max_turn_s: Maximum turn duration in seconds before forced finalization (3.0-30.0).
                Defaults to ``16.0``.
            prompt: Optional biasing prompt for batch REST transcription.
            temperature: Optional sampling temperature for batch REST transcription.
            zero_data_retention: Send ``X-Data-Retention: zero`` header on all requests.
                Defaults to ``False``.
            api_key: Spero Audio API key. Defaults to the ``SPERO_API_KEY`` environment
                variable.
            base_url: Spero Audio REST API base URL. Defaults to
                ``"https://api.spero.audio/v1"``.
            http_session: Optional aiohttp ClientSession to use for requests.
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                offline_recognize=True,
                manual_flush=True,
            )
        )

        spero_api_key = api_key if is_given(api_key) else os.environ.get("SPERO_API_KEY")
        if not spero_api_key:
            raise ValueError(
                "Spero Audio API key is required, either as argument or set "
                "SPERO_API_KEY environment variable"
            )

        _validate_stt_options(
            transcription_mode=transcription_mode,
            vad_silence_ms=vad_silence_ms,
            partial_ms=partial_ms,
            vad_rms=vad_rms,
            max_turn_s=max_turn_s,
        )

        self._api_key = spero_api_key
        self._base_url = _validate_base_url(base_url)
        self._opts = STTOptions(
            model=model,
            language=language,
            smart_format=smart_format,
            transcription_mode=transcription_mode,
            vad_silence_ms=vad_silence_ms,
            partial_ms=partial_ms,
            vad_rms=vad_rms,
            max_turn_s=max_turn_s,
            prompt=prompt,
            temperature=temperature,
            zero_data_retention=zero_data_retention,
        )
        self._session = http_session
        self._streams = weakref.WeakSet[SpeechStream]()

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
        headers = {"Authorization": f"Bearer {self._api_key}"}
        if self._opts.zero_data_retention:
            headers["X-Data-Retention"] = "zero"
        return headers

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        """Recognize buffered audio via Spero's batch REST endpoint (``POST /v1/audio/transcriptions``)."""
        lang = language if is_given(language) else self._opts.language
        form = aiohttp.FormData()
        form.add_field(
            "file",
            rtc.combine_audio_frames(buffer).to_wav_bytes(),
            filename="audio.wav",
            content_type="audio/wav",
        )
        form.add_field("model", self._opts.model)
        form.add_field("language", lang)
        form.add_field("response_format", "json")
        form.add_field("smart_format", "true" if self._opts.smart_format else "false")
        form.add_field("transcription_mode", self._opts.transcription_mode)
        if is_given(self._opts.prompt):
            form.add_field("prompt", self._opts.prompt)
        if is_given(self._opts.temperature):
            form.add_field("temperature", str(self._opts.temperature))

        try:
            async with self._ensure_session().post(
                f"{self._base_url}/audio/transcriptions",
                data=form,
                headers=self._headers(),
                timeout=aiohttp.ClientTimeout(
                    total=max(30.0, conn_options.timeout),
                    sock_connect=conn_options.timeout,
                ),
            ) as resp:
                body_text = await resp.text()
                request_id = resp.headers.get("x-request-id") or utils.shortuuid()
                if resp.status >= 400:
                    raise create_api_error_from_http(
                        _extract_error_message(body_text),
                        status=resp.status,
                        request_id=request_id,
                        body=body_text,
                    )
                try:
                    data = json.loads(body_text)
                except ValueError as e:
                    raise APIStatusError(
                        "Spero Audio returned a non-JSON response",
                        status_code=resp.status,
                        request_id=request_id,
                        body=body_text,
                    ) from e
        except asyncio.TimeoutError:
            raise APITimeoutError("Spero Audio STT request timed out") from None
        except APIStatusError:
            raise
        except aiohttp.ClientResponseError as e:
            raise create_api_error_from_http(e.message, status=e.status) from None
        except aiohttp.ClientError as e:
            raise APIConnectionError("Spero Audio STT request failed") from e

        text = str(data.get("text") or "")
        detected_lang = data.get("language")
        speech_lang = (
            LanguageCode(str(detected_lang))
            if detected_lang
            else (LanguageCode("") if lang == "auto" else LanguageCode(lang))
        )
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id=request_id,
            alternatives=[
                stt.SpeechData(
                    language=speech_lang,
                    text=text,
                )
            ],
        )

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        """Open a streaming WebSocket STT session.

        Args:
            language: Optional ISO language code or ``"auto"`` overriding the instance
                default for this stream.
            conn_options: Connection and retry options.

        Returns:
            A new :class:`SpeechStream`.
        """
        opts = dataclasses.replace(self._opts)
        if is_given(language):
            opts.language = language

        stream = SpeechStream(
            stt=self,
            opts=opts,
            conn_options=conn_options,
            api_key=self._api_key,
            base_url=self._base_url,
            http_session=self._ensure_session(),
        )
        self._streams.add(stream)
        return stream

    def update_options(
        self,
        *,
        model: NotGivenOr[STTModels | str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        smart_format: NotGivenOr[bool] = NOT_GIVEN,
        transcription_mode: NotGivenOr[TranscriptionMode | str] = NOT_GIVEN,
        vad_silence_ms: NotGivenOr[int] = NOT_GIVEN,
        partial_ms: NotGivenOr[int] = NOT_GIVEN,
        vad_rms: NotGivenOr[float] = NOT_GIVEN,
        max_turn_s: NotGivenOr[float] = NOT_GIVEN,
        prompt: NotGivenOr[str] = NOT_GIVEN,
        temperature: NotGivenOr[float] = NOT_GIVEN,
        zero_data_retention: NotGivenOr[bool] = NOT_GIVEN,
    ) -> None:
        """Update STT options for active streams and subsequent ``recognize()`` and ``stream()`` calls."""
        _apply_stt_options(
            self._opts,
            model=model,
            language=language,
            smart_format=smart_format,
            transcription_mode=transcription_mode,
            vad_silence_ms=vad_silence_ms,
            partial_ms=partial_ms,
            vad_rms=vad_rms,
            max_turn_s=max_turn_s,
            prompt=prompt,
            temperature=temperature,
            zero_data_retention=zero_data_retention,
        )
        for stream in self._streams:
            stream.update_options(
                model=model,
                language=language,
                smart_format=smart_format,
                transcription_mode=transcription_mode,
                vad_silence_ms=vad_silence_ms,
                partial_ms=partial_ms,
                vad_rms=vad_rms,
                max_turn_s=max_turn_s,
                prompt=prompt,
                temperature=temperature,
                zero_data_retention=zero_data_retention,
            )

    async def aclose(self) -> None:
        """Close every stream opened by :meth:`stream`."""
        streams = list(self._streams)
        self._streams.clear()
        await asyncio.gather(*(stream.aclose() for stream in streams), return_exceptions=True)
        await super().aclose()


class SpeechStream(stt.SpeechStream):
    """Streaming WebSocket speech-to-text session for Spero Audio."""

    def __init__(
        self,
        *,
        stt: STT,
        opts: STTOptions,
        conn_options: APIConnectOptions,
        api_key: str,
        base_url: str,
        http_session: aiohttp.ClientSession,
    ) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=SAMPLE_RATE)
        self._opts = opts
        self._api_key = api_key
        self._base_url = base_url
        self._session = http_session
        self._request_id = ""
        self._in_turn = False
        self._last_interim = ""
        self._sent_audio_s = 0.0
        self._reported_audio_s = 0.0
        self._reconnect_event = asyncio.Event()
        self._replay_items: deque[tuple[str, bytes | None]] = deque()
        self._replay_bytes = 0
        self._unsent_items: deque[tuple[str, bytes | None]] = deque()
        self._conn_sent_bytes = 0
        self._retired_conn_bytes = 0
        self._evicted_conn_bytes = 0
        self._replayed_audio_s = 0.0
        self._had_new_progress = False
        self._audio_bstream = utils.audio.AudioByteStream(
            sample_rate=SAMPLE_RATE,
            num_channels=1,
            samples_per_channel=_CHUNK_SAMPLES,
        )

    def update_options(
        self,
        *,
        model: NotGivenOr[STTModels | str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        smart_format: NotGivenOr[bool] = NOT_GIVEN,
        transcription_mode: NotGivenOr[TranscriptionMode | str] = NOT_GIVEN,
        vad_silence_ms: NotGivenOr[int] = NOT_GIVEN,
        partial_ms: NotGivenOr[int] = NOT_GIVEN,
        vad_rms: NotGivenOr[float] = NOT_GIVEN,
        max_turn_s: NotGivenOr[float] = NOT_GIVEN,
        prompt: NotGivenOr[str] = NOT_GIVEN,
        temperature: NotGivenOr[float] = NOT_GIVEN,
        zero_data_retention: NotGivenOr[bool] = NOT_GIVEN,
    ) -> None:
        """Update options for this stream and trigger a seamless WebSocket reconnect."""
        _apply_stt_options(
            self._opts,
            model=model,
            language=language,
            smart_format=smart_format,
            transcription_mode=transcription_mode,
            vad_silence_ms=vad_silence_ms,
            partial_ms=partial_ms,
            vad_rms=vad_rms,
            max_turn_s=max_turn_s,
            prompt=prompt,
            temperature=temperature,
            zero_data_retention=zero_data_retention,
        )
        self._reconnect_event.set()

    def push_frame(self, frame: rtc.AudioFrame) -> None:
        if frame.num_channels != 1:
            frame = _to_mono_frame(frame)
        super().push_frame(frame)

    def _speech_language(self, data: dict[str, Any]) -> LanguageCode:
        detected = data.get("language")
        if detected:
            return LanguageCode(str(detected))
        if self._opts.language == "auto":
            return LanguageCode("")
        return LanguageCode(self._opts.language)

    def _build_ws_url(self) -> str:
        ws_base = _to_ws_base_url(self._base_url)
        params = {
            "model": self._opts.model,
            "language": self._opts.language,
            "smart_format": "true" if self._opts.smart_format else "false",
            "transcription_mode": self._opts.transcription_mode,
            "vad_silence_ms": str(self._opts.vad_silence_ms),
            "partial_ms": str(self._opts.partial_ms),
            "vad_rms": str(self._opts.vad_rms),
            "max_turn_s": str(self._opts.max_turn_s),
        }
        return f"{ws_base}/audio/stream?{urlencode(params)}"

    async def _connect(
        self,
    ) -> tuple[aiohttp.ClientWebSocketResponse, utils.aio.WebSocketMonitor]:
        url = self._build_ws_url()
        headers = {"Authorization": f"Bearer {self._api_key}"}
        if self._opts.zero_data_retention:
            headers["X-Data-Retention"] = "zero"

        try:
            ws = await asyncio.wait_for(
                self._session.ws_connect(url, headers=headers, autoping=False),
                self._conn_options.timeout,
            )
        except aiohttp.WSServerHandshakeError as e:
            raise APIStatusError(
                "Spero Audio WebSocket handshake failed",
                status_code=e.status,
                body=e.message,
            ) from None
        except asyncio.TimeoutError:
            raise APITimeoutError("Spero Audio WebSocket connection timed out") from None
        except aiohttp.ClientError as e:
            raise APIConnectionError("failed to connect to Spero Audio") from e

        monitor = utils.aio.WebSocketMonitor(
            ws, liveness_timeout=self._conn_options.liveness_timeout
        )

        async def _wait_ready() -> None:
            while True:
                msg = await monitor.receive()
                if msg.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    code = msg.data if isinstance(msg.data, int) else ws.close_code
                    raise _ws_close_error(code, str(msg.extra or ""))
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                data = json.loads(msg.data)
                kind = data.get("type")
                if kind == "ready":
                    self._request_id = str(
                        data.get("session_id") or data.get("request_id") or utils.shortuuid()
                    )
                    return
                if kind == "error":
                    raise _ws_event_error(data, ws.close_code)

        try:
            await asyncio.wait_for(_wait_ready(), self._conn_options.timeout)
        except BaseException as e:
            await ws.close()
            if isinstance(e, asyncio.TimeoutError):
                raise APITimeoutError("Spero Audio session was not ready in time") from None
            if isinstance(e, (aiohttp.ClientError, ConnectionError, ValueError)):
                raise APIConnectionError("Spero Audio session failed to start") from e
            raise

        return ws, monitor

    def _emit_usage_from_event(self, data: dict[str, Any]) -> None:
        total_audio_s = data.get("total_audio_s")
        if isinstance(total_audio_s, (int, float)):
            delta = float(total_audio_s) - self._reported_audio_s
            if delta > 0:
                self._reported_audio_s = float(total_audio_s)
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.RECOGNITION_USAGE,
                        request_id=self._request_id,
                        recognition_usage=stt.RecognitionUsage(audio_duration=delta),
                    )
                )
            return

        audio_s = data.get("audio_s")
        if isinstance(audio_s, (int, float)) and float(audio_s) > 0:
            delta = float(audio_s)
            self._reported_audio_s += delta
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.RECOGNITION_USAGE,
                    request_id=self._request_id,
                    recognition_usage=stt.RecognitionUsage(audio_duration=delta),
                )
            )

    def _on_partial(self, data: dict[str, Any]) -> None:
        text = str(data.get("text") or "")
        if not text:
            return
        if not self._in_turn:
            self._in_turn = True
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.START_OF_SPEECH,
                    request_id=self._request_id,
                )
            )
        if text != self._last_interim:
            self._last_interim = text
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.INTERIM_TRANSCRIPT,
                    request_id=self._request_id,
                    alternatives=[
                        stt.SpeechData(
                            language=self._speech_language(data),
                            text=text,
                        )
                    ],
                )
            )

    def _on_final(self, data: dict[str, Any]) -> None:
        text = str(data.get("text") or "")
        self._emit_usage_from_event(data)
        if text and not self._in_turn:
            self._in_turn = True
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.START_OF_SPEECH,
                    request_id=self._request_id,
                )
            )

        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                request_id=self._request_id,
                alternatives=[
                    stt.SpeechData(
                        language=self._speech_language(data),
                        text=text,
                    )
                ],
            )
        )
        if self._in_turn:
            self._in_turn = False
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.END_OF_SPEECH,
                    request_id=self._request_id,
                )
            )
        self._last_interim = ""
        self._retire_replay_items(data)

    def _append_replay_item(self, kind: str, payload: bytes | None) -> None:
        """Append a sent item to the bounded replay queue, evicting oldest entries on overflow."""
        self._replay_items.append((kind, payload))
        if kind == "audio" and payload is not None:
            self._replay_bytes += len(payload)

        evicted_any = False
        while self._replay_bytes > _MAX_REPLAY_BYTES and self._replay_items:
            evicted_any = True
            old_kind, old_payload = self._replay_items.popleft()
            if old_kind == "audio" and old_payload is not None:
                evicted = len(old_payload)
                self._replay_bytes -= evicted
                self._evicted_conn_bytes += evicted

        if evicted_any:
            while self._replay_items and self._replay_items[0][0] == "flush":
                self._replay_items.popleft()

    def _retire_replay_items(self, data: dict[str, Any]) -> None:
        """Retire only finalized audio/flush entries from the front of the replay queue."""
        total_audio_s = data.get("total_audio_s")
        audio_s = data.get("audio_s")
        already_removed = max(self._retired_conn_bytes, self._evicted_conn_bytes)

        target_bytes: int | None = None
        if isinstance(total_audio_s, (int, float)) and not isinstance(total_audio_s, bool):
            final_bytes = max(0, int(round(float(total_audio_s) * SAMPLE_RATE * 2)))
            target_bytes = min(self._conn_sent_bytes, final_bytes)
            delta_bytes = max(0, target_bytes - already_removed)
        elif isinstance(audio_s, (int, float)) and not isinstance(audio_s, bool):
            turn_bytes = max(0, int(round(float(audio_s) * SAMPLE_RATE * 2)))
            target_bytes = min(self._conn_sent_bytes, self._retired_conn_bytes + turn_bytes)
            delta_bytes = max(0, target_bytes - already_removed)
        else:
            max_retire = max(0, self._conn_sent_bytes - already_removed)
            up_to_flush = 0
            has_flush = False
            for item_kind, item_payload in self._replay_items:
                if item_kind == "flush":
                    has_flush = True
                    break
                if item_payload is not None:
                    up_to_flush += len(item_payload)
            delta_bytes = min(max_retire, up_to_flush) if has_flush else max_retire

        remaining = delta_bytes
        retired = 0
        while remaining > 0 and self._replay_items:
            item_kind, item_payload = self._replay_items[0]
            if item_kind == "flush" or item_payload is None:
                self._replay_items.popleft()
                continue
            chunk_len = len(item_payload)
            if chunk_len <= remaining:
                self._replay_items.popleft()
                self._replay_bytes -= chunk_len
                remaining -= chunk_len
                retired += chunk_len
            else:
                self._replay_items[0] = ("audio", item_payload[remaining:])
                self._replay_bytes -= remaining
                retired += remaining
                remaining = 0

        while self._replay_items and self._replay_items[0][0] == "flush":
            self._replay_items.popleft()

        if target_bytes is not None:
            self._retired_conn_bytes = max(self._retired_conn_bytes, target_bytes)
        else:
            self._retired_conn_bytes = max(self._retired_conn_bytes, already_removed + retired)

    def _should_mark_partial_progress(self, data: dict[str, Any]) -> bool:
        """Gate partial progress resets so replayed audio cannot reset the retry budget."""
        if self._replayed_audio_s == 0.0 or self._had_new_progress:
            return True
        audio_s = data.get("audio_s")
        if isinstance(audio_s, (int, float)) and not isinstance(audio_s, bool):
            return float(audio_s) > self._replayed_audio_s + 1e-4
        return False

    async def _send_item(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        kind: str,
        payload: bytes | None,
    ) -> None:
        if kind == "flush":
            await ws.send_str(json.dumps({"type": "flush"}))
        elif payload is not None:
            self._conn_sent_bytes += len(payload)
            await ws.send_bytes(payload)
            self._sent_audio_s += len(payload) / (SAMPLE_RATE * 2)

    async def _drain_unsent_items(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        while self._unsent_items:
            kind, payload = self._unsent_items[0]
            self._append_replay_item(kind, payload)
            self._unsent_items.popleft()
            await self._send_item(ws, kind, payload)

    async def _send_task(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        drain_started: asyncio.Event,
    ) -> None:
        try:
            if self._replay_items:
                for kind, payload in list(self._replay_items):
                    await self._send_item(ws, kind, payload)

            await self._drain_unsent_items(ws)

            while True:
                try:
                    data = await self._input_ch.recv()
                except utils.aio.ChanClosed:
                    break

                if isinstance(data, self._FlushSentinel):
                    frames = self._audio_bstream.flush()
                else:
                    frames = self._audio_bstream.write(data.data.tobytes())

                for frame in frames:
                    self._unsent_items.append(("audio", frame.data.tobytes()))
                if isinstance(data, self._FlushSentinel):
                    self._unsent_items.append(("flush", None))

                await self._drain_unsent_items(ws)

            drain_started.set()
            await ws.send_str(json.dumps({"type": "stop"}))
        except (aiohttp.ClientError, ConnectionError) as e:
            raise APIConnectionError("Spero Audio connection closed unexpectedly") from e

    async def _recv_task(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        monitor: utils.aio.WebSocketMonitor,
        drain_started: asyncio.Event,
    ) -> None:
        while True:
            msg = await monitor.receive()
            if msg.type in (
                aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSING,
            ):
                code = msg.data if isinstance(msg.data, int) else ws.close_code
                if drain_started.is_set() and code in (None, 1000, 1001, 1005):
                    return
                raise _ws_close_error(code, str(msg.extra or ""))

            if msg.type != aiohttp.WSMsgType.TEXT:
                continue

            try:
                data = json.loads(msg.data)
            except ValueError:
                logger.warning("Spero Audio sent a non-JSON WebSocket message")
                continue

            kind = data.get("type")
            if kind == "partial":
                if self._should_mark_partial_progress(data):
                    self._had_new_progress = True
                    self._mark_provider_progress()
                self._on_partial(data)
            elif kind == "final":
                self._had_new_progress = True
                self._mark_provider_progress()
                self._on_final(data)
            elif kind == "usage":
                self._emit_usage_from_event(data)
            elif kind == "session_summary":
                self._emit_usage_from_event(data)
                if drain_started.is_set():
                    return
            elif kind == "error":
                raise _ws_event_error(data, ws.close_code)

    async def _run(self) -> None:
        while True:
            self._reconnect_event.clear()
            ws, monitor = await self._connect()
            self._sent_audio_s = 0.0
            self._reported_audio_s = 0.0
            self._conn_sent_bytes = 0
            self._retired_conn_bytes = 0
            self._evicted_conn_bytes = 0
            self._replayed_audio_s = self._replay_bytes / (SAMPLE_RATE * 2)
            self._had_new_progress = False
            drain_started = asyncio.Event()

            reconnect = False
            succeeded = False
            try:
                reconnect = await self._run_connection_tasks(
                    asyncio.create_task(self._send_task(ws, drain_started), name="SperoSTT.send"),
                    asyncio.create_task(
                        self._recv_task(ws, monitor, drain_started), name="SperoSTT.recv"
                    ),
                    reconnect=self._reconnect_event,
                    drain_started=drain_started,
                )
                succeeded = not reconnect
            finally:
                if reconnect:
                    try:
                        await ws.send_str(json.dumps({"type": "stop"}))
                    except (aiohttp.ClientError, ConnectionError, RuntimeError):
                        pass
                await ws.close()
                if self._reported_audio_s == 0.0 and self._sent_audio_s > 0.0:
                    self._event_ch.send_nowait(
                        stt.SpeechEvent(
                            type=stt.SpeechEventType.RECOGNITION_USAGE,
                            request_id=self._request_id,
                            recognition_usage=stt.RecognitionUsage(
                                audio_duration=self._sent_audio_s
                            ),
                        )
                    )
                if succeeded and drain_started.is_set():
                    if self._in_turn:
                        if self._last_interim:
                            self._event_ch.send_nowait(
                                stt.SpeechEvent(
                                    type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                                    request_id=self._request_id,
                                    alternatives=[
                                        stt.SpeechData(
                                            language=self._speech_language({}),
                                            text=self._last_interim,
                                        )
                                    ],
                                )
                            )
                        self._event_ch.send_nowait(
                            stt.SpeechEvent(
                                type=stt.SpeechEventType.END_OF_SPEECH,
                                request_id=self._request_id,
                            )
                        )
                    self._in_turn = False
                    self._last_interim = ""
                    self._replay_items.clear()
                    self._replay_bytes = 0
                    self._unsent_items.clear()
                elif not reconnect:
                    self._in_turn = False
                    self._last_interim = ""
                else:
                    self._last_interim = ""

            if not reconnect:
                break
            self._input_ch.restart_provider_clock()
