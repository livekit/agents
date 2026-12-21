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

"""Trelis Streaming ASR adapter for LiveKit Agents (`wss://api.trelis.com/v1/audio/transcriptions/stream`)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass
from enum import Enum
from typing import Any
from urllib.parse import urlencode

import httpx
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    stt as lk_stt,
    utils,
)
from livekit.agents.language import LanguageCode
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import AudioBuffer, is_given

DEFAULT_MODEL = "streaming-transcription-1"
MULTISPEAKER_STREAMING_MODELS = frozenset(
    {
        "streaming-multispeaker-transcription",
        "streaming-multispeaker-transcription-1",
        "streaming-multispeaker",
    }
)
_NON_RETRYABLE_CLOSE_CODES = frozenset({1002, 1003, 1007, 1008, 1009, 1010, 4002})


def _is_non_retryable_close(exc: ConnectionClosed) -> bool:
    code = exc.rcvd.code if exc.rcvd is not None else None
    return code in _NON_RETRYABLE_CLOSE_CODES


class SpeechEventType(str, Enum):
    """Legacy lightweight speech event types returned by :func:`map_trelis_asr_event`."""

    START_OF_SPEECH = "start_of_speech"
    INTERIM_TRANSCRIPT = "interim_transcript"
    FINAL_TRANSCRIPT = "final_transcript"
    END_OF_SPEECH = "end_of_speech"


@dataclass(frozen=True)
class SpeechEvent:
    """Legacy lightweight speech event returned by :func:`map_trelis_asr_event` and :meth:`STT.stream_pcm16`."""

    type: SpeechEventType
    text: str = ""
    language: str | None = None
    is_eager_end: bool = False
    raw: dict[str, Any] | None = None


def map_trelis_asr_event(event: dict[str, Any]) -> SpeechEvent | None:
    """Convert a Trelis Streaming ASR WebSocket JSON frame into a lightweight :class:`SpeechEvent`.

    Args:
        event: Decoded JSON object received from ``WS /v1/audio/transcriptions/stream``.

    Returns:
        A mapped :class:`SpeechEvent`, or ``None`` for non-transcript control frames.
    """
    etype = event.get("type")
    if etype == "turn.start":
        return SpeechEvent(type=SpeechEventType.START_OF_SPEECH, raw=event)
    if etype in ("turn.update", "turn.resume", "transcript.partial"):
        return SpeechEvent(
            type=SpeechEventType.INTERIM_TRANSCRIPT,
            text=str(event.get("text") or ""),
            language=event.get("language"),
            raw=event,
        )
    if etype == "turn.eager_end":
        return SpeechEvent(
            type=SpeechEventType.INTERIM_TRANSCRIPT,
            text=str(event.get("text") or ""),
            language=event.get("language"),
            is_eager_end=True,
            raw=event,
        )
    if etype in ("turn.end", "transcript.final"):
        return SpeechEvent(
            type=SpeechEventType.FINAL_TRANSCRIPT,
            text=str(event.get("text") or ""),
            language=event.get("language"),
            raw=event,
        )
    if etype == "done":
        return SpeechEvent(type=SpeechEventType.END_OF_SPEECH, raw=event)
    return None


def _language_code(value: Any, fallback: str | None = None) -> LanguageCode:
    raw = (
        value
        if isinstance(value, str) and value.strip() and value.strip().lower() != "auto"
        else fallback
    )
    if not raw or raw.strip().lower() == "auto":
        return LanguageCode("")
    return LanguageCode(raw.strip())


def _extract_speaker_id(event: dict[str, Any]) -> str | None:
    speaker = event.get("speaker") or event.get("speaker_id")
    if speaker is not None and str(speaker).strip():
        return str(speaker).strip()
    words = event.get("words")
    if isinstance(words, list) and words:
        first = words[0]
        if isinstance(first, dict):
            word_speaker = first.get("speaker") or first.get("speaker_id")
            if word_speaker is not None and str(word_speaker).strip():
                return str(word_speaker).strip()
    return None


class STT(lk_stt.STT):
    """LiveKit Agents Streaming Speech-to-Text plugin for Trelis.

    Supports always-warm causal streaming transcription with native turn detection
    (``streaming-transcription-1``), live speaker-attributed multi-speaker transcription
    (``streaming-multispeaker-transcription-1``), and synchronous audio recognition via
    ``POST /v1/audio/transcriptions``.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.trelis.com",
        model: str = DEFAULT_MODEL,
        language: str | None = None,
        turn_detection: str = "auto",
        include_fillers: bool = True,
        sample_rate: int = 16000,
        script: str | None = None,
        keywords: list[str] | None = None,
        mode: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        """Create a Trelis STT instance.

        Args:
            api_key: Trelis API key. Defaults to the ``TRELIS_API_KEY`` environment variable.
            base_url: Trelis API root URL.
            model: Streaming ASR model identifier (``streaming-transcription-1`` or
                ``streaming-multispeaker-transcription-1``).
            language: Optional ISO-639-1 language hint (for example ``"en"`` or ``"ga"``).
            turn_detection: Turn boundary policy for single-speaker streaming (``"auto"`` or ``"manual"``).
            include_fillers: Whether to retain verbal fillers such as ``"um"`` and ``"uh"``.
            sample_rate: Input PCM16 mono sample rate in Hz (default ``16000``).
            script: Optional output script preference when supported by the selected language.
            keywords: Optional list of domain terms to bias recognition when provided.
            mode: Optional multi-speaker decoding mode (``"verbatim"`` or ``"clean"``).
            http_client: Optional externally managed ``httpx.AsyncClient`` for ``recognize()``.
        """
        is_multispeaker = model.strip().lower() in MULTISPEAKER_STREAMING_MODELS
        super().__init__(
            capabilities=lk_stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                diarization=is_multispeaker,
                offline_recognize=True,
                manual_flush=(turn_detection == "manual"),
            )
        )
        self.api_key = (api_key or os.environ.get("TRELIS_API_KEY", "")).strip()
        self.base_url = base_url.rstrip("/")
        self._model = model
        self.language = language
        self.turn_detection = turn_detection
        self.include_fillers = include_fillers
        self.sample_rate = sample_rate
        self.script = script
        self.keywords = list(keywords) if keywords else None
        self.mode = mode
        self._http = http_client
        self._owned_http: httpx.AsyncClient | None = None

    @property
    def model(self) -> str:
        """Configured Trelis STT model identifier."""
        return self._model

    @property
    def provider(self) -> str:
        """Provider identifier reported in LiveKit telemetry."""
        return "trelis"

    def _is_multispeaker(self) -> bool:
        return self._model.strip().lower() in MULTISPEAKER_STREAMING_MODELS

    def build_ws_url(self, *, language: str | None = None) -> str:
        """Build the authenticated WebSocket URL for ``WS /v1/audio/transcriptions/stream``.

        Args:
            language: Optional per-stream language override.

        Returns:
            Full ``wss://`` (or ``ws://``) URL including query parameters.
        """
        ws_base = self.base_url.replace("https://", "wss://").replace("http://", "ws://")
        params: dict[str, Any] = {
            "model": self._model,
            "include_fillers": "true" if self.include_fillers else "false",
            "encoding": "pcm_s16le",
            "sample_rate": self.sample_rate,
        }
        if self._is_multispeaker():
            if self.mode:
                params["mode"] = self.mode
        else:
            params["turn_detection"] = self.turn_detection

        resolved_lang = language if language is not None else self.language
        if resolved_lang and resolved_lang.strip().lower() != "auto":
            params["language"] = resolved_lang.strip()
        if self.script and self.script.strip() and self.script.strip().lower() != "default":
            params["script"] = self.script.strip()
        if self.keywords:
            cleaned = [kw.strip() for kw in self.keywords if kw and kw.strip()]
            if cleaned:
                params["keywords"] = ",".join(cleaned)
        return f"{ws_base}/v1/audio/transcriptions/stream?{urlencode(params)}"

    def _ensure_http_client(self) -> httpx.AsyncClient:
        if self._http is not None:
            return self._http
        if self._owned_http is None or self._owned_http.is_closed:
            self._owned_http = httpx.AsyncClient(base_url=self.base_url)
        return self._owned_http

    async def _connect_ws(
        self,
        url: str,
        headers: dict[str, str],
        *,
        timeout: float,
        liveness_timeout: float | None = None,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "additional_headers": headers,
            "open_timeout": timeout,
            "close_timeout": 1.0,
        }
        if liveness_timeout is not None and liveness_timeout > 0:
            kwargs["ping_interval"] = liveness_timeout / 3
            kwargs["ping_timeout"] = liveness_timeout * 2 / 3
        return await ws_connect(url, **kwargs)

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> lk_stt.SpeechEvent:
        """Transcribe a complete audio buffer via ``POST /v1/audio/transcriptions``."""
        if not self.api_key:
            raise ValueError("Missing API key. Pass api_key=... or set TRELIS_API_KEY.")

        merged = utils.merge_frames(buffer)
        wav_bytes = merged.to_wav_bytes()

        resolved_lang = language if is_given(language) else self.language
        sync_model = "multispeaker-transcription-1" if self._is_multispeaker() else self._model
        form_data: dict[str, str] = {
            "model": sync_model,
            "include_fillers": "true" if self.include_fillers else "false",
        }
        if resolved_lang and resolved_lang.strip().lower() != "auto":
            form_data["language"] = resolved_lang.strip()

        client = self._ensure_http_client()
        endpoint = (
            "/v1/audio/transcriptions"
            if str(client.base_url)
            else f"{self.base_url}/v1/audio/transcriptions"
        )
        try:
            response = await client.post(
                endpoint,
                headers={"Authorization": f"Bearer {self.api_key}"},
                data=form_data,
                files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                timeout=conn_options.timeout,
            )
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise APITimeoutError("Trelis STT request timed out") from exc
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            raise APIStatusError(
                message=exc.response.text or f"Trelis STT HTTP {code}",
                status_code=code,
                request_id=exc.response.headers.get("X-Trelis-Request-Id"),
                body=exc.response.text,
                retryable=code == 429 or code >= 500,
            ) from exc
        except httpx.HTTPError as exc:
            raise APIConnectionError(f"Trelis STT connection error: {exc}") from exc

        payload = response.json()
        text = str(payload.get("text") or "")
        resp_lang = _language_code(payload.get("language"), resolved_lang)
        request_id = str(
            payload.get("request_id") or response.headers.get("X-Trelis-Request-Id") or ""
        )
        return lk_stt.SpeechEvent(
            type=lk_stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id=request_id,
            alternatives=[lk_stt.SpeechData(language=resp_lang, text=text)],
        )

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> RecognizeStream:
        """Open a LiveKit :class:`RecognizeStream` over ``WS /v1/audio/transcriptions/stream``.

        Args:
            language: Optional language override for this stream.
            conn_options: Connection timeout and retry configuration.

        Returns:
            An active :class:`RecognizeStream` instance.
        """
        resolved_lang = language if is_given(language) else self.language
        return RecognizeStream(
            stt=self,
            conn_options=conn_options,
            language=resolved_lang,
        )

    async def aclose(self) -> None:
        """Close any internally owned HTTP resources."""
        if self._owned_http is not None and not self._owned_http.is_closed:
            await self._owned_http.aclose()
            self._owned_http = None

    async def stream_pcm16(self, frames: AsyncIterator[bytes]) -> AsyncIterator[SpeechEvent]:
        """Stream 16 kHz mono PCM16 frames over Trelis Streaming ASR and yield :class:`SpeechEvent` items.

        Preserved for lightweight direct streaming outside a LiveKit ``AgentSession``.
        """
        if not self.api_key:
            raise ValueError("Missing API key. Pass api_key=... or set TRELIS_API_KEY.")
        headers = {"Authorization": f"Bearer {self.api_key}"}
        ws = await self._connect_ws(self.build_ws_url(), headers, timeout=30.0)

        async def _send() -> None:
            async for frame in frames:
                if frame:
                    await ws.send(frame)
            await ws.send("done")

        sender = asyncio.create_task(_send())
        ws_iter = ws.__aiter__()
        try:
            while True:
                recv_task = asyncio.create_task(ws_iter.__anext__())
                pending: set[asyncio.Task[Any]] = {recv_task}
                if not sender.done():
                    pending.add(sender)
                done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                if sender in done and sender.exception() is not None:
                    recv_task.cancel()
                    with contextlib.suppress(BaseException):
                        await recv_task
                    sender.result()
                if recv_task not in done:
                    try:
                        msg = await recv_task
                    except StopAsyncIteration:
                        break
                else:
                    try:
                        msg = recv_task.result()
                    except StopAsyncIteration:
                        break
                if isinstance(msg, bytes):
                    continue
                parsed = map_trelis_asr_event(json.loads(msg))
                if parsed is not None:
                    yield parsed
                    if parsed.type is SpeechEventType.END_OF_SPEECH:
                        break
            if sender.done() and not sender.cancelled():
                sender.result()
        finally:
            if not sender.done():
                sender.cancel()
            with contextlib.suppress(BaseException):
                await sender
            with contextlib.suppress(Exception):
                await ws.close()


class RecognizeStream(lk_stt.RecognizeStream):
    """LiveKit Agents streaming recognition session backed by Trelis Streaming ASR."""

    def __init__(
        self,
        *,
        stt: STT,
        conn_options: APIConnectOptions,
        language: str | None = None,
    ) -> None:
        super().__init__(
            stt=stt,
            conn_options=conn_options,
            sample_rate=stt.sample_rate,
            num_channels=1,
        )
        self._trelis_stt = stt
        self._language = language

    async def _run(self) -> None:
        if not self._trelis_stt.api_key:
            raise ValueError("Missing API key. Pass api_key=... or set TRELIS_API_KEY.")

        url = self._trelis_stt.build_ws_url(language=self._language)
        headers = {"Authorization": f"Bearer {self._trelis_stt.api_key}"}
        try:
            ws = await self._trelis_stt._connect_ws(
                url,
                headers,
                timeout=self._conn_options.timeout,
                liveness_timeout=self._conn_options.liveness_timeout,
            )
        except InvalidStatus as exc:
            status_code = exc.response.status_code
            raise APIStatusError(
                message=f"Trelis STT WebSocket handshake failed ({status_code})",
                status_code=status_code,
                retryable=status_code == 429 or status_code >= 500,
            ) from exc
        except TimeoutError as exc:
            raise APITimeoutError("Trelis STT WebSocket connection timed out") from exc
        except (ConnectionClosed, OSError) as exc:
            raise APIConnectionError(f"Trelis STT WebSocket connection failed: {exc}") from exc

        drain_started = asyncio.Event()
        sent_audio_s = 0.0

        async def _send_task() -> None:
            nonlocal sent_audio_s
            try:
                async for item in self._input_ch:
                    if isinstance(item, rtc.AudioFrame):
                        pcm = bytes(item.data)
                        if pcm:
                            await ws.send(pcm)
                            sent_audio_s += item.duration
                    elif isinstance(item, self._FlushSentinel):
                        await ws.send("finalize")
                drain_started.set()
                await ws.send("done")
            except ConnectionClosed as exc:
                # Let the receiver surface any structured provider error frame already queued.
                await asyncio.sleep(0)
                raise APIConnectionError(
                    f"Trelis STT WebSocket closed while sending: {exc}",
                    retryable=not _is_non_retryable_close(exc),
                ) from exc

        async def _recv_task() -> None:
            request_id = ""
            in_speech = False
            completed = False
            try:
                async for raw_msg in ws:
                    if isinstance(raw_msg, bytes):
                        continue
                    try:
                        event = json.loads(raw_msg)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(event, dict):
                        continue

                    etype = str(event.get("type") or "")
                    if etype == "connected":
                        request_id = str(event.get("request_id") or request_id)
                        continue
                    if etype in ("configured", "pong", "flush_done"):
                        continue
                    if etype == "error":
                        code = str(event.get("code") or "")
                        detail = str(
                            event.get("detail")
                            or event.get("message")
                            or event.get("error")
                            or code
                            or "Trelis STT error"
                        )
                        raise APIError(
                            detail,
                            retryable=code in {"service_busy", "backend_unavailable"},
                        )

                    if etype == "turn.start":
                        if not in_speech:
                            in_speech = True
                            self._event_ch.send_nowait(
                                lk_stt.SpeechEvent(
                                    type=lk_stt.SpeechEventType.START_OF_SPEECH,
                                    request_id=request_id,
                                )
                            )
                        self._mark_provider_progress()
                        continue

                    text = str(event.get("text") or "").strip()
                    lang = _language_code(event.get("language"), self._language)
                    speaker_id = _extract_speaker_id(event)

                    if etype in ("turn.update", "turn.resume", "transcript.partial"):
                        if text:
                            if not in_speech:
                                in_speech = True
                                self._event_ch.send_nowait(
                                    lk_stt.SpeechEvent(
                                        type=lk_stt.SpeechEventType.START_OF_SPEECH,
                                        request_id=request_id,
                                    )
                                )
                            self._event_ch.send_nowait(
                                lk_stt.SpeechEvent(
                                    type=lk_stt.SpeechEventType.INTERIM_TRANSCRIPT,
                                    request_id=request_id,
                                    alternatives=[
                                        lk_stt.SpeechData(
                                            language=lang,
                                            text=text,
                                            speaker_id=speaker_id,
                                        )
                                    ],
                                )
                            )
                            self._mark_provider_progress()
                        continue

                    if etype == "turn.eager_end":
                        if text:
                            if not in_speech:
                                in_speech = True
                                self._event_ch.send_nowait(
                                    lk_stt.SpeechEvent(
                                        type=lk_stt.SpeechEventType.START_OF_SPEECH,
                                        request_id=request_id,
                                    )
                                )
                            self._event_ch.send_nowait(
                                lk_stt.SpeechEvent(
                                    type=lk_stt.SpeechEventType.PREFLIGHT_TRANSCRIPT,
                                    request_id=request_id,
                                    alternatives=[
                                        lk_stt.SpeechData(
                                            language=lang,
                                            text=text,
                                            speaker_id=speaker_id,
                                        )
                                    ],
                                )
                            )
                            self._mark_provider_progress()
                        continue

                    if etype in ("turn.end", "transcript.final"):
                        if text:
                            if not in_speech:
                                in_speech = True
                                self._event_ch.send_nowait(
                                    lk_stt.SpeechEvent(
                                        type=lk_stt.SpeechEventType.START_OF_SPEECH,
                                        request_id=request_id,
                                    )
                                )
                            self._event_ch.send_nowait(
                                lk_stt.SpeechEvent(
                                    type=lk_stt.SpeechEventType.FINAL_TRANSCRIPT,
                                    request_id=request_id,
                                    alternatives=[
                                        lk_stt.SpeechData(
                                            language=lang,
                                            text=text,
                                            speaker_id=speaker_id,
                                        )
                                    ],
                                )
                            )
                        if in_speech:
                            in_speech = False
                            self._event_ch.send_nowait(
                                lk_stt.SpeechEvent(
                                    type=lk_stt.SpeechEventType.END_OF_SPEECH,
                                    request_id=request_id,
                                )
                            )
                        self._mark_provider_progress()
                        continue

                    if etype == "done":
                        if in_speech:
                            in_speech = False
                            self._event_ch.send_nowait(
                                lk_stt.SpeechEvent(
                                    type=lk_stt.SpeechEventType.END_OF_SPEECH,
                                    request_id=request_id,
                                )
                            )
                        raw_duration = (
                            event.get("audio_seconds")
                            if event.get("audio_seconds") is not None
                            else event.get("audio_s")
                        )
                        audio_duration = (
                            float(raw_duration)
                            if isinstance(raw_duration, (int, float))
                            else sent_audio_s
                        )
                        if audio_duration > 0:
                            self._event_ch.send_nowait(
                                lk_stt.SpeechEvent(
                                    type=lk_stt.SpeechEventType.RECOGNITION_USAGE,
                                    request_id=request_id,
                                    recognition_usage=lk_stt.RecognitionUsage(
                                        audio_duration=audio_duration
                                    ),
                                )
                            )
                        completed = True
                        break
            except ConnectionClosed as exc:
                raise APIConnectionError(
                    f"Trelis STT WebSocket closed unexpectedly: {exc}",
                    retryable=not _is_non_retryable_close(exc),
                ) from exc

            if not completed:
                close_code = getattr(ws, "close_code", None)
                raise APIConnectionError(
                    "Trelis STT WebSocket closed before completion",
                    retryable=close_code not in _NON_RETRYABLE_CLOSE_CODES,
                )

        sender = asyncio.create_task(_send_task())
        receiver = asyncio.create_task(_recv_task())
        try:
            await self._run_connection_tasks(
                sender,
                receiver,
                drain_started=drain_started,
                require_completion=True,
            )
        finally:
            try:
                await asyncio.wait_for(ws.close(), timeout=1.0)
            except Exception:
                transport = getattr(ws, "transport", None)
                if transport is not None:
                    with contextlib.suppress(Exception):
                        transport.abort()
