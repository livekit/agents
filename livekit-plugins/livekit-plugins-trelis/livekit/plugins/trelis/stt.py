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
from typing import Any
from urllib.parse import urlencode

import aiohttp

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

DEFAULT_MODEL = "streaming-transcription"
RECOGNIZE_TIMEOUT_S = 60.0
MULTISPEAKER_OPEN_TIMEOUT_S = 120.0  # Its server starts on demand.
MULTISPEAKER_STREAMING_MODELS = frozenset(
    {
        "streaming-multispeaker-transcription",
        "streaming-multispeaker-transcription-1",
        "streaming-multispeaker",
    }
)
_NON_RETRYABLE_CLOSE_CODES = frozenset({1002, 1003, 1007, 1008, 1009, 1010, 4002})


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
    (``streaming-transcription``), live speaker-attributed multi-speaker transcription
    (``streaming-multispeaker-transcription``), and synchronous audio recognition via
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
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a Trelis STT instance.

        Args:
            api_key: Trelis API key. Defaults to the ``TRELIS_API_KEY`` environment variable.
            base_url: Trelis API root URL.
            model: Streaming ASR model identifier (``streaming-transcription`` or
                ``streaming-multispeaker-transcription``).
            language: Optional ISO-639-1 language hint (for example ``"en"`` or ``"ga"``).
            turn_detection: Turn boundary policy for single-speaker streaming (``"auto"`` or ``"manual"``).
            include_fillers: Whether to retain verbal fillers such as ``"um"`` and ``"uh"``.
            sample_rate: Input PCM16 mono sample rate in Hz (default ``16000``).
            script: Optional output script preference when supported by the selected language.
            keywords: Optional list of domain terms to bias recognition when provided.
            mode: Optional multi-speaker decoding mode (``"verbatim"`` or ``"clean"``). It replaces
                ``include_fillers``.
            http_session: Optional ``aiohttp.ClientSession``. Defaults to the worker's shared session.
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
        self.language = LanguageCode(language) if language else None
        self.turn_detection = turn_detection
        self.include_fillers = include_fillers
        self.sample_rate = sample_rate
        self.script = script
        self.keywords = list(keywords) if keywords else None
        self.mode = mode
        self._session = http_session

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

    def _build_ws_url(self, *, language: str | None = None) -> str:
        """Build the authenticated WebSocket URL for ``WS /v1/audio/transcriptions/stream``.

        Args:
            language: Optional per-stream language override.

        Returns:
            Full ``wss://`` (or ``ws://``) URL including query parameters.
        """
        ws_base = self.base_url.replace("https://", "wss://").replace("http://", "ws://")
        params: dict[str, Any] = {
            "model": self._model,
            "encoding": "pcm_s16le",
            "sample_rate": self.sample_rate,
        }
        if self._is_multispeaker() and self.mode:
            # The API refuses a mode that disagrees with include_fillers.
            params["mode"] = self.mode
        else:
            params["include_fillers"] = "true" if self.include_fillers else "false"
        if not self._is_multispeaker():
            params["turn_detection"] = self.turn_detection

        resolved_lang = language if language is not None else self.language
        if resolved_lang and resolved_lang != "auto":
            params["language"] = LanguageCode(resolved_lang)
        if self.script and self.script.strip() and self.script.strip().lower() != "default":
            params["script"] = self.script.strip()
        if self.keywords:
            cleaned = [kw.strip() for kw in self.keywords if kw and kw.strip()]
            if cleaned:
                params["keywords"] = ",".join(cleaned)
        return f"{ws_base}/v1/audio/transcriptions/stream?{urlencode(params)}"

    def _ensure_session(self) -> aiohttp.ClientSession:
        # The shared session is not kept: it closes with its context, which this object may outlive.
        return self._session or utils.http_context.http_session()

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

        resolved_lang = LanguageCode(language) if is_given(language) and language else self.language
        sync_model = "multispeaker-transcription-1" if self._is_multispeaker() else self._model
        form = aiohttp.FormData()
        form.add_field("model", sync_model)
        form.add_field("include_fillers", "true" if self.include_fillers else "false")
        if resolved_lang and resolved_lang != "auto":
            form.add_field("language", resolved_lang)
        form.add_field("file", wav_bytes, filename="audio.wav", content_type="audio/wav")

        try:
            async with self._ensure_session().post(
                f"{self.base_url}/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                data=form,
                # The total also covers a stalled upload, which the socket timeouts do not.
                timeout=aiohttp.ClientTimeout(
                    total=RECOGNIZE_TIMEOUT_S, sock_connect=conn_options.timeout
                ),
                raise_for_status=False,
            ) as response:
                header_request_id = response.headers.get("X-Trelis-Request-Id")
                if response.status >= 400:
                    err_body = await response.text(errors="replace")
                    raise APIStatusError(
                        message=err_body or f"Trelis STT HTTP {response.status}",
                        status_code=response.status,
                        request_id=header_request_id,
                        body=err_body,
                        retryable=response.status == 429 or response.status >= 500,
                    )
                payload = await response.json()
        except asyncio.TimeoutError as exc:
            raise APITimeoutError("Trelis STT request timed out") from exc
        except aiohttp.ClientError as exc:
            raise APIConnectionError(f"Trelis STT connection error: {exc}") from exc

        text = str(payload.get("text") or "")
        resp_lang = _language_code(payload.get("language"), resolved_lang)
        request_id = str(payload.get("request_id") or header_request_id or "")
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
        resolved_lang = LanguageCode(language) if is_given(language) and language else self.language
        return RecognizeStream(
            stt=self,
            conn_options=conn_options,
            language=resolved_lang,
        )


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

        await self._run_ws(self._trelis_stt._ensure_session())

    async def _run_ws(self, session: aiohttp.ClientSession) -> None:
        url = self._trelis_stt._build_ws_url(language=self._language)
        headers = {"Authorization": f"Bearer {self._trelis_stt.api_key}"}
        timeout = self._conn_options.timeout
        if self._trelis_stt._is_multispeaker():
            timeout = max(timeout, MULTISPEAKER_OPEN_TIMEOUT_S)
        try:
            ws = await asyncio.wait_for(
                session.ws_connect(url, headers=headers, autoping=False),
                timeout=timeout,
            )
        except aiohttp.WSServerHandshakeError as exc:
            status_code = exc.status
            raise APIStatusError(
                message=f"Trelis STT WebSocket handshake failed ({status_code})",
                status_code=status_code,
                retryable=status_code == 429 or status_code >= 500,
            ) from exc
        except asyncio.TimeoutError as exc:
            raise APITimeoutError("Trelis STT WebSocket connection timed out") from exc
        except (aiohttp.ClientError, OSError) as exc:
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
                            await ws.send_bytes(pcm)
                            sent_audio_s += item.duration
                    elif isinstance(item, self._FlushSentinel):
                        await ws.send_str("finalize")
                drain_started.set()
                await ws.send_str("done")
            except (aiohttp.ClientError, OSError) as exc:
                # Let the receiver surface any structured provider error frame already queued.
                await asyncio.sleep(0)
                raise APIConnectionError(
                    f"Trelis STT WebSocket closed while sending: {exc}",
                    retryable=ws.close_code not in _NON_RETRYABLE_CLOSE_CODES,
                ) from exc

        async def _recv_task() -> None:
            request_id = ""
            in_speech = False
            monitor = utils.aio.WebSocketMonitor(
                ws, liveness_timeout=self._conn_options.liveness_timeout
            )
            try:
                async for msg in monitor:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        continue
                    try:
                        event = json.loads(msg.data)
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
                        return
            except (aiohttp.ClientError, OSError) as exc:
                raise APIConnectionError("Trelis STT receive failed") from exc

            raise APIConnectionError(
                "Trelis STT WebSocket closed before completion",
                retryable=ws.close_code not in _NON_RETRYABLE_CLOSE_CODES,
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
            with contextlib.suppress(Exception):
                await asyncio.wait_for(ws.close(), timeout=1.0)
