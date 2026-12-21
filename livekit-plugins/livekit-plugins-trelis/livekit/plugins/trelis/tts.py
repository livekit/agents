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

"""Trelis Streaming TTS adapter for LiveKit Agents (`POST /v1/audio/speech`)."""

from __future__ import annotations

import os
from typing import Any

import httpx

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    tts as lk_tts,
    utils,
)

DEFAULT_MODEL = "multilingual-eu-tts"

STREAMING_EN_TTS_MODELS = frozenset(
    {
        "streaming-text-to-speech-en",
        "streaming-text-to-speech-1-en",
        "streaming-tts-en",
        "streaming-tts-1-en",
        "tts-en",
        "tts-en-1",
    }
)

_FORMAT_MIME_TYPES: dict[str, str] = {
    "pcm": "audio/pcm",
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
}


def default_sample_rate_for_model(model: str) -> int:
    """Return the native mono output sample rate in Hz for a Trelis TTS model.

    ``streaming-text-to-speech-en`` (and its aliases) streams at ``24000`` Hz;
    ``tts`` (aliases ``tts-1``, ``multilingual-eu-tts``, ``text-to-speech``,
    ``text-to-speech-1``) and ``tts-egyptian`` (aliases ``tts-egyptian-1``,
    ``egyptian-arabic-tts``, ``text-to-speech-egyptian``) stream at ``48000`` Hz.
    """
    if model.strip().lower() in STREAMING_EN_TTS_MODELS:
        return 24000
    return 48000


class TTS(lk_tts.TTS):
    """LiveKit Agents Text-to-Speech plugin for Trelis ``POST /v1/audio/speech``.

    Supports ``streaming-text-to-speech-en`` (24 kHz English voices such as ``aoife``,
    ``conor``, ``claire``, ``hannah``, ``oliver``, ``maya``, ``ethan``, and ``arjun``),
    ``tts`` (48 kHz multilingual European, alias ``multilingual-eu-tts``), and
    ``tts-egyptian`` (48 kHz Egyptian Arabic, alias ``egyptian-arabic-tts``).
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.trelis.com",
        model: str = DEFAULT_MODEL,
        voice: str = "default",
        response_format: str = "pcm",
        language: str | None = None,
        sample_rate: int | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        """Create a Trelis TTS instance.

        Args:
            api_key: Trelis API key. Defaults to the ``TRELIS_API_KEY`` environment variable.
            base_url: Trelis API root URL.
            model: TTS model identifier (``streaming-text-to-speech-en``, ``tts``,
                or ``tts-egyptian``, plus supported versioned IDs and aliases).
            voice: Voice preset identifier (default ``"default"``; for English streaming TTS,
                use ``"aoife"``, ``"maya"``, ``"ethan"``, or any voice from ``GET /v1/audio/voices``).
            response_format: Output audio format (``"pcm"``, ``"wav"``, or ``"mp3"``).
            language: Optional ISO-639-1 language hint for multilingual normalization.
            sample_rate: Output rate in Hz. Audio is resampled if needed. Defaults to ``24000`` for
                ``streaming-text-to-speech-en`` and ``48000`` for ``tts`` and ``tts-egyptian``.
            http_client: Optional externally managed ``httpx.AsyncClient``.
        """
        resolved_sample_rate = (
            sample_rate if sample_rate is not None else default_sample_rate_for_model(model)
        )
        super().__init__(
            capabilities=lk_tts.TTSCapabilities(streaming=False),
            sample_rate=resolved_sample_rate,
            num_channels=1,
        )
        self.api_key = (api_key or os.environ.get("TRELIS_API_KEY", "")).strip()
        self.base_url = base_url.rstrip("/")
        self._model = model
        self.voice = voice
        self.response_format = response_format
        self.language = language
        self._http = http_client
        self._owned_http: httpx.AsyncClient | None = None

    @property
    def model(self) -> str:
        """Configured Trelis TTS model identifier."""
        return self._model

    @property
    def provider(self) -> str:
        """Provider identifier reported in LiveKit telemetry."""
        return "trelis"

    def build_request_body(self, text: str, *, stream: bool = True) -> dict[str, Any]:
        """Construct the JSON payload for ``POST /v1/audio/speech``.

        Args:
            text: UTF-8 text to synthesize.
            stream: Whether to request chunked HTTP streaming.

        Returns:
            Dictionary ready to serialize as JSON.
        """
        body: dict[str, Any] = {
            "model": self._model,
            "voice": self.voice,
            "input": text,
            "response_format": self.response_format,
            "stream": stream,
        }
        if self.language:
            body["language"] = self.language
        return body

    def _ensure_http_client(self) -> httpx.AsyncClient:
        if self._http is not None:
            return self._http
        if self._owned_http is None or self._owned_http.is_closed:
            self._owned_http = httpx.AsyncClient(base_url=self.base_url)
        return self._owned_http

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> ChunkedStream:
        """Synthesize text into a LiveKit :class:`ChunkedStream` of audio frames.

        Args:
            text: UTF-8 text to synthesize.
            conn_options: Connection timeout and retry configuration.

        Returns:
            A LiveKit :class:`ChunkedStream` emitting :class:`livekit.agents.tts.SynthesizedAudio`.
        """
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    async def aclose(self) -> None:
        """Close any internally owned HTTP resources."""
        if self._owned_http is not None and not self._owned_http.is_closed:
            await self._owned_http.aclose()
            self._owned_http = None


class ChunkedStream(lk_tts.ChunkedStream):
    """Chunked HTTP streaming synthesis session for :class:`TTS`."""

    def __init__(
        self,
        *,
        tts: TTS,
        input_text: str,
        conn_options: APIConnectOptions,
    ) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._trelis_tts = tts

    async def _run(self, output_emitter: lk_tts.AudioEmitter) -> None:
        if not self._trelis_tts.api_key:
            raise ValueError("Missing API key. Pass api_key=... or set TRELIS_API_KEY.")

        client = self._trelis_tts._ensure_http_client()
        endpoint = (
            "/v1/audio/speech"
            if str(client.base_url)
            else f"{self._trelis_tts.base_url}/v1/audio/speech"
        )
        body = self._trelis_tts.build_request_body(self._input_text, stream=True)
        headers = {"Authorization": f"Bearer {self._trelis_tts.api_key}"}

        try:
            async with client.stream(
                "POST",
                endpoint,
                headers=headers,
                json=body,
                timeout=self._conn_options.timeout,
            ) as response:
                if response.status_code >= 400:
                    err_body = (await response.aread()).decode("utf-8", errors="replace")
                    raise APIStatusError(
                        message=err_body or f"Trelis TTS HTTP {response.status_code}",
                        status_code=response.status_code,
                        request_id=response.headers.get("X-Trelis-Request-Id"),
                        body=err_body,
                        retryable=response.status_code == 429 or response.status_code >= 500,
                    )

                request_id = response.headers.get("X-Trelis-Request-Id") or utils.shortuuid()
                header_sr = response.headers.get("X-Trelis-Sample-Rate")
                source_rate = (
                    int(header_sr)
                    if header_sr and header_sr.isdigit() and int(header_sr) > 0
                    else default_sample_rate_for_model(self._trelis_tts.model)
                )
                output_rate = self._trelis_tts.sample_rate
                mime_type = _FORMAT_MIME_TYPES.get(
                    self._trelis_tts.response_format.lower(), "audio/pcm"
                )

                output_emitter.initialize(
                    request_id=request_id,
                    sample_rate=output_rate,
                    num_channels=self._trelis_tts.num_channels,
                    mime_type=mime_type,
                )
                # The emitter decodes encoded formats at the requested rate. Raw PCM
                # needs explicit conversion, including the resampler's buffered tail.
                if mime_type == "audio/pcm" and source_rate != output_rate:
                    resampler = rtc.AudioResampler(source_rate, output_rate)
                    # Rechunk at 20 ms so HTTP boundaries cannot split PCM16 samples.
                    async for chunk in response.aiter_bytes(
                        chunk_size=max(1, source_rate // 50) * 2
                    ):
                        for frame in resampler.push(bytearray(chunk)):
                            output_emitter.push_frame(frame)
                    for frame in resampler.flush():
                        output_emitter.push_frame(frame)
                else:
                    async for chunk in response.aiter_bytes():
                        if chunk:
                            output_emitter.push(chunk)
        except httpx.TimeoutException as exc:
            raise APITimeoutError("Trelis TTS request timed out") from exc
        except httpx.HTTPError as exc:
            raise APIConnectionError(f"Trelis TTS connection error: {exc}") from exc
