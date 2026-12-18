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

import asyncio
import os
from dataclasses import dataclass, replace
from typing import Any

import aiohttp

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APITimeoutError,
    create_api_error_from_http,
    tts,
    utils,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from ._wav import WavFormatError, WavParser, WavTruncatedError
from .models import TTSModels, TTSSampleRates

BASE_URL = "https://api.voicefinder.io/v1"
DEFAULT_MODEL: TTSModels = "voyager-1"
DEFAULT_VOICE = "ece473e1-5f02-44b3-9042-3f25d79f6679"  # Abigail, English (United States)
DEFAULT_SAMPLE_RATE: TTSSampleRates = 24000
NUM_CHANNELS = 1
# The API renders and marks a whole sentence before sending its first byte, so allow longer
# than the connect timeout for the response to start.
MIN_READ_TIMEOUT = 30.0


@dataclass
class _TTSOptions:
    model: TTSModels | str
    voice: str
    language: str | None
    sample_rate: TTSSampleRates
    speed: float | None
    style_id: str | None
    emotion_intensity: float | None
    instruct: str | None
    api_key: str
    base_url: str


class TTS(tts.TTS):
    def __init__(
        self,
        *,
        voice: str = DEFAULT_VOICE,
        model: TTSModels | str = DEFAULT_MODEL,
        language: NotGivenOr[str] = NOT_GIVEN,
        sample_rate: TTSSampleRates = DEFAULT_SAMPLE_RATE,
        speed: NotGivenOr[float] = NOT_GIVEN,
        style_id: NotGivenOr[str] = NOT_GIVEN,
        emotion_intensity: NotGivenOr[float] = NOT_GIVEN,
        instruct: NotGivenOr[str] = NOT_GIVEN,
        api_key: str | None = None,
        base_url: str = BASE_URL,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """
        Create a new instance of Voicefinder TTS.

        Each call synthesizes one piece of text with
        `POST /v1/text-to-speech/{voice_id}/stream`. The API renders the whole text before it
        sends audio, so `AgentSession` wraps this TTS in a `tts.StreamAdapter` that sends the
        reply sentence by sentence.

        Args:
            voice (str): Voice id, from `GET /v1/voices`. Defaults to Abigail (US English).
            model (TTSModels | str): TTS model. Defaults to "voyager-1".
            language (str): Language of the text, such as "en", "es" or "pt-BR". The accent
                comes from the voice. Not sent when omitted.
            sample_rate (TTSSampleRates): Output sample rate: 8000, 16000, 24000, 44100 or 48000.
                Defaults to 24000.
            speed (float): Speaking rate, 0.85 to 1.25. Defaults to the API's 1.0.
            style_id (str): One of the voice's recorded styles, from `styles` in `GET /v1/voices`.
            emotion_intensity (float): How strongly emotion tags such as `[excited]` come
                through, 1 (natural) to 6.
            instruct (str): A short read-style hint in plain words, up to 100 characters.
            api_key (str): Voicefinder API key. Defaults to the VOICEFINDER_API_KEY environment
                variable.
            base_url (str): API base URL. Defaults to "https://api.voicefinder.io/v1".
            http_session (aiohttp.ClientSession): Optional aiohttp session to use for requests.
        """
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=sample_rate,
            num_channels=NUM_CHANNELS,
        )

        api_key = api_key or os.environ.get("VOICEFINDER_API_KEY")
        if not api_key:
            raise ValueError(
                "Voicefinder API key required. Set VOICEFINDER_API_KEY or provide api_key."
            )

        self._opts = _TTSOptions(
            model=model,
            voice=voice,
            language=language if is_given(language) else None,
            sample_rate=sample_rate,
            speed=speed if is_given(speed) else None,
            style_id=style_id if is_given(style_id) else None,
            emotion_intensity=emotion_intensity if is_given(emotion_intensity) else None,
            instruct=instruct if is_given(instruct) else None,
            api_key=api_key,
            base_url=base_url.rstrip("/"),
        )
        self._session = http_session

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "Voicefinder"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    def update_options(
        self,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        model: NotGivenOr[TTSModels | str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        sample_rate: NotGivenOr[TTSSampleRates] = NOT_GIVEN,
        speed: NotGivenOr[float] = NOT_GIVEN,
        style_id: NotGivenOr[str] = NOT_GIVEN,
        emotion_intensity: NotGivenOr[float] = NOT_GIVEN,
        instruct: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """
        Update the TTS options. They apply to the next synthesis.

        Args:
            voice (str): Voice id, from `GET /v1/voices`.
            model (TTSModels | str): TTS model.
            language (str): Language of the text, such as "en", "es" or "pt-BR".
            sample_rate (TTSSampleRates): Output sample rate: 8000, 16000, 24000, 44100 or 48000.
            speed (float): Speaking rate, 0.85 to 1.25.
            style_id (str): One of the voice's recorded styles.
            emotion_intensity (float): How strongly emotion tags come through, 1 to 6.
            instruct (str): A short read-style hint, up to 100 characters.
        """
        if is_given(voice):
            self._opts.voice = voice
        if is_given(model):
            self._opts.model = model
        if is_given(language):
            self._opts.language = language
        if is_given(sample_rate):
            self._opts.sample_rate = sample_rate
            # keep the base class property in sync; the framework reads tts.sample_rate
            self._sample_rate = int(sample_rate)
        if is_given(speed):
            self._opts.speed = speed
        if is_given(style_id):
            self._opts.style_id = style_id
        if is_given(emotion_intensity):
            self._opts.emotion_intensity = emotion_intensity
        if is_given(instruct):
            self._opts.instruct = instruct

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)


def _request_body(opts: _TTSOptions, text: str) -> dict[str, Any]:
    body: dict[str, Any] = {"text": text, "model_id": opts.model}
    if opts.language:
        body["language"] = opts.language
    if opts.speed is not None:
        body["voice_settings"] = {"speed": opts.speed}
    if opts.style_id:
        body["style_id"] = opts.style_id
    if opts.emotion_intensity is not None:
        body["emotion_intensity"] = opts.emotion_intensity
    if opts.instruct:
        body["instruct"] = opts.instruct
    return body


async def _error_code(resp: aiohttp.ClientResponse) -> str:
    """The API's machine-readable error code, such as `voice_not_found`. The free-text message is
    left out because it can carry request details."""
    try:
        data = await resp.json(content_type=None)
        code = data["detail"]["code"]
    except Exception:
        return ""
    return code if isinstance(code, str) else ""


class ChunkedStream(tts.ChunkedStream):
    """Synthesizes one text with `POST /v1/text-to-speech/{voice_id}/stream`, which returns a WAV
    file; the plugin forwards the samples of its `data` chunk as they arrive."""

    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        sample_rate = self._opts.sample_rate
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=sample_rate,
            num_channels=NUM_CHANNELS,
            mime_type="audio/pcm",
        )
        if not self._input_text.strip():
            return  # nothing to say

        try:
            async with self._tts._ensure_session().post(
                f"{self._opts.base_url}/text-to-speech/{self._opts.voice}/stream",
                params={"output_format": f"wav_{sample_rate}"},
                headers={"xi-api-key": self._opts.api_key},
                json=_request_body(self._opts, self._input_text),
                timeout=aiohttp.ClientTimeout(
                    sock_connect=self._conn_options.timeout,
                    sock_read=max(self._conn_options.timeout, MIN_READ_TIMEOUT),
                ),
            ) as resp:
                request_id = resp.headers.get("request-id") or None
                if resp.status != 200:
                    raise create_api_error_from_http(
                        await _error_code(resp), status=resp.status, request_id=request_id
                    )
                output_emitter._note_provider_request_id(request_id or "")

                parser = WavParser()
                async for data, _ in resp.content.iter_chunks():
                    pcm = parser.feed(data)
                    fmt = parser.format
                    if fmt is not None and (
                        fmt.sample_rate != sample_rate or fmt.num_channels != NUM_CHANNELS
                    ):
                        raise APIError(
                            "Voicefinder returned audio in an unexpected format",
                            body={"sample_rate": fmt.sample_rate, "channels": fmt.num_channels},
                            retryable=False,
                        )
                    if pcm:
                        output_emitter.push(pcm)
                parser.finish()
                output_emitter.flush()
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except WavTruncatedError as e:
            # the connection dropped mid-body: a transport failure, retried like one (the
            # framework discards the partial audio and restarts under a new request id)
            raise APIConnectionError(str(e)) from None
        except WavFormatError as e:
            raise APIError(str(e), retryable=False) from None
        except APIError:
            raise
        except Exception as e:
            raise APIConnectionError() from e
