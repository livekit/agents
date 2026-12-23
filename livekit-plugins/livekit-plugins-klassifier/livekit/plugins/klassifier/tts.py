# Copyright 2026 Nevitech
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

"""Klassifier text to speech over ``POST /tts/generate-stream``.

The endpoint answers with the audio itself as a chunked ``application/octet-stream``:
WAV (header + 16-bit PCM) for most voices, MP3 for some. The format is read from the
first bytes and the framework's decoder resamples it to ``sample_rate``.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, replace

import aiohttp

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    tts,
    utils,
)
from livekit.agents.language import LanguageCode
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from .models import (
    API_KEY_ENV,
    DEFAULT_BASE_URL,
    TTSEngines,
    TTSLanguages,
    TTSVoices,
    is_retryable_status,
)

_SNIFF_BYTES = 12


@dataclass
class _TTSOptions:
    voice: str
    language: LanguageCode
    tts_type: str
    speed: float | None
    emotion: str | None


def _sniff_mime_type(head: bytes, content_type: str | None = None) -> str:
    """The audio format of a generate-stream answer, from its first bytes."""
    if head[:4] == b"RIFF":
        return "audio/wav"
    if head[:3] == b"ID3" or (len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return "audio/mpeg"
    if head[:4] == b"OggS":
        return "audio/ogg"
    if head[:4] == b"fLaC":
        return "audio/flac"
    ct = (content_type or "").split(";")[0].strip().lower()
    if ct.startswith("audio/"):
        return ct
    return "application/octet-stream"  # let the decoder detect the container


class TTS(tts.TTS):
    def __init__(
        self,
        *,
        voice: TTSVoices | str = "sarah",
        language: TTSLanguages | str = "en-US",
        tts_type: TTSEngines | str = "voicifier",
        speed: NotGivenOr[float] = NOT_GIVEN,
        emotion: NotGivenOr[str] = NOT_GIVEN,
        sample_rate: int = 24000,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: str = DEFAULT_BASE_URL,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a new instance of Klassifier TTS.

        Args:
            voice: Voice name, e.g. "sarah", "john" or "emily".
            language: Target language code, e.g. "en-US" or "tr-TR".
            tts_type: TTS engine of the voice, e.g. "voicifier".
            speed: Speaking speed, e.g. 0.8 (slower) to 1.2 (faster). Server default 1.0.
            emotion: Optional emotion, for voices that support one.
            sample_rate: Sample rate of the audio handed to LiveKit; the voice's audio is
                resampled to it.
            api_key: Klassifier API key. Defaults to the KLASSIFIER_API_KEY environment variable.
            base_url: REST base of the Klassifier API.
            http_session: aiohttp session to use; the job's shared session by default.
        """
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=sample_rate,
            num_channels=1,
        )
        key = api_key if is_given(api_key) else os.environ.get(API_KEY_ENV)
        if not key:
            raise ValueError(
                "Klassifier API key is required, either as argument or set the "
                f"{API_KEY_ENV} environment variable"
            )
        self._api_key = key
        self._base_url = base_url.rstrip("/")
        self._opts = _TTSOptions(
            voice=voice,
            language=LanguageCode(language),
            tts_type=tts_type,
            speed=speed if is_given(speed) else None,
            emotion=emotion if is_given(emotion) else None,
        )
        self._session = http_session

    @property
    def model(self) -> str:
        return self._opts.tts_type

    @property
    def provider(self) -> str:
        return "Klassifier"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    def update_options(
        self,
        *,
        voice: NotGivenOr[TTSVoices | str] = NOT_GIVEN,
        language: NotGivenOr[TTSLanguages | str] = NOT_GIVEN,
        tts_type: NotGivenOr[TTSEngines | str] = NOT_GIVEN,
        speed: NotGivenOr[float] = NOT_GIVEN,
        emotion: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        if is_given(voice):
            self._opts.voice = voice
        if is_given(language):
            self._opts.language = LanguageCode(language)
        if is_given(tts_type):
            self._opts.tts_type = tts_type
        if is_given(speed):
            self._opts.speed = speed
        if is_given(emotion):
            self._opts.emotion = emotion

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)


class ChunkedStream(tts.ChunkedStream):
    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        body: dict[str, object] = {
            "text": self._input_text,
            "voice": self._opts.voice,
            "target_language": self._opts.language,
            "tts_type": self._opts.tts_type,
        }
        if self._opts.speed is not None:
            body["speed"] = self._opts.speed
        if self._opts.emotion:
            body["emotion"] = self._opts.emotion

        request_id = utils.shortuuid()
        try:
            async with self._tts._ensure_session().post(
                f"{self._tts._base_url}/tts/generate-stream",
                json=body,
                headers={"NEV-API-KEY": self._tts._api_key},
                timeout=aiohttp.ClientTimeout(total=30, sock_connect=self._conn_options.timeout),
            ) as resp:
                if resp.status >= 400:
                    detail = (await resp.text())[:200]
                    raise APIStatusError(
                        f"Klassifier TTS failed: {detail or resp.reason}",
                        status_code=resp.status,
                        request_id=request_id,
                        body=detail,
                        retryable=is_retryable_status(resp.status),
                    )

                head = b""
                started = False
                async for chunk in resp.content.iter_any():
                    if not chunk:
                        continue
                    if not started:
                        head += chunk
                        if len(head) < _SNIFF_BYTES:
                            continue
                        self._start(output_emitter, request_id, head, resp.content_type)
                        started = True
                        continue
                    output_emitter.push(chunk)

                if not started:
                    if not head:
                        raise APIConnectionError("Klassifier TTS returned no audio")
                    self._start(output_emitter, request_id, head, resp.content_type)

                output_emitter.flush()
        except asyncio.TimeoutError as e:
            raise APITimeoutError() from e
        except aiohttp.ClientResponseError as e:
            raise APIStatusError(
                message=e.message,
                status_code=e.status,
                request_id=request_id,
                body=None,
                retryable=is_retryable_status(e.status),
            ) from e
        except aiohttp.ClientError as e:
            raise APIConnectionError() from e

    def _start(
        self,
        output_emitter: tts.AudioEmitter,
        request_id: str,
        head: bytes,
        content_type: str | None,
    ) -> None:
        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._tts.sample_rate,
            num_channels=1,
            mime_type=_sniff_mime_type(head, content_type),
        )
        output_emitter.push(head)
