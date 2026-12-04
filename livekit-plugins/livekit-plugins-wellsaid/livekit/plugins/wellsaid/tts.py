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
import json
import os
import re
from dataclasses import dataclass, replace
from typing import Final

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

from .models import TTSModels

DEFAULT_BASE_URL: Final[str] = "https://api.wellsaidlabs.com/v1"
DEFAULT_SPEAKER_ID: Final[int] = 3
DEFAULT_SAMPLE_RATE: Final[int] = 24000
MAX_TEXT_LENGTH: Final[int] = 1000
"""Characters WellSaid accepts in one render request with a default API key."""
NUM_CHANNELS: Final[int] = 1

_SENTENCE_END = re.compile(r"[.!?;:।。]\s")


@dataclass
class _TTSOptions:
    speaker_id: int
    model: TTSModels | str | None
    base_url: str
    api_key: str


class TTS(tts.TTS):
    """Text-to-speech with WellSaid Labs voice avatars.

    WellSaid renders over HTTP and streams MP3 back, so this plugin is non-streaming: the
    framework synthesizes one sentence at a time, and the MP3 is decoded as it arrives.
    """

    def __init__(
        self,
        *,
        speaker_id: int = DEFAULT_SPEAKER_ID,
        model: TTSModels | str | None = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a WellSaid Labs TTS.

        See https://docs.wellsaidlabs.com for the API reference and the voice avatar catalog.

        Args:
            speaker_id: Id of the voice avatar to render with. Defaults to 3.
            model: Voice model, such as ``"caruso"`` or ``"legacy"``. When omitted, WellSaid
                picks the avatar's default model.
            sample_rate: Sample rate of the audio frames this plugin emits. WellSaid returns
                MP3, which is decoded and resampled to this rate. Defaults to 24000.
            api_key: WellSaid API key. Defaults to the ``WELLSAID_API_KEY`` environment
                variable.
            base_url: Base URL of the WellSaid API.
            http_session: Optional aiohttp session to reuse. By default the session of the
                current job is used.

        Raises:
            ValueError: If no API key is given and ``WELLSAID_API_KEY`` is not set.
        """
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=sample_rate,
            num_channels=NUM_CHANNELS,
        )
        wellsaid_api_key = api_key or os.environ.get("WELLSAID_API_KEY")
        if not wellsaid_api_key:
            raise ValueError(
                "WellSaid API key is required, either as argument or set the"
                " WELLSAID_API_KEY environment variable"
            )

        self._opts = _TTSOptions(
            speaker_id=speaker_id,
            model=model,
            base_url=base_url.rstrip("/"),
            api_key=wellsaid_api_key,
        )
        self._session = http_session

    @property
    def model(self) -> str:
        """The voice model, or ``"unknown"`` when WellSaid picks the avatar's default."""
        return self._opts.model or "unknown"

    @property
    def provider(self) -> str:
        """The provider name, ``"WellSaid Labs"``."""
        return "WellSaid Labs"

    def update_options(
        self,
        *,
        speaker_id: NotGivenOr[int] = NOT_GIVEN,
        model: NotGivenOr[TTSModels | str | None] = NOT_GIVEN,
    ) -> None:
        """Update the options used by later synthesis requests.

        Args:
            speaker_id: Id of the voice avatar to render with.
            model: Voice model, or ``None`` to let WellSaid pick the avatar's default.
        """
        if is_given(speaker_id):
            self._opts.speaker_id = speaker_id
        if is_given(model):
            self._opts.model = model

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        """Synthesize ``text`` into a stream of audio frames.

        Text longer than WellSaid's per-request limit is split at sentence or word boundaries
        and rendered with consecutive requests.

        Args:
            text: The text to speak.
            conn_options: Timeout and retry options for the requests.
        """
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session


class ChunkedStream(tts.ChunkedStream):
    """Audio for one piece of text, rendered by WellSaid's streaming endpoint."""

    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=self._tts.sample_rate,
            num_channels=NUM_CHANNELS,
            mime_type="audio/pcm",
        )
        for part in _split_text(self._input_text, MAX_TEXT_LENGTH):
            await self._render(part, output_emitter)
        output_emitter.flush()

    async def _render(self, text: str, output_emitter: tts.AudioEmitter) -> None:
        payload: dict[str, str] = {"text": text, "speaker_id": str(self._opts.speaker_id)}
        if self._opts.model:
            payload["model"] = self._opts.model

        # Each request returns a complete MP3 file, so every part gets its own decoder: one
        # decoder stops at the end of the first file when several are concatenated.
        decoder = utils.codecs.AudioStreamDecoder(
            sample_rate=self._tts.sample_rate,
            num_channels=NUM_CHANNELS,
            format="audio/mpeg",
        )

        async def _forward_frames() -> None:
            async for frame in decoder:
                output_emitter.push(frame.data.tobytes())

        forward_task = asyncio.create_task(_forward_frames())
        try:
            async with self._tts._ensure_session().post(
                f"{self._opts.base_url}/tts/stream",
                headers={
                    "X-Api-Key": self._opts.api_key,
                    "Accept": "audio/mpeg",
                },
                json=payload,
                timeout=aiohttp.ClientTimeout(
                    sock_connect=self._conn_options.timeout,
                    sock_read=self._conn_options.timeout,
                ),
            ) as resp:
                if resp.status >= 400:
                    body = await resp.text()
                    raise create_api_error_from_http(
                        _error_message(body),
                        status=resp.status,
                        request_id=resp.headers.get("X-Gravitee-Request-Id"),
                        body=body,
                    )
                async for chunk, _ in resp.content.iter_chunks():
                    decoder.push(chunk)
            decoder.end_input()
            await forward_task
        except APIError:
            raise
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except aiohttp.ClientError as e:
            raise APIConnectionError(f"WellSaid request failed: {type(e).__name__}") from None
        finally:
            await utils.aio.cancel_and_wait(forward_task)
            await decoder.aclose()


def _error_message(body: str) -> str:
    try:
        data = json.loads(body)
    except ValueError:
        return ""
    if isinstance(data, dict):
        message = data.get("message") or data.get("error")
        if isinstance(message, str):
            return message
    return ""


def _split_text(text: str, limit: int) -> list[str]:
    """Split ``text`` into parts of at most ``limit`` characters.

    Cuts after the last sentence end that fits, else at the last whitespace, else mid-word.
    Blank parts are dropped.
    """
    parts: list[str] = []
    text = text.strip()
    while len(text) > limit:
        window = text[: limit + 1]
        ends = [m.start() + 1 for m in _SENTENCE_END.finditer(window)]
        if ends:
            cut = ends[-1]
        else:
            space = max(window.rfind(" "), window.rfind("\n"), window.rfind("\t"))
            cut = space if space > 0 else limit
        parts.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        parts.append(text)
    return parts
