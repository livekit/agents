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
from dataclasses import dataclass, replace
from typing import Any

import aiohttp

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    tts,
    utils,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from .log import logger
from .models import TTSEncoding, TTSEngines, TTSMasterSettings, TTSModels
from .version import __version__

DEFAULT_BASE_URL = "https://developer.voicemaker.in"
CONVERT_PATH = "/api/v1/voice/convert"
VOICE_LIST_PATH = "/api/v1/voice/list"
VOICE_CLONES_PATH = "/api/v1/voice-clones"
VOICE_CLONES_PAGE_SIZE = 50

DEFAULT_VOICE_ID = "ai3-Jony"
DEFAULT_LANGUAGE = "en-US"
MULTI_LANGUAGE = "multi-lang"
DEFAULT_ENGINE: TTSEngines = "neural"
DEFAULT_SAMPLE_RATE = 24000
NUM_CHANNELS = 1

# Text longer than this is not streamed by the Voicemaker API: it is synthesized
# in full before the first byte is returned. The agent pipeline sends one sentence
# at a time, so this only matters for direct calls to ``synthesize()``.
STREAMING_TEXT_LIMIT = 3000

_MIME_TYPES: dict[str, str] = {"pcm": "audio/pcm", "mp3": "audio/mpeg", "wav": "audio/wav"}


@dataclass
class Voice:
    voice_id: str
    engine: str
    gender: str | None
    name: str | None
    language: str | None
    language_name: str | None
    country: str | None
    effects: list[str]
    supported_languages: list[str]
    custom: bool


@dataclass
class _TTSOptions:
    voice_id: str
    model: NotGivenOr[TTSModels | str]
    language: NotGivenOr[str]
    engine: TTSEngines | str
    encoding: TTSEncoding
    sample_rate: int
    effect: str
    master_settings: TTSMasterSettings | str
    speed: int
    volume: int
    pitch: int
    stability: NotGivenOr[int]
    similarity: NotGivenOr[int]
    style: NotGivenOr[int]
    speaker_boost: NotGivenOr[bool]
    normalization: NotGivenOr[bool]


class TTS(tts.TTS):
    def __init__(
        self,
        *,
        voice_id: str = DEFAULT_VOICE_ID,
        model: NotGivenOr[TTSModels | str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        engine: TTSEngines | str = DEFAULT_ENGINE,
        encoding: TTSEncoding = "pcm",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        effect: str = "default",
        master_settings: TTSMasterSettings | str = "advanced_v1",
        speed: int = 0,
        volume: int = 0,
        pitch: int = 0,
        stability: NotGivenOr[int] = NOT_GIVEN,
        similarity: NotGivenOr[int] = NOT_GIVEN,
        style: NotGivenOr[int] = NOT_GIVEN,
        speaker_boost: NotGivenOr[bool] = NOT_GIVEN,
        normalization: NotGivenOr[bool] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: str = DEFAULT_BASE_URL,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a new instance of Voicemaker TTS.

        Uses the ``/api/v1/voice/convert`` endpoint with ``ResponseType: stream``,
        so audio is played as soon as the first bytes arrive. The agent pipeline
        wraps this TTS in a ``StreamAdapter`` and sends one sentence per request.

        Audio streams with the lowest latency on AI3 (``ai3-*``), Pro (``pro1-*``,
        ``pro2-*``), ProPlus (``proplus-*``) and FlashX (``flashx-*``) voices, with
        ``volume`` and ``pitch`` left at ``0`` (and ``speed`` too, except on ProPlus).
        The default ``encoding="pcm"`` returns raw 16-bit mono audio at
        ``sample_rate``, which needs no decoding. Other settings still work, but the
        audio is returned only after the whole sentence is synthesized.

        Args:
            voice_id: Voicemaker voice id, e.g. ``ai3-Jony`` or ``proplus-Richard``.
                See ``list_voices()`` or https://developer.voicemaker.in/apidocs.
            model: Model of the voice. ProPlus voices: ``highres`` (their default),
                ``turbo``, ``expressive`` or ``expressive-v2``. Pro2: ``static``
                (default), ``dynamic`` or ``dynamic-v2``. Aura: ``aura-flash``
                (default) or ``aura-prime``. AI1: ``neural`` (default) or, for some
                voices, ``generative``. Other voices have a single model.
            language: Language the voice speaks, as a code with a region, e.g.
                ``fr-FR``. For Pro1, Pro2, ProPlus, FlashX, Aura and AI1 voices. Without
                it, ProPlus, FlashX, Aura and the Pro2 ``dynamic`` models find the
                language from the text, and Pro2 ``static`` speaks ``en-US``. Other
                voices always speak their own language.
            engine: ``neural`` or ``standard``.
            encoding: Audio format requested from the API: ``pcm`` (raw 16-bit mono,
                the default), ``mp3`` or ``wav``.
            sample_rate: Output sample rate in Hz.
            effect: Voice effect, e.g. ``default``. Availability depends on the voice.
            master_settings: ``advanced_v1`` or ``advanced_v2``.
            speed: Speaking speed, ``-100`` to ``100``.
            volume: Volume, ``-20`` to ``20``.
            pitch: Pitch, ``-100`` to ``100``.
            stability: ProPlus and custom Pro voices, ``0`` to ``100``.
            similarity: ProPlus and custom Pro voices, ``0`` to ``100``.
            style: ProPlus voices.
            speaker_boost: ProPlus voices.
            normalization: Normalize text (numbers, dates) before synthesis.
            api_key: Voicemaker API key. Falls back to the ``VOICEMAKER_API_KEY``
                environment variable.
            base_url: Override the Voicemaker API base URL.
            http_session: An existing ``aiohttp.ClientSession`` to use.
        """
        if encoding not in _MIME_TYPES:
            raise ValueError(f"unsupported encoding {encoding!r}, use 'pcm', 'mp3' or 'wav'")

        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=sample_rate,
            num_channels=NUM_CHANNELS,
        )

        resolved_key = api_key if is_given(api_key) else os.environ.get("VOICEMAKER_API_KEY")
        if not resolved_key:
            raise ValueError(
                "Voicemaker API key is required, either as the api_key argument "
                "or via the VOICEMAKER_API_KEY environment variable"
            )

        self._api_key = resolved_key
        self._base_url = base_url.rstrip("/")
        self._session = http_session
        self._opts = _TTSOptions(
            voice_id=voice_id,
            model=model,
            language=(_normalize_language(language) if language else None) or NOT_GIVEN,
            engine=engine,
            encoding=encoding,
            sample_rate=sample_rate,
            effect=effect,
            master_settings=master_settings,
            speed=speed,
            volume=volume,
            pitch=pitch,
            stability=stability,
            similarity=similarity,
            style=style,
            speaker_boost=speaker_boost,
            normalization=normalization,
        )

    @property
    def model(self) -> str:
        # The voice family, and the model when one is set: "ai3", "proplus-turbo".
        family = _voice_family(self._opts.voice_id)
        model = self._opts.model
        if not is_given(model):
            return family
        return model if model.startswith(f"{family}-") else f"{family}-{model}"

    @property
    def provider(self) -> str:
        return "Voicemaker"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"livekit-plugins-voicemaker/{__version__}",
        }

    def update_options(
        self,
        *,
        voice_id: NotGivenOr[str] = NOT_GIVEN,
        model: NotGivenOr[TTSModels | str | None] = NOT_GIVEN,
        language: NotGivenOr[str | None] = NOT_GIVEN,
        engine: NotGivenOr[TTSEngines | str] = NOT_GIVEN,
        effect: NotGivenOr[str] = NOT_GIVEN,
        master_settings: NotGivenOr[TTSMasterSettings | str] = NOT_GIVEN,
        speed: NotGivenOr[int] = NOT_GIVEN,
        volume: NotGivenOr[int] = NOT_GIVEN,
        pitch: NotGivenOr[int] = NOT_GIVEN,
        stability: NotGivenOr[int | None] = NOT_GIVEN,
        similarity: NotGivenOr[int | None] = NOT_GIVEN,
        style: NotGivenOr[int | None] = NOT_GIVEN,
        speaker_boost: NotGivenOr[bool | None] = NOT_GIVEN,
        normalization: NotGivenOr[bool | None] = NOT_GIVEN,
    ) -> None:
        """Update the synthesis options. Options left out keep their current value.

        Pass ``None`` for ``model``, ``language``, ``stability``, ``similarity``,
        ``style``, ``speaker_boost`` or ``normalization`` to stop sending it, for
        example after switching from a ProPlus voice to another voice. ``model`` is
        also dropped when ``voice_id`` changes to a voice of another family, which has
        other models.
        """
        if (
            is_given(voice_id)
            and not is_given(model)
            and _voice_family(voice_id) != _voice_family(self._opts.voice_id)
        ):
            model = None

        updates: dict[str, Any] = {
            "voice_id": voice_id,
            "model": model,
            "language": (_normalize_language(language) if language else None)
            if is_given(language)
            else NOT_GIVEN,
            "engine": engine,
            "effect": effect,
            "master_settings": master_settings,
            "speed": speed,
            "volume": volume,
            "pitch": pitch,
            "stability": stability,
            "similarity": similarity,
            "style": style,
            "speaker_boost": speaker_boost,
            "normalization": normalization,
        }
        for name, value in updates.items():
            if is_given(value):
                setattr(self._opts, name, NOT_GIVEN if value is None else value)

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, str] | None = None,
    ) -> tuple[int, Any]:
        try:
            async with self._ensure_session().request(
                method,
                self._base_url + path,
                headers=self._headers(),
                json=json_body,
                params=params,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                return resp.status, await resp.json(content_type=None)
        except asyncio.TimeoutError as e:
            raise APITimeoutError() from e
        except aiohttp.ClientError as e:
            raise APIConnectionError() from e
        except ValueError as e:
            raise APIStatusError(
                message="Voicemaker API returned an invalid response", status_code=-1
            ) from e

    async def list_voices(
        self, *, language: str | None = None, custom_only: bool = False
    ) -> list[Voice]:
        """List the voices available to this API key.

        Voice clones are not included: use ``list_voice_clones()`` for them.

        Args:
            language: Only list voices for this language code, e.g. ``en-US``.
            custom_only: Only list the custom voices assigned to this account.
        """
        body: dict[str, Any] = {}
        if custom_only:
            body["custom"] = True
        if language:
            body["language"] = language

        status, data = await self._request_json("POST", VOICE_LIST_PATH, json_body=body)
        if not isinstance(data, dict) or not data.get("success"):
            # The API answers an empty result with a bare {"success": false}.
            if data == {"success": False}:
                return []
            raise _api_error(status, data, "Voicemaker voice list request failed")

        return [_voice_from_api(v) for v in data.get("data", {}).get("voices_list", [])]

    async def list_voice_clones(self) -> list[Voice]:
        """List this account's voice clones that are ready to use."""
        voices: list[Voice] = []
        page = 1
        while True:
            status, data = await self._request_json(
                "GET",
                VOICE_CLONES_PATH,
                params={"page": str(page), "limit": str(VOICE_CLONES_PAGE_SIZE)},
            )
            if not isinstance(data, dict) or not data.get("success"):
                raise _api_error(status, data, "Voicemaker voice clone list request failed")

            items = data.get("data") or []
            voices.extend(_voice_from_clone(v) for v in items)
            if len(items) < VOICE_CLONES_PAGE_SIZE or len(voices) >= int(data.get("count") or 0):
                return voices
            page += 1

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)


def _voice_family(voice_id: str) -> str:
    # Voice ids start with the voice family: "ai3-Jony", "proplus-Richard". Custom Pro
    # voices and voice clones are ProPlus voices, and their ids start with "proplus-" too.
    return voice_id.split("-", 1)[0]


def _normalize_language(language: str) -> str | None:
    # The API lists multilingual voices under "multi-lang". It is not a language to
    # speak, so it is the same as leaving the language out.
    if language.strip().lower() == MULTI_LANGUAGE:
        return None
    return LanguageCode(language)


def _voice_from_api(v: dict[str, Any]) -> Voice:
    return Voice(
        voice_id=v.get("VoiceId", ""),
        engine=v.get("Engine", ""),
        gender=v.get("VoiceGender"),
        name=v.get("VoiceWebname"),
        language=v.get("Language"),
        language_name=v.get("LanguageName"),
        country=v.get("Country"),
        effects=list(v.get("VoiceEffects") or []),
        supported_languages=list(v.get("SupportedLanguages") or []),
        custom=bool(v.get("custom", False)),
    )


def _voice_from_clone(v: dict[str, Any]) -> Voice:
    return Voice(
        voice_id=v.get("VoiceId", ""),
        engine=v.get("Engine") or "",
        gender=None,
        name=v.get("name"),
        language=None,
        language_name=None,
        country=None,
        effects=[],
        supported_languages=[],
        custom=True,
    )


def _api_error(status: int, data: Any, fallback: str) -> APIStatusError:
    message = data.get("message") if isinstance(data, dict) else None
    # Some errors come back as JSON with a 200 status.
    return APIStatusError(
        message=message or fallback, status_code=status if status != 200 else 400, body=data
    )


def _build_payload(text: str, opts: _TTSOptions) -> dict[str, Any]:
    # The API expects these numeric settings as strings.
    payload: dict[str, Any] = {
        "Engine": opts.engine,
        "VoiceId": opts.voice_id,
        # Required by the API, which uses the voice's own language here. The language to
        # speak is AccentCode.
        "LanguageCode": opts.language if is_given(opts.language) else DEFAULT_LANGUAGE,
        "Text": text,
        "OutputFormat": opts.encoding,
        "SampleRate": str(opts.sample_rate),
        "Effect": opts.effect,
        "MasterSettings": opts.master_settings,
        "MasterSpeed": str(opts.speed),
        "MasterVolume": str(opts.volume),
        "MasterPitch": str(opts.pitch),
        "ResponseType": "stream",
    }
    optional: dict[str, Any] = {
        "AccentCode": opts.language,
        "model": opts.model,
        "Stability": opts.stability,
        "Similarity": opts.similarity,
        "Style": opts.style,
        "SpeakerBoost": opts.speaker_boost,
        "Normalization": opts.normalization,
    }
    for key, value in optional.items():
        if is_given(value):
            payload[key] = value
    return payload


def _error_message(body: bytes) -> tuple[str, Any]:
    try:
        data = json.loads(body)
    except ValueError:
        return body.decode("utf-8", errors="replace")[:500] or "Voicemaker API error", None
    if isinstance(data, dict):
        return str(data.get("message") or "Voicemaker API error"), data
    return "Voicemaker API error", data


class ChunkedStream(tts.ChunkedStream):
    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        if len(self._input_text) > STREAMING_TEXT_LIMIT:
            logger.warning(
                "text is longer than the Voicemaker streaming limit, audio will start "
                "only after the whole text is synthesized",
                extra={"length": len(self._input_text), "limit": STREAMING_TEXT_LIMIT},
            )

        request_id = utils.shortuuid()
        try:
            async with self._tts._ensure_session().post(
                self._tts._base_url + CONVERT_PATH,
                headers=self._tts._headers(),
                json=_build_payload(self._input_text, self._opts),
                timeout=aiohttp.ClientTimeout(
                    total=None,
                    sock_connect=self._conn_options.timeout,
                    sock_read=self._conn_options.timeout,
                ),
            ) as resp:
                content_type = resp.headers.get("Content-Type", "").lower()
                # Errors come back as JSON, sometimes with a 200 status.
                if resp.status != 200 or content_type.startswith("application/json"):
                    message, body = _error_message(await resp.read())
                    raise APIStatusError(
                        message=message,
                        status_code=resp.status if resp.status != 200 else 400,
                        request_id=request_id,
                        body=body,
                    )

                output_emitter.initialize(
                    request_id=request_id,
                    sample_rate=self._opts.sample_rate,
                    num_channels=NUM_CHANNELS,
                    mime_type=_MIME_TYPES[self._opts.encoding],
                )
                async for data, _ in resp.content.iter_chunks():
                    if data:
                        output_emitter.push(data)
                output_emitter.flush()
        except asyncio.TimeoutError as e:
            raise APITimeoutError() from e
        except APIError:
            raise
        except aiohttp.ClientResponseError as e:
            raise APIStatusError(
                message=e.message, status_code=e.status, request_id=request_id, body=None
            ) from e
        except aiohttp.ClientError as e:
            raise APIConnectionError() from e
