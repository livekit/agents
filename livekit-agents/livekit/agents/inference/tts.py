from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import weakref
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, TypedDict, cast, get_args, overload
from urllib.parse import urlencode

import aiohttp
from pydantic import BaseModel, ValidationError
from typing_extensions import NotRequired

from livekit.agents.telemetry.trace_types import ATTR_LK_ERROR

from .. import tts, utils
from .._exceptions import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
)
from .._token_mode import token_mode_token
from ..language import LanguageCode
from ..log import logger
from ..tokenize._basic_word import split_words
from ..tts._provider_format import drop_bracket_cues, split_expr_markup
from ..types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
    TimedString,
)
from ..utils import is_given
from ._utils import (
    HEADER_SESSION_ID,
    RegionRestriction,
    _resolve_region_restrictions,
    create_access_token,
    create_api_error_from_response,
    create_inference_request_id,
    get_default_inference_url,
    get_inference_headers,
)

CartesiaModels = Literal[
    "cartesia",
    "cartesia/sonic-3.6",
    "cartesia/sonic-3.5",
    "cartesia/sonic-3",
    "cartesia/sonic-3-latest",
    "cartesia/sonic-latest",
]
DeepgramModels = Literal[
    "deepgram",
    "deepgram/aura",
    "deepgram/aura-2",
]
RimeModels = Literal[
    "rime",
    "rime/coda",
    "rime/mistv2",
    "rime/mistv3",
    "rime/mist",
]
InworldModels = Literal[
    "inworld",
    "inworld/inworld-tts-2",
    "inworld/inworld-tts-2-flash",
    "inworld/inworld-tts-1.5-max",
    "inworld/inworld-tts-1.5-mini",
    "inworld/inworld-tts-1.5",
    "inworld/inworld-tts-1-max",
    "inworld/inworld-tts-1",
]
XaiModels = Literal["xai/tts-1",]
FishAudioModels = Literal[
    "fishaudio",
    "fishaudio/s2.1-pro",
    "fishaudio/s2.1-pro-free",
    "fishaudio/s2-pro",
    "fishaudio/s3-pro",
    "fishaudio/drama-3",
]
AssemblyAIModels = Literal[
    "assemblyai",
    "assemblyai/assemblyai-tts-1",
    "assemblyai/assemblyai-tts-1-1",
]
GoogleModels = Literal[
    "google/gemini-3.8-flash-lite-tts",
    "google/gemini-3.8-flash-tts",
]
# models whose gateway request takes a delivery style per transcript (extra.style)
_GEMINI_STYLE_MODELS = frozenset(get_args(GoogleModels))
# the gateway refuses a longer extra.style
_GEMINI_MAX_STYLE_CHARS = 1000
_GEMINI_EXPRESSION_MARKER_RE = re.compile(r'<expr\b(?=[^>]*type="expression")[^>]*?/\s*>')
# Legacy Sonic models predate the inline emotion, speed, and volume tags (sonic-3 and later).
_CARTESIA_NO_MARKUP_MODELS = frozenset(
    {
        "cartesia/sonic",
        "cartesia/sonic-2",
        "cartesia/sonic-turbo",
        "cartesia/sonic-preview",
    }
)

TTSModels = (
    CartesiaModels
    | DeepgramModels
    | RimeModels
    | InworldModels
    | XaiModels
    | FishAudioModels
    | AssemblyAIModels
    | GoogleModels
)


def _parse_model_string(model: str) -> tuple[str, str | None]:
    """Parse a model string into a model and voice
    Args:
        model (str): Model string to parse
    Returns:
        tuple[str, str | None]: Model and voice (voice is None if not specified)
    """
    voice: str | None = None
    if (idx := model.rfind(":")) != -1:
        voice = model[idx + 1 :]
        model = model[:idx]
    return model, voice


class FallbackModel(TypedDict):
    """Inference Fallback Adapter: configuration for a fallback TTS model that runs server-side in LiveKit Inference, providing automatic fallback between providers.

    Options in ``extra_kwargs`` are passed through to the provider.

    Example:
        >>> FallbackModel(model="cartesia/sonic-3.6", voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc")
    """

    model: str
    """Model name (e.g. "cartesia/sonic-3.6", "inworld/inworld-tts-2", "rime/coda")."""

    voice: str
    """Voice to use for the model. An empty string selects the model's default voice."""

    extra_kwargs: NotRequired[dict[str, Any]]
    """Extra configuration for the model."""


FallbackModelType = FallbackModel | str

FallbackType = Literal["unknown", "fallback", "system_default"]
FallbackCause = Literal["unknown", "timeout", "provider_error", "quota_exceeded"]
_FALLBACK_TYPES = frozenset(("unknown", "fallback", "system_default"))
_FALLBACK_CAUSES = frozenset(("unknown", "timeout", "provider_error", "quota_exceeded"))

_FALLBACK_DOCS_URL = "https://docs.livekit.io/agents/logic/fallback-strategies/#inference"


class FallbackActivatedEvent(BaseModel):
    """A fallback model produced content-bearing synthesis output."""

    session_id: str
    fallback_type: FallbackType
    provider: str
    model: str
    voice: str
    cause: FallbackCause


def _normalize_fallback_type(fallback_type: object) -> FallbackType:
    if not isinstance(fallback_type, str):
        raise ValueError("fallback_type must be a string")
    if fallback_type in _FALLBACK_TYPES:
        return cast(FallbackType, fallback_type)
    return "unknown"


def _normalize_fallback_cause(
    cause: object,
) -> FallbackCause:
    if not isinstance(cause, str):
        raise ValueError("cause must be a string")
    if cause in _FALLBACK_CAUSES:
        return cast(FallbackCause, cause)
    return "unknown"


def _log_fallback_activated(event: FallbackActivatedEvent) -> None:
    extra = {
        "session_id": event.session_id,
        "provider": event.provider,
        "model": event.model,
        "voice": event.voice,
        "cause": event.cause,
    }
    if event.fallback_type == "system_default":
        logger.warning(
            "LiveKit Inference TTS: the primary model failed, so a system default voice is "
            "serving this turn (%s, cause: %s). To choose your own fallback models, see %s",
            event.model,
            event.cause,
            _FALLBACK_DOCS_URL,
            extra=extra,
        )
    else:
        logger.info(
            "LiveKit Inference TTS: fallback model %s is serving this turn (cause: %s).",
            event.model,
            event.cause,
            extra=extra,
        )


def _has_aligned_transcript(model: str, extra_kwargs: dict[str, Any]) -> bool:
    provider = model.split("/")[0]
    if provider == "cartesia":
        return bool(extra_kwargs.get("add_timestamps"))
    if provider == "inworld":
        return extra_kwargs.get("timestamp_type") in ("WORD", "CHARACTER")
    if provider == "assemblyai":
        # Word timings are on by default on the service (word_boundaries=true),
        # and the gateway forwards them as an aligned transcript, so this is
        # opt-out rather than opt-in: only an explicit False turns them off.
        return extra_kwargs.get("word_timestamps", True) is not False
    return False


def _normalize_fallback(
    fallback: list[FallbackModelType] | FallbackModelType,
) -> list[FallbackModel]:
    def _make_fallback(model: FallbackModelType) -> FallbackModel:
        if isinstance(model, str):
            model_name, voice = _parse_model_string(model)
            return FallbackModel(model=model_name, voice=voice if voice else "")
        return model

    if isinstance(fallback, list):
        return [_make_fallback(m) for m in fallback]

    return [_make_fallback(fallback)]


class CartesiaOptions(TypedDict, total=False):
    emotion: str
    speed: Literal["slow", "normal", "fast"] | float
    volume: float
    duration: float
    max_buffer_delay_ms: int
    add_timestamps: bool
    add_phoneme_timestamps: bool
    use_normalized_timestamps: bool


class DeepgramOptions(TypedDict, total=False):
    mip_opt_out: bool  # always True for LiveKit Inference; the passed value is ignored


class RimeCustomLexiconEntry(TypedDict):
    """A Rime Coda pronunciation override, matched as a whole word or phrase, ignoring case.

    See https://docs.rime.ai/platform/phoneme-control for the format.
    """

    spelling: str
    """The word or phrase as Coda reads it, e.g. ``Doctor`` rather than ``Dr.``."""
    pronunciation: str
    """X-SAMPA phonemes separated by spaces, e.g. ``h E . " l oU``."""


class RimeOptions(TypedDict, total=False):
    """Rime-specific WebSocket JSON query parameters.
    See: https://docs.rime.ai/api-reference/endpoint/websockets-json
    """

    speed_alpha: float  # default 1.0, <1 = faster, >1 = slower
    pause_between_brackets: bool  # default False
    phonemize_between_brackets: bool  # default False
    inline_speed_alpha: str  # comma-separated speed factors for [bracketed] words
    no_text_normalization: bool  # default False
    custom_lexicon: list[RimeCustomLexiconEntry]  # coda only, up to 500 entries


class InworldOptions(TypedDict, total=False):
    speaking_rate: float  # range >0.5, <=1.5
    temperature: float  # range 0-2
    # inworld-tts-2 only; temperature is ignored on that model, use this to steer variation
    delivery_mode: Literal["DELIVERY_MODE_UNSPECIFIED", "STABLE", "BALANCED", "CREATIVE"]
    timestamp_type: Literal["TIMESTAMP_TYPE_UNSPECIFIED", "WORD", "CHARACTER"]
    apply_text_normalization: Literal["APPLY_TEXT_NORMALIZATION_UNSPECIFIED", "ON", "OFF"]


class XaiOptions(TypedDict, total=False):
    bit_rate: Literal[32000, 64000, 96000, 128000, 192000]
    speed: float  # speaking-rate multiplier, default 1.0
    optimize_streaming_latency: Literal[0, 1, 2]  # latency optimization level, default 0


class FishAudioOptions(TypedDict, total=False):
    """See https://docs.fish.audio/api-reference/endpoint/websocket/tts-live"""

    speed: float  # prosody speaking-rate multiplier, 1.0 is natural
    volume: float  # prosody loudness adjustment in dB, 0 is natural
    normalize_loudness: bool  # consistent output loudness; S2-Pro family only
    temperature: float  # range 0-1, higher is more varied/expressive
    top_p: float  # nucleus sampling probability mass, range 0-1
    normalize: bool  # normalize numbers/dates/abbreviations before synthesis
    latency: Literal["normal", "balanced", "low"]  # streaming latency mode
    chunk_length: int  # characters buffered before auto-synthesis, range 100-300
    max_new_tokens: int  # max audio tokens per text chunk, default 1024
    min_chunk_length: int  # min characters before splitting a new chunk, range 0-100
    condition_on_previous_chunks: bool  # use prior audio as context for consistency
    early_stop_threshold: float  # early-stopping threshold for batching, range 0-1


class AssemblyaiOptions(TypedDict, total=False):
    """AssemblyAI TTS options passed through to LiveKit Inference."""

    word_timestamps: bool  # default True; word timings are forwarded as an aligned transcript


class GoogleOptions(TypedDict, total=False):
    """See https://ai.google.dev/gemini-api/docs/speech-generation#controllable"""

    style: str  # natural-language delivery direction, e.g. "calm and warm"; up to 1000 chars


TTSEncoding = Literal["pcm_s16le"]

DEFAULT_ENCODING: TTSEncoding = "pcm_s16le"
DEFAULT_SAMPLE_RATE: int = 24000


@dataclass
class _TTSOptions:
    model: TTSModels | str
    voice: NotGivenOr[str]
    language: NotGivenOr[LanguageCode]
    encoding: TTSEncoding
    sample_rate: int
    base_url: str
    api_key: str
    api_secret: str
    extra_kwargs: dict[str, Any]
    fallback: NotGivenOr[list[FallbackModel]]
    disable_system_default_fallback: bool
    conn_options: NotGivenOr[APIConnectOptions]
    region_restriction: RegionRestriction | None = None


def _build_session_create_payload(opts: _TTSOptions) -> dict[str, Any]:
    params: dict[str, Any] = {
        "type": "session.create",
        "sample_rate": str(opts.sample_rate),
        "encoding": opts.encoding,
        "extra": opts.extra_kwargs,
    }

    if opts.voice:
        params["voice"] = opts.voice
    if opts.model:
        params["model"] = opts.model
    if opts.language:
        params["language"] = opts.language

    if opts.fallback or opts.disable_system_default_fallback:
        models = (
            [
                {
                    "model": fallback.get("model"),
                    "voice": fallback.get("voice"),
                    "extra": fallback.get("extra_kwargs", {}),
                }
                for fallback in opts.fallback
            ]
            if is_given(opts.fallback)
            else []
        )
        params["fallback"] = {"models": models}
        if opts.disable_system_default_fallback:
            params["fallback"]["disable_system_default_fallback"] = True

    if opts.conn_options:
        params["connection"] = {
            "timeout": opts.conn_options.timeout,
            "retries": opts.conn_options.max_retry,
        }
    params["handoff_protocol"] = 1

    return params


@dataclass(eq=False)
class _TTSConnection:
    ws: aiohttp.ClientWebSocketResponse
    session_id: str | None
    # One reader owns the socket, so a gateway frame reaches the client even
    # while the connection sits idle in the pool.
    inbox: asyncio.Queue[aiohttp.WSMessage] = field(default_factory=asyncio.Queue)
    reader: asyncio.Task[None] | None = None
    in_use: bool = False
    handoff_id: str | None = None
    retired: bool = False

    async def receive(self, timeout: float) -> aiohttp.WSMessage:
        return await asyncio.wait_for(self.inbox.get(), timeout)


class TTS(tts.TTS[Literal["fallback_activated"]]):
    @overload
    def __init__(
        self,
        model: CartesiaModels,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[TTSEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[CartesiaOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        disable_system_default_fallback: bool = False,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ) -> None:
        pass

    @overload
    def __init__(
        self,
        model: DeepgramModels,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[TTSEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[DeepgramOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        disable_system_default_fallback: bool = False,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ) -> None:
        pass

    @overload
    def __init__(
        self,
        model: RimeModels,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[TTSEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[RimeOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        disable_system_default_fallback: bool = False,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ) -> None:
        pass

    @overload
    def __init__(
        self,
        model: InworldModels,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[TTSEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[InworldOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        disable_system_default_fallback: bool = False,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ) -> None:
        pass

    @overload
    def __init__(
        self,
        model: XaiModels,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[TTSEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[XaiOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        disable_system_default_fallback: bool = False,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ) -> None:
        pass

    @overload
    def __init__(
        self,
        model: FishAudioModels,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[TTSEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[FishAudioOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        disable_system_default_fallback: bool = False,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ) -> None:
        pass

    @overload
    def __init__(
        self,
        model: AssemblyAIModels,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[TTSEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[AssemblyaiOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        disable_system_default_fallback: bool = False,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ) -> None:
        pass

    @overload
    def __init__(
        self,
        model: GoogleModels,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[TTSEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[GoogleOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        disable_system_default_fallback: bool = False,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ) -> None:
        pass

    @overload
    def __init__(
        self,
        model: str,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[TTSEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        disable_system_default_fallback: bool = False,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ) -> None:
        pass

    def __init__(
        self,
        model: TTSModels | str,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[TTSEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[
            dict[str, Any]
            | CartesiaOptions
            | DeepgramOptions
            | RimeOptions
            | InworldOptions
            | XaiOptions
            | FishAudioOptions
            | AssemblyaiOptions
            | GoogleOptions
        ] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        disable_system_default_fallback: bool = False,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ) -> None:
        """Livekit Cloud Inference TTS

        Args:
            model (TTSModels | str): TTS model to use, in "provider/model[:voice]" format
            voice (str, optional): Voice to use, use a default one if not provided
            language (str, optional): Language of the TTS model.
            encoding (TTSEncoding, optional): Encoding of the TTS model.
            sample_rate (int, optional): Sample rate of the TTS model.
            base_url (str, optional): LIVEKIT_URL, if not provided, read from environment variable.
            api_key (str, optional): LIVEKIT_API_KEY, if not provided, read from environment variable.
            api_secret (str, optional): LIVEKIT_API_SECRET, if not provided, read from environment variable.
            http_session (aiohttp.ClientSession, optional): HTTP session to use.
            extra_kwargs (dict, optional): Extra kwargs to pass to the TTS model.
            fallback (FallbackModelType | list[FallbackModelType], optional): Fallback models that
                LiveKit Inference tries in order if the primary model fails. Pass a single entry
                or a list. Each entry is a "provider/model[:voice]" string or a FallbackModel.
            region_restrictions: Region whose provider endpoints may serve this model, such as
                ``"eu"``. It also covers fallback models. A request that no endpoint there
                can serve fails. See :data:`RegionRestriction`.
            disable_system_default_fallback (bool, optional): Opt out of LiveKit Inference's
                system-default fallback models. Models in ``fallback`` still apply.
            conn_options (APIConnectOptions, optional): Connection options for request attempts.
        """
        sample_rate = sample_rate if is_given(sample_rate) else DEFAULT_SAMPLE_RATE

        # Parse voice from model string if provided: "provider/model:voice"
        if isinstance(model, str):
            parsed_model, parsed_voice = _parse_model_string(model)
            model = parsed_model
            if parsed_voice is not None and not is_given(voice):
                voice = parsed_voice

        resolved_extra_kwargs = dict(extra_kwargs) if is_given(extra_kwargs) else {}
        super().__init__(
            capabilities=tts.TTSCapabilities(
                streaming=True,
                aligned_transcript=_has_aligned_transcript(model, resolved_extra_kwargs),
            ),
            sample_rate=sample_rate,
            num_channels=1,
        )

        region_restriction = _resolve_region_restrictions(region_restrictions)
        lk_base_url = (
            base_url if is_given(base_url) else get_default_inference_url(region_restriction)
        )

        lk_api_key = (
            api_key
            if is_given(api_key)
            else os.getenv("LIVEKIT_INFERENCE_API_KEY", os.getenv("LIVEKIT_API_KEY", ""))
        )
        if not lk_api_key and token_mode_token() is None:
            raise ValueError(
                "api_key is required, either as argument or set LIVEKIT_API_KEY environmental variable"
            )

        lk_api_secret = (
            api_secret
            if is_given(api_secret)
            else os.getenv("LIVEKIT_INFERENCE_API_SECRET", os.getenv("LIVEKIT_API_SECRET", ""))
        )
        if not lk_api_secret and token_mode_token() is None:
            raise ValueError(
                "api_secret is required, either as argument or set LIVEKIT_API_SECRET environmental variable"
            )

        fallback_models: NotGivenOr[list[FallbackModel]] = NOT_GIVEN
        if is_given(fallback):
            fallback_models = _normalize_fallback(fallback)

        self._opts = _TTSOptions(
            model=model,
            voice=voice,
            language=LanguageCode(language) if isinstance(language, str) else language,
            encoding=encoding if is_given(encoding) else DEFAULT_ENCODING,
            sample_rate=sample_rate,
            base_url=lk_base_url,
            api_key=lk_api_key,
            api_secret=lk_api_secret,
            extra_kwargs=resolved_extra_kwargs,
            fallback=fallback_models,
            region_restriction=region_restriction,
            disable_system_default_fallback=disable_system_default_fallback,
            conn_options=conn_options if is_given(conn_options) else DEFAULT_API_CONNECT_OPTIONS,
        )
        self._session = http_session
        self._pool = utils.ConnectionPool[_TTSConnection](
            connect_cb=self._connect_ws,
            close_cb=self._close_ws,
            max_session_duration=300,
            mark_refreshed_on_get=True,
        )
        self._streams = weakref.WeakSet[SynthesizeStream]()

    class Markup(tts.TTS.Markup):
        def __init__(self, gateway_tts: TTS) -> None:
            super().__init__(gateway_tts)
            self._gateway_tts = gateway_tts

        def _provider_key(self) -> str:
            model = self._gateway_tts._opts.model
            provider = model.split("/")[0]
            if provider == "inworld" and "tts-2" in model and "flash" not in model:
                return "inworld"
            elif provider == "inworld":
                # older models don't support markup, and tts-2-flash ignores steering tags
                return ""
            elif provider == "cartesia" and model in _CARTESIA_NO_MARKUP_MODELS:
                return ""
            elif provider == "fishaudio" and "drama" in model:
                return "fishaudio_drama"  # free-form direction instead of fixed emotions
            elif provider == "google":
                # the delivery marker rides each transcript's extra.style (_gemini_packets)
                return "gemini" if model in _GEMINI_STYLE_MODELS else ""
            return provider

        # llm_instructions / normalize / convert are inherited from the base Markup,
        # keyed on _provider_key() above.

    @classmethod
    def from_model_string(cls, model: str) -> TTS:
        """Create a TTS instance from a model string

        Args:
            model (str): TTS model to use, in "provider/model[:voice_id]" format

        Returns:
            TTS: TTS instance
        """
        model, voice = _parse_model_string(model)
        return cls(model=model, voice=voice if voice else NOT_GIVEN)

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "livekit"

    async def _connect_ws(self, timeout: float) -> _TTSConnection:
        session = self._ensure_session()
        base_url = self._opts.base_url
        if base_url.startswith(("http://", "https://")):
            base_url = base_url.replace("http", "ws", 1)

        headers = {
            **get_inference_headers(region_restriction=self._opts.region_restriction),
            "Authorization": f"Bearer {create_access_token(self._opts.api_key, self._opts.api_secret)}",
        }
        session_id = headers.get(HEADER_SESSION_ID)
        ws = None
        try:
            ws = await asyncio.wait_for(
                session.ws_connect(
                    f"{base_url}/tts?{urlencode({'model': self._opts.model})}", headers=headers
                ),
                timeout,
            )
        except aiohttp.ClientResponseError as e:
            raise create_api_error_from_response(e) from e
        except asyncio.TimeoutError as e:
            raise APITimeoutError("LiveKit Inference TTS connection timed out.") from e
        except aiohttp.ClientConnectorError as e:
            raise APIConnectionError("failed to connect to LiveKit Inference TTS") from e

        params = _build_session_create_payload(self._opts)

        try:
            payload = json.dumps(params)
            await ws.send_str(payload)
        except Exception as e:
            await ws.close()
            raise APIConnectionError(
                "failed to send session.create message to LiveKit Inference TTS"
            ) from e

        connection = _TTSConnection(ws=ws, session_id=session_id)
        connection.reader = asyncio.create_task(self._read_ws(connection))
        return connection

    async def _close_ws(self, connection: _TTSConnection) -> None:
        if connection.reader is not None:
            connection.reader.cancel()
        await connection.ws.close()

    async def _read_ws(self, connection: _TTSConnection) -> None:
        while True:
            msg = await connection.ws.receive()
            if msg.type == aiohttp.WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                except ValueError:
                    data = {}
                if data.get("type") == "session.handoff.request":
                    # the gateway is draining: finish any turn here, then leave
                    connection.handoff_id = str(data.get("handoff_id", ""))
                    if not connection.in_use:
                        await self._retire(connection)
                    continue
                if data.get("type") == "error" and not connection.in_use:
                    # an error with no turn in flight belongs to no stream: drop the
                    # connection rather than fail the next turn that reuses it
                    self._pool.remove(connection)
                    return
            connection.inbox.put_nowait(msg)
            if msg.type in (
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.CLOSING,
                aiohttp.WSMsgType.ERROR,
            ):
                if not connection.in_use:
                    self._pool.remove(connection)
                return

    async def _retire(self, connection: _TTSConnection) -> None:
        """Leave a draining gateway: acknowledge, close, and open the next connection elsewhere."""
        if connection.retired:
            return
        connection.retired = True
        self._pool.remove(connection)
        try:
            await connection.ws.send_str(
                json.dumps(
                    {"type": "session.handoff.complete", "handoff_id": connection.handoff_id}
                )
            )
        except Exception:
            pass
        await connection.ws.close()
        self._pool.prewarm()

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()

        return self._session

    def prewarm(self) -> None:
        self._pool.prewarm()

    def update_options(
        self,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        model: NotGivenOr[TTSModels | str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> None:
        """
        Args:
            voice (str, optional): Voice.
            model (TTSModels | str, optional): TTS model to use.
            language (str, optional): Language code for the TTS model.
            extra_kwargs (dict, optional): Extra kwargs to pass to the TTS model.
        """
        if is_given(model):
            parsed_model, parsed_voice = _parse_model_string(model)
            self._opts.model = parsed_model
            if parsed_voice is not None:
                if is_given(voice):
                    logger.warning(
                        "ignoring model voice suffix because an explicit voice was provided"
                    )
                else:
                    voice = parsed_voice
        if is_given(voice):
            self._opts.voice = voice
        if is_given(language):
            self._opts.language = LanguageCode(language)
        if is_given(extra_kwargs):
            self._opts.extra_kwargs.update(extra_kwargs)

        self._capabilities.aligned_transcript = _has_aligned_transcript(
            self._opts.model, self._opts.extra_kwargs
        )

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        return self._synthesize_with_stream(text, conn_options=conn_options)

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> SynthesizeStream:
        stream = SynthesizeStream(tts=self, conn_options=conn_options)
        self._streams.add(stream)
        return stream

    async def aclose(self) -> None:
        for stream in list(self._streams):
            await stream.aclose()

        self._streams.clear()
        await self._pool.aclose()


# a no-break space between two non-space characters joins them into one word, as in the
# amount "1\u202f234,56\u00a0€"
_INNER_NO_BREAK_SPACES = re.compile(r"(?<=\S)[\u00a0\u2007\u202f]+(?=\S)")


def _split_plain_words(text: str) -> list[tuple[str, int, int]]:
    """Split text like the basic word tokenizer, keeping no-break spaces inside a word."""
    # mask them with a same-length placeholder so offsets still index the original text
    masked = _INNER_NO_BREAK_SPACES.sub(lambda m: "_" * len(m.group()), text)
    return [
        (text[start:end], start, end)
        for _, start, end in split_words(masked, ignore_punctuation=False, split_cjk_clauses=True)
    ]


def _gemini_packets(text: str, extra: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Split a sentence at each ``expression`` marker into (transcript, extra) pairs.

    Gemini reads aloud any text it is given, so the marker leaves the words and becomes
    that span's ``extra.style``, joined after the configured ``style``. Every pair names
    ``style``, empty included: the gateway keeps the last style it was sent, so a span
    without a marker would otherwise inherit the one before it.
    """
    base = str(extra.get("style") or "")
    bounds = [0, *(m.start() for m in _GEMINI_EXPRESSION_MARKER_RE.finditer(text)), len(text)]
    packets: list[tuple[str, dict[str, Any]]] = []
    for a, b in zip(bounds, bounds[1:], strict=False):
        words, markers = split_expr_markup(text[a:b])
        if not (words := words.strip()):
            continue
        marker = next((t["value"] for t in markers if t["type"] == "expression"), "")
        style = ", ".join(p for p in (base, marker) if p)
        if len(style) > _GEMINI_MAX_STYLE_CHARS:
            style = base
        packets.append((words, {**extra, "style": style}))
    return packets


class SynthesizeStream(tts.SynthesizeStream):
    """Streamed API using websockets"""

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions):
        super().__init__(tts=tts, conn_options=conn_options)
        self._tts: TTS = tts

        self._opts = replace(tts._opts)
        # Snapshot whether expressive is active now, while the framework holds it
        # fixed for this synthesis (set synchronously before stream()). Reading it
        # lazily in _run would race with the next turn/session mutating the shared
        # TTS instance.
        self._expressive = tts._expressive
        # alignment arrives finer-grained than a cue, so drop_bracket_cues parks the tail
        # of an unclosed span here between messages
        self._held_tokens: list[TimedString] = []
        # lower for the model this stream sends, not whatever update_options picks
        # mid-utterance (fishaudio s2.1-pro and drama-3 lower differently)
        self._markup_key = tts.markup._provider_key()

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        request_id = ""

        from .. import tokenize
        from ..tts._provider_format import convert_markup, normalize_markup, sentence_tokenizer

        provider = self._opts.model.split("/")[0]
        text_stream: tokenize.WordStream | tokenize.SentenceStream
        if provider == "gradium" and not self._expressive:
            text_stream = tokenize.BufferedWordStream(
                tokenizer=_split_plain_words, min_token_len=1, min_ctx_len=1
            )
        else:
            text_stream = sentence_tokenizer(provider, expressive=self._expressive).stream()
        input_sent_event = asyncio.Event()

        async def _input_task() -> None:
            async for data in self._input_ch:
                if isinstance(data, self._FlushSentinel):
                    text_stream.flush()
                    continue
                text_stream.push_text(normalize_markup(self._markup_key, data))

            text_stream.end_input()

        async def _send_text_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            base_pkt: dict[str, Any] = {}
            base_pkt["type"] = "input_transcript"
            async for ev in text_stream:
                # Re-normalize the emitted text: tags split across input chunks
                # aren't caught by the per-chunk normalize in _input_task
                normalized = normalize_markup(self._markup_key, ev.token)
                converted = convert_markup(self._markup_key, normalized)
                extra = self._opts.extra_kwargs if self._opts.extra_kwargs else {}
                packets = (
                    _gemini_packets(converted, extra)
                    if self._markup_key == "gemini"
                    else [(converted, extra)]
                )
                for transcript, packet_extra in packets:
                    token_pkt = base_pkt.copy()
                    token_pkt["transcript"] = transcript + " "
                    generation_config: dict[str, Any] = {}
                    if self._opts.voice:
                        generation_config["voice"] = self._opts.voice
                    if self._opts.model:
                        generation_config["model"] = self._opts.model
                    if self._opts.language:
                        generation_config["language"] = self._opts.language
                    token_pkt["generation_config"] = generation_config
                    token_pkt["extra"] = packet_extra
                    self._mark_started()
                    payload = json.dumps(token_pkt)
                    await ws.send_str(payload)
                    input_sent_event.set()

            end_pkt = {
                "type": "session.flush",
            }
            flush_payload = json.dumps(end_pkt)
            await ws.send_str(flush_payload)
            # needed in case empty input is sent
            input_sent_event.set()

        async def _recv_task(connection: _TTSConnection) -> None:
            current_session_id: str | None = None
            await input_sent_event.wait()

            while True:
                msg = await connection.receive(timeout=self._conn_options.timeout)
                if msg.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    raise APIStatusError(
                        "Gateway connection closed unexpectedly", request_id=request_id
                    )

                if msg.type == aiohttp.WSMsgType.ERROR:
                    raise APIConnectionError("Gateway connection lost") from (
                        msg.data if isinstance(msg.data, BaseException) else None
                    )

                if msg.type != aiohttp.WSMsgType.TEXT:
                    logger.debug(
                        "ignored an unexpected LiveKit TTS message",
                        extra={"message_type": msg.type},
                    )
                    continue

                data: dict[str, Any] = json.loads(msg.data)
                session_id = data.get("session_id")
                if current_session_id is None and session_id is not None:
                    current_session_id = session_id
                    output_emitter.start_segment(segment_id=session_id)

                msg_type = data.get("type")
                if msg_type == "session.created":
                    pass
                elif msg_type == "fallback_activated":
                    try:
                        event = FallbackActivatedEvent(
                            session_id=data.get("session_id"),
                            fallback_type=_normalize_fallback_type(data.get("fallback_type")),
                            provider=data.get("provider"),
                            model=data.get("model"),
                            voice=data.get("voice"),
                            cause=_normalize_fallback_cause(data.get("cause")),
                        )
                    except (ValidationError, ValueError) as e:
                        logger.warning(
                            "ignoring invalid fallback activation notice",
                            extra={
                                "session_id": data.get("session_id"),
                                ATTR_LK_ERROR: str(e),
                            },
                        )
                        continue
                    _log_fallback_activated(event)
                    self._tts.emit(
                        "fallback_activated",
                        event,
                    )
                elif msg_type == "output_audio":
                    b64data = base64.b64decode(data["audio"])
                    output_emitter.push(b64data)
                elif msg_type == "output_alignment":
                    aligned: list[TimedString] = []
                    if words := data.get("words"):
                        aligned = [
                            TimedString(
                                f"{w['word']} " if provider == "cartesia" else w["word"],
                                start_time=w["start"],
                                end_time=w["end"],
                            )
                            for w in words
                        ]
                    elif chars := data.get("chars"):
                        aligned = [
                            TimedString(c["char"], start_time=c["start"], end_time=c["end"])
                            for c in chars
                        ]
                    if aligned:
                        # the provider aligned the *converted* text, so under expressive it
                        # carries native cues that were never spoken
                        output_emitter.push_timed_transcript(
                            drop_bracket_cues(aligned, self._held_tokens)
                            if self._expressive
                            else aligned
                        )
                elif msg_type == "done":
                    if self._held_tokens:  # release an unclosed span, cue unresolved
                        output_emitter.push_timed_transcript(
                            drop_bracket_cues([], self._held_tokens, final=True)
                        )
                    output_emitter.end_input()
                    break
                elif msg_type == "error":
                    code = data.get("code")
                    detail = data.get("data") or data.get("message")
                    text = ": ".join(str(p) for p in (code, detail) if p) or msg.data
                    raise APIError(
                        f"LiveKit Inference TTS returned error: {text}",
                        body=data,
                        # absent means "unknown": keep the default of retrying
                        retryable=data.get("retryable") is not False,
                    )

        try:
            async with self._tts._pool.connection(timeout=self._conn_options.timeout) as connection:
                self._acquire_time = self._tts._pool.last_acquire_time
                self._connection_reused = self._tts._pool.last_connection_reused
                request_id = create_inference_request_id(connection.session_id, "tts")
                output_emitter.initialize(
                    request_id=request_id,
                    sample_rate=self._opts.sample_rate,
                    num_channels=1,
                    stream=True,
                    mime_type="audio/pcm",
                )
                ws = connection.ws
                connection.in_use = True
                tasks = [
                    asyncio.create_task(_input_task()),
                    asyncio.create_task(_send_text_task(ws)),
                    asyncio.create_task(_recv_task(connection)),
                ]

                try:
                    await asyncio.gather(*tasks)
                finally:
                    connection.in_use = False
                    input_sent_event.set()
                    await text_stream.aclose()
                    await utils.aio.gracefully_cancel(*tasks)
                if connection.handoff_id is not None:
                    await self._tts._retire(connection)
                elif not connection.inbox.empty():
                    # a frame that arrived after `done` belongs to no turn: don't hand it
                    # to the next one
                    self._tts._pool.remove(connection)

        except asyncio.TimeoutError:
            raise APITimeoutError() from None

        except aiohttp.ClientResponseError as e:
            raise create_api_error_from_response(e) from None

        except APIError:
            raise

        except Exception as e:
            raise APIConnectionError() from e
