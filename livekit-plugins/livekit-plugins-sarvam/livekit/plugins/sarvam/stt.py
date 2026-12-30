# Copyright 2025 LiveKit, Inc.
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

"""Speech-to-Text implementation for Sarvam.ai

This module provides an STT implementation that uses the Sarvam.ai API.
"""

from __future__ import annotations

import asyncio
import enum
import json
import logging
import os
import platform
import time
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Literal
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
    LanguageCode,
    __version__ as livekit_version,
    stt,
    utils,
)
from livekit.agents.telemetry.trace_types import ATTR_ERROR_TYPE, ATTR_LK_ERROR
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import AudioBuffer
from livekit.agents.utils.aio.websocket import WebSocketCloseError
from livekit.agents.utils.misc import is_given

from . import _utils
from ._utils import KEYTERMS_MODELS, merge_keyterms, validate_keyterms
from .log import logger

USER_AGENT = f"Livekit/{livekit_version} Python/{platform.python_version()}"
EOS_FALLBACK_TIMEOUT = 1.0
# Sarvam never closes the socket when input ends, so after the final flush the stream
# waits this long for a just-started utterance to surface before deciding none is open.
END_OF_INPUT_GRACE = 0.5
# How long a reconnect waits for the old connection to transcribe an open utterance.
RECONNECT_SETTLE_TIMEOUT = 2.0
# How much recent audio an idle reconnect replays, so speech Sarvam's VAD hadn't reported
# yet isn't lost with the old connection.
RECONNECT_REPLAY_S = 0.5

# Sarvam API details
SARVAM_STT_BASE_URL = "https://api.sarvam.ai/speech-to-text"
SARVAM_STT_STREAMING_URL = "wss://api.sarvam.ai/speech-to-text/ws"
SARVAM_STT_TRANSLATE_BASE_URL = "https://api.sarvam.ai/speech-to-text-translate"
SARVAM_STT_TRANSLATE_STREAMING_URL = "wss://api.sarvam.ai/speech-to-text-translate/ws"

# Models
SarvamSTTModels = Literal["saaras:v3", "saaras:v4"]
SarvamSTTModes = Literal["transcribe", "translate", "verbatim", "translit", "codemix"]
_SUNSET_STT_MODELS = frozenset({"saarika:v2.5", "saaras:v2.5"})


def _warn_if_sunset_stt_model(model: str) -> None:
    if model in _SUNSET_STT_MODELS:
        logger.warning(
            "Sarvam STT model has been retired; use saaras:v3 or saaras:v4", extra={"model": model}
        )


# Valid mode values (single source of truth)
ALLOWED_MODES: set[str] = {"transcribe", "translate", "verbatim", "translit", "codemix"}


class SpeechToTextLanguage(str, Enum):
    """Languages supported for STT."""

    UNKNOWN = "unknown"
    HI_IN = "hi-IN"
    BN_IN = "bn-IN"
    KN_IN = "kn-IN"
    ML_IN = "ml-IN"
    MR_IN = "mr-IN"
    OD_IN = "od-IN"
    PA_IN = "pa-IN"
    TA_IN = "ta-IN"
    TE_IN = "te-IN"
    EN_IN = "en-IN"
    GU_IN = "gu-IN"
    ASSAMESE = "as-IN"
    URDU = "ur-IN"
    NEPALI = "ne-IN"
    KONKANI = "kok-IN"
    KASHMIRI = "ks-IN"
    SINDHI = "sd-IN"
    SANSKRIT = "sa-IN"
    SANTALI = "sat-IN"
    MANIPURI = "mni-IN"
    BODO = "brx-IN"
    MAITHILI = "mai-IN"
    DOGRI = "doi-IN"


SAARAS_V3_LANGUAGES = {lang.value for lang in SpeechToTextLanguage}


@dataclass(frozen=True)
class ModelConfig:
    """Immutable configuration for a Sarvam STT model.

    Attributes:
        supports_prompt: Whether the model accepts prompt parameter.
        supports_mode: Whether the model accepts mode parameter.
        supports_language: Whether the model accepts language parameter.
        supports_vad_params: Whether the model accepts fine-grained VAD parameters.
        default_language: Default language code (None = auto-detect).
        default_mode: Default mode (None = not applicable).
        use_translate_endpoint: Whether to use speech_to_text_translate_streaming endpoint.
        use_translate_method: Whether to use translate() method instead of transcribe().
        allowed_languages: Allowed language codes for this model (None = no validation).
    """

    supports_prompt: bool
    supports_mode: bool
    supports_language: bool
    supports_vad_params: bool
    default_language: str | None
    default_mode: str | None
    use_translate_endpoint: bool
    use_translate_method: bool
    allowed_languages: set[str] | None


MODEL_CONFIGS: dict[str, ModelConfig] = {
    "saaras:v3": ModelConfig(
        supports_prompt=False,
        supports_mode=True,
        supports_language=True,
        supports_vad_params=True,
        default_language="en-IN",
        default_mode="transcribe",
        use_translate_endpoint=False,
        use_translate_method=False,
        allowed_languages=SAARAS_V3_LANGUAGES,
    ),
    "saaras:v4": ModelConfig(
        supports_prompt=False,
        supports_mode=True,
        supports_language=True,
        supports_vad_params=True,
        default_language="en-IN",
        default_mode="transcribe",
        use_translate_endpoint=False,
        use_translate_method=False,
        allowed_languages=SAARAS_V3_LANGUAGES,
    ),
}


def _get_model_config(model: str) -> ModelConfig | None:
    return MODEL_CONFIGS.get(model)


def _validate_mode_for_model(model: str, mode: str | None) -> str:
    """Validate and resolve mode for a given model.

    Args:
        model: The Sarvam model name.
        mode: The requested mode (may be None to use default).
    Returns:
        The resolved mode string.

    Raises:
        ValueError: If mode is invalid or unsupported for the model.
    """
    model_config = _get_model_config(model)

    if model_config:
        if not model_config.supports_mode:
            default_mode = model_config.default_mode or "transcribe"
            if mode is None or mode == default_mode:
                return default_mode
            raise ValueError(f"mode is not supported for model {model}")
        # Model supports mode — validate it
        resolved = mode or model_config.default_mode or "transcribe"
        if resolved not in ALLOWED_MODES:
            raise ValueError(f"mode must be one of {', '.join(sorted(ALLOWED_MODES))}")
        return resolved

    # Unknown model — fallback
    if mode is not None:
        if mode not in ALLOWED_MODES:
            raise ValueError(f"mode must be one of {', '.join(sorted(ALLOWED_MODES))}")
        return mode
    return "transcribe"


def _validate_language_for_model(model: str, language: str | None) -> str | None:
    """Validate language code for a given model.

    Args:
        model: The Sarvam model name.
        language: The requested language code (may be None).

    Returns:
        The validated language code (or None if not provided).

    Raises:
        ValueError: If language is not supported by the model.
    """
    if language is None:
        return None

    model_config = _get_model_config(model)
    if model_config and model_config.allowed_languages is not None:
        if language not in model_config.allowed_languages:
            raise ValueError(f"language {language} is not supported for model {model}")
    return language


def _model_supports_prompt(model: str) -> bool:
    """Check whether the model supports prompt parameter."""
    model_config = _get_model_config(model)
    if model_config:
        return model_config.supports_prompt
    # Fallback for unknown models: assume saaras-family supports prompt
    return model.startswith("saaras")


def _model_supports_mode(model: str) -> bool:
    """Check whether the model supports mode parameter."""
    model_config = _get_model_config(model)
    if model_config:
        return model_config.supports_mode
    return False


def _model_supports_vad_params(model: str) -> bool:
    """Check whether the model supports fine-grained VAD parameters."""
    model_config = _get_model_config(model)
    if model_config:
        return model_config.supports_vad_params
    return False


class ConnectionState(enum.Enum):
    """WebSocket connection states."""

    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    FAILED = "failed"


@dataclass
class SarvamSTTOptions:
    """Options for the Sarvam.ai STT service.

    Args:
        language: BCP-47 language code, e.g., "hi-IN", "en-IN"
        model: The Sarvam STT model to use
        mode: Mode for saaras:v3/v4 (transcribe/translate/verbatim/translit/codemix)
        base_url: API endpoint URL (auto-determined from model if not provided)
        streaming_url: WebSocket streaming URL (auto-determined from model if not provided)
        prompt: Optional prompt for STT translate (saaras models only)
        keyterms: Terms to bias recognition toward (saaras:v4 only)
        with_timestamps: Whether REST recognition requests timestamps
    """

    language: str  # BCP-47 language code, e.g., "hi-IN", "en-IN"
    api_key: str
    model: SarvamSTTModels | str = "saaras:v4"
    mode: SarvamSTTModes | str = "transcribe"
    base_url: str | None = None
    streaming_url: str | None = None
    prompt: str | None = None  # Optional prompt for STT translate (saaras models only)
    keyterms: list[str] | None = None
    with_timestamps: bool = False
    high_vad_sensitivity: bool | None = None
    sample_rate: int = 16000
    flush_signal: bool | None = None
    input_audio_codec: str | None = None
    positive_speech_threshold: float | None = None
    negative_speech_threshold: float | None = None
    min_speech_frames: int | None = None
    first_turn_min_speech_frames: int | None = None
    negative_frames_count: int | None = None
    negative_frames_window: int | None = None
    start_speech_volume_threshold: float | None = None
    interrupt_min_speech_frames: int | None = None
    pre_speech_pad_frames: int | None = None
    num_initial_ignored_frames: int | None = None

    def __post_init__(self) -> None:
        """Set URLs based on model if not explicitly provided."""
        model_config = _get_model_config(self.model)
        if self.base_url is None or self.streaming_url is None:
            base_url, streaming_url = _get_urls_for_model(self.model)
            if self.base_url is None:
                self.base_url = base_url
            if self.streaming_url is None:
                self.streaming_url = streaming_url
        if model_config and model_config.default_language and not self.language:
            self.language = model_config.default_language
        _validate_language_for_model(self.model, self.language)
        self.mode = _validate_mode_for_model(self.model, self.mode)
        self.keyterms = validate_keyterms(self.keyterms, self.model)
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be greater than zero")


def _get_urls_for_model(model: str) -> tuple[str, str]:
    """Get base URL and streaming URL based on model type.

    Args:
        model: The Sarvam model name

    Returns:
        Tuple of (base_url, streaming_url)
    """
    model_config = _get_model_config(model)
    if model_config and model_config.use_translate_endpoint:
        return SARVAM_STT_TRANSLATE_BASE_URL, SARVAM_STT_TRANSLATE_STREAMING_URL
    return SARVAM_STT_BASE_URL, SARVAM_STT_STREAMING_URL


def _extract_confidence(
    payload: dict,
    instance_logger: logging.Logger,
) -> float:
    """Read Sarvam's ``language_probability`` from a response payload.

    Returns the value as a float when present and numeric. Falls back to
    ``1.0`` when the field is absent, ``None``, or has an unexpected type
    (defensive — the field is documented for the REST endpoint but not
    explicitly for streaming, so contract drift is logged for visibility).
    """
    value = payload.get("language_probability")
    # bool is a subclass of int — exclude explicitly so that an accidental
    # JSON `false` doesn't silently become ``confidence=0.0``.
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if value is not None:
        instance_logger.debug(
            "ignored an invalid language probability; using full confidence",
            extra={"actual_type": type(value).__name__, "lk.pii.actual_value": value},
        )
    return 1.0


def _calculate_audio_duration(
    buffer: AudioBuffer,
) -> float:  # TODO: Copied from livekit/agents/utils/audio.py, check if it can be reused
    """Calculate audio duration from buffer."""
    try:
        if isinstance(buffer, list):
            # Calculate total duration from all frames
            total_samples = sum(frame.samples_per_channel for frame in buffer)
            if buffer and total_samples > 0:
                sample_rate = buffer[0].sample_rate
                return total_samples / sample_rate
        elif hasattr(buffer, "duration"):
            return buffer.duration / 1000.0  # buffer.duration is in ms
        elif hasattr(buffer, "samples_per_channel") and hasattr(buffer, "sample_rate"):
            # Single AudioFrame
            return buffer.samples_per_channel / buffer.sample_rate
    except Exception as e:
        logger.warning("failed to calculate audio duration", exc_info=e)
    return 0.0


def _build_websocket_url(base_url: str, opts: SarvamSTTOptions) -> str:
    """Build WebSocket URL with parameters."""
    params = {
        "language-code": opts.language,
        "model": opts.model,
        "vad_signals": "true",
    }

    if opts.sample_rate:
        params["sample_rate"] = str(opts.sample_rate)
    if opts.high_vad_sensitivity is not None:
        params["high_vad_sensitivity"] = str(opts.high_vad_sensitivity).lower()
    if opts.flush_signal is not None:
        params["flush_signal"] = str(opts.flush_signal).lower()
    if _model_supports_mode(opts.model):
        params["mode"] = opts.mode
    if opts.input_audio_codec:
        params["input_audio_codec"] = opts.input_audio_codec
    if opts.keyterms:
        params["keyterms"] = json.dumps(opts.keyterms)

    if _model_supports_vad_params(opts.model):
        if opts.positive_speech_threshold is not None:
            params["positive_speech_threshold"] = str(opts.positive_speech_threshold)
        if opts.negative_speech_threshold is not None:
            params["negative_speech_threshold"] = str(opts.negative_speech_threshold)
        if opts.min_speech_frames is not None:
            params["min_speech_frames"] = str(opts.min_speech_frames)
        if opts.first_turn_min_speech_frames is not None:
            params["first_turn_min_speech_frames"] = str(opts.first_turn_min_speech_frames)
        if opts.negative_frames_count is not None:
            params["negative_frames_count"] = str(opts.negative_frames_count)
        if opts.negative_frames_window is not None:
            params["negative_frames_window"] = str(opts.negative_frames_window)
        if opts.start_speech_volume_threshold is not None:
            params["start_speech_volume_threshold"] = str(opts.start_speech_volume_threshold)
        if opts.interrupt_min_speech_frames is not None:
            params["interrupt_min_speech_frames"] = str(opts.interrupt_min_speech_frames)
        if opts.pre_speech_pad_frames is not None:
            params["pre_speech_pad_frames"] = str(opts.pre_speech_pad_frames)
        if opts.num_initial_ignored_frames is not None:
            params["num_initial_ignored_frames"] = str(opts.num_initial_ignored_frames)

    return f"{base_url}?{urlencode(params)}"


def _looks_like_error_text(value: object) -> bool:
    """Heuristic to detect server-side error hints in text payloads/reasons."""
    if not isinstance(value, str):
        return False

    lowered = value.lower()
    error_hints = (
        "error",
        "invalid",
        "failed",
        "forbidden",
        "unauthorized",
        "not found",
        "rate limit",
        "timeout",
    )
    return any(hint in lowered for hint in error_hints)


def _has_error_field(data: dict) -> bool:
    """Check whether a parsed message carries an explicit error indicator."""
    if data.get("error") is not None:
        return True
    nested = data.get("data")
    if isinstance(nested, dict):
        if nested.get("error") is not None:
            return True
        if nested.get("event_type") == "error" or nested.get("event") == "error":
            return True
    return False


class STT(stt.STT):
    """Sarvam.ai Speech-to-Text implementation.

    This class provides speech-to-text functionality using the Sarvam.ai API.
    Sarvam.ai specializes in high-quality STT for Indian languages.

    Args:
        language: BCP-47 language code, e.g., "hi-IN", "en-IN"
        model: The Sarvam STT model to use
        mode: Mode for saaras:v3/v4 (transcribe/translate/verbatim/translit/codemix)
        api_key: Sarvam.ai API key (falls back to SARVAM_API_KEY env var)
        base_url: API endpoint URL
        http_session: Optional aiohttp session to use
        prompt: Optional prompt for STT translate (saaras models only)
        keyterms: Names, places, brands or technical terms to bias recognition toward
            (saaras:v4 only). For best performance, use about 10 terms. Put a phrase such
            as "New Delhi" in one item. Sarvam accepts up to 50 terms of at most 64
            characters, within about 8 KB URL-encoded (15 full-length Devanagari terms).
            Terms the agent session adds (``stt_context_options`` and keyterm detection)
            are appended and reach open streams by reconnecting between utterances. The
            session only adds terms when ``model`` is saaras:v4, so create the STT with
            saaras:v4 rather than overriding the model per stream if you want them.
            Passing keyterms with a model other than saaras:v4 raises ``ValueError``.
        with_timestamps: Request timestamps from the REST endpoint, so
            non-streaming transcripts carry the speech's real start and end times
    """

    def __init__(
        self,
        *,
        language: str = "en-IN",
        model: SarvamSTTModels | str = "saaras:v4",
        mode: SarvamSTTModes | str = "transcribe",
        api_key: str | None = None,
        base_url: str | None = None,
        http_session: aiohttp.ClientSession | None = None,
        prompt: str | None = None,
        keyterms: list[str] | None = None,
        with_timestamps: bool = False,
        high_vad_sensitivity: bool | None = None,
        sample_rate: int = 16000,
        flush_signal: bool | None = None,
        input_audio_codec: str | None = None,
        positive_speech_threshold: float | None = None,
        negative_speech_threshold: float | None = None,
        min_speech_frames: int | None = None,
        first_turn_min_speech_frames: int | None = None,
        negative_frames_count: int | None = None,
        negative_frames_window: int | None = None,
        start_speech_volume_threshold: float | None = None,
        interrupt_min_speech_frames: int | None = None,
        pre_speech_pad_frames: int | None = None,
        num_initial_ignored_frames: int | None = None,
    ) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                # the streaming endpoint only sends final transcripts; use STTRealtime for partials
                interim_results=False,
                # chunk timestamps don't seem to work despite the docs saying they do
                aligned_transcript=False,
                # framework keyterms (session config + detection) only reach saaras:v4
                keyterms=model in KEYTERMS_MODELS,
            )
        )

        self._api_key = api_key or os.environ.get("SARVAM_API_KEY")
        if not self._api_key:
            raise ValueError(
                "Sarvam API key is required. "
                "Provide it directly or set SARVAM_API_KEY environment variable."
            )

        self._opts = SarvamSTTOptions(
            language=LanguageCode(language),
            api_key=self._api_key,
            model=model,
            mode=mode,
            base_url=base_url,
            prompt=prompt,
            keyterms=keyterms,
            with_timestamps=with_timestamps,
            high_vad_sensitivity=high_vad_sensitivity,
            sample_rate=sample_rate,
            flush_signal=flush_signal,
            input_audio_codec=input_audio_codec,
            positive_speech_threshold=positive_speech_threshold,
            negative_speech_threshold=negative_speech_threshold,
            min_speech_frames=min_speech_frames,
            first_turn_min_speech_frames=first_turn_min_speech_frames,
            negative_frames_count=negative_frames_count,
            negative_frames_window=negative_frames_window,
            start_speech_volume_threshold=start_speech_volume_threshold,
            interrupt_min_speech_frames=interrupt_min_speech_frames,
            pre_speech_pad_frames=pre_speech_pad_frames,
            num_initial_ignored_frames=num_initial_ignored_frames,
        )
        self._session = http_session
        self._logger = logger.getChild(self.__class__.__name__)
        # Strong ownership: a stream that finishes and gets garbage-collected would
        # otherwise take its still-open per-stream aiohttp.ClientSession with it.
        # Streams discard themselves in SpeechStream.aclose() once closed.
        self._streams: set[SpeechStream] = set()
        # keyterms set by the framework (session config + auto-detection), kept apart from
        # the user's own so an update from either side never drops the other
        self._session_keyterms: list[str] = []
        _warn_if_sunset_stt_model(model)

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "Sarvam"

    def _update_session_keyterms(self, keyterms: list[str]) -> None:
        if not self.capabilities.keyterms:
            super()._update_session_keyterms(keyterms)
            return
        # Sarvam takes keyterms only when a connection opens, so open streams reconnect
        # with the merged set between utterances, as the Deepgram plugin does.
        if keyterms == self._session_keyterms:
            return
        self._session_keyterms = list(keyterms)
        for stream in self._streams:
            stream._apply_session_keyterms(self._session_keyterms)

    def _keyterms_for_model(self, keyterms: list[str] | None, model: str) -> list[str] | None:
        # The constructor rejects keyterms with another model; a per-call model override
        # drops them with a warning instead, like SpeechStream.update_options does.
        if keyterms and model not in KEYTERMS_MODELS:
            self._logger.warning(
                "dropping keyterms: they are only supported by saaras:v4",
                extra={"model": model},
            )
            return None
        return validate_keyterms(keyterms, model)

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    @staticmethod
    def _single_attempt_conn_options(conn_options: APIConnectOptions) -> APIConnectOptions:
        return replace(conn_options, max_retry=0)

    async def recognize(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.SpeechEvent:
        single_attempt_conn_options = self._single_attempt_conn_options(conn_options)
        return await super().recognize(
            buffer,
            language=language,
            conn_options=single_attempt_conn_options,
        )

    def _resolve_opts(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        model: NotGivenOr[SarvamSTTModels | str] = NOT_GIVEN,
        mode: NotGivenOr[SarvamSTTModes | str] = NOT_GIVEN,
    ) -> tuple[str, str, str]:
        """Resolve language, model and mode from overrides or defaults.

        Returns:
            Tuple of (language, model, mode).

        Raises:
            ValueError: If mode is explicitly given but not supported by the model.
        """
        resolved_language = LanguageCode(language) if is_given(language) else self._opts.language
        resolved_model = model if is_given(model) else self._opts.model
        if not isinstance(resolved_language, str):
            resolved_language = self._opts.language
        if not isinstance(resolved_model, str):
            resolved_model = self._opts.model
        if is_given(model):
            _warn_if_sunset_stt_model(resolved_model)

        if is_given(mode):
            resolved_mode = str(mode)
            # Validate: caller explicitly asked for a mode — error if unsupported
            _validate_mode_for_model(resolved_model, resolved_mode)
        else:
            resolved_mode = self._opts.mode

        _validate_language_for_model(resolved_model, resolved_language)

        return resolved_language, resolved_model, resolved_mode

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        model: NotGivenOr[SarvamSTTModels | str] = NOT_GIVEN,
        mode: NotGivenOr[SarvamSTTModes | str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.SpeechEvent:
        """Recognize speech using Sarvam.ai API.

        Args:
            buffer: Audio buffer containing speech data
            language: BCP-47 language code (overrides the one set in constructor)
            model: Sarvam model to use (overrides the one set in constructor)
            conn_options: Connection options for API requests

        Returns:
            A SpeechEvent containing the transcription result

        Raises:
            APIConnectionError: On network connection errors
            APIStatusError: On API errors (non-200 status)
            APITimeoutError: On API timeout
        """
        opts_language, opts_model, opts_mode = self._resolve_opts(
            language=language,
            model=model,
            mode=mode,
        )

        wav_bytes = rtc.combine_audio_frames(buffer).to_wav_bytes()

        form_data = aiohttp.FormData()
        form_data.add_field("file", wav_bytes, filename="audio.wav", content_type="audio/wav")

        # Add model and language_code to the form data
        if opts_language:
            form_data.add_field("language_code", opts_language)
        if opts_model:
            form_data.add_field("model", str(opts_model))
        if _model_supports_mode(opts_model):
            form_data.add_field("mode", str(opts_mode))
        keyterms = merge_keyterms(
            self._keyterms_for_model(self._opts.keyterms, opts_model),
            self._session_keyterms,
            opts_model,
        )
        if keyterms:
            form_data.add_field("keyterms", json.dumps(keyterms))
        if self._opts.with_timestamps:
            form_data.add_field("with_timestamps", "true")

        if not self._api_key:
            raise ValueError("API key cannot be None")
        headers = {
            "api-subscription-key": self._api_key,
            "User-Agent": USER_AGENT,
        }

        try:
            base_url, _ = _get_urls_for_model(opts_model)
            async with self._ensure_session().post(
                url=base_url,
                data=form_data,
                headers=headers,
                timeout=aiohttp.ClientTimeout(
                    total=conn_options.timeout,
                    sock_connect=conn_options.timeout,
                ),
            ) as res:
                if res.status != 200:
                    error_text = await res.text()
                    raise APIStatusError(
                        message=f"Sarvam API Error ({res.status}): {error_text}",
                        status_code=res.status,
                        body=error_text,
                    )

                response_json = await res.json()
                self._logger.debug(
                    "Sarvam API response received", extra={"lk.pii.response_json": response_json}
                )

                transcript_text = response_json.get("transcript", "")
                request_id = response_json.get("request_id", "")
                detected_language = response_json.get("language_code")
                if not isinstance(detected_language, str):
                    detected_language = LanguageCode(opts_language or "")
                else:
                    detected_language = LanguageCode(detected_language)

                start_time = 0.0
                end_time = 0.0

                # Try to get timestamps if available
                timestamps_data = response_json.get("timestamps")
                if timestamps_data and isinstance(timestamps_data, dict):
                    words_ts_start = timestamps_data.get("start_time_seconds")
                    words_ts_end = timestamps_data.get("end_time_seconds")
                    if isinstance(words_ts_start, list) and len(words_ts_start) > 0:
                        start_time = words_ts_start[0]
                    if isinstance(words_ts_end, list) and len(words_ts_end) > 0:
                        end_time = words_ts_end[-1]

                # If start/end times are still 0, use buffer duration as an estimate for end_time
                if start_time == 0.0 and end_time == 0.0:
                    end_time = _calculate_audio_duration(buffer)

                alternatives = [
                    stt.SpeechData(
                        language=detected_language,
                        text=transcript_text,
                        start_time=start_time,
                        end_time=end_time,
                        confidence=_extract_confidence(response_json, self._logger),
                    )
                ]

                return stt.SpeechEvent(
                    type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                    request_id=request_id,
                    alternatives=alternatives,
                )

        except asyncio.TimeoutError as e:
            raise APITimeoutError("Sarvam API request timed out") from e
        except aiohttp.ClientError as e:
            raise APIConnectionError(f"Sarvam API connection error: {e}") from e
        except (APIStatusError, APIConnectionError, APITimeoutError):
            # Preserve provider-originated status/body/retry metadata.
            raise
        except Exception as e:
            raise APIConnectionError(f"Unexpected error in Sarvam STT: {e}") from e

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        model: NotGivenOr[SarvamSTTModels | str] = NOT_GIVEN,
        mode: NotGivenOr[SarvamSTTModes | str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        prompt: NotGivenOr[str] = NOT_GIVEN,
        keyterms: NotGivenOr[list[str] | None] = NOT_GIVEN,
        high_vad_sensitivity: NotGivenOr[bool] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        flush_signal: NotGivenOr[bool] = NOT_GIVEN,
        input_audio_codec: NotGivenOr[str] = NOT_GIVEN,
        positive_speech_threshold: NotGivenOr[float] = NOT_GIVEN,
        negative_speech_threshold: NotGivenOr[float] = NOT_GIVEN,
        min_speech_frames: NotGivenOr[int] = NOT_GIVEN,
        first_turn_min_speech_frames: NotGivenOr[int] = NOT_GIVEN,
        negative_frames_count: NotGivenOr[int] = NOT_GIVEN,
        negative_frames_window: NotGivenOr[int] = NOT_GIVEN,
        start_speech_volume_threshold: NotGivenOr[float] = NOT_GIVEN,
        interrupt_min_speech_frames: NotGivenOr[int] = NOT_GIVEN,
        pre_speech_pad_frames: NotGivenOr[int] = NOT_GIVEN,
        num_initial_ignored_frames: NotGivenOr[int] = NOT_GIVEN,
    ) -> SpeechStream:
        """Create a streaming transcription session.

        ``keyterms`` replaces the instance's keyterms for this stream. With a model other
        than saaras:v4 they are dropped with a warning.
        """
        opts_language, opts_model, opts_mode = self._resolve_opts(
            language=language,
            model=model,
            mode=mode,
        )

        # Handle prompt conversion from NotGiven to None
        final_prompt = prompt if isinstance(prompt, str) else self._opts.prompt
        user_keyterms = self._keyterms_for_model(
            keyterms if is_given(keyterms) else self._opts.keyterms, opts_model
        )

        opts_high_vad = (
            high_vad_sensitivity
            if is_given(high_vad_sensitivity)
            else self._opts.high_vad_sensitivity
        )
        opts_sample_rate = sample_rate if is_given(sample_rate) else self._opts.sample_rate
        opts_flush_signal = flush_signal if is_given(flush_signal) else self._opts.flush_signal
        opts_input_codec = (
            input_audio_codec if is_given(input_audio_codec) else self._opts.input_audio_codec
        )
        opts_positive_speech = (
            positive_speech_threshold
            if is_given(positive_speech_threshold)
            else self._opts.positive_speech_threshold
        )
        opts_negative_speech = (
            negative_speech_threshold
            if is_given(negative_speech_threshold)
            else self._opts.negative_speech_threshold
        )
        opts_min_speech = (
            min_speech_frames if is_given(min_speech_frames) else self._opts.min_speech_frames
        )
        opts_first_turn = (
            first_turn_min_speech_frames
            if is_given(first_turn_min_speech_frames)
            else self._opts.first_turn_min_speech_frames
        )
        opts_neg_count = (
            negative_frames_count
            if is_given(negative_frames_count)
            else self._opts.negative_frames_count
        )
        opts_neg_window = (
            negative_frames_window
            if is_given(negative_frames_window)
            else self._opts.negative_frames_window
        )
        opts_vol_threshold = (
            start_speech_volume_threshold
            if is_given(start_speech_volume_threshold)
            else self._opts.start_speech_volume_threshold
        )
        opts_interrupt = (
            interrupt_min_speech_frames
            if is_given(interrupt_min_speech_frames)
            else self._opts.interrupt_min_speech_frames
        )
        opts_pre_pad = (
            pre_speech_pad_frames
            if is_given(pre_speech_pad_frames)
            else self._opts.pre_speech_pad_frames
        )
        opts_initial_ignored = (
            num_initial_ignored_frames
            if is_given(num_initial_ignored_frames)
            else self._opts.num_initial_ignored_frames
        )
        single_attempt_conn_options = self._single_attempt_conn_options(conn_options)

        # Create options for the stream
        stream_opts = SarvamSTTOptions(
            language=opts_language,
            api_key=self._api_key if self._api_key else "",
            model=opts_model,
            mode=opts_mode,
            prompt=final_prompt,
            keyterms=merge_keyterms(user_keyterms, self._session_keyterms, opts_model),
            with_timestamps=self._opts.with_timestamps,
            high_vad_sensitivity=opts_high_vad,
            sample_rate=opts_sample_rate,
            flush_signal=opts_flush_signal,
            input_audio_codec=opts_input_codec,
            positive_speech_threshold=opts_positive_speech,
            negative_speech_threshold=opts_negative_speech,
            min_speech_frames=opts_min_speech,
            first_turn_min_speech_frames=opts_first_turn,
            negative_frames_count=opts_neg_count,
            negative_frames_window=opts_neg_window,
            start_speech_volume_threshold=opts_vol_threshold,
            interrupt_min_speech_frames=opts_interrupt,
            pre_speech_pad_frames=opts_pre_pad,
            num_initial_ignored_frames=opts_initial_ignored,
        )

        # Create a fresh session for this stream to avoid conflicts
        stream_session = aiohttp.ClientSession()

        if not self._api_key:
            raise ValueError("API key cannot be None")
        stream = SpeechStream(
            stt=self,
            opts=stream_opts,
            conn_options=single_attempt_conn_options,
            api_key=self._api_key,
            http_session=stream_session,
            user_keyterms=user_keyterms,
        )
        self._streams.add(stream)
        return stream

    async def aclose(self) -> None:
        """Close every stream this instance created.

        ``stream()`` gives each ``SpeechStream`` its own ``aiohttp.ClientSession``,
        and only ``SpeechStream.aclose()`` closes it. Streams are owned strongly
        (see ``self._streams``) so a finished, garbage-collected stream cannot
        take its open session with it; closed streams discard themselves, so the
        set never grows without bound. ``stt_streaming.py`` in this package
        already does the same.
        """
        closed = list(self._streams)
        for stream in closed:
            await stream.aclose()
        # Remove only what this call closed: a stream created concurrently (or one
        # whose aclose was cancelled mid-cleanup) stays tracked for a later close.
        self._streams.difference_update(closed)


class SpeechStream(stt.SpeechStream):
    """Sarvam.ai streaming speech-to-text implementation."""

    _CHUNK_DURATION_MS = 50

    def __init__(
        self,
        *,
        stt: STT,
        opts: SarvamSTTOptions,
        conn_options: APIConnectOptions,
        api_key: str,
        http_session: aiohttp.ClientSession,
        client_request_id: str | None = None,
        server_request_id: str | None = None,
        user_keyterms: list[str] | None = None,
    ) -> None:
        self._opts = opts
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=opts.sample_rate)
        self._api_key = api_key
        self._session = http_session
        self._speaking = False
        self._logger = logger.getChild(self.__class__.__name__)
        self._reconnect_event = asyncio.Event()

        # Connection state management
        self._connection_state = ConnectionState.DISCONNECTED
        self._connection_lock = asyncio.Lock()
        self._session_id = id(self)
        self._client_request_id = client_request_id
        self._server_request_id = server_request_id

        self._ws: aiohttp.ClientWebSocketResponse | None = None
        # loop time at which the current connection opened
        self._connected_at = 0.0
        # set when Sarvam closed the current connection at its session limit
        self._session_limit_error: WebSocketCloseError | None = None

        self._utterance_speech_start_wall: float | None = None
        self._utterance_speech_end_wall: float | None = None
        self._pending_final_data: dict[str, Any] | None = None
        self._pending_eos = False
        self._eos_fallback_task: asyncio.Task[None] | None = None
        self._eos_fallback_timeout = EOS_FALLBACK_TIMEOUT
        self._final_received_for_utterance = False
        self._eos_emitted_for_utterance = False
        # set when a transcript (or an empty one) arrives; END_OF_SPEECH doesn't count, since
        # Sarvam answers a flush with END_SPEECH first and the final just after
        self._utterance_resolved = asyncio.Event()
        # while a reconnect settles the open utterance, it emits END_OF_SPEECH itself, after
        # the flushed final
        self._settling_for_reconnect = False
        # samples short of a full chunk; kept on the stream so a reconnect doesn't drop them
        self._audio_buffer: list[Any] = []
        # samples sent on the current connection, which is Sarvam's clock for it
        self._sent_samples = 0
        # _sent_samples when an END_SPEECH no transcript has used yet arrived
        self._end_speech_sample: int | None = None
        # a transcript with no usable speech_end came before its END_SPEECH
        self._release_at_end_speech = False
        # a flush signal not written yet; the next connection sends it if this one closes first
        self._flush_unsent = False
        # PCM sent that no finished utterance covers, up to RECONNECT_REPLAY_S
        self._recent_audio = bytearray()
        # stream-timeline position of the current connection's first sample when it opened
        # with carried audio; None leaves it to the base class's anchor
        self._connection_offset: float | None = None

        # Task management for cleanup
        self._audio_task: asyncio.Task | None = None
        self._message_task: asyncio.Task | None = None
        self._audio_encoding = self._opts.input_audio_codec or "audio/wav"
        self._chunk_size = max(
            int(self._opts.sample_rate * self._CHUNK_DURATION_MS / 1000),
            1,
        )
        # set once the final flush is due, so the receiver may end without a failure
        self._drain_started = asyncio.Event()
        # set while no utterance is open, so end of input knows when it may close
        self._utterance_settled = asyncio.Event()
        self._utterance_settled.set()
        # its inverse: a drain deadline is a failure only while an utterance is open
        self._utterance_open = asyncio.Event()
        # the user's own keyterms, kept apart so session updates can be re-merged
        self._user_keyterms = user_keyterms
        # merged keyterms waiting for the open utterance to end before reconnecting
        self._pending_keyterms: NotGivenOr[list[str] | None] = NOT_GIVEN

    def _build_log_context(self) -> dict:
        """Build consistent logging context."""
        return {
            "session_id": self._session_id,
            "connection_state": self._connection_state.value,
            "model": self._opts.model,
            "mode": self._opts.mode,
            "language": self._opts.language,
            "client_request_id": self._client_request_id,
            "server_request_id": self._server_request_id,
        }

    def _maybe_set_server_request_id(self, data: dict) -> None:
        """Capture server-assigned request_id once it is available."""
        if self._server_request_id is not None:
            return

        request_id = None
        if isinstance(data, dict):
            request_id = data.get("request_id")
            if request_id is None:
                nested = data.get("data")
                if isinstance(nested, dict):
                    request_id = nested.get("request_id")
                metadata = data.get("metadata")
                if request_id is None and isinstance(metadata, dict):
                    request_id = metadata.get("request_id")

        if request_id:
            self._server_request_id = str(request_id)

    def _positive_time(self, value: object) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if value <= 0:
            return None
        # Map connection-relative timestamps onto the caller's audio timeline.
        return float(value) + self._timeline_offset()

    def _timeline_offset(self) -> float:
        if self._connection_offset is not None:
            return self._connection_offset
        return self.start_time_offset

    def _reset_utterance_state(self) -> None:
        self._cancel_eos_fallback()
        self._pending_final_data = None
        self._pending_eos = False
        self._utterance_speech_start_wall = time.time()
        self._utterance_speech_end_wall = None
        self._final_received_for_utterance = False
        self._eos_emitted_for_utterance = False
        self._utterance_resolved.clear()

    def _cancel_eos_fallback(self) -> asyncio.Task[None] | None:
        current_task = asyncio.current_task()
        fallback_task = self._eos_fallback_task
        self._eos_fallback_task = None
        if fallback_task and fallback_task is not current_task and not fallback_task.done():
            fallback_task.cancel()
            return fallback_task
        return None

    def _send_final_transcript(self, transcript_data: dict[str, Any]) -> bool:
        transcript_text = transcript_data.get("transcript", "")
        if not transcript_text:
            return False

        language = LanguageCode(transcript_data.get("language_code", ""))
        request_id = transcript_data.get("request_id") or self._server_request_id or ""
        # Streaming reports timing via speech_start/speech_end (the batch
        # `timestamps` array is not sent over the socket). When absent, end_time
        # is 0.0 and the pipeline falls back to wall-clock for EOU timing.
        speech_data = stt.SpeechData(
            language=language,
            text=transcript_text,
            start_time=self._positive_time(transcript_data.get("speech_start")) or 0.0,
            end_time=self._positive_time(transcript_data.get("speech_end")) or 0.0,
            confidence=_extract_confidence(transcript_data, self._logger),
        )
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                request_id=request_id,
                alternatives=[speech_data],
            )
        )
        return True

    def _try_commit_utterance(self) -> None:
        # Flush in order: FINAL_TRANSCRIPT first, then END_OF_SPEECH.
        if self._pending_final_data is None or self._eos_emitted_for_utterance:
            return

        committed_data = self._pending_final_data
        if self._send_final_transcript(committed_data):
            self._logger.debug("Sarvam STT utterance committed", extra=self._build_log_context())
            self._emit_end_of_speech()
            self._pending_final_data = None

    def _emit_end_of_speech(self) -> None:
        if self._eos_emitted_for_utterance:
            return

        self._cancel_eos_fallback()

        # Bare END_OF_SPEECH (no alternatives), like other plugins' EOS events.
        # speech_end_time is when Sarvam's VAD speech-end signal arrived.
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=stt.SpeechEventType.END_OF_SPEECH,
                request_id=self._server_request_id or "",
                speech_end_time=self._utterance_speech_end_wall,
            )
        )
        self._eos_emitted_for_utterance = True
        self._pending_eos = False
        if is_given(self._pending_keyterms):
            self._reconnect_with_keyterms(self._pending_keyterms)

    async def _emit_pending_eos_after_timeout(self) -> None:
        try:
            timeout = self._eos_fallback_timeout
            if timeout > 0:
                await asyncio.sleep(timeout)
            if self._pending_eos and not self._eos_emitted_for_utterance:
                self._emit_end_of_speech()
        except asyncio.CancelledError:
            raise

    async def aclose(self) -> None:
        """Close the stream and clean up resources."""
        self._logger.debug("starting stream cleanup", extra=self._build_log_context())

        async with self._connection_lock:
            self._connection_state = ConnectionState.DISCONNECTED

        await super().aclose()

        # Cancel remaining auxiliary tasks
        tasks_to_cancel = []
        if self._audio_task and not self._audio_task.done():
            tasks_to_cancel.append(self._audio_task)
        if self._message_task and not self._message_task.done():
            tasks_to_cancel.append(self._message_task)
        fallback_task = self._cancel_eos_fallback()
        if fallback_task is not None:
            tasks_to_cancel.append(fallback_task)

        if tasks_to_cancel:
            try:
                await utils.aio.cancel_and_wait(*tasks_to_cancel)
            except Exception as e:
                self._logger.warning(
                    "failed to cancel tasks", extra=self._build_log_context(), exc_info=e
                )

        # Close WebSocket
        try:
            if self._ws and not self._ws.closed:
                await self._ws.close()
                self._logger.debug("WebSocket closed", extra=self._build_log_context())
        except Exception as e:
            self._logger.warning(
                "failed to close WebSocket", extra=self._build_log_context(), exc_info=e
            )
        finally:
            self._ws = None

        # Close session last
        try:
            if self._session and not self._session.closed:
                await self._session.close()
                self._logger.debug("HTTP session closed", extra=self._build_log_context())
        except Exception as e:
            self._logger.warning(
                "failed to close session", extra=self._build_log_context(), exc_info=e
            )
        finally:
            self._client_request_id = None
            self._server_request_id = None
            # Release the STT's strong ownership only after session cleanup succeeds.
            stt = self._stt
            if self._session.closed and isinstance(stt, STT):
                stt._streams.discard(self)

    def update_options(
        self,
        *,
        language: str,
        model: str,
        prompt: str | None = None,
        mode: str | None = None,
    ) -> None:
        """Update streaming options."""
        if not language or not language.strip():
            raise ValueError("LanguageCode cannot be empty")
        if not model or not model.strip():
            raise ValueError("Model cannot be empty")
        _warn_if_sunset_stt_model(model)

        self._opts.language = LanguageCode(language)
        self._opts.model = model
        self._opts.base_url, self._opts.streaming_url = _get_urls_for_model(model)
        if self._user_keyterms and model not in KEYTERMS_MODELS:
            # Sarvam rejects the connection outright when keyterms meet another model
            self._logger.warning(
                "dropping keyterms while on a model other than saaras:v4",
                extra={**self._build_log_context(), "model": model},
            )
        # re-merge on every switch, so going back to v4 restores the current terms
        stt = self._stt
        session_keyterms = stt._session_keyterms if isinstance(stt, STT) else []
        self._opts.keyterms = self._merge_keyterms(session_keyterms)
        self._pending_keyterms = NOT_GIVEN
        if prompt is not None:
            self._opts.prompt = prompt

        # Use centralised validation
        self._opts.mode = _validate_mode_for_model(model, mode)
        _validate_language_for_model(model, self._opts.language)

        self._logger.info(
            "options updated, triggering reconnection",
            extra={**self._build_log_context(), "lk.pii.prompt": prompt},
        )
        self._reconnect_event.set()

    def _apply_session_keyterms(self, session_keyterms: list[str]) -> None:
        """Reconnect with new session keyterms, waiting for the open utterance to end."""
        merged = self._merge_keyterms(session_keyterms)
        if merged == self._opts.keyterms:
            self._pending_keyterms = NOT_GIVEN
            return
        if self._input_ch.closed:
            # input has ended; a reconnect now would only cut the stream's tail short.
            # (Not the audio task: a reconnect's settle step cancels that one too.)
            return
        if self._speaking or self._pending_eos:
            # reconnecting mid-utterance would cut it off, so wait for its end
            self._pending_keyterms = merged
            return
        self._reconnect_with_keyterms(merged)

    def _merge_keyterms(self, session_keyterms: list[str]) -> list[str] | None:
        """Merge the session keyterms into this stream's own keyterms for its current model.

        The stream's own keyterms survive model switches but are sent only to saaras:v4;
        on any other model both sets are dropped, since Sarvam rejects keyterms there.

        Args:
            session_keyterms: Keyterms set by the agent session.

        Returns:
            The keyterms to send on the next connection, or ``None`` for none.
        """
        user_keyterms = self._user_keyterms if self._opts.model in KEYTERMS_MODELS else None
        return merge_keyterms(user_keyterms, session_keyterms, self._opts.model)

    def _reconnect_with_keyterms(self, keyterms: list[str] | None) -> None:
        self._pending_keyterms = NOT_GIVEN
        self._opts.keyterms = keyterms
        self._logger.info(
            "keyterms updated, reconnecting between utterances",
            extra={**self._build_log_context(), "keyterm_count": len(keyterms or [])},
        )
        self._reconnect_event.set()

    async def _send_initial_config(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        """Send initial configuration message with prompt for saaras models."""
        try:
            config_message = {"prompt": self._opts.prompt, "type": "config"}
            await ws.send_str(json.dumps(config_message))
            self._logger.debug(
                "sent initial config for saaras model",
                extra={**self._build_log_context(), "lk.pii.prompt": self._opts.prompt},
            )
        except Exception as e:
            raise APIConnectionError(f"Failed to send initial config: {e}") from e

    async def _run(self) -> None:
        """Main streaming loop with WebSocket connection."""
        request_id = utils.shortuuid()
        self._client_request_id = request_id
        self._server_request_id = None
        try:
            # update_options() and keyterm updates end a connection to reopen it with the
            # new options, and Sarvam ends one at its 2-hour session limit; the input channel
            # carries on into the next connection
            while await self._run_connection():
                # Sarvam times each connection from zero, so re-anchor on its first audio
                self._input_ch.restart_provider_clock()
                self._carry_audio_into_next_connection()
                self._server_request_id = None
                self.start_time = time.time()
        except (aiohttp.ClientConnectorError, asyncio.TimeoutError) as e:
            async with self._connection_lock:
                self._connection_state = ConnectionState.FAILED
            raise APIConnectionError(f"Failed to connect to STT WebSocket: {e}") from e
        except (APIStatusError, APIConnectionError, APITimeoutError):
            async with self._connection_lock:
                self._connection_state = ConnectionState.FAILED
            # Preserve provider-originated status/body/retry metadata.
            raise
        except Exception as e:
            async with self._connection_lock:
                self._connection_state = ConnectionState.FAILED
            raise APIStatusError(f"STT WebSocket session failed: {e}") from e

    async def _run_connection(self) -> bool:
        """Run a single WebSocket connection attempt.

        Returns:
            ``True`` when a new connection should follow: a reconnect was requested, or
            Sarvam closed this one at its session limit.
        """
        # Check if session is still valid
        if self._session.closed:
            raise APIConnectionError("Session is closed, cannot establish WebSocket connection")

        async with self._connection_lock:
            self._connection_state = ConnectionState.CONNECTING

        # Build WebSocket URL with parameters
        if self._opts.streaming_url is None:
            raise ValueError("streaming_url cannot be None")
        ws_url = _build_websocket_url(self._opts.streaming_url, self._opts)

        # Connect to WebSocket with proper authentication
        headers = {
            "api-subscription-key": self._api_key,
            "User-Agent": USER_AGENT,
        }

        self._logger.info(
            "connecting to STT WebSocket",
            extra={**self._build_log_context(), "lk.pii.url": ws_url, "user-agent": USER_AGENT},
        )

        ws = await asyncio.wait_for(
            self._session.ws_connect(
                ws_url,
                headers=headers,
                autoping=False,
            ),
            self._conn_options.timeout,
        )

        # Store WebSocket reference for cleanup - ensure it's always cleaned up
        self._ws = ws
        self._connected_at = asyncio.get_running_loop().time()
        self._session_limit_error = None

        async with self._connection_lock:
            self._connection_state = ConnectionState.CONNECTED

        self._logger.info("WebSocket connected successfully", extra=self._build_log_context())

        # Send initial configuration message if model supports prompt
        if _model_supports_prompt(self._opts.model) and self._opts.prompt:
            await self._send_initial_config(ws)

        # Create tasks for audio processing and message handling
        self._drain_started.clear()
        reconnect_ready = asyncio.Event()

        @utils.log_exceptions(logger=logger)
        async def send_audio() -> None:
            try:
                await self._send_until_reconnect(ws, reconnect_ready)
            except (aiohttp.ClientError, ConnectionError):
                # a write can fail before the receiver has read why Sarvam closed
                if self._old_enough_for_session_limit():
                    await asyncio.wait([receiver], timeout=_utils.CLOSE_FRAME_TIMEOUT_S)
                if self._session_limit_error is None:
                    raise

        sender = asyncio.create_task(send_audio())
        receiver = asyncio.create_task(self._receive_until_settled(ws))

        tasks = [sender, receiver]
        try:
            # The sender settles an open utterance on this connection before a reconnect,
            # so the helper sees the reconnect only once that is done. Sarvam ignores
            # end-of-input and never closes the socket itself, so the receiver ends the
            # drain once the utterance open at end of input settles. final_response_timeout
            # fails an utterance still open then, and ends an idle stream cleanly.
            error: APIError | None = None
            try:
                if await self._run_connection_tasks(
                    sender,
                    receiver,
                    reconnect=reconnect_ready,
                    drain_started=self._drain_started,
                    require_completion=self._utterance_open,
                ):
                    return True
            except APIError as e:
                error = e

            if (self._speaking or self._pending_eos) and not self._eos_emitted_for_utterance:
                # the socket is closing, so close the turn rather than leave it to the
                # fallback timer that the cleanup below cancels
                self._try_commit_utterance()
                self._emit_end_of_speech()
            if self._session_limit_error is not None:
                return self._reconnect_after_session_limit(self._session_limit_error)
            if error is not None:
                raise error
        finally:
            # Clean up tasks
            all_tasks = tasks
            fallback_task = self._cancel_eos_fallback()
            if fallback_task is not None:
                all_tasks.append(fallback_task)
            await utils.aio.cancel_and_wait(*all_tasks)

            # Close WebSocket
            try:
                if ws and not ws.closed:
                    await ws.close()
            except Exception as e:
                self._logger.warning(
                    "failed to close WebSocket", extra=self._build_log_context(), exc_info=e
                )
        return False

    def _old_enough_for_session_limit(self) -> bool:
        age = asyncio.get_running_loop().time() - self._connected_at
        return age >= _utils.MIN_SESSION_LIMIT_AGE_S

    def _reconnect_after_session_limit(self, error: WebSocketCloseError) -> bool:
        """Decide what follows a connection Sarvam closed at its session limit.

        Returns:
            ``True`` to open a new connection, or ``False`` when input has ended and there
            is nothing left to send or receive.

        Raises:
            WebSocketCloseError: If the connection was too young to have reached the limit,
                or input has ended and the last utterance's final never came.
        """
        if not self._old_enough_for_session_limit():
            raise error
        # the last flush leaves the input before the audio it closes is sent, so check both
        if self._input_ch.closed and self._input_ch.empty() and not self._audio_buffer:
            # a flush cut off before it was written leaves the audio it closes without a final,
            # even if an earlier final or a late START_SPEECH means no utterance looks open
            flush_due = self._flush_unsent and bool(self._recent_audio)
            if self._utterance_open.is_set() or flush_due:
                raise error
            return False
        self._logger.info(
            "Sarvam closed the connection at its session limit, reconnecting",
            extra=self._build_log_context(),
        )
        self._mark_utterance_settled()
        # the new connection picks up any options that were waiting for a reconnect
        self._reconnect_event.clear()
        return True

    def _mark_utterance_settled(self) -> None:
        """Forget the old connection's utterance, so the next connection doesn't wait for it."""
        self._utterance_resolved.set()
        self._utterance_settled.set()
        self._utterance_open.clear()
        self._speaking = False

    async def _send_until_reconnect(
        self, ws: aiohttp.ClientWebSocketResponse, reconnect_ready: asyncio.Event
    ) -> None:
        """Send audio until input ends, or settle the open utterance for a reconnect.

        A reconnect request while audio is still flowing settles the open utterance on
        this connection, then sets ``reconnect_ready``. Once input has ended, an
        update_options() doesn't reconnect: the old connection finishes what it has,
        and a new one would only replay it.
        """
        self._audio_task = asyncio.create_task(self._process_audio(ws))
        reconnect_task = asyncio.create_task(self._reconnect_event.wait())
        try:
            await asyncio.wait(
                [self._audio_task, reconnect_task], return_when=asyncio.FIRST_COMPLETED
            )
            if self._audio_task.done():
                self._audio_task.result()
                return
            self._logger.info(
                "reconnection requested, closing current connection",
                extra=self._build_log_context(),
            )
            await self._settle_utterance_for_reconnect(ws)
            # settling may queue keyterms, which the new connection picks up anyway
            self._reconnect_event.clear()
            reconnect_ready.set()
        finally:
            await utils.aio.cancel_and_wait(self._audio_task, reconnect_task)

    async def _receive_until_settled(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        """Receive until the socket closes, or input has ended and its utterance settled."""
        self._message_task = asyncio.create_task(self._receive_messages(ws))
        settled_task = asyncio.create_task(self._wait_for_input_settled())
        try:
            await asyncio.wait(
                [self._message_task, settled_task], return_when=asyncio.FIRST_COMPLETED
            )
            if self._message_task.done():
                self._message_task.result()
        finally:
            await utils.aio.cancel_and_wait(self._message_task, settled_task)

    async def _receive_messages(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        try:
            await self._process_messages(ws)
        except APIStatusError:
            # Sarvam may report an error just before it closes; only the close frame tells
            # whether that was the session limit
            if self._old_enough_for_session_limit():
                self._session_limit_error = await _utils.read_session_limit_close(
                    ws, liveness_timeout=self._conn_options.liveness_timeout
                )
            if self._session_limit_error is None:
                raise

    async def _wait_for_input_settled(self) -> None:
        await self._drain_started.wait()
        # The grace is fixed discovery time before an open utterance is waited on; only
        # the utterance the final flush closes is waited for after it.
        await asyncio.sleep(END_OF_INPUT_GRACE)
        await self._utterance_settled.wait()

    async def _settle_utterance_for_reconnect(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        """Close an open utterance on the old connection before it is replaced.

        Only the old connection can transcribe speech it has started on, so its buffered
        audio and a flush go there, and the turn ends with END_OF_SPEECH either way. That
        includes an utterance whose END_SPEECH arrived but whose final hasn't yet, even
        after the fallback timer has emitted END_OF_SPEECH. With no utterance open, unsent
        audio carries into the new connection instead.
        """
        # after the fallback's END_OF_SPEECH, the final is still due on the old connection
        final_due = self._eos_emitted_for_utterance and not self._utterance_resolved.is_set()
        if not self._speaking and not self._pending_eos and not final_due:
            return

        self._settling_for_reconnect = True
        try:
            await self._flush_open_utterance(ws)
        finally:
            self._settling_for_reconnect = False

        # settled either way, so neither a later reconnect nor end of input on the next
        # connection waits for this utterance again
        self._mark_utterance_settled()
        # the flush closed the utterance on the old connection, so nothing needs replaying
        self._recent_audio.clear()
        self._flush_unsent = False
        self._try_commit_utterance()
        self._emit_end_of_speech()

    async def _flush_open_utterance(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        """Send the old connection the rest of the utterance and wait for its final."""
        import numpy as np

        # the old connection's final is what ends this turn, not the fallback timer
        fallback_task = self._cancel_eos_fallback()
        if fallback_task is not None:
            await utils.aio.cancel_and_wait(fallback_task)
        if self._audio_task is not None:
            await utils.aio.cancel_and_wait(self._audio_task)
        try:
            if self._audio_buffer:
                tail = np.array(self._audio_buffer, dtype=np.int16).tobytes()
                self._audio_buffer.clear()
                await self._send_pcm(ws, tail)
            # a transcript from earlier in the utterance doesn't cover the flushed audio
            self._utterance_resolved.clear()
            await ws.send_str(json.dumps({"type": "flush"}))
            await asyncio.wait_for(self._utterance_resolved.wait(), RECONNECT_SETTLE_TIMEOUT)
        except (asyncio.TimeoutError, aiohttp.ClientError) as e:
            self._logger.warning(
                "open utterance was not transcribed before reconnect",
                extra=self._build_log_context(),
                exc_info=e,
            )

    def _carry_audio_into_next_connection(self) -> None:
        """Queue audio the previous connection may not have transcribed for the next one.

        That is the sent audio no finished utterance covers (speech may have started in it
        before Sarvam's VAD reported it) plus samples never sent. It continues the previous
        connection's timeline, so the new connection is anchored where it starts there
        rather than on the next frame read, which may come later or not at all.
        """
        replay_samples = len(self._recent_audio) // 2
        if replay_samples or self._audio_buffer:
            start = self._sent_samples - replay_samples
            self._connection_offset = self._timeline_offset() + start / self._opts.sample_rate
            self._audio_buffer[:0] = memoryview(bytes(self._recent_audio)).cast("h").tolist()
            self._recent_audio.clear()
        else:
            self._connection_offset = None
        self._sent_samples = 0
        self._end_speech_sample = None
        self._release_at_end_speech = False

    async def _send_pcm(self, ws: aiohttp.ClientWebSocketResponse, pcm: bytes) -> None:
        """Send 16-bit PCM samples in Sarvam's audio message and keep them for replay."""
        import base64

        await ws.send_str(
            json.dumps(
                {
                    "audio": {
                        "data": base64.b64encode(pcm).decode("utf-8"),
                        "encoding": self._audio_encoding,
                        "sample_rate": self._opts.sample_rate,
                    }
                }
            )
        )
        self._remember_sent_audio(pcm)

    def _remember_sent_audio(self, pcm: bytes) -> None:
        """Count sent PCM and keep the latest of it for replay after a reconnect."""
        self._sent_samples += len(pcm) // 2
        self._recent_audio += pcm
        excess = len(self._recent_audio) - int(RECONNECT_REPLAY_S * self._opts.sample_rate) * 2
        if excess > 0:
            del self._recent_audio[:excess]

    async def _process_audio(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        """Process audio frames and send them in chunks."""
        import numpy as np

        # Audio buffering for chunked sending
        audio_buffer = self._audio_buffer
        chunk_size = self._chunk_size  # Derived from selected sample rate
        chunks_sent = 0
        flushed = False  # whether the last message sent was a flush

        async def send_tail() -> None:
            nonlocal flushed
            if not audio_buffer:
                return
            await self._send_pcm(ws, np.array(audio_buffer, dtype=np.int16).tobytes())
            audio_buffer.clear()
            flushed = False

        self._logger.debug(
            "starting audio processing",
            extra={**self._build_log_context(), "chunk_size": chunk_size},
        )

        async def send_full_chunks() -> None:
            nonlocal chunks_sent, flushed
            while len(audio_buffer) >= chunk_size:
                chunk_bytes = np.array(audio_buffer[:chunk_size], dtype=np.int16).tobytes()
                await self._send_pcm(ws, chunk_bytes)
                chunks_sent += 1
                flushed = False

                # Remove sent data from buffer
                del audio_buffer[:chunk_size]

                # Log progress periodically
                if chunks_sent % 100 == 0:
                    self._logger.debug(
                        "sent Sarvam audio chunks",
                        extra={**self._build_log_context(), "chunk_count": chunks_sent},
                    )

        async def send_flush() -> None:
            nonlocal flushed
            await send_tail()
            await ws.send_str(json.dumps({"type": "flush"}))
            self._flush_unsent = False
            flushed = True
            # the flush closes whatever was open, so none of it needs replaying
            self._recent_audio.clear()

        try:
            # audio carried over from the previous connection goes out first
            await send_full_chunks()
            if self._flush_unsent:
                await send_flush()

            async for frame in self._input_ch:
                if isinstance(frame, rtc.AudioFrame):
                    # Convert audio frame to Int16 data
                    audio_data = frame.data.tobytes()
                    audio_array = np.frombuffer(audio_data, dtype=np.int16)
                    audio_buffer.extend(audio_array)

                    # Check if we have enough data for a chunk
                    await send_full_chunks()

                elif isinstance(frame, self._FlushSentinel):
                    if self._opts.flush_signal:
                        self._flush_unsent = True
                        await send_flush()
                    else:
                        await send_tail()

            await send_tail()
            utterance_open = self._speaking or self._pending_eos
            if utterance_open:
                # a final from earlier in the utterance doesn't cover the audio sent since,
                # so only one answering this flush settles it
                self._utterance_settled.clear()
                self._utterance_open.set()
            self._drain_started.set()
            if not flushed or utterance_open:
                # Sarvam has no end-of-stream message; a flush finalizes the open utterance
                # (with or without flush_signal), so trailing speech isn't lost.
                await ws.send_str(json.dumps({"type": "flush"}))

        finally:
            self._logger.debug(
                "finished sending Sarvam audio",
                extra={**self._build_log_context(), "chunk_count": chunks_sent},
            )

    @utils.log_exceptions(logger=logger)
    async def _process_messages(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        """Process incoming messages from the WebSocket."""
        self._logger.info(
            "starting message processing",
            extra={**self._build_log_context(), "ws_closed": ws.closed},
        )

        try:
            monitor = utils.aio.WebSocketMonitor(
                ws, liveness_timeout=self._conn_options.liveness_timeout
            )
            while True:
                try:
                    msg = await monitor.receive()
                except WebSocketCloseError as e:
                    if not _utils.is_session_limit_close(e):
                        raise
                    self._session_limit_error = e
                    break
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                        await self._handle_message(data)
                    except json.JSONDecodeError as e:
                        if _looks_like_error_text(msg.data):
                            raise APIStatusError(
                                message=(f"Sarvam STT non-JSON error message: {msg.data}"),
                                body={"raw_message": msg.data},
                            ) from e
                        self._logger.warning(
                            "invalid JSON received from WebSocket",
                            extra={
                                **self._build_log_context(),
                                "lk.pii.raw_data": msg.data,
                                ATTR_LK_ERROR: str(e),
                                ATTR_ERROR_TYPE: type(e).__name__,
                            },
                        )
                        continue  # Skip malformed message
                    except (APIStatusError, APIConnectionError):
                        # Let API errors propagate without re-wrapping
                        raise
                    except Exception as e:
                        raise APIStatusError(
                            message=f"Message processing error: {e}. Raw server message: {msg.data}",
                            body={"raw_message": msg.data},
                        ) from e

                elif msg.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    close_code = msg.data if isinstance(msg.data, int) else ws.close_code
                    close_reason = msg.extra
                    is_expected_close = close_code in (1000, 1001, None)
                    has_error_reason = _looks_like_error_text(close_reason)

                    if not is_expected_close or has_error_reason:
                        self._logger.debug(
                            "Sarvam WebSocket closed",
                            extra={
                                **self._build_log_context(),
                                "close_code": close_code,
                                "close_reason": close_reason,
                                "message_type": msg.type,
                            },
                        )
                        raise WebSocketCloseError(close_code, close_reason)

                    self._logger.debug(
                        "Sarvam WebSocket closed",
                        extra={
                            **self._build_log_context(),
                            "close_code": close_code,
                            "close_reason": close_reason,
                            "message_type": msg.type,
                        },
                    )
                    break

                else:
                    self._logger.debug(
                        "ignored an unexpected Sarvam WebSocket message",
                        extra={**self._build_log_context(), "message_type": msg.type},
                    )

        except (APIStatusError, APIConnectionError, APITimeoutError):
            # Already logged at origin — just propagate
            raise

    async def _handle_message(self, data: dict) -> None:
        """Handle different types of messages from Sarvam streaming API."""
        try:
            msg_type = data.get("type")
            self._maybe_set_server_request_id(data)
            if not msg_type:
                self._logger.warning(
                    "received message without type field",
                    extra={**self._build_log_context(), "lk.pii.data": data},
                )
                return

            if msg_type == "data":
                await self._handle_transcript_data(data)
                if not _has_error_field(data):
                    self._mark_provider_progress()
            elif msg_type in ("events", "event"):
                if _has_error_field(data):
                    await self._handle_error_message(data)
                else:
                    await self._handle_events(data)
                    if data.get("data", {}).get("signal_type") in ("START_SPEECH", "END_SPEECH"):
                        self._mark_provider_progress()
            elif msg_type in ("error", "errors"):
                await self._handle_error_message(data)
            elif _has_error_field(data):
                await self._handle_error_message(data)
            else:
                self._logger.debug(
                    "ignored an unknown Sarvam message",
                    extra={
                        **self._build_log_context(),
                        "lk.pii.data": data,
                        "message_type": msg_type,
                    },
                )

        except KeyError as e:
            self._logger.warning(
                "missing required field in message",
                extra={**self._build_log_context(), "lk.pii.data": data},
                exc_info=e,
            )
        except (APIStatusError, APIConnectionError):
            # Let API errors propagate without re-wrapping
            raise
        except Exception as e:
            raise APIStatusError(f"Message processing error: {e}") from e

    def _release_claimed_audio(self, speech_end: object) -> None:
        """Drop replay audio up to where a finished utterance ended; what follows stays."""
        if (
            not isinstance(speech_end, bool)
            and isinstance(speech_end, (int, float))
            and speech_end > 0
        ):
            boundary = int(speech_end * self._opts.sample_rate)
            # a real boundary beats waiting for END_SPEECH, which may come after more audio
            self._release_at_end_speech = False
        elif self._end_speech_sample is not None:
            # no usable speech_end (Sarvam sends 0 when it has none), so go by what had
            # been sent when END_SPEECH arrived
            boundary = self._end_speech_sample
        else:
            # nothing marks where it ended yet, so wait for END_SPEECH rather than guess
            self._release_at_end_speech = True
            return
        self._end_speech_sample = None
        self._release_up_to(boundary)

    def _release_up_to(self, boundary: int) -> None:
        """Drop replay audio before ``boundary``, a sample position on this connection."""
        start = self._sent_samples - len(self._recent_audio) // 2
        covered = boundary - start
        if covered > 0:
            del self._recent_audio[: covered * 2]

    async def _handle_transcript_data(self, data: dict) -> None:
        """Handle transcription result messages."""
        transcript_data = data.get("data", {})
        self._release_claimed_audio(transcript_data.get("speech_end"))
        transcript_text = transcript_data.get("transcript", "")
        self._maybe_set_server_request_id(transcript_data)
        # Prefer the per-message request_id from the server; fall back to the
        # session-wide server request_id captured from an earlier message.
        request_id = transcript_data.get("request_id") or self._server_request_id or ""
        # the utterance is settled once Sarvam has transcribed it, even to nothing; the
        # END_OF_SPEECH fallback can fire before that, so it doesn't count
        self._utterance_settled.set()
        self._utterance_open.clear()

        if not transcript_text:
            self._logger.debug("received empty transcript", extra=self._build_log_context())
            # a flush that turns up nothing (noise that tripped VAD) still settles the turn
            self._utterance_resolved.set()
            if self._pending_eos:
                # nothing to transcribe, so END_SPEECH needn't wait for a final
                self._emit_end_of_speech()
            return

        # Create usage event with proper metrics extraction
        metrics = transcript_data.get("metrics", {})
        # request_data = {
        #     "original_id": request_id,
        #     "processing_latency": metrics.get("processing_latency", 0.0),
        # }
        usage_event = stt.SpeechEvent(
            type=stt.SpeechEventType.RECOGNITION_USAGE,
            request_id=request_id,
            recognition_usage=stt.RecognitionUsage(
                audio_duration=metrics.get("audio_duration", 0.0),
            ),
        )
        self._event_ch.send_nowait(usage_event)

        if self._pending_eos:
            self._pending_final_data = transcript_data
            self._final_received_for_utterance = True
            self._utterance_resolved.set()
            self._try_commit_utterance()
        else:
            if self._send_final_transcript(transcript_data):
                self._final_received_for_utterance = True
                self._utterance_resolved.set()

        self._logger.debug(
            "transcript processed successfully",
            extra={
                **self._build_log_context(),
                "text_length": len(transcript_text),
                "language": self._opts.language,
            },
        )

    async def _handle_events(self, data: dict) -> None:
        """Handle VAD (Voice Activity Detection) events."""
        event_data = data.get("data", {})
        signal_type = event_data.get("signal_type")
        self._maybe_set_server_request_id(event_data)

        if not signal_type:
            self._logger.warning(
                "VAD event missing signal_type",
                extra={**self._build_log_context(), "lk.pii.event_data": event_data},
            )
            return

        self._logger.debug(
            "processing a Sarvam voice activity event",
            extra={**self._build_log_context(), "signal_type": signal_type},
        )

        if signal_type == "START_SPEECH":
            if not self._speaking:
                self._reset_utterance_state()
                self._speaking = True
                self._utterance_settled.clear()
                self._utterance_open.set()
                start_event = stt.SpeechEvent(
                    type=stt.SpeechEventType.START_OF_SPEECH,
                    request_id=self._server_request_id or "",
                    speech_start_time=self._utterance_speech_start_wall,
                )
                self._event_ch.send_nowait(start_event)
                self._logger.debug("speech started", extra=self._build_log_context())

        elif signal_type == "END_SPEECH":
            if self._release_at_end_speech:
                self._release_at_end_speech = False
                self._release_up_to(self._sent_samples)
            else:
                self._end_speech_sample = self._sent_samples
            if self._speaking:
                self._speaking = False
                # wall-clock receipt of Sarvam's VAD speech-end signal, sent as speech_end_time
                self._utterance_speech_end_wall = time.time()
                self._pending_eos = True
                self._try_commit_utterance()
                if self._settling_for_reconnect:
                    # the flushed final follows; the settle step closes the turn after it
                    pass
                elif not self._eos_emitted_for_utterance and self._pending_final_data is None:
                    if self._final_received_for_utterance:
                        self._emit_end_of_speech()
                    elif self._eos_fallback_task is None or self._eos_fallback_task.done():
                        # Give Sarvam a short grace period to deliver the
                        # final transcript so LiveKit sees FINAL before EOS.
                        self._eos_fallback_task = asyncio.create_task(
                            self._emit_pending_eos_after_timeout()
                        )
        else:
            self._logger.debug(
                "ignored an unknown Sarvam voice activity signal",
                extra={**self._build_log_context(), "signal_type": signal_type},
            )

    async def _handle_error_message(self, data: dict) -> None:
        """Handle error messages from the API."""
        error_data = data.get("data", {}) if isinstance(data.get("data"), dict) else {}
        error_code = data.get("code", error_data.get("code", "unknown"))
        raw_error_message = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        self._maybe_set_server_request_id(data)

        status_code = int(error_code) if isinstance(error_code, int) else -1
        if isinstance(error_code, str) and error_code.isdigit():
            status_code = int(error_code)

        raise APIStatusError(
            message=f"Sarvam streaming API error: {raw_error_message}",
            status_code=status_code,
            body=data,
        )
