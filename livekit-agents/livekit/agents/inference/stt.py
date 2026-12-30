from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import weakref
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, TypedDict, TypeVar, cast, overload
from urllib.parse import urlencode

import aiohttp
from typing_extensions import Required

from livekit import rtc

from .. import stt, utils, vad
from .._exceptions import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
)
from .._token_mode import token_mode_token
from ..language import LanguageCode
from ..log import logger
from ..types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
    TimedString,
)
from ..utils import is_given
from ..utils.aio.websocket import WebSocketCloseError
from ._utils import (
    HEADER_SESSION_ID,
    RegionRestriction,
    _resolve_region_restrictions,
    create_access_token,
    create_api_error_from_response,
    get_default_inference_url,
    get_inference_headers,
)

if TYPE_CHECKING:
    from ..voice.events import ConversationItemAddedEvent

FINAL_TRANSCRIPT_INACTIVITY_TIMEOUT = 3.0
HANDOFF_TIMEOUT = 10.0
_STT_CLOSE_TIMEOUT = 0.1
# how long a failed finalize write waits for the gateway's own close
_STOP_WRITE_GRACE = 0.1
_T = TypeVar("_T")

DeepgramModels = Literal[
    "deepgram/nova-3",
    "deepgram/nova-3-medical",
    "deepgram/nova-2",
    "deepgram/nova-2-medical",
    "deepgram/nova-2-conversationalai",
    "deepgram/nova-2-phonecall",
]
DeepgramFluxModels = Literal[
    "deepgram/flux-general",
    "deepgram/flux-general-en",
    "deepgram/flux-general-multi",
]
CartesiaModels = Literal[
    "cartesia/ink-whisper",
    "cartesia/ink-2",
]
AssemblyAIModels = Literal[
    "assemblyai/universal-streaming",
    "assemblyai/universal-streaming-multilingual",
    "assemblyai/u3-rt-pro",
    "assemblyai/universal-3-5-pro",
    "assemblyai/universal-3-6-pro",
    "assemblyai/assemblyai-stt-3-7-realtime-agent",
]
XaiModels = Literal[
    "xai/stt-1",
    "xai/stt-2",
]
SpeechmaticsModels = Literal[
    "speechmatics/enhanced",
    "speechmatics/standard",
    "speechmatics/linden-1",
]
InworldModels = Literal["inworld/inworld-stt-1",]
GoogleModels = Literal[
    "google/gemini-transcribe-live-1",
    "google/gemini-3.5-transcribe-live",
]
OpenAIModels = Literal["openai/gpt-live-transcribe",]
MetaModels = Literal["meta/muse-voice-transcribe-1.0",]
MicrosoftModels = Literal["microsoft/mai-transcribe-2-streaming",]
FishAudioModels = Literal["fishaudio/transcribe-stream-2",]


class CartesiaOptions(TypedDict, total=False):
    min_volume: float  # ink-whisper only; default: not specified
    max_silence_duration_secs: float  # ink-whisper only; default: not specified
    # Turn-detection tuning for turn-detecting models (e.g. ink-2). The gateway
    # validates these against Cartesia's documented ranges.
    turn_start_threshold: float  # range 0.5-0.9, default 0.8
    turn_eager_end_threshold: float  # range 0.3-0.6, default 0.4
    turn_end_threshold: float  # range 0.05-0.5, default 0.2
    turn_end_timeout_ms: int  # range 640-11200, default 5600
    keyterm: str | list[str]  # up to 100 terms totaling 1200 characters


class DeepgramOptions(TypedDict, total=False):
    filler_words: bool  # default: True
    interim_results: bool  # default: True
    endpointing: int  # default: 25 (ms)
    punctuate: bool  # default: True
    smart_format: bool
    keywords: list[tuple[str, float]]
    keyterm: str | list[str]
    # nova-3 only, in "multi" language mode: biases detection toward these languages without
    # restricting it. The gateway forwards it only with `deepgram_stt_language_hint` open.
    language_hint: str | list[str]
    profanity_filter: bool
    numerals: bool
    mip_opt_out: bool  # always True for LiveKit Inference; the passed value is ignored
    vad_events: bool  # default: False
    diarize: bool  # when True, enables speaker diarization (default off)
    dictation: bool
    detect_language: bool
    no_delay: bool  # default: True
    # Gap after the last finalized word before Deepgram sends UtteranceEnd: 1000-5000 ms,
    # and it needs interim_results on. The gateway does not forward the event.
    utterance_end_ms: int
    utterance_end: bool  # alias: True is utterance_end_ms=1000; prefer utterance_end_ms
    redact: str | list[str]
    replace: str | list[str]
    search: str | list[str]
    tag: str | list[str]
    channels: int
    version: str
    callback: str
    callback_method: str
    extra: str


class DeepgramFluxOptions(TypedDict, total=False):
    eager_eot_threshold: float  # range 0.3-0.9, default: 0.5
    eot_threshold: float  # range 0.5-0.9
    eot_timeout_ms: int
    keyterm: str | list[str]
    mip_opt_out: bool  # always True for LiveKit Inference; the passed value is ignored
    tag: str | list[str]
    detect_language: bool
    # flux-general-multi only: biases toward these languages without restricting
    # detection; takes precedence over `language`
    language_hint: str | list[str]


class AssemblyaiOptions(TypedDict, total=False):
    format_turns: bool  # default: False
    end_of_turn_confidence_threshold: float  # default: 0.01
    min_end_of_turn_silence_when_confident: int  # default: 0
    min_turn_silence: int  # current name of min_end_of_turn_silence_when_confident
    max_turn_silence: int  # default: not specified
    keyterms_prompt: list[str]  # default: not specified
    language_detection: bool
    inactivity_timeout: float  # seconds
    prompt: str  # default: not specified (u3-rt-pro only, mutually exclusive with keyterms_prompt)
    speaker_labels: bool  # when True, enables speaker diarization (default off)
    agent_context: str  # context to bias recognition (u3-rt-pro only, max 1750 chars)
    previous_context_n_turns: int  # prior turns carried as context; 0 disables (u3-rt-pro only)
    voice_focus: Literal["near-field", "far-field"]  # isolate primary voice (u3-rt-pro only)
    voice_focus_threshold: float  # background suppression strength (u3-rt-pro only)
    mode: Literal["min_latency", "balanced", "max_accuracy", "manual"]  # manual requires U3.7


class SpeechmaticsOptions(TypedDict, total=False):
    domain: str  # e.g. "finance"
    output_locale: str  # BCP-47 locale for output formatting
    max_delay: float  # 0.7-4.0 seconds, default 1.0; RT only
    max_delay_mode: str  # "flexible" | "fixed"; RT only
    diarization: str  # "none" | "speaker" | "channel" | "channel_and_speaker_change" | "speaker_change"; non-"none" enables diarization
    speaker_sensitivity: float  # 0.0-1.0
    max_speakers: int
    prefer_current_speaker: bool
    enable_partials: bool  # default True (overridden by gateway)
    enable_entities: bool  # RT only
    punctuation_overrides: dict[str, Any]
    additional_vocab: list[dict[str, Any]]  # [{"content": ..., "sounds_like": [...]}]
    end_of_utterance_silence_trigger: float  # seconds of silence before final; RT only
    audio_filtering_config: dict[str, Any]  # RT only
    transcript_filtering_config: dict[str, Any]


class XaiOptions(TypedDict, total=False):
    diarize: bool  # when True, enables speaker diarization (default off)
    endpointing: int  # silence duration in ms before utterance-final (0-5000)
    format: bool  # enables Inverse Text Normalization (e.g. "one hundred dollars" -> "$100"); requires language
    interim_results: bool  # default True; set False to opt out of interim transcripts


class InworldOptions(TypedDict, total=False):
    enable_voice_profile: bool  # default: True
    voice_profile_top_n: int  # range 1-20, default 10
    include_word_timestamps: bool  # default: True
    audio_encoding: Literal["LINEAR16", "AUTO_DETECT"]  # default: LINEAR16
    inactivity_timeout_seconds: int  # >= 0; 0 disables
    end_of_turn_confidence_threshold: float  # range 0.0-1.0, default 0.5
    min_end_of_turn_silence_when_confident: int  # >= 0 (ms)
    prompts: list[str]
    vad_threshold: float  # range 0.0-1.0, default 0.5


class GoogleOptions(TypedDict, total=False):
    # Mirrors the Live API's AudioTranscriptionConfig. Omit language_codes, or pass an
    # empty list, to let the model detect the language itself.
    # https://ai.google.dev/gemini-api/docs/live-api/live-transcribe
    language_codes: list[str]  # BCP-47 codes, e.g. ["en-US", "es-ES"]
    custom_vocabulary: list[str]  # up to 1000 terms, each 1 to 200 characters


class OpenAIOptions(TypedDict, total=False):
    # Mirrors the transcription config of an OpenAI Realtime transcription session.
    # https://developers.openai.com/api/docs/guides/realtime-transcription
    languages: list[str]  # expected input languages; overrides `language`
    prompt: str  # describes the recording or its setting, up to 1024 characters
    keywords: list[str]  # literal terms the audio may contain
    delay: Literal["minimal", "low", "medium", "high", "xhigh"]  # latency vs. accuracy
    noise_reduction: Literal["near_field", "far_field"]


class MetaOptions(TypedDict, total=False):
    """Options for ``meta/muse-voice-transcribe-1.0``, passed as ``extra_kwargs``.

    The service rejects any key not listed here.

    Attributes:
        keywords: Terms that bias recognition. Up to 1000 terms, each up to 200 characters.
        language_bias: Languages the audio is expected to contain, as codes (``"es"``) or
            names. Up to 25 languages.
        diarize: Label each final transcript with a speaker (``"A"``, ``"B"``, ...).
            A speaker change ends the turn.
    """

    keywords: list[str]
    language_bias: list[str]
    diarize: bool


class FishAudioOptions(TypedDict, total=False):
    """Options for ``fishaudio/transcribe-stream-2``, passed as ``extra_kwargs``.

    The gateway rejects any key not listed here.

    Attributes:
        turn_detection_mode: How Fish ends a turn. ``"auto"`` (default) uses Fish's
            end-of-turn model; ``"vad"`` ends on silence.
        eager_eot: Send a preflight transcript when the turn has probably ended. ``"auto"``
            mode only. Defaults to True.
        silence_timeout_ms: Silence that ends a turn: 3000-60000 in ``"auto"`` mode,
            300-60000 in ``"vad"`` mode.
        tag_audio_events: Keep sound tags such as ``[laughter]`` in transcripts.
            Defaults to False.
        keyterms: Terms that bias recognition. Up to 100 terms, each 1 to 32 characters.
    """

    turn_detection_mode: Literal["auto", "vad"]
    eager_eot: bool
    silence_timeout_ms: int
    tag_audio_events: bool
    keyterms: list[str]


# Diarization is requested via different extra_kwargs keys across
# providers. Keep this list in one place so adding a new provider is a
# single-line change and there's no divergence between __init__ and
# update_options capability inference.
_DIARIZATION_EXTRA_KEYS: tuple[str, ...] = (
    "diarize",  # Deepgram, xAI, Meta
    "speaker_labels",  # AssemblyAI
    "diarization",  # Speechmatics
)


def _diarization_enabled(extra_kwargs: dict[str, Any] | None) -> bool:
    """Return True if any known provider diarization flag is truthy."""
    if not extra_kwargs:
        return False
    for key in _DIARIZATION_EXTRA_KEYS:
        value = extra_kwargs.get(key)
        if not value:
            continue
        # Speechmatics' "diarization" accepts the string "none" to mean off.
        if isinstance(value, str) and value.lower() == "none":
            continue
        return True
    return False


def _keyterms_key_for_model(model: NotGivenOr[str]) -> str | None:
    """The ``extra`` key a model takes its keyterms under, or None if it has no keyterm
    prompting. Also serves as the capability check."""
    if not (is_given(model) and isinstance(model, str)):
        return None
    if model.startswith("speechmatics/"):
        return "additional_vocab"
    if model.startswith("deepgram/"):
        return "keyterm"
    if model.startswith("assemblyai/"):
        return "keyterms_prompt"
    if model.startswith("google/"):
        return "custom_vocabulary"
    if _is_openai_model(model) or model.startswith("meta/"):
        return "keywords"
    if model.startswith("fishaudio/"):
        return "keyterms"
    return None


# (max terms, min chars, max chars) the gateway enforces per provider; a session whose
# keyterms break them is refused.
_BOUNDED_KEYTERM_LIMITS: dict[str, tuple[int, int, int]] = {
    "google": (1000, 1, 200),
    "meta": (1000, 0, 200),
    "fishaudio": (100, 1, 32),
}


def _keyterms_extra_for_model(
    model: NotGivenOr[str],
    *,
    extra_kwargs: dict[str, Any] | None = None,
    session_keyterms: list[str] | None = None,
    warn: bool = False,
) -> dict[str, Any] | None:
    """Return the provider's keyterm ``extra`` entry: user keyterms (from ``extra_kwargs``)
    merged with the framework ``session_keyterms``.

    None if the model has no keyterm prompting, so ``_keyterms_extra_for_model(model) is not
    None`` is also the capability check. ``warn`` logs session keyterms that do not fit.
    """
    key = _keyterms_key_for_model(model)
    if key is None:
        return None

    extra_kwargs = extra_kwargs or {}
    session_keyterms = session_keyterms or []

    if key == "additional_vocab":
        # keep existing entries as-is (they may carry sounds_like etc.); append new session terms
        existing = list(extra_kwargs.get(key, []))
        seen = {v["content"] for v in existing}
        additions = set(session_keyterms) - seen
        return {key: existing + [{"content": term} for term in additions]}

    # deepgram's keyterm may be a bare string; wrap it so it isn't splat char-by-char
    existing = extra_kwargs.get(key, [])
    if isinstance(existing, str):
        existing = [existing]
    if key == "custom_vocabulary" and existing is None:
        existing = []
    limits = _BOUNDED_KEYTERM_LIMITS.get(_provider_for_model(model) or "")
    if limits is not None:
        # configured terms take precedence; session terms fill what room is left
        max_terms, min_chars, max_chars = limits
        keywords = list(dict.fromkeys(existing))
        for term in session_keyterms:
            if len(keywords) >= max_terms:
                break
            if term not in keywords and min_chars <= len(term) <= max_chars:
                keywords.append(term)
        if warn and (dropped := [t for t in dict.fromkeys(session_keyterms) if t not in keywords]):
            # counts only: session keyterms come from transcripts
            logger.warning(
                "dropped excess or oversized session keyterms; configured keywords take precedence",
                extra={
                    "dropped_count": len(dropped),
                    "session_keyterm_count": len(session_keyterms),
                    "max_keywords": max_terms,
                    "max_keyword_chars": max_chars,
                },
            )
        return {key: keywords}
    return {key: list(dict.fromkeys([*existing, *session_keyterms]))}


def _drop_ineffective_language_hint(
    model: NotGivenOr[STTModels | str],
    language: NotGivenOr[LanguageCode],
    extra_kwargs: dict[str, Any],
    *,
    warn: bool = True,
) -> bool:
    """Remove a `language_hint` the gateway would drop, in place, with a warning.

    The nova path forwards a hint only in "multi" language mode, so a hint sent with any
    other language never reaches Deepgram. Flux is exempt: its hint is gated on the model
    (flux-general-multi), not on the session language.

    Hand this the payload about to be sent, never the stream's stored `extra_kwargs`: the
    stored copy keeps the caller's hint, so a later model or language that can use it puts
    it back on the wire. Returns whether a hint was removed, so a stream that has already
    said this can report it only once.
    """
    if "language_hint" not in extra_kwargs:
        return False
    if not (is_given(model) and isinstance(model, str)):
        return False
    if _provider_for_model(model) != "deepgram" or model.startswith("deepgram/flux-"):
        return False
    if is_given(language) and str(language).lower() == "multi":
        return False

    del extra_kwargs["language_hint"]
    if warn:
        logger.warning(
            "removed language_hint because the session language is not multi",
            extra={
                "model": model,
                "language": language if is_given(language) else "unset",
                "expected_language": "multi",
            },
        )
    return True


_ASSEMBLYAI_CARRYOVER_MODELS = (
    "assemblyai/u3-rt-pro",
    "assemblyai/universal-3-5-pro",
    "assemblyai/universal-3-6-pro",
    "assemblyai/assemblyai-stt-3-7-realtime-agent",
)

_ASSEMBLYAI_MAX_AGENT_CONTEXT_CHARS = 1750


def _supports_agent_context_carryover(model: NotGivenOr[STTModels | str]) -> bool:
    """True if the model natively carries agent_context (AssemblyAI U3 Pro family)."""
    return is_given(model) and isinstance(model, str) and model in _ASSEMBLYAI_CARRYOVER_MODELS


# Full names only: the gateway can point an alias such as "soniox/stt-rt" at another model.
_AGENT_TEXT_MODELS = ("soniox/stt-rt-v6",)
_AGENT_TEXT_EXTRA_KEY = "enable_agent_text_input"
# Soniox asks for each word 0.5 to 1 second before the user hears it.
_AGENT_TEXT_LEAD = 0.7


def _models_requesting_agent_text(
    model: NotGivenOr[STTModels | str],
    extra_kwargs: dict[str, Any],
    fallback: NotGivenOr[list[FallbackModel]],
) -> list[str]:
    """The session's models, fallbacks included, whose own options ask for agent text."""
    candidates = [(str(model) if is_given(model) else "auto", extra_kwargs)]
    if is_given(fallback):
        candidates.extend((item["model"], item.get("extra_kwargs") or {}) for item in fallback)
    return [name for name, extra in candidates if extra.get(_AGENT_TEXT_EXTRA_KEY)]


def _sends_agent_text(
    model: NotGivenOr[STTModels | str],
    extra_kwargs: dict[str, Any],
    fallback: NotGivenOr[list[FallbackModel]],
) -> bool:
    """True if any of the session's models takes agent text. A fallback counts because the
    gateway switches models without telling the client, and drops the text for the others."""
    requesting = _models_requesting_agent_text(model, extra_kwargs, fallback)
    return any(name in _AGENT_TEXT_MODELS for name in requesting)


def _warn_if_agent_text_ignored(
    model: NotGivenOr[STTModels | str],
    extra_kwargs: dict[str, Any],
    fallback: NotGivenOr[list[FallbackModel]],
) -> None:
    for name in _models_requesting_agent_text(model, extra_kwargs, fallback):
        if name not in _AGENT_TEXT_MODELS:
            logger.warning(
                "enable_agent_text_input has no effect on this STT model; "
                "it does not receive the agent's replies",
                extra={"model": name, "hint": f"use model='{_AGENT_TEXT_MODELS[0]}'"},
            )


# Models verified to carry word timings. Unknown models stay disabled until verified.
_WORD_ALIGNED_MODELS = frozenset(
    {
        "deepgram/nova-3",
        "deepgram/nova-3-medical",
        "deepgram/nova-2",
        "deepgram/nova-2-medical",
        "deepgram/nova-2-conversationalai",
        "deepgram/nova-2-phonecall",
        "deepgram/flux-general",
        "deepgram/flux-general-en",
        "deepgram/flux-general-multi",
        "cartesia/ink-whisper",
        "assemblyai/universal-streaming",
        "assemblyai/universal-streaming-multilingual",
        "assemblyai/u3-rt-pro",
        "assemblyai/universal-3-5-pro",
        "assemblyai/universal-3-6-pro",
        "assemblyai/assemblyai-stt-3-7-realtime-agent",
        "xai/stt-1",
        "xai/stt-2",
        "speechmatics/enhanced",
        "speechmatics/standard",
        "fishaudio/transcribe-stream-2",
    }
)


def _aligned_transcript_for_model(
    model: NotGivenOr[STTModels | str],
) -> Literal["word", False]:
    """Word-level alignment, which adaptive interruption relies on to gatekeep transcripts.

    False when the model sends no word timings, and for "auto", where the provider is
    picked server-side per language and so can't be known here. Claiming alignment we
    don't have is the costlier error: it enables adaptive interruption, which then turns
    off the fast VAD barge-in path it can't actually replace.
    """
    if not (is_given(model) and isinstance(model, str)):
        return False
    return "word" if model in _WORD_ALIGNED_MODELS else False


STTLanguages = Literal["multi", "en", "de", "es", "fr", "ja", "pt", "zh", "hi"]


class FallbackModel(TypedDict, total=False):
    """Inference Fallback Adapter: configuration for a fallback STT model that runs server-side in LiveKit Inference, providing automatic fallback between providers.

    Extra fields are passed through to the provider.

    Example:
        >>> FallbackModel(model="deepgram/nova-3", extra_kwargs={"keyterm": ["livekit"]})
    """

    model: Required[str]
    """Model name (e.g. "deepgram/nova-3", "assemblyai/universal-streaming", "cartesia/ink-whisper")."""

    extra_kwargs: dict[str, Any]
    """Extra configuration for the model."""


FallbackModelType = FallbackModel | str


def _parse_model_string(model: str) -> tuple[str, NotGivenOr[LanguageCode]]:
    language: NotGivenOr[LanguageCode] = NOT_GIVEN
    if (idx := model.rfind(":")) != -1:
        language = LanguageCode(model[idx + 1 :])
        model = model[:idx]
    return model, language


def _is_openai_model(model: str) -> bool:
    # a bare "openai" resolves to the provider's default model on the gateway
    return model == "openai" or model.startswith("openai/")


def _is_microsoft_model(model: str) -> bool:
    # a bare "microsoft" resolves to the provider's default model on the gateway
    return model == "microsoft" or model.startswith("microsoft/")


def _provider_for_model(model: NotGivenOr[STTModels | str]) -> str | None:
    """The provider a model name belongs to (the part before "/"), or None if unknown."""
    if not (is_given(model) and isinstance(model, str)):
        return None
    return model.split("/", 1)[0] or None


def _needs_client_endpointing(model: NotGivenOr[STTModels | str]) -> bool:
    """True for models that finalize a turn only when the client sends session.finalize.

    Speechmatics RT, OpenAI gpt-live-transcribe and Microsoft MAI-Transcribe detect no turns
    themselves, so without a VAD-driven finalize they return interim transcripts and no finals.
    """
    if not (is_given(model) and isinstance(model, str)):
        return False
    if model.startswith("speechmatics/"):
        return model != "speechmatics/linden-1"
    return _is_openai_model(model) or _is_microsoft_model(model)


def _required_sample_rate(model: NotGivenOr[STTModels | str]) -> int | None:
    # OpenAI transcription sessions take PCM only at 24 kHz; the gateway refuses other rates.
    if is_given(model) and isinstance(model, str) and _is_openai_model(model):
        return 24000
    return None


# AssemblyAI retires these on 2027-02-01 and routes universal-streaming to a model it
# advises against for voice agents.
# UPDATE_ALL_INSTANCES(ASSEMBLYAI_RETIRING_STT): livekit-plugins-assemblyai stt.py
_ASSEMBLYAI_RETIREMENT_DATE = "2027-02-01"
_DEPRECATED_MODELS: dict[str, str] = {
    "assemblyai/universal-streaming": "assemblyai/assemblyai-stt-3-7-realtime-agent",
    "assemblyai/universal-streaming-multilingual": "assemblyai/assemblyai-stt-3-7-realtime-agent",
    "assemblyai/universal-3-5-pro": "assemblyai/assemblyai-stt-3-7-realtime-agent",
}


def _warn_if_deprecated(model: NotGivenOr[STTModels | str]) -> None:
    if not (is_given(model) and isinstance(model, str)):
        return
    replacement = _DEPRECATED_MODELS.get(model)
    if replacement is not None:
        logger.warning(
            "STT model is deprecated; after its retirement date LiveKit Inference serves it "
            "with the replacement model, billed at the replacement's price",
            extra={
                "model": model,
                "replacement_model": replacement,
                "retirement_date": _ASSEMBLYAI_RETIREMENT_DATE,
                "hint": f"use model='{replacement}'",
            },
        )


def _warn_if_sample_rate_refused(model: NotGivenOr[STTModels | str], sample_rate: int) -> None:
    required = _required_sample_rate(model)
    if required is not None and sample_rate != required:
        logger.warning(
            "model requires a different sample rate; the gateway will reject this audio",
            extra={
                "model": model,
                "expected_sample_rate_hz": required,
                "actual_sample_rate_hz": sample_rate,
            },
        )


def _resolve_vad_for_model(
    model: NotGivenOr[STTModels | str],
    vad_instance: vad.VAD | None,
    *,
    external_endpointing: bool = False,
) -> vad.VAD | None:
    if external_endpointing and _provider_for_model(model) == "assemblyai":
        return vad_instance
    needs_vad = _needs_client_endpointing(model)
    if vad_instance is not None and not needs_vad:
        logger.warning("ignoring vad because the model handles endpointing", extra={"model": model})
        return None
    if needs_vad and vad_instance is None:
        from .vad import VAD

        vad_instance = VAD()
    return vad_instance


def _normalize_fallback(
    fallback: list[FallbackModelType] | FallbackModelType,
) -> list[FallbackModel]:
    def _make_fallback(model: FallbackModelType) -> FallbackModel:
        if isinstance(model, str):
            name, _ = _parse_model_string(model)
            return FallbackModel(model=name)
        return model

    if isinstance(fallback, list):
        return [_make_fallback(m) for m in fallback]

    return [_make_fallback(fallback)]


STTModels = (
    DeepgramModels
    | DeepgramFluxModels
    | CartesiaModels
    | AssemblyAIModels
    | XaiModels
    | SpeechmaticsModels
    | InworldModels
    | GoogleModels
    | OpenAIModels
    | MetaModels
    | MicrosoftModels
    | FishAudioModels
    | Literal["auto"]  # automatically select a provider based on the language
)
STTEncoding = Literal["pcm_s16le"]


DEFAULT_ENCODING: STTEncoding = "pcm_s16le"
DEFAULT_SAMPLE_RATE: int = 16000


@dataclass
class STTOptions:
    model: NotGivenOr[STTModels | str]
    language: NotGivenOr[LanguageCode]
    encoding: STTEncoding
    sample_rate: int
    base_url: str
    api_key: str
    api_secret: str
    extra_kwargs: dict[str, Any]
    fallback: NotGivenOr[list[FallbackModel]]
    conn_options: NotGivenOr[APIConnectOptions]
    external_endpointing: bool = False
    region_restriction: RegionRestriction | None = None

    @property
    def sends_agent_text(self) -> bool:
        return _sends_agent_text(self.model, self.extra_kwargs, self.fallback)


class STT(stt.STT):
    @overload
    def __init__(
        self,
        model: CartesiaModels,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[STTEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[CartesiaOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ) -> None: ...

    @overload
    def __init__(
        self,
        model: DeepgramModels,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[STTEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[DeepgramOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ) -> None: ...

    @overload
    def __init__(
        self,
        model: DeepgramFluxModels,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[STTEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[DeepgramFluxOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ) -> None: ...

    @overload
    def __init__(
        self,
        model: AssemblyAIModels,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[STTEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[AssemblyaiOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
        vad: NotGivenOr[vad.VAD | None] = NOT_GIVEN,
        external_endpointing: bool = False,
    ) -> None: ...

    @overload
    def __init__(
        self,
        model: XaiModels,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[STTEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[XaiOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ) -> None: ...

    @overload
    def __init__(
        self,
        model: SpeechmaticsModels,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[STTEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[SpeechmaticsOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
        vad: NotGivenOr[vad.VAD | None] = NOT_GIVEN,
    ) -> None: ...

    @overload
    def __init__(
        self,
        model: InworldModels,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[STTEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[InworldOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ) -> None: ...

    @overload
    def __init__(
        self,
        model: GoogleModels,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[STTEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[GoogleOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ) -> None: ...

    @overload
    def __init__(
        self,
        model: OpenAIModels,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[STTEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[OpenAIOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
        vad: NotGivenOr[vad.VAD | None] = NOT_GIVEN,
    ) -> None: ...

    @overload
    def __init__(
        self,
        model: MicrosoftModels,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[STTEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
        vad: NotGivenOr[vad.VAD | None] = NOT_GIVEN,
    ) -> None: ...

    @overload
    def __init__(
        self,
        model: MetaModels,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[STTEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[MetaOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
        vad: NotGivenOr[vad.VAD | None] = NOT_GIVEN,
    ) -> None: ...

    @overload
    def __init__(
        self,
        model: FishAudioModels,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[STTEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[FishAudioOptions] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
        vad: NotGivenOr[vad.VAD | None] = NOT_GIVEN,
    ) -> None: ...

    @overload
    def __init__(
        self,
        model: str,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[STTEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
        vad: NotGivenOr[vad.VAD | None] = NOT_GIVEN,
        external_endpointing: bool = False,
    ) -> None: ...

    def __init__(
        self,
        model: NotGivenOr[STTModels | str] = NOT_GIVEN,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        encoding: NotGivenOr[STTEncoding] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        extra_kwargs: NotGivenOr[
            dict[str, Any]
            | CartesiaOptions
            | DeepgramOptions
            | DeepgramFluxOptions
            | AssemblyaiOptions
            | XaiOptions
            | SpeechmaticsOptions
            | InworldOptions
            | GoogleOptions
            | OpenAIOptions
            | MetaOptions
            | FishAudioOptions
        ] = NOT_GIVEN,
        fallback: NotGivenOr[list[FallbackModelType] | FallbackModelType] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
        vad: NotGivenOr[vad.VAD | None] = NOT_GIVEN,
        external_endpointing: bool = False,
    ) -> None:
        """Livekit Cloud Inference STT

        Args:
            model (STTModels | str, optional): STT model to use, in "provider/model[:language]" format.
            language (str, optional): Language of the STT model.
            encoding (STTEncoding, optional): Encoding of the STT model.
            sample_rate (int, optional): Sample rate of the STT model. Defaults to 24000 for
                OpenAI models, which accept no other rate, and to 16000 otherwise.
            base_url (str, optional): LIVEKIT_URL, if not provided, read from environment variable.
            api_key (str, optional): LIVEKIT_API_KEY, if not provided, read from environment variable.
            api_secret (str, optional): LIVEKIT_API_SECRET, if not provided, read from environment variable.
            http_session (aiohttp.ClientSession, optional): HTTP session to use.
            extra_kwargs (dict, optional): Extra kwargs to pass to the STT model. On
                ``soniox/stt-rt-v6``, ``{"enable_agent_text_input": True}`` also sends Soniox
                the agent's words, so it can recognize the user's answer with the question in
                mind. With a TTS that reports word timestamps, each word is sent just before it
                plays, which also keeps the agent's echo out of the transcript. Some TTS models
                need them turned on, such as Cartesia with ``add_timestamps``. Otherwise each
                reply is sent whole after it plays, which does not.
            fallback (FallbackModelType, optional): Fallback models - either a list of model names,
                a list of FallbackModel instances.
            region_restrictions: Region whose provider endpoints may serve this model, such as
                ``"eu"``. It also covers fallback models. A request that no endpoint there
                can serve fails. See :data:`RegionRestriction`.
            conn_options (APIConnectOptions, optional): Connection options for request attempts.
            vad (VAD, optional): External Voice Activity Detector. When provided, each audio
                frame is forwarded to the VAD and `session.finalize` is sent to the inference
                gateway on end of speech. Used for Speechmatics RT (enhanced/standard), OpenAI
                gpt-live-transcribe, Microsoft MAI-Transcribe, and AssemblyAI with `external_endpointing=True`.
                Speechmatics RT and OpenAI use a default VAD when none is passed.
            external_endpointing (bool): Let AgentSession's turn handling or a direct call to
                the stream's `flush()` finalize a turn on AssemblyAI. A supplied `vad` drives
                finalization instead. Defaults to False. Configure AssemblyAI's own turn
                detection via `extra_kwargs`, such as `{"mode": "manual"}` for U3.7 Realtime Agent.
        """
        # Infer diarization capability from provider-specific extra_kwargs
        # keys (see _DIARIZATION_EXTRA_KEYS). xAI uses "diarize" (same as
        # Deepgram); AssemblyAI uses "speaker_labels".
        diarization_enabled = _diarization_enabled(
            dict(extra_kwargs) if is_given(extra_kwargs) else None
        )

        # Parse language from model string if provided: "provider/model:language"
        if is_given(model) and isinstance(model, str):
            parsed_model, parsed_language = _parse_model_string(model)
            model = parsed_model
            if is_given(parsed_language) and not is_given(language):
                language = parsed_language

        configured_vad = vad if is_given(vad) else None
        vad = _resolve_vad_for_model(
            model, configured_vad, external_endpointing=external_endpointing
        )
        resolved_sample_rate = (
            sample_rate
            if is_given(sample_rate)
            else (_required_sample_rate(model) or DEFAULT_SAMPLE_RATE)
        )
        _warn_if_sample_rate_refused(model, resolved_sample_rate)

        fallback_models: NotGivenOr[list[FallbackModel]] = NOT_GIVEN
        if is_given(fallback):
            fallback_models = _normalize_fallback(fallback)
        models = [model]
        if is_given(fallback_models):
            models.extend(item["model"] for item in fallback_models)
        for item in models:
            _warn_if_deprecated(item)
        extra = dict(extra_kwargs) if is_given(extra_kwargs) else {}
        _warn_if_agent_text_ignored(model, extra, fallback_models)
        aligned_transcript: Literal["word", False] = (
            "word" if all(_aligned_transcript_for_model(item) for item in models) else False
        )

        # chat_context follows the model's native support; the session decides whether to forward
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                diarization=diarization_enabled,
                aligned_transcript=aligned_transcript,
                offline_recognize=False,
                keyterms=_keyterms_extra_for_model(model) is not None,
                chat_context=_supports_agent_context_carryover(model)
                or _sends_agent_text(model, extra, fallback_models),
                manual_flush=external_endpointing
                and _provider_for_model(model) == "assemblyai"
                and vad is None,
            ),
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

        self._opts = STTOptions(
            model=model,
            language=LanguageCode(language) if isinstance(language, str) else language,
            encoding=encoding if is_given(encoding) else DEFAULT_ENCODING,
            sample_rate=resolved_sample_rate,
            base_url=lk_base_url,
            api_key=lk_api_key,
            api_secret=lk_api_secret,
            extra_kwargs=extra,
            fallback=fallback_models,
            region_restriction=region_restriction,
            conn_options=conn_options if is_given(conn_options) else DEFAULT_API_CONNECT_OPTIONS,
            external_endpointing=external_endpointing,
        )

        self._session = http_session
        self._vad = vad
        self._configured_vad = configured_vad
        # a default sample rate follows the model; an explicit one is the caller's choice
        self._explicit_sample_rate = is_given(sample_rate)
        self._session_keyterms: list[str] = []  # framework-managed; merged into extra_kwargs
        self._unpaced_agent_text_logged = False
        self._streams = weakref.WeakSet[SpeechStream]()

    @classmethod
    def from_model_string(cls, model: str) -> STT:
        """Create a STT instance from a model string

        Args:
            model (str): STT model to use, in "provider/model[:language]" format

        Returns:
            STT: STT instance
        """
        model_name, language = _parse_model_string(model)
        return cls(model=model_name, language=language)

    @property
    def model(self) -> str:
        return self._opts.model if is_given(self._opts.model) else "unknown"

    @property
    def provider(self) -> str:
        return "livekit"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        raise NotImplementedError(
            "LiveKit Inference STT does not support batch recognition, use stream() instead"
        )

    def stream(
        self,
        *,
        language: NotGivenOr[STTLanguages | str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        extra_headers: NotGivenOr[Mapping[str, str]] = NOT_GIVEN,
    ) -> SpeechStream:
        """Create a streaming transcription session.

        Args:
            extra_headers: Headers sent on every connection, reconnects included.
                SDK headers win on a shared key.
        """
        options = self._sanitize_options(language=language)
        stream = SpeechStream(
            stt=self,
            opts=options,
            conn_options=conn_options,
            vad_instance=self._vad,
            extra_headers=extra_headers if is_given(extra_headers) else None,
        )
        self._streams.add(stream)
        return stream

    def update_options(
        self,
        *,
        model: NotGivenOr[STTModels | str] = NOT_GIVEN,
        language: NotGivenOr[STTLanguages | str] = NOT_GIVEN,
        extra: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> None:
        """Update STT configuration options."""
        # a ":language" suffix belongs to the model that carries it, so it is applied to
        # this STT but not forced onto a live stream that keeps an earlier model
        explicit_language = language
        if is_given(model):
            # Mirror __init__: strip ":language" suffix and apply if not overridden.
            if isinstance(model, str):
                parsed_model, parsed_language = _parse_model_string(model)
                model = parsed_model
                if is_given(parsed_language) and not is_given(language):
                    language = parsed_language

            _warn_if_deprecated(model)
            self._opts.model = model
            self._vad = _resolve_vad_for_model(
                model,
                self._configured_vad if self._opts.external_endpointing else self._vad,
                external_endpointing=self._opts.external_endpointing,
            )
            if not self._explicit_sample_rate:
                # the default rate follows the model; a live stream's own rate stays
                # fixed at its creation, but streams created from now on must work
                self._opts.sample_rate = _required_sample_rate(model) or DEFAULT_SAMPLE_RATE
            _warn_if_sample_rate_refused(model, self._opts.sample_rate)
            models = [self._opts.model]
            if is_given(self._opts.fallback):
                models.extend(item["model"] for item in self._opts.fallback)
            self._capabilities = replace(
                self._capabilities,
                keyterms=_keyterms_extra_for_model(self._opts.model) is not None,
                manual_flush=self._opts.external_endpointing
                and _provider_for_model(model) == "assemblyai"
                and self._vad is None,
                aligned_transcript=(
                    "word" if all(_aligned_transcript_for_model(item) for item in models) else False
                ),
            )
        if is_given(language):
            self._opts.language = LanguageCode(language)
        if is_given(extra):
            # keep this a pure user baseline: framework session keyterms are merged in
            # per stream at forward time, so a later clear can actually remove them
            self._opts.extra_kwargs.update(extra)
            self._capabilities = replace(
                self._capabilities,
                diarization=_diarization_enabled(self._opts.extra_kwargs),
            )
        if is_given(model) or is_given(extra):
            self._capabilities = replace(
                self._capabilities,
                chat_context=_supports_agent_context_carryover(self._opts.model)
                or self._opts.sends_agent_text,
            )
        if is_given(model) or (is_given(extra) and _AGENT_TEXT_EXTRA_KEY in extra):
            _warn_if_agent_text_ignored(
                self._opts.model, self._opts.extra_kwargs, self._opts.fallback
            )

        for stream in self._streams:
            stream.update_options(model=model, language=explicit_language, extra=extra)

    def _update_session_keyterms(self, keyterms: list[str]) -> None:
        if keyterms == self._session_keyterms:
            return
        keyterm_extra = _keyterms_extra_for_model(
            self._opts.model,
            extra_kwargs=self._opts.extra_kwargs,
            session_keyterms=keyterms,
            warn=True,
        )
        if keyterm_extra is None:
            super()._update_session_keyterms(keyterms)  # warn-and-skip for unsupported models
            return

        self._session_keyterms = list(keyterms)
        # Each stream formats the terms for the model it is actually running (a refused
        # switch can leave it on a different provider than the parent). inference applies
        # extra live via session.update, so a speaking stream defers to END_OF_SPEECH
        # because the gateway may reconnect upstream when the keyterms change.
        for stream in self._streams:
            stream._on_session_keyterms_changed()

    def _push_conversation_item(self, ev: ConversationItemAddedEvent) -> None:
        # a FallbackAdapter forwards every item to each STT it wraps, and the session's
        # subscription outlives a model switch: skip models that cannot read the agent's replies
        if not self._capabilities.chat_context:
            super()._push_conversation_item(ev)  # warns once, then ignores
            return
        if (
            (chat_item := ev.item).type == "message"
            and chat_item.role == "assistant"
            and (text := chat_item.text_content)
        ):
            if _supports_agent_context_carryover(self._opts.model):
                self._push_agent_context(text)
            unsent = text if ev._unsent_agent_text is None else ev._unsent_agent_text
            if self._opts.sends_agent_text and unsent:
                self._log_unpaced_agent_text()
                self._push_agent_text(unsent, end_of_segment=True)

    @property
    def _agent_text_lead(self) -> float | None:
        return _AGENT_TEXT_LEAD if self._opts.sends_agent_text else None

    def _push_agent_text(self, text: str, *, end_of_segment: bool) -> None:
        for stream in self._streams:
            stream._push_agent_text(text, end_of_segment=end_of_segment)

    def _log_unpaced_agent_text(self) -> None:
        if self._unpaced_agent_text_logged:
            return
        self._unpaced_agent_text_logged = True
        logger.info(
            "an agent reply went to the STT after it played, not word by word, so the agent's "
            "echo can stay in the transcript",
            extra={
                "hint": "use a TTS with word timestamps turned on, and give this STT to the "
                "session directly rather than inside an adapter"
            },
        )

    def _push_agent_context(self, text: str) -> None:
        if len(text) > _ASSEMBLYAI_MAX_AGENT_CONTEXT_CHARS:
            logger.debug(
                "truncated agent context before sending it to the STT provider",
                extra={
                    "original_chars": len(text),
                    "limit_chars": _ASSEMBLYAI_MAX_AGENT_CONTEXT_CHARS,
                },
            )
            text = text[-_ASSEMBLYAI_MAX_AGENT_CONTEXT_CHARS:]
        self._opts.extra_kwargs["agent_context"] = text
        for stream in self._streams:
            # a live stream keeps its model when this STT switches
            if _supports_agent_context_carryover(stream._opts.model):
                stream.update_options(extra={"agent_context": text})

    def _sanitize_options(
        self, *, language: NotGivenOr[STTLanguages | str] = NOT_GIVEN
    ) -> STTOptions:
        """Create a sanitized copy of options with language override if provided."""
        options = replace(self._opts)
        options.extra_kwargs = dict(options.extra_kwargs)

        if is_given(language):
            options.language = LanguageCode(language)

        return options


@dataclass
class _STTControl:
    """A control message ordered with audio from the start of the stream."""

    message: dict[str, Any]


@dataclass
class _STTHandoffRequest:
    """An input barrier whose deadline starts when the reader receives the request."""

    ws: aiohttp.ClientWebSocketResponse
    handoff_id: str
    deadline: float
    aborted: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class _STTConnection:
    """One socket, its sole reader, and the configuration acknowledged on that socket."""

    ws: aiohttp.ClientWebSocketResponse
    options: STTOptions
    reader: asyncio.Task[None] | None = None
    events: asyncio.Queue[dict[str, Any]] = field(default_factory=asyncio.Queue)
    pending_updates: deque[dict[str, Any]] = field(default_factory=deque)
    update_uncertain: bool = False
    updates_changed: asyncio.Event = field(default_factory=asyncio.Event)
    handoff: _STTHandoffRequest | None = None
    # provider timeline seconds written on this socket, silence padding included
    sent_duration: float = 0.0
    # (provider time where padding starts, padded seconds); padding is absent from the input
    padding: list[tuple[float, float]] = field(default_factory=list)

    def input_time(self, provider_time: float) -> float:
        """Map a provider timestamp on this socket back onto the input's timeline."""
        shift = 0.0
        for start, duration in self.padding:
            if provider_time <= start:
                break
            shift += min(duration, provider_time - start)
        return provider_time - shift

    def apply_update(self, settings: dict[str, Any]) -> None:
        """Record an acknowledged session.update's settings on this connection's options."""
        _apply_update_settings(self.options, settings)

    def consumed_options(self) -> STTOptions:
        """The options as of the last update taken from the input queue: acknowledged ones
        plus those sent and still unacknowledged. Updates still queued are not included."""
        options = replace(self.options, extra_kwargs=dict(self.options.extra_kwargs))
        for settings in self.pending_updates:
            _apply_update_settings(options, settings)
        return options


def _apply_update_settings(options: STTOptions, settings: dict[str, Any]) -> None:
    if language := settings.get("language", "").strip():
        options.language = LanguageCode(language.lower())
    options.extra_kwargs.update(settings.get("extra", {}))


class SpeechStream(stt.SpeechStream):
    # a dropped `language_hint` is reported once per stream, not once per seam that finds it
    _language_hint_reported: bool = False

    def __init__(
        self,
        *,
        stt: STT,
        opts: STTOptions,
        conn_options: APIConnectOptions,
        vad_instance: vad.VAD | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=opts.sample_rate)
        self._stt: STT = stt
        self._opts = opts
        self._extra_headers: dict[str, str] = dict(extra_headers or {})
        self._request_id = str(utils.shortuuid("stt_request_"))

        self._speaking = False
        # keyterm extra set while the user is speaking; applied at END_OF_SPEECH (latest wins).
        # inference applies live, but the gateway may reconnect upstream, so defer to a calm moment.
        self._pending_extra: dict[str, Any] | None = None
        self._speech_duration: float = 0
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._vad: vad.VAD | None = vad_instance
        self._initial_options = replace(
            opts, extra_kwargs={**opts.extra_kwargs, **self._keyterm_payload()}
        )
        self._connection: _STTConnection | None = None
        # fixed at creation: this stream keeps its model when the parent STT switches. The
        # capability matches these options unless the caller opted out of framework flushes.
        self._manual_flush = stt.capabilities.manual_flush

    @property
    def manual_flush(self) -> bool:
        return self._manual_flush

    async def _close_connection(self, connection: _STTConnection) -> None:
        """Stop the sole reader and bound socket cleanup, including failed candidates."""
        if connection.reader is not None:
            await utils.aio.gracefully_cancel(connection.reader)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(connection.ws.close(), _STT_CLOSE_TIMEOUT)

    async def _try_handoff(
        self,
        old: _STTConnection,
        request: _STTHandoffRequest,
        session: aiohttp.ClientSession,
        start_reader: Callable[[_STTConnection], None],
        flush_audio: Callable[[], Awaitable[None]],
    ) -> _STTConnection:
        """Run one handoff at the input barrier; roll back before consuming more input."""
        candidate: _STTConnection | None = None
        aborted = asyncio.create_task(request.aborted.wait())
        loop = asyncio.get_running_loop()

        async def step(operation: Awaitable[_T]) -> _T:
            task = asyncio.ensure_future(operation)
            readers = [c.reader for c in (old, candidate) if c is not None and c.reader is not None]
            try:
                done, _ = await asyncio.wait(
                    [task, aborted, *readers],
                    timeout=max(0.0, request.deadline - loop.time()),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if aborted in done:
                    raise APIConnectionError("STT handoff aborted")
                for reader in readers:
                    if reader in done:
                        reader.result()
                        raise APIConnectionError("STT handoff connection closed")
                if task not in done or loop.time() >= request.deadline:
                    raise APITimeoutError("STT handoff timed out")
                return task.result()
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        async def wait_event(connection: _STTConnection, kind: str) -> None:
            while True:
                event = await connection.events.get()
                if event.get("type") == kind and (
                    kind in ("session.created", "session.updated")
                    or event.get("handoff_id") == request.handoff_id
                ):
                    return

        async def send(kind: str) -> None:
            await old.ws.send_str(json.dumps({"type": kind, "handoff_id": request.handoff_id}))

        try:
            if request.ws is not old.ws or loop.time() >= request.deadline:
                raise APITimeoutError("STT handoff expired in the input queue")
            await step(flush_audio())
            while old.pending_updates:
                await step(old.updates_changed.wait())
                old.updates_changed.clear()
            if old.update_uncertain:
                raise APIConnectionError("STT handoff configuration is uncertain")
            await step(send("session.handoff.pause"))
            # options belongs to this connection, not to later update_options calls.
            options = replace(old.options, extra_kwargs=dict(old.options.extra_kwargs))

            async def connect() -> None:
                nonlocal candidate
                ws = await self._connect_ws(
                    session, opts=options, session_keyterms=[], handoff_probe_id=request.handoff_id
                )
                candidate = _STTConnection(ws, options)
                start_reader(candidate)

            await step(connect())
            assert candidate is not None
            await step(wait_event(candidate, "session.created"))
            await step(wait_event(candidate, "session.handoff.ready"))
            await step(send("session.handoff.prepared"))
            await step(wait_event(old, "session.handoff.drained"))
            await step(send("session.handoff.complete"))
            await step(wait_event(old, "session.handoff.accepted"))
            await step(send("session.handoff.switched"))
            self._connection = candidate
            self._ws = candidate.ws
            self._input_ch.restart_provider_clock()
        except (APIError, aiohttp.ClientError, ConnectionError, asyncio.TimeoutError, ValueError):
            if candidate is not None:
                await self._close_connection(candidate)
                candidate = None
            # The abort is ordered before later audio. A failed abort write makes the
            # old connection unusable, so normal stream recovery owns what follows.
            try:
                if old.reader is not None and old.reader.done():
                    old.reader.result()
                    raise APIConnectionError("STT handoff connection closed")
                await asyncio.wait_for(
                    send("session.handoff.abort"),
                    min(self._conn_options.timeout, _STT_CLOSE_TIMEOUT),
                )
            except (APIError, aiohttp.ClientError, ConnectionError, asyncio.TimeoutError) as exc:
                raise APIConnectionError("STT handoff could not resume the old connection") from exc
            return old
        finally:
            await utils.aio.gracefully_cancel(aborted)
            old.handoff = None
            if candidate is not None and candidate is not self._connection:
                await self._close_connection(candidate)
        await self._close_connection(old)
        assert candidate is not None
        return candidate

    def update_options(
        self,
        *,
        model: NotGivenOr[STTModels | str] = NOT_GIVEN,
        language: NotGivenOr[STTLanguages | str] = NOT_GIVEN,
        extra: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> None:
        """Update streaming transcription options.

        When the WebSocket is live, a mid-stream session.update is sent so providers
        that support it (e.g. AssemblyAI, Deepgram Flux) can apply changes without
        reconnecting. Unsupported providers ignore the message.

        A live session's provider, audio rate, and client endpointing are fixed when it is
        created: the gateway does not switch them through session.update. This stream
        therefore keeps the model it was created with, so its VAD (and the `session.finalize`
        it sends) still matches the running model, and framework keyterms are formatted for
        that model. Streams created after a parent switch start on the new model. The
        requested model is still forwarded, as the other session settings are, but a
        language or extra written for a different provider is left to those new streams.
        """
        changed_provider = False
        if is_given(model):
            refused = self._warn_if_rate_refused(model)
            # Mirror __init__/STT.update_options: strip ":language" suffix. It belongs to the
            # model carrying it, so it is not applied when this stream cannot run that model
            # or when the model belongs to a provider the live session stays off.
            parsed_language: NotGivenOr[LanguageCode] = NOT_GIVEN
            if isinstance(model, str):
                parsed_model, parsed_language = _parse_model_string(model)
                model = parsed_model
            changed_provider = _provider_for_model(model) != _provider_for_model(self._opts.model)
            if (
                is_given(parsed_language)
                and not is_given(language)
                and not refused
                and not changed_provider
            ):
                language = parsed_language

        if is_given(language):
            self._opts.language = LanguageCode(language)

        forward_extra: NotGivenOr[dict[str, Any]] = NOT_GIVEN
        if is_given(extra) and not changed_provider:
            # a pure user baseline: framework keyterms are merged in at forward time, so a
            # later clear can actually remove them. An extra written alongside another
            # provider's model is for that model, not for the one this session is running.
            self._opts.extra_kwargs.update(extra)
            forward_extra = self._forward_extra(extra)
            # against the language this update just applied, so a call that switches into
            # "multi" mode and adds hints at once keeps them
            self._guard_language_hint(forward_extra)

        if not (is_given(model) or is_given(language) or is_given(forward_extra)):
            return
        self._send_live_update(model=model, language=language, extra=forward_extra)

    def _warn_if_rate_refused(self, model: STTModels | str) -> bool:
        """A live session's rate is fixed at creation, so a model needing another leaves
        the session on the model it is running and only future streams get the switch.
        Returns whether this stream refused the model."""
        required = _required_sample_rate(model)
        if required is not None and required != self._opts.sample_rate:
            logger.warning(
                "keeping the current STT model because the new model requires a different sample rate",
                extra={
                    "current_model": self._opts.model,
                    "requested_model": model,
                    "expected_sample_rate_hz": required,
                    "actual_sample_rate_hz": self._opts.sample_rate,
                },
            )
            return True
        return False

    def _forward_extra(self, extra: dict[str, Any]) -> dict[str, Any]:
        """The user's extra delta, with the running model's framework keyterms folded in when
        the delta sets that model's own keyterm key, so the merge cannot shorten them. Any
        payload deferred to end of speech is left alone so the change is not applied mid-turn."""
        keyterm_key = _keyterms_key_for_model(self._opts.model)
        if keyterm_key is not None and keyterm_key in extra:
            # the user edited this session's keyterms explicitly: send the whole value and
            # supersede anything deferred to end of speech
            self._pending_extra = None
            return {**extra, **self._keyterm_payload()}
        return dict(extra)

    def _guard_language_hint(self, extra: dict[str, Any], opts: STTOptions | None = None) -> None:
        """Drop a hint the model and language of opts (default: this stream's) cannot use,
        from the extra about to go on the wire. The stream's own report is once-only: an
        earlier drop, at connect time or on an earlier update, already said it."""
        opts = opts or self._opts
        if _drop_ineffective_language_hint(
            opts.model,
            opts.language,
            extra,
            warn=not self._language_hint_reported,
        ):
            self._language_hint_reported = True

    def _keyterm_payload(self) -> dict[str, Any]:
        """This stream's keyterms under its own running model's key, formatted fresh."""
        return (
            _keyterms_extra_for_model(
                self._opts.model,
                extra_kwargs=self._opts.extra_kwargs,
                session_keyterms=self._stt._session_keyterms,
            )
            or {}
        )

    def _send_live_update(
        self,
        *,
        model: NotGivenOr[STTModels | str] = NOT_GIVEN,
        language: NotGivenOr[STTLanguages | str] = NOT_GIVEN,
        extra: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> None:
        """Send a sparse session.update for the current session, if one is live."""
        if self._input_ch.closed:
            return
        settings: dict[str, Any] = {}
        if is_given(model):
            settings["model"] = model
        if is_given(language):
            settings["language"] = str(LanguageCode(language))
        if is_given(extra):
            settings["extra"] = extra
        if not settings:
            return
        update_msg = {
            "type": "session.update",
            "settings": settings,
        }
        with contextlib.suppress(utils.aio.ChanClosed):
            self._input_ch.send_nowait(cast(Any, _STTControl(update_msg)))

    def _push_agent_text(self, text: str, *, end_of_segment: bool) -> None:
        """Send the agent's words as Soniox agent text, if this stream's models take it.

        The text can be a whole reply: LiveKit Inference splits it to fit Soniox's limit of
        1000 bytes a message.
        """
        if self._input_ch.closed or not self._opts.sends_agent_text:
            return
        event = {"type": "agent_text", "text": text, "end_of_segment": end_of_segment}
        self._send_provider_event("soniox", event)

    def _send_provider_event(self, provider: str, event: dict[str, Any]) -> None:
        """Send a provider's own message in order with the audio. ``event`` uses the
        provider's field names; the gateway drops it while another provider is running."""
        message = {"type": "provider.event", "provider": provider, "event": event}
        with contextlib.suppress(utils.aio.ChanClosed):
            self._input_ch.send_nowait(cast(Any, _STTControl(message)))

    def _on_session_keyterms_changed(self) -> None:
        """Re-send this stream's keyterms under its own model's key, formatted fresh so a
        cleared list is actually removed from the live session."""
        extra = self._keyterm_payload()
        if not extra:
            return
        # inference applies extra live via session.update; defer to END_OF_SPEECH since
        # the gateway may reconnect upstream when the keyterms change
        if self._speaking:
            self._pending_extra = extra
        else:
            self._send_live_update(extra=extra)

    def _on_end_of_speech(self) -> None:
        if self._pending_extra is not None:
            # send directly: the deferred payload is already formatted and must not be
            # stored as user baseline, or a later clear could not remove it
            self._send_live_update(extra=self._pending_extra)
            self._pending_extra = None

    @utils.log_exceptions(logger=logger)
    async def _vad_finalize_task(self, stream: vad.VADStream) -> None:
        async for ev in stream:
            if ev.type == vad.VADEventType.END_OF_SPEECH:
                with contextlib.suppress(utils.aio.ChanClosed):
                    self._input_ch.send_nowait(cast(Any, _STTControl({"type": "session.finalize"})))

    async def _run(self) -> None:
        """Keep input and connection ownership in the sender; readers only report events."""
        input_ended = asyncio.Event()
        # finals after the last write are bounded by the stream's final_response_timeout
        transcript_timeout = utils.aio.sleep(self._conn_options.final_response_timeout)
        session_closed: set[int] = set()
        # a final after session.finalize means the gateway answered the end of input
        finalize_answered = False
        stop_write_error: BaseException | None = None
        peer_closed = asyncio.Event()
        http_session = self._stt._ensure_session()
        vad_stream = self._vad.stream() if self._vad is not None else None
        assemblyai_external = (
            self._opts.external_endpointing
            and _provider_for_model(self._opts.model) == "assemblyai"
        )

        async def wait_for_inactivity() -> None:
            await input_ended.wait()
            await transcript_timeout

        async def send_task(connection: _STTConnection) -> None:
            samples_per_chunk = connection.options.sample_rate // 20
            audio_bstream = utils.audio.AudioByteStream(
                sample_rate=connection.options.sample_rate,
                num_channels=1,
                samples_per_channel=samples_per_chunk,
            )

            async def send(message: dict[str, Any]) -> None:
                await asyncio.wait_for(
                    connection.ws.send_str(json.dumps(message)), self._conn_options.timeout
                )

            async def send_audio(frames: list[rtc.AudioFrame]) -> None:
                for frame in frames:
                    audio_bytes = frame.data.tobytes()
                    padded = 0.0
                    if assemblyai_external and len(audio_bytes) < samples_per_chunk * 2:
                        # AssemblyAI requires at least 50 ms even for a flushed tail.
                        padded = (samples_per_chunk * 2 - len(audio_bytes)) / (
                            2 * connection.options.sample_rate
                        )
                        audio_bytes = audio_bytes.ljust(samples_per_chunk * 2, b"\0")
                    await send(
                        {
                            "type": "input_audio",
                            "audio": base64.b64encode(audio_bytes).decode("utf-8"),
                        }
                    )
                    connection.sent_duration += frame.duration
                    if padded:
                        connection.padding.append((connection.sent_duration, padded))
                        connection.sent_duration += padded
                    self._speech_duration += frame.duration
                    if assemblyai_external and vad_stream is not None:
                        vad_stream.push_frame(frame)

            try:
                async for ev in self._input_ch:
                    if isinstance(ev, rtc.AudioFrame):
                        if vad_stream is not None and not assemblyai_external:
                            vad_stream.push_frame(ev)
                        await send_audio(audio_bstream.push(ev.data))
                    elif isinstance(ev, _STTHandoffRequest):
                        if ev.ws is not connection.ws:
                            continue

                        async def flush_audio() -> None:
                            await send_audio(audio_bstream.flush())

                        connection = await self._try_handoff(
                            connection, ev, http_session, start_reader, flush_audio
                        )
                    elif isinstance(ev, _STTControl):
                        # AssemblyAI's VAD only sees audio that has already been written.
                        # Provider events come several times a second, and AssemblyAI closes
                        # on the short chunks a flush for each would make.
                        if ev.message["type"] != "provider.event" and not (
                            assemblyai_external and ev.message["type"] == "session.finalize"
                        ):
                            await send_audio(audio_bstream.flush())
                        if ev.message["type"] == "session.update":
                            connection.pending_updates.append(ev.message["settings"])
                        await send(ev.message)
                    elif isinstance(ev, self._FlushSentinel):
                        flush_turn = (
                            assemblyai_external
                            and vad_stream is None
                            and not (self._input_ch.closed and self._input_ch.empty())
                        )
                        await send_audio(audio_bstream.flush())
                        if flush_turn:
                            await send({"type": "session.finalize"})
                if vad_stream is not None:
                    with contextlib.suppress(RuntimeError):
                        vad_stream.end_input()
                # Set before the write: the gateway can answer the finalize and close while
                # the write is still draining, and that close is the normal end.
                input_ended.set()
                await send({"type": "session.finalize"})
            except (aiohttp.ClientError, ConnectionError, asyncio.TimeoutError) as exc:
                if http_session.closed:
                    return
                if input_ended.is_set():
                    # the gateway may answer the finalize and close while the write still
                    # drains: if its close follows promptly the reader decides; a silent
                    # peer means the finalize was lost
                    nonlocal stop_write_error
                    stop_write_error = exc
                    try:
                        await asyncio.wait_for(peer_closed.wait(), _STOP_WRITE_GRACE)
                        return
                    except asyncio.TimeoutError:
                        pass
                raise APIConnectionError(
                    "LiveKit Inference STT connection closed unexpectedly"
                ) from exc

        async def recv_task(connection: _STTConnection) -> None:
            nonlocal finalize_answered
            ws = connection.ws
            monitor = utils.aio.WebSocketMonitor(
                ws, liveness_timeout=self._conn_options.liveness_timeout
            )
            while True:
                try:
                    msg = await monitor.receive()
                except WebSocketCloseError:
                    peer_closed.set()
                    # once the gateway has answered session.finalize it may hang up with any
                    # code; a failure close before that answer still loses transcripts
                    if input_ended.is_set() and finalize_answered:
                        return
                    raise
                if msg.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    peer_closed.set()
                    if input_ended.is_set() and stop_write_error is not None:
                        if not finalize_answered:
                            raise APIConnectionError(
                                "LiveKit Inference STT finalize write failed"
                            ) from stop_write_error
                        return
                    if input_ended.is_set() or http_session.closed:
                        return
                    raise APIStatusError(
                        message="LiveKit Inference STT connection closed unexpectedly",
                        status_code=ws.close_code or -1,
                        retryable=True,
                    )
                if msg.type != aiohttp.WSMsgType.TEXT:
                    logger.debug(
                        "ignored an unexpected LiveKit STT message",
                        extra={"message_type": msg.type},
                    )
                    continue
                data = json.loads(msg.data)
                kind = data.get("type")
                if kind == "session.updated":
                    if not connection.pending_updates or data.get("success") is not True:
                        connection.update_uncertain = True
                    if connection.pending_updates:
                        settings = connection.pending_updates.popleft()
                        if data.get("success") is True:
                            connection.apply_update(settings)
                    connection.updates_changed.set()
                    continue
                if kind == "session.handoff.request":
                    handoff_id = data.get("handoff_id")
                    if (
                        isinstance(handoff_id, str)
                        and handoff_id
                        and connection.handoff is None
                        and connection is self._connection
                        and not self._input_ch.closed
                    ):
                        request = _STTHandoffRequest(
                            ws, handoff_id, asyncio.get_running_loop().time() + HANDOFF_TIMEOUT
                        )
                        connection.handoff = request
                        self._input_ch.send_nowait(cast(Any, request))
                    continue
                if kind == "session.handoff.abort":
                    handoff = connection.handoff
                    if handoff is not None and data.get("handoff_id") == handoff.handoff_id:
                        handoff.aborted.set()
                    continue
                if kind == "session.created" or (
                    isinstance(kind, str) and kind.startswith("session.handoff.")
                ):
                    connection.events.put_nowait(data)
                    continue
                if connection is not self._connection:
                    raise APIConnectionError("replacement STT session was refused")
                if kind in ("interim_transcript", "preflight_transcript", "final_transcript"):
                    with contextlib.suppress(utils.aio.SleepFinished):
                        transcript_timeout.reset(
                            FINAL_TRANSCRIPT_INACTIVITY_TIMEOUT
                            if kind == "final_transcript"
                            else None
                        )
                if kind == "start_of_speech":
                    self._process_start_of_speech()
                elif kind == "interim_transcript":
                    self._process_transcript(data, is_final=False)
                elif kind == "preflight_transcript":
                    self._process_preflight_transcript(data)
                elif kind == "final_transcript":
                    if input_ended.is_set():
                        finalize_answered = True
                    self._process_transcript(data, is_final=True)
                elif kind == "session.closed":
                    session_closed.add(id(ws))
                    if not input_ended.is_set():
                        raise APIStatusError(
                            message="LiveKit Inference STT session closed before input ended",
                            status_code=-1,
                            retryable=True,
                        )
                    return
                elif kind == "error":
                    logger.error(
                        "received error from LiveKit Inference STT", extra={"lk.pii.event": data}
                    )
                    raise APIError(
                        "LiveKit Inference STT returned an error",
                        body={"code": data.get("code", -1)},
                        retryable=not input_ended.is_set(),
                    )
                if kind in (
                    "start_of_speech",
                    "interim_transcript",
                    "preflight_transcript",
                    "final_transcript",
                    "session.finalized",
                ):
                    self._mark_provider_progress()

        def start_reader(connection: _STTConnection) -> None:
            connection.reader = asyncio.create_task(recv_task(connection))

        async def receive_until_complete() -> None:
            # A handoff swaps self._connection and starts a new reader; a replaced reader's
            # outcome belongs to the connection it read, so only the current one counts.
            inactivity = asyncio.create_task(wait_for_inactivity())
            try:
                while True:
                    connection = self._connection
                    assert connection is not None and connection.reader is not None
                    done, _ = await asyncio.wait(
                        (connection.reader, inactivity), return_when=asyncio.FIRST_COMPLETED
                    )
                    # An active reader failure takes precedence over a simultaneous timeout.
                    if (
                        connection is self._connection
                        and connection.reader in done
                        and (inactivity not in done or not connection.reader.cancelled())
                    ):
                        connection.reader.result()
                        return
                    if inactivity in done:
                        return
            finally:
                await utils.aio.gracefully_cancel(inactivity)

        try:
            options = replace(
                self._initial_options, extra_kwargs=dict(self._initial_options.extra_kwargs)
            )
            # Warn only: _connect_ws drops the hint from the wire copy, and the
            # connection's options keep it for a later language that can use it.
            self._guard_language_hint(dict(options.extra_kwargs), options)
            ws = await self._connect_ws(http_session, opts=options, session_keyterms=[])
            self._connection = connection = _STTConnection(ws, options)
            self._ws = ws
            start_reader(connection)
            background = []
            if vad_stream is not None:
                background.append(asyncio.create_task(self._vad_finalize_task(vad_stream)))
            # the gateway gives no completion guarantee after session.finalize, so the drain
            # is best effort: it ends on transcript inactivity or final_response_timeout
            await self._run_connection_tasks(
                asyncio.create_task(send_task(connection)),
                asyncio.create_task(receive_until_complete()),
                background=background,
                drain_started=input_ended,
                require_completion=False,
            )
        finally:
            transcript_timeout.cancel()
            closing_connection = self._connection
            self._connection = None
            self._ws = None
            if closing_connection is not None:
                # Updates still in the input queue reach the replacement after the audio
                # queued ahead of them, so it starts from what this connection consumed.
                self._initial_options = closing_connection.consumed_options()
                if (
                    id(closing_connection.ws) not in session_closed
                    and not closing_connection.ws.closed
                ):
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(
                            closing_connection.ws.send_str(json.dumps({"type": "session.close"})),
                            _STT_CLOSE_TIMEOUT,
                        )
                await self._close_connection(closing_connection)
            if vad_stream is not None:
                await vad_stream.aclose()

    async def _connect_ws(
        self,
        http_session: aiohttp.ClientSession,
        *,
        opts: STTOptions | None = None,
        session_keyterms: list[str] | None = None,
        handoff_probe_id: str | None = None,
    ) -> aiohttp.ClientWebSocketResponse:
        """Connect to the LiveKit Inference STT WebSocket."""
        current_options = opts is None
        opts = opts or self._opts
        # the payload is built from a copy: the stream keeps the caller's hint, so a later
        # model or language that can use it sends it again
        extra = dict(opts.extra_kwargs)
        if current_options:
            self._guard_language_hint(extra)
        else:
            _drop_ineffective_language_hint(opts.model, opts.language, extra, warn=False)
        params: dict[str, Any] = {
            "handoff_protocol": 2,
            "settings": {
                "sample_rate": str(opts.sample_rate),
                "encoding": opts.encoding,
                # merge the framework session keyterms into the user's extra_kwargs keyterm key
                "extra": {
                    **extra,
                    **(
                        _keyterms_extra_for_model(
                            opts.model,
                            extra_kwargs=extra,
                            session_keyterms=session_keyterms
                            if session_keyterms is not None
                            else self._stt._session_keyterms,
                        )
                        or {}
                    ),
                },
            },
        }
        if handoff_probe_id is not None:
            params["handoff_probe"] = {"handoff_id": handoff_probe_id}

        if opts.model and opts.model != "auto":
            params["model"] = opts.model

        if opts.language:
            params["settings"]["language"] = opts.language

        if opts.fallback:
            models = [
                {"model": m.get("model"), "extra": m.get("extra_kwargs")} for m in opts.fallback
            ]
            params["fallback"] = {"models": models}

        if opts.conn_options:
            params["connection"] = {
                "timeout": opts.conn_options.timeout,
                "retries": opts.conn_options.max_retry,
            }

        base_url = opts.base_url
        if base_url.startswith(("http://", "https://")):
            base_url = base_url.replace("http", "ws", 1)
        headers = {
            **self._extra_headers,
            **get_inference_headers(region_restriction=opts.region_restriction),
            "Authorization": f"Bearer {create_access_token(opts.api_key, opts.api_secret)}",
        }
        session_id = headers.get(HEADER_SESSION_ID)
        ws: aiohttp.ClientWebSocketResponse | None = None
        connected = False
        try:
            ws = await asyncio.wait_for(
                http_session.ws_connect(
                    f"{base_url}/stt?{urlencode({'model': opts.model})}",
                    headers=headers,
                    autoping=False,
                ),
                self._conn_options.timeout,
            )
            params["type"] = "session.create"
            await asyncio.wait_for(ws.send_str(json.dumps(params)), self._conn_options.timeout)
            if session_id is not None:
                self._request_id = session_id
            connected = True
        except aiohttp.ClientResponseError as e:
            raise create_api_error_from_response(e) from e
        except asyncio.TimeoutError as e:
            raise APITimeoutError("LiveKit Inference STT connection timed out.") from e
        except aiohttp.ClientConnectorError as e:
            raise APIConnectionError("failed to connect to LiveKit Inference STT") from e
        finally:
            if ws is not None and not connected:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(ws.close(), _STT_CLOSE_TIMEOUT)
        assert ws is not None
        return ws

    def _session_time(self, provider_time: float) -> float:
        connection = self._connection
        if connection is not None:
            provider_time = connection.input_time(provider_time)
        return self.start_time_offset + provider_time

    def _build_speech_data(self, data: dict) -> stt.SpeechData:
        language = LanguageCode(data.get("language", self._opts.language or "en"))
        words = data.get("words", []) or []
        # The gateway carries provider-specific data on the `extra` field
        # of the transcript message. We surface it on SpeechData.metadata
        extra = data.get("extra")
        metadata = extra if isinstance(extra, dict) and extra else None
        return stt.SpeechData(
            language=language,
            start_time=self._session_time(data.get("start", 0)),
            end_time=self._session_time(data.get("start", 0) + data.get("duration", 0)),
            confidence=data.get("confidence", 1.0),
            text=data.get("transcript", ""),
            speaker_id=data.get("speaker_id"),
            words=[
                TimedString(
                    text=word.get("word", ""),
                    start_time=self._session_time(word.get("start", 0)),
                    end_time=self._session_time(word.get("end", 0)),
                    start_time_offset=self.start_time_offset,
                    confidence=word.get("confidence", 0.0),
                    speaker_id=word.get("speaker_id"),
                )
                for word in words
            ],
            metadata=metadata,
        )

    def _process_preflight_transcript(self, data: dict) -> None:
        text = data.get("transcript", "")
        if not text or not self._speaking:
            return

        speech_data = self._build_speech_data(data)
        request_id = data.get("request_id", self._request_id)
        event = stt.SpeechEvent(
            type=stt.SpeechEventType.PREFLIGHT_TRANSCRIPT,
            request_id=request_id,
            alternatives=[speech_data],
        )
        self._event_ch.send_nowait(event)

    def _process_start_of_speech(self) -> None:
        """Onset reported by a provider that detects it server-side (e.g. Cartesia Ink-2).

        Without this the first transcript has to stand in for onset, which lands about
        800ms late because it waits for a word to be decoded.
        """
        if self._speaking:
            return
        self._speaking = True
        self._event_ch.send_nowait(stt.SpeechEvent(type=stt.SpeechEventType.START_OF_SPEECH))

    def _process_transcript(self, data: dict, is_final: bool) -> None:
        request_id = data.get("request_id", self._request_id)
        text = data.get("transcript", "")

        if not text and not is_final:
            return
        if text:
            self._process_start_of_speech()

        speech_data = self._build_speech_data(data)

        if is_final:
            if self._speech_duration > 0:
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.RECOGNITION_USAGE,
                        request_id=request_id,
                        recognition_usage=stt.RecognitionUsage(
                            audio_duration=self._speech_duration,
                        ),
                    )
                )
                self._speech_duration = 0

            # An empty flush result can account for trailing silence without
            # starting another turn after the previous final already ended it.
            if not text and not self._speaking:
                return

            event = stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                request_id=request_id,
                alternatives=[speech_data],
            )
            self._event_ch.send_nowait(event)

            if self._speaking:
                self._speaking = False
                end_alternatives = []
                # speech_data.end_time uses start + duration. Some providers report
                # billed audio duration (e.g. Ink-2), so use word timing for EOS.
                if (words := data.get("words")) and (last_word_end := words[-1].get("end", 0)) > 0:
                    end_alternatives = [
                        replace(speech_data, end_time=self._session_time(last_word_end))
                    ]
                end_event = stt.SpeechEvent(
                    type=stt.SpeechEventType.END_OF_SPEECH,
                    alternatives=end_alternatives,
                )
                self._event_ch.send_nowait(end_event)
                self._on_end_of_speech()
        else:
            event = stt.SpeechEvent(
                type=stt.SpeechEventType.INTERIM_TRANSCRIPT,
                request_id=request_id,
                alternatives=[speech_data],
            )
            self._event_ch.send_nowait(event)
