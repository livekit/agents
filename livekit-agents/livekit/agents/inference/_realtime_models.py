from __future__ import annotations

from typing import Literal, get_args

OpenAIRealtimeModels = Literal[
    "openai/gpt-realtime",
    "openai/gpt-realtime-mini",
    "openai/gpt-realtime-2.1",
    "openai/gpt-realtime-2.1-mini",
]

GoogleRealtimeModels = Literal[
    "google/gemini-3.8-live",
    "google/gemini-3.8-live-extended-thinking",
    "google/gemini-4-live",
    "google/gemini-live",
    "google/gemini-live-1",
]

XAIRealtimeModels = Literal[
    "xai/grok-voice",
    "xai/grok-voice-latest",
    "xai/grok-voice-3.0",
]

RimeRealtimeModels = Literal["rime/prism"]

FishAudioRealtimeModels = Literal["fishaudio/realtime-1-mini"]
MetaRealtimeModels = Literal["meta/muse-realtime-voice-1.0"]

RealtimeModels = (
    OpenAIRealtimeModels
    | GoogleRealtimeModels
    | XAIRealtimeModels
    | RimeRealtimeModels
    | FishAudioRealtimeModels
    | MetaRealtimeModels
)

OpenAIDuplexModels = Literal["openai/gpt-live-1", "openai/gpt-live-1.1", "openai/gpt-live-1.2"]

GoogleDuplexModels = Literal["google/gemini-live-duplex-1"]

DuplexModels = OpenAIDuplexModels | GoogleDuplexModels

GoogleTranslationModels = Literal["google/gemini-4-live-translate"]

TranslationModels = GoogleTranslationModels

# retired ids the gateway still accepts; they stay realtime so llm="..." keeps working
DEPRECATED_REALTIME_MODELS: dict[str, str] = {
    "openai/gpt-realtime-2": "openai/gpt-realtime-2.1",
    "openai/gpt-realtime-1.5": "openai/gpt-realtime-2.1",
    "xai/grok-voice-think-fast-2.0": "xai/grok-voice-3.0",
}

_REALTIME_MODEL_IDS: frozenset[str] = frozenset(
    model for literal in get_args(RealtimeModels) for model in get_args(literal)
) | frozenset(DEPRECATED_REALTIME_MODELS)
_DUPLEX_MODEL_IDS: frozenset[str] = frozenset(
    model for literal in get_args(DuplexModels) for model in get_args(literal)
)
_GOOGLE_DUPLEX_MODEL_IDS: frozenset[str] = frozenset(get_args(GoogleDuplexModels))
_TRANSLATION_MODEL_IDS: frozenset[str] = frozenset(get_args(TranslationModels))


def is_meta_realtime_model(model: str) -> bool:
    """Whether a realtime model string is Meta's, which speaks Meta's protocol, not OpenAI's."""
    return model.startswith("meta/")


def is_realtime_model(model: str) -> bool:
    """Whether a LiveKit Inference model string names a realtime (speech-to-speech) model.

    Only the models listed in ``RealtimeModels`` count: a newly released realtime
    model has to be added there before ``llm="..."`` resolves it to a
    ``RealtimeModel``.
    """
    return model in _REALTIME_MODEL_IDS


def is_duplex_model(model: str) -> bool:
    """Whether a LiveKit Inference model string names a full-duplex voice model.

    Only the models listed in ``DuplexModels`` count, as with :func:`is_realtime_model`.
    """
    return model in _DUPLEX_MODEL_IDS


def is_google_duplex_model(model: str) -> bool:
    """Whether a duplex model string names a Gemini Live Duplex model.

    Those speak the Live Interactions API, so they run on ``GeminiLiveDuplexModel`` rather
    than ``DuplexModel``.
    """
    return model in _GOOGLE_DUPLEX_MODEL_IDS


def is_translation_model(model: str) -> bool:
    """Whether a LiveKit Inference model string names a speech-to-speech translation model.

    Only the models listed in ``TranslationModels`` count, as with :func:`is_realtime_model`.
    """
    return model in _TRANSLATION_MODEL_IDS
