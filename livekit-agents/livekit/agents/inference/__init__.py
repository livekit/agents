from typing import TYPE_CHECKING, Any

from ._realtime_models import (
    DuplexModels,
    FishAudioRealtimeModels,
    GoogleDuplexModels,
    MetaRealtimeModels,
    OpenAIRealtimeModels,
    RealtimeModels,
    RimeRealtimeModels,
    TranslationModels,
    XAIRealtimeModels,
    is_duplex_model,
    is_realtime_model,
    is_translation_model,
)
from ._utils import InferenceClass, RegionRestriction
from .decision_model import DecisionModel, DecisionModels
from .eot import TurnDetector, TurnDetectorModels, TurnDetectorVersions
from .interruption import (
    AdaptiveInterruptionDetector,
    AgentSpeechEndedEvent,
    AgentSpeechStartedEvent,
    InterruptionDataFrameType,
    InterruptionDetectionError,
    InterruptionDetector,
    InterruptionStream,
    OverlappingSpeechEvent,
    OverlapSpeechEndedEvent,
    OverlapSpeechStartedEvent,
)
from .llm import LLM, LLMModels, LLMStream, llm_from_model_string

from . import responses  # isort: skip  # must follow .llm
from .stt import STT, STTModels
from .tts import TTS, FallbackActivatedEvent, TTSModels
from .vad import VAD, VADModels
from .watermark import WatermarkCheck, WatermarkDetector, WatermarkProvider, WatermarkResult

if TYPE_CHECKING:
    from .avatar import AvatarSession, LemonSliceOptions
    from .realtime import (
        DuplexModel,
        DuplexSession,
        GeminiLiveDuplexModel,
        GeminiLiveDuplexSession,
        RealtimeModel,
        RealtimeSession,
        TranslationModel,
        TranslationModelSession,
    )


# AvatarSession subclasses voice.avatar.AvatarSession. Because this package is
# imported *during* voice package initialization (voice.agent imports
# inference), importing .avatar eagerly here would form a circular import. Load
# it lazily on first attribute access, by which point voice is fully
# initialized. See PEP 562.
def __getattr__(name: str) -> Any:
    if name in ("AvatarSession", "LemonSliceOptions"):
        from . import avatar

        return getattr(avatar, name)
    if name in (
        "RealtimeModel",
        "RealtimeSession",
        "DuplexModel",
        "DuplexSession",
        "GeminiLiveDuplexModel",
        "GeminiLiveDuplexSession",
        "TranslationModel",
        "TranslationModelSession",
    ):
        from . import realtime

        return getattr(realtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "STT",
    "TTS",
    "LLM",
    "VAD",
    "AvatarSession",
    "DecisionModel",
    "DecisionModels",
    "LemonSliceOptions",
    "LLMStream",
    "STTModels",
    "TTSModels",
    "FallbackActivatedEvent",
    "LLMModels",
    "InferenceClass",
    "RegionRestriction",
    "VADModels",
    "WatermarkCheck",
    "WatermarkDetector",
    "WatermarkProvider",
    "WatermarkResult",
    "AdaptiveInterruptionDetector",
    "InterruptionDetector",
    "InterruptionStream",
    "InterruptionDetectionError",
    "OverlappingSpeechEvent",
    "InterruptionDataFrameType",
    "AgentSpeechStartedEvent",
    "AgentSpeechEndedEvent",
    "OverlapSpeechStartedEvent",
    "OverlapSpeechEndedEvent",
    "TurnDetector",
    "TurnDetectorModels",
    "TurnDetectorVersions",
    "RealtimeModel",
    "RealtimeSession",
    "DuplexModel",
    "DuplexSession",
    "GeminiLiveDuplexModel",
    "GeminiLiveDuplexSession",
    "TranslationModel",
    "TranslationModelSession",
    "RealtimeModels",
    "OpenAIRealtimeModels",
    "XAIRealtimeModels",
    "RimeRealtimeModels",
    "FishAudioRealtimeModels",
    "DuplexModels",
    "GoogleDuplexModels",
    "TranslationModels",
    "MetaRealtimeModels",
    "is_realtime_model",
    "is_duplex_model",
    "is_translation_model",
    "llm_from_model_string",
    "responses",
]
