import importlib
import importlib.util
import sys
import threading
from typing import TYPE_CHECKING, Any

from ._realtime_models import (
    DuplexModels,
    FishAudioRealtimeModels,
    GoogleDuplexModels,
    GoogleRealtimeModels,
    OpenAIRealtimeModels,
    RealtimeModels,
    RimeRealtimeModels,
    TranslationModels,
    XAIRealtimeModels,
    is_duplex_model,
    is_realtime_model,
    is_translation_model,
)
from ._utils import InferenceClass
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

if TYPE_CHECKING:
    # not in __all__: a star import would fail without the google plugin
    from livekit.plugins.google.realtime import GeminiRealtime as GeminiRealtime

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
    if name == "GeminiRealtime":
        # the google plugin owns the Gemini Live client, and this package does not depend on it
        try:
            from livekit.plugins.google.realtime import GeminiRealtime
        except ImportError as e:
            raise ImportError(
                "inference.GeminiRealtime needs livekit-plugins-google: "
                'pip install "livekit-agents[google]"'
            ) from e
        except RuntimeError as e:
            # a plugin registers itself on its first import, which only the main thread may do
            raise RuntimeError(
                "inference.GeminiRealtime was first used off the main thread: import "
                "livekit.plugins.google on the main thread first"
            ) from e
        return GeminiRealtime
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# plugins that a class of this package imports on its first use
_LAZY_PLUGINS = ("livekit.plugins.google",)


def _preload_plugins() -> None:
    """Import the installed plugins this package loads lazily, if on the main thread.

    A plugin registers itself on its first import, which raises off the main thread, so a job
    on a thread executor would otherwise fail the first time it used one of these classes.
    """
    if threading.current_thread() is not threading.main_thread():
        return
    for name in _LAZY_PLUGINS:
        if name in sys.modules:
            continue
        try:
            if importlib.util.find_spec(name) is not None:
                importlib.import_module(name)
        except Exception:
            # the first real use reports a proper error
            from ..log import logger

            logger.debug("failed to preload plugin", exc_info=True, extra={"plugin": name})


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
    "VADModels",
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
    "GoogleRealtimeModels",
    "XAIRealtimeModels",
    "RimeRealtimeModels",
    "FishAudioRealtimeModels",
    "DuplexModels",
    "GoogleDuplexModels",
    "TranslationModels",
    "is_realtime_model",
    "is_duplex_model",
    "is_translation_model",
    "llm_from_model_string",
    "responses",
]
