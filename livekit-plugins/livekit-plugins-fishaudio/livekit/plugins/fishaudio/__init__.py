"""Fish Audio plugin for LiveKit Agents

See https://docs.fish.audio for more information.

Environment variables used:
- `FISH_API_KEY` for authentication (required)
"""

from livekit.agents import Plugin

from . import realtime
from .echo_cancellation import enable_echo_cancellation
from .log import logger
from .models import (
    ConverseLanguages,
    LatencyMode,
    MP3Bitrate,
    OpusBitrate,
    OutputFormat,
    RealtimeClock,
    RealtimeModels,
    STTModels,
    TTSModels,
    TurnDetectionMode,
)
from .stt import STT, SpeechStream
from .tts import TTS
from .version import __version__

__all__ = [
    "STT",
    "SpeechStream",
    "STTModels",
    "TurnDetectionMode",
    "TTS",
    "TTSModels",
    "OutputFormat",
    "LatencyMode",
    "MP3Bitrate",
    "OpusBitrate",
    "ConverseLanguages",
    "enable_echo_cancellation",
    "realtime",
    "RealtimeModels",
    "RealtimeClock",
    "__version__",
]


class FishAudioPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__ or "", logger)


Plugin.register_plugin(FishAudioPlugin())

# Cleanup docs of unexported modules
_module = dir()
NOT_IN_ALL = [m for m in _module if m not in __all__]

__pdoc__ = {}

for n in NOT_IN_ALL:
    __pdoc__[n] = False
