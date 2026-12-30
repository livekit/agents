"""FonadaLabs plugin for LiveKit Agents

Text-to-Speech (Klone V3 Flash) and Speech-to-Text (Komet v4 / Kapture 3.1)
for Indian languages via the FonadaLabs API.
See https://fonadalabs.ai/docs for more information.
"""

from .models import (
    KAPTURE_LANGUAGES,
    KLONE_V3_FLASH_LANGUAGES,
    KOMET_V4_LANGUAGES,
    STTLanguages,
    STTModels,
    STTModes,
    TTSFlashLanguages,
    TTSModels,
)
from .stt import STT
from .tts import TTS, SynthesizeStream
from .version import __version__

__all__ = [
    "KAPTURE_LANGUAGES",
    "KLONE_V3_FLASH_LANGUAGES",
    "KOMET_V4_LANGUAGES",
    "STT",
    "TTS",
    "STTLanguages",
    "STTModels",
    "STTModes",
    "SynthesizeStream",
    "TTSFlashLanguages",
    "TTSModels",
    "__version__",
]

from livekit.agents import Plugin

from .log import logger


class FonadaLabsPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(FonadaLabsPlugin())

# Cleanup docs of unexported modules
_module = dir()
NOT_IN_ALL = [m for m in _module if m not in __all__]

__pdoc__ = {}

for n in NOT_IN_ALL:
    __pdoc__[n] = False
