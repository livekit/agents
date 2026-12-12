"""Deepslate plugin for LiveKit Agents

Support for the Deepslate realtime speech-to-speech API.
"""

from deepslate.core import ConcurrencyLimitError
from deepslate.core.options import (
    DeepslateModel,
    DeepslateOptions,
    ElevenLabsLocation,
    ElevenLabsTtsConfig,
    HostedTtsConfig,
    HostedTtsMode,
    HostedVoiceCloneConfig,
    VadConfig,
)

from . import realtime
from .realtime import RealtimeModel, RealtimeSession
from .version import __version__

__all__ = [
    "ConcurrencyLimitError",
    "DeepslateModel",
    "DeepslateOptions",
    "ElevenLabsLocation",
    "ElevenLabsTtsConfig",
    "HostedTtsConfig",
    "HostedTtsMode",
    "HostedVoiceCloneConfig",
    "VadConfig",
    "realtime",
    "RealtimeModel",
    "RealtimeSession",
    "__version__",
]

from livekit.agents import Plugin

from .log import logger


class DeepslatePlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(DeepslatePlugin())

# Cleanup docs of unexported modules
_module = dir()
NOT_IN_ALL = [m for m in _module if m not in __all__]

__pdoc__ = {}

for n in NOT_IN_ALL:
    __pdoc__[n] = False
