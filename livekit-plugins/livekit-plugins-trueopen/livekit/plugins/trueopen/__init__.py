"""TrueOpen speech synthesis and chat for LiveKit Agents."""

import logging

from livekit.agents import Plugin

from .services import LLM, TTS
from .version import __version__

__all__ = ["LLM", "TTS", "__version__"]


class TrueOpenPlugin(Plugin):
    """Register the TrueOpen integration."""

    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logging.getLogger(__name__))


Plugin.register_plugin(TrueOpenPlugin())
