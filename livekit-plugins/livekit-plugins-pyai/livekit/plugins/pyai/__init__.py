"""PyAI (Hear + Speak) plugin for LiveKit Agents.

from livekit.plugins import pyai

session = AgentSession(
    stt=pyai.STT(),
    llm=llm,
    tts=pyai.TTS(voice="stock_emma_en_gb"),
    vad=vad,
)
"""

from livekit.agents import Plugin

from .log import logger
from .stt import STT
from .tts import TTS
from .version import __version__

# Preserve the aliases from the standalone package.
PyAISTT = STT
PyAITTS = TTS

__all__ = ["STT", "TTS", "PyAISTT", "PyAITTS", "__version__"]

Plugin.register_plugin(Plugin(__name__, __version__, __package__, logger))
