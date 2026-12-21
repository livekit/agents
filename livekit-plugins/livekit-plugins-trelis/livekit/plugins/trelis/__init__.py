# Copyright 2026 LiveKit, Inc.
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

"""Trelis Speech API plugin for LiveKit Agents.

Provides Streaming STT, Streaming TTS, Conversational LLM configuration,
and the unified speech-to-speech Voice Agent over ``https://api.trelis.com``.

See https://trelis.com/api/ for API documentation.
"""

from . import realtime
from .llm import ConversationalGemmaConfig, create_llm
from .stt import (
    STT,
    RecognizeStream,
    SpeechEvent,
    SpeechEventType,
    map_trelis_asr_event,
)
from .tts import TTS, ChunkedStream, default_sample_rate_for_model
from .version import __version__

__all__ = [
    "STT",
    "TTS",
    "ChunkedStream",
    "ConversationalGemmaConfig",
    "RecognizeStream",
    "SpeechEvent",
    "SpeechEventType",
    "__version__",
    "create_llm",
    "default_sample_rate_for_model",
    "map_trelis_asr_event",
    "realtime",
]

from livekit.agents import Plugin

from .log import logger


class TrelisPlugin(Plugin):
    """LiveKit plugin registration entry point for Trelis Speech API services."""

    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__ or "livekit.plugins.trelis", logger)


Plugin.register_plugin(TrelisPlugin())

# Cleanup docs of unexported modules
_module = dir()
NOT_IN_ALL = [m for m in _module if m not in __all__]

__pdoc__ = {}

for n in NOT_IN_ALL:
    __pdoc__[n] = False
