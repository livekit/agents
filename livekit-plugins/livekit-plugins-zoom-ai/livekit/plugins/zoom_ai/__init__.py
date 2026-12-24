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

"""Zoom AI plugin for LiveKit Agents.

Speech-to-text with Zoom Scribe: ``STT()`` streams over Scribe Live and
``STT(mode="fast")`` transcribes one utterance per request with Scribe Fast.

Text-to-speech with Zoom TTS: ``TTS()``.

Decisions with Zoom Decisions: ``DecisionModel()``.

Speech-to-speech with Zoom Voice Agent: ``realtime.RealtimeModel()``.

See https://developers.zoom.us/docs/ai-services/ for more information.
"""

from . import realtime
from .decision_model import DecisionModel, DecisionModels
from .stt import STT, SpeechStream
from .tts import TTS, ChunkedStream, TTSVoices
from .version import __version__

__all__ = [
    "STT",
    "SpeechStream",
    "TTS",
    "ChunkedStream",
    "TTSVoices",
    "DecisionModel",
    "DecisionModels",
    "realtime",
    "__version__",
]

from livekit.agents import Plugin

from .log import logger


class ZoomAIPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(ZoomAIPlugin())

# Cleanup docs of unexported modules
_module = dir()
NOT_IN_ALL = [m for m in _module if m not in __all__]

__pdoc__ = {}

for n in NOT_IN_ALL:
    __pdoc__[n] = False
