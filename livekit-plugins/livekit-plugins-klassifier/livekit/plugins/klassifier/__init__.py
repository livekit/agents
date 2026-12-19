# Copyright 2026 Nevitech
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

"""Klassifier plugin for LiveKit Agents

Speech to text (file transcription and live streaming) and text to speech
with the Klassifier API. See https://klassifier.com for more information.
"""

from .models import STTLanguages, STTModels, TTSEngines, TTSLanguages, TTSVoices
from .stt import STT, SpeechStream
from .tts import TTS, ChunkedStream
from .version import __version__

__all__ = [
    "STT",
    "SpeechStream",
    "TTS",
    "ChunkedStream",
    "STTLanguages",
    "STTModels",
    "TTSEngines",
    "TTSLanguages",
    "TTSVoices",
    "__version__",
]

from livekit.agents import Plugin

from .log import logger


class KlassifierPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(KlassifierPlugin())

# Cleanup docs of unexported modules
_module = dir()
NOT_IN_ALL = [m for m in _module if m not in __all__]

__pdoc__ = {}

for n in NOT_IN_ALL:
    __pdoc__[n] = False
