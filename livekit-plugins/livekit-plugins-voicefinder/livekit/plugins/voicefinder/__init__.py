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

"""Voicefinder plugin for LiveKit Agents

Support for text-to-speech with [Voicefinder](https://voicefinder.io/).

See https://voicefinder.io/en/developers/docs for more information.
"""

from .models import TTSModels, TTSSampleRates
from .tts import TTS, ChunkedStream, PulsarChunkedStream, SynthesizeStream
from .version import __version__

__all__ = [
    "TTS",
    "ChunkedStream",
    "PulsarChunkedStream",
    "SynthesizeStream",
    "TTSModels",
    "TTSSampleRates",
    "__version__",
]

from livekit.agents import Plugin

from .log import logger


class VoicefinderPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(VoicefinderPlugin())

# Cleanup docs of unexported modules
_module = dir()
NOT_IN_ALL = [m for m in _module if m not in __all__]

__pdoc__ = {}

for n in NOT_IN_ALL:
    __pdoc__[n] = False
