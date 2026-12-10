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

from .full_duplex_tts import FullDuplexTTS, speaker_tag
from .log import logger
from .models import FullDuplexTTSJsonConfig
from .stt import (
    STT,
    PreflightTrigger,
    SpeechStream,
    STTJsonConfig,
    STTKeywords,
)
from .tts import TTS
from .version import __version__

__all__ = [
    "FullDuplexTTS",
    "FullDuplexTTSJsonConfig",
    "speaker_tag",
    "PreflightTrigger",
    "STT",
    "STTJsonConfig",
    "STTKeywords",
    "SpeechStream",
    "logger",
    "TTS",
    "__version__",
]

from livekit.agents import Plugin


class GradiumPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__)


Plugin.register_plugin(GradiumPlugin())

# Cleanup docs of unexported modules
_module = dir()
NOT_IN_ALL = [m for m in _module if m not in __all__]

__pdoc__ = {}

for n in NOT_IN_ALL:
    __pdoc__[n] = False
