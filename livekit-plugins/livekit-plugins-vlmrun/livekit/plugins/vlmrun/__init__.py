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

"""VLM Run plugin for LiveKit Agents

VLM Run's realtime vision models on the gateway's WebSocket API, as an LLM (``vlmrun.LLM``)
and as a realtime model, and typed decisions through its System One API.

``vlmrun.LLM`` replaced the 1.9.x HTTP chat-completions class, which is now
``openai.LLM.with_vlmrun()`` from ``livekit-plugins-openai``.
"""

from . import realtime
from .decision_model import DecisionModel
from .llm import LLM
from .models import ChatModels, DecisionModels, RealtimeModels
from .realtime import RealtimeModel, RealtimeSession
from .version import __version__

__all__ = [
    "RealtimeModel",
    "RealtimeSession",
    "DecisionModel",
    "LLM",
    "ChatModels",
    "DecisionModels",
    "RealtimeModels",
    "realtime",
    "__version__",
]

from livekit.agents import Plugin

from .log import logger


class VLMRunPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(VLMRunPlugin())

# Cleanup docs of unexported modules
_module = dir()
NOT_IN_ALL = [m for m in _module if m not in __all__]

__pdoc__ = {}

for n in NOT_IN_ALL:
    __pdoc__[n] = False
