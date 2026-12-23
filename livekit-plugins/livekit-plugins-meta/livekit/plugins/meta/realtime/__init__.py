# Copyright 2023 LiveKit, Inc.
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

"""Meta Muse Realtime Voice speech-to-speech for LiveKit Agents."""

from .inference_realtime_model import InferenceRealtimeModel
from .realtime_model import (
    DEFAULT_MODEL,
    DEFAULT_URL,
    Delegation,
    RealtimeModel,
    RealtimeSession,
    TurnDetection,
    Voice,
)
from .tools import WebSearch

__all__ = [
    "DEFAULT_MODEL",
    "DEFAULT_URL",
    "Delegation",
    "InferenceRealtimeModel",
    "RealtimeModel",
    "RealtimeSession",
    "TurnDetection",
    "Voice",
    "WebSearch",
]

# Cleanup docs of unexported modules.
_module = dir()
NOT_IN_ALL = [name for name in _module if name not in __all__]

__pdoc__ = {}
for name in NOT_IN_ALL:
    __pdoc__[name] = False
