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

"""Sophon-Realtime plugin for LiveKit Agents.

Self-hosted, full-duplex speech-to-speech: run the model on your own GPU and use it as the
realtime model of a LiveKit agent. See https://github.com/adventists-ai/sophon-realtime.
"""

from livekit.agents import Plugin

from .log import logger
from .realtime import DEFAULT_MODEL, DEFAULT_VOICE, LiveModel, RealtimeModel
from .version import __version__

__all__ = ["RealtimeModel", "LiveModel", "DEFAULT_MODEL", "DEFAULT_VOICE", "__version__"]


class SophonPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(SophonPlugin())
