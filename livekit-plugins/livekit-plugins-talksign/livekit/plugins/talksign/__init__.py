# Copyright 2026 Talksign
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

"""Talksign sign language avatar plugin for LiveKit Agents

An Echo 2.0 avatar signs the agent's replies (ASL by default) as a video track in the room.
See https://developer.talksign.co/docs for more information.
"""

from .avatar import AvatarSession, TalksignException
from .version import __version__

__all__ = [
    "AvatarSession",
    "TalksignException",
    "__version__",
]

from livekit.agents import Plugin

from .log import logger


class TalksignPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(TalksignPlugin())
