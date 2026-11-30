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

"""callyour.ai virtual avatar plugin for LiveKit Agents

See https://api.callyour.ai/llms.txt for the API, avatars and prices.
"""

from .api import CallyouraiAPI, CallyouraiAPIError, CallyouraiError, CallyouraiException
from .avatar import ACTIONS, MOODS, AvatarSession
from .version import __version__

__all__ = [
    "ACTIONS",
    "MOODS",
    "AvatarSession",
    "CallyouraiAPI",
    "CallyouraiAPIError",
    "CallyouraiError",
    "CallyouraiException",
    "__version__",
]

from livekit.agents import Plugin

from .log import logger


class CallyouraiPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(CallyouraiPlugin())
