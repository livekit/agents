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

"""Kasamila virtual avatar plugin for LiveKit Agents.

Kasamila renders a speech-driven avatar in the visitor's browser. This
plugin advertises the agent participant and provides the server helper
that mints short-lived Runtime session tokens.

See https://www.kasamila.com and
https://github.com/kasamila/kasamila-dev/tree/main/examples/realtime-integrations/livekit.
"""

from livekit.agents import Plugin

from .api import KasamilaAPI, KasamilaException
from .avatar import (
    ATTRIBUTE_AVATAR_ID,
    ATTRIBUTE_ENABLED,
    ATTRIBUTE_RENDER,
    ATTRIBUTE_TEMPLATE_CODE,
    AvatarSession,
)
from .log import logger
from .version import __version__

__all__ = [
    "ATTRIBUTE_AVATAR_ID",
    "ATTRIBUTE_ENABLED",
    "ATTRIBUTE_RENDER",
    "ATTRIBUTE_TEMPLATE_CODE",
    "AvatarSession",
    "KasamilaAPI",
    "KasamilaException",
    "__version__",
]


class KasamilaPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(KasamilaPlugin())
