# Copyright 2025 LiveKit, Inc.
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

"""Akapulu Labs talking-avatar plugin for LiveKit Agents.

See https://docs.akapulu.com for setup. Credentials: ``AKAPULU_API_KEY``,
``AKAPULU_AVATAR_ID``, ``LIVEKIT_URL``, ``LIVEKIT_API_KEY``, ``LIVEKIT_API_SECRET``.
"""

from .avatar import AvatarSession
from .call import (
    LIVEKIT_AVATAR_IDENTITY,
    LIVEKIT_AVATAR_NAME,
    LIVEKIT_BROWSER_IDENTITY,
    LIVEKIT_BROWSER_NAME,
    SAMPLE_RATE,
    SPEAKING_TOPIC,
    STATUS_TOPIC,
    create_akapulu_livekit_call,
    mint_avatar_token,
    mint_participant_token,
    post_akapulu_livekit_session,
)
from .version import __version__

__all__ = [
    "LIVEKIT_AVATAR_IDENTITY",
    "LIVEKIT_AVATAR_NAME",
    "LIVEKIT_BROWSER_IDENTITY",
    "LIVEKIT_BROWSER_NAME",
    "SAMPLE_RATE",
    "SPEAKING_TOPIC",
    "STATUS_TOPIC",
    "AvatarSession",
    "create_akapulu_livekit_call",
    "mint_avatar_token",
    "mint_participant_token",
    "post_akapulu_livekit_session",
    "__version__",
]

from livekit.agents import Plugin

from .log import logger


class AkapuluPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(AkapuluPlugin())
