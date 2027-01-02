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

"""Mark a connected agent for browser rendering without replacing its room audio."""

from __future__ import annotations

import os

from livekit import rtc
from livekit.agents import AgentSession, get_job_context
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession

from .api import check, validate_ids

ATTRIBUTE_ENABLED = "kasamila.enabled"
ATTRIBUTE_RENDER = "kasamila.render"
ATTRIBUTE_AVATAR_ID = "kasamila.avatar_id"
ATTRIBUTE_TEMPLATE_CODE = "kasamila.template_code"


class AvatarSession(BaseAvatarSession):
    """Advertise the connected local agent. Keep the normal AgentSession audio output."""

    def __init__(self, *, avatar_id: str | None = None, template_code: str | None = None) -> None:
        super().__init__()
        self.avatar_id = avatar_id if avatar_id is not None else os.getenv("KASAMILA_AVATAR_ID", "")
        self.template_code = (
            template_code
            if template_code is not None
            else os.getenv("KASAMILA_TEMPLATE_CODE", "001")
        )
        validate_ids(self.avatar_id, self.template_code)
        self._bound: rtc.Room | None = None

    @property
    def provider(self) -> str:
        return "kasamila"

    @property
    def avatar_identity(self) -> str:
        if self._bound is None or not self._bound.isconnected():
            return ""
        return self._bound.local_participant.identity

    def participant_attributes(self) -> dict[str, str]:
        """Only public identifiers go into LiveKit attributes."""
        return {
            ATTRIBUTE_ENABLED: "1",
            ATTRIBUTE_RENDER: "browser",
            ATTRIBUTE_AVATAR_ID: self.avatar_id,
            ATTRIBUTE_TEMPLATE_CODE: self.template_code,
        }

    async def start(self, agent_session: AgentSession, room: rtc.Room) -> None:
        """Call after ctx.connect(). No avatar worker or audio-output override is needed."""
        check(room.isconnected(), "Call await ctx.connect() before avatar.start()")
        check(self._bound is None, "Avatar already started")
        await room.local_participant.set_attributes(self.participant_attributes())
        self._bound = room
        ctx = get_job_context(required=False)
        if ctx is not None:
            ctx.add_shutdown_callback(self.aclose)

    async def wait_for_join(self, *, timeout: float | None = 30.0) -> None:
        """The publishing agent itself is present after start. There is no second participant."""
        check(self.avatar_identity, "Avatar is not connected")

    async def aclose(self) -> None:
        """Clear this plugin's attributes without removing the agent from the room."""
        room, self._bound = self._bound, None
        if room is not None and room.isconnected():
            await room.local_participant.set_attributes(
                dict.fromkeys(self.participant_attributes(), "")
            )
