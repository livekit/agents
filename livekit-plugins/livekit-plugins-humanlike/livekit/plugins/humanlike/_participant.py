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

"""A publish-only LiveKit connection owned by one avatar session."""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable
from datetime import timedelta

from livekit import api, rtc
from livekit.agents import get_job_context
from livekit.agents.types import ATTRIBUTE_PUBLISH_ON_BEHALF

from .api import HumanlikeException


class VideoParticipant:
    def __init__(self, agent_room: rtc.Room, on_lost: Callable[[], None]) -> None:
        self.identity = f"humanlike-avatar-{uuid.uuid4().hex}"
        self.room = rtc.Room()
        self._agent_room = agent_room
        self._on_lost = on_lost
        self._url = os.getenv("LIVEKIT_URL", "")
        if not self._url:
            raise HumanlikeException("Set LIVEKIT_URL to the agent's LiveKit server for video")
        self._listening = False

    async def token(self) -> str:
        """Check job credentials before asking Humanlike to start metering."""
        grants = api.VideoGrants(
            room_join=True,
            room=self._agent_room.name,
            can_publish=True,
            can_publish_sources=["camera", "microphone"],
            can_subscribe=False,
            can_publish_data=False,
        )
        attributes = {ATTRIBUTE_PUBLISH_ON_BEHALF: self._agent_room.local_participant.identity}
        ttl = timedelta(minutes=5)
        ctx = get_job_context(required=False)
        # Earlier Agents releases require server credentials even inside a job.
        if ctx is not None and hasattr(ctx, "create_participant_token"):
            return await ctx.create_participant_token(
                identity=self.identity,
                kind="agent",
                name="Humanlike",
                attributes=attributes,
                grants=grants,
                ttl=ttl,
            )
        if not os.getenv("LIVEKIT_API_KEY") or not os.getenv("LIVEKIT_API_SECRET"):
            raise HumanlikeException(
                "Set LIVEKIT_API_KEY and LIVEKIT_API_SECRET for video without a job token issuer"
            )
        return (
            api.AccessToken()
            .with_identity(self.identity)
            .with_name("Humanlike")
            .with_kind("agent")
            .with_grants(grants)
            .with_attributes(attributes)
            .with_ttl(ttl)
            .to_jwt()
        )

    def _disconnected(self, *_: object) -> None:
        self._on_lost()

    async def connect(self, token: str) -> None:
        self._agent_room.on("disconnected", self._disconnected)
        self.room.on("disconnected", self._disconnected)
        self._listening = True
        if not self._agent_room.isconnected():
            raise HumanlikeException("Agent disconnected before the avatar could join")
        await self.room.connect(self._url, token, options=rtc.RoomOptions(auto_subscribe=False))
        if (
            self.room.name != self._agent_room.name
            or self.room.local_participant.identity != self.identity
        ):
            raise HumanlikeException("Unexpected LiveKit avatar participant or room")

    async def aclose(self) -> None:
        if self._listening:
            self._agent_room.off("disconnected", self._disconnected)
            self.room.off("disconnected", self._disconnected)
            self._listening = False
            await self.room.disconnect()
