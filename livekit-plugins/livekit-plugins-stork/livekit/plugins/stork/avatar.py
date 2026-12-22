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

from __future__ import annotations

import asyncio
import os
import re
from urllib.parse import urlsplit

from livekit import rtc
from livekit.agents import NOT_GIVEN, AgentSession, NotGivenOr, get_job_context, utils
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession

from .log import logger

# The participant attribute the frontend reads to know which avatar to draw.
ATTRIBUTE_AVATAR = "stork.avatar"

DEFAULT_AVATAR = "a"
_LIBRARY_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class StorkException(Exception):
    """Exception raised for Stork Live avatar integration errors."""


class AvatarSession(BaseAvatarSession):
    """A Stork Live avatar session.

    Stork Live avatars are drawn by the user's browser, and the lip movement is
    worked out there from the agent's voice. So this plugin starts no avatar
    worker, redirects no audio and needs no API key. The agent keeps publishing
    its voice to the room as usual. The plugin only tells the frontend which
    avatar to draw, through the ``stork.avatar`` attribute on the agent
    participant. The frontend uses the ``stork-live`` npm package to draw it.

    Args:
        avatar: A face from Stork's free library (``"a"`` to ``"h"``), or the
            https address of an avatar file of your own, without its extension.
            Falls back to the ``STORK_AVATAR`` environment variable, then ``"a"``.
    """

    def __init__(self, *, avatar: NotGivenOr[str] = NOT_GIVEN) -> None:
        super().__init__()
        value = avatar if utils.is_given(avatar) else os.environ.get("STORK_AVATAR", DEFAULT_AVATAR)
        self._avatar = _check_avatar(str(value))
        self._publish_task: asyncio.Task[None] | None = None

    @property
    def avatar(self) -> str:
        return self._avatar

    @property
    def avatar_identity(self) -> str:
        # there is no avatar participant: the agent itself carries the attribute
        if self._room is not None and self._room.isconnected():
            return self._room.local_participant.identity
        return ""

    @property
    def provider(self) -> str:
        return "stork"

    async def start(self, agent_session: AgentSession, room: rtc.Room) -> None:
        # The base class waits for an avatar participant and removes it on close.
        # There is none here, so this does not call it.
        job_ctx = get_job_context(required=False)
        if job_ctx is not None:
            job_ctx.add_shutdown_callback(self.aclose)

        self._room = room
        self._agent_session = agent_session

        if room.isconnected():
            await self._publish()
        else:
            room.on("connection_state_changed", self._on_connection_state_changed)

    async def set_avatar(self, avatar: str) -> None:
        """Switch to another avatar. The frontend swaps the face it draws."""
        self._avatar = _check_avatar(avatar)
        if self._room is not None and self._room.isconnected():
            await self._publish()

    async def wait_for_join(self, *, timeout: float | None = 30.0) -> None:
        """Returns at once: no participant joins, the browser draws the avatar."""
        return

    async def aclose(self) -> None:
        room, self._room = self._room, None
        if room is None:
            return
        room.off("connection_state_changed", self._on_connection_state_changed)
        if self._publish_task is not None:
            # a publish still pending would announce the avatar again after it is cleared below
            await utils.aio.cancel_and_wait(self._publish_task)
            self._publish_task = None
        if room.isconnected():
            try:
                await room.local_participant.set_attributes({ATTRIBUTE_AVATAR: ""})
            except Exception:
                logger.debug("could not clear the avatar attribute", exc_info=True)

    async def _publish(self) -> None:
        assert self._room is not None
        await self._room.local_participant.set_attributes({ATTRIBUTE_AVATAR: self._avatar})
        logger.debug("stork avatar announced", extra={"avatar": self._avatar})

    def _on_connection_state_changed(self, state: rtc.ConnectionState.ValueType) -> None:
        if self._room is None or state != rtc.ConnectionState.CONN_CONNECTED:
            return
        self._room.off("connection_state_changed", self._on_connection_state_changed)
        self._publish_task = asyncio.create_task(self._publish())


def _check_avatar(avatar: str) -> str:
    avatar = avatar.strip()
    if _LIBRARY_NAME.match(avatar):
        return avatar
    if avatar.startswith("https://") and len(avatar) <= 500 and not re.search(r"\s", avatar):
        try:
            url = urlsplit(avatar)
        except ValueError as e:
            raise StorkException(f"the avatar address is not a valid URL: {e}") from e
        if "?" in avatar or "#" in avatar or not url.netloc:
            # the browser adds ".json" and ".bin" to the end of the address, so nothing may follow the path
            raise StorkException(
                "the avatar address must not have a query string or fragment; "
                "put the version in the path instead"
            )
        # an avatar is two files, name.json and name.bin; accept the address with or without one
        path = re.sub(r"\.(json|bin)$", "", url.path)
        if not path or path.endswith("/"):
            raise StorkException(
                "the avatar address must end in the name of an avatar file, "
                "such as https://cdn.example/faces/me"
            )
        return re.sub(r"\.(json|bin)$", "", avatar)
    raise StorkException(
        "avatar must be a Stork library face such as 'a', or the https address of your avatar file"
    )
