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

from __future__ import annotations

import asyncio
import json
import os
import uuid

import aiohttp

from livekit import api, rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    AgentSession,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    NotGivenOr,
    get_job_context,
    utils,
)
from livekit.agents.telemetry.trace_types import ATTR_ERROR_TYPE, ATTR_LK_ERROR
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession, DataStreamAudioOutput
from livekit.agents.voice.room_io import ATTRIBUTE_PUBLISH_ON_BEHALF

from .log import logger

SAMPLE_RATE = 24000
DEFAULT_API_URL = "https://akapulu.com"
_AVATAR_IDENTITY = "akapulu-avatar-agent"
_AVATAR_NAME = "akapulu-avatar-agent"


def _required_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be set by arguments or environment variables")
    return value.strip()


def _required_uuid(value: object, label: str) -> str:
    text = _required_text(value, label)
    try:
        return str(uuid.UUID(text))
    except ValueError as exc:
        raise ValueError(f"{label} must be a UUID") from exc


class AvatarSession(BaseAvatarSession):
    """An Akapulu Labs avatar session."""

    def __init__(
        self,
        *,
        avatar_id: NotGivenOr[str] = NOT_GIVEN,
        session_id: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_identity: str = _AVATAR_IDENTITY,
        avatar_participant_name: str = _AVATAR_NAME,
        show_ai_label: bool = True,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        super().__init__()
        resolved_id = avatar_id if utils.is_given(avatar_id) else os.getenv("AKAPULU_AVATAR_ID")
        self._avatar_id = _required_uuid(resolved_id, "AKAPULU_AVATAR_ID")
        if not isinstance(show_ai_label, bool):
            raise ValueError("show_ai_label must be a boolean")
        self._show_ai_label = show_ai_label
        self._avatar_participant_identity = _required_text(
            avatar_participant_identity, "avatar_participant_identity"
        )
        self._avatar_participant_name = _required_text(
            avatar_participant_name, "avatar_participant_name"
        )
        self._api_url = (
            _required_text(api_url, "api_url") if utils.is_given(api_url) else DEFAULT_API_URL
        ).rstrip("/")
        self._api_key = api_key if utils.is_given(api_key) else os.getenv("AKAPULU_API_KEY")
        self._conn_options = conn_options
        self.session_id: str | None = None
        if utils.is_given(session_id):
            self.session_id = _required_uuid(session_id, "session_id")

    @property
    def avatar_identity(self) -> str:
        return self._avatar_participant_identity

    @property
    def provider(self) -> str:
        return "akapulu"

    async def start(
        self,
        agent_session: AgentSession,
        room: rtc.Room,
        *,
        livekit_url: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_key: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_secret: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        await super().start(agent_session, room)
        if not room.name:
            raise ValueError("livekit room name is missing")

        if self.session_id is None:
            resolved_url = livekit_url if utils.is_given(livekit_url) else os.getenv("LIVEKIT_URL")
            resolved_url = _required_text(resolved_url, "LIVEKIT_URL")
            if not (resolved_url.startswith("wss://") or resolved_url.startswith("ws://")):
                raise ValueError("LIVEKIT_URL must be wss:// or ws://")
            resolved_key = (
                livekit_api_key if utils.is_given(livekit_api_key) else os.getenv("LIVEKIT_API_KEY")
            )
            resolved_secret = (
                livekit_api_secret
                if utils.is_given(livekit_api_secret)
                else os.getenv("LIVEKIT_API_SECRET")
            )
            api_key = _required_text(self._api_key, "AKAPULU_API_KEY")
            avatar_token = await self._mint_avatar_token(
                room=room,
                livekit_api_key=resolved_key,
                livekit_api_secret=resolved_secret,
            )
            self.session_id = await self._post_live_session(
                api_key=api_key,
                room_url=resolved_url,
                room_name=room.name,
                avatar_token=avatar_token,
            )

        logger.info(
            "started akapulu avatar session",
            extra={"session_id": self.session_id, "avatar_id": self._avatar_id},
        )
        agent_session.output.replace_audio_tail(
            DataStreamAudioOutput(
                room=room,
                destination_identity=self._avatar_participant_identity,
                sample_rate=SAMPLE_RATE,
                wait_remote_track=rtc.TrackKind.KIND_VIDEO,
                wait_playback_start=True,
            ),
        )

    async def _mint_avatar_token(
        self,
        *,
        room: rtc.Room,
        livekit_api_key: str | None,
        livekit_api_secret: str | None,
    ) -> str:
        grants = api.VideoGrants(
            room_join=True,
            room=room.name,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=True,
        )
        job_ctx = get_job_context(required=False)
        if job_ctx is not None:
            local_identity = job_ctx.local_participant_identity
            if not isinstance(local_identity, str) or not local_identity:
                raise ValueError("local participant identity is missing")
            return await job_ctx.create_participant_token(
                kind="agent",
                identity=self._avatar_participant_identity,
                name=self._avatar_participant_name,
                grants=grants,
                attributes={ATTRIBUTE_PUBLISH_ON_BEHALF: local_identity},
                api_key=livekit_api_key or None,
                api_secret=livekit_api_secret or None,
            )

        if not room.isconnected():
            raise ValueError("failed to get local participant identity")
        local_identity = room.local_participant.identity
        if not isinstance(local_identity, str) or not local_identity:
            raise ValueError("local participant identity is missing")
        key = _required_text(livekit_api_key, "LIVEKIT_API_KEY")
        secret = _required_text(livekit_api_secret, "LIVEKIT_API_SECRET")
        return (
            api.AccessToken(api_key=key, api_secret=secret)
            .with_kind("agent")
            .with_identity(self._avatar_participant_identity)
            .with_name(self._avatar_participant_name)
            .with_grants(grants)
            .with_attributes({ATTRIBUTE_PUBLISH_ON_BEHALF: local_identity})
            .to_jwt()
        )

    async def _post_live_session(
        self,
        *,
        api_key: str,
        room_url: str,
        room_name: str,
        avatar_token: str,
    ) -> str:
        url = f"{self._api_url}/api/live-sessions/"
        payload = {
            "avatar_id": self._avatar_id,
            "show_ai_label": self._show_ai_label,
            "transport": "livekit",
            "room_url": room_url,
            "room_name": room_name,
            "avatar_token": avatar_token,
        }
        raw = ""
        for attempt in range(self._conn_options.max_retry + 1):
            try:
                async with utils.http_context.open():
                    session = utils.http_context.http_session()
                    async with session.post(
                        url,
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "Content-Type": "application/json",
                        },
                        json=payload,
                        timeout=aiohttp.ClientTimeout(sock_connect=self._conn_options.timeout),
                    ) as response:
                        raw = await response.text()
                        if response.status != 200:
                            raise APIStatusError(
                                "Akapulu API returned an error",
                                status_code=response.status,
                                body=raw,
                            )
            except APIStatusError as exc:
                if not exc.retryable:
                    raise
                logger.warning(
                    "failed to call akapulu api",
                    extra={
                        "error_message": exc.message,
                        "retryable": exc.retryable,
                        "attempt": attempt + 1,
                        "status_code": exc.status_code,
                    },
                )
                if attempt >= self._conn_options.max_retry:
                    raise
                await asyncio.sleep(self._conn_options.retry_interval)
                continue
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                logger.warning(
                    "failed to call akapulu api",
                    extra={
                        "attempt": attempt + 1,
                        ATTR_LK_ERROR: str(exc),
                        ATTR_ERROR_TYPE: type(exc).__name__,
                    },
                )
                if attempt >= self._conn_options.max_retry:
                    raise APIConnectionError("Failed to call Akapulu API") from exc
                await asyncio.sleep(self._conn_options.retry_interval)
                continue
            break
        else:
            raise APIConnectionError("Failed to call Akapulu API")

        try:
            body = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise APIConnectionError(
                "Akapulu API returned an invalid response", retryable=False
            ) from exc
        if not isinstance(body, dict) or "session_id" not in body:
            raise APIConnectionError("Akapulu API response is missing session_id", retryable=False)
        try:
            return str(uuid.UUID(str(body["session_id"])))
        except (TypeError, ValueError) as exc:
            raise APIConnectionError(
                "Akapulu API session_id must be a UUID", retryable=False
            ) from exc
