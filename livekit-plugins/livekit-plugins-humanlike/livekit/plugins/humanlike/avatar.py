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
import json
import os
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Literal

import aiohttp

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    Agent,
    AgentSession,
    APIConnectOptions,
    APIStatusError,
    get_job_context,
    utils,
)
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession

from ._participant import VideoParticipant
from ._photo import PHOTO_MODEL, photo_url
from ._rooms import LOCO_MODEL, RoomsBridge, video_runtime
from .api import DEFAULT_API_URL, HumanlikeAPI, HumanlikeException
from .log import logger

ATTRIBUTE_RENDER = "humanlike.avatar.render"
RenderMode = Literal["auto", "video", "client"]
_INTERNAL = "humanlike/loco-0"


_TTS_PROVIDERS = {"Azure TTS": "azure", "Cartesia": "cartesia", "ElevenLabs": "elevenlabs"}


def _languages(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if (
        not isinstance(value, Sequence)
        or isinstance(value, str)
        or not 1 <= len(value) <= 12
        or any(
            not isinstance(tag, str)
            or not re.fullmatch(r"[a-zA-Z]{2,3}(?:-[a-zA-Z0-9]{2,8}){0,3}", tag)
            for tag in value
        )
    ):
        raise HumanlikeException(
            "Pass languages as a list of language codes, such as ['en', 'el-GR']"
        )
    return tuple(value)


def _prompt(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > 4000:
        raise HumanlikeException("system_prompt must contain 1 to 4000 characters")
    return value.strip()


def _voice_id(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", value):
        raise HumanlikeException("Invalid TTS voice ID")
    return value


def _configure_voice(
    session: AgentSession,
    provider: str | None,
    voice_id: str | None,
    saved: object,
    languages: tuple[str, ...],
) -> None:
    """Apply voice settings only to the caller's matching TTS before it starts."""
    if voice_id is None and saved is None and provider is None and len(languages) != 1:
        return
    if voice_id is None and saved is not None:
        if not isinstance(saved, dict) or saved.get("provider") not in _TTS_PROVIDERS.values():
            raise HumanlikeException("Invalid Studio voice provider")
        if provider and provider != saved["provider"]:
            raise HumanlikeException("To change a saved voice provider, also supply voice_id")
        provider = saved["provider"]
        voice_id = _voice_id(saved.get("id"))
    tts = getattr(session, "tts", None)
    actual = _TTS_PROVIDERS.get(getattr(tts, "provider", ""))
    update = getattr(tts, "update_options", None)
    if provider is not None and actual != provider:
        raise HumanlikeException(
            f"Expected {provider} as the AgentSession TTS provider. Configure a matching TTS "
            "or set use_saved_voice=False and omit voice overrides."
        )
    if voice_id is None and (len(languages) != 1 or actual is None):
        return
    if actual is None or not callable(update):
        raise HumanlikeException("Configure an Azure, Cartesia or ElevenLabs TTS on AgentSession")
    options = {}
    if voice_id:
        options["voice_id" if actual == "elevenlabs" else "voice"] = voice_id
    if len(languages) == 1:
        tag = languages[0]
        options["language"] = tag if actual == "azure" else tag.split("-")[0].lower()
    update(**options)


def _instructions(agent: Agent, prompt: str | None, languages: tuple[str, ...]) -> str | None:
    if not prompt and not languages:
        return None
    if not isinstance(agent.instructions, str):
        raise HumanlikeException("Use plain text Agent instructions to apply avatar settings")
    parts = [agent.instructions]
    if prompt:
        parts.append(prompt)
    if languages:
        parts.append(
            "Reply in " + languages[0] + "."
            if len(languages) == 1
            else f"Match the caller's language from {', '.join(languages)}. Otherwise reply in {languages[0]}."
        )
    return "\n\n".join(filter(None, parts))


class AvatarSession(BaseAvatarSession[None]):
    """Add a Humanlike avatar to a LiveKit voice agent.

    A catalog or Studio ID selects its own head. Omit the ID for the default head.
    An HTTPS image_url selects HOMO 1 and publishes synchronized video and audio.
    For a Studio ID, select a LOCO head in Studio. An explicit voice_id overrides its
    saved voice on the existing AgentSession TTS. Use a separate TTS instance per job.
    Connect the room before calling start. The agent must be allowed to update its
    own participant attributes. In video mode a linked participant publishes
    camera and microphone tracks. Client mode uses the agent's usual audio.
    """

    def __init__(
        self,
        *,
        avatar_id: str | None = None,
        image_url: str | None = None,
        avatar_provider: str = "humanlike",
        model: str | None = None,
        render: RenderMode = "auto",
        voice_provider: str | None = None,
        voice_id: str | None = None,
        languages: Sequence[str] | None = None,
        system_prompt: str | None = None,
        use_saved_voice: bool = True,
        use_saved_instructions: bool = True,
        api_key: str | None = None,
        api_url: str | None = None,
        start_timeout: float = 30.0,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        super().__init__()
        key = api_key if api_key is not None else os.getenv("HUMANLIKE_API_KEY")
        if not key or not key.strip():
            raise HumanlikeException("Set HUMANLIKE_API_KEY or pass api_key")
        if key.strip().startswith("hk_pub_"):
            raise HumanlikeException("Use a secret key with avatars:write, not a publishable key")
        if avatar_provider != self.provider:
            raise HumanlikeException("This plugin supports avatar_provider='humanlike' only")
        if image_url is not None and avatar_id is not None:
            raise HumanlikeException("Choose image_url or avatar_id")
        self._auto_model = model is None
        if render not in ("auto", "video", "client"):
            raise HumanlikeException("render must be auto, video or client")
        self._requested_render = render
        if model is None:
            model = PHOTO_MODEL if image_url is not None else LOCO_MODEL
        if model not in (LOCO_MODEL, _INTERNAL, PHOTO_MODEL):
            raise HumanlikeException("Expected humanlike/loco-1 or humanlike/homo-1")
        if image_url is not None and model != PHOTO_MODEL:
            raise HumanlikeException("Omit model for image_url. LOCO 1 needs a prepared head.")
        self._image_url = photo_url(image_url) if image_url is not None else None
        if model == PHOTO_MODEL and render == "client":
            raise HumanlikeException("HOMO 1 requires video rendering")
        if model == _INTERNAL and render == "video":
            raise HumanlikeException("This model requires client rendering")
        self._bridge: RoomsBridge | None = None
        self._participant: VideoParticipant | None = None
        self._marker: str | None = None
        if avatar_id is not None and (not isinstance(avatar_id, str) or not avatar_id.strip()):
            raise HumanlikeException("avatar_id cannot be empty")
        if voice_provider is not None and voice_provider not in _TTS_PROVIDERS.values():
            raise HumanlikeException("voice_provider must be azure, cartesia or elevenlabs")
        self._voice_provider = voice_provider
        self._voice_id = _voice_id(voice_id) if voice_id is not None else None
        self._languages = _languages(languages)
        self._system_prompt = _prompt(system_prompt)
        self._use_saved_voice = use_saved_voice
        self._use_saved_instructions = use_saved_instructions
        self._api_key = key.strip()
        self._api_url = api_url or os.getenv("HUMANLIKE_API_URL") or DEFAULT_API_URL
        self._model = model
        self._avatar_id = avatar_id.strip() if avatar_id else None
        if (
            model == PHOTO_MODEL
            and not self._image_url
            and not (self._avatar_id and self._avatar_id.startswith("av_"))
        ):
            raise HumanlikeException("HOMO 1 needs image_url or a saved Studio avatar_id")
        self._start_timeout = start_timeout
        self._conn_options = conn_options
        self._http_session = http_session
        self._client: HumanlikeAPI | None = None
        self._session_id: str | None = None
        self._render: dict[str, Any] | None = None
        self._lock = asyncio.Lock()
        self._closed = False
        self._expiry: asyncio.TimerHandle | None = None
        self._closing: asyncio.Task[None] | None = None

    @property
    def avatar_identity(self) -> str:
        """Identity to subscribe to while the session is active."""
        if self._room and self._participant:
            return self._participant.identity
        return self._room.local_participant.identity if self._room else ""

    @property
    def provider(self) -> str:
        return "humanlike"

    @property
    def session_id(self) -> str | None:
        """The active session ID for support and usage tracking."""
        return self._session_id

    @property
    def model(self) -> str:
        """Model ID selected for this session."""
        return self._model

    @property
    def render_mode(self) -> Literal["client", "video"] | None:
        """Resolved delivery mode of the active session."""
        if self._room is None:
            return None
        return "video" if self._participant else "client"

    @property
    def render(self) -> dict[str, Any] | None:
        """The active client render description, if any."""
        return self._render

    def _client_render(self, view: dict[str, Any], sid: str, studio: bool) -> dict[str, Any]:
        render = view.get("render")
        if (
            not isinstance(render, dict)
            or render.get("session") != sid
            or render.get("renderer") != "loco-1"
            or render.get("v") != 1
        ):
            raise HumanlikeException("Invalid Humanlike render response")
        head = render.get("head")
        if head is not None and (
            not isinstance(head, dict)
            or type(head.get("version")) is not int
            or head["version"] not in (1, 2)
        ):
            raise HumanlikeException("Unexpected LOCO 1 head version")
        if self._avatar_id is not None:
            asset = head or render.get("avatar")
            if studio:
                if (
                    view.get("avatar_id") != self._avatar_id
                    or not isinstance(head, dict)
                    or not isinstance(head.get("id"), str)
                    or not head["id"]
                ):
                    raise HumanlikeException("Unexpected Studio avatar ID or missing head")
            elif not isinstance(asset, dict) or asset.get("id") != self._avatar_id:
                raise HumanlikeException("Unexpected Humanlike avatar ID")
        return render

    async def _select_mode(self, client: HumanlikeAPI, studio: bool) -> Literal["video", "client"]:
        if self._requested_render != "auto":
            return self._requested_render
        if self._model == _INTERNAL:
            return "client"
        if self._avatar_id and not studio:
            entry = await client.catalog_avatar(self._avatar_id, timeout=self._start_timeout)
            modes = entry.get("render_modes")
            if entry.get("model") not in (LOCO_MODEL, _INTERNAL) or not isinstance(modes, list):
                raise HumanlikeException("Invalid Humanlike avatar capabilities")
            if self._auto_model:
                self._model = entry["model"]
            elif self._model != entry["model"]:
                raise HumanlikeException("The selected model does not match the avatar ID")
            if "video" not in modes:
                if "client" not in modes:
                    raise HumanlikeException("No supported render mode for this avatar")
                return "client"
        return "video"

    async def _create_session(
        self, client: HumanlikeAPI, mode: Literal["video", "client"], studio: bool
    ) -> tuple[dict[str, Any], Literal["video", "client"]]:
        body: dict[str, Any] = {
            "model": self._model,
            "render": mode,
            "transport": {"type": "rooms" if mode == "video" else "external"},
        }
        if self._image_url is not None:
            body["avatar"] = {"image_url": self._image_url}
        elif self._avatar_id is not None:
            body["avatar"] = {"id": self._avatar_id}
        try:
            return await client.create_session(body, timeout=self._start_timeout), mode
        except APIStatusError as exc:
            # Studio profiles are private and absent from the shared catalog. Only
            # these explicit pre-billing validation errors permit a different request.
            if not (
                studio and self._model == LOCO_MODEL and mode == "video" and exc.status_code == 422
            ):
                raise
            try:
                error = json.loads(exc.body).get("error") if isinstance(exc.body, str) else None
            except (ValueError, AttributeError):
                error = None
            code = error.get("code") if isinstance(error, dict) else None
            if code == "missing_head" and self._auto_model:
                self._model = PHOTO_MODEL
                body = {**body, "model": PHOTO_MODEL}
            elif code == "render_unsupported" and self._requested_render == "auto":
                mode = "client"
                body = {**body, "render": mode, "transport": {"type": "external"}}
            else:
                raise
        return await client.create_session(body, timeout=self._start_timeout), mode

    async def _connect_video(
        self,
        http: aiohttp.ClientSession,
        session: AgentSession[Any],
        token: str,
        transport: Any,
    ) -> None:
        if not isinstance(transport, dict) or transport.get("type") != "rooms":
            raise HumanlikeException("Expected a Humanlike Rooms video session")
        assert self._participant is not None
        await self._participant.connect(token)
        self._bridge = RoomsBridge(http, self._participant.room, session, self._expire, self._model)
        await self._bridge.connect(transport)

    async def start(
        self, agent_session: AgentSession[Any], room: rtc.Room, *, agent: Agent | None = None
    ) -> None:
        """Pass agent to append trusted Studio or inline instructions before session.start."""
        if agent is None and (self._languages or self._system_prompt):
            raise HumanlikeException("Pass agent=agent to start() for languages or system_prompt")
        async with self._lock:
            if self._closed or self._client:
                raise HumanlikeException("Use a new AvatarSession for each start")
            if not room.isconnected():
                raise HumanlikeException("Connect the LiveKit room before starting the avatar")
            if room.local_participant.attributes.get(ATTRIBUTE_RENDER):
                raise HumanlikeException("This participant already has an avatar")
            studio = bool(self._avatar_id and self._avatar_id.startswith("av_"))
            http = self._http_session or utils.http_context.http_session()
            self._client = HumanlikeAPI(
                self._api_key,
                self._api_url,
                session=http,
                conn_options=self._conn_options,
            )
            try:
                mode = await self._select_mode(self._client, studio)
                if mode == "video":
                    video_runtime()
                    if self._voice_provider is not None or self._voice_id is not None:
                        actual = _TTS_PROVIDERS.get(getattr(agent_session.tts, "provider", ""))
                        if not actual or (self._voice_provider and self._voice_provider != actual):
                            raise HumanlikeException(
                                "Configure a matching TTS provider before starting video"
                            )
                    if agent_session.output.audio is not None:
                        raise HumanlikeException("Start video before configuring audio output")
                    self._participant = VideoParticipant(room, self._expire)
                    token = await asyncio.wait_for(self._participant.token(), self._start_timeout)
                view, mode = await self._create_session(self._client, mode, studio)
                sid = view.get("id")
                if not isinstance(sid, str) or not re.fullmatch(r"as_[A-Za-z0-9_-]+", sid):
                    raise HumanlikeException("Missing or invalid Humanlike session ID")
                self._session_id = sid
                if (
                    view.get("status") != "active"
                    or view.get("model") != self._model
                    or view.get("render_mode") != mode
                ):
                    raise HumanlikeException("Invalid Humanlike render response")
                if mode == "video":
                    if self._avatar_id and view.get("avatar_id") != self._avatar_id:
                        raise HumanlikeException("Unexpected Humanlike avatar ID")
                    assert self._participant is not None
                    render = {
                        "renderer": "video",
                        "v": 1,
                        "session": sid,
                        "participant": self._participant.identity,
                    }
                else:
                    self._participant = None  # A Studio head can be client-only.
                    render = self._client_render(view, sid, studio)
                try:
                    expires = datetime.fromisoformat(view["max_ends_at"].replace("Z", "+00:00"))
                    delay = (expires - datetime.now(timezone.utc)).total_seconds()
                except (KeyError, AttributeError, ValueError, TypeError) as exc:
                    raise HumanlikeException("Invalid Humanlike session expiry") from exc
                if mode == "video":
                    if delay <= 0:
                        raise HumanlikeException("The Humanlike session has expired")
                    # Announce the binding first so a slow renderer never adds a second
                    # person to an existing viewer’s gallery while it warms up.
                    await self._set_marker(room, render)
                    try:
                        await asyncio.wait_for(
                            self._connect_video(http, agent_session, token, view.get("transport")),
                            timeout=min(self._start_timeout, delay),
                        )
                    except asyncio.TimeoutError:
                        raise HumanlikeException("Timed out connecting avatar video") from None
                    except HumanlikeException:
                        raise
                    except Exception:
                        raise HumanlikeException(
                            "Could not connect the avatar video and audio tracks"
                        ) from None
                    delay = (expires - datetime.now(timezone.utc)).total_seconds()
                    if delay <= 0 or self._closing:
                        raise HumanlikeException("The avatar disconnected during startup")
                audio = view.get("audio")
                saved = (
                    audio.get("voice")
                    if studio and self._use_saved_voice and isinstance(audio, dict)
                    else None
                )
                # Studio prompts never modify a caller's agent unless it is explicitly supplied.
                preferences = (
                    view.get("agent")
                    if studio and agent is not None and self._use_saved_instructions
                    else None
                )
                if preferences is not None and not isinstance(preferences, dict):
                    raise HumanlikeException("Invalid Studio agent settings")
                preferences = preferences or {}
                languages = self._languages or _languages(preferences.get("languages"))
                prompt = self._system_prompt or _prompt(preferences.get("system_prompt"))
                instructions = (
                    _instructions(agent, prompt, languages) if agent is not None else None
                )
                _configure_voice(
                    agent_session, self._voice_provider, self._voice_id, saved, languages
                )
                if agent is not None and instructions is not None:
                    await agent.update_instructions(instructions)
                if mode == "client":
                    self._render = render
                    await self._set_marker(room, render)
                ctx = get_job_context(required=False)
                if ctx is not None:
                    ctx.add_shutdown_callback(self.aclose)
                self._expiry = asyncio.get_running_loop().call_later(max(0, delay), self._expire)
            except BaseException:
                await self._close()
                raise

    async def _set_marker(self, room: rtc.Room, render: dict[str, Any]) -> None:
        # Only the public description or worker identity belongs in the room.
        self._room = room
        self._marker = json.dumps(render, separators=(",", ":"))
        await room.local_participant.set_attributes({ATTRIBUTE_RENDER: self._marker})

    def _expire(self) -> None:
        if not self._closed and self._closing is None:
            self._closing = asyncio.create_task(self.aclose())

    async def wait_for_join(self, *, timeout: float | None = 30.0) -> None:
        """start already waits for both publications in video mode."""
        return

    async def aclose(self) -> None:
        """Clear the attribute and stop metering. Safe to call repeatedly."""
        async with self._lock:
            await self._close()

    async def _close(self) -> None:
        self._closed = True
        if self._expiry:
            self._expiry.cancel()
        room, self._room = self._room, None
        self._render = None
        marker, self._marker = self._marker, None
        # Keep the association visible until the worker has left the room.
        try:
            if self._bridge:
                try:
                    await self._bridge.aclose()
                except Exception:
                    logger.warning("Failed to close Humanlike media")
                self._bridge = None
            if self._participant:
                try:
                    await self._participant.aclose()
                except Exception:
                    logger.warning("Failed to disconnect the Humanlike participant")
                self._participant = None
        finally:
            try:
                if room and room.isconnected():
                    current = room.local_participant.attributes.get(ATTRIBUTE_RENDER)
                    if not current or current == marker:
                        await room.local_participant.set_attributes({ATTRIBUTE_RENDER: ""})
            except Exception:
                logger.warning("Failed to clear the Humanlike avatar attribute", exc_info=True)
            finally:
                if self._client and self._session_id:
                    try:
                        await self._client.end_session(self._session_id)
                        self._session_id = None
                    except Exception:
                        logger.warning("Failed to end the Humanlike session", exc_info=True)


async def start_avatar(
    session: AgentSession[Any],
    source: str | None = None,
    *,
    room: rtc.Room | None = None,
    agent: Agent | None = None,
    avatar_id: str | None = None,
    image_url: str | None = None,
    render: RenderMode = "auto",
    voice_id: str | None = None,
    voice_provider: str | None = None,
    languages: Sequence[str] | None = None,
    system_prompt: str | None = None,
    **options: Any,
) -> AvatarSession:
    """Start the default avatar, a saved or catalog ID, or an HTTPS portrait.

    Inside a LiveKit job the room and shutdown callback are automatic.
    Keep the returned session to close it early or when running outside a job.
    """
    if source is not None:
        if avatar_id is not None or image_url is not None:
            raise HumanlikeException("Pass only one of source, avatar_id or image_url")
        if not isinstance(source, str):
            raise HumanlikeException("Pass an avatar ID or an HTTPS photo URL")
        source = source.strip()
        if source.startswith("https://"):
            image_url = source
        elif re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", source):
            avatar_id = source
        else:
            raise HumanlikeException("Pass an avatar ID or an HTTPS photo URL")

    avatar = AvatarSession(
        avatar_id=avatar_id,
        image_url=image_url,
        render=render,
        voice_id=voice_id,
        voice_provider=voice_provider,
        languages=languages,
        system_prompt=system_prompt,
        **options,
    )
    if room is None:
        room = get_job_context().room
    await avatar.start(session, room=room, agent=agent)
    return avatar
