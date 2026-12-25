# Copyright 2026 Atmanity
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

"""Thin async client for the Atmee API used by the plugin.

Two resources matter here: **avatars** (read an avatar's generation and
status) and **avatar sessions** (render an avatar,
v1 or v2, into your LiveKit room for your agent, end it). Authentication is
your Atmee API key (``sk_atmee_...``) in the ``X-Api-Key`` header; the key
never reaches a browser.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json as jsonlib
import mimetypes
import os
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args
from urllib.parse import unquote, urlsplit

import aiohttp

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    NotGivenOr,
    utils,
)
from livekit.agents.telemetry.trace_types import ATTR_ERROR_TYPE
from livekit.agents.utils import is_given

from .log import logger

DEFAULT_API_URL = "https://api.atmanity.us"
# the most a session may last when none is given (Atmee also caps it per key and plan)
DEFAULT_MAX_DURATION_SECONDS = 3600

WaitFor = Literal["initializing", "avatar_joined"]

# The engines an avatar can be created with (see :meth:`AtmeeAPI.create_avatar`).
AvatarEngine = Literal["v1", "v2", "v2hd"]

# Deprecated: kept for code written against earlier releases.
AvatarVersion = Literal["v1", "v2"]
# render-only (emotion and gesture events), or voicing the agent's text
_SpeechMode = Literal["render", "text"]
SUPPORTED_AVATAR_VERSIONS: frozenset[str] = frozenset(get_args(AvatarVersion))

# Overall budget of the start call, by the avatar's generation. The first v2
# session after a quiet period can take minutes to start; the API answers
# `avatar_warming` meanwhile. An avatar of unknown generation gets the v2 budget.
_START_TOTAL_TIMEOUT: dict[str, dict[str, float]] = {
    "v1": {"initializing": 60.0, "avatar_joined": 180.0},
    "v2": {"initializing": 300.0, "avatar_joined": 450.0},
}
# pause before retrying a warming start when the server sends no Retry-After
_WARMING_RETRY_DEFAULT = 5.0
_JOIN_POLL_INTERVAL = 1.0
# bounds applied to the server's Retry-After
_WARMING_RETRY_BOUNDS = (1.0, 30.0)
# Engines whose avatars render a selected take (`v2pro` is V2 HD's former name).
_V2_ENGINES = frozenset({"v2", "v2hd", "v2pro"})
# upload size limits by asset kind
_ASSET_LIMITS = {"image": 10 * 1024 * 1024, "voice": 12 * 1024 * 1024}
_ASSET_DEFAULT_EXTENSION = {"image": ".jpg", "voice": ".wav"}
# Statuses a build does not leave by waiting (see AtmeeAPI.wait_until_ready).
_STUCK_STATUSES = frozenset({"failed", "stalled", "draft", "awaiting_selection"})


class AtmeeException(APIError):
    """Base class of the errors raised by the Atmee plugin.

    :class:`AtmeeStatusError` (the API answered with an error) is also an
    :class:`~livekit.agents.APIStatusError`, :class:`AtmeeConnectionError`
    (no answer) an :class:`~livekit.agents.APIConnectionError`, and
    :class:`AtmeeTimeoutError` an :class:`~livekit.agents.APITimeoutError`. A
    plain ``AtmeeException`` is a local failure, such as a missing key.

    Attributes:
        status_code: the HTTP status, or 0 when there was no answer.
        code: the ``error`` field of the response body, when the API sent one
            (``invalid_livekit_token``, ``insufficient_credits``, ...). The
            methods that wait document the codes of their own failures.
    """

    status_code: int
    code: str | None

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 0,
        code: str | None = None,
        retryable: bool = False,
    ) -> None:
        APIError.__init__(self, message, body=None, retryable=retryable)
        self.status_code = status_code
        self.code = code

    def __str__(self) -> str:
        parts = [self.message]
        if self.code:
            parts.append(f"[{self.code}]")
        if self.status_code:
            parts.append(f"(HTTP {self.status_code})")
        return " ".join(parts)


class AtmeeStatusError(AtmeeException, APIStatusError):
    """The Atmee API answered with an error status; ``body`` is the parsed JSON body."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        code: str | None = None,
        body: object | None = None,
        retryable: bool | None = None,
    ) -> None:
        if retryable is None:
            # these codes fail the same way on retry
            retryable = code not in _FINAL_CODES
        APIStatusError.__init__(
            self, message, status_code=status_code, body=body, retryable=retryable
        )
        self.code = code


class AtmeeConnectionError(AtmeeException, APIConnectionError):
    """The Atmee API could not be reached; :class:`AtmeeTimeoutError` when it did not
    answer in time."""

    def __init__(self, message: str) -> None:
        APIConnectionError.__init__(self, message, retryable=True)
        self.status_code = 0
        self.code = None

    def __str__(self) -> str:
        return AtmeeException.__str__(self)


class AtmeeTimeoutError(AtmeeConnectionError, APITimeoutError):
    """An Atmee API call, or a wait, did not finish in time."""


class AtmeeNoCapacityError(AtmeeStatusError):
    """Atmee has no rendering capacity available (HTTP 503 ``no_capacity``).

    Retryable, but not retried by the client, since capacity frees up over
    seconds to minutes. ``retry_after`` is the server's hint in seconds, when
    it sent one.
    """

    def __init__(
        self, message: str, *, retry_after: float | None = None, body: object | None = None
    ) -> None:
        super().__init__(message, status_code=503, code="no_capacity", body=body, retryable=True)
        self.retry_after = retry_after


class AtmeeAvatarWarmingError(AtmeeStatusError):
    """The render could not start yet; nothing was billed (HTTP 503).

    ``code`` is ``avatar_warming`` (a v2 avatar is still getting ready) or
    ``avatar_start_interrupted``. :meth:`AtmeeAPI.create_avatar_session` retries
    these itself and raises only once its start budget is spent.
    ``retry_after`` is the server's hint in seconds, when it sent one.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str,
        retry_after: float | None = None,
        body: object | None = None,
    ) -> None:
        super().__init__(message, status_code=503, code=code, body=body, retryable=True)
        self.retry_after = retry_after


_RETRYABLE_START_CODES = frozenset({"avatar_warming", "avatar_start_interrupted"})
# 5xx error codes that a retry would only repeat
_FINAL_CODES = frozenset(
    {
        "avatar_start_failed",
        "avatar_join_timeout",
        "avatar_version_unavailable",
        "avatar_sessions_disabled",
        "embed_disabled",
    }
)


class AtmeeAvatarNotReadyError(AtmeeStatusError):
    """The avatar cannot be rendered yet (HTTP 409 ``avatar_not_renderable``):
    it has no portrait, or its appearance is still being processed."""


class AtmeeAvatarBusyError(AtmeeStatusError):
    """The avatar is already in another live session of this account (HTTP 409
    ``avatar_busy``); nothing was billed. ``live_session_id`` names that session
    when it was started through the API."""

    def __init__(
        self, message: str, *, live_session_id: str | None = None, body: object | None = None
    ) -> None:
        super().__init__(message, status_code=409, code="avatar_busy", body=body)
        self.live_session_id = live_session_id


def _warn_avatar_version(avatar_version: NotGivenOr[str]) -> None:
    # Accepted for code written against earlier releases; the avatar decides.
    if is_given(avatar_version):
        logger.warning(
            "avatar_version is deprecated and ignored, the avatar's own engine decides how it "
            "renders"
        )


def _check_wait_for(wait_for: str) -> None:
    allowed = get_args(WaitFor)
    if wait_for not in allowed:
        raise ValueError(
            f"wait_for must be one of {', '.join(repr(v) for v in allowed)}, got {wait_for!r}"
        )


@dataclass
class AvatarSessionInfo:
    """The ``202`` body of ``POST /v1/avatar_sessions``."""

    session_id: str
    status: str
    avatar_participant_identity: str
    agent_identity: str
    room_name: str
    max_duration_seconds: int
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class _SpeechSession:
    """A reserved speech session; ``token`` admits one connection within 60 seconds."""

    session_id: str
    url: str
    token: str = field(repr=False)
    avatar_session_id: str | None = None
    """The avatar session it is linked to; None when it is not linked, and then its
    emotions and gestures reach no renderer."""


@dataclass
class AvatarInfo:
    """What ``GET /v1/avatars/{avatarId}`` reports about an avatar.

    ``kind`` (``conversational`` | ``render_only``) says whether the avatar has
    a voice and persona; ``engine`` is its generation as the API reports it
    (``"v1"``, ``"v2"`` or ``"v2hd"``; ``None`` when the API names none).
    """

    avatar_id: str
    status: str
    kind: str | None = None
    name: str | None = None
    engine: str | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def ready(self) -> bool:
        """Whether it can be rendered: built, and for a v2 avatar, serving a take.

        A render-only avatar has no voice, so it is never ``readyToChat``, but it
        renders as soon as it is built.
        """
        if self.raw.get("readyToChat") is True:
            return True
        if self.status != "ready":
            return False
        return self.engine not in _V2_ENGINES or bool(self.raw.get("servingCandidateId"))


class AtmeeAPI:
    """Async client for the Atmee API.

    Args:
        api_key: your ``sk_atmee_...`` key; defaults to ``ATMEE_API_KEY``.
        api_url: API base; defaults to ``ATMEE_API_URL`` or ``https://api.atmanity.us``.
        conn_options: ``timeout`` bounds every connect and each attempt of
            the idempotent calls (reading and ending sessions, reading
            avatars), which are retried ``max_retry`` times. Starting a session
            is never retried and has a budget of its own.
        session: an ``aiohttp.ClientSession`` to reuse. Inside a LiveKit job the
            worker's shared session is used; outside (scripts, tests) a private
            one is created and closed by :meth:`aclose`.
    """

    def __init__(
        self,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        key = api_key or os.getenv("ATMEE_API_KEY")
        if not key:
            raise AtmeeException(
                "ATMEE_API_KEY must be set (or pass api_key=...); create one at "
                "https://www.atmee.ai/studio/api-keys"
            )
        self._api_key = key
        self._api_url = (api_url or os.getenv("ATMEE_API_URL") or DEFAULT_API_URL).rstrip("/")
        _check_api_url(self._api_url)
        self._conn_options = conn_options
        self._session = session
        self._owns_session = False

    # --- avatar sessions -------------------------------------------------

    async def create_avatar_session(
        self,
        avatar_id: str,
        *,
        livekit_url: str,
        livekit_token: str,
        agent_identity: str | None = None,
        max_duration_seconds: int | None = None,
        metadata: dict[str, Any] | None = None,
        wait_for: WaitFor = "initializing",
        avatar_version: NotGivenOr[str] = NOT_GIVEN,
        stop: asyncio.Event | None = None,
        replaces_session_id: str | None = None,
    ) -> AvatarSessionInfo:
        """Render ``avatar_id`` into the room that ``livekit_token`` grants.

        :class:`AvatarSession` calls this for you. A start may take up to 1
        minute for a v1 avatar and 5 for v2 (3 and 7.5 with
        ``wait_for="avatar_joined"``); ``avatar_warming`` and
        ``avatar_start_interrupted`` answers are retried meanwhile. A session
        whose avatar fails or does not join in time is ended before this raises.

        Args:
            avatar_id: the avatar to render, v1 or v2.
            livekit_url: your LiveKit server URL.
            livekit_token: a token for the avatar participant minted with your
                project's secret: ``kind=agent``, a ``roomJoin`` grant for your
                room, and the ``lk.publish_on_behalf`` attribute naming your agent.
            agent_identity: identity of the agent the avatar publishes for.
            max_duration_seconds: hard ceiling of the session.
            metadata: free-form JSON attached to the session.
            wait_for: ``"initializing"`` returns once Atmee acknowledged the
                start; ``"avatar_joined"`` waits until the avatar is in the room.
            avatar_version: deprecated and ignored.
            stop: once set, no further request is sent. A request already sent
                is still awaited, since it may open a session that must be ended.
            replaces_session_id: an avatar session of the same avatar, live or
                ended, that this one replaces; the new renderer then continues the old
                one's emotions and gestures. Refused, with nothing reserved,
                as ``404 avatar_session_not_found``, ``422 replaces_other_avatar``
                or ``409 avatar_session_replaced``.

        Returns:
            The started session.

        Raises:
            AtmeeException: with ``code="closed"`` once ``stop`` is set, or if
                the start fails. A session that ended before its avatar joined
                raises with the session's failure code, and one whose avatar did
                not join in time with ``code="avatar_join_timeout"``.
        """
        _check_wait_for(wait_for)
        _warn_avatar_version(avatar_version)
        payload: dict[str, Any] = {
            "avatarId": avatar_id,
            "livekitUrl": livekit_url,
            "livekitToken": livekit_token,
        }
        if agent_identity:
            payload["agentIdentity"] = agent_identity
        if max_duration_seconds is not None:
            payload["maxDurationSeconds"] = int(max_duration_seconds)
        if metadata:
            payload["metadata"] = metadata
        if replaces_session_id:
            payload["replacesSessionId"] = replaces_session_id
        # The join is polled (_wait_until_joined) rather than sending
        # `?waitFor=avatar_joined`: a request held open that long can be cut off,
        # leaving a session open with no id to end it by.
        # Never retried on a timeout or a 5xx: the POST bills as soon as the
        # server accepts it, so a retry could open a second render. Only answers
        # that reserve nothing (`avatar_warming`, `avatar_start_interrupted`) are retried.
        loop = asyncio.get_running_loop()
        budget = await self._start_budget(avatar_id, wait_for)
        deadline = loop.time() + budget
        while True:
            if stop is not None and stop.is_set():
                raise AtmeeException("the avatar session start was stopped", code="closed")
            try:
                data = await self._request(
                    "POST",
                    "/v1/avatar_sessions",
                    json=payload,
                    retry=False,
                    total_timeout=max(1.0, deadline - loop.time()),
                )
                break
            except AtmeeAvatarWarmingError as e:
                pause = e.retry_after if e.retry_after is not None else _WARMING_RETRY_DEFAULT
                pause = min(max(pause, _WARMING_RETRY_BOUNDS[0]), _WARMING_RETRY_BOUNDS[1])
                if loop.time() + pause >= deadline:
                    raise
                logger.info(
                    "atmee avatar render not started yet; asking again",
                    extra={"code": e.code, "retry_in": pause},
                )
                # nothing is reserved while waiting: a stop ends the wait at once
                await _pause(stop, pause)
        session_id = data.get("sessionId")
        if not isinstance(session_id, str) or not session_id:
            raise AtmeeException(
                f"the Atmee API accepted the avatar session but returned no sessionId: {data!r}",
                code="invalid_response",
            )
        info = AvatarSessionInfo(
            session_id=session_id,
            status=str(data.get("status", "")),
            avatar_participant_identity=str(data.get("avatarParticipantIdentity", "")),
            agent_identity=str(data.get("agentIdentity", "")),
            room_name=str(data.get("roomName", "")),
            max_duration_seconds=int(data.get("maxDurationSeconds") or 0),
            raw=data,
        )
        if wait_for == "avatar_joined" and info.status != "avatar_joined":
            await self._wait_until_joined(info, deadline=deadline, stop=stop)
        return info

    async def _wait_until_joined(
        self, info: AvatarSessionInfo, *, deadline: float, stop: asyncio.Event | None
    ) -> None:
        """Poll until the avatar joins; on any other outcome, end the session and raise."""
        try:
            error = await self._poll_until_joined(info, deadline=deadline, stop=stop)
        except asyncio.CancelledError:
            # the caller gave up: the render would bill on, with no id to end it by
            await asyncio.shield(self._end_quietly(info.session_id))
            raise
        if error is None:
            return
        await self._end_quietly(info.session_id)
        raise error

    async def _poll_until_joined(
        self, info: AvatarSessionInfo, *, deadline: float, stop: asyncio.Event | None
    ) -> AtmeeException | None:
        """Read the session until its avatar joins (None) or it cannot (the error)."""
        loop = asyncio.get_running_loop()
        while True:
            try:
                status = await self.get_avatar_session(info.session_id)
            except AtmeeException as e:
                # A transient outage can outlast the retries of an individual GET.
                if not _is_transient(e):
                    return e
                status = {}
            if status.get("avatarJoinedAt"):
                info.status = "avatar_joined"
                return None
            state = status.get("status")
            if state in ("completed", "failed"):
                code = status.get("failureCode") or status.get("endReason") or str(state)
                return AtmeeException(
                    f"the avatar session ended before the avatar joined ({code})",
                    code=str(code),
                )
            if stop is not None and stop.is_set():
                return AtmeeException(
                    "the avatar session start was stopped before the avatar joined",
                    code="closed",
                )
            remaining = deadline - loop.time()
            if remaining <= 0:
                return AtmeeException(
                    "the avatar did not join the room in time; it joins once your agent is "
                    "in the room",
                    code="avatar_join_timeout",
                )
            await _pause(stop, min(_JOIN_POLL_INTERVAL, remaining))

    async def _end_quietly(self, session_id: str) -> None:
        try:
            await self.end_avatar_session(session_id)
        except Exception as e:
            logger.warning(
                "failed to end an atmee avatar session that did not start; it ends at its "
                "max duration",
                extra={
                    "session_id": session_id,
                    "lk.pii.error": str(e),
                    ATTR_ERROR_TYPE: type(e).__name__,
                },
            )

    async def _start_budget(self, avatar_id: str, wait_for: WaitFor) -> float:
        """Return how long a start of ``avatar_id`` may take, from its generation."""
        try:
            info = await self._get_avatar(
                avatar_id, deadline=asyncio.get_running_loop().time() + self._conn_options.timeout
            )
        except AtmeeException as e:
            # e.g. a key without read access: allow for the slower generation
            logger.debug(
                "could not read the atmee avatar's generation; allowing for a v2 start",
                extra={
                    "avatar_id": avatar_id,
                    "lk.pii.error": str(e),
                    ATTR_ERROR_TYPE: type(e).__name__,
                },
            )
            return _START_TOTAL_TIMEOUT["v2"][wait_for]
        return _START_TOTAL_TIMEOUT[_generation(info.engine)][wait_for]

    async def end_avatar_session(self, session_id: str) -> dict[str, Any]:
        """End an avatar session now, which stops its billing.

        Idempotent: ending an ended session answers with ``alreadyEnded: true``.
        Does not remove the avatar from your room; :meth:`AvatarSession.aclose`
        does that.
        """
        return await self._request("POST", f"/v1/avatar_sessions/{session_id}/end")

    async def get_avatar_session(self, session_id: str) -> dict[str, Any]:
        """Return the state of an avatar session, as the API reports it."""
        return await self._request("GET", f"/v1/avatar_sessions/{session_id}")

    # --- speech sessions (for atmee.TTS and AvatarSession's face direction) --

    async def _create_speech_session(
        self,
        avatar_id: str,
        *,
        mode: _SpeechMode,
        avatar_session_id: str | None = None,
        language: str | None = None,
    ) -> _SpeechSession:
        """Reserve a speech session with ``avatar_id``'s persona and voice.

        A ``text`` session is billed for the speech it voices; a ``render`` session
        (emotion and gesture events only) is not billed. Never retried, since each call
        reserves a session. ``avatar_session_id`` links it to a live avatar session,
        whose renderer then shows its emotions and gestures.
        """
        payload: dict[str, Any] = {
            "avatarId": avatar_id,
            "mode": mode,
            # the longest allowed; a session that expires is followed by a new one
            "maxDurationSeconds": DEFAULT_MAX_DURATION_SECONDS,
        }
        if avatar_session_id:
            payload["avatarSessionId"] = avatar_session_id
        if language:
            payload["language"] = language
        data = await self._request("POST", "/v1/speech_sessions", json=payload, retry=False)
        session_id, url, token = data.get("sessionId"), data.get("url"), data.get("token")
        if not all(isinstance(v, str) and v for v in (session_id, url, token)):
            raise AtmeeException(
                "the Atmee API accepted the speech session but returned no url or token",
                code="invalid_response",
            )
        linked = data.get("avatarSessionId")
        return _SpeechSession(
            session_id=str(session_id),
            url=str(url),
            token=str(token),
            avatar_session_id=linked if isinstance(linked, str) else None,
        )

    async def _end_speech_session(self, session_id: str) -> None:
        """End a speech session now. Idempotent."""
        await self._request("POST", f"/v1/speech_sessions/{session_id}/end")

    async def _connect_speech_session(
        self, session: _SpeechSession
    ) -> aiohttp.ClientWebSocketResponse:
        """Open a reserved speech session's WebSocket."""
        headers = {"User-Agent": "LiveKit Agents", "Authorization": f"Bearer {session.token}"}
        try:
            return await asyncio.wait_for(
                self._ensure_session().ws_connect(url=session.url, headers=headers),
                self._conn_options.timeout,
            )
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            raise AtmeeConnectionError(f"could not connect to the Atmee speech server: {e}") from e

    # --- avatars -----------------------------------------------------------

    async def create_avatar(
        self,
        name: str,
        image: str | Path | bytes,
        *,
        voice: str | Path | bytes | None = None,
        engine: NotGivenOr[AvatarEngine] = NOT_GIVEN,
        description: str | None = None,
        content_type: str | None = None,
        voice_content_type: str | None = None,
        avatar_version: NotGivenOr[str] = NOT_GIVEN,
    ) -> str:
        """Create an avatar from a portrait and, optionally, a voice sample.

        A v1 avatar is a talking head from the portrait alone, ready to render
        at once. A v2 or V2 HD avatar needs a voice sample (10 to 60 s) and a
        plan that includes it (otherwise ``403 v2_access_required`` or
        ``v2hd_access_required``); it builds in the background for minutes, so
        call :meth:`wait_until_ready` before rendering it.

        Args:
            name: the avatar's name.
            image: the portrait, as a file path, bytes or an ``https://`` URL.
            voice: a voice sample, in the same forms; required for v2 and v2hd.
            engine: ``"v1"`` (default), ``"v2"`` or ``"v2hd"``.
            description: an optional description.
            content_type: MIME type of ``image`` bytes; JPEG by default.
            voice_content_type: MIME type of ``voice`` bytes; WAV by default.
            avatar_version: deprecated and ignored; use ``engine``.

        Returns:
            The new avatar's id.

        Raises:
            ValueError: if ``engine`` is unknown, a v2 avatar has no voice, or
                a file is too large.
        """
        _warn_avatar_version(avatar_version)
        chosen: str = engine if is_given(engine) else "v1"
        if chosen not in get_args(AvatarEngine):
            raise ValueError(f"engine must be one of 'v1', 'v2', 'v2hd', got {chosen!r}")
        if chosen != "v1" and voice is None:
            raise ValueError(f"a {chosen} avatar needs a voice sample: pass voice=...")

        manifest: dict[str, Any] = {"schemaVersion": 1, "name": name}
        if description:
            manifest["description"] = description
        if chosen != "v1":
            manifest["engine"] = chosen
        assets: dict[str, str | Path | bytes] = {"image": image}
        if voice is not None:
            assets["voice"] = voice

        if all(_is_url(a) for a in assets.values()):
            # the API fetches them itself
            manifest["assets"] = {kind: {"url": str(a)} for kind, a in assets.items()}
            created = await self._request(
                "POST", "/v1/avatars", json=manifest, retry=False, total_timeout=120.0
            )
        elif list(assets) == ["image"]:
            # a portrait alone: plain image upload
            blob, filename, ctype = await self._asset("image", image, content_type)
            form = aiohttp.FormData()
            form.add_field("name", name)
            if description:
                form.add_field("description", description)
            form.add_field("file", blob, filename=filename, content_type=ctype)
            created = await self._request(
                "POST", "/v1/avatars", data=form, retry=False, total_timeout=120.0
            )
        else:
            # local files with a voice: a zip bundle with the manifest
            bundle = io.BytesIO()
            with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("avatar.json", jsonlib.dumps(manifest))
                for kind, asset in assets.items():
                    ctype_hint = content_type if kind == "image" else voice_content_type
                    blob, filename, _ = await self._asset(kind, asset, ctype_hint)
                    zf.writestr(f"{kind}/{filename}", blob)
            form = aiohttp.FormData()
            form.add_field(
                "file", bundle.getvalue(), filename="avatar.zip", content_type="application/zip"
            )
            created = await self._request(
                "POST", "/v1/avatars", data=form, retry=False, total_timeout=300.0
            )
        avatar_id = created.get("avatarId") or created.get("id")
        if not isinstance(avatar_id, str) or not avatar_id:
            raise AtmeeException(
                f"the Atmee API accepted the avatar but returned no id: {created!r}",
                code="invalid_response",
            )
        return avatar_id

    async def _asset(
        self, kind: str, asset: str | Path | bytes, content_type: str | None
    ) -> tuple[bytes, str, str]:
        """Return an asset's bytes, file name and MIME type, fetching URLs without the API key."""
        if isinstance(asset, bytes):
            blob, name = asset, ""
        elif _is_url(asset):
            blob, fetched_type = await self._download(str(asset), _ASSET_LIMITS[kind])
            name = os.path.basename(unquote(urlsplit(str(asset)).path))
            content_type = content_type or fetched_type
        else:
            path = Path(asset)
            blob, name = await asyncio.to_thread(path.read_bytes), path.name
        if len(blob) > _ASSET_LIMITS[kind]:
            raise ValueError(f"the {kind} is larger than {_ASSET_LIMITS[kind] // 2**20} MB")
        extension = os.path.splitext(name)[1].lower()
        if not extension:
            extension = (
                mimetypes.guess_extension(content_type or "") or _ASSET_DEFAULT_EXTENSION[kind]
            )
        ctype = content_type or mimetypes.guess_type("x" + extension)[0]
        ctype = ctype or ("image/jpeg" if kind == "image" else "audio/wav")
        return blob, (os.path.splitext(name)[0] or kind) + extension, ctype

    async def _download(self, url: str, limit: int) -> tuple[bytes, str | None]:
        try:
            async with self._ensure_session().get(
                url, timeout=aiohttp.ClientTimeout(total=120.0)
            ) as response:
                if not response.ok:
                    raise AtmeeException(
                        f"could not download {url}: HTTP {response.status}", code="fetch_failed"
                    )
                # stop reading once the body is larger than allowed
                chunks: list[bytes] = []
                size = 0
                async for chunk in response.content.iter_chunked(64 * 1024):
                    chunks.append(chunk)
                    size += len(chunk)
                    if size > limit:
                        break
                blob = b"".join(chunks)
                ctype = response.headers.get("Content-Type", "").split(";")[0].strip() or None
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            raise AtmeeConnectionError(f"could not download {url}: {e}") from e
        return blob, ctype

    async def wait_until_ready(
        self, avatar_id: str, *, timeout: float = 1800.0, poll_interval: float = 5.0
    ) -> AvatarInfo:
        """Wait until ``avatar_id`` can be rendered.

        A v1 avatar is ready at once; a v2 avatar builds for minutes.

        Args:
            avatar_id: the avatar to wait for.
            timeout: seconds to wait in total.
            poll_interval: seconds between reads.

        Returns:
            The ready avatar.

        Raises:
            AtmeeException: if waiting cannot help; ``code`` is the avatar's
                status: ``failed``, ``stalled``, ``draft`` (an input is missing)
                or ``awaiting_selection`` (pick a take in the Atmee studio).
            AtmeeTimeoutError: if ``timeout`` passes first.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        status = ""
        while True:
            try:
                info = await self.get_avatar(avatar_id)
            except AtmeeException as e:
                # the build goes on through an outage longer than one read's retries
                if not _is_transient(e):
                    raise
            else:
                if info.ready:
                    return info
                status = info.status
                if status in _STUCK_STATUSES:
                    raise AtmeeException(
                        f"the avatar is {status} and will not get ready by waiting", code=status
                    )
            if loop.time() + poll_interval > deadline:
                raise AtmeeTimeoutError(
                    f"the avatar was still {status or 'building'} after {timeout:.0f} s"
                )
            await asyncio.sleep(poll_interval)

    async def get_avatar(self, avatar_id: str) -> AvatarInfo:
        """Return what the API reports about ``avatar_id``."""
        return await self._get_avatar(avatar_id)

    async def _get_avatar(self, avatar_id: str, *, deadline: float | None = None) -> AvatarInfo:
        return _avatar_info(
            await self._request("GET", f"/v1/avatars/{avatar_id}", deadline=deadline)
        )

    # --- plumbing ------------------------------------------------------------

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is not None and not self._session.closed:
            return self._session
        try:
            self._session = utils.http_context.http_session()
        except RuntimeError:
            # outside a LiveKit job, e.g. in a script or tests
            self._session = aiohttp.ClientSession()
            self._owns_session = True
        return self._session

    async def aclose(self) -> None:
        """Close the HTTP session if this client created it."""
        if self._owns_session and self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None
        self._owns_session = False

    async def __aenter__(self) -> AtmeeAPI:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        data: aiohttp.FormData | None = None,
        retry: bool = True,
        total_timeout: float | None = None,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        """Send one API request, retrying transport errors and transient 5xx answers.

        :class:`AtmeeNoCapacityError`, :class:`AtmeeAvatarWarmingError`, the
        codes in ``_FINAL_CODES`` and every 4xx are not retried.

        ``total_timeout`` bounds each attempt (``conn_options.timeout`` by
        default) and ``deadline`` (event-loop time) the whole call. Pass
        ``retry=False`` for calls that are not idempotent.
        """
        loop = asyncio.get_running_loop()
        attempts = self._conn_options.max_retry + 1 if retry else 1
        per_attempt = self._conn_options.timeout if total_timeout is None else total_timeout
        last_error: Exception | None = None
        for attempt in range(attempts):
            attempt_timeout = per_attempt
            if deadline is not None:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    # keep the last failure as the cause
                    raise AtmeeTimeoutError(f"{method} {path} timed out") from last_error
                attempt_timeout = min(per_attempt, remaining)
            try:
                async with self._ensure_session().request(
                    method,
                    f"{self._api_url}{path}",
                    headers={"X-Api-Key": self._api_key, "Accept": "application/json"},
                    json=json,
                    data=data,
                    timeout=aiohttp.ClientTimeout(
                        sock_connect=self._conn_options.timeout, total=attempt_timeout
                    ),
                ) as response:
                    if response.ok:
                        if response.status == 204 or response.content_length == 0:
                            return {}
                        try:
                            payload = await response.json(content_type=None)
                        except ValueError as e:
                            raise AtmeeException(
                                "the Atmee API returned an invalid JSON response",
                                status_code=response.status,
                                code="invalid_response",
                            ) from e
                        return payload if isinstance(payload, dict) else {"data": payload}
                    raise await _error_from_response(response)
            except AtmeeStatusError as e:
                if (
                    e.status_code >= 500
                    and e.retryable
                    and not isinstance(e, AtmeeNoCapacityError | AtmeeAvatarWarmingError)
                ):
                    last_error = e
                else:
                    raise
            except asyncio.TimeoutError as e:
                last_error = AtmeeTimeoutError(f"{method} {path} timed out")
                last_error.__cause__ = e
            except aiohttp.ClientError as e:
                last_error = AtmeeConnectionError(f"could not reach the Atmee API: {e}")
                last_error.__cause__ = e
            if attempt < attempts - 1:
                logger.warning(
                    "atmee api call failed; retrying",
                    extra={"path": path, "attempt": attempt + 1, "lk.pii.error": str(last_error)},
                )
                pause = self._conn_options.retry_interval
                if deadline is not None:
                    pause = min(pause, max(0.0, deadline - loop.time()))
                await asyncio.sleep(pause)
        assert last_error is not None
        raise last_error


_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


async def _pause(stop: asyncio.Event | None, seconds: float) -> None:
    """Wait ``seconds``, or until ``stop`` is set."""
    if stop is None:
        await asyncio.sleep(seconds)
        return
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(stop.wait(), timeout=seconds)


def _check_api_url(url: str) -> None:
    """Reject a plain ``http`` API URL other than loopback, since requests carry secrets."""
    parsed = urlsplit(url)
    if parsed.scheme == "https":
        return
    if parsed.scheme == "http" and (parsed.hostname or "") in _LOOPBACK_HOSTS:
        return
    raise AtmeeException(
        f"api_url must be an https:// URL (plain http only for localhost), got {url!r}"
    )


def _retry_after(response: aiohttp.ClientResponse) -> float | None:
    header = response.headers.get("Retry-After")
    if not header:
        return None
    try:
        return float(header)
    except ValueError:
        return None


async def _error_from_response(response: aiohttp.ClientResponse) -> AtmeeException:
    text = await response.text()
    code: str | None = None
    message = text.strip() or response.reason or f"HTTP {response.status}"
    try:
        body = await response.json(content_type=None)
    except Exception:
        body = None
    if isinstance(body, dict):
        code = body.get("error") if isinstance(body.get("error"), str) else None
        message = str(body.get("message") or body.get("detail") or message)
    if response.status == 503 and code == "no_capacity":
        return AtmeeNoCapacityError(message, retry_after=_retry_after(response), body=body)
    if response.status == 503 and code in _RETRYABLE_START_CODES:
        return AtmeeAvatarWarmingError(
            message, code=code, retry_after=_retry_after(response), body=body
        )
    if response.status == 409 and code == "avatar_not_renderable":
        return AtmeeAvatarNotReadyError(message, status_code=409, code=code, body=body)
    if response.status == 409 and code == "avatar_busy":
        live = body.get("liveSessionId") if isinstance(body, dict) else None
        return AtmeeAvatarBusyError(
            message, live_session_id=live if isinstance(live, str) and live else None, body=body
        )
    return AtmeeStatusError(message, status_code=response.status, code=code, body=body)


def _is_transient(error: AtmeeException) -> bool:
    """Whether a failed read may succeed if asked again later: no answer, or a retryable 5xx."""
    return error.retryable and (error.status_code == 0 or 500 <= error.status_code < 600)


def _is_url(asset: str | Path | bytes) -> bool:
    return isinstance(asset, str) and asset.startswith(("http://", "https://"))


def _generation(engine: str | None) -> str:
    return "v2" if engine in _V2_ENGINES else "v1"


def _avatar_info(data: dict[str, Any]) -> AvatarInfo:
    engine = data.get("engine")
    return AvatarInfo(
        avatar_id=str(data.get("avatarId") or data.get("id") or ""),
        status=str(data.get("status", "")),
        kind=data.get("kind"),
        name=data.get("name"),
        engine=engine if isinstance(engine, str) and engine else None,
        raw=data,
    )
