# Copyright 2026 Klyvo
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
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import aiohttp

from livekit import rtc
from livekit.agents import NOT_GIVEN, AgentSession, NotGivenOr, get_job_context, utils

from .log import logger
from .version import __version__

ATTRIBUTE_SESSION = "klyvo.session"
ATTRIBUTE_AVATAR = "klyvo.avatar"
ATTRIBUTE_API = "klyvo.api"
ATTRIBUTES = (ATTRIBUTE_SESSION, ATTRIBUTE_AVATAR, ATTRIBUTE_API)
# RPC method the page calls when the published session is over, to get a new one
RPC_NEW_SESSION = "klyvo.new_session"
_RPC_ERROR_CODE = 1
# the page waits for the answer: do not hold it to end the old session, or ask Klyvo too often
_END_WAIT_S = 3.0
_RETRY_AFTER_S = 10.0

DEFAULT_BASE_URL = "https://api.klyvo-ai.com"
_SESSION_TTL_S = 600
# start() runs before the agent talks: never hold it for long if Klyvo is slow
_OPEN_TIMEOUT_S = 15.0
# a request that answers after start() gave up still gets its session ended (see _end_late)
_LATE_TIMEOUT_S = 25.0
_END_TIMEOUT_S = 5.0


class KlyvoException(Exception):
    """Raised when the Klyvo avatar session cannot be opened.

    ``code`` is Klyvo's error code (for example ``minutes_exhausted``), ``status`` the HTTP
    status (0 for a network error or timeout, 400 for a local configuration error) and
    ``retryable`` tells whether another try may work.
    """

    def __init__(self, message: str, *, code: str = "", status: int = 0) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.retryable = status == 0 or status == 429 or status >= 500


@dataclass(frozen=True)
class KlyvoSession:
    """An open Klyvo session. Only these values reach the frontend, never the API key."""

    token: str
    avatar_id: str
    api_url: str


def _page_values(session: KlyvoSession) -> dict[str, str]:
    return {"session": session.token, "avatar": session.avatar_id, "api": session.api_url}


def _rpc_error(kind: str, code: str) -> rtc.RpcError:
    """``kind`` is ``unavailable`` (the page may ask again) or ``refused``."""
    return rtc.RpcError(_RPC_ERROR_CODE, f"klyvo_session_{kind}:{code}"[:200])


def _config_error(message: str, code: str) -> KlyvoException:
    return KlyvoException(message, code=code, status=400)


def _check_base_url(url: str) -> str:
    url = url.rstrip("/")
    parsed = urlparse(url)
    local = parsed.hostname in ("localhost", "127.0.0.1")
    if parsed.scheme != "https" and not (parsed.scheme == "http" and local):
        raise _config_error(
            "base_url must use https:// (http only for localhost)", "invalid_base_url"
        )
    return url


class AvatarSession:
    """A Klyvo talking avatar for a LiveKit agent.

    The agent keeps its own STT, LLM, TTS (or realtime model) and audio track.
    ``start()`` opens a Klyvo session with your API key and publishes it in the agent's
    participant attributes (``klyvo.session``, ``klyvo.avatar``, ``klyvo.api``). In the
    frontend, the ``<klyvo-avatar>`` element is connected to the room with
    ``KlyvoConnect.livekit(room, "#avatar")``. The session ends when the job shuts down
    or ``aclose()`` is called.

    When a session is over (page refresh, idle or max duration), the page asks for a new one
    over RPC and the plugin opens it. ``max_sessions`` (1 to 50, default 10) limits how many
    sessions one agent opens, since each one uses minutes of your plan; 1 turns this off.

    Arguments left out are read from ``KLYVO_API_KEY``, ``KLYVO_AVATAR_ID`` and
    ``KLYVO_BASE_URL``. Outside a job, pass your own ``http_session``.
    """

    def __init__(
        self,
        *,
        avatar_id: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        max_duration_s: NotGivenOr[int] = NOT_GIVEN,
        max_idle_s: NotGivenOr[int] = NOT_GIVEN,
        mood: NotGivenOr[str] = NOT_GIVEN,
        max_sessions: int = 10,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        avatar = avatar_id if utils.is_given(avatar_id) else os.getenv("KLYVO_AVATAR_ID", "")
        if not avatar:
            raise _config_error(
                "avatar_id is required (or set KLYVO_AVATAR_ID)", "missing_avatar_id"
            )
        key = api_key if utils.is_given(api_key) else os.getenv("KLYVO_API_KEY", "")
        if not key:
            raise _config_error("api_key is required (or set KLYVO_API_KEY)", "missing_api_key")
        if not key.isascii() or any(c in key for c in "\r\n\t "):
            raise _config_error("api_key has invalid characters", "invalid_api_key")
        if not 1 <= max_sessions <= 50:
            raise _config_error("max_sessions must be between 1 and 50", "invalid_max_sessions")
        url = (
            base_url
            if utils.is_given(base_url)
            else os.getenv("KLYVO_BASE_URL") or DEFAULT_BASE_URL
        )
        self._avatar_id = avatar
        self._api_key = key
        self._base_url = _check_base_url(url)
        self._http_session = http_session
        self._body: dict[str, Any] = {"avatar": avatar, "ttl_s": _SESSION_TTL_S}
        if utils.is_given(max_duration_s):
            self._body["max_duration_s"] = int(max_duration_s)
        if utils.is_given(max_idle_s):
            self._body["max_idle_s"] = int(max_idle_s)
        if utils.is_given(mood) and mood:
            self._body["mood"] = str(mood)
        self._session: KlyvoSession | None = None
        self._room: rtc.Room | None = None
        self._max_sessions = max_sessions
        self._opened = 0
        self._retry_at = 0.0
        self._agent_session: AgentSession[Any] | None = None
        self._agent_closed = False
        self._lock = asyncio.Lock()
        self._shutdown_registered = False
        self._late: set[asyncio.Future[Any]] = set()
        self._opening: set[asyncio.Future[Any]] = set()

    @property
    def avatar_id(self) -> str:
        """The Klyvo avatar shown by this session."""
        return self._avatar_id

    @property
    def session(self) -> KlyvoSession | None:
        """The open Klyvo session, if any."""
        return self._session

    @property
    def provider(self) -> str:
        """The avatar provider name, ``"klyvo"``."""
        return "klyvo"

    @property
    def avatar_identity(self) -> str:
        """Identity of the agent participant that publishes the Klyvo session."""
        if self._room is None or not self._room.isconnected():
            return ""
        return self._room.local_participant.identity or ""

    def _ensure_http_session(self) -> aiohttp.ClientSession:
        if self._http_session is None:
            self._http_session = utils.http_context.http_session()
        return self._http_session

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
            "User-Agent": f"livekit-plugins-klyvo/{__version__}",
        }

    async def _open(self) -> KlyvoSession:
        task = asyncio.ensure_future(self._request())
        self._opening.add(task)
        task.add_done_callback(self._opening.discard)
        try:
            return await asyncio.wait_for(asyncio.shield(task), _OPEN_TIMEOUT_S)
        except asyncio.TimeoutError as error:
            # the request keeps running: end the session if it opens later
            task.add_done_callback(self._end_late)
            raise KlyvoException("Klyvo did not answer in time", code="timeout") from error
        except asyncio.CancelledError:
            # start() was cancelled: the request keeps running, end the session if it opens
            task.add_done_callback(self._end_late)
            raise

    def _end_late(self, task: asyncio.Future[KlyvoSession]) -> None:
        if task.cancelled() or task.exception() is not None:
            return
        ending = asyncio.ensure_future(self._end(task.result()))
        self._late.add(ending)
        ending.add_done_callback(self._late.discard)

    async def _request(self) -> KlyvoSession:
        data: Any = None
        try:
            async with self._ensure_http_session().post(
                f"{self._base_url}/v1/sessions",
                json=self._body,
                headers=self._headers(),
                timeout=aiohttp.ClientTimeout(total=_LATE_TIMEOUT_S),
                allow_redirects=False,
                raise_for_status=False,  # keep Klyvo's refusal details with any client
            ) as resp:
                try:
                    data = await resp.json(content_type=None)
                except ValueError:
                    logger.debug(
                        "Klyvo answered without a JSON body", extra={"status_code": resp.status}
                    )
                if not isinstance(data, dict):
                    data = {}
                if resp.status >= 300:
                    raise KlyvoException(
                        str(data.get("message") or f"HTTP error {resp.status}"),
                        code=str(data.get("error") or "error"),
                        status=resp.status,
                    )
        except asyncio.TimeoutError as error:
            raise KlyvoException("Klyvo did not answer in time", code="timeout") from error
        except aiohttp.ClientError as error:
            raise KlyvoException("could not reach Klyvo", code="network") from error
        token, avatar = data.get("session"), data.get("avatar")
        if not isinstance(token, str) or not token or not isinstance(avatar, str):
            raise KlyvoException(
                "unexpected answer from Klyvo", code="invalid_response", status=502
            )
        return KlyvoSession(token=token, avatar_id=avatar, api_url=self._base_url)

    async def _end(self, session: KlyvoSession) -> None:
        try:
            async with self._ensure_http_session().post(
                f"{self._base_url}/v1/sessions/end",
                data=json.dumps({"session": session.token}),
                headers={**self._headers(), "Content-Type": "text/plain"},
                timeout=aiohttp.ClientTimeout(total=_END_TIMEOUT_S),
                allow_redirects=False,
                raise_for_status=False,
            ) as resp:
                if resp.status >= 300 and resp.status not in (404, 410):
                    logger.debug(
                        "Klyvo did not end the session", extra={"status_code": resp.status}
                    )
        except Exception:  # the session also ends by itself when the page goes quiet
            logger.debug("failed to end the Klyvo session", exc_info=True)

    async def start(self, agent_session: AgentSession[Any], room: rtc.Room) -> None:
        """Opens the Klyvo session and publishes it in the agent's attributes.

        Call it before or after ``session.start(...)``. Inside a job it connects to the room
        if the agent is not connected yet (call ``ctx.connect(...)`` first to use your own
        options). In console mode there is no frontend, so it does nothing. Raises
        ``KlyvoException`` if Klyvo refuses the session (for example, no minutes left on the
        free plan) or does not answer in time; catch it to keep the agent talking without the
        avatar.
        """
        async with self._lock:
            job_ctx = get_job_context(required=False)
            if _console_mode(job_ctx, room):
                logger.info("Klyvo avatar skipped in console mode (no frontend)")
                return
            if not self._shutdown_registered:
                if job_ctx is not None:
                    job_ctx.add_shutdown_callback(self.aclose)
                    self._shutdown_registered = True
                else:
                    logger.debug(
                        "Klyvo AvatarSession started outside a job; call aclose() when done"
                    )
            self._room = room
            self._watch(agent_session)
            # the attributes need the agent in the room; AgentSession only connects in start()
            if not room.isconnected():
                if job_ctx is None or job_ctx.room is not room:
                    raise KlyvoException(
                        "connect to the room before starting the avatar",
                        code="room_not_connected",
                        status=400,
                    )
                try:
                    await job_ctx.connect()
                except Exception as error:
                    raise KlyvoException(
                        "could not connect to the room", code="room_error"
                    ) from error
                if not room.isconnected():
                    raise KlyvoException(
                        "the agent is not connected to the room",
                        code="room_not_connected",
                        status=400,
                    )
            opened = self._session is None
            if opened:
                self._opened = 1
                self._session = await self._open()
                logger.debug("Klyvo session opened", extra={"avatar": self._avatar_id})
            session = self._session
            assert session is not None
            try:
                await self._publish(room, session)
            except KlyvoException:
                if opened:  # nobody can use it: free the concurrent session now
                    self._session = None
                    await self._end(session)
                raise

    async def _publish(self, room: rtc.Room, session: KlyvoSession) -> None:
        try:
            room.local_participant.register_rpc_method(RPC_NEW_SESSION, self._renew)
            await room.local_participant.set_attributes(
                {
                    ATTRIBUTE_SESSION: session.token,
                    ATTRIBUTE_AVATAR: session.avatar_id,
                    ATTRIBUTE_API: session.api_url,
                }
            )
        except Exception as error:
            raise KlyvoException(
                "could not publish the Klyvo session in the room", code="room_error"
            ) from error

    def _watch(self, agent_session: AgentSession[Any] | None) -> None:
        """Knows when the AgentSession closes: by default it does when the person leaves the room."""
        if agent_session is None or agent_session is self._agent_session:
            return
        if self._agent_session is not None:
            self._agent_session.off("close", self._on_agent_close)
        self._agent_session, self._agent_closed = agent_session, False
        agent_session.on("close", self._on_agent_close)

    def _on_agent_close(self, _: Any) -> None:
        self._agent_closed = True

    async def _renew(self, data: rtc.RpcInvocationData) -> str:
        """Answers a page whose avatar session is over (page refresh, idle or max duration)."""
        try:
            seen = json.loads(data.payload or "{}").get("session")
        except (ValueError, AttributeError, RecursionError):
            seen = None
        if not isinstance(seen, str) or not seen:
            raise _rpc_error("refused", "invalid_request")
        async with self._lock:
            room, old = self._room, self._session
            if room is None or not room.isconnected():
                raise _rpc_error("refused", "closed")
            if self._agent_closed:  # nobody would talk: do not spend plan minutes
                raise _rpc_error("refused", "agent_closed")
            # another page may have asked first: the open session is already a new one
            if old is None or old.token == seen:
                if self._opened >= self._max_sessions:
                    logger.warning(
                        "Klyvo session limit reached", extra={"max_sessions": self._max_sessions}
                    )
                    raise _rpc_error("refused", "session_limit")
                loop = asyncio.get_running_loop()
                if loop.time() < self._retry_at:
                    raise _rpc_error("unavailable", "retry_later")
                self._opened += 1
                self._session = None
                if old is not None:  # usually over already; frees the concurrent session
                    ending = asyncio.ensure_future(self._end(old))
                    self._late.add(ending)
                    ending.add_done_callback(self._late.discard)
                    await asyncio.wait({ending}, timeout=_END_WAIT_S)
                try:
                    self._session = await self._open()
                    await self._publish(room, self._session)
                except KlyvoException as error:
                    logger.warning(
                        "Klyvo did not open a new avatar session",
                        extra={"code": error.code, "status_code": error.status},
                    )
                    failed, self._session = self._session, None
                    if failed is not None:
                        await self._end(failed)
                    if error.retryable:  # Klyvo is out of reach: do not use up max_sessions
                        self._opened -= 1
                        self._retry_at = loop.time() + _RETRY_AFTER_S
                    kind = "unavailable" if error.retryable else "refused"
                    raise _rpc_error(kind, error.code) from error
                logger.debug("new Klyvo session opened", extra={"avatar": self._avatar_id})
            assert self._session is not None
            return json.dumps(_page_values(self._session))

    async def wait_for_join(self, *, timeout: float | None = 30.0) -> None:
        """Same interface as other avatar plugins.

        The avatar is shown by the frontend, so there is nothing to wait for.
        """
        return None

    async def aclose(self) -> None:
        """Clears the attributes and ends the Klyvo session. Safe to call twice.

        Ending the session frees one of the plan's concurrent sessions.
        """
        async with self._lock:
            room, self._room = self._room, None
            session, self._session = self._session, None
        if room is not None:
            try:
                if room.isconnected():
                    room.local_participant.unregister_rpc_method(RPC_NEW_SESSION)
                    await room.local_participant.set_attributes(dict.fromkeys(ATTRIBUTES, ""))
            except Exception:
                logger.debug("failed to clear the Klyvo attributes", exc_info=True)
        if session is not None:
            await self._end(session)
        # a request still opening (start() gave up or was cancelled): wait for it, then end it
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _LATE_TIMEOUT_S + _END_TIMEOUT_S
        while self._opening or self._late:
            left = deadline - loop.time()
            if left <= 0:
                break
            await asyncio.wait(self._opening | self._late, timeout=left)
            await asyncio.sleep(0)  # let the done callbacks queue the ending tasks


def _console_mode(job_ctx: Any, room: rtc.Room) -> bool:
    """True in ``python agent.py console``: a fake job with a stand-in room and no frontend.

    ``livekit.agents.testing.fake_job_context`` with a real room is not console mode.
    """
    return bool(job_ctx is not None and job_ctx.is_fake_job() and type(room) is not rtc.Room)
