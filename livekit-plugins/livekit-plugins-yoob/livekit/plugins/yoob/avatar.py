from __future__ import annotations

import asyncio
import json
import os
import time
from collections import defaultdict, deque

import aiohttp

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    AgentSession,
    APIConnectOptions,
    NotGivenOr,
    get_job_context,
    utils,
)

from .log import logger

DEFAULT_API_URL = "https://app.yoob.com"
DEFAULT_CHARACTER = "astrid"

#: The agent's attributes that tell the user's device which character to show.
ATTRIBUTE_CHARACTER = "yoob.avatar.character"
ATTRIBUTE_VERSION = "yoob.avatar.version"
#: The RPC the user's device calls on the agent to open a Yoob avatar session.
RPC_SESSION = "yoob.avatar.session"

# LiveKit RPC answers are limited to 15 KiB.
_MAX_RPC_RESPONSE_BYTES = 15 * 1024
# The device's RPC call gives up after 15 s by default, so every attempt and the waits between them
# fit in 12 s, which leaves the answer time to reach the device before it stops waiting.
_SESSION_BUDGET = 12.0


class YoobAvatarException(Exception):
    """The Yoob avatar could not be set up."""


class AvatarSession:
    """A Yoob character as the agent's face, rendered on the user's own device.

    Nothing renders on a server and the room carries no video: the user's app runs a Yoob SDK (web
    ``@yoob/avatar/livekit``, iOS ``YoobLiveKit``, Android ``yoob-avatar-livekit``), which plays the agent's normal
    audio track through the character so the face moves with the voice. This class is the agent's half: it tells the user's device which character to show (participant
    attributes) and opens the Yoob session the device needs to load and meter that character (an RPC the device
    calls), so the Yoob API key stays with the agent and the app needs no backend of its own for it.

    Avatar minutes are billed to the workspace of the Yoob API key, from the device's heartbeats.
    """

    def __init__(
        self,
        *,
        character: str = DEFAULT_CHARACTER,
        version: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        max_sessions_per_minute: int = 6,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """
        Args:
            character: The Yoob character to show, for example ``"astrid"`` or ``"luna-realistic"``.
                The characters are listed at https://app.yoob.com.
            version: Pin a character version. The newest one is used by default.
            api_key: Defaults to the ``YOOB_API_KEY`` environment variable. Keys come from https://app.yoob.com.
            api_url: Defaults to ``YOOB_API_URL`` or https://app.yoob.com.
            max_sessions_per_minute: Sessions one participant may open per minute. The SDK opens one when the
                character loads and another when it resumes after a long pause, so a few are plenty.
        """
        key = api_key or os.environ.get("YOOB_API_KEY")
        if not key:
            raise YoobAvatarException("Yoob API key is required: pass api_key or set YOOB_API_KEY")
        if not character or not all(c.isalnum() or c == "-" for c in character):
            raise YoobAvatarException(f"invalid Yoob character id: {character!r}")
        self._api_key = key
        self._api_url = (api_url or os.environ.get("YOOB_API_URL") or DEFAULT_API_URL).rstrip("/")
        self._character = character
        self._version = version
        self._max_per_minute = max(1, max_sessions_per_minute)
        self._conn_options = conn_options
        self._room: rtc.Room | None = None
        self._http_session: aiohttp.ClientSession | None = None
        self._recent: defaultdict[str, deque[float]] = defaultdict(deque)
        self._loaded = asyncio.Event()
        self._announce_task: asyncio.Task[None] | None = None
        self._announced = False

    @property
    def provider(self) -> str:
        return "yoob"

    async def start(self, agent_session: AgentSession, room: rtc.Room) -> None:
        """Announce the character and answer the user's device.

        Like the base ``AvatarSession``, it can be called before the room is connected: the character is then
        announced as soon as the room connects. ``agent_session`` is not changed: the agent keeps publishing its
        own audio track, which the user's device plays through the character.
        """
        self._room = room
        job_ctx = get_job_context(required=False)
        if job_ctx is not None:
            job_ctx.add_shutdown_callback(self.aclose)
        if room.isconnected():
            await self._announce()
        else:
            room.on("connection_state_changed", self._on_connection_state_changed)

    def _on_connection_state_changed(self, state: rtc.ConnectionState.ValueType) -> None:
        if (
            state == rtc.ConnectionState.CONN_CONNECTED
            and self._room is not None
            and not self._announce_task
        ):
            self._announce_task = asyncio.create_task(self._announce())

    async def _announce(self) -> None:
        room = self._room
        if room is None or self._announced:
            return
        attributes = {ATTRIBUTE_CHARACTER: self._character}
        if utils.is_given(self._version):
            attributes[ATTRIBUTE_VERSION] = self._version
        room.local_participant.register_rpc_method(RPC_SESSION, self._on_session_request)
        self._announced = True
        await room.local_participant.set_attributes(attributes)
        logger.debug("yoob avatar ready", extra={"character": self._character})

    async def wait_for_join(self, *, timeout: float | None = 30.0) -> None:
        """Wait until a user's device has opened its Yoob session, that is, until the character is loading there.

        Raises ``asyncio.TimeoutError`` if no device asks within ``timeout`` seconds (``None`` waits forever).
        """
        await asyncio.wait_for(self._loaded.wait(), timeout=timeout)

    async def aclose(self) -> None:
        room, self._room = self._room, None
        if room is None:
            return
        room.off("connection_state_changed", self._on_connection_state_changed)
        if self._announce_task is not None:
            await utils.aio.cancel_and_wait(self._announce_task)
            self._announce_task = None
        if not self._announced:
            return
        self._announced = False
        room.local_participant.unregister_rpc_method(RPC_SESSION)
        if room.isconnected():
            try:
                await room.local_participant.set_attributes(
                    {ATTRIBUTE_CHARACTER: "", ATTRIBUTE_VERSION: ""}
                )
            except Exception:
                logger.debug("failed to clear the yoob avatar attributes", exc_info=True)

    def _ensure_http_session(self) -> aiohttp.ClientSession:
        if self._http_session is None:
            self._http_session = utils.http_context.http_session()
        return self._http_session

    async def _on_session_request(self, data: rtc.RpcInvocationData) -> str:
        """Open a Yoob avatar session for the participant that asked, and answer with its credentials."""
        room = self._room
        caller = room.remote_participants.get(data.caller_identity) if room else None
        if caller is None or caller.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
            # only the people in the call get sessions; agents and avatar workers never need one
            raise rtc.RpcError(rtc.RpcError.ErrorCode.APPLICATION_ERROR, "not allowed")

        now = time.monotonic()
        recent = self._recent[data.caller_identity]
        while recent and now - recent[0] > 60:
            recent.popleft()
        if len(recent) >= self._max_per_minute:
            raise rtc.RpcError(
                rtc.RpcError.ErrorCode.APPLICATION_ERROR, "too many Yoob sessions, try again later"
            )
        recent.append(now)

        status, body = await self._open_session()
        if status >= 400:
            logger.warning(
                "yoob avatar session refused",
                extra={"status": status, "character": self._character},
            )
            raise rtc.RpcError(
                rtc.RpcError.ErrorCode.APPLICATION_ERROR, "Yoob session refused", body[:1000]
            )
        if len(body.encode()) > _MAX_RPC_RESPONSE_BYTES:
            raise rtc.RpcError(
                rtc.RpcError.ErrorCode.APPLICATION_ERROR, "Yoob session too large for an RPC answer"
            )
        self._loaded.set()
        return body

    async def _open_session(self) -> tuple[int, str]:
        """POST /api/v1/avatar/sessions with the agent's key: (status, body). Retries network errors and 5xx.

        All attempts and the waits between them end within ``_SESSION_BUDGET``, before the device's RPC call
        times out, so a session is never opened for a device that already gave up.
        """
        session = self._ensure_http_session()
        payload: dict[str, object] = {"characters": [self._character]}
        loop = asyncio.get_running_loop()  # the clock aiohttp's timeouts run on
        deadline = loop.time() + _SESSION_BUDGET
        attempts = self._conn_options.max_retry + 1
        for attempt in range(attempts):
            remaining = deadline - loop.time()
            # retry only if the wait and a useful next attempt still fit in the budget
            last = attempt + 1 >= attempts or remaining < self._conn_options.retry_interval + 1.0
            try:
                async with session.post(
                    f"{self._api_url}/api/v1/avatar/sessions",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json=payload,
                    timeout=aiohttp.ClientTimeout(
                        total=max(0.1, min(self._conn_options.timeout, remaining))
                    ),
                ) as response:
                    body = await response.text()
                    if response.status < 500 or last:
                        if response.status < 400:
                            try:
                                json.loads(body)
                            except ValueError as e:
                                # the session may exist already: no retry, which could open a second one
                                raise rtc.RpcError(
                                    rtc.RpcError.ErrorCode.APPLICATION_ERROR,
                                    "Yoob returned an invalid session",
                                ) from e
                        return response.status, body
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                if last or deadline - loop.time() < self._conn_options.retry_interval + 1.0:
                    logger.warning("failed to reach the yoob avatar api", exc_info=e)
                    raise rtc.RpcError(
                        rtc.RpcError.ErrorCode.APPLICATION_ERROR, "Yoob could not be reached"
                    ) from e
            await asyncio.sleep(self._conn_options.retry_interval)
        raise rtc.RpcError(rtc.RpcError.ErrorCode.APPLICATION_ERROR, "Yoob could not be reached")
