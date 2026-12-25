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

from __future__ import annotations

import asyncio
import os
from datetime import timedelta
from typing import Any, Literal

import aiohttp

from livekit import api, rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    AgentSession,
    APIConnectOptions,
    NotGivenOr,
    get_job_context,
)
from livekit.agents.telemetry.trace_types import ATTR_ERROR_TYPE
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession, DataStreamAudioOutput
from livekit.agents.voice.room_io import ATTRIBUTE_PUBLISH_ON_BEHALF

from .api import (
    AtmeeAPI,
    AtmeeException,
    AvatarSessionInfo,
    WaitFor,
    _check_wait_for,
    _warn_avatar_version,
)
from .log import logger

# The rendering worker resamples nothing: it consumes 16 kHz mono PCM over the
# data stream, so the agent's audio tail is asked for exactly that.
SAMPLE_RATE = 16000
_AVATAR_AGENT_IDENTITY = "atmee-avatar-agent"
_AVATAR_AGENT_NAME = "atmee-avatar-agent"
# Ceiling of a session when none is given (also the most a session can bill
# if the agent dies without the worker ever reporting; server default).
DEFAULT_MAX_DURATION_SECONDS = 3600
# The avatar's token outlives the session ceiling by this much so a slow start
# never joins with an expired token.
_TOKEN_TTL_SLACK = timedelta(minutes=10)


class _AvatarAudioOutput(DataStreamAudioOutput):
    """Sends the avatar 16 kHz audio. A reply already in progress when the
    avatar takes over the agent's voice keeps the rate it started with."""

    _resampler: rtc.AudioResampler | None = None

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        if frame.sample_rate == SAMPLE_RATE:
            return await super().capture_frame(frame)
        if self._resampler is None:
            self._resampler = rtc.AudioResampler(
                frame.sample_rate, SAMPLE_RATE, num_channels=frame.num_channels
            )
        for resampled in self._resampler.push(frame):
            await super().capture_frame(resampled)


class AvatarSession(BaseAvatarSession[Literal["avatar_disconnected"]]):
    """An Atmee avatar session: render an Atmee avatar into your agent's room.

    Any Atmee avatar renders by its id: a **v1 avatar** is a talking head
    generated from a single portrait; a **v2 avatar** moves as a whole. Both
    are created in the Atmee studio or with the Atmee API. The
    first v2 session after a quiet period can take a few minutes to start, and
    :meth:`start` waits for it.

    The avatar joins the room as its own participant (``atmee-avatar-agent``)
    publishing on behalf of your agent; your agent's audio output is replaced
    by a data stream to it, and the avatar publishes synced video and audio.
    Billing runs while the avatar is in the room and stops when your agent
    leaves, the room closes, or :meth:`aclose` runs (which also removes the
    avatar participant); a ceiling of ``max_duration_seconds`` bounds it.

    Emits ``avatar_disconnected`` (the ``rtc.RemoteParticipant``) if the
    avatar participant leaves the room while the session is still running,
    for example because its rendering worker died.
    """

    def __init__(
        self,
        *,
        avatar_id: str,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_identity: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_name: NotGivenOr[str] = NOT_GIVEN,
        max_duration_seconds: int = DEFAULT_MAX_DURATION_SECONDS,
        metadata: dict[str, Any] | None = None,
        wait_for: WaitFor = "initializing",
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        http_session: aiohttp.ClientSession | None = None,
        avatar_version: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """
        Args:
            avatar_id: the Atmee avatar to render, v1 or v2.
            api_key: your ``sk_atmee_...`` key; defaults to ``ATMEE_API_KEY``.
            api_url: API base; defaults to ``ATMEE_API_URL`` or the Atmee cloud.
            avatar_participant_identity: identity the avatar joins with
                (``atmee-avatar-agent``). Set it when one room hosts several
                avatars.
            max_duration_seconds: hard ceiling of the session (default 3600).
            metadata: free-form JSON attached to the session on the Atmee side.
            wait_for: ``"initializing"`` (default) returns from :meth:`start`
                once the worker acknowledged the start; ``"avatar_joined"``
                blocks until the avatar is in the room. Anything else raises
                ``ValueError``.
            conn_options: connect timeout and retries of the API calls that
                are safe to repeat (reading the avatar before the start, ending
                the session); see :class:`AtmeeAPI`.
            http_session: an aiohttp session to reuse; the job's shared one by
                default, or a private one outside a job (released by
                :meth:`aclose`).
            avatar_version: deprecated and ignored; the avatar's own engine
                decides how it renders.
        """
        _check_wait_for(wait_for)
        _warn_avatar_version(avatar_version)
        if not avatar_id:
            raise AtmeeException("avatar_id is required")
        super().__init__()
        self._avatar_id = avatar_id
        self._max_duration_seconds = int(max_duration_seconds)
        self._metadata = metadata
        self._wait_for: WaitFor = wait_for
        self._conn_options = conn_options
        # Resolved lazily by AtmeeAPI: the job's shared session inside a
        # worker, a private one (closed by aclose) outside.
        self._api = AtmeeAPI(
            api_key=api_key,
            api_url=api_url,
            conn_options=conn_options,
            session=http_session,
        )

        self._avatar_participant_identity = avatar_participant_identity or _AVATAR_AGENT_IDENTITY
        self._avatar_participant_name = avatar_participant_name or _AVATAR_AGENT_NAME

        self.session_id: str | None = None
        """The Atmee avatar session id once :meth:`start` returned."""
        self.session_info: AvatarSessionInfo | None = None
        """The full start response once :meth:`start` returned."""

        self._end_task: asyncio.Task[None] | None = None
        self._end_lock = asyncio.Lock()
        self._close_lock = asyncio.Lock()
        self._ended = False
        self._started = False
        self._render_requested = False
        # aclose() was called: a start still waiting on its request then asks no
        # more (_stop_start) and ends what the request opens instead of wiring
        # it up. The request itself is never cancelled: the session it may open
        # could not be ended without the id its answer carries.
        self._closed = False
        self._stop_start = asyncio.Event()
        self._start_request: asyncio.Future[AvatarSessionInfo] | None = None
        self._settle_tasks: set[asyncio.Task[bool]] = set()
        self._room_for_events: rtc.Room | None = None
        self._agent_session_for_events: AgentSession[Any] | None = None
        self._aclose_task: asyncio.Task[None] | None = None

    @property
    def avatar_identity(self) -> str:
        return self._avatar_participant_identity

    @property
    def provider(self) -> str:
        return "atmee"

    async def start(
        self,
        agent_session: AgentSession[Any],
        room: rtc.Room,
        *,
        livekit_url: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_key: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_secret: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """Start rendering the avatar into ``room`` for ``agent_session``.

        Mints a LiveKit access token for the avatar participant with YOUR
        project's credentials (``LIVEKIT_URL`` / ``LIVEKIT_API_KEY`` /
        ``LIVEKIT_API_SECRET`` or the arguments), asks Atmee to render into
        the room, and routes the agent's audio to the avatar. Called before
        ``agent_session.start``, the avatar speaks from the agent's first
        word; called after it, the agent speaks with its own voice until the
        avatar takes over. A v1 avatar's start is acknowledged within seconds;
        the first v2 session after a quiet period can take a few minutes, and
        this waits for it.

        One-shot: each call creates a separately billed render, so a second
        ``start()`` on the same instance raises. After a failed start, create
        a new ``AvatarSession``. If :meth:`aclose` runs while the start is
        still waiting (the job shuts down, the agent session closes), the
        start asks no more, the render it opened is ended and this raises an
        ``AtmeeException`` with ``code="closed"``. If this call is cancelled,
        its request still finishes in the background and the render it opens
        is ended.
        """
        if self._started:
            raise AtmeeException(
                "AvatarSession.start() was already called; create a new AvatarSession "
                "for another render"
            )
        self._started = True
        await super().start(agent_session, room)
        try:
            await self._start_render(
                agent_session,
                room,
                livekit_url=livekit_url,
                livekit_api_key=livekit_api_key,
                livekit_api_secret=livekit_api_secret,
            )
        except BaseException:
            # Undo what super().start() set up (listeners, join task). Once the
            # render was requested its outcome is uncertain, so close fully:
            # end a session that may exist and remove the avatar participant.
            # Before that, no avatar of ours can be in the room, and removing
            # the participant could disconnect another session's avatar that
            # uses the same identity. Either way the instance stays spent.
            try:
                if self._render_requested:
                    await self.aclose()
                else:
                    await self._release_without_removing_participant()
            except Exception:
                # never let a teardown error replace the real start failure
                logger.warning("cleanup after a failed atmee avatar start failed", exc_info=True)
            raise

    async def _release_without_removing_participant(self) -> None:
        async with self._close_lock:
            room = self._room
            if room is not None:
                room.off("connection_state_changed", self._on_connection_state_changed)
                # the base aclose() removes the avatar identity from a
                # connected room; with no room it only drops its listener
                # and cancels the join task
                self._room = None
            await super().aclose()
            await self._api.aclose()

    async def _start_render(
        self,
        agent_session: AgentSession[Any],
        room: rtc.Room,
        *,
        livekit_url: NotGivenOr[str],
        livekit_api_key: NotGivenOr[str],
        livekit_api_secret: NotGivenOr[str],
    ) -> None:

        livekit_url = livekit_url or (os.getenv("LIVEKIT_URL") or NOT_GIVEN)
        livekit_api_key = livekit_api_key or (os.getenv("LIVEKIT_API_KEY") or NOT_GIVEN)
        livekit_api_secret = livekit_api_secret or (os.getenv("LIVEKIT_API_SECRET") or NOT_GIVEN)
        job_ctx = get_job_context(required=False)
        if not livekit_url or (job_ctx is None and (not livekit_api_key or not livekit_api_secret)):
            raise AtmeeException(
                "livekit_url, livekit_api_key, and livekit_api_secret must be set "
                "by arguments or environment variables"
            )

        local_participant_identity = (
            job_ctx.local_participant_identity
            if job_ctx is not None
            else room.local_participant.identity
        )
        token_ttl = timedelta(seconds=self._max_duration_seconds) + _TOKEN_TTL_SLACK
        # allow the avatar to publish audio and video on behalf of your local agent
        attributes = {ATTRIBUTE_PUBLISH_ON_BEHALF: local_participant_identity}
        if job_ctx is not None:
            livekit_token = await job_ctx.create_participant_token(
                kind="agent",
                identity=self._avatar_participant_identity,
                name=self._avatar_participant_name,
                grants=api.VideoGrants(room_join=True, room=room.name),
                attributes=attributes,
                ttl=token_ttl,
                api_key=livekit_api_key or None,
                api_secret=livekit_api_secret or None,
            )
        else:
            livekit_token = (
                api.AccessToken(
                    api_key=livekit_api_key or None, api_secret=livekit_api_secret or None
                )
                .with_kind("agent")
                .with_identity(self._avatar_participant_identity)
                .with_name(self._avatar_participant_name)
                .with_grants(api.VideoGrants(room_join=True, room=room.name))
                .with_attributes(attributes)
                .with_ttl(token_ttl)
                .to_jwt()
            )

        logger.debug(
            "starting atmee avatar session",
            extra={"avatar_id": self._avatar_id, "lk.pii.room": room.name},
        )
        if self._closed:
            # closed before the render was requested: never open a billed render
            raise AtmeeException("the avatar session was closed before it started", code="closed")
        self._render_requested = True
        # The agent session can close without the job shutting down
        # (AgentSession.aclose(), an error), even while the start is still
        # waiting: end the render then too, or it would bill until
        # max_duration_seconds.
        self._agent_session_for_events = agent_session
        agent_session.on("close", self._on_agent_session_close)
        request = asyncio.ensure_future(
            self._api.create_avatar_session(
                self._avatar_id,
                livekit_url=livekit_url,
                livekit_token=livekit_token,
                agent_identity=local_participant_identity,
                max_duration_seconds=self._max_duration_seconds,
                metadata=self._metadata,
                wait_for=self._wait_for,
                stop=self._stop_start,
            )
        )
        self._start_request = request
        try:
            # waits without cancelling the request when start() itself is cancelled
            await asyncio.wait({request})
        except asyncio.CancelledError:
            # The caller gave up on start() (the job shuts down, a timeout of
            # its own): let the request finish and end what it opens.
            self._closed = True
            self._stop_start.set()
            task = asyncio.ensure_future(self._settle_closed_start(request))
            self._settle_tasks.add(task)
            task.add_done_callback(self._settle_tasks.discard)
            raise
        if self._closed:
            # aclose() ran while the request was waiting and left the teardown
            # to this start: end the session the API opened, if any, remove
            # the avatar and release the client, wiring nothing up.
            opened = await self._settle_closed_start(request)
            raise AtmeeException(
                "the avatar session was closed while it was starting"
                + ("; its render was ended" if opened else ""),
                code="closed",
            )
        info = request.result()
        self.session_info = info
        self.session_id = info.session_id
        logger.info(
            "atmee avatar session started",
            extra={
                "session_id": info.session_id,
                "status": info.status,
                "max_duration_seconds": info.max_duration_seconds,
            },
        )

        self._room_for_events = room
        room.on("participant_disconnected", self._on_participant_disconnected)

        agent_session.output.replace_audio_tail(
            _AvatarAudioOutput(
                room=room,
                destination_identity=self._avatar_participant_identity,
                sample_rate=SAMPLE_RATE,
                wait_remote_track=rtc.TrackKind.KIND_VIDEO,
                wait_playback_start=True,
            ),
        )

    def _on_participant_disconnected(self, participant: rtc.RemoteParticipant) -> None:
        if participant.identity != self._avatar_participant_identity or self._ended:
            return
        # The avatar left while we are still running: its worker died or was
        # removed. The worker reports its own end to Atmee; ending here too
        # closes the gap for a worker that could not (idempotent).
        logger.warning(
            "atmee avatar participant left the room",
            extra={"session_id": self.session_id, "lk.pii.identity": participant.identity},
        )
        self.emit("avatar_disconnected", participant)
        self._schedule_end()

    def _on_agent_session_close(self, _: Any) -> None:
        if self._aclose_task is None:
            self._aclose_task = asyncio.create_task(self.aclose())

    def _schedule_end(self) -> None:
        if self._end_task is None or self._end_task.done():
            self._end_task = asyncio.create_task(self._end_session())

    async def _settle_closed_start(self, request: asyncio.Future[AvatarSessionInfo]) -> bool:
        """Close everything once a start closed mid-request has its answer:
        end the session it opened, if any. Returns whether one was opened."""
        await asyncio.wait({request})
        info = None
        if not request.cancelled() and request.exception() is None:
            info = request.result()  # failed or stopped requests opened nothing
        if info is not None:
            self.session_id = info.session_id
        async with self._close_lock:
            await self._aclose_locked()
        return info is not None

    async def _end_session(self) -> None:
        """Best-effort ``POST /v1/avatar_sessions/{id}/end``.

        Serialized, and marked done only once the API confirmed the end (the
        call is idempotent), so a failed or cancelled attempt can be retried
        by a later :meth:`aclose`.
        """
        async with self._end_lock:
            if self._ended or not self.session_id:
                return
            try:
                await self._api.end_avatar_session(self.session_id)
            except AtmeeException as e:
                if 400 <= e.status_code < 500 and e.status_code not in (408, 429):
                    # The session is unknown or already settled on the Atmee
                    # side: nothing left to end, retrying would not help.
                    self._ended = True
                logger.warning(
                    "failed to end atmee avatar session; the worker's own report or the session ceiling will settle it",
                    extra={
                        "session_id": self.session_id,
                        "lk.pii.error": str(e),
                        ATTR_ERROR_TYPE: type(e).__name__,
                    },
                )
                return
            except Exception as e:  # never let a billing hint break teardown
                logger.warning(
                    "failed to end atmee avatar session; the worker's own report or the session ceiling will settle it",
                    extra={
                        "session_id": self.session_id,
                        "lk.pii.error": str(e),
                        ATTR_ERROR_TYPE: type(e).__name__,
                    },
                )
                return
            self._ended = True
            logger.debug("atmee avatar session ended", extra={"session_id": self.session_id})

    async def _finish_end(self) -> None:
        # an end already under way (the avatar left on its own) finishes first,
        # so none is still running once the HTTP client is released
        if self._end_task is not None and not self._end_task.done():
            try:
                await self._end_task
            except Exception:
                pass
        await self._end_session()

    async def aclose(self) -> None:
        """End the Atmee session and remove the avatar from the room.

        Registered as a job shutdown callback by :meth:`start`; call it
        yourself when running outside a job. Safe to call more than once and
        concurrently (the agent session's ``close`` event also triggers it):
        calls are serialized, so the HTTP session is never closed while
        another call is still ending the render.
        """
        self._closed = True
        self._stop_start.set()
        async with self._close_lock:
            await self._aclose_locked()

    async def _aclose_locked(self) -> None:
        if self._room_for_events is not None:
            self._room_for_events.off("participant_disconnected", self._on_participant_disconnected)
            self._room_for_events = None
        if self._agent_session_for_events is not None:
            self._agent_session_for_events.off("close", self._on_agent_session_close)
            self._agent_session_for_events = None
        if self._start_request is not None and not self._start_request.done():
            # A start is still waiting on its request, with no session to end
            # yet: once the request returns, the session it opened is ended and
            # everything here is closed (see _settle_closed_start).
            return
        # Remove the avatar participant and end the render side by side, so the
        # avatar leaves at once even when the end call is slow: at job shutdown
        # the process has only a few seconds.
        results = await asyncio.gather(super().aclose(), self._finish_end(), return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                logger.warning("atmee avatar session cleanup step failed", exc_info=result)
        await self._api.aclose()
