from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any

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
from livekit.agents.telemetry.trace_types import ATTR_ERROR_TYPE
from livekit.agents.utils import is_given
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession, DataStreamAudioOutput
from livekit.agents.voice.room_io import ATTRIBUTE_PUBLISH_ON_BEHALF

from .log import logger

DEFAULT_API_URL = "https://api.dev.runwayml.com"
API_VERSION = "2024-11-06"
SAMPLE_RATE = 16000
_AVATAR_AGENT_IDENTITY = "runway-avatar-agent"
_AVATAR_AGENT_NAME = "runway-avatar-agent"


class RunwayException(Exception):
    """Exception for Runway errors"""


class AvatarSession(BaseAvatarSession):
    """A Runway Characters avatar session.

    Creates a realtime session backed by Runway's avatar inference pipeline.
    The customer's LiveKit agent owns the conversational AI stack (STT, LLM, TTS);
    Runway provides the visual layer — audio in, avatar video out.
    """

    def __init__(
        self,
        *,
        avatar_id: NotGivenOr[str | None] = NOT_GIVEN,
        preset_id: NotGivenOr[str | None] = NOT_GIVEN,
        max_duration: NotGivenOr[int] = NOT_GIVEN,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_identity: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_name: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        super().__init__()
        if not avatar_id and not preset_id:
            raise RunwayException("Either avatar_id or preset_id must be provided")
        if avatar_id and preset_id:
            raise RunwayException("Provide avatar_id or preset_id, not both")

        if avatar_id:
            self._avatar: dict[str, str] = {"type": "custom", "avatarId": str(avatar_id)}
        else:
            self._avatar = {"type": "runway-preset", "presetId": str(preset_id)}
        self._max_duration = max_duration

        self._api_url = api_url or os.getenv("RUNWAYML_BASE_URL", DEFAULT_API_URL)
        self._api_key = api_key or os.getenv("RUNWAYML_API_SECRET")
        if self._api_key is None:
            raise RunwayException(
                "api_key must be set either by passing it to AvatarSession or "
                "by setting the RUNWAYML_API_SECRET environment variable"
            )

        self._avatar_participant_identity = avatar_participant_identity or _AVATAR_AGENT_IDENTITY
        self._avatar_participant_name = avatar_participant_name or _AVATAR_AGENT_NAME
        self._http_session: aiohttp.ClientSession | None = None
        self._conn_options = conn_options
        self._room: rtc.Room | None = None
        self._realtime_session_id: str | None = None
        self._end_session_task: asyncio.Task[None] | None = None
        self._session_started_at: float | None = None
        # Set to True once we intentionally initiate the end-of-session flow so
        # that the participant_disconnected handler can tell the difference
        # between an agent-initiated teardown and an unexpected server-side
        # termination.
        self._session_ending: bool = False
        # Strong references to in-flight _log_session_status tasks so they
        # cannot be garbage-collected before they emit their log lines.
        self._pending_status_tasks: set[asyncio.Task[None]] = set()

    @property
    def avatar_identity(self) -> str:
        return self._avatar_participant_identity

    @property
    def provider(self) -> str:
        return "runway"

    def _ensure_http_session(self) -> aiohttp.ClientSession:
        if self._http_session is None:
            self._http_session = utils.http_context.http_session()
        return self._http_session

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
        self._room = room

        livekit_url = livekit_url or (os.getenv("LIVEKIT_URL") or NOT_GIVEN)
        livekit_api_key = livekit_api_key or (os.getenv("LIVEKIT_API_KEY") or NOT_GIVEN)
        livekit_api_secret = livekit_api_secret or (os.getenv("LIVEKIT_API_SECRET") or NOT_GIVEN)
        if not livekit_url:
            raise RunwayException("livekit_url must be set by arguments or environment variables")

        job_ctx = get_job_context()
        self._local_participant_identity = job_ctx.local_participant_identity

        livekit_token = await job_ctx.create_participant_token(
            kind="agent",
            identity=self._avatar_participant_identity,
            name=self._avatar_participant_name,
            grants=api.VideoGrants(room_join=True, room=room.name),
            attributes={ATTRIBUTE_PUBLISH_ON_BEHALF: self._local_participant_identity},
            api_key=livekit_api_key or None,
            api_secret=livekit_api_secret or None,
        )

        logger.debug("starting Runway avatar session")
        await self._create_session(livekit_url, livekit_token, room.name)
        self._session_started_at = time.monotonic()

        @agent_session.on("close")
        def _on_agent_session_close(_: Any) -> None:
            self._session_ending = True
            self._ensure_end_session_task()

        room.on("participant_disconnected", self._on_participant_disconnected)

        agent_session.output.replace_audio_tail(
            DataStreamAudioOutput(
                room=room,
                destination_identity=self._avatar_participant_identity,
                wait_remote_track=rtc.TrackKind.KIND_VIDEO,
                sample_rate=SAMPLE_RATE,
            ),
        )

    def _on_participant_disconnected(self, participant: rtc.RemoteParticipant) -> None:
        """Handle avatar participant leaving the room unexpectedly.

        When the avatar participant disconnects without the agent having
        initiated the teardown, log a warning and fetch the Runway session
        status so operators can see why the session ended early.
        """
        if participant.identity != self._avatar_participant_identity:
            return
        # If we initiated the teardown ourselves, the disconnect is expected.
        if self._session_ending:
            return
        elapsed = (
            time.monotonic() - self._session_started_at
            if self._session_started_at is not None
            else None
        )
        extra: dict[str, object] = {
            "session_id": self._realtime_session_id,
            "elapsed_seconds": round(elapsed, 1) if elapsed is not None else None,
        }
        if is_given(self._max_duration) and elapsed is not None:
            remaining = self._max_duration - elapsed
            extra["requested_max_duration"] = self._max_duration
            extra["remaining_seconds"] = round(remaining, 1)
            if remaining > 60:  # ended more than 60 s before the requested limit
                logger.warning(
                    "Runway avatar participant left unexpectedly before max_duration; "
                    "the server may have applied a lower limit than requested "
                    "(%.0fs elapsed, %.0fs requested). "
                    "The AgentSession will continue without video.",
                    elapsed,
                    self._max_duration,
                    extra=extra,
                )
                if self._realtime_session_id is not None:
                    self._schedule_log_session_status(self._realtime_session_id)
                return
        logger.warning(
            "Runway avatar participant left unexpectedly. "
            "The AgentSession will continue without video.",
            extra=extra,
        )
        if self._realtime_session_id is not None:
            self._schedule_log_session_status(self._realtime_session_id)

    async def _create_session(self, livekit_url: str, livekit_token: str, room_name: str) -> None:
        body: dict[str, object] = {
            "model": "gwm1_avatars",
            "avatar": self._avatar,
            "livekit": {
                "url": livekit_url,
                "token": livekit_token,
                "roomName": room_name,
                "agentIdentity": self._local_participant_identity,
            },
        }

        if is_given(self._max_duration):
            body["maxDuration"] = self._max_duration

        for attempt in range(self._conn_options.max_retry):
            try:
                async with self._ensure_http_session().post(
                    f"{self._api_url}/v1/realtime_sessions",
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "X-Runway-Version": API_VERSION,
                    },
                    json=body,
                    timeout=aiohttp.ClientTimeout(sock_connect=self._conn_options.timeout),
                ) as response:
                    if not response.ok:
                        text = await response.text()
                        raise APIStatusError(
                            "Runway API returned an error",
                            status_code=response.status,
                            body=text,
                        )
                    payload = await response.json()
                    session_id = payload.get("id") if isinstance(payload, dict) else None
                    if isinstance(session_id, str):
                        self._realtime_session_id = session_id
                    return

            except Exception as error:
                if isinstance(error, APIStatusError) and not error.retryable:
                    raise

                if isinstance(error, APIConnectionError):
                    logger.warning(
                        "failed to call Runway avatar API",
                        extra={"lk.pii.error": str(error), ATTR_ERROR_TYPE: type(error).__name__},
                    )
                else:
                    logger.exception("failed to call Runway avatar API")

                if attempt < self._conn_options.max_retry - 1:
                    await asyncio.sleep(self._conn_options.retry_interval)

        raise APIConnectionError("Failed to start Runway Avatar Session after all retries")

    def _ensure_end_session_task(self) -> asyncio.Task[None] | None:
        if self._end_session_task is not None:
            return self._end_session_task

        if self._room is None:
            return None

        self._session_ending = True
        self._end_session_task = asyncio.create_task(
            self._end_runway_realtime_session(self._room),
            name="runway_end_realtime_session",
        )
        return self._end_session_task

    async def _end_runway_realtime_session(self, room: rtc.Room) -> None:
        # Preferred path: data-channel END_CALL while the room is still connected.
        # The Runway worker handles this message and shuts the session down through
        # the normal "user ended call" lifecycle (COMPLETED, not CANCELLED).
        if room.isconnected():
            try:
                await room.local_participant.publish_data(
                    json.dumps({"type": "END_CALL"}).encode("utf-8"),
                    reliable=True,
                    destination_identities=[self._avatar_participant_identity],
                )
                logger.debug("sent Runway realtime session end call")
                return
            except Exception as exc:
                logger.warning(
                    "error ending Runway realtime session via data channel",
                    extra={"lk.pii.error": str(exc), ATTR_ERROR_TYPE: type(exc).__name__},
                )

        # Fallback for hard shutdowns where the room is already disconnected
        # (e.g. aclose() registered as a job shutdown callback runs after
        # room.disconnect()): cancel the session via API so we don't keep
        # billing until maxDuration.
        await self._cancel_runway_realtime_session()

    async def _log_session_status(self, session_id: str) -> None:
        """Query the Runway session status endpoint and log the result.

        Called after an unexpected avatar-participant disconnect so that the
        Runway-reported ``duration`` and any ``failureCode`` are visible in
        worker logs rather than being lost silently.
        """
        try:
            async with self._ensure_http_session().get(
                f"{self._api_url}/v1/realtime_sessions/{session_id}",
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "X-Runway-Version": API_VERSION,
                },
                timeout=aiohttp.ClientTimeout(total=self._conn_options.timeout),
            ) as response:
                if not response.ok:
                    logger.debug(
                        "could not retrieve Runway session status",
                        extra={
                            "session_id": session_id,
                            "http_status": response.status,
                        },
                    )
                    return
                payload = await response.json()
                if not isinstance(payload, dict):
                    return
                status = payload.get("status")
                duration = payload.get("duration")
                failure_code = payload.get("failureCode")
                extra: dict[str, object] = {
                    "session_id": session_id,
                    "runway_status": status,
                    "runway_duration_seconds": duration,
                }
                if failure_code is not None:
                    extra["runway_failure_code"] = failure_code
                logger.warning(
                    "Runway session status after unexpected avatar disconnect: "
                    "status=%s duration=%ss%s",
                    status,
                    duration,
                    f" failureCode={failure_code}" if failure_code is not None else "",
                    extra=extra,
                )
        except Exception as exc:
            logger.debug(
                "error fetching Runway session status",
                extra={"session_id": session_id, "error": str(exc)},
            )

    async def _cancel_runway_realtime_session(self) -> None:
        session_id = self._realtime_session_id
        if session_id is None:
            logger.warning("could not cancel Runway realtime session; no session id available")
            return

        try:
            async with self._ensure_http_session().delete(
                f"{self._api_url}/v1/realtime_sessions/{session_id}",
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "X-Runway-Version": API_VERSION,
                },
                timeout=aiohttp.ClientTimeout(total=self._conn_options.timeout),
            ) as response:
                if response.ok:
                    logger.debug(
                        "cancelled Runway realtime session",
                        extra={"session_id": session_id},
                    )
                else:
                    logger.warning(
                        "could not cancel Runway realtime session",
                        extra={
                            "session_id": session_id,
                            "status": response.status,
                            "lk.pii.body": await response.text(),
                        },
                    )
        except Exception as exc:
            logger.warning(
                "error cancelling Runway realtime session",
                extra={
                    "session_id": session_id,
                    "lk.pii.error": str(exc),
                    ATTR_ERROR_TYPE: type(exc).__name__,
                },
            )

    def _schedule_log_session_status(self, session_id: str) -> None:
        """Create a tracked task for _log_session_status.

        Keeps a strong reference in ``_pending_status_tasks`` so the task
        cannot be garbage-collected before it emits its log line.  The
        done-callback removes the reference when the task finishes.
        """
        task = asyncio.create_task(
            self._log_session_status(session_id),
            name=f"runway_log_session_status_{session_id}",
        )
        self._pending_status_tasks.add(task)
        task.add_done_callback(self._pending_status_tasks.discard)

    async def aclose(self) -> None:
        # Prevent the disconnect handler from spawning new status-lookup
        # tasks during teardown (must happen before anything else).
        self._session_ending = True

        # Deregister the handler before super().aclose() clears self._room,
        # so no late disconnect events can create new tasks after this point.
        if self._room is not None:
            self._room.off("participant_disconnected", self._on_participant_disconnected)

        if end_session_task := self._ensure_end_session_task():
            await asyncio.shield(end_session_task)

        # Wait for any in-flight status lookups so their log lines are
        # emitted before the session is torn down.
        if self._pending_status_tasks:
            await asyncio.gather(*self._pending_status_tasks, return_exceptions=True)
            self._pending_status_tasks.clear()

        await super().aclose()
