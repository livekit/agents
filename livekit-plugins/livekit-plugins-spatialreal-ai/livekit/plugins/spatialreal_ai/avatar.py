# Copyright 2026 SpatialReal.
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
import contextlib
import os
import time
from collections.abc import AsyncIterator, Coroutine
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from spatialreal import (
    AvatarSDKError,
    AvatarSession as SpatialRealSession,
    InterruptReason,
    LiveKitEgressConfig,
    PlaybackSignal,
    PlaybackState,
    PlaybackStateEvent,
    new_avatar_session,
)

from livekit import api, rtc
from livekit.agents import NOT_GIVEN, AgentSession, NotGivenOr, get_job_context, utils
from livekit.agents.voice.avatar import AudioSegmentEnd, AvatarSession as BaseAvatarSession
from livekit.agents.voice.io import AudioOutput
from livekit.agents.voice.room_io import ATTRIBUTE_PUBLISH_ON_BEHALF

from .log import logger
from .resumable_queue_io import ResumableQueueAudioOutput

DEFAULT_AVATAR_PARTICIPANT_IDENTITY = "spatialreal-avatar"
DEFAULT_AVATAR_PARTICIPANT_NAME = "spatialreal-avatar"
DEFAULT_SAMPLE_RATE = 24000
# Lifetime of the SpatialReal session. The server closes the session when it expires,
# so it has to outlive the call; the server caps it at 24h, less five minutes for clock skew.
DEFAULT_SESSION_TTL = timedelta(hours=24) - timedelta(minutes=5)
# TTL of the room-join token the SpatialReal egress uses. The egress rejoins the room
# across the whole session, so the token has to outlive the call too.
DEFAULT_LIVEKIT_TOKEN_TTL = timedelta(hours=24)
LIVEKIT_AVATAR_PUBLISH_SOURCES = ["camera", "microphone"]
# server capabilities: it can hold playback (pause/resume) while it keeps ingesting audio,
# and it reports each request's playback state with its played position
PLAYBACK_CONTROL_CAPABILITY = "playback_control"
PLAYBACK_STATE_CAPABILITY = "playback_state"

# attempts at startup, so a misconfiguration fails fast
PROVIDER_CONNECT_DELAYS_SECONDS = (0.0, 0.5, 1.0)
# a lost connection is retried for as long as the session lives, backing off up to the last
# delay; it stops only on an error that retrying can't fix, and then tries again on the
# next reply
PROVIDER_RECONNECT_DELAYS_SECONDS = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0)
# how long a reply waits for a reconnect in flight before it is given up on
PROVIDER_RECONNECT_WAIT_SECONDS = 3.0
PROVIDER_CONNECT_TIMEOUT_SECONDS = 15.0
PROVIDER_CLOSE_TIMEOUT_SECONDS = 5.0

# The server reports when a reply has played out. If that report never comes, the reply
# is finished locally once it should have played, plus this margin.
COMPLETION_MARGIN_SECONDS = 3.0
# allowance for a reply that hasn't started playing yet (inference and egress latency)
START_ALLOWANCE_SECONDS = 5.0

# No endpoint lives here: the SpatialReal SDK resolves them from the deployment it is told to
# use, so a new region or a moved deployment never needs a new release of this plugin.


def _egress_video_grants(room_name: str) -> api.VideoGrants:
    """Grants of the room-join token the SpatialReal egress uses to publish the avatar.

    The egress also publishes data, so the token must allow it.
    """
    return api.VideoGrants(
        room_join=True,
        room=room_name,
        can_subscribe=False,
        can_publish_data=True,
        can_publish_sources=LIVEKIT_AVATAR_PUBLISH_SOURCES,
    )


def _required(value: NotGivenOr[str], name: str, env: str) -> str:
    resolved = value if utils.is_given(value) else os.getenv(env)
    if not resolved:
        raise SpatialRealException(
            f"{name} must be set either by passing it to AvatarSession or "
            f"by setting the {env} environment variable"
        )
    return str(resolved)


def _optional(value: NotGivenOr[str], env: str) -> str:
    return str(value if utils.is_given(value) else os.getenv(env) or "")


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "invalid environment setting; using the default",
            extra={"variable": name, "lk.pii.actual_value": raw, "default_value": default},
        )
        return default
    if value <= 0:
        logger.warning(
            "environment setting must be positive; using the default",
            extra={"variable": name, "actual_value": value, "default_value": default},
        )
        return default
    return value


def _resolve_audio_tail(sink: AudioOutput | None) -> AudioOutput | None:
    while sink is not None and sink.next_in_chain is not None:
        sink = sink.next_in_chain
    return sink


def _resolve_local_participant_identity(room: rtc.Room) -> str:
    job_ctx = get_job_context(required=False)
    if job_ctx is not None:
        return job_ctx.local_participant_identity
    if room.isconnected():
        return room.local_participant.identity
    raise SpatialRealException("failed to get local participant identity")


def _worth_retrying(error: Exception) -> bool:
    """Whether reconnecting after this connect failure can plausibly succeed."""
    if not isinstance(error, AvatarSDKError):
        return True  # timeouts, network errors
    # the SDK doesn't count a 5xx from the session-token endpoint as retryable, but an
    # outage there is as temporary as one anywhere else
    if error.http_status is not None and error.http_status >= 500:
        return True
    return error.retryable


def _format_error_reason(error: BaseException) -> str:
    root: BaseException = error
    seen: set[int] = set()
    while id(root) not in seen:
        seen.add(id(root))
        cause = root.__cause__ or (None if root.__suppress_context__ else root.__context__)
        if cause is None:
            break
        root = cause
    message = str(root) or str(error)
    return f"{type(root).__name__}: {message}" if message else type(root).__name__


class SpatialRealException(Exception):
    """Exception raised for SpatialReal avatar integration errors."""


@dataclass(eq=False)
class _Reply:
    """One framework playout segment, sent to SpatialReal as one request."""

    req_id: str | None = None
    pushed: float = 0.0
    input_done: bool = False
    started_at: float | None = None
    # the last played position the server reported (start counts as 0), when, and
    # whether playback was held then; the position runs on from it while playing
    played_at_report: float = 0.0
    reported_at: float | None = None
    held: bool = False
    finished: bool = False
    completion_task: asyncio.Task[None] | None = None

    def report(self, played: float, now: float, *, held: bool) -> None:
        self.played_at_report, self.reported_at, self.held = played, now, held

    def played(self, now: float) -> float:
        if self.reported_at is None:
            return 0.0
        played = self.played_at_report + (0.0 if self.held else now - self.reported_at)
        return min(self.pushed, max(0.0, played))


class AvatarSession(BaseAvatarSession):
    """A SpatialReal avatar session.

    The LiveKit agent produces speech as usual. This plugin forwards the TTS audio
    to SpatialReal, and the SpatialReal avatar worker joins the LiveKit room to publish
    synchronized avatar audio/video.
    """

    def __init__(
        self,
        *,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        app_id: NotGivenOr[str] = NOT_GIVEN,
        avatar_id: NotGivenOr[str] = NOT_GIVEN,
        environment: NotGivenOr[str] = NOT_GIVEN,
        console_endpoint_url: NotGivenOr[str] = NOT_GIVEN,
        ingress_endpoint_url: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_identity: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_name: NotGivenOr[str] = NOT_GIVEN,
        idle_timeout_seconds: int = 0,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        livekit_token_ttl_seconds: NotGivenOr[int] = NOT_GIVEN,
    ) -> None:
        super().__init__()
        self._api_key = _required(api_key, "api_key", "SPATIALREAL_API_KEY")
        self._app_id = _required(app_id, "app_id", "SPATIALREAL_APP_ID")
        self._avatar_id = _required(avatar_id, "avatar_id", "SPATIALREAL_AVATAR_ID")

        if idle_timeout_seconds < 0:
            raise SpatialRealException("idle_timeout_seconds must be greater than or equal to 0")
        if utils.is_given(sample_rate) and sample_rate <= 0:
            raise SpatialRealException("sample_rate must be greater than 0")

        token_ttl = (
            int(livekit_token_ttl_seconds)
            if utils.is_given(livekit_token_ttl_seconds)
            else _int_env(
                "SPATIALREAL_LIVEKIT_TOKEN_TTL_SECONDS",
                int(DEFAULT_LIVEKIT_TOKEN_TTL.total_seconds()),
            )
        )
        if token_ttl <= 0:
            raise SpatialRealException("livekit_token_ttl_seconds must be greater than 0")
        self._livekit_token_ttl = timedelta(seconds=token_ttl)

        # The SDK owns where a deployment lives: it resolves the endpoints from `environment`
        # (its own default when unset). The two URLs are overrides for a deployment SpatialReal
        # hands you an address for; empty means "whatever the environment resolves to".
        self._environment = _optional(environment, "SPATIALREAL_ENVIRONMENT")
        self._console_endpoint_url = _optional(console_endpoint_url, "SPATIALREAL_CONSOLE_ENDPOINT")
        self._ingress_endpoint_url = _optional(ingress_endpoint_url, "SPATIALREAL_INGRESS_ENDPOINT")
        self._avatar_participant_identity = str(
            avatar_participant_identity
            if utils.is_given(avatar_participant_identity)
            else DEFAULT_AVATAR_PARTICIPANT_IDENTITY
        )
        self._avatar_participant_name = str(
            avatar_participant_name
            if utils.is_given(avatar_participant_name)
            else DEFAULT_AVATAR_PARTICIPANT_NAME
        )
        self._idle_timeout_seconds = idle_timeout_seconds
        self._sample_rate = sample_rate if utils.is_given(sample_rate) else None

        self._agent_session: AgentSession | None = None
        self._room: rtc.Room | None = None
        self._audio_buffer: ResumableQueueAudioOutput | None = None
        self._original_audio_output: AudioOutput | None = None
        self._original_audio_tail: AudioOutput | None = None
        self._livekit_egress: LiveKitEgressConfig | None = None
        self._resolved_sample_rate: int | None = None
        self._main_task: asyncio.Task[None] | None = None
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._initialized = False
        self._closing = False
        self._close_lock = asyncio.Lock()

        # provider connection
        self._provider: SpatialRealSession | None = None
        self._generation = 0
        self._expected_close_generations: set[int] = set()
        self._reconnect_task: asyncio.Task[bool] | None = None
        self._recovery_exhausted = False
        self._playback_control = False
        # serializes everything sent to the provider, so an interrupt can't overtake
        # the audio it is meant to stop (or the reverse)
        self._io_lock = asyncio.Lock()

        # replies: the one being fed (`_input`) and every one not yet played out
        self._input: _Reply | None = None
        self._replies: list[_Reply] = []
        self._drop_until_segment_end = False
        # bumped on every clear: audio taken from the queue before it is stale
        self._clear_generation = 0
        self._interrupt_pending = False
        # a send has the request open on the server before its id comes back
        self._send_in_flight = False
        # pause: what the framework asked for, and whether the server holds playback
        self._paused = False
        self._server_holding = False

    @property
    def avatar_identity(self) -> str:
        return self._avatar_participant_identity

    @property
    def provider(self) -> str:
        return "spatialreal"

    # --- lifecycle ----------------------------------------------------------------------

    async def start(
        self,
        agent_session: AgentSession,
        room: rtc.Room,
        *,
        livekit_url: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_key: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_secret: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """Start the SpatialReal avatar session and attach it to the agent output."""
        if self._initialized:
            logger.warning("avatar session already initialized")
            return

        # Validate before super().start(): it registers listeners and a join task, and a
        # raise after that point would leave them behind with no session to clean them up.
        url = str(livekit_url if utils.is_given(livekit_url) else os.getenv("LIVEKIT_URL", ""))
        key = str(
            livekit_api_key if utils.is_given(livekit_api_key) else os.getenv("LIVEKIT_API_KEY", "")
        )
        secret = str(
            livekit_api_secret
            if utils.is_given(livekit_api_secret)
            else os.getenv("LIVEKIT_API_SECRET", "")
        )
        if not url or not key or not secret:
            raise SpatialRealException(
                "livekit_url, livekit_api_key, and livekit_api_secret must be set by arguments "
                "or environment variables"
            )

        await super().start(agent_session, room)

        room_name = room.name
        egress_attributes = {ATTRIBUTE_PUBLISH_ON_BEHALF: _resolve_local_participant_identity(room)}
        livekit_token = (
            api.AccessToken(api_key=key, api_secret=secret)
            .with_kind("agent")
            .with_identity(self._avatar_participant_identity)
            .with_name(self._avatar_participant_name)
            .with_ttl(self._livekit_token_ttl)
            .with_attributes(egress_attributes)
            .with_grants(_egress_video_grants(room_name))
            .to_jwt()
        )
        self._livekit_egress = LiveKitEgressConfig(
            url=url,
            api_token=livekit_token,
            room_name=room_name,
            publisher_id=self._avatar_participant_identity,
            extra_attributes=egress_attributes,
            idle_timeout=self._idle_timeout_seconds,
        )
        sample_rate = self._sample_rate or (
            agent_session.tts.sample_rate if agent_session.tts else DEFAULT_SAMPLE_RATE
        )
        self._resolved_sample_rate = sample_rate
        self._agent_session = agent_session
        self._room = room
        self._original_audio_output = agent_session.output.audio
        self._original_audio_tail = _resolve_audio_tail(agent_session.output.audio)
        logger.debug("starting SpatialReal avatar session", extra={"room": room_name})

        try:
            await self._connect_with_retries()

            # wait_playback_start: the framework's playback_started (transcript sync,
            # first-frame metrics) fires when the server reports the avatar playing,
            # not when the first frame is handed over.
            self._audio_buffer = ResumableQueueAudioOutput(
                sample_rate=sample_rate,
                wait_playback_start=True,
                can_pause=self._playback_control,
            )
            await self._audio_buffer.start()
            self._audio_buffer.on("clear_buffer", self._on_clear_buffer)  # type: ignore[arg-type]
            self._audio_buffer.on("pause", self._on_pause)  # type: ignore[arg-type]
            self._audio_buffer.on("resume", self._on_resume)  # type: ignore[arg-type]

            # keep output wrappers (TranscriptSynchronizer, recorder, ...) in the chain
            agent_session.output.replace_audio_tail(self._audio_buffer)
            self._main_task = asyncio.create_task(
                self._forward_audio(), name="spatialreal_avatar_audio_forwarder"
            )
            self._initialized = True

            # Interruption is owned by the framework: pause holds a candidate
            # interruption, resume restores a rejected one, clear_buffer confirms one.
            @agent_session.on("close")
            def _on_session_close(_: Any) -> None:
                self._spawn(self.aclose(), name="spatialreal_avatar_session_close")

        except asyncio.CancelledError:
            await self.aclose()
            raise
        except Exception as e:
            logger.debug("SpatialReal avatar session startup failed", exc_info=True)
            await self.aclose()
            raise SpatialRealException(
                "Failed to start SpatialReal avatar session. Check SpatialReal credentials, "
                "LiveKit room auth/token configuration, endpoint URLs, and outbound network "
                f"access. room={room_name}, avatar_id={self._avatar_id}, "
                f"ingress_endpoint_url={self._ingress_endpoint_url or '(from environment)'}, "
                f"sample_rate={sample_rate}. Reason: {_format_error_reason(e)}"
            ) from None

    async def aclose(self) -> None:
        async with self._close_lock:
            if self._closing:
                return
            self._closing = True

            current = asyncio.current_task()
            tasks = [t for t in self._background_tasks if t is not current and not t.done()]
            if self._main_task is not None:
                tasks.append(self._main_task)
                self._main_task = None
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

            self._finish_all(reason="session_close")
            self._detach_audio_output()
            if self._audio_buffer is not None:
                await self._audio_buffer.aclose()
                self._audio_buffer = None

            provider, self._provider = self._provider, None
            if provider is not None:
                try:
                    await provider.close()
                    logger.debug("SpatialReal avatar session closed")
                except Exception as e:
                    logger.warning("error closing SpatialReal avatar session", exc_info=e)

            # The base class removes the avatar participant from the room and unregisters
            # what it registered in start(). It reads _agent_session and _room, so it runs
            # before they are cleared.
            try:
                await super().aclose()
            except Exception as e:
                logger.warning("error in base avatar session close", exc_info=e)

            self._initialized = False
            self._room = None
            self._agent_session = None
            self._original_audio_output = None
            self._original_audio_tail = None

    def _detach_audio_output(self) -> None:
        if self._agent_session is None or self._audio_buffer is None:
            return
        output = self._agent_session.output
        if output.audio is self._audio_buffer:
            # no wrappers were present, so the whole chain was replaced
            output.audio = self._original_audio_output
        elif (
            _resolve_audio_tail(output.audio) is self._audio_buffer
            and self._original_audio_tail is not None
        ):
            output.replace_audio_tail(self._original_audio_tail)

    # --- provider connection ------------------------------------------------------------

    async def _connect(self) -> None:
        if self._livekit_egress is None or self._resolved_sample_rate is None:
            raise SpatialRealException("SpatialReal provider configuration is unavailable")
        self._generation += 1
        generation = self._generation
        provider = new_avatar_session(
            api_key=self._api_key,
            app_id=self._app_id,
            avatar_id=self._avatar_id,
            **self._endpoint_options(),
            expire_at=datetime.now(timezone.utc) + DEFAULT_SESSION_TTL,
            livekit_egress=self._livekit_egress,
            sample_rate=self._resolved_sample_rate,
            on_playback=lambda signal: self._on_playback_signal(signal, generation),
            on_playback_state=lambda event: self._on_playback_state(event, generation),
            on_error=lambda error: self._on_provider_error(generation, error),
            on_close=lambda: self._on_provider_lost(generation, "provider_closed"),
        )

        async def _start() -> None:
            await provider.init()
            await provider.start()

        try:
            await asyncio.wait_for(_start(), timeout=PROVIDER_CONNECT_TIMEOUT_SECONDS)
        except BaseException:
            await self._close_quietly(provider, generation)
            raise
        # pause needs the played position too: time held isn't time played
        self._playback_control = {PLAYBACK_CONTROL_CAPABILITY, PLAYBACK_STATE_CAPABILITY} <= set(
            provider.capabilities
        )
        self._provider = provider

    async def _connect_with_retries(self) -> int:
        last_error: Exception | None = None
        for attempt, delay in enumerate(PROVIDER_CONNECT_DELAYS_SECONDS, start=1):
            if delay > 0:
                await asyncio.sleep(delay)
            if self._closing:
                raise SpatialRealException("SpatialReal avatar session is closing")
            try:
                await self._connect()
                return attempt
            except asyncio.CancelledError:
                raise
            except Exception as error:
                last_error = error
                logger.warning(
                    "SpatialReal provider connect attempt failed",
                    exc_info=error,
                    extra={"attempt": attempt},
                )
        assert last_error is not None
        raise last_error

    async def _close_quietly(self, provider: SpatialRealSession, generation: int) -> None:
        self._expected_close_generations.add(generation)
        try:
            await asyncio.wait_for(provider.close(), timeout=PROVIDER_CLOSE_TIMEOUT_SECONDS)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.warning("SpatialReal provider close did not complete cleanly", exc_info=error)
        finally:
            self._expected_close_generations.discard(generation)

    def _on_provider_error(self, generation: int, error: Exception) -> None:
        """An error the SDK reported. Only one carrying a close code ends the connection.

        The SDK also reports server errors on a connection that stays open: an error
        relayed from upstream, or one about a single request. Those must not tear down
        a healthy connection; if the socket does close, on_close reports it.
        """
        if self._closing or generation != self._generation:
            return
        if getattr(error, "close_code", None) is not None:
            self._on_provider_lost(generation, "provider_error", error)
            return
        req_id = getattr(error, "req_id", None)
        reply = self._reply_for(req_id) if req_id else None
        if reply is None:
            logger.warning("SpatialReal reported an error", exc_info=error)
            return
        logger.warning(
            "SpatialReal request failed; finishing its reply",
            exc_info=error,
            extra={"request_id": req_id},
        )
        self._abandon(reply, reason="request_error")

    def _on_provider_lost(
        self, generation: int, reason: str, error: Exception | None = None
    ) -> None:
        if (
            self._closing
            or generation != self._generation
            or generation in self._expected_close_generations
            or self._provider is None  # already being replaced
        ):
            return
        logger.warning(
            "SpatialReal provider connection lost",
            exc_info=error,
            extra={"generation": generation, "reason": reason},
        )
        # whatever the lost connection was playing won't play: finish it, and drop the
        # rest of a reply that is still being fed
        self._finish_all(reason=reason, drop_rest=True)
        provider, self._provider = self._provider, None
        self._start_reconnect(provider, generation, reason)

    def _start_reconnect(
        self, lost: SpatialRealSession | None, generation: int, reason: str
    ) -> None:
        if self._reconnect_task is not None and not self._reconnect_task.done():
            return
        self._reconnect_task = asyncio.create_task(
            self._reconnect(lost, generation, reason), name="spatialreal_provider_reconnect"
        )
        self._background_tasks.add(self._reconnect_task)
        self._reconnect_task.add_done_callback(self._background_tasks.discard)

    async def _reconnect(
        self, lost: SpatialRealSession | None, generation: int, reason: str
    ) -> bool:
        self._recovery_exhausted = False
        if lost is not None:
            await self._close_quietly(lost, generation)
        attempt = 0
        while not self._closing:
            delay = PROVIDER_RECONNECT_DELAYS_SECONDS[
                min(attempt, len(PROVIDER_RECONNECT_DELAYS_SECONDS) - 1)
            ]
            attempt += 1
            if delay > 0:
                await asyncio.sleep(delay)
            if self._closing:
                break
            try:
                await self._connect()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                if not _worth_retrying(error):
                    # retrying won't fix it (credentials, quota, ...): stop, and try again
                    # when the next reply comes
                    self._recovery_exhausted = True
                    logger.error(
                        "SpatialReal provider reconnect failed; retrying on the next reply",
                        extra={"reason": f"{reason}:{_format_error_reason(error)}"},
                    )
                    return False
                logger.warning(
                    "SpatialReal provider reconnect attempt failed",
                    exc_info=error,
                    extra={"attempt": attempt, "reason": reason},
                )
                continue
            logger.info("SpatialReal provider reconnected", extra={"attempt": attempt})
            return True
        return False

    async def _ready_provider(self) -> SpatialRealSession:
        """The live provider, waiting a bounded time for a reconnect in flight."""
        if self._provider is None and self._recovery_exhausted and not self._closing:
            self._start_reconnect(None, self._generation, "next_reply")
        task = self._reconnect_task
        if self._provider is None and task is not None and not task.done():
            # a reply doesn't wait out a long outage: it is given up on, and the
            # reconnect carries on for the next one
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(task), PROVIDER_RECONNECT_WAIT_SECONDS)
        if self._provider is None:
            raise SpatialRealException("SpatialReal provider is unavailable")
        return self._provider

    # --- audio forwarding ---------------------------------------------------------------

    async def _forward_audio(self) -> None:
        assert self._audio_buffer is not None
        async for item in self._audio_buffer:
            clear_generation = self._clear_generation
            try:
                if isinstance(item, AudioSegmentEnd):
                    await self._end_input(clear_generation)
                else:
                    await self._send_frame(item, clear_generation)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self._input_failed(item, error, clear_generation)

    @contextlib.asynccontextmanager
    async def _provider_io(self) -> AsyncIterator[SpatialRealSession]:
        """The live provider, held exclusively; waits out a reconnect in flight.

        A provider that fails while in use is reported as lost, under its own generation,
        so a stale reference can never tear down its replacement.
        """
        while True:
            provider = await self._ready_provider()
            generation = self._generation
            async with self._io_lock:
                if provider is not self._provider:
                    continue  # replaced while waiting for the lock
                await self._send_pending_interrupt(provider)
                try:
                    yield provider
                except Exception as error:
                    self._on_provider_lost(generation, "forwarding_error", error)
                    raise
                return

    async def _send_frame(self, frame: rtc.AudioFrame, clear_generation: int) -> None:
        if self._drop_until_segment_end:
            return
        if self._input is None:
            # the framework counts the reply from its first frame, so it gets a record
            # (and a finish) even if sending it fails
            self._input = _Reply()
            self._replies.append(self._input)
        reply = self._input
        async with self._provider_io() as provider:
            if clear_generation != self._clear_generation or reply.finished:
                return
            self._send_in_flight = True
            try:
                reply.req_id = await provider.send_audio(bytes(frame.data), end=False)
            finally:
                self._send_in_flight = False
            reply.pushed += frame.duration
            if self._paused and not self._server_holding and self._playback_control:
                # paused before this reply reached the server: hold it from the start
                await self._hold(provider)

    async def _end_input(self, clear_generation: int) -> None:
        if self._drop_until_segment_end:
            self._drop_until_segment_end = False
            return
        reply, self._input = self._input, None
        if reply is None or reply.finished:
            return
        if reply.req_id is None:
            self._finish(reply, interrupted=True, reason="no_audio_sent")
            return
        try:
            async with self._provider_io() as provider:
                if clear_generation != self._clear_generation or reply.finished:
                    return
                await provider.send_audio(b"", end=True)
                reply.input_done = True
        except Exception:
            self._finish(reply, interrupted=True, reason="forwarding_error")
            raise
        self._arm_completion_fallback(reply)

    def _input_failed(
        self, item: rtc.AudioFrame | AudioSegmentEnd, error: Exception, clear_generation: int
    ) -> None:
        if self._recovery_exhausted:
            logger.warning("SpatialReal provider is unavailable; finishing the reply")
        else:
            logger.error("SpatialReal provider audio forwarding failed", exc_info=error)
        if clear_generation != self._clear_generation:
            return  # the reply was interrupted meanwhile, and the clear finished it
        reply, self._input = self._input, None
        if reply is None:
            return  # already finished (a lost connection or a pause timeout drops its rest)
        self._finish(reply, interrupted=True, reason="forwarding_error")
        # the end marker of this reply is still to come: drop what is left of it
        self._drop_until_segment_end = isinstance(item, rtc.AudioFrame)

    async def _send_pending_interrupt(self, provider: SpatialRealSession) -> None:
        if not self._interrupt_pending:
            return
        self._interrupt_pending = False
        try:
            await provider.interrupt()
        except Exception as e:
            logger.warning("failed to interrupt SpatialReal avatar", exc_info=e)

    # --- framework events ---------------------------------------------------------------

    def _on_clear_buffer(self) -> None:
        """A confirmed interruption: finish what is playing and stop the server."""
        if self._closing:
            return
        self._clear_generation += 1
        self._paused = False
        # LiveKit flushes before clearing, and the clear can drain the queued segment end,
        # so the clear is itself the boundary of the interrupted reply
        self._drop_until_segment_end = False
        sent = self._send_in_flight or any(r.req_id is not None for r in self._replies)
        self._finish_all(reason="interrupt")
        self._finish_drained_segments()
        if not sent:
            return
        self._interrupt_pending = True
        self._spawn(self._interrupt(), name="spatialreal_avatar_interrupt")

    def _finish_drained_segments(self) -> None:
        """Finish segments the clear drained from the queue before any frame was read.

        The framework counts a segment when it captures the first frame, so one cleared
        before it reached us has no record here, but still needs its finish.
        """
        buffer = self._audio_buffer
        if buffer is None:
            return
        for _ in range(buffer._pending_playback_count):
            buffer.notify_playback_started()
            buffer.notify_playback_finished(playback_position=0.0, interrupted=True)

    async def _interrupt(self) -> None:
        async with self._io_lock:
            provider = self._provider
            if provider is None:
                self._interrupt_pending = False  # a replacement connection has nothing to stop
                return
            await self._send_pending_interrupt(provider)
        logger.debug("SpatialReal avatar interrupted")

    def _on_pause(self) -> None:
        if self._closing:
            return
        self._paused = True
        self._spawn(self._apply_pause(), name="spatialreal_avatar_pause")

    def _on_resume(self) -> None:
        if self._closing:
            return
        self._paused = False
        self._spawn(self._apply_resume(), name="spatialreal_avatar_resume")

    async def _apply_pause(self) -> None:
        async with self._io_lock:
            provider = self._provider
            if provider is None:
                return
            await self._send_pending_interrupt(provider)
            in_flight = any(r.req_id is not None for r in self._replies)
            # with nothing sent yet the reply is held as soon as its first frame goes out
            if self._paused and not self._server_holding and in_flight:
                await self._hold(provider)

    async def _apply_resume(self) -> None:
        async with self._io_lock:
            provider = self._provider
            if provider is None or self._paused or not self._server_holding:
                return
            try:
                await provider.resume()
            except Exception as e:
                logger.warning("failed to resume SpatialReal avatar playback", exc_info=e)
            self._set_held(False)
            logger.debug(
                "SpatialReal avatar playback resumed (server-side)",
                extra={"request_id": self._latest_req_id()},
            )

    async def _hold(self, provider: SpatialRealSession) -> None:
        try:
            await provider.pause()
        except Exception as e:
            logger.warning("failed to pause SpatialReal avatar playback", exc_info=e)
            return
        self._set_held(True)
        logger.debug(
            "SpatialReal avatar playback paused (server-side)",
            extra={"request_id": self._latest_req_id()},
        )

    def _set_held(self, held: bool) -> None:
        # the server's reply refines the position; until then it runs on from here
        self._server_holding = held
        now = time.time()
        for reply in self._replies:
            if reply.reported_at is not None:
                reply.report(reply.played(now), now, held=held)

    # --- server events ------------------------------------------------------------------

    def _latest_req_id(self) -> str | None:
        return next((r.req_id for r in reversed(self._replies) if r.req_id), None)

    def _reply_for(self, req_id: str) -> _Reply | None:
        if not req_id:
            return None
        return next((r for r in self._replies if r.req_id == req_id), None)

    def _on_playback_signal(self, signal: PlaybackSignal, generation: int) -> None:
        if generation != self._generation:
            return
        # an unknown request already finished (the egress can repeat end=true) or
        # belongs to a reply that was interrupted
        reply = self._reply_for(signal.req_id)
        if reply is None:
            return
        self._mark_started(reply, source="spatialreal_transport_frame")
        if signal.end:
            self._finish(reply, interrupted=False, reason="provider_end")

    def _on_playback_state(self, event: PlaybackStateEvent, generation: int) -> None:
        # start and end arrive through the playback signal; this gives the played position,
        # and tells when the server gave up on a held pause
        if generation != self._generation:
            return
        reply = self._reply_for(event.req_id)
        if reply is None:
            return
        if event.state in (PlaybackState.PLAYING, PlaybackState.PAUSED):
            reply.report(
                event.played_ms / 1000, time.time(), held=event.state == PlaybackState.PAUSED
            )
            return
        if event.state != PlaybackState.INTERRUPTED:
            return
        # Interruptions we ask for finish their replies first, so a known reply being
        # interrupted is the server's doing: a held pause timed out, or a newer request
        # preempted it. Either way it stopped at the position the server reports.
        reply.report(event.played_ms / 1000, time.time(), held=True)
        if event.reason == InterruptReason.PAUSE_TIMEOUT:
            logger.warning(
                "SpatialReal avatar pause timed out on the server; finishing the reply",
                extra={"request_id": event.req_id, "played_ms": event.played_ms},
            )
            self._paused = False
            self._server_holding = False
        else:
            logger.warning(
                "SpatialReal avatar reply interrupted by the server; finishing it",
                extra={
                    "request_id": event.req_id,
                    "reason": event.reason,
                    "played_ms": event.played_ms,
                },
            )
        self._abandon(reply, reason=f"server_{event.reason or 'interrupted'}")

    def _abandon(self, reply: _Reply, *, reason: str) -> None:
        """The server dropped this reply's request: finish it as interrupted."""
        if reply is self._input:
            self._input = None
            self._drop_until_segment_end = True
            # the server dropped the request, but the SDK still has it open: close it, or
            # the next reply would be sent under the abandoned request id
            self._interrupt_pending = True
            self._spawn(self._interrupt(), name="spatialreal_avatar_abandon")
        self._finish(reply, interrupted=True, reason=reason)

    # --- reply bookkeeping --------------------------------------------------------------

    def _mark_started(self, reply: _Reply, *, source: str) -> None:
        if reply.started_at is not None:
            return
        reply.started_at = time.time()
        if reply.reported_at is None:
            reply.report(0.0, reply.started_at, held=False)
        if self._audio_buffer is not None:
            self._audio_buffer.notify_playback_started()
        logger.debug(
            "SpatialReal avatar playback started",
            extra={"request_id": reply.req_id, "source": source},
        )
        if reply.input_done:
            # the fallback deadline now counts from the real start
            self._arm_completion_fallback(reply)

    def _finish(self, reply: _Reply, *, interrupted: bool, reason: str) -> None:
        """Tell the framework one reply is done. Each reply is finished exactly once."""
        if reply.finished:
            return
        reply.finished = True
        position = reply.played(time.time()) if interrupted else reply.pushed
        if reply in self._replies:
            self._replies.remove(reply)
        if self._input is reply:
            self._input = None
        task = reply.completion_task
        reply.completion_task = None
        if task is not None and task is not asyncio.current_task():
            task.cancel()
        if not self._replies:
            self._server_holding = False

        logger.debug(
            "SpatialReal avatar segment playback completed",
            extra={
                "request_id": reply.req_id,
                "reason": reason,
                "interrupted": interrupted,
                "playback_position": round(position, 3),
                "pushed_duration": round(reply.pushed, 3),
            },
        )
        if self._audio_buffer is None:
            return
        if reply.started_at is None:
            # the framework expects playback_started before playback_finished
            self._audio_buffer.notify_playback_started()
        self._audio_buffer.notify_playback_finished(
            playback_position=position, interrupted=interrupted
        )

    def _finish_all(self, *, reason: str, drop_rest: bool = False) -> None:
        if drop_rest and self._input is not None:
            self._drop_until_segment_end = True
        for reply in list(self._replies):
            self._finish(reply, interrupted=True, reason=reason)
        self._server_holding = False

    def _arm_completion_fallback(self, reply: _Reply) -> None:
        if reply.completion_task is not None:
            reply.completion_task.cancel()
        reply.completion_task = self._spawn(
            self._completion_fallback(reply), name="spatialreal_avatar_completion_fallback"
        )

    async def _completion_fallback(self, reply: _Reply) -> None:
        armed_at = time.time()
        while not reply.finished:
            now = time.time()
            if reply.held or self._server_holding:
                # time held by a pause isn't playback: wait it out
                await asyncio.sleep(COMPLETION_MARGIN_SECONDS)
                continue
            if reply.reported_at is None:
                deadline = armed_at + reply.pushed + START_ALLOWANCE_SECONDS
            else:
                # when the rest should have played out; each server report moves it, so it
                # is worked out again on every wake-up
                deadline = reply.reported_at + reply.pushed - reply.played_at_report
            deadline += COMPLETION_MARGIN_SECONDS
            if now < deadline:
                await asyncio.sleep(deadline - now)
                continue
            logger.warning(
                "SpatialReal reported no end of playback; finishing the reply",
                extra={"request_id": reply.req_id},
            )
            self._finish(reply, interrupted=False, reason="completion_fallback")

    # --- helpers ------------------------------------------------------------------------

    def _spawn(self, coro: Coroutine[Any, Any, Any], *, name: str) -> asyncio.Task[Any] | None:
        if self._closing:
            coro.close()
            return None
        task = asyncio.create_task(coro, name=name)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    def _endpoint_options(self) -> dict[str, str]:
        options = {
            "environment": self._environment,
            "console_endpoint_url": self._console_endpoint_url,
            "ingress_endpoint_url": self._ingress_endpoint_url,
        }
        return {key: value for key, value in options.items() if value}
