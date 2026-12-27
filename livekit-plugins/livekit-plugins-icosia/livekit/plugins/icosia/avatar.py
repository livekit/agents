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
import contextlib
import os
import time
from dataclasses import dataclass
from typing import Any, Literal

from livekit import api as lk_api, rtc
from livekit.agents import (
    NOT_GIVEN,
    AgentSession,
    ErrorEvent,
    NotGivenOr,
    get_job_context,
    utils,
)
from livekit.agents.utils import is_given
from livekit.agents.voice import io as voice_io
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession
from livekit.agents.voice.room_io import ATTRIBUTE_PUBLISH_ON_BEHALF

from .audio import ICOSIA_SAMPLE_RATE, ICOSIA_SAMPLE_WIDTH_BYTES, Pcm24kMonoResampler
from .client import IcosiaAPIClient
from .errors import AvatarError, AvatarErrorReason, IcosiaError
from .log import logger
from .realtime import IcosiaRealtimeController
from .types import (
    AspectRatio,
    CameraMode,
    CommandReceipt,
    ConversationalState,
    IdleMode,
    Intensity,
    InterruptMode,
    SessionProfile,
    SessionQuality,
    SessionReadyInfo,
)

DEFAULT_AVATAR_IDENTITY = "icosia-avatar-agent"
DEFAULT_AVATAR_NAME = "icosia-avatar-agent"


def _audio_tail(output: voice_io.AudioOutput | None) -> voice_io.AudioOutput | None:
    while output is not None and output.next_in_chain is not None:
        output = output.next_in_chain
    return output


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        with contextlib.suppress(BaseException):
            task.exception()


@dataclass
class _ActiveClip:
    clip_id: str
    started_at: float
    done_future: asyncio.Future[CommandReceipt] | None
    bytes_sent: int = 0
    flushed: bool = False
    finished: bool = False
    finish_task: asyncio.Task[None] | None = None


class IcosiaAudioOutput(voice_io.AudioOutput):
    """LiveKit ``AudioOutput`` sink that streams TTS audio to ICOSIA ICO-1."""

    def __init__(
        self,
        controller: IcosiaRealtimeController,
        *,
        interrupt_fade_ms: int = 120,
        chunk_bytes: int = 4_800,
    ) -> None:
        super().__init__(
            label="icosia_avatar",
            capabilities=voice_io.AudioOutputCapabilities(pause=False),
            sample_rate=ICOSIA_SAMPLE_RATE,
        )
        self._controller = controller
        self._interrupt_fade_ms = interrupt_fade_ms
        self._chunk_bytes = max(2, chunk_bytes - (chunk_bytes % 2))
        self._resampler = Pcm24kMonoResampler(target_rate=ICOSIA_SAMPLE_RATE)

        self._active_clip: _ActiveClip | None = None
        self._closed = False
        self._closed_segment_active = False
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def _spawn(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    def _clip_duration_s(self, byte_count: int) -> float:
        return byte_count / float(ICOSIA_SAMPLE_RATE * ICOSIA_SAMPLE_WIDTH_BYTES)

    def _estimated_played_s(self, clip: _ActiveClip) -> float:
        submitted = self._clip_duration_s(clip.bytes_sent)
        elapsed = max(0.0, time.time() - clip.started_at)
        return min(submitted, elapsed)

    def _complete_clip(
        self, clip: _ActiveClip, *, playback_position: float, interrupted: bool
    ) -> None:
        if clip.finished:
            return
        clip.finished = True
        if self._active_clip is clip:
            self._active_clip = None
        self.on_playback_finished(
            playback_position=playback_position,
            interrupted=interrupted,
        )

    def _finish_closed_segments(self) -> None:
        while self._pending_playback_count > 0:
            self.on_playback_finished(playback_position=0.0, interrupted=True)

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        """Capture an audio frame, resample to 24 kHz mono PCM16, and stream to ICO-1."""
        if self._closed:
            await super().capture_frame(frame)
            self._closed_segment_active = True
            return
        if (
            self._active_clip is not None
            and self._active_clip.flushed
            and not self._active_clip.finished
        ):
            finish_task = self._active_clip.finish_task
            if finish_task is not None and not finish_task.done():
                await asyncio.shield(finish_task)

        if self._active_clip is None:
            self._resampler.reset()
            clip_id, done_fut = await self._controller.open_audio_clip(
                when="now", wait_for_done=True
            )
            await super().capture_frame(frame)
            now = time.time()
            self._active_clip = _ActiveClip(clip_id=clip_id, started_at=now, done_future=done_fut)
            self.on_playback_started(created_at=now)
        else:
            await super().capture_frame(frame)

        pcm = self._resampler.push(frame)
        if pcm:
            await self._send_chunked(self._active_clip, pcm)

    async def _send_chunked(self, clip: _ActiveClip, pcm: bytes) -> None:
        for offset in range(0, len(pcm), self._chunk_bytes):
            chunk = pcm[offset : offset + self._chunk_bytes]
            await self._controller.send_audio_bytes(chunk)
            clip.bytes_sent += len(chunk)

    def flush(self) -> None:
        """Flush buffered audio and finish the current speech clip."""
        if self._closed_segment_active or (self._closed and self._pending_playback_count > 0):
            super().flush()
            self._closed_segment_active = False
            asyncio.get_running_loop().call_soon(self._finish_closed_segments)
            return
        clip = self._active_clip
        if clip is None or clip.flushed:
            return
        super().flush()
        clip.flushed = True
        tail = self._resampler.flush()
        clip.finish_task = self._spawn(self._finish_clip(clip, tail))

    async def _finish_clip(self, clip: _ActiveClip, tail: bytes) -> None:
        try:
            if tail and not clip.finished:
                await self._controller.send_audio_bytes(tail)
                clip.bytes_sent += len(tail)
            if not clip.finished:
                await self._controller.close_audio_clip(clip.clip_id)
            if not clip.finished and clip.done_future is not None and not clip.done_future.done():
                await asyncio.wait_for(clip.done_future, timeout=30.0)
        except asyncio.CancelledError:
            self._complete_clip(
                clip,
                playback_position=self._estimated_played_s(clip),
                interrupted=True,
            )
            raise
        except Exception as exc:
            logger.debug("ICOSIA audio clip %s completion notice", clip.clip_id, exc_info=exc)
            self._complete_clip(
                clip,
                playback_position=self._estimated_played_s(clip),
                interrupted=True,
            )
            return
        self._complete_clip(
            clip,
            playback_position=self._clip_duration_s(clip.bytes_sent),
            interrupted=False,
        )

    def clear_buffer(self) -> None:
        """Interrupt active speech immediately and discard buffered audio."""
        if self._closed_segment_active or (
            self._active_clip is None and self._pending_playback_count > 0
        ):
            super().flush()
            self._closed_segment_active = False
            self._finish_closed_segments()
            return

        clip = self._active_clip
        if clip is not None and not clip.flushed:
            super().flush()
            clip.flushed = True

        self._resampler.reset()

        if clip is not None and not clip.finished:
            played = self._estimated_played_s(clip)
            if clip.done_future is not None and not clip.done_future.done():
                clip.done_future.cancel()
            if clip.finish_task is not None and not clip.finish_task.done():
                clip.finish_task.cancel()
            self._complete_clip(clip, playback_position=played, interrupted=True)

        if not self._closed:
            self._spawn(self._send_interrupt())

    async def _send_interrupt(self) -> None:
        try:
            await self._controller.send_command(
                {
                    "event": "intervene.interrupt",
                    "mode": "hard",
                    "fade_ms": self._interrupt_fade_ms,
                },
                wait_for="accepted",
            )
        except Exception as exc:
            logger.debug("ICOSIA interrupt command error", exc_info=exc)

    async def aclose(self) -> None:
        """Cancel any pending background tasks."""
        self._closed = True
        clip = self._active_clip
        if clip is not None and not clip.finished:
            if not clip.flushed:
                super().flush()
                clip.flushed = True
            played = self._estimated_played_s(clip)
            if clip.done_future is not None and not clip.done_future.done():
                clip.done_future.cancel()
            if clip.finish_task is not None and not clip.finish_task.done():
                clip.finish_task.cancel()
            self._complete_clip(clip, playback_position=played, interrupted=True)

        for task in list(self._bg_tasks):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._bg_tasks.clear()


class AvatarSession(BaseAvatarSession[Literal["error"]]):
    """LiveKit Agents avatar session backed by ICOSIA ICO-1 native BYO LiveKit output."""

    def __init__(
        self,
        *,
        avatar_id: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        quality: SessionQuality = "720p",
        profile: SessionProfile = "interactive_stream",
        idle_mode: IdleMode = "silent_listen",
        aspect_ratio: NotGivenOr[AspectRatio] = NOT_GIVEN,
        scene_prompt: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_identity: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_name: NotGivenOr[str] = NOT_GIVEN,
        data_channel: bool = True,
        keepalive_interval_s: float = 20.0,
        idle_timeout_s: int | None = None,
        max_duration_s: int | None = None,
    ) -> None:
        super().__init__()
        self._avatar_id = avatar_id if is_given(avatar_id) else os.getenv("ICOSIA_AVATAR_ID")
        self._quality: SessionQuality = quality
        self._profile: SessionProfile = profile
        self._idle_mode: IdleMode = idle_mode
        self._aspect_ratio: AspectRatio | None = aspect_ratio if is_given(aspect_ratio) else None
        self._scene_prompt: str | None = scene_prompt if is_given(scene_prompt) else None
        self._avatar_participant_identity = (
            avatar_participant_identity
            if is_given(avatar_participant_identity)
            else DEFAULT_AVATAR_IDENTITY
        )
        self._avatar_participant_name = (
            avatar_participant_name if is_given(avatar_participant_name) else DEFAULT_AVATAR_NAME
        )
        self._data_channel = data_channel
        self._keepalive_interval_s = keepalive_interval_s
        self._idle_timeout_s = idle_timeout_s
        self._max_duration_s = max_duration_s

        resolved_key = api_key if is_given(api_key) else None
        resolved_base = base_url if is_given(base_url) else None
        self._client = IcosiaAPIClient(api_key=resolved_key, base_url=resolved_base)
        self._session_id: str | None = None
        self._controller: IcosiaRealtimeController | None = None
        self._audio_output: IcosiaAudioOutput | None = None
        self._previous_audio_output: voice_io.AudioOutput | None = None
        self._keepalive_task: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._provisioning_task: asyncio.Task[SessionReadyInfo] | None = None
        self._close_lock = asyncio.Lock()
        self._close_requested = False
        self._base_started = False
        self._started = False
        self._error_emitted = False
        self._reap_tasks: set[asyncio.Task[None]] = set()
        self._ready_info: SessionReadyInfo | None = None
        self._session_ref: AgentSession[Any] | None = None
        self._room_ref: rtc.Room | None = None
        self._room_was_connected = False
        self._room_disconnected = False
        self._close_handler: Any = None
        self._participant_disconnected_handler: Any = None
        self._room_disconnected_handler: Any = None
        self._room_connection_state_handler: Any = None
        self._closed = False

    @property
    def avatar_identity(self) -> str:
        """Return the LiveKit participant identity of the ICOSIA avatar."""
        return self._avatar_participant_identity

    @property
    def provider(self) -> str:
        """Return the avatar provider identifier."""
        return "icosia"

    @property
    def session_id(self) -> str | None:
        """Return the active ICOSIA session UUID, if started."""
        return self._session_id

    @property
    def ready_info(self) -> SessionReadyInfo | None:
        """Return the ``session.ready`` metadata received from ICOSIA."""
        return self._ready_info

    @property
    def audio_output(self) -> IcosiaAudioOutput | None:
        """Return the active ``IcosiaAudioOutput`` sink, if started."""
        return self._audio_output

    def _attach_audio_output(
        self, agent_session: AgentSession[Any], sink: IcosiaAudioOutput
    ) -> None:
        output = agent_session.output
        if hasattr(output, "replace_audio_tail"):
            self._previous_audio_output = _audio_tail(output.audio)
            output.replace_audio_tail(sink)
        else:
            self._previous_audio_output = output.audio
            output.audio = sink

    def _restore_audio_output(self) -> bool:
        if self._session_ref is None or self._audio_output is None:
            return False
        output = self._session_ref.output
        prev = self._previous_audio_output
        self._previous_audio_output = None
        if _audio_tail(output.audio) is not self._audio_output:
            return False
        if prev is None:
            output.audio = None
            return False
        if output.audio is self._audio_output or not hasattr(output, "replace_audio_tail"):
            output.audio = prev
        else:
            output.replace_audio_tail(prev)
        return True

    def _attach_room_listeners(self, room: rtc.Room) -> None:
        self._room_ref = room
        self._room_was_connected = bool(room.isconnected())
        self._room_disconnected = False
        if not hasattr(room, "on"):
            return

        def _on_participant_disconnected(participant: rtc.RemoteParticipant) -> None:
            self._on_participant_disconnected(participant)

        def _on_room_disconnected(*_args: Any) -> None:
            self._room_disconnected = True

        def _on_connection_state_changed(state: Any) -> None:
            if state == rtc.ConnectionState.CONN_CONNECTED or room.isconnected():
                self._room_was_connected = True

        self._participant_disconnected_handler = _on_participant_disconnected
        self._room_disconnected_handler = _on_room_disconnected
        self._room_connection_state_handler = _on_connection_state_changed
        room.on("participant_disconnected", _on_participant_disconnected)
        room.on("disconnected", _on_room_disconnected)
        room.on("connection_state_changed", _on_connection_state_changed)

    def _detach_room_listeners(self) -> None:
        room = self._room_ref
        self._room_ref = None
        if room is not None and hasattr(room, "off"):
            if self._participant_disconnected_handler is not None:
                with contextlib.suppress(Exception):
                    room.off("participant_disconnected", self._participant_disconnected_handler)
            if self._room_disconnected_handler is not None:
                with contextlib.suppress(Exception):
                    room.off("disconnected", self._room_disconnected_handler)
            if self._room_connection_state_handler is not None:
                with contextlib.suppress(Exception):
                    room.off("connection_state_changed", self._room_connection_state_handler)
        self._participant_disconnected_handler = None
        self._room_disconnected_handler = None
        self._room_connection_state_handler = None

    def _on_controller_disconnected(self, error: IcosiaError) -> None:
        self._handle_avatar_lost(reason="websocket_disconnected", error=error)

    def _on_participant_disconnected(self, participant: rtc.RemoteParticipant) -> None:
        if getattr(participant, "identity", None) != self._avatar_participant_identity:
            return
        if self._room_disconnected:
            return
        if (
            self._room_was_connected
            and self._room_ref is not None
            and not self._room_ref.isconnected()
        ):
            return
        remote_participants = getattr(self._room_ref, "remote_participants", None)
        if isinstance(remote_participants, dict):
            current = remote_participants.get(participant.identity)
            if current is not None and current is not participant:
                return
        self._handle_avatar_lost(
            reason="participant_disconnected",
            error=IcosiaError(
                f"ICOSIA avatar participant '{participant.identity}' left the room unexpectedly"
            ),
        )

    def _handle_avatar_lost(self, *, reason: AvatarErrorReason, error: IcosiaError) -> None:
        if not self._started or self._close_requested or self._closed or self._error_emitted:
            return
        self._error_emitted = True
        self._close_requested = True

        agent_session = self._session_ref
        self._detach_room_listeners()
        fallback_restored = self._restore_audio_output()

        logger.warning(
            "ICOSIA avatar lost (%s); %s",
            reason,
            "fell back to previous audio output"
            if fallback_restored
            else "detached avatar audio output",
            exc_info=error,
        )

        if self._close_task is None:
            self._close_task = asyncio.create_task(self.aclose())
            self._close_task.add_done_callback(_consume_task_exception)

        avatar_error = AvatarError(
            timestamp=time.time(),
            label="livekit.plugins.icosia.AvatarSession",
            error=error,
            recoverable=fallback_restored,
            reason=reason,
        )
        try:
            self.emit("error", avatar_error)
        except Exception:
            logger.exception("Error in ICOSIA AvatarSession error listener")

        if agent_session is not None and hasattr(agent_session, "emit"):
            try:
                agent_session.emit("error", ErrorEvent(error=avatar_error, source=self))
            except Exception:
                logger.exception("Error in AgentSession error listener")

    async def start(
        self,
        agent_session: AgentSession[Any],
        room: rtc.Room,
        *,
        livekit_url: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_key: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_secret: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """Start the ICOSIA avatar, publish it into the LiveKit room, and bind audio output."""
        if self._close_requested or self._closed:
            raise IcosiaError("AvatarSession is already closed")

        lk_url = (
            (livekit_url if is_given(livekit_url) else os.getenv("LIVEKIT_URL")) or ""
        ).strip()
        lk_key = (
            (livekit_api_key if is_given(livekit_api_key) else os.getenv("LIVEKIT_API_KEY")) or ""
        ).strip()
        lk_secret = (
            (
                livekit_api_secret
                if is_given(livekit_api_secret)
                else os.getenv("LIVEKIT_API_SECRET")
            )
            or ""
        ).strip()
        if not lk_url:
            raise IcosiaError("LIVEKIT_URL must be set")

        job_ctx = get_job_context(required=False)
        if job_ctx is not None:
            local_identity = job_ctx.token_claims().identity
        elif room.isconnected():
            local_identity = room.local_participant.identity
        else:
            raise IcosiaError("failed to get local participant identity")

        if job_ctx is None and (not lk_key or not lk_secret):
            raise IcosiaError("LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set")

        grants = lk_api.VideoGrants(
            room_join=True,
            room=str(room.name),
            can_publish=True,
            can_publish_data=True,
            can_subscribe=False,
        )
        attributes = {ATTRIBUTE_PUBLISH_ON_BEHALF: local_identity}

        self._session_ref = agent_session
        if hasattr(agent_session, "on"):

            def _on_close(_ev: Any) -> None:
                self._close_requested = True
                if self._provisioning_task is not None and not self._provisioning_task.done():
                    self._provisioning_task.cancel()
                elif not self._closed and self._close_task is None:
                    self._close_task = asyncio.create_task(self.aclose())
                    self._close_task.add_done_callback(_consume_task_exception)

            self._close_handler = _on_close
            agent_session.on("close", _on_close)

        base_start = super().start

        async def _provision() -> SessionReadyInfo:
            if job_ctx is not None:
                lk_token = await job_ctx.create_participant_token(
                    kind="agent",
                    identity=self._avatar_participant_identity,
                    name=self._avatar_participant_name,
                    grants=grants,
                    attributes=attributes,
                    api_key=lk_key or None,
                    api_secret=lk_secret or None,
                )
            else:
                lk_token = (
                    lk_api.AccessToken(lk_key, lk_secret)
                    .with_kind("agent")
                    .with_identity(self._avatar_participant_identity)
                    .with_name(self._avatar_participant_name)
                    .with_grants(grants)
                    .with_attributes(attributes)
                    .to_jwt()
                )

            await base_start(agent_session, room)
            self._base_started = True

            avatar_id = self._avatar_id
            if not avatar_id:
                avatars = await self._client.list_avatars()
                ready_avatar = next((a for a in avatars if a.get("status") == "ready"), None)
                if not ready_avatar:
                    raise IcosiaError("No ready avatars found on this ICOSIA account.")
                avatar_id = str(ready_avatar["id"])

            create_task = asyncio.create_task(
                self._client.create_session(
                    quality=self._quality,
                    wait_s=2,
                    idle_timeout_s=self._idle_timeout_s,
                    max_duration_s=self._max_duration_s,
                )
            )
            create_task.add_done_callback(_consume_task_exception)
            try:
                session = await asyncio.shield(create_task)
            except BaseException:

                async def _reap_created(task: asyncio.Task[Any]) -> None:
                    with contextlib.suppress(BaseException):
                        created = await task
                        await self._client.end_session(created.id)

                reap_task = asyncio.create_task(_reap_created(create_task))
                self._reap_tasks.add(reap_task)
                reap_task.add_done_callback(self._reap_tasks.discard)
                raise

            self._session_id = session.id
            if session.state == "queued":
                session = await self._client.wait_for_session_slot(session.id)

            controller = IcosiaRealtimeController(
                self._client,
                session.id,
                on_disconnect=self._on_controller_disconnected,
            )
            self._controller = controller
            return await controller.start_avatar(
                avatar_id=avatar_id,
                profile=self._profile,
                idle_mode=self._idle_mode,
                aspect_ratio=self._aspect_ratio,
                scene_prompt=self._scene_prompt,
                outputs=[
                    {
                        "type": "livekit",
                        "id": "lk-room",
                        "url": lk_url,
                        "token": lk_token,
                        "identity": self._avatar_participant_identity,
                        "data_channel": self._data_channel,
                    }
                ],
            )

        prov_task = asyncio.create_task(_provision())
        prov_task.add_done_callback(_consume_task_exception)
        self._provisioning_task = prov_task
        if self._close_requested or self._closed:
            prov_task.cancel()

        try:
            try:
                await asyncio.wait({prov_task})
            except asyncio.CancelledError:
                if not prov_task.done():
                    prov_task.cancel()
                    await asyncio.gather(prov_task, return_exceptions=True)
                raise

            if prov_task.cancelled() or self._close_requested or self._closed:
                raise IcosiaError("AvatarSession closed while starting")
            ready = prov_task.result()

            assert self._controller is not None
            self._ready_info = ready
            self._audio_output = IcosiaAudioOutput(self._controller)
            self._attach_audio_output(agent_session, self._audio_output)
            self._started = True
            self._attach_room_listeners(room)

            if self._keepalive_interval_s > 0:
                self._keepalive_task = asyncio.create_task(self._keepalive_loop())
        except BaseException:
            cleanup_task = asyncio.create_task(self.aclose())
            with contextlib.suppress(BaseException):
                await asyncio.shield(cleanup_task)
            raise
        finally:
            self._provisioning_task = None

    async def _keepalive_loop(self) -> None:
        while self._session_id is not None:
            await asyncio.sleep(self._keepalive_interval_s)
            try:
                await self._client.keepalive_session(self._session_id)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("ICOSIA keepalive failed", exc_info=exc)

    def _require_controller(self) -> IcosiaRealtimeController:
        if self._controller is None:
            raise IcosiaError("AvatarSession is not started. Call await avatar.start(...) first.")
        return self._controller

    async def perform(
        self,
        *,
        presets: list[str] | None = None,
        text: str | None = None,
        item: str | None = None,
        hold_windows: int | None = None,
        end_keyframe: str | None = None,
        when: str | None = None,
        camera: CameraMode | None = None,
    ) -> CommandReceipt:
        """Trigger a gesture preset, natural-language action, or product showcase."""
        ctrl = self._require_controller()
        ev: dict[str, Any] = {"event": "intervene.perform"}
        if presets:
            ev["presets"] = presets
        if text:
            ev["text"] = text
        if item:
            ev["item"] = item
        if hold_windows is not None:
            ev["hold_windows"] = hold_windows
        if end_keyframe:
            ev["pin"] = {"end": {"keyframe": end_keyframe}}
        if when:
            ev["when"] = when
        if camera:
            ev["camera"] = camera
        return await ctrl.send_command(ev, wait_for="accepted")

    async def showcase_product(
        self,
        item: str,
        *,
        text: str | None = None,
        hold_windows: int = 2,
    ) -> CommandReceipt:
        """Have the avatar hold up and showcase a registered product (``pr_...``)."""
        return await self.perform(item=item, text=text, hold_windows=hold_windows)

    async def set_state(
        self,
        state: ConversationalState,
        *,
        intensity: Intensity | None = None,
        camera: CameraMode | None = None,
    ) -> CommandReceipt:
        """Update the avatar's conversational listening or reaction state."""
        ctrl = self._require_controller()
        ev: dict[str, Any] = {"event": "intervene.state", "state": state}
        if intensity:
            ev["intensity"] = intensity
        if camera:
            ev["camera"] = camera
        return await ctrl.send_command(ev, wait_for="accepted")

    async def set_pose(
        self,
        *,
        keyframe: str | None = None,
        item: str | None = None,
        camera: CameraMode | None = None,
    ) -> CommandReceipt:
        """Change the idle anchor pose (``kf_...``) or held item (``pr_...``)."""
        ctrl = self._require_controller()
        state: dict[str, Any] = {}
        if keyframe:
            state["keyframe"] = keyframe
        if item:
            state["item"] = item
        ev: dict[str, Any] = {"event": "anchor.set", "state": state}
        if camera:
            ev["camera"] = camera
        return await ctrl.send_command(ev, wait_for="accepted")

    async def reset_anchor(self) -> CommandReceipt:
        """Reset the avatar back to its default idle anchor."""
        ctrl = self._require_controller()
        return await ctrl.send_command({"event": "anchor.reset"}, wait_for="accepted")

    async def interrupt(
        self, *, mode: InterruptMode = "hard", fade_ms: int = 120
    ) -> CommandReceipt:
        """Interrupt active avatar speech immediately."""
        ctrl = self._require_controller()
        return await ctrl.send_command(
            {"event": "intervene.interrupt", "mode": mode, "fade_ms": fade_ms},
            wait_for="accepted",
        )

    async def aclose(self) -> None:
        """Close the control WebSocket, restore previous audio output, and end the session."""
        self._close_requested = True
        if self._provisioning_task is not None and not self._provisioning_task.done():
            self._provisioning_task.cancel()
        async with self._close_lock:
            if (
                self._closed
                and self._session_id is None
                and self._controller is None
                and self._audio_output is None
                and not self._reap_tasks
                and not self._base_started
            ):
                return
            self._closed = True
            self._detach_room_listeners()

            if self._close_handler is not None and self._session_ref is not None:
                if hasattr(self._session_ref, "off"):
                    with contextlib.suppress(Exception):
                        self._session_ref.off("close", self._close_handler)
                self._close_handler = None

            if self._keepalive_task is not None:
                await utils.aio.cancel_and_wait(self._keepalive_task)
                self._keepalive_task = None

            self._restore_audio_output()
            self._session_ref = None

            if self._audio_output is not None:
                await self._audio_output.aclose()
                self._audio_output = None

            if self._controller is not None:
                await self._controller.aclose()
                self._controller = None

            if self._session_id is not None:
                sid = self._session_id
                self._session_id = None
                with contextlib.suppress(Exception):
                    await self._client.end_session(sid)

            if self._reap_tasks:
                with contextlib.suppress(Exception):
                    await asyncio.gather(*list(self._reap_tasks), return_exceptions=True)
                self._reap_tasks.clear()

            await self._client.aclose()
            if self._base_started:
                self._base_started = False
                await super().aclose()
