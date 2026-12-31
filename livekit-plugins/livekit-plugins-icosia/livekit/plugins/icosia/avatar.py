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
import math
import os
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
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
from livekit.agents.voice.agent import _get_activity_task_info
from livekit.agents.voice.agent_activity import _SpeechHandleContextVar
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession
from livekit.agents.voice.room_io import ATTRIBUTE_PUBLISH_ON_BEHALF

from .audio import ICOSIA_SAMPLE_RATE, ICOSIA_SAMPLE_WIDTH_BYTES, Pcm24kMonoResampler
from .client import IcosiaAPIClient
from .errors import AvatarError, AvatarErrorReason, IcosiaCommandError, IcosiaError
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
DEFAULT_JOIN_TIMEOUT_S = 15.0
DEFAULT_ON_AIR_LATENCY_S = 5.0
RECENT_ON_AIR_LATENCY_WINDOW = 5
MAX_MEASURED_ON_AIR_LATENCY_S = 30.0
PLAYOUT_MARGIN_S = 0.5
# ICOSIA renders in ~3 s windows; before drive.speech.audio.end, near-real-time audio
# streaming can stall between windows, delaying actual playout completion by up to ~1 window.
INCOMPLETE_CLIP_WINDOW_MARGIN_S = 3.0
DEFAULT_DONE_TIMEOUT_MARGIN_S = 30.0
DEFAULT_MAX_OFFLINE_WAIT_S = 600.0


async def _default_wait_events(events: list[asyncio.Event], timeout_s: float) -> bool:
    """Wait up to ``timeout_s`` for any event; returns True if timed out with none set."""
    if any(ev.is_set() for ev in events):
        return False
    if timeout_s <= 0.0:
        return True
    waiters = [asyncio.create_task(ev.wait()) for ev in events]
    try:
        done, _ = await asyncio.wait(
            waiters, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED
        )
        return not done and not any(ev.is_set() for ev in events)
    finally:
        for waiter in waiters:
            if not waiter.done():
                waiter.cancel()
        await asyncio.gather(*waiters, return_exceptions=True)


async def _default_wait_future(fut: asyncio.Future[Any], timeout_s: float) -> Any:
    return await asyncio.wait_for(fut, timeout=timeout_s)


def _is_done_interrupted(done_ev: dict[str, Any] | None) -> bool:
    if not isinstance(done_ev, dict):
        return False
    if done_ev.get("interrupted") is True:
        return True
    if done_ev.get("success") is False:
        return True
    code = done_ev.get("code")
    if code is not None and str(code).strip() != "":
        if str(code).strip().lower() not in ("ok", "success"):
            return True
    return False


def _participant_has_video_track(participant: Any) -> bool:
    publications = getattr(participant, "track_publications", None)
    if not isinstance(publications, dict):
        return False
    return any(
        getattr(pub, "kind", None) == rtc.TrackKind.KIND_VIDEO for pub in publications.values()
    )


def _audio_tail(output: voice_io.AudioOutput | None) -> voice_io.AudioOutput | None:
    while output is not None and output.next_in_chain is not None:
        output = output.next_in_chain
    return output


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        with contextlib.suppress(BaseException):
            task.exception()


def _same_participant(first: Any, second: Any) -> bool:
    if first is second:
        return True
    first_sid = getattr(first, "sid", None)
    second_sid = getattr(second, "sid", None)
    return bool(first_sid) and first_sid == second_sid


def _is_own_speech_function_tool(speech: Any) -> bool:
    task = asyncio.current_task()
    if task is None:
        return False
    info = _get_activity_task_info(task)
    return bool(
        info is not None and info.function_call is not None and info.speech_handle is speech
    )


@dataclass
class _ActiveClip:
    clip_id: str
    clip_opened_at: float
    expected_on_air_at: float
    done_future: asyncio.Future[CommandReceipt] | None
    connection_generation: int
    accepted_at: float | None = None
    on_air_at: float | None = None
    playback_started_emitted: bool = False
    clip_bytes_sent: int = 0
    prior_bytes_sent: int = 0
    prior_playout_end_at: float = 0.0
    prior_subclips: list[tuple[float, float]] = field(default_factory=list)
    flushed: bool = False
    audio_end_sent: bool = False
    finished: bool = False
    finish_task: asyncio.Task[None] | None = None
    abort_wait_event: asyncio.Event = field(default_factory=asyncio.Event)
    finished_event: asyncio.Event = field(default_factory=asyncio.Event)
    fallback_sink: voice_io.AudioOutput | None = None
    fallback_started_handler: Any = None
    fallback_finished_handler: Any = None
    fallback_resampler: rtc.AudioResampler | None = None
    avatar_played_s: float = 0.0
    fallback_has_frames: bool = False
    speech: Any = None
    avatar_lost: bool = False
    avatar_lost_played_s: float | None = None
    capture_failed: bool = False

    @property
    def bytes_sent(self) -> int:
        return self.prior_bytes_sent + self.clip_bytes_sent


class IcosiaAudioOutput(voice_io.AudioOutput):
    """LiveKit ``AudioOutput`` sink that streams TTS audio to ICOSIA ICO-1."""

    def __init__(
        self,
        controller: IcosiaRealtimeController,
        *,
        interrupt_fade_ms: int = 120,
        chunk_bytes: int = 4_800,
        reconnect_grace_s: float = 1.0,
        default_on_air_latency_s: float = DEFAULT_ON_AIR_LATENCY_S,
        playout_margin_s: float = PLAYOUT_MARGIN_S,
        incomplete_clip_window_margin_s: float = INCOMPLETE_CLIP_WINDOW_MARGIN_S,
        done_timeout_margin_s: float = DEFAULT_DONE_TIMEOUT_MARGIN_S,
        max_offline_wait_s: float = DEFAULT_MAX_OFFLINE_WAIT_S,
        has_fallback_audio: Callable[[], bool] | None = None,
        on_request_fallback: Callable[[], voice_io.AudioOutput | None] | None = None,
        on_segment_finished: Callable[[], None] | None = None,
        on_user_interrupt: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(
            label="icosia_avatar",
            capabilities=voice_io.AudioOutputCapabilities(pause=False),
            sample_rate=ICOSIA_SAMPLE_RATE,
        )
        self._controller = controller
        self._interrupt_fade_ms = interrupt_fade_ms
        self._chunk_bytes = max(2, chunk_bytes - (chunk_bytes % 2))
        self._reconnect_grace_s = reconnect_grace_s
        self._default_on_air_latency_s = default_on_air_latency_s
        self._playout_margin_s = playout_margin_s
        self._incomplete_clip_window_margin_s = incomplete_clip_window_margin_s
        self._done_timeout_margin_s = done_timeout_margin_s
        self._max_offline_wait_s = max_offline_wait_s
        self._now: Callable[[], float] = lambda: time.time()
        self._wait_events: Callable[[list[asyncio.Event], float], Awaitable[bool]] = (
            _default_wait_events
        )
        self._wait_future: Callable[[asyncio.Future[Any], float], Awaitable[Any]] = (
            _default_wait_future
        )
        self._recent_open_to_on_air_latencies: deque[float] = deque(
            maxlen=RECENT_ON_AIR_LATENCY_WINDOW
        )
        self._recent_accepted_to_on_air_latencies: deque[float] = deque(
            maxlen=RECENT_ON_AIR_LATENCY_WINDOW
        )
        self._has_fallback_audio = has_fallback_audio
        self._on_request_fallback = on_request_fallback
        self._on_segment_finished = on_segment_finished
        self._on_user_interrupt = on_user_interrupt
        self._resampler = Pcm24kMonoResampler(target_rate=ICOSIA_SAMPLE_RATE)

        self._active_clip: _ActiveClip | None = None
        self._discard_until_flush = False
        self._closed = False
        self._close_after_fallback_clip = False
        self._close_event = asyncio.Event()
        self._draining_ws_loss = False
        self._drain_abort_event = asyncio.Event()
        self._drain_released = False
        self._on_drain_released: Callable[[], None] | None = None
        self._closed_segment_active = False
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._last_completed_avatar_playout_end_at: float = 0.0
        self._pending_interrupt_until: float = 0.0
        self._interrupt_flush_lock = asyncio.Lock()
        self._pending_interrupt_task: asyncio.Task[None] | None = None

    @property
    def has_active_segment(self) -> bool:
        """Return whether an audio segment is currently active."""
        return self._active_clip is not None and not self._active_clip.finished

    @property
    def has_active_avatar_segment(self) -> bool:
        """Return whether an avatar-owned audio segment is currently active."""
        return (
            self._active_clip is not None
            and not self._active_clip.finished
            and self._active_clip.fallback_sink is None
        )

    @property
    def is_capturing_avatar_segment(self) -> bool:
        """Return whether an avatar-owned audio segment is still capturing frames."""
        return (
            self._active_clip is not None
            and not self._active_clip.finished
            and self._active_clip.fallback_sink is None
            and not self._active_clip.flushed
        )

    @property
    def active_speech(self) -> Any:
        """Return the active speech handle for the current avatar segment, if any."""
        if self.has_active_avatar_segment and self._active_clip is not None:
            return self._active_clip.speech
        return None

    @property
    def active_clip_is_lost(self) -> bool:
        """Return whether the active clip was marked lost due to avatar disconnect/teardown."""
        return (
            self._active_clip is not None
            and not self._active_clip.finished
            and self._active_clip.avatar_lost
        )

    @property
    def active_clip_played_completely(self) -> bool:
        """Return whether the active avatar clip has already finished playing all submitted audio."""
        return (
            self._active_clip is not None
            and not self._active_clip.finished
            and self._active_clip.fallback_sink is None
            and self._clip_played_completely(self._active_clip)
        )

    @property
    def active_fallback_sink(self) -> voice_io.AudioOutput | None:
        """Return the fallback sink currently finishing an active segment, if any."""
        if self._active_clip is not None and not self._active_clip.finished:
            return self._active_clip.fallback_sink
        return None

    def mark_avatar_lost(self) -> None:
        """Freeze the active avatar clip's played position and stop sending to the avatar."""
        self._last_completed_avatar_playout_end_at = 0.0
        clip = self._active_clip
        if clip is None or clip.finished or clip.fallback_sink is not None:
            return
        if clip.avatar_lost_played_s is None:
            clip.avatar_lost_played_s = self._estimated_played_s(clip)
        clip.avatar_lost = True
        clip.abort_wait_event.set()
        if clip.done_future is not None and not clip.done_future.done():
            clip.done_future.cancel()
        if clip.finish_task is not None and not clip.finish_task.done():
            clip.finish_task.cancel()
        self._resampler.reset()

    async def wait_active_clip_finished(self) -> None:
        """Wait for the active clip (if any) to finish."""
        clip = self._active_clip
        if clip is not None and not clip.finished:
            await clip.finished_event.wait()

    def mark_closing_after_fallback_clip(self) -> None:
        """Allow an active fallback-delegated clip to finish before closing this sink."""
        self._close_after_fallback_clip = True

    def _spawn(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    def _clip_duration_s(self, byte_count: int) -> float:
        return byte_count / float(ICOSIA_SAMPLE_RATE * ICOSIA_SAMPLE_WIDTH_BYTES)

    @property
    def _measured_on_air_latency_s(self) -> float | None:
        if not self._recent_open_to_on_air_latencies:
            return None
        return max(self._recent_open_to_on_air_latencies)

    @property
    def _measured_accepted_latency_s(self) -> float | None:
        if not self._recent_accepted_to_on_air_latencies:
            return None
        return max(self._recent_accepted_to_on_air_latencies)

    def _expected_on_air_latency_s(self) -> float:
        if self._recent_open_to_on_air_latencies:
            return max(self._recent_open_to_on_air_latencies)
        return self._default_on_air_latency_s

    def _expected_accepted_to_on_air_latency_s(self) -> float | None:
        if self._recent_accepted_to_on_air_latencies:
            return max(self._recent_accepted_to_on_air_latencies)
        return None

    def _effective_on_air_at(self, clip: _ActiveClip) -> float:
        if clip.on_air_at is not None:
            return clip.on_air_at
        return clip.expected_on_air_at

    def _estimated_playout_end_at(self, clip: _ActiveClip, *, include_margin: bool = True) -> float:
        if clip.clip_bytes_sent > 0:
            margin = self._playout_margin_s if include_margin else 0.0
            if include_margin and not clip.audio_end_sent:
                margin += self._incomplete_clip_window_margin_s
            cur_end = (
                self._effective_on_air_at(clip)
                + self._clip_duration_s(clip.clip_bytes_sent)
                + margin
            )
        else:
            cur_end = 0.0
        return max(cur_end, clip.prior_playout_end_at)

    def _estimated_played_s(self, clip: _ActiveClip) -> float:
        now = self._now()
        prior_played = sum(
            min(dur, max(0.0, now - start_at)) for start_at, dur in clip.prior_subclips
        )
        submitted = self._clip_duration_s(clip.clip_bytes_sent)
        if clip.on_air_at is not None:
            cur_played = min(submitted, max(0.0, now - clip.on_air_at))
        elif self._controller.is_ready:
            # Control WS is live and server has not sent command.on_air yet: avatar has not spoken
            cur_played = 0.0
        else:
            cur_played = min(submitted, max(0.0, now - clip.expected_on_air_at))
        return prior_played + cur_played

    def _played_s_for_clip(self, clip: _ActiveClip) -> float:
        if clip.avatar_lost_played_s is not None:
            return clip.avatar_lost_played_s
        return self._estimated_played_s(clip)

    def _clip_played_completely(self, clip: _ActiveClip) -> bool:
        if clip.avatar_lost or clip.capture_failed or clip.bytes_sent <= 0:
            return False
        if (
            self._controller.is_ready
            and clip.connection_generation == self._controller.connection_generation
            and clip.on_air_at is None
        ):
            return False
        return self._estimated_raw_remaining_s(clip, include_margin=True) <= 0.0

    def _complete_flushed_if_played_completely(self, clip: _ActiveClip) -> bool:
        """Finish a flushed clip as non-interrupted if all submitted audio has played out."""
        if clip.finished or not clip.flushed or not self._clip_played_completely(clip):
            return False
        self._emit_playback_started_once(
            clip,
            created_at=clip.on_air_at or min(self._now(), clip.expected_on_air_at),
        )
        self._complete_clip(
            clip,
            playback_position=self._clip_duration_s(clip.bytes_sent),
            interrupted=False,
        )
        return True

    def finish_completed_flushed_clip(self) -> bool:
        """Settle the active flushed clip as complete if its submitted audio has already played out."""
        clip = self._active_clip
        if clip is None or not self._complete_flushed_if_played_completely(clip):
            return False
        if clip.done_future is not None and not clip.done_future.done():
            clip.done_future.cancel()
        if clip.finish_task is not None and not clip.finish_task.done():
            clip.finish_task.cancel()
        return True

    def _report_interrupted_progress(self, clip: _ActiveClip, played: float) -> None:
        if played <= 0.0:
            return
        started_at = (
            clip.prior_subclips[0][0]
            if clip.prior_subclips
            else (
                clip.on_air_at
                if clip.on_air_at is not None
                else min(self._now(), clip.expected_on_air_at)
            )
        )
        self.on_playback_progressed(started_at=started_at, offset=0.0, duration=played)

    def _interrupt_speech(self, speech: Any) -> bool:
        if speech is None or _is_own_speech_function_tool(speech):
            return False
        if getattr(speech, "done", lambda: True)():
            return False
        if getattr(speech, "interrupted", False):
            return True
        interrupt = getattr(speech, "interrupt", None)
        if callable(interrupt):
            with contextlib.suppress(Exception):
                interrupt(force=True)
        return bool(getattr(speech, "interrupted", False))

    def _should_interrupt_speech(
        self,
        clip: _ActiveClip,
        *,
        server_aborted: bool = False,
        done_timed_out: bool = False,
    ) -> bool:
        """Single rule deciding whether an interrupted avatar clip must interrupt its SpeechHandle."""
        return clip.fallback_sink is None and (
            clip.avatar_lost
            or clip.capture_failed
            or server_aborted
            or (
                done_timed_out
                and self._controller.is_ready
                and clip.connection_generation == self._controller.connection_generation
            )
        )

    def _complete_interrupted_clip(
        self,
        clip: _ActiveClip,
        *,
        server_aborted: bool = False,
        done_timed_out: bool = False,
        discard_remaining_frames: bool | None = None,
    ) -> None:
        if clip.finished:
            return
        played = self._played_s_for_clip(clip)
        self._report_interrupted_progress(clip, played)
        self._complete_clip(
            clip,
            playback_position=played,
            interrupted=True,
            discard_remaining_frames=False if clip.avatar_lost else discard_remaining_frames,
            interrupt_speech=self._should_interrupt_speech(
                clip,
                server_aborted=server_aborted,
                done_timed_out=done_timed_out,
            ),
        )

    async def _complete_drained_or_interrupted_clip(self, clip: _ActiveClip) -> None:
        self._commit_avatar_playout_end(clip)
        if await self._drain_post_audio_end(clip):
            self._complete_clip(
                clip,
                playback_position=self._clip_duration_s(clip.bytes_sent),
                interrupted=False,
            )
            return
        if self._complete_flushed_if_played_completely(clip):
            return
        self._complete_interrupted_clip(clip)

    def _handle_capture_failure(self, clip: _ActiveClip | None, exc: Exception) -> None:
        if clip is not None:
            clip.capture_failed = True
            self._commit_avatar_playout_end(clip)
            speech = clip.speech
        else:
            speech = _SpeechHandleContextVar.get(None)
        if self._interrupt_speech(speech):
            return
        raise exc

    def _estimated_raw_remaining_s(
        self, clip: _ActiveClip, *, include_margin: bool = True
    ) -> float:
        end_at = self._estimated_playout_end_at(clip, include_margin=include_margin)
        if end_at <= 0.0:
            return 0.0
        return max(0.0, end_at - self._now())

    def _done_wait_timeout_s(self, clip: _ActiveClip) -> float:
        return (
            self._estimated_raw_remaining_s(clip, include_margin=True) + self._done_timeout_margin_s
        )

    def _estimated_unplayed_s(self, clip: _ActiveClip, *, include_margin: bool = True) -> float:
        return min(
            self._estimated_raw_remaining_s(clip, include_margin=include_margin),
            self._max_offline_wait_s,
        )

    def remaining_avatar_playout_s(self) -> float:
        """Return estimated remaining avatar playout duration, bounded by max_offline_wait_s."""
        if (
            self._active_clip is not None
            and not self._active_clip.finished
            and self._active_clip.fallback_sink is None
        ):
            return self._estimated_unplayed_s(self._active_clip)
        if self._last_completed_avatar_playout_end_at > 0.0:
            return min(
                max(0.0, self._last_completed_avatar_playout_end_at - self._now()),
                self._max_offline_wait_s,
            )
        return 0.0

    def begin_ws_loss_drain(self, *, on_drain_released: Callable[[], None]) -> None:
        """Allow the avatar to finish playing buffered audio before permanent session teardown."""
        self._draining_ws_loss = True
        self._drain_released = False
        self._drain_abort_event.clear()
        self._on_drain_released = on_drain_released

    def abort_ws_loss_drain(self) -> None:
        """Immediately cancel an active permanent-WS-loss avatar drain wait."""
        self._draining_ws_loss = False
        self._drain_abort_event.set()
        self._notify_drain_released()

    def _notify_drain_released(self) -> None:
        if self._drain_released:
            return
        self._drain_released = True
        self._draining_ws_loss = False
        cb = self._on_drain_released
        self._on_drain_released = None
        if cb is not None:
            cb()

    def _effective_last_avatar_playout_end_at(self) -> float:
        if (
            self._active_clip is not None
            and not self._active_clip.finished
            and self._active_clip.fallback_sink is None
        ):
            return max(
                self._last_completed_avatar_playout_end_at,
                self._estimated_playout_end_at(self._active_clip),
            )
        return self._last_completed_avatar_playout_end_at

    def _commit_avatar_playout_end(self, clip: _ActiveClip) -> None:
        end_at = self._estimated_playout_end_at(clip)
        if end_at > self._last_completed_avatar_playout_end_at:
            self._last_completed_avatar_playout_end_at = end_at

    def _emit_playback_started_once(self, clip: _ActiveClip, *, created_at: float) -> None:
        if clip.finished or clip.playback_started_emitted:
            return
        clip.playback_started_emitted = True
        self.on_playback_started(created_at=created_at)

    def _on_clip_accepted(
        self,
        clip: _ActiveClip,
        clip_id: str,
        _ev: dict[str, Any],
        *,
        accepted_at: float | None = None,
    ) -> None:
        if clip.finished or self._active_clip is not clip or clip.clip_id != clip_id:
            return
        if clip.accepted_at is None:
            ts = accepted_at if accepted_at is not None else self._now()
            clip.accepted_at = ts
            acc_lat = self._expected_accepted_to_on_air_latency_s()
            if acc_lat is not None:
                clip.expected_on_air_at = max(ts + acc_lat, clip.prior_playout_end_at)
            else:
                clip.expected_on_air_at = max(clip.expected_on_air_at, ts)

    def _on_clip_on_air(
        self,
        clip: _ActiveClip,
        clip_id: str,
        ev: dict[str, Any],
        *,
        on_air_at: float | None = None,
    ) -> None:
        if clip.finished or self._active_clip is not clip or clip.clip_id != clip_id:
            return
        now = on_air_at if on_air_at is not None else self._now()
        clip.on_air_at = now
        local_open_latency = min(max(0.0, now - clip.clip_opened_at), MAX_MEASURED_ON_AIR_LATENCY_S)
        self._recent_open_to_on_air_latencies.append(local_open_latency)
        raw_latency = ev.get("latency_s")
        if (
            isinstance(raw_latency, (int, float))
            and not isinstance(raw_latency, bool)
            and math.isfinite(raw_latency)
            and raw_latency >= 0.0
        ):
            self._recent_accepted_to_on_air_latencies.append(
                min(float(raw_latency), MAX_MEASURED_ON_AIR_LATENCY_S)
            )
        elif clip.accepted_at is not None:
            self._recent_accepted_to_on_air_latencies.append(
                min(max(0.0, now - clip.accepted_at), MAX_MEASURED_ON_AIR_LATENCY_S)
            )
        self._emit_playback_started_once(clip, created_at=now)

    def _detach_clip_fallback(self, clip: _ActiveClip) -> None:
        if clip.fallback_sink is not None:
            if clip.fallback_started_handler is not None:
                with contextlib.suppress(Exception):
                    clip.fallback_sink.off("playback_started", clip.fallback_started_handler)
                clip.fallback_started_handler = None
            if clip.fallback_finished_handler is not None:
                with contextlib.suppress(Exception):
                    clip.fallback_sink.off("playback_finished", clip.fallback_finished_handler)
                clip.fallback_finished_handler = None

    def _attach_clip_fallback(self, clip: _ActiveClip, fallback: voice_io.AudioOutput) -> None:
        self._commit_avatar_playout_end(clip)
        clip.avatar_played_s = self._estimated_played_s(clip)
        if clip.avatar_played_s > 0.0 and not clip.playback_started_emitted:
            self._emit_playback_started_once(
                clip, created_at=min(self._now(), self._effective_on_air_at(clip))
            )
        if clip.done_future is not None and not clip.done_future.done():
            clip.done_future.cancel()
        clip.done_future = None
        self._resampler.reset()
        clip.fallback_sink = fallback

        def _on_fallback_started(ev: voice_io.PlaybackStartedEvent) -> None:
            self._emit_playback_started_once(clip, created_at=ev.created_at)

        def _on_fallback_finished(ev: voice_io.PlaybackFinishedEvent) -> None:
            self._detach_clip_fallback(clip)
            if not ev.interrupted:
                self._emit_playback_started_once(clip, created_at=self._now())
            self._complete_clip(
                clip,
                playback_position=clip.avatar_played_s + ev.playback_position,
                interrupted=ev.interrupted,
            )

        clip.fallback_started_handler = _on_fallback_started
        clip.fallback_finished_handler = _on_fallback_finished
        fallback.on("playback_started", _on_fallback_started)
        fallback.on("playback_finished", _on_fallback_finished)
        if self._draining_ws_loss:
            self._notify_drain_released()

    async def _forward_frame_to_fallback(self, clip: _ActiveClip, frame: rtc.AudioFrame) -> None:
        fallback = clip.fallback_sink
        assert fallback is not None
        target_rate = fallback.sample_rate
        if target_rate is not None and frame.sample_rate != target_rate:
            if clip.fallback_resampler is None:
                clip.fallback_resampler = rtc.AudioResampler(
                    input_rate=frame.sample_rate,
                    output_rate=target_rate,
                    num_channels=frame.num_channels,
                )
            for resampled in clip.fallback_resampler.push(frame):
                await fallback.capture_frame(resampled)
                clip.fallback_has_frames = True
        else:
            await fallback.capture_frame(frame)
            clip.fallback_has_frames = True

    def on_controller_reconnected(self) -> None:
        """Replay a deferred offline interrupt if the interrupted audio is still playing."""
        if self._closed or self._pending_interrupt_until <= 0.0:
            return
        if self._now() >= self._pending_interrupt_until:
            self._pending_interrupt_until = 0.0
            return
        if self._pending_interrupt_task is None or self._pending_interrupt_task.done():
            self._pending_interrupt_task = self._spawn(self._flush_pending_interrupt())

    async def _flush_pending_interrupt(self) -> None:
        async with self._interrupt_flush_lock:
            until = self._pending_interrupt_until
            if until <= 0.0:
                return
            if self._now() >= until:
                self._pending_interrupt_until = 0.0
                return
            if self._closed or not self._controller.is_ready:
                return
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
                logger.debug("ICOSIA deferred interrupt command error", exc_info=exc)
                return
            if self._pending_interrupt_until <= until:
                self._pending_interrupt_until = 0.0

    async def _ensure_pending_interrupt_flushed(self) -> None:
        task = self._pending_interrupt_task
        if task is not None and not task.done():
            with contextlib.suppress(Exception):
                await asyncio.shield(task)
        if self._pending_interrupt_until > 0.0:
            await self._flush_pending_interrupt()

    async def _wait_abort_or_timeout(self, clip: _ActiveClip, timeout_s: float) -> bool:
        """Wait up to ``timeout_s``; returns True if timeout elapsed without abort/close."""
        if self._closed:
            return False
        timed_out = await self._wait_events(
            [clip.abort_wait_event, self._close_event, self._drain_abort_event],
            timeout_s,
        )
        return (
            timed_out
            and not self._closed
            and not clip.abort_wait_event.is_set()
            and not self._drain_abort_event.is_set()
        )

    async def _drain_post_audio_end(self, clip: _ActiveClip) -> bool:
        """Wait for remaining estimated playout after audio.end was delivered.

        Returns True if playout drained naturally, False if interrupted or closed.
        """
        end_at = self._estimated_playout_end_at(clip, include_margin=True)
        budget_s = self._max_offline_wait_s
        drain_started_at = self._now()

        # If on_air was never received, wait until expected opening first so started
        # fires around the estimated speaking moment (and is skipped if interrupted earlier).
        if not clip.playback_started_emitted and clip.on_air_at is None:
            until_open = max(0.0, clip.expected_on_air_at - self._now())
            if until_open > 0.0:
                step = min(until_open, budget_s)
                if not await self._wait_abort_or_timeout(clip, step):
                    return False
                budget_s = max(0.0, budget_s - max(0.0, self._now() - drain_started_at))
                if budget_s <= 0.0:
                    self._emit_playback_started_once(clip, created_at=self._now())
                    return True
            self._emit_playback_started_once(
                clip, created_at=min(self._now(), clip.expected_on_air_at)
            )

        remaining_s = min(max(0.0, end_at - self._now()), budget_s)
        if remaining_s <= 0.0:
            self._emit_playback_started_once(
                clip, created_at=clip.on_air_at or min(self._now(), clip.expected_on_air_at)
            )
            return True
        if not await self._wait_abort_or_timeout(clip, remaining_s):
            if not clip.abort_wait_event.is_set() and self._clip_played_completely(clip):
                self._emit_playback_started_once(
                    clip, created_at=clip.on_air_at or min(self._now(), clip.expected_on_air_at)
                )
                return True
            return False
        self._emit_playback_started_once(clip, created_at=self._now())
        return True

    async def _wait_for_reconnect_grace(self, clip: _ActiveClip) -> None:
        while not (
            self._closed
            or clip.finished
            or clip.abort_wait_event.is_set()
            or self._close_event.is_set()
            or self._drain_abort_event.is_set()
            or self._controller.is_ready
        ):
            if self._controller.terminal_event.is_set():
                if not self._draining_ws_loss:
                    break
                timeout_s = self._estimated_unplayed_s(clip)
            else:
                timeout_s = min(
                    max(self._reconnect_grace_s, self._estimated_unplayed_s(clip)),
                    self._max_offline_wait_s,
                )
            if timeout_s <= 0.0:
                break
            events = [
                self._controller.ready_event,
                clip.abort_wait_event,
                self._close_event,
                self._drain_abort_event,
            ]
            if not self._controller.terminal_event.is_set():
                events.append(self._controller.terminal_event)
            if await self._wait_events(events, timeout_s):
                break

    def on_attached(self) -> None:
        self._discard_until_flush = False
        super().on_attached()

    def on_detached(self) -> None:
        self._discard_until_flush = False
        super().on_detached()

    def _complete_clip(
        self,
        clip: _ActiveClip,
        *,
        playback_position: float,
        interrupted: bool,
        discard_remaining_frames: bool | None = None,
        interrupt_speech: bool = False,
    ) -> None:
        if clip.finished:
            return
        was_avatar_clip = clip.fallback_sink is None
        completed_before_flush = not clip.flushed
        clip.finished = True
        clip.finished_event.set()
        if completed_before_flush:
            super().flush()
            clip.flushed = True
        self._detach_clip_fallback(clip)
        if self._active_clip is clip:
            self._active_clip = None
            should_discard = (
                completed_before_flush
                if discard_remaining_frames is None
                else discard_remaining_frames
            )
            if should_discard:
                self._discard_until_flush = True
        if self._close_after_fallback_clip:
            self._closed = True
            self._close_event.set()
        if was_avatar_clip and interrupted and interrupt_speech:
            self._interrupt_speech(clip.speech)
        self.on_playback_finished(
            playback_position=playback_position,
            interrupted=interrupted,
        )
        if self._on_segment_finished is not None:
            self._on_segment_finished()
        if was_avatar_clip and self._draining_ws_loss:
            self._notify_drain_released()

    def _finish_closed_segments(self) -> None:
        while self._pending_playback_count > 0:
            self.on_playback_finished(playback_position=0.0, interrupted=True)

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        """Capture an audio frame, resample to 24 kHz mono PCM16, and stream to ICO-1."""
        if self._discard_until_flush:
            return
        if self._closed or self._closed_segment_active:
            self._interrupt_speech(_SpeechHandleContextVar.get(None))
            await super().capture_frame(frame)
            self._closed_segment_active = True
            return
        if (
            self._active_clip is not None
            and self._active_clip.flushed
            and not self._active_clip.finished
        ):
            await self._active_clip.finished_event.wait()
            if self._closed:
                self._interrupt_speech(_SpeechHandleContextVar.get(None))
                await super().capture_frame(frame)
                self._closed_segment_active = True
                return

        if self._active_clip is None:
            await self._ensure_pending_interrupt_flushed()
            self._resampler.reset()
            clip_box: list[_ActiveClip] = []
            pending_accepted: list[tuple[str, float, dict[str, Any]]] = []
            pending_on_air: list[tuple[str, float, dict[str, Any]]] = []

            def _on_first_clip_accepted(ev: dict[str, Any]) -> None:
                cid = str(ev.get("id", ""))
                ts = self._now()
                if clip_box:
                    self._on_clip_accepted(clip_box[0], cid, ev, accepted_at=ts)
                else:
                    pending_accepted.append((cid, ts, ev))

            def _on_first_clip_on_air(ev: dict[str, Any]) -> None:
                cid = str(ev.get("id", ""))
                ts = self._now()
                if clip_box:
                    self._on_clip_on_air(clip_box[0], cid, ev, on_air_at=ts)
                else:
                    pending_on_air.append((cid, ts, ev))

            opened_at = self._now()
            try:
                clip_id, done_fut = await self._controller.open_audio_clip(
                    when="now",
                    wait_for_done=True,
                    on_accepted_cb=_on_first_clip_accepted,
                    on_air_cb=_on_first_clip_on_air,
                )
            except Exception as exc:
                self._handle_capture_failure(None, exc)
                await super().capture_frame(frame)
                self._closed_segment_active = True
                return
            await super().capture_frame(frame)
            new_clip = _ActiveClip(
                clip_id=clip_id,
                clip_opened_at=opened_at,
                expected_on_air_at=opened_at + self._expected_on_air_latency_s(),
                done_future=done_fut,
                connection_generation=self._controller.connection_generation,
                speech=_SpeechHandleContextVar.get(None),
            )
            self._active_clip = new_clip
            clip_box.append(new_clip)
            for pending_cid, pending_ts, pending_ev in pending_accepted:
                self._on_clip_accepted(new_clip, pending_cid, pending_ev, accepted_at=pending_ts)
            for pending_cid, pending_ts, pending_ev in pending_on_air:
                self._on_clip_on_air(new_clip, pending_cid, pending_ev, on_air_at=pending_ts)
        else:
            clip = self._active_clip
            if clip.avatar_lost or clip.capture_failed:
                await super().capture_frame(frame)
                return
            if clip.fallback_sink is not None:
                await super().capture_frame(frame)
                await self._forward_frame_to_fallback(clip, frame)
                return

            if (
                clip.connection_generation != self._controller.connection_generation
                or not self._controller.is_ready
            ):
                if not self._controller.is_ready:
                    has_fallback = (
                        self._has_fallback_audio is not None and self._has_fallback_audio()
                    )
                    if (
                        not self._controller.terminal_event.is_set() or self._draining_ws_loss
                    ) and has_fallback:
                        await self._wait_for_reconnect_grace(clip)
                        if (
                            self._closed
                            or clip.finished
                            or clip.abort_wait_event.is_set()
                            or self._active_clip is not clip
                        ):
                            return

                if self._controller.is_ready:
                    await self._ensure_pending_interrupt_flushed()
                    prev_end_at = self._estimated_playout_end_at(clip, include_margin=True)
                    pending_reopen_accepted: list[tuple[str, float, dict[str, Any]]] = []
                    pending_reopen_on_air: list[tuple[str, float, dict[str, Any]]] = []
                    reopen_bound = False

                    def _on_reopen_clip_accepted(ev: dict[str, Any]) -> None:
                        cid = str(ev.get("id", ""))
                        ts = self._now()
                        if reopen_bound:
                            self._on_clip_accepted(clip, cid, ev, accepted_at=ts)
                        else:
                            pending_reopen_accepted.append((cid, ts, ev))

                    def _on_reopen_clip_on_air(ev: dict[str, Any]) -> None:
                        cid = str(ev.get("id", ""))
                        ts = self._now()
                        if reopen_bound:
                            self._on_clip_on_air(clip, cid, ev, on_air_at=ts)
                        else:
                            pending_reopen_on_air.append((cid, ts, ev))

                    reopen_at = self._now()
                    try:
                        new_clip_id, new_done_fut = await self._controller.open_audio_clip(
                            when="queue",
                            wait_for_done=True,
                            on_accepted_cb=_on_reopen_clip_accepted,
                            on_air_cb=_on_reopen_clip_on_air,
                        )
                    except Exception as exc:
                        self._handle_capture_failure(clip, exc)
                        return
                    if (
                        self._closed
                        or clip.finished
                        or clip.abort_wait_event.is_set()
                        or self._active_clip is not clip
                    ):
                        if not new_done_fut.done():
                            new_done_fut.cancel()
                        return
                    self._resampler.reset()
                    if clip.clip_bytes_sent > 0:
                        clip.prior_subclips.append(
                            (
                                self._effective_on_air_at(clip),
                                self._clip_duration_s(clip.clip_bytes_sent),
                            )
                        )
                        clip.prior_bytes_sent += clip.clip_bytes_sent
                        clip.prior_playout_end_at = max(clip.prior_playout_end_at, prev_end_at)
                    clip.clip_bytes_sent = 0
                    clip.clip_id = new_clip_id
                    clip.clip_opened_at = reopen_at
                    clip.accepted_at = None
                    clip.on_air_at = None
                    clip.expected_on_air_at = max(
                        reopen_at + self._expected_on_air_latency_s(),
                        clip.prior_playout_end_at,
                    )
                    clip.done_future = new_done_fut
                    clip.connection_generation = self._controller.connection_generation
                    reopen_bound = True
                    for pending_cid, pending_ts, pending_ev in pending_reopen_accepted:
                        self._on_clip_accepted(
                            clip, pending_cid, pending_ev, accepted_at=pending_ts
                        )
                    for pending_cid, pending_ts, pending_ev in pending_reopen_on_air:
                        self._on_clip_on_air(clip, pending_cid, pending_ev, on_air_at=pending_ts)
                else:
                    fallback = (
                        self._on_request_fallback()
                        if self._on_request_fallback is not None
                        else None
                    )
                    if fallback is not None:
                        if (
                            self._closed
                            or clip.finished
                            or clip.abort_wait_event.is_set()
                            or self._active_clip is not clip
                        ):
                            return
                        self._attach_clip_fallback(clip, fallback)
                        await super().capture_frame(frame)
                        await self._forward_frame_to_fallback(clip, frame)
                        return
                    self._handle_capture_failure(
                        clip,
                        IcosiaError(
                            f"Control WebSocket is not ready for session {self._controller.session_id}"
                        ),
                    )
                    return
            await super().capture_frame(frame)

        pcm = self._resampler.push(frame)
        if pcm:
            await self._send_chunked(self._active_clip, pcm)

    async def _send_chunked(self, clip: _ActiveClip, pcm: bytes) -> None:
        for offset in range(0, len(pcm), self._chunk_bytes):
            if self._closed or clip.finished or clip.capture_failed:
                return
            if clip.connection_generation != self._controller.connection_generation:
                self._handle_capture_failure(
                    clip,
                    IcosiaError(f"Control WebSocket reconnected during audio clip {clip.clip_id}"),
                )
                return
            chunk = pcm[offset : offset + self._chunk_bytes]
            try:
                await self._controller.send_audio_bytes(chunk)
            except Exception as exc:
                self._handle_capture_failure(clip, exc)
                return
            clip.clip_bytes_sent += len(chunk)

    def flush(self) -> None:
        """Flush buffered audio and finish the current speech clip."""
        if self._discard_until_flush:
            self._discard_until_flush = False
            super().flush()
            return
        if self._closed_segment_active or (self._closed and self._pending_playback_count > 0):
            super().flush()
            self._closed_segment_active = False
            self._discard_until_flush = False
            asyncio.get_running_loop().call_soon(self._finish_closed_segments)
            return
        clip = self._active_clip
        if clip is None or clip.flushed:
            super().flush()
            return
        super().flush()
        clip.flushed = True
        if clip.avatar_lost:
            asyncio.get_running_loop().call_soon(self._complete_interrupted_clip, clip)
            return
        if clip.fallback_sink is not None:
            if clip.fallback_resampler is not None:
                clip.finish_task = self._spawn(self._flush_fallback_clip(clip))
            elif clip.fallback_has_frames:
                clip.fallback_sink.flush()
            else:
                self._detach_clip_fallback(clip)
                clip.fallback_sink.clear_buffer()
                self._complete_clip(
                    clip,
                    playback_position=clip.avatar_played_s,
                    interrupted=True,
                )
            return
        tail = self._resampler.flush()
        clip.finish_task = self._spawn(self._finish_clip(clip, tail))

    async def _flush_fallback_clip(self, clip: _ActiveClip) -> None:
        fallback = clip.fallback_sink
        if fallback is None or clip.finished:
            return
        try:
            if clip.fallback_resampler is not None:
                for resampled in clip.fallback_resampler.flush():
                    await fallback.capture_frame(resampled)
                    clip.fallback_has_frames = True
            if clip.fallback_has_frames:
                fallback.flush()
            else:
                self._detach_clip_fallback(clip)
                fallback.clear_buffer()
                self._complete_clip(
                    clip,
                    playback_position=clip.avatar_played_s,
                    interrupted=True,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("ICOSIA fallback clip flush error", exc_info=exc)
            self._complete_clip(
                clip,
                playback_position=clip.avatar_played_s,
                interrupted=True,
            )

    async def _finish_clip(self, clip: _ActiveClip, tail: bytes) -> None:
        try:
            if (
                clip.connection_generation != self._controller.connection_generation
                or not self._controller.is_ready
            ):
                done_exc: Exception | None = None
                if clip.done_future is not None and clip.done_future.done():
                    try:
                        await clip.done_future
                    except Exception as exc:
                        done_exc = exc
                if (
                    not isinstance(done_exc, IcosiaCommandError)
                    and not tail
                    and not clip.capture_failed
                    and not clip.avatar_lost
                    and not self._closed
                    and not clip.abort_wait_event.is_set()
                    and clip.bytes_sent > 0
                ):
                    await self._complete_drained_or_interrupted_clip(clip)
                    return
                if done_exc is not None:
                    raise done_exc
                raise IcosiaError(
                    f"Control WebSocket disconnected before clip {clip.clip_id} finished"
                )
            if clip.done_future is not None and clip.done_future.done():
                await clip.done_future
            if tail and not clip.finished:
                if clip.connection_generation != self._controller.connection_generation:
                    clip.capture_failed = True
                    raise IcosiaError(
                        f"Control WebSocket reconnected before clip {clip.clip_id} finished"
                    )
                try:
                    await self._controller.send_audio_bytes(tail)
                except Exception:
                    clip.capture_failed = True
                    raise
                clip.clip_bytes_sent += len(tail)
            if not clip.finished:
                if (
                    clip.connection_generation != self._controller.connection_generation
                    or not self._controller.is_ready
                    or not await self._controller.close_audio_clip(clip.clip_id)
                ):
                    if (
                        not clip.capture_failed
                        and not clip.avatar_lost
                        and not self._closed
                        and not clip.abort_wait_event.is_set()
                        and clip.bytes_sent > 0
                    ):
                        await self._complete_drained_or_interrupted_clip(clip)
                        return
                    raise IcosiaError(
                        f"Control WebSocket disconnected before audio.end for clip {clip.clip_id}"
                    )
                clip.audio_end_sent = True
            if not clip.finished and clip.done_future is not None:
                try:
                    receipt = await self._wait_future(
                        clip.done_future, self._done_wait_timeout_s(clip)
                    )
                except IcosiaError as exc:
                    if (
                        clip.audio_end_sent
                        and not isinstance(exc, IcosiaCommandError)
                        and not self._closed
                        and not clip.abort_wait_event.is_set()
                    ):
                        await self._complete_drained_or_interrupted_clip(clip)
                        return
                    raise
                if _is_done_interrupted(receipt.done):
                    self._complete_interrupted_clip(clip, server_aborted=True)
                    return
        except asyncio.CancelledError:
            if self._complete_flushed_if_played_completely(clip):
                raise
            if not clip.avatar_lost:
                self._commit_avatar_playout_end(clip)
            self._complete_interrupted_clip(clip)
            raise
        except Exception as exc:
            logger.debug("ICOSIA audio clip %s completion notice", clip.clip_id, exc_info=exc)
            is_cmd_err = isinstance(exc, IcosiaCommandError)
            is_done_timeout = isinstance(exc, (asyncio.TimeoutError, TimeoutError))
            if not clip.avatar_lost and not is_cmd_err:
                self._commit_avatar_playout_end(clip)
            self._complete_interrupted_clip(
                clip,
                server_aborted=is_cmd_err,
                done_timed_out=is_done_timeout,
            )
            if (
                is_done_timeout
                and not self._closed
                and not clip.avatar_lost
                and self._controller.is_ready
                and clip.connection_generation == self._controller.connection_generation
            ):
                self._spawn(self._send_interrupt())
            return
        # Ensure playback_started is emitted before non-interrupted playback_finished
        self._emit_playback_started_once(
            clip, created_at=clip.on_air_at or min(self._now(), clip.clip_opened_at)
        )
        self._complete_clip(
            clip,
            playback_position=self._clip_duration_s(clip.bytes_sent),
            interrupted=False,
        )

    def clear_buffer(self) -> None:
        """Interrupt active speech immediately and discard buffered audio."""
        self._discard_until_flush = False
        if self._closed_segment_active or (
            self._active_clip is None and self._pending_playback_count > 0
        ):
            super().flush()
            self._closed_segment_active = False
            self._finish_closed_segments()
            return

        clip = self._active_clip
        if clip is not None:
            clip.abort_wait_event.set()
            if clip.fallback_sink is not None:
                was_flushed = clip.flushed
                fallback = clip.fallback_sink
                if clip.fallback_has_frames:
                    fallback.clear_buffer()
                    if not clip.finished and not was_flushed:
                        fallback.flush()
                    if not clip.finished and not clip.flushed:
                        super().flush()
                        clip.flushed = True
                else:
                    self._detach_clip_fallback(clip)
                    fallback.clear_buffer()
                    self._complete_clip(
                        clip,
                        playback_position=clip.avatar_played_s,
                        interrupted=True,
                        discard_remaining_frames=False,
                    )
                self._discard_until_flush = False
                return

        self._resampler.reset()

        was_avatar_lost = clip is not None and clip.avatar_lost
        effective_playout_end = (
            0.0 if was_avatar_lost else self._effective_last_avatar_playout_end_at()
        )
        if clip is not None and not was_avatar_lost:
            self._commit_avatar_playout_end(clip)

        if clip is not None and not clip.finished:
            if clip.done_future is not None and not clip.done_future.done():
                clip.done_future.cancel()
            if clip.finish_task is not None and not clip.finish_task.done():
                clip.finish_task.cancel()
            self._complete_interrupted_clip(clip, discard_remaining_frames=False)

        if (
            not self._closed
            and not was_avatar_lost
            and (clip is not None or effective_playout_end > self._now())
        ):
            if self._controller.is_ready:
                self._spawn(self._send_interrupt(effective_playout_end))
            elif effective_playout_end > self._now():
                self._pending_interrupt_until = max(
                    self._pending_interrupt_until, effective_playout_end
                )
        if self._on_user_interrupt is not None:
            self._on_user_interrupt()

    async def _send_interrupt(self, playout_end_at: float = 0.0) -> None:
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
            if not self._closed and not self._controller.is_ready and playout_end_at > self._now():
                self._pending_interrupt_until = max(self._pending_interrupt_until, playout_end_at)

    async def aclose(
        self,
        *,
        preserve_fallback_clip: bool = False,
        preserve_active_clip: bool = False,
    ) -> None:
        """Cancel any pending background tasks."""
        if (preserve_fallback_clip and self.active_fallback_sink is not None) or (
            preserve_active_clip and self.has_active_segment
        ):
            self._close_after_fallback_clip = True
            return

        self._closed = True
        self._discard_until_flush = False
        self._pending_interrupt_until = 0.0
        self._close_event.set()
        clip = self._active_clip
        if clip is not None and not clip.finished:
            clip.abort_wait_event.set()
            if clip.fallback_sink is not None:
                fallback = clip.fallback_sink
                if clip.fallback_has_frames:
                    fallback.clear_buffer()
                else:
                    self._detach_clip_fallback(clip)
                    fallback.clear_buffer()
                self._complete_clip(
                    clip,
                    playback_position=clip.avatar_played_s,
                    interrupted=True,
                    discard_remaining_frames=False,
                )
            else:
                if clip.done_future is not None and not clip.done_future.done():
                    clip.done_future.cancel()
                if clip.finish_task is not None and not clip.finish_task.done():
                    clip.finish_task.cancel()
                if not self._complete_flushed_if_played_completely(clip):
                    self._complete_interrupted_clip(
                        clip,
                        discard_remaining_frames=not clip.flushed,
                    )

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
        join_timeout_s: float = DEFAULT_JOIN_TIMEOUT_S,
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
        self._join_timeout_s = join_timeout_s
        self._idle_timeout_s = idle_timeout_s
        self._max_duration_s = max_duration_s

        resolved_key = api_key if is_given(api_key) else None
        resolved_base = base_url if is_given(base_url) else None
        self._client = IcosiaAPIClient(api_key=resolved_key, base_url=resolved_base)
        self._session_id: str | None = None
        self._controller: IcosiaRealtimeController | None = None
        self._audio_output: IcosiaAudioOutput | None = None
        self._previous_audio_output: voice_io.AudioOutput | None = None
        self._temp_fallback_sink: voice_io.AudioOutput | None = None
        self._pending_temp_fallback = False
        self._pending_temp_fallback_close_code: int | None = None
        self._temp_fallback_logged = False
        self._pending_switch_back = False
        self._switch_back_handler: Any = None
        self._deferred_permanent_fallback_sink: voice_io.AudioOutput | None = None
        self._deferred_detach_audio = False
        self._audio_restored = False
        self._draining_after_ws_loss = False
        self._drain_released_event = asyncio.Event()
        self._drain_abort_event = asyncio.Event()
        self._drain_close_task: asyncio.Task[None] | None = None
        self._keepalive_task: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._provisioning_task: asyncio.Task[SessionReadyInfo] | None = None
        self._close_lock = asyncio.Lock()
        self._close_requested = False
        self._base_started = False
        self._started = False
        self._startup_ws_failure: IcosiaError | None = None
        self._startup_participant_failure: IcosiaError | None = None
        self._startup_disconnected_participant: Any = None
        self._preexisting_avatar_participant: Any = None
        self._owned_avatar_participant: Any = None
        self._startup_abort_event = asyncio.Event()
        self._waiting_for_avatar_join = False
        self._needs_deferred_join_check = False
        self._deferred_join_task: asyncio.Task[None] | None = None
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

    def _has_fallback_audio_output(self) -> bool:
        if (
            self._deferred_permanent_fallback_sink is not None
            or self._previous_audio_output is not None
        ):
            return True
        session = self._session_ref
        if session is None:
            return False
        if (
            not getattr(session, "_started", True)
            or getattr(session, "_is_closing", lambda: False)()
        ):
            return False
        room_io = getattr(session, "_room_io", None)
        if room_io is None:
            return False
        can_ensure = getattr(room_io, "_can_ensure_participant_audio_output", None)
        if callable(can_ensure):
            return bool(can_ensure())
        return getattr(room_io, "_audio_output", None) is not None

    def _resolve_fallback_audio_output(self) -> voice_io.AudioOutput | None:
        if self._previous_audio_output is not None:
            return self._previous_audio_output
        session = self._session_ref
        if session is None:
            return None
        if (
            not getattr(session, "_started", True)
            or getattr(session, "_is_closing", lambda: False)()
        ):
            return None
        room_io = getattr(session, "_room_io", None)
        if room_io is None:
            return None
        ensure = getattr(room_io, "_ensure_participant_audio_output", None)
        if callable(ensure):
            fallback: voice_io.AudioOutput | None = ensure()
            if fallback is not None:
                self._previous_audio_output = fallback
            return fallback
        return None

    def _swap_audio_tail(self, target: voice_io.AudioOutput) -> None:
        assert self._session_ref is not None
        output = self._session_ref.output
        if hasattr(output, "replace_audio_tail"):
            output.replace_audio_tail(target)
        else:
            output.audio = target

    def _detach_switch_back_listener(self) -> None:
        self._pending_switch_back = False
        sink = self._temp_fallback_sink
        handler = self._switch_back_handler
        self._switch_back_handler = None
        if sink is not None and handler is not None and hasattr(sink, "off"):
            with contextlib.suppress(Exception):
                sink.off("playback_finished", handler)

    def _activate_temp_fallback(
        self,
        *,
        fallback_mode: Literal["idle", "after_segment"],
        close_code: int | None,
    ) -> bool:
        if self._session_ref is None or self._audio_output is None:
            return False
        if self._temp_fallback_sink is not None:
            return True
        if _audio_tail(self._session_ref.output.audio) is not self._audio_output:
            return False
        fallback = self._resolve_fallback_audio_output()
        if fallback is None:
            return False
        self._swap_audio_tail(fallback)
        self._temp_fallback_sink = fallback
        self._pending_temp_fallback = False
        if not self._temp_fallback_logged:
            self._temp_fallback_logged = True
            logger.warning(
                "ICOSIA control WebSocket reconnecting; temporarily switched to room audio output",
                extra={
                    "session_id": self._session_id,
                    "close_code": close_code,
                    "fallback_mode": fallback_mode,
                },
            )
        return True

    def _complete_switch_back_to_avatar(self) -> None:
        self._detach_switch_back_listener()
        if self._closed or self._close_requested:
            return
        if self._session_ref is None or self._audio_output is None:
            return
        if self._controller is None or not self._controller.is_ready:
            return
        temp_sink = self._temp_fallback_sink
        if temp_sink is None:
            return
        self._temp_fallback_sink = None
        self._temp_fallback_logged = False
        if _audio_tail(self._session_ref.output.audio) is temp_sink:
            self._swap_audio_tail(self._audio_output)
            logger.info(
                "ICOSIA control WebSocket reconnected; restored avatar audio output",
                extra={"session_id": self._session_id},
            )

    def _on_controller_connection_lost(self, close_code: int | None) -> None:
        if not self._started or self._closed or self._close_requested:
            return
        self._detach_switch_back_listener()
        if self._temp_fallback_sink is not None:
            return
        if self._audio_output is not None and self._audio_output.has_active_segment:
            self._pending_temp_fallback = True
            self._pending_temp_fallback_close_code = close_code
            return
        self._activate_temp_fallback(fallback_mode="idle", close_code=close_code)

    def _request_mid_speech_fallback(self) -> voice_io.AudioOutput | None:
        if not self._started:
            return None
        if self._session_ref is None or self._audio_output is None:
            return None
        if _audio_tail(self._session_ref.output.audio) is not self._audio_output:
            return None
        if self._deferred_permanent_fallback_sink is not None:
            return self._deferred_permanent_fallback_sink
        if self._closed or self._close_requested:
            return None
        fallback = self._resolve_fallback_audio_output()
        if fallback is None:
            return None
        self._pending_temp_fallback = True
        if not self._temp_fallback_logged and not self._draining_after_ws_loss:
            self._temp_fallback_logged = True
            logger.warning(
                "ICOSIA control WebSocket reconnecting; temporarily switched to room audio output",
                extra={
                    "session_id": self._session_id,
                    "close_code": self._pending_temp_fallback_close_code,
                    "fallback_mode": "mid_speech",
                },
            )
        return fallback

    def _on_audio_segment_finished(self) -> None:
        if self._deferred_permanent_fallback_sink is not None or self._deferred_detach_audio:
            target = self._deferred_permanent_fallback_sink
            detach = self._deferred_detach_audio
            self._deferred_permanent_fallback_sink = None
            self._deferred_detach_audio = False
            if (
                self._session_ref is not None
                and self._audio_output is not None
                and _audio_tail(self._session_ref.output.audio) is self._audio_output
            ):
                if target is not None:
                    self._swap_audio_tail(target)
                elif detach:
                    self._session_ref.output.audio = None
            self._session_ref = None
            if self._closed:
                self._audio_output = None
            return

        if self._draining_after_ws_loss:
            self._restore_audio_output()
            self._drain_released_event.set()
            return

        if not self._started or self._closed or self._close_requested:
            return
        if self._pending_temp_fallback:
            if self._controller is not None and self._controller.is_ready:
                self._pending_temp_fallback = False
                self._temp_fallback_logged = False
                return
            self._activate_temp_fallback(
                fallback_mode="after_segment",
                close_code=self._pending_temp_fallback_close_code,
            )

    def _on_ws_loss_drain_released(self) -> None:
        self._drain_released_event.set()

    def _interrupt_active_avatar_speech(self) -> bool:
        """Interrupt the speech currently playing on the avatar, if any."""
        if self._audio_output is None or not self._audio_output.has_active_avatar_segment:
            return False
        speech = self._audio_output.active_speech
        if speech is None and self._session_ref is not None:
            speech = getattr(self._session_ref, "current_speech", None)
        if speech is None or _is_own_speech_function_tool(speech):
            return False
        if getattr(speech, "done", lambda: True)():
            return False
        if getattr(speech, "interrupted", False):
            return True
        interrupt = getattr(speech, "interrupt", None)
        if not callable(interrupt):
            return False
        with contextlib.suppress(Exception):
            interrupt(force=True)
        return bool(getattr(speech, "interrupted", False))

    def _abort_ws_loss_drain(self, *, interrupt_speech: bool = False) -> None:
        if not self._draining_after_ws_loss:
            return
        self._draining_after_ws_loss = False
        self._drain_abort_event.set()
        self._drain_released_event.set()
        interrupted_speech = False
        if (
            interrupt_speech
            and self._audio_output is not None
            and self._audio_output.has_active_avatar_segment
        ):
            self._audio_output.mark_avatar_lost()
            interrupted_speech = self._interrupt_active_avatar_speech()
        if self._audio_output is not None:
            self._audio_output.abort_ws_loss_drain()
        self._restore_audio_output(defer_for_lost_capture=interrupted_speech)

    def _on_user_interrupt(self) -> None:
        if self._draining_after_ws_loss:
            self._abort_ws_loss_drain()

    async def _drain_and_close_after_ws_loss(self) -> None:
        try:
            audio_out = self._audio_output
            if audio_out is not None and audio_out.has_active_segment:
                wait_cap = max(audio_out.remaining_avatar_playout_s(), 0.0)
                if wait_cap > 0.0:
                    await audio_out._wait_events(
                        [self._drain_released_event, self._drain_abort_event],
                        wait_cap,
                    )
            elif audio_out is not None and not self._drain_abort_event.is_set():
                rem = audio_out.remaining_avatar_playout_s()
                if rem > 0.0:
                    await audio_out._wait_events([self._drain_abort_event], rem)
        except asyncio.CancelledError:
            return
        finally:
            self._draining_after_ws_loss = False

        if not self._close_requested and not self._closed:
            await self.aclose()

    def _on_controller_reconnected(self) -> None:
        if not self._started or self._closed or self._close_requested:
            return
        self._pending_temp_fallback = False
        self._pending_temp_fallback_close_code = None

        if self._audio_output is not None:
            self._audio_output.on_controller_reconnected()

        temp_sink = self._temp_fallback_sink
        if temp_sink is None:
            if self._temp_fallback_logged:
                self._temp_fallback_logged = False
                logger.info(
                    "ICOSIA control WebSocket reconnected; restored avatar audio output",
                    extra={"session_id": self._session_id},
                )
            return

        if temp_sink._pending_playback_count == 0:
            self._complete_switch_back_to_avatar()
            return

        self._detach_switch_back_listener()
        self._pending_switch_back = True

        def _on_fallback_finished(_ev: voice_io.PlaybackFinishedEvent) -> None:
            if not self._pending_switch_back:
                return
            if self._closed or self._close_requested:
                self._detach_switch_back_listener()
                return
            if self._controller is None or not self._controller.is_ready:
                self._detach_switch_back_listener()
                return
            if temp_sink._pending_playback_count > 0:
                return
            self._complete_switch_back_to_avatar()

        self._switch_back_handler = _on_fallback_finished
        temp_sink.on("playback_finished", _on_fallback_finished)

    def _restore_audio_output(
        self,
        *,
        defer_for_lost_capture: bool = False,
        defer_for_completed_capture: bool = False,
    ) -> bool:
        if self._audio_restored:
            return False
        self._audio_restored = True
        self._detach_switch_back_listener()
        self._pending_temp_fallback = False

        if self._session_ref is None or self._audio_output is None:
            self._temp_fallback_sink = None
            self._previous_audio_output = None
            return False

        output = self._session_ref.output
        current_tail = _audio_tail(output.audio)

        # Already switched to temporary room audio: keep it attached without interrupting
        if self._temp_fallback_sink is not None:
            temp_sink = self._temp_fallback_sink
            self._temp_fallback_sink = None
            self._previous_audio_output = None
            return current_tail is temp_sink

        if current_tail is not self._audio_output:
            self._previous_audio_output = None
            return False

        # Mid-speech clip already delegating remainder to room audio: let it finish intact
        active_fallback = self._audio_output.active_fallback_sink
        if active_fallback is not None:
            self._previous_audio_output = None
            self._deferred_permanent_fallback_sink = active_fallback
            self._audio_output.mark_closing_after_fallback_clip()
            return True

        target = self._resolve_fallback_audio_output()
        self._previous_audio_output = None
        if (
            defer_for_lost_capture or defer_for_completed_capture
        ) and self._audio_output.is_capturing_avatar_segment:
            if defer_for_completed_capture:
                self._audio_output.mark_closing_after_fallback_clip()
            if target is not None:
                self._deferred_permanent_fallback_sink = target
                return True
            self._deferred_detach_audio = True
            return False
        if target is None:
            output.audio = None
            return False
        if output.audio is self._audio_output or not hasattr(output, "replace_audio_tail"):
            output.audio = target
        else:
            output.replace_audio_tail(target)
        return True

    def _find_fresh_avatar_participant(self, room: rtc.Room) -> Any | None:
        remote_participants = getattr(room, "remote_participants", None)
        if not isinstance(remote_participants, dict):
            return None
        current = remote_participants.get(self._avatar_participant_identity)
        if current is None:
            return None
        if self._preexisting_avatar_participant is not None and _same_participant(
            current, self._preexisting_avatar_participant
        ):
            return None
        return current

    async def _wait_for_fresh_avatar_join_and_video(self, room: rtc.Room) -> None:
        identity = self._avatar_participant_identity
        stale = self._preexisting_avatar_participant

        # Step 1: wait for a fresh participant (ignoring any pre-existing same-identity participant)
        fresh = self._find_fresh_avatar_participant(room)
        if fresh is None:
            loop = asyncio.get_running_loop()
            join_fut: asyncio.Future[Any] = loop.create_future()

            def _on_participant_arrived(participant: rtc.RemoteParticipant) -> None:
                if getattr(participant, "identity", None) != identity:
                    return
                if stale is not None and _same_participant(participant, stale):
                    return
                if not join_fut.done():
                    join_fut.set_result(participant)

            def _on_conn_state(state: Any) -> None:
                if state == rtc.ConnectionState.CONN_DISCONNECTED and not join_fut.done():
                    join_fut.set_exception(
                        IcosiaError("LiveKit room disconnected while waiting for avatar to join")
                    )

            room.on("participant_connected", _on_participant_arrived)
            room.on("participant_active", _on_participant_arrived)
            room.on("connection_state_changed", _on_conn_state)
            try:
                fresh = self._find_fresh_avatar_participant(room)
                if fresh is None:
                    fresh = await join_fut
            finally:
                with contextlib.suppress(Exception):
                    room.off("participant_connected", _on_participant_arrived)
                with contextlib.suppress(Exception):
                    room.off("participant_active", _on_participant_arrived)
                with contextlib.suppress(Exception):
                    room.off("connection_state_changed", _on_conn_state)

        # Step 2: align with BaseAvatarSession._wait_avatar_join — wait for KIND_VIDEO track
        if _participant_has_video_track(fresh):
            self._owned_avatar_participant = fresh
            return

        if stale is None:
            try:
                await utils.wait_for_track_publication(
                    room=room,
                    identity=identity,
                    kind=rtc.TrackKind.KIND_VIDEO,
                )
            except RuntimeError as exc:
                raise IcosiaError(str(exc)) from None
            self._owned_avatar_participant = self._find_fresh_avatar_participant(room) or fresh
            return

        loop = asyncio.get_running_loop()
        track_fut: asyncio.Future[Any] = loop.create_future()

        def _on_track_published(
            publication: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant
        ) -> None:
            if getattr(participant, "identity", None) != identity:
                return
            if _same_participant(participant, stale):
                return
            if getattr(publication, "kind", None) == rtc.TrackKind.KIND_VIDEO:
                if not track_fut.done():
                    track_fut.set_result(participant)

        def _on_participant_left(participant: rtc.RemoteParticipant) -> None:
            if getattr(participant, "identity", None) != identity:
                return
            if _same_participant(participant, stale):
                return
            if not track_fut.done():
                track_fut.set_exception(
                    IcosiaError(
                        f"ICOSIA avatar participant '{identity}' left the room before publishing video"
                    )
                )

        def _on_track_conn_state(state: Any) -> None:
            if state == rtc.ConnectionState.CONN_DISCONNECTED and not track_fut.done():
                track_fut.set_exception(
                    IcosiaError("LiveKit room disconnected while waiting for avatar video track")
                )

        room.on("track_published", _on_track_published)
        room.on("participant_disconnected", _on_participant_left)
        room.on("connection_state_changed", _on_track_conn_state)
        try:
            current = self._find_fresh_avatar_participant(room)
            if current is not None and _participant_has_video_track(current):
                self._owned_avatar_participant = current
                return
            owner = await track_fut
            self._owned_avatar_participant = self._find_fresh_avatar_participant(room) or owner
        finally:
            with contextlib.suppress(Exception):
                room.off("track_published", _on_track_published)
            with contextlib.suppress(Exception):
                room.off("participant_disconnected", _on_participant_left)
            with contextlib.suppress(Exception):
                room.off("connection_state_changed", _on_track_conn_state)

    async def _verify_deferred_avatar_join(self, room: rtc.Room) -> None:
        if self._closed or self._close_requested or self._error_emitted:
            return
        controller = self._controller
        if controller is None:
            return
        join_task = asyncio.create_task(self._wait_for_fresh_avatar_join_and_video(room))
        terminal_task = asyncio.create_task(controller.terminal_event.wait())
        try:
            done, _ = await asyncio.wait(
                [join_task, terminal_task],
                timeout=self._join_timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if self._closed or self._close_requested or self._error_emitted:
                return
            if terminal_task in done:
                return
            if not done:
                self._handle_avatar_lost(
                    reason="participant_disconnected",
                    error=IcosiaError(
                        f"ICOSIA avatar participant '{self._avatar_participant_identity}' did not "
                        f"join and publish video within {self._join_timeout_s:g}s"
                    ),
                )
                return
            exc = join_task.exception()
            if exc is not None:
                err = exc if isinstance(exc, IcosiaError) else IcosiaError(str(exc))
                self._handle_avatar_lost(reason="participant_disconnected", error=err)
        except asyncio.CancelledError:
            raise
        finally:
            for t in (join_task, terminal_task):
                if not t.done():
                    t.cancel()
            await asyncio.gather(join_task, terminal_task, return_exceptions=True)

    def _attach_room_listeners(self, room: rtc.Room) -> None:
        self._room_ref = room
        self._room_was_connected = bool(room.isconnected())
        self._room_disconnected = False
        remote_participants = getattr(room, "remote_participants", None)
        self._preexisting_avatar_participant = (
            remote_participants.get(self._avatar_participant_identity)
            if isinstance(remote_participants, dict)
            else None
        )
        if not hasattr(room, "on"):
            return

        def _on_participant_disconnected(participant: rtc.RemoteParticipant) -> None:
            self._on_participant_disconnected(participant)

        def _on_room_disconnected(*_args: Any) -> None:
            self._room_disconnected = True
            self._startup_abort_event.set()

        def _on_connection_state_changed(state: Any) -> None:
            if state == rtc.ConnectionState.CONN_DISCONNECTED:
                self._startup_abort_event.set()
            if state == rtc.ConnectionState.CONN_CONNECTED or room.isconnected():
                self._room_was_connected = True
                if (
                    self._needs_deferred_join_check
                    and self._started
                    and not self._closed
                    and not self._close_requested
                    and self._deferred_join_task is None
                ):
                    self._needs_deferred_join_check = False
                    self._deferred_join_task = asyncio.create_task(
                        self._verify_deferred_avatar_join(room)
                    )
                    self._deferred_join_task.add_done_callback(_consume_task_exception)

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
        self._preexisting_avatar_participant = None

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
        if self._preexisting_avatar_participant is not None and _same_participant(
            participant, self._preexisting_avatar_participant
        ):
            return
        remote_participants = getattr(self._room_ref, "remote_participants", None)
        if isinstance(remote_participants, dict):
            current = remote_participants.get(participant.identity)
            if current is not None and not _same_participant(current, participant):
                return
        self._handle_avatar_lost(
            reason="participant_disconnected",
            error=IcosiaError(
                f"ICOSIA avatar participant '{participant.identity}' left the room unexpectedly"
            ),
            participant=participant,
        )

    def _handle_avatar_lost(
        self,
        *,
        reason: AvatarErrorReason,
        error: IcosiaError,
        participant: Any = None,
    ) -> None:
        if self._draining_after_ws_loss:
            if reason == "participant_disconnected":
                self._abort_ws_loss_drain(interrupt_speech=True)
            return
        if self._close_requested or self._closed or self._error_emitted:
            return
        if not self._started:
            if reason == "websocket_disconnected":
                if self._startup_ws_failure is None:
                    self._startup_ws_failure = error
                self._startup_abort_event.set()
            else:
                self._startup_participant_failure = error
                self._startup_disconnected_participant = participant
                if self._waiting_for_avatar_join:
                    self._startup_abort_event.set()
            return
        self._error_emitted = True
        self._needs_deferred_join_check = False
        if self._deferred_join_task is not None and not self._deferred_join_task.done():
            self._deferred_join_task.cancel()

        agent_session = self._session_ref
        avatar_still_in_room = (
            self._room_ref is not None
            and self._find_fresh_avatar_participant(self._room_ref) is not None
        )
        should_drain_avatar = (
            reason == "websocket_disconnected"
            and avatar_still_in_room
            and self._temp_fallback_sink is None
            and self._audio_output is not None
            and self._audio_output.active_fallback_sink is None
            and self._audio_output.remaining_avatar_playout_s() > 0.0
        )

        if should_drain_avatar:
            assert self._audio_output is not None
            self._draining_after_ws_loss = True
            self._drain_released_event.clear()
            self._drain_abort_event.clear()
            fallback_restored = self._has_fallback_audio_output()
            self._audio_output.begin_ws_loss_drain(
                on_drain_released=self._on_ws_loss_drain_released
            )
            logger.warning(
                "ICOSIA avatar lost; restored previous audio output"
                if fallback_restored
                else "ICOSIA avatar lost; detached avatar audio output",
                extra={
                    "disconnect_reason": reason,
                    "fallback_restored": fallback_restored,
                    "deferred_drain": True,
                },
                exc_info=error,
            )
            if self._drain_close_task is None:
                self._drain_close_task = asyncio.create_task(self._drain_and_close_after_ws_loss())
                self._drain_close_task.add_done_callback(_consume_task_exception)
        else:
            ws_lost_after_full_playout = (
                reason == "websocket_disconnected"
                and avatar_still_in_room
                and self._audio_output is not None
                and self._audio_output.active_clip_played_completely
            )
            if ws_lost_after_full_playout and self._audio_output is not None:
                self._audio_output.finish_completed_flushed_clip()

            interrupted_speech = False
            if (
                not ws_lost_after_full_playout
                and self._audio_output is not None
                and self._audio_output.has_active_avatar_segment
            ):
                self._audio_output.mark_avatar_lost()
                interrupted_speech = self._interrupt_active_avatar_speech()
            self._close_requested = True
            self._detach_room_listeners()
            fallback_restored = self._restore_audio_output(
                defer_for_lost_capture=interrupted_speech,
                defer_for_completed_capture=ws_lost_after_full_playout,
            )

            logger.warning(
                "ICOSIA avatar lost; restored previous audio output"
                if fallback_restored
                else "ICOSIA avatar lost; detached avatar audio output",
                extra={
                    "disconnect_reason": reason,
                    "fallback_restored": fallback_restored,
                },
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
                self._startup_abort_event.set()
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
                on_connection_lost=self._on_controller_connection_lost,
                on_reconnected=self._on_controller_reconnected,
            )
            self._controller = controller
            self._attach_room_listeners(room)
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
            if self._startup_ws_failure is not None:
                raise self._startup_ws_failure
            if not self._controller.is_ready:
                raise IcosiaError(
                    f"ICOSIA control WebSocket disconnected before avatar startup completed "
                    f"(session {self._session_id})"
                )
            if self._startup_participant_failure is not None:
                current = self._find_fresh_avatar_participant(room)
                rejoined_fresh = current is not None and not _same_participant(
                    current, self._startup_disconnected_participant
                )
                if not rejoined_fresh:
                    raise self._startup_participant_failure
                self._startup_participant_failure = None
                self._startup_disconnected_participant = None

            if room.isconnected() and hasattr(room, "on"):
                self._startup_abort_event.clear()
                self._waiting_for_avatar_join = True
                join_task = asyncio.create_task(self._wait_for_fresh_avatar_join_and_video(room))
                ws_term_task = asyncio.create_task(self._controller.terminal_event.wait())
                abort_task = asyncio.create_task(self._startup_abort_event.wait())
                try:
                    done, _ = await asyncio.wait(
                        [join_task, ws_term_task, abort_task],
                        timeout=self._join_timeout_s,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if self._close_requested or self._closed:
                        raise IcosiaError("AvatarSession closed while waiting for avatar to join")
                    if self._startup_ws_failure is not None:
                        raise self._startup_ws_failure
                    if ws_term_task in done:
                        raise IcosiaError(
                            f"ICOSIA control WebSocket disconnected while waiting for avatar to join "
                            f"(session {self._session_id})"
                        )
                    if self._startup_participant_failure is not None:
                        raise self._startup_participant_failure
                    if self._room_disconnected or not room.isconnected():
                        raise IcosiaError(
                            "LiveKit room disconnected while waiting for avatar to join"
                        )
                    if not done:
                        raise IcosiaError(
                            f"ICOSIA avatar participant '{self._avatar_participant_identity}' did "
                            f"not join and publish video within {self._join_timeout_s:g}s"
                        )
                    if join_task in done:
                        join_task.result()
                finally:
                    self._waiting_for_avatar_join = False
                    for t in (join_task, ws_term_task, abort_task):
                        if not t.done():
                            t.cancel()
                    await asyncio.gather(
                        join_task, ws_term_task, abort_task, return_exceptions=True
                    )
            else:
                self._needs_deferred_join_check = True
                logger.warning(
                    "LiveKit room is not connected yet; deferring ICOSIA avatar join verification until room connects",
                    extra={
                        "avatar_identity": self._avatar_participant_identity,
                        "join_timeout_s": self._join_timeout_s,
                    },
                )

            if self._close_requested or self._closed:
                raise IcosiaError("AvatarSession closed while starting")
            if self._startup_ws_failure is not None:
                raise self._startup_ws_failure
            if not self._controller.is_ready:
                raise IcosiaError(
                    f"ICOSIA control WebSocket disconnected before avatar startup completed "
                    f"(session {self._session_id})"
                )
            if self._startup_participant_failure is not None:
                current = self._find_fresh_avatar_participant(room)
                rejoined_fresh = current is not None and not _same_participant(
                    current, self._startup_disconnected_participant
                )
                if not rejoined_fresh:
                    raise self._startup_participant_failure

            self._ready_info = ready
            self._audio_output = IcosiaAudioOutput(
                self._controller,
                has_fallback_audio=self._has_fallback_audio_output,
                on_request_fallback=self._request_mid_speech_fallback,
                on_segment_finished=self._on_audio_segment_finished,
                on_user_interrupt=self._on_user_interrupt,
            )
            self._attach_audio_output(agent_session, self._audio_output)
            self._started = True
            self._startup_participant_failure = None
            self._startup_disconnected_participant = None

            if (
                self._needs_deferred_join_check
                and room.isconnected()
                and self._deferred_join_task is None
            ):
                self._needs_deferred_join_check = False
                self._deferred_join_task = asyncio.create_task(
                    self._verify_deferred_avatar_join(room)
                )
                self._deferred_join_task.add_done_callback(_consume_task_exception)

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

    def _should_evict_avatar_participant(self) -> bool:
        if self._owned_avatar_participant is None:
            return False
        room = self._room
        if room is None or not room.isconnected():
            return False
        remote_participants = getattr(room, "remote_participants", None)
        if isinstance(remote_participants, dict):
            current = remote_participants.get(self._avatar_participant_identity)
            if current is None or not _same_participant(current, self._owned_avatar_participant):
                return False
        return True

    async def aclose(self) -> None:
        """Close the control WebSocket, restore previous audio output, and end the session."""
        self._close_requested = True
        self._needs_deferred_join_check = False
        self._draining_after_ws_loss = False
        self._drain_abort_event.set()
        self._drain_released_event.set()
        self._startup_abort_event.set()
        if self._provisioning_task is not None and not self._provisioning_task.done():
            self._provisioning_task.cancel()
        if self._deferred_join_task is not None and not self._deferred_join_task.done():
            self._deferred_join_task.cancel()
        current_task = asyncio.current_task()
        if (
            self._drain_close_task is not None
            and self._drain_close_task is not current_task
            and not self._drain_close_task.done()
        ):
            self._drain_close_task.cancel()
        async with self._close_lock:
            if (
                self._closed
                and self._session_id is None
                and self._controller is None
                and self._audio_output is None
                and self._deferred_join_task is None
                and (self._drain_close_task is None or self._drain_close_task is current_task)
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

            # Settle completed flushed clips and install any deferred fallback sink
            # synchronously BEFORE awaiting task cancellations or waking grace waiters,
            # so a mid-speech frame woken during teardown sees _deferred_permanent_fallback_sink.
            audio_out = self._audio_output
            if audio_out is not None:
                audio_out.finish_completed_flushed_clip()

            interrupted_speech = False
            preserve_completed_clip = (
                audio_out is not None
                and audio_out.is_capturing_avatar_segment
                and not audio_out.active_clip_is_lost
                and audio_out.active_clip_played_completely
            )
            if (
                not preserve_completed_clip
                and audio_out is not None
                and audio_out.has_active_avatar_segment
                and not audio_out.active_clip_played_completely
            ):
                audio_out.mark_avatar_lost()
                interrupted_speech = self._interrupt_active_avatar_speech()

            self._restore_audio_output(
                defer_for_lost_capture=interrupted_speech,
                defer_for_completed_capture=preserve_completed_clip,
            )
            if audio_out is not None:
                audio_out.abort_ws_loss_drain()

            if self._deferred_join_task is not None:
                await utils.aio.cancel_and_wait(self._deferred_join_task)
                self._deferred_join_task = None

            if self._drain_close_task is not None:
                drain_task = self._drain_close_task
                self._drain_close_task = None
                if drain_task is not current_task:
                    await utils.aio.cancel_and_wait(drain_task)

            if self._keepalive_task is not None:
                await utils.aio.cancel_and_wait(self._keepalive_task)
                self._keepalive_task = None

            if (
                not preserve_completed_clip
                and audio_out is not None
                and audio_out.has_active_avatar_segment
                and (
                    self._deferred_permanent_fallback_sink is not None
                    or self._deferred_detach_audio
                )
            ):
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(
                        audio_out.wait_active_clip_finished(),
                        timeout=1.0,
                    )
                if (
                    self._deferred_permanent_fallback_sink is not None
                    or self._deferred_detach_audio
                ):
                    target = self._deferred_permanent_fallback_sink
                    detach = self._deferred_detach_audio
                    self._deferred_permanent_fallback_sink = None
                    self._deferred_detach_audio = False
                    if (
                        self._session_ref is not None
                        and _audio_tail(self._session_ref.output.audio) is audio_out
                    ):
                        if target is not None:
                            self._swap_audio_tail(target)
                        elif detach:
                            self._session_ref.output.audio = None

            preserve_completed_clip_now = (
                preserve_completed_clip
                and self._audio_output is audio_out
                and audio_out is not None
                and audio_out.is_capturing_avatar_segment
                and not audio_out.active_clip_is_lost
                and audio_out.active_clip_played_completely
            )
            preserve_fallback_clip = (
                self._deferred_permanent_fallback_sink is not None
                and self._audio_output is audio_out
                and audio_out is not None
                and audio_out.active_fallback_sink is not None
            )
            preserve_active_clip = preserve_completed_clip_now or preserve_fallback_clip
            if not preserve_active_clip:
                self._session_ref = None

            if audio_out is not None:
                if not preserve_active_clip and self._audio_output is audio_out:
                    self._audio_output = None
                await audio_out.aclose(
                    preserve_fallback_clip=preserve_fallback_clip,
                    preserve_active_clip=preserve_completed_clip_now,
                )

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
                if not self._should_evict_avatar_participant() and self._room is not None:
                    with contextlib.suppress(Exception):
                        self._room.off(
                            "connection_state_changed", self._on_connection_state_changed
                        )
                    self._room = None
                await super().aclose()
