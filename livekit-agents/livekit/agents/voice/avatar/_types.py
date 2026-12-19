from __future__ import annotations

import asyncio
import functools
import inspect
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Coroutine
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar
from weakref import WeakSet

from livekit import rtc
from livekit.api import TwirpError

from ... import utils
from ...job import get_job_context
from ...log import logger
from ...metrics.base import AvatarMetrics, Metadata
from ..events import ConversationItemAddedEvent, MetricsCollectedEvent
from ..io import AgentOutput, AudioOutput, _audio_output_bind_hook, _audio_tail

if TYPE_CHECKING:
    from ..agent_session import AgentSession


@dataclass
class AudioSegmentEnd:
    """End of an audio segment.

    interrupted records clear_buffer discard only, not transport truncation
    or a missing stream trailer.
    """

    interrupted: bool = False


class AudioReceiver(ABC, rtc.EventEmitter[Literal["clear_buffer"]]):
    async def start(self) -> None:
        pass

    @abstractmethod
    def notify_playback_finished(
        self, playback_position: float, interrupted: bool
    ) -> None | Coroutine[None, None, None]:
        """Notify the sender that playback has finished"""

    @abstractmethod
    def notify_playback_started(self) -> None | Coroutine[None, None, None]:
        """Notify the sender that playback has started"""

    @abstractmethod
    def __aiter__(self) -> AsyncIterator[rtc.AudioFrame | AudioSegmentEnd]:
        """Continuously stream out audio frames or AudioSegmentEnd when the stream ends"""

    async def aclose(self) -> None:
        pass


class VideoGenerator(ABC):
    @abstractmethod
    async def push_audio(self, frame: rtc.AudioFrame | AudioSegmentEnd) -> None:
        """Push an audio frame to the video generator"""

    @abstractmethod
    def clear_buffer(self) -> None | Coroutine[None, None, None]:
        """Clear the audio buffer, stopping audio playback immediately"""

    @abstractmethod
    def __aiter__(
        self,
    ) -> AsyncIterator[rtc.VideoFrame | rtc.AudioFrame | AudioSegmentEnd]:
        """Continuously stream out video and audio frames, or AudioSegmentEnd when the audio segment ends"""  # noqa: E501


TEvent = TypeVar("TEvent")

_active_avatar_start: ContextVar[AvatarSession[Any] | None] = ContextVar(
    "_active_avatar_start", default=None
)
_wrapped_start_fns: WeakSet[Any] = WeakSet()


@dataclass
class _AudioOutputBinding:
    output: AgentOutput
    previous_audio: AudioOutput | None
    previous_tail: AudioOutput | None
    installed: AudioOutput


@dataclass
class _StartAttempt:
    binding: _AudioOutputBinding | None = None


class AvatarSession(ABC, rtc.EventEmitter[Literal["metrics_collected"] | TEvent], Generic[TEvent]):
    """Base class for avatar plugin sessions."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        start = cls.__dict__.get("start")
        if not inspect.isfunction(start) or start in _wrapped_start_fns:
            return

        @functools.wraps(start)
        async def _wrapped_start(self: AvatarSession[Any], *args: Any, **kw: Any) -> Any:
            if _active_avatar_start.get() is self:
                return await start(self, *args, **kw)

            attempt = _StartAttempt()
            self.__pending_start_attempts.append(attempt)
            active = True
            target_session: Any = args[0] if args else kw.get("agent_session")

            def _on_bound(
                output: AgentOutput,
                prev_audio: AudioOutput | None,
                prev_tail: AudioOutput | None,
                installed: AudioOutput,
            ) -> None:
                if not active:
                    return
                session = target_session if target_session is not None else self._agent_session
                if session is not None and getattr(session, "output", None) is not output:
                    return
                self._record_attempt_binding(
                    attempt,
                    output=output,
                    previous_audio=prev_audio,
                    previous_tail=prev_tail,
                    installed=installed,
                )

            avatar_token = _active_avatar_start.set(self)
            hook_token = _audio_output_bind_hook.set(_on_bound)
            try:
                result = await start(self, *args, **kw)
            except BaseException:
                active = False
                self._rollback_start_attempt(attempt)
                raise
            else:
                active = False
                self._commit_start_attempt(attempt)
                return result
            finally:
                active = False
                if attempt in self.__pending_start_attempts:
                    self.__pending_start_attempts.remove(attempt)
                _audio_output_bind_hook.reset(hook_token)
                _active_avatar_start.reset(avatar_token)

        _wrapped_start_fns.add(_wrapped_start)
        type.__setattr__(cls, "start", _wrapped_start)

    def __init__(self) -> None:
        super().__init__()
        self._wait_avatar_join_task: asyncio.Task[None] | None = None
        self._room: rtc.Room | None = None
        self._agent_session: AgentSession | None = None
        self.__audio_output_binding: _AudioOutputBinding | None = None
        self.__pending_start_attempts: list[_StartAttempt] = []
        self.__rollback_attempt: _StartAttempt | None = None

    @property
    @abstractmethod
    def avatar_identity(self) -> str:
        """The participant identifier of the avatar"""
        ...

    @property
    def provider(self) -> str:
        """The provider of the avatar"""
        return "unknown"

    async def start(self, agent_session: AgentSession, room: rtc.Room) -> None:
        job_ctx = get_job_context(required=False)
        if job_ctx is not None:
            job_ctx.add_shutdown_callback(self.aclose)
        else:
            logger.debug(
                "AvatarSession started outside a job context; call aclose() manually to "
                "release resources when the job shuts down"
            )

        self._room = room
        self._agent_session = agent_session
        self._agent_session.on("conversation_item_added", self._on_conversation_item_added)

        if self._room.isconnected():
            self._wait_avatar_join_task = asyncio.create_task(self._wait_avatar_join())
        else:
            self._room.on("connection_state_changed", self._on_connection_state_changed)

    async def wait_for_join(self, *, timeout: float | None = 30.0) -> None:
        """Wait until the avatar participant has joined the room and
        published its video track.

        Raises ``asyncio.TimeoutError`` if it doesn't arrive within
        ``timeout`` seconds. Pass ``timeout=None`` to wait indefinitely.
        """
        if self._wait_avatar_join_task is None:
            # TODO(long): fix when this called before the room is connected
            return
        if timeout is None:
            await self._wait_avatar_join_task
            return
        await asyncio.wait_for(asyncio.shield(self._wait_avatar_join_task), timeout=timeout)

    async def aclose(self) -> None:
        self._restore_audio_output()
        self._clear_audio_output_binding()

        if self._room is not None and self._room.isconnected():
            job_ctx = get_job_context(required=False)
            if job_ctx is not None:
                try:
                    from livekit import api

                    await job_ctx.api.room.remove_participant(
                        api.RoomParticipantIdentity(
                            room=self._room.name,
                            identity=self.avatar_identity,
                        )
                    )
                except Exception as e:
                    if isinstance(e, TwirpError) and e.code == "not_found":
                        logger.debug(
                            "avatar participant not in room, skipping removal",
                            extra={"identity": self.avatar_identity},
                        )
                    else:
                        logger.warning(
                            "failed to remove avatar participant",
                            extra={"identity": self.avatar_identity},
                            exc_info=True,
                        )

        if self._agent_session:
            self._agent_session.off("conversation_item_added", self._on_conversation_item_added)
            self._agent_session = None

        if self._room:
            self._room.off("connection_state_changed", self._on_connection_state_changed)
            self._room = None

        if self._wait_avatar_join_task:
            await utils.aio.cancel_and_wait(self._wait_avatar_join_task)
            self._wait_avatar_join_task = None

    async def _wait_avatar_join(self) -> None:
        assert self._room is not None

        started_time = time.time()
        await utils.wait_for_participant(
            room=self._room, identity=self.avatar_identity, include_local=True
        )
        await utils.wait_for_track_publication(
            room=self._room,
            identity=self.avatar_identity,
            kind=rtc.TrackKind.KIND_VIDEO,
            include_local=True,
        )
        joined_time = time.time()
        self._emit_metrics(
            AvatarMetrics(
                timestamp=joined_time,
                session_started_time=started_time,
                avatar_joined_time=joined_time,
                metadata=Metadata(
                    model_provider=self.provider,
                ),
            )
        )

    def _on_conversation_item_added(self, ev: ConversationItemAddedEvent) -> None:
        if ev.item.type == "message" and ev.item.role == "assistant":
            playback_latency = ev.item.metrics.get("playback_latency")
            if playback_latency is not None:
                self._emit_metrics(
                    AvatarMetrics(
                        timestamp=ev.created_at,
                        playback_latency=playback_latency,
                        metadata=Metadata(
                            model_provider=self.provider,
                        ),
                    )
                )

    def _on_connection_state_changed(self, state: rtc.ConnectionState.ValueType) -> None:
        assert self._room is not None

        if state == rtc.ConnectionState.CONN_CONNECTED and not self._wait_avatar_join_task:
            self._wait_avatar_join_task = asyncio.create_task(self._wait_avatar_join())

    def _record_attempt_binding(
        self,
        attempt: _StartAttempt,
        *,
        output: AgentOutput,
        previous_audio: AudioOutput | None,
        previous_tail: AudioOutput | None,
        installed: AudioOutput,
    ) -> None:
        current = attempt.binding
        if current is not None and current.output is output:
            if installed is current.previous_tail or (
                current.previous_audio is not None and installed is current.previous_audio
            ):
                # Subclass restored the prior output itself (e.g. during error cleanup in start()).
                attempt.binding = None
                return
            if (
                previous_tail is _audio_tail(current.installed)
                or previous_audio is current.installed
            ):
                # Subclass replaced its own earlier sink with a newer sink during start().
                current.installed = installed
                return

        attempt.binding = _AudioOutputBinding(
            output=output,
            previous_audio=previous_audio,
            previous_tail=previous_tail,
            installed=installed,
        )

    def _commit_start_attempt(self, attempt: _StartAttempt) -> None:
        binding = attempt.binding
        attempt.binding = None
        if binding is None:
            return

        existing = self.__audio_output_binding
        if existing is not None and existing.output is binding.output:
            if binding.installed is existing.previous_tail or (
                existing.previous_audio is not None and binding.installed is existing.previous_audio
            ):
                self.__audio_output_binding = None
                return
            if (
                binding.previous_tail is _audio_tail(existing.installed)
                or binding.previous_audio is existing.installed
            ):
                # Successful restart replaced this session's earlier sink; keep the
                # original pre-avatar prior so aclose() restores all the way back.
                existing.installed = binding.installed
                return

        self.__audio_output_binding = binding

    def _rollback_start_attempt(self, attempt: _StartAttempt) -> None:
        if attempt.binding is None:
            return
        prev_rollback = self.__rollback_attempt
        self.__rollback_attempt = attempt
        try:
            self._restore_audio_output()
        finally:
            self.__rollback_attempt = prev_rollback
            attempt.binding = None

    def _clear_audio_output_binding(self) -> None:
        self.__audio_output_binding = None
        for attempt in self.__pending_start_attempts:
            attempt.binding = None

    def _restore_audio_output(self) -> None:
        if self.__rollback_attempt is not None:
            binding = self.__rollback_attempt.binding
            self.__rollback_attempt.binding = None
            if binding is not None:
                self._restore_audio_output_binding(binding)
            return

        bindings_to_restore: list[_AudioOutputBinding] = []
        committed = self.__audio_output_binding
        self.__audio_output_binding = None

        pending_bindings: list[_AudioOutputBinding] = []
        for attempt in self.__pending_start_attempts:
            if attempt.binding is not None:
                pending_bindings.append(attempt.binding)
                attempt.binding = None

        if committed is not None:
            bindings_to_restore.append(committed)

        for pending in pending_bindings:
            merged = False
            for idx in range(len(bindings_to_restore) - 1, -1, -1):
                existing = bindings_to_restore[idx]
                if existing.output is pending.output:
                    if pending.installed is existing.previous_tail or (
                        existing.previous_audio is not None
                        and pending.installed is existing.previous_audio
                    ):
                        bindings_to_restore.pop(idx)
                    elif (
                        pending.previous_tail is _audio_tail(existing.installed)
                        or pending.previous_audio is existing.installed
                    ):
                        bindings_to_restore[idx] = _AudioOutputBinding(
                            output=existing.output,
                            previous_audio=existing.previous_audio,
                            previous_tail=existing.previous_tail,
                            installed=pending.installed,
                        )
                    else:
                        bindings_to_restore.append(pending)
                    merged = True
                    break
            if not merged:
                bindings_to_restore.append(pending)

        for binding in reversed(bindings_to_restore):
            self._restore_audio_output_binding(binding)

    def _restore_audio_output_binding(self, binding: _AudioOutputBinding) -> None:
        output = binding.output
        installed = binding.installed
        previous_audio = binding.previous_audio
        previous_tail = binding.previous_tail

        current_audio = output.audio
        installed_tail = _audio_tail(installed)
        if _audio_tail(current_audio) is not installed_tail:
            # Another audio output has replaced the one this AvatarSession installed.
            return

        hook_token = _audio_output_bind_hook.set(None)
        try:
            if current_audio is installed:
                if (
                    previous_audio is previous_tail
                    or _audio_tail(previous_audio) is not installed_tail
                ):
                    output.audio = previous_audio
                else:
                    output.audio = previous_tail
            elif previous_tail is not None:
                output.replace_audio_tail(previous_tail)
            elif not output._detach_audio_tail(expected_tail=installed):
                output.audio = None
        finally:
            _audio_output_bind_hook.reset(hook_token)

    def _emit_metrics(self, metrics: AvatarMetrics) -> None:
        assert self._agent_session is not None

        self.emit("metrics_collected", metrics)
        self._agent_session.emit("metrics_collected", MetricsCollectedEvent(metrics=metrics))
