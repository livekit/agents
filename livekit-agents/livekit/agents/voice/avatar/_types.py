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
                self._record_audio_output_binding(
                    output=output,
                    previous_audio=prev_audio,
                    previous_tail=prev_tail,
                    installed=installed,
                )

            avatar_token = _active_avatar_start.set(self)
            hook_token = _audio_output_bind_hook.set(_on_bound)
            try:
                return await start(self, *args, **kw)
            except BaseException:
                active = False
                self._restore_audio_output()
                self._clear_audio_output_binding()
                raise
            finally:
                active = False
                _audio_output_bind_hook.reset(hook_token)
                _active_avatar_start.reset(avatar_token)

        _wrapped_start_fns.add(_wrapped_start)
        type.__setattr__(cls, "start", _wrapped_start)

    def __init__(self) -> None:
        super().__init__()
        self._wait_avatar_join_task: asyncio.Task[None] | None = None
        self._room: rtc.Room | None = None
        self._agent_session: AgentSession | None = None
        self.__bound_output: AgentOutput | None = None
        self.__installed_audio_output: AudioOutput | None = None
        self.__previous_audio_output: AudioOutput | None = None
        self.__previous_audio_tail: AudioOutput | None = None
        self.__audio_output_bound: bool = False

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

    def _record_audio_output_binding(
        self,
        *,
        output: AgentOutput,
        previous_audio: AudioOutput | None,
        previous_tail: AudioOutput | None,
        installed: AudioOutput,
    ) -> None:
        if self.__audio_output_bound and self.__bound_output is output:
            if installed is self.__previous_audio_tail or (
                self.__previous_audio_output is not None
                and installed is self.__previous_audio_output
            ):
                # Subclass restored the prior output itself (e.g. during error cleanup in start()).
                self._clear_audio_output_binding()
                return
            if (
                previous_tail is _audio_tail(self.__installed_audio_output)
                or previous_audio is self.__installed_audio_output
            ):
                # Subclass replaced its own earlier sink with a newer sink during start().
                self.__installed_audio_output = installed
                return

        self.__bound_output = output
        self.__previous_audio_output = previous_audio
        self.__previous_audio_tail = previous_tail
        self.__installed_audio_output = installed
        self.__audio_output_bound = True

    def _clear_audio_output_binding(self) -> None:
        self.__bound_output = None
        self.__installed_audio_output = None
        self.__previous_audio_output = None
        self.__previous_audio_tail = None
        self.__audio_output_bound = False

    def _restore_audio_output(self) -> None:
        if not self.__audio_output_bound:
            return

        output = self.__bound_output
        installed = self.__installed_audio_output
        previous_audio = self.__previous_audio_output
        previous_tail = self.__previous_audio_tail
        self._clear_audio_output_binding()

        if output is None or installed is None:
            return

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
            else:
                output.audio = None
        finally:
            _audio_output_bind_hook.reset(hook_token)

    def _emit_metrics(self, metrics: AvatarMetrics) -> None:
        assert self._agent_session is not None

        self.emit("metrics_collected", metrics)
        self._agent_session.emit("metrics_collected", MetricsCollectedEvent(metrics=metrics))
