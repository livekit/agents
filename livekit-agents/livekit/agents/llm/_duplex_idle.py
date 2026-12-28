"""Pause a duplex provider between connections. Its own sender owns live input."""

from __future__ import annotations

import asyncio
import math
from collections import deque
from collections.abc import Callable
from typing import TypeVar

from livekit import rtc

from ..log import logger
from ..utils.aio import Chan
from .duplex import DuplexSession

_T = TypeVar("_T")
_MAX_INPUT = 4.0
_PRE_ROLL = 0.25


class _DuplexIdle:
    def __init__(
        self, session: DuplexSession, *, pause_after_inactivity: float, busy: Callable[[], bool]
    ) -> None:
        self._session = session
        self._delay = pause_after_inactivity
        self._busy = busy
        self._loop = asyncio.get_running_loop()
        self._timer: asyncio.TimerHandle | None = None
        self._vad_available = self._speaking = self._muted = False
        self.requested = asyncio.Event()
        self._wake = asyncio.Event()
        self.parked = self._connected = False
        self._frames: deque[tuple[float, rtc.AudioFrame]] = deque()
        self._duration = 0.0
        self._sent = 0
        self._commit: int | None = None
        self._reply: Callable[[], None] | None = None
        self._reply_at = 0
        self.last_input: object | None = None
        self._committed_input: object | None = None

    @property
    def accepting_audio(self) -> bool:
        # Startup and network outages keep the provider's normal audio path.
        return not (self.requested.is_set() or self.parked)

    def activity(self) -> None:
        if self._timer:
            self._timer.cancel()
        if self._connected and self._vad_available and (self._muted or not self._speaking):
            self._timer = self._loop.call_later(self._delay, self._pause)

    def _pause(self, deadline: float | None = None) -> None:
        if self._busy():
            self.activity()
            return
        if deadline is None:
            self._session._flush_input()
            deadline = self._loop.time() + _MAX_INPUT
        if (
            self.last_input is not None or not self._session._input_drained
        ) and self._loop.time() < deadline:
            self._timer = self._loop.call_later(0.05, self._pause, deadline)
            return
        self._connected = False
        self.requested.set()

    def set_vad_available(self, available: bool) -> None:
        self._vad_available = available
        self._speaking = False
        if not available:
            logger.warning("local VAD unavailable, keeping the duplex transport connected")
            self.wake()
        self.activity()

    def speech(self, speaking: bool, *, speech_duration: float = 0.0) -> None:
        self._speaking = speaking
        if speaking and not self._muted:
            self.wake(speech_duration=speech_duration)
        else:
            self.activity()

    def wake(self, *, speech_duration: float = 0.0, keep_input: bool = False) -> None:
        if self.accepting_audio:
            self._forget_sent()
        elif not self._wake.is_set():
            # Only the speech prefix expires. Once selected, audio is bounded by duration.
            if keep_input or not self._vad_available:
                self._forget_sent()
                self._trim(max_age=_MAX_INPUT)
            else:
                self._trim(
                    _PRE_ROLL + speech_duration, _MAX_INPUT if speech_duration else _PRE_ROLL
                )
            self._wake.set()
        self.activity()

    async def wait_for_wake(self, *, after: float) -> None:
        await asyncio.sleep(after)
        await self._wake.wait()

    async def wait_for_resume(self) -> bool:
        if self._session._closing:
            return False
        self.parked = True
        await self._wake.wait()
        self.requested.clear()
        return not self._session._closing

    def disconnected(self) -> None:
        if self.accepting_audio:
            self._forget_sent()
        self._connected = False
        self.activity()

    def connected(self) -> None:
        if self._session._closing:
            return
        self._connected = True
        self.parked = False
        self._wake.clear()
        self._sent = 0
        # A later commit must not move an earlier reply past the next turn.
        while self._frames or self._commit is not None:
            if self._commit == 0 or (self._reply is not None and self._reply_at == 0):
                reply, self._reply = self._reply, None
                if self._commit == 0:
                    self._commit = None
                self._commit_input(reply)
            else:
                self._session.push_audio(self._pop())
        self.activity()

    def commit_audio(self, reply: Callable[[], None] | None = None) -> None:
        if reply is None:
            # A late speech event can have already selected audio from the old socket.
            self._forget_sent()
            if not self.accepting_audio and not self._frames:
                return
        self.wake(keep_input=reply is None)
        if self.accepting_audio:
            self._commit_input(reply)
        else:
            self._commit = len(self._frames)
            if reply is not None:
                self._reply = reply
                self._reply_at = self._commit

    def _commit_input(self, reply: Callable[[], None] | None) -> None:
        self._session._flush_input()
        self._committed_input = self.last_input
        if reply:
            reply()

    def input_done(self, msg: object) -> None:
        if msg is self.last_input:
            self.last_input = None
        if msg is self._committed_input:
            self._committed_input = None

    def reset_input(self) -> None:
        self.last_input = self._committed_input = None

    def clear_queued_audio(self, queue: Chan[_T], is_audio: Callable[[_T], bool]) -> list[_T]:
        if queue.closed:
            return []
        # A clear discards only the next turn. Mute also discards committed input.
        if self._muted:
            self._committed_input = None
        self.last_input = self._committed_input
        queued = [queue.recv_nowait() for _ in range(queue.qsize())]
        end = next((i for i, msg in enumerate(queued) if msg is self._committed_input), -1)
        dropped = []
        for i, msg in enumerate(queued):
            if i > end and is_audio(msg):
                dropped.append(msg)
            else:
                queue.send_nowait(msg)
        return dropped

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if self._session._closing or not frame.samples_per_channel:
            return
        live = self.accepting_audio
        if not self._muted and (
            not live or (self._connected and self._vad_available and not self._speaking)
        ):
            # Keep recent live input too. The detector can report onset after a pause.
            self._frames.append((self._loop.time(), frame))
            self._duration += frame.duration
            if live:
                self._sent += 1
            self._trim()
        if live:
            self._session.push_audio(frame)

    def _pop(self) -> rtc.AudioFrame:
        _, frame = self._frames.popleft()
        self._duration -= frame.duration
        if self._sent:
            self._sent -= 1
        if self._commit:
            self._commit -= 1
        if self._reply_at:
            self._reply_at -= 1
        return frame

    def _forget_sent(self) -> None:
        while self._sent:
            self._pop()

    def _trim(self, limit: float = _MAX_INPUT, max_age: float = math.inf) -> None:
        cutoff = self._loop.time() - max_age
        while self._frames:
            start, frame = self._frames[0]
            excess = round((self._duration - min(limit, _MAX_INPUT)) * frame.sample_rate)
            if start < cutoff or excess >= frame.samples_per_channel:
                self._pop()
                continue
            if excess > 0:
                self._frames[0] = (
                    start,
                    rtc.AudioFrame(
                        frame.data[excess * frame.num_channels :].tobytes(),
                        frame.sample_rate,
                        frame.num_channels,
                        frame.samples_per_channel - excess,
                    ),
                )
                self._duration -= excess / frame.sample_rate
            break

    def set_muted(self, muted: bool) -> None:
        self._muted = muted
        if muted:
            self.clear_audio()
            self.activity()
        elif self._speaking:
            self.wake()

    def clear_audio(self) -> None:
        if self._commit is not None and not self._muted:
            while len(self._frames) > self._commit:
                self._duration -= self._frames.pop()[1].duration
            return
        self._frames.clear()
        self._sent = 0
        self._duration = 0.0
        self._commit = 0 if self._reply else None
        self._reply_at = 0
        self._session._clear_idle_audio()

    def close(self) -> None:
        if self._timer:
            self._timer.cancel()
        self._connected = False
        if self.parked:
            self._wake.set()
        self.parked = False
        self._commit = self._reply = None
        self.reset_input()
        self._sent = 0
        self._duration = 0.0
        self._frames.clear()
