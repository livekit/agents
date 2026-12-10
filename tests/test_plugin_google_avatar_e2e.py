"""End-to-end checks of the Gemini Live avatar against a local LiveKit server.

A fake Gemini Live endpoint streams the avatar the way the real one does: one fragmented
MP4 stream per connection that never stops, idle while the model listens. Every reply and
every `say()` sounds a tone of its own pitch, so a listener in the room can tell what is
audible on which track and when. A setup is the avatar started before or after the
AgentSession, room audio requested or not, and output transcription on or off (off, a reply
is nothing but avatar media).

Every test runs in real time, so by default each one runs on two representative setups,
and the close tests, where all three axes interact, on every routing of the agent's audio.
Set LK_GOOGLE_AVATAR_E2E_FULL=1 to run every test in every setup.

These tests require a running LiveKit server (bootstrapped via the livekit_server fixture).
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import itertools
import logging
import os
import struct
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal

import av
import numpy as np
import pytest
from google.genai import types

from livekit import rtc
from livekit.agents import Agent, AgentSession, FunctionTool, function_tool, room_io
from livekit.agents.voice.speech_handle import SpeechHandle
from livekit.plugins.google.realtime import AvatarSession, RealtimeModel

from .fake_tts import FakeTTS
from .lk_server import livekit_server  # noqa: F401
from .utils.livekit_test import connect_room, make_room_name

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("livekit_server")]

_FPS = 24
_SAMPLE_RATE = 24000
_SAMPLES_PER_FRAME = _SAMPLE_RATE // _FPS
_SIZE = 64
_IDLE_LUMA = 40
_SPEECH_LUMA = 220
_SPEECH_PEAK = 8000

# one pitch per sound, far enough apart to tell apart after Opus
_REPLY_TONES = (600.0, 900.0, 1200.0, 1500.0)
_TTS_TONE = 400.0
_SUPPLIED_TONE = 1800.0

# the room adds jitter buffering on top of the avatar's own queue
_LATENCY = 0.6
_TIMEOUT = 15.0


# -- the fake Gemini Live endpoint --


class _Mp4Stream:
    """Encodes the avatar stream one video frame at a time, cut the way Gemini Live sends
    it: the init segment, then one `moof`/`mdat` pair per fragment."""

    def __init__(self) -> None:
        self._out = io.BytesIO()
        self._container = av.open(
            self._out,
            mode="w",
            format="mp4",
            options={
                "movflags": "frag_keyframe+empty_moov+default_base_moof+frag_every_frame",
                "flush_packets": "1",
            },
        )
        self._video = self._container.add_stream("libx264", rate=_FPS)
        self._video.width = self._video.height = _SIZE
        self._video.pix_fmt = "yuv420p"
        self._video.options = {"tune": "zerolatency", "preset": "ultrafast"}
        self._audio = self._container.add_stream("aac", rate=_SAMPLE_RATE)
        self._audio.layout = "mono"
        self._index = 0
        self._chunk_start = 0
        self._scan = 0
        self._noise = np.random.default_rng(0)

    def frame(self, tone: float | None) -> list[bytes]:
        luma = _SPEECH_LUMA if tone else _IDLE_LUMA + (self._index % 8) * 2
        image = np.full((_SIZE, _SIZE, 3), luma, dtype=np.uint8)
        for packet in self._video.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
            self._container.mux(packet)

        n = np.arange(self._index * _SAMPLES_PER_FRAME, (self._index + 1) * _SAMPLES_PER_FRAME)
        if tone:
            samples = np.sin(2 * np.pi * tone * n / _SAMPLE_RATE) * _SPEECH_PEAK
        else:
            # the idle stream is near-silent, not digital silence
            samples = self._noise.normal(0, 20, n.size)
        audio = av.AudioFrame.from_ndarray(
            samples.astype(np.int16)[None, :], format="s16", layout="mono"
        )
        audio.sample_rate = _SAMPLE_RATE
        audio.pts = int(n[0])
        audio.time_base = Fraction(1, _SAMPLE_RATE)
        for packet in self._audio.encode(audio):
            self._container.mux(packet)
        self._index += 1
        return self._take_chunks()

    def _take_chunks(self) -> list[bytes]:
        data = self._out.getbuffer()
        chunks: list[bytes] = []
        while self._scan + 8 <= len(data):
            size, box = struct.unpack(">I4s", data[self._scan : self._scan + 8])
            if self._scan + size > len(data):
                break
            self._scan += size
            if box in (b"moov", b"mdat"):
                chunks.append(bytes(data[self._chunk_start : self._scan]))
                self._chunk_start = self._scan
        del data
        return chunks


@dataclass
class _Reply:
    tone: float
    seconds: float


@dataclass
class _ServerScript:
    transcription: bool
    reply_seconds: float = 2.0
    # quiet between one reply ending and the next one queued behind it
    gap: float = 0.3
    # gemini holds turn_complete back until it thinks the client played the reply
    turn_complete_delay: float = 0.4
    # how much faster than real time a reply's media is sent
    speedup: int = 1
    # seconds into the first reply at which the model calls a tool. As on Vertex, the
    # sentence goes on after the call, the turn ends after it, and the model answers the
    # tool result in a new turn
    tool_call_at: float | None = None
    tool_name: str = "lookup"


class _FakeLive:
    """Stands in for a genai live session in avatar mode, streaming in real time."""

    def __init__(self, script: _ServerScript, tones: Iterator[float]) -> None:
        self.session_id = "gemini-avatar-e2e"
        self._script = script
        self._tones = tones
        self._out: asyncio.Queue[types.LiveServerMessage | None] = asyncio.Queue()
        self._stream = _Mp4Stream()
        self._queued: deque[_Reply] = deque()
        self._speaking: _Reply | None = None
        self._speech_left = 0
        self._quiet = 0
        self._after_speech: list[tuple[int, Callable[[], None]]] = []
        self._barge_in_left: int | None = None
        self._tool_called = False
        self.tool_responses = 0
        self.log: list[tuple[float, str, float | None]] = []
        self._pump = asyncio.create_task(self._run(), name="fake-gemini-avatar")

    # genai AsyncSession

    async def send_client_content(self, *, turns: object, turn_complete: bool) -> None:
        if turn_complete:
            self._queue_reply()

    async def send_realtime_input(self, **kwargs: object) -> None:
        pass

    async def send_tool_response(self, **kwargs: object) -> None:
        self.tool_responses += 1
        self._queue_reply()

    async def send_context_update(self, **kwargs: object) -> None:
        pass

    async def receive(self) -> AsyncIterator[types.LiveServerMessage]:
        while (msg := await self._out.get()) is not None:
            yield msg

    async def close(self) -> None:
        self._pump.cancel()
        self._out.put_nowait(None)

    # what the model does

    @property
    def speaking(self) -> _Reply | None:
        return self._speaking

    def barge_in(self, *, in_flight: float = 0.1) -> None:
        """The user talks over the reply: the server stops it, then answers the user."""
        self._barge_in_left = round(in_flight * _FPS)

    def _queue_reply(self) -> None:
        self._queued.append(_Reply(tone=next(self._tones), seconds=self._script.reply_seconds))

    def _send(self, **content: object) -> None:
        self._out.put_nowait(
            types.LiveServerMessage(server_content=types.LiveServerContent(**content))
        )

    def _send_media(self, chunks: list[bytes]) -> None:
        for chunk in chunks:
            self._send(
                model_turn=types.Content(
                    parts=[types.Part(inline_data=types.Blob(data=chunk, mime_type="video/mp4"))]
                )
            )

    async def _run(self) -> None:
        start = time.monotonic()
        ticks = 0
        while True:
            frames = self._script.speedup if self._speaking else 1
            for _ in range(frames):
                self._tick()
            ticks += 1
            await asyncio.sleep(max(0.0, start + ticks / _FPS - time.monotonic()))

    def _tick(self) -> None:
        if self._speaking is None and self._queued and self._quiet >= self._script.gap * _FPS:
            self._start_reply(self._queued.popleft())

        reply = self._speaking
        self._send_media(self._stream.frame(reply.tone if reply else None))
        # the encoder emits a fragment a frame late, and AAC lags a little more
        for entry in list(self._after_speech):
            countdown, action = entry
            self._after_speech.remove(entry)
            if countdown <= 0:
                action()
            else:
                self._after_speech.append((countdown - 1, action))

        if reply is None:
            self._quiet += 1
            return
        self._speech_left -= 1
        call_at = self._script.tool_call_at
        spoken = round(reply.seconds * _FPS) - self._speech_left
        if call_at is not None and not self._tool_called and spoken >= call_at * _FPS:
            self._tool_called = True
            self.log.append((time.monotonic(), "tool_call", None))
            call = types.FunctionCall(id="call-1", name=self._script.tool_name, args={})
            self._out.put_nowait(
                types.LiveServerMessage(tool_call=types.LiveServerToolCall(function_calls=[call]))
            )
        if self._barge_in_left is not None:
            self._barge_in_left -= 1
            if self._barge_in_left <= 0:
                self._barge_in_left = None
                self._stop_reply(interrupted=True)
                # the model answers what the user said
                self._queue_reply()
                return
        if self._speech_left <= 0:
            self._stop_reply(interrupted=False)

    def _start_reply(self, reply: _Reply) -> None:
        self._speaking = reply
        self._speech_left = round(reply.seconds * _FPS)
        self.log.append((time.monotonic(), "reply", reply.tone))
        if self._script.transcription:
            self._send(output_transcription=types.Transcription(text=f"tone {reply.tone:.0f}"))

    def _stop_reply(self, *, interrupted: bool) -> None:
        self._speaking = None
        self._quiet = 0
        delay = round(self._script.turn_complete_delay * _FPS)
        if interrupted:
            self.log.append((time.monotonic(), "interrupted", None))
            self._send(interrupted=True)
            self._after_speech.append((2, lambda: self._send(turn_complete=True)))
            return
        self._after_speech.append((2, lambda: self._send(generation_complete=True)))
        self._after_speech.append((2 + delay, lambda: self._send(turn_complete=True)))


# -- what a participant in the room receives --


@dataclass
class _TrackLog:
    samples: list[np.ndarray] = field(default_factory=list)
    times: list[float] = field(default_factory=list)
    luma: list[tuple[float, float]] = field(default_factory=list)
    ended: float | None = None


class _Listener:
    """A participant that subscribes to the agent's tracks and records what plays."""

    def __init__(self, room: rtc.Room) -> None:
        self._room = room
        self.tracks: dict[str, _TrackLog] = defaultdict(_TrackLog)
        self._tasks: dict[str, asyncio.Task[None]] = {}
        room.on("track_subscribed", self._on_track)
        room.on("track_unsubscribed", self._on_track_gone)
        for participant in room.remote_participants.values():
            for publication in participant.track_publications.values():
                if publication.track:
                    self._on_track(publication.track, publication, participant)

    def _on_track(
        self,
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        log = self.tracks[publication.name]
        if isinstance(track, rtc.RemoteAudioTrack):
            self._tasks[track.sid] = asyncio.create_task(self._record_audio(track, log))
        elif isinstance(track, rtc.RemoteVideoTrack):
            self._tasks[track.sid] = asyncio.create_task(self._record_video(track, log))

    def _on_track_gone(
        self,
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        # the receiver of an unpublished track can be reused for the next one, so a stream
        # left open would record another track's media under this name
        self.tracks[publication.name].ended = time.monotonic()
        if task := self._tasks.pop(track.sid, None):
            task.cancel()

    async def _record_audio(self, track: rtc.RemoteAudioTrack, log: _TrackLog) -> None:
        stream = rtc.AudioStream(track, sample_rate=_SAMPLE_RATE, num_channels=1)
        try:
            async for event in stream:
                log.samples.append(np.frombuffer(event.frame.data, dtype=np.int16).copy())
                log.times.append(time.monotonic())
        finally:
            await stream.aclose()

    async def _record_video(self, track: rtc.RemoteVideoTrack, log: _TrackLog) -> None:
        stream = rtc.VideoStream(track)
        try:
            async for event in stream:
                frame = event.frame.convert(rtc.VideoBufferType.I420)
                plane = np.frombuffer(frame.data, dtype=np.uint8)[: frame.width * frame.height]
                log.luma.append((time.monotonic(), float(plane.mean())))
        finally:
            await stream.aclose()

    async def aclose(self) -> None:
        self._room.off("track_subscribed", self._on_track)
        self._room.off("track_unsubscribed", self._on_track_gone)
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def heard(self, tone: float, *, after: float = 0.0, before: float = float("inf")) -> list[str]:
        """The tracks on which `tone` was audible between `after` and `before`."""
        return [
            name
            for name, log in self.tracks.items()
            if any(after <= t < before for t in _tone_times(log, tone))
        ]

    def first_heard(self, tone: float) -> float | None:
        times = [t for log in self.tracks.values() for t in _tone_times(log, tone)]
        return min(times, default=None)

    async def wait_until_heard(self, tone: float, *, after: float = 0.0) -> float:
        deadline = time.monotonic() + _TIMEOUT
        while time.monotonic() < deadline:
            times = [
                t for log in self.tracks.values() for t in _tone_times(log, tone) if t >= after
            ]
            if times:
                return min(times)
            await asyncio.sleep(0.05)
        raise AssertionError(f"{tone:.0f} Hz was never heard (tracks: {sorted(self.tracks)})")

    def video_luma(self, name: str, *, after: float, before: float) -> list[float]:
        return [luma for t, luma in self.tracks[name].luma if after <= t < before]


_WINDOW = 1200  # 50 ms


def _tone_times(log: _TrackLog, tone: float) -> list[float]:
    """End times of the 50 ms windows where `tone` dominates the track."""
    if not log.samples:
        return []
    samples = np.concatenate(log.samples).astype(np.float64)
    ends = np.cumsum([s.size for s in log.samples])
    times = np.array(log.times)
    hits: list[float] = []
    bin_index = round(tone * _WINDOW / _SAMPLE_RATE)
    window = np.hanning(_WINDOW)
    for end in range(_WINDOW, samples.size + 1, _WINDOW):
        chunk = samples[end - _WINDOW : end]
        if np.abs(chunk).max() < 1000:
            continue
        spectrum = np.abs(np.fft.rfft(chunk * window))
        peak = spectrum[bin_index - 1 : bin_index + 2].max()
        # the tone must dominate: a tone cut off mid-window leaks into its neighbours. Most
        # of the window's energy must also lie near it, since a click where audio starts out
        # of silence spreads evenly over every bin, the tone's among them
        energy = spectrum**2
        near = energy[bin_index - 3 : bin_index + 4].sum()
        if peak >= 0.8 * spectrum.max() and near >= 0.3 * energy.sum():
            index = min(int(np.searchsorted(ends, end)), times.size - 1)
            hits.append(float(times[index]))
    return hits


# -- the agent --

_Order = Literal["avatar_first", "session_first"]
# room audio left at its default (on), asked for in another format than the avatar's
# (48 kHz stereo), or turned off
_RoomAudio = Literal["default_room_audio", "mono_48k_room_audio", "no_room_audio"]


@dataclass(frozen=True)
class _Setup:
    order: _Order
    room_audio: _RoomAudio
    transcription: bool

    def __str__(self) -> str:
        return "-".join(
            (self.order, self.room_audio, "transcript" if self.transcription else "media_only")
        )

    def room_options(self) -> room_io.RoomOptions:
        if self.room_audio == "default_room_audio":
            return room_io.RoomOptions(audio_input=False)
        if self.room_audio == "mono_48k_room_audio":
            audio = room_io.AudioOutputOptions(sample_rate=48000, num_channels=1)
            return room_io.RoomOptions(audio_input=False, audio_output=audio)
        return room_io.RoomOptions(audio_input=False, audio_output=False)


_ORDERS: tuple[_Order, ...] = ("avatar_first", "session_first")
_ROOM_AUDIO: tuple[_RoomAudio, ...] = (
    "default_room_audio",
    "mono_48k_room_audio",
    "no_room_audio",
)
_SETUPS = [
    _Setup(order, room_audio, transcription)
    for order, room_audio, transcription in itertools.product(_ORDERS, _ROOM_AUDIO, (True, False))
]


def _tone_audio(tone: float, seconds: float, *, sample_rate: int, channels: int) -> bytes:
    n = np.arange(round(seconds * sample_rate))
    mono = (np.sin(2 * np.pi * tone * n / sample_rate) * _SPEECH_PEAK).astype(np.int16)
    return np.repeat(mono, channels).tobytes()


@dataclass
class _Harness:
    setup: _Setup
    session: AgentSession
    avatar: AvatarSession
    live: _FakeLive
    listener: _Listener
    errors: list[logging.LogRecord]
    # with greet=True: the say() made as the session starts, and every frame kind pushed to
    # the avatar's synchronizer from the first
    greeting: SpeechHandle | None = None
    pushed: list[str] = field(default_factory=list)

    async def reply(self) -> SpeechHandle:
        # a reply that never opens a generation times out with an error log
        return self.session.generate_reply()

    def say(self, *, supplied: bool = False, seconds: float = 2.0) -> SpeechHandle:
        if not supplied:
            return self.session.say("scripted line")

        async def _frames() -> AsyncIterator[rtc.AudioFrame]:
            # stereo 48 kHz, unlike the avatar's own audio
            data = _tone_audio(_SUPPLIED_TONE, seconds, sample_rate=48000, channels=2)
            step = 480 * 2 * 2
            for offset in range(0, len(data), step):
                chunk = data[offset : offset + step]
                yield rtc.AudioFrame(chunk, 48000, 2, len(chunk) // 4)

        return self.session.say("supplied line", audio=_frames())

    def expected_after_close(self) -> str | None:
        """The track that plays replies once the avatar is gone, if any.

        Only a session started before the avatar has room audio to go back to. Started
        after it, the session found the avatar in place and published none.
        """
        if self.setup.order == "avatar_first" or self.setup.room_audio == "no_room_audio":
            return None
        return "roomio_audio"


_CHECKED_LOGGERS = ("livekit.agents", "livekit.plugins")


class _ErrorLog(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.ERROR)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@contextlib.asynccontextmanager
async def _agent(
    setup: _Setup,
    monkeypatch: pytest.MonkeyPatch,
    *,
    greet: bool = False,
    tools: list[FunctionTool] | None = None,
    **script: object,
) -> AsyncIterator[_Harness]:
    from google.genai.live import AsyncLive

    lives: list[_FakeLive] = []
    tones = iter(_REPLY_TONES * 4)
    server_script = _ServerScript(transcription=setup.transcription, **script)  # type: ignore[arg-type]

    @contextlib.asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_FakeLive]:
        live = _FakeLive(server_script, tones)
        lives.append(live)
        try:
            yield live
        finally:
            await live.close()

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(AsyncLive, "connect", _connect)

    # the agents and plugin loggers; the rtc engine logs its own teardown races
    errors = _ErrorLog()
    for name in _CHECKED_LOGGERS:
        logging.getLogger(name).addHandler(errors)

    room_name = make_room_name("gemini-avatar")
    async with (
        connect_room("agent", room_name, agent=True) as agent_room,
        connect_room("user", room_name) as user_room,
    ):
        listener = _Listener(user_room)
        model = RealtimeModel(
            model="gemini-3.8-live",
            avatar_config=types.AvatarConfig(avatar_name="Kira"),
            output_audio_transcription=types.AudioTranscriptionConfig()
            if setup.transcription
            else None,
        )
        tts = FakeTTS(
            fake_audio_duration=2.0,
            fake_audio_data=_tone_audio(_TTS_TONE, 2.0, sample_rate=16000, channels=1),
            sample_rate=16000,
        )
        session: AgentSession[None] = AgentSession(llm=model, tts=tts)
        room_options = setup.room_options()
        avatar = AvatarSession(model)
        if setup.order == "avatar_first":
            await avatar.start(session, room=agent_room)
            await session.start(
                Agent(instructions="test", tools=tools or []),
                room=agent_room,
                room_options=room_options,
            )
        else:
            await session.start(
                Agent(instructions="test", tools=tools or []),
                room=agent_room,
                room_options=room_options,
            )
            await avatar.start(session, room=agent_room)

        while not lives:
            await asyncio.sleep(0.01)
        harness = _Harness(setup, session, avatar, lives[0], listener, errors.records)
        if greet:
            publish = avatar._publish_tracks

            async def _publish_and_count(room: rtc.Room, width: int, height: int) -> None:
                await publish(room, width, height)
                sync = avatar._av_sync
                assert sync is not None
                push = sync.push

                async def _counting_push(frame: rtc.VideoFrame | rtc.AudioFrame) -> None:
                    harness.pushed.append("video" if isinstance(frame, rtc.VideoFrame) else "audio")
                    await push(frame)

                monkeypatch.setattr(sync, "push", _counting_push)

            monkeypatch.setattr(avatar, "_publish_tracks", _publish_and_count)
            # like a greeting in on_enter, before the stream has started
            harness.greeting = harness.say()
        try:
            # the avatar is published once the stream's first video frame decodes
            deadline = time.monotonic() + _TIMEOUT
            while not listener.tracks["avatar_video"].luma:
                assert time.monotonic() < deadline, "the avatar video never arrived"
                await asyncio.sleep(0.05)
            yield harness
        finally:
            await asyncio.wait_for(avatar.aclose(), _TIMEOUT)
            await asyncio.wait_for(session.aclose(), _TIMEOUT)
            await listener.aclose()
            for name in _CHECKED_LOGGERS:
                logging.getLogger(name).removeHandler(errors)

    assert not errors.records, [r.getMessage() for r in errors.records]


async def _finished(handle: SpeechHandle) -> None:
    await asyncio.wait_for(handle.wait_for_playout(), _TIMEOUT)


# -- the matrix --

_FULL = os.environ.get("LK_GOOGLE_AVATAR_E2E_FULL") == "1"
# one setup of each start order, which between them cover both room audio routes on close
# and both kinds of reply
_AVATAR_FIRST = _Setup("avatar_first", "default_room_audio", True)
_SESSION_FIRST = _Setup("session_first", "default_room_audio", False)
_REPRESENTATIVE = [_AVATAR_FIRST, _SESSION_FIRST]
# every route the agent's audio can take after the avatar closes
_ROUTES = [setup for setup in _SETUPS if setup.transcription]
_SPEEDUPS = {1: "realtime", 4: "burst"}


def _matrix(
    argnames: str,
    full: Iterable[object],
    quick: Iterable[object],
    labels: dict[object, str] | None = None,
) -> pytest.MarkDecorator:
    """Parametrize over `quick`, or over `full` with LK_GOOGLE_AVATAR_E2E_FULL=1."""

    def _id(value: object) -> str | None:
        return str(value) if isinstance(value, _Setup) else (labels or {}).get(value)

    return pytest.mark.parametrize(argnames, list(full if _FULL else quick), ids=_id)


def _with(values: Iterable[object]) -> list[tuple[_Setup, object]]:
    return list(itertools.product(_SETUPS, values))


@_matrix(
    "setup,speedup",
    _with(_SPEEDUPS),
    [(_AVATAR_FIRST, 1), (_SESSION_FIRST, 4)],
    _SPEEDUPS,
)
async def test_reply_plays_on_the_avatar_track(
    setup: _Setup, speedup: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _agent(setup, monkeypatch, speedup=speedup) as h:
        await asyncio.sleep(1.0)
        idle_until = time.monotonic()
        handle = await h.reply()
        tone = _REPLY_TONES[0]
        heard_at = await h.listener.wait_until_heard(tone)
        await _finished(handle)
        await asyncio.sleep(_LATENCY)

        assert not handle.interrupted
        assert not any(h.listener.heard(t, before=idle_until) for t in _REPLY_TONES)
        assert h.listener.heard(tone) == ["avatar_audio"]
        # the avatar mouths the words it speaks, and listens otherwise
        speaking = h.listener.video_luma("avatar_video", after=heard_at, before=heard_at + 1.0)
        assert max(speaking) > 150
        idle = h.listener.video_luma("avatar_video", after=0, before=idle_until)
        assert idle and max(idle) < 100

        if setup.transcription:
            messages = [item for item in h.session.history.items if item.type == "message"]
            assert any(f"tone {tone:.0f}" in (m.text_content or "") for m in messages)


@_matrix("setup", _SETUPS, _REPRESENTATIVE)
async def test_say_at_the_start_keeps_the_video_moving(
    setup: _Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A greeting said as the avatar appears plays over the decoder's start backlog, and
    the avatar keeps moving through it instead of freezing on one frame."""
    async with _agent(setup, monkeypatch, greet=True) as h:
        assert h.greeting is not None
        await h.listener.wait_until_heard(_TTS_TONE)
        await _finished(h.greeting)
        deadline = time.monotonic() + _TIMEOUT
        while h.avatar._local_audio:
            assert time.monotonic() < deadline, "the greeting never finished playing"
            await asyncio.sleep(0.05)
        # what reaches the synchronizer: the subscriber's own frame rate is adaptive
        video, audio = h.pushed.count("video"), h.pushed.count("audio")

        assert video >= audio * 0.8, f"{video} video and {audio} audio frames by the greeting's end"


@_matrix(
    "setup,supplied",
    _with([False, True]),
    [(_AVATAR_FIRST, False), (_SESSION_FIRST, True)],
    {False: "tts", True: "supplied_audio"},
)
async def test_say_plays_with_the_avatar(
    setup: _Setup, supplied: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    tone = _SUPPLIED_TONE if supplied else _TTS_TONE
    async with _agent(setup, monkeypatch) as h:
        handle = h.say(supplied=supplied)
        await h.listener.wait_until_heard(tone)
        await _finished(handle)
        await asyncio.sleep(_LATENCY)

        assert not handle.interrupted
        assert h.listener.heard(tone) == ["avatar_audio"]


@_matrix(
    "setup,speedup",
    _with(_SPEEDUPS),
    [(_AVATAR_FIRST, 1), (_SESSION_FIRST, 4)],
    _SPEEDUPS,
)
async def test_interrupted_reply_goes_quiet_and_a_replacement_plays(
    setup: _Setup, speedup: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = _REPLY_TONES[:2]
    async with _agent(setup, monkeypatch, speedup=speedup, reply_seconds=3.0) as h:
        handle = await h.reply()
        await h.listener.wait_until_heard(first)
        await asyncio.sleep(0.3)
        cut_at = time.monotonic()
        # the server is not told: Gemini keeps rendering the first reply to its end
        h.session.interrupt()
        replacement = await h.reply()
        await _finished(handle)
        heard_at = await h.listener.wait_until_heard(second, after=cut_at)
        await _finished(replacement)
        await asyncio.sleep(_LATENCY)

        assert handle.interrupted
        assert not replacement.interrupted
        late = [
            round(t - cut_at, 2)
            for log in h.listener.tracks.values()
            for t in _tone_times(log, first)
            if t >= cut_at
        ]
        assert not h.listener.heard(first, after=cut_at + _LATENCY), f"first after cut: {late}"
        assert h.listener.heard(second) == ["avatar_audio"]
        # nobody hears the rest of the first reply, so the avatar does not mouth it
        # the replacement's first frames reach the room a little before its tone is detected
        cut_off = h.listener.video_luma(
            "avatar_video", after=cut_at + _LATENCY, before=heard_at - 0.25
        )
        timeline = [
            (round(t - heard_at, 2), round(luma))
            for t, luma in h.listener.tracks["avatar_video"].luma
            if cut_at - 0.5 <= t < heard_at + 0.3
        ]
        # in a burst, the replacement can follow the cut before the latency has passed
        assert not cut_off or max(cut_off) < 100, f"cut at {cut_at - heard_at:.2f}: {timeline}"


@_matrix(
    "setup,supplied",
    _with([False, True]),
    [(_AVATAR_FIRST, False), (_SESSION_FIRST, True)],
    {False: "tts", True: "supplied_audio"},
)
async def test_say_after_an_interrupted_reply_keeps_the_reply_quiet(
    setup: _Setup, supplied: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server renders an interrupted reply to its end. Scripted speech that follows is
    mixed into the avatar's audio, and must not bring the rest of that reply back."""
    first = _REPLY_TONES[0]
    tone = _SUPPLIED_TONE if supplied else _TTS_TONE
    async with _agent(setup, monkeypatch, reply_seconds=6.0) as h:
        handle = await h.reply()
        await h.listener.wait_until_heard(first)
        await asyncio.sleep(0.3)
        cut_at = time.monotonic()
        h.session.interrupt()
        await _finished(handle)
        line = h.say(supplied=supplied)
        await h.listener.wait_until_heard(tone, after=cut_at)
        await _finished(line)
        await asyncio.sleep(_LATENCY)

        assert handle.interrupted
        assert not line.interrupted
        late = [
            round(t - cut_at, 2)
            for log in h.listener.tracks.values()
            for t in _tone_times(log, first)
            if t >= cut_at
        ]
        assert not h.listener.heard(first, after=cut_at + _LATENCY), f"first after cut: {late}"
        assert h.listener.heard(tone) == ["avatar_audio"]


@_matrix("setup", _SETUPS, _REPRESENTATIVE)
async def test_user_barge_in_silences_the_reply_and_the_answer_plays(
    setup: _Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = _REPLY_TONES[:2]
    async with _agent(setup, monkeypatch, reply_seconds=3.0) as h:
        handle = await h.reply()
        await h.listener.wait_until_heard(first)
        h.live.barge_in()
        while h.live.speaking:
            await asyncio.sleep(0.01)
        stopped_at = time.monotonic()
        await _finished(handle)
        await h.listener.wait_until_heard(second, after=stopped_at)
        await asyncio.sleep(2.5)

        assert handle.interrupted
        late = [
            round(t - stopped_at, 2)
            for log in h.listener.tracks.values()
            for t in _tone_times(log, first)
            if t >= stopped_at
        ]
        assert not h.listener.heard(first, after=stopped_at + _LATENCY), (
            f"first after the barge-in at {stopped_at:.3f}: {late} {[round(t, 3) for log in h.listener.tracks.values() for t in _tone_times(log, first) if t >= stopped_at]}"
        )
        assert h.listener.heard(second) == ["avatar_audio"]


@_matrix("setup", _SETUPS, _REPRESENTATIVE)
async def test_a_tool_called_mid_sentence_runs_and_its_answer_plays(
    setup: _Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Vertex a tool call arrives while the sentence announcing it is still being
    delivered. That speech must not read as a new reply, which would interrupt the speech
    running the tool and cancel it."""
    finished: list[str] = []

    @function_tool
    async def lookup() -> str:
        """Look up the weather."""
        await asyncio.sleep(0.5)
        finished.append("lookup")
        return "18 degrees"

    first, answer = _REPLY_TONES[:2]
    # the call 1 s into a 3 s sentence leaves 2 s of it to deliver, as in a Vertex capture;
    # the answer starts 1 s after the turn ends
    async with _agent(
        setup, monkeypatch, tools=[lookup], reply_seconds=3.0, tool_call_at=1.0, gap=1.0
    ) as h:
        handle = await h.reply()
        await h.listener.wait_until_heard(first)
        await _finished(handle)
        heard_at = await h.listener.wait_until_heard(answer)
        await asyncio.sleep(_LATENCY)

        assert not handle.interrupted
        assert finished == ["lookup"]
        assert h.live.tool_responses == 1
        # the whole sentence plays, and the answer after it
        called_at = next(t for t, kind, _ in h.live.log if kind == "tool_call")
        assert h.listener.heard(first, after=called_at + 1.5) == ["avatar_audio"]
        assert h.listener.heard(answer) == ["avatar_audio"]
        assert heard_at > called_at + 2.0


@_matrix("setup", _SETUPS, _ROUTES)
async def test_a_tool_closing_the_avatar_cuts_off_its_sentence(
    setup: _Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tool that closes the avatar runs while the sentence announcing it is still being
    delivered. The rest of that sentence is cut off with the avatar, on every track, and the
    answer to the tool plays on the room audio the session had before the avatar."""
    closed: list[float] = []
    harness: list[_Harness] = []

    @function_tool
    async def switch_modes() -> str:
        """Switch to audio only."""
        closed.append(time.monotonic())
        await asyncio.wait_for(harness[0].avatar.aclose(), _TIMEOUT)
        return "switched"

    first, answer = _REPLY_TONES[:2]
    async with _agent(
        setup,
        monkeypatch,
        tools=[switch_modes],
        reply_seconds=3.0,
        tool_call_at=1.0,
        tool_name="switch_modes",
        gap=1.0,
    ) as h:
        harness.append(h)
        handle = await h.reply()
        await _finished(handle)
        await asyncio.sleep(_LATENCY)
        expected = h.expected_after_close()
        if expected:
            await h.listener.wait_until_heard(answer)
        await asyncio.sleep(1.0)

        assert closed
        late = {
            name: [round(t - closed[0], 2) for t in _tone_times(log, first) if t >= closed[0]]
            for name, log in h.listener.tracks.items()
        }
        assert not h.listener.heard(first, after=closed[0] + _LATENCY), late
        assert h.live.tool_responses == 1
        assert h.listener.heard(answer) == ([expected] if expected else [])


@_matrix("setup", _SETUPS, _REPRESENTATIVE)
async def test_muted_output_silences_replies_and_scripted_speech(
    setup: _Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Turning the session's audio output off silences the avatar at once: the reply in
    progress, replies and say() while it is off, and say() muted part way through. (Speech
    started while the output is off has no audio output, so turning it back on does not
    resume that speech; the next one plays.)"""
    first, second, third = _REPLY_TONES[:3]
    async with _agent(setup, monkeypatch, reply_seconds=3.0) as h:
        handle = await h.reply()
        await h.listener.wait_until_heard(first)
        muted_at = time.monotonic()
        h.session.output.set_audio_enabled(False)
        await _finished(handle)
        assert not h.listener.heard(first, after=muted_at + _LATENCY)

        muted_reply = await h.reply()
        await _finished(muted_reply)
        await _finished(h.say())
        await asyncio.sleep(_LATENCY)
        assert not h.listener.heard(second)
        assert not h.listener.heard(_TTS_TONE)

        h.session.output.set_audio_enabled(True)
        spoken = h.say()
        await h.listener.wait_until_heard(_TTS_TONE)
        muted_again_at = time.monotonic()
        h.session.output.set_audio_enabled(False)
        await _finished(spoken)
        await asyncio.sleep(_LATENCY)
        assert not h.listener.heard(_TTS_TONE, after=muted_again_at + _LATENCY)

        h.session.output.set_audio_enabled(True)
        unmuted = await h.reply()
        await h.listener.wait_until_heard(third)
        await _finished(unmuted)
        assert h.listener.heard(third) == ["avatar_audio"]


@_matrix(
    "setup,when",
    _with(["idle", "mid_reply"]),
    [(setup, "idle") for setup in _REPRESENTATIVE] + [(setup, "mid_reply") for setup in _ROUTES],
    {"idle": "idle", "mid_reply": "mid_reply"},
)
async def test_replies_after_the_avatar_closes(
    setup: _Setup, when: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing the avatar hands the agent's speech back: its next reply plays on the room
    audio the session had before the avatar, and nowhere without one. A reply the avatar is
    playing ends there, as interrupted, and none of its rest is heard anywhere."""
    first, second = _REPLY_TONES[:2]
    async with _agent(setup, monkeypatch, reply_seconds=3.0) as h:
        handle: SpeechHandle | None = None
        if when == "mid_reply":
            handle = await h.reply()
            await h.listener.wait_until_heard(first)
        closed_at = time.monotonic()
        await asyncio.wait_for(h.avatar.aclose(), _TIMEOUT)
        if handle:
            await _finished(handle)

        after = await h.reply()
        await _finished(after)
        await asyncio.sleep(1.0)

        expected = h.expected_after_close()
        tone = second if handle else first
        heard_on = h.listener.heard(tone, after=closed_at)
        timeline = {
            name: [round(t - closed_at, 2) for t in _tone_times(log, tone) if t >= closed_at]
            for name, log in h.listener.tracks.items()
        }
        assert heard_on == ([expected] if expected else []), (
            f"{tone:.0f} Hz after close: {timeline}"
        )
        assert not after.interrupted
        if handle:
            assert handle.interrupted
            # the reply was cut off with the avatar, so none of its rest plays on the room
            late = {
                name: [
                    round(t - closed_at, 2)
                    for t in _tone_times(log, first)
                    if t >= closed_at + _LATENCY
                ]
                for name, log in h.listener.tracks.items()
            }
            assert not h.listener.heard(first, after=closed_at + _LATENCY), late
        # the avatar's tracks are gone
        published = {
            p.name
            for participant in h.listener._room.remote_participants.values()
            for p in participant.track_publications.values()
        }
        assert not published & {"avatar_audio", "avatar_video"}


@_matrix(
    "setup,interruptible",
    _with([False, True]),
    [(setup, False) for setup in _ROUTES] + [(setup, True) for setup in _REPRESENTATIVE],
    {False: "protected", True: "interruptible"},
)
async def test_queued_speech_plays_after_the_avatar_closes_mid_reply(
    setup: _Setup, interruptible: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing the avatar ends only the reply it is playing. An announcement queued behind
    that reply still plays in full, on the room audio the session had before the avatar
    (nowhere without one), and never on the closing avatar."""
    first = _REPLY_TONES[0]
    async with _agent(setup, monkeypatch, reply_seconds=3.0) as h:
        handle = await h.reply()
        await h.listener.wait_until_heard(first)
        announcement = h.session.say("scripted line", allow_interruptions=interruptible)
        await asyncio.sleep(0.2)
        assert not announcement.done()
        closed_at = time.monotonic()
        await asyncio.wait_for(h.avatar.aclose(), _TIMEOUT)
        await _finished(handle)
        await _finished(announcement)
        await asyncio.sleep(1.0)

        assert handle.interrupted
        assert not announcement.interrupted
        expected = h.expected_after_close()
        timeline = {
            name: [round(t - closed_at, 2) for t in _tone_times(log, _TTS_TONE)]
            for name, log in h.listener.tracks.items()
        }
        assert h.listener.heard(_TTS_TONE) == ([expected] if expected else []), (
            f"announcement: {timeline}"
        )
        assert not h.listener.heard(first, after=closed_at + _LATENCY)


@_matrix("setup", _SETUPS, _REPRESENTATIVE)
async def test_session_closes_with_the_avatar_open(
    setup: _Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _agent(setup, monkeypatch) as h:
        handle = await h.reply()
        await h.listener.wait_until_heard(_REPLY_TONES[0])
        await asyncio.wait_for(h.session.aclose(), _TIMEOUT)
        await _finished(handle)
