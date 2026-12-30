"""End-to-end over the real QueueAudioOutput, without a room.

The claim this plugin exists to make is that multi-turn conversations complete:
Ojin never emits a segment marker of its own, and the agent session blocks on
``wait_for_playout()`` after every utterance, so a missing marker wedges the
conversation permanently. Everything else is detail.

``AvatarRunner`` needs an ``rtc.Room`` only to publish tracks; the part that
matters here is its ~15-line marker branch, reproduced faithfully below so the
claim is covered by a regression test rather than by a manual check.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest
from ojin.stv import FrameType, STVAudioFrame, STVEvent, STVVideoFrame

from livekit import rtc
from livekit.agents.voice.avatar import AudioReceiver, AudioSegmentEnd, QueueAudioOutput
from livekit.agents.voice.io import AgentOutput, AudioOutput, AudioOutputCapabilities
from livekit.plugins.ojin.avatar import (
    AvatarSession,
    OjinVideoGenerator,
    _FrameSink,
    _RunnerOutput,
)


def make_tick(*, silent: bool = False, frame_type: int = FrameType.SPEECH) -> tuple[Any, Any]:
    """One server tick in the SDK's order: a video frame, then 40 ms of audio."""
    video = STVVideoFrame(
        rgb=bytes(1024 * 1024 * 3),
        source_bytes=b"\xff\xd8jpeg",
        width=1024,
        height=1024,
        frame_type=frame_type,
        pts=0,
    )
    samples = 24000 * 40 // 1000
    pcm = bytes(samples * 2) if silent else b"\x11\x22" * samples
    return video, STVAudioFrame(pcm=pcm, sample_rate=24000, num_channels=1, pts=0)


class FakeSTVClient:
    """Records what the plugin sends; its sink is driven by hand from tests."""

    def __init__(self, output: Any) -> None:
        self.output = output
        self.sent: list[tuple[bytes, int, int]] = []
        self._listeners: dict[STVEvent, list[Callable[..., Any]]] = {}

    async def start_turn(self) -> None:
        pass

    async def send_tts_audio(self, pcm: bytes, sample_rate: int, num_channels: int) -> None:
        self.sent.append((pcm, sample_rate, num_channels))

    async def interrupt(self) -> bool:
        return True

    def add_listener(self, event: STVEvent, cb: Callable[..., Any]) -> None:
        self._listeners.setdefault(event, []).append(cb)

    async def emit_stopped_speaking(self) -> None:
        for cb in self._listeners.get(STVEvent.BOT_STOPPED_SPEAKING, []):
            cb()

    async def push_tick(self, *, silent: bool = False, frame_type: int = FrameType.SPEECH) -> None:
        video, audio = make_tick(silent=silent, frame_type=frame_type)
        await self.output.write_video(video)
        await self.output.write_audio(audio)


# Hermetic: driven by a fake Ojin client, no network and no credentials.
pytestmark = pytest.mark.unit


class RunnerHarness:
    """Mirrors AvatarRunner's two loops and its playback-finished protocol."""

    def __init__(self) -> None:
        self.sink = _FrameSink()
        self.client = FakeSTVClient(self.sink)
        self.generator = OjinVideoGenerator(self.client, self.sink)
        self.audio_output = QueueAudioOutput(sample_rate=24000, wait_playback_start=True)

        # The same wiring AvatarSession installs: the stop edge is what closes an
        # output segment.
        self.client.add_listener(STVEvent.BOT_STOPPED_SPEAKING, self.sink.on_bot_stopped_speaking)

        receiver: AudioReceiver = self.audio_output
        receiver.on("clear_buffer", self._on_clear_buffer)

        self._playback_position = 0.0
        self._audio_playing = False
        self._tasks: list[asyncio.Task[None]] = []
        self.markers_seen = 0  # segment completions the plugin handed the runner

    async def start(self) -> None:
        self._tasks = [
            asyncio.create_task(self._read_audio()),
            asyncio.create_task(self._forward()),
        ]

    async def aclose(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _read_audio(self) -> None:
        # AvatarRunner._read_audio
        async for frame in self.audio_output:
            if isinstance(frame, rtc.AudioFrame):
                self._audio_playing = True
            await self.generator.push_audio(frame)

    async def _forward(self) -> None:
        # AvatarRunner._forward_video, minus the track publishing
        async for frame in self.generator:
            if isinstance(frame, AudioSegmentEnd):
                self.markers_seen += 1
                if self._audio_playing:
                    self.audio_output.notify_playback_finished(
                        playback_position=self._playback_position, interrupted=False
                    )
                    self._audio_playing = False
                    self._playback_position = 0.0
                continue

            if isinstance(frame, rtc.AudioFrame):
                if self._playback_position == 0.0 and frame.duration > 0.0:
                    self.audio_output.notify_playback_started()
                self._playback_position += frame.duration

    def _on_clear_buffer(self) -> None:
        # AvatarRunner._on_clear_buffer
        self.sink.note_clear_pending()
        audio_playing = self._audio_playing
        self._audio_playing = False

        async def handle() -> None:
            await self.generator.clear_buffer()
            if audio_playing:
                self.audio_output.notify_playback_finished(
                    playback_position=self._playback_position, interrupted=True
                )
                self._playback_position = 0.0

        self._tasks.append(asyncio.create_task(handle()))


async def until(predicate, timeout: float = 3.0, what: str = "condition") -> None:
    """Wait for an observable condition instead of guessing at a delay.

    The harness runs its read and forward loops as independent tasks, so a fixed
    sleep is a bet on scheduling that a loaded machine will eventually lose.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError(f"timed out waiting for {what}")
        await asyncio.sleep(0.005)


def tts_chunk(ms: int = 200) -> rtc.AudioFrame:
    samples = int(24000 * ms / 1000)
    return rtc.AudioFrame(
        data=b"\x11\x22" * samples,
        sample_rate=24000,
        num_channels=1,
        samples_per_channel=samples,
    )


@pytest.fixture
async def harness():
    h = RunnerHarness()
    await h.start()
    yield h
    await h.aclose()


async def speak(h: RunnerHarness, *, chunks: int = 3) -> None:
    """One agent utterance: TTS in, then the server's echo back."""
    for _ in range(chunks):
        await h.audio_output.capture_frame(tts_chunk())
    h.audio_output.flush()
    await until(
        lambda: len(h.client.sent) >= chunks and h.sink._segments.input_closed,
        what="the read loop to forward the utterance and close the input",
    )

    # A turn's first server frame is START_OF_SPEECH; that is what lifts the mute
    # after a barge-in, so the echo has to carry it.
    for i in range(chunks):
        await h.client.push_tick(
            frame_type=FrameType.START_OF_SPEECH if i == 0 else FrameType.SPEECH
        )
    await until(lambda: h.sink._segments.output_open, what="the echo to open an output segment")
    await h.client.emit_stopped_speaking()


async def test_one_turn_completes(harness: RunnerHarness) -> None:
    """Without the synthesized marker this call never returns."""
    await speak(harness)

    ev = await asyncio.wait_for(harness.audio_output.wait_for_playout(), 2)

    assert ev.interrupted is False
    assert ev.playback_position > 0.0


async def test_three_consecutive_turns_complete(harness: RunnerHarness) -> None:
    for _ in range(3):
        await speak(harness)
        ev = await asyncio.wait_for(harness.audio_output.wait_for_playout(), 2)
        assert ev.interrupted is False


async def test_overlapping_utterances_each_get_a_marker(harness: RunnerHarness) -> None:
    """Two segments captured before the first renders must not collapse into one.

    The session waits for a completion report before capturing the next segment,
    so this should not arise - but QueueAudioOutput accepts consecutive flushed
    segments regardless of playback, and the tracker used to reset the first
    segment's pending state when the second opened. That lost the first marker
    entirely.

    Asserted on the markers the plugin hands the runner, not on wait_for_playout:
    AvatarRunner reports a marker only while its ``_audio_playing`` bool is set,
    and it clears that on the first report, so two markers with no input audio
    between them still produce one report. That accounting is identical for every
    avatar plugin; what this plugin owns is emitting a marker per captured
    segment.
    """
    h = harness

    await h.audio_output.capture_frame(tts_chunk())
    h.audio_output.flush()
    await h.audio_output.capture_frame(tts_chunk())
    h.audio_output.flush()
    assert h.audio_output.captured_playout_segments == 2

    await until(lambda: len(h.client.sent) >= 2, what="both utterances to reach the client")

    await h.client.push_tick(frame_type=FrameType.START_OF_SPEECH)
    await h.client.push_tick(frame_type=FrameType.SPEECH)
    await until(lambda: h.sink._segments.output_open, what="the echo to open an output segment")
    await h.client.emit_stopped_speaking()

    await until(lambda: h.markers_seen >= 2, what="a marker for each captured segment")


async def test_underrun_does_not_end_the_turn_early(harness: RunnerHarness) -> None:
    """Slow TTS drains the buffer mid-utterance; the session must not proceed."""
    await harness.audio_output.capture_frame(tts_chunk())
    await until(lambda: bool(harness.client.sent), what="the chunk to reach the client")
    await harness.client.push_tick()
    await harness.client.emit_stopped_speaking()  # spurious drain edge

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(harness.audio_output.wait_for_playout(), 0.2)

    # the rest of the utterance arrives and really ends
    await harness.audio_output.capture_frame(tts_chunk())
    harness.audio_output.flush()
    await until(lambda: harness.sink._segments.input_closed, what="the input segment to close")
    await harness.client.push_tick()
    await harness.client.emit_stopped_speaking()

    ev = await asyncio.wait_for(harness.audio_output.wait_for_playout(), 2)
    assert ev.interrupted is False


async def test_barge_in_recovers_into_a_following_turn(harness: RunnerHarness) -> None:
    """The turn after a barge-in must still produce its completion marker.

    Asserted on the marker the plugin hands the runner, not on wait_for_playout:
    that accounting is identical for every avatar plugin; what this plugin owns
    is emitting the completion marker at all.
    """
    events: list[bool] = []
    harness.audio_output.on("playback_finished", lambda ev: events.append(ev.interrupted))

    await harness.audio_output.capture_frame(tts_chunk())
    await until(lambda: bool(harness.client.sent), what="the chunk to reach the client")
    await harness.client.push_tick()
    await until(lambda: harness.sink._segments.output_open, what="the echo to start playing")

    harness.audio_output.clear_buffer()
    await until(lambda: events == [True], what="the interrupted report")
    # Core always flushes after a clear; the framework flags that end as interrupted.
    harness.audio_output.flush()
    await asyncio.sleep(0.05)
    assert harness.markers_seen == 0, "an interrupted turn must not also emit a marker"

    await speak(harness)
    await until(lambda: harness.markers_seen == 1, what="the following turn to complete")


async def test_silent_utterance_still_completes(harness: RunnerHarness) -> None:
    """An all-zero utterance never echoes back, so nothing would close it."""
    silent = rtc.AudioFrame(
        data=bytes(9600), sample_rate=24000, num_channels=1, samples_per_channel=4800
    )
    await harness.audio_output.capture_frame(silent)
    harness.audio_output.flush()

    ev = await asyncio.wait_for(harness.audio_output.wait_for_playout(), 2)

    assert ev.interrupted is False


async def test_idle_ticks_do_not_complete_a_captured_segment(harness: RunnerHarness) -> None:
    """Ojin streams silence forever between turns; none of it is a segment."""
    await harness.audio_output.capture_frame(tts_chunk())
    harness.audio_output.flush()
    await until(lambda: harness.sink._segments.input_closed, what="the input segment to close")

    for _ in range(10):
        await harness.client.push_tick(silent=True, frame_type=FrameType.IDLE)

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(harness.audio_output.wait_for_playout(), 0.2)


async def test_interrupted_segment_end_is_not_owed_again(harness: RunnerHarness) -> None:
    """A clear already reported the segment; its interrupted end must not count twice."""
    await harness.audio_output.capture_frame(tts_chunk())
    await until(lambda: bool(harness.client.sent), what="the chunk to reach the client")

    harness.audio_output.clear_buffer()
    await until(lambda: not harness.sink.clear_pending, what="the clear to finish")
    harness.audio_output.flush()  # delivers AudioSegmentEnd(interrupted=True)

    await asyncio.sleep(0.05)
    assert not harness.sink._segments.owes_segment_end
    assert harness.markers_seen == 0


class _FakeAgentSession:
    """Just enough of AgentSession for _degrade(): an output whose tail can be swapped."""

    def __init__(self) -> None:
        self.tails: list[QueueAudioOutput] = []
        self.output = self
        self.audio: AudioOutput | None = None

    def replace_audio_tail(self, tail: QueueAudioOutput) -> None:
        self.tails.append(tail)
        self.audio = tail

    def off(self, *_: Any) -> None:
        pass


def _degradable_session(
    monkeypatch: pytest.MonkeyPatch, output: _RunnerOutput, *, attached: bool = True
) -> tuple[AvatarSession, _FakeAgentSession]:
    monkeypatch.setenv("OJIN_API_KEY", "k")
    monkeypatch.setenv("OJIN_CONFIG_ID", "c")
    session, agent = AvatarSession(), _FakeAgentSession()
    session._audio_output = output
    if attached:
        session._agent_session = agent  # type: ignore[assignment]
    return session, agent


async def test_degraded_session_reports_every_segment_exactly_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """After the avatar dies the drain owns playout; barge-ins must not double or skip reports."""
    previous = _RunnerOutput(sample_rate=24000, wait_playback_start=True)
    session, agent = _degradable_session(monkeypatch, previous)
    await session._degrade()
    try:
        # aclose() dropped the base class's session reference; the drain still got its own tail.
        assert len(agent.tails) == 1 and agent.tails[0] is not previous
        out = agent.tails[0]
        events: list[bool] = []
        out.on("playback_finished", lambda ev: events.append(ev.interrupted))

        async def settle(expected: list[bool]) -> None:
            await until(lambda: len(events) >= len(expected), what="the playback reports")
            await asyncio.sleep(0.05)  # a surplus report would land here
            assert events == expected

        # Cleared before the drain task has ever run, with and without a flush in between.
        await out.capture_frame(tts_chunk())
        out.clear_buffer()
        out.flush()
        await out.capture_frame(tts_chunk())
        out.flush()
        out.clear_buffer()
        await settle([True, True])

        # Cleared twice (core does), flushed, then cleared again after the flush.
        await out.capture_frame(tts_chunk())
        await asyncio.sleep(0.05)  # the drain has started the segment
        out.clear_buffer()
        out.clear_buffer()
        out.flush()
        await settle([True, True, True])
        out.clear_buffer()
        await settle([True, True, True])

        # Flushed and cleared in one tick after the drain started the segment.
        await out.capture_frame(tts_chunk())
        await asyncio.sleep(0.05)
        out.flush()
        out.clear_buffer()
        await settle([True, True, True, True])

        # The turn after all that barge-in still completes, uninterrupted.
        await out.capture_frame(tts_chunk())
        out.flush()
        ev = await asyncio.wait_for(out.wait_for_playout(), 2)
        assert ev.interrupted is False
        await settle([True, True, True, True, False])
        assert not [r for r in caplog.records if "more times" in r.message]
    finally:
        await session.aclose()


async def test_degrade_leaves_the_closed_runner_and_a_live_segment_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Swapping the tail must not clear the dead runner, nor finish a segment still being written."""
    runner_output = _RunnerOutput(sample_rate=24000, wait_playback_start=True)
    session, agent = _degradable_session(monkeypatch, runner_output)
    clears: list[int] = []
    reports: list[bool] = []
    runner_output.on("clear_buffer", lambda: clears.append(1))
    runner_output.on("playback_finished", lambda ev: reports.append(ev.interrupted))
    await runner_output.capture_frame(tts_chunk())  # the agent is mid-segment

    await session._degrade()
    try:
        runner_output.clear_buffer()  # what swapping the tail does to the old output
        assert clears == []
        assert reports == []
        assert len(agent.tails) == 1
    finally:
        await session.aclose()


async def test_degrade_before_the_agent_session_attached_starts_no_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous = _RunnerOutput(sample_rate=24000, wait_playback_start=True)
    session, _ = _degradable_session(monkeypatch, previous, attached=False)

    await session._degrade()

    assert session._null_drain_task is None
    assert session._audio_output is previous


async def test_clear_buffer_drops_samples_held_by_the_resampler(harness: RunnerHarness) -> None:
    """Samples a resampler still holds from a cancelled reply must not lead the next turn."""
    off_rate = rtc.AudioFrame(
        data=b"\x11\x22" * 1600, sample_rate=16000, num_channels=1, samples_per_channel=1600
    )
    await harness.generator.push_audio(off_rate)
    assert harness.generator._resampler is not None

    await harness.generator.clear_buffer()

    assert harness.generator._resampler is None


class _Wrapper(AudioOutput):
    """A pass-through wrapper, like the transcript synchronizer RoomIO installs."""

    def __init__(self, sink: AudioOutput) -> None:
        super().__init__(
            label="wrapper",
            next_in_chain=sink,
            sample_rate=24000,
            capabilities=AudioOutputCapabilities(pause=False),
        )

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        assert self.next_in_chain is not None
        await self.next_in_chain.capture_frame(frame)

    def flush(self) -> None:
        super().flush()
        assert self.next_in_chain is not None
        self.next_in_chain.flush()

    def clear_buffer(self) -> None:
        assert self.next_in_chain is not None
        self.next_in_chain.clear_buffer()


@pytest.mark.parametrize("wrapped", [True, False], ids=["wrapped", "bare"])
@pytest.mark.parametrize(
    ("before", "after", "interrupted"),
    [
        ("", "flush", False),
        ("", "capture flush", False),
        ("", "flush clear", True),
        ("flush clear", "", True),
        ("flush", "", False),
    ],
)
async def test_degrade_mid_reply_never_blocks_playout(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    wrapped: bool,
    before: str,
    after: str,
    interrupted: bool,
) -> None:
    """A reply holds the output it started with; it must finish once, and so must the next one."""
    previous = _RunnerOutput(sample_rate=24000, wait_playback_start=True)
    session, agent = _degradable_session(monkeypatch, previous)
    output = AgentOutput(lambda: None, lambda: None, lambda: None)
    output.audio = _Wrapper(previous) if wrapped else previous
    agent.output = output  # type: ignore[assignment]

    async def run(audio: AudioOutput, steps: str) -> None:
        for step in steps.split():
            if step == "capture":
                await audio.capture_frame(tts_chunk())
            elif step == "flush":
                audio.flush()
            else:
                audio.clear_buffer()

    reply_output = output.audio
    events: list[bool] = []
    reply_output.on("playback_finished", lambda ev: events.append(ev.interrupted))
    await run(reply_output, f"capture {before}")

    await session._degrade()
    try:
        await run(reply_output, after)
        ev = await asyncio.wait_for(reply_output.wait_for_playout(), 1)
        assert ev.interrupted is interrupted
        assert len(events) == 1

        next_output = output.audio
        assert next_output is not None
        await run(next_output, "capture flush")
        ev = await asyncio.wait_for(next_output.wait_for_playout(), 1)
        assert ev.interrupted is False
        assert not [r for r in caplog.records if "more times" in r.message]
    finally:
        await session.aclose()


async def test_failed_sends_are_logged_once_per_turn(
    harness: RunnerHarness, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A dead connection fails on every chunk; the log must not repeat it for each."""

    async def fail(*_: Any) -> None:
        raise ConnectionError("closed")

    monkeypatch.setattr(harness.client, "send_tts_audio", fail)
    for turn in (1, 2):
        for _ in range(3):
            await harness.generator.push_audio(tts_chunk())
        await harness.generator.push_audio(AudioSegmentEnd())
        assert len([r for r in caplog.records if "failed to send speech" in r.message]) == turn


async def test_start_failure_is_raised_and_not_also_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    session, _ = _degradable_session(
        monkeypatch, _RunnerOutput(sample_rate=24000, wait_playback_start=True)
    )
    session._on_error(message="bad key", fatal=True)
    assert session._ready.is_set()
    assert not [r for r in caplog.records if r.levelname == "ERROR"]
