from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from unittest.mock import patch

import pytest

from livekit import rtc
from livekit.agents import Agent, AgentSession, llm, utils
from livekit.agents.voice.io import (
    AgentOutput,
    AudioOutput,
    AudioOutputCapabilities,
    PlaybackFinishedEvent,
    PlaybackProgressedEvent,
    _AudioSinkProxy,
)
from livekit.agents.voice.transcription.synchronizer import TranscriptSynchronizer

from .fake_io import FakeAudioOutput, FakeTextOutput
from .fake_llm import FakeLLM
from .fake_realtime import FakeRealtimeModel, fake_capabilities

pytestmark = pytest.mark.unit


def _make_agent_output() -> AgentOutput:
    return AgentOutput(lambda: None, lambda: None, lambda: None)


def _silence(duration_s: float = 0.01, sample_rate: int = 16000) -> rtc.AudioFrame:
    n = int(sample_rate * duration_s)
    return rtc.AudioFrame(
        data=b"\x00\x00" * n,
        sample_rate=sample_rate,
        num_channels=1,
        samples_per_channel=n,
    )


class _PassthroughWrapper(AudioOutput):
    """Minimal wrapper that forwards capture_frame/flush/clear_buffer through
    next_in_chain. Used to exercise the auto-wrap and swap mechanics without
    pulling in TranscriptSynchronizer or RecorderAudioOutput.
    """

    def __init__(self, *, next_in_chain: AudioOutput) -> None:
        super().__init__(
            label="Passthrough",
            capabilities=AudioOutputCapabilities(pause=True),
            next_in_chain=next_in_chain,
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


class _TrackingSink(AudioOutput):
    """Leaf sink that records attach/detach calls for assertion."""

    def __init__(self) -> None:
        super().__init__(label="TrackingSink", capabilities=AudioOutputCapabilities(pause=True))
        self.attached_calls = 0
        self.detached_calls = 0

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)

    def flush(self) -> None:
        super().flush()

    def clear_buffer(self) -> None:
        pass

    def on_attached(self) -> None:
        self.attached_calls += 1
        super().on_attached()

    def on_detached(self) -> None:
        self.detached_calls += 1
        super().on_detached()


# ---------- auto-wrap ----------


def test_auto_wrap_inserts_proxy_above_bare_leaf() -> None:
    leaf = FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf)

    assert isinstance(wrapper.next_in_chain, _AudioSinkProxy)
    assert wrapper.next_in_chain.next_in_chain is leaf


def test_auto_wrap_skipped_when_passed_an_existing_proxy() -> None:
    leaf = FakeAudioOutput()
    proxy = _AudioSinkProxy(leaf)
    wrapper = _PassthroughWrapper(next_in_chain=proxy)

    assert wrapper.next_in_chain is proxy


def test_auto_wrap_skipped_when_wrapping_a_non_leaf() -> None:
    leaf = FakeAudioOutput()
    inner = _PassthroughWrapper(next_in_chain=leaf)
    outer = _PassthroughWrapper(next_in_chain=inner)

    # outer should reference inner directly — no proxy interposed between them
    assert outer.next_in_chain is inner


# ---------- replace_audio_tail ----------


def test_replace_audio_tail_swaps_proxy_inner() -> None:
    leaf_a = FakeAudioOutput()
    leaf_b = FakeAudioOutput()
    output = _make_agent_output()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    output.audio = wrapper

    output.replace_audio_tail(leaf_b)

    # wrapper chain intact; only the leaf swapped
    assert output.audio is wrapper
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)
    assert proxy.next_in_chain is leaf_b


def test_replace_audio_tail_falls_back_when_no_proxy() -> None:
    leaf = FakeAudioOutput()
    output = _make_agent_output()
    # no wrapper chain yet

    output.replace_audio_tail(leaf)

    assert output.audio is leaf


# ---------- proxy invariants ----------


@pytest.mark.asyncio
async def test_proxy_accepts_wrapper_chain_as_inner() -> None:
    leaf = FakeAudioOutput()
    wrapped_sink = _PassthroughWrapper(next_in_chain=leaf)
    proxy = _AudioSinkProxy(wrapped_sink)

    assert proxy.next_in_chain is wrapped_sink

    # events from the inner leaf still bubble up through proxy
    received: list[PlaybackFinishedEvent] = []
    proxy.on("playback_finished", received.append)

    await proxy.capture_frame(_silence())
    leaf.on_playback_finished(playback_position=1.0, interrupted=False)

    assert len(received) == 1
    assert received[0].playback_position == 1.0


# ---------- swap routing ----------


@pytest.mark.asyncio
async def test_swap_routes_playback_events_from_new_leaf() -> None:
    leaf_a = FakeAudioOutput()
    leaf_b = FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    received: list[PlaybackFinishedEvent] = []
    wrapper.on("playback_finished", received.append)

    proxy.set_next_in_chain(leaf_b)
    # capture after the swap so leaf_b has a segment to mark as finished
    await wrapper.capture_frame(_silence())

    leaf_b.on_playback_finished(playback_position=1.0, interrupted=False)
    assert len(received) == 1
    assert received[0].playback_position == 1.0


async def test_swap_routes_playback_progress_from_new_leaf() -> None:
    """A wrapper above a swapped leaf keeps hearing where the audio went."""
    leaf_a = FakeAudioOutput()
    leaf_b = FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    received: list[PlaybackProgressedEvent] = []
    wrapper.on("playback_progressed", received.append)

    leaf_a.on_playback_progressed(started_at=100.0, offset=0.0, duration=0.5)
    proxy.set_next_in_chain(leaf_b)
    leaf_b.on_playback_progressed(started_at=101.0, offset=0.0, duration=0.25)

    assert [(ev.started_at, ev.duration) for ev in received] == [(100.0, 0.5), (101.0, 0.25)]


async def test_swap_stops_playback_progress_from_the_old_leaf() -> None:
    leaf_a = FakeAudioOutput()
    leaf_b = FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    received: list[PlaybackProgressedEvent] = []
    wrapper.on("playback_progressed", received.append)

    proxy.set_next_in_chain(leaf_b)
    leaf_a.on_playback_progressed(started_at=100.0, offset=0.0, duration=0.5)

    assert received == []


class _ReportingSink(FakeAudioOutput):
    """A sink with a local playhead, which reports it as it is cleared."""

    def __init__(self, played: float = 0.4, started_at: float = 100.0) -> None:
        super().__init__()
        self._played = played
        self._started_at = started_at

    def clear_buffer(self) -> None:
        self.on_playback_progressed(started_at=self._started_at, offset=0.0, duration=self._played)
        super().clear_buffer()


async def test_a_swap_still_hears_where_the_old_sink_got_to() -> None:
    """The clear happens while the proxy is still listening for progress."""
    leaf_a, leaf_b = _ReportingSink(), FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    received: list[PlaybackProgressedEvent] = []
    wrapper.on("playback_progressed", received.append)

    await wrapper.capture_frame(_silence(duration_s=1.0))
    wrapper.flush()
    proxy.set_next_in_chain(leaf_b)

    assert [(ev.offset, ev.duration) for ev in received] == [(0.0, 0.4)]


async def test_a_mid_segment_swap_keeps_progress_offsets_on_the_segment() -> None:
    """A sink attached mid-segment counts from its own zero, the segment is already further in."""
    leaf_a, leaf_b = _ReportingSink(played=2.0, started_at=100.0), FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    received: list[PlaybackProgressedEvent] = []
    wrapper.on("playback_progressed", received.append)

    # the avatar sink arrives mid-segment; what leaf_a still held never plays
    await wrapper.capture_frame(_silence(duration_s=5.0))
    proxy.set_next_in_chain(leaf_b)
    await wrapper.capture_frame(_silence(duration_s=5.0))
    leaf_b.on_playback_progressed(started_at=105.0, offset=0.0, duration=5.0)

    assert [(ev.offset, ev.duration) for ev in received] == [(0.0, 2.0), (5.0, 5.0)]


class _StartedSink(_TrackingSink):
    """Says playback started at a fixed time, and reports nothing else."""

    def __init__(self, started_at: float) -> None:
        super().__init__()
        self._started_at = started_at
        self._started = False

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        if not self._started:
            self._started = True
            self.on_playback_started(created_at=self._started_at)


async def test_a_detached_sink_that_reported_nothing_keeps_its_stretch() -> None:
    """It cannot be asked now, so all it was given counts as played."""
    leaf_a, leaf_b = _StartedSink(1000.0), FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    received: list[PlaybackProgressedEvent] = []
    wrapper.on("playback_progressed", received.append)

    await wrapper.capture_frame(_silence(duration_s=5.0))
    with patch("livekit.agents.voice.io.time.time", return_value=1005.0):
        proxy.set_next_in_chain(leaf_b)

    assert [(ev.offset, ev.duration) for ev in received] == [(0.0, 5.0)]


async def test_an_assumed_run_cannot_outrun_the_clock() -> None:
    """Audio plays no faster than realtime, however much the sink was given."""
    leaf_a, leaf_b = _StartedSink(1000.0), FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    received: list[PlaybackProgressedEvent] = []
    wrapper.on("playback_progressed", received.append)

    await wrapper.capture_frame(_silence(duration_s=5.0))
    with patch("livekit.agents.voice.io.time.time", return_value=1000.1):
        proxy.set_next_in_chain(leaf_b)  # given 5s, but only 0.1s has passed

    assert [(ev.offset, round(ev.duration, 3)) for ev in received] == [(0.0, 0.1)]


async def test_a_sink_that_never_started_playing_has_nothing_assumed() -> None:
    """Its silence means nothing reached its device, not that it cannot report."""
    leaf_a, leaf_b = _TrackingSink(), FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    received: list[PlaybackProgressedEvent] = []
    wrapper.on("playback_progressed", received.append)

    await wrapper.capture_frame(_silence(duration_s=5.0))
    proxy.set_next_in_chain(leaf_b)

    assert received == []


async def test_a_segment_ending_on_a_detached_sink_keeps_its_stretch() -> None:
    """The swap ends the segment there, and the sink reported no run of its own."""
    leaf_a, leaf_b = FakeAudioOutput(), _StartedSink(105.0)
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    received: list[PlaybackProgressedEvent] = []
    wrapper.on("playback_progressed", received.append)

    await wrapper.capture_frame(_silence(duration_s=2.0))
    leaf_a.on_playback_progressed(started_at=100.0, offset=0.0, duration=2.0)
    proxy.set_next_in_chain(leaf_b)  # mid-segment
    await wrapper.capture_frame(_silence(duration_s=5.0))
    wrapper.flush()
    with patch("livekit.agents.voice.io.time.time", return_value=110.0):
        proxy.set_next_in_chain(FakeAudioOutput())  # the segment ends on leaf_b

    assert [(ev.offset, ev.duration) for ev in received] == [(0.0, 2.0), (2.0, 5.0)]


async def test_a_swap_during_a_handover_counts_the_frame_on_the_old_sink() -> None:
    """The old sink already has the frame, so the new sink's zero sits past it."""
    box: list[tuple[_AudioSinkProxy, AudioOutput]] = []

    class _SwappingSink(_TrackingSink):
        async def capture_frame(self, frame: rtc.AudioFrame) -> None:
            await super().capture_frame(frame)
            if box:
                swap_proxy, new = box.pop()
                swap_proxy.set_next_in_chain(new)

    leaf_a, leaf_b = _SwappingSink(), FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)
    box.append((proxy, leaf_b))

    received: list[PlaybackProgressedEvent] = []
    wrapper.on("playback_progressed", received.append)

    await wrapper.capture_frame(_silence(duration_s=0.5))
    leaf_b.on_playback_progressed(started_at=200.0, offset=0.0, duration=0.5)

    assert [(ev.offset, ev.duration) for ev in received] == [(0.5, 0.5)]


async def test_a_sink_that_only_reports_a_position_is_placed_at_its_offset() -> None:
    """All a remote sink can say is how much played, so the segment supplies the where."""
    leaf_a, leaf_b = _ReportingSink(played=0.03), FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    received: list[PlaybackProgressedEvent] = []
    wrapper.on("playback_progressed", received.append)

    await wrapper.capture_frame(_silence(duration_s=0.05))
    proxy.set_next_in_chain(leaf_b)
    await wrapper.capture_frame(_silence(duration_s=0.02))
    wrapper.flush()
    await asyncio.wait_for(wrapper.wait_for_playout(), timeout=2.0)

    # leaf_b reports no runs, only that 0.02s played, and the segment puts that at 0.05
    assert [(round(ev.offset, 3), round(ev.duration, 3)) for ev in received] == [
        (0.0, 0.03),
        (0.05, 0.02),
    ]


async def test_the_next_segment_counts_from_its_own_start_again() -> None:
    leaf_a, leaf_b = _ReportingSink(played=0.05), FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    received: list[PlaybackProgressedEvent] = []
    wrapper.on("playback_progressed", received.append)

    await wrapper.capture_frame(_silence(duration_s=0.05))
    proxy.set_next_in_chain(leaf_b)
    await wrapper.capture_frame(_silence(duration_s=0.02))
    wrapper.flush()
    await asyncio.wait_for(wrapper.wait_for_playout(), timeout=2.0)

    await wrapper.capture_frame(_silence(duration_s=0.02))
    leaf_b.on_playback_progressed(started_at=200.0, offset=0.0, duration=0.02)

    # leaf_a's stretch, leaf_b's stretch in the same segment, then a segment from zero again
    assert [round(ev.offset, 3) for ev in received] == [0.0, 0.05, 0.0]


@pytest.mark.asyncio
async def test_swap_disconnects_old_leaf() -> None:
    leaf_a = FakeAudioOutput()
    leaf_b = FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    # give leaf_a a segment so its on_playback_finished would normally emit
    await wrapper.capture_frame(_silence())

    received: list[PlaybackFinishedEvent] = []
    wrapper.on("playback_finished", received.append)

    proxy.set_next_in_chain(leaf_b)

    # leaf_a is detached: any event it fires must not reach the wrapper
    leaf_a.on_playback_finished(playback_position=0.5, interrupted=False)
    assert received == []


# ---------- swap with in-flight playback ----------


class _ClearCountingSink(FakeAudioOutput):
    def __init__(self) -> None:
        super().__init__()
        self.clear_calls = 0
        self.flush_calls = 0

    def flush(self) -> None:
        self.flush_calls += 1
        super().flush()

    def clear_buffer(self) -> None:
        self.clear_calls += 1
        super().clear_buffer()


async def test_a_mid_capture_swap_interrupts_the_old_sink() -> None:
    """It sees a flush and a clear, the shape every other interruption gives it."""
    leaf_a, leaf_b = _ClearCountingSink(), FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    await wrapper.capture_frame(_silence(duration_s=0.05))
    proxy.set_next_in_chain(leaf_b)

    assert (leaf_a.flush_calls, leaf_a.clear_calls) == (1, 1)


async def test_a_swap_after_a_flush_does_not_flush_again() -> None:
    """A second flush cancels the playout wait that is already draining the sink."""
    leaf_a, leaf_b = _ClearCountingSink(), FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    await wrapper.capture_frame(_silence(duration_s=1.0))
    wrapper.flush()
    proxy.set_next_in_chain(leaf_b)

    assert (leaf_a.flush_calls, leaf_a.clear_calls) == (1, 1)


@pytest.mark.asyncio
async def test_swap_finishes_pending_segment_as_interrupted() -> None:
    leaf_a = FakeAudioOutput()
    leaf_b = FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    # a flushed segment still playing out on leaf_a (frames are pushed faster than realtime)
    await wrapper.capture_frame(_silence(duration_s=1.0))
    wrapper.flush()
    assert leaf_a._started_at is not None

    received: list[PlaybackFinishedEvent] = []
    wrapper.on("playback_finished", received.append)

    with patch("livekit.agents.voice.io.time.time", return_value=leaf_a._started_at + 0.4):
        proxy.set_next_in_chain(leaf_b)  # given 1s, but only 0.4s has played

    # the pending segment must be finished as interrupted so wait_for_playout() doesn't hang,
    # and where the old sink got to, not with all it was given
    ev = await asyncio.wait_for(wrapper.wait_for_playout(), timeout=0.5)
    assert ev.interrupted is True
    assert ev.playback_position == pytest.approx(0.4)
    assert len(received) == 1


async def test_a_swap_finishes_a_flushed_segment_where_the_sink_said_it_got_to() -> None:
    """The clock overstates a sink that paused or ran dry; its own playhead wins."""
    leaf_a, leaf_b = _ReportingSink(played=0.4), FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    await wrapper.capture_frame(_silence(duration_s=1.0))
    leaf_a.on_playback_started(created_at=100.0)
    wrapper.flush()

    with patch("livekit.agents.voice.io.time.time", return_value=100.9):
        proxy.set_next_in_chain(leaf_b)  # 0.9s on the clock, but the clear reports 0.4s played

    ev = await asyncio.wait_for(wrapper.wait_for_playout(), timeout=0.5)
    assert ev.interrupted is True
    assert ev.playback_position == pytest.approx(0.4)


@pytest.mark.asyncio
async def test_swap_clears_old_sink_with_inflight_audio() -> None:
    leaf_a = _ClearCountingSink()
    leaf_b = FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    await wrapper.capture_frame(_silence(duration_s=1.0))
    wrapper.flush()

    proxy.set_next_in_chain(leaf_b)

    assert leaf_a.clear_calls == 1


def test_idle_swap_does_not_clear_old_sink() -> None:
    leaf_a = _ClearCountingSink()
    leaf_b = FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    proxy.set_next_in_chain(leaf_b)

    assert leaf_a.clear_calls == 0


@pytest.mark.asyncio
async def test_swap_mid_capture_segment_finishes_on_new_leaf() -> None:
    leaf_a = FakeAudioOutput()
    leaf_b = FakeAudioOutput()
    wrapper = _PassthroughWrapper(next_in_chain=leaf_a)
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    received: list[PlaybackFinishedEvent] = []
    wrapper.on("playback_finished", received.append)

    # swap in the middle of a segment, before flush
    await wrapper.capture_frame(_silence(duration_s=0.05))
    proxy.set_next_in_chain(leaf_b)

    # no synthesized event: the segment continues on leaf_b, which reports it
    assert received == []

    await wrapper.capture_frame(_silence(duration_s=0.05))
    wrapper.flush()

    ev = await asyncio.wait_for(wrapper.wait_for_playout(), timeout=1.0)
    assert ev.interrupted is False
    assert len(received) == 1


# ---------- attached state ----------


def test_proxy_propagates_on_attached_to_current_inner() -> None:
    sink = _TrackingSink()
    proxy = _AudioSinkProxy(sink)

    proxy.on_attached()

    assert sink.attached_calls == 1
    assert sink.detached_calls == 0


def test_proxy_propagates_on_detached_to_current_inner() -> None:
    sink = _TrackingSink()
    proxy = _AudioSinkProxy(sink)

    proxy.on_attached()
    proxy.on_detached()

    assert sink.attached_calls == 1
    assert sink.detached_calls == 1


def test_swap_while_attached_attaches_new_and_detaches_old() -> None:
    sink_a = _TrackingSink()
    sink_b = _TrackingSink()
    proxy = _AudioSinkProxy(sink_a)
    proxy.on_attached()

    assert sink_a.attached_calls == 1

    proxy.set_next_in_chain(sink_b)

    assert sink_a.detached_calls == 1
    assert sink_b.attached_calls == 1


def test_swap_while_detached_does_not_fire_lifecycle_hooks() -> None:
    sink_a = _TrackingSink()
    sink_b = _TrackingSink()
    proxy = _AudioSinkProxy(sink_a)
    # never attached

    proxy.set_next_in_chain(sink_b)

    assert sink_a.detached_calls == 0
    assert sink_b.attached_calls == 0


@pytest.mark.virtual_time
@pytest.mark.parametrize("swaps", [1, 2, 3])
@pytest.mark.parametrize("swap_after_flush", [False, True])
async def test_swap_after_last_frame_finishes_at_the_detached_playhead(
    swaps: int, swap_after_flush: bool
) -> None:
    wrapper = _PassthroughWrapper(next_in_chain=_ReportingSink(played=0.4))
    output = _make_agent_output()
    output.audio = wrapper
    received: list[PlaybackFinishedEvent] = []
    wrapper.on("playback_finished", received.append)

    await wrapper.capture_frame(_silence(1.0))
    for _ in range(swaps):
        output.replace_audio_tail(FakeAudioOutput())
    assert received == []
    wrapper.flush()
    wrapper.flush()
    if swap_after_flush:
        output.replace_audio_tail(FakeAudioOutput())

    event = await asyncio.wait_for(wrapper.wait_for_playout(), 1.0)
    assert event.interrupted
    assert event.playback_position == pytest.approx(0.4)
    assert len(received) == 1

    await wrapper.capture_frame(_silence(0.02))
    wrapper.flush()
    event = await asyncio.wait_for(wrapper.wait_for_playout(), 1.0)
    assert not event.interrupted
    assert event.playback_position == pytest.approx(0.02)
    assert len(received) == 2


@pytest.mark.virtual_time
async def test_swap_completion_does_not_finish_the_next_segment() -> None:
    wrapper = _PassthroughWrapper(next_in_chain=_ReportingSink(played=0.4))
    output = _make_agent_output()
    output.audio = wrapper
    received: list[PlaybackFinishedEvent] = []
    wrapper.on("playback_finished", received.append)
    await wrapper.capture_frame(_silence(1.0))
    new = _TrackingSink()
    output.replace_audio_tail(new)
    wrapper.flush()
    await wrapper.capture_frame(_silence(0.02))
    wrapper.flush()
    await asyncio.sleep(0)
    assert len(received) == 1
    assert wrapper._pending_playback_count == 1
    new.on_playback_finished(playback_position=0.02, interrupted=False)
    event = await asyncio.wait_for(wrapper.wait_for_playout(), 1.0)
    assert not event.interrupted
    assert len(received) == 2


@pytest.mark.virtual_time
async def test_swap_during_capture_waits_for_transcription_flush() -> None:
    output = _make_agent_output()

    class SwappingSink(_ReportingSink):
        async def capture_frame(self, frame: rtc.AudioFrame) -> None:
            await super().capture_frame(frame)
            output.replace_audio_tail(FakeAudioOutput())

    sync = TranscriptSynchronizer(
        next_in_chain_audio=SwappingSink(played=0.0),
        next_in_chain_text=FakeTextOutput(),
    )
    audio, text = sync.audio_output, sync.text_output
    output.audio = audio
    audio.on_attached()
    text.on_attached()
    try:
        await text.capture_text("Hello.")
        await audio.capture_frame(_silence(1.0))
        await asyncio.sleep(0)
        assert audio._pending_playback_count == 1
        text.flush()
        audio.flush()
        event = await asyncio.wait_for(audio.wait_for_playout(), 1.0)
        assert event.interrupted
        assert event.playback_position == 0.0
        assert event.synchronized_transcript == ""
        await sync.barrier()
        assert not sync._impl.audio_input_ended
    finally:
        await sync.aclose()


@pytest.mark.virtual_time
async def test_session_speech_finishes_after_swap_on_the_last_audio_frame() -> None:
    session = AgentSession()
    session.output.audio = _PassthroughWrapper(next_in_chain=FakeAudioOutput())
    await session.start(Agent(instructions="Read the supplied text."), record=False)

    async def audio() -> AsyncIterator[rtc.AudioFrame]:
        yield _silence(0.02)
        session.output.replace_audio_tail(FakeAudioOutput())

    try:
        speech = session.say("Hello.", audio=audio())
        await asyncio.wait_for(speech.wait_for_playout(), 1.0)
        assert session.agent_state == "listening"
        assert session.output.audio._pending_playback_count == 0

        async def next_audio() -> AsyncIterator[rtc.AudioFrame]:
            yield _silence(0.02)

        speech = session.say("Goodbye.", audio=next_audio())
        await asyncio.wait_for(speech.wait_for_playout(), 1.0)
        assert session.agent_state == "listening"
    finally:
        if session.output.audio._pending_playback_count:
            session.output.audio.on_playback_finished(playback_position=0, interrupted=True)
        await session.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("source", ["say", "pipeline", "realtime"])
@pytest.mark.parametrize("synchronized", [False, True])
@pytest.mark.parametrize("played", [0.0, 0.4])
@pytest.mark.parametrize("swapped", [False, True])
async def test_output_swap_history_contains_only_played_speech(
    source: str, synchronized: bool, played: float, swapped: bool
) -> None:
    session = AgentSession()
    leaf = _ReportingSink(played=played)
    leaf._started_at = None
    captured = asyncio.Event()

    class CapturingWrapper(_PassthroughWrapper):
        async def capture_frame(self, frame: rtc.AudioFrame) -> None:
            await super().capture_frame(frame)
            captured.set()

    wrapper = CapturingWrapper(next_in_chain=leaf)
    sync = None
    if synchronized:
        sync = TranscriptSynchronizer(
            next_in_chain_audio=wrapper, next_in_chain_text=FakeTextOutput()
        )
        session.output.audio = sync.audio_output
        session.output.transcription = sync.text_output
        sync.audio_output.on_attached()
        sync.text_output.on_attached()
    else:
        session.output.audio = wrapper
    completions: list[PlaybackFinishedEvent] = []
    session.output.audio.on("playback_finished", completions.append)
    sentence = "Your appointment is at three."

    async def audio() -> AsyncIterator[rtc.AudioFrame]:
        yield _silence(1.0)
        await captured.wait()
        await asyncio.sleep(played)
        if swapped:
            session.output.replace_audio_tail(FakeAudioOutput())

    class SpeakingAgent(Agent):
        async def llm_node(self, chat_ctx, tools, model_settings):
            yield sentence

        async def tts_node(self, text, model_settings):
            async for _ in text:
                pass
            async for frame in audio():
                yield frame

    model = FakeRealtimeModel() if source == "realtime" else FakeLLM()
    await session.start(SpeakingAgent(instructions="test", llm=model), record=False)
    try:
        speech = (
            session.generate_reply(user_input="When?")
            if source != "say"
            else session.say(sentence, audio=audio())
        )
        if isinstance(model, FakeRealtimeModel):
            for _ in range(500):
                if model.active_session._reply_futs:
                    break
                await asyncio.sleep(0)
            assert model.active_session._reply_futs
            texts = utils.aio.Chan[str]()
            texts.send_nowait(sentence)
            texts.close()
            messages_ch = utils.aio.Chan[llm.MessageGeneration]()
            modalities = asyncio.Future[list[str]]()
            modalities.set_result(["audio", "text"])
            messages_ch.send_nowait(
                llm.MessageGeneration(
                    message_id="reply-message",
                    text_stream=texts,
                    audio_stream=audio(),
                    modalities=modalities,
                )
            )
            messages_ch.close()
            functions = utils.aio.Chan[llm.FunctionCall]()
            functions.close()
            model.active_session._reply_futs[0].set_result(
                llm.GenerationCreatedEvent(
                    message_stream=messages_ch,
                    function_stream=functions,
                    user_initiated=True,
                )
            )
        await asyncio.wait_for(speech.wait_for_playout(), 2.0)
        assert not speech.interrupted
        messages = [
            item
            for item in session.history.items
            if item.type == "message" and item.role == "assistant"
        ]
        assert completions[-1].interrupted is swapped
        if not swapped:
            assert len(messages) == 1
            assert messages[0].text_content == sentence
            assert not messages[0].interrupted
        elif played == 0:
            assert messages == []
        else:
            assert len(messages) == 1
            assert messages[0].interrupted
            if synchronized:
                assert messages[0].text_content == completions[-1].synchronized_transcript
                assert messages[0].text_content != sentence

        async def next_audio() -> AsyncIterator[rtc.AudioFrame]:
            yield _silence(0.02)

        following = session.say("Goodbye.", audio=next_audio())
        await asyncio.wait_for(following.wait_for_playout(), 2.0)
        last = session.history.items[-1]
        assert last.type == "message"
        assert last.text_content == "Goodbye."
        assert not last.interrupted
    finally:
        await session.aclose()
        if sync is not None:
            await sync.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("synchronized", [False, True])
@pytest.mark.parametrize("played", [0.0, 0.4])
@pytest.mark.parametrize("ending", ["normal", "swap", "interrupt"])
@pytest.mark.parametrize("mutable", [False, True])
async def test_realtime_message_after_output_swap_reaches_replacement(
    synchronized: bool, played: float, ending: str, mutable: bool
) -> None:
    swapped = ending == "swap"
    model = FakeRealtimeModel(capabilities=fake_capabilities(mutable_chat_context=mutable))
    session = AgentSession(llm=model)
    leaf = _ReportingSink(played=played)
    leaf._started_at = None
    captured = asyncio.Event()
    received: list[rtc.AudioFrame] = []

    class CapturingWrapper(_PassthroughWrapper):
        async def capture_frame(self, frame: rtc.AudioFrame) -> None:
            await super().capture_frame(frame)
            captured.set()

    class ReplacementSink(FakeAudioOutput):
        async def capture_frame(self, frame: rtc.AudioFrame) -> None:
            await super().capture_frame(frame)
            received.append(frame)

    wrapper = CapturingWrapper(next_in_chain=leaf)
    replacement = ReplacementSink()
    sync = None
    if synchronized:
        sync = TranscriptSynchronizer(
            next_in_chain_audio=wrapper, next_in_chain_text=FakeTextOutput()
        )
        session.output.audio = sync.audio_output
        session.output.transcription = sync.text_output
        sync.audio_output.on_attached()
        sync.text_output.on_attached()
    else:
        session.output.audio = wrapper

    async def first_audio() -> AsyncIterator[rtc.AudioFrame]:
        yield _silence(1.0)
        await captured.wait()
        await asyncio.sleep(played)
        if swapped:
            session.output.replace_audio_tail(replacement)
        elif ending == "interrupt":
            speech.interrupt()

    second_frame = _silence(0.02)

    async def second_audio() -> AsyncIterator[rtc.AudioFrame]:
        yield second_frame

    await session.start(Agent(instructions="test"), record=False)
    try:
        speech = session.generate_reply()
        for _ in range(500):
            if model.active_session._reply_futs:
                break
            await asyncio.sleep(0)
        assert model.active_session._reply_futs
        model.active_session._chat_ctx = model.active_session.chat_ctx.copy()
        messages = utils.aio.Chan[llm.MessageGeneration]()
        for message_id, text, audio in (
            ("first", "Your appointment is at three.", first_audio()),
            ("second", "Please bring your ID.", second_audio()),
        ):
            remote_message = llm.ChatMessage(id=message_id, role="assistant", content=[text])
            model.active_session._chat_ctx.items.append(remote_message)
            model.active_session.emit(
                "remote_item_added",
                llm.RemoteItemAddedEvent(
                    previous_item_id=None if message_id == "first" else "first",
                    item=remote_message,
                ),
            )
            texts = utils.aio.Chan[str]()
            texts.send_nowait(text)
            texts.close()
            modalities = asyncio.Future[list[str]]()
            modalities.set_result(["audio", "text"])
            messages.send_nowait(
                llm.MessageGeneration(
                    message_id=message_id,
                    text_stream=texts,
                    audio_stream=audio,
                    modalities=modalities,
                )
            )
        messages.close()
        functions = utils.aio.Chan[llm.FunctionCall]()
        functions.close()
        model.active_session._reply_futs[0].set_result(
            llm.GenerationCreatedEvent(
                message_stream=messages,
                function_stream=functions,
                user_initiated=True,
            )
        )
        await asyncio.wait_for(speech.wait_for_playout(), 2.0)
        if ending == "interrupt":
            assert speech.interrupted
            assert all(item.id != "second" for item in session.history.items)
            return
        assert not speech.interrupted
        if swapped:
            assert len(received) == 1
            assert bytes(received[0].data) == bytes(second_frame.data)
        first = session.current_agent.chat_ctx.get_by_id("first")
        if swapped and played == 0:
            assert first is None
            if mutable:
                assert model.active_session.chat_ctx.get_by_id("first") is None
        else:
            assert first is not None and first.type == "message"
            assert first.interrupted is swapped
            if swapped and synchronized:
                assert first.text_content != "Your appointment is at three."
        last = session.history.items[-1]
        assert last.type == "message"
        assert last.id == "second"
        assert last.text_content == "Please bring your ID."
        assert not last.interrupted
    finally:
        await session.aclose()
        if sync is not None:
            await sync.aclose()
