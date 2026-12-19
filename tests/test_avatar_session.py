from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from livekit import rtc
from livekit.agents.voice import AgentSession
from livekit.agents.voice.avatar import AvatarSession, DataStreamAudioOutput
from livekit.agents.voice.io import (
    AudioOutput,
    AudioOutputCapabilities,
    PlaybackFinishedEvent,
    PlaybackStartedEvent,
    _AudioSinkProxy,
)
from livekit.agents.voice.recorder_io.recorder_io import RecorderAudioOutput
from livekit.agents.voice.transcription.synchronizer import TranscriptSynchronizer

from .fake_io import FakeTextOutput

pytestmark = pytest.mark.unit


def _silence(duration_s: float = 0.02, sample_rate: int = 16000) -> rtc.AudioFrame:
    samples = int(sample_rate * duration_s)
    return rtc.AudioFrame(
        data=b"\x00\x00" * samples,
        sample_rate=sample_rate,
        num_channels=1,
        samples_per_channel=samples,
    )


class _TrackingSink(AudioOutput):
    """Leaf sink that tracks attach/detach lifecycle notifications and captured audio."""

    def __init__(self, label: str = "TrackingSink", *, sample_rate: int | None = None) -> None:
        super().__init__(
            label=label,
            capabilities=AudioOutputCapabilities(pause=True),
            sample_rate=sample_rate,
        )
        self.attached_calls = 0
        self.detached_calls = 0
        self.captured_frames: list[rtc.AudioFrame] = []
        self.flush_calls = 0
        self.clear_calls = 0

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        self.captured_frames.append(frame)

    def flush(self) -> None:
        super().flush()
        self.flush_calls += 1

    def clear_buffer(self) -> None:
        self.clear_calls += 1

    def on_attached(self) -> None:
        self.attached_calls += 1
        super().on_attached()

    def on_detached(self) -> None:
        self.detached_calls += 1
        super().on_detached()


class _PassthroughWrapper(AudioOutput):
    """Wrapper that triggers _AudioSinkProxy auto-wrapping over a bare leaf."""

    def __init__(self, *, next_in_chain: AudioOutput, label: str = "Passthrough") -> None:
        super().__init__(
            label=label,
            capabilities=AudioOutputCapabilities(pause=True),
            next_in_chain=next_in_chain,
        )
        self.attached = False
        self.attached_calls = 0
        self.detached_calls = 0
        self.captured_frames: list[rtc.AudioFrame] = []

    @property
    def sample_rate(self) -> int | None:
        return self.next_in_chain.sample_rate if self.next_in_chain else None

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        self.captured_frames.append(frame)
        assert self.next_in_chain is not None
        await self.next_in_chain.capture_frame(frame)

    def flush(self) -> None:
        super().flush()
        assert self.next_in_chain is not None
        self.next_in_chain.flush()

    def clear_buffer(self) -> None:
        assert self.next_in_chain is not None
        self.next_in_chain.clear_buffer()

    def on_attached(self) -> None:
        self.attached = True
        self.attached_calls += 1
        super().on_attached()

    def on_detached(self) -> None:
        self.attached = False
        self.detached_calls += 1
        super().on_detached()


class _FakeAvatarSession(AvatarSession[Any]):
    """Mimics how avatar plugins bind agent_session.output in start()."""

    def __init__(
        self,
        *,
        sink: AudioOutput | None = None,
        identity: str = "avatar-worker",
        use_direct_assign: bool = False,
        fail_before_bind: Exception | None = None,
        fail_after_bind: Exception | None = None,
        aclose_on_failure: bool = False,
    ) -> None:
        super().__init__()
        self._sink = sink
        self._identity = identity
        self._use_direct_assign = use_direct_assign
        self._fail_before_bind = fail_before_bind
        self._fail_after_bind = fail_after_bind
        self._aclose_on_failure = aclose_on_failure
        self.installed_sink: AudioOutput | None = None

    @property
    def avatar_identity(self) -> str:
        return self._identity

    async def start(self, agent_session: AgentSession[Any], room: rtc.Room) -> None:
        await super().start(agent_session, room)
        if self._fail_before_bind is not None:
            raise self._fail_before_bind

        sink = self._sink or DataStreamAudioOutput(
            room=room, destination_identity=self.avatar_identity
        )
        self.installed_sink = sink
        try:
            if self._use_direct_assign:
                agent_session.output.audio = sink
            else:
                agent_session.output.replace_audio_tail(sink)
            if self._fail_after_bind is not None:
                raise self._fail_after_bind
        except BaseException:
            if self._aclose_on_failure:
                await self.aclose()
            raise


async def test_aclose_restores_none_when_no_prior_audio_output() -> None:
    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()
    assert session.output.audio is None

    avatar = _FakeAvatarSession()
    await avatar.start(session, room=room)
    assert isinstance(session.output.audio, DataStreamAudioOutput)

    # e.g. wait_for_join(timeout=...) raises and the caller closes the avatar
    await avatar.aclose()
    assert session.output.audio is None


async def test_aclose_restores_previous_bare_audio_output() -> None:
    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()
    prior = _TrackingSink("prior")
    avatar_sink = _TrackingSink("avatar")
    session.output.audio = prior

    avatar = _FakeAvatarSession(sink=avatar_sink)
    await avatar.start(session, room=room)
    assert session.output.audio is avatar_sink
    assert prior.detached_calls == 1
    assert avatar_sink.attached_calls == 1

    await avatar.aclose()
    assert session.output.audio is prior
    assert avatar_sink.detached_calls == 1
    assert prior.attached_calls == 2


async def test_aclose_restores_previous_tail_preserving_wrapper_chain() -> None:
    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()
    prior_leaf = _TrackingSink("room-audio")
    wrapper = _PassthroughWrapper(next_in_chain=prior_leaf)
    session.output.audio = wrapper
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    avatar_sink = _TrackingSink("avatar")
    avatar = _FakeAvatarSession(sink=avatar_sink)
    await avatar.start(session, room=room)
    assert session.output.audio is wrapper
    assert proxy.next_in_chain is avatar_sink

    await avatar.aclose()
    assert session.output.audio is wrapper
    assert proxy.next_in_chain is prior_leaf
    assert avatar_sink.detached_calls == 1
    assert prior_leaf.attached_calls == 2


async def test_aclose_restores_none_when_installed_sink_was_later_wrapped() -> None:
    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()
    avatar_sink = _TrackingSink("avatar")

    avatar = _FakeAvatarSession(sink=avatar_sink)
    await avatar.start(session, room=room)
    assert session.output.audio is avatar_sink

    # Simulate AgentSession.start() wrapping the avatar sink in TranscriptSynchronizer/Recorder
    wrapper = _PassthroughWrapper(next_in_chain=avatar_sink)
    session.output.audio = wrapper

    await avatar.aclose()
    assert session.output.audio is None


async def test_aclose_restores_previous_leaf_when_installed_sink_was_later_wrapped() -> None:
    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()
    prior_leaf = _TrackingSink("prior")
    avatar_sink = _TrackingSink("avatar")
    session.output.audio = prior_leaf

    avatar = _FakeAvatarSession(sink=avatar_sink)
    await avatar.start(session, room=room)

    wrapper = _PassthroughWrapper(next_in_chain=avatar_sink)
    session.output.audio = wrapper
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    await avatar.aclose()
    assert session.output.audio is wrapper
    assert proxy.next_in_chain is prior_leaf


async def test_aclose_restores_direct_audio_assignment_over_wrapped_chain() -> None:
    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()
    prior_leaf = _TrackingSink("prior")
    wrapper = _PassthroughWrapper(next_in_chain=prior_leaf)
    session.output.audio = wrapper

    avatar_sink = _TrackingSink("avatar")
    avatar = _FakeAvatarSession(sink=avatar_sink, use_direct_assign=True)
    await avatar.start(session, room=room)
    assert session.output.audio is avatar_sink

    await avatar.aclose()
    assert session.output.audio is wrapper
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)
    assert proxy.next_in_chain is prior_leaf


@pytest.mark.parametrize("wrapped", [False, True])
async def test_aclose_does_not_clobber_external_replacement(wrapped: bool) -> None:
    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()
    prior = _TrackingSink("prior")
    session.output.audio = _PassthroughWrapper(next_in_chain=prior) if wrapped else prior

    avatar_sink = _TrackingSink("avatar")
    external_sink = _TrackingSink("external")
    avatar = _FakeAvatarSession(sink=avatar_sink)
    await avatar.start(session, room=room)

    # Caller installs a newer output externally
    session.output.replace_audio_tail(external_sink)

    await avatar.aclose()
    if wrapped:
        assert isinstance(session.output.audio, _PassthroughWrapper)
        proxy = session.output.audio.next_in_chain
        assert isinstance(proxy, _AudioSinkProxy)
        assert proxy.next_in_chain is external_sink
    else:
        assert session.output.audio is external_sink


async def test_aclose_is_idempotent() -> None:
    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()
    prior = _TrackingSink("prior")
    avatar_sink = _TrackingSink("avatar")
    session.output.audio = prior

    avatar = _FakeAvatarSession(sink=avatar_sink)
    await avatar.start(session, room=room)

    await avatar.aclose()
    assert session.output.audio is prior

    # Even if another output (or the same sink) is later bound, a second aclose() is a no-op
    replacement = _TrackingSink("replacement")
    session.output.audio = replacement
    await avatar.aclose()
    assert session.output.audio is replacement


async def test_aclose_before_start_is_noop() -> None:
    avatar = _FakeAvatarSession()
    await avatar.aclose()
    await avatar.aclose()


@pytest.mark.parametrize("prior_mode", ["none", "bare", "wrapped"])
async def test_failed_start_after_binding_restores_audio_output(prior_mode: str) -> None:
    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()
    prior_leaf = _TrackingSink("prior")
    wrapper: _PassthroughWrapper | None = None
    if prior_mode == "bare":
        session.output.audio = prior_leaf
    elif prior_mode == "wrapped":
        wrapper = _PassthroughWrapper(next_in_chain=prior_leaf)
        session.output.audio = wrapper

    avatar = _FakeAvatarSession(
        sink=_TrackingSink("avatar"),
        fail_after_bind=RuntimeError("provider rejected session"),
    )
    with pytest.raises(RuntimeError, match="provider rejected session"):
        await avatar.start(session, room=room)

    if prior_mode == "none":
        assert session.output.audio is None
    elif prior_mode == "bare":
        assert session.output.audio is prior_leaf
    else:
        assert session.output.audio is wrapper
        assert wrapper is not None
        proxy = wrapper.next_in_chain
        assert isinstance(proxy, _AudioSinkProxy)
        assert proxy.next_in_chain is prior_leaf

    # Subsequent aclose() remains safe and idempotent
    await avatar.aclose()


async def test_failed_start_before_binding_does_not_clobber_later_output() -> None:
    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()

    avatar = _FakeAvatarSession(fail_before_bind=RuntimeError("auth failed"))
    with pytest.raises(RuntimeError, match="auth failed"):
        await avatar.start(session, room=room)

    fallback = _TrackingSink("fallback-room-audio")
    session.output.audio = fallback

    # e.g. job shutdown callback closes the failed AvatarSession later
    await avatar.aclose()
    assert session.output.audio is fallback


async def test_failed_start_calling_aclose_internally_restores_cleanly() -> None:
    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()
    prior = _TrackingSink("prior")
    session.output.audio = prior

    avatar = _FakeAvatarSession(
        sink=_TrackingSink("avatar"),
        fail_after_bind=RuntimeError("join timeout"),
        aclose_on_failure=True,
    )
    with pytest.raises(RuntimeError, match="join timeout"):
        await avatar.start(session, room=room)

    # Restoring inside start()'s except block must not re-record prior as the installed sink
    assert session.output.audio is prior
    await avatar.aclose()
    assert session.output.audio is prior


async def test_multilevel_subclass_inheritance_restores_audio_output() -> None:
    class _ChildAvatarSession(_FakeAvatarSession):
        def __init__(self, *, fail_in_child: bool = False, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self._fail_in_child = fail_in_child

        async def start(self, agent_session: AgentSession[Any], room: rtc.Room) -> None:
            await super().start(agent_session, room)
            if self._fail_in_child:
                raise RuntimeError("child setup failed")

    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()
    prior = _TrackingSink("prior")
    session.output.audio = prior

    failing_child = _ChildAvatarSession(sink=_TrackingSink("child-1"), fail_in_child=True)
    with pytest.raises(RuntimeError, match="child setup failed"):
        await failing_child.start(session, room=room)
    assert session.output.audio is prior

    succeeding_child = _ChildAvatarSession(sink=_TrackingSink("child-2"))
    await succeeding_child.start(session, room=room)
    assert session.output.audio is succeeding_child.installed_sink
    await succeeding_child.aclose()
    assert session.output.audio is prior


async def test_chained_avatars_do_not_clobber_newer_avatar() -> None:
    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()
    prior = _TrackingSink("prior")
    session.output.audio = prior

    sink1 = _TrackingSink("avatar-1")
    sink2 = _TrackingSink("avatar-2")
    avatar1 = _FakeAvatarSession(sink=sink1, identity="avatar-1")
    avatar2 = _FakeAvatarSession(sink=sink2, identity="avatar-2")

    await avatar1.start(session, room=room)
    await avatar2.start(session, room=room)
    assert session.output.audio is sink2

    # Closing avatar1 must not clobber avatar2's active sink
    await avatar1.aclose()
    assert session.output.audio is sink2

    # Closing avatar2 restores what was active when avatar2 started
    await avatar2.aclose()
    assert session.output.audio is sink1


async def test_background_task_spawned_in_start_does_not_hijack_binding() -> None:
    gate = asyncio.Event()
    later_sink = _TrackingSink("later")
    bg_tasks: list[asyncio.Task[None]] = []

    class _SpawningAvatarSession(AvatarSession[Any]):
        @property
        def avatar_identity(self) -> str:
            return "spawning-avatar"

        async def start(self, agent_session: AgentSession[Any], room: rtc.Room) -> None:
            await super().start(agent_session, room)

            async def _bg() -> None:
                await gate.wait()
                agent_session.output.audio = later_sink

            bg_tasks.append(asyncio.create_task(_bg()))

    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()
    avatar = _SpawningAvatarSession()
    await avatar.start(session, room=room)

    gate.set()
    await asyncio.gather(*bg_tasks)
    assert session.output.audio is later_sink

    await avatar.aclose()
    assert session.output.audio is later_sink


async def test_subclass_overriding_restore_audio_output_can_defer_handback() -> None:
    class _DeferredAvatarSession(_FakeAvatarSession):
        def _restore_audio_output(self) -> None:
            # Subclass manages its own deferred audio hand-back (e.g. Google Realtime avatar)
            pass

    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()
    avatar_sink = _TrackingSink("deferred-avatar")
    avatar = _DeferredAvatarSession(sink=avatar_sink)

    await avatar.start(session, room=room)
    assert session.output.audio is avatar_sink

    await avatar.aclose()
    # Deferred subclass kept control of output.audio during super().aclose()
    assert session.output.audio is avatar_sink


async def test_avatar_switch_preserves_wrapper_chain_when_started_before_session() -> None:
    """Switching personas (avatar1.aclose() -> avatar2.start()) must preserve
    session-owned wrappers (TranscriptSynchronizer, RecorderAudioOutput) even when
    avatar1 started before AgentSession.start() (prior output was None).
    """
    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()

    sink1 = _TrackingSink("avatar-1", sample_rate=16000)
    avatar1 = _FakeAvatarSession(sink=sink1, identity="avatar-1")
    await avatar1.start(session, room=room)
    assert session.output.audio is sink1

    # Simulate RoomIO.start() wrapping avatar1 in TranscriptSynchronizer and
    # AgentSession.start() wrapping that in RecorderAudioOutput.
    sync_wrapper = _PassthroughWrapper(next_in_chain=sink1, label="TranscriptSynchronizer")
    session.output.audio = sync_wrapper
    recorder_wrapper = _PassthroughWrapper(next_in_chain=sync_wrapper, label="RecorderIO")
    session.output.audio = recorder_wrapper

    proxy = sync_wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)
    assert proxy.next_in_chain is sink1
    assert sync_wrapper.attached is True
    assert recorder_wrapper.attached is True

    started_events: list[PlaybackStartedEvent] = []
    finished_events: list[PlaybackFinishedEvent] = []
    recorder_wrapper.on("playback_started", started_events.append)
    recorder_wrapper.on("playback_finished", finished_events.append)

    # Closing avatar1 detaches the dead sink and sets output.audio = None while
    # parking the wrapper chain for the replacement avatar.
    await avatar1.aclose()
    assert session.output.audio is None
    assert proxy.next_in_chain is None
    assert sink1.attached_calls == sink1.detached_calls
    assert sync_wrapper.attached is False
    assert recorder_wrapper.attached is False

    # Stale events from the detached avatar1 sink must not reach wrappers.
    sink1.on_playback_started(created_at=10.0)
    assert started_events == []

    # Starting avatar2 reattaches the preserved wrapper chain around sink2.
    sink2 = _TrackingSink("avatar-2", sample_rate=24000)
    avatar2 = _FakeAvatarSession(sink=sink2, identity="avatar-2")
    await avatar2.start(session, room=room)

    assert session.output.audio is recorder_wrapper
    assert recorder_wrapper.next_in_chain is sync_wrapper
    assert sync_wrapper.next_in_chain is proxy
    assert proxy.next_in_chain is sink2
    assert sync_wrapper.attached is True
    assert recorder_wrapper.attached is True
    assert sink2.attached_calls == 1
    assert sink2.detached_calls == 0
    assert session.output.audio.sample_rate == 24000

    # Audio frames and playback events flow end-to-end through the preserved wrappers to sink2.
    frame = _silence(duration_s=0.05, sample_rate=24000)
    await session.output.audio.capture_frame(frame)
    session.output.audio.flush()
    assert len(recorder_wrapper.captured_frames) == 1
    assert len(sync_wrapper.captured_frames) == 1
    assert len(sink2.captured_frames) == 1
    assert sink1.captured_frames == []

    sink2.on_playback_started(created_at=20.0)
    sink2.on_playback_finished(playback_position=0.05, interrupted=False)
    assert [ev.created_at for ev in started_events] == [20.0]
    assert len(finished_events) == 1
    assert finished_events[0].playback_position == pytest.approx(0.05)

    # Closing avatar2 detaches sink2 and parks the chain cleanly again for a 3rd avatar.
    await avatar2.aclose()
    assert session.output.audio is None
    assert proxy.next_in_chain is None
    assert sink2.detached_calls == 1

    sink3 = _TrackingSink("avatar-3", sample_rate=16000)
    avatar3 = _FakeAvatarSession(sink=sink3, identity="avatar-3")
    await avatar3.start(session, room=room)
    assert session.output.audio is recorder_wrapper
    assert proxy.next_in_chain is sink3
    assert sink3.attached_calls == 1

    await avatar3.aclose()
    assert session.output.audio is None
    assert proxy.next_in_chain is None
    assert sink3.detached_calls == 1


async def test_failed_avatar_switch_reparks_wrapper_chain_for_retry() -> None:
    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()

    sink1 = _TrackingSink("avatar-1")
    avatar1 = _FakeAvatarSession(sink=sink1, identity="avatar-1")
    await avatar1.start(session, room=room)

    wrapper = _PassthroughWrapper(next_in_chain=sink1, label="TranscriptSynchronizer")
    session.output.audio = wrapper
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    await avatar1.aclose()
    assert session.output.audio is None
    assert proxy.next_in_chain is None

    # Replacement avatar binds sink2 (unparking wrapper) and then fails.
    sink2 = _TrackingSink("avatar-2")
    avatar2 = _FakeAvatarSession(
        sink=sink2,
        identity="avatar-2",
        fail_after_bind=RuntimeError("provider error"),
    )
    with pytest.raises(RuntimeError, match="provider error"):
        await avatar2.start(session, room=room)

    assert session.output.audio is None
    assert proxy.next_in_chain is None
    assert sink2.detached_calls == 1

    # Retrying with avatar3 still gets the intact wrapper chain.
    sink3 = _TrackingSink("avatar-3")
    avatar3 = _FakeAvatarSession(sink=sink3, identity="avatar-3")
    await avatar3.start(session, room=room)
    assert session.output.audio is wrapper
    assert proxy.next_in_chain is sink3


@pytest.mark.parametrize("clear_with_none", [True, False])
async def test_explicit_audio_assignment_clears_parked_wrapper_chain(
    clear_with_none: bool,
) -> None:
    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()

    sink1 = _TrackingSink("avatar-1")
    avatar1 = _FakeAvatarSession(sink=sink1, identity="avatar-1")
    await avatar1.start(session, room=room)

    wrapper = _PassthroughWrapper(next_in_chain=sink1)
    session.output.audio = wrapper
    await avatar1.aclose()
    assert session.output.audio is None

    if clear_with_none:
        # e.g. AgentSession.aclose() explicitly clears output.audio = None
        session.output.audio = None
        sink2 = _TrackingSink("avatar-2")
        avatar2 = _FakeAvatarSession(sink=sink2, identity="avatar-2")
        await avatar2.start(session, room=room)
        # Closed session's parked wrappers must not be resurrected
        assert session.output.audio is sink2
    else:
        # e.g. RoomIO.start() installs its own audio output fallback
        room_audio = _TrackingSink("room-audio")
        session.output.audio = room_audio
        assert session.output.audio is room_audio


async def test_parked_wrapper_handles_inflight_audio_and_detached_calls() -> None:
    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()

    # Case 1: flushed segment still pending playout when avatar1 closes.
    sink1 = _TrackingSink("avatar-1")
    avatar1 = _FakeAvatarSession(sink=sink1, identity="avatar-1")
    await avatar1.start(session, room=room)

    wrapper = _PassthroughWrapper(next_in_chain=sink1)
    session.output.audio = wrapper
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    await wrapper.capture_frame(_silence(duration_s=0.1))
    wrapper.flush()
    assert sink1.flush_calls == 1

    await avatar1.aclose()
    assert session.output.audio is None
    assert proxy.next_in_chain is None
    assert sink1.clear_calls == 1

    # Pending wait_for_playout() must finish immediately as interrupted rather than hanging.
    ev = await asyncio.wait_for(wrapper.wait_for_playout(), timeout=0.5)
    assert ev.interrupted is True

    # Detached proxy properties and calls must not crash or forward to dead sink1.
    assert wrapper.sample_rate is None
    assert wrapper.can_pause is False
    frames_before = len(sink1.captured_frames)
    await wrapper.capture_frame(_silence(duration_s=0.05))
    wrapper.flush()
    assert len(sink1.captured_frames) == frames_before
    ev2 = await asyncio.wait_for(wrapper.wait_for_playout(), timeout=0.5)
    assert ev2.interrupted is True

    # clear_buffer() on a detached proxy with a mid-capture segment must also finish cleanly.
    await wrapper.capture_frame(_silence(duration_s=0.05))
    wrapper.clear_buffer()
    wrapper.flush()
    ev3 = await asyncio.wait_for(wrapper.wait_for_playout(), timeout=0.5)
    assert ev3.interrupted is True


async def test_avatar_switch_preserves_audio_disabled_state_across_parking() -> None:
    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()

    sink1 = _TrackingSink("avatar-1")
    avatar1 = _FakeAvatarSession(sink=sink1, identity="avatar-1")
    await avatar1.start(session, room=room)

    wrapper = _PassthroughWrapper(next_in_chain=sink1)
    session.output.audio = wrapper
    proxy = wrapper.next_in_chain
    assert isinstance(proxy, _AudioSinkProxy)

    await avatar1.aclose()
    assert session.output.audio is None

    session.output.set_audio_enabled(False)

    sink2 = _TrackingSink("avatar-2")
    avatar2 = _FakeAvatarSession(sink=sink2, identity="avatar-2")
    await avatar2.start(session, room=room)

    assert session.output.audio is wrapper
    assert proxy.next_in_chain is sink2
    assert wrapper.attached is False
    assert sink2.attached_calls == 0

    session.output.set_audio_enabled(True)
    assert wrapper.attached is True
    assert sink2.attached_calls == 1


@pytest.mark.parametrize("prior_mode", ["none", "bare", "wrapped", "wrapped_after_start"])
async def test_rejected_restart_before_binding_preserves_active_avatar(prior_mode: str) -> None:
    """Calling start() a second time on an already-started AvatarSession whose guard
    raises before rebinding must not detach or silence the active avatar, and a later
    aclose() must still restore the original audio output cleanly.
    """

    class _SingleStartAvatarSession(AvatarSession[Any]):
        def __init__(self, sink: AudioOutput) -> None:
            super().__init__()
            self._sink = sink
            self._started = False

        @property
        def avatar_identity(self) -> str:
            return "single-start-avatar"

        async def start(self, agent_session: AgentSession[Any], room: rtc.Room) -> None:
            if self._started:
                raise RuntimeError("AvatarSession.start() may only be called once per instance")
            await super().start(agent_session, room)
            self._started = True
            agent_session.output.replace_audio_tail(self._sink)

    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()
    prior_leaf = _TrackingSink("prior")
    wrapper: _PassthroughWrapper | None = None

    if prior_mode == "bare":
        session.output.audio = prior_leaf
    elif prior_mode == "wrapped":
        wrapper = _PassthroughWrapper(next_in_chain=prior_leaf)
        session.output.audio = wrapper

    avatar_sink = _TrackingSink("active-avatar")
    avatar = _SingleStartAvatarSession(sink=avatar_sink)
    await avatar.start(session, room=room)

    if prior_mode == "wrapped_after_start":
        wrapper = _PassthroughWrapper(next_in_chain=avatar_sink)
        session.output.audio = wrapper

    detached_before_restart = avatar_sink.detached_calls

    with pytest.raises(RuntimeError, match="only be called once"):
        await avatar.start(session, room=room)

    # Active avatar sink must remain untouched and uninterrupted.
    assert avatar_sink.detached_calls == detached_before_restart
    if prior_mode in ("none", "bare"):
        assert session.output.audio is avatar_sink
    else:
        assert wrapper is not None
        assert session.output.audio is wrapper
        proxy = wrapper.next_in_chain
        assert isinstance(proxy, _AudioSinkProxy)
        assert proxy.next_in_chain is avatar_sink

    # Later aclose() must still restore the original audio output cleanly.
    await avatar.aclose()
    assert avatar_sink.detached_calls == detached_before_restart + 1
    if prior_mode == "none":
        assert session.output.audio is None
    elif prior_mode == "bare":
        assert session.output.audio is prior_leaf
    elif prior_mode == "wrapped":
        assert wrapper is not None
        assert session.output.audio is wrapper
        proxy = wrapper.next_in_chain
        assert isinstance(proxy, _AudioSinkProxy)
        assert proxy.next_in_chain is prior_leaf
    else:
        assert session.output.audio is None
        assert wrapper is not None
        proxy = wrapper.next_in_chain
        assert isinstance(proxy, _AudioSinkProxy)
        assert proxy.next_in_chain is None


@pytest.mark.parametrize("wrapped", [False, True])
async def test_failed_restart_after_rebinding_rolls_back_only_failed_attempt(
    wrapped: bool,
) -> None:
    """If a second start() on the same AvatarSession installs a new sink and then fails,
    rollback must restore only the first start's active sink, while keeping the original
    binding so a subsequent aclose() still restores the pre-avatar audio output.
    """

    class _RestartableAvatarSession(AvatarSession[Any]):
        def __init__(self, sinks: list[AudioOutput]) -> None:
            super().__init__()
            self._sinks = iter(sinks)
            self.fail_next = False

        @property
        def avatar_identity(self) -> str:
            return "restartable-avatar"

        async def start(self, agent_session: AgentSession[Any], room: rtc.Room) -> None:
            await super().start(agent_session, room)
            sink = next(self._sinks)
            agent_session.output.replace_audio_tail(sink)
            if self.fail_next:
                raise RuntimeError("restart failed after bind")

    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()
    prior_leaf = _TrackingSink("prior")
    wrapper: _PassthroughWrapper | None = None
    if wrapped:
        wrapper = _PassthroughWrapper(next_in_chain=prior_leaf)
        session.output.audio = wrapper
    else:
        session.output.audio = prior_leaf

    sink1 = _TrackingSink("avatar-sink-1")
    sink2 = _TrackingSink("avatar-sink-2")
    avatar = _RestartableAvatarSession([sink1, sink2])

    await avatar.start(session, room=room)
    avatar.fail_next = True
    with pytest.raises(RuntimeError, match="restart failed after bind"):
        await avatar.start(session, room=room)

    # Failed 2nd start rolled back sink2 -> sink1 (not all the way to prior_leaf).
    assert sink2.detached_calls == 1
    if wrapped:
        assert wrapper is not None
        assert session.output.audio is wrapper
        proxy = wrapper.next_in_chain
        assert isinstance(proxy, _AudioSinkProxy)
        assert proxy.next_in_chain is sink1
    else:
        assert session.output.audio is sink1

    # Subsequent aclose() still restores the original pre-avatar prior_leaf.
    await avatar.aclose()
    if wrapped:
        assert wrapper is not None
        assert session.output.audio is wrapper
        proxy = wrapper.next_in_chain
        assert isinstance(proxy, _AudioSinkProxy)
        assert proxy.next_in_chain is prior_leaf
    else:
        assert session.output.audio is prior_leaf


async def test_concurrent_rejected_restart_during_inflight_start_preserves_first_start() -> None:
    bound = asyncio.Event()
    finish = asyncio.Event()

    class _GuardedAsyncAvatarSession(AvatarSession[Any]):
        def __init__(self, sink: AudioOutput) -> None:
            super().__init__()
            self._sink = sink
            self._starting = False

        @property
        def avatar_identity(self) -> str:
            return "concurrent-avatar"

        async def start(self, agent_session: AgentSession[Any], room: rtc.Room) -> None:
            if self._starting:
                raise RuntimeError("start already in progress")
            self._starting = True
            await super().start(agent_session, room)
            agent_session.output.replace_audio_tail(self._sink)
            bound.set()
            await finish.wait()

    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()
    prior = _TrackingSink("prior")
    session.output.audio = prior

    sink1 = _TrackingSink("avatar-1")
    avatar = _GuardedAsyncAvatarSession(sink1)

    first_task = asyncio.create_task(avatar.start(session, room=room))
    await bound.wait()
    assert session.output.audio is sink1

    with pytest.raises(RuntimeError, match="start already in progress"):
        await avatar.start(session, room=room)

    # First start's binding must remain intact while it finishes.
    assert session.output.audio is sink1
    assert sink1.detached_calls == 0

    finish.set()
    await first_task
    assert session.output.audio is sink1

    await avatar.aclose()
    assert session.output.audio is prior


async def test_failed_restart_calling_aclose_internally_restores_original_prior() -> None:
    """If a second start() rebinds and calls self.aclose() inside its error handler,
    aclose() must collapse the pending and committed bindings and restore the original
    pre-avatar output rather than leaving the superseded first sink attached.
    """

    class _ClosingRestartAvatarSession(AvatarSession[Any]):
        def __init__(self, sinks: list[AudioOutput]) -> None:
            super().__init__()
            self._sinks = iter(sinks)
            self.fail_next = False

        @property
        def avatar_identity(self) -> str:
            return "closing-restart-avatar"

        async def start(self, agent_session: AgentSession[Any], room: rtc.Room) -> None:
            await super().start(agent_session, room)
            sink = next(self._sinks)
            agent_session.output.replace_audio_tail(sink)
            if self.fail_next:
                try:
                    raise RuntimeError("restart fatal error")
                except BaseException:
                    await self.aclose()
                    raise

    session: AgentSession[Any] = AgentSession(vad=None)
    room = rtc.Room()
    prior = _TrackingSink("prior")
    session.output.audio = prior

    sink1 = _TrackingSink("sink-1")
    sink2 = _TrackingSink("sink-2")
    avatar = _ClosingRestartAvatarSession([sink1, sink2])

    await avatar.start(session, room=room)
    assert session.output.audio is sink1

    avatar.fail_next = True
    with pytest.raises(RuntimeError, match="restart fatal error"):
        await avatar.start(session, room=room)

    assert session.output.audio is prior
    await avatar.aclose()
    assert session.output.audio is prior


async def test_persona_switch_reattach_before_old_flush_does_not_stall_datastream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces a persona switch (avatar1.aclose() -> avatar2.start()) that
    reattaches the wrapper chain around a new DataStreamAudioOutput before the
    interrupted speech's forwarding task calls flush() / clear_buffer().
    """
    room = MagicMock()
    room.isconnected.return_value = True
    room.remote_participants = {"tavus": MagicMock(), "lemonslice": MagicMock()}
    room.local_participant._rpc_handlers = {}
    room.local_participant.perform_rpc = AsyncMock(return_value="")
    writer = MagicMock(spec=rtc.ByteStreamWriter)
    writer.write = AsyncMock()
    writer.aclose = AsyncMock()
    room.local_participant.stream_bytes = AsyncMock(return_value=writer)
    monkeypatch.setattr(
        "livekit.agents.voice.avatar._datastream_io.utils.wait_for_participant", AsyncMock()
    )
    monkeypatch.setattr(
        "livekit.agents.voice.avatar._types.utils.wait_for_participant", AsyncMock()
    )
    monkeypatch.setattr(
        "livekit.agents.voice.avatar._types.utils.wait_for_track_publication", AsyncMock()
    )

    ds1 = DataStreamAudioOutput(room, destination_identity="tavus", clear_buffer_timeout=None)
    ds2 = DataStreamAudioOutput(room, destination_identity="lemonslice", clear_buffer_timeout=None)
    await ds1._start_task()
    await ds2._start_task()

    session: AgentSession[Any] = AgentSession(vad=None)
    avatar1 = _FakeAvatarSession(sink=ds1, identity="tavus")
    avatar2 = _FakeAvatarSession(sink=ds2, identity="lemonslice")

    try:
        await avatar1.start(session, room=room)
        wrapper = _PassthroughWrapper(next_in_chain=ds1, label="TranscriptSynchronizer")
        session.output.audio = wrapper
        proxy = wrapper.next_in_chain
        assert isinstance(proxy, _AudioSinkProxy)

        # Old speech starts streaming on avatar1 (Tavus).
        with patch("livekit.agents.voice.avatar._datastream_io.time.time", return_value=100.0):
            await wrapper.capture_frame(_silence(duration_s=1.0))

        # Persona switch closes avatar1 and starts avatar2 before the old forwarding
        # task finishes closing its TTS stream and flushes.
        with patch("livekit.agents.voice.io.time.time", return_value=100.4):
            await avatar1.aclose()
        assert session.output.audio is None
        assert proxy.next_in_chain is None

        await avatar2.start(session, room=room)
        assert session.output.audio is wrapper
        assert proxy.next_in_chain is ds2

        # Old forwarding task cleanup flushes + clears without sending any frames to ds2.
        wrapper.flush()
        wrapper.clear_buffer()

        ev = await asyncio.wait_for(wrapper.wait_for_playout(), timeout=0.5)
        assert ev.interrupted is True
        assert ev.playback_position == pytest.approx(0.4)

        # Next persona's greeting plays out cleanly on ds2.
        await wrapper.capture_frame(_silence(duration_s=0.2))
        wrapper.flush()
        rpc = MagicMock(spec=rtc.RpcInvocationData)
        rpc.caller_identity = "lemonslice"
        rpc.payload = json.dumps({"playback_position": 0.2, "interrupted": False})
        assert ds2._handle_playback_finished(rpc) == "ok"

        ev2 = await asyncio.wait_for(wrapper.wait_for_playout(), timeout=0.5)
        assert ev2.interrupted is False
        assert ev2.playback_position == pytest.approx(0.2)
    finally:
        await avatar1.aclose()
        await avatar2.aclose()
        await asyncio.gather(*ds1._tasks, *ds2._tasks, return_exceptions=True)
        DataStreamAudioOutput._playback_finished_handlers.pop("tavus", None)
        DataStreamAudioOutput._playback_finished_handlers.pop("lemonslice", None)


async def test_persona_switch_with_recorder_and_synchronizer_unblocks_next_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full wrapper stack (RecorderAudioOutput -> TranscriptSynchronizer -> _AudioSinkProxy
    -> DataStreamAudioOutput) across a persona switch where replacement attaches before
    the interrupted speech flushes.
    """
    room = MagicMock()
    room.isconnected.return_value = True
    room.remote_participants = {"tavus": MagicMock(), "lemonslice": MagicMock()}
    room.local_participant._rpc_handlers = {}
    room.local_participant.perform_rpc = AsyncMock(return_value="")
    writer = MagicMock(spec=rtc.ByteStreamWriter)
    writer.write = AsyncMock()
    writer.aclose = AsyncMock()
    room.local_participant.stream_bytes = AsyncMock(return_value=writer)
    monkeypatch.setattr(
        "livekit.agents.voice.avatar._datastream_io.utils.wait_for_participant", AsyncMock()
    )
    monkeypatch.setattr(
        "livekit.agents.voice.avatar._types.utils.wait_for_participant", AsyncMock()
    )
    monkeypatch.setattr(
        "livekit.agents.voice.avatar._types.utils.wait_for_track_publication", AsyncMock()
    )

    ds1 = DataStreamAudioOutput(room, destination_identity="tavus", clear_buffer_timeout=None)
    ds2 = DataStreamAudioOutput(room, destination_identity="lemonslice", clear_buffer_timeout=None)
    await ds1._start_task()
    await ds2._start_task()

    session: AgentSession[Any] = AgentSession(vad=None)
    avatar1 = _FakeAvatarSession(sink=ds1, identity="tavus")
    avatar2 = _FakeAvatarSession(sink=ds2, identity="lemonslice")
    text_out = FakeTextOutput()
    placed: list[tuple[float, rtc.AudioFrame]] = []
    sync: TranscriptSynchronizer | None = None

    try:
        await avatar1.start(session, room=room)
        sync = TranscriptSynchronizer(next_in_chain_audio=ds1, next_in_chain_text=text_out)
        recorder = RecorderAudioOutput(
            recording_io=MagicMock(recording=True, _encoding=True),
            audio_output=sync.audio_output,
            on_played=lambda started_at, frame: placed.append((started_at, frame)),
        )
        session.output.transcription = sync.text_output
        session.output.audio = recorder

        # Old reply starts streaming text + audio on tavus.
        await sync.text_output.capture_text("old persona reply")
        with patch("livekit.agents.voice.avatar._datastream_io.time.time", return_value=100.0):
            await recorder.capture_frame(_silence(duration_s=1.0))

        # Switch personas before old forwarding task flushes.
        with patch("livekit.agents.voice.io.time.time", return_value=100.4):
            await avatar1.aclose()
        assert session.output.audio is None

        await avatar2.start(session, room=room)
        assert session.output.audio is recorder

        # Old forwarding task finishes cleanup without sending frames to ds2.
        sync.text_output.flush()
        recorder.flush()
        recorder.clear_buffer()

        ev = await asyncio.wait_for(recorder.wait_for_playout(), timeout=0.5)
        assert ev.interrupted is True
        assert ev.playback_position == pytest.approx(0.4)
        assert recorder.pending_since is None
        assert len(placed) == 1
        assert placed[0][1].duration == pytest.approx(0.4)

        # Next persona's greeting flows through synchronizer + recorder to ds2 cleanly.
        await sync.barrier()
        await sync.text_output.capture_text("hello from lemonslice")
        sync.text_output.flush()
        await recorder.capture_frame(_silence(duration_s=0.2))
        recorder.flush()

        rpc = MagicMock(spec=rtc.RpcInvocationData)
        rpc.caller_identity = "lemonslice"
        rpc.payload = json.dumps({"playback_position": 0.2, "interrupted": False})
        assert ds2._handle_playback_finished(rpc) == "ok"

        ev2 = await asyncio.wait_for(recorder.wait_for_playout(), timeout=0.5)
        assert ev2.interrupted is False
        assert ev2.playback_position == pytest.approx(0.2)
        await sync.barrier()
        assert "hello from lemonslice" in "".join(text_out._messages)
    finally:
        await avatar1.aclose()
        await avatar2.aclose()
        if sync is not None:
            await sync.aclose()
        await asyncio.gather(*ds1._tasks, *ds2._tasks, return_exceptions=True)
        DataStreamAudioOutput._playback_finished_handlers.pop("tavus", None)
        DataStreamAudioOutput._playback_finished_handlers.pop("lemonslice", None)
