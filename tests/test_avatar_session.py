from __future__ import annotations

import asyncio
from typing import Any

import pytest

from livekit import rtc
from livekit.agents.voice import AgentSession
from livekit.agents.voice.avatar import AvatarSession, DataStreamAudioOutput
from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities, _AudioSinkProxy

pytestmark = pytest.mark.unit


class _TrackingSink(AudioOutput):
    """Leaf sink that tracks attach/detach lifecycle notifications."""

    def __init__(self, label: str = "TrackingSink") -> None:
        super().__init__(label=label, capabilities=AudioOutputCapabilities(pause=True))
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


class _PassthroughWrapper(AudioOutput):
    """Wrapper that triggers _AudioSinkProxy auto-wrapping over a bare leaf."""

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
