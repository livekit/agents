from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest

from livekit import rtc
from livekit.agents import NOT_GIVEN, Agent, AgentSession, utils
from livekit.agents.types import TOPIC_CHAT
from livekit.agents.voice.io import PlaybackFinishedEvent
from livekit.agents.voice.room_io._input import (
    _ParticipantAudioInputStream,
    _ParticipantInputStream,
)
from livekit.agents.voice.room_io._output import (
    _ParticipantAudioOutput,
    _ParticipantLegacyTranscriptionOutput,
    _ParticipantStreamTranscriptionOutput,
    _ParticipantTranscriptionOutput,
)
from livekit.agents.voice.room_io.room_io import RoomIO
from livekit.agents.voice.room_io.types import (
    AudioInputOptions,
    AudioOutputOptions,
    NoiseCancellationParams,
    RoomOptions,
    TextInputEvent,
)
from livekit.rtc._proto.track_pb2 import AudioTrackFeature

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]

# -- helpers ------------------------------------------------------------------


class _FakeRoom:
    def __init__(self) -> None:
        self._events: dict[str, list[Callable[..., None]]] = defaultdict(list)
        self.remote_participants: dict[str, object] = {}
        self.local_participant = SimpleNamespace(identity="local")
        self.name = "test-room"
        self._token = "test-token"
        self._server_url = "wss://test.livekit.cloud"
        self.connected = True

    def on(self, event: str, callback: Callable[..., None]) -> None:
        self._events[event].append(callback)

    def off(self, event: str, callback: Callable[..., None]) -> None:
        callbacks = self._events[event]
        callbacks.remove(callback)
        if not callbacks:
            self._events.pop(event, None)

    def emit(self, event: str, *args: object) -> None:
        for callback in list(self._events.get(event, [])):
            callback(*args)

    def listener_count(self, event: str) -> int:
        return len(self._events.get(event, []))

    def isconnected(self) -> bool:
        return self.connected

    def register_text_stream_handler(self, topic: str, callback: Callable[..., None]) -> None:
        self.on(f"text:{topic}", callback)

    def unregister_text_stream_handler(self, topic: str) -> None:
        self._events.pop(f"text:{topic}", None)


class _MockAudioStream:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.ended = asyncio.Event()

    def __aiter__(self):
        return self

    async def __anext__(self):
        self.started.set()
        await self.ended.wait()
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.end()

    def end(self) -> None:
        if self.ended.is_set():
            return
        self.ended.set()


class _NonClosingMockAudioStream(_MockAudioStream):
    async def aclose(self) -> None:
        pass


class _MockFrameProcessor(rtc.FrameProcessor[rtc.AudioFrame]):
    def __init__(self) -> None:
        self._enabled = True
        self.stream_info_calls: list[dict[str, str]] = []
        self.credentials_calls: list[dict[str, str]] = []
        self.close_calls: int = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._enabled = value

    def _on_stream_info_updated(
        self, *, room_name: str, participant_identity: str, publication_sid: str
    ) -> None:
        self.stream_info_calls.append(
            {
                "room_name": room_name,
                "participant_identity": participant_identity,
                "publication_sid": publication_sid,
            }
        )

    def _on_credentials_updated(self, *, token: str, url: str) -> None:
        self.credentials_calls.append({"token": token, "url": url})

    def _process(self, frame: rtc.AudioFrame) -> rtc.AudioFrame:
        return frame

    def _close(self) -> None:
        self.close_calls += 1


class _NoopAudioInputStream(_ParticipantInputStream[rtc.AudioFrame]):
    def __init__(self, room: _FakeRoom) -> None:
        super().__init__(room, track_source=rtc.TrackSource.SOURCE_MICROPHONE)

    def _create_stream(
        self, track: rtc.RemoteTrack, participant: rtc.Participant
    ) -> rtc.AudioStream:
        raise AssertionError("_create_stream should not be called in teardown tests")


class _FakeWriter:
    def __init__(self) -> None:
        self.close_calls = 0
        self.chunks: list[str] = []

    async def write(self, text: str) -> None:
        self.chunks.append(text)

    async def aclose(self, attributes: dict[str, str] | None = None) -> None:
        self.close_calls += 1


def _fake_remote(
    identity: str,
    *,
    client_protocol: int = 0,
    kind: rtc.ParticipantKind.ValueType = rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD,
    on_behalf: str | None = None,
) -> SimpleNamespace:
    """A remote participant stand-in for the legacy-transcription gate.

    `attributes` must be a real dict -- the gate calls `.get` on it -- and
    `client_protocol` is read off `_info`, matching livekit-rtc's private shape.
    """
    attributes: dict[str, str] = {}
    if on_behalf is not None:
        attributes["lk.publish_on_behalf"] = on_behalf
    return SimpleNamespace(
        identity=identity,
        kind=kind,
        attributes=attributes,
        _info=SimpleNamespace(client_protocol=client_protocol),
    )


def _make_legacy_output(
    room: _FakeRoom,
    *,
    participant_identity: str = "agent",
) -> _ParticipantLegacyTranscriptionOutput:
    """A legacy sink wired up without going through `set_participant`, which would walk
    `track_publications` that the fakes do not have."""
    output = _ParticipantLegacyTranscriptionOutput(room=room, participant=None)
    output._participant_identity = participant_identity
    output._represented_by = participant_identity
    output._track_id = "TR_legacy"
    return output


async def _capture_and_flush(output: _ParticipantLegacyTranscriptionOutput, text: str) -> None:
    await output.capture_text(text)
    output.flush()
    if output._flush_task is not None:
        await output._flush_task


def _make_track_available_args(
    identity: str = "test-user", sid: str = "TR_123"
) -> tuple[MagicMock, MagicMock, MagicMock]:
    track = MagicMock()
    track.sid = sid
    publication = MagicMock()
    publication.source = rtc.TrackSource.SOURCE_MICROPHONE
    publication.sid = sid
    publication.track = track
    publication.subscribed = True
    publication.audio_features = []
    participant = MagicMock()
    participant.identity = identity
    participant.track_publications = {sid: publication}
    return track, publication, participant


def _make_audio_input_stream(
    room: _FakeRoom,
    noise_cancellation,
) -> _ParticipantAudioInputStream:
    return _ParticipantAudioInputStream(
        room,
        sample_rate=24000,
        num_channels=1,
        noise_cancellation=noise_cancellation,
        auto_gain_control=False,
        pre_connect_audio_handler=None,
    )


# -- teardown tests -----------------------------------------------------------


@pytest.mark.asyncio
async def test_participant_input_stream_aclose_unregisters_track_events() -> None:
    room = _FakeRoom()
    stream = _NoopAudioInputStream(room)

    assert room.listener_count("track_subscribed") == 1
    assert room.listener_count("track_unsubscribed") == 1
    assert room.listener_count("track_unpublished") == 1

    await stream.aclose()

    assert room.listener_count("track_subscribed") == 0
    assert room.listener_count("track_unsubscribed") == 0
    assert room.listener_count("track_unpublished") == 0


@pytest.mark.asyncio
async def test_audio_input_aclose_cancels_superseded_forward_task() -> None:
    room = _FakeRoom()
    audio_input = _make_audio_input_stream(room, noise_cancellation=None)
    audio_input.set_participant("test-user")
    old_track, publication, participant = _make_track_available_args()
    new_track = MagicMock()
    old_stream = _NonClosingMockAudioStream()
    new_stream = _MockAudioStream()

    with patch(
        "livekit.rtc.AudioStream.from_track",
        side_effect=[old_stream, new_stream],
    ):
        assert audio_input._on_track_available(old_track, publication, participant)
        await asyncio.wait_for(old_stream.started.wait(), timeout=1)
        old_forward_task = audio_input._forward_atask
        assert old_forward_task is not None

        publication.track = new_track
        assert audio_input._on_track_available(new_track, publication, participant)
        await audio_input.aclose()

    old_forward_task_done = old_forward_task.done()
    if not old_forward_task_done:
        await utils.aio.cancel_and_wait(old_forward_task)
    assert old_forward_task_done


@pytest.mark.asyncio
async def test_transcription_output_aclose_unregisters_and_closes_resources() -> None:
    room = _FakeRoom()
    output = _ParticipantTranscriptionOutput(room=room, participant=None)
    legacy_output, stream_output = output._ParticipantTranscriptionOutput__outputs

    legacy_output._flush_task = asyncio.create_task(asyncio.sleep(0))
    writer = _FakeWriter()
    stream_output._writer = writer

    assert room.listener_count("track_published") == 2
    assert room.listener_count("local_track_published") == 2

    await output.aclose()
    await output.aclose()

    assert room.listener_count("track_published") == 0
    assert room.listener_count("local_track_published") == 0
    assert legacy_output._flush_task is not None and legacy_output._flush_task.done()
    assert writer.close_calls == 1


@pytest.mark.asyncio
async def test_transcription_output_holds_text_until_it_has_a_participant() -> None:
    room = _FakeRoom()
    writer = _FakeWriter()
    room.local_participant.stream_text = AsyncMock(return_value=writer)
    room.local_participant.track_publications = {}
    output = _ParticipantTranscriptionOutput(room=room, participant=None)

    capture = asyncio.create_task(output.capture_text("hello"))
    await asyncio.sleep(1.0)
    assert not capture.done()

    output.set_participant("local")
    await capture
    assert "".join(writer.chunks) == "hello"

    # one-shot gate: clearing the participant later drops text instead of blocking again
    output.set_participant(None)
    await output.capture_text("dropped")
    assert "".join(writer.chunks) == "hello"
    await output.aclose()


@pytest.mark.asyncio
async def test_update_agent_state_speaking_before_room_connects() -> None:
    class _UnconnectedRoom(_FakeRoom):
        def __init__(self) -> None:
            super().__init__()
            self.connected = False

        @property
        def local_participant(self) -> object:
            raise Exception("cannot access local participant before connecting")

        @local_participant.setter
        def local_participant(self, _: object) -> None:
            pass

    room = _UnconnectedRoom()
    async with AgentSession(vad=None, turn_handling={"turn_detection": None}) as session:
        await session.start(
            Agent(instructions="test"),
            room=room,  # type: ignore[arg-type]
            session_host=False,
            room_options=RoomOptions(
                audio_input=False,
                audio_output=False,
                text_input=False,
                text_output=False,
            ),
        )
        session._update_agent_state("speaking")
        assert session.agent_state == "speaking"


@pytest.mark.asyncio
async def test_transcription_output_strips_markup_but_keeps_links() -> None:
    room = _FakeRoom()
    writer = _FakeWriter()
    room.local_participant.stream_text = AsyncMock(return_value=writer)

    output = _ParticipantStreamTranscriptionOutput(room=room, participant="agent")
    await output.capture_text(
        '<expr type="expression" label="happy"/>See [the docs](https://docs.livekit.io)'
    )
    output.flush()
    assert output._flush_atask is not None
    await output._flush_atask

    published = "".join(writer.chunks)
    # markup is removed; a markdown link is prose and must reach the user intact
    assert "<expr" not in published
    assert "[the docs](https://docs.livekit.io)" in published


@pytest.mark.asyncio
async def test_rpc_tracing_is_installed_when_the_room_connects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A session may start on a room that connects later (ctx.connect() after session.start(),
    or a room the user connects). Tracing goes in on the connected transition, not only when
    the room is already up at start(); install is idempotent so a reconnect is harmless."""
    from livekit.agents.voice.room_io import room_io as room_io_mod

    install = MagicMock(return_value=True)
    monkeypatch.setattr(room_io_mod.rpc_tracing, "install", install)

    room = _FakeRoom()
    room.connected = False
    agent_session = SimpleNamespace(
        off=MagicMock(),
        input=SimpleNamespace(audio=None, video=None),
        output=SimpleNamespace(audio=None, transcription=None),
    )
    room_io = RoomIO(agent_session, room)

    room_io._on_connection_state_changed(rtc.ConnectionState.CONN_DISCONNECTED)
    install.assert_not_called()
    assert not room_io._room_connected_fut.done()

    room.connected = True
    room_io._on_connection_state_changed(rtc.ConnectionState.CONN_CONNECTED)
    install.assert_called_once_with(room.local_participant)
    assert room_io._room_connected_fut.done()

    room_io._on_connection_state_changed(rtc.ConnectionState.CONN_CONNECTED)  # reconnected
    assert install.call_count == 2  # same singleton each time; the SDK dedups by identity


async def test_roomio_aclose_unregisters_disconnect_and_closes_transcription_outputs() -> None:
    room = _FakeRoom()
    agent_session = SimpleNamespace(
        off=MagicMock(),
        input=SimpleNamespace(audio=None, video=None),
        output=SimpleNamespace(audio=None, transcription=None),
    )
    room_io = RoomIO(agent_session, room)

    room.on("participant_connected", room_io._on_participant_connected)
    room.on("connection_state_changed", room_io._on_connection_state_changed)
    room.on("participant_disconnected", room_io._on_participant_disconnected)
    room.on("sip_dtmf_received", room_io._on_sip_dtmf_received)

    order: list[str] = []

    async def _mark(name: str) -> None:
        order.append(name)

    async def _close_sync() -> None:
        await _mark("sync")

    async def _close_user() -> None:
        await _mark("user")

    async def _close_agent() -> None:
        await _mark("agent")

    room_io._tr_synchronizer = SimpleNamespace(aclose=AsyncMock(side_effect=_close_sync))
    room_io._user_tr_output = SimpleNamespace(aclose=AsyncMock(side_effect=_close_user))
    room_io._agent_tr_output = SimpleNamespace(aclose=AsyncMock(side_effect=_close_agent))

    assert room.listener_count("participant_disconnected") == 1

    await room_io.aclose()

    assert room.listener_count("participant_connected") == 0
    assert room.listener_count("connection_state_changed") == 0
    assert room.listener_count("participant_disconnected") == 0
    assert room.listener_count("sip_dtmf_received") == 0
    assert order == ["sync", "user", "agent"]
    room_io._tr_synchronizer.aclose.assert_awaited_once()
    room_io._user_tr_output.aclose.assert_awaited_once()
    room_io._agent_tr_output.aclose.assert_awaited_once()


@pytest.mark.parametrize(
    ("participant_identity", "link_state", "sender_identity", "accepted"),
    [
        ("Alice", "pre_link", "Bob", False),
        ("Alice", "pre_link", "Alice", True),
        ("Alice", "linked", "Bob", False),
        ("Alice", "linked", "Alice", True),
        ("Alice", "disconnected", "Bob", False),
        (None, "pre_link", "Bob", True),
        (None, "linked", "Bob", False),
        (None, "linked", "Alice", True),
        ("Alice", "unset", "Bob", True),
    ],
)
async def test_roomio_chat_participant_filter(
    participant_identity: str | None, link_state: str, sender_identity: str, accepted: bool
) -> None:
    room = _FakeRoom()
    participants = {
        identity: MagicMock(
            spec=rtc.RemoteParticipant,
            identity=identity,
            sid=f"PA_{identity}",
            attributes={},
            kind=rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD,
            disconnect_reason=rtc.DisconnectReason.CLIENT_INITIATED,
        )
        for identity in ("Alice", "Bob")
    }
    agent_session = MagicMock(spec=AgentSession)
    text_input_cb = MagicMock(return_value=None)
    room_io = RoomIO(
        agent_session,
        room,
        options=RoomOptions(
            participant_identity=participant_identity
            if participant_identity is not None
            else NOT_GIVEN,
            audio_input=False,
            audio_output=False,
            text_output=False,
            close_on_disconnect=False,
        ),
    )
    await room_io.start()
    room_io.register_text_input(text_input_cb)
    try:
        await asyncio.sleep(0)
        assert room_io.linked_participant is None
        room.remote_participants[sender_identity] = participants[sender_identity]

        if link_state != "pre_link":
            room.remote_participants["Alice"] = participants["Alice"]
            room.emit("participant_connected", participants["Alice"])
            await asyncio.wait_for(room_io.wait_for_ready(), timeout=1.0)
            assert room_io.linked_participant is participants["Alice"]
        if link_state == "disconnected":
            del room.remote_participants["Alice"]
            room.emit("participant_disconnected", participants["Alice"])
            assert room_io.linked_participant is None
        elif link_state == "unset":
            room_io.unset_participant()
            assert room_io.linked_participant is None

        reader = MagicMock(spec=rtc.TextStreamReader, read_all=AsyncMock(return_value="hello"))
        room.emit(f"text:{TOPIC_CHAT}", reader, sender_identity)
        await asyncio.gather(*room_io._tasks)

        if accepted:
            reader.read_all.assert_awaited_once()
            text_input_cb.assert_called_once_with(
                agent_session,
                TextInputEvent(
                    text="hello", info=reader.info, participant=participants[sender_identity]
                ),
            )
        else:
            text_input_cb.assert_not_called()
            reader.read_all.assert_not_awaited()
    finally:
        await room_io.aclose()


@pytest.mark.parametrize("event_source", ["linked", "other", "unattributed"])
async def test_roomio_dtmf_resets_away_only_for_linked_participant(event_source: str) -> None:
    room = _FakeRoom()
    room.connected = False
    caller = MagicMock(spec=rtc.RemoteParticipant)
    caller.identity = "caller"
    caller.attributes = {}
    caller.kind = rtc.ParticipantKind.PARTICIPANT_KIND_SIP
    other = MagicMock(spec=rtc.RemoteParticipant)
    other.identity = "other"

    async with AgentSession(
        vad=None, turn_handling={"turn_detection": None}, user_away_timeout=3.0
    ) as session:
        await session.start(
            Agent(instructions="Collect DTMF input."),
            room=room,
            session_host=False,
            room_options=RoomOptions(
                audio_input=False,
                audio_output=False,
                text_input=False,
                text_output=False,
            ),
        )
        room.emit("participant_connected", caller)

        sender = (
            None if event_source == "unattributed" else other if event_source == "other" else caller
        )
        digit = rtc.SipDTMF(code=1, digit="1", participant=sender)
        assert room.listener_count("sip_dtmf_received") == 1

        await asyncio.sleep(2.0)
        room.emit("sip_dtmf_received", digit)
        await asyncio.sleep(2.0)
        assert session.user_state == ("listening" if event_source == "linked" else "away")

        await asyncio.sleep(2.0)
        assert session.user_state == "away"
        room.emit("sip_dtmf_received", digit)
        assert session.user_state == ("listening" if event_source == "linked" else "away")

        await asyncio.sleep(4.0)
        assert session.user_state == "away"
        session.room_io.unset_participant()
        room.emit("sip_dtmf_received", digit)
        assert session.user_state == "away"

    assert room.listener_count("sip_dtmf_received") == 0


@pytest.mark.parametrize(
    "unlinked_reason",
    ["before_join", "disconnect", "unset", "switch", "reselect_same", "reselect_other"],
)
async def test_roomio_away_timer_waits_for_linked_participant(unlinked_reason: str) -> None:
    room = _FakeRoom()
    room.local_participant.set_attributes = AsyncMock()
    caller = MagicMock(
        spec=rtc.RemoteParticipant,
        identity="caller",
        sid="PA_caller",
        attributes={},
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_SIP,
        disconnect_reason=rtc.DisconnectReason.CLIENT_INITIATED,
    )
    replacement = MagicMock(
        spec=rtc.RemoteParticipant,
        identity="replacement",
        sid="PA_replacement",
        attributes={},
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_SIP,
    )
    next_participant = (
        caller if unlinked_reason in ("before_join", "disconnect", "reselect_same") else replacement
    )
    if unlinked_reason != "before_join":
        room.remote_participants[caller.identity] = caller
    if unlinked_reason == "reselect_other":
        room.remote_participants[replacement.identity] = replacement

    async with AgentSession(
        vad=None, turn_handling={"turn_detection": None}, user_away_timeout=3.0
    ) as session:
        await session.start(
            Agent(instructions="Collect DTMF input."),
            room=room,
            session_host=False,
            room_options=RoomOptions(
                audio_input=False,
                audio_output=False,
                text_input=False,
                text_output=False,
                close_on_disconnect=False,
            ),
        )
        if unlinked_reason != "before_join":
            await asyncio.wait_for(session.room_io.wait_for_ready(), timeout=1.0)
            await asyncio.sleep(2.0)
            assert session.user_state == "listening"

        if unlinked_reason == "disconnect":
            del room.remote_participants[caller.identity]
            room.emit("participant_disconnected", caller)
        elif unlinked_reason in ("unset", "reselect_same", "reselect_other"):
            session.room_io.unset_participant()
        elif unlinked_reason == "switch":
            session.room_io.set_participant(replacement.identity)

        assert session.room_io.linked_participant is None
        await asyncio.sleep(4.0)
        assert session.user_state == "listening"

        session.reset_away_timer()
        room.emit("sip_dtmf_received", rtc.SipDTMF(code=1, digit="1", participant=caller))
        await asyncio.sleep(4.0)
        assert session.user_state == "listening"

        if unlinked_reason in ("reselect_same", "reselect_other"):
            session.room_io.set_participant(next_participant.identity)
        else:
            room.remote_participants[next_participant.identity] = next_participant
            room.emit("participant_connected", next_participant)
        assert session.room_io.linked_participant is next_participant
        await asyncio.sleep(2.0)
        room.emit("sip_dtmf_received", rtc.SipDTMF(code=1, digit="1", participant=next_participant))
        await asyncio.sleep(2.0)
        assert session.user_state == "listening"
        await asyncio.sleep(2.0)
        assert session.user_state == "away"


@pytest.mark.parametrize("initial_identity", [None, "waiting-caller"])
async def test_roomio_set_participant_wakes_initial_waiter(initial_identity: str | None) -> None:
    room = _FakeRoom()
    caller = MagicMock(
        spec=rtc.RemoteParticipant,
        identity="caller",
        sid="PA_caller",
        attributes={},
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_SIP,
    )
    room_io = RoomIO(
        MagicMock(spec=AgentSession),
        room,
        participant=initial_identity,
        options=RoomOptions(
            audio_input=False, audio_output=False, text_input=False, text_output=False
        ),
    )
    await room_io.start()
    try:
        await asyncio.sleep(0)
        room.remote_participants[caller.identity] = caller
        room_io.set_participant(caller.identity)
        await asyncio.wait_for(room_io.wait_for_ready(), timeout=1.0)
        assert room_io.linked_participant is caller
    finally:
        await room_io.aclose()


@pytest.mark.parametrize("replacement_connected", [True, False])
async def test_roomio_dtmf_follows_participant_switch(replacement_connected: bool) -> None:
    room = _FakeRoom()
    room.local_participant.set_attributes = AsyncMock()
    caller = MagicMock(
        spec=rtc.RemoteParticipant,
        identity="caller",
        sid="PA_caller",
        attributes={},
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_SIP,
    )
    replacement = MagicMock(
        spec=rtc.RemoteParticipant,
        identity="replacement",
        sid="PA_replacement",
        attributes={},
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_SIP,
    )
    room.remote_participants[caller.identity] = caller
    if replacement_connected:
        room.remote_participants[replacement.identity] = replacement
    caller_digit = rtc.SipDTMF(code=1, digit="1", participant=caller)
    replacement_digit = rtc.SipDTMF(code=2, digit="2", participant=replacement)

    async with AgentSession(
        vad=None, turn_handling={"turn_detection": None}, user_away_timeout=3.0
    ) as session:
        await session.start(
            Agent(instructions="Collect DTMF input."),
            room=room,
            session_host=False,
            room_options=RoomOptions(
                audio_input=False,
                audio_output=False,
                text_input=False,
                text_output=False,
            ),
        )
        await asyncio.wait_for(session.room_io.wait_for_ready(), timeout=1.0)
        assert session.room_io.linked_participant is caller
        await asyncio.sleep(4.0)
        assert session.user_state == "away"

        session.room_io.set_participant(replacement.identity)
        room.emit("sip_dtmf_received", caller_digit)
        assert session.user_state == ("listening" if replacement_connected else "away")

        if not replacement_connected:
            assert session.room_io.linked_participant is None
            room.emit("sip_dtmf_received", replacement_digit)
            assert session.user_state == "away"
            room.remote_participants[replacement.identity] = replacement
            room.emit("participant_connected", replacement)

        assert session.room_io.linked_participant is replacement
        assert room.listener_count("sip_dtmf_received") == 1
        assert session.user_state == "listening"

        await asyncio.sleep(2.0)
        room.emit("sip_dtmf_received", replacement_digit)
        await asyncio.sleep(2.0)
        assert session.user_state == "listening"
        room.emit("sip_dtmf_received", caller_digit)
        await asyncio.sleep(2.0)
        assert session.user_state == "away"

    assert room.listener_count("sip_dtmf_received") == 0


@pytest.mark.parametrize(
    ("noise_cancellation", "auto_gain_control", "expected_auto_gain_control"),
    [
        (None, NOT_GIVEN, True),
        (rtc.NoiseCancellationOptions(module_id="bvc", options={}), NOT_GIVEN, False),
        (lambda _params: None, NOT_GIVEN, True),
        (lambda _params: None, False, False),
        (rtc.NoiseCancellationOptions(module_id="bvc", options={}), True, True),
        (None, False, False),
    ],
)
@pytest.mark.asyncio
async def test_roomio_resolves_auto_gain_control(
    noise_cancellation,
    auto_gain_control,
    expected_auto_gain_control: bool,
) -> None:
    room = _FakeRoom()
    agent_session = SimpleNamespace(
        on=MagicMock(),
        off=MagicMock(),
        input=SimpleNamespace(audio=None, video=None),
        output=SimpleNamespace(audio=None, transcription=None),
    )
    room_io = RoomIO(
        agent_session,
        room,
        options=RoomOptions(
            audio_input=AudioInputOptions(
                noise_cancellation=noise_cancellation,
                auto_gain_control=auto_gain_control,
                pre_connect_audio=False,
            ),
            video_input=False,
            audio_output=False,
            text_output=False,
        ),
    )
    audio_input = SimpleNamespace(aclose=AsyncMock())

    with patch(
        "livekit.agents.voice.room_io.room_io._ParticipantAudioInputStream",
        return_value=audio_input,
    ) as create_audio_input:
        await room_io.start()

    assert create_audio_input.call_args.kwargs["auto_gain_control"] is expected_auto_gain_control
    await room_io.aclose()


# -- frame processor lifecycle tests ------------------------------------------


@pytest.mark.asyncio
async def test_audio_input_replaces_concrete_track_for_same_publication() -> None:
    room = _FakeRoom()
    audio_input = _make_audio_input_stream(room, noise_cancellation=None)
    audio_input.set_participant("test-user")
    old_track, publication, participant = _make_track_available_args()
    new_track = MagicMock()
    old_stream = _MockAudioStream()
    new_stream = _MockAudioStream()

    with patch(
        "livekit.rtc.AudioStream.from_track", side_effect=[old_stream, new_stream]
    ) as create_stream:
        assert audio_input._on_track_available(old_track, publication, participant)
        await asyncio.wait_for(old_stream.started.wait(), timeout=1)

        publication.track = None
        publication.subscribed = False
        audio_input._on_track_unsubscribed(old_track, publication, participant)
        await asyncio.wait_for(old_stream.ended.wait(), timeout=1)

        publication.track = new_track
        publication.subscribed = True
        assert audio_input._on_track_available(new_track, publication, participant)
        await asyncio.wait_for(new_stream.started.wait(), timeout=1)

    assert create_stream.call_count == 2
    assert audio_input._stream is new_stream
    assert audio_input._track is new_track

    await audio_input.aclose()


@pytest.mark.asyncio
async def test_audio_input_ignores_duplicate_event_for_active_track() -> None:
    room = _FakeRoom()
    audio_input = _make_audio_input_stream(room, noise_cancellation=None)
    audio_input.set_participant("test-user")
    track, publication, participant = _make_track_available_args()
    rtc_stream = _MockAudioStream()

    with patch("livekit.rtc.AudioStream.from_track", return_value=rtc_stream) as create_stream:
        assert audio_input._on_track_available(track, publication, participant)
        await asyncio.wait_for(rtc_stream.started.wait(), timeout=1)

        assert not audio_input._on_track_available(track, publication, participant)

    create_stream.assert_called_once()
    assert audio_input._stream is rtc_stream
    assert audio_input._track is track

    await audio_input.aclose()


@pytest.mark.asyncio
async def test_stale_track_unsubscribe_does_not_close_replacement() -> None:
    room = _FakeRoom()
    audio_input = _make_audio_input_stream(room, noise_cancellation=None)
    audio_input.set_participant("test-user")
    old_track, publication, participant = _make_track_available_args()
    new_track = MagicMock()
    old_stream = _MockAudioStream()
    new_stream = _MockAudioStream()

    with patch("livekit.rtc.AudioStream.from_track", side_effect=[old_stream, new_stream]):
        assert audio_input._on_track_available(old_track, publication, participant)
        await asyncio.wait_for(old_stream.started.wait(), timeout=1)

        publication.track = new_track
        assert audio_input._on_track_available(new_track, publication, participant)
        await asyncio.wait_for(new_stream.started.wait(), timeout=1)

        audio_input._on_track_unsubscribed(old_track, publication, participant)
        await asyncio.sleep(0)

    assert audio_input._stream is new_stream
    assert audio_input._track is new_track
    assert not new_stream.ended.is_set()

    await audio_input.aclose()


@pytest.mark.asyncio
async def test_audio_input_closes_active_track_on_unsubscribe() -> None:
    room = _FakeRoom()
    audio_input = _make_audio_input_stream(room, noise_cancellation=None)
    audio_input.set_participant("test-user")
    track, publication, participant = _make_track_available_args()
    rtc_stream = _MockAudioStream()

    with patch("livekit.rtc.AudioStream.from_track", return_value=rtc_stream) as create_stream:
        assert audio_input._on_track_available(track, publication, participant)
        await asyncio.wait_for(rtc_stream.started.wait(), timeout=1)

        publication.subscribed = False
        publication.track = None
        audio_input._on_track_unsubscribed(track, publication, participant)
        await asyncio.wait_for(rtc_stream.ended.wait(), timeout=1)

    create_stream.assert_called_once()
    assert audio_input._stream is None
    assert audio_input._track is None

    await audio_input.aclose()


@pytest.mark.asyncio
async def test_pre_connect_audio_runs_once_across_concrete_track_replacement() -> None:
    room = _FakeRoom()
    pre_connect_audio_handler = SimpleNamespace(wait_for_data=AsyncMock(return_value=[]))
    audio_input = _ParticipantAudioInputStream(
        room,
        sample_rate=24000,
        num_channels=1,
        noise_cancellation=None,
        auto_gain_control=False,
        pre_connect_audio_handler=pre_connect_audio_handler,
    )
    audio_input.set_participant("test-user")
    old_track, publication, participant = _make_track_available_args()
    publication.audio_features = [AudioTrackFeature.TF_PRECONNECT_BUFFER]
    new_track = MagicMock()
    new_track.sid = publication.sid
    initial_stream = _MockAudioStream()
    replacement_stream = _MockAudioStream()

    with patch(
        "livekit.rtc.AudioStream.from_track",
        side_effect=[initial_stream, replacement_stream],
    ):
        assert audio_input._on_track_available(old_track, publication, participant)
        await asyncio.wait_for(initial_stream.started.wait(), timeout=1)

        publication.track = new_track
        assert audio_input._on_track_available(new_track, publication, participant)
        await asyncio.wait_for(replacement_stream.started.wait(), timeout=1)

    pre_connect_audio_handler.wait_for_data.assert_awaited_once_with(publication.sid)

    await audio_input.aclose()


@pytest.mark.asyncio
async def test_pre_connect_audio_retries_after_track_switch_cancels_fetch() -> None:
    room = _FakeRoom()
    first_fetch_started = asyncio.Event()
    fetch_count = 0

    async def wait_for_data(_track_id: str) -> list[rtc.AudioFrame]:
        nonlocal fetch_count
        fetch_count += 1
        if fetch_count == 1:
            first_fetch_started.set()
            await asyncio.Event().wait()
        return []

    pre_connect_audio_handler = SimpleNamespace(wait_for_data=AsyncMock(side_effect=wait_for_data))
    audio_input = _ParticipantAudioInputStream(
        room,
        sample_rate=24000,
        num_channels=1,
        noise_cancellation=None,
        auto_gain_control=False,
        pre_connect_audio_handler=pre_connect_audio_handler,
    )
    audio_input.set_participant("test-user")
    old_track, publication, participant = _make_track_available_args()
    publication.audio_features = [AudioTrackFeature.TF_PRECONNECT_BUFFER]
    new_track = MagicMock()
    new_track.sid = publication.sid
    initial_stream = _MockAudioStream()
    replacement_stream = _MockAudioStream()

    with patch(
        "livekit.rtc.AudioStream.from_track",
        side_effect=[initial_stream, replacement_stream],
    ):
        assert audio_input._on_track_available(old_track, publication, participant)
        await asyncio.wait_for(first_fetch_started.wait(), timeout=1)

        publication.track = new_track
        assert audio_input._on_track_available(new_track, publication, participant)
        await asyncio.wait_for(replacement_stream.started.wait(), timeout=1)

    await audio_input.aclose()
    assert pre_connect_audio_handler.wait_for_data.await_count == 2


@pytest.mark.asyncio
async def test_pre_connect_audio_does_not_retry_after_timeout() -> None:
    room = _FakeRoom()
    pre_connect_audio_handler = SimpleNamespace(
        wait_for_data=AsyncMock(side_effect=asyncio.TimeoutError)
    )
    audio_input = _ParticipantAudioInputStream(
        room,
        sample_rate=24000,
        num_channels=1,
        noise_cancellation=None,
        auto_gain_control=False,
        pre_connect_audio_handler=pre_connect_audio_handler,
    )
    audio_input.set_participant("test-user")
    old_track, publication, participant = _make_track_available_args()
    publication.audio_features = [AudioTrackFeature.TF_PRECONNECT_BUFFER]
    new_track = MagicMock()
    new_track.sid = publication.sid
    initial_stream = _MockAudioStream()
    replacement_stream = _MockAudioStream()

    with patch(
        "livekit.rtc.AudioStream.from_track",
        side_effect=[initial_stream, replacement_stream],
    ):
        assert audio_input._on_track_available(old_track, publication, participant)
        await asyncio.wait_for(initial_stream.started.wait(), timeout=1)

        publication.track = new_track
        assert audio_input._on_track_available(new_track, publication, participant)
        await asyncio.wait_for(replacement_stream.started.wait(), timeout=1)

    await audio_input.aclose()
    assert pre_connect_audio_handler.wait_for_data.await_count == 1


@pytest.mark.asyncio
async def test_audio_input_trailing_silence_includes_all_channels() -> None:
    """Trailing half-second silence must size data by num_channels (#7967)."""
    room = _FakeRoom()
    audio_input = _ParticipantAudioInputStream(
        room,
        sample_rate=24000,
        num_channels=2,
        noise_cancellation=None,
        auto_gain_control=False,
        pre_connect_audio_handler=None,
    )
    audio_input.set_participant("test-user")
    track, publication, participant = _make_track_available_args()
    rtc_stream = _MockAudioStream()

    with patch("livekit.rtc.AudioStream.from_track", return_value=rtc_stream):
        assert audio_input._on_track_available(track, publication, participant)
        await asyncio.wait_for(rtc_stream.started.wait(), timeout=1)
        rtc_stream.end()
        assert audio_input._forward_atask is not None
        await audio_input._forward_atask

    assert audio_input._data_ch.qsize() == 1
    frame = await audio_input._data_ch.recv()
    await audio_input.aclose()

    expected_samples = int(24000 * 0.5)
    assert frame.num_channels == 2
    assert frame.samples_per_channel == expected_samples
    assert len(frame.data) == expected_samples * frame.num_channels  # int16 samples


@pytest.mark.asyncio
async def test_audio_input_does_not_flush_silence_when_detached() -> None:
    room = _FakeRoom()
    audio_input = _make_audio_input_stream(room, noise_cancellation=None)
    audio_input.set_participant("test-user")
    track, publication, participant = _make_track_available_args()
    rtc_stream = _MockAudioStream()

    with patch("livekit.rtc.AudioStream.from_track", return_value=rtc_stream):
        assert audio_input._on_track_available(track, publication, participant)
        await asyncio.wait_for(rtc_stream.started.wait(), timeout=1)
        audio_input.on_detached()
        rtc_stream.end()
        assert audio_input._forward_atask is not None
        await audio_input._forward_atask

    queued_frames = audio_input._data_ch.qsize()
    await audio_input.aclose()
    assert queued_frames == 0


@pytest.mark.asyncio
async def test_selector_processor_lifecycle_across_concrete_track_replacement() -> None:
    room = _FakeRoom()
    processors: list[_MockFrameProcessor] = []

    def selector(_params: NoiseCancellationParams) -> _MockFrameProcessor:
        processor = _MockFrameProcessor()
        processors.append(processor)
        return processor

    audio_input = _make_audio_input_stream(room, noise_cancellation=selector)
    audio_input.set_participant("test-user")
    old_track, publication, participant = _make_track_available_args()
    new_track = MagicMock()
    initial_stream = _MockAudioStream()
    replacement_stream = _MockAudioStream()

    with patch(
        "livekit.rtc.AudioStream.from_track",
        side_effect=[initial_stream, replacement_stream],
    ):
        assert audio_input._on_track_available(old_track, publication, participant)
        await asyncio.wait_for(initial_stream.started.wait(), timeout=1)

        publication.track = new_track
        assert audio_input._on_track_available(new_track, publication, participant)
        await asyncio.wait_for(replacement_stream.started.wait(), timeout=1)
        assert processors[0].close_calls == 1

    assert len(processors) == 2
    assert [processor.close_calls for processor in processors] == [1, 0]

    await audio_input.aclose()
    assert [processor.close_calls for processor in processors] == [1, 1]


@pytest.mark.asyncio
async def test_direct_processor_lifecycle() -> None:
    """Direct FrameProcessor survives track transitions and is only closed on aclose()."""
    room = _FakeRoom()
    processor = _MockFrameProcessor()
    stream = _make_audio_input_stream(room, noise_cancellation=processor)
    stream.set_participant("test-user")

    track1, pub1, participant = _make_track_available_args(sid="TR_001")
    track2, pub2, _ = _make_track_available_args(sid="TR_002")

    with patch("livekit.rtc.AudioStream.from_track", side_effect=lambda **kw: _MockAudioStream()):
        # first track subscription
        stream._on_track_available(track1, pub1, participant)

        assert stream._processor is processor
        assert processor.close_calls == 0

        # track switch — processor must survive
        stream._on_track_available(track2, pub2, participant)

        assert stream._processor is processor
        assert processor.close_calls == 0

    # final teardown closes the processor exactly once
    await stream.aclose()
    assert processor.close_calls == 1
    assert stream._processor is None


@pytest.mark.asyncio
async def test_selector_processor_lifecycle() -> None:
    """Selector-created processors are closed on track switch; the replacement
    receives lifecycle calls and is closed on aclose()."""
    room = _FakeRoom()
    processors: list[_MockFrameProcessor] = []

    def selector(_params: NoiseCancellationParams) -> _MockFrameProcessor:
        p = _MockFrameProcessor()
        processors.append(p)
        return p

    stream = _make_audio_input_stream(room, noise_cancellation=selector)
    stream.set_participant("test-user")

    track1, pub1, participant = _make_track_available_args(sid="TR_001")
    track2, pub2, _ = _make_track_available_args(sid="TR_002")

    with patch("livekit.rtc.AudioStream.from_track", side_effect=lambda **kw: _MockAudioStream()):
        # first track
        stream._on_track_available(track1, pub1, participant)

        assert len(processors) == 1
        assert stream._processor is processors[0]

        # track switch — old processor closed, new one receives lifecycle calls
        stream._on_track_available(track2, pub2, participant)

    assert len(processors) == 2
    assert processors[0].close_calls == 1
    assert stream._processor is processors[1]

    # final teardown closes the active processor
    await stream.aclose()
    assert processors[1].close_calls == 1


@pytest.mark.asyncio
async def test_selector_processor_track_disappears() -> None:
    """When a track vanishes with no replacement, the selector-created processor is closed."""
    room = _FakeRoom()
    processor = _MockFrameProcessor()
    stream = _make_audio_input_stream(room, noise_cancellation=lambda _params: processor)
    stream.set_participant("test-user")

    track, publication, participant = _make_track_available_args()

    with patch("livekit.rtc.AudioStream.from_track", side_effect=lambda **kw: _MockAudioStream()):
        stream._on_track_available(track, publication, participant)

    assert stream._processor is processor

    # track unpublished with no replacement
    participant.track_publications.clear()
    stream._on_track_unavailable(publication, participant)

    assert processor.close_calls == 1
    assert stream._processor is None

    await stream.aclose()


@pytest.mark.asyncio
async def test_selector_returns_noise_cancellation_options() -> None:
    """When a selector returns NoiseCancellationOptions instead of a FrameProcessor,
    no processor is tracked."""
    room = _FakeRoom()
    nc_options = rtc.NoiseCancellationOptions(module_id="bvc", options={})
    stream = _make_audio_input_stream(room, noise_cancellation=lambda _params: nc_options)
    stream.set_participant("test-user")

    track, publication, participant = _make_track_available_args()

    with patch("livekit.rtc.AudioStream.from_track", side_effect=lambda **kw: _MockAudioStream()):
        stream._on_track_available(track, publication, participant)

    assert stream._processor is None

    await stream.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("client_nc", "agent_nc", "warns"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
async def test_warns_on_double_noise_cancellation(
    client_nc: bool, agent_nc: bool, warns: bool, caplog: pytest.LogCaptureFixture
) -> None:
    room = _FakeRoom()
    nc_options = rtc.NoiseCancellationOptions(module_id="bvc", options={})
    stream = _make_audio_input_stream(room, noise_cancellation=nc_options if agent_nc else None)
    stream.set_participant("test-user")

    track, publication, participant = _make_track_available_args()
    if client_nc:
        publication.audio_features = [AudioTrackFeature.TF_ENHANCED_NOISE_CANCELLATION]

    with patch("livekit.rtc.AudioStream.from_track", side_effect=lambda **kw: _MockAudioStream()):
        stream._on_track_available(track, publication, participant)

    assert ("enhanced noise cancellation" in caplog.text) is warns

    await stream.aclose()


# -- audio output tests -------------------------------------------------------


class _FakeAudioSource:
    def __init__(self, *args, **kwargs) -> None:
        self.captured: list[rtc.AudioFrame] = []
        self.queued_duration = 0.0

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        self.captured.append(frame)

    async def wait_for_playout(self) -> None:
        pass

    def clear_queue(self) -> None:
        pass

    async def aclose(self) -> None:
        pass


class _QueuedAudioSource(_FakeAudioSource):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.clear_count = 0
        self.played_duration = 0.0
        self.frame_queued = asyncio.Event()

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        self.queued_duration += frame.duration
        self.frame_queued.set()

    async def wait_for_playout(self) -> None:
        await asyncio.sleep(0)
        self.played_duration += self.queued_duration
        self.queued_duration = 0.0

    def clear_queue(self) -> None:
        self.clear_count += 1
        self.queued_duration = 0.0


class _WaitObservedEvent(asyncio.Event):
    def __init__(self) -> None:
        super().__init__()
        self.wait_started = asyncio.Event()

    async def wait(self) -> bool:
        self.wait_started.set()
        return await super().wait()


class _BlockingAudioSource(_QueuedAudioSource):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.capture_started = asyncio.Event()
        self.capture_allowed = asyncio.Event()
        self.playout_started = asyncio.Event()
        self.playout_allowed = asyncio.Event()

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        if not self.capture_started.is_set():
            self.capture_started.set()
            await self.capture_allowed.wait()

    async def wait_for_playout(self) -> None:
        self.playout_started.set()
        await self.playout_allowed.wait()
        await super().wait_for_playout()


@pytest.mark.asyncio
async def test_audio_output_survives_an_interruption_before_the_track_is_subscribed() -> None:
    """Speech interrupted while it waits for the subscription must not mute later speech."""
    frame = rtc.AudioFrame(bytes(2400 * 2), 24000, 1, 2400)  # 100ms

    subscribed = asyncio.Event()
    publication = SimpleNamespace(sid="TR_audio", wait_for_subscription=subscribed.wait)
    room = _FakeRoom()
    room.local_participant.publish_track = AsyncMock(return_value=publication)

    with (
        patch("livekit.rtc.AudioSource", _FakeAudioSource),
        patch("livekit.rtc.LocalAudioTrack.create_audio_track"),
    ):
        output = _ParticipantAudioOutput(
            room,
            sample_rate=24000,
            num_channels=1,
            track_publish_options=rtc.TrackPublishOptions(),
        )
        start_task = asyncio.create_task(output.start())

        try:
            interrupted = asyncio.create_task(output.capture_frame(frame))
            await asyncio.sleep(0)
            assert not interrupted.done()
            await utils.aio.cancel_and_wait(interrupted)
            assert interrupted.cancelled()
            assert not output.subscribed.done()

            subscribed.set()
            await start_task
            assert output.subscribed.done() and not output.subscribed.cancelled()

            await output.capture_frame(frame)
            await asyncio.sleep(0)
            assert len(output._audio_source.captured) == 2  # 100ms as two 50ms frames
        finally:
            await utils.aio.cancel_and_wait(start_task)
            await output.aclose()


@pytest.mark.asyncio
async def test_audio_output_playback_started_fires_once_across_pause_resume() -> None:
    """A mid-segment pause/resume (false interruption) must not re-announce playback_started.

    The synchronizer anchors its transcript clock on the first playback_started of a
    segment and accounts for the pause gap itself, so a second one would be rejected.
    """
    frame = rtc.AudioFrame(bytes(2400 * 2), 24000, 1, 2400)  # 100ms

    with patch("livekit.rtc.AudioSource", _FakeAudioSource):
        output = _ParticipantAudioOutput(
            _FakeRoom(),
            sample_rate=24000,
            num_channels=1,
            track_publish_options=rtc.TrackPublishOptions(),
        )
    output._subscribed_fut.set_result(None)  # skip track publish/subscription
    forward_task = asyncio.create_task(output._forward_audio())

    started: list[float] = []
    output.on("playback_started", lambda ev: started.append(ev.created_at))

    output.resume()  # every generation resumes the output before forwarding audio
    for _ in range(3):
        await output.capture_frame(frame)
    await asyncio.sleep(0)
    assert len(started) == 1

    output.pause()
    await asyncio.sleep(0)
    output.resume()
    for _ in range(3):
        await output.capture_frame(frame)
    await asyncio.sleep(0)

    assert len(started) == 1

    await utils.aio.cancel_and_wait(forward_task)


@pytest.mark.asyncio
async def test_audio_output_does_not_report_discarded_audio_as_played() -> None:
    frame = rtc.AudioFrame(bytes(24000 * 2), 48000, 1, 24000)  # 500ms
    next_frame = rtc.AudioFrame(bytes(960 * 2), 48000, 1, 960)  # 20ms

    with patch("livekit.rtc.AudioSource", _QueuedAudioSource):
        output = _ParticipantAudioOutput(
            _FakeRoom(),
            sample_rate=48000,
            num_channels=1,
            track_publish_options=rtc.TrackPublishOptions(),
        )
    output._subscribed_fut.set_result(None)  # skip track publish/subscription
    forward_task = asyncio.create_task(output._forward_audio())

    finished: list[PlaybackFinishedEvent] = []
    output.on("playback_finished", finished.append)

    try:
        await output.capture_frame(frame)
        await asyncio.sleep(0)
        assert output._audio_source.queued_duration > 0

        output.pause()
        await output.capture_frame(next_frame)
        output.flush()
        await asyncio.sleep(0)
        assert output._audio_source.clear_count == 1

        output.clear_buffer()
        await output.wait_for_playout()
    finally:
        await utils.aio.cancel_and_wait(forward_task)

    assert len(finished) == 1
    assert finished[0].interrupted
    assert finished[0].playback_position == 0


@pytest.mark.asyncio
async def test_audio_output_excludes_discarded_audio_after_resume() -> None:
    frame = rtc.AudioFrame(bytes(24000 * 2), 48000, 1, 24000)  # 500ms
    resumed_frame = rtc.AudioFrame(bytes(9600 * 2), 48000, 1, 9600)  # 200ms

    with patch("livekit.rtc.AudioSource", _QueuedAudioSource):
        output = _ParticipantAudioOutput(
            _FakeRoom(),
            sample_rate=48000,
            num_channels=1,
            track_publish_options=rtc.TrackPublishOptions(),
        )
    output._subscribed_fut.set_result(None)  # skip track publish/subscription
    forward_task = asyncio.create_task(output._forward_audio())

    try:
        await output.capture_frame(frame)
        await asyncio.sleep(0)

        output.pause()
        await output.capture_frame(resumed_frame)
        output.flush()
        await asyncio.sleep(0)
        assert output._audio_source.clear_count == 1

        output.resume()
        finished = await output.wait_for_playout()
    finally:
        await utils.aio.cancel_and_wait(forward_task)

    assert not finished.interrupted
    assert finished.playback_position == pytest.approx(output._audio_source.played_duration)


@pytest.mark.asyncio
async def test_audio_output_finishes_playout_when_paused_after_forwarding_drains() -> None:
    frame = rtc.AudioFrame(bytes(960 * 2), 48000, 1, 960)  # 20ms

    with patch("livekit.rtc.AudioSource", _QueuedAudioSource):
        output = _ParticipantAudioOutput(
            _FakeRoom(),
            sample_rate=48000,
            num_channels=1,
            track_publish_options=rtc.TrackPublishOptions(),
        )
    output._subscribed_fut.set_result(None)  # skip track publish/subscription
    forward_task = asyncio.create_task(output._forward_audio())

    try:
        await output.capture_frame(frame)
        await asyncio.wait_for(output._audio_source.frame_queued.wait(), timeout=1.0)

        output.flush()
        output.pause()
        finished = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    finally:
        output.resume()
        if output._flush_task is not None and not output._flush_task.done():
            await output._flush_task
        await utils.aio.cancel_and_wait(forward_task)

    assert not finished.interrupted
    assert finished.playback_position == pytest.approx(frame.duration)


@pytest.mark.asyncio
async def test_audio_output_drops_a_paused_frame_from_an_interrupted_segment() -> None:
    # a whole frame: a smaller one stays in the byte stream while paused, since no timer runs
    old_frame = rtc.AudioFrame(b"\x01\x00" * 2400, 48000, 1, 2400)  # 50ms
    new_frame = rtc.AudioFrame(b"\x02\x00" * 1920, 48000, 1, 1920)  # 40ms

    with patch("livekit.rtc.AudioSource", _QueuedAudioSource):
        output = _ParticipantAudioOutput(
            _FakeRoom(),
            sample_rate=48000,
            num_channels=1,
            track_publish_options=rtc.TrackPublishOptions(),
        )
    playback_enabled = _WaitObservedEvent()
    playback_enabled.set()
    output._playback_enabled = playback_enabled
    output._subscribed_fut.set_result(None)  # skip track publish/subscription
    forward_task = asyncio.create_task(output._forward_audio())

    try:
        output.pause()
        await output.capture_frame(old_frame)
        await asyncio.wait_for(playback_enabled.wait_started.wait(), timeout=1.0)
        assert output._audio_buf.empty()
        assert not output._forwarding_idle.is_set()

        output.flush()
        output.clear_buffer()
        interrupted = await output.wait_for_playout()

        output.resume()
        await output.capture_frame(new_frame)
        output.flush()
        finished = await output.wait_for_playout()
    finally:
        output.resume()
        if output._flush_task is not None and not output._flush_task.done():
            await output._flush_task
        await utils.aio.cancel_and_wait(forward_task)

    assert interrupted.interrupted
    assert interrupted.playback_position == 0
    assert not finished.interrupted
    assert finished.playback_position == pytest.approx(new_frame.duration)
    assert b"".join(bytes(f.data) for f in output._audio_source.captured) == bytes(new_frame.data)


@pytest.mark.asyncio
async def test_audio_output_waits_for_active_submission_and_source_playout() -> None:
    # A lone 20ms chunk is released to the empty source at once, so nothing stays buffered.
    frame = rtc.AudioFrame(bytes(960 * 2), 48000, 1, 960)  # 20ms

    with patch("livekit.rtc.AudioSource", _BlockingAudioSource):
        output = _ParticipantAudioOutput(
            _FakeRoom(),
            sample_rate=48000,
            num_channels=1,
            track_publish_options=rtc.TrackPublishOptions(),
        )
    forwarding_idle = _WaitObservedEvent()
    forwarding_idle.set()
    output._forwarding_idle = forwarding_idle
    output._subscribed_fut.set_result(None)  # skip track publish/subscription
    forward_task = asyncio.create_task(output._forward_audio())
    playout_task: asyncio.Task[PlaybackFinishedEvent] | None = None

    try:
        await output.capture_frame(frame)
        await asyncio.wait_for(output._audio_source.capture_started.wait(), timeout=1.0)

        output.flush()
        playout_task = asyncio.create_task(output.wait_for_playout())
        await asyncio.wait_for(forwarding_idle.wait_started.wait(), timeout=1.0)

        assert not playout_task.done()
        assert not output._audio_source.playout_started.is_set()

        output._audio_source.capture_allowed.set()
        await asyncio.wait_for(output._audio_source.playout_started.wait(), timeout=1.0)
        assert not playout_task.done()

        output._audio_source.playout_allowed.set()
        finished = await playout_task
    finally:
        output._audio_source.capture_allowed.set()
        output._audio_source.playout_allowed.set()
        if output._flush_task is not None and not output._flush_task.done():
            await output._flush_task
        if playout_task is not None and not playout_task.done():
            await utils.aio.cancel_and_wait(playout_task)
        await utils.aio.cancel_and_wait(forward_task)

    assert not finished.interrupted
    assert finished.playback_position == pytest.approx(frame.duration)


# -- legacy transcription gate ------------------------------------------------


@pytest.mark.asyncio
async def test_legacy_transcription_skipped_when_all_clients_are_modern() -> None:
    room = _FakeRoom()
    room.local_participant.publish_transcription = AsyncMock()
    room.remote_participants = {
        "a": _fake_remote("a", client_protocol=3),
        "b": _fake_remote("b", client_protocol=3),
    }

    await _capture_and_flush(_make_legacy_output(room), "hello")

    assert room.local_participant.publish_transcription.await_count == 0


@pytest.mark.asyncio
async def test_legacy_transcription_published_when_a_client_is_legacy() -> None:
    room = _FakeRoom()
    room.local_participant.publish_transcription = AsyncMock()
    room.remote_participants = {
        "modern": _fake_remote("modern", client_protocol=3),
        "legacy": _fake_remote("legacy", client_protocol=0),
    }

    await _capture_and_flush(_make_legacy_output(room), "hello")

    calls = room.local_participant.publish_transcription.await_args_list
    assert len(calls) == 2

    partial = calls[0].args[0].segments[0]
    assert partial.text == "hello"
    assert partial.final is False

    final = calls[1].args[0].segments[0]
    assert final.text == "hello"
    assert final.final is True
    assert final.id == partial.id


@pytest.mark.asyncio
async def test_legacy_transcription_skipped_with_no_standard_participants() -> None:
    """An empty considered set means skip: a SIP-only room has nobody who renders text."""
    for remotes in (
        {},
        {"sip": _fake_remote("sip", kind=rtc.ParticipantKind.PARTICIPANT_KIND_SIP)},
    ):
        room = _FakeRoom()
        room.local_participant.publish_transcription = AsyncMock()
        room.remote_participants = dict(remotes)

        await _capture_and_flush(_make_legacy_output(room), "hello")

        assert room.local_participant.publish_transcription.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind",
    [
        rtc.ParticipantKind.PARTICIPANT_KIND_SIP,
        rtc.ParticipantKind.PARTICIPANT_KIND_INGRESS,
        rtc.ParticipantKind.PARTICIPANT_KIND_AGENT,
        rtc.ParticipantKind.PARTICIPANT_KIND_CONNECTOR,
    ],
)
async def test_legacy_transcription_ignores_non_standard_kinds(kind) -> None:
    """Only user-created client SDK instances gate the legacy packet."""
    room = _FakeRoom()
    room.local_participant.publish_transcription = AsyncMock()
    room.remote_participants = {
        "user": _fake_remote("user", client_protocol=3),
        "service": _fake_remote("service", client_protocol=0, kind=kind),
    }

    await _capture_and_flush(_make_legacy_output(room), "hello")

    assert room.local_participant.publish_transcription.await_count == 0


@pytest.mark.asyncio
async def test_legacy_transcription_published_for_legacy_standard_participant() -> None:
    room = _FakeRoom()
    room.local_participant.publish_transcription = AsyncMock()
    room.remote_participants = {"user": _fake_remote("user", client_protocol=0)}

    await _capture_and_flush(_make_legacy_output(room), "hello")

    assert room.local_participant.publish_transcription.await_count == 2


@pytest.mark.asyncio
async def test_legacy_transcription_excludes_our_own_avatar_worker() -> None:
    room = _FakeRoom()
    room.local_participant.publish_transcription = AsyncMock()
    room.remote_participants = {
        "user": _fake_remote("user", client_protocol=3),
        "avatar": _fake_remote("avatar", client_protocol=0, on_behalf="local"),
    }

    await _capture_and_flush(_make_legacy_output(room), "hello")

    assert room.local_participant.publish_transcription.await_count == 0


@pytest.mark.asyncio
async def test_legacy_transcription_counts_another_agents_avatar_worker() -> None:
    room = _FakeRoom()
    room.local_participant.publish_transcription = AsyncMock()
    room.remote_participants = {
        "user": _fake_remote("user", client_protocol=3),
        "avatar": _fake_remote("avatar", client_protocol=0, on_behalf="other-agent"),
    }

    await _capture_and_flush(_make_legacy_output(room), "hello")

    assert room.local_participant.publish_transcription.await_count == 2


@pytest.mark.asyncio
async def test_legacy_transcription_never_mistakes_the_user_for_a_proxy() -> None:
    """Regression guard: the exclusion must not reuse `_is_local_proxy_participant`, which
    also matches the participant the output is attributed to."""
    room = _FakeRoom()
    room.local_participant.publish_transcription = AsyncMock()
    room.remote_participants = {"test-user": _fake_remote("test-user", client_protocol=0)}

    output = _make_legacy_output(room, participant_identity="test-user")
    await _capture_and_flush(output, "hello")

    assert room.local_participant.publish_transcription.await_count == 2


@pytest.mark.asyncio
async def test_legacy_transcription_gate_is_dynamic_and_keeps_state_warm() -> None:
    """A legacy client joining mid-segment gets the whole accumulated segment, which only
    holds while the gate sits at the publish site rather than in capture_text."""
    room = _FakeRoom()
    room.local_participant.publish_transcription = AsyncMock()
    room.remote_participants = {"modern": _fake_remote("modern", client_protocol=3)}

    output = _make_legacy_output(room)

    await output.capture_text("hello ")
    assert room.local_participant.publish_transcription.await_count == 0

    room.remote_participants["legacy"] = _fake_remote("legacy", client_protocol=0)

    await output.capture_text("world")
    assert room.local_participant.publish_transcription.await_count == 1
    partial = room.local_participant.publish_transcription.await_args_list[0].args[0].segments[0]
    assert partial.text == "hello world"
    assert partial.final is False

    output.flush()
    assert output._flush_task is not None
    await output._flush_task

    final = room.local_participant.publish_transcription.await_args_list[1].args[0].segments[0]
    assert final.text == "hello world"
    assert final.final is True
    assert final.id == partial.id


@pytest.mark.asyncio
async def test_modern_stream_still_published_when_legacy_is_skipped() -> None:
    room = _FakeRoom()
    room.local_participant.publish_transcription = AsyncMock()
    writer = _FakeWriter()
    room.local_participant.stream_text = AsyncMock(return_value=writer)
    room.remote_participants = {"modern": _fake_remote("modern", client_protocol=3)}

    output = _ParticipantTranscriptionOutput(room=room, participant="agent")
    legacy_output, _ = output._ParticipantTranscriptionOutput__outputs
    legacy_output._track_id = "TR_legacy"

    await output.capture_text("hello")
    output.flush()
    if legacy_output._flush_task is not None:
        await legacy_output._flush_task

    assert "".join(writer.chunks) == "hello"
    assert room.local_participant.publish_transcription.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("pre_connect_channels, stream_channels", [(2, 1), (1, 2)])
async def test_pre_connect_audio_takes_the_stream_channel_count(
    pre_connect_channels: int, stream_channels: int
) -> None:
    """Pre-connect audio is converted to the stream's channel count, at its real duration."""
    audio_input = _ParticipantAudioInputStream(
        _FakeRoom(),
        sample_rate=24000,
        num_channels=stream_channels,
        noise_cancellation=None,
        auto_gain_control=False,
        pre_connect_audio_handler=None,
    )
    frame = rtc.AudioFrame(
        b"\x00\x00" * 4800 * pre_connect_channels, 48000, pre_connect_channels, 4800
    )
    try:
        out = list(audio_input._resample_frames([frame]))
    finally:
        await audio_input.aclose()

    assert {f.num_channels for f in out} == {stream_channels}
    assert sum(f.samples_per_channel for f in out) == 2400


@pytest.mark.asyncio
async def test_ensure_participant_audio_output_publishes_lazily_with_saved_options() -> None:
    """When preset output.audio suppresses upfront room audio, RoomIO can publish it on demand."""
    subscribed = asyncio.Event()
    subscribed.set()
    publication = SimpleNamespace(sid="TR_fallback_1", wait_for_subscription=subscribed.wait)
    room = _FakeRoom()
    room.local_participant.publish_track = AsyncMock(return_value=publication)
    room.local_participant.unpublish_track = AsyncMock()
    room.local_participant.set_attributes = AsyncMock()
    room.local_participant.publish_transcription = AsyncMock()
    room.local_participant.stream_text = AsyncMock(return_value=_FakeWriter())
    room.local_participant.track_publications = {}
    user_remote = _fake_remote("user-1", client_protocol=3)
    user_remote.sid = "PA_user"
    user_remote.track_publications = {}
    room.remote_participants = {"user-1": user_remote}

    from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities

    class _PresetAudioOutput(AudioOutput):
        def __init__(self) -> None:
            super().__init__(
                label="preset_audio",
                capabilities=AudioOutputCapabilities(pause=False),
                sample_rate=24000,
            )

        async def capture_frame(self, frame: rtc.AudioFrame) -> None:
            pass

        def flush(self) -> None:
            pass

        def clear_buffer(self) -> None:
            pass

    session = AgentSession()
    session.output.audio = _PresetAudioOutput()  # type: ignore[assignment]
    publish_opts = rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)

    with (
        patch("livekit.rtc.AudioSource", _FakeAudioSource),
        patch("livekit.rtc.LocalAudioTrack.create_audio_track") as create_track,
    ):
        await session.start(
            Agent(instructions="test"),
            room=room,  # type: ignore[arg-type]
            session_host=False,
            room_options=RoomOptions(
                audio_input=False,
                audio_output=AudioOutputOptions(
                    sample_rate=48000,
                    num_channels=2,
                    track_name="custom_fallback",
                    track_publish_options=publish_opts,
                ),
            ),
        )
        try:
            # Upfront room audio publication is skipped while preset audio is attached
            assert room.local_participant.publish_track.await_count == 0

            ensure = session.room_io._ensure_participant_audio_output
            fallback1 = ensure()
            fallback2 = ensure()
            assert fallback1 is not None
            assert fallback2 is fallback1
            assert fallback1.sample_rate == 48000
            assert fallback1._track_name == "custom_fallback"
            assert fallback1._publish_options is publish_opts

            await asyncio.wait_for(fallback1.subscribed, timeout=1.0)
            assert room.local_participant.publish_track.await_count == 1
            assert create_track.call_args.args[0] == "custom_fallback"
        finally:
            await session.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("room_options_mode", ["omitted", "empty_room_options", "explicit_true"])
async def test_ensure_participant_audio_output_works_with_default_room_options(
    room_options_mode: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    room = _FakeRoom()
    room.register_byte_stream_handler = lambda *_a, **_kw: None  # type: ignore[attr-defined]
    room.unregister_byte_stream_handler = lambda *_a, **_kw: None  # type: ignore[attr-defined]
    subscribed = asyncio.Event()
    subscribed.set()
    publication = SimpleNamespace(sid="TR_default", wait_for_subscription=subscribed.wait)
    room.local_participant.publish_track = AsyncMock(return_value=publication)
    room.local_participant.set_attributes = AsyncMock()

    from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities

    class _PresetAudioOutput(AudioOutput):
        def __init__(self) -> None:
            super().__init__(
                label="preset_avatar",
                capabilities=AudioOutputCapabilities(pause=False),
            )

        async def capture_frame(self, frame: rtc.AudioFrame) -> None:
            pass

        def flush(self) -> None:
            pass

        def clear_buffer(self) -> None:
            pass

    session = AgentSession()
    session.output.audio = _PresetAudioOutput()  # type: ignore[assignment]

    with (
        patch("livekit.rtc.AudioSource", _FakeAudioSource),
        patch("livekit.rtc.LocalAudioTrack.create_audio_track") as create_track,
        caplog.at_level("WARNING", logger="livekit.agents"),
    ):
        if room_options_mode == "omitted":
            await session.start(
                Agent(instructions="test"),
                room=room,  # type: ignore[arg-type]
                session_host=False,
            )
        elif room_options_mode == "empty_room_options":
            await session.start(
                Agent(instructions="test"),
                room=room,  # type: ignore[arg-type]
                session_host=False,
                room_options=RoomOptions(),
            )
        else:
            await session.start(
                Agent(instructions="test"),
                room=room,  # type: ignore[arg-type]
                session_host=False,
                room_options=RoomOptions(audio_output=True),
            )

        try:
            assert room.local_participant.publish_track.await_count == 0
            warned = any(
                "kept the configured output.audio instead of using room audio output"
                in r.getMessage()
                for r in caplog.records
            )
            assert warned is (room_options_mode == "explicit_true")

            fallback = session.room_io._ensure_participant_audio_output()
            assert fallback is not None
            await asyncio.wait_for(fallback.subscribed, timeout=5.0)
            assert room.local_participant.publish_track.await_count == 1
            assert create_track.call_args.args[0] == "roomio_audio"
        finally:
            await session.aclose()


@pytest.mark.asyncio
async def test_ensure_participant_audio_output_returns_none_when_disabled_text_only_or_closing() -> (
    None
):
    room = _FakeRoom()
    room.local_participant.publish_track = AsyncMock()
    room.local_participant.set_attributes = AsyncMock()

    from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities

    class _PresetAudioOutput(AudioOutput):
        def __init__(self) -> None:
            super().__init__(
                label="preset_avatar",
                capabilities=AudioOutputCapabilities(pause=False),
            )

        async def capture_frame(self, frame: rtc.AudioFrame) -> None:
            pass

        def flush(self) -> None:
            pass

        def clear_buffer(self) -> None:
            pass

    # 1. User explicitly disabled audio_output (even with preset output.audio)
    session1 = AgentSession()
    session1.output.audio = _PresetAudioOutput()  # type: ignore[assignment]
    await session1.start(
        Agent(instructions="test"),
        room=room,  # type: ignore[arg-type]
        session_host=False,
        room_options=RoomOptions(audio_input=False, audio_output=False, text_output=False),
    )
    try:
        assert session1.room_io._ensure_participant_audio_output() is None
    finally:
        await session1.aclose()

    # 2. text_only mode (even with preset output.audio and default/True audio_output)
    session2 = AgentSession()
    session2.output.audio = _PresetAudioOutput()  # type: ignore[assignment]
    with patch.object(AgentSession, "_text_only", new_callable=PropertyMock, return_value=True):
        await session2.start(
            Agent(instructions="test"),
            room=room,  # type: ignore[arg-type]
            session_host=False,
            room_options=RoomOptions(),
        )
        try:
            assert session2.room_io._ensure_participant_audio_output() is None
        finally:
            await session2.aclose()

    # 3. RoomIO closing
    room3 = _FakeRoom()
    room3.local_participant.publish_track = AsyncMock()
    room3.local_participant.set_attributes = AsyncMock()
    session3 = AgentSession()
    await session3.start(
        Agent(instructions="test"),
        room=room3,  # type: ignore[arg-type]
        session_host=False,
        room_options=RoomOptions(audio_input=False, audio_output=False, text_output=False),
    )
    room_io3 = session3.room_io
    await session3.aclose()
    assert room_io3._ensure_participant_audio_output() is None
    assert room.local_participant.publish_track.await_count == 0
    assert room3.local_participant.publish_track.await_count == 0


@pytest.mark.asyncio
async def test_ensure_participant_audio_output_cancels_inflight_publish_on_aclose() -> None:
    publish_started = asyncio.Event()
    never = asyncio.Event()
    publication = SimpleNamespace(sid="TR_inflight", wait_for_subscription=never.wait)

    async def _publish_track(*_args: object, **_kwargs: object) -> object:
        publish_started.set()
        return publication

    room = _FakeRoom()
    room.local_participant.publish_track = AsyncMock(side_effect=_publish_track)
    room.local_participant.unpublish_track = AsyncMock()
    room.local_participant.set_attributes = AsyncMock()
    session = AgentSession()

    with (
        patch("livekit.rtc.AudioSource", _FakeAudioSource),
        patch("livekit.rtc.LocalAudioTrack.create_audio_track"),
    ):
        room_io = RoomIO(
            session,
            room,  # type: ignore[arg-type]
            options=RoomOptions(audio_input=False, audio_output=False, text_output=False),
            _fallback_audio_output_options=AudioOutputOptions(),
        )
        await room_io.start()
        fallback = room_io._ensure_participant_audio_output()
        assert fallback is not None
        await asyncio.wait_for(publish_started.wait(), timeout=1.0)

        await asyncio.wait_for(room_io.aclose(), timeout=1.0)
        assert room_io._fallback_audio_output_start_atask is None
        assert not fallback.subscribed.done()
        room.local_participant.unpublish_track.assert_not_called()


@pytest.mark.asyncio
async def test_ensure_participant_audio_output_publish_failure_logs_and_unblocks_capture(
    caplog: pytest.LogCaptureFixture,
) -> None:
    room = _FakeRoom()
    room.local_participant.publish_track = AsyncMock(side_effect=RuntimeError("publish failed"))
    room.local_participant.set_attributes = AsyncMock()
    session = AgentSession()

    loop = asyncio.get_running_loop()
    loop_errors: list[dict[str, object]] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _l, ctx: loop_errors.append(ctx))

    with (
        patch("livekit.rtc.AudioSource", _FakeAudioSource),
        patch("livekit.rtc.LocalAudioTrack.create_audio_track"),
    ):
        room_io = RoomIO(
            session,
            room,  # type: ignore[arg-type]
            options=RoomOptions(audio_input=False, audio_output=False, text_output=False),
            _fallback_audio_output_options=AudioOutputOptions(),
        )
        try:
            with caplog.at_level("ERROR", logger="livekit.agents"):
                await room_io.start()
                fallback = room_io._ensure_participant_audio_output()
                assert fallback is not None

                # capture_frame must not hang on _subscribed_fut after publish_track fails
                frame = rtc.AudioFrame(bytes(480 * 2), 24000, 1, 480)
                await asyncio.wait_for(fallback.capture_frame(frame), timeout=1.0)
                fallback.flush()
                ev = await asyncio.wait_for(fallback.wait_for_playout(), timeout=1.0)
                assert ev.interrupted is True

            assert any(
                "failed to publish fallback participant audio output" in r.getMessage()
                for r in caplog.records
                if r.levelname == "ERROR"
            )
            assert loop_errors == []
        finally:
            loop.set_exception_handler(prev_handler)
            await room_io.aclose()


@pytest.mark.asyncio
async def test_fallback_audio_output_wakes_on_detach_while_waiting_for_subscriber() -> None:
    """Detaching a fallback RoomIO output while waiting for its first subscriber unblocks capture."""
    never_subscribed = asyncio.Event()
    publish_started = asyncio.Event()
    publication = SimpleNamespace(sid="TR_unsub", wait_for_subscription=never_subscribed.wait)

    async def _publish_track(*_args: object, **_kwargs: object) -> object:
        publish_started.set()
        return publication

    room = _FakeRoom()
    room.local_participant.publish_track = AsyncMock(side_effect=_publish_track)
    room.local_participant.set_attributes = AsyncMock()
    session = AgentSession()

    with (
        patch("livekit.rtc.AudioSource", _FakeAudioSource),
        patch("livekit.rtc.LocalAudioTrack.create_audio_track"),
    ):
        room_io = RoomIO(
            session,
            room,  # type: ignore[arg-type]
            options=RoomOptions(audio_input=False, audio_output=False, text_output=False),
            _fallback_audio_output_options=AudioOutputOptions(),
        )
        try:
            await room_io.start()
            fallback = room_io._ensure_participant_audio_output()
            assert fallback is not None
            await asyncio.wait_for(publish_started.wait(), timeout=5.0)

            frame = rtc.AudioFrame(bytes(480 * 2), 24000, 1, 480)
            capture_task = asyncio.create_task(fallback.capture_frame(frame))
            await asyncio.sleep(0)
            assert not capture_task.done()

            fallback.on_detached()
            await asyncio.wait_for(capture_task, timeout=5.0)
            fallback.flush()
            ev = await asyncio.wait_for(fallback.wait_for_playout(), timeout=5.0)
            assert ev.interrupted is True
            assert ev.playback_position == pytest.approx(0.0)
        finally:
            await room_io.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("via_proxy", [False, True])
async def test_fallback_audio_output_cancelled_while_waiting_for_subscriber_settles_on_flush(
    via_proxy: bool,
) -> None:
    """Cancelling capture while waiting for subscriber registers the segment so flush/clear settles it."""
    from livekit.agents.voice.io import _AudioSinkProxy

    never_subscribed = asyncio.Event()
    publish_started = asyncio.Event()
    publication = SimpleNamespace(
        sid="TR_unsub_cancel", wait_for_subscription=never_subscribed.wait
    )

    async def _publish_track(*_args: object, **_kwargs: object) -> object:
        publish_started.set()
        return publication

    room = _FakeRoom()
    room.local_participant.publish_track = AsyncMock(side_effect=_publish_track)
    room.local_participant.set_attributes = AsyncMock()
    session = AgentSession()

    with (
        patch("livekit.rtc.AudioSource", _FakeAudioSource),
        patch("livekit.rtc.LocalAudioTrack.create_audio_track"),
    ):
        room_io = RoomIO(
            session,
            room,  # type: ignore[arg-type]
            options=RoomOptions(audio_input=False, audio_output=False, text_output=False),
            _fallback_audio_output_options=AudioOutputOptions(),
        )
        try:
            await room_io.start()
            fallback = room_io._ensure_participant_audio_output()
            assert fallback is not None
            await asyncio.wait_for(publish_started.wait(), timeout=5.0)

            sink = _AudioSinkProxy(fallback) if via_proxy else fallback
            sink.on_attached()

            frame = rtc.AudioFrame(bytes(480 * 2), 24000, 1, 480)
            capture_task = asyncio.create_task(sink.capture_frame(frame))
            await asyncio.sleep(0)
            assert not capture_task.done()

            capture_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await capture_task

            sink.flush()
            sink.clear_buffer()
            ev = await asyncio.wait_for(sink.wait_for_playout(), timeout=5.0)
            assert ev.interrupted is True
            assert ev.playback_position == pytest.approx(0.0)
            assert fallback._pending_playback_count == 0
        finally:
            await room_io.aclose()


@pytest.mark.asyncio
async def test_fallback_audio_output_proxy_swap_while_waiting_does_not_leak_pending_count() -> None:
    """Swapping a proxy away from a fallback waiting for subscriber leaves fallback pending count at 0."""
    from livekit.agents.voice.io import _AudioSinkProxy

    never_subscribed = asyncio.Event()
    publish_started = asyncio.Event()
    publication = SimpleNamespace(sid="TR_unsub_swap", wait_for_subscription=never_subscribed.wait)

    async def _publish_track(*_args: object, **_kwargs: object) -> object:
        publish_started.set()
        return publication

    room = _FakeRoom()
    room.local_participant.publish_track = AsyncMock(side_effect=_publish_track)
    room.local_participant.set_attributes = AsyncMock()
    session = AgentSession()

    from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities

    class _ReplacementSink(AudioOutput):
        def __init__(self) -> None:
            super().__init__(
                label="replacement",
                capabilities=AudioOutputCapabilities(pause=False),
                sample_rate=24000,
            )
            self.frames: list[rtc.AudioFrame] = []

        async def capture_frame(self, frame: rtc.AudioFrame) -> None:
            await super().capture_frame(frame)
            self.frames.append(frame)

        def flush(self) -> None:
            super().flush()
            if self._pending_playback_count > 0:
                self.on_playback_finished(
                    playback_position=sum(f.duration for f in self.frames),
                    interrupted=False,
                )

        def clear_buffer(self) -> None:
            if self._pending_playback_count > 0:
                self.on_playback_finished(playback_position=0.0, interrupted=True)

    with (
        patch("livekit.rtc.AudioSource", _FakeAudioSource),
        patch("livekit.rtc.LocalAudioTrack.create_audio_track"),
    ):
        room_io = RoomIO(
            session,
            room,  # type: ignore[arg-type]
            options=RoomOptions(audio_input=False, audio_output=False, text_output=False),
            _fallback_audio_output_options=AudioOutputOptions(),
        )
        try:
            await room_io.start()
            fallback = room_io._ensure_participant_audio_output()
            assert fallback is not None
            await asyncio.wait_for(publish_started.wait(), timeout=5.0)

            proxy = _AudioSinkProxy(fallback)
            proxy.on_attached()
            replacement = _ReplacementSink()

            frame1 = rtc.AudioFrame(bytes(480 * 2), 24000, 1, 480)
            frame2 = rtc.AudioFrame(bytes(480 * 2), 24000, 1, 480)
            capture_task = asyncio.create_task(proxy.capture_frame(frame1))
            await asyncio.sleep(0)
            assert not capture_task.done()

            # Swap proxy to replacement sink while frame1 is waiting on fallback
            proxy.set_next_in_chain(replacement)
            await asyncio.wait_for(capture_task, timeout=5.0)
            # Fallback must NOT have leaked a pending segment count
            assert fallback._pending_playback_count == 0

            # Remaining frame2 goes to replacement sink and finishes cleanly
            await proxy.capture_frame(frame2)
            proxy.flush()
            ev = await asyncio.wait_for(proxy.wait_for_playout(), timeout=5.0)
            assert ev.interrupted is False
            assert len(replacement.frames) == 1
        finally:
            await room_io.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "input_rate,output_rate,in_channels,out_channels",
    [
        (24000, 24000, 1, 2),
        (16000, 48000, 1, 2),
        (24000, 24000, 2, 1),
    ],
)
async def test_fallback_audio_output_converts_channels_and_sample_rate_preserving_duration(
    input_rate: int,
    output_rate: int,
    in_channels: int,
    out_channels: int,
) -> None:
    """Fallback RoomIO output converts frame channels (and sample rate) to match its AudioSource."""
    subscribed = asyncio.Event()
    subscribed.set()
    publication = SimpleNamespace(sid="TR_stereo", wait_for_subscription=subscribed.wait)
    room = _FakeRoom()
    room.local_participant.publish_track = AsyncMock(return_value=publication)
    room.local_participant.set_attributes = AsyncMock()
    session = AgentSession()
    sources: list[_FakeAudioSource] = []

    class _RecordingSource(_FakeAudioSource):
        def __init__(self, sample_rate: int, num_channels: int, **_kwargs: object) -> None:
            super().__init__(sample_rate, num_channels)
            self.sample_rate = sample_rate
            self.num_channels = num_channels
            sources.append(self)

    with (
        patch("livekit.rtc.AudioSource", _RecordingSource),
        patch("livekit.rtc.LocalAudioTrack.create_audio_track"),
    ):
        room_io = RoomIO(
            session,
            room,  # type: ignore[arg-type]
            options=RoomOptions(audio_input=False, audio_output=False, text_output=False),
            _fallback_audio_output_options=AudioOutputOptions(
                sample_rate=output_rate,
                num_channels=out_channels,
            ),
        )
        try:
            await room_io.start()
            fallback = room_io._ensure_participant_audio_output()
            assert fallback is not None
            await asyncio.wait_for(fallback.subscribed, timeout=5.0)

            # Push 1.0s of audio in 20ms frames
            samples_per_chunk = input_rate // 50
            chunk_data = b"\x01\x02" * (samples_per_chunk * in_channels)
            for _ in range(50):
                frame = rtc.AudioFrame(
                    data=chunk_data,
                    sample_rate=input_rate,
                    num_channels=in_channels,
                    samples_per_channel=samples_per_chunk,
                )
                await fallback.capture_frame(frame)
            fallback.flush()
            ev = await asyncio.wait_for(fallback.wait_for_playout(), timeout=5.0)
            assert ev.interrupted is False

            assert len(sources) == 1
            captured = sources[0].captured
            assert len(captured) > 0
            assert all(f.num_channels == out_channels for f in captured)
            assert all(f.sample_rate == output_rate for f in captured)
            rendered_duration = sum(f.duration for f in captured)
            assert rendered_duration == pytest.approx(1.0, abs=0.05)
        finally:
            await room_io.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "input_rate,output_rate,samples_per_channel",
    [
        (24000, 48000, 480),  # 20ms at 24k -> buffered until flush by AudioResampler
        (48000, 24000, 480),  # 10ms at 48k -> buffered until flush by AudioResampler
    ],
)
async def test_fallback_audio_output_short_resampled_segment_buffered_until_flush_completes(
    input_rate: int,
    output_rate: int,
    samples_per_channel: int,
) -> None:
    """A short resampled segment buffered entirely until flush() still registers and completes playout."""
    from livekit.agents.voice.io import _AudioSinkProxy

    subscribed = asyncio.Event()
    subscribed.set()
    publication = SimpleNamespace(sid="TR_short_resamp", wait_for_subscription=subscribed.wait)
    room = _FakeRoom()
    room.local_participant.publish_track = AsyncMock(return_value=publication)
    room.local_participant.set_attributes = AsyncMock()
    session = AgentSession()
    sources: list[_FakeAudioSource] = []

    class _RecordingSource(_FakeAudioSource):
        def __init__(self, sample_rate: int, num_channels: int, **_kwargs: object) -> None:
            super().__init__(sample_rate, num_channels)
            sources.append(self)

    with (
        patch("livekit.rtc.AudioSource", _RecordingSource),
        patch("livekit.rtc.LocalAudioTrack.create_audio_track"),
    ):
        room_io = RoomIO(
            session,
            room,  # type: ignore[arg-type]
            options=RoomOptions(audio_input=False, audio_output=False, text_output=False),
            _fallback_audio_output_options=AudioOutputOptions(
                sample_rate=output_rate,
                num_channels=2,
            ),
        )
        try:
            await room_io.start()
            fallback = room_io._ensure_participant_audio_output()
            assert fallback is not None
            await asyncio.wait_for(fallback.subscribed, timeout=5.0)

            proxy = _AudioSinkProxy(fallback)
            proxy.on_attached()

            frame = rtc.AudioFrame(
                data=b"\x01\x02" * samples_per_channel,
                sample_rate=input_rate,
                num_channels=1,
                samples_per_channel=samples_per_channel,
            )
            await proxy.capture_frame(frame)
            # Segment must already be registered on fallback even though resampler buffered all audio
            assert fallback.captured_playout_segments == 1
            proxy.flush()

            ev = await asyncio.wait_for(proxy.wait_for_playout(), timeout=5.0)
            assert ev.interrupted is False
            assert ev.playback_position > 0.0
            assert fallback._pending_playback_count == 0
            assert proxy._pending_playback_count == 0
            assert len(sources) == 1
            assert sum(f.duration for f in sources[0].captured) == pytest.approx(
                samples_per_channel / input_rate, abs=0.005
            )
        finally:
            await room_io.aclose()


@pytest.mark.asyncio
async def test_fallback_audio_output_resampled_zero_output_settles_with_zero_duration() -> None:
    """If the resampler emits no frames on either push() or flush(), playout settles at 0s instead of hanging."""
    from livekit.agents.voice.io import _AudioSinkProxy

    class _EmptyResampler:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def push(self, _frame: rtc.AudioFrame) -> list[rtc.AudioFrame]:
            return []

        def flush(self) -> list[rtc.AudioFrame]:
            return []

    subscribed = asyncio.Event()
    subscribed.set()
    publication = SimpleNamespace(sid="TR_zero_resamp", wait_for_subscription=subscribed.wait)
    room = _FakeRoom()
    room.local_participant.publish_track = AsyncMock(return_value=publication)
    room.local_participant.set_attributes = AsyncMock()
    session = AgentSession()

    with (
        patch("livekit.rtc.AudioSource", _FakeAudioSource),
        patch("livekit.rtc.LocalAudioTrack.create_audio_track"),
        patch("livekit.rtc.AudioResampler", _EmptyResampler),
    ):
        room_io = RoomIO(
            session,
            room,  # type: ignore[arg-type]
            options=RoomOptions(audio_input=False, audio_output=False, text_output=False),
            _fallback_audio_output_options=AudioOutputOptions(sample_rate=48000, num_channels=1),
        )
        try:
            await room_io.start()
            fallback = room_io._ensure_participant_audio_output()
            assert fallback is not None
            await asyncio.wait_for(fallback.subscribed, timeout=5.0)

            proxy = _AudioSinkProxy(fallback)
            proxy.on_attached()

            frame = rtc.AudioFrame(
                data=b"\x01\x02" * 16,
                sample_rate=24000,
                num_channels=1,
                samples_per_channel=16,
            )
            await proxy.capture_frame(frame)
            assert fallback.captured_playout_segments == 1
            proxy.flush()

            ev = await asyncio.wait_for(proxy.wait_for_playout(), timeout=5.0)
            assert ev.interrupted is False
            assert ev.playback_position == pytest.approx(0.0)
            assert fallback._pending_playback_count == 0
            assert proxy._pending_playback_count == 0
        finally:
            await room_io.aclose()


@pytest.mark.asyncio
async def test_fallback_audio_output_cancelled_without_flush_settles_and_allows_next_segment() -> (
    None
):
    """Cancelling a direct capture without a follow-up flush still settles pending count and allows later speech."""
    subscribed = asyncio.Event()
    publish_started = asyncio.Event()
    publication = SimpleNamespace(sid="TR_cancel_no_flush", wait_for_subscription=subscribed.wait)

    async def _publish_track(*_args: object, **_kwargs: object) -> object:
        publish_started.set()
        return publication

    room = _FakeRoom()
    room.local_participant.publish_track = AsyncMock(side_effect=_publish_track)
    room.local_participant.set_attributes = AsyncMock()
    session = AgentSession()
    sources: list[_FakeAudioSource] = []

    class _RecordingSource(_FakeAudioSource):
        def __init__(self, sample_rate: int, num_channels: int, **_kwargs: object) -> None:
            super().__init__(sample_rate, num_channels)
            sources.append(self)

    with (
        patch("livekit.rtc.AudioSource", _RecordingSource),
        patch("livekit.rtc.LocalAudioTrack.create_audio_track"),
    ):
        room_io = RoomIO(
            session,
            room,  # type: ignore[arg-type]
            options=RoomOptions(audio_input=False, audio_output=False, text_output=False),
            _fallback_audio_output_options=AudioOutputOptions(sample_rate=24000, num_channels=1),
        )
        try:
            await room_io.start()
            fallback = room_io._ensure_participant_audio_output()
            assert fallback is not None
            await asyncio.wait_for(publish_started.wait(), timeout=5.0)

            frame = rtc.AudioFrame(bytes(480 * 2), 24000, 1, 480)
            capture_task = asyncio.create_task(fallback.capture_frame(frame))
            await asyncio.sleep(0)
            assert not capture_task.done()

            capture_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await capture_task

            # No flush() or clear_buffer() called — next tick must still settle pending count
            ev1 = await asyncio.wait_for(fallback.wait_for_playout(), timeout=5.0)
            assert ev1.interrupted is True
            assert ev1.playback_position == pytest.approx(0.0)
            assert fallback._pending_playback_count == 0

            # Once subscribed, a subsequent segment must play normally
            subscribed.set()
            await asyncio.wait_for(fallback.subscribed, timeout=5.0)
            await fallback.capture_frame(frame)
            fallback.flush()
            ev2 = await asyncio.wait_for(fallback.wait_for_playout(), timeout=5.0)
            assert ev2.interrupted is False
            assert ev2.playback_position > 0.0
            assert len(sources) == 1 and len(sources[0].captured) > 0
        finally:
            await room_io.aclose()
