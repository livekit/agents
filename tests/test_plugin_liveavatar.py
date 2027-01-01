"""LiveAvatar server events drive the avatar's speaking state and playback notifications."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from typing import Any

import pytest

from livekit import rtc
from livekit.agents.utils.aio.channel import ChanEmpty
from livekit.plugins.liveavatar.avatar import AvatarSession

pytestmark = pytest.mark.unit


class _FakeAudioBuffer:
    def __init__(self) -> None:
        self.started = 0
        self.finished: list[tuple[float, bool]] = []

    def notify_playback_started(self) -> None:
        self.started += 1

    def notify_playback_finished(self, playback_position: float, interrupted: bool) -> None:
        self.finished.append((playback_position, interrupted))


@pytest.fixture
def avatar(monkeypatch: pytest.MonkeyPatch) -> tuple[AvatarSession, _FakeAudioBuffer]:
    def _fake_api(*_args: Any, **_kwargs: Any) -> object:
        return object()

    monkeypatch.setattr("livekit.plugins.liveavatar.avatar.LiveAvatarAPI", _fake_api)
    session = AvatarSession(api_key="test-key", avatar_id="av-1")
    buf = _FakeAudioBuffer()
    session._audio_buffer = buf  # type: ignore[assignment]
    return session, buf


def test_session_connected_still_unblocks_forwarding(avatar):
    session, _ = avatar
    assert not session._session_connected.is_set()
    session._handle_server_event({"type": "session.state_updated", "state": "connected"})
    assert session._session_connected.is_set()


def test_state_updated_talking_marks_speaking_and_playback_started(avatar):
    session, buf = avatar
    session._handle_server_event(
        {
            "type": "agent.state_updated",
            "previous_state": "listening",
            "new_state": "talking",
        }
    )
    assert session._avatar_speaking is True
    assert buf.started == 1
    assert buf.finished == []


def test_state_updated_listening_finishes_playback(avatar):
    session, buf = avatar
    session._playback_position = 1.25
    session._handle_server_event(
        {"type": "agent.state_updated", "previous_state": "idle", "new_state": "talking"}
    )
    session._handle_server_event(
        {
            "type": "agent.state_updated",
            "previous_state": "talking",
            "new_state": "listening",
        }
    )
    assert session._avatar_speaking is False
    assert buf.started == 1
    assert buf.finished == [(1.25, False)]


def test_buffer_acks_do_not_drive_speaking_state(avatar):
    session, buf = avatar
    session._handle_server_event({"type": "agent.audio_buffer_appended"})
    session._handle_server_event({"type": "agent.audio_buffer_committed"})
    assert session._avatar_speaking is False
    assert buf.started == 0
    assert buf.finished == []


def test_speak_started_and_talking_are_idempotent(avatar):
    session, buf = avatar
    session._handle_server_event({"type": "agent.speak_started"})
    session._handle_server_event(
        {"type": "agent.state_updated", "previous_state": "idle", "new_state": "talking"}
    )
    assert session._avatar_speaking is True
    assert buf.started == 1


def test_audio_buffer_cleared_marks_interrupted(avatar):
    session, buf = avatar
    session._handle_server_event(
        {"type": "agent.state_updated", "previous_state": "idle", "new_state": "talking"}
    )
    session._handle_server_event({"type": "agent.audio_buffer_cleared"})
    session._handle_server_event(
        {"type": "agent.state_updated", "previous_state": "talking", "new_state": "idle"}
    )
    assert session._avatar_interrupted is True
    assert session._avatar_speaking is False
    assert buf.finished == []


def test_error_event_is_logged(avatar, caplog: pytest.LogCaptureFixture):
    session, buf = avatar
    with caplog.at_level(logging.ERROR, logger="livekit.plugins.liveavatar"):
        session._handle_server_event(
            {
                "type": "error",
                "error": {"type": "invalid_request_error", "message": "bad audio"},
            }
        )
    record = next(r for r in caplog.records if r.getMessage() == "received a LiveAvatar error")
    assert getattr(record, "lk.pii.error")["type"] == "invalid_request_error"
    assert "bad audio" not in record.getMessage()
    assert session._avatar_speaking is False
    assert buf.started == 0


async def test_barge_in_sends_interrupt_after_talking(avatar):
    session, _buf = avatar
    session._handle_server_event(
        {"type": "agent.state_updated", "previous_state": "idle", "new_state": "talking"}
    )
    session._audio_playing = True
    session._on_clear_buffer()
    if session._tasks:
        await asyncio.gather(*session._tasks)

    msg = session._msg_ch.recv_nowait()
    assert msg["type"] == "agent.interrupt"


async def test_barge_in_skips_interrupt_when_never_talking(avatar):
    session, _buf = avatar
    session._handle_server_event({"type": "agent.audio_buffer_appended"})
    session._audio_playing = True
    session._on_clear_buffer()
    if session._tasks:
        await asyncio.gather(*session._tasks)

    with pytest.raises(ChanEmpty):
        session._msg_ch.recv_nowait()


class _FakeWebSocket:
    def __init__(self) -> None:
        self.closed = False
        self.sent: list[dict[str, Any]] = []
        self._blocked = asyncio.Event()

    async def send_json(self, *, data: dict[str, Any]) -> None:
        self.sent.append(data)

    async def receive(self) -> Any:
        await self._blocked.wait()
        return SimpleNamespace(type=None, data="")

    async def close(self) -> None:
        self.closed = True


class _FakeHttpSession:
    def __init__(
        self, ws: _FakeWebSocket | None = None, *, block_connect: asyncio.Event | None = None
    ) -> None:
        self._ws = ws
        self._block_connect = block_connect
        self.connect_started = asyncio.Event()

    async def ws_connect(self, *, url: str) -> _FakeWebSocket:
        self.connect_started.set()
        if self._block_connect is not None:
            await self._block_connect.wait()
        assert self._ws is not None
        return self._ws


class _FakeLiveAvatarAPI:
    def __init__(self, http_session: _FakeHttpSession) -> None:
        self._http_session = http_session
        self.stopped: list[tuple[str, str]] = []

    def _ensure_http_session(self) -> _FakeHttpSession:
        return self._http_session

    async def create_streaming_session(self, **_kwargs: Any) -> dict[str, Any]:
        return {"data": {"session_id": "sess-1", "session_token": "tok-1"}}

    async def start_streaming_session(self, session_id: str, session_token: str) -> dict[str, Any]:
        return {"data": {"ws_url": "wss://liveavatar.invalid/ws"}}

    async def stop_streaming_session(self, session_id: str, session_token: str) -> dict[str, Any]:
        self.stopped.append((session_id, session_token))
        return {"code": 100}


class _FakeOutput:
    def __init__(self) -> None:
        self.audio_tail: Any = None

    def replace_audio_tail(self, audio_output: Any) -> None:
        self.audio_tail = audio_output


class _FakeAgentSession(rtc.EventEmitter[str]):
    def __init__(self) -> None:
        super().__init__()
        self.output = _FakeOutput()


class _FakeRoom(rtc.EventEmitter[str]):
    def __init__(self) -> None:
        super().__init__()
        self.name = "test-room"
        self.local_participant = SimpleNamespace(identity="agent-local")
        self.remote_participants: dict[str, Any] = {}

    def isconnected(self) -> bool:
        return True


_TEST_API_SECRET = "test-livekit-api-secret-at-least-32-bytes"


async def test_aclose_stops_session_closes_ws_and_detaches_listeners(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _FakeWebSocket()
    http = _FakeHttpSession(ws=ws)
    api = _FakeLiveAvatarAPI(http)
    monkeypatch.setattr("livekit.plugins.liveavatar.avatar.LiveAvatarAPI", lambda *_, **__: api)

    session = AvatarSession(api_key="test-key", avatar_id="av-1")
    agent_session = _FakeAgentSession()
    room = _FakeRoom()

    await session.start(
        agent_session,  # type: ignore[arg-type]
        room,  # type: ignore[arg-type]
        livekit_url="wss://livekit.invalid",
        livekit_api_key="lk-key",
        livekit_api_secret=_TEST_API_SECRET,
    )
    await asyncio.wait_for(http.connect_started.wait(), timeout=1.0)
    await asyncio.sleep(0)

    assert session._main_atask is not None
    assert not session._main_atask.done()

    await session.aclose()

    assert session._main_atask is None
    assert ws.closed is True
    assert api.stopped == [("sess-1", "tok-1")]
    assert session._msg_ch.closed is True

    # listeners on agent_session and _audio_buffer must be detached
    send_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(session, "send_event", send_calls.append)
    agent_session.emit("agent_state_changed", SimpleNamespace(new_state="idle"))
    assert send_calls == []

    assert session._audio_buffer is not None
    session._audio_playing = True
    session._audio_buffer.clear_buffer()
    assert session._tasks == set()

    # calling aclose() again is idempotent and does not stop the remote session twice
    await session.aclose()
    assert api.stopped == [("sess-1", "tok-1")]


async def test_aclose_stops_remote_session_when_cancelled_during_ws_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    block_connect = asyncio.Event()
    http = _FakeHttpSession(block_connect=block_connect)
    api = _FakeLiveAvatarAPI(http)
    monkeypatch.setattr("livekit.plugins.liveavatar.avatar.LiveAvatarAPI", lambda *_, **__: api)

    session = AvatarSession(api_key="test-key", avatar_id="av-1")
    agent_session = _FakeAgentSession()
    room = _FakeRoom()

    await session.start(
        agent_session,  # type: ignore[arg-type]
        room,  # type: ignore[arg-type]
        livekit_url="wss://livekit.invalid",
        livekit_api_key="lk-key",
        livekit_api_secret=_TEST_API_SECRET,
    )
    await asyncio.wait_for(http.connect_started.wait(), timeout=1.0)

    await session.aclose()

    assert session._main_atask is None
    assert api.stopped == [("sess-1", "tok-1")]


async def test_aclose_stops_remote_session_when_start_fails_after_create(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    http = _FakeHttpSession()
    api = _FakeLiveAvatarAPI(http)

    async def _fail_start(session_id: str, session_token: str) -> dict[str, Any]:
        raise RuntimeError("start failed")

    monkeypatch.setattr(api, "start_streaming_session", _fail_start)
    monkeypatch.setattr("livekit.plugins.liveavatar.avatar.LiveAvatarAPI", lambda *_, **__: api)

    session = AvatarSession(api_key="test-key", avatar_id="av-1")
    agent_session = _FakeAgentSession()
    room = _FakeRoom()

    with pytest.raises(RuntimeError, match="start failed"):
        await session.start(
            agent_session,  # type: ignore[arg-type]
            room,  # type: ignore[arg-type]
            livekit_url="wss://livekit.invalid",
            livekit_api_key="lk-key",
            livekit_api_secret=_TEST_API_SECRET,
        )

    await session.aclose()

    assert api.stopped == [("sess-1", "tok-1")]


async def test_aclose_before_start_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    http = _FakeHttpSession()
    api = _FakeLiveAvatarAPI(http)
    monkeypatch.setattr("livekit.plugins.liveavatar.avatar.LiveAvatarAPI", lambda *_, **__: api)

    session = AvatarSession(api_key="test-key", avatar_id="av-1")
    await session.aclose()

    assert api.stopped == []


async def test_aclose_waits_for_in_flight_remote_stop_from_agent_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _FakeWebSocket()
    http = _FakeHttpSession(ws=ws)
    api = _FakeLiveAvatarAPI(http)
    stop_started = asyncio.Event()
    allow_stop_finish = asyncio.Event()
    stop_cancelled = False

    async def _slow_stop(session_id: str, session_token: str) -> dict[str, Any]:
        nonlocal stop_cancelled
        stop_started.set()
        try:
            await allow_stop_finish.wait()
        except asyncio.CancelledError:
            stop_cancelled = True
            raise
        api.stopped.append((session_id, session_token))
        return {"code": 100}

    monkeypatch.setattr(api, "stop_streaming_session", _slow_stop)
    monkeypatch.setattr("livekit.plugins.liveavatar.avatar.LiveAvatarAPI", lambda *_, **__: api)

    session = AvatarSession(api_key="test-key", avatar_id="av-1")
    agent_session = _FakeAgentSession()
    room = _FakeRoom()

    await session.start(
        agent_session,  # type: ignore[arg-type]
        room,  # type: ignore[arg-type]
        livekit_url="wss://livekit.invalid",
        livekit_api_key="lk-key",
        livekit_api_secret=_TEST_API_SECRET,
    )
    await asyncio.wait_for(http.connect_started.wait(), timeout=1.0)
    await asyncio.sleep(0)

    # agent_session closes first (as in job shutdown), starting the remote stop in _main_task
    agent_session.emit("close", SimpleNamespace())
    await asyncio.wait_for(stop_started.wait(), timeout=1.0)

    # avatar.aclose() runs while the remote stop is still in flight
    aclose_task = asyncio.create_task(session.aclose())
    await asyncio.sleep(0)
    assert not aclose_task.done()

    allow_stop_finish.set()
    await asyncio.wait_for(aclose_task, timeout=1.0)

    assert stop_cancelled is False
    assert ws.closed is True
    assert api.stopped == [("sess-1", "tok-1")]


async def test_aclose_completes_pending_playback_as_interrupted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _FakeWebSocket()
    http = _FakeHttpSession(ws=ws)
    api = _FakeLiveAvatarAPI(http)
    monkeypatch.setattr("livekit.plugins.liveavatar.avatar.LiveAvatarAPI", lambda *_, **__: api)

    session = AvatarSession(api_key="test-key", avatar_id="av-1")
    agent_session = _FakeAgentSession()
    room = _FakeRoom()

    await session.start(
        agent_session,  # type: ignore[arg-type]
        room,  # type: ignore[arg-type]
        livekit_url="wss://livekit.invalid",
        livekit_api_key="lk-key",
        livekit_api_secret=_TEST_API_SECRET,
    )
    await asyncio.wait_for(http.connect_started.wait(), timeout=1.0)
    await asyncio.sleep(0)

    assert session._audio_buffer is not None
    finished: list[tuple[float, bool]] = []
    monkeypatch.setattr(
        session._audio_buffer,
        "notify_playback_finished",
        lambda *, playback_position, interrupted: finished.append((playback_position, interrupted)),
    )

    session._audio_playing = True
    session._avatar_speaking = True
    session._playback_position = 0.75

    await session.aclose()

    assert session._audio_playing is False
    assert session._avatar_speaking is False
    assert session._playback_position == 0.0
    assert finished == [(0.75, True)]
