# Copyright 2026 LiveKit, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import asyncio
import json
from array import array
from dataclasses import dataclass, field
from typing import Any

import pytest
from aiohttp import WSMsgType, web

from livekit import api as lk_api, rtc
from livekit.agents import Agent, AgentSession, ErrorEvent
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession
from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities
from livekit.agents.voice.room_io import ATTRIBUTE_PUBLISH_ON_BEHALF
from livekit.agents.voice.transcription.synchronizer import TranscriptSynchronizer
from livekit.plugins.icosia import (
    ICOSIA_SAMPLE_RATE,
    AvatarError,
    AvatarSession,
    IcosiaAPIClient,
    IcosiaAPIError,
    IcosiaCommandError,
    IcosiaError,
    IcosiaRealtimeController,
    Pcm24kMonoResampler,
    downmix_int16_to_mono,
)
from livekit.plugins.icosia.avatar import _audio_tail


class _DummyAudioOutput(AudioOutput):
    def __init__(self) -> None:
        super().__init__(
            label="dummy_prev",
            capabilities=AudioOutputCapabilities(pause=False),
            sample_rate=24_000,
        )
        self.captured_frames: int = 0
        self.flushed_count: int = 0

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        self.captured_frames += 1
        self.on_playback_started(created_at=0.0)

    def flush(self) -> None:
        super().flush()
        self.flushed_count += 1
        self.on_playback_finished(playback_position=0.02, interrupted=False)

    def clear_buffer(self) -> None:
        if self._pending_playback_count > 0:
            self.on_playback_finished(playback_position=0.0, interrupted=True)


class _FakeOutput:
    def __init__(self, initial: AudioOutput | None = None) -> None:
        self.audio: AudioOutput | None = initial
        self.replace_calls: list[AudioOutput] = []

    def replace_audio_tail(self, sink: AudioOutput) -> None:
        self.replace_calls.append(sink)
        self.audio = sink


class _FakeAgentSession:
    def __init__(self, initial_audio: AudioOutput | None = None) -> None:
        self.output = _FakeOutput(initial_audio)
        self.handlers: dict[str, list[Any]] = {}

    def on(self, event: str, callback: Any) -> None:
        self.handlers.setdefault(event, []).append(callback)

    def off(self, event: str, callback: Any) -> None:
        if event in self.handlers and callback in self.handlers[event]:
            self.handlers[event].remove(callback)

    def emit(self, event: str, payload: Any = None) -> None:
        for cb in list(self.handlers.get(event, [])):
            cb(payload)


class _FakeParticipant:
    def __init__(self, identity: str = "voice-agent-1") -> None:
        self.identity = identity


class _FakeRoom:
    name = "room-icosia-test"

    def __init__(self) -> None:
        self.local_participant = _FakeParticipant()
        self.remote_participants: dict[str, Any] = {}
        self.connected = True
        self.handlers: dict[str, list[Any]] = {}

    def isconnected(self) -> bool:
        return self.connected

    def on(self, event: str, callback: Any) -> None:
        self.handlers.setdefault(event, []).append(callback)

    def off(self, event: str, callback: Any) -> None:
        if event in self.handlers and callback in self.handlers[event]:
            self.handlers[event].remove(callback)

    def emit(self, event: str, *args: Any) -> None:
        for cb in list(self.handlers.get(event, [])):
            cb(*args)


@dataclass
class _MockIcosiaServer:
    expected_api_key: str = "ik_test_livekit_mock"
    fail_next_create_429: bool = False
    queue_first_poll: bool = False
    stay_queued: bool = False
    fail_first_command_busy: bool = False
    fail_session_start: bool = False
    reject_ws_handshake: bool = False
    ws_handshake_attempts: int = 0
    hold_speech_done: bool = False
    delete_delay_s: float = 0.0

    requests: list[tuple[str, str, dict[str, str]]] = field(default_factory=list)
    ws_json_events: list[dict[str, Any]] = field(default_factory=list)
    ws_audio_by_clip: dict[str, bytearray] = field(default_factory=dict)
    active_sessions: dict[str, dict[str, Any]] = field(default_factory=dict)
    _poll_counts: dict[str, int] = field(default_factory=dict)
    _seq: int = 0
    _runner: web.AppRunner | None = None
    _ws_connections: list[web.WebSocketResponse] = field(default_factory=list)
    base_url: str = ""

    async def start(self) -> str:
        app = web.Application()
        app.router.add_get("/v1/avatars", self._handle_list_avatars)
        app.router.add_get("/v1/avatars/{avatar_id}", self._handle_get_avatar)
        app.router.add_post("/v1/sessions", self._handle_create_session)
        app.router.add_get("/v1/sessions/{session_id}", self._handle_get_session)
        app.router.add_delete("/v1/sessions/{session_id}", self._handle_delete_session)
        app.router.add_post("/v1/sessions/{session_id}/keepalive", self._handle_keepalive)
        app.router.add_get("/v1/sessions/{session_id}/control", self._handle_ws)

        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        assert site._server is not None
        sockets = getattr(site._server, "sockets", None)
        assert sockets
        port = sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"
        return self.base_url

    async def stop(self) -> None:
        for ws in list(self._ws_connections):
            if not ws.closed:
                await ws.close()
        self._ws_connections.clear()
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    def _check_auth(self, request: web.Request) -> web.Response | None:
        if request.headers.get("Authorization") != f"Bearer {self.expected_api_key}":
            return web.json_response(
                {"error": {"code": "unauthorized", "message": "Invalid API key"}},
                status=401,
            )
        return None

    async def _handle_list_avatars(self, request: web.Request) -> web.Response:
        self.requests.append((request.method, request.path, dict(request.headers)))
        if err := self._check_auth(request):
            return err
        return web.json_response(
            {"avatars": [{"id": "av_ico_01", "name": "Studio Host", "status": "ready"}]}
        )

    async def _handle_get_avatar(self, request: web.Request) -> web.Response:
        self.requests.append((request.method, request.path, dict(request.headers)))
        if err := self._check_auth(request):
            return err
        if request.match_info["avatar_id"] == "av_missing":
            return web.json_response(
                {"error": {"code": "not_found", "message": "Avatar not found"}},
                status=404,
            )
        return web.json_response(
            {"id": request.match_info["avatar_id"], "name": "Studio Host", "status": "ready"}
        )

    async def _handle_create_session(self, request: web.Request) -> web.Response:
        self.requests.append((request.method, request.path, dict(request.headers)))
        if err := self._check_auth(request):
            return err
        if self.fail_next_create_429:
            self.fail_next_create_429 = False
            return web.json_response(
                {"error": {"code": "rate_limited", "message": "Too many requests"}},
                status=429,
                headers={"Retry-After": "0"},
            )
        self._seq += 1
        sid = f"sess_{self._seq}"
        state = "queued" if (self.queue_first_poll or self.stay_queued) else "ready"
        self.active_sessions[sid] = {"id": sid, "state": state, "quality": "720p"}
        return web.json_response(self.active_sessions[sid], status=201)

    async def _handle_get_session(self, request: web.Request) -> web.Response:
        self.requests.append((request.method, request.path, dict(request.headers)))
        if err := self._check_auth(request):
            return err
        sid = request.match_info["session_id"]
        sess = self.active_sessions.get(sid)
        if not sess:
            return web.json_response(
                {"error": {"code": "not_found", "message": "Session not found"}},
                status=404,
            )
        if sess["state"] == "queued" and not self.stay_queued:
            self._poll_counts[sid] = self._poll_counts.get(sid, 0) + 1
            if self._poll_counts[sid] >= 2:
                sess["state"] = "ready"
        return web.json_response(sess)

    async def _handle_delete_session(self, request: web.Request) -> web.Response:
        self.requests.append((request.method, request.path, dict(request.headers)))
        if err := self._check_auth(request):
            return err
        if self.delete_delay_s > 0:
            await asyncio.sleep(self.delete_delay_s)
        sid = request.match_info["session_id"]
        self.active_sessions.pop(sid, None)
        return web.json_response({"id": sid, "state": "ended"})

    async def _handle_keepalive(self, request: web.Request) -> web.Response:
        self.requests.append((request.method, request.path, dict(request.headers)))
        if err := self._check_auth(request):
            return err
        return web.json_response({"id": request.match_info["session_id"], "keepalive": True})

    async def _handle_ws(self, request: web.Request) -> web.StreamResponse:
        self.ws_handshake_attempts += 1
        if self.reject_ws_handshake:
            return web.Response(status=401, text="Unauthorized")
        if request.headers.get("Authorization") != f"Bearer {self.expected_api_key}":
            return web.Response(status=401, text="Unauthorized")
        if "icosia.v1" not in request.headers.get("Sec-WebSocket-Protocol", ""):
            return web.Response(status=400, text="Missing icosia.v1 subprotocol")

        ws = web.WebSocketResponse(protocols=("icosia.v1",))
        await ws.prepare(request)
        self._ws_connections.append(ws)
        sid = request.match_info["session_id"]
        current_clip_id: str | None = None

        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                if current_clip_id is not None:
                    self.ws_audio_by_clip.setdefault(current_clip_id, bytearray()).extend(msg.data)
                continue
            if msg.type != WSMsgType.TEXT:
                continue

            ev = json.loads(msg.data)
            self.ws_json_events.append(ev)
            kind = ev.get("event")
            cmd_id = str(ev.get("id", ""))

            if kind == "session.start":
                if self.fail_session_start:
                    await ws.send_json(
                        {
                            "event": "error",
                            "id": cmd_id,
                            "code": "init_failed",
                            "message": "Simulated avatar startup failure",
                        }
                    )
                    continue
                if sid in self.active_sessions:
                    self.active_sessions[sid]["state"] = "live"
                await ws.send_json(
                    {
                        "event": "session.ready",
                        "avatar": "av_ico_01",
                        "resolution": "384x672",
                        "output": "720x1280",
                        "fps": 24,
                        "cut_insert": True,
                    }
                )
            elif kind == "session.end":
                await ws.close(code=1000, message=b"ended")
                break
            elif kind == "drive.speech.audio.start":
                current_clip_id = cmd_id
                self.ws_audio_by_clip[cmd_id] = bytearray()
                await ws.send_json({"event": "command.accepted", "id": cmd_id})
            elif kind == "drive.speech.audio.end":
                cid = cmd_id or current_clip_id or ""
                current_clip_id = None
                await ws.send_json({"event": "command.on_air", "id": cid})
                if not self.hold_speech_done:
                    await ws.send_json({"event": "command.done", "id": cid})
            elif kind == "intervene.interrupt":
                current_clip_id = None
                await ws.send_json({"event": "command.accepted", "id": cmd_id})
                await ws.send_json({"event": "command.done", "id": cmd_id})
            elif self.fail_first_command_busy:
                self.fail_first_command_busy = False
                await ws.send_json(
                    {
                        "event": "command.rejected",
                        "id": cmd_id,
                        "code": "busy",
                        "message": "Renderer busy",
                    }
                )
            elif ev.get("text") == "__REJECT__":
                await ws.send_json(
                    {
                        "event": "command.rejected",
                        "id": cmd_id,
                        "code": "bad_request",
                        "message": "Bad text",
                    }
                )
            else:
                await ws.send_json({"event": "command.accepted", "id": cmd_id})
                await asyncio.sleep(0.005)
                await ws.send_json({"event": "command.on_air", "id": cmd_id})
                await ws.send_json({"event": "command.done", "id": cmd_id})

        return ws


def _pcm_frame(sample_rate: int = 24_000, num_channels: int = 1, ms: int = 20) -> rtc.AudioFrame:
    samples = int(sample_rate * ms / 1000)
    data = array("h", [500] * (samples * num_channels)).tobytes()
    return rtc.AudioFrame(
        data=data,
        sample_rate=sample_rate,
        num_channels=num_channels,
        samples_per_channel=samples,
    )


@pytest.mark.unit
def test_audio_downmix_and_resample() -> None:
    stereo = array("h", [1000, 3000, -400, 400]).tobytes()
    mono = array("h")
    mono.frombytes(downmix_int16_to_mono(stereo, num_channels=2))
    assert list(mono) == [2000, 0]

    resampler = Pcm24kMonoResampler()
    assert len(resampler.push(_pcm_frame(ICOSIA_SAMPLE_RATE, 1, 20))) == 480 * 2
    assert resampler.flush() == b""

    out_48k = resampler.push(_pcm_frame(48_000, 2, 20)) + resampler.flush()
    assert len(out_48k) > 0 and len(out_48k) % 2 == 0

    resampler.reset()
    out_16k = resampler.push(_pcm_frame(16_000, 1, 20)) + resampler.flush()
    assert len(out_16k) > 0 and len(out_16k) % 2 == 0


@pytest.mark.unit
async def test_client_and_realtime_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ICOSIA_API_KEY", raising=False)
    with pytest.raises(ValueError, match="Missing ICOSIA_API_KEY"):
        IcosiaAPIClient()

    server = _MockIcosiaServer(
        fail_next_create_429=True, queue_first_poll=True, fail_first_command_busy=True
    )
    base_url = await server.start()
    client = IcosiaAPIClient(api_key=server.expected_api_key, base_url=base_url)
    ctrl = IcosiaRealtimeController(client, "sess_1")
    try:
        sess = await client.create_session(quality="720p")
        assert sess.id == "sess_1" and sess.state == "queued"
        posts = [h for m, p, h in server.requests if m == "POST" and p == "/v1/sessions"]
        assert len(posts) == 2
        assert posts[0]["Idempotency-Key"] == posts[1]["Idempotency-Key"]

        ready_sess = await client.wait_for_session_slot(
            sess.id, timeout_s=5.0, poll_interval_s=0.01
        )
        assert ready_sess.state == "ready"

        with pytest.raises(IcosiaAPIError) as api_err:
            await client.get_avatar("av_missing")
        assert api_err.value.status == 404 and api_err.value.code == "not_found"

        ready = await ctrl.start_avatar(avatar_id="av_ico_01")
        assert ready.resolution == (384, 672)
        assert ready.output == (720, 1280)
        assert ready.fps == 24

        receipt = await ctrl.send_command(
            {"event": "drive.speech.text", "text": "Hello ICO-1"}, wait_for="done"
        )
        assert receipt.done is not None and receipt.done["event"] == "command.done"

        with pytest.raises(IcosiaCommandError) as cmd_err:
            await ctrl.send_command({"event": "drive.speech.text", "text": "__REJECT__"})
        assert cmd_err.value.code == "bad_request"
    finally:
        await ctrl.aclose()
        await client.aclose()
        await server.stop()


@pytest.mark.unit
async def test_avatar_session_lifecycle_and_audio_tail_restore() -> None:
    server = _MockIcosiaServer()
    base_url = await server.start()

    prev_sink: AudioOutput = _DummyAudioOutput()
    fake_session = _FakeAgentSession(initial_audio=prev_sink)
    fake_room = _FakeRoom()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        quality="720p",
        profile="interactive_stream",
        idle_mode="silent_listen",
        keepalive_interval_s=0,
    )
    assert isinstance(avatar, BaseAvatarSession)
    assert avatar.provider == "icosia"
    assert avatar.avatar_identity == "icosia-avatar-agent"

    try:
        await avatar.start(
            fake_session,  # type: ignore[arg-type]
            fake_room,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        assert fake_session.output.audio is avatar.audio_output
        assert avatar.ready_info is not None
        assert avatar.ready_info.resolution == (384, 672)

        start_ev = next(e for e in server.ws_json_events if e.get("event") == "session.start")
        lk_out = start_ev["outputs"][0]
        assert lk_out["type"] == "livekit"
        assert lk_out["data_channel"] is True

        claims = lk_api.TokenVerifier(lk_key, lk_secret).verify(lk_out["token"])
        assert claims.identity == "icosia-avatar-agent"
        assert claims.attributes is not None
        assert claims.attributes.get(ATTRIBUTE_PUBLISH_ON_BEHALF) == "voice-agent-1"
        assert claims.video is not None
        assert claims.video.room == "room-icosia-test"
        assert claims.video.can_publish is True
        assert claims.video.can_publish_data is True

        audio_out = avatar.audio_output
        assert audio_out is not None
        await audio_out.capture_frame(_pcm_frame(sample_rate=48_000, num_channels=2, ms=20))
        await audio_out.capture_frame(_pcm_frame(sample_rate=48_000, num_channels=2, ms=20))
        audio_out.flush()
        ev1 = await asyncio.wait_for(audio_out.wait_for_playout(), timeout=5.0)
        assert ev1.interrupted is False and ev1.playback_position > 0.0
        assert len(server.ws_audio_by_clip) == 1

        await audio_out.capture_frame(_pcm_frame(sample_rate=24_000, num_channels=1, ms=20))
        audio_out.clear_buffer()
        ev2 = await asyncio.wait_for(audio_out.wait_for_playout(), timeout=5.0)
        assert ev2.interrupted is True
        await asyncio.sleep(0.05)

        await avatar.perform(presets=["wave", "nod"])
        await avatar.showcase_product("pr_serum_01", text="Show bottle", hold_windows=2)
        await avatar.set_state("listening", intensity="normal")
        await avatar.set_pose(keyframe="kf_stand_01")
        await avatar.reset_anchor()

        sent_kinds = {e.get("event") for e in server.ws_json_events}
        assert {
            "session.start",
            "drive.speech.audio.start",
            "drive.speech.audio.end",
            "intervene.interrupt",
            "intervene.perform",
            "intervene.state",
            "anchor.set",
            "anchor.reset",
        }.issubset(sent_kinds)
    finally:
        await avatar.aclose()
        await server.stop()

    assert id(fake_session.output.audio) == id(prev_sink)
    assert any(m == "DELETE" and p == "/v1/sessions/sess_1" for m, p, _ in server.requests)


@pytest.mark.unit
async def test_real_agent_session_transcription_wrapper_restore_and_detach() -> None:
    server = _MockIcosiaServer()
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_room = _FakeRoom()

    # 1. Session-first: room audio sink wrapped by TranscriptSynchronizer -> restored on aclose()
    session_first = AgentSession[Any]()
    prev_sink = _DummyAudioOutput()
    sync_first = TranscriptSynchronizer(next_in_chain_audio=prev_sink, next_in_chain_text=None)
    session_first.output.audio = sync_first.audio_output
    avatar_first = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    try:
        await avatar_first.start(
            session_first,
            fake_room,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        assert session_first.output.audio is sync_first.audio_output
        assert _audio_tail(session_first.output.audio) is avatar_first.audio_output

        await avatar_first.aclose()
        assert session_first.output.audio is sync_first.audio_output
        assert id(_audio_tail(session_first.output.audio)) == id(prev_sink)
    finally:
        await avatar_first.aclose()
        await sync_first.aclose()
        await session_first.aclose()

    # 2. Avatar-first: no prior sink, RoomIO wraps avatar sink in TranscriptSynchronizer -> detached
    session_avatar_first = AgentSession[Any]()
    avatar_second = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    sync_second: TranscriptSynchronizer | None = None
    try:
        await avatar_second.start(
            session_avatar_first,
            fake_room,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        assert session_avatar_first.output.audio is avatar_second.audio_output
        assert session_avatar_first.output.audio is not None
        sync_second = TranscriptSynchronizer(
            next_in_chain_audio=session_avatar_first.output.audio,
            next_in_chain_text=None,
        )
        session_avatar_first.output.audio = sync_second.audio_output

        await avatar_second.aclose()
        assert session_avatar_first.output.audio is None
    finally:
        await avatar_second.aclose()
        if sync_second is not None:
            await sync_second.aclose()
        await session_avatar_first.aclose()
        await server.stop()


@pytest.mark.unit
async def test_post_flush_barge_in_reports_interrupted_once() -> None:
    server = _MockIcosiaServer(hold_speech_done=True)
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_session = _FakeAgentSession()
    fake_room = _FakeRoom()

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    try:
        await avatar.start(
            fake_session,  # type: ignore[arg-type]
            fake_room,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        audio_out = avatar.audio_output
        assert audio_out is not None
        finished_events: list[Any] = []
        audio_out.on("playback_finished", finished_events.append)

        for _ in range(25):  # 500 ms total audio
            await audio_out.capture_frame(_pcm_frame(sample_rate=24_000, num_channels=1, ms=20))
        audio_out.flush()
        await asyncio.sleep(0.05)

        audio_out.clear_buffer()
        ev = await asyncio.wait_for(audio_out.wait_for_playout(), timeout=5.0)
        assert ev.interrupted is True
        assert 0.0 <= ev.playback_position < 0.5
        await asyncio.sleep(0.05)
        assert len(finished_events) == 1
    finally:
        await avatar.aclose()
        await server.stop()


@pytest.mark.unit
async def test_startup_failure_rolls_back_queued_and_ws_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_room = _FakeRoom()

    # 1. Queue polling timeout deletes the queued session
    server_queue = _MockIcosiaServer(stay_queued=True)
    base_url_queue = await server_queue.start()
    avatar_queue = AvatarSession(
        api_key=server_queue.expected_api_key,
        base_url=base_url_queue,
        keepalive_interval_s=0,
    )
    orig_wait = avatar_queue._client.wait_for_session_slot

    async def _fast_timeout_wait(session_id: str) -> Any:
        return await orig_wait(session_id, timeout_s=0.05, poll_interval_s=0.01)

    monkeypatch.setattr(avatar_queue._client, "wait_for_session_slot", _fast_timeout_wait)
    try:
        with pytest.raises(IcosiaError, match="remained queued"):
            await avatar_queue.start(
                _FakeAgentSession(),  # type: ignore[arg-type]
                fake_room,  # type: ignore[arg-type]
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
        assert server_queue.active_sessions == {}
        assert any(
            m == "DELETE" and p == "/v1/sessions/sess_1" for m, p, _ in server_queue.requests
        )
    finally:
        await avatar_queue.aclose()
        await server_queue.stop()

    # 2. Realtime session.start error closes WS and deletes the allocated session
    server_ws = _MockIcosiaServer(fail_session_start=True)
    base_url_ws = await server_ws.start()
    avatar_ws = AvatarSession(
        api_key=server_ws.expected_api_key,
        base_url=base_url_ws,
        keepalive_interval_s=0,
    )
    try:
        with pytest.raises(IcosiaCommandError):
            await avatar_ws.start(
                _FakeAgentSession(),  # type: ignore[arg-type]
                fake_room,  # type: ignore[arg-type]
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
        assert server_ws.active_sessions == {}
        assert any(m == "DELETE" and p == "/v1/sessions/sess_1" for m, p, _ in server_ws.requests)
    finally:
        await avatar_ws.aclose()
        await server_ws.stop()

    # 3. Rejected WS handshake strips auth headers from error and cleans up allocated session
    server_hs = _MockIcosiaServer(reject_ws_handshake=True)
    base_url_hs = await server_hs.start()
    avatar_hs = AvatarSession(
        api_key=server_hs.expected_api_key,
        base_url=base_url_hs,
        keepalive_interval_s=0,
    )
    try:
        with pytest.raises(IcosiaError, match="HTTP 401") as hs_err:
            await avatar_hs.start(
                _FakeAgentSession(),  # type: ignore[arg-type]
                fake_room,  # type: ignore[arg-type]
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
        assert server_hs.expected_api_key not in repr(hs_err.value)
        assert hs_err.value.__cause__ is None
        assert server_hs.active_sessions == {}
        assert any(m == "DELETE" and p == "/v1/sessions/sess_1" for m, p, _ in server_hs.requests)
    finally:
        await avatar_hs.aclose()
        await server_hs.stop()


@pytest.mark.unit
async def test_agent_session_close_during_provisioning_cancels_and_deletes_session() -> None:
    server = _MockIcosiaServer(stay_queued=True, delete_delay_s=0.05)
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_session = _FakeAgentSession()
    fake_room = _FakeRoom()

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=20.0,
    )
    shutdown_callbacks_ran = False
    caught_error: Exception | None = None

    async def _entrypoint() -> None:
        await avatar.start(
            fake_session,  # type: ignore[arg-type]
            fake_room,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )

    async def _job_runner() -> None:
        nonlocal shutdown_callbacks_ran, caught_error
        try:
            await _entrypoint()
        except Exception as exc:
            caught_error = exc
        # Simulates _shutdown_job running shutdown callbacks after except Exception
        shutdown_callbacks_ran = True

    try:
        # 1. Session-driven close during inline entrypoint startup raises IcosiaError, not CancelledError
        job_task = asyncio.create_task(_job_runner())
        for _ in range(200):
            if server.active_sessions:
                break
            await asyncio.sleep(0.005)
        assert "sess_1" in server.active_sessions

        fake_session.emit("close", None)
        await asyncio.sleep(0.01)
        fake_room.connected = False  # room disconnects while DELETE is still pending
        await asyncio.wait_for(job_task, timeout=3.0)

        assert isinstance(caught_error, IcosiaError)
        assert shutdown_callbacks_ran is True
        assert server.active_sessions == {}
        assert any(m == "DELETE" and p == "/v1/sessions/sess_1" for m, p, _ in server.requests)
        assert fake_session.output.audio is None
        assert avatar._keepalive_task is None

        # 2. External caller cancellation still propagates CancelledError while deleting session
        fake_room.connected = True
        avatar2 = AvatarSession(
            api_key=server.expected_api_key,
            base_url=base_url,
            keepalive_interval_s=20.0,
        )
        ext_task = asyncio.create_task(
            avatar2.start(
                _FakeAgentSession(),  # type: ignore[arg-type]
                fake_room,  # type: ignore[arg-type]
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
        )
        for _ in range(200):
            if "sess_2" in server.active_sessions:
                break
            await asyncio.sleep(0.005)
        assert "sess_2" in server.active_sessions

        ext_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(ext_task, timeout=3.0)
        assert server.active_sessions == {}
        assert any(m == "DELETE" and p == "/v1/sessions/sess_2" for m, p, _ in server.requests)
        await avatar2.aclose()
    finally:
        await avatar.aclose()
        await server.stop()


@pytest.mark.unit
async def test_closed_avatar_settles_in_flight_wrapped_reply_playout() -> None:
    server = _MockIcosiaServer()
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_room = _FakeRoom()
    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    sync: TranscriptSynchronizer | None = None
    try:
        await avatar.start(
            session,
            fake_room,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        assert session.output.audio is not None
        sync = TranscriptSynchronizer(
            next_in_chain_audio=session.output.audio,
            next_in_chain_text=None,
        )
        session.output.audio = sync.audio_output
        retained_output = session.output.audio

        await avatar.aclose()
        assert session.output.audio is None

        await retained_output.capture_frame(_pcm_frame())
        await retained_output.capture_frame(_pcm_frame())
        retained_output.flush()
        ev = await asyncio.wait_for(retained_output.wait_for_playout(), timeout=2.0)
        assert ev.interrupted is True
        assert ev.playback_position == 0.0
    finally:
        await avatar.aclose()
        if sync is not None:
            await sync.aclose()
        await session.aclose()
        await server.stop()


@pytest.mark.unit
async def test_ws_reconnect_exhausted_falls_back_to_room_audio_and_emits_error() -> None:
    server = _MockIcosiaServer()
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_room = _FakeRoom()

    session = AgentSession[Any]()
    prev_sink = _DummyAudioOutput()
    sync = TranscriptSynchronizer(next_in_chain_audio=prev_sink, next_in_chain_text=None)
    session.output.audio = sync.audio_output

    session_errors: list[ErrorEvent] = []
    session_closes: list[Any] = []
    avatar_errors: list[AvatarError] = []
    session.on("error", session_errors.append)
    session.on("close", session_closes.append)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    avatar.on("error", avatar_errors.append)

    try:
        await avatar.start(
            session,
            fake_room,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        assert avatar._controller is not None
        avatar._controller._reconnect_base_delay_s = 0.01

        # Reply 1 plays through the avatar
        audio_out = session.output.audio
        assert audio_out is not None
        await audio_out.capture_frame(_pcm_frame())
        audio_out.flush()
        ev1 = await asyncio.wait_for(audio_out.wait_for_playout(), timeout=2.0)
        assert ev1.interrupted is False
        assert len(server.ws_audio_by_clip) == 1
        assert prev_sink.captured_frames == 0

        # Kill the control WS and refuse all 3 reconnect attempts
        server.reject_ws_handshake = True
        assert len(server._ws_connections) == 1
        await server._ws_connections[0].close(code=1011, message=b"server died")

        for _ in range(200):
            if len(session_errors) > 0 and not server.active_sessions:
                break
            await asyncio.sleep(0.01)

        # 1 initial handshake + 3 refused reconnect attempts
        assert server.ws_handshake_attempts == 4
        assert _audio_tail(session.output.audio) is prev_sink
        assert server.active_sessions == {}
        assert any(m == "DELETE" and p == "/v1/sessions/sess_1" for m, p, _ in server.requests)

        assert len(avatar_errors) == 1
        assert avatar_errors[0].reason == "websocket_disconnected"
        assert avatar_errors[0].recoverable is True
        assert isinstance(avatar_errors[0].error, IcosiaError)

        assert len(session_errors) == 1
        assert session_errors[0].source is avatar
        assert session_errors[0].error is avatar_errors[0]
        dumped = session_errors[0].model_dump()
        assert dumped["error"]["reason"] == "websocket_disconnected"
        assert dumped["error"]["recoverable"] is True
        assert session_closes == []

        # Replies 2..4 route cleanly to the restored room audio sink
        for idx in range(3):
            await audio_out.capture_frame(_pcm_frame())
            audio_out.flush()
            ev = await asyncio.wait_for(audio_out.wait_for_playout(), timeout=2.0)
            assert ev.interrupted is False
            assert prev_sink.captured_frames == idx + 1
        assert len(server.ws_audio_by_clip) == 1
    finally:
        await avatar.aclose()
        await sync.aclose()
        await session.aclose()
        await server.stop()


@pytest.mark.unit
async def test_ws_policy_close_1008_falls_back_immediately() -> None:
    server = _MockIcosiaServer()
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_room = _FakeRoom()

    prev_sink = _DummyAudioOutput()
    fake_session = _FakeAgentSession(initial_audio=prev_sink)
    session_errors: list[ErrorEvent] = []
    avatar_errors: list[AvatarError] = []
    fake_session.on("error", session_errors.append)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    avatar.on("error", avatar_errors.append)

    try:
        await avatar.start(
            fake_session,  # type: ignore[arg-type]
            fake_room,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        await server._ws_connections[0].close(code=1008, message=b"policy violation")

        for _ in range(100):
            if len(session_errors) > 0:
                break
            await asyncio.sleep(0.01)

        assert server.ws_handshake_attempts == 1
        assert fake_session.output.audio is prev_sink
        assert len(avatar_errors) == 1
        assert avatar_errors[0].reason == "websocket_disconnected"
        assert len(session_errors) == 1
    finally:
        await avatar.aclose()
        await server.stop()


@pytest.mark.unit
async def test_avatar_participant_left_falls_back_to_room_audio_and_emits_error() -> None:
    server = _MockIcosiaServer()
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_room = _FakeRoom()
    avatar_participant = _FakeParticipant(identity="icosia-avatar-agent")
    other_participant = _FakeParticipant(identity="caller-user-1")
    fake_room.remote_participants[avatar_participant.identity] = avatar_participant
    fake_room.remote_participants[other_participant.identity] = other_participant

    session = AgentSession[Any]()
    prev_sink = _DummyAudioOutput()
    sync = TranscriptSynchronizer(next_in_chain_audio=prev_sink, next_in_chain_text=None)
    session.output.audio = sync.audio_output

    session_errors: list[ErrorEvent] = []
    session_closes: list[Any] = []
    avatar_errors: list[AvatarError] = []
    session.on("error", session_errors.append)
    session.on("close", session_closes.append)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    avatar.on("error", avatar_errors.append)

    try:
        await avatar.start(
            session,
            fake_room,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )

        # Reply 1 plays through the avatar
        audio_out = session.output.audio
        assert audio_out is not None
        await audio_out.capture_frame(_pcm_frame())
        audio_out.flush()
        ev1 = await asyncio.wait_for(audio_out.wait_for_playout(), timeout=2.0)
        assert ev1.interrupted is False
        assert len(server.ws_audio_by_clip) == 1
        assert prev_sink.captured_frames == 0

        # Unrelated participant leaving must NOT trigger fallback or error
        fake_room.remote_participants.pop(other_participant.identity)
        fake_room.emit("participant_disconnected", other_participant)
        assert _audio_tail(session.output.audio) is avatar.audio_output
        assert avatar_errors == []
        assert session_errors == []

        # Rejoined avatar participant (replaced in remote_participants) must NOT trigger fallback
        rejoined = _FakeParticipant(identity="icosia-avatar-agent")
        fake_room.remote_participants[rejoined.identity] = rejoined
        fake_room.emit("participant_disconnected", avatar_participant)
        assert _audio_tail(session.output.audio) is avatar.audio_output
        assert avatar_errors == []

        # Avatar participant leaves the room while control WS is still up and accepting audio
        fake_room.remote_participants.pop(rejoined.identity)
        fake_room.emit("participant_disconnected", rejoined)

        # Fallback happens synchronously; remote session cleanup finishes in background
        assert _audio_tail(session.output.audio) is prev_sink
        assert len(avatar_errors) == 1
        assert avatar_errors[0].reason == "participant_disconnected"
        assert avatar_errors[0].recoverable is True
        assert isinstance(avatar_errors[0].error, IcosiaError)
        assert len(session_errors) == 1
        assert session_errors[0].source is avatar
        assert session_errors[0].error is avatar_errors[0]
        assert session_closes == []

        # Replies 2..4 route cleanly to the room audio sink instead of silent WS
        for idx in range(3):
            await audio_out.capture_frame(_pcm_frame())
            audio_out.flush()
            ev = await asyncio.wait_for(audio_out.wait_for_playout(), timeout=2.0)
            assert ev.interrupted is False
            assert prev_sink.captured_frames == idx + 1
        assert len(server.ws_audio_by_clip) == 1

        for _ in range(100):
            if not server.active_sessions:
                break
            await asyncio.sleep(0.01)
        assert server.active_sessions == {}
        assert any(m == "DELETE" and p == "/v1/sessions/sess_1" for m, p, _ in server.requests)
    finally:
        await avatar.aclose()
        await sync.aclose()
        await session.aclose()
        await server.stop()


@pytest.mark.unit
async def test_intentional_aclose_and_room_disconnect_do_not_emit_avatar_error() -> None:
    server = _MockIcosiaServer()
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"

    # 1. Intentional avatar.aclose() emits no error
    room1 = _FakeRoom()
    prev1 = _DummyAudioOutput()
    session1 = _FakeAgentSession(initial_audio=prev1)
    errors1: list[Any] = []
    session1.on("error", errors1.append)
    avatar1 = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    avatar1.on("error", errors1.append)
    try:
        await avatar1.start(
            session1,  # type: ignore[arg-type]
            room1,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        await avatar1.aclose()
        room1.emit("participant_disconnected", _FakeParticipant(identity="icosia-avatar-agent"))
        assert session1.output.audio is prev1
        assert errors1 == []
    finally:
        await avatar1.aclose()

    # 2. Room disconnecting before participant_disconnected emits no avatar-lost error
    room2 = _FakeRoom()
    prev2 = _DummyAudioOutput()
    session2 = _FakeAgentSession(initial_audio=prev2)
    errors2: list[Any] = []
    session2.on("error", errors2.append)
    avatar2 = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    avatar2.on("error", errors2.append)
    try:
        await avatar2.start(
            session2,  # type: ignore[arg-type]
            room2,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        room2.connected = False
        room2.emit("disconnected")
        room2.emit("participant_disconnected", _FakeParticipant(identity="icosia-avatar-agent"))
        assert errors2 == []
    finally:
        await avatar2.aclose()
        await server.stop()


@pytest.mark.unit
async def test_mid_speech_avatar_loss_settles_playout_and_next_reply_plays_on_room_audio() -> None:
    server = _MockIcosiaServer(hold_speech_done=True)
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_room = _FakeRoom()
    avatar_participant = _FakeParticipant(identity="icosia-avatar-agent")
    fake_room.remote_participants[avatar_participant.identity] = avatar_participant

    session = AgentSession[Any]()
    prev_sink = _DummyAudioOutput()
    sync = TranscriptSynchronizer(next_in_chain_audio=prev_sink, next_in_chain_text=None)
    session.output.audio = sync.audio_output

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    try:
        await avatar.start(
            session,
            fake_room,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        audio_out = session.output.audio
        assert audio_out is not None
        await audio_out.capture_frame(_pcm_frame())
        audio_out.flush()
        await asyncio.sleep(0.02)

        # Avatar leaves while reply 1 is still waiting on command.done
        fake_room.remote_participants.pop(avatar_participant.identity)
        fake_room.emit("participant_disconnected", avatar_participant)

        ev1 = await asyncio.wait_for(audio_out.wait_for_playout(), timeout=2.0)
        assert ev1.interrupted is True
        assert _audio_tail(session.output.audio) is prev_sink

        # Reply 2 plays out cleanly on room audio
        await audio_out.capture_frame(_pcm_frame())
        audio_out.flush()
        ev2 = await asyncio.wait_for(audio_out.wait_for_playout(), timeout=2.0)
        assert ev2.interrupted is False
        assert prev_sink.captured_frames == 1
    finally:
        await avatar.aclose()
        await sync.aclose()
        await session.aclose()
        await server.stop()


@pytest.mark.unit
async def test_open_audio_clip_failure_does_not_leak_pending_playout() -> None:
    server = _MockIcosiaServer()
    base_url = await server.start()
    client = IcosiaAPIClient(api_key=server.expected_api_key, base_url=base_url)
    ctrl = IcosiaRealtimeController(client, "sess_1", max_reconnect_attempts=0)
    from livekit.plugins.icosia import IcosiaAudioOutput

    audio_out = IcosiaAudioOutput(ctrl)
    try:
        with pytest.raises(IcosiaError):
            await audio_out.capture_frame(_pcm_frame())
        audio_out.flush()
        assert audio_out._pending_playback_count == 0
        await asyncio.wait_for(audio_out.wait_for_playout(), timeout=1.0)
    finally:
        await audio_out.aclose()
        await ctrl.aclose()
        await client.aclose()
        await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["ws_reconnect_exhausted", "participant_left"])
async def test_real_agent_session_say_four_replies_recovers_to_room_audio(mode: str) -> None:
    server = _MockIcosiaServer()
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_room = _FakeRoom()
    avatar_participant = _FakeParticipant(identity="icosia-avatar-agent")
    fake_room.remote_participants[avatar_participant.identity] = avatar_participant

    prev_sink = _DummyAudioOutput()
    session = AgentSession[Any]()
    session.output.audio = prev_sink

    session_errors: list[ErrorEvent] = []
    session_closes: list[Any] = []
    session.on("error", session_errors.append)
    session.on("close", session_closes.append)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _one_frame() -> Any:
        yield _pcm_frame()

    try:
        # Start session first and avatar second, matching the README flow
        await session.start(Agent(instructions="test"))
        await avatar.start(
            session,
            fake_room,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        assert avatar._controller is not None
        avatar._controller._reconnect_base_delay_s = 0.01

        # Reply 1 is heard from the avatar
        await session.say("reply 1", audio=_one_frame())
        assert len(server.ws_audio_by_clip) == 1
        assert prev_sink.captured_frames == 0

        if mode == "ws_reconnect_exhausted":
            server.reject_ws_handshake = True
            await server._ws_connections[0].close(code=1011, message=b"server died")
            for _ in range(200):
                if len(session_errors) > 0:
                    break
                await asyncio.sleep(0.01)
            expected_reason = "websocket_disconnected"
        else:
            fake_room.remote_participants.pop(avatar_participant.identity)
            fake_room.emit("participant_disconnected", avatar_participant)
            expected_reason = "participant_disconnected"

        assert len(session_errors) == 1
        assert isinstance(session_errors[0].error, AvatarError)
        assert session_errors[0].error.reason == expected_reason
        assert session_errors[0].error.recoverable is True
        assert session_errors[0].source is avatar
        assert session_closes == []

        # Replies 2..4 are heard from the room audio sink
        for idx in range(3):
            await session.say(f"reply {idx + 2}", audio=_one_frame())
            assert prev_sink.captured_frames == idx + 1
        assert len(server.ws_audio_by_clip) == 1
    finally:
        await avatar.aclose()
        await session.aclose()
        await server.stop()
