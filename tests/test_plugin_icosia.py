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
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession
from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities
from livekit.agents.voice.room_io import ATTRIBUTE_PUBLISH_ON_BEHALF
from livekit.plugins.icosia import (
    ICOSIA_SAMPLE_RATE,
    AvatarSession,
    IcosiaAPIClient,
    IcosiaAPIError,
    IcosiaCommandError,
    IcosiaRealtimeController,
    Pcm24kMonoResampler,
    downmix_int16_to_mono,
)


class _DummyAudioOutput(AudioOutput):
    def __init__(self) -> None:
        super().__init__(
            label="dummy_prev",
            capabilities=AudioOutputCapabilities(pause=False),
            sample_rate=24_000,
        )

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)

    def flush(self) -> None:
        super().flush()

    def clear_buffer(self) -> None:
        pass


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


class _FakeParticipant:
    identity = "voice-agent-1"


class _FakeRoom:
    name = "room-icosia-test"

    def __init__(self) -> None:
        self.local_participant = _FakeParticipant()

    def isconnected(self) -> bool:
        return True

    def on(self, _event: str, _callback: Any) -> None:
        pass

    def off(self, _event: str, _callback: Any) -> None:
        pass


@dataclass
class _MockIcosiaServer:
    expected_api_key: str = "ik_test_livekit_mock"
    fail_next_create_429: bool = False
    queue_first_poll: bool = False
    fail_first_command_busy: bool = False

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
        state = "queued" if self.queue_first_poll else "ready"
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
        if sess["state"] == "queued":
            self._poll_counts[sid] = self._poll_counts.get(sid, 0) + 1
            if self._poll_counts[sid] >= 2:
                sess["state"] = "ready"
        return web.json_response(sess)

    async def _handle_delete_session(self, request: web.Request) -> web.Response:
        self.requests.append((request.method, request.path, dict(request.headers)))
        if err := self._check_auth(request):
            return err
        sid = request.match_info["session_id"]
        self.active_sessions.pop(sid, None)
        return web.json_response({"id": sid, "state": "ended"})

    async def _handle_keepalive(self, request: web.Request) -> web.Response:
        self.requests.append((request.method, request.path, dict(request.headers)))
        if err := self._check_auth(request):
            return err
        return web.json_response({"id": request.match_info["session_id"], "keepalive": True})

    async def _handle_ws(self, request: web.Request) -> web.StreamResponse:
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
