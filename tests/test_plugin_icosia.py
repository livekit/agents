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
import contextlib
import json
from array import array
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from aiohttp import WSMsgType, web

from livekit import api as lk_api, rtc
from livekit.agents import Agent, AgentSession, ErrorEvent
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession
from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities
from livekit.agents.voice.room_io import (
    ATTRIBUTE_PUBLISH_ON_BEHALF,
    AudioOutputOptions,
    RoomOptions,
)
from livekit.agents.voice.room_io._output import _ParticipantAudioOutput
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
    def __init__(self, identity: str = "voice-agent-1", sid: str = "") -> None:
        self.identity = identity
        self.sid = sid


class _FakeRoom:
    name = "room-icosia-test"
    _instances: list[_FakeRoom] = []

    def __init__(self) -> None:
        self.local_participant = _FakeParticipant()
        self.remote_participants: dict[str, Any] = {}
        self.connected = True
        self.handlers: dict[str, list[Any]] = {}
        _FakeRoom._instances.append(self)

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

    def register_text_stream_handler(self, topic: str, callback: Any) -> None:
        self.on(f"text:{topic}", callback)

    def unregister_text_stream_handler(self, topic: str) -> None:
        self.handlers.pop(f"text:{topic}", None)

    def register_byte_stream_handler(self, topic: str, callback: Any) -> None:
        self.on(f"byte:{topic}", callback)

    def unregister_byte_stream_handler(self, topic: str) -> None:
        self.handlers.pop(f"byte:{topic}", None)


@pytest.fixture(autouse=True)
def _reset_fake_rooms() -> Any:
    _FakeRoom._instances.clear()
    yield
    _FakeRoom._instances.clear()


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
    start_rejection_mode: str | None = None
    reconnect_start_responses: list[str] = field(default_factory=list)
    close_after_ready_code: int | None = None
    on_session_ready_sent: Any = None
    on_audio_chunk_received: Any = None
    reject_audio_start: bool = False
    reconnect_gate: asyncio.Event | None = None
    accepted_gate: asyncio.Event | None = None
    on_air_delay_s: float | None = None
    on_air_gate: asyncio.Event | None = None
    on_air_latency_s: float | None = None
    on_air_latencies: list[float] = field(default_factory=list)
    on_accepted_sent: Any = None
    speech_done_gate: asyncio.Event | None = None
    done_payload_override: dict[str, Any] | None = None
    auto_join_avatar: bool = True
    ws_session_start_count: int = 0
    ws_connection_logs: list[list[str]] = field(default_factory=list)
    _auto_joined_sessions: set[str] = field(default_factory=set)
    _ws_bg_tasks: set[asyncio.Task[Any]] = field(default_factory=set)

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
        for task in list(self._ws_bg_tasks):
            task.cancel()
        if self._ws_bg_tasks:
            await asyncio.gather(*list(self._ws_bg_tasks), return_exceptions=True)
            self._ws_bg_tasks.clear()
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
        if self.ws_handshake_attempts > 1 and self.reconnect_gate is not None:
            await self.reconnect_gate.wait()
        if self.reject_ws_handshake:
            return web.Response(status=401, text="Unauthorized")
        if request.headers.get("Authorization") != f"Bearer {self.expected_api_key}":
            return web.Response(status=401, text="Unauthorized")
        if "icosia.v1" not in request.headers.get("Sec-WebSocket-Protocol", ""):
            return web.Response(status=400, text="Missing icosia.v1 subprotocol")

        ws = web.WebSocketResponse(protocols=("icosia.v1",))
        await ws.prepare(request)
        self._ws_connections.append(ws)
        conn_log: list[str] = []
        self.ws_connection_logs.append(conn_log)
        sid = request.match_info["session_id"]
        current_clip_id: str | None = None

        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                conn_log.append(f"BINARY:{current_clip_id or 'none'}:{len(msg.data)}")
                if current_clip_id is not None:
                    self.ws_audio_by_clip.setdefault(current_clip_id, bytearray()).extend(msg.data)
                if self.on_audio_chunk_received is not None:
                    self.on_audio_chunk_received()
                continue
            if msg.type != WSMsgType.TEXT:
                continue

            ev = json.loads(msg.data)
            self.ws_json_events.append(ev)
            kind = ev.get("event")
            cmd_id = str(ev.get("id", ""))
            conn_log.append(f"TEXT:{kind}:{cmd_id}")

            if kind == "session.start":
                self.ws_session_start_count += 1
                response_mode: str | None = None
                if self.ws_session_start_count == 1:
                    if self.fail_session_start:
                        response_mode = "error"
                    elif self.start_rejection_mode is not None:
                        response_mode = self.start_rejection_mode
                elif self.reconnect_start_responses:
                    response_mode = self.reconnect_start_responses.pop(0)

                if response_mode == "error":
                    await ws.send_json(
                        {
                            "event": "error",
                            "id": cmd_id,
                            "code": "init_failed",
                            "message": "Simulated avatar startup failure",
                        }
                    )
                    continue
                if response_mode == "command.rejected":
                    await ws.send_json(
                        {
                            "event": "command.rejected",
                            "id": cmd_id,
                            "code": "session_rejected",
                            "message": "Simulated session.start rejection",
                        }
                    )
                    continue
                if response_mode == "stall":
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
                if self.on_session_ready_sent is not None:
                    self.on_session_ready_sent(ws)
                if (
                    self.auto_join_avatar
                    and self.close_after_ready_code is None
                    and sid not in self._auto_joined_sessions
                ):
                    self._auto_joined_sessions.add(sid)
                    outputs = ev.get("outputs") or []
                    lk_out = next(
                        (o for o in outputs if isinstance(o, dict) and o.get("type") == "livekit"),
                        None,
                    )
                    if lk_out is not None:
                        avatar_identity = str(lk_out.get("identity") or "icosia-avatar-agent")
                        for room in list(_FakeRoom._instances):
                            if room.isconnected():
                                _join_avatar_into_room(
                                    room,
                                    _make_avatar_participant(
                                        identity=avatar_identity,
                                        sid=f"PA_icosia_{sid}",
                                    ),
                                )
                if self.close_after_ready_code is not None:
                    code = self.close_after_ready_code
                    self.close_after_ready_code = None
                    await ws.close(code=code, message=b"closed after ready")
                    break
            elif kind == "session.end":
                await ws.close(code=1000, message=b"ended")
                break
            elif kind == "drive.speech.audio.start":
                if self.reject_audio_start:
                    await ws.send_json(
                        {
                            "event": "command.rejected",
                            "id": cmd_id,
                            "code": "audio_rejected",
                            "message": "Simulated audio clip rejection",
                        }
                    )
                    continue
                current_clip_id = cmd_id
                self.ws_audio_by_clip[cmd_id] = bytearray()
                clip_latency_s = (
                    self.on_air_latencies.pop(0) if self.on_air_latencies else self.on_air_latency_s
                )
                if self.accepted_gate is not None:
                    accepted_cid = cmd_id
                    accepted_gate = self.accepted_gate
                    on_air_gate = self.on_air_gate
                    on_air_delay_s = self.on_air_delay_s

                    async def _emit_gated_accepted_and_on_air(
                        target_ws: web.WebSocketResponse = ws,
                        target_cid: str = accepted_cid,
                        acc_gate: asyncio.Event = accepted_gate,
                        air_gate: asyncio.Event | None = on_air_gate,
                        air_delay_s: float | None = on_air_delay_s,
                        lat_s: float | None = clip_latency_s,
                    ) -> None:
                        try:
                            await acc_gate.wait()
                            if target_ws.closed:
                                return
                            await target_ws.send_json(
                                {"event": "command.accepted", "id": target_cid}
                            )
                            if self.on_accepted_sent is not None:
                                self.on_accepted_sent(target_cid)
                            if air_gate is not None or air_delay_s is not None:
                                if air_gate is not None:
                                    await air_gate.wait()
                                if air_delay_s is not None and air_delay_s > 0:
                                    await asyncio.sleep(air_delay_s)
                                if target_ws.closed:
                                    return
                                payload: dict[str, Any] = {
                                    "event": "command.on_air",
                                    "id": target_cid,
                                    "stream_s": 0.0,
                                }
                                if lat_s is not None:
                                    payload["latency_s"] = lat_s
                                await target_ws.send_json(payload)
                        except asyncio.CancelledError:
                            return
                        except Exception:
                            return

                    task = asyncio.create_task(_emit_gated_accepted_and_on_air())
                    self._ws_bg_tasks.add(task)
                    task.add_done_callback(self._ws_bg_tasks.discard)
                    continue
                await ws.send_json({"event": "command.accepted", "id": cmd_id})
                if self.on_accepted_sent is not None:
                    self.on_accepted_sent(cmd_id)
                if self.on_air_delay_s is not None or self.on_air_gate is not None:
                    on_air_cid = cmd_id

                    async def _emit_delayed_on_air(
                        target_ws: web.WebSocketResponse = ws,
                        target_cid: str = on_air_cid,
                        lat_s: float | None = clip_latency_s,
                    ) -> None:
                        try:
                            if self.on_air_gate is not None:
                                await self.on_air_gate.wait()
                            if self.on_air_delay_s is not None and self.on_air_delay_s > 0:
                                await asyncio.sleep(self.on_air_delay_s)
                            if target_ws.closed:
                                return
                            payload: dict[str, Any] = {
                                "event": "command.on_air",
                                "id": target_cid,
                                "stream_s": 0.0,
                            }
                            if lat_s is not None:
                                payload["latency_s"] = lat_s
                            await target_ws.send_json(payload)
                        except asyncio.CancelledError:
                            return
                        except Exception:
                            return

                    task = asyncio.create_task(_emit_delayed_on_air())
                    self._ws_bg_tasks.add(task)
                    task.add_done_callback(self._ws_bg_tasks.discard)
            elif kind == "drive.speech.audio.end":
                cid = cmd_id or current_clip_id or ""
                current_clip_id = None
                if self.on_air_delay_s is None and self.on_air_gate is None:
                    payload = {"event": "command.on_air", "id": cid, "stream_s": 0.0}
                    if self.on_air_latency_s is not None:
                        payload["latency_s"] = self.on_air_latency_s
                    await ws.send_json(payload)
                if not self.hold_speech_done:
                    if self.speech_done_gate is not None:
                        done_cid = cid

                        async def _emit_gated_done(
                            target_ws: web.WebSocketResponse = ws,
                            target_cid: str = done_cid,
                        ) -> None:
                            try:
                                assert self.speech_done_gate is not None
                                await self.speech_done_gate.wait()
                                if target_ws.closed:
                                    return
                                done_ev: dict[str, Any] = {
                                    "event": "command.done",
                                    "id": target_cid,
                                }
                                if self.done_payload_override:
                                    done_ev.update(self.done_payload_override)
                                await target_ws.send_json(done_ev)
                            except asyncio.CancelledError:
                                return
                            except Exception:
                                return

                        done_task = asyncio.create_task(_emit_gated_done())
                        self._ws_bg_tasks.add(done_task)
                        done_task.add_done_callback(self._ws_bg_tasks.discard)
                    else:
                        done_ev = {"event": "command.done", "id": cid}
                        if self.done_payload_override:
                            done_ev.update(self.done_payload_override)
                        await ws.send_json(done_ev)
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


async def _yield_loop(turns: int = 5) -> None:
    for _ in range(turns):
        await asyncio.sleep(0)


async def _wait_until(
    predicate: Callable[[], bool],
    *,
    timeout: float = 5.0,
    interval: float = 0.005,
) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError(f"Condition not satisfied within {timeout:g}s")
        await asyncio.sleep(interval)


class _FakeClock:
    """Deterministic controllable clock for IcosiaAudioOutput timing tests."""

    def __init__(self, start: float = 1000.0) -> None:
        self._now = start
        self._event_waiters: list[tuple[float, asyncio.Event]] = []
        self._future_waiters: list[tuple[float, asyncio.Event]] = []
        self._waiter_registered = asyncio.Event()

    def time(self) -> float:
        return self._now

    def install(self, audio_output: Any) -> None:
        audio_output._now = self.time
        audio_output._wait_events = self.wait_events
        audio_output._wait_future = self.wait_future

    async def wait_for_waiter(self, *, count: int = 1, timeout: float = 5.0) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while len(self._event_waiters) < count:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise AssertionError(
                    f"Timed out waiting for {count} fake-clock event waiter(s); "
                    f"have {len(self._event_waiters)}"
                )
            self._waiter_registered.clear()
            if len(self._event_waiters) >= count:
                return
            await asyncio.wait_for(self._waiter_registered.wait(), timeout=remaining)

    async def wait_for_future_waiter(self, *, count: int = 1, timeout: float = 5.0) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while len(self._future_waiters) < count:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise AssertionError(
                    f"Timed out waiting for {count} fake-clock future waiter(s); "
                    f"have {len(self._future_waiters)}"
                )
            self._waiter_registered.clear()
            if len(self._future_waiters) >= count:
                return
            await asyncio.wait_for(self._waiter_registered.wait(), timeout=remaining)

    def advance(self, delta_s: float) -> None:
        self._now += delta_s
        for bucket in (self._event_waiters, self._future_waiters):
            remaining: list[tuple[float, asyncio.Event]] = []
            for deadline, ev in bucket:
                if self._now >= deadline:
                    ev.set()
                else:
                    remaining.append((deadline, ev))
            bucket[:] = remaining

    def set_time(self, timestamp: float) -> None:
        self.advance(timestamp - self._now)

    async def wait_events(self, events: list[asyncio.Event], timeout_s: float) -> bool:
        if any(ev.is_set() for ev in events):
            return False
        if timeout_s <= 0.0:
            return True
        deadline_ev = asyncio.Event()
        entry = (self._now + timeout_s, deadline_ev)
        self._event_waiters.append(entry)
        self._waiter_registered.set()
        waiters = [asyncio.create_task(ev.wait()) for ev in [*events, deadline_ev]]
        try:
            await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            return deadline_ev.is_set() and not any(ev.is_set() for ev in events)
        finally:
            with contextlib.suppress(ValueError):
                self._event_waiters.remove(entry)
            for waiter in waiters:
                if not waiter.done():
                    waiter.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)

    async def wait_future(self, fut: asyncio.Future[Any], timeout_s: float) -> Any:
        if fut.done():
            return fut.result()
        if timeout_s <= 0.0:
            raise asyncio.TimeoutError()
        deadline_ev = asyncio.Event()
        entry = (self._now + timeout_s, deadline_ev)
        self._future_waiters.append(entry)
        self._waiter_registered.set()
        deadline_task = asyncio.create_task(deadline_ev.wait())
        try:
            done, _ = await asyncio.wait([fut, deadline_task], return_when=asyncio.FIRST_COMPLETED)
            if fut in done:
                return fut.result()
            raise asyncio.TimeoutError()
        finally:
            with contextlib.suppress(ValueError):
                self._future_waiters.remove(entry)
            if not deadline_task.done():
                deadline_task.cancel()
            await asyncio.gather(deadline_task, return_exceptions=True)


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
        fake_room.remote_participants[avatar_participant.identity] = avatar_participant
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
        fake_room.remote_participants[avatar_participant.identity] = avatar_participant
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


class _ParticipantLikeRoomAudioOutput(AudioOutput):
    """Mirrors ParticipantAudioOutput: empty flush() is a no-op when no frames arrived."""

    def __init__(self) -> None:
        super().__init__(
            label="room_audio",
            capabilities=AudioOutputCapabilities(pause=False),
            sample_rate=24_000,
        )
        self.captured_frames = 0
        self._pushed_duration = 0.0

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        self.captured_frames += 1
        self._pushed_duration += frame.duration
        if self._pushed_duration == frame.duration:
            self.on_playback_started(created_at=0.0)

    def flush(self) -> None:
        super().flush()
        if not self._pushed_duration:
            return
        pos = self._pushed_duration
        self._pushed_duration = 0.0
        self.on_playback_finished(playback_position=pos, interrupted=False)

    def clear_buffer(self) -> None:
        if not self._pushed_duration:
            return
        pos = self._pushed_duration
        self._pushed_duration = 0.0
        self.on_playback_finished(playback_position=pos, interrupted=True)


@pytest.mark.unit
async def test_avatar_loss_after_last_frame_before_flush_completes_and_recovers() -> None:
    """Losing the avatar after the last frame is captured but before flush must not hang."""
    chunk_received = asyncio.Event()
    release_generator = asyncio.Event()
    server = _MockIcosiaServer(
        hold_speech_done=True,
        on_audio_chunk_received=chunk_received.set,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_room = _FakeRoom()
    avatar_participant = _FakeParticipant(identity="icosia-avatar-agent")

    room_sink = _ParticipantLikeRoomAudioOutput()
    sync = TranscriptSynchronizer(next_in_chain_audio=room_sink, next_in_chain_text=None)
    session = AgentSession[Any]()
    session.output.audio = sync.audio_output

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _gated_audio() -> Any:
        yield _pcm_frame()
        await release_generator.wait()

    async def _one_frame() -> Any:
        yield _pcm_frame()

    try:
        await session.start(Agent(instructions="test"))
        await avatar.start(
            session,
            fake_room,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        fake_room.remote_participants[avatar_participant.identity] = avatar_participant

        reply1 = session.say("reply 1", audio=_gated_audio())
        await asyncio.wait_for(chunk_received.wait(), timeout=5.0)

        # Avatar leaves after the last frame is pushed, before the generator ends & flushes
        fake_room.remote_participants.pop(avatar_participant.identity)
        fake_room.emit("participant_disconnected", avatar_participant)
        release_generator.set()

        await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
        assert _audio_tail(session.output.audio) is room_sink
        assert room_sink.captured_frames == 0

        # Next reply plays cleanly from the room audio sink
        reply2 = session.say("reply 2", audio=_one_frame())
        await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
        assert room_sink.captured_frames == 1
    finally:
        await avatar.aclose()
        await sync.aclose()
        await session.aclose()
        await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize("rejection_event", ["error", "command.rejected"])
async def test_reconnect_session_start_rejected_retries_and_falls_back(
    rejection_event: str,
) -> None:
    """Reconnect must await session.ready; a rejected session.start fails the attempt."""
    server = _MockIcosiaServer(reconnect_start_responses=[rejection_event] * 3)
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_room = _FakeRoom()

    prev_sink = _DummyAudioOutput()
    fake_session = _FakeAgentSession(initial_audio=prev_sink)
    session_errors: list[ErrorEvent] = []
    fake_session.on("error", session_errors.append)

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
        assert avatar._controller is not None
        avatar._controller._reconnect_base_delay_s = 0.005

        await server._ws_connections[0].close(code=1011, message=b"dropped")

        await _wait_until(lambda: len(session_errors) > 0 and not server.active_sessions)

        # 1 initial + 3 reconnect attempts, all rejected even though server kept sockets open
        assert server.ws_handshake_attempts == 4
        assert server.ws_session_start_count == 4
        assert all(ws.closed for ws in server._ws_connections)
        assert fake_session.output.audio is prev_sink
        assert len(session_errors) == 1
        assert isinstance(session_errors[0].error, AvatarError)
        assert session_errors[0].error.reason == "websocket_disconnected"
    finally:
        await avatar.aclose()
        await server.stop()


@pytest.mark.unit
async def test_initial_start_avatar_command_rejected_raises_immediately() -> None:
    """A command.rejected matching the start id must reject initial start_avatar()."""
    server = _MockIcosiaServer(start_rejection_mode="command.rejected")
    base_url = await server.start()
    client = IcosiaAPIClient(api_key=server.expected_api_key, base_url=base_url)
    ctrl = IcosiaRealtimeController(client, "sess_1", max_reconnect_attempts=0)
    try:
        with pytest.raises(IcosiaCommandError) as err:
            await asyncio.wait_for(ctrl.start_avatar(avatar_id="av_ico_01"), timeout=1.0)
        assert err.value.code == "session_rejected"
    finally:
        await ctrl.aclose()
        await client.aclose()
        await server.stop()


@pytest.mark.unit
async def test_reconnect_timeout_blocks_unready_audio_then_recovers_on_ready() -> None:
    """Audio is rejected while reconnecting before session.ready; timeout retries and recovers."""
    server = _MockIcosiaServer(reconnect_start_responses=["stall", "ready"])
    base_url = await server.start()
    client = IcosiaAPIClient(api_key=server.expected_api_key, base_url=base_url)
    disconnects: list[IcosiaError] = []
    ctrl = IcosiaRealtimeController(
        client,
        "sess_1",
        max_reconnect_attempts=2,
        reconnect_base_delay_s=0.005,
        reconnect_ready_timeout_s=0.25,
        on_disconnect=disconnects.append,
    )
    try:
        await ctrl.start_avatar(avatar_id="av_ico_01")
        await server._ws_connections[0].close(code=1011, message=b"dropped")

        # Wait until attempt 1 has opened WS and sent session.start (stalled before ready)
        await _wait_until(lambda: server.ws_session_start_count >= 2)
        assert server.ws_session_start_count == 2
        assert ctrl.is_connected is True

        # Must refuse speech while the reconnected socket has not received session.ready
        with pytest.raises(IcosiaError):
            await ctrl.open_audio_clip(when="now", wait_for_done=True)
        with pytest.raises(IcosiaError):
            await ctrl.send_audio_bytes(b"\x00\x00" * 16)

        # Wait for attempt 1 to time out, close its socket, and attempt 2 to receive session.ready
        await _wait_until(lambda: server.ws_session_start_count >= 3 and ctrl.is_ready)

        assert server.ws_session_start_count == 3
        assert server._ws_connections[1].closed
        assert ctrl.is_ready is True
        assert disconnects == []

        # Speech works normally on the reconnected, ready avatar session
        clip_id, done_fut = await ctrl.open_audio_clip(when="now", wait_for_done=True)
        await ctrl.send_audio_bytes(b"\x01\x00" * 16)
        await ctrl.close_audio_clip(clip_id)
        receipt = await asyncio.wait_for(done_fut, timeout=5.0)
        assert receipt.done is not None
    finally:
        await ctrl.aclose()
        await client.aclose()
        await server.stop()


@pytest.mark.unit
async def test_aclose_during_reconnect_ready_wait_cancels_without_unretrieved_exception() -> None:
    """aclose() during reconnect session.ready wait returns promptly with no stray exceptions."""
    server = _MockIcosiaServer(reconnect_start_responses=["stall"])
    base_url = await server.start()
    client = IcosiaAPIClient(api_key=server.expected_api_key, base_url=base_url)
    disconnects: list[IcosiaError] = []
    loop_errors: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: loop_errors.append(ctx))

    ctrl = IcosiaRealtimeController(
        client,
        "sess_1",
        max_reconnect_attempts=3,
        reconnect_base_delay_s=0.005,
        reconnect_ready_timeout_s=10.0,
        on_disconnect=disconnects.append,
    )
    try:
        await ctrl.start_avatar(avatar_id="av_ico_01")
        await server._ws_connections[0].close(code=1011, message=b"dropped")

        await _wait_until(lambda: server.ws_session_start_count >= 2)
        assert server.ws_session_start_count == 2

        await asyncio.wait_for(ctrl.aclose(), timeout=5.0)
        await _yield_loop()
        assert disconnects == []
        assert loop_errors == []
    finally:
        loop.set_exception_handler(prev_handler)
        await ctrl.aclose()
        await client.aclose()
        await server.stop()


@pytest.mark.unit
async def test_start_fails_if_ws_disconnects_immediately_after_session_ready() -> None:
    """Terminal WS disconnect right after session.ready must fail start() and keep room audio."""
    server = _MockIcosiaServer(close_after_ready_code=1008)
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_room = _FakeRoom()
    prev_sink = _DummyAudioOutput()
    fake_session = _FakeAgentSession(initial_audio=prev_sink)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    # Yield once right after start_avatar returns so the server's immediate 1008 close is processed
    orig_start_avatar = IcosiaRealtimeController.start_avatar

    async def _start_avatar_then_yield(self: Any, *args: Any, **kwargs: Any) -> Any:
        info = await orig_start_avatar(self, *args, **kwargs)
        for _ in range(50):
            if not self.is_connected:
                break
            await asyncio.sleep(0.005)
        return info

    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(IcosiaRealtimeController, "start_avatar", _start_avatar_then_yield)
            with pytest.raises(IcosiaError, match="1008|disconnected"):
                await avatar.start(
                    fake_session,  # type: ignore[arg-type]
                    fake_room,  # type: ignore[arg-type]
                    livekit_url="wss://example.livekit.cloud",
                    livekit_api_key=lk_key,
                    livekit_api_secret=lk_secret,
                )

        assert fake_session.output.audio is prev_sink
        assert server.active_sessions == {}
        assert any(m == "DELETE" and p == "/v1/sessions/sess_1" for m, p, _ in server.requests)
    finally:
        await avatar.aclose()
        await server.stop()


@pytest.mark.unit
async def test_start_fails_if_avatar_participant_leaves_after_ready_before_bind() -> None:
    """Avatar participant disconnecting after session.ready before bind must fail start()."""
    fake_room = _FakeRoom()
    avatar_participant = _FakeParticipant(identity="icosia-avatar-agent")

    def _simulate_avatar_leave_after_ready(_ws: Any) -> None:
        fake_room.remote_participants[avatar_participant.identity] = avatar_participant
        fake_room.remote_participants.pop(avatar_participant.identity)
        fake_room.emit("participant_disconnected", avatar_participant)

    server = _MockIcosiaServer(
        on_session_ready_sent=_simulate_avatar_leave_after_ready,
        auto_join_avatar=False,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    prev_sink = _DummyAudioOutput()
    fake_session = _FakeAgentSession(initial_audio=prev_sink)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    try:
        with pytest.raises(IcosiaError, match="left the room"):
            await avatar.start(
                fake_session,  # type: ignore[arg-type]
                fake_room,  # type: ignore[arg-type]
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )

        assert fake_session.output.audio is prev_sink
        assert server.active_sessions == {}
        assert any(m == "DELETE" and p == "/v1/sessions/sess_1" for m, p, _ in server.requests)
    finally:
        await avatar.aclose()
        await server.stop()


@pytest.mark.unit
async def test_avatar_lost_warning_uses_fixed_message_and_extra_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Avatar-lost warning must use fixed message strings and structured extra fields."""
    server = _MockIcosiaServer()
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"

    # 1. With previous room audio sink -> restored message
    room1 = _FakeRoom()
    prev1 = _DummyAudioOutput()
    session1 = _FakeAgentSession(initial_audio=prev1)
    avatar1 = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    # 2. Without previous audio sink -> detached message
    room2 = _FakeRoom()
    session2 = _FakeAgentSession(initial_audio=None)
    avatar2 = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    try:
        await avatar1.start(
            session1,  # type: ignore[arg-type]
            room1,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        await avatar2.start(
            session2,  # type: ignore[arg-type]
            room2,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )

        with caplog.at_level("WARNING", logger="livekit.plugins.icosia"):
            p1 = room1.remote_participants.pop("icosia-avatar-agent")
            p2 = room2.remote_participants.pop("icosia-avatar-agent")
            room1.emit("participant_disconnected", p1)
            room2.emit("participant_disconnected", p2)

        lost_records = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(lost_records) == 2

        assert lost_records[0].getMessage() == "ICOSIA avatar lost; restored previous audio output"
        assert getattr(lost_records[0], "disconnect_reason", None) == "participant_disconnected"
        assert getattr(lost_records[0], "fallback_restored", None) is True
        assert lost_records[0].exc_info is not None

        assert lost_records[1].getMessage() == "ICOSIA avatar lost; detached avatar audio output"
        assert getattr(lost_records[1], "disconnect_reason", None) == "participant_disconnected"
        assert getattr(lost_records[1], "fallback_restored", None) is False
        assert lost_records[1].exc_info is not None
    finally:
        await avatar1.aclose()
        await avatar2.aclose()
        await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize("new_joins_before_bind", [True, False])
async def test_start_ignores_eviction_of_preexisting_avatar_participant(
    new_joins_before_bind: bool,
) -> None:
    """Evicting a stale same-identity participant during restart must not fail start()."""
    fake_room = _FakeRoom()
    stale_avatar = _FakeParticipant(identity="icosia-avatar-agent", sid="PA_stale")
    fake_room.remote_participants[stale_avatar.identity] = stale_avatar

    delayed_tasks: list[asyncio.Task[None]] = []

    def _evict_stale_on_ready(_ws: Any) -> None:
        fake_room.remote_participants.pop(stale_avatar.identity, None)
        fake_room.emit("participant_disconnected", stale_avatar)
        if new_joins_before_bind:
            fresh_avatar = _make_avatar_participant(sid="PA_fresh")
            _join_avatar_into_room(fake_room, fresh_avatar)
        else:
            # New avatar arrives asynchronously shortly after stale eviction
            async def _delayed_join() -> None:
                await asyncio.sleep(0.015)
                _join_avatar_into_room(fake_room, _make_avatar_participant(sid="PA_fresh_late"))

            delayed_tasks.append(asyncio.create_task(_delayed_join()))

    server = _MockIcosiaServer(
        on_session_ready_sent=_evict_stale_on_ready,
        auto_join_avatar=False,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    prev_sink = _DummyAudioOutput()
    fake_session = _FakeAgentSession(initial_audio=prev_sink)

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
        assert fake_session.output.audio is avatar.audio_output
        assert "sess_1" in server.active_sessions
    finally:
        await avatar.aclose()
        await server.stop()


@pytest.mark.unit
async def test_start_succeeds_if_new_avatar_leaves_and_rejoins_before_bind() -> None:
    """If the newly joined avatar disconnects and a fresh one rejoins before bind, start() succeeds."""
    fake_room = _FakeRoom()

    def _leave_then_rejoin(_ws: Any) -> None:
        first_new = _FakeParticipant(identity="icosia-avatar-agent", sid="PA_new_1")
        fake_room.remote_participants[first_new.identity] = first_new
        fake_room.remote_participants.pop(first_new.identity)
        fake_room.emit("participant_disconnected", first_new)

        # Fresh avatar rejoins before start() binds audio output
        second_new = _make_avatar_participant(sid="PA_new_2")
        _join_avatar_into_room(fake_room, second_new)

    server = _MockIcosiaServer(
        on_session_ready_sent=_leave_then_rejoin,
        auto_join_avatar=False,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    prev_sink = _DummyAudioOutput()
    fake_session = _FakeAgentSession(initial_audio=prev_sink)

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
        assert fake_session.output.audio is avatar.audio_output
        assert "sess_1" in server.active_sessions
    finally:
        await avatar.aclose()
        await server.stop()


@pytest.mark.unit
async def test_start_still_fails_when_newly_joined_avatar_leaves_after_stale_eviction() -> None:
    """Even after ignoring a stale participant's eviction, the new avatar leaving still fails start()."""
    fake_room = _FakeRoom()
    stale_avatar = _FakeParticipant(identity="icosia-avatar-agent", sid="PA_stale")
    fake_room.remote_participants[stale_avatar.identity] = stale_avatar

    def _evict_stale_then_drop_new(_ws: Any) -> None:
        fake_room.remote_participants.pop(stale_avatar.identity)
        fake_room.emit("participant_disconnected", stale_avatar)

        fresh_avatar = _FakeParticipant(identity="icosia-avatar-agent", sid="PA_fresh")
        fake_room.remote_participants[fresh_avatar.identity] = fresh_avatar
        fake_room.remote_participants.pop(fresh_avatar.identity)
        fake_room.emit("participant_disconnected", fresh_avatar)

    server = _MockIcosiaServer(
        on_session_ready_sent=_evict_stale_then_drop_new,
        auto_join_avatar=False,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    prev_sink = _DummyAudioOutput()
    fake_session = _FakeAgentSession(initial_audio=prev_sink)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    try:
        with pytest.raises(IcosiaError, match="left the room"):
            await avatar.start(
                fake_session,  # type: ignore[arg-type]
                fake_room,  # type: ignore[arg-type]
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
        assert fake_session.output.audio is prev_sink
        assert server.active_sessions == {}
        assert any(m == "DELETE" and p == "/v1/sessions/sess_1" for m, p, _ in server.requests)
    finally:
        await avatar.aclose()
        await server.stop()


@pytest.mark.unit
async def test_mid_speech_reconnect_reopens_clip_for_remaining_frames_on_new_ws() -> None:
    """After a mid-speech WS drop and reconnect, remaining frames open a new clip on the new WS."""
    import gc

    first_chunk_ev = asyncio.Event()
    reconnected_ready_ev = asyncio.Event()
    release_frame2 = asyncio.Event()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) >= 2:
            reconnected_ready_ev.set()

    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_room = _FakeRoom()

    loop = asyncio.get_running_loop()
    loop_errors: list[dict[str, Any]] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _l, ctx: loop_errors.append(ctx))

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    started_events: list[Any] = []
    finished_events: list[Any] = []

    async def _reply1_audio() -> Any:
        yield _pcm_frame(ms=20)
        await release_frame2.wait()
        yield _pcm_frame(ms=20)

    async def _reply2_audio() -> Any:
        yield _pcm_frame(ms=20)

    try:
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
        assert avatar.audio_output is not None
        avatar.audio_output.on("playback_started", started_events.append)
        avatar.audio_output.on("playback_finished", finished_events.append)

        reply1 = session.say("reply 1", audio=_reply1_audio())
        await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)

        await server._ws_connections[0].close(code=1011, message=b"dropped mid-speech")
        await asyncio.wait_for(reconnected_ready_ev.wait(), timeout=5.0)
        await _wait_until(lambda: avatar._controller is not None and avatar._controller.is_ready)
        assert avatar._controller.is_ready

        release_frame2.set()
        await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)

        # Reply 1 must start once, finish once, accumulate both frames, and open a fresh clip on WS #1
        assert len(started_events) == 1
        assert len(finished_events) == 1
        assert finished_events[0].interrupted is False
        assert finished_events[0].playback_position == pytest.approx(0.04)

        ws0_start = next(e for e in server.ws_connection_logs[0] if "drive.speech.audio.start" in e)
        old_clip_id = ws0_start.split(":")[-1]
        ws1_log = server.ws_connection_logs[1]
        assert ws1_log[0].startswith("TEXT:session.start:")
        assert ws1_log[1].startswith("TEXT:drive.speech.audio.start:")
        new_clip_id = ws1_log[1].split(":")[-1]
        assert new_clip_id != old_clip_id
        assert ws1_log[2] == f"BINARY:{new_clip_id}:960"
        assert ws1_log[3] == f"TEXT:drive.speech.audio.end:{new_clip_id}"
        assert all(old_clip_id not in entry for entry in ws1_log)

        # Next reply speaks normally on the reconnected avatar
        reply2 = session.say("reply 2", audio=_reply2_audio())
        await asyncio.wait_for(reply2.wait_for_playout(), timeout=1.0)
        assert len(started_events) == 2
        assert len(finished_events) == 2
        assert finished_events[1].interrupted is False

        gc.collect()
        await asyncio.sleep(0.01)
        assert loop_errors == []
    finally:
        loop.set_exception_handler(prev_handler)
        await avatar.aclose()
        await session.aclose()
        await server.stop()


@pytest.mark.unit
async def test_mid_speech_reconnect_without_remaining_frames_finishes_interrupted() -> None:
    """If a mid-speech drop reconnects with no remaining frames, flush finishes interrupted once."""
    import gc

    first_chunk_ev = asyncio.Event()
    reconnected_ready_ev = asyncio.Event()
    release_end = asyncio.Event()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) >= 2:
            reconnected_ready_ev.set()

    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_room = _FakeRoom()

    loop = asyncio.get_running_loop()
    loop_errors: list[dict[str, Any]] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _l, ctx: loop_errors.append(ctx))

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    finished_events: list[Any] = []

    async def _reply1_audio() -> Any:
        yield _pcm_frame(ms=20)
        await release_end.wait()

    async def _reply2_audio() -> Any:
        yield _pcm_frame(ms=20)

    try:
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
        assert avatar.audio_output is not None
        clock = _FakeClock(1000.0)
        clock.install(avatar.audio_output)
        avatar.audio_output.on("playback_finished", finished_events.append)

        reply1 = session.say("reply 1", audio=_reply1_audio())
        await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)

        await server._ws_connections[0].close(code=1011, message=b"dropped before flush")
        await asyncio.wait_for(reconnected_ready_ev.wait(), timeout=5.0)
        await _wait_until(lambda: avatar._controller is not None and avatar._controller.is_ready)

        release_end.set()
        await clock.wait_for_waiter()
        # No orphan audio or old drive.speech.audio.end on WS #1 while draining
        assert len(server.ws_connection_logs[1]) == 1
        assert server.ws_connection_logs[1][0].startswith("TEXT:session.start:")

        clock.advance(10.0)
        await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)

        assert len(finished_events) == 1
        assert finished_events[0].interrupted is False
        assert finished_events[0].playback_position == pytest.approx(0.02, abs=0.005)
        assert len(server.ws_connection_logs[1]) == 1
        assert server.ws_connection_logs[1][0].startswith("TEXT:session.start:")

        # Next reply speaks normally after drain completes
        reply2 = session.say("reply 2", audio=_reply2_audio())
        await asyncio.wait_for(reply2.wait_for_playout(), timeout=1.0)
        assert len(finished_events) == 2
        assert finished_events[1].interrupted is False

        gc.collect()
        await asyncio.sleep(0.01)
        assert loop_errors == []
    finally:
        loop.set_exception_handler(prev_handler)
        await avatar.aclose()
        await session.aclose()
        await server.stop()


@pytest.mark.unit
async def test_mid_speech_frame_during_reconnect_finishes_interrupted_and_next_reply_works() -> (
    None
):
    """Frames arriving before reconnect is ready fail the clip as interrupted; next reply works."""
    import gc

    first_chunk_ev = asyncio.Event()
    reconnect_gate = asyncio.Event()
    reconnected_ready_ev = asyncio.Event()
    release_frame2 = asyncio.Event()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) >= 2:
            reconnected_ready_ev.set()

    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_room = _FakeRoom()

    loop = asyncio.get_running_loop()
    future_errors: list[dict[str, Any]] = []
    prev_handler = loop.get_exception_handler()

    def _capture_future_errors(_loop: asyncio.AbstractEventLoop, ctx: dict[str, Any]) -> None:
        if "Future exception was never retrieved" in str(ctx.get("message", "")):
            future_errors.append(ctx)

    loop.set_exception_handler(_capture_future_errors)

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    finished_events: list[Any] = []

    async def _reply1_audio() -> Any:
        yield _pcm_frame(ms=20)
        await release_frame2.wait()
        yield _pcm_frame(ms=20)

    async def _reply2_audio() -> Any:
        yield _pcm_frame(ms=20)

    try:
        await session.start(Agent(instructions="test"))
        await avatar.start(
            session,
            fake_room,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        assert avatar._controller is not None
        avatar._controller._reconnect_base_delay_s = 0.005
        assert avatar.audio_output is not None
        avatar.audio_output.on("playback_finished", finished_events.append)

        reply1 = session.say("reply 1", audio=_reply1_audio())
        await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)

        await server._ws_connections[0].close(code=1011, message=b"dropped mid-speech")
        await _wait_until(
            lambda: avatar._controller is not None and not avatar._controller.is_ready
        )
        assert not avatar._controller.is_ready

        # Release frame 2 while still reconnecting -> raises IcosiaError and finishes interrupted
        release_frame2.set()
        await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
        await _wait_until(lambda: len(finished_events) >= 1)

        assert len(finished_events) == 1
        assert finished_events[0].interrupted is True

        # Wait for reconnect to become ready; truncated clip queues one intervene.interrupt
        # before the next reply's audio.start/end, with no orphan frames or old audio.end
        reconnect_gate.set()
        await asyncio.wait_for(reconnected_ready_ev.wait(), timeout=5.0)
        await _wait_until(lambda: avatar._controller is not None and avatar._controller.is_ready)

        # Next reply plays normally on WS #1 after the deferred interrupt stops the old clip
        reply2 = session.say("reply 2", audio=_reply2_audio())
        await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
        assert len(finished_events) == 2
        assert finished_events[1].interrupted is False
        ws1_text_events = [
            entry.split(":", 2)[1]
            for entry in server.ws_connection_logs[1]
            if entry.startswith("TEXT:")
        ]
        assert ws1_text_events == [
            "session.start",
            "intervene.interrupt",
            "drive.speech.audio.start",
            "drive.speech.audio.end",
        ]

        gc.collect()
        await _yield_loop()
        assert future_errors == []
    finally:
        reconnect_gate.set()
        loop.set_exception_handler(prev_handler)
        await avatar.aclose()
        await session.aclose()
        await server.stop()


@pytest.mark.unit
async def test_clip_rejected_by_server_finishes_interrupted_without_unretrieved_exception() -> None:
    """When the server rejects an open clip, flush finishes interrupted with no unretrieved future."""
    import gc

    server = _MockIcosiaServer(reject_audio_start=True)
    base_url = await server.start()
    client = IcosiaAPIClient(api_key=server.expected_api_key, base_url=base_url)
    ctrl = IcosiaRealtimeController(client, "sess_1", max_reconnect_attempts=0)
    from livekit.plugins.icosia import IcosiaAudioOutput

    loop = asyncio.get_running_loop()
    loop_errors: list[dict[str, Any]] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _l, ctx: loop_errors.append(ctx))

    audio_out = IcosiaAudioOutput(ctrl)
    try:
        await ctrl.start_avatar(avatar_id="av_ico_01")
        await audio_out.capture_frame(_pcm_frame(ms=20))
        # Let the server's command.rejected arrive before flush()
        await asyncio.sleep(0.02)
        audio_out.flush()
        ev = await asyncio.wait_for(audio_out.wait_for_playout(), timeout=1.0)
        assert ev.interrupted is True

        gc.collect()
        await asyncio.sleep(0.01)
        assert loop_errors == []
    finally:
        loop.set_exception_handler(prev_handler)
        await audio_out.aclose()
        await ctrl.aclose()
        await client.aclose()
        await server.stop()


@pytest.mark.unit
async def test_preexisting_avatar_evicted_after_start_is_ignored_while_new_avatar_leave_falls_back() -> (
    None
):
    """A stale same-identity participant evicted after start() must be ignored; new one triggers fallback."""
    server = _MockIcosiaServer()
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    fake_room = _FakeRoom()
    stale_avatar = _FakeParticipant(identity="icosia-avatar-agent", sid="PA_stale")
    fake_room.remote_participants[stale_avatar.identity] = stale_avatar

    prev_sink = _DummyAudioOutput()
    fake_session = _FakeAgentSession(initial_audio=prev_sink)
    session_errors: list[ErrorEvent] = []
    fake_session.on("error", session_errors.append)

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
        assert fake_session.output.audio is avatar.audio_output

        # Stale participant is evicted after start() completed (even before fresh one enters)
        fake_room.remote_participants.pop(stale_avatar.identity, None)
        fake_room.emit("participant_disconnected", stale_avatar)
        assert fake_session.output.audio is avatar.audio_output
        assert session_errors == []
        assert "sess_1" in server.active_sessions

        # Fresh participant joins later and then disconnects -> must trigger fallback and error
        fresh_avatar = _FakeParticipant(identity="icosia-avatar-agent", sid="PA_fresh")
        fake_room.remote_participants[fresh_avatar.identity] = fresh_avatar
        fake_room.remote_participants.pop(fresh_avatar.identity)
        fake_room.emit("participant_disconnected", fresh_avatar)

        assert id(fake_session.output.audio) == id(prev_sink)
        assert len(session_errors) == 1
        assert isinstance(session_errors[0].error, AvatarError)
        assert session_errors[0].error.reason == "participant_disconnected"
    finally:
        await avatar.aclose()
        await server.stop()


class _FakeRoomAudioSource:
    """In-memory rtc.AudioSource stand-in for real RoomIO/_ParticipantAudioOutput tests."""

    instances: list[_FakeRoomAudioSource] = []

    def __init__(self, sample_rate: int, num_channels: int, queue_size_ms: int = 200) -> None:
        self.sample_rate = sample_rate
        self.num_channels = num_channels
        self.queue_size_ms = queue_size_ms
        self.captured_frames: list[rtc.AudioFrame] = []
        self.playout_gate: asyncio.Event | None = None
        self.clear_calls = 0
        self.closed = False
        self._queued_duration = 0.0
        _FakeRoomAudioSource.instances.append(self)

    @property
    def queued_duration(self) -> float:
        return self._queued_duration

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        self.captured_frames.append(frame)
        self._queued_duration += frame.duration

    async def wait_for_playout(self) -> None:
        if self.playout_gate is not None:
            await self.playout_gate.wait()
        self._queued_duration = 0.0

    def clear_queue(self) -> None:
        self.clear_calls += 1
        self._queued_duration = 0.0

    async def aclose(self) -> None:
        self.closed = True


class _FakeTextWriter:
    def __init__(self) -> None:
        self.chunks: list[str] = []

    async def write(self, text: str) -> None:
        self.chunks.append(text)

    async def aclose(self, *, attributes: Any = None) -> None:
        pass


def _make_publishable_room() -> tuple[_FakeRoom, list[str], list[_FakeTextWriter]]:
    room = _FakeRoom()
    published_names: list[str] = []
    writers: list[_FakeTextWriter] = []
    subscribed = asyncio.Event()
    subscribed.set()
    publication = SimpleNamespace(
        sid="TR_room_audio",
        kind=rtc.TrackKind.KIND_AUDIO,
        source=rtc.TrackSource.SOURCE_MICROPHONE,
        wait_for_subscription=subscribed.wait,
    )

    async def _publish_track(track: Any, _opts: Any = None) -> Any:
        published_names.append(getattr(track, "name", "roomio_audio"))
        return publication

    async def _stream_text(*_args: Any, **_kwargs: Any) -> _FakeTextWriter:
        w = _FakeTextWriter()
        writers.append(w)
        return w

    room.local_participant = SimpleNamespace(  # type: ignore[assignment]
        identity="voice-agent-1",
        sid="PA_local",
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_AGENT,
        track_publications={},
        publish_track=AsyncMock(side_effect=_publish_track),
        unpublish_track=AsyncMock(),
        set_attributes=AsyncMock(),
        publish_transcription=AsyncMock(),
        stream_text=AsyncMock(side_effect=_stream_text),
        send_bytes=AsyncMock(),
    )
    user_remote = SimpleNamespace(
        identity="caller-1",
        sid="PA_caller",
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD,
        attributes={},
        track_publications={},
        _info=SimpleNamespace(client_protocol=3),
    )
    room.remote_participants["caller-1"] = user_remote
    return room, published_names, writers


def _fake_create_audio_track(name: str, source: Any) -> Any:
    return SimpleNamespace(name=name, source=source)


@pytest.mark.unit
@pytest.mark.parametrize("loss_mode", ["ws_reconnect_exhausted", "participant_left"])
async def test_avatar_first_real_room_io_fallback_preserves_sync_and_publishes_room_audio(
    loss_mode: str,
) -> None:
    """Avatar-first sessions lazily publish RoomIO audio on avatar loss and keep sync wrappers."""
    _FakeRoomAudioSource.instances.clear()
    server = _MockIcosiaServer()
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, published_names, writers = _make_publishable_room()

    session = AgentSession[Any]()
    session_errors: list[ErrorEvent] = []
    session.on("error", session_errors.append)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _one_frame() -> Any:
        yield _pcm_frame(ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            # Avatar starts BEFORE AgentSession.start()
            await avatar.start(
                session,
                room,  # type: ignore[arg-type]
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005

            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(
                    audio_input=False,
                    audio_output=AudioOutputOptions(
                        sample_rate=24000,
                        num_channels=1,
                        track_name="fallback_track",
                    ),
                ),
            )
            # RoomIO must NOT publish a duplicate track while avatar is active
            assert published_names == []
            assert session.room_io._tr_synchronizer is not None
            assert session.output.audio is session.room_io._tr_synchronizer.audio_output

            avatar_participant = _FakeParticipant(identity="icosia-avatar-agent", sid="PA_av")
            room.remote_participants[avatar_participant.identity] = avatar_participant

            # Reply 1 plays through avatar
            await session.say("reply 1", audio=_one_frame())
            assert len(server.ws_audio_by_clip) == 1
            assert published_names == []

            # Trigger avatar loss
            if loss_mode == "ws_reconnect_exhausted":
                server.reject_ws_handshake = True
                await server._ws_connections[0].close(code=1011, message=b"server died")
                for _ in range(200):
                    if len(session_errors) > 0:
                        break
                    await asyncio.sleep(0.005)
            else:
                room.remote_participants.pop(avatar_participant.identity)
                room.emit("participant_disconnected", avatar_participant)

            assert len(session_errors) == 1
            assert isinstance(session_errors[0].error, AvatarError)
            assert session_errors[0].error.recoverable is True

            # TranscriptSynchronizer wrapper stays intact; tail is now RoomIO's _ParticipantAudioOutput
            assert session.output.audio is session.room_io._tr_synchronizer.audio_output
            tail = _audio_tail(session.output.audio)
            assert isinstance(tail, _ParticipantAudioOutput)
            await asyncio.wait_for(tail.subscribed, timeout=1.0)
            assert published_names == ["fallback_track"]

            # Reply 2 plays on room audio and keeps emitting synchronized transcript
            await session.say("reply 2", audio=_one_frame())
            assert len(_FakeRoomAudioSource.instances) == 1
            assert len(_FakeRoomAudioSource.instances[0].captured_frames) > 0
            assert any("reply 2" in "".join(w.chunks) for w in writers)
        finally:
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_avatar_first_with_audio_output_disabled_has_no_fallback() -> None:
    """When the user disabled room audio_output, avatar loss cannot fall back (recoverable=False)."""
    _FakeRoomAudioSource.instances.clear()
    server = _MockIcosiaServer()
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, published_names, _ = _make_publishable_room()

    session = AgentSession[Any]()
    session_errors: list[ErrorEvent] = []
    session.on("error", session_errors.append)
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await avatar.start(
                session,
                room,  # type: ignore[arg-type]
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=False),
            )

            avatar_participant = _FakeParticipant(identity="icosia-avatar-agent", sid="PA_av")
            room.remote_participants[avatar_participant.identity] = avatar_participant
            room.remote_participants.pop(avatar_participant.identity)
            room.emit("participant_disconnected", avatar_participant)

            assert published_names == []
            assert len(session_errors) == 1
            assert isinstance(session_errors[0].error, AvatarError)
            assert session_errors[0].error.recoverable is False
            assert session.output.audio is None
        finally:
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_user_preset_audio_output_is_restored_instead_of_room_io_fallback() -> None:
    """A user-supplied preset output.audio is restored rather than creating a RoomIO track."""
    _FakeRoomAudioSource.instances.clear()
    server = _MockIcosiaServer()
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, published_names, _ = _make_publishable_room()

    user_sink = _DummyAudioOutput()
    session = AgentSession[Any]()
    session.output.audio = user_sink
    session_errors: list[ErrorEvent] = []
    session.on("error", session_errors.append)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await avatar.start(
                session,
                room,  # type: ignore[arg-type]
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )

            avatar_participant = _FakeParticipant(identity="icosia-avatar-agent", sid="PA_av")
            room.remote_participants[avatar_participant.identity] = avatar_participant
            room.remote_participants.pop(avatar_participant.identity)
            room.emit("participant_disconnected", avatar_participant)

            assert published_names == []
            assert _audio_tail(session.output.audio) is user_sink
            assert len(session_errors) == 1
            assert isinstance(session_errors[0].error, AvatarError)
            assert session_errors[0].error.recoverable is True
        finally:
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize("startup_order", ["session_first", "avatar_first"])
async def test_reconnect_idle_temporarily_falls_back_to_room_audio_and_switches_back(
    startup_order: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Idle disconnect switches immediately to room audio without error and returns after playout."""
    _FakeRoomAudioSource.instances.clear()
    reconnect_gate = asyncio.Event()
    reconnected_ev = asyncio.Event()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) >= 2:
            reconnected_ev.set()

    server = _MockIcosiaServer(
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _published_names, _ = _make_publishable_room()

    session = AgentSession[Any]()
    session_errors: list[ErrorEvent] = []
    avatar_errors: list[AvatarError] = []
    session.on("error", session_errors.append)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    avatar.on("error", avatar_errors.append)

    async def _one_frame() -> Any:
        yield _pcm_frame(ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            if startup_order == "session_first":
                await session.start(
                    Agent(instructions="test"),
                    room=cast(rtc.Room, room),
                    room_options=RoomOptions(audio_input=False, audio_output=True),
                )
                await avatar.start(
                    session,
                    room,  # type: ignore[arg-type]
                    livekit_url="wss://example.livekit.cloud",
                    livekit_api_key=lk_key,
                    livekit_api_secret=lk_secret,
                )
            else:
                await avatar.start(
                    session,
                    room,  # type: ignore[arg-type]
                    livekit_url="wss://example.livekit.cloud",
                    livekit_api_key=lk_key,
                    livekit_api_secret=lk_secret,
                )
                await session.start(
                    Agent(instructions="test"),
                    room=cast(rtc.Room, room),
                    room_options=RoomOptions(audio_input=False, audio_output=True),
                )

            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005

            # Reply 1 on avatar
            await session.say("reply 1", audio=_one_frame())
            assert len(server.ws_audio_by_clip) == 1

            # Drop WS while idle; reconnect is gated
            with caplog.at_level("INFO", logger="livekit.plugins.icosia"):
                await server._ws_connections[0].close(code=1011, message=b"transient drop")
                await _wait_until(
                    lambda: isinstance(_audio_tail(session.output.audio), _ParticipantAudioOutput)
                )

            room_tail = _audio_tail(session.output.audio)
            assert isinstance(room_tail, _ParticipantAudioOutput)
            # Temporary switch must NOT emit error events
            assert session_errors == []
            assert avatar_errors == []
            assert any(
                "temporarily switched to room audio output" in r.getMessage()
                for r in caplog.records
            )

            # Reply 2 plays completely on room audio
            await session.say("reply 2", audio=_one_frame())
            source = _FakeRoomAudioSource.instances[0]
            frames_after_reply2 = len(source.captured_frames)
            assert frames_after_reply2 > 0
            assert len(server.ws_audio_by_clip) == 1

            # Start Reply 3 on room audio and hold its playout while WS reconnects
            playout_gate = asyncio.Event()
            source.playout_gate = playout_gate
            reply3 = session.say("reply 3", audio=_one_frame())
            await _wait_until(lambda: len(source.captured_frames) > frames_after_reply2)

            # Allow WS reconnect while Reply 3 is still playing on room audio
            reconnect_gate.set()
            await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)
            await _wait_until(
                lambda: avatar._controller is not None and avatar._controller.is_ready
            )
            # Must NOT interrupt Reply 3 on room audio
            assert _audio_tail(session.output.audio) is room_tail
            assert source.clear_calls == 0

            # Let Reply 3 finish -> tail switches back to avatar
            playout_gate.set()
            await asyncio.wait_for(reply3.wait_for_playout(), timeout=5.0)
            assert _audio_tail(session.output.audio) is avatar.audio_output

            # Reply 4 plays on the reconnected avatar again
            await session.say("reply 4", audio=_one_frame())
            assert len(server.ws_audio_by_clip) == 2
            assert session_errors == []
            assert avatar_errors == []
        finally:
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_reconnect_switch_back_aborts_if_ws_drops_again_during_room_reply() -> None:
    """If WS drops again while waiting for room audio to finish, stay on room audio."""
    _FakeRoomAudioSource.instances.clear()
    reconnect_gate = asyncio.Event()
    reconnected_ev = asyncio.Event()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) >= 2:
            reconnected_ev.set()

    server = _MockIcosiaServer(
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _one_frame() -> Any:
        yield _pcm_frame(ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                room,  # type: ignore[arg-type]
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005

            # Drop WS #0 -> switches to room audio
            await server._ws_connections[0].close(code=1011, message=b"drop 1")
            await _wait_until(
                lambda: isinstance(_audio_tail(session.output.audio), _ParticipantAudioOutput)
            )
            room_tail = _audio_tail(session.output.audio)
            assert isinstance(room_tail, _ParticipantAudioOutput)

            # Start Reply 2 on room audio, hold playout
            source = _FakeRoomAudioSource.instances[0]
            playout_gate = asyncio.Event()
            source.playout_gate = playout_gate
            reply2 = session.say("reply 2", audio=_one_frame())
            await _wait_until(lambda: len(source.captured_frames) > 0)

            # Reconnect succeeds (arms switch-back), then WS #1 drops again while Reply 2 is active
            reconnect_gate.set()
            await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)
            await _wait_until(
                lambda: avatar._controller is not None and avatar._controller.is_ready
            )

            reconnect_gate.clear()
            await server._ws_connections[1].close(code=1011, message=b"drop 2")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )

            # Reply 2 finishes -> must STAY on room audio, not switch to disconnected avatar
            playout_gate.set()
            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            assert _audio_tail(session.output.audio) is room_tail

            # Reply 3 plays cleanly on room audio
            frames_before = len(source.captured_frames)
            await session.say("reply 3", audio=_one_frame())
            assert len(source.captured_frames) > frames_before
        finally:
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_mid_speech_reconnect_reopens_with_queue_within_grace_without_overlap() -> None:
    """Mid-speech reconnect within grace window reopens clip with when='queue' and no room audio."""
    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    reconnect_gate = asyncio.Event()
    reconnected_ev = asyncio.Event()
    release_frame2 = asyncio.Event()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) >= 2:
            reconnected_ev.set()

    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    started_events: list[Any] = []
    finished_events: list[Any] = []

    async def _reply1_audio() -> Any:
        yield _pcm_frame(ms=20)
        await release_frame2.wait()
        yield _pcm_frame(ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                room,  # type: ignore[arg-type]
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)
            assert session.output.audio is not None
            session.output.audio.on("playback_started", started_events.append)
            session.output.audio.on("playback_finished", finished_events.append)

            reply1 = session.say("reply 1", audio=_reply1_audio())
            await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)

            # Drop WS mid-speech, release frame 2 so it parks inside the grace window
            await server._ws_connections[0].close(code=1011, message=b"drop mid-speech")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )
            release_frame2.set()
            await clock.wait_for_waiter()
            clock.advance(0.5)
            await _yield_loop()
            assert len(_FakeRoomAudioSource.instances[0].captured_frames) == 0

            # Reconnect succeeds BEFORE grace expires
            reconnect_gate.set()
            await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)

            # Reopened clip MUST use when="queue" so server finishes playing part 1 first
            audio_starts = [
                e for e in server.ws_json_events if e.get("event") == "drive.speech.audio.start"
            ]
            assert len(audio_starts) == 2
            assert audio_starts[0]["when"] == "now"
            assert audio_starts[1]["when"] == "queue"

            # No audio leaked to room audio (no overlap), started once, finished once
            assert len(_FakeRoomAudioSource.instances[0].captured_frames) == 0
            assert len(started_events) == 1
            assert len(finished_events) == 1
            assert finished_events[0].interrupted is False
        finally:
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_mid_speech_reconnect_grace_timeout_switches_remainder_to_room_audio() -> None:
    """When grace expires while reconnecting mid-speech, remainder switches cleanly to room audio."""
    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    reconnect_gate = asyncio.Event()
    release_frame2 = asyncio.Event()

    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        reconnect_gate=reconnect_gate,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    session_errors: list[ErrorEvent] = []
    session.on("error", session_errors.append)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    started_events: list[Any] = []
    finished_events: list[Any] = []

    async def _reply1_audio() -> Any:
        yield _pcm_frame(ms=20)
        await release_frame2.wait()
        yield _pcm_frame(ms=20)
        yield _pcm_frame(ms=20)

    async def _reply2_audio() -> Any:
        yield _pcm_frame(ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                room,  # type: ignore[arg-type]
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)
            assert session.output.audio is not None
            session.output.audio.on("playback_started", started_events.append)
            session.output.audio.on("playback_finished", finished_events.append)

            reply1 = session.say("reply 1", audio=_reply1_audio())
            await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)

            await server._ws_connections[0].close(code=1011, message=b"slow reconnect")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )
            release_frame2.set()

            # Wait until grace wait is registered; before expiry (5.0 + 0.02 + 0.5 + 3.0 = 8.52s) no switch
            await clock.wait_for_waiter()
            clock.advance(5.0)
            await _yield_loop()
            source = _FakeRoomAudioSource.instances[0]
            assert len(source.captured_frames) == 0

            # Advance past estimated avatar playout + incomplete window margin -> remainder plays on room audio
            clock.advance(4.0)
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            assert len(source.captured_frames) > 0
            assert len(started_events) == 1
            assert len(finished_events) == 1
            assert session_errors == []

            # Tail is now room audio for Reply 2
            assert isinstance(_audio_tail(session.output.audio), _ParticipantAudioOutput)
            frames_before = len(source.captured_frames)
            await session.say("reply 2", audio=_reply2_audio())
            assert len(source.captured_frames) > frames_before
        finally:
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_mid_speech_grace_wait_unblocks_immediately_on_interrupt() -> None:
    """Interrupting (clear_buffer) while waiting for reconnect releases the frame immediately."""
    first_chunk_ev = asyncio.Event()
    reconnect_gate = asyncio.Event()
    release_frame2 = asyncio.Event()
    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        reconnect_gate=reconnect_gate,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _reply1_audio() -> Any:
        yield _pcm_frame(ms=20)
        await release_frame2.wait()
        yield _pcm_frame(ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                room,  # type: ignore[arg-type]
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)

            reply1 = session.say("reply 1", audio=_reply1_audio())
            await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)
            await server._ws_connections[0].close(code=1011, message=b"slow reconnect")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )
            release_frame2.set()
            await clock.wait_for_waiter()

            # Interrupt must release the grace wait immediately without advancing clock
            reply1.interrupt()
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            assert reply1.interrupted is True
        finally:
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_reconnect_exhausted_while_on_temp_room_audio_does_not_interrupt_active_reply() -> (
    None
):
    """When reconnects are exhausted while already on room audio, active reply finishes intact."""
    _FakeRoomAudioSource.instances.clear()
    reconnect_gate = asyncio.Event()
    server = _MockIcosiaServer(reconnect_gate=reconnect_gate)
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    session_errors: list[ErrorEvent] = []
    avatar_errors: list[AvatarError] = []
    session.on("error", session_errors.append)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    avatar.on("error", avatar_errors.append)

    async def _one_frame() -> Any:
        yield _pcm_frame(ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                room,  # type: ignore[arg-type]
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005

            # Drop WS while idle -> switches to temporary room audio
            await server._ws_connections[0].close(code=1011, message=b"server died")
            await _wait_until(
                lambda: isinstance(_audio_tail(session.output.audio), _ParticipantAudioOutput)
            )
            source = _FakeRoomAudioSource.instances[0]
            playout_gate = asyncio.Event()
            source.playout_gate = playout_gate

            # Start Reply 2 on room audio
            reply2 = session.say("reply 2", audio=_one_frame())
            await _wait_until(lambda: len(source.captured_frames) > 0)

            # Now refuse all 3 reconnect attempts while Reply 2 is still playing on room audio
            server.reject_ws_handshake = True
            reconnect_gate.set()
            await _wait_until(lambda: len(session_errors) > 0)

            # Error emitted once with recoverable=True, and Reply 2 was NOT interrupted
            assert len(avatar_errors) == 1
            assert len(session_errors) == 1
            assert avatar_errors[0].reason == "websocket_disconnected"
            assert avatar_errors[0].recoverable is True
            assert source.clear_calls == 0

            playout_gate.set()
            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            assert reply2.interrupted is False

            # Reply 3 continues on room audio
            frames_before = len(source.captured_frames)
            await session.say("reply 3", audio=_one_frame())
            assert len(source.captured_frames) > frames_before
        finally:
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_reconnect_without_room_audio_finishes_interrupted_without_hanging() -> None:
    """Without any room audio fallback, mid-speech reconnect timeout finishes interrupted cleanly."""
    first_chunk_ev = asyncio.Event()
    reconnect_gate = asyncio.Event()
    release_frame2 = asyncio.Event()
    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        reconnect_gate=reconnect_gate,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, published_names, _ = _make_publishable_room()

    session = AgentSession[Any]()
    session_errors: list[ErrorEvent] = []
    session.on("error", session_errors.append)
    history_items: list[tuple[str, bool]] = []

    def _on_item_added(ev: Any) -> None:
        if getattr(ev.item, "type", None) == "message":
            history_items.append((ev.item.text_content, bool(ev.item.interrupted)))

    session.on("conversation_item_added", _on_item_added)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    finished_events: list[Any] = []

    async def _reply1_audio() -> Any:
        yield _pcm_frame(ms=20)
        await release_frame2.wait()
        yield _pcm_frame(ms=20)

    try:
        await avatar.start(
            session,
            room,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        assert avatar._controller is not None
        avatar._controller._reconnect_base_delay_s = 0.005
        assert avatar.audio_output is not None
        avatar.audio_output.on("playback_finished", finished_events.append)

        await session.start(
            Agent(instructions="test"),
            room=cast(rtc.Room, room),
            room_options=RoomOptions(audio_input=False, audio_output=False),
        )

        reply1 = session.say("reply 1", audio=_reply1_audio())
        await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)
        await server._ws_connections[0].close(code=1011, message=b"drop")
        await _wait_until(
            lambda: avatar._controller is not None and not avatar._controller.is_ready
        )
        release_frame2.set()

        await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
        assert reply1.interrupted is True
        assert all(interrupted for _, interrupted in history_items)
        assert len(finished_events) == 1
        assert finished_events[0].interrupted is True
        assert published_names == []
        assert session_errors == []

        # Exhaust reconnects -> emits AvatarError(recoverable=False)
        server.reject_ws_handshake = True
        reconnect_gate.set()
        await _wait_until(lambda: len(session_errors) > 0)
        assert len(session_errors) == 1
        assert isinstance(session_errors[0].error, AvatarError)
        assert session_errors[0].error.recoverable is False
    finally:
        reconnect_gate.set()
        await avatar.aclose()
        await session.aclose()
        await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize("close_target", ["avatar_aclose", "session_aclose"])
async def test_mid_speech_grace_wait_unblocks_immediately_on_close(close_target: str) -> None:
    """Closing avatar or session during mid-speech grace wait unblocks immediately."""
    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    reconnect_gate = asyncio.Event()
    release_frame2 = asyncio.Event()
    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        reconnect_gate=reconnect_gate,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _reply1_audio() -> Any:
        yield _pcm_frame(ms=20)
        await release_frame2.wait()
        yield _pcm_frame(ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                room,  # type: ignore[arg-type]
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)
            assert session.output.audio is not None
            finished_events: list[Any] = []
            session.output.audio.on("playback_finished", finished_events.append)

            reply1 = session.say("reply 1", audio=_reply1_audio())
            await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)
            await server._ws_connections[0].close(code=1011, message=b"slow reconnect")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )
            release_frame2.set()
            await clock.wait_for_waiter()

            if close_target == "avatar_aclose":
                await asyncio.wait_for(avatar.aclose(), timeout=5.0)
            else:
                await asyncio.wait_for(session.aclose(), timeout=5.0)
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            assert len(finished_events) == 1
            assert finished_events[0].interrupted is True
            if close_target == "session_aclose":
                assert reply1.interrupted is True
        finally:
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_mid_speech_fallback_clip_survives_reconnect_exhaustion_without_interrupt() -> None:
    """Permanent disconnect while a mid-speech fallback clip is playing must not interrupt it."""
    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    reconnect_gate = asyncio.Event()
    release_frame2 = asyncio.Event()
    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        reconnect_gate=reconnect_gate,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    session_errors: list[ErrorEvent] = []
    avatar_errors: list[AvatarError] = []
    session.on("error", session_errors.append)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    avatar.on("error", avatar_errors.append)

    async def _reply1_audio() -> Any:
        yield _pcm_frame(ms=20)
        await release_frame2.wait()
        yield _pcm_frame(ms=20)

    async def _one_frame() -> Any:
        yield _pcm_frame(ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                room,  # type: ignore[arg-type]
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)

            source = _FakeRoomAudioSource.instances[0]
            playout_gate = asyncio.Event()
            source.playout_gate = playout_gate

            reply1 = session.say("reply 1", audio=_reply1_audio())
            await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)
            await server._ws_connections[0].close(code=1011, message=b"drop mid speech")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )
            release_frame2.set()

            # Park in grace wait, then advance past playout + window margin -> frame 2 switches to room audio
            await clock.wait_for_waiter()
            clock.advance(10.0)
            await _wait_until(lambda: len(source.captured_frames) > 0)

            # Exhaust reconnects while Reply 1's remainder is still playing on room audio
            server.reject_ws_handshake = True
            reconnect_gate.set()
            await _wait_until(lambda: len(session_errors) > 0)

            assert len(avatar_errors) == 1
            assert len(session_errors) == 1
            assert avatar_errors[0].recoverable is True
            assert source.clear_calls == 0

            playout_gate.set()
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            assert reply1.interrupted is False
            assert isinstance(_audio_tail(session.output.audio), _ParticipantAudioOutput)

            # Next reply plays directly on room audio
            frames_before = len(source.captured_frames)
            await session.say("reply 2", audio=_one_frame())
            assert len(source.captured_frames) > frames_before
        finally:
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


def _make_avatar_participant(
    identity: str = "icosia-avatar-agent",
    sid: str = "PA_avatar_fresh",
    *,
    with_video_track: bool = True,
) -> Any:
    tracks: dict[str, Any] = {}
    if with_video_track:
        tracks["TR_avatar_video"] = SimpleNamespace(
            sid="TR_avatar_video",
            kind=rtc.TrackKind.KIND_VIDEO,
            subscribed=True,
            track=object(),
        )
    return SimpleNamespace(
        identity=identity,
        sid=sid,
        state=rtc.ParticipantState.PARTICIPANT_STATE_ACTIVE,
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_AGENT,
        attributes={},
        track_publications=tracks,
    )


def _join_avatar_into_room(
    room: _FakeRoom,
    participant: Any,
    *,
    publish_video: bool = True,
) -> None:
    room.remote_participants[participant.identity] = participant
    room.emit("participant_connected", participant)
    room.emit("participant_active", participant)
    if publish_video:
        pub = next(
            (
                t
                for t in participant.track_publications.values()
                if t.kind == rtc.TrackKind.KIND_VIDEO
            ),
            None,
        )
        if pub is None:
            pub = SimpleNamespace(
                sid="TR_avatar_video",
                kind=rtc.TrackKind.KIND_VIDEO,
                subscribed=True,
                track=object(),
            )
            participant.track_publications[pub.sid] = pub
        room.emit("track_published", pub, participant)


@pytest.mark.unit
@pytest.mark.parametrize("startup_order", ["session_first", "avatar_first"])
async def test_start_waits_for_avatar_participant_and_video_track_before_binding(
    startup_order: str,
) -> None:
    """start() waits after session.ready until a fresh avatar joins and publishes video."""
    _FakeRoomAudioSource.instances.clear()
    ready_sent = asyncio.Event()
    server = _MockIcosiaServer(
        on_session_ready_sent=lambda _ws: ready_sent.set(),
        auto_join_avatar=False,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    # Pre-existing stale participant with same identity and video track must NOT satisfy the wait
    stale_avatar = _make_avatar_participant(sid="PA_stale_prev", with_video_track=True)
    room.remote_participants[stale_avatar.identity] = stale_avatar

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            if startup_order == "session_first":
                await session.start(
                    Agent(instructions="test"),
                    room=cast(rtc.Room, room),
                    room_options=RoomOptions(audio_input=False, audio_output=True),
                )
                prev_tail = _audio_tail(session.output.audio)
            else:
                prev_tail = None

            start_task = asyncio.create_task(
                avatar.start(
                    session,
                    cast(rtc.Room, room),
                    livekit_url="wss://example.livekit.cloud",
                    livekit_api_key=lk_key,
                    livekit_api_secret=lk_secret,
                )
            )
            await asyncio.wait_for(ready_sent.wait(), timeout=5.0)
            await _wait_until(lambda: avatar._waiting_for_avatar_join)
            await _yield_loop()

            # Even though session.ready arrived and stale avatar has video, start() must still wait
            assert not start_task.done()
            assert _audio_tail(session.output.audio) is prev_tail

            # Stale avatar is evicted and fresh avatar joins WITHOUT video track yet -> still waits
            room.remote_participants.pop(stale_avatar.identity, None)
            room.emit("participant_disconnected", stale_avatar)
            fresh_avatar = _make_avatar_participant(sid="PA_fresh_new", with_video_track=False)
            _join_avatar_into_room(room, fresh_avatar, publish_video=False)
            await _yield_loop()
            assert not start_task.done()

            # Fresh avatar publishes video track -> start() completes and binds audio output
            video_pub = SimpleNamespace(
                sid="TR_fresh_video",
                kind=rtc.TrackKind.KIND_VIDEO,
                subscribed=True,
                track=object(),
            )
            fresh_avatar.track_publications[video_pub.sid] = video_pub
            room.emit("track_published", video_pub, fresh_avatar)

            await asyncio.wait_for(start_task, timeout=5.0)
            assert _audio_tail(session.output.audio) is avatar.audio_output

            if startup_order == "avatar_first":
                await session.start(
                    Agent(instructions="test"),
                    room=cast(rtc.Room, room),
                    room_options=RoomOptions(audio_input=False, audio_output=True),
                )
                assert _audio_tail(session.output.audio) is avatar.audio_output
        finally:
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_start_times_out_when_avatar_never_joins_and_deletes_session() -> None:
    """If avatar never joins the room after session.ready, start() fails and cleans up."""
    _FakeRoomAudioSource.instances.clear()
    server = _MockIcosiaServer(auto_join_avatar=False)
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
        join_timeout_s=0.05,
    )

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            original_tail = _audio_tail(session.output.audio)
            assert isinstance(original_tail, _ParticipantAudioOutput)

            with pytest.raises(IcosiaError, match="did not join"):
                await asyncio.wait_for(
                    avatar.start(
                        session,
                        cast(rtc.Room, room),
                        livekit_url="wss://example.livekit.cloud",
                        livekit_api_key=lk_key,
                        livekit_api_secret=lk_secret,
                    ),
                    timeout=5.0,
                )

            assert _audio_tail(session.output.audio) is original_tail
            assert server.active_sessions == {}
            assert any(m == "DELETE" and p == "/v1/sessions/sess_1" for m, p, _ in server.requests)
        finally:
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize(
    "abort_mode",
    ["ws_disconnected", "participant_left", "avatar_aclose", "session_aclose"],
)
async def test_start_aborts_join_wait_immediately_on_ws_disconnect_leave_or_close(
    abort_mode: str,
) -> None:
    """Control WS loss, participant departure, or close immediately aborts the join wait."""
    _FakeRoomAudioSource.instances.clear()
    ready_sent = asyncio.Event()
    server = _MockIcosiaServer(
        on_session_ready_sent=lambda _ws: ready_sent.set(),
        auto_join_avatar=False,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
        join_timeout_s=30.0,
    )

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            original_tail = _audio_tail(session.output.audio)

            start_task = asyncio.create_task(
                avatar.start(
                    session,
                    cast(rtc.Room, room),
                    livekit_url="wss://example.livekit.cloud",
                    livekit_api_key=lk_key,
                    livekit_api_secret=lk_secret,
                )
            )
            await asyncio.wait_for(ready_sent.wait(), timeout=5.0)
            await _wait_until(lambda: avatar._waiting_for_avatar_join)
            await _yield_loop()
            assert not start_task.done()

            if abort_mode == "ws_disconnected":
                await server._ws_connections[0].close(code=1008, message=b"policy violation")
            elif abort_mode == "participant_left":
                fresh = _make_avatar_participant(sid="PA_fresh_drop", with_video_track=False)
                _join_avatar_into_room(room, fresh, publish_video=False)
                await _yield_loop()
                room.remote_participants.pop(fresh.identity, None)
                room.emit("participant_disconnected", fresh)
            elif abort_mode == "avatar_aclose":
                await asyncio.wait_for(avatar.aclose(), timeout=5.0)
            else:
                await asyncio.wait_for(session.aclose(), timeout=5.0)

            with pytest.raises(IcosiaError):
                await asyncio.wait_for(start_task, timeout=5.0)

            if abort_mode != "session_aclose":
                assert _audio_tail(session.output.audio) is original_tail
            assert server.active_sessions == {}
            assert any(m == "DELETE" and p == "/v1/sessions/sess_1" for m, p, _ in server.requests)
        finally:
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_avatar_first_unconnected_room_does_not_deadlock_and_verifies_join_on_connect() -> (
    None
):
    """Starting avatar before room connects does not deadlock; missing avatar falls back after connect."""
    _FakeRoomAudioSource.instances.clear()
    server = _MockIcosiaServer(auto_join_avatar=False)
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, published_names, _ = _make_publishable_room()
    room.connected = False

    fake_job_ctx = SimpleNamespace(
        token_claims=lambda: SimpleNamespace(identity="voice-agent-1"),
        create_participant_token=AsyncMock(
            return_value=(
                lk_api.AccessToken(lk_key, lk_secret)
                .with_kind("agent")
                .with_identity("icosia-avatar-agent")
                .with_grants(lk_api.VideoGrants(room_join=True, room=room.name))
                .to_jwt()
            )
        ),
        add_shutdown_callback=lambda _cb: None,
        api=SimpleNamespace(room=SimpleNamespace(remove_participant=AsyncMock())),
    )

    session = AgentSession[Any]()
    session_errors: list[ErrorEvent] = []
    session.on("error", session_errors.append)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
        join_timeout_s=0.05,
    )

    async def _one_frame() -> Any:
        yield _pcm_frame(ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
        patch("livekit.plugins.icosia.avatar.get_job_context", return_value=fake_job_ctx),
        patch("livekit.agents.voice.avatar._types.get_job_context", return_value=fake_job_ctx),
    ):
        try:
            # Must NOT deadlock even though room is not connected yet
            await asyncio.wait_for(
                avatar.start(
                    session,
                    cast(rtc.Room, room),
                    livekit_url="wss://example.livekit.cloud",
                    livekit_api_key=lk_key,
                    livekit_api_secret=lk_secret,
                ),
                timeout=5.0,
            )
            assert _audio_tail(session.output.audio) is avatar.audio_output

            # Caller starts session (using default room_options) and connects the room;
            # avatar never joins -> deferred timeout triggers fallback
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
            )
            room.connected = True
            room.emit("connection_state_changed", rtc.ConnectionState.CONN_CONNECTED)

            await _wait_until(lambda: len(session_errors) > 0)

            assert len(session_errors) == 1
            assert isinstance(session_errors[0].error, AvatarError)
            assert session_errors[0].error.recoverable is True
            assert isinstance(_audio_tail(session.output.audio), _ParticipantAudioOutput)

            await session.say("fallback after deferred join timeout", audio=_one_frame())
            assert published_names == ["roomio_audio"]
            assert len(_FakeRoomAudioSource.instances[0].captured_frames) > 0
        finally:
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize("ws_outcome", ["reconnecting_fallback", "reconnected_avatar"])
async def test_post_audio_end_disconnect_waits_estimated_duration_and_avoids_overlap(
    ws_outcome: str,
) -> None:
    """When WS drops after audio.end was sent, reply drains estimated playout cleanly without overlap."""
    _FakeRoomAudioSource.instances.clear()
    reconnect_gate = asyncio.Event()
    reconnected_ev = asyncio.Event()
    room, _, _ = _make_publishable_room()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) == 1:
            _join_avatar_into_room(room, _make_avatar_participant(sid="PA_fresh_b"))
        else:
            reconnected_ev.set()

    server = _MockIcosiaServer(
        hold_speech_done=True,
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    finished_events: list[Any] = []

    async def _reply1_audio() -> Any:
        # 160ms of audio so estimated remaining duration is clearly measurable
        for _ in range(8):
            yield _pcm_frame(ms=20)

    async def _reply2_audio() -> Any:
        yield _pcm_frame(ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)
            avatar.audio_output.on("playback_finished", finished_events.append)

            reply1 = session.say("reply 1", audio=_reply1_audio())
            # Wait until drive.speech.audio.end has been received by the server and on_air arrived
            await _wait_until(
                lambda: any(
                    e.get("event") == "drive.speech.audio.end" for e in server.ws_json_events
                )
            )
            await _wait_until(
                lambda: (
                    avatar.audio_output is not None
                    and avatar.audio_output._active_clip is not None
                    and avatar.audio_output._active_clip.on_air_at is not None
                )
            )

            # Drop WS while avatar is still speaking the already-ended clip
            await server._ws_connections[0].close(code=1011, message=b"post-end drop")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )
            await clock.wait_for_waiter()

            if ws_outcome == "reconnected_avatar":
                server.hold_speech_done = False
                reconnect_gate.set()
                await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)

            # Queue Reply 2 right away while Reply 1 is still draining (0.16s + 0.50s margin = 0.66s)
            reply2 = session.say("reply 2", audio=_reply2_audio())
            clock.advance(0.30)
            await _yield_loop()

            # Reply 1 must STILL be draining (no early interrupt, no room audio overlap!)
            assert len(finished_events) == 0
            assert len(_FakeRoomAudioSource.instances[0].captured_frames) == 0

            clock.advance(0.50)
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            assert len(finished_events) == 1
            assert finished_events[0].interrupted is False
            assert finished_events[0].playback_position == pytest.approx(0.16, abs=0.01)

            # Now Reply 2 completes on whichever output is active
            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            if ws_outcome == "reconnecting_fallback":
                assert len(_FakeRoomAudioSource.instances[0].captured_frames) > 0
                assert len(server.ws_audio_by_clip) == 1
            else:
                assert len(_FakeRoomAudioSource.instances[0].captured_frames) == 0
                assert len(server.ws_audio_by_clip) == 2
        finally:
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize("stop_mode", ["interrupt", "avatar_aclose", "session_aclose"])
async def test_post_audio_end_drain_wait_unblocks_immediately_on_interrupt_or_close(
    stop_mode: str,
) -> None:
    """Interrupt, avatar.aclose, or session.aclose immediately ends a post-audio.end drain wait."""
    _FakeRoomAudioSource.instances.clear()
    reconnect_gate = asyncio.Event()
    room, _, _ = _make_publishable_room()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) == 1:
            _join_avatar_into_room(room, _make_avatar_participant(sid="PA_fresh_b2"))

    server = _MockIcosiaServer(
        hold_speech_done=True,
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    finished_events: list[Any] = []

    async def _long_audio() -> Any:
        yield _pcm_frame(ms=5000)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)
            assert session.output.audio is not None
            session.output.audio.on("playback_finished", finished_events.append)

            reply1 = session.say("long reply", audio=_long_audio())
            await _wait_until(
                lambda: any(
                    e.get("event") == "drive.speech.audio.end" for e in server.ws_json_events
                )
            )

            await server._ws_connections[0].close(code=1011, message=b"post-end drop")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )
            await clock.wait_for_waiter()

            if stop_mode == "interrupt":
                reply1.interrupt()
            elif stop_mode == "avatar_aclose":
                await asyncio.wait_for(avatar.aclose(), timeout=5.0)
            else:
                await asyncio.wait_for(session.aclose(), timeout=5.0)

            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            assert len(finished_events) == 1
            assert finished_events[0].interrupted is True
        finally:
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_offline_interrupt_is_replayed_before_next_clip_without_hurting_new_reply() -> None:
    """An interrupt triggered while WS is down is sent after reconnect before any new audio clip."""
    _FakeRoomAudioSource.instances.clear()
    reconnect_gate = asyncio.Event()
    reconnected_ev = asyncio.Event()
    room, _, _ = _make_publishable_room()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) == 1:
            _join_avatar_into_room(room, _make_avatar_participant(sid="PA_fresh_c1"))
        else:
            reconnected_ev.set()

    server = _MockIcosiaServer(
        hold_speech_done=True,
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _long_audio() -> Any:
        # 2s of audio so it is still playing when WS reconnects shortly after interrupt
        yield _pcm_frame(ms=2000)

    async def _reply2_audio() -> Any:
        yield _pcm_frame(ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)

            reply1 = session.say("long reply", audio=_long_audio())
            await _wait_until(
                lambda: any(
                    e.get("event") == "drive.speech.audio.end" for e in server.ws_json_events
                )
            )

            # Drop WS while avatar is speaking
            await server._ws_connections[0].close(code=1011, message=b"drop before interrupt")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )

            # User interrupts while WS is offline
            reply1.interrupt()
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            assert reply1.interrupted is True

            # Allow WS to reconnect while old 2s audio is still playing on the server
            clock.advance(0.5)
            server.hold_speech_done = False
            reconnect_gate.set()
            await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)
            await _wait_until(lambda: _audio_tail(session.output.audio) is avatar.audio_output)

            # New reply on reconnected WS must arrive AFTER the replayed interrupt and finish intact
            reply2 = session.say("reply 2", audio=_reply2_audio())
            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            assert reply2.interrupted is False

            ws1_kinds = [
                entry.split(":")[1]
                for entry in server.ws_connection_logs[1]
                if entry.startswith("TEXT:")
            ]
            assert "intervene.interrupt" in ws1_kinds
            assert "drive.speech.audio.start" in ws1_kinds
            assert ws1_kinds.index("intervene.interrupt") < ws1_kinds.index(
                "drive.speech.audio.start"
            )
            assert ws1_kinds.count("intervene.interrupt") == 1
        finally:
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_offline_interrupt_is_skipped_when_old_audio_already_finished_before_reconnect() -> (
    None
):
    """If the interrupted clip already finished playing before reconnect, do not replay interrupt."""
    _FakeRoomAudioSource.instances.clear()
    reconnect_gate = asyncio.Event()
    reconnected_ev = asyncio.Event()
    room, _, _ = _make_publishable_room()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) == 1:
            _join_avatar_into_room(room, _make_avatar_participant(sid="PA_fresh_c2"))
        else:
            reconnected_ev.set()

    server = _MockIcosiaServer(
        hold_speech_done=True,
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _short_audio() -> Any:
        yield _pcm_frame(ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)

            reply1 = session.say("short reply", audio=_short_audio())
            await _wait_until(
                lambda: any(
                    e.get("event") == "drive.speech.audio.end" for e in server.ws_json_events
                )
            )
            await _wait_until(
                lambda: (
                    avatar.audio_output is not None
                    and avatar.audio_output._active_clip is not None
                    and avatar.audio_output._active_clip.on_air_at is not None
                )
            )

            await server._ws_connections[0].close(code=1011, message=b"drop before interrupt")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )

            reply1.interrupt()
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)

            # Advance clock past the 20ms clip + 0.5s margin before allowing reconnect
            clock.advance(2.0)
            server.hold_speech_done = False
            reconnect_gate.set()
            await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)
            await _wait_until(lambda: _audio_tail(session.output.audio) is avatar.audio_output)

            reply2 = session.say("reply 2", audio=_short_audio())
            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            assert reply2.interrupted is False

            ws1_kinds = [
                entry.split(":")[1]
                for entry in server.ws_connection_logs[1]
                if entry.startswith("TEXT:")
            ]
            assert "intervene.interrupt" not in ws1_kinds
            assert "drive.speech.audio.start" in ws1_kinds
        finally:
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_playback_started_waits_for_on_air_and_uses_on_air_timestamp() -> None:
    """playback_started fires once on command.on_air with its timestamp, syncing state & transcript."""
    _FakeRoomAudioSource.instances.clear()
    on_air_gate = asyncio.Event()
    done_gate = asyncio.Event()
    server = _MockIcosiaServer(
        on_air_gate=on_air_gate,
        on_air_latency_s=4.5,
        speech_done_gate=done_gate,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, writers = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    started_events: list[Any] = []
    finished_events: list[Any] = []

    async def _one_frame() -> Any:
        yield _pcm_frame(ms=40)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True, text_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)
            avatar.audio_output.on("playback_started", started_events.append)
            avatar.audio_output.on("playback_finished", finished_events.append)

            reply = session.say("hello on air", audio=_one_frame())
            await _wait_until(
                lambda: any(
                    e.get("event") == "drive.speech.audio.end" for e in server.ws_json_events
                )
            )
            await _yield_loop()

            # Before command.on_air: playback_started must NOT fire and agent must not be speaking
            assert started_events == []
            assert finished_events == []
            assert session.agent_state != "speaking"

            # Advance clock 4.5s from open to on_air (matching accepted immediately + latency_s=4.5)
            clock.advance(4.5)
            on_air_gate.set()
            await _wait_until(lambda: len(started_events) >= 1)

            assert len(started_events) == 1
            assert started_events[0].created_at == pytest.approx(1004.5)
            state_after: str = session.agent_state
            assert state_after == "speaking"
            assert avatar.audio_output._measured_on_air_latency_s == pytest.approx(4.5)
            assert avatar.audio_output._measured_accepted_latency_s == pytest.approx(4.5)

            done_gate.set()
            await asyncio.wait_for(reply.wait_for_playout(), timeout=5.0)
            assert len(started_events) == 1
            assert len(finished_events) == 1
            assert finished_events[0].interrupted is False
            assert any("hello" in "".join(w.chunks) for w in writers)
        finally:
            on_air_gate.set()
            done_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_interrupt_before_on_air_reports_zero_position_and_skips_playback_started() -> None:
    """Interrupting before command.on_air reports playback_position=0 and never fires started."""
    _FakeRoomAudioSource.instances.clear()
    on_air_gate = asyncio.Event()
    server = _MockIcosiaServer(on_air_gate=on_air_gate, hold_speech_done=True)
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    started_events: list[Any] = []
    finished_events: list[Any] = []

    async def _audio() -> Any:
        yield _pcm_frame(ms=200)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)
            avatar.audio_output.on("playback_started", started_events.append)
            avatar.audio_output.on("playback_finished", finished_events.append)

            reply1 = session.say("never opened", audio=_audio())
            await _wait_until(
                lambda: any(
                    e.get("event") == "drive.speech.audio.end" for e in server.ws_json_events
                )
            )
            # Advance clock > 0 since clip open while on_air still hasn't arrived
            clock.advance(2.0)

            reply1.interrupt()
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            assert len(started_events) == 0
            assert len(finished_events) == 1
            assert finished_events[0].interrupted is True
            assert finished_events[0].playback_position == 0.0

            # Next reply still speaks cleanly after pre-on_air interrupt
            server.on_air_gate = None
            server.hold_speech_done = False
            reply2 = session.say("after interrupt", audio=_audio())
            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            assert len(started_events) == 1
            assert len(finished_events) == 2
            assert finished_events[1].interrupted is False
        finally:
            on_air_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize("scenario", ["fast_reconnect_2_2s", "long_outage_switches_after_avatar"])
async def test_mid_speech_disconnect_before_on_air_respects_expected_playout(
    scenario: str,
) -> None:
    """Mid-speech WS drop before on_air stays on avatar on 2.2s reconnect; switches only after playout on long outage."""
    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    on_air_gate = asyncio.Event()
    reconnect_gate = asyncio.Event()
    release_frame2 = asyncio.Event()
    reconnected_ev = asyncio.Event()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) >= 2:
            reconnected_ev.set()

    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        on_air_gate=on_air_gate,
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    started_events: list[Any] = []
    finished_events: list[Any] = []

    async def _reply1_audio() -> Any:
        # 200ms on fast_reconnect_2_2s (short enough that old opened_at timing would wrongly cut at 1s!)
        yield _pcm_frame(ms=200 if scenario == "fast_reconnect_2_2s" else 40)
        await release_frame2.wait()
        yield _pcm_frame(ms=40)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)
            avatar.audio_output.on("playback_started", started_events.append)
            avatar.audio_output.on("playback_finished", finished_events.append)

            if scenario == "fast_reconnect_2_2s":
                # Keep REAL defaults: 5.0s default on_air latency, 0.5s margin, 3.0s window margin, 1.0s grace
                reply1 = session.say("reply 1", audio=_reply1_audio())
                await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)

                # Drop WS at t=1000.5 before on_air; frame 2 arrives
                clock.set_time(1000.5)
                await server._ws_connections[0].close(code=1011, message=b"transient drop")
                await _wait_until(
                    lambda: avatar._controller is not None and not avatar._controller.is_ready
                )

                # 5.0s default on_air + 0.2s audio + 0.5s margin + 3.0s window - 0.5s elapsed = 8.2s left (> 2.2s reconnect!)
                assert avatar.audio_output._active_clip is not None
                assert (
                    avatar.audio_output._estimated_unplayed_s(avatar.audio_output._active_clip)
                    >= 8.0
                )
                prior_end_at = 1000.0 + 5.0 + 0.2 + 0.5 + 3.0

                release_frame2.set()
                await clock.wait_for_waiter()

                # Simulate 2.2s normal reconnect (now=1002.7, still well before 1008.7)
                clock.set_time(1002.7)
                await _yield_loop()
                assert len(_FakeRoomAudioSource.instances[0].captured_frames) == 0

                server.on_air_gate = None
                reconnect_gate.set()
                await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)
                await _wait_until(
                    lambda: (
                        avatar.audio_output is not None
                        and avatar._controller is not None
                        and (
                            avatar.audio_output._active_clip is None
                            or avatar.audio_output._active_clip.connection_generation
                            == avatar._controller.connection_generation
                        )
                    )
                )
                if avatar.audio_output._active_clip is not None:
                    assert avatar.audio_output._active_clip.expected_on_air_at >= prior_end_at
                await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)

                # Stayed on avatar with zero room audio frames, reopened with when="queue"
                assert len(_FakeRoomAudioSource.instances[0].captured_frames) == 0
                assert _audio_tail(session.output.audio) is avatar.audio_output
                reopen_events = [
                    e for e in server.ws_json_events if e.get("event") == "drive.speech.audio.start"
                ]
                assert len(reopen_events) == 2
                assert reopen_events[1].get("when") == "queue"
                assert len(started_events) == 1
                assert len(finished_events) == 1
                assert finished_events[0].interrupted is False
            else:
                # Long outage with REAL defaults: expected end = 1000 + 5.0 + 0.04 + 0.5 + 3.0 = 1008.54
                reply1 = session.say("reply 1", audio=_reply1_audio())
                await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)
                await server._ws_connections[0].close(code=1011, message=b"long outage")
                await _wait_until(
                    lambda: avatar._controller is not None and not avatar._controller.is_ready
                )
                release_frame2.set()
                await clock.wait_for_waiter()

                # At t=1007.0 (before expected finish 1008.54), must NOT have switched to room audio yet
                clock.set_time(1007.0)
                await _yield_loop()
                assert len(_FakeRoomAudioSource.instances[0].captured_frames) == 0

                # Past expected finish (1008.54), switches remainder to room audio cleanly
                clock.set_time(1009.0)
                await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
                assert len(_FakeRoomAudioSource.instances[0].captured_frames) > 0
                assert len(started_events) == 1
                assert len(finished_events) == 1
                assert finished_events[0].interrupted is False
        finally:
            on_air_gate.set()
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_post_audio_end_disconnect_before_on_air_waits_expected_latency_and_emits_started() -> (
    None
):
    """Post-audio.end WS drop before on_air waits expected_on_air + duration + margin and emits started once."""
    _FakeRoomAudioSource.instances.clear()
    on_air_gate = asyncio.Event()
    reconnect_gate = asyncio.Event()
    server = _MockIcosiaServer(
        on_air_gate=on_air_gate,
        hold_speech_done=True,
        reconnect_gate=reconnect_gate,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    started_events: list[Any] = []
    finished_events: list[Any] = []

    async def _reply1_audio() -> Any:
        yield _pcm_frame(ms=60)

    async def _reply2_audio() -> Any:
        yield _pcm_frame(ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)
            avatar.audio_output.on("playback_started", started_events.append)
            avatar.audio_output.on("playback_finished", finished_events.append)

            reply1 = session.say("reply 1", audio=_reply1_audio())
            await _wait_until(
                lambda: any(
                    e.get("event") == "drive.speech.audio.end" for e in server.ws_json_events
                )
            )

            await server._ws_connections[0].close(code=1011, message=b"drop before on_air")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )
            await clock.wait_for_waiter()

            reply2 = session.say("reply 2", audio=_reply2_audio())
            # At +3.0s (< 5.0s expected_on_air): started must NOT have fired yet
            clock.advance(3.0)
            await _yield_loop()
            assert len(started_events) == 0
            assert len(finished_events) == 0
            assert len(_FakeRoomAudioSource.instances[0].captured_frames) == 0

            # At +5.05s (> 5.0s expected_on_air, < 5.0 + 0.06 + 0.5 = 5.56s end): started fires, still draining
            clock.advance(2.05)
            await _wait_until(lambda: len(started_events) == 1)
            await clock.wait_for_waiter()
            assert len(finished_events) == 0
            assert len(_FakeRoomAudioSource.instances[0].captured_frames) == 0

            # Advance past 5.56s end -> Reply 1 completes cleanly, Reply 2 plays on room audio
            clock.advance(1.0)
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            assert len(started_events) == 1
            assert len(finished_events) == 1
            assert finished_events[0].interrupted is False
            assert finished_events[0].playback_position == pytest.approx(0.06, abs=0.01)

            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            assert len(_FakeRoomAudioSource.instances[0].captured_frames) > 0
        finally:
            on_air_gate.set()
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_disconnect_after_on_air_uses_real_on_air_and_measured_latency() -> None:
    """After command.on_air arrives, drain uses real on_air time and records measured latencies."""
    _FakeRoomAudioSource.instances.clear()
    on_air_gate = asyncio.Event()
    reconnect_gate = asyncio.Event()
    server = _MockIcosiaServer(
        on_air_gate=on_air_gate,
        on_air_latency_s=4.2,
        hold_speech_done=True,
        reconnect_gate=reconnect_gate,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    started_events: list[Any] = []
    finished_events: list[Any] = []

    async def _reply1_audio() -> Any:
        yield _pcm_frame(ms=100)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)
            avatar.audio_output.on("playback_started", started_events.append)
            avatar.audio_output.on("playback_finished", finished_events.append)

            reply1 = session.say("reply 1", audio=_reply1_audio())
            await _wait_until(
                lambda: any(
                    e.get("event") == "drive.speech.audio.end" for e in server.ws_json_events
                )
            )

            # Release command.on_air(latency_s=4.2) at t=1004.2 before disconnecting
            clock.set_time(1004.2)
            on_air_gate.set()
            await _wait_until(lambda: len(started_events) >= 1)
            assert len(started_events) == 1
            assert avatar.audio_output._measured_on_air_latency_s == pytest.approx(4.2)
            assert avatar.audio_output._measured_accepted_latency_s == pytest.approx(4.2)

            # Disconnect right after on_air -> must drain only 0.10+0.50=0.60s (NOT 4.2s!)
            await server._ws_connections[0].close(code=1011, message=b"drop after on_air")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )
            await clock.wait_for_waiter()
            clock.advance(0.40)
            await _yield_loop()
            assert finished_events == []

            clock.advance(0.30)
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            assert len(started_events) == 1
            assert len(finished_events) == 1
            assert finished_events[0].interrupted is False
            assert finished_events[0].playback_position == pytest.approx(0.10, abs=0.01)
        finally:
            on_air_gate.set()
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_offline_interrupt_before_on_air_replays_when_still_within_expected_playout() -> None:
    """Offline interrupt on a short clip before on_air still replays on 2.2s reconnect due to 5s latency."""
    _FakeRoomAudioSource.instances.clear()
    on_air_gate = asyncio.Event()
    reconnect_gate = asyncio.Event()
    reconnected_ev = asyncio.Event()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) >= 2:
            reconnected_ev.set()

    server = _MockIcosiaServer(
        on_air_gate=on_air_gate,
        hold_speech_done=True,
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _short_audio() -> Any:
        # Only 200ms audio: if timed from clip open, 2.2s reconnect would wrongly think it already ended
        yield _pcm_frame(ms=200)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(2000.0)
            clock.install(avatar.audio_output)

            reply1 = session.say("short reply", audio=_short_audio())
            await _wait_until(
                lambda: any(
                    e.get("event") == "drive.speech.audio.end" for e in server.ws_json_events
                )
            )

            clock.set_time(2000.5)
            await server._ws_connections[0].close(code=1011, message=b"drop before on_air")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )

            # User interrupts offline while on_air hasn't arrived yet
            reply1.interrupt()
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)

            # Advance clock by 2.2s (> 0.2s audio duration, but < 5.0 + 0.2 + 0.5 = 5.7s expected end!)
            clock.set_time(2002.7)
            server.on_air_gate = None
            server.hold_speech_done = False
            reconnect_gate.set()
            await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)
            await _wait_until(lambda: _audio_tail(session.output.audio) is avatar.audio_output)

            reply2 = session.say("reply 2", audio=_short_audio())
            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            assert reply2.interrupted is False

            ws1_kinds = [
                entry.split(":")[1]
                for entry in server.ws_connection_logs[1]
                if entry.startswith("TEXT:")
            ]
            assert "intervene.interrupt" in ws1_kinds
            assert "drive.speech.audio.start" in ws1_kinds
            assert ws1_kinds.index("intervene.interrupt") < ws1_kinds.index(
                "drive.speech.audio.start"
            )
        finally:
            on_air_gate.set()
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_offline_wait_is_capped_even_when_on_air_never_arrives() -> None:
    """Offline drain wait is bounded by max_offline_wait_s even if on_air is never received."""
    _FakeRoomAudioSource.instances.clear()
    on_air_gate = asyncio.Event()
    reconnect_gate = asyncio.Event()
    server = _MockIcosiaServer(
        on_air_gate=on_air_gate,
        hold_speech_done=True,
        reconnect_gate=reconnect_gate,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _very_long_audio() -> Any:
        # 10s of audio + 5s default on_air latency + 0.5s margin = 15.5s, must be capped to max_offline_wait_s
        yield _pcm_frame(ms=10_000)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)
            avatar.audio_output._max_offline_wait_s = 6.0

            reply1 = session.say("long reply", audio=_very_long_audio())
            await _wait_until(
                lambda: any(
                    e.get("event") == "drive.speech.audio.end" for e in server.ws_json_events
                )
            )

            await server._ws_connections[0].close(code=1011, message=b"drop with no on_air")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )
            await clock.wait_for_waiter()

            # Past 5.0s expected on_air (waiter 1 finishes, enters remaining drain capped to 1.0s)
            clock.advance(5.0)
            await clock.wait_for_waiter()
            clock.advance(0.5)
            await _yield_loop()
            assert not reply1.done()

            # Hitting the 6.0s cap finishes drain well before the 15.5s raw estimate
            clock.advance(0.6)
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
        finally:
            on_air_gate.set()
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_long_reply_exceeding_base_done_margin_does_not_timeout_prematurely() -> None:
    """Normal long replies compute done timeout from estimated remaining duration + margin, not a fixed 30s."""
    _FakeRoomAudioSource.instances.clear()
    done_gate = asyncio.Event()
    server = _MockIcosiaServer(speech_done_gate=done_gate)
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    finished_events: list[Any] = []

    async def _long_audio() -> Any:
        # 42s audio exceeds the old 30s hardcoded done timeout
        for _ in range(42):
            yield _pcm_frame(ms=1000)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)

            # Verify real defaults cover a 42s reply for both done timeout and offline wait cap
            from livekit.plugins.icosia.avatar import _ActiveClip

            probe_clip = _ActiveClip(
                clip_id="probe",
                clip_opened_at=clock.time(),
                expected_on_air_at=clock.time() + 5.0,
                done_future=None,
                connection_generation=1,
                clip_bytes_sent=int(42.0 * ICOSIA_SAMPLE_RATE * 2),
            )
            done_timeout = avatar.audio_output._done_wait_timeout_s(probe_clip)
            assert done_timeout >= 42.0 + 5.0 + 0.5 + 25.0
            offline_wait = avatar.audio_output._estimated_unplayed_s(probe_clip)
            assert offline_wait >= 42.0 + 5.0 + 0.5 - 0.1
            assert avatar.audio_output._max_offline_wait_s < float("inf")

            avatar.audio_output.on("playback_finished", finished_events.append)

            reply1 = session.say("long reply", audio=_long_audio())
            await _wait_until(
                lambda: any(
                    e.get("event") == "drive.speech.audio.end" for e in server.ws_json_events
                )
            )
            await clock.wait_for_future_waiter()

            # Advance past the old 30s hardcoded timeout (40s elapsed, still well within 42 + 0.5 + 30 = 72.5s)
            clock.advance(40.0)
            await _yield_loop()
            assert finished_events == []

            done_gate.set()
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            assert len(finished_events) == 1
            assert finished_events[0].interrupted is False
            assert finished_events[0].playback_position == pytest.approx(42.0, abs=0.05)
        finally:
            done_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize(
    "done_case,done_override,hold_on_air",
    [
        ("interrupted_flag", {"interrupted": True}, False),
        (
            "code_interrupted_before_on_air",
            {"code": "interrupted", "message": "dropped before it went on air"},
            True,
        ),
        ("success_false", {"success": False, "message": "aborted by server"}, False),
    ],
)
async def test_command_done_with_interrupted_code_or_success_false_finishes_interrupted(
    done_case: str,
    done_override: dict[str, Any],
    hold_on_air: bool,
) -> None:
    """Server command.done carrying interrupted/code/success=false finishes as interrupted=True."""
    _FakeRoomAudioSource.instances.clear()
    on_air_gate = asyncio.Event() if hold_on_air else None
    server = _MockIcosiaServer(
        on_air_gate=on_air_gate,
        done_payload_override=done_override,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    started_events: list[Any] = []
    finished_events: list[Any] = []

    async def _one_frame() -> Any:
        yield _pcm_frame(ms=100)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar.audio_output is not None
            avatar.audio_output.on("playback_started", started_events.append)
            avatar.audio_output.on("playback_finished", finished_events.append)

            reply = session.say(f"case {done_case}", audio=_one_frame())
            await asyncio.wait_for(reply.wait_for_playout(), timeout=5.0)

            assert len(finished_events) == 1
            assert finished_events[0].interrupted is True
            if hold_on_air:
                assert started_events == []
                assert finished_events[0].playback_position == 0.0
        finally:
            if on_air_gate is not None:
                on_air_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize("phase", ["mid_speech", "post_audio_end"])
async def test_reconnect_exhausted_while_avatar_speaking_drains_with_keepalive_then_uses_room_audio(
    phase: str,
) -> None:
    """When reconnects exhaust while avatar is still speaking in room, wait for playout with keepalive before room audio & DELETE."""
    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    on_air_gate = asyncio.Event()
    release_frame2 = asyncio.Event()
    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        on_air_gate=on_air_gate,
        hold_speech_done=True,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    session_errors: list[ErrorEvent] = []
    avatar_errors: list[AvatarError] = []
    session.on("error", session_errors.append)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0.01,
    )
    avatar.on("error", avatar_errors.append)
    finished_events: list[Any] = []

    async def _reply1_audio() -> Any:
        yield _pcm_frame(ms=100)
        if phase == "mid_speech":
            await release_frame2.wait()
            yield _pcm_frame(ms=40)

    async def _reply2_audio() -> Any:
        yield _pcm_frame(ms=40)

    def _keepalive_count() -> int:
        return sum(1 for m, p, _ in server.requests if m == "POST" and p.endswith("/keepalive"))

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            # Keep REAL defaults: 5.0s latency + 0.10s audio + 0.50s margin (+ 3.0s window for mid_speech)
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)
            avatar.audio_output.on("playback_finished", finished_events.append)

            reply1 = session.say("reply 1", audio=_reply1_audio())
            if phase == "mid_speech":
                await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)
            else:
                await _wait_until(
                    lambda: any(
                        e.get("event") == "drive.speech.audio.end" for e in server.ws_json_events
                    )
                )

            # Drop WS and refuse all 3 reconnects while avatar is still in room
            server.reject_ws_handshake = True
            await server._ws_connections[0].close(code=1011, message=b"ws permanently lost")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )
            if phase == "mid_speech":
                release_frame2.set()

            # Error must be emitted IMMEDIATELY (once) once reconnects exhaust
            await _wait_until(lambda: len(session_errors) > 0)
            assert len(avatar_errors) == 1
            assert len(session_errors) == 1
            assert avatar_errors[0].reason == "websocket_disconnected"
            assert avatar_errors[0].recoverable is True

            # Wait until both the audio drain and AvatarSession drain waiter are parked on the fake clock
            await clock.wait_for_waiter(count=2)

            keepalives_at_error = _keepalive_count()
            reply2 = (
                session.say("reply 2", audio=_reply2_audio()) if phase == "post_audio_end" else None
            )

            # Wait event-driven for a keepalive POST while the fake clock holds the drain open
            await _wait_until(lambda: _keepalive_count() > keepalives_at_error)
            assert "sess_1" in server.active_sessions
            assert not any(
                m == "DELETE" and p == "/v1/sessions/sess_1" for m, p, _ in server.requests
            )
            assert len(_FakeRoomAudioSource.instances[0].captured_frames) == 0

            if phase == "mid_speech":
                # Advance to 1006.0 (past 5.6s without window margin, still inside +3.0s = 8.6s window!)
                clock.set_time(1006.0)
                await _yield_loop()
                assert "sess_1" in server.active_sessions
                assert len(_FakeRoomAudioSource.instances[0].captured_frames) == 0

                # Advance past 1008.6 -> frame 2 switches to room audio, Reply 1 finishes cleanly
                clock.set_time(1009.0)
                await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
                assert len(finished_events) == 1
                assert finished_events[0].interrupted is False
            else:
                # post_audio_end: first step reaches expected_on_air (1005.0), second finishes at 1005.6
                clock.set_time(1005.0)
                await clock.wait_for_waiter(count=2)
                assert len(_FakeRoomAudioSource.instances[0].captured_frames) == 0
                clock.set_time(1006.0)
                await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
                assert len(finished_events) == 1
                assert finished_events[0].interrupted is False
                assert reply2 is not None
                await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)

            assert len(_FakeRoomAudioSource.instances[0].captured_frames) > 0

            # Remote ICOSIA session is ended AFTER avatar finished speaking
            await _wait_until(lambda: "sess_1" not in server.active_sessions)
            assert server.active_sessions == {}
            assert any(m == "DELETE" and p == "/v1/sessions/sess_1" for m, p, _ in server.requests)
            assert len(avatar_errors) == 1
            assert len(session_errors) == 1

            # Subsequent reply plays cleanly on room audio
            frames_before = len(_FakeRoomAudioSource.instances[0].captured_frames)
            await session.say("reply next", audio=_reply2_audio())
            assert len(_FakeRoomAudioSource.instances[0].captured_frames) > frames_before
        finally:
            on_air_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize(
    "release_trigger",
    ["interrupt", "participant_left", "avatar_aclose", "session_aclose"],
)
async def test_ws_loss_drain_releases_immediately_on_interrupt_leave_or_close(
    release_trigger: str,
) -> None:
    """Barge-in, participant leave, avatar.aclose, or session.aclose immediately releases WS-loss drain."""
    _FakeRoomAudioSource.instances.clear()
    on_air_gate = asyncio.Event()
    server = _MockIcosiaServer(on_air_gate=on_air_gate, hold_speech_done=True)
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    session_errors: list[ErrorEvent] = []
    avatar_errors: list[AvatarError] = []
    session.on("error", session_errors.append)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    avatar.on("error", avatar_errors.append)

    async def _long_audio() -> Any:
        yield _pcm_frame(ms=5000)

    async def _short_audio() -> Any:
        yield _pcm_frame(ms=40)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)

            reply1 = session.say("long reply", audio=_long_audio())
            await _wait_until(
                lambda: any(
                    e.get("event") == "drive.speech.audio.end" for e in server.ws_json_events
                )
            )

            # Drop WS and exhaust reconnects -> enters drain on fake clock, error emitted immediately
            server.reject_ws_handshake = True
            await server._ws_connections[0].close(code=1011, message=b"ws permanently lost")
            await _wait_until(lambda: len(session_errors) > 0)
            await clock.wait_for_waiter(count=2)
            assert len(session_errors) == 1
            assert "sess_1" in server.active_sessions

            if release_trigger == "interrupt":
                reply1.interrupt()
                await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            elif release_trigger == "participant_left":
                avatar_p = room.remote_participants.pop("icosia-avatar-agent")
                room.emit("participant_disconnected", avatar_p)
                await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            elif release_trigger == "avatar_aclose":
                await asyncio.wait_for(avatar.aclose(), timeout=5.0)
                await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            else:
                await asyncio.wait_for(session.aclose(), timeout=5.0)
                await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)

            await _wait_until(lambda: "sess_1" not in server.active_sessions)
            assert server.active_sessions == {}
            assert any(m == "DELETE" and p == "/v1/sessions/sess_1" for m, p, _ in server.requests)
            # Error must NEVER be emitted more than once
            assert len(avatar_errors) == 1
            assert len(session_errors) == 1

            if release_trigger in ("interrupt", "participant_left"):
                assert isinstance(_audio_tail(session.output.audio), _ParticipantAudioOutput)
                await asyncio.wait_for(
                    session.say("reply after release", audio=_short_audio()), timeout=5.0
                )
                assert len(_FakeRoomAudioSource.instances[0].captured_frames) > 0
        finally:
            on_air_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize("audio_end_delivered", [False, True])
async def test_incomplete_clip_adds_window_margin_only_before_audio_end(
    audio_end_delivered: bool,
) -> None:
    """Clips without audio.end add one ~3s rendering window margin to offline playout end; completed clips do not, and interrupted playback_position is unaffected."""
    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    on_air_gate = asyncio.Event()
    release_frame2 = asyncio.Event()
    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        on_air_gate=on_air_gate,
        on_air_latency_s=4.5,
        hold_speech_done=True,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    started_events: list[Any] = []
    finished_events: list[Any] = []

    async def _reply_audio() -> Any:
        yield _pcm_frame(ms=4000)
        if not audio_end_delivered:
            await release_frame2.wait()
            yield _pcm_frame(ms=40)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)
            avatar.audio_output.on("playback_started", started_events.append)
            avatar.audio_output.on("playback_finished", finished_events.append)

            reply1 = session.say("four second clip", audio=_reply_audio())
            if audio_end_delivered:
                await _wait_until(
                    lambda: any(
                        e.get("event") == "drive.speech.audio.end" for e in server.ws_json_events
                    )
                )
            else:
                await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)

            # Receive command.on_air at t=1005.0
            clock.set_time(1005.0)
            on_air_gate.set()
            await _wait_until(lambda: len(started_events) >= 1)
            assert avatar.audio_output._active_clip is not None

            # At t=1006.0 (1.0s after on_air):
            # - audio_end_delivered=False -> end = 1005 + 4.0 + 0.5 + 3.0 = 1012.5 -> unplayed = 6.5s
            # - audio_end_delivered=True  -> end = 1005 + 4.0 + 0.5       = 1009.5 -> unplayed = 3.5s
            clock.set_time(1006.0)
            unplayed = avatar.audio_output._estimated_unplayed_s(avatar.audio_output._active_clip)
            if audio_end_delivered:
                assert unplayed == pytest.approx(3.5, abs=0.05)
            else:
                assert unplayed == pytest.approx(6.5, abs=0.05)

            # Interrupted playback_position must NEVER include the window margin (always 1.0s)
            reply1.interrupt()
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            assert len(finished_events) == 1
            assert finished_events[0].interrupted is True
            assert finished_events[0].playback_position == pytest.approx(1.0, abs=0.05)
        finally:
            on_air_gate.set()
            release_frame2.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_incomplete_clip_offline_interrupt_validity_includes_window_margin() -> None:
    """Offline interrupt on a clip without audio.end still replays during the extra 3s window margin."""
    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    on_air_gate = asyncio.Event()
    reconnect_gate = asyncio.Event()
    reconnected_ev = asyncio.Event()
    release_frame2 = asyncio.Event()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) >= 2:
            reconnected_ev.set()

    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        on_air_gate=on_air_gate,
        on_air_latency_s=4.5,
        hold_speech_done=True,
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    started_events: list[Any] = []

    async def _reply1_audio() -> Any:
        yield _pcm_frame(ms=4000)
        await release_frame2.wait()
        yield _pcm_frame(ms=40)

    async def _reply2_audio() -> Any:
        yield _pcm_frame(ms=40)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)
            avatar.audio_output.on("playback_started", started_events.append)

            reply1 = session.say("incomplete clip", audio=_reply1_audio())
            await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)

            clock.set_time(1005.0)
            on_air_gate.set()
            await _wait_until(lambda: len(started_events) >= 1)

            # Drop WS before audio.end, then user interrupts at t=1006.0
            clock.set_time(1006.0)
            await server._ws_connections[0].close(code=1011, message=b"drop before audio.end")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )

            reply1.interrupt()
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)

            # Reconnect at t=1011.0: past (1005 + 4.0 + 0.5 = 1009.5) but still within +3s window (1012.5)!
            clock.set_time(1011.0)
            server.on_air_gate = None
            server.hold_speech_done = False
            reconnect_gate.set()
            await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)
            await _wait_until(lambda: _audio_tail(session.output.audio) is avatar.audio_output)

            reply2 = session.say("reply 2", audio=_reply2_audio())
            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            assert reply2.interrupted is False

            ws1_kinds = [
                entry.split(":")[1]
                for entry in server.ws_connection_logs[1]
                if entry.startswith("TEXT:")
            ]
            assert "intervene.interrupt" in ws1_kinds
            assert ws1_kinds.index("intervene.interrupt") < ws1_kinds.index(
                "drive.speech.audio.start"
            )
        finally:
            on_air_gate.set()
            release_frame2.set()
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_expected_on_air_uses_local_open_to_on_air_and_rolling_max_and_accepted_time() -> (
    None
):
    """Expected on_air uses local open-to-on_air rolling max before accepted, and accepted_at + rolling max latency_s after accepted."""
    _FakeRoomAudioSource.instances.clear()
    accepted_gate = asyncio.Event()
    on_air_gate = asyncio.Event()
    done_gate = asyncio.Event()
    server = _MockIcosiaServer(
        accepted_gate=accepted_gate,
        on_air_gate=on_air_gate,
        on_air_latencies=[4.3, 3.8],
        speech_done_gate=done_gate,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    started_events: list[Any] = []

    async def _one_frame() -> Any:
        yield _pcm_frame(ms=100)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)
            avatar.audio_output.on("playback_started", started_events.append)

            # Before any measurement: default is 5.0s
            assert avatar.audio_output._expected_on_air_latency_s() == pytest.approx(5.0)

            # Clip 1: opened at 1000.0, accepted at 1001.2 (+1.2s), on_air(latency_s=4.3) at 1005.5
            # Local open-to-on_air = 5.5s (higher than server's accepted-to-on_air 4.3s)
            reply1 = session.say("clip 1", audio=_one_frame())
            await _wait_until(
                lambda: (
                    avatar.audio_output is not None and avatar.audio_output._active_clip is not None
                )
            )
            assert avatar.audio_output._active_clip is not None
            assert avatar.audio_output._active_clip.expected_on_air_at == pytest.approx(1005.0)

            clock.set_time(1001.2)
            accepted_gate.set()
            await _wait_until(
                lambda: (
                    avatar.audio_output is not None
                    and avatar.audio_output._active_clip is not None
                    and avatar.audio_output._active_clip.accepted_at is not None
                )
            )

            clock.set_time(1005.5)
            on_air_gate.set()
            await _wait_until(lambda: len(started_events) >= 1)
            done_gate.set()
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)

            # Clip 2: faster clip, opened at 1010.0, accepted at 1010.5, on_air(latency_s=3.8) at 1014.3
            # Local open-to-on_air = 4.3s; rolling max must remain 5.5s (not drop to 4.3s or 3.8s!)
            accepted_gate = asyncio.Event()
            on_air_gate = asyncio.Event()
            done_gate = asyncio.Event()
            server.accepted_gate = accepted_gate
            server.on_air_gate = on_air_gate
            server.speech_done_gate = done_gate

            clock.set_time(1010.0)
            reply2 = session.say("clip 2", audio=_one_frame())
            await _wait_until(
                lambda: (
                    avatar.audio_output is not None and avatar.audio_output._active_clip is not None
                )
            )
            assert avatar.audio_output._active_clip is not None
            assert avatar.audio_output._active_clip.expected_on_air_at == pytest.approx(1015.5)

            clock.set_time(1010.5)
            accepted_gate.set()
            await _wait_until(
                lambda: (
                    avatar.audio_output is not None
                    and avatar.audio_output._active_clip is not None
                    and avatar.audio_output._active_clip.accepted_at is not None
                )
            )
            clock.set_time(1014.3)
            on_air_gate.set()
            await _wait_until(lambda: len(started_events) >= 2)
            done_gate.set()
            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)

            # Clip 3: opened at 1020.0 -> before accepted, expected_on_air uses rolling max 5.5s (1025.5)
            accepted_gate = asyncio.Event()
            on_air_gate = asyncio.Event()
            done_gate = asyncio.Event()
            server.accepted_gate = accepted_gate
            server.on_air_gate = on_air_gate
            server.speech_done_gate = done_gate

            clock.set_time(1020.0)
            reply3 = session.say("clip 3", audio=_one_frame())
            await _wait_until(
                lambda: (
                    avatar.audio_output is not None and avatar.audio_output._active_clip is not None
                )
            )
            clip3 = avatar.audio_output._active_clip
            assert clip3 is not None
            assert avatar.audio_output._effective_on_air_at(clip3) == pytest.approx(1025.5)

            # Once command.accepted arrives late at 1021.5 (+1.5s), expected_on_air uses
            # accepted_at + max_recent_latency_s = 1021.5 + 4.3 = 1025.8
            clock.set_time(1021.5)
            accepted_gate.set()
            await _wait_until(lambda: clip3.accepted_at is not None)
            assert avatar.audio_output._effective_on_air_at(clip3) == pytest.approx(1025.8)

            on_air_gate.set()
            done_gate.set()
            await asyncio.wait_for(reply3.wait_for_playout(), timeout=5.0)
        finally:
            accepted_gate.set()
            on_air_gate.set()
            done_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_mid_speech_disconnect_after_slow_accepted_uses_accepted_plus_latency_s() -> None:
    """When WS drops after a slow command.accepted but before on_air, drain waits until accepted_at + max latency_s."""
    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    accepted_gate = asyncio.Event()
    on_air_gate = asyncio.Event()
    done_gate = asyncio.Event()
    reconnect_gate = asyncio.Event()
    release_frame2 = asyncio.Event()
    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        accepted_gate=accepted_gate,
        on_air_gate=on_air_gate,
        on_air_latencies=[4.3],
        speech_done_gate=done_gate,
        reconnect_gate=reconnect_gate,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    started_events: list[Any] = []

    async def _clip1_audio() -> Any:
        yield _pcm_frame(ms=100)

    async def _clip2_audio() -> Any:
        yield _pcm_frame(ms=1000)
        await release_frame2.wait()
        yield _pcm_frame(ms=40)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)
            avatar.audio_output.on("playback_started", started_events.append)

            # Clip 1 establishes measured open->on_air = 5.3s, accepted->on_air = 4.3s
            reply1 = session.say("warmup", audio=_clip1_audio())
            await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)
            clock.set_time(1001.0)
            accepted_gate.set()
            await _wait_until(
                lambda: (
                    avatar.audio_output is not None
                    and avatar.audio_output._active_clip is not None
                    and avatar.audio_output._active_clip.accepted_at is not None
                )
            )
            clock.set_time(1005.3)
            on_air_gate.set()
            await _wait_until(lambda: len(started_events) >= 1)
            done_gate.set()
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)

            # Clip 2: opened at 1020.0, slow accepted at 1021.5 (+1.5s), WS drops before on_air
            first_chunk_ev.clear()
            accepted_gate = asyncio.Event()
            on_air_gate = asyncio.Event()
            done_gate = asyncio.Event()
            server.accepted_gate = accepted_gate
            server.on_air_gate = on_air_gate
            server.speech_done_gate = done_gate

            clock.set_time(1020.0)
            reply2 = session.say("slow accept clip", audio=_clip2_audio())
            await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)

            clock.set_time(1021.5)
            accepted_gate.set()
            await _wait_until(
                lambda: (
                    avatar.audio_output is not None
                    and avatar.audio_output._active_clip is not None
                    and avatar.audio_output._active_clip.accepted_at is not None
                )
            )

            clip2 = avatar.audio_output._active_clip
            assert clip2 is not None
            # Expected end = (1021.5 + 4.3) + 1.0 audio + 0.5 margin + 3.0 window = 1030.3
            # Remaining from 1021.5 = 8.8s (NOT 1020.0 + 4.3 + 4.5 - 1021.5 = 7.3s!)
            assert avatar.audio_output._estimated_unplayed_s(clip2) == pytest.approx(8.8, abs=0.05)

            # Drop WS mid-speech and release frame 2; must NOT switch at old opened+4.3 end (1028.8)
            await server._ws_connections[0].close(code=1011, message=b"drop after slow accepted")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )
            release_frame2.set()
            await clock.wait_for_waiter()

            clock.set_time(1029.5)
            await _yield_loop()
            assert len(_FakeRoomAudioSource.instances[0].captured_frames) == 0

            # Only after 1030.3 does the remainder switch cleanly to room audio
            clock.set_time(1030.5)
            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            assert len(_FakeRoomAudioSource.instances[0].captured_frames) > 0
        finally:
            accepted_gate.set()
            on_air_gate.set()
            done_gate.set()
            release_frame2.set()
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize(
    "room_options_mode", ["omitted", "empty_room_options", "audio_output_true"]
)
@pytest.mark.parametrize("disconnect_phase", ["idle", "mid_speech"])
async def test_avatar_first_default_room_options_falls_back_to_room_audio(
    room_options_mode: str,
    disconnect_phase: str,
) -> None:
    """Avatar-first sessions with default/omitted/True room_options fall back to room audio on idle and mid-speech disconnects."""
    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    reconnect_gate = asyncio.Event()
    release_frame2 = asyncio.Event()
    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        reconnect_gate=reconnect_gate,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, published_names, _ = _make_publishable_room()

    session = AgentSession[Any]()
    session_errors: list[ErrorEvent] = []
    session.on("error", session_errors.append)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _one_frame() -> Any:
        yield _pcm_frame(ms=20)

    async def _mid_speech_audio() -> Any:
        yield _pcm_frame(ms=20)
        await release_frame2.wait()
        yield _pcm_frame(ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)

            if room_options_mode == "omitted":
                await session.start(Agent(instructions="test"), room=cast(rtc.Room, room))
            elif room_options_mode == "empty_room_options":
                await session.start(
                    Agent(instructions="test"),
                    room=cast(rtc.Room, room),
                    room_options=RoomOptions(),
                )
            else:
                await session.start(
                    Agent(instructions="test"),
                    room=cast(rtc.Room, room),
                    room_options=RoomOptions(audio_input=False, audio_output=True),
                )

            # Room audio track must NOT be published while avatar is healthy
            assert published_names == []

            if disconnect_phase == "idle":
                await session.say("reply 1", audio=_one_frame())
                assert len(server.ws_audio_by_clip) == 1
                assert published_names == []

                await server._ws_connections[0].close(code=1011, message=b"idle drop")
                await _wait_until(
                    lambda: isinstance(_audio_tail(session.output.audio), _ParticipantAudioOutput)
                )
                tail = _audio_tail(session.output.audio)
                assert isinstance(tail, _ParticipantAudioOutput)
                await asyncio.wait_for(tail.subscribed, timeout=5.0)
                assert published_names == ["roomio_audio"]

                reply2 = session.say("reply 2", audio=_one_frame())
                await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
                assert reply2.interrupted is False
                assert len(_FakeRoomAudioSource.instances) == 1
                assert len(_FakeRoomAudioSource.instances[0].captured_frames) > 0
                assert session_errors == []
            else:
                reply1 = session.say("reply 1", audio=_mid_speech_audio())
                await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)

                await server._ws_connections[0].close(code=1011, message=b"mid-speech drop")
                await _wait_until(
                    lambda: avatar._controller is not None and not avatar._controller.is_ready
                )
                release_frame2.set()
                await clock.wait_for_waiter()

                # Advance past expected avatar playout + incomplete window margin -> switches to room audio
                clock.advance(10.0)
                await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
                assert reply1.interrupted is False
                assert published_names == ["roomio_audio"]
                assert len(_FakeRoomAudioSource.instances) == 1
                source = _FakeRoomAudioSource.instances[0]
                assert len(source.captured_frames) > 0
                assert isinstance(_audio_tail(session.output.audio), _ParticipantAudioOutput)

                frames_before = len(source.captured_frames)
                reply2 = session.say("reply 2", audio=_one_frame())
                await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
                assert reply2.interrupted is False
                assert len(source.captured_frames) > frames_before
                assert session_errors == []
        finally:
            release_frame2.set()
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize(
    "text_output,has_remaining_frames",
    [(True, False), (True, True), (False, False)],
)
async def test_reconnect_unblocks_reply_waiting_for_unsubscribed_fallback_track(
    text_output: bool,
    has_remaining_frames: bool,
) -> None:
    """When WS reconnects while a reply is waiting on an unsubscribed fallback track, speech is not blocked."""
    _FakeRoomAudioSource.instances.clear()
    reconnect_gate = asyncio.Event()
    reconnected_ev = asyncio.Event()
    never_subscribed = asyncio.Event()
    publish_started = asyncio.Event()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) >= 2:
            reconnected_ev.set()

    server = _MockIcosiaServer(
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, published_names, _ = _make_publishable_room()

    unsub_pub = SimpleNamespace(
        sid="TR_room_audio_unsub",
        kind=rtc.TrackKind.KIND_AUDIO,
        source=rtc.TrackSource.SOURCE_MICROPHONE,
        wait_for_subscription=never_subscribed.wait,
    )

    async def _publish_unsubscribed(track: Any, _opts: Any = None) -> Any:
        published_names.append(getattr(track, "name", "roomio_audio"))
        publish_started.set()
        return unsub_pub

    room.local_participant.publish_track = AsyncMock(side_effect=_publish_unsubscribed)  # type: ignore[attr-defined]

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _one_frame() -> Any:
        yield _pcm_frame(ms=20)

    async def _reply2_audio() -> Any:
        yield _pcm_frame(ms=20)
        if has_remaining_frames:
            yield _pcm_frame(ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005

            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, text_output=text_output),
            )

            # Reply 1 on healthy avatar
            await session.say("reply 1", audio=_one_frame())
            assert len(server.ws_audio_by_clip) == 1

            # Drop WS while idle -> switches tail to lazy fallback room audio (no subscriber!)
            await server._ws_connections[0].close(code=1011, message=b"idle drop")
            await _wait_until(
                lambda: isinstance(_audio_tail(session.output.audio), _ParticipantAudioOutput)
            )
            fallback_tail = _audio_tail(session.output.audio)
            assert isinstance(fallback_tail, _ParticipantAudioOutput)
            await asyncio.wait_for(publish_started.wait(), timeout=5.0)

            # Start Reply 2 while fallback track has NO subscriber -> capture waits on _subscribed_fut
            finished_events: list[Any] = []
            assert session.output.audio is not None
            session.output.audio.on("playback_finished", finished_events.append)
            reply2 = session.say("reply 2", audio=_reply2_audio())
            await _yield_loop(turns=10)
            assert not reply2.done()

            # Avatar reconnects -> must wake Reply 2 and NOT block Reply 3
            reconnect_gate.set()
            await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)
            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            assert _audio_tail(session.output.audio) is avatar.audio_output
            assert fallback_tail._pending_playback_count == 0

            clips_before_reply3 = len(server.ws_audio_by_clip)
            if text_output and has_remaining_frames:
                # Through _AudioSinkProxy, remaining frame went to the reconnected avatar
                assert clips_before_reply3 == 2
                assert len(finished_events) == 1
                assert finished_events[0].interrupted is False
            else:
                # No remaining frames after swap -> finished as interrupted without hanging
                assert clips_before_reply3 == 1
                assert len(finished_events) == 1
                assert finished_events[0].interrupted is True

            # Reply 3 must play cleanly on the reconnected avatar
            reply3 = session.say("reply 3", audio=_one_frame())
            await asyncio.wait_for(reply3.wait_for_playout(), timeout=5.0)
            assert reply3.interrupted is False
            assert len(server.ws_audio_by_clip) == clips_before_reply3 + 1
        finally:
            reconnect_gate.set()
            never_subscribed.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize("stop_mode", ["interrupt", "avatar_aclose", "session_aclose"])
async def test_unsubscribed_fallback_reply_unblocks_on_interrupt_or_close(
    stop_mode: str,
) -> None:
    """A reply waiting on an unsubscribed fallback track unblocks immediately on interrupt or close."""
    _FakeRoomAudioSource.instances.clear()
    reconnect_gate = asyncio.Event()
    never_subscribed = asyncio.Event()
    publish_started = asyncio.Event()
    server = _MockIcosiaServer(reconnect_gate=reconnect_gate)
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    unsub_pub = SimpleNamespace(
        sid="TR_room_audio_unsub_2",
        kind=rtc.TrackKind.KIND_AUDIO,
        source=rtc.TrackSource.SOURCE_MICROPHONE,
        wait_for_subscription=never_subscribed.wait,
    )

    async def _publish_unsubscribed(_track: Any, _opts: Any = None) -> Any:
        publish_started.set()
        return unsub_pub

    room.local_participant.publish_track = AsyncMock(side_effect=_publish_unsubscribed)  # type: ignore[attr-defined]

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _one_frame() -> Any:
        yield _pcm_frame(ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005

            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False),
            )

            await server._ws_connections[0].close(code=1011, message=b"idle drop")
            await _wait_until(
                lambda: isinstance(_audio_tail(session.output.audio), _ParticipantAudioOutput)
            )
            await asyncio.wait_for(publish_started.wait(), timeout=5.0)

            reply = session.say("blocked reply", audio=_one_frame())
            await _yield_loop(turns=10)
            assert not reply.done()

            if stop_mode == "interrupt":
                reply.interrupt()
                await asyncio.wait_for(reply.wait_for_playout(), timeout=5.0)
                assert reply.interrupted is True
            elif stop_mode == "avatar_aclose":
                await asyncio.wait_for(avatar.aclose(), timeout=5.0)
                reply.interrupt()
                await asyncio.wait_for(reply.wait_for_playout(), timeout=5.0)
                assert reply.interrupted is True
            else:
                await asyncio.wait_for(session.aclose(), timeout=5.0)
                await asyncio.wait_for(reply.wait_for_playout(), timeout=5.0)
                assert reply.interrupted is True
        finally:
            reconnect_gate.set()
            never_subscribed.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_startup_timeout_does_not_evict_preexisting_avatar_while_cleaning_base_state() -> (
    None
):
    """Failed startup when a pre-existing avatar holds the identity must not evict it, while still cleaning base listeners/tasks."""
    _FakeRoomAudioSource.instances.clear()
    server = _MockIcosiaServer(auto_join_avatar=False)
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    # Pre-existing avatar already holds the configured identity in the room
    existing_avatar = _make_avatar_participant(sid="PA_existing_owner", with_video_track=True)
    room.remote_participants[existing_avatar.identity] = existing_avatar

    remove_participant = AsyncMock()
    fake_job_ctx = SimpleNamespace(
        token_claims=lambda: SimpleNamespace(identity="voice-agent-1"),
        create_participant_token=AsyncMock(
            return_value=(
                lk_api.AccessToken(lk_key, lk_secret)
                .with_kind("agent")
                .with_identity("icosia-avatar-agent")
                .with_grants(lk_api.VideoGrants(room_join=True, room=room.name))
                .to_jwt()
            )
        ),
        add_shutdown_callback=lambda _cb: None,
        api=SimpleNamespace(room=SimpleNamespace(remove_participant=remove_participant)),
    )

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
        join_timeout_s=0.05,
    )

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
        patch("livekit.plugins.icosia.avatar.get_job_context", return_value=fake_job_ctx),
        patch("livekit.agents.voice.avatar._types.get_job_context", return_value=fake_job_ctx),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False),
            )
            with pytest.raises(IcosiaError, match="did not join"):
                await asyncio.wait_for(
                    avatar.start(
                        session,
                        cast(rtc.Room, room),
                        livekit_url="wss://example.livekit.cloud",
                        livekit_api_key=lk_key,
                        livekit_api_secret=lk_secret,
                    ),
                    timeout=5.0,
                )

            # Pre-existing avatar participant must NOT have been evicted!
            remove_participant.assert_not_awaited()
            # Base listener & task cleanup MUST still have run
            assert avatar._agent_session is None
            assert avatar._room is None
            assert avatar._wait_avatar_join_task is None
            assert avatar._on_connection_state_changed not in room.handlers.get(
                "connection_state_changed", []
            )
            # Remote ICOSIA session was still cleaned up
            assert server.active_sessions == {}
            assert any(m == "DELETE" and p == "/v1/sessions/sess_1" for m, p, _ in server.requests)
        finally:
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_aclose_evicts_owned_avatar_but_not_replacement_avatar() -> None:
    """aclose() evicts a participant confirmed to belong to this session, but not a newer replacement."""
    _FakeRoomAudioSource.instances.clear()
    server = _MockIcosiaServer(auto_join_avatar=True)
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    remove_participant = AsyncMock()
    fake_job_ctx = SimpleNamespace(
        token_claims=lambda: SimpleNamespace(identity="voice-agent-1"),
        create_participant_token=AsyncMock(
            return_value=(
                lk_api.AccessToken(lk_key, lk_secret)
                .with_kind("agent")
                .with_identity("icosia-avatar-agent")
                .with_grants(lk_api.VideoGrants(room_join=True, room=room.name))
                .to_jwt()
            )
        ),
        add_shutdown_callback=lambda _cb: None,
        api=SimpleNamespace(room=SimpleNamespace(remove_participant=remove_participant)),
    )

    session = AgentSession[Any]()
    avatar1 = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    avatar2 = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
        patch("livekit.plugins.icosia.avatar.get_job_context", return_value=fake_job_ctx),
        patch("livekit.agents.voice.avatar._types.get_job_context", return_value=fake_job_ctx),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False),
            )
            # Case 1: avatar1 joins and still owns the identity -> aclose() DOES evict it
            await avatar1.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            await avatar1.aclose()
            assert remove_participant.await_count == 1

            # Case 2: avatar2 joins, then a newer participant takes the identity -> aclose() does NOT evict newer
            room.remote_participants.pop("icosia-avatar-agent", None)
            await avatar2.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            replacement = _make_avatar_participant(
                sid="PA_replacement_newer", with_video_track=True
            )
            room.remote_participants[replacement.identity] = replacement

            await avatar2.aclose()
            assert remove_participant.await_count == 1
        finally:
            await avatar1.aclose()
            await avatar2.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize("disconnect_phase", ["idle", "mid_speech"])
@pytest.mark.parametrize("output_sample_rate", [24000, 48000])
async def test_stereo_room_fallback_preserves_mono_reply_duration(
    disconnect_phase: str,
    output_sample_rate: int,
) -> None:
    """Mono speech forwarded through a stereo room fallback keeps its full duration instead of playing 2x fast."""
    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    reconnect_gate = asyncio.Event()
    release_frame2 = asyncio.Event()
    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        reconnect_gate=reconnect_gate,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _mono_400ms() -> Any:
        for _ in range(20):
            yield _pcm_frame(sample_rate=24_000, num_channels=1, ms=20)

    async def _mid_speech_mono() -> Any:
        yield _pcm_frame(sample_rate=24_000, num_channels=1, ms=40)
        await release_frame2.wait()
        for _ in range(20):
            yield _pcm_frame(sample_rate=24_000, num_channels=1, ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)

            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(
                    audio_input=False,
                    audio_output=AudioOutputOptions(
                        sample_rate=output_sample_rate,
                        num_channels=2,
                    ),
                ),
            )

            if disconnect_phase == "idle":
                await server._ws_connections[0].close(code=1011, message=b"idle drop")
                await _wait_until(
                    lambda: isinstance(_audio_tail(session.output.audio), _ParticipantAudioOutput)
                )
                reply = session.say("stereo fallback reply", audio=_mono_400ms())
                await asyncio.wait_for(reply.wait_for_playout(), timeout=5.0)
                assert reply.interrupted is False
            else:
                reply = session.say("mid speech stereo fallback", audio=_mid_speech_mono())
                await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)
                await server._ws_connections[0].close(code=1011, message=b"mid-speech drop")
                await _wait_until(
                    lambda: avatar._controller is not None and not avatar._controller.is_ready
                )
                release_frame2.set()
                await clock.wait_for_waiter()
                clock.advance(10.0)
                await asyncio.wait_for(reply.wait_for_playout(), timeout=5.0)
                assert reply.interrupted is False

            assert len(_FakeRoomAudioSource.instances) == 1
            source = _FakeRoomAudioSource.instances[0]
            assert len(source.captured_frames) > 0
            assert all(f.num_channels == 2 for f in source.captured_frames)
            assert all(f.sample_rate == output_sample_rate for f in source.captured_frames)
            rendered_duration = sum(f.duration for f in source.captured_frames)
            assert rendered_duration == pytest.approx(0.40, abs=0.04)
        finally:
            release_frame2.set()
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_mid_speech_interrupt_while_waiting_for_fallback_subscriber_recovers_to_avatar_on_reconnect() -> (
    None
):
    """Interrupting during mid-speech fallback's first subscriber wait must not leak pending playback or block avatar recovery."""
    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    reconnect_gate = asyncio.Event()
    reconnected_ev = asyncio.Event()
    release_frame2 = asyncio.Event()
    never_subscribed = asyncio.Event()
    publish_started = asyncio.Event()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) >= 2:
            reconnected_ev.set()

    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    unsub_pub = SimpleNamespace(
        sid="TR_room_audio_unsub_mid",
        kind=rtc.TrackKind.KIND_AUDIO,
        source=rtc.TrackSource.SOURCE_MICROPHONE,
        wait_for_subscription=never_subscribed.wait,
    )

    async def _publish_unsubscribed(_track: Any, _opts: Any = None) -> Any:
        publish_started.set()
        return unsub_pub

    room.local_participant.publish_track = AsyncMock(side_effect=_publish_unsubscribed)  # type: ignore[attr-defined]

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _reply1_audio() -> Any:
        yield _pcm_frame(sample_rate=24_000, num_channels=1, ms=20)
        await release_frame2.wait()
        yield _pcm_frame(sample_rate=24_000, num_channels=1, ms=20)

    async def _one_frame() -> Any:
        yield _pcm_frame(sample_rate=24_000, num_channels=1, ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)

            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False),
            )

            # Reply 1 starts on avatar, WS drops mid-speech, grace expires -> frame 2 delegates to fallback
            reply1 = session.say("reply 1", audio=_reply1_audio())
            await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)

            await server._ws_connections[0].close(code=1011, message=b"mid-speech drop")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )
            release_frame2.set()
            await clock.wait_for_waiter()
            clock.advance(10.0)

            # Fallback track starts publishing and frame 2 blocks waiting for subscriber
            await asyncio.wait_for(publish_started.wait(), timeout=5.0)
            await _yield_loop(turns=10)
            assert not reply1.done()

            # User interrupts while frame 2 is blocked on the unsubscribed fallback track
            reply1.interrupt()
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            assert reply1.interrupted is True

            # Fallback room audio is attached while offline, and MUST have 0 leaked pending segments
            fallback_tail = _audio_tail(session.output.audio)
            assert isinstance(fallback_tail, _ParticipantAudioOutput)
            await _yield_loop()
            assert fallback_tail._pending_playback_count == 0

            # Avatar reconnects -> must immediately switch back to avatar (not wait forever on room audio)
            reconnect_gate.set()
            await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)
            await _wait_until(lambda: _audio_tail(session.output.audio) is avatar.audio_output)

            # Next reply must play on the reconnected avatar (not hang on unsubscribed room track!)
            clips_before = len(server.ws_audio_by_clip)
            reply2 = session.say("reply 2 on avatar", audio=_one_frame())
            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            assert reply2.interrupted is False
            assert len(server.ws_audio_by_clip) == clips_before + 1
        finally:
            release_frame2.set()
            reconnect_gate.set()
            never_subscribed.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize("reconnect_before_cleanup", [False, True])
async def test_mid_speech_interrupt_with_async_source_cleanup_completes_next_avatar_reply_after_reconnect(
    reconnect_before_cleanup: bool,
) -> None:
    """Interrupting while fallback waits for subscriber and audio source awaits cleanup must not hang the next avatar reply."""
    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    reconnect_gate = asyncio.Event()
    reconnected_ev = asyncio.Event()
    release_frame2 = asyncio.Event()
    never_subscribed = asyncio.Event()
    publish_started = asyncio.Event()
    source_cleanup_started = asyncio.Event()
    source_cleanup_gate = asyncio.Event()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) >= 2:
            reconnected_ev.set()

    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    unsub_pub = SimpleNamespace(
        sid="TR_room_audio_unsub_async_cleanup",
        kind=rtc.TrackKind.KIND_AUDIO,
        source=rtc.TrackSource.SOURCE_MICROPHONE,
        wait_for_subscription=never_subscribed.wait,
    )

    async def _publish_unsubscribed(_track: Any, _opts: Any = None) -> Any:
        publish_started.set()
        return unsub_pub

    room.local_participant.publish_track = AsyncMock(side_effect=_publish_unsubscribed)  # type: ignore[attr-defined]

    session = AgentSession[Any]()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _reply1_audio() -> Any:
        try:
            yield _pcm_frame(sample_rate=24_000, num_channels=1, ms=20)
            await release_frame2.wait()
            yield _pcm_frame(sample_rate=24_000, num_channels=1, ms=20)
        finally:
            source_cleanup_started.set()
            await source_cleanup_gate.wait()

    async def _one_frame() -> Any:
        yield _pcm_frame(sample_rate=24_000, num_channels=1, ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)

            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False),
            )

            reply1 = session.say("reply 1", audio=_reply1_audio())
            await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)

            await server._ws_connections[0].close(code=1011, message=b"mid-speech drop")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )
            release_frame2.set()
            await clock.wait_for_waiter()
            clock.advance(10.0)

            await asyncio.wait_for(publish_started.wait(), timeout=5.0)
            await _yield_loop(turns=10)
            assert not reply1.done()

            # Interrupt reply 1; audio forwarding suspends inside _reply1_audio's async finally
            reply1.interrupt()
            await asyncio.wait_for(source_cleanup_started.wait(), timeout=5.0)

            if reconnect_before_cleanup:
                # Reconnect while source cleanup is still suspended so avatar output stays attached
                reconnect_gate.set()
                await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)

            # Let fallback's scheduled _settle_unplayed_segments finish the clip BEFORE flush() runs
            await _yield_loop(turns=5)
            assert avatar.audio_output._active_clip is None

            # Finish source cleanup so forwarding calls flush() and clear_buffer()
            source_cleanup_gate.set()
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            assert reply1.interrupted is True

            if not reconnect_before_cleanup:
                reconnect_gate.set()
                await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)

            await _wait_until(lambda: _audio_tail(session.output.audio) is avatar.audio_output)

            # Next avatar reply must register a new capture segment and complete cleanly
            clips_before = len(server.ws_audio_by_clip)
            reply2 = session.say("reply 2 after async cleanup", audio=_one_frame())
            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            assert reply2.interrupted is False
            assert len(server.ws_audio_by_clip) == clips_before + 1
            assert avatar.audio_output.captured_playout_segments == 2
        finally:
            source_cleanup_gate.set()
            release_frame2.set()
            reconnect_gate.set()
            never_subscribed.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_remaining_frames_after_early_clip_completion_before_flush_are_discarded() -> None:
    """Frames arriving after a clip completes before flush() must be dropped instead of starting a new utterance."""
    from livekit.plugins.icosia import IcosiaAudioOutput

    first_chunk_ev = asyncio.Event()
    reconnect_gate = asyncio.Event()
    reconnected_ev = asyncio.Event()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) >= 2:
            reconnected_ev.set()

    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()

    class _AbortingFallbackSink(AudioOutput):
        def __init__(self) -> None:
            super().__init__(
                label="aborting_fallback",
                capabilities=AudioOutputCapabilities(pause=False),
                sample_rate=24_000,
            )

        async def capture_frame(self, frame: rtc.AudioFrame) -> None:
            await super().capture_frame(frame)
            super().flush()
            self.on_playback_finished(playback_position=0.0, interrupted=True)

        def flush(self) -> None:
            super().flush()

        def clear_buffer(self) -> None:
            pass

    fallback_sink = _AbortingFallbackSink()
    client = IcosiaAPIClient(api_key=server.expected_api_key, base_url=base_url)
    controller = IcosiaRealtimeController(client, "sess_1", reconnect_base_delay_s=0.005)
    audio_out = IcosiaAudioOutput(
        controller,
        has_fallback_audio=lambda: True,
        on_request_fallback=lambda: fallback_sink,
    )
    clock = _FakeClock(1000.0)
    clock.install(audio_out)
    finished_events: list[Any] = []
    audio_out.on("playback_finished", finished_events.append)

    try:
        await controller.connect()
        await controller.start_avatar(avatar_id="av_ico_01")

        # Frame 1 opens clip 1 on avatar
        await audio_out.capture_frame(_pcm_frame(ms=20))
        await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)
        assert len(server.ws_audio_by_clip) == 1
        assert audio_out.captured_playout_segments == 1

        # Drop control WS mid-speech; frame 2 hands off to fallback which finishes BEFORE flush()
        await server._ws_connections[0].close(code=1011, message=b"drop")
        await _wait_until(lambda: not controller.is_ready)

        frame2_task = asyncio.create_task(audio_out.capture_frame(_pcm_frame(ms=20)))
        await clock.wait_for_waiter()
        clock.advance(10.0)
        await asyncio.wait_for(frame2_task, timeout=5.0)
        assert len(finished_events) == 1
        assert finished_events[0].interrupted is True
        assert audio_out._active_clip is None

        # Even if control WS is back online before flush(), remaining frames of segment 1 MUST be dropped
        reconnect_gate.set()
        await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)
        await _wait_until(lambda: controller.is_ready)
        await audio_out.capture_frame(_pcm_frame(ms=20))
        await audio_out.capture_frame(_pcm_frame(ms=20))
        await _yield_loop(turns=5)
        assert len(server.ws_audio_by_clip) == 1
        assert audio_out.captured_playout_segments == 1
        assert len(finished_events) == 1

        # Matching flush ends the discarded segment harmlessly
        audio_out.flush()
        await _yield_loop()
        assert len(finished_events) == 1
        assert audio_out._pending_playback_count == 0

        # Next utterance opens clip 2 and completes cleanly
        await audio_out.capture_frame(_pcm_frame(ms=20))
        audio_out.flush()
        ev2 = await asyncio.wait_for(audio_out.wait_for_playout(), timeout=5.0)
        assert ev2.interrupted is False
        assert len(server.ws_audio_by_clip) == 2
        assert audio_out.captured_playout_segments == 2
        assert len(finished_events) == 2
    finally:
        reconnect_gate.set()
        await audio_out.aclose()
        await controller.aclose()
        await client.aclose()
        await server.stop()


@pytest.mark.unit
async def test_clear_buffer_with_or_without_flush_allows_subsequent_replies_to_complete() -> None:
    """Direct clear_buffer() both without and with a follow-up flush() lets subsequent replies register and finish."""
    from livekit.plugins.icosia import IcosiaAudioOutput

    server = _MockIcosiaServer()
    base_url = await server.start()
    client = IcosiaAPIClient(api_key=server.expected_api_key, base_url=base_url)
    controller = IcosiaRealtimeController(client, "sess_1")
    audio_out = IcosiaAudioOutput(controller)
    finished_events: list[Any] = []
    audio_out.on("playback_finished", finished_events.append)

    try:
        await controller.connect()
        await controller.start_avatar(avatar_id="av_ico_01")

        # 1. capture_frame -> clear_buffer() WITHOUT flush() -> next reply must work
        await audio_out.capture_frame(_pcm_frame(ms=20))
        audio_out.clear_buffer()
        ev1 = await asyncio.wait_for(audio_out.wait_for_playout(), timeout=5.0)
        assert ev1.interrupted is True

        await audio_out.capture_frame(_pcm_frame(ms=20))
        audio_out.flush()
        ev2 = await asyncio.wait_for(audio_out.wait_for_playout(), timeout=5.0)
        assert ev2.interrupted is False

        # 2. capture_frame -> clear_buffer() -> late flush() -> next reply must work
        await audio_out.capture_frame(_pcm_frame(ms=20))
        audio_out.clear_buffer()
        ev3 = await asyncio.wait_for(audio_out.wait_for_playout(), timeout=5.0)
        assert ev3.interrupted is True
        audio_out.flush()

        await audio_out.capture_frame(_pcm_frame(ms=20))
        audio_out.flush()
        ev4 = await asyncio.wait_for(audio_out.wait_for_playout(), timeout=5.0)
        assert ev4.interrupted is False

        assert audio_out.captured_playout_segments == 4
        assert len(finished_events) == 4
        assert len(server.ws_audio_by_clip) == 4
    finally:
        await audio_out.aclose()
        await controller.aclose()
        await client.aclose()
        await server.stop()


@pytest.mark.unit
async def test_aclose_before_flush_with_unplayed_fallback_clears_fallback_and_ignores_late_flush() -> (
    None
):
    """Closing before flush while fallback has a cancelled unplayed segment settles fallback and keeps late flush harmless."""
    from livekit.plugins.icosia import IcosiaAudioOutput

    reconnect_gate = asyncio.Event()
    server = _MockIcosiaServer(reconnect_gate=reconnect_gate)
    base_url = await server.start()

    class _PendingFallbackSink(AudioOutput):
        def __init__(self) -> None:
            super().__init__(
                label="pending_fallback",
                capabilities=AudioOutputCapabilities(pause=False),
                sample_rate=24_000,
            )
            self.wait_started = asyncio.Event()
            self.clear_calls = 0

        async def capture_frame(self, frame: rtc.AudioFrame) -> None:
            self.wait_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                await super().capture_frame(frame)
                super().flush()
                raise

        def flush(self) -> None:
            super().flush()

        def clear_buffer(self) -> None:
            self.clear_calls += 1
            while self._pending_playback_count > 0:
                self.on_playback_finished(playback_position=0.0, interrupted=True)

    fallback_sink = _PendingFallbackSink()
    client = IcosiaAPIClient(api_key=server.expected_api_key, base_url=base_url)
    controller = IcosiaRealtimeController(client, "sess_1", reconnect_base_delay_s=0.005)
    audio_out = IcosiaAudioOutput(
        controller,
        has_fallback_audio=lambda: True,
        on_request_fallback=lambda: fallback_sink,
    )
    clock = _FakeClock(1000.0)
    clock.install(audio_out)
    finished_events: list[Any] = []
    audio_out.on("playback_finished", finished_events.append)

    try:
        await controller.connect()
        await controller.start_avatar(avatar_id="av_ico_01")
        await audio_out.capture_frame(_pcm_frame(ms=20))

        await server._ws_connections[0].close(code=1011, message=b"drop")
        await _wait_until(lambda: not controller.is_ready)

        frame2_task = asyncio.create_task(audio_out.capture_frame(_pcm_frame(ms=20)))
        await clock.wait_for_waiter()
        clock.advance(10.0)
        await asyncio.wait_for(fallback_sink.wait_started.wait(), timeout=5.0)

        frame2_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await frame2_task
        assert fallback_sink._pending_playback_count == 1

        # aclose() before flush() must clear fallback's pending segment and finish the clip once
        await audio_out.aclose()
        assert fallback_sink.clear_calls == 1
        assert fallback_sink._pending_playback_count == 0
        assert len(finished_events) == 1
        assert finished_events[0].interrupted is True

        # Late flush() after aclose() must be a harmless no-op
        audio_out.flush()
        await _yield_loop()
        assert len(finished_events) == 1
        assert audio_out._pending_playback_count == 0
    finally:
        reconnect_gate.set()
        await audio_out.aclose()
        await controller.aclose()
        await client.aclose()
        await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize(
    "loss_mode",
    [
        "avatar_leaves",
        "service_lost_participant_first",
        "service_lost_during_ws_drain",
        "avatar_aclose",
    ],
)
@pytest.mark.parametrize("wrapped", [False, True])
async def test_mid_reply_avatar_loss_marks_speech_and_history_interrupted_at_played_position(
    loss_mode: str,
    wrapped: bool,
) -> None:
    """Losing the avatar mid-playout marks the reply and chat history interrupted at the played position."""
    _FakeRoomAudioSource.instances.clear()
    server = _MockIcosiaServer(hold_speech_done=True)
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, writers = _make_publishable_room()

    session = AgentSession[Any]()
    history_items: list[tuple[str, bool]] = []

    def _on_item_added(ev: Any) -> None:
        if getattr(ev.item, "type", None) == "message":
            history_items.append((ev.item.text_content, bool(ev.item.interrupted)))

    session.on("conversation_item_added", _on_item_added)
    session_errors: list[ErrorEvent] = []
    avatar_errors: list[AvatarError] = []
    session.on("error", session_errors.append)

    prev_sink = _DummyAudioOutput()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )
    avatar.on("error", avatar_errors.append)

    async def _audio_ms(ms: int) -> Any:
        yield _pcm_frame(ms=ms)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            if wrapped:
                await session.start(
                    Agent(instructions="test"),
                    room=cast(rtc.Room, room),
                    room_options=RoomOptions(audio_input=False, audio_output=True),
                )
            else:
                session.output.audio = prev_sink
                await session.start(Agent(instructions="test"))

            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)

            # Observe playback_finished at the session audio output head (or avatar output for bare)
            assert session.output.audio is not None
            finished_events: list[Any] = []
            session.output.audio.on("playback_finished", finished_events.append)

            # Reply 2 is 3 s long and disallows normal user interruptions; avatar loss still forces interruption
            reply2_text = (
                "one two three four five six seven eight nine ten eleven twelve"
                if wrapped
                else "reply 2"
            )
            reply2 = session.say(
                reply2_text,
                audio=_audio_ms(3000),
                allow_interruptions=False,
            )
            await _wait_until(
                lambda: (
                    avatar.audio_output is not None
                    and avatar.audio_output._active_clip is not None
                    and avatar.audio_output._active_clip.on_air_at is not None
                    and avatar.audio_output._active_clip.audio_end_sent
                )
            )

            # Advance clock 1.0 s into the 3.0 s clip (and let TranscriptSynchronizer forward initial words when wrapped)
            if wrapped:
                await _wait_until(lambda: len(writers) > 0 and len(writers[-1].chunks) >= 2)
            clock.advance(1.0)

            if loss_mode == "avatar_leaves":
                avatar_p = room.remote_participants.pop("icosia-avatar-agent")
                room.emit("participant_disconnected", avatar_p)
            elif loss_mode == "service_lost_participant_first":
                server.reject_ws_handshake = True
                await server._ws_connections[0].close(code=1011, message=b"service lost")
                avatar_p = room.remote_participants.pop("icosia-avatar-agent")
                room.emit("participant_disconnected", avatar_p)
            elif loss_mode == "service_lost_during_ws_drain":
                # WS dies while avatar stays -> enters drain; then avatar leaves 1.0 s into playout
                server.reject_ws_handshake = True
                await server._ws_connections[0].close(code=1011, message=b"ws permanently lost")
                await _wait_until(lambda: len(session_errors) == 1)
                await clock.wait_for_waiter(count=2)
                avatar_p = room.remote_participants.pop("icosia-avatar-agent")
                room.emit("participant_disconnected", avatar_p)
            else:
                await asyncio.wait_for(avatar.aclose(), timeout=5.0)

            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            assert reply2.interrupted is True
            assert len(history_items) == 1
            saved_text, saved_interrupted = history_items[0]
            assert saved_interrupted is True
            if wrapped:
                assert saved_text and reply2_text.startswith(saved_text)
                assert len(saved_text) < len(reply2_text)
            else:
                assert saved_text == "reply 2"
            assert len(finished_events) == 1
            assert finished_events[0].interrupted is True
            assert finished_events[0].playback_position == pytest.approx(1.0, abs=0.05)

            if loss_mode == "avatar_aclose":
                assert avatar_errors == []
                assert session_errors == []
            else:
                assert len(avatar_errors) == 1
                assert len(session_errors) == 1
                assert avatar_errors[0].recoverable is True

            # Replies 3 and 4 play out normally on fallback room audio and are saved as complete
            for idx in (3, 4):
                reply = session.say(f"reply {idx}", audio=_audio_ms(40))
                await asyncio.wait_for(reply.wait_for_playout(), timeout=5.0)
                assert reply.interrupted is False
                assert (f"reply {idx}", False) in history_items

            if wrapped:
                assert len(_FakeRoomAudioSource.instances[0].captured_frames) > 0
            else:
                assert prev_sink.captured_frames == 2
        finally:
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_mid_capture_avatar_loss_interrupts_active_speech_without_leaking_or_cancelling_queued_reply() -> (
    None
):
    """Avatar loss while frames are still streaming interrupts only the active reply and preserves queued replies."""
    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    release_frame2 = asyncio.Event()
    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        on_air_delay_s=0.0,
        hold_speech_done=True,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, writers = _make_publishable_room()

    session = AgentSession[Any]()
    history_items: list[tuple[str, bool]] = []

    def _on_item_added(ev: Any) -> None:
        if getattr(ev.item, "type", None) == "message":
            history_items.append((ev.item.text_content, bool(ev.item.interrupted)))

    session.on("conversation_item_added", _on_item_added)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _streaming_reply2() -> Any:
        yield _pcm_frame(ms=2000)
        await release_frame2.wait()
        yield _pcm_frame(ms=1000)

    async def _reply3_audio() -> Any:
        yield _pcm_frame(ms=40)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)
            assert session.output.audio is not None
            finished_events: list[Any] = []
            session.output.audio.on("playback_finished", finished_events.append)

            reply2_text = "one two three four five six seven eight nine ten eleven twelve"
            reply2 = session.say(reply2_text, audio=_streaming_reply2())
            await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)
            await _wait_until(
                lambda: (
                    avatar.audio_output is not None
                    and avatar.audio_output._active_clip is not None
                    and avatar.audio_output._active_clip.on_air_at is not None
                )
            )
            await _wait_until(lambda: len(writers) > 0 and len(writers[-1].chunks) >= 2)
            clock.advance(1.0)

            # Queue reply 3 behind reply 2 before the avatar leaves
            reply3 = session.say("reply 3", audio=_reply3_audio())

            avatar_p = room.remote_participants.pop("icosia-avatar-agent")
            room.emit("participant_disconnected", avatar_p)
            release_frame2.set()

            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            assert reply2.interrupted is True
            assert len(history_items) >= 1
            assert history_items[0][1] is True
            assert history_items[0][0] and reply2_text.startswith(history_items[0][0])
            assert len(history_items[0][0]) < len(reply2_text)
            assert len(finished_events) >= 1
            assert finished_events[0].interrupted is True
            assert finished_events[0].playback_position == pytest.approx(1.0, abs=0.05)

            # Queued reply 3 must NOT be cancelled and must play cleanly on fallback room audio
            await asyncio.wait_for(reply3.wait_for_playout(), timeout=5.0)
            assert reply3.interrupted is False
            assert ("reply 3", False) in history_items
            assert len(finished_events) == 2
            assert finished_events[1].interrupted is False
            assert len(_FakeRoomAudioSource.instances[0].captured_frames) > 0
            # Only reply 3's 40 ms audio should have reached room audio (not reply 2's 1000 ms)
            total_room_ms = sum(
                f.duration * 1000 for f in _FakeRoomAudioSource.instances[0].captured_frames
            )
            assert total_room_ms == pytest.approx(40.0, abs=20.0)
        finally:
            release_frame2.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_server_side_clip_interruption_marks_speech_and_history_interrupted() -> None:
    """When ICOSIA finishes a clip with interrupted=True, AgentSession marks the reply interrupted."""
    done_gate = asyncio.Event()
    server = _MockIcosiaServer(
        speech_done_gate=done_gate,
        done_payload_override={"interrupted": True},
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    history: dict[str, bool] = {}

    def _on_item_added(ev: Any) -> None:
        if getattr(ev.item, "type", None) == "message":
            history[ev.item.text_content] = ev.item.interrupted

    session.on("conversation_item_added", _on_item_added)
    session.output.audio = _DummyAudioOutput()

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _audio_ms(ms: int) -> Any:
        yield _pcm_frame(ms=ms)

    try:
        await session.start(Agent(instructions="test"))
        await avatar.start(
            session,
            cast(rtc.Room, room),
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        assert avatar.audio_output is not None
        clock = _FakeClock(1000.0)
        clock.install(avatar.audio_output)
        finished_events: list[Any] = []
        avatar.audio_output.on("playback_finished", finished_events.append)

        reply1 = session.say("reply 1", audio=_audio_ms(3000))
        await _wait_until(
            lambda: (
                avatar.audio_output is not None
                and avatar.audio_output._active_clip is not None
                and avatar.audio_output._active_clip.on_air_at is not None
                and avatar.audio_output._active_clip.audio_end_sent
            )
        )
        clock.advance(1.0)
        done_gate.set()

        await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
        assert reply1.interrupted is True
        assert history.get("reply 1") is True
        assert len(finished_events) == 1
        assert finished_events[0].interrupted is True
        assert finished_events[0].playback_position == pytest.approx(1.0, abs=0.05)

        # Next reply completes normally on avatar
        server.done_payload_override = None
        reply2 = session.say("reply 2", audio=_audio_ms(40))
        await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
        assert reply2.interrupted is False
        assert history.get("reply 2") is False
        assert len(finished_events) == 2
        assert finished_events[1].interrupted is False
    finally:
        done_gate.set()
        await avatar.aclose()
        await session.aclose()
        await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize("allow_interruptions", [True, False])
async def test_mid_reply_replace_audio_tail_forwards_remaining_frames_without_interrupting_speech(
    allow_interruptions: bool,
) -> None:
    """Replacing the audio tail mid-reply must forward all remaining frames to the new sink without interrupting speech."""
    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    swap_done = asyncio.Event()
    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        hold_speech_done=True,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    history_items: list[tuple[str, bool]] = []

    def _on_item_added(ev: Any) -> None:
        if getattr(ev.item, "type", None) == "message":
            history_items.append((ev.item.text_content, bool(ev.item.interrupted)))

    session.on("conversation_item_added", _on_item_added)

    replacement_sink = _DummyAudioOutput()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _paced_streaming_audio() -> Any:
        yield _pcm_frame(ms=20)
        await swap_done.wait()
        for _ in range(3):
            await asyncio.sleep(0.1)
            yield _pcm_frame(ms=20)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )

            reply = session.say(
                "streaming reply across tail swap",
                audio=_paced_streaming_audio(),
                allow_interruptions=allow_interruptions,
            )
            await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)

            # Swap the audio tail mid-capture to a new sink; remaining paced frames must all arrive there
            session.output.replace_audio_tail(replacement_sink)
            swap_done.set()

            await asyncio.wait_for(reply.wait_for_playout(), timeout=5.0)
            assert reply.interrupted is False
            assert replacement_sink.captured_frames == 3
            assert replacement_sink.flushed_count == 1
            assert history_items == [("streaming reply across tail swap", False)]
        finally:
            swap_done.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_bare_output_avatar_loss_after_flush_uses_frozen_position_and_reports_progress() -> (
    None
):
    """Bare output avatar loss after flush must report the frozen position and playback_progressed even if clock advances before cancellation runs."""
    server = _MockIcosiaServer(hold_speech_done=True)
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    prev_sink = _DummyAudioOutput()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _audio_ms(ms: int) -> Any:
        yield _pcm_frame(ms=ms)

    try:
        session.output.audio = prev_sink
        await session.start(Agent(instructions="test"))
        await avatar.start(
            session,
            cast(rtc.Room, room),
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        assert avatar.audio_output is not None
        clock = _FakeClock(1000.0)
        avatar.audio_output._now = clock.time

        finished_events: list[Any] = []
        progressed_events: list[Any] = []
        avatar.audio_output.on("playback_finished", finished_events.append)
        avatar.audio_output.on("playback_progressed", progressed_events.append)

        reply = session.say("bare reply", audio=_audio_ms(3000), allow_interruptions=False)
        await _wait_until(
            lambda: (
                avatar.audio_output is not None
                and avatar.audio_output._active_clip is not None
                and avatar.audio_output._active_clip.on_air_at is not None
                and avatar.audio_output._active_clip.audio_end_sent
            )
        )

        # Avatar leaves at 1.0 s into the 3.0 s clip
        clock.advance(1.0)
        avatar_p = room.remote_participants.pop("icosia-avatar-agent")
        room.emit("participant_disconnected", avatar_p)

        # Frozen position is captured synchronously; advance clock BEFORE finish_task cancellation runs
        assert avatar.audio_output._active_clip is not None
        assert avatar.audio_output._active_clip.avatar_lost_played_s == pytest.approx(1.0, abs=0.01)
        clock.advance(0.5)

        await asyncio.wait_for(reply.wait_for_playout(), timeout=5.0)
        assert reply.interrupted is True
        assert len(finished_events) == 1
        assert finished_events[0].interrupted is True
        assert finished_events[0].playback_position == pytest.approx(1.0, abs=0.01)
        assert len(progressed_events) == 1
        assert progressed_events[0].offset == pytest.approx(0.0)
        assert progressed_events[0].duration == pytest.approx(1.0, abs=0.01)
    finally:
        await avatar.aclose()
        await session.aclose()
        await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize("reconnect_succeeds", [True, False])
@pytest.mark.parametrize("finished_before_flush", [False, True])
async def test_ws_disconnect_after_on_air_before_segment_flush_completes_segment_and_continues_flush_sentinel(
    reconnect_succeeds: bool,
    finished_before_flush: bool,
) -> None:
    """When WS drops after on_air before segment flush while avatar finishes playing in room, the segment completes non-interrupted and FlushSentinel follow-up continues."""
    from livekit.agents import FlushSentinel

    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    seg1_release_end = asyncio.Event()
    reconnect_gate = asyncio.Event()
    reconnected_ev = asyncio.Event()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) >= 2:
            reconnected_ev.set()

    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        on_air_delay_s=0.0,
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
        hold_speech_done=False,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    class _FlushSentinelAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="test")
            self.segment_idx = 0

        async def llm_node(
            self,
            chat_ctx: Any,
            tools: Any,
            model_settings: Any,
        ) -> Any:
            yield "first part. "
            yield FlushSentinel()
            yield "second part."

        async def tts_node(self, text: Any, model_settings: Any) -> Any:
            idx = self.segment_idx
            self.segment_idx += 1
            async for _ in text:
                pass
            if idx == 0:
                yield _pcm_frame(ms=1000)
                await seg1_release_end.wait()
            else:
                yield _pcm_frame(ms=40)

    from livekit.agents import llm as lk_llm, tts as lk_tts

    class _StubLLM(lk_llm.LLM):
        def chat(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

    class _StubTTS(lk_tts.TTS):
        def __init__(self) -> None:
            super().__init__(
                capabilities=lk_tts.TTSCapabilities(streaming=False),
                sample_rate=24_000,
                num_channels=1,
            )

        def synthesize(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

    session = AgentSession[Any](llm=_StubLLM(), tts=_StubTTS())
    history_items: list[tuple[str, bool]] = []

    def _on_item_added(ev: Any) -> None:
        if getattr(ev.item, "type", None) == "message":
            history_items.append((ev.item.text_content, bool(ev.item.interrupted)))

    session.on("conversation_item_added", _on_item_added)
    session_errors: list[ErrorEvent] = []
    session.on("error", session_errors.append)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                _FlushSentinelAgent(),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)

            assert session.output.audio is not None
            finished_events: list[Any] = []
            session.output.audio.on("playback_finished", finished_events.append)

            reply = session.generate_reply()
            await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)
            await _wait_until(
                lambda: (
                    avatar.audio_output is not None
                    and avatar.audio_output._active_clip is not None
                    and avatar.audio_output._active_clip.on_air_at is not None
                )
            )

            # Drop WS after on_air, BEFORE segment 1's TTS ends (before flush)
            clock.advance(0.2)
            if not reconnect_succeeds:
                server.reject_ws_handshake = True
            await server._ws_connections[0].close(code=1011, message=b"drop before seg1 flush")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )

            if finished_before_flush:
                # Avatar finishes playing all 1.0 s + margins BEFORE segment 1 calls flush()
                clock.advance(5.0)
                if reconnect_succeeds:
                    reconnect_gate.set()
                    await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)
                    await _wait_until(
                        lambda: avatar._controller is not None and avatar._controller.is_ready
                    )
                else:
                    reconnect_gate.set()
                    await _wait_until(lambda: len(session_errors) == 1)
                seg1_release_end.set()
            else:
                # Segment 1 calls flush() while WS is offline and avatar is still playing
                seg1_release_end.set()
                await clock.wait_for_waiter()
                if reconnect_succeeds:
                    reconnect_gate.set()
                    await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)
                    await _wait_until(
                        lambda: avatar._controller is not None and avatar._controller.is_ready
                    )
                else:
                    reconnect_gate.set()
                    await _wait_until(lambda: len(session_errors) == 1)
                # Avatar finishes playing all submitted audio
                clock.advance(5.0)

            await asyncio.wait_for(reply.wait_for_playout(), timeout=5.0)
            assert reply.interrupted is False
            assert len(finished_events) == 2
            assert finished_events[0].interrupted is False
            assert finished_events[0].playback_position == pytest.approx(1.0, abs=0.05)
            assert finished_events[1].interrupted is False
            assert history_items == [("first part. second part.", False)]

            if reconnect_succeeds:
                # Segment 2 played on the reconnected avatar (zero room audio leaked)
                assert len(server.ws_audio_by_clip) == 2
                assert len(_FakeRoomAudioSource.instances[0].captured_frames) == 0
            else:
                # Segment 2 played on fallback room audio
                assert len(server.ws_audio_by_clip) == 1
                assert len(_FakeRoomAudioSource.instances[0].captured_frames) > 0
        finally:
            seg1_release_end.set()
            reconnect_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_incomplete_segment_after_ws_reconnect_marks_segment_interrupted_without_interrupting_speech() -> (
    None
):
    """If segment 1 has not finished playing when flush() runs after a quick reconnect, only segment 1 is marked interrupted and FlushSentinel segment 2 still plays."""
    from livekit.agents import FlushSentinel

    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    seg1_release_end = asyncio.Event()
    reconnected_ev = asyncio.Event()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) >= 2:
            reconnected_ev.set()

    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        on_air_delay_s=0.0,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    class _FlushSentinelAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="test")
            self.segment_idx = 0

        async def llm_node(
            self,
            chat_ctx: Any,
            tools: Any,
            model_settings: Any,
        ) -> Any:
            yield "first part. "
            yield FlushSentinel()
            yield "second part."

        async def tts_node(self, text: Any, model_settings: Any) -> Any:
            idx = self.segment_idx
            self.segment_idx += 1
            async for _ in text:
                pass
            if idx == 0:
                yield _pcm_frame(ms=1000)
                await seg1_release_end.wait()
            else:
                yield _pcm_frame(ms=40)

    from livekit.agents import llm as lk_llm, tts as lk_tts

    class _StubLLM(lk_llm.LLM):
        def chat(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

    class _StubTTS(lk_tts.TTS):
        def __init__(self) -> None:
            super().__init__(
                capabilities=lk_tts.TTSCapabilities(streaming=False),
                sample_rate=24_000,
                num_channels=1,
            )

        def synthesize(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

    session = AgentSession[Any](llm=_StubLLM(), tts=_StubTTS())
    history_items: list[tuple[str, bool]] = []

    def _on_item_added(ev: Any) -> None:
        if getattr(ev.item, "type", None) == "message":
            history_items.append((ev.item.text_content, bool(ev.item.interrupted)))

    session.on("conversation_item_added", _on_item_added)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                _FlushSentinelAgent(),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)

            assert session.output.audio is not None
            finished_events: list[Any] = []
            session.output.audio.on("playback_finished", finished_events.append)

            reply = session.generate_reply()
            await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)
            await _wait_until(
                lambda: (
                    avatar.audio_output is not None
                    and avatar.audio_output._active_clip is not None
                    and avatar.audio_output._active_clip.on_air_at is not None
                )
            )

            # Drop WS at 0.3 s into a 1.0 s clip, reconnect quickly while still playing, then flush seg 1
            clock.advance(0.3)
            await server._ws_connections[0].close(code=1011, message=b"quick drop")
            await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)
            await _wait_until(
                lambda: avatar._controller is not None and avatar._controller.is_ready
            )

            seg1_release_end.set()
            # Segment 1 must drain on the fake clock instead of ending early as interrupted
            await clock.wait_for_waiter()
            assert len(finished_events) == 0
            # No old audio.end and no premature segment 2 start on WS #1 while draining
            assert server.ws_connection_logs[1] == [server.ws_connection_logs[1][0]]
            assert server.ws_connection_logs[1][0].startswith("TEXT:session.start:")

            # Once drain completes, segment 1 finishes non-interrupted at full duration and seg 2 plays
            clock.advance(5.0)
            await asyncio.wait_for(reply.wait_for_playout(), timeout=5.0)

            assert reply.interrupted is False
            assert len(finished_events) == 2
            assert finished_events[0].interrupted is False
            assert finished_events[0].playback_position == pytest.approx(1.0, abs=0.05)
            assert finished_events[1].interrupted is False
            assert len(server.ws_audio_by_clip) == 2
            ws1_text_events = [
                entry.split(":", 2)[1]
                for entry in server.ws_connection_logs[1]
                if entry.startswith("TEXT:")
            ]
            assert ws1_text_events == [
                "session.start",
                "drive.speech.audio.start",
                "drive.speech.audio.end",
            ]
            assert history_items == [("first part. second part.", False)]
        finally:
            seg1_release_end.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize("disconnect_after_playout", [True, False])
async def test_tts_frame_after_permanent_disconnect_and_avatar_teardown_routes_to_deferred_room_audio(
    disconnect_after_playout: bool,
) -> None:
    """When TTS resumes after permanent WS disconnect and avatar teardown sets _closed, remaining frames still route to the deferred room-audio sink."""
    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    release_frame2 = asyncio.Event()
    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        on_air_delay_s=0.0,
        hold_speech_done=True,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    history_items: list[tuple[str, bool]] = []

    def _on_item_added(ev: Any) -> None:
        if getattr(ev.item, "type", None) == "message":
            history_items.append((ev.item.text_content, bool(ev.item.interrupted)))

    session.on("conversation_item_added", _on_item_added)
    session_errors: list[ErrorEvent] = []
    session.on("error", session_errors.append)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _paused_streaming_reply1() -> Any:
        yield _pcm_frame(ms=1000)
        await release_frame2.wait()
        yield _pcm_frame(ms=200)

    async def _reply2_audio() -> Any:
        yield _pcm_frame(ms=40)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)

            reply1 = session.say("sentence one. sentence two.", audio=_paused_streaming_reply1())
            await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)
            await _wait_until(
                lambda: (
                    avatar.audio_output is not None
                    and avatar.audio_output._active_clip is not None
                    and avatar.audio_output._active_clip.on_air_at is not None
                )
            )

            server.reject_ws_handshake = True
            if disconnect_after_playout:
                # Avatar finishes playing frame 1 completely before permanent disconnect happens
                clock.advance(5.0)
                await server._ws_connections[0].close(code=1011, message=b"ws lost after playout")
                await _wait_until(lambda: len(session_errors) == 1)
            else:
                # WS fails permanently while frame 1 is still playing -> enters drain -> finishes drain -> teardown
                clock.advance(0.2)
                await server._ws_connections[0].close(code=1011, message=b"ws lost during playout")
                await _wait_until(lambda: len(session_errors) == 1)
                await clock.wait_for_waiter()
                clock.advance(6.0)

            # Wait until avatar teardown has completed and marked AvatarSession._closed = True
            await _wait_until(lambda: avatar._closed and "sess_1" not in server.active_sessions)
            assert len(_FakeRoomAudioSource.instances[0].captured_frames) == 0

            # Queue a second reply while reply 1's paused TTS is about to resume
            reply2 = session.say("queued reply 2", audio=_reply2_audio())

            # TTS resumes with frame 2 in the same segment -> must play on deferred room audio
            release_frame2.set()
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            assert reply1.interrupted is False
            room_ms_after_r1 = sum(
                f.duration * 1000 for f in _FakeRoomAudioSource.instances[0].captured_frames
            )
            assert room_ms_after_r1 == pytest.approx(200.0, abs=30.0)

            # Queued reply 2 must also play cleanly on room audio
            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            assert reply2.interrupted is False
            room_ms_after_r2 = sum(
                f.duration * 1000 for f in _FakeRoomAudioSource.instances[0].captured_frames
            )
            assert room_ms_after_r2 == pytest.approx(240.0, abs=30.0)
            assert history_items == [
                ("sentence one. sentence two.", False),
                ("queued reply 2", False),
            ]
        finally:
            release_frame2.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_no_fallback_mid_reply_capture_failure_and_offline_first_frame_mark_speech_interrupted_while_reconnected_queued_reply_plays() -> (
    None
):
    """Without room fallback, mid-reply capture failure and offline first-frame failure both mark speech/history interrupted, while a later reply after reconnect plays normally."""
    first_chunk_ev = asyncio.Event()
    reconnect_gate = asyncio.Event()
    reconnected_ev = asyncio.Event()
    release_frame2 = asyncio.Event()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) >= 2:
            reconnected_ev.set()

    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        on_air_delay_s=0.0,
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, writers = _make_publishable_room()

    session = AgentSession[Any]()
    history_items: list[tuple[str, bool]] = []

    def _on_item_added(ev: Any) -> None:
        if getattr(ev.item, "type", None) == "message":
            history_items.append((ev.item.text_content, bool(ev.item.interrupted)))

    session.on("conversation_item_added", _on_item_added)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _two_sentence_audio() -> Any:
        yield _pcm_frame(ms=1000)
        await release_frame2.wait()
        yield _pcm_frame(ms=1000)

    async def _short_audio() -> Any:
        yield _pcm_frame(ms=40)

    try:
        await avatar.start(
            session,
            cast(rtc.Room, room),
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        assert avatar._controller is not None
        avatar._controller._reconnect_base_delay_s = 0.005
        assert avatar.audio_output is not None
        clock = _FakeClock(1000.0)
        clock.install(avatar.audio_output)

        await session.start(
            Agent(instructions="test"),
            room=cast(rtc.Room, room),
            room_options=RoomOptions(audio_input=False, audio_output=False),
        )

        # Part A: sentence 1 plays 0.5 s on avatar, WS drops, sentence 2 fails capture (no fallback)
        reply1_text = "one two three four five six seven eight nine ten eleven twelve"
        reply1 = session.say(reply1_text, audio=_two_sentence_audio(), allow_interruptions=False)
        await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)
        await _wait_until(
            lambda: (
                avatar.audio_output is not None
                and avatar.audio_output._active_clip is not None
                and avatar.audio_output._active_clip.on_air_at is not None
            )
        )
        await _wait_until(lambda: len(writers) > 0 and len(writers[-1].chunks) >= 2)
        clock.advance(0.5)

        await server._ws_connections[0].close(code=1011, message=b"drop mid-reply")
        await _wait_until(
            lambda: avatar._controller is not None and not avatar._controller.is_ready
        )
        release_frame2.set()

        await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
        assert reply1.interrupted is True
        assert len(history_items) == 1
        assert history_items[0][1] is True
        assert history_items[0][0] and reply1_text.startswith(history_items[0][0])
        assert len(history_items[0][0]) < len(reply1_text)

        # Part B: a reply started while WS is still offline (no fallback) must NOT silently succeed
        reply2 = session.say("unheard offline reply", audio=_short_audio())
        await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
        assert reply2.interrupted is True
        assert ("unheard offline reply", False) not in history_items

        # Part C: after WS reconnects, the next reply plays cleanly on avatar
        reconnect_gate.set()
        await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)
        await _wait_until(lambda: avatar._controller is not None and avatar._controller.is_ready)

        reply3 = session.say("reply after reconnect", audio=_short_audio())
        await asyncio.wait_for(reply3.wait_for_playout(), timeout=5.0)
        assert reply3.interrupted is False
        assert ("reply after reconnect", False) in history_items
    finally:
        release_frame2.set()
        reconnect_gate.set()
        await avatar.aclose()
        await session.aclose()
        await server.stop()


@pytest.mark.unit
async def test_reopen_clip_failure_mid_speech_marks_speech_and_history_interrupted() -> None:
    """If reopening a queue clip after mid-speech reconnect fails, the cut-off reply must be marked interrupted."""
    first_chunk_ev = asyncio.Event()
    reconnect_gate = asyncio.Event()
    reconnected_ev = asyncio.Event()
    release_frame2 = asyncio.Event()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) >= 2:
            reconnected_ev.set()

    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        on_air_delay_s=0.0,
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, writers = _make_publishable_room()

    session = AgentSession[Any]()
    history_items: list[tuple[str, bool]] = []

    def _on_item_added(ev: Any) -> None:
        if getattr(ev.item, "type", None) == "message":
            history_items.append((ev.item.text_content, bool(ev.item.interrupted)))

    session.on("conversation_item_added", _on_item_added)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _streaming_reply() -> Any:
        yield _pcm_frame(ms=1000)
        await release_frame2.wait()
        yield _pcm_frame(ms=1000)

    try:
        await avatar.start(
            session,
            cast(rtc.Room, room),
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        assert avatar._controller is not None
        avatar._controller._reconnect_base_delay_s = 0.005
        assert avatar.audio_output is not None
        clock = _FakeClock(1000.0)
        clock.install(avatar.audio_output)

        await session.start(
            Agent(instructions="test"),
            room=cast(rtc.Room, room),
            room_options=RoomOptions(audio_input=False, audio_output=False),
        )

        reply_text = "one two three four five six seven eight nine ten eleven twelve"
        reply = session.say(reply_text, audio=_streaming_reply())
        await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)
        await _wait_until(
            lambda: (
                avatar.audio_output is not None
                and avatar.audio_output._active_clip is not None
                and avatar.audio_output._active_clip.on_air_at is not None
            )
        )
        await _wait_until(lambda: len(writers) > 0 and len(writers[-1].chunks) >= 2)
        clock.advance(0.5)

        await server._ws_connections[0].close(code=1011, message=b"drop before reopen")
        await _wait_until(
            lambda: avatar._controller is not None and not avatar._controller.is_ready
        )

        # Reconnect succeeds, but server rejects the reopened queue clip
        server.reject_audio_start = True
        reconnect_gate.set()
        await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)
        await _wait_until(lambda: avatar._controller is not None and avatar._controller.is_ready)

        release_frame2.set()
        await asyncio.wait_for(reply.wait_for_playout(), timeout=5.0)
        assert reply.interrupted is True
        assert len(history_items) == 1
        assert history_items[0][1] is True
        assert history_items[0][0] and reply_text.startswith(history_items[0][0])
        assert len(history_items[0][0]) < len(reply_text)
    finally:
        release_frame2.set()
        reconnect_gate.set()
        await avatar.aclose()
        await session.aclose()
        await server.stop()


@pytest.mark.unit
async def test_capture_failure_truncating_history_queues_server_interrupt_before_next_reply() -> (
    None
):
    """When capture failure truncates a reply offline, reconnect must send intervene.interrupt before the next reply."""
    first_chunk_ev = asyncio.Event()
    reconnect_gate = asyncio.Event()
    reconnected_ev = asyncio.Event()
    release_frame2 = asyncio.Event()

    def _on_ready(_ws: Any) -> None:
        if len(server._ws_connections) >= 2:
            reconnected_ev.set()

    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        on_air_delay_s=0.0,
        reconnect_gate=reconnect_gate,
        on_session_ready_sent=_on_ready,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, writers = _make_publishable_room()

    session = AgentSession[Any]()
    history_items: list[tuple[str, bool]] = []

    def _on_item_added(ev: Any) -> None:
        if getattr(ev.item, "type", None) == "message":
            history_items.append((ev.item.text_content, bool(ev.item.interrupted)))

    session.on("conversation_item_added", _on_item_added)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _two_sentence_audio() -> Any:
        yield _pcm_frame(ms=1000)
        await release_frame2.wait()
        yield _pcm_frame(ms=1000)

    async def _reply2_audio() -> Any:
        yield _pcm_frame(ms=40)

    try:
        await avatar.start(
            session,
            cast(rtc.Room, room),
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=lk_key,
            livekit_api_secret=lk_secret,
        )
        assert avatar._controller is not None
        avatar._controller._reconnect_base_delay_s = 0.005
        assert avatar.audio_output is not None
        clock = _FakeClock(1000.0)
        clock.install(avatar.audio_output)

        await session.start(
            Agent(instructions="test"),
            room=cast(rtc.Room, room),
            room_options=RoomOptions(audio_input=False, audio_output=False),
        )

        reply1_text = "one two three four five six seven eight nine ten eleven twelve"
        reply1 = session.say(reply1_text, audio=_two_sentence_audio())
        await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)
        await _wait_until(
            lambda: (
                avatar.audio_output is not None
                and avatar.audio_output._active_clip is not None
                and avatar.audio_output._active_clip.on_air_at is not None
            )
        )
        await _wait_until(lambda: len(writers) > 0 and len(writers[-1].chunks) >= 2)
        clock.advance(0.3)

        await server._ws_connections[0].close(code=1011, message=b"drop mid-reply")
        await _wait_until(
            lambda: avatar._controller is not None and not avatar._controller.is_ready
        )
        release_frame2.set()

        await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
        assert reply1.interrupted is True
        assert len(history_items) == 1
        assert history_items[0][1] is True

        # Reconnect while clip 1's submitted audio would still be playing on server -> must send interrupt
        reconnect_gate.set()
        await asyncio.wait_for(reconnected_ev.wait(), timeout=5.0)
        await _wait_until(lambda: avatar._controller is not None and avatar._controller.is_ready)

        reply2 = session.say("reply 2", audio=_reply2_audio())
        await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
        assert reply2.interrupted is False
        assert ("reply 2", False) in history_items

        ws1_text_events = [
            entry.split(":", 2)[1]
            for entry in server.ws_connection_logs[1]
            if entry.startswith("TEXT:")
        ]
        assert ws1_text_events == [
            "session.start",
            "intervene.interrupt",
            "drive.speech.audio.start",
            "drive.speech.audio.end",
        ]
    finally:
        release_frame2.set()
        reconnect_gate.set()
        await avatar.aclose()
        await session.aclose()
        await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize("had_on_air", [False, True])
async def test_online_done_timeout_interrupts_speech_truncates_history_and_stops_avatar(
    had_on_air: bool,
) -> None:
    """When command.done times out while the control WS stays online, interrupt speech, keep only heard history, and stop the avatar."""
    _FakeRoomAudioSource.instances.clear()
    on_air_gate = asyncio.Event()
    if had_on_air:
        on_air_gate.set()
    server = _MockIcosiaServer(
        on_air_gate=on_air_gate,
        hold_speech_done=True,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, writers = _make_publishable_room()

    session = AgentSession[Any]()
    history_items: list[tuple[str, bool]] = []

    def _on_item_added(ev: Any) -> None:
        if getattr(ev.item, "type", None) == "message":
            history_items.append((ev.item.text_content, bool(ev.item.interrupted)))

    session.on("conversation_item_added", _on_item_added)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _audio_ms(ms: int) -> Any:
        yield _pcm_frame(ms=ms)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)

            finished_events: list[Any] = []
            avatar.audio_output.on("playback_finished", finished_events.append)

            reply1_text = "one two three four five six seven eight nine ten eleven twelve"
            reply1 = session.say(
                reply1_text,
                audio=_audio_ms(1000),
                allow_interruptions=False,
            )
            await clock.wait_for_future_waiter()
            if had_on_air:
                await _wait_until(
                    lambda: (
                        avatar.audio_output is not None
                        and avatar.audio_output._active_clip is not None
                        and avatar.audio_output._active_clip.on_air_at is not None
                    )
                )
                await _wait_until(lambda: len(writers) > 0 and len(writers[-1].chunks) >= 2)

            # Advance clock past the online done timeout while WS remains connected at same generation
            clock.advance(60.0)
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)

            assert reply1.interrupted is True
            assert len(finished_events) == 1
            assert finished_events[0].interrupted is True
            if had_on_air:
                assert len(history_items) == 1
                assert history_items[0][1] is True
            else:
                assert finished_events[0].playback_position == pytest.approx(0.0)
                assert history_items == []

            # Server must receive an intervene.interrupt to stop the stuck avatar
            await _wait_until(
                lambda: any(e.get("event") == "intervene.interrupt" for e in server.ws_json_events)
            )
            interrupt_count = sum(
                1 for e in server.ws_json_events if e.get("event") == "intervene.interrupt"
            )
            assert interrupt_count == 1

            # Subsequent reply completes cleanly once server responds normally again
            server.hold_speech_done = False
            on_air_gate.set()
            reply2 = session.say("reply after timeout", audio=_audio_ms(40))
            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            assert reply2.interrupted is False
            assert ("reply after timeout", False) in history_items
        finally:
            on_air_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
@pytest.mark.parametrize("wrapped", [True, False])
async def test_ws_loss_drain_close_winning_same_tick_race_completes_flushed_clip_non_interrupted(
    wrapped: bool,
) -> None:
    """When drain timeout and close task expire on the same tick and close runs first, a fully-played flushed clip still finishes non-interrupted and FlushSentinel continues on room audio."""
    from livekit.agents import FlushSentinel, llm as lk_llm, tts as lk_tts

    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    seg1_release_end = asyncio.Event()
    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        on_air_delay_s=0.0,
        hold_speech_done=True,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    class _FlushSentinelAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="test")
            self.segment_idx = 0

        async def llm_node(self, chat_ctx: Any, tools: Any, model_settings: Any) -> Any:
            yield "first part. "
            yield FlushSentinel()
            yield "second part."

        async def tts_node(self, text: Any, model_settings: Any) -> Any:
            idx = self.segment_idx
            self.segment_idx += 1
            async for _ in text:
                pass
            if idx == 0:
                yield _pcm_frame(ms=1000)
                await seg1_release_end.wait()
            else:
                yield _pcm_frame(ms=40)

    class _StubLLM(lk_llm.LLM):
        def chat(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

    class _StubTTS(lk_tts.TTS):
        def __init__(self) -> None:
            super().__init__(
                capabilities=lk_tts.TTSCapabilities(streaming=False),
                sample_rate=24_000,
                num_channels=1,
            )

        def synthesize(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

    session = AgentSession[Any](llm=_StubLLM(), tts=_StubTTS())
    history_items: list[tuple[str, bool]] = []

    def _on_item_added(ev: Any) -> None:
        if getattr(ev.item, "type", None) == "message":
            history_items.append((ev.item.text_content, bool(ev.item.interrupted)))

    session.on("conversation_item_added", _on_item_added)
    session_errors: list[ErrorEvent] = []
    session.on("error", session_errors.append)

    prev_sink = _DummyAudioOutput()
    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            if wrapped:
                await session.start(
                    _FlushSentinelAgent(),
                    room=cast(rtc.Room, room),
                    room_options=RoomOptions(audio_input=False, audio_output=True),
                )
            else:
                session.output.audio = prev_sink
                await session.start(_FlushSentinelAgent())

            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)

            assert session.output.audio is not None
            finished_events: list[Any] = []
            session.output.audio.on("playback_finished", finished_events.append)

            async def _seg1_audio() -> Any:
                yield _pcm_frame(ms=1000)
                await seg1_release_end.wait()

            async def _seg2_audio() -> Any:
                yield _pcm_frame(ms=40)

            reply = (
                session.generate_reply()
                if wrapped
                else session.say("first part.", audio=_seg1_audio())
            )
            await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)
            await _wait_until(
                lambda: (
                    avatar.audio_output is not None
                    and avatar.audio_output._active_clip is not None
                    and avatar.audio_output._active_clip.on_air_at is not None
                )
            )

            # Drop WS permanently before segment 1 flushes; segment 1 flushes and both
            # _drain_post_audio_end (waiter 0) and _drain_and_close_after_ws_loss (waiter 1) park on clock
            clock.advance(0.2)
            server.reject_ws_handshake = True
            await server._ws_connections[0].close(code=1011, message=b"ws permanently lost")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )
            seg1_release_end.set()
            await _wait_until(lambda: len(session_errors) == 1)
            await clock.wait_for_waiter(count=2)

            # Deterministically expire both waiters on the same advance, waking close task (waiter 1) FIRST
            # so AvatarSession.aclose() runs before finish_task wakes up
            finish_waiter_deadline, finish_waiter_ev = clock._event_waiters[0]
            close_waiter_deadline, close_waiter_ev = clock._event_waiters[1]
            clock._now = max(finish_waiter_deadline, close_waiter_deadline) + 1.0
            close_waiter_ev.set()
            await _wait_until(lambda: avatar._closed)
            finish_waiter_ev.set()

            await asyncio.wait_for(reply.wait_for_playout(), timeout=5.0)
            assert reply.interrupted is False
            assert len(finished_events) >= 1
            assert finished_events[0].interrupted is False
            assert finished_events[0].playback_position == pytest.approx(1.0, abs=0.05)
            if wrapped:
                assert len(finished_events) == 2
                assert finished_events[1].interrupted is False
                assert history_items == [("first part. second part.", False)]
                assert len(_FakeRoomAudioSource.instances[0].captured_frames) > 0
            else:
                assert history_items == [("first part.", False)]
                reply2 = session.say("second part.", audio=_seg2_audio())
                await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
                assert reply2.interrupted is False
                assert prev_sink.captured_frames == 1
                assert history_items == [("first part.", False), ("second part.", False)]
        finally:
            seg1_release_end.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_online_aclose_before_on_air_after_estimated_duration_still_interrupts_unheard_reply() -> (
    None
):
    """When WS is still online at the same generation and command.on_air never arrived, avatar.aclose() after estimated duration must still interrupt the unheard reply."""
    _FakeRoomAudioSource.instances.clear()
    on_air_gate = asyncio.Event()
    server = _MockIcosiaServer(
        on_air_gate=on_air_gate,
        hold_speech_done=True,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    history_items: list[tuple[str, bool]] = []

    def _on_item_added(ev: Any) -> None:
        if getattr(ev.item, "type", None) == "message":
            history_items.append((ev.item.text_content, bool(ev.item.interrupted)))

    session.on("conversation_item_added", _on_item_added)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0,
    )

    async def _audio_ms(ms: int) -> Any:
        yield _pcm_frame(ms=ms)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)

            assert session.output.audio is not None
            finished_events: list[Any] = []
            session.output.audio.on("playback_finished", finished_events.append)

            reply1 = session.say(
                "never went on air",
                audio=_audio_ms(1000),
                allow_interruptions=False,
            )
            await clock.wait_for_future_waiter()
            assert avatar.audio_output._active_clip is not None
            assert avatar.audio_output._active_clip.on_air_at is None

            # Advance past expected_on_air (5s) + duration (1s) + margin (0.5s), while WS stays online
            clock.advance(10.0)
            assert avatar.audio_output.active_clip_played_completely is False

            await avatar.aclose()
            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            assert reply1.interrupted is True
            assert len(finished_events) == 1
            assert finished_events[0].interrupted is True
            assert finished_events[0].playback_position == pytest.approx(0.0)
            assert history_items == []

            # Next reply plays cleanly on fallback room audio
            reply2 = session.say("reply 2 on room audio", audio=_audio_ms(40))
            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            assert reply2.interrupted is False
            assert history_items == [("reply 2 on room audio", False)]
        finally:
            on_air_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()


@pytest.mark.unit
async def test_ws_loss_drain_close_winning_same_tick_race_preserves_mid_speech_fallback() -> None:
    """When _drain_and_close_after_ws_loss wakes before _wait_for_reconnect_grace on the same tick with keepalive active, remaining mid-speech frames still route to room audio."""
    _FakeRoomAudioSource.instances.clear()
    first_chunk_ev = asyncio.Event()
    on_air_gate = asyncio.Event()
    release_frame2 = asyncio.Event()
    server = _MockIcosiaServer(
        on_audio_chunk_received=first_chunk_ev.set,
        on_air_gate=on_air_gate,
        hold_speech_done=True,
    )
    base_url = await server.start()
    lk_key = "devkey_123456"
    lk_secret = "secret_abcdefghijklmnopqrstuvwxyz_0123456789"
    room, _, _ = _make_publishable_room()

    session = AgentSession[Any]()
    history_items: list[tuple[str, bool]] = []

    def _on_item_added(ev: Any) -> None:
        if getattr(ev.item, "type", None) == "message":
            history_items.append((ev.item.text_content, bool(ev.item.interrupted)))

    session.on("conversation_item_added", _on_item_added)
    session_errors: list[ErrorEvent] = []
    session.on("error", session_errors.append)

    avatar = AvatarSession(
        api_key=server.expected_api_key,
        base_url=base_url,
        keepalive_interval_s=0.01,
    )

    async def _reply1_audio() -> Any:
        yield _pcm_frame(ms=100)
        await release_frame2.wait()
        yield _pcm_frame(ms=40)

    async def _reply2_audio() -> Any:
        yield _pcm_frame(ms=40)

    with (
        patch("livekit.rtc.AudioSource", _FakeRoomAudioSource),
        patch(
            "livekit.rtc.LocalAudioTrack.create_audio_track", side_effect=_fake_create_audio_track
        ),
    ):
        try:
            await session.start(
                Agent(instructions="test"),
                room=cast(rtc.Room, room),
                room_options=RoomOptions(audio_input=False, audio_output=True),
            )
            await avatar.start(
                session,
                cast(rtc.Room, room),
                livekit_url="wss://example.livekit.cloud",
                livekit_api_key=lk_key,
                livekit_api_secret=lk_secret,
            )
            assert avatar._controller is not None
            avatar._controller._reconnect_base_delay_s = 0.005
            assert avatar.audio_output is not None
            clock = _FakeClock(1000.0)
            clock.install(avatar.audio_output)

            finished_events: list[Any] = []
            avatar.audio_output.on("playback_finished", finished_events.append)

            reply1 = session.say("mid speech reply", audio=_reply1_audio())
            await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)

            server.reject_ws_handshake = True
            await server._ws_connections[0].close(code=1011, message=b"ws permanently lost")
            await _wait_until(
                lambda: avatar._controller is not None and not avatar._controller.is_ready
            )
            # Wait until close drain task registers first, then release frame 2 so
            # _drain_and_close_after_ws_loss is waiter 0 and _wait_for_reconnect_grace is waiter 1.
            await _wait_until(lambda: len(session_errors) == 1)
            await clock.wait_for_waiter(count=1)
            release_frame2.set()
            await clock.wait_for_waiter(count=2)

            # Deterministically expire both waiters on the same tick with close task (waiter 0) first,
            # while _keepalive_task takes an extra turn to cancel (e.g. mid HTTP request).
            assert avatar._keepalive_task is not None
            orig_keepalive = avatar._keepalive_task
            keepalive_release = asyncio.Event()

            async def _slow_cancelling_keepalive() -> None:
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                    keepalive_release.set()
                    raise

            orig_keepalive.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await orig_keepalive
            avatar._keepalive_task = asyncio.create_task(_slow_cancelling_keepalive())
            await _yield_loop()

            close_deadline, close_ev = clock._event_waiters[0]
            grace_deadline, grace_ev = clock._event_waiters[1]
            clock._now = max(close_deadline, grace_deadline) + 1.0
            close_ev.set()
            grace_ev.set()

            await asyncio.wait_for(reply1.wait_for_playout(), timeout=5.0)
            assert reply1.interrupted is False
            assert len(finished_events) == 1
            assert finished_events[0].interrupted is False
            assert len(_FakeRoomAudioSource.instances[0].captured_frames) > 0
            assert history_items == [("mid speech reply", False)]

            await _wait_until(lambda: "sess_1" not in server.active_sessions)
            frames_before = len(_FakeRoomAudioSource.instances[0].captured_frames)
            reply2 = session.say("next reply", audio=_reply2_audio())
            await asyncio.wait_for(reply2.wait_for_playout(), timeout=5.0)
            assert reply2.interrupted is False
            assert len(_FakeRoomAudioSource.instances[0].captured_frames) > frames_before
        finally:
            release_frame2.set()
            on_air_gate.set()
            await avatar.aclose()
            await session.aclose()
            await server.stop()
