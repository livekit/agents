"""Local Atmee API, speech server and LiveKit room doubles for plugin tests."""

from __future__ import annotations

import asyncio
import base64
import json
import re
from collections import defaultdict, deque
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, TypeVar

import aiohttp
from aiohttp import web

from livekit import rtc
from livekit.agents import APIConnectOptions
from livekit.agents.llm import AgentHandoff
from livekit.agents.voice.events import ConversationItemAddedEvent
from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities
from livekit.plugins import atmee
from livekit.plugins.atmee import AtmeeAPI

_Resource = TypeVar("_Resource", atmee.AvatarSession, atmee.TTS)

AVATAR_ID = "0f0e0d0c-0b0a-4908-8706-050403020100"
SPEECH = "/v1/speech_sessions"
FAST = APIConnectOptions(max_retry=1, retry_interval=0.0, timeout=5.0)


def make_avatar(**kwargs: Any) -> atmee.AvatarSession:
    kwargs.setdefault("conn_options", FAST)
    return atmee.AvatarSession(avatar_id=AVATAR_ID, **kwargs)


def renderer(sid: str) -> SimpleNamespace:
    return SimpleNamespace(identity="atmee-avatar-agent", sid=sid)


def delivery(
    d: int, samples: int = 2400, *, reply_id: str | None = None, words: Any = None, end: bool = True
) -> list[dict[str, Any]]:
    """What a speech server sends for one delivery of ``samples`` of silence: its start,
    its audio, its words' timings and its end."""
    start = {"type": "causeur.playback.start", "delivery_id": d, "playback_id": 100 + d}
    start.update(start_sample=0, sample_rate=24000)
    if reply_id is not None:
        start["reply_id"] = reply_id
    pcm = base64.b64encode(bytes(2 * samples)).decode()
    audio = {"type": "causeur.playback.audio", "delivery_id": d, "offset_samples": 0, "delta": pcm}
    messages = [start, audio]
    if words is not None:
        words = {"reply_id": reply_id, "playback_id": 100 + d, "words": words}
        messages.append({"type": "causeur.text.words", **words})
    if end:
        messages.append({"type": "causeur.playback.end", "delivery_id": d})
    return messages


class FakeAtmee:
    """A scripted Atmee API: answers each (method, path) from a queue, an unscripted end
    with 200, and records every request. ``/ws`` is a speech server that answers
    ``session.start`` and then sends ``after_start``, unless ``on_ws`` answers each message;
    objects registered with :meth:`keep` are closed at the end of the test."""

    def __init__(self) -> None:
        self.requests: list[SimpleNamespace] = []
        self.answers: dict[tuple[str, str], deque[dict[str, Any]]] = defaultdict(deque)
        self.session: aiohttp.ClientSession
        self.url = ""
        self.after_start: list[dict[str, Any]] = []
        self.on_ws: Callable[[web.WebSocketResponse, dict[str, Any]], Any] | None = None
        self.sockets: list[web.WebSocketResponse] = []
        self.ws_by_socket: list[list[dict[str, Any]]] = []
        self.kept: list[atmee.AvatarSession | atmee.TTS] = []

    @property
    def ws_received(self) -> list[dict[str, Any]]:
        return [event for received in self.ws_by_socket for event in received]

    def script(
        self, method: str, path: str, status: int, payload: Any = None, *, times: int = 1, **kw: Any
    ) -> None:
        """Queue an answer; ``kw`` takes ``body`` (text), ``headers``, ``gate``
        (an event to wait for) and ``chunks`` (a body sent in parts)."""
        self.answers[(method, path)].extend([{"status": status, "payload": payload, **kw}] * times)

    def reserve(self, session_id: str, *, gate: asyncio.Event | None = None, **extra: Any) -> None:
        """Queue the answer to the next speech session reservation."""
        url = self.url.replace("http", "ws", 1) + "/ws"
        reserved = {"sessionId": session_id, "url": url, "token": f"tok-{session_id}", **extra}
        self.script("POST", SPEECH, 201, {"actualDurationSeconds": 600, **reserved}, gate=gate)

    def calls(self, method: str, path: str) -> list[SimpleNamespace]:
        return [r for r in self.requests if (r.method, r.path) == (method, path)]

    def keep(self, obj: _Resource) -> _Resource:
        self.kept.append(obj)
        return obj

    def api(self) -> AtmeeAPI:
        return AtmeeAPI(session=self.session, conn_options=FAST)

    def avatar(self, **kwargs: Any) -> atmee.AvatarSession:
        return self.keep(make_avatar(http_session=self.session, **kwargs))

    def voice(self, avatar_id: str = AVATAR_ID, **kwargs: Any) -> atmee.TTS:
        return self.keep(atmee.TTS(avatar_id=avatar_id, http_session=self.session, **kwargs))

    async def answer_start(self, ws: web.WebSocketResponse, **session: Any) -> None:
        session = {"id": "live_x", **session}
        await ws.send_json({"type": "session.started", "session": session})
        for message in self.after_start:
            await ws.send_json(message)

    async def answer_close(self, ws: web.WebSocketResponse) -> None:
        await ws.send_json({"type": "session.closed", "reason": "client_closed"})
        await ws.close()

    async def handle(self, request: web.Request) -> web.StreamResponse:
        call = SimpleNamespace(
            method=request.method, path=request.path, query=dict(request.query), json=None
        )
        call.headers, call.form = dict(request.headers), None
        self.requests.append(call)
        if request.path == "/ws":
            return await self.serve_ws(request)
        if request.content_type == "application/json":
            call.json = await request.json()
        elif request.content_type == "multipart/form-data":
            form = await request.post()
            call.form = {
                k: (v.file.read() if isinstance(v, web.FileField) else v) for k, v in form.items()
            }
        if not (queue := self.answers.get((request.method, request.path))):
            if request.method == "POST" and request.path.endswith("/end"):
                return web.json_response({})
            return web.json_response({"error": "unscripted"}, status=404)
        a = queue.popleft()
        if gate := a.get("gate"):
            await gate.wait()
        if chunks := a.get("chunks"):
            response = web.StreamResponse(status=a["status"], headers=a.get("headers"))
            await response.prepare(request)
            for chunk in chunks:
                await response.write(chunk)
                await asyncio.sleep(0.005)
            await response.write_eof()
            return response
        if a["payload"] is not None:
            return web.json_response(a["payload"], status=a["status"], headers=a.get("headers"))
        return web.Response(status=a["status"], text=a.get("body", ""), headers=a.get("headers"))

    async def serve_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.sockets.append(ws)
        received: list[dict[str, Any]] = []
        self.ws_by_socket.append(received)
        async for msg in ws:
            event = json.loads(msg.data)
            received.append(event)
            if self.on_ws is not None:
                await self.on_ws(ws, event)
            elif event["type"] == "session.start":
                await self.answer_start(ws)
            elif event["type"] == "session.close":
                await self.answer_close(ws)
        return ws


class FakeRoom(rtc.EventEmitter[str]):
    """A room that records renderer RPCs and starts disconnected."""

    name = "dev-room-42"

    def __init__(self) -> None:
        super().__init__()
        self.connected = False
        self.remote_participants: dict[str, Any] = {}
        self.rpcs: list[tuple[str, str, Any]] = []
        handlers: dict[str, Any] = {}
        self.local_participant = SimpleNamespace(
            identity="my-agent",
            perform_rpc=self._rpc,
            track_publications={},
            _rpc_handlers=handlers,
            register_rpc_method=handlers.__setitem__,
        )

    def isconnected(self) -> bool:
        return self.connected

    def connect(self) -> None:
        self.connected = True
        self.emit("connection_state_changed", rtc.ConnectionState.CONN_CONNECTED)

    def publish_video(self) -> None:
        participant = renderer("PA_1")
        participant.state = rtc.ParticipantState.PARTICIPANT_STATE_ACTIVE
        video = SimpleNamespace(kind=rtc.TrackKind.KIND_VIDEO)
        participant.track_publications = {"video": video}
        self.remote_participants[participant.identity] = participant
        self.emit("track_published", video, participant)

    async def _rpc(self, *, destination_identity: str, method: str, payload: str, **_: Any) -> str:
        self.rpcs.append((destination_identity, method, json.loads(payload or "null")))
        return '{"accepted": true}'

    def prompts(self) -> list[tuple[str, int, int]]:
        return [(b["mode"], b["session"], b["seq"]) for _, _, b in self.rpcs]


class FakeOutput:
    """An agent session's output with no wrappers: replacing the tail replaces it all."""

    def __init__(self, audio: Any = None) -> None:
        self.audio = audio
        self.audio_tails: list[Any] = []

    def replace_audio_tail(self, sink: Any) -> None:
        self.audio_tails.append(sink)
        self.audio = sink


class FakeAgentSession(rtc.EventEmitter[str]):
    """An agent session whose current agent, once :meth:`hand_off` names one, may bring
    its own TTS."""

    def __init__(self, output: Any = None) -> None:
        super().__init__()
        self.output = output if output is not None else FakeOutput()
        self.audio_tails: list[Any] = getattr(self.output, "audio_tails", [])
        self.tts: Any = None
        self.agent: Any = None

    @property
    def current_agent(self) -> Any:
        if self.agent is None:
            raise RuntimeError("VoiceAgent isn't running")
        return self.agent

    def hand_off(self, tts: Any) -> None:
        self.agent = SimpleNamespace(tts=tts)
        item = AgentHandoff(old_agent_id=None, new_agent_id="next")
        self.emit("conversation_item_added", ConversationItemAddedEvent(item=item))


class Sink(AudioOutput):
    """A sink that plays nothing and reports nothing, like the room's own audio."""

    def __init__(self, label: str = "room", next_in_chain: AudioOutput | None = None) -> None:
        capabilities = AudioOutputCapabilities(pause=True)
        super().__init__(label=label, capabilities=capabilities, next_in_chain=next_in_chain)

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)

    def flush(self) -> None:
        super().flush()

    def clear_buffer(self) -> None:
        pass


class FakeSpeechServer:
    """A text-mode speech server as the plugin sees it: each reply, once done, plays as one
    delivery of 2400 samples with its words timed (none while ``hold``). A delivery's
    transcript ends once the client acknowledges it finished; a cancel clears it.
    ``violations`` are acknowledgments it would fail the session for."""

    def __init__(self, fake: FakeAtmee) -> None:
        fake.on_ws = self.handle
        self.fake, self.hold = fake, False
        self.ws: Any = None
        self.acks: list[dict[str, Any]] = []
        self.violations: list[str] = []
        self.texts: dict[str, str] = defaultdict(str)
        self.sent: dict[int, dict[str, Any]] = {}
        self.playing: dict[int, str] = {}  # deliveries not yet finished, by reply id
        self.cancelled: list[Any] = []

    def check(self, ack: dict[str, Any]) -> None:
        """The server's rules for a playback acknowledgment."""
        d = self.sent.get(ack["delivery_id"])
        if d is None:
            return  # late or duplicate: ignored
        if ack["playback_id"] != d["playback_id"] or ack["start_sample"] != 0:
            self.violations.append("identity mismatch")
        if ack["status"] != "finished":
            return
        played, source = ack.get("played_samples"), ack.get("position_source")
        if source not in ("renderer_reported", "not_submitted"):
            self.violations.append(f"position source {source}")
        if type(played) is not int or played < 0 or played > 2400:
            self.violations.append(f"played {played} of 2400")
        if source == "not_submitted" and played != 0:
            self.violations.append("unsubmitted audio played")
        interrupted = ack.get("interrupted")
        if not d["clearing"] and (not d["ended"] or interrupted):
            self.violations.append("unexpected completion")
        if not interrupted and played != 2400:
            self.violations.append("incomplete natural completion")

    async def handle(self, ws: web.WebSocketResponse, event: dict[str, Any]) -> None:
        kind = event["type"]
        if kind == "session.start":
            self.ws = ws
            await self.fake.answer_start(ws)
        elif kind == "session.close":
            await self.fake.answer_close(ws)
        elif kind == "causeur.text.delta":
            self.texts[event["reply_id"]] += event["delta"]
        elif kind == "causeur.text.done" and not self.hold:
            if self.playing:
                self.violations.append("next sentence requested before playback was acknowledged")
            said = re.sub(r"\s*\[[^\[\]]*\]\s*", " ", self.texts[event["reply_id"]]).strip()
            await self.say(said, reply_id=event["reply_id"])
        elif kind == "causeur.playback.ack":
            self.acks.append(event)
            self.check(event)
            d = event["delivery_id"]
            if event["status"] == "finished" and d in self.playing:
                reply_id = self.playing.pop(d)
                end = {"type": "causeur.playback.transcript_end", "reply_id": reply_id}
                await ws.send_json(end)
        elif kind == "playback.cancel":
            cancelled = event["reply_id"]
            self.cancelled.append(cancelled)
            for d, reply_id in list(self.playing.items()):
                if cancelled == reply_id:
                    await self.clear(d)

    async def say(self, text: str, *, reply_id: str) -> int:
        d = len(self.sent) + 1
        self.playing[d] = reply_id
        self.sent[d] = {"playback_id": 100 + d, "ended": True, "clearing": False}
        words = [{"text": text, "start_sample": 0, "end_sample": 2400}]
        for message in delivery(d, reply_id=reply_id, words=words):
            await self.ws.send_json(message)
        return d

    async def clear(self, d: int) -> None:
        self.sent[d]["clearing"] = True
        await self.ws.send_json({"type": "causeur.playback.clear", "delivery_id": d})
