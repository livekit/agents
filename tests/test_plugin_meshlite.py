"""Offline tests: a fake room stands in for the LiveKit SDK and a local HTTP
server stands in for the MeshLite control plane.

They check that the agent starts the MeshLite session, hands it to the
visitor page only, and speaks exactly the protocol the MeshLite web SDK
implements (attachLiveKit).
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from types import SimpleNamespace

import pytest
from aiohttp import ClientSession, web

from livekit import rtc
from livekit.agents import ConversationItemAddedEvent, llm
from livekit.agents.voice.avatar import DataStreamAudioOutput
from livekit.plugins import meshlite
from livekit.plugins.meshlite import avatar as avatar_module

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
async def _stop_output_start_tasks():
    # DataStreamAudioOutput has no close (see the TODO in its capture_frame):
    # its start task waits for the visitor for the life of the room. A test
    # room never closes, so stop that task before the leaked-task check.
    yield
    pending = [
        task
        for task in asyncio.all_tasks()
        if not task.done()
        and getattr(task.get_coro(), "__qualname__", "").endswith(
            "DataStreamAudioOutput._start_task"
        )
    ]
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)


STANDARD = rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD
AGENT = rtc.ParticipantKind.PARTICIPANT_KIND_AGENT
ACTIVE = rtc.ParticipantState.PARTICIPANT_STATE_ACTIVE

SECRET = "ml_sk_test_SecretValueForTests01"
PUBLISHABLE = "ml_pk_test_PublishableValue02"
ORIGIN = "https://www.example.com"


class FakeWriter:
    def __init__(self, options: dict) -> None:
        self.options = options
        self.chunks: list[bytes] = []
        self.closed = False

    async def write(self, data: bytes) -> None:
        self.chunks.append(bytes(data))

    async def aclose(self) -> None:
        self.closed = True


class FakeLocalParticipant:
    identity = "agent-1"
    kind = AGENT

    def __init__(self) -> None:
        self._rpc_handlers: dict = {}
        self.streams: list[FakeWriter] = []
        self.rpcs: list[dict] = []
        self.rpc_result = "ok"

    def register_rpc_method(self, name, handler) -> None:
        self._rpc_handlers[name] = handler

    def unregister_rpc_method(self, name) -> None:
        self._rpc_handlers.pop(name, None)

    async def stream_bytes(self, **options) -> FakeWriter:
        writer = FakeWriter(options)
        self.streams.append(writer)
        return writer

    async def perform_rpc(self, **options) -> str:
        self.rpcs.append(options)
        if isinstance(self.rpc_result, Exception):
            raise self.rpc_result
        return self.rpc_result


class FakeRoom:
    name = "room-1"

    def __init__(self, connected: bool = True) -> None:
        self.connected = connected
        self.local_participant = FakeLocalParticipant()
        self.remote_participants: dict = {}
        self._handlers: dict[str, list] = {}

    def isconnected(self) -> bool:
        return self.connected

    def on(self, event, callback=None):
        self._handlers.setdefault(event, []).append(callback)
        return callback

    def off(self, event, callback) -> None:
        if callback in self._handlers.get(event, []):
            self._handlers[event].remove(callback)

    def emit(self, event, *args) -> None:
        for callback in list(self._handlers.get(event, [])):
            callback(*args)

    def join(self, identity: str, kind=STANDARD):
        participant = SimpleNamespace(identity=identity, kind=kind, state=ACTIVE)
        self.remote_participants[identity] = participant
        self.emit("participant_connected", participant)
        self.emit("participant_active", participant)
        return participant

    def rpc(self, method: str, caller: str, payload: str = ""):
        handler = self.local_participant._rpc_handlers[method]
        return handler(
            rtc.RpcInvocationData(
                request_id=uuid.uuid4().hex,
                caller_identity=caller,
                payload=payload,
                response_timeout=15.0,
            )
        )


class FakeOutput:
    def __init__(self) -> None:
        self.audio = None

    def replace_audio_tail(self, sink) -> None:
        self.audio = sink


class FakeSession:
    def __init__(self) -> None:
        self.output = FakeOutput()
        self._handlers: dict[str, list] = {}
        self.metrics: list = []

    def on(self, event, callback=None):
        self._handlers.setdefault(event, []).append(callback)
        return callback

    def off(self, event, callback) -> None:
        self._handlers[event].remove(callback)

    def emit(self, event, *args) -> None:
        if event == "metrics_collected":
            self.metrics.append(args[0].metrics)
        for callback in list(self._handlers.get(event, [])):
            callback(*args)

    def say(self, text: str, role: str = "assistant") -> None:
        item = llm.ChatMessage(role=role, content=[text])
        self.emit("conversation_item_added", ConversationItemAddedEvent(item=item))


class FakeMeshLite:
    """Local stand-in for POST /api/v1/client-sessions."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.status = 201
        self.reply: dict = {}
        self.delay = 0.0

    async def handler(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.requests.append({"headers": dict(request.headers), "body": body})
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.status != 201:
            return web.json_response(self.reply, status=self.status)
        n = len(self.requests)
        return web.json_response(
            {
                "object": "client_session",
                "sessionToken": f"token-{n}",
                "expiresAt": "2026-12-01T00:02:00Z",
            },
            status=201,
        )


@pytest.fixture
async def meshlite_api():
    fake = FakeMeshLite()
    app = web.Application()
    app.router.add_post("/api/v1/client-sessions", fake.handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    fake.url = f"http://127.0.0.1:{port}"
    yield fake
    await runner.cleanup()


@pytest.fixture(autouse=True)
def no_min_interval(monkeypatch):
    monkeypatch.setattr(avatar_module, "_TOKEN_MIN_INTERVAL", 0.0)


def visitor() -> str:
    # The agents SDK keeps playback handlers per caller identity at class level.
    return f"visitor-{uuid.uuid4().hex[:8]}"


def make(api_url: str = "http://127.0.0.1:9", **options) -> meshlite.AvatarSession:
    settings: dict = {
        "api_key": SECRET,
        "publishable_key": PUBLISHABLE,
        "origin": ORIGIN,
        "api_url": api_url,
    }
    settings.update(options)
    return meshlite.AvatarSession(**settings)


def frame(samples: int = 240, rate: int = 24000) -> rtc.AudioFrame:
    return rtc.AudioFrame.create(rate, 1, samples)


async def started(api_url: str = "http://127.0.0.1:9", **options):
    room, session, identity = FakeRoom(), FakeSession(), options.pop("visitor_identity", visitor())
    avatar = make(api_url, visitor_identity=identity, **options)
    await avatar.start(session, room)
    return avatar, room, session, identity


# -- configuration -------------------------------------------------------------


def test_keys_and_origin_are_required(monkeypatch) -> None:
    for name in ("MESHLITE_API_KEY", "MESHLITE_PUBLISHABLE_KEY", "MESHLITE_ORIGIN"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="MESHLITE_API_KEY"):
        meshlite.AvatarSession(publishable_key=PUBLISHABLE, origin=ORIGIN)
    with pytest.raises(ValueError, match="MESHLITE_PUBLISHABLE_KEY"):
        meshlite.AvatarSession(api_key=SECRET, origin=ORIGIN)
    with pytest.raises(ValueError, match="MESHLITE_ORIGIN"):
        meshlite.AvatarSession(api_key=SECRET, publishable_key=PUBLISHABLE)
    with pytest.raises(ValueError, match="secret key"):
        meshlite.AvatarSession(api_key=PUBLISHABLE, publishable_key=PUBLISHABLE, origin=ORIGIN)


async def test_settings_come_from_the_environment(meshlite_api, monkeypatch) -> None:
    monkeypatch.setenv("MESHLITE_API_KEY", SECRET)
    monkeypatch.setenv("MESHLITE_PUBLISHABLE_KEY", PUBLISHABLE)
    monkeypatch.setenv("MESHLITE_ORIGIN", "https://WWW.Example.com/")
    monkeypatch.setenv("MESHLITE_API_URL", meshlite_api.url)
    room, identity = FakeRoom(), visitor()
    avatar = meshlite.AvatarSession(visitor_identity=identity)
    assert avatar.provider == "meshlite"
    await avatar.start(FakeSession(), room)
    await room.rpc(meshlite.SESSION_TOKEN_RPC, identity)
    request = meshlite_api.requests[0]
    assert request["headers"]["Authorization"] == f"Bearer {SECRET}"
    assert request["body"]["origin"] == "https://www.example.com"
    await avatar.aclose()


@pytest.mark.parametrize(
    "origin",
    [
        "https://www.example.com/page",
        "https://www.example.com?x=1",
        "http://www.example.com",
        "https://user:pass@www.example.com",
        "https://@www.example.com",
        "https://www.example.com:abc",
        "ftp://www.example.com",
        "www.example.com",
        "*",
    ],
)
def test_origin_must_be_an_exact_https_origin(origin: str) -> None:
    with pytest.raises(ValueError, match="origin"):
        make(origin=origin)


@pytest.mark.parametrize(
    ("origin", "sent"),
    [
        ("https://www.example.com:443", "https://www.example.com"),
        ("https://www.example.com:8443/", "https://www.example.com:8443"),
        ("http://[::1]:8080", "http://[::1]:8080"),
    ],
)
def test_origin_is_written_as_browsers_send_it(origin: str, sent: str) -> None:
    assert avatar_module.normalize_origin(origin) == sent


def test_local_http_origin_is_accepted_for_tests() -> None:
    make(origin="http://localhost:8080")  # does not raise


def test_secret_key_never_travels_in_clear_text() -> None:
    with pytest.raises(ValueError, match="https"):
        make(api_url="http://console.meshlite.io")


def test_constructor_validates_options() -> None:
    with pytest.raises(ValueError):
        make(visitor_identity="  ")
    with pytest.raises(ValueError):
        make(sample_rate=4000)
    with pytest.raises(ValueError):
        make(sample_rate=True)
    with pytest.raises(ValueError):
        make(clear_buffer_timeout=-1)
    with pytest.raises(ValueError):
        make(language="not a language")
    with pytest.raises(ValueError):
        make(max_session_tokens=0)


def test_avatar_identity_is_never_the_visitor() -> None:
    avatar = make(visitor_identity="visitor-x")
    # Reserved name: the base cleanup removes the avatar participant, and
    # MeshLite has none; it must never remove the visitor.
    assert avatar.avatar_identity == "meshlite-avatar"
    assert avatar.avatar_identity != avatar.visitor_identity


# -- start -------------------------------------------------------------------


async def test_start_routes_voice_and_offers_the_session_to_the_page() -> None:
    avatar, room, session, identity = await started()
    await asyncio.sleep(0)  # playback RPC handlers are registered on the next loop turn
    output = session.output.audio
    assert isinstance(output, DataStreamAudioOutput)
    assert output.sample_rate == meshlite.DEFAULT_SAMPLE_RATE
    assert output.can_pause is False
    handlers = room.local_participant._rpc_handlers
    assert meshlite.SESSION_TOKEN_RPC in handlers
    assert "lk.playback_finished" in handlers
    assert "lk.playback_started" in handlers
    await avatar.aclose()


async def test_discovers_first_standard_participant() -> None:
    room, session = FakeRoom(), FakeSession()
    room.join("other-agent", kind=AGENT)
    avatar = make()
    task = asyncio.create_task(avatar.start(session, room))
    await asyncio.sleep(0.01)
    assert not task.done(), "an agent participant is not a visitor"
    identity = visitor()
    room.join(identity)
    await asyncio.wait_for(task, 1)
    assert avatar.visitor_identity == identity
    await avatar.aclose()


async def test_discovery_needs_a_connected_room() -> None:
    avatar, session = make(), FakeSession()
    with pytest.raises(RuntimeError, match="connect"):
        await avatar.start(session, FakeRoom(connected=False))
    with pytest.raises(RuntimeError, match="connect"):
        await make(visitor_identity="visitor-x").start(session, FakeRoom(connected=False))
    assert session._handlers == {}  # nothing is left behind for a retry
    room, identity = FakeRoom(), visitor()
    room.join(identity)
    await avatar.start(FakeSession(), room)
    assert avatar.visitor_identity == identity
    await avatar.aclose()


async def test_start_twice_is_refused() -> None:
    avatar, room, session, _ = await started()
    with pytest.raises(RuntimeError, match="once"):
        await avatar.start(session, room)
    await avatar.aclose()


# -- session token -------------------------------------------------------------


async def test_agent_creates_the_session_and_hands_it_to_the_visitor(meshlite_api) -> None:
    avatar, room, _, identity = await started(meshlite_api.url, avatar_id="av-123", language="en")
    reply = json.loads(await room.rpc(meshlite.SESSION_TOKEN_RPC, identity, "{}"))
    assert reply == {"sessionToken": "token-1", "expiresAt": "2026-12-01T00:02:00Z"}
    [request] = meshlite_api.requests
    assert request["headers"]["Authorization"] == f"Bearer {SECRET}"
    assert request["body"] == {
        "publishableKey": PUBLISHABLE,
        "origin": ORIGIN,
        "audio": "livekit",
        "avatar": "av-123",
        "conversation": {"language": "en"},
    }
    await avatar.aclose()


async def test_page_cannot_choose_origin_or_avatar(meshlite_api) -> None:
    avatar, room, _, identity = await started(meshlite_api.url)
    forged = json.dumps({"origin": "https://evil.example", "avatar": "av-other", "audio": "track"})
    await room.rpc(meshlite.SESSION_TOKEN_RPC, identity, forged)
    body = meshlite_api.requests[0]["body"]
    assert body == {"publishableKey": PUBLISHABLE, "origin": ORIGIN, "audio": "livekit"}
    await avatar.aclose()


async def test_only_the_visitor_gets_a_session(meshlite_api) -> None:
    avatar, room, _, _ = await started(meshlite_api.url)
    with pytest.raises(rtc.RpcError) as refused:
        await room.rpc(meshlite.SESSION_TOKEN_RPC, "another-participant", "{}")
    assert refused.value.code == meshlite.SESSION_FAILED_ERROR
    assert meshlite_api.requests == []
    await avatar.aclose()


async def test_session_count_is_capped(meshlite_api) -> None:
    avatar, room, _, identity = await started(meshlite_api.url, max_session_tokens=2)
    await room.rpc(meshlite.SESSION_TOKEN_RPC, identity)
    await room.rpc(meshlite.SESSION_TOKEN_RPC, identity)
    with pytest.raises(rtc.RpcError) as refused:
        await room.rpc(meshlite.SESSION_TOKEN_RPC, identity)
    assert refused.value.code == meshlite.SESSION_LIMIT_ERROR
    assert len(meshlite_api.requests) == 2
    await avatar.aclose()


async def test_requests_are_paced(meshlite_api, monkeypatch) -> None:
    monkeypatch.setattr(avatar_module, "_TOKEN_MIN_INTERVAL", 60.0)
    avatar, room, _, identity = await started(meshlite_api.url)
    await room.rpc(meshlite.SESSION_TOKEN_RPC, identity)
    with pytest.raises(rtc.RpcError) as refused:
        await room.rpc(meshlite.SESSION_TOKEN_RPC, identity)
    assert refused.value.code == meshlite.SESSION_BUSY_ERROR
    await avatar.aclose()


async def test_one_request_at_a_time(meshlite_api) -> None:
    meshlite_api.delay = 0.1
    avatar, room, _, identity = await started(meshlite_api.url)
    first = asyncio.ensure_future(room.rpc(meshlite.SESSION_TOKEN_RPC, identity))
    await asyncio.sleep(0.02)
    with pytest.raises(rtc.RpcError) as refused:
        await room.rpc(meshlite.SESSION_TOKEN_RPC, identity)
    assert refused.value.code == meshlite.SESSION_BUSY_ERROR
    assert json.loads(await first)["sessionToken"] == "token-1"
    await avatar.aclose()


async def test_refusal_is_reported_without_secrets(meshlite_api, caplog) -> None:
    meshlite_api.status = 403
    meshlite_api.reply = {
        "error": {"code": "ORIGIN_NOT_ALLOWED", "message": "no", "retryable": False}
    }
    avatar, room, _, identity = await started(meshlite_api.url)
    with caplog.at_level(logging.DEBUG, logger="livekit.plugins.meshlite"):
        with pytest.raises(rtc.RpcError) as refused:
            await room.rpc(meshlite.SESSION_TOKEN_RPC, identity)
    assert refused.value.code == meshlite.SESSION_FAILED_ERROR
    assert json.loads(refused.value.data) == {"code": "ORIGIN_NOT_ALLOWED", "retryable": False}
    logged = [str(record.__dict__) for record in caplog.records]  # "extra" fields included
    assert logged and not any(SECRET in record for record in logged)
    assert SECRET not in str(refused.value.data)
    # The page can still get a session once MeshLite accepts it.
    meshlite_api.status = 201
    assert json.loads(await room.rpc(meshlite.SESSION_TOKEN_RPC, identity))["sessionToken"]
    await avatar.aclose()


async def test_failed_requests_are_paced(meshlite_api, monkeypatch) -> None:
    monkeypatch.setattr(avatar_module, "_TOKEN_MIN_INTERVAL", 60.0)
    meshlite_api.status = 500
    avatar, room, _, identity = await started(meshlite_api.url)
    codes = []
    for _ in range(3):
        with pytest.raises(rtc.RpcError) as refused:
            await room.rpc(meshlite.SESSION_TOKEN_RPC, identity)
        codes.append(refused.value.code)
    assert codes == [
        meshlite.SESSION_FAILED_ERROR,
        meshlite.SESSION_BUSY_ERROR,
        meshlite.SESSION_BUSY_ERROR,
    ]
    assert len(meshlite_api.requests) == 1
    await avatar.aclose()


async def test_failed_requests_count_toward_the_cap(meshlite_api) -> None:
    meshlite_api.status = 500
    avatar, room, _, identity = await started(meshlite_api.url, max_session_tokens=2)
    codes = []
    for _ in range(3):
        with pytest.raises(rtc.RpcError) as refused:
            await room.rpc(meshlite.SESSION_TOKEN_RPC, identity)
        codes.append(refused.value.code)
    assert codes == [
        meshlite.SESSION_FAILED_ERROR,
        meshlite.SESSION_FAILED_ERROR,
        meshlite.SESSION_LIMIT_ERROR,
    ]
    assert len(meshlite_api.requests) == 2
    await avatar.aclose()


async def test_unreachable_control_plane_is_retryable() -> None:
    avatar, room, _, identity = await started("http://127.0.0.1:9")
    with pytest.raises(rtc.RpcError) as refused:
        await room.rpc(meshlite.SESSION_TOKEN_RPC, identity)
    assert json.loads(refused.value.data) == {"code": "NETWORK", "retryable": True}
    await avatar.aclose()


async def test_a_closed_http_session_is_reported(meshlite_api) -> None:
    http = ClientSession()
    await http.close()
    avatar, room, _, identity = await started(meshlite_api.url, http_session=http)
    with pytest.raises(rtc.RpcError) as refused:
        await room.rpc(meshlite.SESSION_TOKEN_RPC, identity)
    assert refused.value.code == meshlite.SESSION_FAILED_ERROR
    await avatar.aclose()


async def test_no_session_is_handed_after_close(meshlite_api) -> None:
    meshlite_api.delay = 0.05
    avatar, room, _, identity = await started(meshlite_api.url)
    request = asyncio.ensure_future(room.rpc(meshlite.SESSION_TOKEN_RPC, identity))
    await asyncio.sleep(0.02)
    await avatar.aclose()
    with pytest.raises(rtc.RpcError) as refused:
        await request
    assert refused.value.code == meshlite.SESSION_FAILED_ERROR


async def test_closing_an_avatar_keeps_the_offer_of_the_next_one() -> None:
    first, room, session, identity = await started()
    second = make(visitor_identity=identity)
    await second.start(session, room)
    await first.aclose()
    handlers = room.local_participant._rpc_handlers
    assert handlers[meshlite.SESSION_TOKEN_RPC] == second._on_session_token
    await second.aclose()
    assert meshlite.SESSION_TOKEN_RPC not in handlers


async def test_wait_for_join_resolves_when_the_page_got_its_session(meshlite_api) -> None:
    avatar, room, session, identity = await started(meshlite_api.url)
    with pytest.raises(asyncio.TimeoutError):
        await avatar.wait_for_join(timeout=0.02)
    await room.rpc(meshlite.SESSION_TOKEN_RPC, identity)
    await avatar.wait_for_join(timeout=1)
    [joined] = [m for m in session.metrics if getattr(m, "avatar_joined_time", None)]
    assert joined.metadata.model_provider == "meshlite"
    await avatar.aclose()


async def test_new_session_starts_in_the_current_language(meshlite_api) -> None:
    avatar, room, session, identity = await started(meshlite_api.url, language="fr")
    session.say("Of course, we can go on in English if you like.")
    await asyncio.sleep(0.01)
    await room.rpc(meshlite.SESSION_TOKEN_RPC, identity)  # the page reloads
    assert meshlite_api.requests[0]["body"]["conversation"] == {"language": "en"}
    await avatar.aclose()


async def test_aclose_withdraws_the_session_offer(meshlite_api) -> None:
    avatar, room, session, _ = await started(meshlite_api.url)
    await avatar.aclose()
    await avatar.aclose()
    assert meshlite.SESSION_TOKEN_RPC not in room.local_participant._rpc_handlers
    assert room.local_participant.rpcs == []  # nothing sent, nobody removed
    assert session._handlers["conversation_item_added"] == []
    with pytest.raises(RuntimeError, match="closed"):
        await avatar.start(session, room)


# -- voice ---------------------------------------------------------------------


async def test_speech_segment_matches_the_web_sdk_protocol() -> None:
    avatar, room, session, identity = await started()
    output: DataStreamAudioOutput = session.output.audio
    room.join(identity)

    await output.capture_frame(frame())
    await output.capture_frame(frame())
    output.flush()
    await asyncio.sleep(0)

    [writer] = room.local_participant.streams
    assert writer.options["topic"] == "lk.audio_stream"
    assert writer.options["destination_identities"] == [identity]
    assert writer.options["attributes"] == {"sample_rate": "24000", "num_channels": "1"}
    assert sum(len(chunk) for chunk in writer.chunks) == 2 * 240 * 2  # int16 mono
    assert writer.closed

    assert room.rpc("lk.playback_started", identity) == "ok"
    payload = json.dumps({"playback_position": 0.02, "interrupted": False})
    assert room.rpc("lk.playback_finished", identity, payload) == "ok"
    event = await asyncio.wait_for(output.wait_for_playout(), 1)
    assert event.interrupted is False
    assert event.playback_position == pytest.approx(0.02)
    await avatar.aclose()


async def test_interruption_sends_clear_buffer_to_the_visitor() -> None:
    avatar, room, session, identity = await started()
    room.join(identity)
    output = session.output.audio
    await output.capture_frame(frame())
    output.flush()
    output.clear_buffer()
    await asyncio.sleep(0.01)
    assert [rpc["method"] for rpc in room.local_participant.rpcs] == ["lk.clear_buffer"]
    assert room.local_participant.rpcs[0]["destination_identity"] == identity
    payload = json.dumps({"playback_position": 0.004, "interrupted": True})
    assert room.rpc("lk.playback_finished", identity, payload) == "ok"
    event = await asyncio.wait_for(output.wait_for_playout(), 1)
    assert event.interrupted is True
    await avatar.aclose()


async def test_playback_events_from_someone_else_are_rejected() -> None:
    avatar, room, _, _ = await started()
    await asyncio.sleep(0)
    payload = json.dumps({"playback_position": 1.0, "interrupted": False})
    assert room.rpc("lk.playback_finished", "intruder", payload) == "reject"
    assert room.rpc("lk.playback_started", "intruder") == "reject"
    await avatar.aclose()


# -- language ------------------------------------------------------------------


def languages_sent(room: FakeRoom) -> list[str]:
    return [
        json.loads(rpc["payload"])["language"]
        for rpc in room.local_participant.rpcs
        if rpc["method"] == meshlite.SET_LANGUAGE_RPC
    ]


async def test_lips_follow_the_language_the_agent_speaks() -> None:
    avatar, room, session, identity = await started()
    session.say("Hello, I am happy to help you with this today.")
    session.say("Bonjour, je suis très content de vous aider avec ça.", role="user")
    await asyncio.sleep(0.01)
    session.say("Bien sûr, je vais vous expliquer comment ça marche.")
    await asyncio.sleep(0.01)
    session.say("Oui, et c'est très simple pour vous.")  # same language: nothing sent
    session.say("好的，我们现在用中文继续聊天吧。")
    await asyncio.sleep(0.01)
    session.say("Of course, we can go back to English if you like.")
    await asyncio.sleep(0.01)
    assert languages_sent(room) == ["en", "fr", "zh-CN", "en"]
    rpc = room.local_participant.rpcs[0]
    assert rpc["destination_identity"] == identity
    assert rpc["response_timeout"] == pytest.approx(5.0)
    await avatar.aclose()


@pytest.mark.parametrize(
    ("language", "sent"),
    [
        ("en", "en"),
        ("en-US", "en"),
        ("french", "fr"),
        ("fr_CA", "fr"),
        ("zh", "zh-CN"),
        ("zh-CN", "zh-CN"),
        ("cmn-Hans-CN", "zh-CN"),
        ("zh-cmn-Hans-CN", "zh-CN"),
        ("zh-Hant-TW", "zh-CN"),
        ("cmn-142", "zh-CN"),
    ],
)
async def test_common_language_formats_are_accepted(meshlite_api, language: str, sent: str) -> None:
    avatar, room, _, identity = await started(meshlite_api.url, language=language)
    await room.rpc(meshlite.SESSION_TOKEN_RPC, identity)
    assert meshlite_api.requests[0]["body"]["conversation"]["language"] == sent
    await avatar.aclose()

    avatar, room, _, _ = await started()
    assert await avatar.set_language(language) is True
    assert languages_sent(room) == [sent]
    await avatar.aclose()


@pytest.mark.parametrize(
    "language", ["es", "german", "pt-BR", "yue", "yue-HK", "zh-yue", "zh-yue-HK", "zh_nan"]
)
async def test_any_other_language_is_accepted(meshlite_api, caplog, language: str) -> None:
    with caplog.at_level(logging.INFO, logger="livekit.plugins.meshlite"):
        avatar, room, session, identity = await started(meshlite_api.url, language=language)
    assert "speaks this language with its current lips" in caplog.text
    await room.rpc(meshlite.SESSION_TOKEN_RPC, identity)
    assert "conversation" not in meshlite_api.requests[0]["body"]
    session.say("你好，我可以幫你處理你嘅訂單。")  # Cantonese: the lips stay as they are
    await asyncio.sleep(0.01)
    assert languages_sent(room) == []
    await avatar.aclose()


async def test_agent_can_switch_to_any_other_language(meshlite_api) -> None:
    avatar, room, session, identity = await started(meshlite_api.url, language="fr")
    assert await avatar.set_language("yue") is False
    session.say("你好，我可以幫你處理你嘅訂單。")
    await asyncio.sleep(0.01)
    assert languages_sent(room) == []
    await room.rpc(meshlite.SESSION_TOKEN_RPC, identity)  # a reload keeps the lips
    assert meshlite_api.requests[0]["body"]["conversation"] == {"language": "fr"}

    assert await avatar.set_language("en") is True  # following resumes
    session.say("Bien sûr, je vais vous expliquer comment ça marche.")
    await asyncio.sleep(0.01)
    assert languages_sent(room) == ["en", "fr"]
    await avatar.aclose()


async def test_the_last_reply_decides_the_lips() -> None:
    avatar, room, session, _ = await started(language="en")
    async with avatar._language_lock:  # the change to French is still on its way
        session.say("Bien sûr, je vais vous expliquer comment ça marche.")
        session.say("Of course, we can go back to English if you like.")
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.01)
    assert languages_sent(room) == ["fr", "en"]
    await avatar.aclose()


async def test_no_language_is_sent_after_close() -> None:
    avatar, room, _, _ = await started(language="en")
    async with avatar._language_lock:
        waiting = asyncio.ensure_future(avatar.set_language("fr"))
        await asyncio.sleep(0.01)
        await avatar.aclose()
    assert await waiting is False
    assert languages_sent(room) == []


async def test_declared_language_wins_over_a_reply_in_progress() -> None:
    avatar, room, session, _ = await started()
    async with avatar._language_lock:  # an earlier change is still being applied
        session.say("Bien sûr, je vais vous expliquer comment ça marche.")
        await asyncio.sleep(0.01)
        declared = asyncio.ensure_future(avatar.set_language("yue"))
        await asyncio.sleep(0.01)
    assert await declared is False
    await asyncio.sleep(0.01)
    assert languages_sent(room) == []
    await avatar.aclose()


@pytest.mark.parametrize(
    "reply",
    [
        "Oui, la livraison est gratuite et le retour est possible.",
        "Le prix de la chambre est de cent euros la nuit, petit déjeuner compris.",
        "Votre commande a été expédiée hier, elle arrivera à la fin de la semaine.",
        "C\u2019est une très bonne question, et la réponse est oui.",
        "Je ne le lui dirai qu\u2019après la fête.",
        "Un billet pour Lyon et un billet pour Paris.",
        "L\u2019appartement fait 45 m², la terrasse 12 m² et le jardin 30 m².",
    ],
)
async def test_plain_french_replies_are_recognized(reply: str) -> None:
    avatar, room, session, _ = await started(language="en")
    session.say(reply)
    await asyncio.sleep(0.01)
    assert languages_sent(room) == ["fr"]
    await avatar.aclose()


@pytest.mark.parametrize("language", ["", "  ", "multi", "not a language", "es-", "es--MX"])
async def test_values_that_are_not_a_language_are_refused(language: str) -> None:
    with pytest.raises(ValueError, match="language must be"):
        make(language=language)
    avatar, _, _, _ = await started()
    with pytest.raises(ValueError, match="language must be"):
        await avatar.set_language(language)
    await avatar.aclose()


@pytest.mark.parametrize(
    "reply",
    [
        "Claro que sí. La entrega tarda dos o tres días y el envío es gratis para los pedidos "
        "de más de cincuenta euros.",
        "De acuerdo, tu cita es el martes que viene a las diez de la mañana.",
        "Le recomiendo la habitación doble, que está en la planta de arriba y es muy tranquila.",
        "A entrega leva dois ou três dias e é grátis para pedidos acima de cinquenta euros. "
        "Você também pode trocar o produto.",
        "La camera che le consiglio è al secondo piano e la colazione è servita dalle sette.",
        "Se puede cambiar la fecha de la reserva de la mesa.",
        "Sí, nos vemos en la entrada de la estación.",
        "Non è possibile, la camera non è disponibile.",
        "Je pakket is onderweg en je krijgt de code in de mail.",
        "Les gusta la zona sur y les cuesta poco: la parada les queda a dos calles.",
        "La botiga és oberta de nou a set, de dilluns a dissabte.",
        "配送料金無料、注文確認後三日以内配送予定です。",
        "Vi kan hjælpe dig med at finde en tid her i butikken, og du kan betale i kassen.",
        "Der Preis des Zimmers beträgt hundert Euro pro Nacht, und das Frühstück ist inklusive.",
    ],
)
async def test_other_languages_are_not_taken_for_french(reply: str) -> None:
    avatar, room, session, _ = await started()
    session.say(reply)
    await asyncio.sleep(0.01)
    assert languages_sent(room) == []
    await avatar.aclose()


@pytest.mark.parametrize(
    "reply",
    [
        "AI Plus includes AI chat and AI search.",
        "AI chat, AI search, AI voice and AI video come with Plus.",
        "Google AI Plus, Google AI Pro: AI credits, plus storage.",
        "Ai Plus includes Ai chat and Ai search.",
        "ChatGPT Plus, Gemini Plus, Copilot Plus, Claude Plus.",
        "Add a comment, edit a comment, pin a comment, delete a comment.",
        "Pour water, pour milk, pour sugar, pour flour.",
        "Con la tarifa plus de Movistar, la llamada es gratis.",
        "Il piano Plus include la chat e la ricerca.",
        "Hay un plus de 100 euros por la noche.",
        "El plan ChatGPT Plus de 20 euros es de la empresa.",
    ],
)
async def test_look_alike_words_are_not_taken_for_french(reply: str) -> None:
    avatar, room, session, _ = await started(language="en")
    session.say(reply)
    await asyncio.sleep(0.01)
    assert languages_sent(room) == []
    await avatar.aclose()


@pytest.mark.parametrize(
    "reply",
    [
        "Je n\u2019ai plus de places, mais j\u2019en ai demain.",
        "Il y a plus de choix, plus de couleurs.",
        "Le plus grand, le plus petit, le plus rapide.",
        "LE PLUS GRAND, LE PLUS PETIT, LE PLUS RAPIDE.",
        "Plus de 100 euros par mois, ou 1 200 euros par an.",
        "Il n\u2019en a plus, il ne la vend plus.",
        "JE N\u2019AI PAS LE TEMPS.",
    ],
)
async def test_french_ai_and_plus_still_count_as_french(reply: str) -> None:
    avatar, room, session, _ = await started(language="en")
    session.say(reply)
    await asyncio.sleep(0.01)
    assert languages_sent(room) == ["fr"]
    await avatar.aclose()


async def test_a_foreign_name_does_not_hide_the_language() -> None:
    avatar, room, session, _ = await started(language="fr")
    session.say("Your reservation is confirmed for the hotel in Łódź.")
    await asyncio.sleep(0.01)
    session.say("这首歌的作者是约翰\u30fb庞德\u30fb奥德威。")
    await asyncio.sleep(0.01)
    assert languages_sent(room) == ["en", "zh-CN"]
    await avatar.aclose()


async def test_start_language_is_not_sent_again() -> None:
    avatar, room, session, _ = await started(language="fr")
    session.say("Bien sûr, je vais vous expliquer comment ça marche.")
    await asyncio.sleep(0.01)
    assert languages_sent(room) == []
    await avatar.aclose()


async def test_unclear_replies_keep_the_language() -> None:
    avatar, room, session, _ = await started()
    session.say("OK!")
    session.say("Sure, d'accord, yes, oui, merci, thanks.")
    session.say("Hola, ¿cómo estás? Muy bien, gracias por preguntar.")
    session.say("")
    await asyncio.sleep(0.01)
    assert languages_sent(room) == []
    await avatar.aclose()


async def test_older_page_answers_unsupported_and_is_asked_again(caplog) -> None:
    avatar, room, session, _ = await started()
    room.local_participant.rpc_result = rtc.RpcError(
        rtc.RpcError.ErrorCode.UNSUPPORTED_METHOD, "Method not supported at destination"
    )
    with caplog.at_level(logging.INFO, logger="livekit.plugins.meshlite"):
        session.say("Bien sûr, je vais vous expliquer comment ça marche.")
        await asyncio.sleep(0.01)
    assert "1.11.62" in caplog.text
    room.local_participant.rpc_result = "ok"
    session.say("Oui, et c'est très simple pour vous.")
    await asyncio.sleep(0.01)
    assert languages_sent(room) == ["fr", "fr"]
    await avatar.aclose()


async def test_follow_language_can_be_turned_off() -> None:
    avatar, room, session, _ = await started(follow_language=False)
    session.say("Bien sûr, je vais vous expliquer comment ça marche.")
    await asyncio.sleep(0.01)
    assert languages_sent(room) == []
    assert await avatar.set_language("zh-CN") is True
    assert await avatar.set_language("zh-CN") is True  # already set: no second call
    assert languages_sent(room) == ["zh-CN"]
    await avatar.aclose()


async def test_aclose_stops_following_the_language() -> None:
    room, session = FakeRoom(), FakeSession()
    avatar = make(visitor_identity=visitor())
    with pytest.raises(RuntimeError):
        await avatar.set_language("fr")
    await avatar.start(session, room)
    await avatar.aclose()
    session.say("Bien sûr, je vais vous expliquer comment ça marche.")
    await asyncio.sleep(0.01)
    assert languages_sent(room) == []
