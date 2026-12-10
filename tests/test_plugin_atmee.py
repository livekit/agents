"""Unit tests for the Atmee plugin: the ``AtmeeAPI`` client against a local scripted Atmee
API, and the avatar against fake rooms and agent sessions."""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any

import aiohttp
import jwt
import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer

import livekit.agents.voice.avatar._types as avatar_types
import livekit.plugins.atmee.api as atmee_api
import livekit.plugins.atmee.avatar as atmee_avatar
from livekit import api as lk_api, rtc
from livekit.agents import (
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    Plugin,
    utils,
)
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession, DataStreamAudioOutput
from livekit.agents.voice.io import (
    AgentOutput,
    AudioOutput,
    AudioOutputCapabilities,
)
from livekit.plugins import atmee
from livekit.plugins.atmee import (
    AtmeeAPI,
    AtmeeAvatarBusyError,
    AtmeeAvatarNotReadyError,
    AtmeeAvatarWarmingError,
    AtmeeConnectionError,
    AtmeeException,
    AtmeeNoCapacityError,
    AtmeeStatusError,
    AtmeeTimeoutError,
)
from livekit.plugins.atmee.avatar import _AvatarAudioOutput

pytestmark = [pytest.mark.unit, pytest.mark.plugin("atmee")]

AVATAR_ID = "0f0e0d0c-0b0a-4908-8706-050403020100"
SESSION_ID = "11111111-2222-4333-8444-555555555555"
SESSION_ID2 = "66666666-7777-4888-8999-aaaaaaaaaaaa"
LIVEKIT_SECRET = "the-developers-secret-the-developers-secret"
START = "/v1/avatar_sessions"
SESSION = f"{START}/{SESSION_ID}"
END = f"{SESSION}/end"
END2 = f"{START}/{SESSION_ID2}/end"
FAST = APIConnectOptions(max_retry=1, retry_interval=0.0, timeout=5.0)
STARTED = {
    "sessionId": SESSION_ID,
    "status": "initializing",
    "avatarParticipantIdentity": "atmee-avatar-agent",
    "agentIdentity": "my-agent",
    "roomName": "dev-room-42",
    "maxDurationSeconds": 3600,
    "billingMode": "metered",
}
STARTED2 = {**STARTED, "sessionId": SESSION_ID2, "status": "avatar_joined"}


class FakeAtmee:
    """A scripted Atmee API: answers each (method, path) from a queue, an unscripted end
    with 200, and records every request. Objects made with :meth:`keep` are closed at the
    end of the test."""

    def __init__(self) -> None:
        self.requests: list[SimpleNamespace] = []
        self.answers: dict[tuple[str, str], deque[dict[str, Any]]] = defaultdict(deque)
        self.session: aiohttp.ClientSession
        self.url = ""
        self.kept: list[Any] = []

    def script(
        self, method: str, path: str, status: int, payload: Any = None, *, times: int = 1, **kw: Any
    ) -> None:
        """Queue an answer; ``kw`` takes ``body`` (text), ``headers``, ``delay``, ``gate``
        (an event to wait for) and ``chunks`` (a body sent in parts)."""
        self.answers[(method, path)].extend([{"status": status, "payload": payload, **kw}] * times)

    def calls(self, method: str, path: str) -> list[SimpleNamespace]:
        return [r for r in self.requests if (r.method, r.path) == (method, path)]

    def keep(self, obj: Any) -> Any:
        self.kept.append(obj)
        return obj

    def api(self) -> AtmeeAPI:
        return AtmeeAPI(session=self.session, conn_options=FAST)

    def avatar(self, **kwargs: Any) -> atmee.AvatarSession:
        return self.keep(_avatar(http_session=self.session, **kwargs))

    async def handle(self, request: web.Request) -> web.StreamResponse:
        call = SimpleNamespace(
            method=request.method, path=request.path, query=dict(request.query), json=None
        )
        call.headers, call.form = dict(request.headers), None
        self.requests.append(call)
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
        await asyncio.sleep(a.get("delay", 0))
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


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATMEE_API_KEY", "sk_atmee_test")
    monkeypatch.setenv("LIVEKIT_URL", "wss://dev.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_API_KEY", "APIdevkey")
    monkeypatch.setenv("LIVEKIT_API_SECRET", LIVEKIT_SECRET)


@pytest_asyncio.fixture
async def fake(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[FakeAtmee]:
    fa, app = FakeAtmee(), web.Application()
    app.router.add_route("*", "/{tail:.*}", fa.handle)
    async with TestServer(app) as server, aiohttp.ClientSession() as fa.session:
        fa.url = str(server.make_url("")).rstrip("/")
        monkeypatch.setenv("ATMEE_API_URL", fa.url)
        yield fa
        for obj in reversed(fa.kept):
            await obj.aclose()


class FakeRoom(rtc.EventEmitter[str]):
    """Enough of ``rtc.Room`` for an avatar to start in, disconnected so nothing talks to a
    server. Its agent's RPCs are all accepted."""

    name = "dev-room-42"
    remote_participants: dict[str, Any] = {}

    def __init__(self) -> None:
        super().__init__()
        self.local_participant = SimpleNamespace(identity="my-agent", perform_rpc=self._rpc)

    def isconnected(self) -> bool:
        return False

    async def _rpc(self, **_: Any) -> str:
        return json.dumps({"accepted": True})


class FakeOutput:
    """An agent session's output with no wrappers: replacing the tail replaces it all."""

    def __init__(self, audio: Any = None) -> None:
        self.audio, self.audio_tails = audio, []

    def replace_audio_tail(self, sink: Any) -> None:
        self.audio_tails.append(sink)
        self.audio = sink


class FakeAgentSession(rtc.EventEmitter[str]):
    """An agent session with an output."""

    def __init__(self, output: Any = None) -> None:
        super().__init__()
        self.output = output if output is not None else FakeOutput()
        self.audio_tails: list[Any] = getattr(self.output, "audio_tails", [])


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


def _frame(rate: int = 16000, seconds: float = 0.1) -> rtc.AudioFrame:
    samples = int(rate * seconds)
    return rtc.AudioFrame(bytes(2 * samples), rate, 1, samples)


def _frames_go_nowhere(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avatar outputs send no frames: the base only counts them, its renderer ready."""

    async def ready(self: Any) -> None:
        pass

    async def capture(self: Any, frame: rtc.AudioFrame) -> None:
        await AudioOutput.capture_frame(self, frame)
        self._capturing = True
        self._pushed_duration += frame.duration

    monkeypatch.setattr(DataStreamAudioOutput, "_start_task", ready)
    monkeypatch.setattr(DataStreamAudioOutput, "capture_frame", capture)


def _output(monkeypatch: pytest.MonkeyPatch) -> _AvatarAudioOutput:
    _frames_go_nowhere(monkeypatch)
    return _AvatarAudioOutput(FakeRoom(), destination_identity="atmee-avatar-agent")  # type: ignore[arg-type]


def _receipt(**event: Any) -> SimpleNamespace:
    return SimpleNamespace(caller_identity="atmee-avatar-agent", payload=json.dumps(event))


def _avatar(**kwargs: Any) -> atmee.AvatarSession:
    kwargs.setdefault("conn_options", FAST)
    return atmee.AvatarSession(avatar_id=AVATAR_ID, **kwargs)


async def _start(api: AtmeeAPI, **kwargs: Any) -> atmee.AvatarSessionInfo:
    return await api.create_avatar_session(
        AVATAR_ID, livekit_url="wss://x", livekit_token="t", **kwargs
    )


def _claims(token: str) -> lk_api.Claims:
    return lk_api.TokenVerifier("APIdevkey", LIVEKIT_SECRET).verify(token)


async def _until(condition: Callable[[], Any]) -> None:
    for _ in range(200):
        if condition():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition never became true")


def _renderer(sid: str) -> SimpleNamespace:
    return SimpleNamespace(identity="atmee-avatar-agent", sid=sid)


def test_plugin_registered() -> None:
    assert "livekit.plugins.atmee" in [p.title for p in Plugin.registered_plugins]


# --- AtmeeAPI -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "code", "error_type"),
    [
        (503, "no_capacity", AtmeeNoCapacityError),
        (503, "avatar_version_unavailable", AtmeeStatusError),
        (502, "avatar_start_failed", AtmeeStatusError),
        (504, "avatar_join_timeout", AtmeeStatusError),
        (409, "avatar_not_renderable", AtmeeAvatarNotReadyError),
        (409, "avatar_busy", AtmeeAvatarBusyError),
        (400, "missing_publish_on_behalf", AtmeeStatusError),
    ],
)
async def test_start_failures_are_typed_and_never_retried(
    fake: FakeAtmee, status: int, code: str, error_type: type[AtmeeException]
) -> None:
    # The POST bills a session once the server accepts it; a retry after a
    # timeout or 5xx could open a second render, so it is final either way.
    error = {"error": code, "message": "why", "liveSessionId": SESSION_ID}
    fake.script("POST", START, status, error, headers={"Retry-After": "5"}, times=2)
    with pytest.raises(error_type) as exc:
        await _start(fake.api())
    assert type(exc.value) is error_type and exc.value.status_code == status
    assert exc.value.code == code and "why" in str(exc.value)
    assert len(fake.calls("POST", START)) == 1
    assert getattr(exc.value, "retry_after", 5.0) == 5.0
    if error_type is AtmeeAvatarBusyError:  # a busy avatar names its live session
        assert exc.value.live_session_id == SESSION_ID
    # what other LiveKit plugins raise, retryable only where waiting can help
    assert isinstance(exc.value, APIStatusError) and exc.value.body == error
    assert exc.value.retryable == (code == "no_capacity")


async def test_a_final_5xx_is_not_retried(fake: FakeAtmee) -> None:
    fake.script("POST", END, 503, {"error": "embed_disabled"}, times=2)
    with pytest.raises(AtmeeStatusError) as exc:
        await fake.api().end_avatar_session(SESSION_ID)
    assert exc.value.code == "embed_disabled" and len(fake.calls("POST", END)) == 1


async def test_a_warming_avatar_is_asked_again_within_the_start_budget(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A v2 avatar after a quiet period: nothing is reserved until it starts.
    monkeypatch.setattr(atmee_api, "_WARMING_RETRY_BOUNDS", (0.01, 0.01))
    for code in ("avatar_warming", "avatar_start_interrupted"):
        fake.script("POST", START, 503, {"error": code}, headers={"Retry-After": "9"})
    fake.script("POST", START, 202, STARTED)
    api = fake.api()
    assert (await _start(api)).session_id == SESSION_ID and len(fake.calls("POST", START)) == 3

    # once the next ask would land past the budget, the warming error is raised
    monkeypatch.setattr(atmee_api, "_WARMING_RETRY_BOUNDS", (1.0, 30.0))
    budgets = {g: {"initializing": 0.05} for g in ("v1", "v2")}
    monkeypatch.setattr(atmee_api, "_START_TOTAL_TIMEOUT", budgets)
    fake.script("POST", START, 503, {"error": "avatar_warming"}, headers={"Retry-After": "9"})
    with pytest.raises(AtmeeAvatarWarmingError) as exc:
        await _start(api)
    assert (exc.value.code, exc.value.retry_after) == ("avatar_warming", 9.0)
    assert len(fake.calls("POST", START)) == 4


@pytest.mark.parametrize(
    ("avatar", "asks"),
    [
        ((200, {"avatarId": AVATAR_ID, "status": "ready", "engine": "v1"}), 1),
        ((200, {"avatarId": AVATAR_ID, "status": "ready", "engine": "v2hd"}), 3),
        ((403, {"error": "forbidden"}), 3),  # unreadable: allow for a v2 start
    ],
    ids=["v1", "v2hd", "unreadable"],
)
async def test_the_start_budget_follows_the_avatars_engine(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch, avatar: tuple[int, Any], asks: int
) -> None:
    # A v1 start that is not answered in time gives up after the v1 budget,
    # not the minutes a v2 avatar's first start may need.
    monkeypatch.setattr(atmee_api, "_WARMING_RETRY_BOUNDS", (0.05, 0.05))
    budgets = {"v1": {"initializing": 0.01}, "v2": {"initializing": 5.0}}
    monkeypatch.setattr(atmee_api, "_START_TOTAL_TIMEOUT", budgets)
    fake.script("GET", f"/v1/avatars/{AVATAR_ID}", *avatar)
    fake.script("POST", START, 503, {"error": "avatar_warming"}, times=2)
    fake.script("POST", START, 202, STARTED)
    if asks == 1:
        with pytest.raises(AtmeeAvatarWarmingError):
            await _start(fake.api())
    else:
        assert (await _start(fake.api())).session_id == SESSION_ID
    assert len(fake.calls("POST", START)) == asks


async def test_avatar_joined_is_waited_for_by_reading_the_session(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Holding the start open until the avatar joins outlasts the proxies in
    # front of the API (they cut a response off at 120 s), so the start is
    # acknowledged at once and the session is read until its avatar is in.
    monkeypatch.setattr(atmee_api, "_JOIN_POLL_INTERVAL", 0.01)
    fake.script("POST", START, 202, STARTED)
    fake.script("GET", SESSION, 200, {"sessionId": SESSION_ID, "status": "pending"}, times=2)
    joined = {"sessionId": SESSION_ID, "status": "active", "avatarJoinedAt": "2026-11-19T10:00Z"}
    fake.script("GET", SESSION, 200, joined)
    info = await _start(fake.api(), wait_for="avatar_joined")
    assert info.status == "avatar_joined" and fake.calls("POST", START)[0].query == {}
    assert len(fake.calls("GET", SESSION)) == 3 and fake.calls("POST", END) == []


@pytest.mark.parametrize(
    ("reads", "code"),
    [
        ([{"status": "failed", "failureCode": "avatar_did_not_join"}], "avatar_did_not_join"),
        ([{"status": "completed", "endReason": "agent_left"}], "agent_left"),
        ([{"status": "pending"}] * 50, "avatar_join_timeout"),
    ],
)
async def test_an_avatar_that_never_joins_ends_its_session(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch, reads: list[dict[str, Any]], code: str
) -> None:
    # the session is open once the start is acknowledged: a wait that ends
    # without the avatar ends it, so nothing is left billing
    monkeypatch.setattr(atmee_api, "_JOIN_POLL_INTERVAL", 0.01)
    budgets = {g: {"initializing": 5.0, "avatar_joined": 0.1} for g in ("v1", "v2")}
    monkeypatch.setattr(atmee_api, "_START_TOTAL_TIMEOUT", budgets)
    fake.script("POST", START, 202, STARTED)
    for read in reads:
        fake.script("GET", SESSION, 200, {"sessionId": SESSION_ID, **read})
    with pytest.raises(AtmeeException) as exc:
        await _start(fake.api(), wait_for="avatar_joined")
    # a local failure: no made-up HTTP status, and a retry would end the same way
    assert type(exc.value) is AtmeeException and exc.value.status_code == 0
    assert exc.value.code == code and not exc.value.retryable
    assert len(fake.calls("POST", END)) == 1


async def test_a_stop_while_waiting_for_the_join_ends_the_session(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(atmee_api, "_JOIN_POLL_INTERVAL", 0.05)
    fake.script("POST", START, 202, STARTED)
    fake.script("GET", SESSION, 200, {"sessionId": SESSION_ID, "status": "pending"}, times=50)
    stop = asyncio.Event()
    task = asyncio.create_task(_start(fake.api(), wait_for="avatar_joined", stop=stop))
    await _until(lambda: fake.calls("GET", SESSION))
    stop.set()
    with pytest.raises(AtmeeException) as exc:
        await task
    assert exc.value.code == "closed" and len(fake.calls("POST", END)) == 1


@pytest.mark.parametrize(
    ("answers", "error"),
    [
        ([(502, "bad gateway")], None),  # retried, then the 200
        ([(503, "Service Unavailable")], None),  # a plain 503, e.g. from a proxy
        ([(500, "down")] * 2, 500),  # max_retry=1: two attempts, then the 5xx
        ([(200, "<html>not json</html>")], "invalid_response"),  # a 2xx is never retried
    ],
)
async def test_idempotent_calls_retry_5xx(
    fake: FakeAtmee, answers: list[tuple[int, str]], error: int | str | None
) -> None:
    for status, text in answers:
        fake.script("GET", SESSION, status, body=text)
    fake.script("GET", SESSION, 200, {"status": "active"})
    if error is None:
        assert (await fake.api().get_avatar_session(SESSION_ID))["status"] == "active"
    else:
        with pytest.raises(AtmeeException) as exc:
            await fake.api().get_avatar_session(SESSION_ID)
        assert error in (exc.value.status_code, exc.value.code)
    assert len(fake.calls("GET", SESSION)) == len(answers) + (error is None)


async def test_idempotent_calls_are_bounded_by_conn_options(fake: FakeAtmee) -> None:
    fake.script("POST", END, 200, {}, gate=asyncio.Event())  # never answered
    api = AtmeeAPI(session=fake.session, conn_options=APIConnectOptions(max_retry=0, timeout=0.1))
    with pytest.raises(AtmeeTimeoutError) as exc:
        await asyncio.wait_for(api.end_avatar_session(SESSION_ID), 0.9)
    assert exc.value.status_code == 0
    assert isinstance(exc.value, AtmeeConnectionError) and isinstance(exc.value, APITimeoutError)
    assert exc.value.retryable


@pytest.mark.parametrize(
    ("reported", "engine", "ready"),
    [
        ({"status": "ready"}, None, True),
        ({"status": "ready", "engine": "v1"}, "v1", True),
        ({"status": "ready", "engine": "v2"}, "v2", False),  # no take served yet
        ({"status": "ready", "engine": "v2", "servingCandidateId": "c1"}, "v2", True),
        ({"status": "ready", "engine": "v2hd", "servingCandidateId": "c1"}, "v2hd", True),
        ({"status": "building", "engine": "v2hd"}, "v2hd", False),
        # a render-only avatar (a portrait alone) is never ready to chat, yet renders
        (
            {"status": "ready", "engine": "v1", "kind": "render_only", "readyToChat": False},
            "v1",
            True,
        ),
        ({"status": "ready", "engine": "v2", "readyToChat": False}, "v2", False),
        ({"status": "building", "engine": "v1", "readyToChat": False}, "v1", False),
    ],
)
def test_avatar_info_reports_the_engine(
    reported: dict[str, Any], engine: str | None, ready: bool
) -> None:
    info = atmee_api._avatar_info({"id": AVATAR_ID, **reported})
    assert (info.avatar_id, info.engine, info.ready) == (AVATAR_ID, engine, ready)


def test_client_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(AtmeeException, match="https"):
        AtmeeAPI(api_url="http://api.example.com")
    AtmeeAPI(api_url="http://127.0.0.1:8080")  # loopback is fine for local development
    assert str(AtmeeException("nope", status_code=402, code="x")) == "nope [x] (HTTP 402)"
    assert str(AtmeeStatusError("nope", status_code=402, code="x")) == "nope [x] (HTTP 402)"
    assert isinstance(AtmeeException("nope"), APIError)
    monkeypatch.delenv("ATMEE_API_KEY")
    with pytest.raises(AtmeeException):
        AtmeeAPI()


IMAGE_URL, VOICE_URL = "https://cdn.example/val.png", "https://cdn.example/val.mp3"


@pytest.mark.parametrize(
    ("image", "kwargs", "sent"),
    [
        (IMAGE_URL, {}, {"assets": {"image": {"url": IMAGE_URL}}}),
        (b"jpeg", {}, {"file": b"jpeg"}),
        # avatar_version was always ignored: a v1 avatar still, not a v2 one wanting a voice
        (b"jpeg", {"avatar_version": "v2"}, {"file": b"jpeg"}),
        (
            IMAGE_URL,
            {"voice": VOICE_URL, "engine": "v2"},
            {"engine": "v2", "assets": {"image": {"url": IMAGE_URL}, "voice": {"url": VOICE_URL}}},
        ),
    ],
    ids=["v1-url", "v1-file", "avatar_version-ignored", "v2-urls"],
)
async def test_create_avatar_from_urls_or_a_portrait_file(
    fake: FakeAtmee, caplog: pytest.LogCaptureFixture, image: Any, kwargs: Any, sent: Any
) -> None:
    fake.script("POST", "/v1/avatars", 201, {"avatarId": AVATAR_ID, "status": "ready"})
    assert await fake.api().create_avatar("Val", image, **kwargs) == AVATAR_ID
    call = fake.calls("POST", "/v1/avatars")[0]
    if isinstance(image, bytes):
        assert call.form == {"name": "Val", **sent}
    else:
        assert call.json == {"schemaVersion": 1, "name": "Val", **sent}
    assert ("avatar_version is deprecated" in caplog.text) == ("avatar_version" in kwargs)


async def test_create_a_v2_avatar_from_files(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    # local files, and a URL among them, go as one bundle; the download arrives in parts,
    # and the bundle holds all of them, not the first
    (tmp_path / "val.png").write_bytes(b"png")
    parts, mpeg = [bytes([i]) * 50_000 for i in range(6)], {"Content-Type": "audio/mpeg"}
    fake.script("GET", "/files/sample", 200, chunks=parts, headers=mpeg)
    fake.script("POST", "/v1/avatars", 202, {"avatarId": AVATAR_ID, "status": "building"})
    api, voice = fake.api(), f"{fake.url}/files/sample"
    created = await api.create_avatar(
        "Val", tmp_path / "val.png", voice=voice, engine="v2hd", description="d"
    )
    assert created == AVATAR_ID
    assert "X-Api-Key" not in fake.calls("GET", "/files/sample")[0].headers  # not leaked
    bundle = zipfile.ZipFile(io.BytesIO(fake.calls("POST", "/v1/avatars")[0].form["file"]))
    assert sorted(bundle.namelist()) == ["avatar.json", "image/val.png", "voice/sample.mp3"]
    manifest = {"schemaVersion": 1, "name": "Val", "description": "d", "engine": "v2hd"}
    assert json.loads(bundle.read("avatar.json")) == manifest
    assert bundle.read("voice/sample.mp3") == b"".join(parts)

    # and one larger than allowed (12 MB; 1 MB here) is refused, not cut short
    assert atmee_api._ASSET_LIMITS["voice"] == 12 * 2**20
    monkeypatch.setitem(atmee_api._ASSET_LIMITS, "voice", 2**20)
    fake.script("GET", "/files/sample", 200, chunks=[b"x" * 2**19] * 3, headers=mpeg)
    with pytest.raises(ValueError, match="larger than 1 MB"):
        await api.create_avatar("Val", b"jpeg", voice=voice, engine="v2")


async def test_create_avatar_refuses_what_cannot_build(fake: FakeAtmee) -> None:
    api = fake.api()
    with pytest.raises(ValueError, match="voice"):
        await api.create_avatar("Val", b"jpeg", engine="v2")
    with pytest.raises(ValueError, match="engine"):
        await api.create_avatar("Val", b"jpeg", engine="v3")  # type: ignore[arg-type]
    assert fake.requests == []
    fake.script("POST", "/v1/avatars", 201, {"status": "ready"})  # a created avatar with no id
    with pytest.raises(AtmeeException) as exc:
        await api.create_avatar("Val", b"jpeg")
    assert exc.value.code == "invalid_response"


async def test_wait_until_ready(fake: FakeAtmee) -> None:
    path, api = f"/v1/avatars/{AVATAR_ID}", fake.api()
    fake.script("GET", path, 200, {"id": AVATAR_ID, "status": "building", "engine": "v2"})
    fake.script("GET", path, 200, {"id": AVATAR_ID, "status": "ready", "readyToChat": True})
    assert (await api.wait_until_ready(AVATAR_ID, poll_interval=0.01)).ready

    fake.script("GET", path, 200, {"id": AVATAR_ID, "status": "awaiting_selection"})
    with pytest.raises(AtmeeException) as exc:
        await api.wait_until_ready(AVATAR_ID, poll_interval=0.01)
    assert exc.value.code == "awaiting_selection" and exc.value.status_code == 0

    fake.script("GET", path, 200, {"id": AVATAR_ID, "status": "building"}, times=3)
    with pytest.raises(AtmeeTimeoutError, match="still building"):
        await api.wait_until_ready(AVATAR_ID, timeout=0.02, poll_interval=0.01)


# --- AvatarSession --------------------------------------------------------------


async def test_start_mints_token_posts_session_and_routes_audio(fake: FakeAtmee) -> None:
    fake.script("POST", START, 202, STARTED)
    agent_session = FakeAgentSession()
    avatar = _avatar(metadata={"k": "v"})  # outside a job the client owns its HTTP session
    assert (avatar.provider, avatar.avatar_identity) == ("atmee", "atmee-avatar-agent")
    await avatar.start(agent_session, FakeRoom())  # type: ignore[arg-type]

    call = fake.calls("POST", START)[0]
    token = call.json.pop("livekitToken")
    assert call.headers["X-Api-Key"] == "sk_atmee_test" and call.query == {}
    # the request names no avatar generation: the avatar itself decides
    assert call.json == {
        "avatarId": AVATAR_ID,
        "livekitUrl": "wss://dev.livekit.cloud",
        "agentIdentity": "my-agent",
        "maxDurationSeconds": 3600,
        "metadata": {"k": "v"},
    }
    # The token is minted with the developer's own LiveKit credentials, for the
    # avatar participant, granting exactly this room, publishing on behalf of
    # the local agent.
    claims = _claims(token)
    assert claims.identity == "atmee-avatar-agent"
    assert claims.attributes == {"lk.publish_on_behalf": "my-agent"}
    assert claims.video is not None and claims.video.room == "dev-room-42"
    assert claims.video.room_join
    # and nothing more: it publishes and sends receipts, and watches no one
    assert claims.video.can_publish and claims.video.can_publish_data
    assert claims.video.can_subscribe is False
    assert jwt.decode(token, options={"verify_signature": False})["kind"] == "agent"

    info = avatar.session_info
    assert info is not None and avatar.session_id == info.session_id == SESSION_ID
    assert info.status == "initializing" and info.max_duration_seconds == 3600
    [tail] = agent_session.audio_tails
    assert isinstance(tail, DataStreamAudioOutput) and tail.sample_rate == 16000
    assert tail._destination_identity == "atmee-avatar-agent"

    await avatar.aclose()
    await avatar.aclose()  # idempotent locally too
    assert len(fake.calls("POST", END)) == 1 and avatar._api._session is None


async def test_bad_arguments_are_refused_before_anything_happens(fake: FakeAtmee) -> None:
    with pytest.raises(ValueError, match="wait_for"):
        _avatar(wait_for="joined")
    with pytest.raises(ValueError, match="wait_for"):
        await _start(fake.api(), wait_for="joined")
    with pytest.raises(AtmeeException):
        atmee.AvatarSession(avatar_id="")
    for ceiling in (0, -60):
        with pytest.raises(ValueError, match="max_duration_seconds"):
            _avatar(max_duration_seconds=ceiling)
    closed = fake.avatar()
    await closed.aclose()  # closed before it started: no billed render is opened
    with pytest.raises(AtmeeException, match="closed"):
        await closed.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    assert fake.requests == []


async def test_avatar_version_is_accepted_but_ignored(
    fake: FakeAtmee, caplog: pytest.LogCaptureFixture
) -> None:
    # code written for releases that took avatar_version keeps working
    fake.script("POST", START, 202, STARTED, times=2)
    avatar = fake.avatar(avatar_version="v2")
    await avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    await _start(fake.api(), avatar_version="v1")
    await avatar.aclose()
    assert [r.message for r in caplog.records].count(
        "avatar_version is deprecated and ignored, the avatar's own engine decides how it renders"
    ) == 2
    assert all("avatarVersion" not in (c.json or {}) for c in fake.requests)
    assert atmee.SUPPORTED_AVATAR_VERSIONS == {"v1", "v2"} and atmee.AvatarVersion


async def test_a_reply_in_progress_reaches_the_avatar_at_16k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The avatar may take over mid-reply: the agent still sends the TTS's own rate. The
    # resampler belongs to one segment: what it still holds is dropped at its end.
    rates: list[int] = []
    out = _output(monkeypatch)
    sent = DataStreamAudioOutput.capture_frame

    async def capture(self: Any, frame: rtc.AudioFrame) -> None:
        rates.append(frame.sample_rate)
        await sent(self, frame)

    monkeypatch.setattr(DataStreamAudioOutput, "capture_frame", capture)
    await out.capture_frame(_frame(24000))
    out.flush()  # not carried into the next reply
    assert out._resampler is None
    await out.capture_frame(_frame(48000))
    assert out._resampler is not None and out._resampler_input_rate == 48000
    await out.capture_frame(_frame(24000))  # a new rate mid-segment gets a resampler of its own
    resampler = out._resampler
    await out.capture_frame(_frame(24000))
    assert out._resampler is resampler and out._resampler_input_rate == 24000
    await out.capture_frame(_frame(16000))
    out.clear_buffer()
    assert out._resampler is None and rates and set(rates) == {16000}


@pytest.mark.parametrize("trigger", ["avatar_left", "agent_session_closed"])
async def test_the_render_ends_once(fake: FakeAtmee, trigger: str) -> None:
    fake.script("POST", START, 202, STARTED)
    room, agent_session, avatar = FakeRoom(), FakeAgentSession(), _avatar()
    left: list[str] = []
    avatar.on("avatar_disconnected", lambda p: left.append(p.identity))
    await avatar.start(agent_session, room)  # type: ignore[arg-type]
    if trigger == "avatar_left":
        for identity in ("someone-else", "atmee-avatar-agent"):
            room.emit("participant_disconnected", SimpleNamespace(identity=identity, sid="PA_1"))
        assert left == ["atmee-avatar-agent"]
    else:
        agent_session.emit("close", None)  # AgentSession.aclose() without a job shutdown
    await avatar.aclose()  # overlaps the end (or close) that was just triggered
    for _ in range(10):
        await asyncio.sleep(0)
    assert len(fake.calls("POST", END)) == 1 and avatar._ended and avatar._api._session is None
    # our listeners are gone (the agent's audio output keeps its own)
    assert avatar._on_participant_disconnected not in room._events["participant_disconnected"]
    assert not agent_session._events["close"]


@pytest.mark.parametrize(("failure", "ends"), [("5xx", 3), ("4xx", 1)])
async def test_a_failed_end_never_breaks_close(fake: FakeAtmee, failure: str, ends: int) -> None:
    fake.script("POST", START, 202, STARTED)
    if failure == "5xx":
        fake.script("POST", END, 500, body="down", times=2)  # max_retry=1: two attempts
    else:
        fake.script("POST", END, 404, {"error": "not_found"})
    avatar = fake.avatar()
    await avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    for _ in range(3):
        await avatar.aclose()  # never raises
    # the next aclose() tries a failed end again; a 4xx means nothing is left to end
    assert len(fake.calls("POST", END)) == ends


async def test_close_removes_the_avatar_without_waiting_for_the_end(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer_end = asyncio.Event()
    fake.script("POST", START, 202, STARTED)
    fake.script("POST", END, 200, {}, gate=answer_end)
    avatar = fake.avatar()
    await avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    removed, base_aclose = asyncio.Event(), BaseAvatarSession.aclose

    async def removing_aclose(self: Any) -> None:  # the base aclose() removes the participant
        removed.set()
        await base_aclose(self)

    monkeypatch.setattr(BaseAvatarSession, "aclose", removing_aclose)
    closing = asyncio.create_task(avatar.aclose())
    await asyncio.wait_for(removed.wait(), timeout=0.3)
    assert not closing.done()  # removed while the end is still in flight
    answer_end.set()
    await closing
    assert avatar._ended


# in real time, like the other tests that reach the fake API over sockets: under virtual
# time the clock can jump to a request's timeout before its answer is read
@pytest.mark.parametrize("trigger", ["aclose", "agent_session_closed", "start_cancelled"])
async def test_close_during_a_pending_start_ends_the_late_render(
    fake: FakeAtmee, trigger: str
) -> None:
    # The start is still waiting (a v2 avatar's slow first start) when the job
    # shuts down, the agent session closes, or the caller gives up on start().
    # The request is never cut off: the render it opens could not be ended.
    fake.script("POST", START, 202, STARTED, delay=0.1)
    room, agent_session = FakeRoom(), FakeAgentSession()
    avatar = _avatar()  # owns its HTTP session: closing it early would abort the request
    starting = asyncio.create_task(avatar.start(agent_session, room))  # type: ignore[arg-type]
    await _until(lambda: fake.calls("POST", START))
    if trigger == "start_cancelled":
        starting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await starting
        await asyncio.wait_for(asyncio.gather(*avatar._settle_tasks), timeout=1)
    else:
        if trigger == "aclose":
            await asyncio.wait_for(avatar.aclose(), timeout=0.05)  # never waits for the start
        else:
            agent_session.emit("close", None)
        with pytest.raises(AtmeeException) as exc:
            await starting
        assert exc.value.code == "closed"
    assert len(fake.calls("POST", END)) == 1  # the late render ended
    assert agent_session.audio_tails == [] and avatar._api._session is None  # nothing wired up
    assert not any(agent_session._events.values()) and not any(room._events.values())


async def test_close_stops_asking_a_warming_avatar_again(fake: FakeAtmee) -> None:
    # Nothing is reserved between warming answers: a close ends the wait at once
    # and never sends the request that would open a render.
    fake.script("POST", START, 503, {"error": "avatar_warming"}, headers={"Retry-After": "30"})
    fake.script("POST", START, 202, STARTED)
    avatar = fake.avatar()
    start = avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    starting = asyncio.create_task(start)
    await _until(lambda: fake.calls("POST", START))
    await asyncio.sleep(0.05)  # now waiting out the Retry-After
    await asyncio.wait_for(avatar.aclose(), timeout=0.2)
    with pytest.raises(AtmeeException) as exc:
        await asyncio.wait_for(starting, timeout=1)
    assert exc.value.code == "closed"
    assert len(fake.calls("POST", START)) == 1 and fake.calls("POST", END) == []


async def test_start_forwards_its_options_and_is_one_shot(fake: FakeAtmee) -> None:
    fake.script("POST", START, 202, {**STARTED, "status": "avatar_joined"})
    fake.script("POST", START, 202, {"status": "initializing"})
    avatar = fake.avatar(
        wait_for="avatar_joined", max_duration_seconds=600, avatar_participant_identity="val"
    )
    await avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    call = fake.calls("POST", START)[0]
    assert call.query == {} and call.json["maxDurationSeconds"] == 600
    assert _claims(call.json["livekitToken"]).identity == "val" == avatar.avatar_identity
    assert avatar.session_info is not None and avatar.session_info.status == "avatar_joined"
    with pytest.raises(AtmeeException, match="already called"):
        await avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    assert len(fake.calls("POST", START)) == 1  # no second billed render
    await avatar.aclose()

    avatar = fake.avatar()  # a 202 without a session id is refused
    with pytest.raises(AtmeeException) as exc:
        await avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    assert exc.value.code == "invalid_response" and avatar.session_id is None


async def test_a_failed_start_cleans_up(fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch) -> None:
    rooms_seen: list[Any] = []  # the room the base aclose() would remove the avatar from
    base_aclose = BaseAvatarSession.aclose

    async def recording_aclose(self: Any) -> None:
        rooms_seen.append(self._room)
        await base_aclose(self)

    monkeypatch.setattr(BaseAvatarSession, "aclose", recording_aclose)

    # 1) fails before Atmee is contacted: no avatar of ours can be in the room
    monkeypatch.delenv("LIVEKIT_API_SECRET")
    room = FakeRoom()
    with pytest.raises(AtmeeException):
        await fake.avatar().start(FakeAgentSession(), room)  # type: ignore[arg-type]
    assert rooms_seen == [None] and not any(room._events.values()) and fake.requests == []

    # 2) the render request failed: close fully, undo every hook, stay spent
    monkeypatch.setenv("LIVEKIT_API_SECRET", LIVEKIT_SECRET)
    fake.script("POST", START, 503, {"error": "no_capacity"}, times=2)
    room, agent_session, avatar = FakeRoom(), FakeAgentSession(), fake.avatar()
    with pytest.raises(AtmeeNoCapacityError):
        await avatar.start(agent_session, room)  # type: ignore[arg-type]
    assert rooms_seen[-1] is room and not fake.calls("POST", END)
    assert not any(agent_session._events.values()) and not any(room._events.values())
    with pytest.raises(AtmeeException, match="already called"):
        await avatar.start(agent_session, room)  # type: ignore[arg-type]

    # 3) a teardown error never hides the real start failure
    avatar = _avatar(http_session=fake.session)

    async def broken_close() -> None:
        raise RuntimeError("teardown broke")

    monkeypatch.setattr(avatar._api, "aclose", broken_close)
    with pytest.raises(AtmeeNoCapacityError):
        await avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]


async def test_start_names_the_room_from_the_job_before_it_connects(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a v2 avatar's slow start can overlap the agent connecting to its room
    class UnconnectedRoom(FakeRoom):
        name = ""

    fake.script("POST", START, 202, STARTED)
    with pytest.raises(AtmeeException, match="no name"):  # outside a job: nothing to go by
        await fake.avatar().start(FakeAgentSession(), UnconnectedRoom())  # type: ignore[arg-type]
    assert fake.requests == []

    async def create_participant_token(
        *, identity: str, grants: lk_api.VideoGrants, **_: Any
    ) -> str:  # as the job signs it, with the worker's key
        token = lk_api.AccessToken("APIdevkey", LIVEKIT_SECRET).with_identity(identity)
        return token.with_grants(grants).to_jwt()

    job = SimpleNamespace(
        local_participant_identity="my-agent",
        job=SimpleNamespace(room=SimpleNamespace(name="r9")),
        create_participant_token=create_participant_token,
    )
    monkeypatch.setattr(atmee_avatar, "get_job_context", lambda required=False: job)
    await fake.avatar().start(FakeAgentSession(), UnconnectedRoom())  # type: ignore[arg-type]
    claims = _claims(fake.calls("POST", START)[0].json["livekitToken"])
    assert claims.video is not None and claims.video.room == "r9"


async def test_a_lost_avatar_is_never_waited_on(monkeypatch: pytest.MonkeyPatch) -> None:
    out = _output(monkeypatch)
    finished: list[Any] = []
    out.on("playback_finished", finished.append)
    # a reply the avatar started playing, flushed, its receipt still to come
    await out.capture_frame(_frame(seconds=2.0))
    out._handle_playback_started(_receipt())
    out.flush()
    # and the next, still being captured
    await out.capture_frame(_frame())
    out.avatar_lost()
    # the flushed reply ends at once, interrupted where the avatar must have
    # been: it only just started, far short of the 2 s it was given
    [first] = finished
    assert first.interrupted and 0.0 <= first.playback_position < 1.0

    await out.capture_frame(_frame())
    out.flush()  # the reply it was cut off in ends as interrupted
    second = await asyncio.wait_for(out.wait_for_playout(), 0.1)
    assert second.interrupted and second.playback_position == 0.0

    # later replies play nowhere: they count as played, a clear as an interruption
    started: list[float] = []
    out.on("playback_started", lambda ev: started.append(ev.created_at))
    await out.capture_frame(_frame(seconds=0.5))
    out.flush()
    third = await asyncio.wait_for(out.wait_for_playout(), 0.1)
    assert not third.interrupted and third.playback_position == pytest.approx(0.5)
    await out.capture_frame(_frame())
    out.clear_buffer()
    out.flush()
    assert (await asyncio.wait_for(out.wait_for_playout(), 0.1)).interrupted
    assert len(started) == 2 and len(finished) == 4

    # a late receipt from the avatar that left changes nothing
    assert out._handle_playback_finished(_receipt(playback_position=9.0, interrupted=False)) == "ok"
    assert out._pending_playback_count == 0 and len(finished) == 4


async def test_a_reply_ends_with_what_the_resampler_still_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _output(monkeypatch)
    written: list[int] = []
    closed: list[int] = []

    class Writer:
        async def write(self, data: bytes) -> None:
            written.append(len(data))

        async def aclose(self) -> None:
            closed.append(len(written))

    await out.capture_frame(_frame(24000))  # resampled to 16 kHz, a few ms held back
    out._stream_writer = Writer()  # type: ignore[assignment]
    out.flush()
    await _until(lambda: closed)
    # they end the reply, written before its stream closes
    assert closed == [1] and written[0] > 0 and out._resampler is None


async def test_a_clear_the_renderer_does_not_answer_ends_where_it_must_have_been(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _output(monkeypatch)
    room = FakeRoom()
    room.remote_participants = {out._destination_identity: None}  # the renderer is still there
    out._room = room  # type: ignore[assignment]  # it takes the clear, never sends a receipt
    out._started = True
    out._clear_buffer_timeout = 0.02
    finished: list[Any] = []
    out.on("playback_finished", finished.append)
    await out.capture_frame(_frame(seconds=2.0))
    out._handle_playback_started(_receipt())
    out.flush()
    out.clear_buffer()
    await _until(lambda: finished)
    # just started: far short of the 2 s it was sent, which runs ahead of playback
    assert finished[0].interrupted and finished[0].playback_position < 1.0

    # the renderer's late receipt is the cleared reply's, not the next one's
    await out.capture_frame(_frame())
    out.flush()
    assert out._handle_playback_finished(_receipt(playback_position=0.5, interrupted=True)) == "ok"
    assert len(finished) == 1 and out._pending_playback_count == 1
    out._handle_playback_started(_receipt())
    out._handle_playback_finished(_receipt(playback_position=0.1, interrupted=False))
    assert len(finished) == 2 and not finished[1].interrupted


async def test_receipts_for_audio_the_renderer_was_never_sent_are_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _output(monkeypatch)
    finished: list[Any] = []
    out.on("playback_finished", finished.append)
    # a renderer that just joined reports playing audio of its own, before any reply
    assert out._handle_playback_started(_receipt()) == "ok"
    await out.capture_frame(_frame())  # a reply starts meanwhile
    assert out._handle_playback_finished(_receipt(playback_position=2.5, interrupted=False)) == "ok"
    assert not finished and out._pending_playback_count == 1

    # the reply's own receipts are counted
    out.flush()
    out._handle_playback_started(_receipt())
    out._handle_playback_finished(_receipt(playback_position=0.1, interrupted=False))
    assert len(finished) == 1 and finished[0].playback_position == pytest.approx(0.1)


@pytest.fixture
def no_replacement(monkeypatch: pytest.MonkeyPatch) -> None:
    """A lost renderer gets no replacement: as when its replacements ran out."""
    monkeypatch.setattr(atmee_avatar, "_MAX_REPLACEMENTS", 0)


@pytest.mark.usefixtures("no_replacement")
async def test_the_agent_gets_its_voice_back_when_the_avatar_is_lost(fake: FakeAtmee) -> None:
    async def lose_the_avatar(agent_session: FakeAgentSession) -> Any:
        fake.script("POST", START, 202, STARTED)
        room, avatar = FakeRoom(), fake.avatar()
        await avatar.start(agent_session, room)  # type: ignore[arg-type]
        output = avatar._audio_output
        assert isinstance(output, _AvatarAudioOutput)
        room.emit("participant_disconnected", _renderer("PA_1"))
        await avatar.aclose()
        assert output._lost
        return output

    # The avatar took over a running agent's voice, under the agent session's
    # wrappers: the room's sink is back under them.
    room_sink = Sink()
    output = AgentOutput(lambda: None, lambda: None, lambda: None)
    output.audio = wrapper = Sink("wrapper", next_in_chain=room_sink)
    await lose_the_avatar(FakeAgentSession(output))
    assert output.audio is wrapper and atmee_avatar._last_sink(output.audio) is room_sink

    # no wrappers: the avatar replaced the whole output, which comes back whole
    before = Sink()
    agent_session = FakeAgentSession(FakeOutput(before))
    await lose_the_avatar(agent_session)
    assert agent_session.output.audio is before

    # an avatar started first leaves the agent without audio: nothing to give back
    agent_session = FakeAgentSession()
    lost = await lose_the_avatar(agent_session)
    assert agent_session.output.audio is lost

    # another avatar's output, closed before this one started, is never given back
    previous = DataStreamAudioOutput(FakeRoom(), destination_identity="other-avatar")  # type: ignore[arg-type]
    agent_session = FakeAgentSession(FakeOutput(previous))
    lost = await lose_the_avatar(agent_session)
    assert agent_session.output.audio is lost


async def test_a_capture_waiting_for_the_renderer_ends_when_it_is_lost() -> None:
    # the base waits for the renderer's video before sending: here it never comes
    out = _AvatarAudioOutput(FakeRoom(), destination_identity="atmee-avatar-agent")  # type: ignore[arg-type]
    capture = asyncio.create_task(out.capture_frame(_frame()))
    await asyncio.sleep(0.01)
    assert not capture.done()
    out.avatar_lost()
    await asyncio.wait_for(capture, 0.1)
    out.flush()
    assert not (await asyncio.wait_for(out.wait_for_playout(), 0.1)).interrupted
    assert out._start_atask is not None
    await utils.aio.cancel_and_wait(out._start_atask)


async def test_close_stops_the_agent_waiting_on_the_avatar(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.script("POST", START, 202, STARTED)
    avatar = fake.avatar()
    await avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    output = avatar._audio_output
    assert output is not None
    _frames_go_nowhere(monkeypatch)
    await output.capture_frame(_frame())
    output.flush()
    await avatar.aclose()
    assert (await asyncio.wait_for(output.wait_for_playout(), 0.1)).interrupted


# --- replacing a lost renderer -----------------------------------------------------


def _status(event: str, sid: str = "PA_1") -> SimpleNamespace:
    data = json.dumps({"event": event}).encode()
    return SimpleNamespace(topic="atmanity-avatar_status", participant=_renderer(sid), data=data)


def _posts(fake: FakeAtmee) -> list[str]:
    return [r.path for r in fake.requests if r.method == "POST"]


async def _started_avatar(fake: FakeAtmee, *, renderer_in: bool = True) -> SimpleNamespace:
    """A started avatar, its events recorded, its renderer (``PA_1``) in the room."""
    fake.script("POST", START, 202, STARTED)
    s = SimpleNamespace(room=FakeRoom(), agent_session=FakeAgentSession(), avatar=fake.avatar())
    s.events = defaultdict(list)
    for name in ("avatar_disconnected", "avatar_replaced", "avatar_lost"):
        s.avatar.on(name, lambda ev, name=name: s.events[name].append(ev))
    await s.avatar.start(s.agent_session, s.room)
    if renderer_in:
        s.room.emit("participant_connected", _renderer("PA_1"))
    return s


async def test_a_renderer_that_left_is_replaced(fake: FakeAtmee) -> None:
    s = await _started_avatar(fake)
    first = s.avatar._audio_output
    fake.script("POST", START, 202, STARTED2)
    s.room.emit("participant_disconnected", _renderer("PA_1"))
    await _until(lambda: s.events["avatar_replaced"])

    # the dead render is ended first, then a new one is asked for, in the room
    # before the agent's voice moves to it, within what is left of the ceiling
    assert _posts(fake) == [START, END, START]
    again = fake.calls("POST", START)[1]
    assert again.query == {}  # the join is waited for by reading the session
    assert 3590 <= again.json["maxDurationSeconds"] <= 3600
    claims = _claims(again.json["livekitToken"])
    assert claims.identity == "atmee-avatar-agent" and claims.video.can_subscribe is False
    assert s.avatar.session_id == SESSION_ID2 == s.events["avatar_replaced"][0].session_id
    assert first is not None and first._lost
    assert s.avatar._audio_output is s.agent_session.audio_tails[-1]
    assert len(s.events["avatar_disconnected"]) == 1 and not s.events["avatar_lost"]

    # the replacement joins; its predecessor being reported gone again changes nothing
    s.room.emit("participant_connected", _renderer("PA_2"))
    s.room.emit("participant_disconnected", _renderer("PA_1"))
    await asyncio.sleep(0.02)
    assert len(fake.calls("POST", START)) == 2
    await s.avatar.aclose()
    assert len(fake.calls("POST", END2)) == 1


async def test_a_renderer_whose_heartbeat_stops_is_replaced(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    # hard-killed: it stays in the room, silent, for tens of seconds
    monkeypatch.setattr(atmee_avatar, "_HEARTBEAT_TIMEOUT", 0.02)
    s = await _started_avatar(fake)
    fake.script("POST", START, 202, STARTED2)
    await asyncio.sleep(0.05)
    assert not s.events["avatar_replaced"]  # never heard from: never taken for dead
    s.room.emit("data_received", _status("avatar_worker_heartbeat"))
    await _until(lambda: s.events["avatar_replaced"])
    assert _posts(fake)[1:] == [END, START] and not s.events["avatar_disconnected"]

    # the replaced renderer, still in the room, beats once more: it says
    # nothing about its replacement, whose silence is not a loss
    s.room.emit("data_received", _status("avatar_worker_heartbeat"))
    await asyncio.sleep(0.05)
    assert len(fake.calls("POST", START)) == 2 and not s.events["avatar_lost"]
    await s.avatar.aclose()


async def test_a_retiring_renderer_plays_on_until_its_replacement_is_in(fake: FakeAtmee) -> None:
    s = await _started_avatar(fake)
    first, answer = s.avatar._audio_output, asyncio.Event()
    fake.script("POST", START, 202, STARTED2, gate=answer)
    s.room.emit("data_received", _status("avatar_worker_going_away"))
    await _until(lambda: fake.calls("POST", START)[1:])
    assert first is not None and not first._lost  # still the agent's voice
    answer.set()
    await _until(lambda: s.events["avatar_replaced"])
    # its render ends only once the replacement took over
    assert first._lost
    listeners = s.room._events["participant_disconnected"]  # the replaced output is released
    assert first._handle_participant_disconnected not in listeners
    await _until(lambda: _posts(fake)[1:] == [START, END])
    # the evicted renderer leaving is not a loss
    s.room.emit("participant_disconnected", _renderer("PA_1"))
    await asyncio.sleep(0.02)
    assert len(fake.calls("POST", START)) == 2 and not s.events["avatar_lost"]


async def test_a_retiring_renderer_that_leaves_before_a_failed_replacement_is_lost(
    fake: FakeAtmee,
) -> None:
    s, answer = await _started_avatar(fake), asyncio.Event()
    fake.script("POST", START, 503, {"error": "no_capacity"}, gate=answer)
    s.room.emit("data_received", _status("avatar_worker_going_away"))
    await _until(lambda: fake.calls("POST", START)[1:])
    s.room.emit("participant_disconnected", _renderer("PA_1"))  # it leaves first
    answer.set()  # then its replacement fails: no renderer is left
    await _until(lambda: s.events["avatar_lost"])
    assert isinstance(s.events["avatar_lost"][0], AtmeeNoCapacityError)
    await _until(lambda: fake.calls("POST", END))  # its render is ended
    await s.avatar.aclose()


async def test_a_replacement_is_not_timed_against_its_predecessors_heartbeat(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(atmee_avatar, "_HEARTBEAT_TIMEOUT", 0.05)
    s = await _started_avatar(fake)
    s.room.emit("data_received", _status("avatar_worker_heartbeat"))
    fake.script("POST", START, 202, STARTED2)
    s.room.emit("data_received", _status("avatar_worker_going_away"))
    await _until(lambda: s.events["avatar_replaced"])
    # longer than the heartbeat timeout, and the replacement has not sent its first
    # heartbeat yet: it is not taken for dead, so no third render is asked for
    await asyncio.sleep(0.1)
    assert len(fake.calls("POST", START)) == 2 and not s.events["avatar_lost"]
    await s.avatar.aclose()


async def test_without_a_replacement_the_agent_goes_on_without_the_avatar(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the replacement fails
    s = await _started_avatar(fake)
    fake.script("POST", START, 503, {"error": "no_capacity"})
    s.room.emit("participant_disconnected", _renderer("PA_1"))
    await _until(lambda: s.events["avatar_lost"])
    assert isinstance(s.events["avatar_lost"][0], AtmeeNoCapacityError)
    assert s.avatar._audio_output is not None and s.avatar._audio_output._lost
    await s.avatar.aclose()

    # the replacement fails before it is requested
    s = await _started_avatar(fake)

    async def no_token(ttl_seconds: float) -> str:
        raise RuntimeError("no token")

    monkeypatch.setattr(s.avatar, "_token", no_token)
    s.room.emit("participant_disconnected", _renderer("PA_1"))
    await _until(lambda: s.events["avatar_lost"])
    assert isinstance(s.events["avatar_lost"][0], RuntimeError)
    await s.avatar.aclose()

    # replacements are capped
    monkeypatch.setattr(atmee_avatar, "_MAX_REPLACEMENTS", 0)
    s = await _started_avatar(fake)
    s.room.emit("participant_disconnected", _renderer("PA_1"))
    assert s.events["avatar_lost"] == [None]
    await s.avatar.aclose()
    assert len(fake.calls("POST", START)) == 4  # 3 starts and the failed replacement


async def test_close_during_a_replacement_ends_the_late_render(fake: FakeAtmee) -> None:
    s, answer = await _started_avatar(fake), asyncio.Event()
    fake.script("POST", START, 202, STARTED2, gate=answer)
    s.room.emit("participant_disconnected", _renderer("PA_1"))
    await _until(lambda: fake.calls("POST", START)[1:])
    await asyncio.wait_for(s.avatar.aclose(), timeout=0.1)  # never waits for the request
    answer.set()
    await _until(lambda: fake.calls("POST", END2))  # the render it opened is ended
    await _until(lambda: s.avatar._api._session is None)
    assert not s.events["avatar_replaced"]


async def test_close_during_a_retiring_replacement_ends_the_live_render_at_once(
    fake: FakeAtmee,
) -> None:
    s, answer = await _started_avatar(fake), asyncio.Event()
    fake.script("POST", START, 202, STARTED2, gate=answer)
    s.room.emit("data_received", _status("avatar_worker_going_away"))
    await _until(lambda: fake.calls("POST", START)[1:])
    await asyncio.wait_for(s.avatar.aclose(), timeout=0.1)
    # the retiring render still plays: it is ended without waiting for its replacement
    assert len(fake.calls("POST", END)) == 1 and not fake.calls("POST", END2)
    assert s.avatar._audio_output is not None and s.avatar._audio_output._lost
    answer.set()
    await _until(lambda: fake.calls("POST", END2))  # then the render the request opened
    await _until(lambda: s.avatar._api._session is None)
    assert len(fake.calls("POST", END)) == 1 and not s.events["avatar_replaced"]


@pytest.fixture
def removals(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Run in a job whose room is connected: the avatar participants it removes."""
    removed: list[str] = []

    async def remove_participant(request: lk_api.RoomParticipantIdentity) -> None:
        removed.append(request.identity)

    async def create_participant_token(
        *, identity: str, grants: lk_api.VideoGrants, **_: Any
    ) -> str:
        token = lk_api.AccessToken("APIdevkey", LIVEKIT_SECRET).with_identity(identity)
        return token.with_grants(grants).to_jwt()

    job = SimpleNamespace(
        local_participant_identity="my-agent",
        api=SimpleNamespace(room=SimpleNamespace(remove_participant=remove_participant)),
        create_participant_token=create_participant_token,
        add_shutdown_callback=lambda callback: None,
    )
    monkeypatch.setattr(atmee_avatar, "get_job_context", lambda required=False: job)
    monkeypatch.setattr(avatar_types, "get_job_context", lambda required=False: job)
    monkeypatch.setattr(FakeRoom, "isconnected", lambda self: True)
    _frames_go_nowhere(monkeypatch)  # outputs made in a connected room wait for nothing
    for name in ("_register_playback_finished_rpc", "_register_playback_started_rpc"):
        monkeypatch.setattr(DataStreamAudioOutput, name, classmethod(lambda cls, *a, **kw: None))
    return removed


async def test_close_after_a_replacement_removes_the_avatar_without_waiting_for_the_end(
    fake: FakeAtmee, removals: list[str]
) -> None:
    s, ended = await _started_avatar(fake), asyncio.Event()
    fake.script("POST", START, 202, STARTED2)
    fake.script("POST", END, 200, {}, gate=ended)  # the retiring render's end is slow
    s.room.emit("data_received", _status("avatar_worker_going_away"))
    await _until(lambda: s.events["avatar_replaced"])
    await _until(lambda: fake.calls("POST", END))
    close = asyncio.create_task(s.avatar.aclose())
    await _until(lambda: removals)  # at once, while the end is still on its way
    assert removals == ["atmee-avatar-agent"] and not close.done()
    ended.set()
    await asyncio.wait_for(close, timeout=0.1)
    assert len(fake.calls("POST", END2)) == 1 and s.avatar._api._session is None


async def test_close_during_a_replacement_removes_the_renderer_that_joins_late(
    fake: FakeAtmee, removals: list[str]
) -> None:
    s, answer = await _started_avatar(fake), asyncio.Event()
    fake.script("POST", START, 202, STARTED2, gate=answer)
    s.room.emit("data_received", _status("avatar_worker_going_away"))
    await _until(lambda: fake.calls("POST", START)[1:])
    await s.avatar.aclose()
    assert removals == ["atmee-avatar-agent"]  # the retiring renderer
    answer.set()  # its replacement joined meanwhile
    await _until(lambda: fake.calls("POST", END2))
    await _until(lambda: len(removals) == 2)
    assert removals == ["atmee-avatar-agent"] * 2


async def test_close_before_a_replacement_is_requested_requests_none(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    s, minting = await _started_avatar(fake), asyncio.Event()
    token = s.avatar._token

    async def slow_token(ttl_seconds: float) -> str:
        await minting.wait()
        return await token(ttl_seconds)

    monkeypatch.setattr(s.avatar, "_token", slow_token)
    s.room.emit("participant_disconnected", _renderer("PA_1"))
    await _until(lambda: fake.calls("POST", END))  # the dead render is ended first
    close = asyncio.create_task(s.avatar.aclose())
    await asyncio.sleep(0.02)
    minting.set()
    await asyncio.wait_for(close, timeout=0.1)
    # the replacement stopped before asking for a render, and close waited for it
    assert s.avatar._replace_task is not None and s.avatar._replace_task.done()
    assert len(fake.calls("POST", START)) == 1 and s.avatar._api._session is None
    assert not s.events["avatar_replaced"]
