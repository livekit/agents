"""Unit tests for the Atmee plugin: the ``AtmeeAPI`` client against a local scripted Atmee
API, and the avatar and text-mode TTS against fake rooms, agent sessions and speech
servers."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import traceback
import zipfile
from collections import defaultdict
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import aiohttp
import jwt
import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer

import livekit.agents.voice.avatar._types as avatar_types
import livekit.plugins.atmee._face as atmee_face
import livekit.plugins.atmee.api as atmee_api
import livekit.plugins.atmee.avatar as atmee_avatar
from livekit import api as lk_api, rtc
from livekit.agents import (
    NOT_GIVEN,
    Agent,
    AgentSession,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    ModelSettings,
    Plugin,
    utils,
)
from livekit.agents.metrics import TTSMetrics
from livekit.agents.tts._provider_format import TranscriptMarkupStripper
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession, DataStreamAudioOutput
from livekit.agents.voice.io import (
    AgentOutput,
    AudioOutput,
    PlaybackFinishedEvent,
)
from livekit.api.access_token import Claims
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
from livekit.plugins.atmee._face import Deliveries, PromptRelay
from livekit.plugins.atmee.avatar import _AvatarAudioOutput

from .fake_atmee import (
    AVATAR_ID,
    FAST,
    SPEECH,
    FakeAgentSession,
    FakeAtmee,
    FakeOutput,
    FakeRoom,
    FakeSpeechServer,
    Sink,
    delivery,
    make_avatar,
    renderer,
)
from .fake_llm import FakeLLM

pytestmark = [pytest.mark.unit, pytest.mark.no_concurrent]

OTHER_AVATAR_ID = "99999999-0000-4000-8000-000000000000"
AVATAR_EVENT = "causeur.avatar.event"
SESSION_ID = "11111111-2222-4333-8444-555555555555"
SESSION_ID2 = "66666666-7777-4888-8999-aaaaaaaaaaaa"
LIVEKIT_SECRET = "the-developers-secret-the-developers-secret"
START = "/v1/avatar_sessions"
SESSION = f"{START}/{SESSION_ID}"
END = f"{SESSION}/end"
END2 = f"{START}/{SESSION_ID2}/end"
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


def _speech_end(session_id: str) -> str:
    return f"{SPEECH}/{session_id}/end"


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


def _receipt(**event: Any) -> rtc.RpcInvocationData:
    return rtc.RpcInvocationData("request", "atmee-avatar-agent", json.dumps(event), 1.0)


def _played(
    output: Any,
    position: float,
    interrupted: bool = False,
    *,
    started: bool = True,
    reported: bool = True,
) -> None:
    """The renderer's word on a segment: it started, and where it finished
    (``reported``: by its own receipt, not an estimate)."""
    if started:
        output.emit("playback_started", None)
    event = PlaybackFinishedEvent(playback_position=position, interrupted=interrupted)
    output.renderer_reported = reported
    output.emit("playback_finished", event)
    output.renderer_reported = False


async def _start(api: AtmeeAPI, **kwargs: Any) -> atmee.AvatarSessionInfo:
    return await api.create_avatar_session(
        AVATAR_ID, livekit_url="wss://x", livekit_token="t", **kwargs
    )


async def _create_participant_token(*, identity: str, grants: lk_api.VideoGrants, **_: Any) -> str:
    token = lk_api.AccessToken("APIdevkey", LIVEKIT_SECRET).with_identity(identity)
    return token.with_grants(grants).to_jwt()


def _claims(token: str) -> Claims:
    return lk_api.TokenVerifier("APIdevkey", LIVEKIT_SECRET).verify(token)


async def _until(condition: Callable[[], Any]) -> None:
    for _ in range(200):
        if condition():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition never became true")


def _blob(mode: str, session: int, seq: int) -> dict[str, Any]:
    return {
        "v": 1,
        "keyId": "0123456789abcdef",
        "mode": mode,
        "session": session,
        "seq": seq,
        "nonce": "QEFCQ0RFRkdISUpLTE1OT1BRUlNUVVZX",
        "ct": "rxt1Ar+NCWKtzqXNwvUJ9+Ga2qVhND/jSEyA/MJqDjoHM8HOW1TkGHh+",
    }


def _prompt(blob: dict[str, Any]) -> dict[str, Any]:
    return {"type": "causeur.avatar.prompt", "blob": blob}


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
    if isinstance(exc.value, AtmeeAvatarBusyError):  # a busy avatar names its live session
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


@pytest.mark.parametrize("status", [200, 502])
async def test_avatar_joined_is_waited_for_by_reading_the_session(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    # Holding the start open until the avatar joins outlasts the proxies in
    # front of the API (they cut a response off at 120 s), so the start is
    # acknowledged at once and the session is read until its avatar is in.
    monkeypatch.setattr(atmee_api, "_JOIN_POLL_INTERVAL", 0.01)
    fake.script("POST", START, 202, STARTED)
    # Two failures exhaust the GET retries. The next poll can still see the join.
    fake.script("GET", SESSION, status, {"status": "pending"}, times=2)
    joined = {"sessionId": SESSION_ID, "status": "active", "avatarJoinedAt": "2026-11-19T10:00Z"}
    fake.script("GET", SESSION, 200, joined)
    info = await _start(fake.api(), wait_for="avatar_joined")
    assert info.status == "avatar_joined" and fake.calls("POST", START)[0].query == {}
    assert len(fake.calls("GET", SESSION)) == 3 and fake.calls("POST", END) == []


@pytest.mark.parametrize(("status", "code"), [(404, "not_found"), (503, "avatar_start_failed")])
async def test_join_poll_ends_the_render_on_a_permanent_error(
    fake: FakeAtmee, status: int, code: str
) -> None:
    fake.script("POST", START, 202, STARTED)
    fake.script("GET", SESSION, status, {"error": code})
    with pytest.raises(AtmeeStatusError) as exc:
        await _start(fake.api(), wait_for="avatar_joined")
    assert exc.value.code == code and len(fake.calls("GET", SESSION)) == 1
    assert len(fake.calls("POST", END)) == 1


async def test_a_caller_giving_up_on_the_join_wait_ends_the_render(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the caller never gets the session's id, so the render is ended for it
    monkeypatch.setattr(atmee_api, "_JOIN_POLL_INTERVAL", 0.01)
    fake.script("POST", START, 202, STARTED)
    fake.script("GET", SESSION, 200, {"status": "pending"}, times=100)
    starting = asyncio.create_task(_start(fake.api(), wait_for="avatar_joined"))
    await _until(lambda: fake.calls("GET", SESSION))
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    assert len(fake.calls("POST", END)) == 1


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

    # an outage longer than one read's retries does not end the wait: the build goes on
    fake.script("GET", path, 502, {"error": "bad_gateway"}, times=2)
    fake.script("GET", path, 200, {"id": AVATAR_ID, "status": "ready", "readyToChat": True})
    assert (await api.wait_until_ready(AVATAR_ID, poll_interval=0.01)).ready


# --- AvatarSession --------------------------------------------------------------


async def test_start_mints_token_posts_session_and_routes_audio(fake: FakeAtmee) -> None:
    fake.script("POST", START, 202, STARTED)
    agent_session = FakeAgentSession()
    avatar = make_avatar(metadata={"k": "v"})  # outside a job the client owns its HTTP session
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
        make_avatar(wait_for="joined")
    with pytest.raises(ValueError, match="wait_for"):
        await _start(fake.api(), wait_for="joined")
    with pytest.raises(AtmeeException):
        atmee.AvatarSession(avatar_id="")
    for ceiling in (0, -60):
        with pytest.raises(ValueError, match="max_duration_seconds"):
            make_avatar(max_duration_seconds=ceiling)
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
    room, agent_session, avatar = FakeRoom(), FakeAgentSession(), make_avatar()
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
    assert len(fake.calls("POST", END)) == 1 and avatar._ended and avatar._api._session is None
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


# in real time, like the other tests that reach the fake API over sockets: under virtual
# time the clock can jump to a request's timeout before its answer is read
@pytest.mark.parametrize("trigger", ["aclose", "agent_session_closed", "start_cancelled"])
async def test_close_during_a_pending_start_ends_the_late_render(
    fake: FakeAtmee, trigger: str
) -> None:
    # The start is still waiting (a v2 avatar's slow first start) when the job
    # shuts down, the agent session closes, or the caller gives up on start().
    # The request is never cut off: the render it opens could not be ended.
    answer = asyncio.Event()
    fake.script("POST", START, 202, STARTED, gate=answer)
    room, agent_session = FakeRoom(), FakeAgentSession()
    avatar = make_avatar()  # owns its HTTP session: closing it early would abort the request
    starting = asyncio.create_task(avatar.start(agent_session, room))  # type: ignore[arg-type]
    await _until(lambda: fake.calls("POST", START))
    if trigger == "start_cancelled":
        starting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await starting
        answer.set()
        await asyncio.wait_for(asyncio.gather(*avatar._settle_tasks), timeout=1)
    else:
        if trigger == "aclose":
            await asyncio.wait_for(avatar.aclose(), timeout=0.05)  # never waits for the start
        else:
            agent_session.emit("close", None)
            await _until(lambda: avatar._closed)
        answer.set()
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


@pytest.mark.parametrize("failure", ["credentials", "capacity", "teardown"])
async def test_a_failed_start_cleans_up(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    room, agent_session = FakeRoom(), FakeAgentSession()
    avatar = make_avatar(http_session=fake.session)
    rooms_seen: list[Any] = []
    base_aclose = BaseAvatarSession.aclose

    async def recording_aclose(self: Any) -> None:
        rooms_seen.append(self._room)
        await base_aclose(self)

    async def broken_close() -> None:
        raise RuntimeError("teardown broke")

    monkeypatch.setattr(BaseAvatarSession, "aclose", recording_aclose)
    if failure == "credentials":
        monkeypatch.delenv("LIVEKIT_API_SECRET")
    else:
        fake.script("POST", START, 503, {"error": "no_capacity"})
        if failure == "teardown":
            monkeypatch.setattr(avatar._api, "aclose", broken_close)

    with pytest.raises(AtmeeException if failure == "credentials" else AtmeeNoCapacityError):
        await avatar.start(agent_session, room)  # type: ignore[arg-type]
    if failure == "credentials":  # no request, so never remove a participant
        assert rooms_seen == [None] and not fake.requests
    else:
        assert rooms_seen == [room] and not fake.calls("POST", END)
    assert not any(agent_session._events.values()) and not any(room._events.values())
    with pytest.raises(AtmeeException, match="already called"):
        await avatar.start(agent_session, room)  # type: ignore[arg-type]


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

    job = SimpleNamespace(
        local_participant_identity="my-agent",
        job=SimpleNamespace(room=SimpleNamespace(name="r9")),
        create_participant_token=_create_participant_token,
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
    reported: list[bool] = []  # whether each finish is the renderer's own receipt
    out.on("playback_finished", finished.append)
    out.on("playback_finished", lambda _: reported.append(out.renderer_reported))
    await out.capture_frame(_frame(seconds=2.0))
    out._handle_playback_started(_receipt())
    out.flush()
    out.clear_buffer()
    await _until(lambda: finished)
    # just started: far short of the 2 s it was sent, which runs ahead of playback
    assert finished[0].interrupted and finished[0].playback_position < 1.0
    assert reported == [False]  # an estimate

    # the renderer's late receipt is the cleared reply's, not the next one's
    await out.capture_frame(_frame())
    out.flush()
    assert out._handle_playback_finished(_receipt(playback_position=0.5, interrupted=True)) == "ok"
    assert len(finished) == 1 and out._pending_playback_count == 1
    out._handle_playback_started(_receipt())
    out._handle_playback_finished(_receipt(playback_position=0.1, interrupted=False))
    assert len(finished) == 2 and not finished[1].interrupted
    assert reported == [False, True] and not out.renderer_reported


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


@pytest.mark.parametrize("previous", ["wrapped", "direct", "none", "avatar"])
async def test_audio_fallback_after_renderer_loss(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch, previous: str
) -> None:
    monkeypatch.setattr(atmee_avatar, "_MAX_REPLACEMENTS", 0)
    sink = Sink()
    output: Any = FakeOutput()
    if previous == "wrapped":
        output = AgentOutput(lambda: None, lambda: None, lambda: None)
        output.audio = Sink("wrapper", next_in_chain=sink)
    elif previous == "direct":
        output.audio = sink
    elif previous == "avatar":
        output.audio = DataStreamAudioOutput(FakeRoom(), destination_identity="other-avatar")  # type: ignore[arg-type]

    original = output.audio
    s = await _started_avatar(fake, output=output)
    lost = s.avatar._audio_output
    s.room.emit("participant_disconnected", renderer("PA_1"))
    await s.avatar.aclose()
    assert lost._lost
    if previous in ("wrapped", "direct"):
        assert output.audio is original and atmee_avatar._last_sink(output.audio) is sink
    else:
        assert output.audio is lost  # no playable fallback


@pytest.mark.parametrize("previous", ["direct", "none"])
async def test_a_lost_renderer_leaves_the_voice_waiting_for_no_receipt(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch, previous: str
) -> None:
    # whether or not the agent's own audio output comes back, nothing reports where
    # the voice's replies stop any more
    monkeypatch.setattr(atmee_avatar, "_MAX_REPLACEMENTS", 0)
    output: Any = FakeOutput()
    if previous == "direct":
        output.audio = Sink()
    FakeSpeechServer(fake)
    fake.reserve("spch_t", mode="text", avatarSessionId=SESSION_ID)
    voice = fake.voice()
    s = await _started_avatar(fake, voice=voice, output=output)
    voice._session().ensure_started()
    await _until(lambda: _text_connected(voice))
    assert voice._text is not None and voice._text.deliveries.receipts
    s.room.emit("participant_disconnected", renderer("PA_1"))
    await _until(lambda: s.events["avatar_lost"])
    assert not voice._text.deliveries.receipts
    await s.avatar.aclose()


@pytest.mark.parametrize("order", ["renderer-first", "session-first", "refused-after-loss"])
async def test_a_voice_carries_on_unlinked_once_its_avatar_is_lost(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch, order: str
) -> None:
    # the lost render is ended: a speech session linked to it is refused
    monkeypatch.setattr(atmee_avatar, "_MAX_REPLACEMENTS", 0)
    FakeSpeechServer(fake)
    fake.reserve("spch_1", mode="text", avatarSessionId=SESSION_ID)
    ended = {"error": "avatar_session_ended", "message": "the avatar session has ended"}
    refusal = asyncio.Event()
    if order != "renderer-first":
        fake.script("POST", SPEECH, 409, ended, gate=refusal)
    fake.reserve("spch_2", mode="text")
    voice = fake.voice()
    s = await _started_avatar(fake, voice=voice, output=FakeOutput())
    voice._session().ensure_started()
    await _until(lambda: _text_connected(voice))
    if order != "renderer-first":
        # the render's end closes its speech session before the renderer is seen leaving
        await fake.sockets[0].send_json({"type": "session.closed", "reason": "expired"})
        await fake.sockets[0].close()
        await _until(lambda: len(fake.calls("POST", SPEECH)) == 2)
        if order == "session-first":
            refusal.set()
            await _until(lambda: voice._text is not None and voice._text.stopped)
    s.room.emit("participant_disconnected", renderer("PA_1"))
    await _until(lambda: s.events["avatar_lost"])
    s.agent_session.emit("speech_created", None)  # the next reply: no voice to take back
    if order == "refused-after-loss":
        refusal.set()
        await _until(lambda: voice._text is not None and voice._text.stopped)
    elif order == "renderer-first":
        voice._session()._connection.reconnect()  # the server closes the linked session
    audio, words = await _speak(voice, "Still talking.")
    assert audio and [str(w) for w in words] == ["Still talking."]
    reserved = fake.calls("POST", SPEECH)
    assert "avatarSessionId" not in reserved[-1].json
    await s.avatar.aclose()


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
    return SimpleNamespace(topic="atmanity-avatar_status", participant=renderer(sid), data=data)


def _posts(fake: FakeAtmee) -> list[str]:
    return [r.path for r in fake.requests if r.method == "POST"]


async def _started_avatar(
    fake: FakeAtmee, *, voice: atmee.TTS | None = None, output: Any = None
) -> SimpleNamespace:
    """Start one renderer (PA_1) and record its lifecycle events."""
    fake.script("POST", START, 202, STARTED)
    s = SimpleNamespace(
        room=FakeRoom(), agent_session=FakeAgentSession(output), avatar=fake.avatar()
    )
    s.agent_session.tts = voice
    s.events = defaultdict(list)
    for name in ("avatar_disconnected", "avatar_replaced", "avatar_lost"):
        s.avatar.on(name, lambda ev, name=name: s.events[name].append(ev))
    await s.avatar.start(s.agent_session, s.room)
    s.room.emit("participant_connected", renderer("PA_1"))
    return s


async def _pending_replacement(
    fake: FakeAtmee, *, retiring: bool, announced_by: str = "event"
) -> tuple[SimpleNamespace, asyncio.Event]:
    s, answer = await _started_avatar(fake), asyncio.Event()
    fake.script("POST", START, 202, STARTED2, gate=answer)
    if retiring and announced_by == "attribute":  # set before it leaves
        changed = {"atmanity.going_away": "preempted"}
        s.room.emit("participant_attributes_changed", changed, renderer("PA_1"))
    elif retiring:
        s.room.emit("data_received", _status("avatar_worker_going_away"))
    else:
        s.room.emit("participant_disconnected", renderer("PA_1"))
    await _until(lambda: len(fake.calls("POST", START)) == 2)
    return s, answer


@pytest.mark.parametrize(
    ("retiring", "announced_by"),
    [(False, ""), (True, "event"), (True, "attribute")],
    ids=["disconnected", "retiring", "retiring-attribute"],
)
async def test_renderer_replacement_preserves_audio_until_handoff(
    fake: FakeAtmee, retiring: bool, announced_by: str
) -> None:
    s, answer = await _pending_replacement(fake, retiring=retiring, announced_by=announced_by)
    first = s.avatar._audio_output
    assert first._lost == (not retiring)
    answer.set()
    await _until(lambda: s.events["avatar_replaced"] and fake.calls("POST", END))
    assert _posts(fake) == ([START, START, END] if retiring else [START, END, START])

    again = fake.calls("POST", START)[1]
    assert again.query == {} and 3590 <= again.json["maxDurationSeconds"] <= 3600
    claims = _claims(again.json["livekitToken"])
    assert claims.identity == "atmee-avatar-agent"
    assert claims.video is not None and claims.video.can_subscribe is False
    assert claims.video.can_update_own_metadata  # to announce that it is going away
    assert s.avatar.session_id == SESSION_ID2 == s.events["avatar_replaced"][0].session_id
    assert (
        first._lost
        and first._handle_participant_disconnected not in s.room._events["participant_disconnected"]
    )
    assert s.avatar._audio_output is s.agent_session.audio_tails[-1]
    assert len(s.events["avatar_disconnected"]) == (0 if retiring else 1)

    # A late departure from the previous renderer must not replace its successor.
    s.room.emit("participant_connected", renderer("PA_2"))
    s.room.emit("participant_disconnected", renderer("PA_1"))
    assert len(s.events["avatar_disconnected"]) == (0 if retiring else 1)
    assert not s.events["avatar_lost"]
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


async def test_a_retiring_renderer_that_leaves_before_a_failed_replacement_is_lost(
    fake: FakeAtmee,
) -> None:
    s, answer = await _started_avatar(fake), asyncio.Event()
    fake.script("POST", START, 422, {"error": "invalid_request"}, gate=answer)
    s.room.emit("data_received", _status("avatar_worker_going_away"))
    await _until(lambda: fake.calls("POST", START)[1:])
    s.room.emit("participant_disconnected", renderer("PA_1"))  # it leaves first
    answer.set()  # then its replacement fails: no renderer is left
    await _until(lambda: s.events["avatar_lost"])
    assert isinstance(s.events["avatar_lost"][0], AtmeeStatusError)
    await _until(lambda: fake.calls("POST", END))  # its render is ended
    await s.avatar.aclose()


@pytest.mark.parametrize(
    ("failure", "error"),
    [("refused", AtmeeStatusError), ("token", RuntimeError), ("limit", type(None))],
)
async def test_renderer_loss_without_a_replacement(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch, failure: str, error: type
) -> None:
    async def no_token(ttl_seconds: float) -> str:
        raise RuntimeError("no token")

    s = await _started_avatar(fake)
    if failure == "refused":
        fake.script("POST", START, 422, {"error": "invalid_request"})
    elif failure == "token":
        monkeypatch.setattr(s.avatar, "_token", no_token)
    else:
        monkeypatch.setattr(atmee_avatar, "_MAX_REPLACEMENTS", 0)

    s.room.emit("participant_disconnected", renderer("PA_1"))
    await _until(lambda: s.events["avatar_lost"])
    assert isinstance(s.events["avatar_lost"][0], error)
    assert s.avatar._audio_output._lost
    assert len(fake.calls("POST", START)) == (2 if failure == "refused" else 1)


@pytest.mark.parametrize("case", ["freed", "retiring-left", "none-freed"])
async def test_a_replacement_waits_a_while_for_a_free_renderer(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    # renderers run on preemptible machines: one frees up within minutes
    monkeypatch.setattr(atmee_avatar, "_NO_CAPACITY_RETRY_BOUNDS", (0.01, 0.01))
    monkeypatch.setattr(atmee_avatar, "_NO_CAPACITY_WAIT", 0.1)
    s = await _started_avatar(fake)
    busy = {"error": "no_capacity"}
    if case == "none-freed":
        fake.script("POST", START, 503, busy, times=100)
        s.room.emit("participant_disconnected", renderer("PA_1"))
        await _until(lambda: s.events["avatar_lost"])
        assert isinstance(s.events["avatar_lost"][0], AtmeeNoCapacityError)
        assert len(fake.calls("POST", START)) > 2  # asked again, for a while
        return await s.avatar.aclose()

    answer = asyncio.Event()
    fake.script("POST", START, 503, busy)
    fake.script("POST", START, 503, busy, gate=answer)
    fake.script("POST", START, 202, STARTED2)
    if case == "retiring-left":
        s.room.emit("data_received", _status("avatar_worker_going_away"))
    else:
        s.room.emit("participant_disconnected", renderer("PA_1"))
    await _until(lambda: len(fake.calls("POST", START)) == 3)
    if case == "retiring-left":  # no renderer is left: its render ends while one is awaited
        s.room.emit("participant_disconnected", renderer("PA_1"))
    answer.set()
    await _until(lambda: s.events["avatar_replaced"])
    assert not s.events["avatar_lost"]
    assert _posts(fake) == (
        [START, START, START, END, START]
        if case == "retiring-left"
        else [START, END, START, START, START]
    )
    await s.avatar.aclose()


async def test_close_ends_the_wait_for_a_free_renderer(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(atmee_avatar, "_NO_CAPACITY_RETRY_BOUNDS", (30.0, 30.0))
    s = await _started_avatar(fake)
    fake.script("POST", START, 503, {"error": "no_capacity"})
    s.room.emit("participant_disconnected", renderer("PA_1"))
    await _until(lambda: len(fake.calls("POST", START)) == 2)
    await asyncio.sleep(0.02)  # now waiting to ask again
    await asyncio.wait_for(s.avatar.aclose(), timeout=0.2)
    await asyncio.sleep(0.02)
    assert len(fake.calls("POST", START)) == 2 and not s.events["avatar_lost"]
    assert s.avatar._replace_task is not None and s.avatar._replace_task.done()


@pytest.fixture
def removals(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Run in a job whose room is connected: the avatar participants it removes."""
    removed: list[str] = []

    async def remove_participant(request: lk_api.RoomParticipantIdentity) -> None:
        removed.append(request.identity)

    job = SimpleNamespace(
        local_participant_identity="my-agent",
        api=SimpleNamespace(room=SimpleNamespace(remove_participant=remove_participant)),
        create_participant_token=_create_participant_token,
        add_shutdown_callback=lambda callback: None,
    )
    monkeypatch.setattr(atmee_avatar, "get_job_context", lambda required=False: job)
    monkeypatch.setattr(avatar_types, "get_job_context", lambda required=False: job)
    monkeypatch.setattr(FakeRoom, "isconnected", lambda self: True)
    return removed


@pytest.mark.parametrize("replaced", [False, True], ids=["initial", "replacement"])
async def test_close_removes_the_avatar_before_a_slow_end(
    fake: FakeAtmee, removals: list[str], replaced: bool
) -> None:
    s, ended = await _started_avatar(fake), asyncio.Event()
    fake.script("POST", END, 200, {}, gate=ended)
    if replaced:
        fake.script("POST", START, 202, STARTED2)
        s.room.emit("data_received", _status("avatar_worker_going_away"))
        await _until(lambda: s.events["avatar_replaced"])
    close = asyncio.create_task(s.avatar.aclose())
    await _until(lambda: removals and fake.calls("POST", END))
    assert removals == ["atmee-avatar-agent"] and not close.done()
    ended.set()
    await asyncio.wait_for(close, timeout=0.1)
    assert s.avatar._ended and s.avatar._api._session is None
    assert len(fake.calls("POST", END2 if replaced else END)) == 1


@pytest.mark.parametrize("retiring", [False, True], ids=["disconnected", "retiring"])
async def test_close_during_replacement_ends_both_renders(
    fake: FakeAtmee, removals: list[str], retiring: bool
) -> None:
    s, answer = await _pending_replacement(fake, retiring=retiring)
    await asyncio.wait_for(s.avatar.aclose(), timeout=0.1)
    assert removals == ["atmee-avatar-agent"] and s.avatar._audio_output._lost
    assert len(fake.calls("POST", END)) == 1 and not fake.calls("POST", END2)
    answer.set()
    await _until(lambda: s.avatar._api._session is None)
    assert removals == ["atmee-avatar-agent"] * 2
    assert len(fake.calls("POST", END2)) == len(fake.calls("POST", END)) == 1
    assert not s.events["avatar_replaced"]


async def test_close_before_a_replacement_is_requested_requests_none(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    s, minting = await _started_avatar(fake), asyncio.Event()
    avatar: atmee.AvatarSession = s.avatar
    token = avatar._token

    async def slow_token(ttl_seconds: float) -> str:
        await minting.wait()
        return await token(ttl_seconds)

    monkeypatch.setattr(s.avatar, "_token", slow_token)
    s.room.emit("participant_disconnected", renderer("PA_1"))
    await _until(lambda: fake.calls("POST", END))  # the dead render is ended first
    close = asyncio.create_task(s.avatar.aclose())
    await asyncio.sleep(0.02)
    minting.set()
    await asyncio.wait_for(close, timeout=0.1)
    # the replacement stopped before asking for a render, and close waited for it
    assert s.avatar._replace_task is not None and s.avatar._replace_task.done()
    assert len(fake.calls("POST", START)) == 1 and s.avatar._api._session is None
    assert not s.events["avatar_replaced"]


# --- the face: the agent's events, avatar prompts, render-only sessions ----


def test_events_are_checked_before_anything_is_sent() -> None:
    avatar = make_avatar()
    for bad in ("furious", "", None, "Amused"):
        with pytest.raises(ValueError, match="emotion must be one of"):
            avatar.set_emotion(bad)  # type: ignore[arg-type]
    for gesture, seconds in (
        ("", None),
        ("   ", None),
        ("x" * 201, None),
        ("nods", 0),
        ("nods", 21),
        ("nods", float("nan")),
        ("nods", True),
    ):
        with pytest.raises(ValueError):
            avatar.gesture(gesture, seconds=seconds)
    assert len(atmee.EMOTIONS) == 33 and "amused" in atmee.EMOTIONS
    assert avatar._face is None and avatar._emotion is None  # nothing was opened for them


async def test_closing_before_connect_releases_the_prompt_waiter() -> None:
    room = FakeRoom()
    relay = PromptRelay(room, "atmee-avatar-agent")  # type: ignore[arg-type]
    relay.push(_blob("talking", 1, 1))
    await asyncio.sleep(0)
    await relay.aclose()
    assert not room._events["connection_state_changed"] and not room.rpcs


async def test_avatar_prompts_are_relayed_in_order_and_kept_for_a_replacement() -> None:
    room = FakeRoom()
    relay = PromptRelay(room, "atmee-avatar-agent")  # type: ignore[arg-type]
    for blob in (_blob("talking", 1, 1), _blob("listening", 1, 2), _blob("talking", 1, 3)):
        relay.push(blob)
    relay.push({"mode": "talking", "prompt": "smiles"})  # malformed: dropped
    await asyncio.sleep(0)
    assert not room.rpcs
    room.connect()
    await asyncio.sleep(0)
    assert not room.rpcs
    room.publish_video()
    await asyncio.sleep(0)
    assert not room._events["connection_state_changed"]
    sent_to = {(who, method) for who, method, _ in room.rpcs}
    assert sent_to == {("atmee-avatar-agent", "avatar.set_sealed_prompt")}
    assert room.prompts() == [("talking", 1, 1), ("listening", 1, 2), ("talking", 1, 3)]
    # a blob is relayed as it came: the plugin cannot read or change it
    assert room.rpcs[0][2] == _blob("talking", 1, 1)

    # a replacement renderer starts with nothing: the latest of each mode first
    room.rpcs.clear()
    relay.renderer_replaced()
    relay.push(_blob("listening", 2, 1))
    await _until(lambda: len(room.rpcs) == 3)
    assert room.prompts() == [("listening", 1, 2), ("talking", 1, 3), ("listening", 2, 1)]
    await relay.aclose()


async def test_the_first_event_opens_a_render_session_linked_to_the_avatar(fake: FakeAtmee) -> None:
    s = await _started_avatar(fake)
    assert not fake.calls("POST", SPEECH)  # nothing is opened until the agent asks
    fake.after_start = [_prompt(_blob("talking", 1, 1)), _prompt(_blob("listening", 1, 2))]
    fake.reserve("spch_1", mode="render", avatarSessionId=SESSION_ID)
    s.avatar.set_emotion("amused")
    s.avatar.gesture("waves hello", seconds=3)
    s.avatar.gesture("nods")
    await _until(lambda: len(fake.ws_received) == 4)

    reserved = fake.calls("POST", SPEECH)[0].json
    assert reserved["mode"] == "render" and reserved["avatarSessionId"] == SESSION_ID
    assert fake.calls("GET", "/ws")[0].headers["Authorization"] == "Bearer tok-spch_1"
    assert fake.ws_received == [
        {"type": "session.start", "session": {"model": "causeur"}},
        {"type": AVATAR_EVENT, "emotion": "amused"},
        {"type": AVATAR_EVENT, "gesture": "waves hello", "seconds": 3},
        {"type": AVATAR_EVENT, "gesture": "nods"},
    ]
    s.room.connect()
    s.room.publish_video()
    await _until(lambda: len(s.room.rpcs) == 2)
    assert s.room.prompts() == [("talking", 1, 1), ("listening", 1, 2)]

    # closing ends the render-only speech session with the render
    await s.avatar.aclose()
    assert fake.calls("POST", _speech_end("spch_1"))


async def test_an_emotion_asked_for_before_the_start_applies_once_it_is_in(fake: FakeAtmee) -> None:
    fake.script("POST", START, 202, STARTED)
    fake.reserve("spch_1", mode="render", avatarSessionId=SESSION_ID)
    avatar = fake.avatar()
    avatar.set_emotion("calm")
    avatar.gesture("waves")  # no avatar yet to show it on: dropped
    await avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    await _until(lambda: len(fake.ws_received) == 2)
    assert fake.ws_received[1] == {"type": AVATAR_EVENT, "emotion": "calm"}
    await asyncio.sleep(0.02)
    assert len(fake.ws_received) == 2


async def test_the_agents_playback_is_told_to_the_render_session(fake: FakeAtmee) -> None:
    s = await _started_avatar(fake)
    output = s.avatar._audio_output
    _played(output, 1.0)  # no speech session yet: nobody to tell
    fake.reserve("spch_1", mode="render", avatarSessionId=SESSION_ID)
    s.avatar.set_emotion("warm")
    await _until(lambda: s.avatar._face is not None and s.avatar._face.connected)

    _played(output, 1.5)
    _played(output, 0.25, interrupted=True)
    _played(output, 9.0, interrupted=True, started=False)
    _played(output, 0.5, interrupted=True, reported=False)  # an estimate
    await _until(lambda: len(fake.ws_received) == 8)
    acks = [e for e in fake.ws_received if e["type"] == "causeur.playback.ack"]
    assert [(a["delivery_id"], a["playback_id"], a["status"]) for a in acks] == [
        (1, "agent-1", "started"),
        (1, "agent-1", "finished"),
        (2, "agent-2", "started"),
        (2, "agent-2", "finished"),
        (3, "agent-3", "started"),
        (3, "agent-3", "finished"),
    ]
    # positions in playback samples (24 kHz), as the renderer reported them
    finished = [(a["played_samples"], a["interrupted"], a["position_source"]) for a in acks[1::2]]
    assert finished == [
        (36000, False, "renderer_reported"),
        (6000, True, "renderer_reported"),
        (12000, True, "unknown"),
    ]
    assert all(a["start_sample"] == 0 for a in acks)


async def test_a_dropped_render_session_is_followed_by_one_told_the_emotion_first(
    fake: FakeAtmee,
) -> None:
    s = await _started_avatar(fake)
    fake.reserve("spch_1", mode="render", avatarSessionId=SESSION_ID)
    fake.reserve("spch_2", mode="render", avatarSessionId=SESSION_ID)
    s.avatar.set_emotion("sad")
    await _until(lambda: len(fake.ws_received) == 2)
    await fake.sockets[0].close()  # dropped, no reason given
    await _until(lambda: len(fake.ws_by_socket) == 2 and len(fake.ws_by_socket[1]) == 2)
    assert fake.ws_by_socket[1] == [
        {"type": "session.start", "session": {"model": "causeur"}},
        {"type": AVATAR_EVENT, "emotion": "sad"},
    ]
    # the dropped one was ended before the next was reserved, linked as before
    order = [r.path for r in fake.requests if r.path.startswith(SPEECH)]
    assert order == [SPEECH, _speech_end("spch_1"), SPEECH]
    assert fake.calls("POST", SPEECH)[1].json["avatarSessionId"] == SESSION_ID


async def test_a_render_session_that_cannot_be_linked_stops_the_events_quietly(
    fake: FakeAtmee,
) -> None:
    s = await _started_avatar(fake)
    fake.script("POST", SPEECH, 503, {"error": "speech_unavailable", "message": "no"})
    s.avatar.set_emotion("sad")
    await _until(lambda: s.avatar._face is not None and s.avatar._face.stopped)
    s.avatar.gesture("nods")  # does nothing, raises nothing
    await asyncio.sleep(0.02)
    assert len(fake.calls("POST", SPEECH)) == 1 and not fake.calls("GET", "/ws")


@pytest.mark.parametrize("takes_over", [True, False], ids=["takes-over", "on-its-own"])
async def test_a_replacement_renderer_and_the_render_session(
    fake: FakeAtmee, takes_over: bool
) -> None:
    s = await _started_avatar(fake)
    fake.after_start = [_prompt(_blob("talking", 1, 1))]
    fake.reserve("spch_1", mode="render", avatarSessionId=SESSION_ID)
    fake.reserve("spch_2", mode="render", avatarSessionId=SESSION_ID2)
    s.avatar.set_emotion("happy")
    s.room.connect()
    s.room.publish_video()
    await _until(lambda: len(s.room.rpcs) == 1)

    if not takes_over:
        # a start for the lost session went through, but its answer never came
        refusal = {"error": "avatar_session_replaced", "message": "already replaced"}
        fake.script("POST", START, 409, refusal)
    fake.script("POST", START, 202, STARTED2)
    s.room.emit("participant_disconnected", renderer("PA_1"))
    await _until(lambda: s.events["avatar_replaced"])
    starts = fake.calls("POST", START)
    assert starts[1].json["replacesSessionId"] == SESSION_ID  # it names the session it replaces
    if takes_over:
        # it gets the latest prompt of each mode, and the render-only session goes on
        await _until(lambda: len(s.room.rpcs) == 2)
        assert s.room.prompts() == [("talking", 1, 1), ("talking", 1, 1)]
        assert len(fake.calls("POST", SPEECH)) == 1
    else:
        # it starts on its own: the agent's events go to a
        # render-only session linked to it
        assert "replacesSessionId" not in starts[2].json
        await _until(lambda: len(fake.calls("POST", SPEECH)) == 2)
        assert fake.calls("POST", SPEECH)[1].json["avatarSessionId"] == SESSION_ID2
        await _until(lambda: len(fake.ws_by_socket) == 2 and len(fake.ws_by_socket[1]) == 2)
        assert fake.ws_by_socket[1][1] == {"type": AVATAR_EVENT, "emotion": "happy"}


# --- text mode (atmee.TTS) ------------------------------------------------------------


async def test_speech_sessions_are_reserved_once(fake: FakeAtmee) -> None:
    reserved = {"sessionId": SESSION_ID, "url": "wss://s/ws", "token": "tk"}
    fake.script("POST", SPEECH, 201, {**reserved, "avatarSessionId": SESSION_ID2})
    api = fake.api()
    info = await api._create_speech_session(
        AVATAR_ID, mode="text", avatar_session_id=SESSION_ID2, language="fr-FR"
    )
    assert (info.session_id, info.url, info.token) == (SESSION_ID, "wss://s/ws", "tk")
    assert info.avatar_session_id == SESSION_ID2
    assert "tk" not in repr(info)  # the token is never logged
    assert fake.calls("POST", SPEECH)[0].json == {
        "avatarId": AVATAR_ID,
        "mode": "text",
        "maxDurationSeconds": 3600,
        "avatarSessionId": SESSION_ID2,
        "language": "fr-FR",
    }
    # a reservation is never repeated, and one with nothing to connect to is refused
    fake.script("POST", SPEECH, 503, {"error": "speech_unavailable"})
    with pytest.raises(AtmeeStatusError):
        await api._create_speech_session(AVATAR_ID, mode="text")
    assert len(fake.calls("POST", SPEECH)) == 2
    fake.script("POST", SPEECH, 201, {"sessionId": SESSION_ID})
    with pytest.raises(AtmeeException) as exc:
        await api._create_speech_session(AVATAR_ID, mode="text")
    assert exc.value.code == "invalid_response"


async def _speak(voice: atmee.TTS, text: str) -> tuple[bytes, list[Any]]:
    """Synthesize one input and collect the audio and timed words."""
    async with voice.synthesize(text) as stream:
        return await _heard(stream)


async def _heard(stream: Any) -> tuple[bytes, list[Any]]:
    audio = b""
    words: list[Any] = []
    async for ev in stream:
        audio += bytes(ev.frame.data)
        words += ev.frame.userdata.get("lk.timed_transcripts") or []
    return audio, words


def _text_done(fake: FakeAtmee) -> bool:
    return any(m["type"] == "causeur.text.done" for m in fake.ws_received)


def _text_connected(voice: atmee.TTS, session_id: str | None = None) -> bool:
    connection = voice._text._connection if voice._text is not None else None
    return (
        connection is not None
        and connection.connected
        and session_id
        in (
            None,
            connection._speech_sessions[-1] if connection._speech_sessions else None,
        )
    )


async def test_a_speech_session_error_is_logged_and_the_session_goes_on(
    fake: FakeAtmee, caplog: pytest.LogCaptureFixture
) -> None:
    server = FakeSpeechServer(fake)
    fake.reserve("spch_t", mode="text")
    voice = fake.voice()
    voice.prewarm()
    await _until(lambda: _text_connected(voice))
    error = {"type": "error", "error": {"code": "bad_event", "message": "unknown field"}}
    await server.ws.send_json(error)
    await _until(lambda: "reported an error" in caplog.text)
    record = next(r for r in caplog.records if "reported an error" in r.getMessage())
    assert record.__dict__["lk.pii.error"] == "unknown field"  # provider text, redactable
    audio, _ = await _speak(voice, "Still here.")
    assert len(audio) == 2 * 2400
    await voice.aclose()


async def test_expressive_mode_supplies_and_removes_the_atmee_prompt(fake: FakeAtmee) -> None:
    voice, model = fake.voice(), FakeLLM()
    fake.reserve("spch_t", mode="text")
    agent = Agent(instructions="test", tts=voice, llm=model, expressive=True)
    assert not voice.markup.info.nonverbals
    guide = voice.markup.llm_instructions()
    assert guide and '<expr type="expression"' in guide and '<expr type="gesture"' in guide
    async with AgentSession(turn_handling={"turn_detection": None}) as session:
        await session.start(agent)
        with patch.object(model, "chat", wraps=model.chat) as chat:
            for enabled in (True, False):
                if not enabled:
                    agent.update_options(expressive=False)
                await session.generate_reply(user_input="Hello")
                ctx = chat.call_args.kwargs["chat_ctx"]
                prompts = [m.text_content or "" for m in ctx.items if m.type == "message"]
                assert any(guide in prompt for prompt in prompts) is enabled
            assert chat.call_count == 2


async def test_text_mode_converts_split_markers_only_for_speech(fake: FakeAtmee) -> None:
    server = FakeSpeechServer(fake)
    fake.reserve("spch_t", mode="text")
    voice = fake.voice(language="english")
    agent = Agent(instructions="test", tts=voice, expressive=True)
    chunks = (
        "Hello <",
        'expr type="expression" label="am',
        'used"/> there. <expr type="gesture" label="waves',
        ' hello"/>Wait <expr type="break" label="1s"/> for ',
        '<expr type="sound" label="laugh"/><expr type="prosody" label="whisper">it</expr>.',
    )

    async def text() -> AsyncIterator[str]:
        for chunk in chunks:
            yield chunk

    async with AgentSession(turn_handling={"turn_detection": None}) as session:
        await session.start(agent)
        frames = [f async for f in Agent.default.tts_node(agent, text(), ModelSettings())]
        # Causeur takes [label] directions and gesture tags: pauses, sounds and spans go
        assert frames and list(server.texts.values()) == [
            "Hello [amused] there. <gesture:waves hello> Wait for it."
        ]
        captions = TranscriptMarkupStripper()
        captioned = "".join(captions.push(c) for c in chunks) + captions.flush()
        assert " ".join(captioned.split()) == "Hello there. Wait for it."
        assert fake.calls("POST", SPEECH)[0].json["language"] == "en"


async def test_an_unclosed_marker_does_not_hold_back_its_sentence(fake: FakeAtmee) -> None:
    server, voice = FakeSpeechServer(fake), fake.voice()
    server.hold = True
    fake.reserve("spch_t", mode="text")
    voice._set_expressive(True)
    async with voice.stream() as stream:
        stream.push_text('<expr type="expression" label="warm">This is the first sentence. ')
        stream.push_text("Here comes the second")
        await _until(lambda: server.texts)
        assert list(server.texts.values()) == ["[warm] This is the first sentence."]
    await voice.aclose()


async def test_discarded_markup_alone_finishes_without_a_speech_request(fake: FakeAtmee) -> None:
    server, voice = FakeSpeechServer(fake), fake.voice()
    fake.reserve("spch_t", mode="text")
    voice._set_expressive(True)
    async with voice.stream(conn_options=APIConnectOptions(max_retry=0)) as stream:
        stream.push_text('<expr type="unknown" label="warm"/>')
        stream.end_input()
        audio, words = await _heard(stream)
    assert audio and not any(audio)
    assert not words and not server.texts


@pytest.mark.parametrize("expressive", [False, True])
@pytest.mark.parametrize("interrupted", [False, True])
async def test_two_sentences_wait_for_one_renderer_receipt(
    fake: FakeAtmee, interrupted: bool, expressive: bool
) -> None:
    server, voice = FakeSpeechServer(fake), fake.voice()
    fake.reserve("spch_t", mode="text", avatarSessionId=SESSION_ID)
    s = await _started_avatar(fake, voice=voice)
    agent = Agent(instructions="test", tts=voice, use_tts_aligned_transcript=True)
    first = "This is the first sentence."
    second = "Here comes the second sentence."

    async def text() -> AsyncIterator[str]:
        yield f'<expr type="expression" label="warm"/> {first} ' if expressive else first + " "
        yield f'<expr type="expression" label="happy"/> {second}' if expressive else second

    async with AgentSession(
        expressive=expressive, turn_handling={"turn_detection": None}
    ) as session:
        await session.start(agent)
        frames = [f async for f in Agent.default.tts_node(agent, text(), ModelSettings())]
        assert list(server.texts.values()) == [
            f"[warm] {first} [happy] {second}" if expressive else f"{first} {second}"
        ]
        words = [w for f in frames for w in f.userdata.get("lk.timed_transcripts", [])]
        assert [(str(w), w.start_time, w.end_time) for w in words] == [
            (f"{first} {second}", 0, 0.1)
        ]
        assert len(fake.calls("POST", SPEECH)) == 1
        assert server.acks == []
        _played(s.avatar._audio_output, 0.05 if interrupted else 0.1, interrupted)
        await _until(lambda: not server.playing)
        assert [a["status"] for a in server.acks] == ["started", "finished"]
        assert server.acks[-1]["played_samples"] == (1200 if interrupted else 2400)
        assert server.acks[-1]["interrupted"] is interrupted
        assert server.violations == []


async def test_text_mode_voices_the_agents_text_and_times_its_words(fake: FakeAtmee) -> None:
    server = FakeSpeechServer(fake)
    fake.reserve("spch_t", mode="text")
    voice = fake.voice(language="fr_fr")
    assert voice.capabilities.streaming and voice.capabilities.aligned_transcript
    assert (voice.provider, voice.model, voice.sample_rate) == ("atmee", "causeur", 24000)
    voice.prewarm()  # as the agent session starts: the speech session opens before the reply
    voice.prewarm()  # asked again: the same session
    await _until(lambda: _text_connected(voice))
    assert len(fake.calls("POST", SPEECH)) == 1

    audio, words = await _speak(voice, "Hello [amused] there.")
    assert len(audio) == 2 * 2400  # the server's audio, as it came
    assert [str(w) for w in words] == ["Hello there."]  # no tags
    assert (words[0].start_time, words[0].end_time) == (0.0, 0.1)

    reserved = fake.calls("POST", SPEECH)[0].json
    assert reserved["mode"] == "text" and "avatarSessionId" not in reserved
    assert reserved["language"] == "fr-FR"
    sent = fake.ws_received
    assert sent[0] == {"type": "session.start", "session": {"model": "causeur"}}
    assert [m["type"] for m in sent[1:3]] == ["causeur.text.delta", "causeur.text.done"]
    assert server.texts[sent[1]["reply_id"]] == "Hello [amused] there."
    # with no renderer to say otherwise, the audio counts as played once handed on
    statuses = [(a["status"], a.get("played_samples")) for a in server.acks]
    assert statuses == [("started", None), ("finished", 2400)]
    assert server.acks[1]["interrupted"] is False
    ids = {(a["delivery_id"], a["playback_id"], a["start_sample"]) for a in server.acks}
    assert ids == {(1, 101, 0)}

    # One synthesis can need multiple wire messages. The server sees one reply.
    long_text = "Hello there. " * 350
    await _speak(voice, long_text)
    assert list(server.texts.values())[-1] == long_text
    assert server.violations == [] and len(fake.calls("POST", SPEECH)) == 1
    await voice.aclose()
    assert fake.calls("POST", _speech_end("spch_t"))


@pytest.mark.parametrize("streaming", [True, False])
async def test_a_reply_the_agent_stops_is_cancelled(fake: FakeAtmee, streaming: bool) -> None:
    server = FakeSpeechServer(fake)
    server.hold = True  # the server has not started voicing it yet
    fake.reserve("spch_t", mode="text")
    voice = fake.voice()
    if streaming:
        async with voice.stream() as stream:
            stream.push_text("A long story.")
            await _until(lambda: server.texts)
            assert not _text_done(fake)  # interrupted while the LLM is still writing
    else:
        async with voice.synthesize("A long story."):
            await _until(lambda: _text_done(fake))
    await _until(lambda: server.cancelled)
    assert server.cancelled == [fake.ws_received[1]["reply_id"]]


@pytest.mark.parametrize("streaming", [True, False])
async def test_closing_the_voice_ends_a_reply_in_progress(fake: FakeAtmee, streaming: bool) -> None:
    # a closed speech session reports no stop of its own: the reply waiting on it ends
    # quietly rather than forever, and no new session is reserved for it
    server = FakeSpeechServer(fake)
    server.hold = True
    fake.reserve("spch_t", mode="text")
    voice = fake.voice()
    if streaming:
        stream: Any = voice.stream()
        stream.push_text("A long story.")
        stream.end_input()
    else:
        stream = voice.synthesize("A long story.")
    await _until(lambda: _text_done(fake))
    await voice.aclose()
    audio, _ = await asyncio.wait_for(_heard(stream), timeout=1)
    assert audio == b"" and len(fake.calls("POST", SPEECH)) == 1
    await stream.aclose()


async def test_a_reply_in_progress_fails_when_its_session_drops(fake: FakeAtmee) -> None:
    server = FakeSpeechServer(fake)
    server.hold = True
    fake.reserve("spch_1", mode="text")
    fake.reserve("spch_2", mode="text")
    voice = fake.voice()
    stream = voice.synthesize("One [ Sad ][sigh]two. Three four.")
    await _until(lambda: _text_done(fake))
    first_id = fake.ws_received[1]["reply_id"]
    voiced = [{"text": "One two. ", "start_sample": 0, "end_sample": 2400}]
    for message in delivery(1, reply_id=first_id, words=voiced, end=False):
        await fake.sockets[0].send_json(message)
    await asyncio.sleep(0.02)
    server.hold = False
    await fake.sockets[0].close()
    # a new session cannot go on with the reply, as in Causeur's own LiveKit agent
    with pytest.raises(APIConnectionError):
        await _heard(stream)
    await stream.aclose()
    # the new session is told the emotion, and voices the next reply
    await _until(lambda: len(fake.ws_by_socket) > 1)
    assert fake.ws_by_socket[1][1] == {"type": AVATAR_EVENT, "emotion": "sad"}
    audio, _ = await _speak(voice, "Next.")
    assert audio
    await voice.aclose()


async def test_a_reply_opened_while_its_session_reconnects_is_voiced_by_the_new_one(
    fake: FakeAtmee,
) -> None:
    FakeSpeechServer(fake)
    fake.reserve("spch_1", mode="text")
    fake.reserve("spch_2", mode="text")
    voice = fake.voice()
    voice.prewarm()
    await _until(lambda: _text_connected(voice))
    voice._session()._connection.reconnect()  # relinked, as for a new renderer
    audio, words = await _speak(voice, "Hello there.")
    assert audio and [str(w) for w in words] == ["Hello there."]
    assert len(fake.ws_by_socket) == 2
    await voice.aclose()


async def test_a_reply_cancelled_while_its_session_reconnects_is_never_sent(
    fake: FakeAtmee,
) -> None:
    # its text, still queued, would have the new session voice it before the cancel
    FakeSpeechServer(fake)
    reconnected = asyncio.Event()
    fake.reserve("spch_1", mode="text")
    fake.reserve("spch_2", mode="text", gate=reconnected)
    voice = fake.voice()
    voice.prewarm()
    await _until(lambda: _text_connected(voice))
    connection = voice._session()._connection
    connection.reconnect()
    stream = voice.synthesize("Hello there.")
    await _until(lambda: any(m["type"] == "causeur.text.done" for m in connection._outbox))
    await stream.aclose()  # the user spoke before the new session was up
    reconnected.set()
    await _until(lambda: len(fake.ws_by_socket) == 2)
    await asyncio.sleep(0.02)
    sent = [m["type"] for m in fake.ws_by_socket[1] if "reply_id" in m]
    assert "causeur.text.delta" not in sent and "causeur.text.done" not in sent
    await voice.aclose()


@pytest.mark.parametrize(
    ("text", "timed", "rest"),
    [
        ("One [warm] two. Three 四五.", "One two. ", "Three 四五."),
        # a mark set apart by a space starts the server's next piece
        ("Et l'été ?", "Et l'été ", "?"),
        ("Et l'été ? Oui !", "Et l'été ", "? Oui !"),
    ],
    ids=["words", "spaced-mark", "spaced-mark-and-words"],
)
async def test_words_timed_after_the_audio_ended_end_with_it(
    fake: FakeAtmee, text: str, timed: str, rest: str
) -> None:
    server = FakeSpeechServer(fake)
    server.hold = True
    fake.reserve("spch_t", mode="text")
    voice = fake.voice()
    stream = voice.synthesize(text)
    await _until(lambda: _text_done(fake))
    reply_id = fake.ws_received[1]["reply_id"]
    # the server times the last words only once the reply is over
    voiced = [{"text": timed, "start_sample": 0, "end_sample": 1200}]
    for message in delivery(1, reply_id=reply_id, words=voiced):
        await fake.sockets[0].send_json(message)
    _, words = await _heard(stream)
    assert [str(w) for w in words] == [timed, rest]
    assert (words[1].start_time, words[1].end_time) == (0.05, 0.1)
    await stream.aclose()
    await voice.aclose()


async def test_stream_sends_text_before_the_reply_is_complete(fake: FakeAtmee) -> None:
    server, voice = FakeSpeechServer(fake), fake.voice()
    fake.reserve("spch_t", mode="text")
    metrics: list[TTSMetrics] = []
    voice.on("metrics_collected", metrics.append)
    async with voice.stream() as stream:
        stream.flush()  # an empty segment before the reply
        stream.push_text("This is the first sentence. ")
        await _until(lambda: server.texts)
        assert not _text_done(fake)
        stream.push_text("Here comes the second sentence.")
        stream.end_input()
        await _heard(stream)
    assert list(server.texts.values()) == [
        "This is the first sentence. Here comes the second sentence."
    ]
    assert len(metrics) == 1 and metrics[0].streamed


async def test_direct_syntheses_wait_for_separate_renderer_receipts(fake: FakeAtmee) -> None:
    server, voice = FakeSpeechServer(fake), fake.voice()
    fake.reserve("spch_t", mode="text", avatarSessionId=SESSION_ID)
    s = await _started_avatar(fake, voice=voice)
    await _speak(voice, "First reply.")
    # The server queues the second request until the first playback finishes.
    server.hold = True
    async with voice.synthesize("Second reply.") as second:
        await _until(lambda: len(server.texts) == 2)
        assert server.acks == []
        _played(s.avatar._audio_output, 0.1)
        await _until(lambda: not server.playing)
        await server.say("Second reply.", reply_id=list(server.texts)[1])
        await _heard(second)
        _played(s.avatar._audio_output, 0.05, interrupted=True)
        await _until(lambda: not server.playing)
        assert server.acks[-1]["played_samples"] == 1200
        assert server.violations == []


async def test_an_avatar_is_the_face_of_an_atmee_voice_of_its_avatar(fake: FakeAtmee) -> None:
    server, voice = FakeSpeechServer(fake), fake.voice()
    fake.reserve("spch_t", mode="text", avatarSessionId=SESSION_ID)
    fake.after_start = [_prompt(_blob("talking", 1, 1))]
    s = await _started_avatar(fake, voice=voice)
    assert s.avatar._voice is voice
    # the voice's speech session opens as soon as it has a face, linked to
    # it: the first reply does not wait for it to be reserved and started
    assert voice._text is not None
    await _until(lambda: _text_connected(voice))

    s.avatar.set_emotion("warm")  # through the voice's session: no render-only one
    s.avatar.gesture("waves hello", seconds=2)
    stream = voice.synthesize("Hi there.")
    await _until(lambda: server.playing)
    reserved = fake.calls("POST", SPEECH)
    assert len(reserved) == 1 and reserved[0].json["mode"] == "text"
    assert reserved[0].json["avatarSessionId"] == SESSION_ID
    assert {"type": AVATAR_EVENT, "emotion": "warm"} in fake.ws_received
    s.room.connect()
    s.room.publish_video()
    await _until(lambda: len(s.room.rpcs) == 1)  # its prompts reach the renderer

    # the renderer says when the reply plays, and where it stops
    got = 0
    async for ev in stream:
        got += len(ev.frame.data)
        if got >= 2 * 2400:
            break
    await asyncio.sleep(0.02)
    assert server.acks == []  # nothing is said before the renderer says it
    _played(s.avatar._audio_output, 0.1)
    await _until(lambda: len(server.acks) == 2)
    statuses = [(a["status"], a.get("played_samples")) for a in server.acks]
    assert statuses == [("started", None), ("finished", 2400)]
    await _heard(stream)
    await stream.aclose()
    assert server.violations == []


async def test_the_face_follows_the_agents_voice_across_handoffs(
    fake: FakeAtmee, caplog: pytest.LogCaptureFixture
) -> None:
    mine, other = fake.voice(), fake.voice(OTHER_AVATAR_ID)
    with caplog.at_level("WARNING"):  # a voice of another avatar: the face only lip-syncs
        s = await _started_avatar(fake, voice=other)
    assert s.avatar._voice is None and "another avatar" in caplog.text
    fake.reserve("spch_r", mode="render", avatarSessionId=SESSION_ID)
    s.avatar.set_emotion("warm")
    s.avatar.gesture("waves")
    await _until(lambda: len(fake.ws_received) == 3)
    [reservation] = fake.calls("POST", SPEECH)
    assert reservation.json["mode"] == "render" and reservation.json["avatarId"] == AVATAR_ID
    assert other._avatar is None and fake.ws_received[1:] == [
        {"type": AVATAR_EVENT, "emotion": "warm"},
        {"type": AVATAR_EVENT, "gesture": "waves"},
    ]

    avatar, agent_session = s.avatar, s.agent_session
    face = avatar._face
    fake.reserve("spch_t", mode="text", avatarSessionId=SESSION_ID)
    agent_session.hand_off(mine)  # an agent with its own Atmee voice of this avatar
    assert avatar._voice is mine and mine._avatar is avatar
    assert face.relay is None and avatar._face is None and avatar._playbacks is None
    await _until(lambda: fake.calls("POST", _speech_end("spch_r")))
    await _until(lambda: len(fake.ws_received) == 5)
    assert fake.ws_received[-1] == {"type": AVATAR_EVENT, "emotion": "warm"}
    caplog.clear()
    with caplog.at_level("WARNING"):
        agent_session.hand_off(other)  # one of another avatar: warned, not linked
    assert avatar._voice is None and mine._avatar is None and "another avatar" in caplog.text
    agent_session.tts = mine
    agent_session.hand_off(NOT_GIVEN)  # back to the session's own voice
    assert avatar._voice is mine and mine._avatar is avatar
    agent_session.hand_off(None)  # an agent that speaks with no TTS
    agent_session.tts = None
    agent_session.hand_off(NOT_GIVEN)
    assert avatar._voice is None and mine._avatar is None


async def test_a_voice_swapped_in_without_a_handoff_is_found_by_the_next_speech(
    fake: FakeAtmee,
) -> None:
    # Agent.update_options(tts=...) swaps the voice with no handoff event
    mine = fake.voice()
    s = await _started_avatar(fake)
    assert s.avatar._voice is None
    fake.reserve("spch_t", mode="text", avatarSessionId=SESSION_ID)
    s.agent_session.agent = SimpleNamespace(tts=mine)
    s.agent_session.emit("speech_created", None)
    assert s.avatar._voice is mine and mine._avatar is s.avatar


async def test_a_voice_of_another_avatar_is_warned_about_once(
    fake: FakeAtmee, caplog: pytest.LogCaptureFixture
) -> None:
    other = fake.voice(OTHER_AVATAR_ID)
    with caplog.at_level("WARNING"):
        s = await _started_avatar(fake, voice=other)
        s.agent_session.hand_off(NOT_GIVEN)  # the next agent keeps the session's voice
    assert caplog.text.count("another avatar") == 1


async def test_a_new_face_session_keeps_the_emotion_set_through_the_voice(
    fake: FakeAtmee,
) -> None:
    # a new speech session starts neutral: the emotion set earlier is sent to it first
    mine = fake.voice()
    fake.reserve("spch_t", mode="text", avatarSessionId=SESSION_ID)
    s = await _started_avatar(fake, voice=mine)
    s.avatar.set_emotion("warm")
    await _until(lambda: {"type": AVATAR_EVENT, "emotion": "warm"} in fake.ws_received)
    fake.reserve("spch_r", mode="render", avatarSessionId=SESSION_ID)
    s.agent_session.hand_off(None)  # an agent with no TTS: the face has its own session
    s.avatar.gesture("waves")
    await _until(lambda: len(fake.ws_by_socket) == 2 and len(fake.ws_by_socket[1]) == 3)
    assert fake.ws_by_socket[1][1:] == [
        {"type": AVATAR_EVENT, "emotion": "warm"},
        {"type": AVATAR_EVENT, "gesture": "waves"},
    ]


async def test_a_new_text_session_keeps_the_faces_emotion(fake: FakeAtmee) -> None:
    fake.reserve("spch_1", mode="text")
    voice = fake.voice(conn_options=FAST)
    voice._send_event({"type": AVATAR_EVENT, "emotion": "warm"})
    await _until(lambda: _text_connected(voice) and len(fake.ws_received) == 2)
    fake.script("POST", SPEECH, 429, {"error": "slow_down"})  # its successor is refused
    await fake.sockets[0].close()
    await _until(lambda: voice._text is not None and voice._text.stopped)
    fake.reserve("spch_2", mode="text")
    voice._session().ensure_started()  # what the next reply does
    await _until(lambda: len(fake.ws_by_socket) == 2 and len(fake.ws_by_socket[1]) == 2)
    assert fake.ws_by_socket[1][1] == {"type": AVATAR_EVENT, "emotion": "warm"}


async def test_losing_the_face_reserves_no_new_text_session(fake: FakeAtmee) -> None:
    server, voice = FakeSpeechServer(fake), fake.voice()
    fake.reserve("spch_t", mode="text", avatarSessionId=SESSION_ID)
    s = await _started_avatar(fake, voice=voice)
    voice._session().ensure_started()
    await _until(lambda: _text_connected(voice))
    await s.avatar.aclose()  # the face goes; the voice speaks on, on its session
    await asyncio.sleep(0.05)
    assert len(fake.calls("POST", SPEECH)) == 1
    assert voice._text is not None and not voice._text.deliveries.receipts
    assert server.violations == []


@pytest.mark.parametrize(("status", "prewarm"), [(502, False), (429, True)], ids=["5xx", "prewarm"])
async def test_a_failed_reservation_is_tried_again_for_the_reply(
    fake: FakeAtmee, status: int, prewarm: bool
) -> None:
    # A 5xx is tried again like a drop. A prewarm that cannot reserve never raises, and
    # leaves the first reply to try after a refusal that passes.
    server = FakeSpeechServer(fake)
    fake.script("POST", SPEECH, status, {"error": "refused", "message": "no"})
    voice = fake.voice(conn_options=FAST)
    if prewarm:
        voice.prewarm()
        await _until(lambda: voice._text is not None and voice._text.stopped)
    fake.reserve("spch_t", mode="text")
    audio, _ = await _speak(voice, "Still here.")
    assert len(audio) == 2 * 2400 and len(fake.calls("POST", SPEECH)) == 2
    assert server.violations == []


async def test_a_closed_voice_reserves_no_new_session(fake: FakeAtmee) -> None:
    # an agent session prewarms its agent's TTS again when its activity restarts, as
    # when a new avatar starts after the app closed the voice: a session reserved
    # then would bill until the job ends, with no voice left to end it
    server = FakeSpeechServer(fake)
    fake.reserve("spch_t", mode="text")
    voice = fake.voice()
    voice.prewarm()
    await _until(lambda: _text_connected(voice))
    await voice.aclose()
    voice.prewarm()
    with pytest.raises(APIConnectionError, match="closed"):
        await _speak(voice, "Hello.")
    await asyncio.sleep(0.02)
    assert len(fake.calls("POST", SPEECH)) == 1 and server.ws is not None


async def test_a_text_session_closed_for_good_is_not_reserved_again(fake: FakeAtmee) -> None:
    # a new session would end the same way, billed only to do so
    server = FakeSpeechServer(fake)
    fake.reserve("spch_t", mode="text")
    voice = fake.voice(conn_options=FAST)
    voice.prewarm()
    await _until(lambda: _text_connected(voice))
    # drops are counted across the voice's sessions, so a new one does not reset the count
    assert voice._text is not None
    assert voice._text._connection._transient_closes is voice._transient_closes
    await server.ws.send_json({"type": "session.closed", "reason": "balance_exhausted"})
    await server.ws.close()
    await _until(lambda: voice._text is not None and voice._text.stopped)
    for _ in range(2):
        with pytest.raises(APIError, match="balance_exhausted"):
            await _speak(voice, "Hello.")
    assert len(fake.calls("POST", SPEECH)) == 1


async def test_a_face_that_comes_while_the_prewarm_reserves_is_linked(fake: FakeAtmee) -> None:
    # the agent session started first: its prewarm reserves, unlinked, as the
    # avatar comes; the session it gets is dropped for one linked to the face
    server, voice, answer = FakeSpeechServer(fake), fake.voice(), asyncio.Event()
    fake.reserve("spch_a", mode="text", gate=answer)
    fake.reserve("spch_t", mode="text", avatarSessionId=SESSION_ID)
    voice.prewarm()
    await _until(lambda: len(fake.calls("POST", SPEECH)) == 1)
    s = await _started_avatar(fake, voice=voice)
    assert s.avatar._voice is voice and len(fake.calls("POST", SPEECH)) == 1  # still reserving
    answer.set()
    await _until(lambda: _text_connected(voice, "spch_t"))
    reserved = fake.calls("POST", SPEECH)
    assert "avatarSessionId" not in reserved[0].json
    assert reserved[1].json["avatarSessionId"] == SESSION_ID
    assert len(fake.calls("POST", _speech_end("spch_a"))) == 1
    # the session dropped while reserved was never connected to
    assert len(fake.calls("GET", "/ws")) == 1
    audio, _ = await _speak(voice, "Hello there.")
    assert audio and len(reserved) == 2
    assert server.violations == []


async def test_a_session_refused_for_want_of_a_free_session_says_why(
    fake: FakeAtmee, caplog: pytest.LogCaptureFixture
) -> None:
    full = {"error": "concurrent_session_limit", "message": "Concurrent session limit exceeded"}
    fake.script("POST", SPEECH, 402, full)
    with pytest.raises(APIError, match="counts on its own"):
        await _speak(fake.voice(conn_options=FAST), "Hello.")
    assert len(fake.calls("POST", SPEECH)) == 1  # a refusal is not asked again

    s = await _started_avatar(fake)
    fake.script("POST", SPEECH, 402, full)
    with caplog.at_level("WARNING"):
        s.avatar.set_emotion("sad")
        await _until(
            lambda: any(
                "count as the render itself" in getattr(r, "lk.pii.error", "")
                for r in caplog.records
            )
        )


async def test_failing_sessions_are_tried_again_only_a_few_times(fake: FakeAtmee) -> None:
    # each new session is reserved, and billed if voiced: after a few failures in a row
    # the next replies fail at once
    FakeSpeechServer(fake)
    voice = fake.voice(conn_options=FAST)
    full = {"error": "concurrent_session_limit", "message": "Concurrent session limit exceeded"}
    fake.script("POST", SPEECH, 402, full, times=6)
    for _ in range(6):
        with pytest.raises(APIError):
            await _speak(voice, "Hello.")
    assert len(fake.calls("POST", SPEECH)) == 4  # the first session, and three more


async def test_an_unexpected_failure_of_the_session_is_a_connection_error(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    async def broken(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        raise RuntimeError("boom")

    monkeypatch.setattr(atmee_face, "reserve_speech_session", broken)
    stream = fake.voice(conn_options=FAST).synthesize("Hello.", conn_options=FAST)
    with pytest.raises(APIConnectionError, match="boom"):
        await _heard(stream)
    await stream.aclose()
    assert calls == 1  # a bug is not tried again


async def test_a_refused_session_is_not_reserved_again_and_its_error_does_not_grow(
    fake: FakeAtmee,
) -> None:
    fake.script("POST", SPEECH, 403, {"error": "avatar_has_no_voice", "message": "no voice"})
    voice = fake.voice(conn_options=FAST)
    voice.prewarm()
    await _until(lambda: voice._text is not None and voice._text.stopped)
    for _ in range(2):
        with pytest.raises(APIError, match="no voice"):
            await _speak(voice, "Hello.")
    voice._send_event(atmee_face.emotion_event("happy"))
    await asyncio.sleep(0.02)
    assert len(fake.calls("POST", SPEECH)) == 1

    # raised again on every reply, its traceback stays as long
    text, depths = voice._text, []
    assert text is not None
    for n in range(3):
        with pytest.raises(APIError) as exc:
            text.open(f"reply_{n}")
        depths.append(len(traceback.extract_tb(exc.value.__traceback__)))
    assert depths[0] == depths[1] == depths[2]


async def test_an_emotion_does_not_reserve_a_session_in_place_of_a_stopped_one(
    fake: FakeAtmee,
) -> None:
    fake.script("POST", SPEECH, 429, {"error": "rate_limited", "message": "slow down"})
    voice = fake.voice(conn_options=FAST)
    voice.prewarm()
    await _until(lambda: voice._text is not None and voice._text.stopped)
    stopped = voice._text
    voice._send_event(atmee_face.emotion_event("happy"))
    await asyncio.sleep(0.02)
    assert len(fake.calls("POST", SPEECH)) == 1 and voice._text is stopped
    assert not voice._transient_closes


async def test_an_empty_text_is_not_sent(fake: FakeAtmee) -> None:
    stream = fake.voice().synthesize(" ")
    assert await _heard(stream) == (b"", [])
    await stream.aclose()
    assert not fake.calls("POST", SPEECH)


def test_a_voice_needs_an_avatar() -> None:
    with pytest.raises(ValueError, match="avatar_id"):
        atmee.TTS(avatar_id="")


# --- the client side of a speech session's playback ---------------------------------

ONE = {"delivery_id": 1}


def _deliveries(*, receipts: bool = True) -> SimpleNamespace:
    """A ``Deliveries`` that records what it sends, with one delivery of 2400 samples
    (0.1 s) not yet handed on; ``receipts``: a renderer says what it played."""
    p = SimpleNamespace(acks=[], cancels=[])
    p.d = Deliveries(p.acks.append, cancel=p.cancels.append)
    p.d.set_receipts(receipts)
    start, audio = delivery(1, reply_id="r1", end=False)
    p.delivery = p.d.start(start)
    assert p.d.audio(audio) is not None
    return p


def _step(p: SimpleNamespace, step: Any) -> None:
    """Run ``step`` on the delivery: a method of ``Deliveries`` and its arguments, or
    ``hand_on`` (samples, and where in the segment) and ``dropped_audio``."""
    name, *args = (step,) if isinstance(step, str) else step
    if name == "hand_on":
        samples, *at = args or [2400]
        p.d.record_handed_on(p.delivery, samples, at=at[0] if at else 0)
    elif name == "dropped_audio":  # a chunk that does not follow the last one
        pcm = base64.b64encode(bytes(20)).decode()
        assert p.d.audio({"delivery_id": 1, "offset_samples": 9, "delta": pcm}) is None
    elif name == "segment_finished":  # where the renderer says it stopped, or an estimate
        position, interrupted, *reported = args
        p.d.segment_finished(position, interrupted, reported=reported != [False])
    else:
        getattr(p.d, name)(*(args or ([ONE] if name in ("end", "clear") else [])))


def _finished(p: SimpleNamespace) -> list[Any]:
    """How each finish was reported: where, and how the plugin knows, or ``unknown``."""
    return [
        "unknown"
        if a["status"] == "error"
        else (a["played_samples"], a["interrupted"], a["position_source"])
        for a in p.acks
        if a["status"] != "started"
    ]


@pytest.mark.parametrize(
    ("steps", "acked", "finished", "cancelled"),
    [
        # the agent was interrupted before the server cleared the reply: the server is
        # asked to cut it, and the clear ends it
        (["hand_on", "segment_started", ("segment_finished", 0.05, True), "clear"], 1, 1200, True),
        # a barge-in before the renderer started it cuts the delivery too
        (["hand_on", "end", ("segment_finished", 0.0, True), "clear"], 0, 0, True),
        # cleared before the renderer stopped: it ends where the renderer stopped, never
        # past what it was sent
        (["hand_on", "segment_started", "clear", ("segment_finished", 9.0, True)], 1, 2400, False),
    ],
    ids=["interrupted", "barge-in", "clear-first"],
)
def test_an_interrupted_delivery_ends_once_the_server_and_the_renderer_have_said(
    steps: list[Any], acked: int, finished: int, cancelled: bool
) -> None:
    p = _deliveries()
    for i, step in enumerate(steps):
        assert _finished(p) == []  # nothing ends it before its last step
        if i == len(steps) - 1:  # only that it started, if the renderer said so
            assert [a["status"] for a in p.acks] == ["started"] * acked
            assert p.cancels == ([p.delivery] if cancelled else [])  # asked before the clear
        _step(p, step)
    assert _finished(p) == [(finished, True, "renderer_reported")]
    assert p.cancels == ([p.delivery] if cancelled else [])


RENDERED = "renderer_reported"


@pytest.mark.parametrize(
    ("receipts", "steps", "finished", "cancelled"),
    [
        # a natural finish waits for the server's end
        (True, ["hand_on", ("segment_finished", 0.1, False), "end"], [(2400, False, RENDERED)], 0),
        # the server takes a clear as a barrier: a natural finish already on its way when
        # it cut the reply does not answer it, so the clear is answered too, once (or
        # nothing plays until the server gives up on it, 10 s later)
        (
            True,
            ["hand_on", "end", ("segment_finished", 0.1, False), "clear", "clear"],
            [(2400, False, RENDERED), (2400, True, RENDERED)],
            0,
        ),
        # cleared before any was played, even if handed on: nothing was heard
        (True, ["clear"], [(0, True, "not_submitted")], 0),
        (True, ["hand_on", "clear"], [(0, True, "not_submitted")], 0),
        # without a renderer, what was handed on counts as played
        (False, [("hand_on", 1000), "clear"], [(1000, True, RENDERED)], 0),
        # a renderer that joins mid-delivery: the delivery began without one to report on
        # it, so it is settled as handed on, or the server waits for a finish never sent
        (
            False,
            [("hand_on", 1200), ("set_receipts", True), ("hand_on", 1200), "end"],
            [(2400, False, RENDERED)],
            0,
        ),
        # a delivery that resumes a reply mid-segment: the renderer's position (3600
        # samples) counts from the start of the segment, 1200 of them this delivery's
        (
            True,
            [("hand_on", 2400, 2400), ("segment_finished", 0.15, True), "clear"],
            [(1200, True, RENDERED)],
            1,  # asked to cut it: the clear is answered
        ),
        # where it stopped is not known: the server settles the delivery, once, rather
        # than take a guess as the renderer's word
        (True, ["hand_on", "end", ("set_receipts", False), "clear"], ["unknown"], 0),
        # an estimated interruption still asks the server to cut the reply
        (True, ["hand_on", ("segment_finished", 0.05, True, False), "clear"], ["unknown"], 1),
        # a natural finish must report every sample the server sent
        (False, ["dropped_audio", "hand_on", "end"], ["unknown"], 0),
    ],
    ids=[
        "natural",
        "clear-crossing-a-finish",
        "cleared-unplayed",
        "cleared-unplayed-handed-on",
        "no-renderer",
        "renderer-joins",
        "mid-segment",
        "renderer-gone",
        "estimate",
        "audio-dropped",
    ],
)
def test_a_delivery_is_reported_as_far_as_the_plugin_knows(
    receipts: bool, steps: list[Any], finished: list[Any], cancelled: int
) -> None:
    p = _deliveries(receipts=receipts)
    for step in steps:
        _step(p, step)
    _step(p, ("segment_finished", 0.1, False))  # a late receipt changes nothing
    assert _finished(p) == finished and p.cancels == [p.delivery] * cancelled


def test_a_delivery_with_no_audio_is_finished_at_its_end() -> None:
    # nothing reaches the renderer, so no receipt would ever settle it
    acks: list[dict[str, Any]] = []
    d = Deliveries(acks.append)
    d.set_receipts(True)
    start, _, end = delivery(1, reply_id="r1")
    assert d.start(start) is not None
    d.end(end)
    assert [(a["status"], a["played_samples"], a["interrupted"]) for a in acks] == [
        ("finished", 0, False)
    ]


def test_playback_audio_out_of_order_or_at_another_rate_is_ignored() -> None:
    assert (
        Deliveries(lambda _: None).start({"delivery_id": 1, "playback_id": 1, "sample_rate": 16000})
        is None
    )
    p, pcm = _deliveries(), base64.b64encode(bytes(20)).decode()
    assert p.d.audio({"delivery_id": 1, "offset_samples": 5, "delta": pcm}) is None
    assert p.d.audio({"delivery_id": 2, "offset_samples": 2400, "delta": pcm}) is None
    # an empty chunk drops nothing: the delivery still finishes naturally
    p = _deliveries()
    assert p.d.audio({"delivery_id": 1, "offset_samples": 2400, "delta": ""}) is None
    _step(p, "hand_on")
    _step(p, ("segment_finished", 0.1, False))
    _step(p, "end")
    assert _finished(p) == [(2400, False, "renderer_reported")]
