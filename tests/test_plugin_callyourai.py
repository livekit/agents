"""Tests for the callyour.ai plugin: the API client's retry rules and starting a session.

Creating a session is never retried after the server answered (it would start a second,
billed session); reads are retried on 5xx. The API's error code is kept on the exception.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp import web

from livekit.agents import APIConnectOptions

pytestmark = pytest.mark.plugin("callyourai")

_OPTS = APIConnectOptions(max_retry=2, retry_interval=0.0, timeout=1.0)


class _Server:
    """A local stand-in for the API: answers each request with the next scripted reply."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, Any]] = []
        self.replies: list[tuple[int, dict[str, Any]]] = []
        self.hang = False

    async def handle(self, request: web.Request) -> web.Response:
        body = await request.json() if request.can_read_body else None
        self.requests.append((request.method, request.path, body))
        assert request.headers["Authorization"] == "Bearer test-key"
        if self.hang:
            await asyncio.sleep(1)
        status, payload = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return web.Response(status=status, text=json.dumps(payload))


@pytest.fixture
async def server() -> AsyncIterator[tuple[_Server, str]]:
    import aiohttp

    stub = _Server()
    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", stub.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    async with aiohttp.ClientSession() as http:
        stub.http = http  # type: ignore[attr-defined]
        yield stub, f"http://127.0.0.1:{port}"
    await runner.cleanup()


def _api(stub: _Server, url: str):
    from livekit.plugins.callyourai import CallyouraiAPI

    return CallyouraiAPI(
        api_key="test-key",
        api_url=url,
        conn_options=_OPTS,
        session=stub.http,  # type: ignore[attr-defined]
    )


def _error(code: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": "refused"}}


async def test_missing_api_key_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from livekit.plugins.callyourai import CallyouraiAPI, CallyouraiException

    monkeypatch.delenv("CALLYOURAI_API_KEY", raising=False)
    with pytest.raises(CallyouraiException, match="CALLYOURAI_API_KEY"):
        CallyouraiAPI()


async def test_create_session_sends_options(server: tuple[_Server, str]) -> None:
    stub, url = server
    stub.replies = [(201, {"session_id": "s1", "status": "starting"})]
    answer = await _api(stub, url).create_session(
        avatar_id="a1", livekit_url="wss://lk", livekit_token="tok", wait_seconds=30, hd=True
    )
    assert answer["session_id"] == "s1"
    assert stub.requests == [
        (
            "POST",
            "/v1/sessions",
            {
                "avatar_id": "a1",
                "livekit_url": "wss://lk",
                "livekit_token": "tok",
                "wait_seconds": 30,
                "hd": True,
            },
        )
    ]


async def test_create_session_is_not_retried_after_a_server_error(
    server: tuple[_Server, str],
) -> None:
    from livekit.plugins.callyourai import CallyouraiAPIError

    stub, url = server
    stub.replies = [(503, _error("no_capacity"))]
    with pytest.raises(CallyouraiAPIError) as raised:
        await _api(stub, url).create_session(avatar_id="a1", livekit_url="u", livekit_token="t")
    assert raised.value.code == "no_capacity"
    assert raised.value.status_code == 503
    assert len(stub.requests) == 1


async def test_client_error_keeps_its_code(server: tuple[_Server, str]) -> None:
    from livekit.plugins.callyourai import CallyouraiAPIError

    stub, url = server
    stub.replies = [(402, _error("insufficient_credits"))]
    with pytest.raises(CallyouraiAPIError) as raised:
        await _api(stub, url).get_session("s1")
    assert raised.value.code == "insufficient_credits"
    assert not raised.value.retryable
    assert len(stub.requests) == 1


async def test_reads_are_retried_on_server_errors(server: tuple[_Server, str]) -> None:
    stub, url = server
    stub.replies = [(502, _error("bad_gateway")), (200, {"status": "live"})]
    assert (await _api(stub, url).get_session("s1"))["status"] == "live"
    assert len(stub.requests) == 2


async def test_a_silent_server_times_out_and_create_is_not_retried(
    server: tuple[_Server, str],
) -> None:
    from livekit.agents import APITimeoutError
    from livekit.plugins.callyourai import CallyouraiAPI

    stub, url = server
    stub.hang = True
    api = CallyouraiAPI(
        api_key="test-key",
        api_url=url,
        conn_options=APIConnectOptions(max_retry=1, retry_interval=0.0, timeout=0.2),
        session=stub.http,  # type: ignore[attr-defined]
    )
    with pytest.raises(APITimeoutError):
        await api.get_session("s1")
    assert len(stub.requests) == 2  # a read is retried

    stub.requests.clear()
    with pytest.raises(APITimeoutError):
        await api._request("POST", "/v1/sessions", {}, idempotent=False, timeout=0.2)
    assert len(stub.requests) == 1  # the server may have started the session


async def test_the_old_exception_name_still_catches(server: tuple[_Server, str]) -> None:
    from livekit.plugins import callyourai

    stub, url = server
    stub.replies = [(402, _error("insufficient_credits"))]
    with pytest.raises(callyourai.CallyouraiError) as raised:
        await _api(stub, url).get_session("s1")
    assert raised.value.status == 402
    assert raised.value.code == "insufficient_credits"


class _JobContext:
    local_participant_identity = "agent"

    def __init__(self) -> None:
        self.tokens: list[dict[str, Any]] = []
        self.shutdown_callbacks: list[Any] = []

    async def create_participant_token(self, **kwargs: Any) -> str:
        self.tokens.append(kwargs)
        return f"token-for-{kwargs['identity']}"

    def add_shutdown_callback(self, callback: Any) -> None:
        self.shutdown_callbacks.append(callback)


def _room() -> Any:
    room = SimpleNamespace(
        name="room-1",
        remote_participants={},
        isconnected=lambda: False,
    )
    room.on = lambda *args: None
    room.off = lambda *args: None
    return room


async def test_start_mints_a_publish_on_behalf_token_and_aclose_ends_the_session(
    server: tuple[_Server, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from livekit.agents.voice.room_io import ATTRIBUTE_PUBLISH_ON_BEHALF
    from livekit.plugins.callyourai import AvatarSession, avatar as avatar_module

    stub, url = server
    job = _JobContext()
    monkeypatch.setattr(avatar_module, "get_job_context", lambda *args, **kwargs: job)
    monkeypatch.setattr(
        "livekit.agents.voice.avatar._types.get_job_context", lambda *args, **kwargs: job
    )
    stub.replies = [(201, {"session_id": "s1", "status": "starting"})]

    avatar = AvatarSession(
        avatar_id="a1",
        api_key="test-key",
        api_url=url,
        conn_options=_OPTS,
        http_session=stub.http,  # type: ignore[attr-defined]
    )
    attached: list[str] = []
    monkeypatch.setattr(avatar, "_attach", lambda: attached.append(avatar.avatar_identity))
    agent_session = SimpleNamespace(output=SimpleNamespace(audio=None), on=lambda *a: None)

    await avatar.start(agent_session, _room(), livekit_url="wss://lk")  # type: ignore[arg-type]

    assert avatar.session_id == "s1"
    assert attached == ["callyourai-avatar"]
    assert job.tokens[0]["identity"] == "callyourai-avatar"
    assert job.tokens[0]["kind"] == "agent"
    assert job.tokens[0]["attributes"] == {ATTRIBUTE_PUBLISH_ON_BEHALF: "agent"}
    assert stub.requests[0][2]["livekit_token"] == "token-for-callyourai-avatar"

    stub.replies = [(200, {})]
    agent_session.off = lambda *a: None  # type: ignore[attr-defined]
    await avatar.aclose()
    assert stub.requests[-1][:2] == ("DELETE", "/v1/sessions/s1")
    assert avatar.session_id is None


async def test_unknown_gesture_is_rejected() -> None:
    from livekit.plugins.callyourai import AvatarSession

    avatar = AvatarSession(avatar_id="a1", api_key="test-key")
    with pytest.raises(ValueError, match="wave"):
        await avatar.set_action("dance")


def _started_avatar(stub: _Server, url: str, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, list]:
    """An avatar as it is after start(): session s1, a room, and _attach recorded."""
    from livekit.plugins.callyourai import AvatarSession

    avatar = AvatarSession(
        avatar_id="a1",
        api_key="test-key",
        api_url=url,
        conn_options=_OPTS,
        http_session=stub.http,  # type: ignore[attr-defined]
    )
    avatar._session_id = "s1"
    avatar._room = _room()
    attached: list[str] = []
    monkeypatch.setattr(avatar, "_attach", lambda: attached.append(avatar.avatar_identity))
    return avatar, attached


async def test_queue_handoff_keeps_the_agents_voice_when_no_video_arrives(
    server: tuple[_Server, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    stub, url = server
    stub.replies = [(200, {})]
    avatar, attached = _started_avatar(stub, url, monkeypatch)

    async def started(*args: Any, **kwargs: Any) -> bool:
        return True

    async def no_video(*args: Any, **kwargs: Any) -> bool:
        return False

    monkeypatch.setattr(avatar, "_wait_until_started", started)
    monkeypatch.setattr(avatar, "_wait_for_video", no_video)
    events: list[str] = []
    avatar.on("avatar_unavailable", lambda: events.append("unavailable"))
    avatar.on("avatar_joined", lambda: events.append("joined"))

    await avatar._join_when_ready()

    assert attached == []  # the agent's own audio output was not replaced
    assert events == ["unavailable"]
    assert stub.requests[-1][:2] == ("DELETE", "/v1/sessions/s1")
    assert avatar.session_id is None


async def test_an_avatar_that_left_before_the_handoff_does_not_get_the_agents_voice(
    server: tuple[_Server, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    stub, url = server
    stub.replies = [(200, {})]
    avatar, attached = _started_avatar(stub, url, monkeypatch)

    async def yes(*args: Any, **kwargs: Any) -> bool:
        return True

    for step in ("_wait_until_started", "_wait_for_video", "_wait_for_pause"):
        monkeypatch.setattr(avatar, step, yes)

    await avatar._join_when_ready()  # the room has no avatar any more

    assert attached == []


async def test_a_session_that_could_not_be_ended_is_left_for_aclose(
    server: tuple[_Server, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    stub, url = server
    stub.replies = [(500, _error("internal"))]
    avatar, _ = _started_avatar(stub, url, monkeypatch)

    async def never_started(*args: Any, **kwargs: Any) -> bool:
        return False

    monkeypatch.setattr(avatar, "_wait_until_started", never_started)

    await avatar._join_when_ready()

    assert avatar.session_id == "s1"


async def test_only_an_avatar_that_has_the_agents_speech_is_recovered(
    server: tuple[_Server, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    stub, url = server
    avatar, _ = _started_avatar(stub, url, monkeypatch)
    avatar._room.isconnected = lambda: True
    spawned: list[Any] = []
    monkeypatch.setattr(avatar, "_recover", lambda: "recover")
    monkeypatch.setattr(avatar, "_spawn", spawned.append)
    left = SimpleNamespace(identity=avatar.avatar_identity)

    avatar._on_participant_disconnected(left)  # it never arrived: the agent speaks itself
    assert spawned == []

    avatar._audio = object()  # e.g. Live HD took over after the normal avatar did not arrive
    avatar._on_participant_disconnected(left)
    assert spawned == ["recover"]


async def test_recovery_holds_new_speech_in_a_fresh_output(
    server: tuple[_Server, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from livekit.plugins.callyourai import avatar as avatar_module

    stub, url = server
    avatar, attached = _started_avatar(stub, url, monkeypatch)
    monkeypatch.setattr(avatar_module, "_RECOVER_GRACE_SECONDS", 0.0)
    calls: list[str] = []
    avatar._audio = SimpleNamespace(
        flush=lambda: calls.append("flush"), clear_buffer=lambda: calls.append("clear")
    )
    # the API already put the avatar back by the time the grace period is over
    avatar._room.remote_participants = {"callyourai-avatar": object()}
    events: list[str] = []
    avatar.on("avatar_recovered", lambda: events.append("recovered"))

    await avatar._recover()

    assert calls == ["flush", "clear"]
    assert attached == ["callyourai-avatar"]
    assert events == ["recovered"]
    assert stub.requests == []
