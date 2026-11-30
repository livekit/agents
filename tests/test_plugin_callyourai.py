"""Tests for the callyour.ai plugin: the API client's retry rules and starting a session.

Creating a session is never retried after the server answered (it would start a second,
billed session); reads are retried on 5xx. The API's error code is kept on the exception.
"""

from __future__ import annotations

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

    async def handle(self, request: web.Request) -> web.Response:
        body = await request.json() if request.can_read_body else None
        self.requests.append((request.method, request.path, body))
        assert request.headers["Authorization"] == "Bearer test-key"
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
