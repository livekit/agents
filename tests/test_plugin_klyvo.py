"""Tests for the Klyvo avatar plugin: the session is published in the agent's attributes,
ended with the job, and refusals keep the agent running without the avatar."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import aiohttp
import pytest

from livekit import rtc
from livekit.plugins import klyvo
from livekit.plugins.klyvo import ATTRIBUTES, AvatarSession, KlyvoException

pytestmark = pytest.mark.unit

API = "https://api.example"


class FakeResponse:
    def __init__(self, status: int, body: Any) -> None:
        self.status = status
        self._body = body

    async def json(self, content_type: str | None = "application/json") -> Any:
        if isinstance(self._body, str):
            return json.loads(self._body)
        return self._body

    async def __aenter__(self) -> FakeResponse:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None


class FakeHttp:
    """Answers like the Klyvo API: a session per POST /v1/sessions, or the given failure."""

    def __init__(
        self, *, status: int = 200, body: Any = None, error: Exception | None = None
    ) -> None:
        self.status, self.body, self.error = status, body, error
        self.calls: list[dict[str, Any]] = []
        self.opened = 0
        self.end_status = 200

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        if self.error is not None:
            raise self.error
        if url.endswith("/v1/sessions/end"):
            return FakeResponse(self.end_status, {"ended": True})
        if self.status != 200 or self.body is not None:
            return FakeResponse(self.status, self.body)
        self.opened += 1
        # the Klyvo API answers 201 Created
        return FakeResponse(201, {"session": f"tok{self.opened}", "avatar": "av1", "expires_at": 1})


class FakeParticipant:
    identity = "agent-1"

    def __init__(self) -> None:
        self.attributes: dict[str, str] = {}
        self.rpc: dict[str, Any] = {}

    def register_rpc_method(self, name: str, handler: Any) -> None:
        self.rpc[name] = handler

    def unregister_rpc_method(self, name: str) -> None:
        self.rpc.pop(name, None)

    async def set_attributes(self, attributes: dict[str, str]) -> None:
        self.attributes.update(attributes)


class FakeRoom:
    """Like rtc.Room: local_participant raises until the room is connected."""

    def __init__(self, connected: bool = True) -> None:
        self.participant = FakeParticipant()
        self.connected = connected
        self.was_connected = connected

    @property
    def local_participant(self) -> FakeParticipant:
        if not (self.connected or self.was_connected):
            raise Exception("cannot access local participant before connecting")
        return self.participant

    def isconnected(self) -> bool:
        return self.connected


class FakeJob:
    def __init__(self, room: FakeRoom, fake: bool = False) -> None:
        self.room, self.connects, self.callbacks, self.fake = room, 0, [], fake

    def is_fake_job(self) -> bool:
        return self.fake

    def add_shutdown_callback(self, callback: Any) -> None:
        self.callbacks.append(callback)

    async def connect(self) -> None:
        self.connects += 1
        self.room.connected = self.room.was_connected = True


def make(http: FakeHttp, **kwargs: Any) -> AvatarSession:
    return AvatarSession(
        avatar_id="av1", api_key="kv_test", base_url=API, http_session=http, **kwargs
    )


def test_plugin_is_registered() -> None:
    assert klyvo.__version__
    assert ATTRIBUTES == ("klyvo.session", "klyvo.avatar", "klyvo.api")


async def test_start_publishes_session_in_agent_attributes() -> None:
    http, room = FakeHttp(), FakeRoom()
    avatar = make(http, max_duration_s=900, mood="neutral")
    await avatar.start(None, room=room)
    assert room.local_participant.attributes == {
        "klyvo.session": "tok1",
        "klyvo.avatar": "av1",
        "klyvo.api": API,
    }
    call = http.calls[0]
    assert call["url"] == f"{API}/v1/sessions"
    assert call["json"] == {"avatar": "av1", "ttl_s": 600, "max_duration_s": 900, "mood": "neutral"}
    assert call["headers"]["Authorization"] == "Bearer kv_test"
    assert call["headers"]["User-Agent"].startswith("livekit-plugins-klyvo/")
    assert avatar.avatar_identity == "agent-1" and avatar.provider == "klyvo"
    await avatar.wait_for_join()


@pytest.mark.no_concurrent
async def test_start_before_the_agent_session_connects_the_room(monkeypatch) -> None:
    http, room = FakeHttp(), FakeRoom(connected=False)
    job = FakeJob(room)
    monkeypatch.setattr("livekit.plugins.klyvo.avatar.get_job_context", lambda required=True: job)
    avatar = make(http)
    await avatar.start(None, room=room)
    assert job.connects == 1 and room.local_participant.attributes["klyvo.session"] == "tok1"
    assert job.callbacks == [avatar.aclose]


async def test_room_not_connected_outside_a_job_opens_no_session() -> None:
    http, room = FakeHttp(), FakeRoom(connected=False)
    avatar = make(http)
    with pytest.raises(KlyvoException) as info:
        await avatar.start(None, room=room)
    assert info.value.code == "room_not_connected" and http.calls == []
    assert avatar.avatar_identity == ""


async def test_start_twice_reuses_the_session() -> None:
    http, room = FakeHttp(), FakeRoom()
    avatar = make(http)
    await avatar.start(None, room=room)
    await avatar.start(None, room=room)
    assert http.opened == 1


async def test_aclose_ends_session_and_clears_attributes() -> None:
    http, room = FakeHttp(), FakeRoom()
    avatar = make(http)
    await avatar.start(None, room=room)
    await avatar.aclose()
    await avatar.aclose()  # idempotent
    ends = [c for c in http.calls if c["url"].endswith("/v1/sessions/end")]
    assert len(ends) == 1 and json.loads(ends[0]["data"]) == {"session": "tok1"}
    assert ends[0]["headers"]["Content-Type"] == "text/plain"
    assert all(v == "" for v in room.local_participant.attributes.values())
    assert avatar.session is None


async def test_aclose_with_room_already_disconnected() -> None:
    http, room = FakeHttp(), FakeRoom()
    avatar = make(http)
    await avatar.start(None, room=room)
    room.connected = False
    await avatar.aclose()
    assert http.calls[-1]["url"].endswith("/v1/sessions/end")


async def test_end_failure_does_not_raise() -> None:
    http, room = FakeHttp(), FakeRoom()
    avatar = make(http)
    await avatar.start(None, room=room)
    http.error = aiohttp.ClientConnectionError("down")
    await avatar.aclose()
    assert avatar.session is None


@pytest.mark.parametrize(
    "http, code, status, retryable",
    [
        (
            FakeHttp(status=402, body={"error": "minutes_exhausted"}),
            "minutes_exhausted",
            402,
            False,
        ),
        (FakeHttp(status=429, body={"error": "session_limit"}), "session_limit", 429, True),
        (FakeHttp(status=401, body={"error": "invalid_api_key"}), "invalid_api_key", 401, False),
        (FakeHttp(status=503, body="not json"), "error", 503, True),
        (FakeHttp(body={"unexpected": True}), "invalid_response", 502, True),
        (FakeHttp(error=aiohttp.ClientConnectionError("down")), "network", 0, True),
        (FakeHttp(error=asyncio.TimeoutError()), "timeout", 0, True),
    ],
)
async def test_refusal_raises_klyvo_exception(http, code, status, retryable) -> None:
    room = FakeRoom()
    with pytest.raises(KlyvoException) as info:
        await make(http).start(None, room=room)
    assert info.value.code == code and info.value.status == status
    assert info.value.retryable is retryable
    assert room.local_participant.attributes == {}


@pytest.mark.no_concurrent
async def test_console_mode_opens_no_session(monkeypatch) -> None:
    http, room = FakeHttp(), FakeRoom(connected=False)
    job = FakeJob(room, fake=True)
    monkeypatch.setattr("livekit.plugins.klyvo.avatar.get_job_context", lambda required=True: job)
    avatar = make(http)
    await avatar.start(None, room=room)
    assert http.calls == [] and job.connects == 0 and avatar.session is None


async def test_open_request_keeps_running_for_late_answers_and_no_redirects() -> None:
    http, room = FakeHttp(), FakeRoom()
    await make(http).start(None, room=room)
    assert http.calls[0]["timeout"].total == 25
    assert http.calls[0]["allow_redirects"] is False


async def test_end_refused_does_not_raise() -> None:
    http, room = FakeHttp(), FakeRoom()
    avatar = make(http)
    await avatar.start(None, room=room)
    http.end_status = 500
    await avatar.aclose()
    assert avatar.session is None


async def test_publish_failure_frees_the_session() -> None:
    http, room = FakeHttp(), FakeRoom()

    async def broken(attributes: dict[str, str]) -> None:
        raise RuntimeError("engine closed")

    room.participant.set_attributes = broken  # type: ignore[method-assign]
    avatar = make(http)
    with pytest.raises(KlyvoException) as info:
        await avatar.start(None, room=room)
    assert info.value.code == "room_error" and avatar.session is None
    assert http.calls[-1]["url"].endswith("/v1/sessions/end")


def test_avatar_and_key_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("KLYVO_AVATAR_ID", "env-avatar")
    monkeypatch.setenv("KLYVO_API_KEY", "kv_test")
    assert AvatarSession().avatar_id == "env-avatar"


def test_configuration_errors_are_not_retryable(monkeypatch) -> None:
    monkeypatch.delenv("KLYVO_AVATAR_ID", raising=False)
    monkeypatch.delenv("KLYVO_API_KEY", raising=False)
    for kwargs, code in (
        ({"api_key": "kv_test"}, "missing_avatar_id"),
        ({"avatar_id": "av1"}, "missing_api_key"),
        ({"avatar_id": "av1", "api_key": "kv_te\nst"}, "invalid_api_key"),
        ({"avatar_id": "av1", "api_key": "kv_te\tst"}, "invalid_api_key"),
        ({"avatar_id": "av1", "api_key": "kv_t\u00e9st"}, "invalid_api_key"),
        (
            {"avatar_id": "av1", "api_key": "kv_test", "base_url": "http://api.example"},
            "invalid_base_url",
        ),
    ):
        with pytest.raises(KlyvoException) as info:
            AvatarSession(**kwargs)
        assert info.value.code == code and info.value.retryable is False


def test_base_url_from_environment_and_local_http(monkeypatch) -> None:
    monkeypatch.setenv("KLYVO_BASE_URL", "http://localhost:8790/")
    local = AvatarSession(avatar_id="av1", api_key="kv_test")
    assert local._base_url == "http://localhost:8790"


class SlowHttp(FakeHttp):
    """The answer arrives only after start() was cancelled."""

    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()

    def post(self, url: str, **kwargs: Any) -> Any:
        response = super().post(url, **kwargs)
        if url.endswith("/v1/sessions/end"):
            return response
        release = self.release

        class Waiting:
            async def __aenter__(self) -> Any:
                await release.wait()
                return await response.__aenter__()

            async def __aexit__(self, *args: Any) -> None:
                return None

        return Waiting()


async def test_cancelled_start_ends_the_session_that_opens_later() -> None:
    http, room = SlowHttp(), FakeRoom()
    avatar = make(http)
    starting = asyncio.ensure_future(avatar.start(None, room=room))
    await asyncio.sleep(0.01)
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    http.release.set()
    await asyncio.sleep(0.01)
    await avatar.aclose()
    assert http.calls[-1]["url"].endswith("/v1/sessions/end") and avatar.session is None


async def test_real_room_in_a_fake_job_is_not_console_mode() -> None:
    from livekit import rtc
    from livekit.plugins.klyvo.avatar import _console_mode

    job = FakeJob(FakeRoom(), fake=True)
    assert _console_mode(job, FakeRoom()) is True
    assert _console_mode(job, rtc.Room()) is False
    assert _console_mode(FakeJob(FakeRoom()), FakeRoom()) is False
    assert _console_mode(None, FakeRoom()) is False


@pytest.mark.no_concurrent
async def test_shutdown_callback_registered_once(monkeypatch) -> None:
    http, room = FakeHttp(), FakeRoom()
    job = FakeJob(room)
    monkeypatch.setattr("livekit.plugins.klyvo.avatar.get_job_context", lambda required=True: job)
    avatar = make(http)
    await avatar.start(None, room=room)
    await avatar.aclose()
    await avatar.start(None, room=room)
    assert len(job.callbacks) == 1


def test_empty_base_url_falls_back_to_default(monkeypatch) -> None:
    monkeypatch.setenv("KLYVO_BASE_URL", "")
    avatar = AvatarSession(avatar_id="av1", api_key="kv_test")
    assert avatar._base_url == "https://api.klyvo-ai.com"


async def test_aclose_waits_for_a_request_still_opening() -> None:
    http, room = SlowHttp(), FakeRoom()
    avatar = make(http)
    starting = asyncio.ensure_future(avatar.start(None, room=room))
    await asyncio.sleep(0.01)
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    closing = asyncio.ensure_future(avatar.aclose())  # the job shuts down before Klyvo answers
    await asyncio.sleep(0.01)
    assert not closing.done()
    http.release.set()
    await asyncio.wait_for(closing, 1)
    assert http.calls[-1]["url"].endswith("/v1/sessions/end")


@pytest.mark.no_concurrent
async def test_connect_that_leaves_the_room_disconnected_opens_no_session(monkeypatch) -> None:
    http, room = FakeHttp(), FakeRoom(connected=False)
    job = FakeJob(room)

    async def connect_without_connecting() -> None:
        job.connects += 1

    job.connect = connect_without_connecting  # type: ignore[method-assign]
    monkeypatch.setattr("livekit.plugins.klyvo.avatar.get_job_context", lambda required=True: job)
    with pytest.raises(KlyvoException) as info:
        await make(http).start(None, room=room)
    assert info.value.code == "room_not_connected" and http.calls == []


async def test_late_answer_after_timeout_is_ended(monkeypatch) -> None:
    monkeypatch.setattr("livekit.plugins.klyvo.avatar._OPEN_TIMEOUT_S", 0.01)
    http, room = SlowHttp(), FakeRoom()
    avatar = make(http)
    with pytest.raises(KlyvoException) as info:
        await avatar.start(None, room=room)
    assert info.value.code == "timeout" and info.value.retryable is True
    http.release.set()
    await asyncio.sleep(0.05)
    await avatar.aclose()
    assert http.calls[-1]["url"].endswith("/v1/sessions/end") and avatar.session is None


async def test_refusal_keeps_details_with_a_raising_client() -> None:
    """A client made with raise_for_status=True still gets Klyvo's refusal code and status."""
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    async def sessions(_request: web.Request) -> web.Response:
        return web.json_response(
            {"error": "minutes_exhausted", "message": "No minutes left"}, status=402
        )

    app = web.Application()
    app.router.add_post("/v1/sessions", sessions)
    async with TestServer(app, host="127.0.0.1") as server:
        async with aiohttp.ClientSession(raise_for_status=True) as http:
            avatar = AvatarSession(
                avatar_id="av1",
                api_key="kv_test",
                base_url=str(server.make_url("")).rstrip("/"),
                http_session=http,
            )
            with pytest.raises(KlyvoException) as caught:
                await avatar._request()
    assert caught.value.code == "minutes_exhausted"
    assert caught.value.status == 402
    assert not caught.value.retryable


def ask(room: FakeRoom, session: Any) -> Any:
    payload = session if session == "junk" else json.dumps({"session": session})
    return room.participant.rpc["klyvo.new_session"](
        rtc.RpcInvocationData("r1", "caller", payload, 30.0)
    )


async def test_page_gets_a_new_session_when_the_old_one_is_over() -> None:
    http, room = FakeHttp(), FakeRoom()
    avatar = make(http)
    await avatar.start(None, room=room)
    answer = json.loads(await ask(room, "tok1"))
    assert answer["session"] == "tok2" and answer["avatar"] == "av1" and answer["api"]
    assert room.participant.attributes["klyvo.session"] == "tok2"
    assert [json.loads(c["data"])["session"] for c in http.calls if c["url"].endswith("/end")] == [
        "tok1"
    ]
    # a second page that still has the old session gets the open one: nothing else is opened
    assert json.loads(await ask(room, "tok1"))["session"] == "tok2"
    assert http.opened == 2


async def test_two_pages_asking_together_open_one_session() -> None:
    http, room = FakeHttp(), FakeRoom()
    avatar = make(http)
    await avatar.start(None, room=room)
    answers = await asyncio.gather(ask(room, "tok1"), ask(room, "tok1"))
    assert [json.loads(a)["session"] for a in answers] == ["tok2", "tok2"] and http.opened == 2


async def test_new_sessions_are_limited() -> None:
    http, room = FakeHttp(), FakeRoom()
    avatar = make(http, max_sessions=2)
    await avatar.start(None, room=room)
    await ask(room, "tok1")
    with pytest.raises(rtc.RpcError, match="klyvo_session_refused:session_limit"):
        await ask(room, "tok2")
    assert http.opened == 2 and avatar.session is not None
    for bad in (0, 51):
        with pytest.raises(KlyvoException, match="max_sessions"):
            make(http, max_sessions=bad)


async def test_new_session_can_be_asked_again_after_a_failure(monkeypatch) -> None:
    http, room = FakeHttp(), FakeRoom()
    avatar = make(http, max_sessions=2)
    await avatar.start(None, room=room)
    http.status, http.body = 503, {"error": "unavailable", "message": "x"}
    with pytest.raises(rtc.RpcError, match="klyvo_session_unavailable:"):
        await ask(room, "tok1")
    assert avatar.session is None
    with pytest.raises(rtc.RpcError, match="unavailable:retry_later"):
        await ask(room, "tok1")
    monkeypatch.setattr(avatar, "_retry_at", 0.0)
    http.status, http.body = 200, None
    assert json.loads(await ask(room, "tok1"))["session"] == "tok2"
    with pytest.raises(rtc.RpcError, match="session_limit"):
        await ask(room, "tok2")


async def test_new_session_requests_after_close_or_malformed() -> None:
    http, room = FakeHttp(), FakeRoom()
    avatar = make(http)
    await avatar.start(None, room=room)
    for bad in ("junk", None, "", 5):
        with pytest.raises(rtc.RpcError, match="invalid_request"):
            await ask(room, bad)
    handler = room.participant.rpc["klyvo.new_session"]
    await avatar.aclose()
    assert room.participant.rpc == {}
    with pytest.raises(rtc.RpcError, match="refused:closed"):
        await handler(rtc.RpcInvocationData("r1", "caller", '{"session": "tok1"}', 30.0))
    assert http.opened == 1


class FakeAgentSession:
    def __init__(self) -> None:
        self.handlers: dict[str, list[Any]] = {}

    def on(self, event: str, handler: Any) -> None:
        self.handlers.setdefault(event, []).append(handler)

    def off(self, event: str, handler: Any) -> None:
        self.handlers[event].remove(handler)


async def test_closed_agent_gets_no_new_session_until_started_again() -> None:
    http, room, agent = FakeHttp(), FakeRoom(), FakeAgentSession()
    avatar = make(http)
    await avatar.start(agent, room=room)
    await avatar.start(agent, room=room)
    assert len(agent.handlers["close"]) == 1
    agent.handlers["close"][0](None)
    with pytest.raises(rtc.RpcError, match="refused:agent_closed"):
        await ask(room, "tok1")
    assert http.opened == 1
    await avatar.start(FakeAgentSession(), room=room)
    assert json.loads(await ask(room, "tok1"))["session"] == "tok2"


async def test_slow_end_does_not_hold_the_page(monkeypatch) -> None:
    monkeypatch.setattr("livekit.plugins.klyvo.avatar._END_WAIT_S", 0.05)
    http, room = FakeHttp(), FakeRoom()
    avatar = make(http)
    await avatar.start(None, room=room)
    release, ended = asyncio.Event(), []

    async def slow_end(session: Any) -> None:
        await release.wait()
        ended.append(session.token)

    monkeypatch.setattr(avatar, "_end", slow_end)
    assert json.loads(await ask(room, "tok1"))["session"] == "tok2"
    assert ended == []
    release.set()
    await avatar.aclose()
    assert sorted(ended) == ["tok1", "tok2"]
