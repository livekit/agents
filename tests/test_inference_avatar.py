"""Unit tests for livekit.agents.inference.AvatarSession.

Covers model-string parsing, credential resolution, the gateway create call
(payload/headers/idempotency), that the worker room token is left to the
gateway to mint, error mapping, that the response sample rate drives the
DataStream audio sink, the terminate_token contract, double-start guarding, and
the standalone (no job context) room paths.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit import rtc
from livekit.agents import AgentSession, APIStatusError
from livekit.agents._hosted_logs import _redact
from livekit.agents.inference import avatar as avatar_mod
from livekit.agents.inference._utils import HEADER_INFERENCE_PROVIDER
from livekit.agents.inference.avatar import AvatarSession, _parse_avatar_model
from livekit.agents.types import APIConnectOptions

pytestmark = pytest.mark.unit


def _make_avatar(**kwargs: Any) -> AvatarSession:
    defaults: dict[str, Any] = {
        "model": "lemonslice",
        "api_key": "test-key",
        "api_secret": "test-secret-long-enough-for-hs256-signing",
        "base_url": "https://example.livekit.cloud/v1",
    }
    defaults.update(kwargs)
    return AvatarSession(**defaults)


class TestParseAvatarModel:
    @pytest.mark.parametrize(
        "model,provider,avatar_id",
        [
            ("lemonslice", "lemonslice", None),
            ("lemonslice/agent_abc", "lemonslice", "agent_abc"),
            ("lemonslice/", "lemonslice", None),
            ("bey/face_1", "bey", "face_1"),
        ],
    )
    def test_valid(self, model: str, provider: str, avatar_id: str | None) -> None:
        assert _parse_avatar_model(model) == (provider, avatar_id)

    @pytest.mark.parametrize("model", ["", "/foo", "  "])
    def test_invalid_provider_raises(self, model: str) -> None:
        with pytest.raises(ValueError):
            _parse_avatar_model(model)


class TestCredentials:
    def test_defaults_and_identity(self) -> None:
        av = _make_avatar()
        assert av.provider == "lemonslice"
        assert av.avatar_identity == "lemonslice-inference-avatar"

    def test_env_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("LIVEKIT_INFERENCE_API_KEY", raising=False)
        monkeypatch.delenv("LIVEKIT_INFERENCE_API_SECRET", raising=False)
        monkeypatch.setenv("LIVEKIT_API_KEY", "env-key")
        monkeypatch.setenv("LIVEKIT_API_SECRET", "env-secret")
        av = AvatarSession("lemonslice", base_url="https://x/v1")
        assert av._api_key == "env-key"
        assert av._api_secret == "env-secret"

    def test_missing_key_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for var in (
            "LIVEKIT_INFERENCE_API_KEY",
            "LIVEKIT_API_KEY",
            "LIVEKIT_INFERENCE_API_SECRET",
            "LIVEKIT_API_SECRET",
        ):
            monkeypatch.delenv(var, raising=False)
        with pytest.raises(ValueError):
            AvatarSession("lemonslice", base_url="https://x/v1")

    def test_custom_identity(self) -> None:
        av = _make_avatar(avatar_participant_identity="custom-id")
        assert av.avatar_identity == "custom-id"


class TestConstructorValidation:
    def test_image_url_and_model_id_conflict_raises(self) -> None:
        # A catalog id in the model string and an image_url are mutually
        # exclusive (the gateway rejects both); the constructor fails fast.
        with pytest.raises(ValueError, match="not both"):
            _make_avatar(
                model="lemonslice/agent_abc", extra_kwargs={"image_url": "https://x/y.png"}
            )

    def test_extra_kwargs_is_copied(self) -> None:
        # A later mutation of the caller's dict must not change what we send.
        extra: dict[str, Any] = {"prompt": "hi"}
        av = _make_avatar(extra_kwargs=extra)
        extra["prompt"] = "changed"
        assert av._extra_kwargs == {"prompt": "hi"}


async def test_extra_kwargs_splits_known_and_unknown_keys() -> None:
    """Known LemonSliceOptions keys map onto first-class gateway fields; any
    other key is forwarded verbatim under extra_kwargs (gateway allowlist)."""
    captured: dict[str, Any] = {}

    async def handler(request: web.Request) -> web.Response:
        captured["body"] = await request.json()
        return web.json_response({"session_id": "AVS_1"})

    async with _gateway(handler) as (base_url, session):
        av = _make_avatar(
            base_url=base_url,
            http_session=session,
            extra_kwargs={"idle_prompt": "look attentive", "some_future_knob": True},
        )
        await _call_create(av)

    body = captured["body"]
    assert body["idle_prompt"] == "look attentive"  # known -> first-class field
    assert body["extra_kwargs"] == {"some_future_knob": True}  # unknown -> passthrough


@contextlib.asynccontextmanager
async def _gateway(handler, path: str = "/v1/avatar/sessions"):  # type: ignore[no-untyped-def]
    """Start an aiohttp test server exposing POST `path`."""
    app = web.Application()
    app.router.add_post(path, handler)
    server = TestServer(app)
    await server.start_server()
    session = aiohttp.ClientSession()
    try:
        base_url = str(server.make_url("/v1"))
        yield base_url, session
    finally:
        await session.close()
        await server.close()


@pytest.fixture
def _instant_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    # the first retry otherwise waits a fixed 0.1s, whatever retry_interval says
    monkeypatch.setattr(APIConnectOptions, "_interval_for_retry", lambda self, n: 0.0)


async def _call_create(av: AvatarSession) -> dict[str, Any]:
    return await av._create_session(
        room_name="my-room",
        room_sid="RM_123",
        livekit_url="wss://example.livekit.cloud",
        agent_identity="agent-worker-1",
    )


async def test_create_session_success() -> None:
    captured: dict[str, Any] = {}

    async def handler(request: web.Request) -> web.Response:
        captured["headers"] = dict(request.headers)
        captured["body"] = await request.json()
        return web.json_response(
            {"session_id": "AVS_1", "provider_session_id": "ls_abc", "sample_rate": 16000}
        )

    async with _gateway(handler) as (base_url, session):
        av = _make_avatar(
            model="lemonslice",
            base_url=base_url,
            http_session=session,
            extra_kwargs={
                "image_url": "https://example.com/face.png",
                "prompt": "be expressive",
                "idle_timeout": 300,
            },
        )
        resp = await _call_create(av)

    assert resp["session_id"] == "AVS_1"
    assert resp["provider_session_id"] == "ls_abc"

    body = captured["body"]
    assert body["provider"] == "lemonslice"
    assert body["avatar_identity"] == "lemonslice-inference-avatar"
    assert body["avatar_name"] == "lemonslice-inference-avatar"
    assert body["agent_identity"] == "agent-worker-1"
    assert body["room_name"] == "my-room"
    assert body["room_sid"] == "RM_123"
    # Known LemonSliceOptions keys map onto the gateway's first-class fields.
    assert body["image_url"] == "https://example.com/face.png"
    assert body["prompt"] == "be expressive"
    assert body["idle_timeout_s"] == 300
    assert "extra_kwargs" not in body

    headers = captured["headers"]
    assert headers["Authorization"].startswith("Bearer ")
    assert headers[HEADER_INFERENCE_PROVIDER] == "lemonslice"
    assert headers["Idempotency-Key"]


async def test_avatar_id_from_model_string() -> None:
    captured: dict[str, Any] = {}

    async def handler(request: web.Request) -> web.Response:
        captured["body"] = await request.json()
        return web.json_response({"session_id": "AVS_1"})

    async with _gateway(handler) as (base_url, session):
        av = _make_avatar(model="lemonslice/agent_abc", base_url=base_url, http_session=session)
        await _call_create(av)

    assert captured["body"]["avatar_id"] == "agent_abc"
    assert "image_url" not in captured["body"]


@pytest.mark.usefixtures("_instant_retries")
async def test_idempotency_key_stable_across_retries() -> None:
    keys: list[str] = []

    async def handler(request: web.Request) -> web.Response:
        keys.append(request.headers["Idempotency-Key"])
        if len(keys) < 3:
            return web.json_response({"error": "unavailable"}, status=503)
        return web.json_response({"session_id": "AVS_1"})

    async with _gateway(handler) as (base_url, session):
        av = _make_avatar(
            base_url=base_url,
            http_session=session,
            conn_options=APIConnectOptions(max_retry=3, retry_interval=0.0, timeout=5.0),
        )
        resp = await _call_create(av)

    assert resp["session_id"] == "AVS_1"
    assert len(keys) == 3
    assert len(set(keys)) == 1, "idempotency key must be stable across retries"


async def test_non_retryable_error_not_retried(caplog: pytest.LogCaptureFixture) -> None:
    calls = {"n": 0}

    async def handler(request: web.Request) -> web.Response:
        calls["n"] += 1
        return web.json_response({"error": "not enabled"}, status=403)

    async with _gateway(handler) as (base_url, session):
        av = _make_avatar(
            base_url=base_url,
            http_session=session,
            conn_options=APIConnectOptions(max_retry=3, retry_interval=0.0, timeout=5.0),
        )
        with pytest.raises(APIStatusError) as exc:
            await _call_create(av)

    assert exc.value.status_code == 403
    assert calls["n"] == 1, "a 403 is non-retryable and must not be retried"
    assert "avatar gateway request failed; retrying" not in caplog.messages


@pytest.mark.usefixtures("_instant_retries")
async def test_server_error_retried_then_raised(caplog: pytest.LogCaptureFixture) -> None:
    calls = {"n": 0}

    async def handler(request: web.Request) -> web.Response:
        calls["n"] += 1
        return web.json_response({"error": "boom"}, status=502)

    async with _gateway(handler) as (base_url, session):
        av = _make_avatar(
            base_url=base_url,
            http_session=session,
            conn_options=APIConnectOptions(max_retry=2, retry_interval=0.0, timeout=5.0),
        )
        with pytest.raises(APIStatusError) as exc:
            await _call_create(av)

    assert exc.value.status_code == 502
    assert calls["n"] == 3, "502 is retryable: initial try + 2 retries"
    retry_logs = [
        _redact(record)
        for record in caplog.records
        if record.getMessage() == "avatar gateway request failed; retrying"
    ]
    assert [record.__dict__["attempt"] for record in retry_logs] == [1, 2]
    assert all(record.__dict__["status_code"] == 502 for record in retry_logs)
    assert all(record.exc_info is None for record in retry_logs)


class _FakeSink:
    def __init__(self, **kwargs: Any) -> None:
        self.sample_rate = kwargs.get("sample_rate")


class _FakeOutput:
    def __init__(self) -> None:
        self.sink: Any = None

    def replace_audio_tail(self, sink: Any) -> None:
        self.sink = sink


class _FakeAgentSession:
    def __init__(self) -> None:
        self.output = _FakeOutput()

    def on(self, *_a: Any, **_k: Any) -> None:
        pass

    def emit(self, *_a: Any, **_k: Any) -> None:
        pass


class _FakeRoom:
    name = "my-room"

    def isconnected(self) -> bool:
        # False so the base class registers a connection callback instead of
        # launching the participant-join wait task (which would hang offline).
        return False

    def on(self, *_a: Any, **_k: Any) -> None:
        pass

    def off(self, *_a: Any, **_k: Any) -> None:
        pass


class _FakeJobRoom:
    sid = "RM_123"


class _FakeJob:
    room = _FakeJobRoom()


class _FakeJobCtx:
    local_participant_identity = "agent-worker-1"
    job = _FakeJob()

    def add_shutdown_callback(self, *_a: Any, **_k: Any) -> None:
        pass


async def test_start_uses_response_sample_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    """The DataStream sink is created with the gateway-reported sample rate,
    not a hardcoded per-provider constant, and terminate_token is captured
    from the create response for later use by aclose()."""

    async def handler(request: web.Request) -> web.Response:
        return web.json_response(
            {
                "session_id": "AVS_1",
                "provider_session_id": "ls_1",
                "terminate_token": "tt_1",
                "sample_rate": 24000,
            }
        )

    monkeypatch.setattr(avatar_mod, "get_job_context", lambda *a, **k: _FakeJobCtx())
    monkeypatch.setattr(avatar_mod, "DataStreamAudioOutput", _FakeSink)

    async with _gateway(handler) as (base_url, session):
        av = _make_avatar(
            base_url=base_url,
            http_session=session,
            extra_kwargs={"image_url": "https://example.com/face.png"},
        )
        agent_session = _FakeAgentSession()
        await av.start(
            agent_session,  # type: ignore[arg-type]
            _FakeRoom(),  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
        )

    assert av.session_id == "AVS_1"
    assert av.provider_session_id == "ls_1"
    assert av._terminate_token == "tt_1"
    assert isinstance(agent_session.output.sink, _FakeSink)
    assert agent_session.output.sink.sample_rate == 24000


async def test_start_sends_mint_inputs_and_no_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gateway mints the avatar worker's room token, so start() must send
    the fields it mints from — and must not send a token of its own. A
    client-signed token could not be trusted to carry lk.avatar_provider, which
    server-side avatar-minutes metering keys on."""
    captured: dict[str, Any] = {}

    async def handler(request: web.Request) -> web.Response:
        captured["body"] = await request.json()
        return web.json_response({"session_id": "AVS_1", "provider_session_id": "ls_1"})

    monkeypatch.setattr(avatar_mod, "get_job_context", lambda *a, **k: _FakeJobCtx())
    monkeypatch.setattr(avatar_mod, "DataStreamAudioOutput", _FakeSink)

    async with _gateway(handler) as (base_url, session):
        av = _make_avatar(base_url=base_url, http_session=session, avatar_participant_name="Ada")
        agent_session = _FakeAgentSession()
        await av.start(
            agent_session,  # type: ignore[arg-type]
            _FakeRoom(),  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
        )

    body = captured["body"]
    assert "livekit_token" not in body, "the gateway mints the worker token, not the SDK"
    # The mint inputs: roomJoin scope, worker identity/name, publish-on-behalf.
    assert body["room_name"] == "my-room"
    assert body["avatar_identity"] == "lemonslice-inference-avatar"
    assert body["avatar_name"] == "Ada"
    assert body["agent_identity"] == "agent-worker-1"
    assert body["room_sid"] == "RM_123"


async def test_start_without_livekit_url_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """LIVEKIT_URL is still required (the provider dials it); the room project's
    key/secret are not, since the SDK no longer signs anything."""
    monkeypatch.delenv("LIVEKIT_URL", raising=False)
    monkeypatch.setattr(avatar_mod, "get_job_context", lambda *a, **k: _FakeJobCtx())

    av = _make_avatar()
    with pytest.raises(ValueError, match="livekit_url"):
        await av.start(
            _FakeAgentSession(),  # type: ignore[arg-type]
            _FakeRoom(),  # type: ignore[arg-type]
        )


async def test_start_twice_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A second start() must not create a second paid provider session or lose
    the first session's terminate handle."""
    calls = {"n": 0}

    async def handler(request: web.Request) -> web.Response:
        calls["n"] += 1
        return web.json_response({"session_id": "AVS_1", "provider_session_id": "ls_1"})

    monkeypatch.setattr(avatar_mod, "get_job_context", lambda *a, **k: _FakeJobCtx())
    monkeypatch.setattr(avatar_mod, "DataStreamAudioOutput", _FakeSink)

    async with _gateway(handler) as (base_url, session):
        av = _make_avatar(base_url=base_url, http_session=session)
        agent_session = _FakeAgentSession()
        await av.start(
            agent_session,  # type: ignore[arg-type]
            _FakeRoom(),  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
        )

        with pytest.raises(RuntimeError, match="only be called once"):
            await av.start(
                agent_session,  # type: ignore[arg-type]
                _FakeRoom(),  # type: ignore[arg-type]
                livekit_url="wss://example.livekit.cloud",
            )

    assert calls["n"] == 1, "second start() must not call the gateway again"
    assert av.provider_session_id == "ls_1", "the first session's terminate handle must survive"


@pytest.mark.parametrize("action", ["start", "close", "cancel_close"])
async def test_concurrent_start_or_close_keeps_one_terminable_session(
    monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    """Hold the first paid create open while another caller starts or closes."""
    submitted = asyncio.Event()
    respond = asyncio.Event()
    released = asyncio.Event()
    creates: list[str] = []
    terminated: list[dict[str, Any]] = []

    async def handler(request: web.Request) -> web.Response:
        if request.path.endswith("/terminate"):
            terminated.append(await request.json())
            released.set()
            return web.json_response({"terminated": True})

        creates.append(request.headers["Idempotency-Key"])
        n = len(creates)
        if n == 1:
            submitted.set()
            await respond.wait()
        return web.json_response(
            {
                "session_id": f"AVS_{n}",
                "provider_session_id": f"ls_{n}",
                "terminate_token": f"tt_{n}",
            }
        )

    monkeypatch.setattr(avatar_mod, "get_job_context", lambda *a, **k: _FakeJobCtx())

    async with _gateway(handler, path="/v1/avatar/{tail:.*}") as (base_url, session):
        av = _make_avatar(base_url=base_url, http_session=session)

        async def start() -> None:
            await av.start(
                AgentSession(vad=None),
                rtc.Room(),
                livekit_url="wss://example.livekit.cloud",
            )

        first = asyncio.create_task(start())
        try:
            await asyncio.wait_for(submitted.wait(), timeout=2)
            if action == "cancel_close":
                waiter = asyncio.create_task(av.aclose())
                await asyncio.sleep(0)
                waiter.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiter
            elif action == "close":
                closing = asyncio.gather(av.aclose(), av.aclose())
                await asyncio.sleep(0)  # both shutdown callbacks run before the response
            else:
                with pytest.raises(RuntimeError, match="only be called once"):
                    await start()
        finally:
            respond.set()
            await first

        if action == "cancel_close":
            # No second close may be needed to initiate the terminate request.
            await asyncio.wait_for(released.wait(), timeout=1)
            await av.aclose()
        elif action == "close":
            await closing
        else:
            await av.aclose()

    assert len(creates) == 1
    assert terminated == [
        {"provider": "lemonslice", "provider_session_id": "ls_1", "terminate_token": "tt_1"}
    ]
    assert av.provider_session_id is None


@pytest.mark.virtual_time
async def test_close_before_room_ready_prevents_late_avatar_create(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A room SID is not needed to close a session that has yet to reach the gateway."""
    from unittest.mock import AsyncMock

    class ConnectingRoom(_FakeRoom):
        sid: asyncio.Future[str] = asyncio.Future()

    monkeypatch.setattr(_FakeJobRoom, "sid", "")
    monkeypatch.setattr(avatar_mod, "get_job_context", lambda *a, **k: _FakeJobCtx())
    av = _make_avatar()
    create = AsyncMock(return_value={"session_id": "AVS_1"})
    monkeypatch.setattr(av, "_create_session", create)
    room = ConnectingRoom()
    first = asyncio.create_task(
        av.start(
            AgentSession(vad=None),
            room,  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
        )
    )
    await asyncio.sleep(0)
    await asyncio.wait_for(av.aclose(), timeout=1)
    room.sid.set_result("RM_123")
    with pytest.raises(RuntimeError, match="closed"):
        await first
    create.assert_not_awaited()


class _FakeBrokenOutput:
    def replace_audio_tail(self, sink: Any) -> None:
        raise RuntimeError("boom")


class _FakeBrokenAgentSession(_FakeAgentSession):
    def __init__(self) -> None:
        super().__init__()
        self.output = _FakeBrokenOutput()  # type: ignore[assignment]


async def test_start_ids_set_before_audio_rebind(monkeypatch: pytest.MonkeyPatch) -> None:
    """session_id/provider_session_id/terminate_token must be recorded before
    the audio-output rebind, so a failure in the rebind still leaves a
    terminable (billable) session rather than an orphaned one."""

    async def handler(request: web.Request) -> web.Response:
        return web.json_response(
            {"session_id": "AVS_1", "provider_session_id": "ls_1", "terminate_token": "tt_1"}
        )

    monkeypatch.setattr(avatar_mod, "get_job_context", lambda *a, **k: _FakeJobCtx())

    async with _gateway(handler) as (base_url, session):
        av = _make_avatar(base_url=base_url, http_session=session)
        with pytest.raises(RuntimeError, match="boom"):
            await av.start(
                _FakeBrokenAgentSession(),  # type: ignore[arg-type]
                _FakeRoom(),  # type: ignore[arg-type]
                livekit_url="wss://example.livekit.cloud",
            )

    assert av.provider_session_id == "ls_1"
    assert av._terminate_token == "tt_1"


class _FakeLocalParticipant:
    identity = "standalone-agent"


class _FakeConnectedRoom:
    name = "my-room"

    def isconnected(self) -> bool:
        return True

    @property
    def local_participant(self) -> Any:
        return _FakeLocalParticipant()

    @property
    def sid(self) -> Any:
        async def _get() -> str:
            return "RM_789"

        return _get()

    def on(self, *_a: Any, **_k: Any) -> None:
        pass

    def off(self, *_a: Any, **_k: Any) -> None:
        pass


async def test_start_standalone_connected_room(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a job context, a connected room's local_participant/sid drive
    start() (guarded by isconnected(), not a bare local_participant access,
    which raises on a real rtc.Room instead of returning None)."""
    captured: dict[str, Any] = {}

    async def handler(request: web.Request) -> web.Response:
        captured["body"] = await request.json()
        return web.json_response({"session_id": "AVS_1", "provider_session_id": "ls_1"})

    monkeypatch.setattr(avatar_mod, "get_job_context", lambda *a, **k: None)
    monkeypatch.setattr(avatar_mod, "DataStreamAudioOutput", _FakeSink)

    async with _gateway(handler) as (base_url, session):
        av = _make_avatar(base_url=base_url, http_session=session)
        await av.start(
            _FakeAgentSession(),  # type: ignore[arg-type]
            _FakeConnectedRoom(),  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
        )

        # isconnected() == True also makes the base class eagerly spawn a
        # join-wait task; this fake doesn't implement remote_participants
        # (out of scope for this test), so retrieve/discard its exception
        # rather than leaving it unretrieved at garbage-collection time.
        join_task = av._wait_avatar_join_task
        if join_task is not None:
            join_task.cancel()
            with contextlib.suppress(BaseException):
                await join_task

    assert captured["body"]["agent_identity"] == "standalone-agent"
    assert captured["body"]["room_sid"] == "RM_789"


async def test_start_standalone_disconnected_room_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a job context and a disconnected room, start() must raise the
    documented, actionable RuntimeError rather than an opaque error from the
    rtc layer (Room.local_participant raises rather than returning None)."""
    monkeypatch.setattr(avatar_mod, "get_job_context", lambda *a, **k: None)

    av = _make_avatar()
    with pytest.raises(RuntimeError, match="needs a connected room"):
        await av.start(
            _FakeAgentSession(),  # type: ignore[arg-type]
            _FakeRoom(),  # type: ignore[arg-type]
            livekit_url="wss://example.livekit.cloud",
        )


async def test_aclose_terminates_session() -> None:
    """aclose() calls the gateway terminate endpoint (with the terminate_token
    the gateway requires) so the provider session stops billing instead of
    lingering until idle timeout."""
    terminate_bodies: list[dict[str, Any]] = []

    async def handler(request: web.Request) -> web.Response:
        terminate_bodies.append(await request.json())
        return web.json_response({"terminated": True})

    async with _gateway(handler, path="/v1/avatar/sessions/terminate") as (base_url, session):
        av = _make_avatar(base_url=base_url, http_session=session)
        av._provider_session_id = "ls_abc"
        av._terminate_token = "tt_abc"
        # No room/agent were started; base aclose() no-ops on cleanup.
        await av.aclose()

    assert len(terminate_bodies) == 1
    assert terminate_bodies[0] == {
        "provider": "lemonslice",
        "provider_session_id": "ls_abc",
        "terminate_token": "tt_abc",
    }
    # cleared on a confirmed terminate, so a second aclose() does not re-terminate.
    assert av.provider_session_id is None
    assert av._terminate_token is None


async def test_aclose_skips_terminate_without_token() -> None:
    """If the create response never returned a terminate_token, aclose() must
    not call the gateway at all (it would just 400) — it logs and moves on."""
    calls = {"n": 0}

    async def handler(request: web.Request) -> web.Response:
        calls["n"] += 1
        return web.json_response({"terminated": True})

    async with _gateway(handler, path="/v1/avatar/sessions/terminate") as (base_url, session):
        av = _make_avatar(base_url=base_url, http_session=session)
        av._provider_session_id = "ls_abc"
        # av._terminate_token left None, as if the gateway never returned one.
        await av.aclose()  # must not raise

    assert calls["n"] == 0, "terminate must not be attempted without a terminate_token"


async def test_aclose_terminate_failure_keeps_ids_and_runs_base_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed terminate must not raise, must leave the ids in place so a
    subsequent aclose() call can retry, and must not block the base class's
    own cleanup."""
    from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession

    base_aclose_calls = {"n": 0}
    orig_base_aclose = BaseAvatarSession.aclose

    async def spy_base_aclose(self: Any) -> None:
        base_aclose_calls["n"] += 1
        await orig_base_aclose(self)

    monkeypatch.setattr(BaseAvatarSession, "aclose", spy_base_aclose)

    async def handler(request: web.Request) -> web.Response:
        return web.json_response({"error": "boom"}, status=500)

    async with _gateway(handler, path="/v1/avatar/sessions/terminate") as (base_url, session):
        av = _make_avatar(base_url=base_url, http_session=session)
        av._provider_session_id = "ls_abc"
        av._terminate_token = "tt_abc"

        await av.aclose()  # must not raise

    assert base_aclose_calls["n"] == 1
    assert av.provider_session_id == "ls_abc", "must survive a failed terminate for a retry"
    assert av._terminate_token == "tt_abc"


async def test_aclose_without_session_is_noop() -> None:
    av = _make_avatar()
    # No provider session created; aclose() must not raise.
    await av.aclose()
