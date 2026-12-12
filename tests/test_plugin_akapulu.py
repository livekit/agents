"""Akapulu AvatarSession starts a LiveKit session and sends audio over DataStream."""

from __future__ import annotations

import asyncio
import functools
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import jwt
import pytest

from livekit import api, rtc
from livekit.agents import APIConnectionError, APIStatusError, JobContext
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession, _datastream_io as ds
from livekit.agents.voice.room_io import ATTRIBUTE_PUBLISH_ON_BEHALF
from livekit.plugins import akapulu
from livekit.plugins.akapulu import avatar

pytestmark = pytest.mark.unit

LIVEKIT_API_KEY = "test-key"
LIVEKIT_API_SECRET = "test-secret-long-enough-for-hs256-signing"
AVATAR_ID = "11111111-1111-4111-8111-111111111111"
SESSION_ID = "22222222-2222-4222-8222-222222222222"


def _job_context() -> SimpleNamespace:
    ctx = SimpleNamespace(local_participant_identity="agent", _job_token_client=None)
    ctx.create_participant_token = functools.partial(JobContext.create_participant_token, ctx)
    return ctx


class _Response:
    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self._body = body

    async def text(self) -> str:
        return self._body

    async def __aenter__(self) -> _Response:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


class _Session:
    def __init__(self, response: _Response | BaseException) -> None:
        self._response = response
        self.posts: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> _Response:
        self.posts.append({"url": url, **kwargs})
        if isinstance(self._response, BaseException):
            raise self._response
        return self._response


@pytest.fixture
def output_cls(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    output_cls = MagicMock()
    monkeypatch.setattr(BaseAvatarSession, "start", AsyncMock())
    monkeypatch.setattr(avatar, "DataStreamAudioOutput", output_cls)
    monkeypatch.setattr(avatar, "get_job_context", lambda required=False: _job_context())
    return output_cls


def _http(monkeypatch: pytest.MonkeyPatch, session: _Session) -> None:
    monkeypatch.setattr(avatar.utils.http_context, "http_session", lambda: session)


async def _start(session: avatar.AvatarSession, **kwargs: Any) -> MagicMock:
    agent_session = MagicMock()
    room = MagicMock()
    room.name = "room"
    await session.start(
        agent_session,
        room,
        livekit_url="wss://example.livekit.cloud",
        livekit_api_key=LIVEKIT_API_KEY,
        livekit_api_secret=LIVEKIT_API_SECRET,
        **kwargs,
    )
    return agent_session


def test_public_api_exports_avatar_session_only() -> None:
    assert akapulu.__all__ == ["AvatarSession", "__version__"]
    assert not hasattr(akapulu, "create_akapulu_livekit_call")
    assert not hasattr(akapulu, "mint_avatar_token")


async def test_start_sends_audio_over_datastream(
    output_cls: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    http = _Session(_Response(200, json.dumps({"session_id": SESSION_ID})))
    _http(monkeypatch, http)
    session = avatar.AvatarSession(
        avatar_id=AVATAR_ID,
        api_key="akapulu-key",
        api_url="https://akapulu.test",
    )
    agent_session = await _start(session)

    output_cls.assert_called_once()
    kwargs = output_cls.call_args.kwargs
    assert kwargs["destination_identity"] == "Avatar"
    assert kwargs["sample_rate"] == avatar.SAMPLE_RATE
    assert kwargs["wait_remote_track"] == rtc.TrackKind.KIND_VIDEO
    assert kwargs["wait_playback_start"] is True
    agent_session.output.replace_audio_tail.assert_called_once_with(output_cls.return_value)
    assert session.session_id == SESSION_ID
    assert http.posts[0]["url"] == "https://akapulu.test/api/live-sessions/"
    assert http.posts[0]["headers"]["Authorization"] == "Bearer akapulu-key"
    assert http.posts[0]["json"]["transport"] == "livekit"
    assert http.posts[0]["json"]["avatar_id"] == AVATAR_ID


async def test_start_mints_a_publish_on_behalf_token(
    output_cls: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    http = _Session(_Response(200, json.dumps({"session_id": SESSION_ID})))
    _http(monkeypatch, http)
    session = avatar.AvatarSession(avatar_id=AVATAR_ID, api_key="akapulu-key")
    await _start(session)

    token = http.posts[0]["json"]["avatar_token"]
    claims = api.TokenVerifier(LIVEKIT_API_KEY, LIVEKIT_API_SECRET).verify(token)
    payload = jwt.decode(token, LIVEKIT_API_SECRET, algorithms=["HS256"])
    assert payload["kind"] == "agent"
    assert claims.identity == "Avatar"
    assert claims.video is not None
    assert claims.video.room_join is True
    assert claims.video.room == "room"
    assert claims.attributes == {ATTRIBUTE_PUBLISH_ON_BEHALF: "agent"}


async def test_start_uses_a_custom_avatar_identity(
    output_cls: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    http = _Session(_Response(200, json.dumps({"session_id": SESSION_ID})))
    _http(monkeypatch, http)
    session = avatar.AvatarSession(
        avatar_id=AVATAR_ID,
        api_key="akapulu-key",
        avatar_participant_identity="my-avatar",
    )
    await _start(session)
    assert output_cls.call_args.kwargs["destination_identity"] == "my-avatar"
    assert session.avatar_identity == "my-avatar"


async def test_api_status_error_keeps_the_status(
    output_cls: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    _http(monkeypatch, _Session(_Response(401, "unauthorized")))
    session = avatar.AvatarSession(avatar_id=AVATAR_ID, api_key="bad-key")
    with pytest.raises(APIStatusError) as exc_info:
        await _start(session)
    assert exc_info.value.status_code == 401
    output_cls.assert_not_called()


async def test_api_connection_error_on_transport_failure(
    output_cls: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    _http(monkeypatch, _Session(aiohttp.ClientConnectionError("offline")))
    session = avatar.AvatarSession(avatar_id=AVATAR_ID, api_key="akapulu-key")
    with pytest.raises(APIConnectionError):
        await _start(session)
    output_cls.assert_not_called()


def test_requires_an_api_key_when_starting_a_session(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AKAPULU_API_KEY", raising=False)
    session = avatar.AvatarSession(avatar_id=AVATAR_ID)
    assert session._api_key is None


async def test_start_requires_livekit_url(
    output_cls: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LIVEKIT_URL", raising=False)
    session = avatar.AvatarSession(avatar_id=AVATAR_ID, api_key="akapulu-key")
    agent_session = MagicMock()
    room = MagicMock()
    room.name = "room"
    with pytest.raises(ValueError, match="LIVEKIT_URL"):
        await session.start(agent_session, room)
    output_cls.assert_not_called()


async def test_start_requires_an_api_key(
    output_cls: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AKAPULU_API_KEY", raising=False)
    session = avatar.AvatarSession(avatar_id=AVATAR_ID)
    with pytest.raises(ValueError, match="AKAPULU_API_KEY"):
        await _start(session)
    output_cls.assert_not_called()


async def test_start_without_job_or_http_context(
    output_cls: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(avatar, "get_job_context", lambda required=False: None)
    posts: list[str] = []

    class _Client:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.closed = False

        def post(self, url: str, **kwargs: Any) -> _Response:
            posts.append(url)
            return _Response(200, json.dumps({"session_id": SESSION_ID}))

        async def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(avatar.utils.http_context.aiohttp, "ClientSession", _Client)
    session = avatar.AvatarSession(avatar_id=AVATAR_ID, api_key="akapulu-key")
    agent_session = MagicMock()
    room = MagicMock()
    room.name = "room"
    room.isconnected.return_value = True
    room.local_participant.identity = "agent"
    await session.start(
        agent_session,
        room,
        livekit_url="wss://example.livekit.cloud",
        livekit_api_key=LIVEKIT_API_KEY,
        livekit_api_secret=LIVEKIT_API_SECRET,
    )
    assert posts == ["https://akapulu.com/api/live-sessions/"]
    assert session.session_id == SESSION_ID


async def test_aclose_unregisters_playback_handlers_while_room_stays_connected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(BaseAvatarSession, "start", AsyncMock())
    monkeypatch.setattr(avatar, "get_job_context", lambda required=False: _job_context())
    monkeypatch.setattr(ds.utils, "wait_for_participant", AsyncMock())
    monkeypatch.setattr(ds.utils, "wait_for_track_publication", AsyncMock())
    _http(monkeypatch, _Session(_Response(200, json.dumps({"session_id": SESSION_ID}))))

    room = MagicMock()
    room.name = "room"
    room.isconnected.return_value = True
    room.remote_participants = {}
    room.local_participant._rpc_handlers = {}
    registered: dict[str, object] = {}

    def register(method: str, handler: object) -> None:
        registered[method] = handler
        room.local_participant._rpc_handlers[method] = handler

    def unregister(method: str) -> None:
        registered.pop(method, None)
        room.local_participant._rpc_handlers.pop(method, None)

    room.local_participant.register_rpc_method = register
    room.local_participant.unregister_rpc_method = unregister

    session = avatar.AvatarSession(avatar_id=AVATAR_ID, api_key="akapulu-key")
    await session.start(
        MagicMock(),
        room,
        livekit_url="wss://example.livekit.cloud",
        livekit_api_key=LIVEKIT_API_KEY,
        livekit_api_secret=LIVEKIT_API_SECRET,
    )
    await asyncio.sleep(0)
    output = session._audio_output
    assert output is not None
    assert output._start_atask is not None
    await output._start_atask
    owner = room.local_participant
    assert (owner, "Avatar") in ds.DataStreamAudioOutput._playback_finished_handlers
    assert (owner, "Avatar") in ds.DataStreamAudioOutput._playback_started_handlers

    await session.aclose()

    assert (owner, "Avatar") not in ds.DataStreamAudioOutput._playback_finished_handlers
    assert (owner, "Avatar") not in ds.DataStreamAudioOutput._playback_started_handlers
    assert room.isconnected() is True
