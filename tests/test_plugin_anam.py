"""Anam AvatarSession.start hands the agent its audio output and the avatar its LiveKit token,
and AnamAPI stops asking the session endpoint once the request has been accepted."""

from __future__ import annotations

import functools
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import jwt
import pytest

from livekit import api, rtc
from livekit.agents import APIConnectionError, APIConnectOptions, JobContext
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession
from livekit.agents.voice.room_io import ATTRIBUTE_PUBLISH_ON_BEHALF
from livekit.plugins.anam import AnamException, PersonaConfig, SessionOptions, avatar
from livekit.plugins.anam.api import AnamAPI

pytestmark = pytest.mark.unit


def _job_context() -> SimpleNamespace:
    """A job context whose create_participant_token signs locally, as outside token mode."""
    ctx = SimpleNamespace(local_participant_identity="agent", _job_token_client=None)
    ctx.create_participant_token = functools.partial(JobContext.create_participant_token, ctx)
    return ctx


LIVEKIT_API_KEY = "test-key"
LIVEKIT_API_SECRET = "test-secret-long-enough-for-hs256-signing"
PERSONA = PersonaConfig(name="test", avatarId="avatar-id")


class _FakeAnamAPI:
    """Records the start_session call and answers with a session id."""

    calls: list[dict[str, Any]] = []

    def __init__(self, **_: Any) -> None:
        pass

    async def __aenter__(self) -> _FakeAnamAPI:
        return self

    async def __aexit__(self, *_: Any) -> None:
        pass

    async def start_session(self, **kwargs: Any) -> dict[str, Any]:
        _FakeAnamAPI.calls.append(kwargs)
        return {"sessionId": "session-1"}


@pytest.fixture
def output_cls(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    _FakeAnamAPI.calls = []
    output_cls = MagicMock()
    monkeypatch.setattr(BaseAvatarSession, "start", AsyncMock())
    monkeypatch.setattr(avatar, "AnamAPI", _FakeAnamAPI)
    monkeypatch.setattr(avatar, "DataStreamAudioOutput", output_cls)
    monkeypatch.setattr(avatar, "get_job_context", _job_context)
    return output_cls


async def _start(session: avatar.AvatarSession) -> MagicMock:
    agent_session = MagicMock()
    room = MagicMock()
    room.name = "room"
    await session.start(
        agent_session,
        room,
        livekit_url="wss://example.livekit.cloud",
        livekit_api_key=LIVEKIT_API_KEY,
        livekit_api_secret=LIVEKIT_API_SECRET,
    )
    return agent_session


async def test_start_waits_for_playback_started(output_cls: MagicMock) -> None:
    session = avatar.AvatarSession(persona_config=PERSONA, api_key="anam-key")
    agent_session = await _start(session)

    output_cls.assert_called_once()
    kwargs = output_cls.call_args.kwargs
    # the avatar reports lk.playback_started, so the agent waits for it
    assert kwargs["wait_playback_start"] is True
    assert kwargs["destination_identity"] == "anam-avatar-agent"
    assert kwargs["sample_rate"] == avatar.SAMPLE_RATE
    assert kwargs["wait_remote_track"] == rtc.TrackKind.KIND_VIDEO
    # the agent's default clear_buffer_timeout stays the backstop for a lost finish
    assert "clear_buffer_timeout" not in kwargs
    agent_session.output.replace_audio_tail.assert_called_once_with(output_cls.return_value)
    assert session.session_id == "session-1"


async def test_start_sends_the_avatar_to_a_custom_identity(output_cls: MagicMock) -> None:
    session = avatar.AvatarSession(
        persona_config=PERSONA, api_key="anam-key", avatar_participant_identity="my-avatar"
    )
    await _start(session)

    assert output_cls.call_args.kwargs["destination_identity"] == "my-avatar"
    assert session.avatar_identity == "my-avatar"


async def test_start_mints_a_publish_on_behalf_token(output_cls: MagicMock) -> None:
    session = avatar.AvatarSession(persona_config=PERSONA, api_key="anam-key")
    await _start(session)

    (call,) = _FakeAnamAPI.calls
    assert call["persona_config"] is PERSONA
    assert call["livekit_url"] == "wss://example.livekit.cloud"
    token = call["livekit_token"]
    claims = api.TokenVerifier(LIVEKIT_API_KEY, LIVEKIT_API_SECRET).verify(token)
    assert claims.identity == "anam-avatar-agent"
    # TokenVerifier does not parse the participant kind back, so read the raw payload
    payload = jwt.decode(token, LIVEKIT_API_SECRET, algorithms=["HS256"])
    assert payload["kind"] == "agent"
    assert claims.video is not None
    assert claims.video.room_join is True
    assert claims.video.room == "room"
    assert claims.attributes == {ATTRIBUTE_PUBLISH_ON_BEHALF: "agent"}


async def _session_options_sent(
    monkeypatch: pytest.MonkeyPatch, session_options: SessionOptions | None
) -> dict[str, Any] | None:
    post = AsyncMock(return_value={"sessionId": "session-1"})
    monkeypatch.setattr(AnamAPI, "_post", post)
    anam_api = AnamAPI(api_key="anam-key", api_url="https://api.anam.ai")
    await anam_api.start_session(
        persona_config=PERSONA,
        livekit_url="wss://example.livekit.cloud",
        livekit_token="token",
        session_options=session_options,
    )
    endpoint, payload, _ = post.call_args.args
    assert endpoint == "/v1/engine/session"
    session_options_sent: dict[str, Any] | None = payload.get("sessionOptions")
    return session_options_sent


async def test_start_session_forwards_region_and_region_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent = await _session_options_sent(
        monkeypatch,
        SessionOptions(video_width=1280, video_height=720, region="eu", region_policy="strict"),
    )

    assert sent == {
        "videoWidth": 1280,
        "videoHeight": 720,
        "region": "eu",
        "regionPolicy": "strict",
    }


async def test_start_session_omits_unset_session_options(monkeypatch: pytest.MonkeyPatch) -> None:
    assert await _session_options_sent(monkeypatch, None) is None
    assert await _session_options_sent(monkeypatch, SessionOptions()) is None


def test_requires_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANAM_API_KEY", raising=False)
    with pytest.raises(AnamException):
        avatar.AvatarSession(persona_config=PERSONA)


async def test_start_requires_livekit_credentials(
    output_cls: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"):
        monkeypatch.delenv(name, raising=False)
    session = avatar.AvatarSession(persona_config=PERSONA, api_key="anam-key")
    with pytest.raises(AnamException):
        await session.start(MagicMock(), MagicMock())
    output_cls.assert_not_called()


class _Response:
    """A 200 whose body is either undecodable or usable."""

    status = 200
    ok = True

    def __init__(self, *, error: Exception | None = None, payload: dict[str, Any] | None = None):
        self._error = error
        self._payload = payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def text(self) -> str:
        return "<html>502 from the upstream proxy</html>"

    async def json(self) -> dict[str, Any]:
        if self._error is not None:
            raise self._error
        return self._payload or {}


class _CountingSession:
    def __init__(self, response: _Response) -> None:
        self.response = response
        self.calls = 0

    def post(self, url: str, **kwargs: Any) -> _Response:
        self.calls += 1
        return self.response


class _RequestInfo:
    real_url = "https://api.anam.ai/v1/engine/session"


def _anam_api(session: _CountingSession) -> AnamAPI:
    return AnamAPI(
        api_key="test-key",
        api_url="https://api.anam.ai",
        conn_options=APIConnectOptions(max_retry=3, retry_interval=0),
        session=session,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    "error",
    [
        json.JSONDecodeError("Expecting value", "<html>", 0),
        aiohttp.ContentTypeError(_RequestInfo(), ()),
    ],
    ids=["undecodable-body", "non-json-content-type"],
)
async def test_accepted_but_undecodable_response_is_not_posted_again(
    error: Exception,
) -> None:
    """POST /v1/engine/session creates a billable session. Before this change the decode error
    fell into the aiohttp.ClientError handler, so an unreadable 200 meant three more sessions."""
    session = _CountingSession(_Response(error=error))

    with pytest.raises(APIConnectionError) as exc:
        await _anam_api(session)._post("/v1/engine/session", {}, {})

    assert session.calls == 1
    assert exc.value.retryable is False
    assert "invalid response" in str(exc.value)


async def test_usable_response_is_returned_from_a_single_post() -> None:
    session = _CountingSession(_Response(payload={"data": {"id": "session-1"}}))

    assert await _anam_api(session)._post("/v1/engine/session", {}, {}) == {
        "data": {"id": "session-1"}
    }
    assert session.calls == 1
