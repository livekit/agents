"""The Runway session request is not re-POSTed when the response cannot be used.

`_create_session` POSTs `/v1/realtime_sessions`, which creates a billable realtime session.
Both unusable-response shapes used to fall into the broad handler and POST again: a body that
cannot be decoded, and a 200 whose payload carries no string `id` -- the latter returned as if
the session had started, while `_end_runway_realtime_session` had nothing to cancel.

Failing that way instead of retrying leaves a session Runway accepted but the client cannot
name, so the last test checks the remaining way out of it still exists after `start()` raises.
"""

from __future__ import annotations

import json
from typing import Any
from unittest import mock

import aiohttp
import pytest

from livekit.agents import APIConnectionError, APIConnectOptions
from livekit.plugins.runway import AvatarSession

pytestmark = pytest.mark.unit

_ROOM = "room-name"


class _Response:
    def __init__(self, *, error: Exception | None = None, payload: Any = None) -> None:
        self.status = 200
        self.ok = True
        self._error = error
        self._payload = payload

    async def text(self) -> str:
        return "<html>502 from the upstream proxy</html>"

    async def json(self) -> Any:
        if self._error is not None:
            raise self._error
        return self._payload

    async def __aenter__(self) -> _Response:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


class _CountingSession:
    def __init__(self, response: _Response) -> None:
        self.response = response
        self.posts = 0

    def post(self, url: str, **kwargs: Any) -> _Response:
        self.posts += 1
        return self.response


class _RequestInfo:
    real_url = "https://api.dev.runwayml.com/v1/realtime_sessions"


def _avatar(session: _CountingSession, max_retry: int = 3) -> AvatarSession:
    avatar = AvatarSession(
        preset_id="preset-id",
        api_key="test-key",
        conn_options=APIConnectOptions(max_retry=max_retry, retry_interval=0.0),
    )
    avatar._http_session = session  # type: ignore[assignment]
    avatar._local_participant_identity = "local-agent"
    return avatar


@pytest.mark.parametrize(
    "response",
    [
        _Response(error=json.JSONDecodeError("Expecting value", "<html>", 0)),
        _Response(error=aiohttp.ContentTypeError(_RequestInfo(), ())),
        _Response(payload={}),
        _Response(payload={"id": 17}),
    ],
    ids=["undecodable-body", "non-json-content-type", "no-id", "id-not-a-string"],
)
async def test_accepted_but_unusable_response_is_not_posted_again(
    response: _Response,
) -> None:
    session = _CountingSession(response)
    avatar = _avatar(session)

    with pytest.raises(APIConnectionError) as exc_info:
        await avatar._create_session("wss://livekit.test", "token", _ROOM)

    assert session.posts == 1
    assert exc_info.value.retryable is False
    assert avatar._realtime_session_id is None


async def test_a_usable_response_still_starts_the_session() -> None:
    session = _CountingSession(_Response(payload={"id": "realtime-session-1"}))
    avatar = _avatar(session)

    await avatar._create_session("wss://livekit.test", "token", _ROOM)

    assert session.posts == 1
    assert avatar._realtime_session_id == "realtime-session-1"


class _LocalParticipant:
    def __init__(self) -> None:
        self.published: list[bytes] = []

    async def publish_data(
        self, data: bytes, *, reliable: bool, destination_identities: list[str]
    ) -> None:
        self.published.append(data)


class _Room:
    name = _ROOM

    def __init__(self) -> None:
        self.local_participant = _LocalParticipant()
        self.connected = False

    def isconnected(self) -> bool:
        return self.connected

    def on(self, *args: Any, **kwargs: Any) -> None:
        pass

    def off(self, *args: Any, **kwargs: Any) -> None:
        pass


class _AgentSession:
    def __init__(self) -> None:
        self.listeners: dict[str, list[Any]] = {}
        self.output = mock.Mock()

    def on(self, event: str, callback: Any = None) -> Any:
        """Both call shapes the real emitter allows: `on(event, cb)` and `@on(event)`."""

        def _register(cb: Any) -> Any:
            self.listeners.setdefault(event, []).append(cb)
            return cb

        return _register if callback is None else _register(callback)

    def off(self, event: str, callback: Any) -> None:
        self.listeners.get(event, []).remove(callback)

    def emit(self, event: str, *args: Any) -> None:
        for callback in list(self.listeners.get(event, ())):
            callback(*args)


class _JobCtx:
    local_participant_identity = "local-agent"

    async def create_participant_token(self, **kwargs: Any) -> str:
        return "token"


@mock.patch("livekit.plugins.runway.avatar.get_job_context")
@mock.patch("livekit.agents.voice.avatar._types.get_job_context")
async def test_a_session_runway_accepted_is_ended_even_when_start_fails(
    _base_ctx: mock.Mock, runway_ctx: mock.Mock
) -> None:
    """The close hook has to be installed before the POST, not after it.

    `aclose` runs as a job shutdown callback, and the job disconnects the room before it runs
    callbacks, so the data-channel END_CALL inside `_end_runway_realtime_session` is only
    reachable from the agent-session close event -- which fires while the room is connected.
    """
    _base_ctx.return_value = None
    runway_ctx.return_value = _JobCtx()
    session = _CountingSession(
        _Response(error=json.JSONDecodeError("Expecting value", "<html>", 0))
    )
    avatar = _avatar(session)
    room, agent_session = _Room(), _AgentSession()

    with pytest.raises(APIConnectionError):
        await avatar.start(agent_session, room, livekit_url="wss://livekit.test")

    assert "close" in agent_session.listeners
    assert avatar._realtime_session_id is None

    room.connected = True
    agent_session.emit("close", None)
    assert avatar._end_session_task is not None
    await avatar._end_session_task

    assert room.local_participant.published == [json.dumps({"type": "END_CALL"}).encode("utf-8")]
