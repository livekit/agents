"""The Runway session request is not re-POSTed when the response cannot be used.

`_create_session` POSTs `/v1/realtime_sessions`, which creates a billable realtime session.
Both unusable-response shapes used to fall into the broad handler and POST again: a body that
cannot be decoded, and a 200 whose payload carries no string `id` -- the latter returned as if
the session had started, while `_end_runway_realtime_session` had nothing to cancel.
"""

from __future__ import annotations

import json
from typing import Any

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
