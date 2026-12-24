"""D-ID's session join request is not repeated once the API has accepted it."""

from __future__ import annotations

import json
from typing import Any

import aiohttp
import pytest

from livekit.agents import APIConnectionError, APIConnectOptions
from livekit.plugins.did.api import DIDAPI

pytestmark = pytest.mark.unit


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
    real_url = "https://api.d-id.com/v2/agents/a-1/sessions/join"


def _did_api(session: _CountingSession) -> DIDAPI:
    return DIDAPI(
        api_key="test-key",
        api_url="https://api.d-id.com",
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
async def test_accepted_but_undecodable_response_is_not_posted_again(error: Exception) -> None:
    """`_post` ends with `join_session(agent_id, ...)`, which dispatches an avatar worker into the
    room. A body that cannot be decoded used to fall into the aiohttp.ClientError handler and join
    three more workers; the caller only saw APIConnectionError("Failed to connect to D-ID API")."""
    session = _CountingSession(_Response(error=error))

    with pytest.raises(APIConnectionError) as exc:
        await _did_api(session)._post("v2/agents/a-1/sessions/join", {})

    assert session.calls == 1
    assert exc.value.retryable is False
    assert "invalid response" in str(exc.value)


async def test_a_usable_response_still_returns_the_session() -> None:
    session = _CountingSession(_Response(payload={"id": "session-1"}))

    assert await _did_api(session)._post("v2/agents/a-1/sessions/join", {}) == {"id": "session-1"}
    assert session.calls == 1
