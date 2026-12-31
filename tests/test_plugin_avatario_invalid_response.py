"""An Avatario response that was accepted but cannot be read must not be asked twice.

`start_session` POSTs `/start-session`, which registers the avatar participant. A body that
cannot be decoded means the request already landed, so re-POSTing starts a second session
while the caller only sees `APIConnectionError("Failed to call Avatario API after all
retries")`.
"""

import json

import aiohttp
import pytest

from livekit.agents import APIConnectionError, APIConnectOptions
from livekit.plugins.avatario.api import AvatarioAPI

pytestmark = pytest.mark.unit


class _AcceptedResponse:
    """A 200 whose payload cannot be decoded."""

    status = 200
    ok = True

    def __init__(self, error: Exception) -> None:
        self._error = error

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def text(self) -> str:
        return "<html>502 from the upstream proxy</html>"

    async def json(self) -> dict:
        raise self._error


class _CountingSession:
    def __init__(self, response: _AcceptedResponse) -> None:
        self.response = response
        self.calls = 0

    def post(self, url: str, *, headers: dict, json: dict, timeout=None):
        self.calls += 1
        return self.response


class _RequestInfo:
    real_url = "https://avatario.ai/api/sdk/start-session"


@pytest.mark.parametrize(
    "error",
    [
        json.JSONDecodeError("Expecting value", "<html>", 0),
        aiohttp.ContentTypeError(_RequestInfo(), ()),
    ],
    ids=["undecodable-body", "non-json-content-type"],
)
async def test_accepted_but_unreadable_response_is_not_posted_again(error: Exception) -> None:
    """Before this change the decode error fell into the generic handler, so the call ended
    in a retryable `APIConnectionError` after `max_retry` extra POSTs."""
    session = _CountingSession(_AcceptedResponse(error))
    api = AvatarioAPI(
        api_key="test-key",
        conn_options=APIConnectOptions(max_retry=3, retry_interval=0),
        session=session,
    )

    with pytest.raises(APIConnectionError) as exc:
        await api._post({"avatario_face_id": "face", "agent_id": "agent", "livekit": {}})

    assert session.calls == 1
    assert exc.value.retryable is False
    assert "invalid response" in str(exc.value)
