"""A LiveAvatar response that was accepted but cannot be read must not be asked twice.

`create_streaming_session` POSTs `/token`, which starts a session on LiveAvatar's side. When
the body cannot be decoded, the request already landed, so the retry loop re-POSTs a session
the caller never learns about; `start_streaming_session` and `stop_streaming_session` have the
same shape with a session already running.
"""

import json

import aiohttp
import pytest

from livekit.agents import APIConnectionError, APIConnectOptions
from livekit.plugins.liveavatar.api import LiveAvatarAPI

pytestmark = pytest.mark.unit


class _AcceptedResponse:
    """A 200 whose payload cannot be turned into a session config."""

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

    def post(self, *, url: str, headers: dict, json: dict):
        self.calls += 1
        return self.response


class _RequestInfo:
    real_url = "https://api.liveavatar.com/v1/sessions/token"


@pytest.mark.parametrize(
    "error",
    [
        json.JSONDecodeError("Expecting value", "<html>", 0),
        aiohttp.ContentTypeError(_RequestInfo(), ()),
    ],
    ids=["undecodable-body", "non-json-content-type"],
)
async def test_accepted_but_unreadable_response_is_not_posted_again(error: Exception) -> None:
    """Before this change the decode error fell into the generic handler, so `max_retry=3`
    meant three more `/token` POSTs and a generic APIConnectionError at the end."""
    session = _CountingSession(_AcceptedResponse(error))
    api = LiveAvatarAPI(
        api_key="test-key",
        conn_options=APIConnectOptions(max_retry=3, retry_interval=0),
        session=session,
    )

    with pytest.raises(APIConnectionError) as exc:
        await api._post(endpoint="/token", payload={}, headers={})

    assert session.calls == 1
    assert exc.value.retryable is False
    assert "invalid response" in str(exc.value)
