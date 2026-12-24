"""`max_retry` counts retries, so the initial request must not be one of them.

`_post` loops `for i in range(self._conn_options.max_retry)`, and the two guards inside it
compare against `max_retry - 1`. With `max_retry=0` the body never runs, so no request
reaches LiveAvatar and the call ends in `APIConnectionError` for a server that was never
contacted; with any other value it silently spends one of its attempts on the first call.

Lives in the repository-level `tests/` directory: `pyproject.toml` sets
`testpaths = ["tests"]` and `make unit-tests` passes no paths, so a file under
`livekit-plugins/livekit-plugins-liveavatar/tests/` is never collected.
"""

import pytest

from livekit.agents import APIConnectOptions, APIStatusError
from livekit.plugins.liveavatar.api import LiveAvatarAPI

pytestmark = pytest.mark.unit


class _FakeResponse:
    def __init__(self, *, status: int, body: str) -> None:
        self.status = status
        self.ok = 200 <= status < 300
        self._body = body

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def text(self) -> str:
        return self._body

    async def json(self) -> dict:
        return {}


class _StatusSession:
    """Answers every request with the same status, and counts the requests."""

    def __init__(self, status: int) -> None:
        self.status = status
        self.calls = 0

    def post(self, *, url: str, headers: dict, json: dict):
        self.calls += 1
        return _FakeResponse(status=self.status, body='{"error":"server"}')


def _api(session: _StatusSession, max_retry: int) -> LiveAvatarAPI:
    return LiveAvatarAPI(
        api_key="test-key",
        conn_options=APIConnectOptions(max_retry=max_retry, retry_interval=0),
        session=session,
    )


@pytest.mark.parametrize(("max_retry", "posts"), [(0, 1), (1, 2), (3, 4)])
async def test_retryable_failure_asks_once_more_than_max_retry(max_retry: int, posts: int) -> None:
    session = _StatusSession(503)

    with pytest.raises(APIStatusError) as exc:
        await _api(session, max_retry)._post(endpoint="/token", payload={}, headers={})

    assert session.calls == posts
    assert exc.value.status_code == 503


async def test_non_retryable_failure_stops_after_the_first_request() -> None:
    session = _StatusSession(401)

    with pytest.raises(APIStatusError) as exc:
        await _api(session, 3)._post(endpoint="/token", payload={}, headers={})

    assert session.calls == 1
    assert exc.value.status_code == 401
