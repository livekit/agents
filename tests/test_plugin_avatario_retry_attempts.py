"""`max_retry` counts retries, so the initial request must not be one of them.

Both loops here are `for i in range(self._conn_options.max_retry)`. At the default
`max_retry=3` that is three requests, one of which is the first, so only two retries
happen. At `max_retry=0` -- a caller that turned retries off -- the body never runs: no
request reaches Avatario at all, and the call ends in
`APIConnectionError("Failed to call Avatario API after all retries")` for a server that
was never contacted.

Lives in the repository-level `tests/` directory: `pyproject.toml` sets
`testpaths = ["tests"]` and `make unit-tests` passes no paths, so a file under
`livekit-plugins/livekit-plugins-avatario/tests/` is never collected.
"""

import pytest

from livekit.agents import APIConnectOptions, APIStatusError
from livekit.plugins.avatario.api import AvatarioAPI

pytestmark = pytest.mark.unit


class _FakeResponse:
    def __init__(self, status: int) -> None:
        self.status = status
        self.ok = 200 <= status < 300

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def text(self) -> str:
        return '{"error":"server"}'

    async def json(self) -> dict:
        return {}


class _StatusSession:
    """Answers every request with the same status, and counts the requests."""

    def __init__(self, status: int) -> None:
        self.status = status
        self.calls = 0

    def post(self, url: str, *, headers: dict, json: dict, timeout):
        self.calls += 1
        return _FakeResponse(self.status)


def _api(session: _StatusSession, max_retry: int) -> AvatarioAPI:
    return AvatarioAPI(
        api_key="test-key",
        conn_options=APIConnectOptions(max_retry=max_retry, retry_interval=0),
        session=session,
    )


@pytest.mark.parametrize(("max_retry", "posts"), [(0, 1), (1, 2), (3, 4)])
async def test_retryable_failure_asks_once_more_than_max_retry(max_retry: int, posts: int) -> None:
    session = _StatusSession(503)

    with pytest.raises(APIStatusError) as exc:
        await _api(session, max_retry)._post({})

    assert session.calls == posts
    assert exc.value.status_code == 503


async def test_non_retryable_failure_stops_after_the_first_request() -> None:
    session = _StatusSession(401)

    with pytest.raises(APIStatusError) as exc:
        await _api(session, 3)._post({})

    assert session.calls == 1
    assert exc.value.status_code == 401
