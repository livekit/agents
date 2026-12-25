import asyncio

import pytest

from livekit.agents._exceptions import APIConnectionError, APITimeoutError

pytestmark = pytest.mark.unit


def test_timeout_phase_is_optional_and_preserves_cause():
    assert APIConnectionError().timeout_phase is None
    assert APITimeoutError().timeout_phase == "unknown"
    cause = asyncio.TimeoutError("deadline")
    try:
        raise APITimeoutError(timeout_phase="final_response", retryable=False) from cause
    except APIConnectionError as exc:
        assert exc.timeout_phase == "final_response"
        assert exc.__cause__ is cause
        assert not exc.retryable
        assert "deadline" in str(exc)
