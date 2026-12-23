"""Test that APIConnectionError names the underlying failure when stringified,
which is the only detail available to callers that serialize the error."""

from __future__ import annotations

import pytest

from livekit.agents import APIConnectionError, APIStatusError, APITimeoutError
from livekit.agents._exceptions import parse_retry_after, retry_after_from_headers

pytestmark = pytest.mark.unit


def _wrap(inner: BaseException, err: APIConnectionError | None = None) -> APIConnectionError:
    """`raise ... from inner` sets __cause__ after construction; assign it the same way."""
    err = err or APIConnectionError()
    err.__cause__ = inner
    return err


def test_str_without_cause_is_the_message() -> None:
    assert str(APIConnectionError()) == "Connection error."
    assert str(APIConnectionError("failed to connect")) == "failed to connect"


def test_str_names_the_cause() -> None:
    err = _wrap(ValueError("payload is not completed"))
    assert str(err) == "Connection error. (caused by ValueError: payload is not completed)"


def test_str_reports_the_root_of_the_chain() -> None:
    """Providers wrap transport failures behind a placeholder message of their own."""
    root = OSError("peer closed connection")
    middle = RuntimeError("Connection error.")
    middle.__cause__ = root

    assert "OSError: peer closed connection" in str(_wrap(middle))


def test_str_survives_a_cause_whose_str_raises() -> None:
    class Hostile(Exception):
        def __str__(self) -> str:
            raise RuntimeError("nope")

    assert str(_wrap(Hostile())) == "Connection error. (caused by Hostile)"


def test_str_terminates_on_a_cyclic_chain() -> None:
    a, b = ValueError("a"), ValueError("b")
    a.__cause__, b.__cause__ = b, a

    assert "ValueError" in str(_wrap(a))


def test_str_terminates_when_the_error_causes_itself() -> None:
    err = APIConnectionError("failed to connect")
    err.__cause__ = err

    assert str(err) == "failed to connect"


def test_str_terminates_on_a_cycle_between_two_connection_errors() -> None:
    outer, inner = APIConnectionError("outer"), APIConnectionError("inner")
    outer.__cause__, inner.__cause__ = inner, outer

    assert str(outer) == "outer (caused by APIConnectionError: inner)"


def test_str_stops_after_ten_distinct_causes() -> None:
    """The 10th is named on its own; nothing deeper is walked or nested into the message."""
    root: BaseException = OSError("peer closed connection")
    for i in range(20):
        wrapper = APIConnectionError(f"wrapped {i}")
        wrapper.__cause__ = root
        root = wrapper

    assert str(_wrap(root)) == "Connection error. (caused by APIConnectionError: wrapped 10)"


def test_str_uses_a_subclass_str_for_the_root() -> None:
    from livekit.agents.utils.aio.websocket import WebSocketCloseError

    err = _wrap(WebSocketCloseError(1011, "internal error"), APIConnectionError("retries ran out"))
    assert str(err) == (
        "retries ran out (caused by WebSocketCloseError: "
        "WebSocket closed unexpectedly (code=1011): internal error)"
    )


def test_str_omits_separator_for_empty_cause_message() -> None:
    err = _wrap(TimeoutError(), APITimeoutError())
    assert str(err) == "Request timed out. (caused by TimeoutError)"


def test_str_omits_separator_for_empty_connection_error_message() -> None:
    err = _wrap(APIConnectionError(""))
    assert str(err) == "Connection error. (caused by APIConnectionError)"


def test_raise_from_populates_the_message() -> None:
    """The real statement used at every wrap site."""
    with pytest.raises(APIConnectionError) as exc_info:
        try:
            raise OSError("connection reset by peer")
        except OSError as e:
            raise APIConnectionError(retryable=False) from e

    assert str(exc_info.value) == "Connection error. (caused by OSError: connection reset by peer)"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("5", 5.0),
        (" 12 ", 12.0),
        ("1.5", 1.5),
        ("0", 0.0),
        (None, None),
        ("", None),
        ("   ", None),
        ("-5", None),
        ("nan", None),
        ("inf", None),
        ("-inf", None),
        ("not-a-date", None),
    ],
)
def test_parse_retry_after_delta_and_invalid(raw: str | None, expected: float | None) -> None:
    assert parse_retry_after(raw, now=1_700_000_000.0) == expected


def test_parse_retry_after_http_date() -> None:
    # Wed, 15 Nov 2023 00:00:10 GMT == 1700006410.0
    now = 1_700_006_400.0
    assert parse_retry_after("Wed, 15 Nov 2023 00:00:10 GMT", now=now) == pytest.approx(10.0)
    # Past HTTP-date clamps to 0.0
    assert parse_retry_after("Wed, 15 Nov 2023 00:00:00 GMT", now=now + 60.0) == 0.0


def test_retry_after_from_headers() -> None:
    now = 1_700_006_400.0
    assert retry_after_from_headers({"Retry-After": "7"}, status_code=429, now=now) == 7.0
    assert retry_after_from_headers({"retry-after": "3"}, status_code=503, now=now) == 3.0
    assert retry_after_from_headers(
        {"Retry-After": "Wed, 15 Nov 2023 00:00:10 GMT"}, status_code=503, now=now
    ) == pytest.approx(10.0)
    assert retry_after_from_headers({"retry-after-ms": "2500"}, status_code=429, now=now) == 2.5
    # Standard Retry-After takes precedence over retry-after-ms when both are present
    assert (
        retry_after_from_headers(
            {"Retry-After": "4", "retry-after-ms": "2500"}, status_code=429, now=now
        )
        == 4.0
    )
    # Non-429/503 status codes ignore Retry-After
    assert retry_after_from_headers({"Retry-After": "10"}, status_code=500, now=now) is None
    assert retry_after_from_headers({"Retry-After": "10"}, status_code=400, now=now) is None
    assert retry_after_from_headers(None, status_code=429, now=now) is None


def test_api_status_error_retry_after_attribute() -> None:
    plain = APIStatusError("boom", status_code=500)
    assert plain.retry_after is None
    assert "retry_after" not in str(plain)
    assert "retry_after" not in repr(plain)

    limited = APIStatusError("rate limited", status_code=429, retry_after=12.5)
    assert limited.retry_after == 12.5
    assert "retry_after=12.5" in str(limited)
    assert "retry_after=12.5" in repr(limited)
