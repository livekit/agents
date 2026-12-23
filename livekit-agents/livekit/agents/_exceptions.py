from __future__ import annotations

import math
import time
from collections.abc import Mapping
from datetime import timezone
from email.utils import parsedate_to_datetime


class UnexpectedModelBehavior(RuntimeError):
    """Raised when the model behaves in a way the run cannot recover from,
    e.g. a run with an output_type ends without the expected output after
    exhausting its retries."""


class AssignmentTimeoutError(Exception):
    """Raised when accepting a job but not receiving an assignment within the specified timeout.
    The server may have chosen another worker to handle this job."""

    pass


# errors used by our plugins


class APIError(Exception):
    """Raised when an API request failed.
    This is used on our TTS/STT/LLM plugins."""

    message: str
    """
    The error message returned by the API.
    """

    body: object | None
    """The API response body, if available.


    If the API returned a valid json, the body will contains
    the decodede result.
    """

    retryable: bool = False
    """Whether the error can be retried."""

    def __init__(self, message: str, *, body: object | None = None, retryable: bool = True) -> None:
        super().__init__(message)

        self.message = message
        self.body = body
        self.retryable = retryable

    def __str__(self) -> str:
        return self.message

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.message!r}, body={self.body!r}, retryable={self.retryable!r})"


class APIStatusError(APIError):
    """Raised when an API response has a status code of 4xx or 5xx."""

    status_code: int
    """The status code of the API response."""

    request_id: str | None
    """The request ID of the API response, if available."""

    retry_after: float | None
    """Seconds to wait before retrying, parsed from a ``Retry-After`` response header when
    available."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = -1,
        request_id: str | None = None,
        body: object | None = None,
        retryable: bool | None = None,
        retry_after: float | None = None,
    ) -> None:
        if retryable is None:
            retryable = True

        # 4xx client errors are not retryable, except for transient codes:
        # 408 (Request Timeout), 429 (Too Many Requests), 499 (Client Closed Request / gRPC CANCELLED).
        # This overrides any caller-provided retryable=True, since a client
        # error (bad URL, auth, bad request) will keep failing on retry.
        if 400 <= status_code < 500 and status_code not in (408, 429, 499):
            retryable = False

        super().__init__(message, body=body, retryable=retryable)

        self.status_code = status_code
        self.request_id = request_id
        self.retry_after = retry_after

    def __str__(self) -> str:
        parts = [
            f"message={self.message!r}",
            f"status_code={self.status_code}",
            f"retryable={self.retryable}",
        ]
        if self.request_id:
            parts.append(f"request_id={self.request_id}")
        if self.retry_after is not None:
            parts.append(f"retry_after={self.retry_after}")
        if self.body:
            parts.append(f"body={self.body}")
        return ", ".join(parts)

    def __repr__(self) -> str:
        retry_after_part = (
            f", retry_after={self.retry_after!r}" if self.retry_after is not None else ""
        )
        return (
            f"{self.__class__.__name__}({self.message!r}, "
            f"status_code={self.status_code!r}, "
            f"request_id={self.request_id!r}, "
            f"body={self.body!r}, "
            f"retryable={self.retryable!r}"
            f"{retry_after_part})"
        )


class APIConnectionError(APIError):
    """Raised when an API request failed due to a connection error."""

    def __init__(self, message: str = "Connection error.", *, retryable: bool = True) -> None:
        super().__init__(message, body=None, retryable=retryable)

    def __str__(self) -> str:
        # `raise ... from e` sets __cause__ after __init__, so the chain is unreachable at
        # construction and must be read here. The default message carries no detail, and
        # providers wrap transport failures behind placeholder messages of their own, so the
        # root of the chain is the only place the actual failure is named.
        # a chain may cycle back on itself, so the walk stops at the first repeated exception
        # and after 10 distinct ones.
        root: BaseException | None = None
        seen = {id(self)}
        cause = self.__cause__
        for _ in range(10):
            if cause is None or id(cause) in seen:
                break
            seen.add(id(cause))
            root = cause
            cause = cause.__cause__

        if root is None:
            return self.message

        # naming our own type by .message keeps a cycle that ends on one out of __str__, which
        # would otherwise re-enter here through the same chain. A subclass with its own
        # __str__ (WebSocketCloseError adds the close reason) does not walk the chain.
        if (
            isinstance(root, APIConnectionError)
            and type(root).__str__ is APIConnectionError.__str__
        ):
            root_message = root.message
        else:
            # a third-party __str__ may raise (e.g. aiohttp.ClientConnectorError on a partially
            # initialized connection key); the type name alone still beats losing the message.
            try:
                root_message = str(root)
            except Exception:
                root_message = ""

        detail = type(root).__name__
        if root_message:
            detail += f": {root_message}"

        return f"{self.message} (caused by {detail})"


class APITimeoutError(APIConnectionError):
    """Raised when an API request timed out."""

    def __init__(self, message: str = "Request timed out.", *, retryable: bool = True) -> None:
        super().__init__(message, retryable=retryable)


class CLIError(Exception):
    pass


def _get_header_ci(headers: Mapping[str, str], name: str) -> str | None:
    val = headers.get(name)
    if val is not None:
        return val
    target = name.lower()
    for key, value in headers.items():
        if key.lower() == target:
            return value
    return None


def parse_retry_after(value: str | None, *, now: float | None = None) -> float | None:
    """Parse an HTTP ``Retry-After`` header value into a delay in seconds.

    Supports both delta-seconds (e.g. ``"5"`` or ``"1.5"``) and HTTP-date formats
    per RFC 9110 §10.2.3. Past HTTP-dates clamp to ``0.0``; negative, non-finite, or
    unparseable values return ``None``.
    """
    if value is None:
        return None
    raw = value.strip()
    if not raw:
        return None

    try:
        seconds = float(raw)
    except ValueError:
        pass
    else:
        return seconds if math.isfinite(seconds) and seconds >= 0 else None

    try:
        dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    current = time.time() if now is None else now
    return max(0.0, dt.timestamp() - current)


def retry_after_from_headers(
    headers: Mapping[str, str] | None,
    *,
    status_code: int | None = None,
    now: float | None = None,
) -> float | None:
    """Extract a retry delay in seconds from HTTP response headers.

    When ``status_code`` is given, only 429 and 503 responses are inspected.
    Checks standard ``Retry-After`` first, falling back to ``retry-after-ms``
    (used by OpenAI-compatible gateways) when absent.
    """
    if not headers:
        return None
    if status_code is not None and status_code not in (429, 503):
        return None

    raw = _get_header_ci(headers, "retry-after")
    if raw is not None:
        parsed = parse_retry_after(raw, now=now)
        if parsed is not None:
            return parsed

    raw_ms = _get_header_ci(headers, "retry-after-ms")
    if raw_ms is not None:
        try:
            ms = float(raw_ms.strip())
        except ValueError:
            return None
        if math.isfinite(ms) and ms >= 0:
            return ms / 1000.0

    return None


def create_api_error_from_http(
    message: str = "",
    *,
    status: int,
    request_id: str | None = None,
    body: object | None = None,
    retry_after: float | None = None,
) -> APIStatusError:
    """Create an APIStatusError from an HTTP status code.

    When the message carries extra detail beyond the standard reason phrase,
    both the message and the reason are shown. Otherwise just the reason.
    """
    from http import HTTPStatus

    try:
        reason = HTTPStatus(status).phrase
    except ValueError:
        reason = f"HTTP {status}"

    if message and message != reason:
        display = f"{message} ({status} {reason})"
    else:
        display = f"{reason} ({status})"

    return APIStatusError(
        message=display,
        status_code=status,
        request_id=request_id,
        body=body,
        retry_after=retry_after,
    )
