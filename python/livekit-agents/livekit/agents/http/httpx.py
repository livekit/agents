"""Request hook for SDKs that replace HTTPX's phase timeouts with a single timeout."""

from contextvars import ContextVar
from typing import Any, Protocol

from ..types import APIConnectOptions


class _Request(Protocol):
    # Both httpx and httpx2 expose this mapping of transport-specific extensions.
    extensions: dict[str, Any]


# Each attempt runs in its own task. Concurrent requests share the client's connection pool.
request_options: ContextVar[APIConnectOptions] = ContextVar("httpx_request_options")


async def apply_timeouts(request: _Request) -> None:
    options = request_options.get(None)
    if options is not None:
        request.extensions["timeout"] = {
            "connect": options.connect_timeout,
            "read": options.read_timeout,
            "write": options.write_timeout,
            "pool": options.pool_timeout,
        }
