from types import TracebackType
from typing import Protocol, cast
from urllib.parse import urlencode

from livekit.agents import APIConnectOptions, APIError
from mistralai.client import Mistral, models
from mistralai.client._hooks.service_account_auth import (
    bearer_header,
    read_service_account_token,
)
from mistralai.client.utils import get_security, get_security_from_env

_HTTP_CLIENT_DEFAULTS = frozenset(
    {
        "accept",
        "accept-encoding",
        "connection",
        "host",
        "keep-alive",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "user-agent",
    }
)


def realtime_ws_target(client: Mistral, *, path: str, model: str) -> tuple[str, dict[str, str]]:
    """Build the authorized ``ws://`` / ``wss://`` URL and handshake headers for a realtime endpoint."""
    cfg = client.sdk_configuration
    base_url, _ = cfg.get_server_details()
    security = cfg.security() if callable(cfg.security) else cfg.security
    resolved = get_security_from_env(security, models.Security)
    headers, query = get_security(resolved) if resolved is not None else ({}, {})
    client_headers = getattr(cfg.async_client, "headers", None) or getattr(
        cfg.client, "headers", None
    )
    has_api_key = bool(getattr(resolved, "api_key", None))
    # the HTTP client's defaults (connection, host, accept-encoding, ...) do not belong on a
    # websocket handshake: only the application's own headers are carried over
    custom = {
        name: value
        for name, value in dict(client_headers or {}).items()
        if name.lower() not in _HTTP_CLIENT_DEFAULTS
        and (not has_api_key or name.lower() != "authorization")
    }
    headers = {"User-Agent": cfg.user_agent, **headers, **custom}
    if cfg.security is None and not any(k.lower() == "authorization" for k in headers):
        token = read_service_account_token()
        if token is not None:
            headers["Authorization"] = bearer_header(token)
    params = {key: values[-1] for key, values in query.items() if values}
    params["model"] = model
    url = f"{base_url.rstrip('/')}{path}?{urlencode(params)}"
    if url.startswith("http"):
        url = url.replace("http", "ws", 1)
    return url, headers


def request_timeout_ms(options: APIConnectOptions) -> int:
    # the SDK has no per-request way to disable a limit or to give phases different limits
    timeout = options.connect_timeout
    if (
        timeout is None
        or options.pool_timeout != timeout
        or options.read_timeout != timeout
        or options.write_timeout != timeout
        or not float(timeout * 1000).is_integer()
    ):
        raise APIError(
            "Mistral SDK applies one finite limit, in whole milliseconds, to every phase: "
            "pool/connect/write/read timeouts must be equal",
            kind="invalid_request",
        )
    return int(timeout * 1000)


class _ClientLifecycle(Protocol):
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...


async def close_client(client: Mistral) -> None:
    # The SDK implements these public methods without annotating their parameters.
    lifecycle = cast(_ClientLifecycle, client)
    try:
        await lifecycle.__aexit__(None, None, None)
    finally:
        lifecycle.__exit__(None, None, None)
