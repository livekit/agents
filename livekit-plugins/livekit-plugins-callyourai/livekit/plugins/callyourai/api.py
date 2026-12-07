from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import aiohttp

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    NotGivenOr,
    utils,
)

from .log import logger

DEFAULT_API_URL = "https://api.callyour.ai"


class CallyouraiException(Exception):
    """Exception for callyour.ai configuration errors"""


class CallyouraiAPIError(APIStatusError):
    """The callyour.ai API refused a request.

    ``code`` says why, e.g. ``insufficient_credits`` (HTTP 402: buy credits),
    ``no_capacity`` (HTTP 503: every avatar is busy; see ``wait_seconds``) or
    ``avatar_not_found`` (HTTP 404).
    """

    def __init__(self, message: str, *, status_code: int, code: str, body: object = None) -> None:
        super().__init__(f"{message} ({code})", status_code=status_code, body=body)
        self.code = code

    @property
    def status(self) -> int:
        """The HTTP status (same as ``status_code``)."""
        return self.status_code


CallyouraiError = CallyouraiAPIError
"""The name of this exception in plugin versions before 1.9."""

# Starting a session can take the API longer than a read: it hands the session to a server.
_CREATE_TIMEOUT = 30.0


class CallyouraiAPI:
    """A small client for the callyour.ai session API (https://api.callyour.ai/llms.txt)."""

    def __init__(
        self,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        """
        Args:
            api_key: your callyour.ai API key. Defaults to the ``CALLYOURAI_API_KEY`` environment
                variable.
            api_url: base URL of the API. Defaults to ``CALLYOURAI_API_URL`` or
                https://api.callyour.ai.
            conn_options: retry and timeout settings.
            session: an existing aiohttp session to use.
        """
        key = api_key if utils.is_given(api_key) else os.getenv("CALLYOURAI_API_KEY")
        if not key:
            raise CallyouraiException(
                "api_key must be set by arguments or the CALLYOURAI_API_KEY environment variable"
            )
        self._api_key = key
        url = api_url if utils.is_given(api_url) else os.getenv("CALLYOURAI_API_URL")
        self._api_url = (url or DEFAULT_API_URL).rstrip("/")
        self._conn_options = conn_options
        self._session = session

    def _http(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._session = utils.http_context.http_session()
        return self._session

    async def create_session(
        self,
        *,
        avatar_id: str,
        livekit_url: str,
        livekit_token: str,
        max_minutes: float | None = None,
        wait_seconds: int = 0,
        hd: bool = False,
        upgrade_from: str | None = None,
    ) -> dict[str, Any]:
        """Start an avatar session. The answer has ``session_id`` and ``status``
        (``starting``, ``live`` or ``queued`` with ``queue_position``)."""
        body: dict[str, Any] = {
            "avatar_id": avatar_id,
            "livekit_url": livekit_url,
            "livekit_token": livekit_token,
        }
        if max_minutes:
            body["max_minutes"] = max_minutes
        if wait_seconds:
            body["wait_seconds"] = wait_seconds
        if hd:
            body["hd"] = True
        if upgrade_from:
            body["upgrade_from"] = upgrade_from
        return await self._request(
            "POST",
            "/v1/sessions",
            body,
            idempotent=False,
            timeout=max(self._conn_options.timeout, _CREATE_TIMEOUT),
        )

    async def get_session(self, session_id: str) -> dict[str, Any]:
        return await self._request("GET", f"/v1/sessions/{session_id}")

    async def recover_session(
        self, session_id: str, *, livekit_url: str, livekit_token: str
    ) -> dict[str, Any]:
        """Put a session whose avatar left the room back on another rendering server."""
        return await self._request(
            "POST",
            f"/v1/sessions/{session_id}/recover",
            {"livekit_url": livekit_url, "livekit_token": livekit_token},
        )

    async def end_session(self, session_id: str) -> None:
        await self._request("DELETE", f"/v1/sessions/{session_id}")

    async def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        idempotent: bool = True,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Send a request, retrying failures.

        ``timeout`` (default: ``conn_options.timeout``) bounds the whole request, the body
        included. A request that is not idempotent (creating a session) is only retried
        when the connection could not be opened, so a session is never started twice.
        """
        total = self._conn_options.timeout if timeout is None else timeout
        for attempt in range(self._conn_options.max_retry + 1):
            try:
                async with self._http().request(
                    method,
                    self._api_url + path,
                    json=body,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    timeout=aiohttp.ClientTimeout(
                        total=total, sock_connect=min(total, self._conn_options.timeout)
                    ),
                ) as response:
                    if response.status >= 400:
                        raise await _api_error(response)
                    if response.status == 204:
                        return {}
                    data: dict[str, Any] = await response.json(content_type=None)
                    return data
            except CallyouraiAPIError as e:
                if not e.retryable or not idempotent or attempt >= self._conn_options.max_retry:
                    raise
                error: Exception = e
            except (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError) as e:
                # nothing was sent: safe to retry any request
                if attempt >= self._conn_options.max_retry:
                    raise APIConnectionError(f"could not reach the callyour.ai API: {e}") from e
                error = e
            except asyncio.TimeoutError as e:
                # the server may have accepted the request
                if not idempotent or attempt >= self._conn_options.max_retry:
                    raise APITimeoutError("callyour.ai API request timed out") from e
                error = e
            except aiohttp.ClientError as e:
                if not idempotent or attempt >= self._conn_options.max_retry:
                    raise APIConnectionError(f"callyour.ai API request failed: {e}") from e
                error = e
            logger.warning(
                "callyour.ai API request failed, retrying",
                extra={"path": path, "attempt": attempt + 1, "lk.pii.error": str(error)},
            )
            await asyncio.sleep(self._conn_options.retry_interval)
        raise APIConnectionError("callyour.ai API request failed")  # not reached


async def _api_error(response: aiohttp.ClientResponse) -> CallyouraiAPIError:
    text = await response.text()
    code, message = "http_error", text[:200]
    try:
        error = json.loads(text)["error"]
        code, message = str(error["code"]), str(error["message"])
    except (ValueError, KeyError, TypeError):
        pass
    return CallyouraiAPIError(message, status_code=response.status, code=code, body=text)
