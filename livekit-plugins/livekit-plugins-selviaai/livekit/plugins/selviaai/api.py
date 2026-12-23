# Copyright 2026 Selvia AI Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import asyncio
import time
from typing import Any
from urllib.parse import urlsplit

import aiohttp

from livekit.agents import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions

from .errors import SelviaAIException
from .log import logger

DEFAULT_API_URL = "https://talk.selviaai.com"

# An answer to a start normally takes 2 to 8 seconds: it comes once the avatar is in the room.
_ANSWER_TIMEOUT = 45.0
# When no avatar is free, one is started for us; that takes about 90 seconds.
_STARTING_TIMEOUT = 180.0


class SelviaAIAPI:
    """The few calls of the Selvia AI API that the plugin needs."""

    def __init__(
        self,
        *,
        api_key: str,
        api_url: str,
        session: aiohttp.ClientSession,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        url = urlsplit(api_url)
        if url.scheme != "https" and url.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise SelviaAIException("api_url must start with https://")
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._url = api_url.rstrip("/")
        self._session = session
        self._conn_options = conn_options

    async def start_session(
        self, payload: dict[str, Any], *, closed: asyncio.Event
    ) -> dict[str, Any]:
        """Start a session; waits while an avatar is being started for it.

        Nothing is reserved during that wait, so ``closed`` ends it at once.
        """
        give_up_at = time.monotonic() + _STARTING_TIMEOUT
        while True:
            status, body = await self._send("POST", "/v1/sessions", payload)
            if status != 202:
                return body
            wait = float(body.get("retry_after") or 15)
            # ask again only when the answer still comes in time: a start can't be taken back
            if time.monotonic() + wait + _ANSWER_TIMEOUT > give_up_at:
                raise SelviaAIException(
                    "no avatar became free in time", code="no_capacity", status_code=status
                )
            logger.info("an avatar is starting, trying again", extra={"retry_after": wait})
            try:
                await asyncio.wait_for(closed.wait(), wait)
            except asyncio.TimeoutError:
                continue
            raise SelviaAIException("closed while the avatar was starting", code="closed")

    async def stop_session(self, session_id: str) -> None:
        await self._send("POST", f"/v1/sessions/{session_id}/stop", None, timeout=5.0)

    async def get_session(self, session_id: str) -> dict[str, Any]:
        _, body = await self._send("GET", f"/v1/sessions/{session_id}", None, timeout=10.0)
        return body

    async def change_stage(self, session_id: str, change: dict[str, Any]) -> dict[str, Any]:
        _, body = await self._send("POST", f"/v1/sessions/{session_id}/stage", change, timeout=15.0)
        return body

    async def _send(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None,
        *,
        timeout: float = _ANSWER_TIMEOUT,
    ) -> tuple[int, dict[str, Any]]:
        """One request, tried again only when the request can't have reached us: a session that did
        start must not be started twice."""
        attempts = self._conn_options.max_retry + 1
        for attempt in range(1, attempts + 1):
            try:
                async with self._session.request(
                    method,
                    self._url + path,
                    json=payload,
                    headers=self._headers,
                    timeout=aiohttp.ClientTimeout(
                        total=timeout, sock_connect=self._conn_options.timeout
                    ),
                ) as response:
                    try:
                        body = await response.json(content_type=None)
                    except ValueError:
                        body = None
                    body = body if isinstance(body, dict) else {}
                    if response.status < 400:
                        return response.status, body
                    raise _error(response.status, body)
            except (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError) as e:
                if attempt == attempts:
                    raise SelviaAIException("could not connect to the Selvia AI API") from e
                logger.warning("could not connect to the Selvia AI API", extra={"attempt": attempt})
                await asyncio.sleep(self._conn_options.retry_interval)
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                raise SelviaAIException("the Selvia AI API did not answer") from e
        raise AssertionError("unreachable")


def _error(status: int, body: dict[str, Any]) -> SelviaAIException:
    detail = body.get("detail")
    code: str | None = None
    if isinstance(detail, dict):
        code, message = detail.get("code"), str(detail.get("message") or detail)
    elif isinstance(detail, list):  # a field that is not valid; its value stays out of the text
        message = "; ".join(
            f"{'.'.join(str(p) for p in e.get('loc', [])[1:])}: {e.get('msg')}"
            for e in detail
            if isinstance(e, dict)
        )
    else:
        message = str(detail or f"HTTP {status}")
    return SelviaAIException(message, code=code, status_code=status)
