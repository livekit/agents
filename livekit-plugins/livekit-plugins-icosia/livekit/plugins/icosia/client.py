# Copyright 2026 LiveKit, Inc.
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
import os
import uuid
from typing import Any
from urllib.parse import quote

import aiohttp

from livekit.agents import utils

from .errors import IcosiaAPIError
from .types import SessionInfo, SessionQuality

DEFAULT_BASE_URL = "https://api.icosia.ai"


class IcosiaAPIClient:
    """Async HTTP client for the ICOSIA ICO-1 REST API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        key = (api_key or os.getenv("ICOSIA_API_KEY") or "").strip()
        if not key:
            raise ValueError(
                "Missing ICOSIA_API_KEY. Create a test or live key at "
                "https://console.icosia.ai/platform/keys and set ICOSIA_API_KEY."
            )
        self.api_key = key
        self.base_url = (
            (base_url or os.getenv("ICOSIA_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
        )
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self._external_session = http_session
        self._owned_session: aiohttp.ClientSession | None = None

    def ws_url_for_session(self, session_id: str) -> str:
        """Build the ``icosia.v1`` control WebSocket URL for a session ID."""
        ws_base = self.base_url
        if ws_base.startswith("https://"):
            ws_base = "wss://" + ws_base[len("https://") :]
        elif ws_base.startswith("http://"):
            ws_base = "ws://" + ws_base[len("http://") :]
        return f"{ws_base}/v1/sessions/{quote(session_id, safe='')}/control"

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._external_session is not None:
            return self._external_session
        try:
            return utils.http_context.http_session()
        except RuntimeError:
            pass
        if self._owned_session is None or self._owned_session.closed:
            timeout = aiohttp.ClientTimeout(total=self.timeout_s)
            self._owned_session = aiohttp.ClientSession(timeout=timeout)
        return self._owned_session

    async def aclose(self) -> None:
        """Close the client's owned HTTP session, if one was created."""
        if self._owned_session is not None and not self._owned_session.closed:
            await self._owned_session.close()
        self._owned_session = None

    async def _request(
        self,
        method: str,
        endpoint: str,
        *,
        json_body: dict[str, Any] | None = None,
        idempotent: bool = False,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        session = await self._get_session()
        url = f"{self.base_url}{endpoint}"
        idem_key = idempotency_key or (str(uuid.uuid4()) if idempotent else None)

        for attempt in range(self.max_retries + 1):
            headers: dict[str, str] = {
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json",
            }
            if idem_key is not None:
                headers["Idempotency-Key"] = idem_key

            async with session.request(method, url, json=json_body, headers=headers) as resp:
                text = await resp.text()
                parsed: dict[str, Any] = {}
                if text:
                    try:
                        raw = await resp.json(content_type=None)
                        parsed = raw if isinstance(raw, dict) else {"data": raw}
                    except Exception:
                        parsed = {"raw": text}

                if 200 <= resp.status < 300:
                    return parsed

                retryable = resp.status in (429, 502, 503) and attempt < self.max_retries
                if retryable:
                    retry_after = resp.headers.get("Retry-After")
                    delay = (
                        float(retry_after)
                        if retry_after and retry_after.replace(".", "", 1).isdigit()
                        else 0.4 * (2**attempt)
                    )
                    await asyncio.sleep(delay)
                    continue

                err_raw = parsed.get("error")
                err_obj: dict[str, Any] = err_raw if isinstance(err_raw, dict) else {}
                code = str(err_obj.get("code") or parsed.get("code") or f"http_{resp.status}")
                message = str(
                    err_obj.get("message")
                    or parsed.get("message")
                    or f"ICOSIA API {method} {endpoint} failed with HTTP {resp.status}"
                )
                request_id = str(
                    err_obj.get("request_id") or resp.headers.get("x-request-id") or ""
                )
                error_type = err_obj.get("type")
                raise IcosiaAPIError(
                    status=resp.status,
                    code=code,
                    message=message,
                    request_id=request_id,
                    error_type=str(error_type) if error_type is not None else None,
                )

        raise IcosiaAPIError(
            status=503,
            code="retries_exhausted",
            message=f"ICOSIA API {method} {endpoint} failed after {self.max_retries + 1} attempts",
        )

    async def list_avatars(self) -> list[dict[str, Any]]:
        """List avatars available to the authenticated account."""
        res = await self._request("GET", "/v1/avatars")
        avatars = res.get("avatars")
        return avatars if isinstance(avatars, list) else []

    async def get_avatar(self, avatar_id: str) -> dict[str, Any]:
        """Fetch metadata for a single avatar."""
        return await self._request("GET", f"/v1/avatars/{quote(avatar_id, safe='')}")

    async def create_session(
        self,
        *,
        quality: SessionQuality = "720p",
        wait_s: int = 2,
        idle_timeout_s: int | None = None,
        max_duration_s: int | None = None,
    ) -> SessionInfo:
        """Create a new ICOSIA live rendering session."""
        body: dict[str, Any] = {"quality": quality, "wait_s": wait_s}
        if idle_timeout_s is not None:
            body["idle_timeout_s"] = idle_timeout_s
        if max_duration_s is not None:
            body["max_duration_s"] = max_duration_s
        data = await self._request("POST", "/v1/sessions", json_body=body, idempotent=True)
        return SessionInfo.from_dict(data)

    async def get_session(self, session_id: str) -> SessionInfo:
        """Retrieve current status for a session."""
        data = await self._request("GET", f"/v1/sessions/{quote(session_id, safe='')}")
        return SessionInfo.from_dict(data)

    async def wait_for_session_slot(
        self,
        session_id: str,
        *,
        timeout_s: float = 60.0,
        poll_interval_s: float = 1.0,
    ) -> SessionInfo:
        """Poll a queued session until a render slot is assigned."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        while True:
            info = await self.get_session(session_id)
            if info.state != "queued":
                return info
            if loop.time() >= deadline:
                raise IcosiaAPIError(
                    status=504,
                    code="queue_timeout",
                    message=f"Session {session_id} remained queued after {timeout_s:.1f}s",
                )
            await asyncio.sleep(poll_interval_s)

    async def keepalive_session(self, session_id: str) -> dict[str, Any]:
        """Send a keepalive heartbeat to prevent idle auto-pause."""
        return await self._request(
            "POST",
            f"/v1/sessions/{quote(session_id, safe='')}/keepalive",
            json_body={},
        )

    async def end_session(self, session_id: str) -> dict[str, Any]:
        """Terminate the session and stop per-second metering."""
        return await self._request("DELETE", f"/v1/sessions/{quote(session_id, safe='')}")
