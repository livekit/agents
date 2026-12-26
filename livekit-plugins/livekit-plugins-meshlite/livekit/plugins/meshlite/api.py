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
"""Minimal client of the MeshLite control plane used by the agent.

Only one call: ``POST /api/v1/client-sessions`` with ``audio: "livekit"``,
authenticated with the workspace secret key. The response carries a short,
single-use ``sessionToken`` bound to the website origin and to the
publishable key; the visitor page exchanges it, from that origin only, to
open the face.
"""

from __future__ import annotations

import asyncio
import ipaddress
from dataclasses import dataclass
from urllib.parse import urlsplit

import aiohttp

DEFAULT_API_URL = "https://console.meshlite.io"
CLIENT_SESSIONS_PATH = "/api/v1/client-sessions"
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class MeshLiteError(Exception):
    """The MeshLite control plane refused or could not create a session."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "UNKNOWN",
        status: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.retryable = retryable


@dataclass(frozen=True)
class ClientSession:
    session_token: str
    expires_at: str | None


def _is_local(host: str | None) -> bool:
    if not host:
        return False
    if host in _LOCAL_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def normalize_origin(value: str) -> str:
    """Return ``scheme://host[:port]`` or raise ``ValueError``.

    The origin is the website that embeds the face. It is chosen by the
    developer in the agent configuration, never read from the room: the
    visitor controls what its own participant says.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError("origin must be the website origin, for example https://www.example.com")
    parts = urlsplit(value.strip())
    try:
        port = parts.port
    except ValueError:
        raise ValueError("origin has an invalid port") from None
    if (
        parts.scheme not in ("https", "http")
        or not parts.hostname
        or "@" in parts.netloc
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
    ):
        raise ValueError(
            "origin must be an exact origin without a path, e.g. https://www.example.com"
        )
    if parts.scheme == "http" and not _is_local(parts.hostname):
        raise ValueError("origin must use https (http is accepted for localhost only)")
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    # Browsers leave the default port out of the origin.
    default_port = 443 if parts.scheme == "https" else 80
    return f"{parts.scheme}://{host}" + ("" if port in (None, default_port) else f":{port}")


def normalize_api_url(value: str) -> str:
    parts = urlsplit(value.strip() if isinstance(value, str) else "")
    if parts.scheme not in ("https", "http") or not parts.hostname:
        raise ValueError("api_url must be an absolute URL, e.g. https://console.meshlite.io")
    if parts.scheme == "http" and not _is_local(parts.hostname):
        # The secret key travels in this request: never in clear text.
        raise ValueError("api_url must use https (http is accepted for localhost only)")
    return f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}"


async def create_client_session(
    http: aiohttp.ClientSession,
    *,
    api_url: str,
    api_key: str,
    publishable_key: str,
    origin: str,
    avatar: str | None,
    language: str | None,
    timeout: float = 10.0,
) -> ClientSession:
    body: dict[str, object] = {
        "publishableKey": publishable_key,
        "origin": origin,
        "audio": "livekit",
    }
    if avatar:
        body["avatar"] = avatar
    if language:
        body["conversation"] = {"language": language}
    try:
        async with http.post(
            api_url + CLIENT_SESSIONS_PATH,
            json=body,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=aiohttp.ClientTimeout(total=timeout),
            allow_redirects=False,
        ) as response:
            try:
                data = await response.json(content_type=None)
            except ValueError:
                data = None
            if response.status != 201 and response.status != 200:
                error = data.get("error") if isinstance(data, dict) else None
                error = error if isinstance(error, dict) else {}
                raise MeshLiteError(
                    "MeshLite refused to create the avatar session",
                    code=str(error.get("code") or "HTTP_" + str(response.status)),
                    status=response.status,
                    retryable=bool(error.get("retryable")) or response.status >= 500,
                )
    except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError) as error:
        # RuntimeError: the http_session given by the caller is closed.
        raise MeshLiteError(
            "MeshLite could not be reached", code="NETWORK", retryable=True
        ) from error
    token = data.get("sessionToken") if isinstance(data, dict) else None
    if not isinstance(token, str) or not token:
        raise MeshLiteError("MeshLite answered without a session token", code="BAD_RESPONSE")
    expires_at = data.get("expiresAt")
    return ClientSession(
        session_token=token, expires_at=expires_at if isinstance(expires_at, str) else None
    )
