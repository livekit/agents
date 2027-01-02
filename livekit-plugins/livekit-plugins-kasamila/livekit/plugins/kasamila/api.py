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

"""Server-side Kasamila client. This file is bundled into both independent wheels."""

from __future__ import annotations

import asyncio
import math
import os
import re
from contextlib import suppress
from typing import Any
from urllib.parse import urlencode, urlsplit

import aiohttp
from typing_extensions import Self


class KasamilaException(Exception):
    """Configuration or Runtime error safe to surface without credentials."""


API = "https://www.kasamila.com"
MODES = {"file", "microphone", "pcm_stream", "tts_stream", "audio_url", "rtc"}
EMOTIONS = {
    "Neutral",
    "Amazement",
    "Anger",
    "Cheekiness",
    "Disgust",
    "Fear",
    "Grief",
    "Joy",
    "Out-of-breath",
    "Pain",
    "Sadness",
}
BASE = [
    "geometry-v8",
    "protected-runtime-v1",
    "license-grant-v1",
    "v85-whole-head-v1",
    "v85-eye-control-v1",
    "v85-public-poses-v1",
    "v85-idle-motion-v1",
    "v85-idle-expression-v1",
    "v8-preload-v1",
    "v8-speech-clock-v1",
    "v8-continuous-source-v1",
    "v8-playback-health-v1",
    "v8-a2f-model-v1",
]
MANAGED = ["v85-managed-media-v1", "v85-windowed-media-v1"]


def check(ok: object, message: str) -> None:
    if not ok:
        raise KasamilaException(message)


def validate_ids(avatar: str, template: str) -> None:
    check(
        isinstance(avatar, str) and re.fullmatch("[0-9]{12}", avatar),
        "Expected a 12-digit avatar_id",
    )
    check(
        isinstance(template, str) and re.fullmatch("[0-9]{3}", template),
        "Expected a 3-digit template_code",
    )


def web_url(value: str, *, directory: bool = False) -> str:
    error = (
        "Expected an HTTPS resource directory ending in /" if directory else "Invalid page origin"
    )
    check(
        isinstance(value, str) and value and not re.search(r"[\s\\?#@\x00-\x1f]", value),
        error,
    )
    try:
        u = urlsplit(value)
        port = u.port
    except ValueError:
        raise KasamilaException(error) from None
    local = u.scheme == "http" and u.hostname in {"127.0.0.1", "localhost", "::1"}
    check(
        u.hostname
        and u.netloc
        and (u.scheme == "https" or local)
        and port != 0
        and not u.netloc.endswith(":"),
        error,
    )
    check(value.endswith("/") if directory else value == f"{u.scheme}://{u.netloc}", error)
    return value


def contract(releases: dict[str, Any], managed: bool, pcm: bool) -> dict[str, Any]:
    """Require the exact SDK capability set before reserving a session."""
    version = "3.1.9" if managed else "3.1.7"
    required = BASE + (MANAGED if managed else []) + (["pcm-stream"] if pcm else [])
    entries = releases.get("releases")
    row = entries.get(version) if isinstance(entries, dict) else None
    check(
        isinstance(row, dict)
        and row.get("status") == "supported"
        and row.get("protocol") == "kasamila-runtime-v1"
        and row.get("geometry_contract") == "kasamila-native-v8"
        and isinstance(row.get("capabilities"), list)
        and all(c in row["capabilities"] for c in required),
        f"SDK {version} unavailable",
    )
    assert isinstance(row, dict)
    return {
        "sdk_version": version,
        "protocol": row["protocol"],
        "geometry_contract": row["geometry_contract"],
        "required_capabilities": required,
        "update_policy": "pinned",
    }


class KasamilaAPI:
    """Mint an origin-bound browser credential from a trusted application backend.

    Use as an async context manager. An injected aiohttp session remains caller-owned.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self._key = api_key or os.getenv("KASAMILA_API_KEY")
        self.api_base = (api_base or os.getenv("KASAMILA_API_BASE") or API).rstrip("/")
        check(self.api_base in (API, "https://kasamila.com"), "Untrusted API origin")
        self._session = session
        self._own = session is None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close only the HTTP client. Browser leases end independently."""
        if self._own and self._session is not None:
            await self._session.close()
            self._session = None

    def _require_key(self) -> str:
        if not self._key:
            raise KasamilaException("Set KASAMILA_API_KEY on the server")
        return self._key

    async def _request(
        self,
        method: str,
        path: str,
        *,
        auth: str | None = None,
        body: dict[str, Any] | None = None,
        origin: str | None = None,
    ) -> dict[str, Any]:
        if self._session is None:
            self._session = aiohttp.ClientSession(cookie_jar=aiohttp.DummyCookieJar())
        headers = {"Accept": "application/json"}
        if auth:
            headers["Authorization"] = "Bearer " + auth
        if origin:
            headers["Origin"] = origin
        try:
            async with self._session.request(
                method,
                self.api_base + "/api/v1/runtime/" + path,
                json=body,
                headers=headers,
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=20),
            ) as r:
                check(200 <= r.status < 300, f"Kasamila Runtime HTTP {r.status}")
                result = await r.json()
                check(
                    isinstance(result, dict) and isinstance(result.get("data"), dict),
                    "Invalid Runtime response",
                )
                data = result["data"]
                assert isinstance(data, dict)
                return data
        except (
            aiohttp.ClientError,
            ValueError,
            TimeoutError,
            asyncio.TimeoutError,
            OSError,
        ):
            raise KasamilaException("Kasamila Runtime request failed") from None

    async def list_releases(self) -> dict[str, Any]:
        """Return the public SDK registry."""
        return await self._request("GET", "releases")

    async def list_catalog(
        self,
        *,
        visibility: str = "all",
        orientation: str = "all",
        limit: int = 50,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        """Get one authorized catalog page. Pass next_cursor for the next page."""
        params: dict[str, str | int] = {
            "visibility": visibility,
            "orientation": orientation,
            "limit": limit,
        }
        if cursor:
            params["cursor"] = cursor
        return await self._request("GET", "catalog?" + urlencode(params), auth=self._require_key())

    async def end_session(self, session_token: str, *, origin: str) -> None:
        """Release an unused session using its original page origin and temporary token."""
        check(session_token, "Missing Runtime token")
        await self._request("POST", "sessions/end", auth=session_token, origin=web_url(origin))

    async def create_session(
        self,
        *,
        origin: str,
        avatar_id: str | None = None,
        template_code: str | None = None,
        resource_base_url: str | None = None,
        managed_media: bool | None = None,
        sdk_version: str | None = None,
        input_modes: list[str] | None = None,
        output_mode: str = "original",
        max_duration_seconds: int = 600,
        style: str = "C",
        emotion: str = "Neutral",
        strength: float = 0,
        v8_model: str = "flash",
        v8_preload: str = "speech",
        eye_mode: str = "a2f",
        blink_mode: str = "auto",
        v85_pose: str | None = None,
    ) -> dict[str, Any]:
        """Return only browser bootstrap fields. Bind settings to the authorized user server-side."""
        key = self._require_key()
        web_url(origin)
        if avatar_id is None:
            avatar_id = os.getenv("KASAMILA_AVATAR_ID", "")
        if template_code is None:
            template_code = os.getenv("KASAMILA_TEMPLATE_CODE", "001")
        validate_ids(avatar_id, template_code)
        if managed_media is None:
            managed_media = os.getenv("KASAMILA_MANAGED_MEDIA", "0") == "1"
        check(isinstance(managed_media, bool), "Invalid delivery mode")
        version = "3.1.9" if managed_media else "3.1.7"
        check(sdk_version is None or sdk_version == version, "SDK does not match delivery")
        directory: str | None
        if managed_media:
            check(resource_base_url is None, "Managed resources come from the session")
            directory = None
        else:
            resource_dir = resource_base_url or os.getenv("KASAMILA_RESOURCE_BASE_URL") or ""
            directory = web_url(resource_dir, directory=True)
        modes = input_modes if input_modes is not None else ["rtc"]
        check(
            isinstance(modes, list)
            and 0 < len(modes) <= 6
            and all(isinstance(m, str) and m in MODES for m in modes),
            "Unsupported input modes",
        )
        modes = list(dict.fromkeys(modes))
        check(
            isinstance(max_duration_seconds, int)
            and not isinstance(max_duration_seconds, bool)
            and 60 <= max_duration_seconds <= 900,
            "Invalid duration",
        )
        check(
            style in ("C", "M", "J")
            and emotion in EMOTIONS
            and isinstance(strength, (int, float))
            and not isinstance(strength, bool)
            and math.isfinite(strength)
            and 0 <= strength <= 1,
            "Invalid expression",
        )
        check(
            v8_model in ("flash", "pro")
            and v8_preload in ("speech", "poster")
            and output_mode in ("original", "transparent"),
            "Invalid model, preload or output",
        )
        check(
            eye_mode in ("a2f", "template") and blink_mode in ("auto", "native"),
            "Invalid eye controls",
        )
        if v85_pose is not None:
            check(
                isinstance(v85_pose, str) and re.fullmatch(r"[0-9]{3}-[0-9]{3}", v85_pose),
                "Invalid pose",
            )
        client = contract(
            await self.list_releases(),
            managed_media,
            bool({"pcm_stream", "tts_stream"} & set(modes)),
        )
        body: dict[str, Any] = {
            "avatar_id": avatar_id,
            "template_code": template_code,
            "origin": origin,
            "client": client,
            "input_modes": modes,
            "output_mode": output_mode,
            "max_duration_seconds": max_duration_seconds,
            "v8_model": v8_model,
            "v8_preload": v8_preload,
            "v8_controls": {"style": style, "emotion": emotion, "strength": strength},
            "v85_eyes": {"mode": eye_mode, "blink": blink_mode},
        }
        if v85_pose is not None:
            body["v85_pose"] = v85_pose
        data = await self._request("POST", "sessions", body=body, auth=key)
        token = data.get("client_token")
        check(isinstance(token, str) and token, "Missing Runtime token")
        assert isinstance(token, str)
        try:
            sdk = data.get("sdk")
            prefix = f"/sdk/releases/{version}/"
            clock = data.get("v8_clock")
            check(
                isinstance(sdk, dict)
                and sdk.get("version") == data.get("sdk_version") == version
                and sdk.get("update_policy") == "pinned"
                and sdk.get("loader_url") == prefix + "kasamila.js"
                and sdk.get("package_url") == prefix + "release.json"
                and sdk.get("esm_url") == prefix + "kasamila.esm.js"
                and all(
                    isinstance(sdk.get(f), str) and re.fullmatch("[a-f0-9]{64}", sdk[f])
                    for f in ("entry_sha256", "package_sha256")
                )
                and all(
                    v in (sdk.get("capabilities") or []) for v in client["required_capabilities"]
                )
                and sdk.get("protocol") == client["protocol"]
                and sdk.get("geometry_contract") == client["geometry_contract"]
                and data.get("session_id")
                and data.get("origin") == origin
                and data.get("output_mode") == output_mode
                and data.get("input_modes") == sorted(modes)
                and isinstance(clock, dict)
                and clock.get("state") == "preparing"
                and clock.get("expires_at")
                and clock["expires_at"] == data.get("expires_at"),
                "Runtime session mismatch",
            )
            assert isinstance(sdk, dict)
            assert isinstance(clock, dict)
            return dict(
                apiBase=self.api_base,
                sdk=sdk,
                sessionToken=token,
                sessionId=data["session_id"],
                expiresAt=data["expires_at"],
                managedMedia=managed_media,
                v8Clock=clock,
                avatarId=avatar_id,
                templateCode=template_code,
                inputModes=modes,
                outputMode=output_mode,
                **({"resourceBaseUrl": directory} if directory else {}),
            )
        except Exception:
            with suppress(KasamilaException):
                await self.end_session(token, origin=origin)
            raise
