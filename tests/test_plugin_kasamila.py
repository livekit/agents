"""Unit tests for the Kasamila avatar plugin."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from livekit.plugins import kasamila
from livekit.plugins.kasamila.api import validate_ids, web_url

pytestmark = pytest.mark.unit

ORIGIN = "http://127.0.0.1:8788"
AVATAR = "100000000001"


def _release_row(version: str, capabilities: list[str]) -> dict[str, Any]:
    return {
        "status": "supported",
        "protocol": "kasamila-runtime-v1",
        "geometry_contract": "kasamila-native-v8",
        "capabilities": capabilities,
    }


def _session_payload(
    *,
    version: str,
    origin: str,
    modes: list[str],
    capabilities: list[str],
    origin_override: str | None = None,
) -> dict[str, Any]:
    prefix = f"/sdk/releases/{version}/"
    return {
        "origin": origin_override or origin,
        "sdk": {
            "version": version,
            "loader_url": prefix + "kasamila.js",
            "esm_url": prefix + "kasamila.esm.js",
            "package_url": prefix + "release.json",
            "package_sha256": "a" * 64,
            "entry_sha256": "b" * 64,
            "protocol": "kasamila-runtime-v1",
            "geometry_contract": "kasamila-native-v8",
            "update_policy": "pinned",
            "capabilities": capabilities,
        },
        "sdk_version": version,
        "output_mode": "original",
        "input_modes": sorted(modes),
        "client_token": "test-token",
        "expires_at": "later",
        "session_id": "session-id",
        "v8_clock": {"state": "preparing", "expires_at": "later"},
    }


@pytest.mark.parametrize("managed,mode", [(False, "rtc"), (True, "pcm_stream")])
async def test_create_session_returns_browser_bootstrap(managed: bool, mode: str) -> None:
    version = "3.1.9" if managed else "3.1.7"
    from livekit.plugins.kasamila.api import BASE, MANAGED

    capabilities = (
        BASE + (MANAGED if managed else []) + (["pcm-stream"] if mode == "pcm_stream" else [])
    )
    calls: list[tuple[str, str, dict[str, Any]]] = []

    async def request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        calls.append((method, path, kwargs))
        if path == "releases":
            return {"releases": {version: _release_row(version, capabilities)}}
        if path == "sessions/end":
            return {}
        body = kwargs["body"]
        assert body["input_modes"] == [mode]
        assert body["v85_eyes"] == {"mode": "a2f", "blink": "auto"}
        assert body["v8_controls"]["style"] == "C"
        assert kwargs["auth"] == "server-only"
        caps = body["client"]
        assert ("pcm-stream" in caps["required_capabilities"]) == (mode == "pcm_stream")
        return _session_payload(
            version=version, origin=ORIGIN, modes=[mode], capabilities=capabilities
        )

    service = kasamila.KasamilaAPI(api_key="server-only")
    service._request = request  # type: ignore[method-assign]
    result = await service.create_session(
        origin=ORIGIN,
        avatar_id=AVATAR,
        template_code="001",
        managed_media=managed,
        resource_base_url=None if managed else "https://media.example.org/",
        input_modes=[mode],
    )
    assert "server-only" not in str(result)
    assert result["sessionToken"] == "test-token"
    assert ("resourceBaseUrl" in result) != managed
    assert calls[0][1] == "releases"
    assert calls[1][1] == "sessions"


async def test_create_session_ends_mismatched_runtime_session() -> None:
    from livekit.plugins.kasamila.api import BASE

    version = "3.1.7"
    calls: list[tuple[str, str, dict[str, Any]]] = []

    async def request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        calls.append((method, path, kwargs))
        if path == "releases":
            return {"releases": {version: _release_row(version, BASE)}}
        if path == "sessions/end":
            return {}
        return _session_payload(
            version=version,
            origin=ORIGIN,
            modes=["rtc"],
            capabilities=BASE,
            origin_override="https://wrong.invalid",
        )

    service = kasamila.KasamilaAPI(api_key="server-only")
    service._request = request  # type: ignore[method-assign]
    with pytest.raises(kasamila.KasamilaException, match="mismatch"):
        await service.create_session(
            origin=ORIGIN,
            avatar_id=AVATAR,
            template_code="001",
            managed_media=False,
            resource_base_url="https://media.example.org/",
        )
    assert calls[-1][0] == "POST"
    assert calls[-1][1] == "sessions/end"
    assert calls[-1][2]["origin"] == ORIGIN
    assert calls[-1][2]["auth"] == "test-token"


async def test_avatar_session_sets_and_clears_participant_attributes() -> None:
    local = SimpleNamespace(identity="speaker", set_attributes=AsyncMock())
    room = SimpleNamespace(isconnected=lambda: True, local_participant=local)
    avatar = kasamila.AvatarSession(avatar_id=AVATAR, template_code="001")
    await avatar.start(None, room)  # type: ignore[arg-type]
    assert avatar.avatar_identity == "speaker"
    assert avatar.provider == "kasamila"
    assert local.set_attributes.await_args.args[0] == {
        "kasamila.enabled": "1",
        "kasamila.render": "browser",
        "kasamila.avatar_id": AVATAR,
        "kasamila.template_code": "001",
    }
    await avatar.wait_for_join()
    await avatar.aclose()
    assert set(local.set_attributes.await_args.args[0].values()) == {""}


def test_avatar_session_rejects_invalid_ids() -> None:
    with pytest.raises(kasamila.KasamilaException, match="12-digit"):
        kasamila.AvatarSession(avatar_id="abc", template_code="001")
    with pytest.raises(kasamila.KasamilaException, match="3-digit"):
        kasamila.AvatarSession(avatar_id=AVATAR, template_code="1")


def test_validate_ids_and_web_url() -> None:
    validate_ids(AVATAR, "001")
    assert web_url(ORIGIN) == ORIGIN
    assert web_url("https://media.example.org/", directory=True) == "https://media.example.org/"
    with pytest.raises(kasamila.KasamilaException, match="origin"):
        web_url("https://app.example.org/path")
    with pytest.raises(kasamila.KasamilaException, match="directory"):
        web_url("https://media.example.org", directory=True)


def test_api_requires_server_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KASAMILA_API_KEY", raising=False)
    client = kasamila.KasamilaAPI()
    with pytest.raises(kasamila.KasamilaException, match="KASAMILA_API_KEY"):
        client._require_key()


def test_api_rejects_untrusted_origin() -> None:
    with pytest.raises(kasamila.KasamilaException, match="Untrusted"):
        kasamila.KasamilaAPI(api_base="https://evil.example")


@pytest.mark.parametrize("error", [asyncio.TimeoutError(), TimeoutError()])
async def test_request_converts_timeouts_to_kasamila_exception(error: Exception) -> None:
    class TimeoutSession:
        def request(self, *args: Any, **kwargs: Any) -> Any:
            raise error

    service = kasamila.KasamilaAPI(api_key="server-only", session=TimeoutSession())  # type: ignore[arg-type]
    with pytest.raises(kasamila.KasamilaException, match="Kasamila Runtime request failed"):
        await service.list_releases()
