"""Unit tests for the Sophon-Realtime plugin: option handling only, no network."""

from __future__ import annotations

import aiohttp
import pytest

from livekit.plugins import sophon

pytestmark = pytest.mark.unit


def test_requires_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SOPHON_BASE_URL", raising=False)
    with pytest.raises(ValueError):
        sophon.RealtimeModel()


async def test_defaults_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOPHON_BASE_URL", "http://example:8780/v1")
    monkeypatch.delenv("SOPHON_API_KEY", raising=False)
    async with aiohttp.ClientSession() as http:
        m = sophon.RealtimeModel(http_session=http)
        assert m.model == "sophon-realtime"
        assert m._opts.voice == "chelsie"
        assert m._opts.base_url.startswith("http://example:8780/v1")
        assert m._opts.api_key == "sophon"


async def test_explicit_args_win(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOPHON_BASE_URL", "http://env:1/v1")
    monkeypatch.setenv("SOPHON_API_KEY", "envkey")
    async with aiohttp.ClientSession() as http:
        m = sophon.RealtimeModel(
            base_url="http://arg:2/v1", api_key="argkey", voice="my_clone", http_session=http
        )
        assert m._opts.base_url.startswith("http://arg:2/v1")
        assert m._opts.api_key == "argkey"
        assert m._opts.voice == "my_clone"


async def test_live_model_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOPHON_BASE_URL", "http://example:8780/v1")
    async with aiohttp.ClientSession() as http:
        m = sophon.LiveModel(http_session=http)
        assert m._opts.delegation == "client"


async def test_live_model_accepts_explicit_client_delegation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SOPHON_BASE_URL", "http://example:8780/v1")
    async with aiohttp.ClientSession() as http:
        m = sophon.LiveModel(http_session=http, delegation="client")
        assert m._opts.delegation == "client"


def test_live_model_rejects_other_delegation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOPHON_BASE_URL", "http://example:8780/v1")
    with pytest.raises(ValueError):
        sophon.LiveModel(delegation="responses")
