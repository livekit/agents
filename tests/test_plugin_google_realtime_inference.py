"""The google plugin's Gemini Live client on LiveKit Inference's native Gemini endpoint."""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from google.genai import types
from google.genai.live import AsyncLive

from livekit.plugins.google.realtime.realtime_api import RealtimeModel

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]


@pytest.fixture(autouse=True)
def inference_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVEKIT_API_KEY", "key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "test-secret-that-is-at-least-32-bytes")
    monkeypatch.setenv("LIVEKIT_INFERENCE_URL", "https://gateway.example/v1")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_API_VERSION", raising=False)


async def test_the_session_dials_the_inference_gemini_endpoint() -> None:
    model = RealtimeModel.with_livekit_inference("google/gemini-4-live")
    assert model.model == "google/gemini-4-live"
    assert model.provider == "livekit"
    # the plugin picks per-model defaults by Gemini's own name
    assert model._opts.model == "gemini-4-live"
    assert model._opts.tool_behavior == types.Behavior.NON_BLOCKING

    session = model.session()
    try:
        http_options = session._client._api_client._http_options
        assert http_options.base_url.rstrip("/") == "https://gateway.example/v1/gemini"
        assert http_options.api_version == "v1beta"
        # the connect timeout the plugin uses without LiveKit Inference
        assert http_options.timeout == int(model._opts.conn_options.timeout * 1000)
        assert http_options.headers["Authorization"].startswith("Bearer ")
        # one user-agent, ours, behind google-genai's label: a second fails the handshake
        assert "User-Agent" not in http_options.headers
        assert "LiveKit Agents/" in http_options.headers["user-agent"]
        assert http_options.headers["user-agent"].startswith("google-genai-sdk/")
    finally:
        await session.aclose()


def test_base_url_argument_wins() -> None:
    model = RealtimeModel.with_livekit_inference(
        "google/gemini-4-live", base_url="https://localhost:8443/v1/"
    )
    http_options = model._opts.http_options
    assert http_options and http_options.base_url == "https://localhost:8443/v1/gemini"


def test_a_plain_http_url_is_refused() -> None:
    """google-genai dials wss:// for any scheme, so an http:// gateway cannot answer."""
    with pytest.raises(ValueError, match="https://"):
        RealtimeModel.with_livekit_inference(
            "google/gemini-4-live", base_url="http://localhost:8080/v1"
        )


def test_an_alias_runs_as_the_model_it_names() -> None:
    model = RealtimeModel.with_livekit_inference("google/gemini-live")
    assert model.model == "google/gemini-live"
    assert model._opts.model == "gemini-3.8-live"


def test_extended_thinking_gets_the_thinking_level_it_requires() -> None:
    model = RealtimeModel.with_livekit_inference("google/gemini-3.8-live-extended-thinking")
    assert model._opts.thinking_config == types.ThinkingConfig(
        thinking_level=types.ThinkingLevel.LOW
    )

    chosen = types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH)
    model = RealtimeModel.with_livekit_inference(
        "google/gemini-3.8-live-extended-thinking", thinking_config=chosen
    )
    assert model._opts.thinking_config == chosen


@pytest.mark.parametrize("option", ["vertexai", "project", "location"])
def test_vertex_options_are_refused(option: str) -> None:
    value: object = True if option == "vertexai" else "x"
    with pytest.raises(ValueError, match=option):
        RealtimeModel.with_livekit_inference("google/gemini-4-live", **{option: value})


async def test_each_connect_carries_a_fresh_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """The token lasts ten minutes, so a reconnect cannot reuse the first connect's."""
    tokens = (f"token-{n}" for n in itertools.count(1))
    seen: list[str] = []
    second_connect = asyncio.Event()

    class _ClosedSession:
        session_id = "gemini-session"

        async def receive(self) -> AsyncIterator[types.LiveServerMessage]:
            return
            yield  # pragma: no cover - makes this an async generator

        async def close(self) -> None:
            pass

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[_ClosedSession]:
        seen.append(self._api_client._http_options.headers["Authorization"])
        if len(seen) == 2:
            second_connect.set()
        yield _ClosedSession()

    monkeypatch.setattr(AsyncLive, "connect", _connect)
    model = RealtimeModel.with_livekit_inference("google/gemini-4-live")
    monkeypatch.setattr(
        model._opts, "inference_headers", lambda: {"Authorization": f"Bearer {next(tokens)}"}
    )
    session = model.session()
    try:
        await asyncio.wait_for(second_connect.wait(), timeout=30)
    finally:
        await session.aclose()

    assert seen[:2] == ["Bearer token-1", "Bearer token-2"]
