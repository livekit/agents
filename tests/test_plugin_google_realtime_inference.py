"""inference.GeminiRealtime: the google plugin's Gemini Live client on LiveKit Inference."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from google.genai import errors as genai_errors, types
from google.genai.live import AsyncLive
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close

from livekit.agents import APIConnectOptions, APITimeoutError, inference, llm
from livekit.plugins.google.realtime import GeminiRealtime, RealtimeModel

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]


@pytest.fixture(autouse=True)
def inference_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVEKIT_API_KEY", "key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "test-secret-that-is-at-least-32-bytes")
    monkeypatch.setenv("LIVEKIT_INFERENCE_URL", "https://gateway.example/v1")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_API_VERSION", raising=False)


def test_inference_exports_the_plugin_class() -> None:
    assert inference.GeminiRealtime is GeminiRealtime
    assert issubclass(GeminiRealtime, RealtimeModel)


def test_inference_names_the_missing_plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "livekit.plugins.google.realtime", None)
    with pytest.raises(ImportError, match="livekit-plugins-google"):
        inference.GeminiRealtime  # noqa: B018


@pytest.mark.parametrize("model", ["gemini-4-live", "openai/gpt-realtime"])
def test_only_google_models_are_taken(model: str) -> None:
    with pytest.raises(ValueError, match="google/"):
        inference.GeminiRealtime(model)


async def test_the_session_dials_the_inference_gemini_endpoint() -> None:
    model = inference.GeminiRealtime("google/gemini-4-live")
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
    model = inference.GeminiRealtime("google/gemini-4-live", base_url="https://localhost:8443/v1/")
    http_options = model._opts.http_options
    assert http_options and http_options.base_url == "https://localhost:8443/v1/gemini"


def test_a_plain_http_url_is_refused() -> None:
    """google-genai dials wss:// for any scheme, so an http:// gateway cannot answer."""
    with pytest.raises(ValueError, match="https://"):
        inference.GeminiRealtime("google/gemini-4-live", base_url="http://localhost:8080/v1")


def test_an_alias_runs_as_the_model_it_names() -> None:
    model = inference.GeminiRealtime("google/gemini-live")
    assert model.model == "google/gemini-live"
    assert model._opts.model == "gemini-3.8-live"


def test_extended_thinking_gets_the_thinking_level_it_requires() -> None:
    model = inference.GeminiRealtime("google/gemini-3.8-live-extended-thinking")
    assert model._opts.thinking_config == types.ThinkingConfig(
        thinking_level=types.ThinkingLevel.LOW
    )

    chosen = types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH)
    model = inference.GeminiRealtime(
        "google/gemini-3.8-live-extended-thinking", thinking_config=chosen
    )
    assert model._opts.thinking_config == chosen

    # Gemini refuses a config with both a budget and a level
    budget = types.ThinkingConfig(thinking_budget=1024)
    model = inference.GeminiRealtime(
        "google/gemini-3.8-live-extended-thinking", thinking_config=budget
    )
    assert model._opts.thinking_config == budget


@pytest.mark.parametrize("option", ["vertexai", "project", "location"])
def test_vertex_options_are_refused(option: str) -> None:
    value: object = True if option == "vertexai" else "x"
    with pytest.raises(ValueError, match=option):
        inference.GeminiRealtime("google/gemini-4-live", **{option: value})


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
    model = inference.GeminiRealtime("google/gemini-4-live")
    monkeypatch.setattr(
        model._opts, "inference_headers", lambda: {"Authorization": f"Bearer {next(tokens)}"}
    )
    session = model.session()
    try:
        await asyncio.wait_for(second_connect.wait(), timeout=30)
    finally:
        await session.aclose()

    assert seen[:2] == ["Bearer token-1", "Bearer token-2"]


async def test_the_version_stays_one_inference_serves(monkeypatch: pytest.MonkeyPatch) -> None:
    """LiveKit Inference serves v1beta and v1alpha only, whatever GOOGLE_GENAI_API_VERSION says."""
    monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", "v1")
    for options, expected in (({}, "v1beta"), ({"enable_affective_dialog": True}, "v1alpha")):
        session = inference.GeminiRealtime("google/gemini-4-live", **options).session()
        try:
            assert session._client._api_client._http_options.api_version == expected
        finally:
            await session.aclose()


def _closed(code: int, reason: str) -> ConnectionClosedError:
    return ConnectionClosedError(Close(code, reason), None)


async def _run_connects(
    monkeypatch: pytest.MonkeyPatch, failures: list[BaseException]
) -> tuple[int, list[llm.RealtimeModelError]]:
    """Connects that fail in turn with `failures`, then succeed; the attempts and errors."""
    attempts = 0
    connected = asyncio.Event()

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[object]:
        nonlocal attempts
        attempts += 1
        if attempts <= len(failures):
            raise failures[attempts - 1]
        connected.set()
        raise asyncio.CancelledError
        yield  # pragma: no cover - makes this a generator

    monkeypatch.setattr(AsyncLive, "connect", _connect)
    model = inference.GeminiRealtime(
        "google/gemini-4-live",
        conn_options=APIConnectOptions(max_retry=3, retry_interval=0.1, timeout=5),
    )
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    try:
        done = asyncio.ensure_future(connected.wait())
        await asyncio.wait({done, session._main_atask}, timeout=30, return_when="FIRST_COMPLETED")
        done.cancel()
    finally:
        with contextlib.suppress(Exception):
            await session.aclose()
    return attempts, errors


async def test_a_transient_failure_before_setup_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """LiveKit Inference closes with 1011 when no provider can serve; the next try may succeed."""
    attempts, errors = await _run_connects(
        monkeypatch, [_closed(1011, "model unavailable"), _closed(1011, "model unavailable")]
    )
    assert attempts == 3
    assert [e.recoverable for e in errors] == [True, True]


async def test_a_refusal_is_final(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts, errors = await _run_connects(monkeypatch, [_closed(1008, "quota exceeded")])
    assert attempts == 1
    assert [e.recoverable for e in errors] == [False]
    # the Vertex/Gemini API model-name hint does not apply to LiveKit Inference
    assert "Hint" not in str(errors[0].error)


async def test_a_server_error_from_genai_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """google-genai raises its own APIError, carrying the close code, for a close at setup."""
    attempts, errors = await _run_connects(
        monkeypatch, [genai_errors.APIError(1011, {"message": "model unavailable"})]
    )
    assert attempts == 2
    assert [e.recoverable for e in errors] == [True]


async def test_a_local_failure_is_final(monkeypatch: pytest.MonkeyPatch) -> None:
    """A bad tool schema or a missing credential fails the same way on every try."""
    attempts, errors = await _run_connects(monkeypatch, [ValueError("bad tool schema")])
    assert attempts == 1
    assert [e.recoverable for e in errors] == [False]


async def test_a_setup_that_never_completes_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """google-genai waits for setupComplete with no deadline; conn_options.timeout bounds it."""
    attempts = 0
    released = 0
    connected = asyncio.Event()

    @asynccontextmanager
    async def _connect(self: AsyncLive, **kwargs: object) -> AsyncIterator[object]:
        nonlocal attempts, released
        attempts += 1
        if attempts == 1:
            try:
                await asyncio.sleep(3600)  # upgraded, but setupComplete never comes
            finally:
                released += 1
        connected.set()
        raise asyncio.CancelledError
        yield  # pragma: no cover - makes this a generator

    monkeypatch.setattr(AsyncLive, "connect", _connect)
    model = inference.GeminiRealtime(
        "google/gemini-4-live",
        conn_options=APIConnectOptions(max_retry=2, retry_interval=0.1, timeout=5),
    )
    session = model.session()
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    try:
        await asyncio.wait_for(connected.wait(), 30)
    finally:
        with contextlib.suppress(Exception):
            await session.aclose()

    assert attempts == 2
    assert released == 1  # the stalled attempt was torn down before the next one
    assert [e.recoverable for e in errors] == [True]
    assert isinstance(errors[0].error, APITimeoutError)


async def test_a_callers_user_agent_joins_ours(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two user agents that differ only in case fail the websocket handshake."""
    model = inference.GeminiRealtime(
        "google/gemini-4-live",
        http_options=types.HttpOptions(
            headers={"User-Agent": "my-agent/1.0", "AUTHORIZATION": "Bearer stale", "X-Trace": "1"}
        ),
    )
    session = model.session()
    try:
        headers = session._client._api_client._http_options.headers
        assert [k for k in headers if k.lower() == "user-agent"] == ["user-agent"]
        assert headers["user-agent"].startswith("google-genai-sdk/")
        assert "LiveKit Agents/" in headers["user-agent"]
        assert headers["user-agent"].endswith("my-agent/1.0")
        assert [k for k in headers if k.lower() == "authorization"] == ["Authorization"]
        assert headers["Authorization"] != "Bearer stale"
        assert headers["X-Trace"] == "1"
    finally:
        await session.aclose()
