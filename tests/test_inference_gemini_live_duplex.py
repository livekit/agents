"""Unit tests for Gemini Live Duplex served through LiveKit Inference."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

import aiohttp
import pytest
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

from livekit import rtc
from livekit.agents import inference, llm
from livekit.agents._exceptions import APIStatusError
from livekit.agents.inference.realtime import gemini_live_duplex as inference_gemini
from livekit.agents.llm._realtime import gemini_live_duplex as engine
from livekit.agents.utils import images
from livekit.plugins.google import tools as google_tools

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]

_MODEL = "google/gemini-live-duplex-1"


@pytest.fixture(autouse=True)
def inference_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVEKIT_API_KEY", "key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "test-secret-that-is-at-least-32-bytes")
    monkeypatch.delenv("LIVEKIT_INFERENCE_URL", raising=False)
    monkeypatch.delenv("LIVEKIT_URL", raising=False)


class _FakeWS:
    """Accepts everything and answers interaction.create."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.session: inference.GeminiLiveDuplexSession | None = None

    async def send_str(self, data: str) -> None:
        event = json.loads(data)
        self.sent.append(event)
        if self.session is not None and event["event_type"] == "interaction.create":
            self.session._handle_event(
                {"event_type": "interaction.created", "interaction_id": "int_test"}
            )

    async def receive(self) -> None:
        await asyncio.Event().wait()

    async def ping(self) -> None:
        pass

    async def close(self) -> None:
        pass

    def of_type(self, event_type: str) -> list[dict[str, Any]]:
        return [e for e in self.sent if e["event_type"] == event_type]


class _FakeHTTPSession:
    def __init__(self, *, refuse: tuple[int, dict[str, str]] | None = None) -> None:
        self.connections: list[tuple[str, dict[str, str]]] = []
        self.ws = _FakeWS()
        self.refuse = refuse

    @property
    def closed(self) -> bool:
        return False

    async def ws_connect(self, url: str, *, headers: dict[str, str], autoping: bool) -> _FakeWS:
        self.connections.append((url, headers))
        if self.refuse is not None:
            status, refusal_headers = self.refuse
            request_url = URL(url)
            raise aiohttp.WSServerHandshakeError(
                aiohttp.RequestInfo(
                    url=request_url,
                    method="GET",
                    headers=CIMultiDictProxy(CIMultiDict()),
                    real_url=request_url,
                ),
                (),
                status=status,
                message="Invalid response status",
                headers=CIMultiDict(refusal_headers),
            )
        return self.ws


def _model(http_session: _FakeHTTPSession, **kwargs: Any) -> inference.GeminiLiveDuplexModel:
    return inference.GeminiLiveDuplexModel(
        _MODEL,
        http_session=http_session,  # type: ignore[arg-type]
        **kwargs,
    )


async def _start(
    model: inference.GeminiLiveDuplexModel, http_session: _FakeHTTPSession, **kwargs: Any
) -> inference.GeminiLiveDuplexSession:
    session = model.session()
    http_session.ws.session = session
    await session._update_session(instructions="Be brief.", **kwargs)
    await asyncio.sleep(0.001)
    return session


async def test_connects_to_the_interactions_endpoint_with_livekit_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokens = iter(("token-one", "token-two"))
    monkeypatch.setattr(
        inference_gemini,
        "create_access_token",
        lambda key, secret: f"{next(tokens)}:{key}:{secret}",
    )
    monkeypatch.setattr(inference_gemini, "get_inference_headers", lambda: {"X-Test": "custom"})
    http = _FakeHTTPSession()
    session = await _start(_model(http, api_key="k", api_secret="s"), http)
    await session._create_ws_conn()

    url, headers = http.connections[0]
    parsed = urlparse(url)
    assert parsed.scheme == "wss"
    assert parsed.netloc == "agent-gateway.livekit.cloud"
    assert parsed.path == "/v1/interactions/live"
    assert parse_qs(parsed.query) == {"model": [_MODEL]}
    assert [h["Authorization"] for _, h in http.connections] == [
        "Bearer token-one:k:s",
        "Bearer token-two:k:s",
    ]
    assert headers["X-Test"] == "custom"
    assert "x-goog-api-key" not in {k.lower() for k in headers}
    assert "X-LiveKit-Inference-Provider" not in headers
    await session.aclose()


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"LIVEKIT_INFERENCE_URL": "http://localhost:8080/v1"}, "ws://localhost:8080/v1"),
        (
            {"LIVEKIT_URL": "wss://project.staging.livekit.cloud"},
            "wss://agent-gateway.staging.livekit.cloud/v1",
        ),
    ],
)
async def test_url_follows_the_inference_environment(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], expected: str
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    http = _FakeHTTPSession()
    session = await _start(_model(http), http)
    url, _ = http.connections[0]
    assert url == f"{expected}/interactions/live?model=google%2Fgemini-live-duplex-1"
    await session.aclose()


async def test_explicit_base_url_and_pinned_provider() -> None:
    http = _FakeHTTPSession()
    session = await _start(_model(http, base_url="https://gw.example/v1/", provider="google"), http)
    url, headers = http.connections[0]
    assert url.startswith("wss://gw.example/v1/interactions/live?")
    assert headers["X-LiveKit-Inference-Provider"] == "google"
    await session.aclose()


async def test_create_names_the_google_model_and_is_not_stored() -> None:
    http = _FakeHTTPSession()
    model = _model(http, voice="Kore", thinking_level="low")
    assert model.model == _MODEL
    assert model.provider == "livekit"
    session = await _start(model, http)

    create = http.ws.of_type("interaction.create")[0]
    assert create["model"] == "models/gemini-live-duplex-1"
    assert create["store"] is False
    assert create["system_instruction"] == "Be brief."
    assert create["generation_config"] == {
        "speech_config": [{"voice": "Kore"}],
        "thinking_level": "low",
    }
    assert session.interaction_id == "int_test"
    await session.aclose()


async def test_hosted_tools_are_refused() -> None:
    http = _FakeHTTPSession()
    session = _model(http).session()
    with pytest.raises(llm.RealtimeError, match="hosted tools"):
        await session._update_tools([google_tools.GoogleSearch()])
    await session.aclose()


@llm.function_tool
async def get_weather(location: str) -> str:
    """Get the current weather for a city."""
    return "sunny"


@llm.function_tool
async def get_time(city: str) -> str:
    """Get the local time in a city."""
    return "noon"


async def _start_engine(
    http: _FakeHTTPSession, tools: list[llm.Tool]
) -> engine.GeminiLiveDuplexSession:
    """A session of the shared engine, which keeps the hosted tools that Inference refuses."""
    model = engine.GeminiLiveDuplexModel(
        model="gemini-live-duplex-1",
        base_url="wss://gw.example",
        api_key="key",
        http_session=http,  # type: ignore[arg-type]
    )
    session = model.session()
    http.ws.session = session  # type: ignore[assignment]
    await session._update_session(instructions="Be brief.", tools=tools)
    await asyncio.sleep(0.001)
    return session


async def test_instructions_and_hosted_tools_are_immutable_after_create() -> None:
    http = _FakeHTTPSession()
    session = await _start_engine(http, [get_weather])
    with pytest.raises(llm.RealtimeError):
        await session._update_instructions("new instructions")
    with pytest.raises(llm.RealtimeError):
        await session._update_tools([get_weather, google_tools.GoogleSearch()])
    await session._update_instructions("Be brief.")
    await session._update_tools([get_weather])
    assert http.ws.of_type("interaction.update") == []
    await session.aclose()


async def test_function_tools_change_with_a_tools_only_update() -> None:
    http = _FakeHTTPSession()
    session = await _start_engine(http, [get_weather, google_tools.GoogleSearch()])
    # a new GoogleSearch is the same hosted tool
    await session._update_tools([get_weather, get_time, google_tools.GoogleSearch()])
    await asyncio.sleep(0.001)
    (update,) = http.ws.of_type("interaction.update")
    assert set(update) == {"event_type", "tools"}
    # the shared engine gives Google Search no wire form; the plugin does
    assert [t["name"] for t in update["tools"]] == ["get_weather", "get_time"]
    assert "get_time" in session.tools.function_tools
    await session.aclose()


async def test_a_refused_handshake_keeps_the_gateway_status() -> None:
    http = _FakeHTTPSession(
        refuse=(
            429,
            {
                "X-LiveKit-Inference-Quota-Message": "out of connected minutes",
                "X-Should-Retry": "false",
            },
        )
    )
    session = _model(http).session()
    with pytest.raises(APIStatusError) as exc_info:
        await session._create_ws_conn()
    assert exc_info.value.status_code == 429
    assert "out of connected minutes" in exc_info.value.message
    assert exc_info.value.retryable is False
    await session.aclose()


class _ClosedAfterCreationWS(_FakeWS):
    """Creates the interaction, then the first connection closes with ``code``."""

    def __init__(self, code: int = 1007) -> None:
        super().__init__()
        self.connections = 0
        self.code = code

    async def receive(self) -> aiohttp.WSMessage:  # type: ignore[override]
        if self.connections > 1:
            await asyncio.Event().wait()
        await asyncio.sleep(0.05)
        return aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, self.code, "closed")


async def test_an_invalid_argument_close_after_creation_is_retried() -> None:
    http = _FakeHTTPSession()
    http.ws = fake = _ClosedAfterCreationWS()
    real_connect = http.ws_connect

    async def _connect(url: str, *, headers: dict[str, str], autoping: bool) -> _FakeWS:
        fake.connections += 1
        return await real_connect(url, headers=headers, autoping=autoping)

    http.ws_connect = _connect  # type: ignore[method-assign]
    session = await _start(_model(http), http)
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    await asyncio.sleep(5)
    assert fake.connections == 2
    assert len(fake.of_type("interaction.create")) == 2
    assert all(e.recoverable for e in errors)
    await session.aclose()


async def test_a_fatal_close_after_creation_is_not_retried() -> None:
    http = _FakeHTTPSession()
    http.ws = fake = _ClosedAfterCreationWS(code=1009)
    real_connect = http.ws_connect

    async def _connect(url: str, *, headers: dict[str, str], autoping: bool) -> _FakeWS:
        fake.connections += 1
        return await real_connect(url, headers=headers, autoping=autoping)

    http.ws_connect = _connect  # type: ignore[method-assign]
    session = await _start(_model(http), http)
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    await asyncio.sleep(5)
    assert fake.connections == 1
    assert errors and not errors[-1].recoverable
    await session.aclose()


async def test_video_frames_are_sent_as_jpeg_whatever_the_encode_format() -> None:
    http = _FakeHTTPSession()
    session = await _start(
        _model(http, image_encode_options=images.EncodeOptions(format="PNG")), http
    )
    await asyncio.sleep(1.0)
    session.push_video(rtc.VideoFrame(16, 16, rtc.VideoBufferType.RGBA, bytes(16 * 16 * 4)))
    await asyncio.sleep(0.01)
    video = http.ws.of_type("input.video.append")
    assert len(video) == 1 and video[0]["mime_type"] == "image/jpeg"
    assert base64.b64decode(video[0]["data"]).startswith(b"\xff\xd8")
    await session.aclose()


def test_model_must_be_provider_prefixed() -> None:
    with pytest.raises(ValueError, match="provider-prefixed"):
        inference.GeminiLiveDuplexModel("gemini-live-duplex-1")


def test_gpt_live_and_realtime_clients_refuse_the_model() -> None:
    with pytest.raises(ValueError, match="use inference.GeminiLiveDuplexModel"):
        inference.DuplexModel(_MODEL)
    with pytest.raises(ValueError, match="duplex model"):
        inference.RealtimeModel(_MODEL)
