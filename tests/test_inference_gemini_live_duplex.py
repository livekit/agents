"""Unit tests for Gemini Live Duplex served through LiveKit Inference."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import Any
from urllib.parse import parse_qs, urlparse

import aiohttp
import pytest
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

from livekit import rtc
from livekit.agents import APIConnectOptions, inference, llm
from livekit.agents._exceptions import APIStatusError
from livekit.agents.inference.realtime import gemini_live_duplex as inference_gemini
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
        # what the server sends; nothing unless a test puts it here
        self.incoming: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()
        self.close_code: int | None = None

    async def send_str(self, data: str) -> None:
        event = json.loads(data)
        self.sent.append(event)
        if self.session is not None and event["event_type"] == "interaction.create":
            self.session._handle_event(
                {"event_type": "interaction.created", "interaction_id": "int_test"}
            )

    async def receive(self) -> aiohttp.WSMessage:
        return await self.incoming.get()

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


async def test_usage_is_reported_as_deltas_of_each_interaction() -> None:
    http = _FakeHTTPSession()
    session = await _start(_model(http), http)
    metrics: list[Any] = []
    session.on("metrics_collected", metrics.append)

    def _usage(seconds: int, tokens: int, event_type: str = "interaction.status_update") -> None:
        usage = {
            "total_audio_seconds": seconds,
            "total_input_tokens": tokens,
            "input_tokens_by_modality": [{"modality": "text", "tokens": tokens}],
            "total_output_tokens": 10,
            "total_thought_tokens": 5,
            "total_tokens": tokens + 15,
        }
        session._handle_event({"event_type": event_type, "usage": usage})

    _usage(15, 100)
    # the same interaction acknowledged again keeps its totals
    session._handle_event({"event_type": "interaction.connected", "interaction_id": "int_test"})
    _usage(30, 100)
    _usage(30, 100)  # nothing new, nothing reported
    # a new interaction counts from zero, however it is acknowledged
    session._handle_event({"event_type": "interaction.connected", "interaction_id": "int_2"})
    _usage(15, 40, "interaction.cancelled")

    assert [(m.session_duration, m.input_tokens, m.output_tokens) for m in metrics] == [
        (15, 100, 15),
        (15, 0, 0),
        (15, 40, 15),
    ]
    assert metrics[0].input_token_details.text_tokens == 100
    assert metrics[0].total_tokens == 115
    assert [m.cancelled for m in metrics] == [False, False, True]
    await session.aclose()


async def test_usage_preserves_fractional_seconds_without_truncation() -> None:
    http = _FakeHTTPSession()
    session = await _start(_model(http), http)
    metrics: list[Any] = []
    session.on("metrics_collected", metrics.append)

    session._handle_event(
        {"event_type": "interaction.status_update", "usage": {"total_audio_seconds": 0.6}}
    )
    session._handle_event(
        {
            "event_type": "interaction.status_update",
            "usage": {"total_audio_seconds": 1.4, "total_audio_video_seconds": 0.25},
        }
    )
    session._handle_event(
        {
            "event_type": "interaction.completed",
            "usage": {"total_audio_seconds": 1.9, "total_audio_video_seconds": 0.75},
        }
    )

    assert [m.session_duration for m in metrics] == pytest.approx([0.6, 1.05, 1.0])
    assert sum(m.session_duration for m in metrics) == pytest.approx(2.65)
    await session.aclose()


async def test_usage_partial_and_regressive_snapshots_do_not_double_count() -> None:
    http = _FakeHTTPSession()
    session = await _start(_model(http), http)
    metrics: list[Any] = []
    session.on("metrics_collected", metrics.append)

    # initial full snapshot
    session._handle_event(
        {
            "event_type": "interaction.status_update",
            "usage": {
                "total_audio_seconds": 5.5,
                "total_input_tokens": 100,
                "total_output_tokens": 20,
                "total_tokens": 120,
                "total_cached_tokens": 30,
                "input_tokens_by_modality": [
                    {"modality": "text", "tokens": 60},
                    {"modality": "audio", "tokens": 40},
                ],
                "output_tokens_by_modality": [{"modality": "audio", "tokens": 20}],
            },
        }
    )
    # partial update omitting token totals, text modality, and output modalities
    session._handle_event(
        {
            "event_type": "interaction.status_update",
            "usage": {
                "total_audio_seconds": 7.0,
                "input_tokens_by_modality": [{"modality": "audio", "tokens": 55}],
            },
        }
    )
    # regressive update should be ignored without lowering high-water marks
    session._handle_event(
        {
            "event_type": "interaction.status_update",
            "usage": {
                "total_audio_seconds": 4.0,
                "total_input_tokens": 50,
                "input_tokens_by_modality": [{"modality": "text", "tokens": 10}],
            },
        }
    )
    # subsequent full update should emit only true incremental deltas
    session._handle_event(
        {
            "event_type": "interaction.completed",
            "usage": {
                "total_audio_seconds": 8.5,
                "total_input_tokens": 130,
                "total_output_tokens": 25,
                "total_tokens": 155,
                "total_cached_tokens": 45,
                "input_tokens_by_modality": [
                    {"modality": "text", "tokens": 75},
                    {"modality": "audio", "tokens": 55},
                ],
                "output_tokens_by_modality": [{"modality": "audio", "tokens": 25}],
            },
        }
    )

    assert len(metrics) == 3
    assert [m.session_duration for m in metrics] == pytest.approx([5.5, 1.5, 1.5])
    assert [m.input_tokens for m in metrics] == [100, 0, 30]
    assert [m.output_tokens for m in metrics] == [20, 0, 5]
    assert [m.total_tokens for m in metrics] == [120, 0, 35]
    assert [m.input_token_details.cached_tokens for m in metrics] == [30, 0, 15]
    assert [m.input_token_details.text_tokens for m in metrics] == [60, 0, 15]
    assert [m.input_token_details.audio_tokens for m in metrics] == [40, 15, 0]
    assert [m.output_token_details.audio_tokens for m in metrics] == [20, 0, 5]
    await session.aclose()


async def test_usage_ignores_malformed_values_and_resets_on_reconnect_without_id() -> None:
    http = _FakeHTTPSession()
    session = await _start(_model(http), http)
    metrics: list[Any] = []
    session.on("metrics_collected", metrics.append)

    session._handle_event(
        {
            "event_type": "interaction.status_update",
            "usage": {
                "total_audio_seconds": True,
                "total_audio_video_seconds": float("nan"),
                "total_input_tokens": True,
                "total_output_tokens": float("inf"),
                "input_tokens_by_modality": [
                    "invalid",
                    None,
                    {"modality": "text", "tokens": True},
                    {"modality": "audio", "tokens": 12},
                ],
            },
        }
    )
    session._handle_event(
        {"event_type": "interaction.status_update", "usage": {"total_cached_tokens": 7}}
    )

    assert len(metrics) == 2
    assert metrics[0].session_duration == 0.0
    assert metrics[0].input_tokens == 0
    assert metrics[0].output_tokens == 0
    assert metrics[0].input_token_details.text_tokens == 0
    assert metrics[0].input_token_details.audio_tokens == 12
    assert metrics[1].input_token_details.cached_tokens == 7

    # reconnect without an interaction_id still resets cumulative usage counters
    session._reconnecting = True
    session._handle_event({"event_type": "interaction.connected"})
    session._handle_event(
        {
            "event_type": "interaction.status_update",
            "usage": {
                "total_audio_seconds": 1.5,
                "input_tokens_by_modality": [{"modality": "audio", "tokens": 5}],
            },
        }
    )
    assert len(metrics) == 3
    assert metrics[2].session_duration == pytest.approx(1.5)
    assert metrics[2].input_token_details.audio_tokens == 5
    await session.aclose()


async def test_hosted_tools_are_refused() -> None:
    http = _FakeHTTPSession()
    session = _model(http).session()
    with pytest.raises(llm.RealtimeError, match="hosted tools"):
        await session._update_tools([google_tools.GoogleSearch()])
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

    async def receive(self) -> aiohttp.WSMessage:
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


async def test_the_initial_context_seeds_the_interaction(caplog: pytest.LogCaptureFixture) -> None:
    http = _FakeHTTPSession()
    session = _model(http).session()
    http.ws.session = session
    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="I'm Zorblax.")
    chat_ctx.add_message(role="assistant", content="Hi Zorblax.")
    chat_ctx.insert(llm.FunctionCall(call_id="h1", name="get_weather", arguments='{"city": "a"}'))
    chat_ctx.insert(
        llm.FunctionCallOutput(call_id="h1", name="get_weather", output="rain", is_error=False)
    )
    # a call without its result is left out
    chat_ctx.insert(llm.FunctionCall(call_id="h2", name="get_weather", arguments="{}"))
    with caplog.at_level(logging.WARNING):
        await session._update_session(instructions="hi", chat_ctx=chat_ctx)
        await asyncio.sleep(0.001)
        # after creation, text has no way in
        await session._append_items([llm.ChatMessage(role="user", content=["late"])])

    create = http.ws.of_type("interaction.create")[0]
    assert create["input_mode"] == "silent"
    assert [step["type"] for step in create["input"]] == [
        "user_input",
        "model_output",
        "function_call",
        "function_result",
    ]
    assert create["input"][2]["arguments"] == {"city": "a"}
    assert "accepts no context" in caplog.text
    await session.aclose()


async def test_a_reconnect_seeds_the_conversation_so_far() -> None:
    http = _FakeHTTPSession()
    session = await _start(_model(http), http)
    calls: list[llm.FunctionCall] = []
    session.on("function_call", calls.append)
    for event in (
        {"event_type": "output.transcript.start", "transcript_id": "m1", "source": "model"},
        {"event_type": "output.transcript.delta", "transcript_id": "m1", "text": " Nine or two?"},
        # the caller cuts in and finishes first, but spoke second
        {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
        {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": " Two."},
        {"event_type": "output.transcript.stop", "transcript_id": "u1"},
        {"event_type": "output.transcript.stop", "transcript_id": "m1"},
        {"event_type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": {}},
    ):
        session._handle_event(event)
    output = llm.FunctionCallOutput(
        call_id=calls[0].call_id, name="get_weather", output="unavailable", is_error=True
    )
    await session._append_items([output])
    assert "input" not in http.ws.of_type("interaction.create")[0]

    http.ws.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, 1011, ""))
    await asyncio.sleep(5)

    create = http.ws.of_type("interaction.create")[1]
    assert create["input_mode"] == "silent"
    assert create["input"] == [
        {"type": "model_output", "content": [{"type": "text", "text": "Nine or two?"}]},
        {"type": "user_input", "content": [{"type": "text", "text": "Two."}]},
        # a seeded call carries the framework's id, as the new interaction never issued it
        {"type": "function_call", "id": calls[0].call_id, "name": "get_weather", "arguments": {}},
        {
            "type": "function_result",
            "call_id": calls[0].call_id,
            "name": "get_weather",
            "is_error": True,
            "result": {"result": "unavailable"},
        },
    ]
    await session.aclose()


async def test_a_drained_connection_moves_on_without_an_error() -> None:
    http = _FakeHTTPSession()
    session = await _start(_model(http), http)
    errors: list[llm.RealtimeModelError] = []
    session.on("error", errors.append)
    session._handle_event({"event_type": "interaction.requires_reconnection"})
    http.ws.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, 1000, ""))
    await asyncio.sleep(0.01)
    assert len(http.ws.of_type("interaction.create")) == 2
    assert errors == []
    await session.aclose()


async def test_a_drain_after_a_stable_interaction_resets_the_retries() -> None:
    http = _FakeHTTPSession()
    session = await _start(_model(http, conn_options=APIConnectOptions(max_retry=1)), http)
    session._num_retries = 1  # earlier failures used up every retry
    status = json.dumps({"event_type": "interaction.status_update", "status": "in_progress"})
    for _ in range(4):  # a healthy interaction keeps the connection busy past the 10 s mark
        http.ws.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, status, None))
        await asyncio.sleep(3)
    session._handle_event({"event_type": "interaction.requires_reconnection"})
    http.ws.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, 1000, ""))
    await asyncio.sleep(0.01)
    # the new interaction is lost at once, and still gets its retry
    http.ws.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, 1011, ""))
    await asyncio.sleep(5)
    assert len(http.ws.of_type("interaction.create")) == 3
    await session.aclose()
