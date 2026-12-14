from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import httpx2 as httpx
import pytest

from livekit import rtc
from livekit.agents import APIError, APIStatusError, llm, utils
from livekit.agents.llm import ChatContext, decisions
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
from livekit.plugins import vlmrun
from livekit.plugins.vlmrun import llm as vlmrun_llm

pytestmark = pytest.mark.unit

_STREAM_RESPONSE = b"""data: {"id":"c1","choices":[{"delta":{"content":"ok","role":"assistant"},"finish_reason":null,"index":0}],"created":0,"model":"qwen/qwen3.5-0.8b","object":"chat.completion.chunk"}

data: {"id":"c1","choices":[{"delta":{},"finish_reason":"stop","index":0}],"created":0,"model":"qwen/qwen3.5-0.8b","object":"chat.completion.chunk"}

data: [DONE]

"""

_PIXEL = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="


class _Transport(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        self.requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_STREAM_RESPONSE,
            request=request,
        )


@pytest.fixture
def transport(monkeypatch: pytest.MonkeyPatch) -> _Transport:
    t = _Transport()

    class _Client(httpx.AsyncClient):
        def __init__(self, **kwargs: Any) -> None:
            kwargs.pop("limits", None)
            super().__init__(transport=t, **kwargs)

    monkeypatch.setattr(vlmrun_llm.httpx, "AsyncClient", _Client)
    monkeypatch.setenv("VLMRUN_API_KEY", "vlm-default")
    monkeypatch.delenv("VLMRUN_GATEWAY_BASE_URL", raising=False)
    monkeypatch.delenv("VLMRUN_GATEWAY_URL", raising=False)
    return t


async def _run(model: vlmrun.LLM, content: list[Any] | None = None) -> None:
    chat_ctx = llm.ChatContext()
    chat_ctx.add_message(role="user", content=content or ["hi"])
    try:
        stream = model.chat(chat_ctx=chat_ctx)
        try:
            async for _ in stream:
                pass
        finally:
            await stream.aclose()
    finally:
        await model.aclose()


async def test_default_route_and_headers(transport: _Transport) -> None:
    await _run(vlmrun.LLM())

    req = transport.requests[0]
    assert req.headers["authorization"] == "Bearer vlm-default"
    assert req.headers["x-vlmrun-client"].startswith("livekit-agents/")
    assert str(req.url) == "https://gateway.vlm.run/openai/chat/completions"
    assert json.loads(req.content)["model"] == "qwen/qwen3.8-27b", "default model"


async def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLMRUN_API_KEY", raising=False)
    with pytest.raises(ValueError, match="VLMRUN_API_KEY is required"):
        vlmrun.LLM()


async def test_api_key_sent_as_bearer(transport: _Transport) -> None:
    await _run(vlmrun.LLM(model="qwen/qwen3.5-0.8b", api_key="vlm-test"))

    req = transport.requests[0]
    assert req.headers["authorization"] == "Bearer vlm-test"
    assert req.headers["x-vlmrun-client"].startswith("livekit-agents/")


async def test_api_key_from_env(transport: _Transport, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLMRUN_API_KEY", "vlm-env")
    await _run(vlmrun.LLM(model="qwen/qwen3.5-0.8b"))

    assert transport.requests[0].headers["authorization"] == "Bearer vlm-env"


async def test_base_url_override(transport: _Transport, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLMRUN_GATEWAY_BASE_URL", "https://gw.example.com/")
    await _run(vlmrun.LLM(model="qwen/qwen3.5-0.8b"))
    assert str(transport.requests[0].url) == "https://gw.example.com/openai/chat/completions"

    await _run(vlmrun.LLM(model="qwen/qwen3.5-0.8b", base_url="https://other.example.com"))
    assert str(transport.requests[1].url) == "https://other.example.com/openai/chat/completions"


async def test_unset_sampling_params_not_sent(transport: _Transport) -> None:
    await _run(vlmrun.LLM(model="google/diffusiongemma-26b-a4b-it"))

    body = json.loads(transport.requests[0].content)
    for field in ("temperature", "top_p", "seed", "tool_choice", "parallel_tool_calls"):
        assert field not in body
    assert body["model"] == "google/diffusiongemma-26b-a4b-it"


async def test_set_sampling_params_sent(transport: _Transport) -> None:
    await _run(vlmrun.LLM(model="qwen/qwen3.8-27b", temperature=0.2, top_p=0.9))

    body = json.loads(transport.requests[0].content)
    assert body["temperature"] == 0.2
    assert body["top_p"] == 0.9


def test_unsupported_sampling_param_rejected() -> None:
    with pytest.raises(ValueError, match="temperature"):
        vlmrun.LLM(model="google/diffusiongemma-26b-a4b-it", temperature=0.5)


async def test_image_sent_as_image_url_part(transport: _Transport) -> None:
    await _run(
        vlmrun.LLM(model="qwen/qwen3.5-0.8b"),
        content=["What is this?", llm.ImageContent(image=_PIXEL)],
    )

    body = json.loads(transport.requests[0].content)
    parts = body["messages"][-1]["content"]
    image_parts = [p for p in parts if p["type"] == "image_url"]
    assert image_parts and image_parts[0]["image_url"]["url"].startswith("data:image/")


def test_provider_and_model() -> None:
    model = vlmrun.LLM(model="qwen/qwen3.5-0.8b", api_key="vlm-test")
    assert model.model == "qwen/qwen3.5-0.8b"
    assert model.provider == "gateway.vlm.run"


async def _messages_sent(transport: _Transport, chat_ctx: llm.ChatContext) -> list[dict[str, Any]]:
    model = vlmrun.LLM(model="qwen/qwen3.5-0.8b")
    try:
        async with model.chat(chat_ctx=chat_ctx) as stream:
            async for _ in stream:
                pass
    finally:
        await model.aclose()
    return json.loads(transport.requests[-1].content)["messages"]


async def test_instructions_only_request_gets_placeholder_user_message(
    transport: _Transport,
) -> None:
    chat_ctx = llm.ChatContext()
    chat_ctx.add_message(role="system", content="Greet the user.")
    messages = await _messages_sent(transport, chat_ctx)
    assert messages[-1] == {"role": "user", "content": "(empty)"}
    assert len(chat_ctx.items) == 1, "the caller's context is not modified"


async def test_placeholder_user_message_goes_first_not_after_the_greeting(
    transport: _Transport,
) -> None:
    chat_ctx = llm.ChatContext()
    chat_ctx.add_message(role="system", content="Be terse.")
    chat_ctx.add_message(role="assistant", content="Hello! How can I help?")
    messages = await _messages_sent(transport, chat_ctx)
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    assert messages[1]["content"] == "(empty)"

    chat_ctx = llm.ChatContext()
    chat_ctx.add_message(role="assistant", content="Hello! How can I help?")
    messages = await _messages_sent(transport, chat_ctx)
    assert [m["role"] for m in messages] == ["user", "assistant"], "no system message to follow"


async def test_existing_user_message_is_left_alone(transport: _Transport) -> None:
    chat_ctx = llm.ChatContext()
    chat_ctx.add_message(role="system", content="Be terse.")
    chat_ctx.add_message(role="user", content="hi")
    messages = await _messages_sent(transport, chat_ctx)
    assert [m["role"] for m in messages] == ["system", "user"]


async def test_later_instructions_keep_their_place(transport: _Transport) -> None:
    chat_ctx = llm.ChatContext()
    chat_ctx.add_message(role="system", content="You can see the camera.")
    chat_ctx.add_message(role="user", content="hi")
    chat_ctx.add_message(role="assistant", content="hello")
    chat_ctx.add_message(role="system", content="Offer to describe the view.")
    messages = await _messages_sent(transport, chat_ctx)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[0]["content"] == "You can see the camera.", "only the preamble is system"
    assert "Offer to describe the view." in messages[-1]["content"], "comes after the history"


async def test_base_url_with_sdk_v1_suffix(transport: _Transport, monkeypatch) -> None:
    monkeypatch.setenv("VLMRUN_GATEWAY_BASE_URL", "https://gw.internal/v1")
    await _run(vlmrun.LLM(model="qwen/qwen3.5-0.8b"))
    assert str(transport.requests[0].url) == "https://gw.internal/openai/chat/completions"


async def test_sdk_gateway_url_env(transport: _Transport, monkeypatch) -> None:
    monkeypatch.setenv("VLMRUN_GATEWAY_URL", "https://sdk.example.com/v1")
    await _run(vlmrun.LLM(model="qwen/qwen3.5-0.8b"))
    assert str(transport.requests[0].url) == "https://sdk.example.com/openai/chat/completions"

    monkeypatch.setenv("VLMRUN_GATEWAY_BASE_URL", "https://base.example.com")
    await _run(vlmrun.LLM(model="qwen/qwen3.5-0.8b"))
    assert str(transport.requests[1].url) == "https://base.example.com/openai/chat/completions", (
        "VLMRUN_GATEWAY_BASE_URL wins when both are set"
    )


async def _request_timeout(transport: _Transport, **chat_kwargs: Any) -> dict[str, Any]:
    chat_ctx = llm.ChatContext()
    chat_ctx.add_message(role="user", content="hi")
    model = vlmrun.LLM(model="qwen/qwen3.8-27b")
    try:
        async with model.chat(chat_ctx=chat_ctx, **chat_kwargs) as stream:
            async for _ in stream:
                pass
    finally:
        await model.aclose()
    return transport.requests[-1].extensions["timeout"]


async def test_default_request_timeout_outlasts_gateway_first_token_deadline(
    transport: _Transport,
) -> None:
    assert (await _request_timeout(transport))["read"] > 60, (
        "qwen/qwen3.8-27b may take up to 60 s to its first token"
    )
    session_default = await _request_timeout(transport, conn_options=DEFAULT_API_CONNECT_OPTIONS)
    assert session_default["read"] > 60, "an AgentSession passes the framework default"


async def test_explicit_conn_options_timeout_is_kept(transport: _Transport) -> None:
    timeout = await _request_timeout(transport, conn_options=APIConnectOptions(timeout=10.0))
    assert timeout["read"] == 10.0


async def test_base_url_with_openai_suffix(transport: _Transport) -> None:
    await _run(vlmrun.LLM(model="qwen/qwen3.5-0.8b", base_url="https://gateway.vlm.run/openai"))
    assert str(transport.requests[0].url) == "https://gateway.vlm.run/openai/chat/completions"


URL = "https://gateway.vlm.run/typesafe/v1/systemone"

QUESTIONS = {
    "human": decisions.Probability("The caller wants a human."),
    "intent": decisions.Choice("Intent?", options={"booking": "Reservation", "other": "Other"}),
    "frustration": decisions.Score("Frustration?", levels=["Calm", "Annoyed", "Angry"]),
}


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLMRUN_API_KEY", raising=False)
    monkeypatch.delenv("VLMRUN_GATEWAY_BASE_URL", raising=False)
    monkeypatch.delenv("VLMRUN_GATEWAY_URL", raising=False)


def response_body() -> dict[str, Any]:
    return {
        "id": "sysone-1",
        "model": "qwen/qwen3.8-27b",
        "answers": {
            "human": {"type": "noul", "noul": 0.9},
            "intent": {
                "type": "choice",
                "choice": "booking",
                "probabilities": {"booking": 0.8, "other": 0.2},
                "confidence": 0.5,
            },
            "frustration": {
                "type": "score",
                "score": 1.4,
                "probabilities": {"0": 0.1, "1": 0.4, "2": 0.5},
                "legend": {"0": "Calm", "1": "Annoyed", "2": "Angry"},
                "confidence": 0.1,
            },
        },
        "usage": {"input_tokens": 50, "output_tokens": 5, "reads": 1, "cost": 0.001},
    }


def model_for(
    body: Any, status: int = 200, **kwargs: Any
) -> tuple[vlmrun.DecisionModel, MagicMock]:
    response = MagicMock()
    response.__aenter__ = AsyncMock(return_value=response)
    response.__aexit__ = AsyncMock(return_value=False)
    response.status = status
    response.headers = {"x-request-id": "request-1"}
    response.json = AsyncMock(return_value=body)
    response.text = AsyncMock(return_value=json.dumps(body))
    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.post.return_value = response
    kwargs.setdefault("api_key", "vlm-test")
    return vlmrun.DecisionModel(http_session=http_session, **kwargs), http_session


async def test_batch_is_sent_to_system_one_with_a_bearer_key() -> None:
    model, http = model_for(response_body())
    context = ChatContext.empty()
    context.add_message(role="user", content="Please book a table.")

    await model.evaluate(input=context, decisions=QUESTIONS)

    http.post.assert_called_once()
    assert http.post.call_args.args[0] == URL
    headers = http.post.call_args.kwargs["headers"]
    assert headers["Authorization"] == "Bearer vlm-test"
    assert headers["X-VLMRun-Client"].startswith("livekit-agents/")
    payload = http.post.call_args.kwargs["json"]
    assert payload["model"] == "qwen/qwen3.8-27b", "default model"
    assert payload["state"] == "user: Please book a table."
    assert payload["questions"]["human"]["type"] == "noul"
    assert payload["questions"]["intent"]["criteria"] == QUESTIONS["intent"].options
    assert payload["questions"]["frustration"]["criteria"] == QUESTIONS["frustration"].levels


async def test_extra_headers_go_out_below_the_client_headers() -> None:
    model, http = model_for(response_body())
    await model.evaluate(
        input="", decisions=QUESTIONS, extra_headers={"X-Feature": "test", "Authorization": "x"}
    )
    headers = http.post.call_args.kwargs["headers"]
    assert (headers["X-Feature"], headers["Authorization"]) == ("test", "Bearer vlm-test")
    assert "X-Feature" not in model._headers


def test_missing_api_key_fails_at_construction() -> None:
    with pytest.raises(ValueError, match="VLMRUN_API_KEY is required"):
        vlmrun.DecisionModel()


async def _decision_timeout(**evaluate_kwargs: Any) -> float:
    model, http_session = model_for(response_body())
    await model.evaluate(input="hi", decisions=QUESTIONS, **evaluate_kwargs)
    return http_session.post.call_args.kwargs["timeout"].total


async def test_decision_timeout_outlasts_the_gateway_deadline() -> None:
    assert await _decision_timeout() > 60
    assert await _decision_timeout(conn_options=DEFAULT_API_CONNECT_OPTIONS) > 60
    assert await _decision_timeout(conn_options=APIConnectOptions(timeout=10.0)) == 10.0


def test_ipv6_provider_keeps_its_brackets() -> None:
    model = vlmrun.DecisionModel(api_key="vlm-test", base_url="http://[::1]:8080")
    assert model.provider == "[::1]:8080"


def test_key_and_gateway_url_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLMRUN_API_KEY", "vlm-env")
    monkeypatch.setenv("VLMRUN_GATEWAY_BASE_URL", "https://user:secret@gw.example.com/v1")
    model = vlmrun.DecisionModel(model="qwen/qwen3.5-0.8b")
    assert (model.model, model.provider) == ("qwen/qwen3.5-0.8b", "gw.example.com")
    assert model._url == "https://user:secret@gw.example.com/typesafe/v1/systemone"
    assert model._headers["Authorization"] == "Bearer vlm-env"


async def test_every_kind_is_decoded_with_distributions_and_usage() -> None:
    model, _ = model_for(response_body())
    metrics = []
    model.on("metrics_collected", metrics.append)

    response = await model.evaluate(input="", decisions=QUESTIONS)

    assert response.results["human"].value == 0.9
    assert response.results["intent"].value == "booking"
    score = response.results["frustration"]
    assert (score.value, score.probabilities) == (1.4, {0: 0.1, 1: 0.4, 2: 0.5})
    assert score.levels == ["Calm", "Annoyed", "Angry"]
    assert response.errors == {}
    assert (response.model, response.provider) == ("qwen/qwen3.8-27b", "gateway.vlm.run")
    assert response.request_id == "sysone-1"
    assert (response.input_tokens, response.output_tokens) == (50, 5)
    assert metrics[0].input_tokens == 50


async def test_invalid_answer_is_reported_without_dropping_the_batch() -> None:
    body = response_body()
    body["answers"]["intent"]["choice"] = "invented"
    model, _ = model_for(body)

    response = await model.evaluate(input="", decisions=QUESTIONS)

    assert set(response.errors) == {"intent"}
    assert set(response.results) == {"human", "frustration"}


async def test_auth_errors_are_not_retried() -> None:
    model, http = model_for({"detail": "Invalid API key"}, status=401)
    with pytest.raises(APIStatusError) as error:
        await model.evaluate(
            input="",
            decisions=QUESTIONS,
            conn_options=APIConnectOptions(max_retry=2, retry_interval=0),
        )
    assert error.value.status_code == 401
    assert error.value.request_id == "request-1"
    assert "Invalid API key" in str(error.value.body)
    http.post.assert_called_once()


async def test_rate_limits_obey_connection_options() -> None:
    model, http = model_for({}, status=429)
    with pytest.raises(APIStatusError):
        await model.evaluate(
            input="",
            decisions=QUESTIONS,
            conn_options=APIConnectOptions(max_retry=1, retry_interval=0),
        )
    assert http.post.call_count == 2


async def test_non_json_success_response_is_not_retried() -> None:
    model, http = model_for({})
    http.post.return_value.json = AsyncMock(
        side_effect=aiohttp.ContentTypeError(MagicMock(), (), message="text/html")
    )
    with pytest.raises(APIError) as error:
        await model.evaluate(
            input="",
            decisions=QUESTIONS,
            conn_options=APIConnectOptions(max_retry=2, retry_interval=0),
        )
    assert not error.value.retryable
    http.post.assert_called_once()


async def test_default_session_comes_from_the_http_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, http = model_for(response_body())
    monkeypatch.setattr(utils.http_context, "http_session", lambda: http)
    model = vlmrun.DecisionModel(api_key="vlm-test")

    response = await model.evaluate(input="", decisions=QUESTIONS)

    assert set(response.results) == set(QUESTIONS)
    http.post.assert_called_once()


def test_deprecated_llm_names_its_replacement(caplog: pytest.LogCaptureFixture) -> None:
    vlmrun.LLM(api_key="vlm-test")
    assert "openai.LLM.with_vlmrun()" in caplog.text


_CREATED = {
    "type": "session.created",
    "session_id": "s1",
    "model": "google/gemma4-e2b-it",
    "max_frame_bytes": 2097152,
    "audio": {"sample_rate": 16000, "format": "pcm16"},
}


class _FakeWS:
    def __init__(self, *events: dict[str, Any]) -> None:
        self.inbox: asyncio.Queue[Any] = asyncio.Queue()
        self.sent: list[Any] = []
        self.close_code: int | None = None
        self.closed = False
        for event in events:
            self.push(event)

    def push(self, event: dict[str, Any]) -> None:
        self.inbox.put_nowait(SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps(event)))

    def push_error(self, close: int | None, **event: Any) -> None:
        self.push({"type": "error", **event})
        if close is not None:
            self.push_close(close, str(event.get("message", "")))

    def push_drop(self) -> None:
        # a cut connection: no close frame, so aiohttp reports 1006
        self.close_code = 1006
        self.inbox.put_nowait(SimpleNamespace(type=aiohttp.WSMsgType.CLOSED, data=None, extra=None))

    def push_close(self, code: int, reason: str = "") -> None:
        self.close_code = code
        self.inbox.put_nowait(
            SimpleNamespace(type=aiohttp.WSMsgType.CLOSE, data=code, extra=reason)
        )
        self.inbox.put_nowait(SimpleNamespace(type=aiohttp.WSMsgType.CLOSED, data=None, extra=None))

    async def send_str(self, data: str) -> None:
        self.sent.append(json.loads(data))

    async def send_bytes(self, data: bytes) -> None:
        self.sent.append(data)

    async def receive(self, timeout: float | None = None) -> Any:
        return await self.inbox.get()

    async def close(self) -> None:
        self.closed = True


def _realtime(*sockets: _FakeWS, **kwargs: Any) -> tuple[vlmrun.RealtimeSession, MagicMock]:
    http_session = MagicMock(spec=aiohttp.ClientSession)
    if len(sockets) == 1:
        http_session.ws_connect = AsyncMock(return_value=sockets[0])
    else:
        http_session.ws_connect = AsyncMock(side_effect=list(sockets))
    kwargs.setdefault("api_key", "vlm-test")
    model = vlmrun.RealtimeModel(http_session=http_session, **kwargs)
    return model.session(), http_session


async def _until(check: Any) -> None:
    for _ in range(200):
        if check():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition not reached")


def _frame() -> rtc.VideoFrame:
    return rtc.VideoFrame(4, 4, rtc.VideoBufferType.RGBA, b"\x80" * 64)


async def test_realtime_opens_live_preview_with_audio_and_a_bearer_key() -> None:
    ws = _FakeWS(_CREATED)
    sess, http = _realtime(ws)
    await sess.update_instructions("Describe the camera.")
    try:
        await _until(lambda: ws.sent)
        url = http.ws_connect.call_args.args[0]
        assert url == "wss://gateway.vlm.run/v1/ws"
        assert http.ws_connect.call_args.kwargs["headers"]["Authorization"] == "Bearer vlm-test"
        create = ws.sent[0]
        assert (create["type"], create["version"]) == ("session.create", "v1alpha")
        assert create["model"] == "vlm-run/live-preview", "default model"
        assert create["audio"] == {"sample_rate": 16000, "context_s": 15.0}
        assert sess.realtime_model.capabilities.user_transcription
        assert not sess.realtime_model.capabilities.audio_output, "replies are text, for a TTS"
    finally:
        await sess.aclose()


async def test_realtime_gemma_model_id_hears_audio() -> None:
    # vlm-run/live-preview is an alias of google/gemma4-e2b-it on GET /openai/models
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws, model="google/gemma4-e2b-it")
    try:
        await _until(lambda: sess._connected.is_set())
        assert ws.sent[0]["audio"] == {"sample_rate": 16000, "context_s": 15.0}
        assert sess.realtime_model.capabilities.user_transcription
        sess.push_audio(rtc.AudioFrame(b"\x01\x00" * 1600, 16000, 1, 1600))
        await _until(lambda: len(ws.sent) == 2)
        assert ws.sent[1]["type"] == "input_audio_buffer.append"
    finally:
        await sess.aclose()


async def test_realtime_frames_only_model_reopens_without_audio() -> None:
    refused = _FakeWS()
    refused.push_error(
        1008,
        error_type="invalid_request_error",
        message="geopavlakos/hamer reads frames only: it takes no input or audio",
    )
    opened = _FakeWS({**_CREATED, "audio": None})
    sess, http = _realtime(refused, opened, model="geopavlakos/hamer")
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await _until(lambda: sess._connected.is_set())
        assert "audio" in refused.sent[0] and "audio" not in opened.sent[0]
        assert not errors, "falling back to frames is not an error"
        assert not sess.realtime_model.capabilities.user_transcription
        assert not sess.realtime_model.capabilities.mutable_instructions
        sess.push_audio(rtc.AudioFrame(b"\x01\x00" * 1600, 16000, 1, 1600))
        await asyncio.sleep(0)
        assert len(opened.sent) == 1, "no audio goes to a model that reads frames only"
    finally:
        await sess.aclose()


async def test_realtime_session_created_without_audio_turns_off_transcription() -> None:
    ws = _FakeWS({**_CREATED, "audio": None})
    sess, _ = _realtime(ws, model="some/frames-model")
    try:
        await _until(lambda: sess._connected.is_set())
        assert not sess.realtime_model.capabilities.user_transcription
    finally:
        await sess.aclose()


async def test_realtime_bad_request_refused_again_without_audio_is_fatal() -> None:
    sockets = [_FakeWS(), _FakeWS()]
    for ws in sockets:
        ws.push_error(1008, error_type="invalid_request_error", message="unknown field")
    sess, http = _realtime(*sockets)
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await _until(lambda: errors)
        assert http.ws_connect.call_count == 2
        assert not errors[0].recoverable and "unknown field" in str(errors[0].error)
        assert sess.realtime_model.capabilities.user_transcription, (
            "a refusal without audio too does not mark the model frames-only"
        )
    finally:
        await sess.aclose()


async def test_realtime_reply_sends_the_latest_frame_and_streams_its_text() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    await sess.update_instructions("Describe the camera.")
    sess.push_video(_frame())
    try:
        event = await sess.generate_reply(instructions="Name the animal.")
        assert ws.sent[1] == {"type": "session.update", "prompt": "Name the animal."}
        assert isinstance(ws.sent[2], bytes) and ws.sent[2][:2] == b"\xff\xd8", "one JPEG"
        ws.push(
            {
                "type": "realtime.delta.v1alpha",
                "item_id": 1,
                "frame_id": 0,
                "content": {"object": "img.transcribe.text", "text": "A cat."},
            }
        )
        texts = [
            "".join([t async for t in message.text_stream])
            async for message in event.message_stream
        ]
        assert texts == ["A cat."]
        assert sess.chat_ctx.items[-1].text_content == "A cat."

        await sess.generate_reply()
        assert ws.sent[3] == {"type": "session.update", "prompt": "Describe the camera."}, (
            "the agent's instructions are restored after a one-off reply"
        )
    finally:
        await sess.aclose()


async def test_realtime_reply_without_video_fails() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    try:
        with pytest.raises(llm.RealtimeError, match="video"):
            await sess.generate_reply()
    finally:
        await sess.aclose()


async def test_realtime_second_reply_waits_for_the_first_read() -> None:
    # the gateway drops a frame sent while its one read slot is taken (reason `busy`)
    ws = _FakeWS({**_CREATED, "max_inflight": 1, "max_fps": 10.0})
    sess, _ = _realtime(ws)
    sess.push_video(_frame())
    try:
        first = sess.generate_reply()
        second = sess.generate_reply(instructions="Say hi.")
        event1 = await first
        await asyncio.sleep(0.05)
        frames = [m for m in ws.sent if isinstance(m, bytes)]
        assert len(frames) == 1, "the second frame waits while the first read is out"
        assert not second.done()
        ws.push(
            {
                "type": "realtime.delta.v1alpha",
                "item_id": 1,
                "frame_id": 0,
                "content": {"object": "img.transcribe.text", "text": "first"},
            }
        )
        event2 = await asyncio.wait_for(second, 2)
        assert len([m for m in ws.sent if isinstance(m, bytes)]) == 2
        ws.push(
            {
                "type": "realtime.delta.v1alpha",
                "item_id": 2,
                "frame_id": 1,
                "content": {"object": "img.transcribe.text", "text": "hi"},
            }
        )
        texts = []
        for event in (event1, event2):
            async for message in event.message_stream:
                texts.append("".join([t async for t in message.text_stream]))
        assert texts == ["first", "hi"]
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_reply_times_out_when_the_session_does_not_open() -> None:
    never = asyncio.Event()

    async def hang(*args: Any, **kwargs: Any) -> Any:
        await never.wait()

    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(side_effect=hang)
    sess = vlmrun.RealtimeModel(api_key="vlm-test", http_session=http_session).session()
    sess.push_video(_frame())
    loop = asyncio.get_running_loop()
    started = loop.time()
    try:
        with pytest.raises(llm.RealtimeError, match="timed out after 10 s"):
            await sess.generate_reply()
        assert loop.time() - started == pytest.approx(10.0, abs=0.5)
    finally:
        await sess.aclose()


async def test_realtime_aclose_fails_a_pending_reply() -> None:
    never = asyncio.Event()

    async def hang(*args: Any, **kwargs: Any) -> Any:
        await never.wait()

    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(side_effect=hang)
    sess = vlmrun.RealtimeModel(api_key="vlm-test", http_session=http_session).session()
    sess.push_video(_frame())
    fut = sess.generate_reply()
    await asyncio.sleep(0)
    await sess.aclose()
    assert fut.done()
    with pytest.raises(llm.RealtimeError, match="closed"):
        fut.result()


async def test_realtime_unexpected_reply_failure_fails_the_future(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from livekit.plugins.vlmrun.realtime import realtime_model

    def broken(*args: Any, **kwargs: Any) -> bytes:
        raise ValueError("encoder broke")

    monkeypatch.setattr(realtime_model.images, "encode", broken)
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    sess.push_video(_frame())
    try:
        with pytest.raises(llm.RealtimeError, match="encoder broke"):
            await asyncio.wait_for(sess.generate_reply(), 1)
    finally:
        await sess.aclose()


async def test_realtime_dropped_frame_ends_the_reply_and_reports_an_error() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    sess.push_video(_frame())
    try:
        event = await sess.generate_reply()
        ws.push({"type": "frame.dropped", "frame": 1, "inflight": 1, "reason": "busy"})
        texts = [
            "".join([t async for t in message.text_stream])
            async for message in event.message_stream
        ]
        assert texts == [""]
        assert errors and errors[0].recoverable
    finally:
        await sess.aclose()


async def test_realtime_speech_pieces_become_interim_then_final_transcripts() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    transcripts: list[llm.InputTranscriptionCompleted] = []
    sess.on("input_audio_transcription_completed", transcripts.append)

    def piece(text: str, **extra: Any) -> dict[str, Any]:
        return {
            "type": "realtime.delta.v1alpha",
            "item_id": 3,
            "content": {
                "object": "aud.transcribe.segments",
                "items": [{"segment_id": 1, "start_ts": 0.5, "text": text, **extra}],
            },
        }

    ws.push(piece(" What is"))
    ws.push(piece(" the weather", end_ts=1.9))
    try:
        await _until(lambda: len(transcripts) == 2)
        assert [(t.transcript, t.is_final) for t in transcripts] == [
            ("What is", False),
            ("What is the weather", True),
        ]
        assert transcripts[0].item_id == transcripts[1].item_id
    finally:
        await sess.aclose()


async def test_realtime_audio_is_sent_as_16khz_pcm16() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    try:
        await _until(lambda: sess._connected.is_set())
        sess.push_audio(rtc.AudioFrame(b"\x01\x00" * 1600, 16000, 1, 1600))
        await _until(lambda: len(ws.sent) == 2)
        event = ws.sent[1]
        assert event["type"] == "input_audio_buffer.append"
        assert len(base64.b64decode(event["audio"])) == 3200, "100 ms of 16 kHz PCM16"
    finally:
        await sess.aclose()


async def test_realtime_refusal_at_open_is_not_recoverable() -> None:
    ws = _FakeWS()
    ws.push_error(1008, error_type="authentication_error", message="needs a key")
    sess, _ = _realtime(ws)
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await _until(lambda: errors)
        assert not errors[0].recoverable
        assert "needs a key" in str(errors[0].error)
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_reopens_after_the_gateway_ends_the_session() -> None:
    first, second = _FakeWS(_CREATED), _FakeWS(_CREATED)
    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(side_effect=[first, second])
    sess = vlmrun.RealtimeModel(api_key="vlm-test", http_session=http_session).session()
    reconnected: list[Any] = []
    sess.on("session_reconnected", reconnected.append)
    try:
        await _until(lambda: sess._connected.is_set())
        first.push_close(1000, "expired")
        await asyncio.sleep(2)
        assert reconnected, "a new session opens after close 1000 'expired'"
        assert http_session.ws_connect.call_count == 2
    finally:
        await sess.aclose()


async def test_realtime_reply_fails_at_once_when_the_session_was_refused() -> None:
    ws = _FakeWS()
    ws.push_error(1008, error_type="billing_error", message="out of credit")
    sess, _ = _realtime(ws)
    sess.push_video(_frame())
    try:
        with pytest.raises(llm.RealtimeError, match="not open"):
            await asyncio.wait_for(sess.generate_reply(), 1)
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    "close",
    [None, 1001, 1011, 1012, 1013],
    ids=["dropped-1006", "1001", "1011", "1012", "1013"],
)
async def test_realtime_unexpected_close_reconnects(close: int | None) -> None:
    first, second = _FakeWS(_CREATED), _FakeWS(_CREATED)
    sess, http = _realtime(first, second)
    errors: list[llm.RealtimeModelError] = []
    reconnected: list[Any] = []
    sess.on("error", errors.append)
    sess.on("session_reconnected", reconnected.append)
    try:
        await _until(lambda: sess._connected.is_set())
        if close is None:
            first.push_drop()
        else:
            first.push_close(close, "going away")
        await asyncio.sleep(3)
        assert http.ws_connect.call_count == 2
        assert sess._connected.is_set() and not sess._main_atask.done()
        assert reconnected, "session_reconnected after the retry"
        assert errors and all(e.recoverable for e in errors)
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize(("close", "reason"), [(1008, "bad secret"), (1000, "spent")])
async def test_realtime_refusal_close_ends_the_session(close: int, reason: str) -> None:
    ws = _FakeWS(_CREATED)
    sess, http = _realtime(ws)
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await _until(lambda: sess._connected.is_set())
        ws.push_close(close, reason)
        await asyncio.sleep(3)
        assert http.ws_connect.call_count == 1
        assert sess._main_atask.done()
        assert [e.recoverable for e in errors] == [False]
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_retries_stop_after_max_retry() -> None:
    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(side_effect=aiohttp.ClientConnectionError("refused"))
    model = vlmrun.RealtimeModel(
        api_key="vlm-test",
        http_session=http_session,
        conn_options=APIConnectOptions(max_retry=2, retry_interval=1.0),
    )
    sess = model.session()
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await asyncio.sleep(10)
        assert http_session.ws_connect.call_count == 3, "one try and two retries"
        assert [e.recoverable for e in errors] == [True, True, False]
        assert sess._main_atask.done()
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_sessions_all_open_is_retried_and_reconnects() -> None:
    busy, opened = _FakeWS(), _FakeWS(_CREATED)
    busy.push_error(1013, error_type="rate_limit_error", message="sessions are all open")
    sess, http = _realtime(busy, opened)
    errors: list[llm.RealtimeModelError] = []
    reconnected: list[Any] = []
    sess.on("error", errors.append)
    sess.on("session_reconnected", reconnected.append)
    try:
        await asyncio.sleep(3)
        assert http.ws_connect.call_count == 2
        assert sess._connected.is_set()
        assert [e.recoverable for e in errors] == [True]
        assert reconnected, "session_reconnected after a try-later retry"
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_capacity_error_waits_retry_after() -> None:
    full, opened = _FakeWS(), _FakeWS(_CREATED)
    full.push_error(1013, error_type="capacity_error", message="line is full", retry_after=20)
    sess, http = _realtime(full, opened)
    try:
        await asyncio.sleep(19)
        assert http.ws_connect.call_count == 1, "waits the 20 s retry_after"
        await asyncio.sleep(2)
        assert http.ws_connect.call_count == 2 and sess._connected.is_set()
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_daily_cap_is_a_refusal() -> None:
    ws = _FakeWS()
    ws.push_error(
        1008, error_type="rate_limit_error", message="daily sessions spent", retry_after=36000
    )
    sess, http = _realtime(ws)
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await asyncio.sleep(3)
        assert http.ws_connect.call_count == 1
        assert [e.recoverable for e in errors] == [False]
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_idle_close_reopens_only_on_the_next_audio() -> None:
    first, second = _FakeWS(_CREATED), _FakeWS(_CREATED)
    sess, http = _realtime(first, second)
    reconnected: list[Any] = []
    sess.on("session_reconnected", reconnected.append)
    try:
        await _until(lambda: sess._connected.is_set())
        first.push_close(1000, "idle")
        await asyncio.sleep(300)
        assert http.ws_connect.call_count == 1, "no session is billed while nothing is sent"
        sess.push_video(_frame())
        await asyncio.sleep(1)
        assert http.ws_connect.call_count == 1, "a camera frame alone does not reopen it"
        sess.push_audio(rtc.AudioFrame(b"\x01\x00" * 1600, 16000, 1, 1600))
        await asyncio.sleep(1)
        assert http.ws_connect.call_count == 2 and sess._connected.is_set()
        assert reconnected
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_idle_close_reopens_for_a_reply() -> None:
    first, second = _FakeWS(_CREATED), _FakeWS(_CREATED)
    sess, http = _realtime(first, second)
    sess.push_video(_frame())
    try:
        await _until(lambda: sess._connected.is_set())
        first.push_close(1000, "idle")
        await asyncio.sleep(60)
        assert http.ws_connect.call_count == 1
        await sess.generate_reply()
        assert http.ws_connect.call_count == 2
        assert any(isinstance(m, bytes) for m in second.sent), "the frame goes on the new session"
    finally:
        await sess.aclose()
