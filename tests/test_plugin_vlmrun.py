from __future__ import annotations

import asyncio
import base64
import json
import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import httpx2 as httpx
import pytest
import yarl
from multidict import CIMultiDict, CIMultiDictProxy

from livekit import rtc
from livekit.agents import APIError, APIStatusError, llm, utils
from livekit.agents.llm import ChatContext, decisions
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
from livekit.plugins import vlmrun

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
    from livekit.plugins.openai import llm as openai_llm

    t = _Transport()

    class _Client(httpx.AsyncClient):
        def __init__(self, **kwargs: Any) -> None:
            kwargs.pop("limits", None)
            super().__init__(transport=t, **kwargs)

    monkeypatch.setattr(openai_llm.httpx, "AsyncClient", _Client)
    monkeypatch.setenv("VLMRUN_API_KEY", "vlm-default")
    monkeypatch.delenv("VLMRUN_GATEWAY_BASE_URL", raising=False)
    monkeypatch.delenv("VLMRUN_GATEWAY_URL", raising=False)
    return t


async def _run(model: vlmrun.LLM) -> None:
    chat_ctx = llm.ChatContext()
    chat_ctx.add_message(role="user", content=["hi"])
    try:
        async with model.chat(chat_ctx=chat_ctx) as stream:
            async for _ in stream:
                pass
    finally:
        await model.aclose()


# The deprecated vlmrun.LLM is openai.LLM.with_vlmrun() with its old defaults;
# test_plugin_openai.py covers the shared request shaping, timeout and sampling checks.
async def test_deprecated_llm_is_with_vlmrun_with_its_old_defaults(
    transport: _Transport, caplog: pytest.LogCaptureFixture
) -> None:
    from livekit.plugins.openai.llm import _VLMRunLLM

    model = vlmrun.LLM(max_retries=3)
    assert isinstance(model, _VLMRunLLM)
    assert model._client.max_retries == 3
    assert "openai.LLM.with_vlmrun()" in caplog.text
    await _run(model)
    req = transport.requests[0]
    assert req.headers["authorization"] == "Bearer vlm-default"
    assert req.headers["x-vlmrun-client"].startswith("livekit-agents/")
    assert str(req.url) == "https://gateway.vlm.run/openai/chat/completions"
    assert json.loads(req.content)["model"] == "qwen/qwen3.8-27b", "its default is unchanged"


def test_deprecated_llm_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLMRUN_API_KEY", raising=False)
    with pytest.raises(ValueError, match="VLMRUN_API_KEY"):
        vlmrun.LLM()


@pytest.mark.parametrize(
    ("env", "base_url", "expected"),
    [
        ({"VLMRUN_GATEWAY_BASE_URL": "https://gw.example.com/"}, None, "https://gw.example.com"),
        ({"VLMRUN_GATEWAY_URL": "https://sdk.example.com/v1"}, None, "https://sdk.example.com"),
        (
            {
                "VLMRUN_GATEWAY_URL": "https://sdk.example.com/v1",
                "VLMRUN_GATEWAY_BASE_URL": "https://base.example.com",
            },
            None,
            "https://base.example.com",
        ),
        ({}, "https://gateway.vlm.run/openai", "https://gateway.vlm.run"),
        ({}, "https://gw.internal/v1", "https://gw.internal"),
    ],
)
async def test_deprecated_llm_base_url(
    transport: _Transport,
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    base_url: str | None,
    expected: str,
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    await _run(vlmrun.LLM(base_url=base_url) if base_url else vlmrun.LLM())
    assert str(transport.requests[0].url) == f"{expected}/openai/chat/completions"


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


def test_chat_models_are_the_openai_plugin_list() -> None:
    from livekit.plugins.openai.models import VLMRunChatModels

    assert vlmrun.ChatModels is VLMRunChatModels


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
        return await asyncio.wait_for(self.inbox.get(), timeout)

    async def close(self) -> None:
        self.closed = True


def _realtime(*sockets: _FakeWS, **kwargs: Any) -> tuple[vlmrun.RealtimeSession, MagicMock]:
    http_session = MagicMock(spec=aiohttp.ClientSession)
    if len(sockets) == 1:
        http_session.ws_connect = AsyncMock(return_value=sockets[0])
    else:
        http_session.ws_connect = AsyncMock(side_effect=list(sockets))
    kwargs.setdefault("api_key", "vlm-test")
    # most tests exercise the audio path; the default (off) has its own tests
    kwargs.setdefault("audio_input", True)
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


def _camera_on(sess: vlmrun.RealtimeSession) -> None:
    """Push a frame every second, as the AgentSession samples a live camera."""

    async def push() -> None:
        while not sess._closed:
            sess.push_video(_frame())
            await asyncio.sleep(1)

    # aclose() cancels the session's reply tasks
    sess._reply_tasks.add(asyncio.create_task(push()))


def _reply_delta(frame_id: int, text: str) -> dict[str, Any]:
    return {
        "type": "realtime.delta.v1alpha",
        "item_id": frame_id + 1,
        "frame_id": frame_id,
        "content": {"object": "img.transcribe.text", "text": text},
    }


async def _texts(event: llm.GenerationCreatedEvent) -> list[str]:
    async def read() -> list[str]:
        return [
            "".join([t async for t in message.text_stream])
            async for message in event.message_stream
        ]

    return await asyncio.wait_for(read(), 1)


def _speech_100ms() -> rtc.AudioFrame:
    return rtc.AudioFrame(b"\x01\x00" * 1600, 16000, 1, 1600)


def _appended(ws: _FakeWS) -> list[bytes]:
    return [
        base64.b64decode(m["audio"])
        for m in ws.sent
        if isinstance(m, dict) and m.get("type") == "input_audio_buffer.append"
    ]


@pytest.mark.parametrize("audio_input", [False, True])
async def test_realtime_opens_gemma_with_a_bearer_key_and_audio_off_by_default(
    audio_input: bool, caplog: pytest.LogCaptureFixture
) -> None:
    ws = _FakeWS(_CREATED if audio_input else {**_CREATED, "audio": None})
    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(return_value=ws)
    kwargs = {"audio_input": True} if audio_input else {}
    model = vlmrun.RealtimeModel(api_key="vlm-test", http_session=http_session, **kwargs)
    sess = model.session()
    reconnected: list[Any] = []
    sess.on("session_reconnected", reconnected.append)
    await sess.update_instructions("Describe the camera.")
    try:
        await _until(lambda: sess._connected.is_set())
        url = http_session.ws_connect.call_args.args[0]
        assert url == "wss://gateway.vlm.run/v1/ws"
        headers = http_session.ws_connect.call_args.kwargs["headers"]
        assert headers["Authorization"] == "Bearer vlm-test"
        assert http_session.ws_connect.call_args.kwargs["compress"] == 0, (
            "a frame is written before send_bytes can be cancelled, so frame ids stay in step"
        )
        create = ws.sent[0]
        assert (create["type"], create["version"]) == ("session.create", "v1alpha")
        assert create["model"] == "google/gemma4-e2b-it:realtime", "default model"
        if audio_input:
            assert create["audio"] == {"sample_rate": 16000, "context_s": 15.0}
        else:
            assert create["audio"] is False, "left out, the gateway would read audio"
        assert model.capabilities.user_transcription is audio_input
        assert model.capabilities.mutable_instructions, "session.update works without audio"
        assert not model.capabilities.audio_output, "replies are text, for a TTS"
        assert not reconnected, "the first open is not a reconnect"
        assert "reads frames only" not in caplog.text
        sess.push_audio(_speech_100ms())
        await asyncio.sleep(0)
        assert bool(_appended(ws)) is audio_input, "audio is sent only when it is on"
    finally:
        await sess.aclose()


@pytest.mark.parametrize("audio_input", [False, True])
async def test_realtime_frames_only_model_reopens_without_audio(
    audio_input: bool, caplog: pytest.LogCaptureFixture
) -> None:
    # the gateway refuses `audio: false` from such a model as it does audio settings
    refused = _FakeWS()
    refused.push_error(
        1008,
        error_type="invalid_request_error",
        message="geopavlakos/hamer reads frames only: it takes no input or audio",
    )
    opened = _FakeWS({**_CREATED, "audio": None})
    sess, http = _realtime(refused, opened, model="geopavlakos/hamer", audio_input=audio_input)
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await _until(lambda: sess._connected.is_set())
        assert "audio" in refused.sent[0] and "audio" not in opened.sent[0]
        assert ("give the AgentSession an STT" in caplog.text) is audio_input
        assert not errors, "falling back to frames is not an error"
        assert not sess.realtime_model.capabilities.user_transcription
        assert not sess.realtime_model.capabilities.mutable_instructions
        sess.push_audio(rtc.AudioFrame(b"\x01\x00" * 1600, 16000, 1, 1600))
        await asyncio.sleep(0)
        assert len(opened.sent) == 1, "no audio goes to a model that reads frames only"
    finally:
        await sess.aclose()


async def test_realtime_other_bad_request_is_not_taken_for_frames_only() -> None:
    ws = _FakeWS()
    ws.push_error(1008, error_type="invalid_request_error", message="unknown field")
    sess, http = _realtime(ws)
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await _until(lambda: errors)
        assert http.ws_connect.call_count == 1, "no second open without audio"
        assert not errors[0].recoverable and "unknown field" in str(errors[0].error)
        assert sess.realtime_model.capabilities.user_transcription, (
            "a refusal that is not about audio does not mark the model frames-only"
        )
    finally:
        await sess.aclose()


@pytest.mark.parametrize("seconds", [-1.0, 60.5])
def test_realtime_transcript_context_must_be_0_to_60(seconds: float) -> None:
    with pytest.raises(ValueError, match="0 to 60"):
        vlmrun.RealtimeModel(api_key="vlm-test", transcript_context=seconds)


def test_realtime_transcript_context_bounds_are_allowed() -> None:
    for seconds in (0.0, 60.0, None):
        vlmrun.RealtimeModel(api_key="vlm-test", transcript_context=seconds)


async def test_realtime_frames_only_model_logs_dropped_instructions_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ws = _FakeWS({**_CREATED, "audio": None})
    sess, _ = _realtime(ws, model="some/frames-model")
    sess.push_video(_frame())
    try:
        with caplog.at_level("WARNING", logger="livekit.plugins.vlmrun"):
            await sess.generate_reply(instructions="Count the hands.")
            for frame_id in (0, 1):
                ws.push(_reply_delta(frame_id, "ok"))
                if frame_id == 0:
                    await sess.generate_reply(instructions="Count the fingers.")
        assert not any(m.get("type") == "session.update" for m in ws.sent if isinstance(m, dict))
        assert sum("prompt only when a session opens" in r.message for r in caplog.records) == 1
    finally:
        await sess.aclose()


async def test_realtime_reply_sends_the_latest_frame_and_streams_its_text() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    await sess.update_instructions("Describe the camera.")
    sess.push_video(_frame())
    try:
        event = await sess.generate_reply(instructions="Name the animal.")
        assert ws.sent[1] == {
            "type": "session.update",
            "prompt": "Describe the camera.\nName the animal.",
        }, "a reply's instructions are added to the agent's"
        assert isinstance(ws.sent[2], bytes) and ws.sent[2][:2] == b"\xff\xd8", "one JPEG"
        ws.push(
            {
                "type": "realtime.delta.v1alpha",
                "item_id": 1,
                "frame_id": 0,
                "content": {"object": "img.transcribe.text", "text": "A cat."},
            }
        )
        texts = await _texts(event)
        assert texts == ["A cat."]
        assert sess.chat_ctx.items[-1].text_content == "A cat."

        await sess.generate_reply()
        assert ws.sent[3] == {"type": "session.update", "prompt": "Describe the camera."}, (
            "the agent's instructions are restored after a one-off reply"
        )
    finally:
        await sess.aclose()


async def test_realtime_typed_user_message_goes_with_the_next_frame() -> None:
    # room chat and generate_reply(user_input=...) add the text with update_chat_ctx, then reply
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    await sess.update_instructions("Answer about the camera.")
    sess.push_video(_frame())
    try:
        ctx = sess.chat_ctx
        ctx.add_message(role="user", content="What color is the plate?")
        await sess.update_chat_ctx(ctx)
        await sess.generate_reply(instructions="Be brief.")
        assert ws.sent[1] == {
            "type": "session.update",
            "prompt": "Answer about the camera.\nBe brief.\nUser: What color is the plate?",
        }
        ws.push(_reply_delta(0, "Blue."))
        await _until(lambda: not sess._replies)
        await sess.update_chat_ctx(sess.chat_ctx)
        await sess.generate_reply()
        assert ws.sent[3] == {"type": "session.update", "prompt": "Answer about the camera."}, (
            "the typed message goes with one frame, and is not sent again"
        )
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("frame_age", [None, 4.0, 6.0], ids=["no-frame", "4s", "6s"])
async def test_realtime_reply_needs_a_frame_from_the_last_5_s(frame_age: float | None) -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    try:
        await _until(lambda: sess._connected.is_set())
        if frame_age is not None:
            sess.push_video(_frame())
            await asyncio.sleep(frame_age)
        if frame_age == 4.0:
            await asyncio.wait_for(sess.generate_reply(), 1)
            assert _frames(ws)
            return
        with pytest.raises(llm.RealtimeError, match="video frame"):
            await asyncio.wait_for(sess.generate_reply(), 1)
        assert not _frames(ws), "a stale camera frame is not uploaded"
        assert sess._latest_frame is None, "and is not kept"
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_second_reply_waits_for_the_first_read() -> None:
    # the gateway drops a frame sent while its one read slot is taken (reason `busy`)
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    _camera_on(sess)
    try:
        first = sess.generate_reply()
        second = sess.generate_reply(instructions="Say hi.")
        event1 = await first
        await asyncio.sleep(5)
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
        assert await _texts(event1) + await _texts(event2) == ["first", "hi"]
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
        texts = await _texts(event)
        assert texts == [""]
        assert errors and errors[0].recoverable
    finally:
        await sess.aclose()


async def test_realtime_speech_pieces_become_interim_then_final_transcripts() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    transcripts: list[llm.InputTranscriptionCompleted] = []
    sess.on("input_audio_transcription_completed", transcripts.append)

    def delta(*texts: str, **extra: Any) -> dict[str, Any]:
        items = [{"segment_id": 1, "start_ts": 0.5, "text": text} for text in texts]
        items[-1].update(extra)
        return {
            "type": "realtime.delta.v1alpha",
            "item_id": 3,
            "content": {"object": "aud.transcribe.segments", "items": items},
        }

    ws.push(delta(" What is"))
    ws.push(delta(" the weather", " today", end_ts=1.9))
    try:
        await _until(lambda: len(transcripts) == 2)
        assert [(t.transcript, t.is_final) for t in transcripts] == [
            ("What is", False),
            ("What is the weather today", True),
        ], "every piece of a delta is kept"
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
    [None, 1001, 1011, 1012],
    ids=["dropped-1006", "1001", "1011", "1012"],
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
        assert http.ws_connect.call_count == 2 and second.sent and not second.closed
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
    _camera_on(sess)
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


@pytest.mark.virtual_time
async def test_realtime_retry_count_resets_after_a_clean_session() -> None:
    # two failed opens, two sessions that expire, then one failed open: with max_retry=2 the
    # last failure is the first since a session ran cleanly, so it is retried
    expiring = [_FakeWS(_CREATED), _FakeWS(_CREATED)]
    last = _FakeWS(_CREATED)
    refused = aiohttp.ClientConnectionError("refused")
    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(
        side_effect=[refused, refused, expiring[0], expiring[1], refused, last]
    )
    sess = vlmrun.RealtimeModel(
        api_key="vlm-test",
        http_session=http_session,
        conn_options=APIConnectOptions(max_retry=2, retry_interval=1.0),
    ).session()
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        for ws in expiring:
            await asyncio.sleep(5)
            assert ws.sent and not ws.closed
            await asyncio.sleep(60)
            ws.push_close(1000, "expired")
        await asyncio.sleep(10)
        assert http_session.ws_connect.call_count == 6
        assert last.sent and not last.closed
        assert all(e.recoverable for e in errors), "a long call is not killed by old failures"
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_session_that_ends_at_once_is_retried_through_the_count() -> None:
    sockets = []
    for _ in range(3):
        ws = _FakeWS(_CREATED)
        ws.push_close(1000, "ended")
        sockets.append(ws)
    sess, http = _realtime(*sockets, conn_options=APIConnectOptions(max_retry=2))
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    loop = asyncio.get_running_loop()
    started = loop.time()
    try:
        await asyncio.sleep(30)
        assert http.ws_connect.call_count == 3
        assert [e.recoverable for e in errors] == [True, True, False]
        assert loop.time() - started >= 2.0, "waits 1 s before each reopen"
    finally:
        await sess.aclose()


async def test_realtime_instructions_changed_while_opening_are_sent_with_the_reply() -> None:
    ws = _FakeWS()
    sess, _ = _realtime(ws)
    await sess.update_instructions("Describe the camera.")
    sess.push_video(_frame())
    try:
        await _until(lambda: ws.sent)
        assert ws.sent[0]["prompt"] == "Describe the camera."
        await sess.update_instructions("Name the animal.")
        ws.push(_CREATED)
        await sess.generate_reply()
        assert ws.sent[1] == {"type": "session.update", "prompt": "Name the animal."}
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("end", ["expired", "dropped"])
async def test_realtime_reply_cut_off_by_the_session_end_reports_an_error(end: str) -> None:
    first, second = _FakeWS(_CREATED), _FakeWS(_CREATED)
    sess, _ = _realtime(first, second)
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    _camera_on(sess)
    try:
        await _until(lambda: sess._connected.is_set())
        await asyncio.sleep(10)
        event = await sess.generate_reply()
        if end == "expired":
            first.push_close(1000, "expired")
        else:
            first.push_drop()
        texts = await _texts(event)
        assert texts == [""], "the cut-off reply's text stream ends"
        cut = [e for e in errors if "ended before it replied" in str(e.error)]
        assert len(cut) == 1 and cut[0].recoverable
        await asyncio.sleep(3)
        await asyncio.wait_for(sess.generate_reply(), 1)
        assert [m for m in second.sent if isinstance(m, bytes)], "no read slot is left stuck"
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_unexpected_failure_reports_an_error_and_reopens() -> None:
    first, second = _FakeWS(_CREATED), _FakeWS(_CREATED)
    first.inbox.put_nowait(SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data="not json"))
    sess, http = _realtime(first, second)
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await asyncio.sleep(3)
        assert errors and errors[0].recoverable
        assert "failed" in str(errors[0].error)
        assert http.ws_connect.call_count == 2 and second.sent and not second.closed
    finally:
        await sess.aclose()


def _redirect(edge: str = "wss://edge.example/v1/ws") -> _FakeWS:
    return _FakeWS(
        {
            "type": "session.redirect",
            "url": edge,
            "client_secret": "edge-secret",
            "expires_at": 0,
            "fallback": "wss://gateway.vlm.run/v1/ws?edge=none",
        }
    )


def _opened(http: MagicMock) -> list[tuple[str, str]]:
    return [
        (c.args[0], c.kwargs["headers"]["Authorization"]) for c in http.ws_connect.call_args_list
    ]


async def test_realtime_redirect_opens_the_edge_with_its_secret() -> None:
    first, edge = _redirect(), _FakeWS(_CREATED)
    sess, http = _realtime(first, edge)
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await _until(lambda: sess._connected.is_set())
        assert _opened(http) == [
            ("wss://gateway.vlm.run/v1/ws", "Bearer vlm-test"),
            ("wss://edge.example/v1/ws", "Bearer edge-secret"),
        ]
        assert edge.sent[0] == first.sent[0], "the same session.create"
        assert not errors
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_failed_edge_is_retried_on_the_fallback_with_the_api_key() -> None:
    edge, fallback = _FakeWS(), _FakeWS(_CREATED)
    edge.push_close(1013)
    sess, http = _realtime(_redirect(), edge, fallback)
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await asyncio.sleep(1)
        assert _opened(http)[2] == ("wss://gateway.vlm.run/v1/ws?edge=none", "Bearer vlm-test")
        assert fallback.sent and not fallback.closed
        assert [e.recoverable for e in errors] == [True], "the edge failure is a counted retry"
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_fallback_named_by_an_edge_is_not_given_the_api_key() -> None:
    edge = _FakeWS(
        {
            "type": "session.redirect",
            "url": "wss://edge2.example/v1/ws",
            "client_secret": "edge-secret-2",
            "fallback": "wss://elsewhere.example/v1/ws",
        }
    )
    edge2, retry = _FakeWS(), _FakeWS(_CREATED)
    edge2.push_close(1013)
    sess, http = _realtime(_redirect(), edge, edge2, retry)
    try:
        await asyncio.sleep(2)
        assert _opened(http)[3] == ("wss://gateway.vlm.run/v1/ws?edge=none", "Bearer vlm-test"), (
            "the retry uses the gateway's own fallback, not the one the edge named"
        )
    finally:
        await sess.aclose()


async def test_realtime_stereo_audio_is_mixed_down_to_mono() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    left, right = (1000).to_bytes(2, "little"), (3000).to_bytes(2, "little")
    try:
        await _until(lambda: sess._connected.is_set())
        sess.push_audio(rtc.AudioFrame((left + right) * 1600, 16000, 2, 1600))
        await _until(lambda: _appended(ws))
        await asyncio.sleep(0)
        audio = b"".join(_appended(ws))
        assert len(audio) == 3200, "100 ms of mono, not 200 ms"
        assert audio == (2000).to_bytes(2, "little") * 1600, "the two channels averaged"
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_audio_that_wakes_an_idle_session_is_sent_once_it_opens() -> None:
    first, second = _FakeWS(_CREATED), _FakeWS()
    sess, http = _realtime(first, second)
    try:
        await _until(lambda: sess._connected.is_set())
        first.push_close(1000, "idle")
        await asyncio.sleep(60)
        sess.push_audio(_speech_100ms())
        await asyncio.sleep(1)
        assert http.ws_connect.call_count == 2 and not sess._connected.is_set()
        second.push(_CREATED)
        await _until(lambda: _appended(second))
        assert _appended(second) == [b"\x01\x00" * 1600], "the waking audio is not lost"
    finally:
        await sess.aclose()


async def test_realtime_audio_held_while_opening_is_capped_at_5_s() -> None:
    ws = _FakeWS()
    sess, _ = _realtime(ws)
    try:
        await _until(lambda: ws.sent)
        for _ in range(100):
            sess.push_audio(_speech_100ms())
        ws.push(_CREATED)
        await _until(lambda: len(_appended(ws)) == 50)
        for _ in range(5):
            await asyncio.sleep(0)
        assert len(_appended(ws)) == 50, "the newest 5 s, under the gateway's 256-chunk limit"
    finally:
        await sess.aclose()


def _frames(ws: _FakeWS) -> list[bytes]:
    return [m for m in ws.sent if isinstance(m, bytes)]


@pytest.mark.virtual_time
async def test_realtime_frames_keep_to_max_fps() -> None:
    ws = _FakeWS({**_CREATED, "max_fps": 2.0})
    sess, _ = _realtime(ws)
    sess.push_video(_frame())
    try:
        await sess.generate_reply()
        ws.push(_reply_delta(0, "first"))
        second = sess.generate_reply()
        await asyncio.sleep(0.4)
        assert len(_frames(ws)) == 1, "the next frame waits 1/max_fps"
        await asyncio.sleep(0.2)
        assert len(_frames(ws)) == 2 and second.done()
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_stable_sessions_that_drop_keep_reconnecting() -> None:
    sockets = [_FakeWS(_CREATED) for _ in range(4)]
    sess, http = _realtime(*sockets, conn_options=APIConnectOptions(max_retry=2))
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        for ws in sockets[:3]:
            await asyncio.sleep(1)
            assert ws.sent and not ws.closed
            await asyncio.sleep(10)
            ws.push_drop()
        await asyncio.sleep(3)
        assert http.ws_connect.call_count == 4 and sockets[3].sent
        assert [e.recoverable for e in errors] == [True, True, True]
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_waits_for_the_read_slot_and_the_reply_lock_are_bounded() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    sess.push_video(_frame())
    loop = asyncio.get_running_loop()
    try:
        await sess.generate_reply()
        started = loop.time()
        second, third = sess.generate_reply(), sess.generate_reply()
        with pytest.raises(llm.RealtimeError, match="timed out after 10 s"):
            await second
        with pytest.raises(llm.RealtimeError, match="timed out after 10 s"):
            await third
        assert loop.time() - started == pytest.approx(10.0, abs=0.5)
        assert len(_frames(ws)) == 1
    finally:
        await sess.aclose()


@pytest.mark.parametrize("status", [401, 403])
async def test_realtime_rejected_upgrade_is_not_retried(status: int) -> None:
    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(
        side_effect=aiohttp.WSServerHandshakeError(MagicMock(), (), status=status)
    )
    sess = vlmrun.RealtimeModel(api_key="vlm-test", http_session=http_session).session()
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await _until(lambda: errors)
        assert http_session.ws_connect.call_count == 1
        assert [e.recoverable for e in errors] == [False]
    finally:
        await sess.aclose()


_SENTINEL_KEY = "vlm-SENTINEL-key-0000"


def _handshake_error(url: str, headers: dict[str, str], status: int) -> aiohttp.ClientError:
    info = aiohttp.RequestInfo(
        yarl.URL(url), "GET", CIMultiDictProxy(CIMultiDict(headers)), yarl.URL(url)
    )
    return aiohttp.WSServerHandshakeError(
        info, (), status=status, message="Invalid response status", headers=CIMultiDict()
    )


class _Records(logging.Handler):
    def __init__(self, records: list[logging.LogRecord]) -> None:
        super().__init__()
        self.records = records

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    ("status", "on_edge"), [(429, False), (502, False), (503, False), (401, True)]
)
async def test_realtime_failed_upgrade_keeps_the_key_out_of_logs_and_errors(
    status: int, on_edge: bool
) -> None:
    # aiohttp's handshake error keeps the request headers, Authorization included, in its repr
    async def connect(url: str, *, headers: dict[str, str], **kwargs: Any) -> Any:
        if on_edge and url == "wss://gateway.vlm.run/v1/ws":
            return _redirect()
        raise _handshake_error(url, headers, status)

    records: list[logging.LogRecord] = []
    handler = _Records(records)
    vlm_logger = logging.getLogger("livekit.plugins.vlmrun")
    vlm_logger.addHandler(handler)
    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(side_effect=connect)
    sess = vlmrun.RealtimeModel(
        api_key=_SENTINEL_KEY,
        http_session=http_session,
        conn_options=APIConnectOptions(max_retry=1, retry_interval=0.1),
    ).session()
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await asyncio.sleep(5)
    finally:
        await sess.aclose()
        vlm_logger.removeHandler(handler)
    formatter = logging.Formatter()
    logged = [formatter.format(r) + repr(vars(r)) for r in records]
    shown = [f"{e.error!s} {e.error!r} {vars(e.error)!r}" for e in errors]
    for secret in (_SENTINEL_KEY, "edge-secret"):
        assert not [t for t in logged if secret in t], "the key reached a log record"
        assert not [t for t in shown if secret in t], "the key reached an error event"
    first = errors[0].error
    assert isinstance(first, APIStatusError) and first.status_code == status
    assert [e.recoverable for e in errors] == [True, False]
    assert records, "the retry was logged"


@pytest.mark.virtual_time
async def test_realtime_reply_waiting_for_the_read_slot_survives_a_dropped_socket() -> None:
    first, second = _FakeWS(_CREATED), _FakeWS(_CREATED)
    sess, _ = _realtime(first, second)
    _camera_on(sess)
    try:
        await _until(lambda: sess._connected.is_set())
        await asyncio.sleep(10)
        await sess.generate_reply()
        waiting = sess.generate_reply(instructions="Say hi.")
        await asyncio.sleep(0.5)
        assert not waiting.done(), "the second reply waits for the read slot"
        first.push_drop()
        await asyncio.wait_for(waiting, 5)
        assert [m for m in second.sent if isinstance(m, bytes)], "sent on the reopened session"
    finally:
        await sess.aclose()


async def test_realtime_tools_warning_is_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    @llm.function_tool
    async def lookup() -> str:
        """Look something up."""
        return "ok"

    sess, _ = _realtime(_FakeWS(_CREATED))
    try:
        with caplog.at_level("WARNING", logger="livekit.plugins.vlmrun"):
            await sess.update_tools([lookup])
            await sess.update_tools([lookup])
        assert sum("do not take tools" in r.message for r in caplog.records) == 1
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_error_without_a_close_is_retried() -> None:
    # rate_limit_error without retry_after is "sessions all open"; a close always follows an
    # error at open, and when none comes the open is retried through the count
    full, opened = _FakeWS(), _FakeWS(_CREATED)
    full.push_error(None, error_type="rate_limit_error", message="sessions are all open")
    sess, http = _realtime(full, opened)
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await asyncio.sleep(4)
        assert http.ws_connect.call_count == 1, "waits for the close that says what to do"
        await asyncio.sleep(3)
        assert http.ws_connect.call_count == 2 and opened.sent
        assert [e.recoverable for e in errors] == [True]
    finally:
        await sess.aclose()


async def test_realtime_first_open_is_not_a_reconnect() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    reconnected: list[Any] = []
    sess.on("session_reconnected", reconnected.append)
    try:
        await _until(lambda: sess._connected.is_set())
        assert not reconnected
    finally:
        await sess.aclose()


async def test_realtime_interrupt_ends_the_reply_and_drops_its_late_answer() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    sess.push_video(_frame())
    try:
        event = await sess.generate_reply()
        sess.interrupt()
        assert await _texts(event) == [""]
        ws.push(_reply_delta(0, "late"))
        await _until(lambda: not sess._replies)
        assert not any(item.text_content == "late" for item in sess.chat_ctx.items)
    finally:
        await sess.aclose()


async def test_realtime_commit_audio_sends_the_partial_chunk() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    try:
        await _until(lambda: sess._connected.is_set())
        sess.push_audio(rtc.AudioFrame(b"\x01\x00" * 800, 16000, 1, 800))
        for _ in range(5):
            await asyncio.sleep(0)
        assert not _appended(ws), "50 ms waits for a full 100 ms chunk"
        sess.commit_audio()
        await _until(lambda: _appended(ws))
        assert _appended(ws) == [b"\x01\x00" * 800]
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_commit_audio_finalizes_an_open_transcript_after_2_s() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    transcripts: list[llm.InputTranscriptionCompleted] = []
    sess.on("input_audio_transcription_completed", transcripts.append)
    ws.push(
        {
            "type": "realtime.delta.v1alpha",
            "item_id": 1,
            "content": {
                "object": "aud.transcribe.segments",
                "items": [{"segment_id": 1, "start_ts": 0.0, "text": "hello there"}],
            },
        }
    )
    try:
        await _until(lambda: transcripts)
        sess.commit_audio()
        await asyncio.sleep(1.9)
        assert [t.is_final for t in transcripts] == [False]
        await asyncio.sleep(0.2)
        assert [(t.transcript, t.is_final) for t in transcripts][-1] == ("hello there", True)
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_retry_after_is_capped_at_300_s() -> None:
    full, opened = _FakeWS(), _FakeWS(_CREATED)
    full.push_error(1013, error_type="capacity_error", message="line is full", retry_after=5000)
    sess, http = _realtime(full, opened)
    try:
        await asyncio.sleep(299)
        assert http.ws_connect.call_count == 1
        await asyncio.sleep(2)
        assert http.ws_connect.call_count == 2 and opened.sent
    finally:
        await sess.aclose()


async def test_realtime_frame_over_max_frame_bytes_fails_the_reply() -> None:
    ws = _FakeWS({**_CREATED, "max_frame_bytes": 10})
    sess, _ = _realtime(ws)
    sess.push_video(_frame())
    try:
        with pytest.raises(llm.RealtimeError, match="larger than VLM Run accepts"):
            await asyncio.wait_for(sess.generate_reply(), 1)
        assert not _frames(ws)
    finally:
        await sess.aclose()


async def test_realtime_error_events_mid_session() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    sess.push_video(_frame())
    try:
        event = await sess.generate_reply()
        ws.push({"type": "error", "error_type": "invalid_request_error", "message": "bad chunk"})
        ws.push({"type": "error", "frame": 1, "message": "frame unreadable"})
        assert await _texts(event) == [""], "a frame's error ends its reply"
        await _until(lambda: len(errors) == 2)
        assert "bad chunk" in str(errors[0].error) and "frame unreadable" in str(errors[1].error)
        assert all(e.recoverable for e in errors)
        assert sess._connected.is_set(), "an error event does not end the session"
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_cancelled_reply_sends_no_frame_and_frees_the_next_turn() -> None:
    # AgentActivity cancels the generate_reply future when the user interrupts
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    _camera_on(sess)
    try:
        await sess.generate_reply()
        interrupted = sess.generate_reply()
        await asyncio.sleep(0.05)
        interrupted.cancel()
        next_turn = sess.generate_reply()
        await asyncio.sleep(6)
        ws.push(_reply_delta(0, "first"))
        await asyncio.wait_for(next_turn, 1)
        assert len(_frames(ws)) == 2, "the interrupted turn's frame is never sent"
    finally:
        await sess.aclose()


class _StalledWS(_FakeWS):
    """A socket that stops taking writes after the session opens, like a vanished peer."""

    stalled = False

    def __init__(self, *events: dict[str, Any]) -> None:
        super().__init__(*events)
        self.release = asyncio.Event()

    async def send_str(self, data: str) -> None:
        if self.stalled:
            await self.release.wait()
        await super().send_str(data)

    async def send_bytes(self, data: bytes) -> None:
        if self.stalled:
            await self.release.wait()
        await super().send_bytes(data)


async def test_realtime_reply_closed_during_its_send_is_not_logged_as_a_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ws = _StalledWS(_CREATED)
    sess, _ = _realtime(ws)
    sess.push_video(_frame())
    try:
        await _until(lambda: sess._connected.is_set())
        ws.stalled = True
        fut = sess.generate_reply()
        await _until(lambda: sess._replies)
        sess.interrupt()
        ws.stalled = False
        ws.release.set()
        with pytest.raises(llm.RealtimeError, match="ended before it started"):
            await asyncio.wait_for(fut, 1)
        assert "VLM Run reply failed" not in caplog.text
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_clear_audio_drops_queued_audio_and_pending_speech() -> None:
    # AgentSession.clear_user_turn() discards the turn at the model too
    ws = _StalledWS(_CREATED)
    sess, _ = _realtime(ws)
    transcripts: list[llm.InputTranscriptionCompleted] = []
    sess.on("input_audio_transcription_completed", transcripts.append)

    def speech(item_id: int, text: str, **extra: Any) -> dict[str, Any]:
        piece = {"segment_id": 1, "start_ts": 0.0, "text": text, **extra}
        return {
            "type": "realtime.delta.v1alpha",
            "item_id": item_id,
            "content": {"object": "aud.transcribe.segments", "items": [piece]},
        }

    try:
        await _until(lambda: sess._connected.is_set())
        ws.stalled = True
        for _ in range(5):
            sess.push_audio(_speech_100ms())
        ws.push(speech(1, "never mind"))
        await _until(lambda: transcripts)
        sess.commit_audio()
        sess.clear_audio()
        ws.stalled = False
        ws.release.set()
        ws.push(speech(1, " that", end_ts=1.0))
        ws.push(speech(2, "new question", end_ts=2.0))
        await _until(lambda: any(t.transcript == "new question" for t in transcripts))
        await asyncio.sleep(3)
        assert len(_appended(ws)) == 1, "only the chunk already being written goes out"
        assert [(t.transcript, t.is_final) for t in transcripts] == [
            ("never mind", False),
            ("new question", True),
        ], "the cleared speech is not finalized, by the timer or by its later pieces"
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_stalled_socket_fails_the_reply_at_10_s_and_bounds_audio() -> None:
    ws = _StalledWS(_CREATED)
    sess, http = _realtime(ws)
    sess.push_video(_frame())
    loop = asyncio.get_running_loop()
    try:
        await _until(lambda: sess._connected.is_set())
        assert http.ws_connect.call_args.kwargs["heartbeat"] == 30.0, "a dead peer is noticed"
        ws.stalled = True
        tasks_before = len(asyncio.all_tasks())
        for _ in range(600):
            sess.push_audio(_speech_100ms())
        await asyncio.sleep(0)
        assert len(asyncio.all_tasks()) - tasks_before < 5, "no task per audio chunk"
        started = loop.time()
        with pytest.raises(llm.RealtimeError, match="timed out after 10 s"):
            await sess.generate_reply()
        assert loop.time() - started == pytest.approx(10.0, abs=0.5)
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_handshake_that_hangs_times_out_after_conn_options_timeout() -> None:
    async def hang(*args: Any, **kwargs: Any) -> Any:
        await asyncio.Event().wait()

    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(side_effect=hang)
    sess = vlmrun.RealtimeModel(
        api_key="vlm-test",
        http_session=http_session,
        conn_options=APIConnectOptions(max_retry=0, timeout=5.0),
    ).session()
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await asyncio.sleep(4.9)
        assert not errors
        await asyncio.sleep(0.2)
        assert [e.recoverable for e in errors] == [False]
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_idle_close_resets_the_retry_count() -> None:
    refused = aiohttp.ClientConnectionError("refused")
    idle, last = _FakeWS(_CREATED), _FakeWS(_CREATED)
    idle.push_close(1000, "idle")
    sess, http = _realtime(
        refused, idle, refused, last, conn_options=APIConnectOptions(max_retry=1)
    )
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await asyncio.sleep(5)
        assert http.ws_connect.call_count == 2, "one retry, then the session went idle"
        sess.push_audio(_speech_100ms())
        await asyncio.sleep(5)
        assert http.ws_connect.call_count == 4 and last.sent and not last.closed
        assert [e.recoverable for e in errors] == [True, True]
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_audio_pushed_during_a_retry_backoff_is_not_sent_later() -> None:
    full, opened = _FakeWS(), _FakeWS()
    full.push_error(1013, error_type="capacity_error", message="line is full", retry_after=20)
    sess, _ = _realtime(full, opened)
    try:
        await asyncio.sleep(1)
        sess.push_audio(rtc.AudioFrame(b"\x02\x00" * 1600, 16000, 1, 1600))
        await asyncio.sleep(20)
        sess.push_audio(_speech_100ms())
        opened.push(_CREATED)
        await _until(lambda: _appended(opened))
        assert _appended(opened) == [b"\x01\x00" * 1600], "only audio pushed while it opened"
    finally:
        await sess.aclose()
