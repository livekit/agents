from __future__ import annotations

import asyncio
import base64
import json
import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest
import yarl
from multidict import CIMultiDict, CIMultiDictProxy

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentSession,
    APIError,
    APIStatusError,
    APITimeoutError,
    CloseReason,
    llm,
    utils,
)
from livekit.agents.llm import ChatContext, decisions
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
from livekit.plugins import vlmrun

pytestmark = pytest.mark.unit

_PIXEL = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="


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


async def _until(check: Any) -> None:
    for _ in range(200):
        if check():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition not reached")


def _frame() -> rtc.VideoFrame:
    return rtc.VideoFrame(4, 4, rtc.VideoBufferType.RGBA, b"\x80" * 64)


def _jpeg(size: int = 1) -> bytes:
    frame = rtc.VideoFrame(size, size, rtc.VideoBufferType.RGBA, bytes(4 * size * size))
    return utils.images.encode(frame, utils.images.EncodeOptions(format="JPEG"))


def _jpeg_url(data: bytes) -> str:
    return f"data:image/jpeg;base64,{base64.b64encode(data).decode()}"


def _reply_delta(frame_id: int, text: str) -> dict[str, Any]:
    return {
        "type": "realtime.delta.v1alpha",
        "item_id": frame_id + 1,
        "frame_id": frame_id,
        "content": {"object": "img.transcribe.text", "text": text},
    }


def _refused_by_error(**event: Any) -> Any:
    def make() -> Any:
        ws = _FakeWS()
        ws.push_error(1008, **event)
        return ws

    return make


def _refused_upgrade(status: int) -> Any:
    def make() -> Any:
        raise aiohttp.WSServerHandshakeError(MagicMock(), (), status=status)

    return make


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


def _frames(ws: _FakeWS) -> list[bytes]:
    return [m for m in ws.sent if isinstance(m, bytes)]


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


class _AnsweringWS(_FakeWS):
    """Answers each frame it is sent with the next of ``answers``."""

    def __init__(self, *events: dict[str, Any], answers: tuple[str, ...] = ("a cup",)) -> None:
        super().__init__(*events)
        self.answers = list(answers)

    async def send_bytes(self, data: bytes) -> None:
        await super().send_bytes(data)
        if self.answers:
            self.push(_reply_delta(len(_frames(self)) - 1, self.answers.pop(0)))


def _vision_llm(*sockets: _FakeWS, **kwargs: Any) -> tuple[vlmrun.LLM, MagicMock]:
    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(side_effect=list(sockets))
    kwargs.setdefault("api_key", "vlm-test")
    return vlmrun.LLM(http_session=http_session, **kwargs), http_session


def _vision_ctx(*questions: str, image: Any = None) -> ChatContext:
    ctx = ChatContext()
    ctx.add_message(role="system", content="Describe the camera.")
    for question in questions:
        ctx.add_message(role="user", content=[question, llm.ImageContent(image=image or _frame())])
    return ctx


async def _ask(
    model: vlmrun.LLM, ctx: ChatContext, *, max_retry: int = 0, **kwargs: Any
) -> list[str]:
    conn_options = APIConnectOptions(max_retry=max_retry, retry_interval=0.0, **kwargs)
    async with model.chat(chat_ctx=ctx, conn_options=conn_options) as stream:
        return [
            chunk.delta.content async for chunk in stream if chunk.delta and chunk.delta.content
        ]


def _creates(ws: _FakeWS) -> list[dict[str, Any]]:
    return [m for m in ws.sent if isinstance(m, dict) and m.get("type") == "session.create"]


def _updates(ws: _FakeWS) -> list[str]:
    return [m["prompt"] for m in ws.sent if isinstance(m, dict) and m["type"] == "session.update"]


async def test_llm_sends_the_turn_s_frame_with_the_prompt_and_returns_one_chunk() -> None:
    ws = _AnsweringWS(_CREATED)
    model, http = _vision_llm(ws)
    try:
        assert await _ask(model, _vision_ctx("what is this?")) == ["a cup"]
        url, kwargs = http.ws_connect.call_args.args[0], http.ws_connect.call_args.kwargs
        assert url == "wss://gateway.vlm.run/v1/ws"
        assert kwargs["headers"]["Authorization"] == "Bearer vlm-test"
        assert _creates(ws) == [
            {
                "type": "session.create",
                "version": "v1alpha",
                "model": "google/gemma4-e2b-it:realtime",
                "prompt": "Describe the camera.\nUser: what is this?",
            }
        ], "audio is never sent: the gateway refuses session.update with `audio: false`"
        frames = _frames(ws)
        assert len(frames) == 1 and frames[0][:2] == b"\xff\xd8", "one JPEG frame"
    finally:
        await model.aclose()


async def test_llm_reuses_its_socket_and_changes_the_prompt_with_session_update() -> None:
    ws = _AnsweringWS(_CREATED, answers=("a cup", "red", "still red"))
    model, http = _vision_llm(ws)
    try:
        await _ask(model, _vision_ctx("what is this?"))
        ctx = _vision_ctx("what is this?")
        ctx.add_message(role="assistant", content="a cup")
        ctx.add_message(role="user", content=["what color?", llm.ImageContent(image=_frame())])
        assert await _ask(model, ctx) == ["red"]
        ctx.add_message(role="assistant", content="red")
        ctx.add_message(role="user", content=[llm.ImageContent(image=_frame())])
        assert await _ask(model, ctx) == ["still red"]
        assert http.ws_connect.call_count == 1 and len(_creates(ws)) == 1
        assert _updates(ws) == [
            "Describe the camera.\nUser: what color?",
            "Describe the camera.",
        ], "an answered question is not asked again"
        assert len(_frames(ws)) == 3
    finally:
        await model.aclose()


@pytest.mark.parametrize("reason", ["idle", "expired"])
async def test_llm_reopens_after_the_gateway_ends_the_session(reason: str) -> None:
    first, second = _AnsweringWS(_CREATED), _AnsweringWS(_CREATED, answers=("a mug",))
    model, http = _vision_llm(first, second)
    try:
        await _ask(model, _vision_ctx("what is this?"))
        first.push_close(1000, reason)
        await _until(lambda: model._session is not None and not model._session.alive)
        assert await _ask(model, _vision_ctx("and now?")) == ["a mug"]
        assert http.ws_connect.call_count == 2
        assert _creates(second)[0]["prompt"] == "Describe the camera.\nUser: and now?"
    finally:
        await model.aclose()


@pytest.mark.virtual_time
async def test_llm_session_ended_before_the_reply_is_retried_on_a_new_session() -> None:
    first, second = _FakeWS(_CREATED), _AnsweringWS(_CREATED)
    model, http = _vision_llm(first, second)
    original = first.send_bytes

    async def send_then_close(data: bytes) -> None:
        await original(data)
        first.push_close(1000, "expired")

    first.send_bytes = send_then_close  # type: ignore[method-assign]
    try:
        assert await _ask(model, _vision_ctx("what is this?"), max_retry=1) == ["a cup"]
        assert http.ws_connect.call_count == 2
    finally:
        await model.aclose()


def _no_image_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if "until the conversation has an image" in r.getMessage()]


def _unusable_image_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if "until the conversation has a new image" in r.getMessage()]


async def test_llm_without_any_image_ends_the_turn_with_no_reply_and_one_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model, http = _vision_llm()
    errors: list[llm.LLMError] = []
    model.on("error", errors.append)
    ctx = ChatContext()
    ctx.add_message(role="system", content="Greet the user.")
    assert await _ask(model, ctx) == [], "a greeting has no user message"
    for question in ("what is this?", "hello?", "are you there?"):
        ctx.add_message(role="user", content=question)
        assert await _ask(model, ctx, max_retry=3) == []
    assert not errors, "a final error counts toward closing the AgentSession"
    http.ws_connect.assert_not_called()
    [warning] = _no_image_warnings(caplog)
    assert "on_user_turn_completed" in warning.getMessage()
    assert "openai.LLM.with_vlmrun()" in warning.hint


@pytest.mark.parametrize("answered", [True, False])
async def test_llm_turn_without_an_image_reads_the_conversation_s_latest(answered: bool) -> None:
    older, latest = _jpeg(1), _jpeg(2)
    ws = _AnsweringWS(_CREATED)
    model, _ = _vision_llm(ws)
    ctx = _vision_ctx("what is this?", image=_jpeg_url(older))
    ctx.add_message(role="assistant", content="a cup")
    ctx.add_message(role="user", content=["and this?", llm.ImageContent(image=_jpeg_url(latest))])
    if answered:
        ctx.add_message(role="assistant", content="a mug")
    ctx.add_message(role="user", content="what color?")
    try:
        assert await _ask(model, ctx) == ["a cup"]
        assert _frames(ws) == [latest]
        assert _creates(ws)[0]["prompt"] == "Describe the camera.\nUser: what color?"
    finally:
        await model.aclose()


async def test_llm_reply_with_no_user_message_reads_the_latest_image() -> None:
    ws = _AnsweringWS(_CREATED, answers=("welcome back",))
    model, _ = _vision_llm(ws)
    ctx = _vision_ctx("what is this?")
    ctx.add_message(role="assistant", content="a cup")
    # what generate_reply(instructions=...) sends
    ctx.add_message(role="system", content="Greet the user.")
    try:
        assert await _ask(model, ctx) == ["welcome back"]
        assert _creates(ws)[0]["prompt"] == "Describe the camera.\nGreet the user.", (
            "an answered question is not asked again"
        )
        assert len(_frames(ws)) == 1
    finally:
        await model.aclose()


_CHAT_PARAMS: dict[str, Any] = {
    "client": MagicMock(),
    "temperature": 0.2,
    "top_p": 0.9,
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "extra_body": {"method": "x"},
    "max_retries": 2,
}


async def test_llm_takes_the_1_9_params_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    ws = _AnsweringWS(_CREATED)
    with caplog.at_level(logging.WARNING, logger="livekit.agents"):
        model, _ = _vision_llm(ws, max_completion_tokens=64, **_CHAT_PARAMS)
    try:
        warned = [r for r in caplog.records if hasattr(r, "options")]
        options = {name for r in warned for name in r.options.split(", ")}
        assert options == {"max_completion_tokens", *_CHAT_PARAMS}
        assert all("openai.LLM.with_vlmrun()" in r.hint for r in warned)
        assert all(r.removal == " and will be removed in a future release" for r in warned)
        ignored = {name for r in warned if "ignores" in r.hint for name in r.options.split(", ")}
        assert ignored == set(_CHAT_PARAMS), "max_completion_tokens still sets max_tokens"
        assert await _ask(model, _vision_ctx("what is this?")) == ["a cup"]
        [create] = _creates(ws)
        assert create["max_tokens"] == 64
        assert not set(create) & set(_CHAT_PARAMS), "the realtime API takes none of them"
    finally:
        await model.aclose()


def test_llm_warns_only_for_1_9_arguments(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        vlmrun.LLM(api_key="vlm-test", max_tokens=64)
        assert not caplog.records
        vlmrun.LLM(api_key="vlm-test", model="qwen/qwen3.8-27b")
    [record] = caplog.records
    assert "chat completions model" in record.getMessage()
    assert "openai.LLM.with_vlmrun()" in record.hint


async def test_llm_refuses_an_image_url_it_would_have_to_fetch() -> None:
    model, http = _vision_llm()
    with pytest.raises(APIError, match="data: URL") as exc:
        await _ask(model, _vision_ctx("what is this?", image="https://example.com/a.jpg"))
    assert not exc.value.retryable
    http.ws_connect.assert_not_called()


async def test_llm_sends_a_data_url_image_as_jpeg() -> None:
    jpeg = _jpeg()
    ws = _AnsweringWS(_CREATED, answers=("a pixel", "a frame"))
    model, _ = _vision_llm(ws)
    try:
        await _ask(model, _vision_ctx("what is this?", image=_PIXEL))
        await _ask(model, _vision_ctx("and this?", image=_jpeg_url(jpeg)))
        png_frame, jpeg_frame = _frames(ws)
        assert png_frame[:2] == b"\xff\xd8", "a PNG is re-encoded as JPEG"
        assert jpeg_frame == jpeg, "a JPEG is sent as it is"
    finally:
        await model.aclose()


async def test_llm_tools_are_ignored_with_one_warning(caplog: pytest.LogCaptureFixture) -> None:
    @llm.function_tool
    async def lookup() -> str:
        """Look something up."""
        return ""

    ws = _AnsweringWS(_CREATED, answers=("a cup", "a cup"))
    model, _ = _vision_llm(ws)
    try:
        for _ in range(2):
            async with model.chat(chat_ctx=_vision_ctx("what is this?"), tools=[lookup]) as s:
                assert [c.delta.content async for c in s if c.delta] == ["a cup"]
        assert caplog.text.count("do not take tools") == 1
    finally:
        await model.aclose()


@pytest.mark.parametrize(
    "open_",
    [
        _refused_by_error(error_type="authentication_error", message="needs a key"),
        _refused_by_error(
            error_type="rate_limit_error", message="daily sessions spent", retry_after=36000
        ),
        _refused_upgrade(401),
    ],
    ids=["auth-error", "daily-cap-1008", "upgrade-401"],
)
async def test_llm_refusal_at_open_is_not_retried(open_: Any) -> None:
    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(side_effect=lambda *a, **k: open_())
    model = vlmrun.LLM(api_key="vlm-test", http_session=http_session)
    with pytest.raises(APIError) as exc:
        await _ask(model, _vision_ctx("what is this?"), max_retry=3)
    assert not exc.value.retryable
    assert http_session.ws_connect.call_count == 1


@pytest.mark.virtual_time
async def test_llm_try_later_at_open_is_retried() -> None:
    full = _FakeWS()
    full.push_error(1013, error_type="rate_limit_error", message="sessions are all open")
    model, http = _vision_llm(full, _AnsweringWS(_CREATED))
    try:
        assert await _ask(model, _vision_ctx("what is this?"), max_retry=1) == ["a cup"]
        assert http.ws_connect.call_count == 2
    finally:
        await model.aclose()


def _opened_at(*sockets: Any) -> tuple[MagicMock, list[float]]:
    times: list[float] = []
    queue = list(sockets)

    async def connect(*args: Any, **kwargs: Any) -> Any:
        times.append(asyncio.get_running_loop().time())
        next_ = queue.pop(0)
        return next_() if callable(next_) else next_

    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(side_effect=connect)
    return http_session, times


@pytest.mark.virtual_time
async def test_llm_try_later_waits_out_the_gateway_s_retry_after() -> None:
    full = _FakeWS()
    full.push_error(1013, error_type="rate_limit_error", message="busy", retry_after=6)
    http, times = _opened_at(full, _AnsweringWS(_CREATED))
    model = vlmrun.LLM(api_key="vlm-test", http_session=http)
    try:
        assert await _ask(model, _vision_ctx("what is this?"), max_retry=1) == ["a cup"]
        assert times[1] - times[0] >= 6, "the retry opened before the gateway's retry_after"
    finally:
        await model.aclose()


@pytest.mark.virtual_time
async def test_llm_retry_after_longer_than_the_timeout_stops_the_retries() -> None:
    full = _FakeWS()
    full.push_error(1013, error_type="rate_limit_error", message="busy", retry_after=60)
    http, times = _opened_at(full, _AnsweringWS(_CREATED))
    model = vlmrun.LLM(api_key="vlm-test", http_session=http)
    loop = asyncio.get_running_loop()
    try:
        started = loop.time()
        with pytest.raises(APIError, match="asked to wait") as exc:
            await _ask(model, _vision_ctx("what is this?"), max_retry=3, timeout=10.0)
        assert not exc.value.retryable
        assert len(times) == 1, "no session opened before the retry_after"
        assert loop.time() - started < 1, "the turn gave up at once instead of waiting"
    finally:
        await model.aclose()


async def test_llm_session_error_without_a_frame_keeps_the_session_reading() -> None:
    ws = _AnsweringWS(_CREATED)
    ws.push({"type": "error", "message": "transient session warning"})
    model, _ = _vision_llm(ws)
    try:
        assert await _ask(model, _vision_ctx("what is this?")) == ["a cup"]
        assert model._session is not None and model._session.alive
    finally:
        await model.aclose()


@pytest.mark.parametrize(
    ("event", "match"),
    [
        ({"type": "frame.dropped", "frame": 1, "reason": "rate"}, "frame dropped: rate"),
        ({"type": "error", "frame": 1, "message": "model failed"}, "model failed"),
    ],
)
async def test_llm_frame_errors_fail_the_reply(event: dict[str, Any], match: str) -> None:
    ws = _AnsweringWS(_CREATED, answers=())
    original = ws.send_bytes

    async def send_then_fail(data: bytes) -> None:
        await original(data)
        ws.push(event)

    ws.send_bytes = send_then_fail  # type: ignore[method-assign]
    model, _ = _vision_llm(ws)
    try:
        with pytest.raises(APIError, match=match):
            await _ask(model, _vision_ctx("what is this?"))
        assert model._session is not None and model._session.alive, "the session stays open"
    finally:
        await model.aclose()


async def test_llm_refused_close_mid_reply_is_not_retried() -> None:
    ws = _FakeWS(_CREATED)
    original = ws.send_bytes

    async def send_then_close(data: bytes) -> None:
        await original(data)
        ws.push_close(1000, "spent")

    ws.send_bytes = send_then_close  # type: ignore[method-assign]
    model, http = _vision_llm(ws)
    try:
        with pytest.raises(APIError, match="spent") as exc:
            await _ask(model, _vision_ctx("what is this?"), max_retry=3)
        assert not exc.value.retryable
        assert http.ws_connect.call_count == 1
    finally:
        await model.aclose()


@pytest.mark.virtual_time
async def test_llm_reply_times_out_and_the_next_turn_waits_for_the_read_slot() -> None:
    ws = _FakeWS(_CREATED)
    model, _ = _vision_llm(ws)
    try:
        with pytest.raises(APIError, match="did not reply within 2 s"):
            await _ask(model, _vision_ctx("what is this?"), timeout=2.0)
        second = asyncio.create_task(_ask(model, _vision_ctx("and now?"), timeout=2.0))
        await asyncio.sleep(1)
        assert len(_frames(ws)) == 1, "the unanswered frame still holds the read slot"
        ws.push(_reply_delta(0, "late"))
        await _until(lambda: len(_frames(ws)) == 2)
        ws.push(_reply_delta(1, "now"))
        assert await second == ["now"], "the late answer is dropped"
    finally:
        await model.aclose()


async def test_llm_frames_only_model_keeps_its_first_prompt_and_warns_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ws = _AnsweringWS({**_CREATED, "audio": None}, answers=("a", "b", "c"))
    model, _ = _vision_llm(ws, model="geopavlakos/hamer")
    try:
        for question in ("one", "two", "three"):
            await _ask(model, _vision_ctx(question))
        assert _updates(ws) == []
        assert caplog.text.count("takes its prompt only when a session opens") == 1
    finally:
        await model.aclose()


@pytest.mark.parametrize(
    ("env", "base_url", "expected"),
    [
        ({"VLMRUN_GATEWAY_BASE_URL": "https://gw.example.com/"}, None, "wss://gw.example.com"),
        ({"VLMRUN_GATEWAY_URL": "https://sdk.example.com/v1"}, None, "wss://sdk.example.com"),
        ({}, "http://localhost:8080/openai", "ws://localhost:8080"),
    ],
)
async def test_llm_gateway_url(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], base_url: str | None, expected: str
) -> None:
    monkeypatch.delenv("VLMRUN_GATEWAY_BASE_URL", raising=False)
    monkeypatch.delenv("VLMRUN_GATEWAY_URL", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    model, http = _vision_llm(_AnsweringWS(_CREATED), base_url=base_url)
    try:
        await _ask(model, _vision_ctx("what is this?"))
        assert http.ws_connect.call_args.args[0] == f"{expected}/v1/ws"
    finally:
        await model.aclose()


def test_llm_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLMRUN_API_KEY", raising=False)
    with pytest.raises(ValueError, match="VLMRUN_API_KEY"):
        vlmrun.LLM()


async def test_llm_redirect_opens_the_edge_with_its_secret() -> None:
    first, edge = _redirect(), _AnsweringWS(_CREATED)
    model, http = _vision_llm(first, edge)
    try:
        assert await _ask(model, _vision_ctx("what is this?")) == ["a cup"]
        assert _opened(http) == [
            ("wss://gateway.vlm.run/v1/ws", "Bearer vlm-test"),
            ("wss://edge.example/v1/ws", "Bearer edge-secret"),
        ]
        assert _creates(edge) == _creates(first), "the same session.create"
    finally:
        await model.aclose()


@pytest.mark.virtual_time
async def test_llm_failed_edge_is_retried_on_the_fallback_with_the_api_key() -> None:
    edge = _FakeWS()
    edge.push_close(1013)
    model, http = _vision_llm(_redirect(), edge, _AnsweringWS(_CREATED))
    try:
        assert await _ask(model, _vision_ctx("what is this?"), max_retry=1) == ["a cup"]
        assert _opened(http)[2] == ("wss://gateway.vlm.run/v1/ws?edge=none", "Bearer vlm-test")
    finally:
        await model.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("on_edge", [True, False], ids=["edge", "gateway"])
async def test_llm_upgrade_499_is_retried_not_taken_as_a_cancel(on_edge: bool) -> None:
    async def connect(url: str, *, headers: dict[str, str], **kwargs: Any) -> Any:
        if url == "wss://gateway.vlm.run/v1/ws?edge=none":
            return _AnsweringWS(_CREATED)
        if on_edge and url == "wss://gateway.vlm.run/v1/ws":
            return _redirect()
        if not on_edge and http_session.ws_connect.call_count > 1:
            return _AnsweringWS(_CREATED)
        raise _handshake_error(url, headers, 499)

    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(side_effect=connect)
    model = vlmrun.LLM(api_key="vlm-test", http_session=http_session)
    try:
        assert await _ask(model, _vision_ctx("what is this?"), max_retry=1) == ["a cup"]
        if on_edge:
            assert _opened(http_session)[2] == (
                "wss://gateway.vlm.run/v1/ws?edge=none",
                "Bearer vlm-test",
            ), "the retry opened the gateway's fallback"
    finally:
        await model.aclose()


@pytest.mark.virtual_time
async def test_llm_fallback_named_by_an_edge_is_not_given_the_api_key() -> None:
    edge = _FakeWS(
        {
            "type": "session.redirect",
            "url": "wss://edge2.example/v1/ws",
            "client_secret": "edge-secret-2",
            "fallback": "wss://elsewhere.example/v1/ws",
        }
    )
    edge2 = _FakeWS()
    edge2.push_close(1013)
    model, http = _vision_llm(_redirect(), edge, edge2, _AnsweringWS(_CREATED))
    try:
        await _ask(model, _vision_ctx("what is this?"), max_retry=1)
        assert _opened(http)[3] == ("wss://gateway.vlm.run/v1/ws?edge=none", "Bearer vlm-test"), (
            "the retry uses the gateway's own fallback, not the one the edge named"
        )
    finally:
        await model.aclose()


def _edge_busy_by_error() -> _FakeWS:
    edge = _FakeWS()
    edge.push_error(1013, error_type="rate_limit_error", message="busy", retry_after=60)
    return edge


def _edge_busy_by_upgrade(status: int) -> Any:
    def make() -> Any:
        def fail() -> Any:
            raise aiohttp.WSServerHandshakeError(
                MagicMock(), (), status=status, headers=CIMultiDict({"Retry-After": "60"})
            )

        return fail

    return make


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    "edge",
    [_edge_busy_by_error, _edge_busy_by_upgrade(503), _edge_busy_by_upgrade(499)],
    ids=["close-1013", "upgrade-503", "upgrade-499"],
)
async def test_llm_edge_s_retry_after_does_not_hold_back_the_fallback(edge: Any) -> None:
    http, times = _opened_at(_redirect(), edge(), _AnsweringWS(_CREATED))
    model = vlmrun.LLM(api_key="vlm-test", http_session=http)
    try:
        answer = await _ask(model, _vision_ctx("what is this?"), max_retry=1, timeout=10.0)
        assert answer == ["a cup"], "the fallback answered despite the edge's 60 s retry_after"
        assert _opened(http)[2] == ("wss://gateway.vlm.run/v1/ws?edge=none", "Bearer vlm-test")
        assert times[2] - times[1] < 1, "the fallback opened without waiting for the edge"
    finally:
        await model.aclose()


@pytest.mark.virtual_time
async def test_llm_edge_s_retry_after_does_not_hold_back_the_gateway_without_a_fallback() -> None:
    redirect = _FakeWS(
        {"type": "session.redirect", "url": "wss://edge.example/v1/ws", "client_secret": "s"}
    )
    http, times = _opened_at(redirect, _edge_busy_by_error(), _AnsweringWS(_CREATED))
    model = vlmrun.LLM(api_key="vlm-test", http_session=http)
    try:
        answer = await _ask(model, _vision_ctx("what is this?"), max_retry=1, timeout=10.0)
        assert answer == ["a cup"], "the gateway answered despite the edge's 60 s retry_after"
        assert _opened(http)[2] == ("wss://gateway.vlm.run/v1/ws", "Bearer vlm-test")
        assert times[2] - times[1] < 1, "the gateway opened without waiting for the edge"
    finally:
        await model.aclose()


@pytest.mark.virtual_time
async def test_llm_fallback_s_own_retry_after_is_still_honored() -> None:
    fallback = _FakeWS()
    fallback.push_error(1013, error_type="rate_limit_error", message="busy", retry_after=6)
    http, times = _opened_at(_redirect(), _edge_busy_by_error(), fallback, _AnsweringWS(_CREATED))
    model = vlmrun.LLM(api_key="vlm-test", http_session=http)
    try:
        answer = await _ask(model, _vision_ctx("what is this?"), max_retry=2, timeout=10.0)
        assert answer == ["a cup"]
        assert _opened(http)[3] == ("wss://gateway.vlm.run/v1/ws", "Bearer vlm-test")
        assert times[3] - times[2] >= 6, "the retry opened before the gateway's retry_after"
    finally:
        await model.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    ("status", "on_edge"), [(429, False), (502, False), (503, False), (401, True)]
)
async def test_llm_failed_upgrade_keeps_the_key_out_of_logs_and_errors(
    status: int, on_edge: bool
) -> None:
    # aiohttp's handshake error keeps the request headers, Authorization included, in its repr
    async def connect(url: str, *, headers: dict[str, str], **kwargs: Any) -> Any:
        if on_edge and url == "wss://gateway.vlm.run/v1/ws":
            return _redirect()
        raise _handshake_error(url, headers, status)

    records: list[logging.LogRecord] = []
    handler = _Records(records)
    loggers = [logging.getLogger("livekit.plugins.vlmrun"), logging.getLogger("livekit.agents")]
    for logger in loggers:
        logger.addHandler(handler)
    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(side_effect=connect)
    model = vlmrun.LLM(api_key=_SENTINEL_KEY, http_session=http_session)
    errors: list[llm.LLMError] = []
    model.on("error", errors.append)
    try:
        with pytest.raises(APIError) as exc:
            await _ask(model, _vision_ctx("what is this?"), max_retry=1)
    finally:
        await model.aclose()
        for logger in loggers:
            logger.removeHandler(handler)
    formatter = logging.Formatter()
    logged = [formatter.format(r) + repr(vars(r)) for r in records]
    shown = [f"{e.error!s} {e.error!r} {vars(e.error)!r}" for e in errors]
    # the chain a traceback prints, as logging and error reporters show it
    chain: list[BaseException] = []
    cause: BaseException | None = exc.value
    while cause is not None:
        chain.append(cause)
        cause = cause.__cause__ or (None if cause.__suppress_context__ else cause.__context__)
    shown += [f"{e!s} {e!r} {vars(e)!r}" for e in chain]
    for secret in (_SENTINEL_KEY, "edge-secret"):
        assert not [t for t in logged if secret in t], "the key reached a log record"
        assert not [t for t in shown if secret in t], "the key reached an error"
    first = errors[0].error
    assert isinstance(first, APIStatusError) and first.status_code == status
    assert [e.recoverable for e in errors] == [True, False]
    assert records, "the retry was logged"


async def test_llm_waits_in_the_gateway_s_queue_for_its_session() -> None:
    ws = _AnsweringWS({"type": "session.queued", "position": 2}, _CREATED)
    model, http = _vision_llm(ws)
    try:
        assert await _ask(model, _vision_ctx("what is this?")) == ["a cup"]
        assert http.ws_connect.call_count == 1
    finally:
        await model.aclose()


@pytest.mark.virtual_time
async def test_llm_redirected_too_often_gives_up_for_this_attempt() -> None:
    model, http = _vision_llm(*[_redirect(f"wss://edge{i}.example/v1/ws") for i in range(4)])
    with pytest.raises(APIError, match="redirected the realtime session too often"):
        await _ask(model, _vision_ctx("what is this?"))
    assert http.ws_connect.call_count == 4


@pytest.mark.virtual_time
async def test_llm_handshake_that_hangs_times_out_after_conn_options_timeout() -> None:
    async def hang(*args: Any, **kwargs: Any) -> Any:
        await asyncio.Event().wait()

    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(side_effect=hang)
    model = vlmrun.LLM(api_key="vlm-test", http_session=http_session)
    loop = asyncio.get_running_loop()
    start = loop.time()
    with pytest.raises(APIError, match="connection failed"):
        await _ask(model, _vision_ctx("what is this?"), timeout=5.0)
    assert 5.0 <= loop.time() - start < 5.5


@pytest.mark.virtual_time
@pytest.mark.parametrize("opening", ["queued", "silent", "edge", "retry-after", "slow-close"])
async def test_llm_timeout_bounds_the_whole_open(opening: str) -> None:
    last = _redirect() if opening == "edge" else _FakeWS()
    sockets = [last, _FakeWS()] if opening == "edge" else [last]

    async def connect(*args: Any, **kwargs: Any) -> Any:
        if opening == "edge":
            await asyncio.sleep(3)  # within the timeout alone; the second upgrade crosses it
        return sockets.pop(0)

    async def move_up_the_queue() -> None:
        for position in range(20, 0, -1):
            last.push({"type": "session.queued", "position": position})
            await asyncio.sleep(2)

    async def slow_close() -> None:
        await asyncio.sleep(10)
        last.closed = True

    if opening == "slow-close":
        last.close = slow_close  # type: ignore[method-assign]
    http = MagicMock(spec=aiohttp.ClientSession)
    http.ws_connect = AsyncMock(side_effect=connect)
    model = vlmrun.LLM(api_key="vlm-test", http_session=http)
    queue = asyncio.create_task(move_up_the_queue()) if opening == "queued" else None
    loop = asyncio.get_running_loop()
    start = loop.time()
    if opening == "retry-after":
        model._not_before = start + 3
    try:
        with pytest.raises(APITimeoutError, match="no session within 5 s"):
            await _ask(model, _vision_ctx("what is this?"), timeout=5.0)
        assert 5.0 <= loop.time() - start < 5.5
        sockets[:] = [_AnsweringWS(_CREATED)]
        assert await _ask(model, _vision_ctx("and now?"), timeout=5.0) == ["a cup"]
        assert loop.time() - start < 8.5, "the next turn does not wait on the failed open"
        if opening == "slow-close":
            await asyncio.sleep(10)
        assert last.closed
    finally:
        if queue is not None:
            await utils.aio.cancel_and_wait(queue)
        await model.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("opening", ["redirect", "refusal"])
async def test_llm_slow_close_does_not_delay_the_open_or_outlive_aclose(opening: str) -> None:
    async def slow_close() -> None:
        await asyncio.sleep(10)

    first = _redirect() if opening == "redirect" else _refused_by_error(message="no")()
    first.close = slow_close
    model, _ = _vision_llm(first, _AnsweringWS(_CREATED))
    loop = asyncio.get_running_loop()
    start = loop.time()
    if opening == "redirect":
        assert await _ask(model, _vision_ctx("what is this?")) == ["a cup"]
    else:
        with pytest.raises(APIError, match="refused"):
            await _ask(model, _vision_ctx("what is this?"))
    assert loop.time() - start < 1
    await model.aclose()
    assert loop.time() - start < 2
    assert not [t for t in asyncio.all_tasks() if "close_soon" in t.get_name()]


async def test_llm_turn_cancelled_while_opening_closes_its_socket() -> None:
    ws = _FakeWS({"type": "session.queued", "position": 2})
    model, _ = _vision_llm(ws, _AnsweringWS(_CREATED))
    turn = asyncio.create_task(_ask(model, _vision_ctx("what is this?")))
    await _until(lambda: ws.inbox.empty() and _creates(ws))
    await utils.aio.cancel_and_wait(turn)
    try:
        assert await _ask(model, _vision_ctx("and now?")) == ["a cup"], "the lock is free"
        assert ws.closed
    finally:
        await model.aclose()


# the cancel lands at each step of the event's way to the turn
@pytest.mark.virtual_time
@pytest.mark.parametrize("steps", range(6))
@pytest.mark.parametrize("waiting_for", ["queue", "read slot"])
async def test_llm_cancel_as_an_event_arrives_frees_the_lock(waiting_for: str, steps: int) -> None:
    in_queue = waiting_for == "queue"
    ws = _FakeWS({"type": "session.queued", "position": 2} if in_queue else _CREATED)
    model, _ = _vision_llm(ws, _AnsweringWS(_CREATED))
    loop = asyncio.get_running_loop()
    try:
        if not in_queue:
            with pytest.raises(APITimeoutError, match="did not reply"):
                await _ask(model, _vision_ctx("what is this?"), timeout=2.0)
        turn = model.chat(chat_ctx=_vision_ctx("and now?"))
        await asyncio.sleep(1)
        assert model._lock.locked()
        ws.push({"type": "session.queued", "position": 1} if in_queue else _reply_delta(0, "late"))
        for _ in range(steps):
            await asyncio.sleep(0)
        start = loop.time()
        await turn.aclose()
        assert loop.time() - start < 1, "the turn exits without another event"
        assert not model._lock.locked()
        if in_queue:
            assert await _ask(model, _vision_ctx("and then?")) == ["a cup"]
            assert ws.closed
    finally:
        await model.aclose()


@pytest.mark.virtual_time
async def test_llm_edge_that_never_answers_is_retried_on_the_fallback() -> None:
    model, http = _vision_llm(_redirect(), _FakeWS(), _AnsweringWS(_CREATED))
    try:
        answer = await _ask(model, _vision_ctx("what is this?"), max_retry=1, timeout=5.0)
        assert answer == ["a cup"]
        assert _opened(http)[2] == ("wss://gateway.vlm.run/v1/ws?edge=none", "Bearer vlm-test")
    finally:
        await model.aclose()


@pytest.mark.virtual_time
async def test_llm_error_without_a_close_is_reported_when_the_open_times_out() -> None:
    ws = _FakeWS()
    ws.push_error(None, error_type="rate_limit_error", message="busy")
    model, _ = _vision_llm(ws)
    try:
        with pytest.raises(APIError, match="busy"):
            await _ask(model, _vision_ctx("what is this?"), timeout=2.0)
    finally:
        await model.aclose()


async def test_llm_aclose_during_a_turn_opens_no_new_session() -> None:
    first = _FakeWS(_CREATED)
    model, http = _vision_llm(first, _AnsweringWS(_CREATED))
    turn = asyncio.create_task(_ask(model, _vision_ctx("what is this?"), max_retry=1))
    await _until(lambda: _frames(first))
    await model.aclose()
    with pytest.raises(APIError, match="closed"):
        await asyncio.wait_for(turn, 1)
    assert http.ws_connect.call_count == 1 and model._session is None


async def test_llm_failed_send_leaves_no_unretrieved_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import gc

    ws = _FakeWS(_CREATED)

    async def send_and_fail(data: bytes) -> None:
        ws.sent.append(data)
        raise ConnectionResetError("closing transport")

    ws.send_bytes = send_and_fail  # type: ignore[method-assign]
    model, _ = _vision_llm(ws)
    with pytest.raises(APIError, match="failed to send"):
        await _ask(model, _vision_ctx("what is this?"))
    ws.push_drop()
    await _until(lambda: model._session is not None and not model._session.alive)
    await model.aclose()
    gc.collect()
    await asyncio.sleep(0)
    assert "exception was never retrieved" not in caplog.text


@pytest.mark.virtual_time
async def test_llm_session_that_ends_while_a_turn_keeps_to_max_fps_is_reopened() -> None:
    first = _AnsweringWS({**_CREATED, "max_fps": 1.0})
    model, http = _vision_llm(first, _AnsweringWS(_CREATED, answers=("a mug",)))
    try:
        await _ask(model, _vision_ctx("what is this?"))
        second = asyncio.create_task(_ask(model, _vision_ctx("and now?"), max_retry=1))
        await asyncio.sleep(0.5)
        first.push_close(1000, "idle")
        assert await asyncio.wait_for(second, 3) == ["a mug"]
        assert len(_frames(first)) == 1, "no frame went to the ended session"
    finally:
        await model.aclose()


@pytest.mark.parametrize(
    ("image", "match"),
    [
        ("data:image/png;base64,not-base64!", "could not read the image"),
        (f"data:image/png;base64,{base64.b64encode(b'not an image').decode()}", "could not"),
        (_jpeg_url(b""), "could not read the image"),
        (_jpeg_url(b"not an image"), "could not read the image"),
        (_jpeg_url(_jpeg(64)[:-20]), "could not read the image"),
    ],
    ids=["not-base64", "not-an-image", "empty-jpeg", "corrupt-jpeg", "truncated-jpeg"],
)
async def test_llm_unreadable_image_fails_without_a_retry(image: str, match: str) -> None:
    model, http = _vision_llm()
    with pytest.raises(APIError, match=match) as exc:
        await _ask(model, _vision_ctx("what is this?", image=image), max_retry=3)
    assert not exc.value.retryable
    http.ws_connect.assert_not_called()


async def test_llm_malformed_gateway_message_is_an_api_error() -> None:
    ws = _FakeWS({"type": "session.redirect", "fallback": "wss://x"})
    model, _ = _vision_llm(ws)
    with pytest.raises(APIError, match="session failed"):
        await _ask(model, _vision_ctx("what is this?"))


async def test_llm_turn_retried_after_aclose_opens_no_new_session() -> None:
    first = _FakeWS(_CREATED)
    model, http = _vision_llm(first, _AnsweringWS(_CREATED))
    turn = asyncio.create_task(_ask(model, _vision_ctx("what is this?"), max_retry=1))
    await _until(lambda: _frames(first))
    await asyncio.sleep(0)  # the reader starts, so its end fails the turn as retryable
    await model.aclose()
    with pytest.raises(APIError, match="vlmrun.LLM is closed"):
        await asyncio.wait_for(turn, 1)
    assert http.ws_connect.call_count == 1 and model._session is None


async def test_llm_session_opened_after_aclose_is_closed() -> None:
    release = asyncio.Event()
    ws = _AnsweringWS(_CREATED)

    async def slow_connect(*args: Any, **kwargs: Any) -> Any:
        await release.wait()
        return ws

    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(side_effect=slow_connect)
    model = vlmrun.LLM(api_key="vlm-test", http_session=http_session)
    turn = asyncio.create_task(_ask(model, _vision_ctx("what is this?"), max_retry=1))
    await _until(lambda: http_session.ws_connect.called)
    await model.aclose()
    release.set()
    with pytest.raises(APIError, match="vlmrun.LLM is closed"):
        await asyncio.wait_for(turn, 1)
    assert ws.closed and model._session is None and http_session.ws_connect.call_count == 1


async def test_llm_bad_gateway_url_is_not_retried() -> None:
    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(side_effect=lambda *a, **k: _refused_upgrade(404)())
    model = vlmrun.LLM(api_key="vlm-test", http_session=http_session)
    with pytest.raises(APIStatusError) as exc:
        await _ask(model, _vision_ctx("what is this?"), max_retry=3)
    assert exc.value.status_code == 404 and not exc.value.retryable
    assert http_session.ws_connect.call_count == 1


async def test_llm_reads_a_data_url_with_line_breaks() -> None:
    png = _PIXEL.partition(",")[2]
    wrapped = "data:image/png;base64," + "\n".join(png[i : i + 20] for i in range(0, len(png), 20))
    ws = _AnsweringWS(_CREATED)
    model, _ = _vision_llm(ws)
    try:
        assert await _ask(model, _vision_ctx("what is this?", image=wrapped)) == ["a cup"]
    finally:
        await model.aclose()


@pytest.mark.virtual_time
@pytest.mark.no_concurrent
async def test_llm_in_an_agent_session_reads_the_stt_transcript_with_the_frame() -> None:
    from .fake_session import FakeActions, create_session, run_session

    class Vision(Agent):
        async def on_user_turn_completed(
            self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
        ) -> None:
            new_message.content.append(llm.ImageContent(image=_frame()))

    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "what am I holding?")
    actions.add_llm("A red cup.")
    actions.add_tts(1.0)
    # a preemptive generation would run before on_user_turn_completed adds the frame
    session = create_session(actions, turn_handling={"preemptive_generation": {"enabled": False}})
    ws = _AnsweringWS(_CREATED, answers=("A red cup.",))
    model, _ = _vision_llm(ws)
    replies: list[str] = []
    session.on(
        "conversation_item_added",
        lambda ev: (
            ev.item.type == "message"
            and ev.item.role == "assistant"
            and replies.append(ev.item.text_content or "")
        ),
    )
    await asyncio.wait_for(
        run_session(session, Vision(instructions="Answer about the camera.", llm=model)), 60
    )
    await model.aclose()
    assert _creates(ws)[0]["prompt"] == "Answer about the camera.\nUser: what am I holding?", (
        "the STT transcript reaches the model with the frame"
    )
    assert len(_frames(ws)) == 1
    assert replies == ["A red cup."]


@pytest.mark.virtual_time
@pytest.mark.no_concurrent
async def test_llm_agent_session_outlives_turns_without_an_image(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from .fake_session import FakeActions, create_session, run_session

    class CameraOff(Agent):
        async def on_enter(self) -> None:
            self.session.generate_reply(instructions="Greet the user.")

    turns = 6  # AgentSession closes on the fourth final error in a row
    actions = FakeActions()
    for i in range(turns):
        actions.add_user_speech(0.5 + 5 * i, 2.5 + 5 * i, f"question {i}")
    session = create_session(actions, turn_handling={"preemptive_generation": {"enabled": False}})
    model, http = _vision_llm()
    closed: list[CloseReason] = []
    session.on("close", lambda ev: closed.append(ev.reason))
    agent = CameraOff(instructions="Answer about the camera.", llm=model)
    await asyncio.wait_for(run_session(session, agent), 120)
    await model.aclose()
    assert closed == [CloseReason.USER_INITIATED], "only run_session closed it"
    asked = [m.text_content for m in agent.chat_ctx.messages() if m.role == "user"]
    assert asked == [f"question {i}" for i in range(turns)]
    assert len(_no_image_warnings(caplog)) == 1
    http.ws_connect.assert_not_called()


@pytest.mark.virtual_time
@pytest.mark.no_concurrent
@pytest.mark.parametrize(
    ("image", "error"),
    [
        ("https://example.com/a.jpg", "cannot fetch a URL"),
        ("data:image/png;base64,not-base64!", "could not read the image"),
        (_jpeg_url(b"not an image"), "could not read the image"),
        (None, "larger than VLM Run accepts"),
    ],
    ids=["url", "undecodable", "corrupt-jpeg", "too-large"],
)
async def test_llm_agent_session_outlives_an_unusable_image(
    image: str | None, error: str, caplog: pytest.LogCaptureFixture
) -> None:
    from .fake_session import FakeActions, create_session, run_session

    class OneBadImage(Agent):
        async def on_user_turn_completed(
            self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
        ) -> None:
            if new_message.text_content == "question 0":
                new_message.content.append(llm.ImageContent(image=image or _frame()))

    turns = 6  # AgentSession closes on the fourth final error in a row
    actions = FakeActions()
    for i in range(turns):
        actions.add_user_speech(0.5 + 5 * i, 2.5 + 5 * i, f"question {i}")
    session = create_session(actions, turn_handling={"preemptive_generation": {"enabled": False}})
    model, _ = _vision_llm(_FakeWS({**_CREATED, "max_frame_bytes": 1}))
    errors: list[str] = []
    model.on("error", lambda ev: errors.append(str(ev.error)))
    closed: list[CloseReason] = []
    session.on("close", lambda ev: closed.append(ev.reason))
    agent = OneBadImage(instructions="Answer about the camera.", llm=model)
    await asyncio.wait_for(run_session(session, agent), 120)
    await model.aclose()
    assert closed == [CloseReason.USER_INITIATED], "only run_session closed it"
    asked = [m.text_content for m in agent.chat_ctx.messages() if m.role == "user"]
    assert asked == [f"question {i}" for i in range(turns)]
    assert len(errors) == 1 and error in errors[0], "only the image's own turn fails"
    assert len(_unusable_image_warnings(caplog)) == 1


@pytest.mark.virtual_time
@pytest.mark.no_concurrent
async def test_llm_agent_session_outlives_reprompts_about_an_unusable_image(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model, http = _vision_llm()
    errors: list[str] = []
    model.on("error", lambda ev: errors.append(str(ev.error)))
    session = AgentSession(llm=model)
    closed: list[CloseReason] = []
    session.on("close", lambda ev: closed.append(ev.reason))
    await session.start(Agent(instructions="Answer about the camera."))
    bad = llm.ImageContent(image="https://example.com/a.jpg")
    await session.generate_reply(
        user_input=llm.ChatMessage(role="user", content=["what is this?", bad])
    )
    for _ in range(5):  # AgentSession closes on the fourth final error in a row
        await session.generate_reply(instructions="Ask if the user is still there.")
    assert not closed
    await session.aclose()
    await model.aclose()
    assert closed == [CloseReason.USER_INITIATED]
    assert len(errors) == 1 and "cannot fetch a URL" in errors[0], "one image raises once"
    assert len(_unusable_image_warnings(caplog)) == 1
    http.ws_connect.assert_not_called()


async def test_llm_unusable_earlier_image_hides_no_other_error_and_opens_no_more_sessions(
    caplog: pytest.LogCaptureFixture,
) -> None:
    small = _FakeWS({**_CREATED, "max_frame_bytes": 1})
    model, http = _vision_llm(_refused_by_error(message="no")(), small, _AnsweringWS(_CREATED))
    ctx = _vision_ctx("what is this?")
    ctx.add_message(role="user", content="and now?")
    try:
        with pytest.raises(APIError, match="refused"):
            await _ask(model, ctx)
        assert await _ask(model, ctx) == []
        small.push_close(1000, "idle")
        await _until(lambda: model._session is not None and not model._session.alive)
        assert await _ask(model, ctx) == []
        assert http.ws_connect.call_count == 2
        assert len(_unusable_image_warnings(caplog)) == 1
        ctx.add_message(role="user", content=["and this?", llm.ImageContent(image=_frame())])
        assert await _ask(model, ctx) == ["a cup"], "a new image is read"
    finally:
        await model.aclose()
