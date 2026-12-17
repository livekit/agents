from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest
import yarl
from multidict import CIMultiDict, CIMultiDictProxy

from livekit import rtc
from livekit.agents import Agent, AgentSession, APIError, APIStatusError, llm, utils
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


@pytest.mark.parametrize(
    ("seconds", "ok"), [(-1.0, False), (60.5, False), (60.0, True), (None, True)]
)
def test_realtime_transcript_context_is_0_to_60_or_none(seconds: float | None, ok: bool) -> None:
    if ok:
        vlmrun.RealtimeModel(api_key="vlm-test", transcript_context=seconds)
        return
    with pytest.raises(ValueError, match="0 to 60"):
        vlmrun.RealtimeModel(api_key="vlm-test", transcript_context=seconds)


async def test_realtime_audio_goes_out_as_16khz_mono_pcm16_chunks() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    left, right = (1000).to_bytes(2, "little"), (3000).to_bytes(2, "little")
    try:
        await _until(lambda: sess._connected.is_set())
        sess.push_audio(rtc.AudioFrame((left + right) * 1600, 16000, 2, 1600))
        await _until(lambda: _appended(ws))
        assert _appended(ws) == [(2000).to_bytes(2, "little") * 1600], (
            "100 ms of stereo becomes one 100 ms chunk of the channels averaged"
        )
        sess.push_audio(rtc.AudioFrame(b"\x01\x00" * 800, 16000, 1, 800))
        for _ in range(5):
            await asyncio.sleep(0)
        assert len(_appended(ws)) == 1, "50 ms waits for a full 100 ms chunk"
        sess.commit_audio()
        await _until(lambda: len(_appended(ws)) == 2)
        assert _appended(ws)[1] == b"\x01\x00" * 800, "commit_audio sends the partial chunk"
    finally:
        await sess.aclose()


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


@pytest.mark.parametrize(
    "open_",
    [
        _refused_by_error(error_type="authentication_error", message="needs a key"),
        _refused_by_error(
            error_type="rate_limit_error", message="daily sessions spent", retry_after=36000
        ),
        _refused_upgrade(401),
        _refused_upgrade(403),
    ],
    ids=["auth-error", "daily-cap-1008", "upgrade-401", "upgrade-403"],
)
async def test_realtime_refusal_at_open_ends_the_session(open_: Any) -> None:
    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(side_effect=lambda *a, **k: open_())
    sess = vlmrun.RealtimeModel(api_key="vlm-test", http_session=http_session).session()
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    sess.push_video(_frame())
    try:
        await _until(lambda: errors)
        with pytest.raises(llm.RealtimeError, match="not open"):
            await asyncio.wait_for(sess.generate_reply(), 1)
        assert http_session.ws_connect.call_count == 1, "not retried"
        assert [e.recoverable for e in errors] == [False]
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    ("close", "event", "earliest", "latest"),
    [
        (1013, {"error_type": "rate_limit_error", "message": "sessions are all open"}, 0, 3),
        (1013, {"error_type": "capacity_error", "message": "full", "retry_after": 20}, 19, 21),
        (1013, {"error_type": "capacity_error", "message": "full", "retry_after": 5000}, 299, 301),
        # an error at open is followed by the close that says what to do; without one, the
        # open is retried through the count once the wait for it ends
        (None, {"error_type": "rate_limit_error", "message": "sessions are all open"}, 4, 7),
    ],
    ids=["backoff", "retry-after", "retry-after-capped-300s", "no-close"],
)
async def test_realtime_try_later_at_open_is_retried(
    close: int | None, event: dict[str, Any], earliest: float, latest: float
) -> None:
    full, opened = _FakeWS(), _FakeWS(_CREATED)
    full.push_error(close, **event)
    sess, http = _realtime(full, opened)
    errors: list[llm.RealtimeModelError] = []
    reconnected: list[Any] = []
    sess.on("error", errors.append)
    sess.on("session_reconnected", reconnected.append)
    try:
        if earliest:
            await asyncio.sleep(earliest)
            assert http.ws_connect.call_count == 1, f"waits {earliest} s or more"
        await asyncio.sleep(latest - earliest)
        assert http.ws_connect.call_count == 2 and sess._connected.is_set()
        assert [e.recoverable for e in errors] == [True]
        assert reconnected, "session_reconnected after a try-later retry"
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_connection_errors_stop_after_max_retry() -> None:
    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(side_effect=aiohttp.ClientConnectionError("refused"))
    sess = vlmrun.RealtimeModel(
        api_key="vlm-test",
        http_session=http_session,
        conn_options=APIConnectOptions(max_retry=2, retry_interval=1.0),
    ).session()
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await asyncio.sleep(10)
        assert http_session.ws_connect.call_count == 3, "one try and two retries"
        assert [e.recoverable for e in errors] == [True, True, False]
        assert "after 2 retries" in str(errors[-1].error)
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    ("end", "reopens", "error"),
    [
        ("drop", True, "closed"),
        ((1000, "expired"), True, None),
        ("not json", True, "failed"),
        ((1008, "bad secret"), False, "closed"),
        ((1000, "spent"), False, "closed"),
    ],
    ids=["dropped-1006", "1000-expired", "unexpected-failure", "1008", "1000-spent"],
)
async def test_realtime_session_end_reopens_unless_refused(
    end: Any, reopens: bool, error: str | None
) -> None:
    first, second = _FakeWS(_CREATED), _FakeWS(_CREATED)
    sess, http = _realtime(first, second)
    errors: list[llm.RealtimeModelError] = []
    reconnected: list[Any] = []
    sess.on("error", errors.append)
    sess.on("session_reconnected", reconnected.append)
    try:
        await _until(lambda: sess._connected.is_set())
        await asyncio.sleep(10)
        if end == "drop":
            first.push_drop()
        elif end == "not json":
            first.inbox.put_nowait(SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data="not json"))
        else:
            first.push_close(*end)
        await asyncio.sleep(3)
        if reopens:
            assert http.ws_connect.call_count == 2 and second.sent and not second.closed
            assert reconnected
            assert all(e.recoverable for e in errors)
        else:
            assert http.ws_connect.call_count == 1
            assert [e.recoverable for e in errors] == [False]
        if error is None:
            assert not errors, "a session that ran its course is not an error"
        else:
            assert error in str(errors[0].error)
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("end", ["expired", "dropped"])
async def test_realtime_retry_count_resets_after_a_clean_session(end: str) -> None:
    # two failed opens, two sessions that run and end, then one failed open: with max_retry=2
    # the last failure is the first since a session ran cleanly, so it is retried
    expiring = [_FakeWS(_CREATED), _FakeWS(_CREATED)]
    last = _FakeWS(_CREATED)
    refused = aiohttp.ClientConnectionError("refused")
    sess, http = _realtime(
        refused,
        refused,
        expiring[0],
        expiring[1],
        refused,
        last,
        conn_options=APIConnectOptions(max_retry=2, retry_interval=1.0),
    )
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        for ws in expiring:
            await asyncio.sleep(5)
            assert ws.sent and not ws.closed
            await asyncio.sleep(60)
            if end == "expired":
                ws.push_close(1000, "expired")
            else:
                ws.push_drop()
        await asyncio.sleep(10)
        assert http.ws_connect.call_count == 6
        assert last.sent and not last.closed
        assert all(e.recoverable for e in errors), "a long call is not killed by old failures"
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_idle_close_reopens_on_audio_and_keeps_the_waking_audio() -> None:
    first, second = _FakeWS(_CREATED), _FakeWS()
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
        sess.push_audio(_speech_100ms())
        await asyncio.sleep(1)
        assert http.ws_connect.call_count == 2 and not sess._connected.is_set()
        second.push(_CREATED)
        await _until(lambda: _appended(second))
        assert _appended(second) == [b"\x01\x00" * 1600], "the waking audio is not lost"
        assert reconnected
    finally:
        await sess.aclose()


@pytest.mark.virtual_time
async def test_realtime_reply_times_out_while_opening_and_aclose_fails_the_next() -> None:
    async def hang(*args: Any, **kwargs: Any) -> Any:
        await asyncio.Event().wait()

    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(side_effect=hang)
    sess = vlmrun.RealtimeModel(api_key="vlm-test", http_session=http_session).session()
    sess.push_video(_frame())
    loop = asyncio.get_running_loop()
    started = loop.time()
    with pytest.raises(llm.RealtimeError, match="timed out after 10 s"):
        await sess.generate_reply()
    assert loop.time() - started == pytest.approx(10.0, abs=0.5)
    sess.push_video(_frame())
    fut = sess.generate_reply()
    await asyncio.sleep(0)
    await sess.aclose()
    assert fut.done()
    with pytest.raises(llm.RealtimeError, match="closed"):
        fut.result()


async def test_realtime_frame_errors_end_the_reply_and_session_errors_do_not() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    sess.push_video(_frame())
    try:
        dropped = await sess.generate_reply()
        ws.push({"type": "frame.dropped", "frame": 1, "inflight": 1, "reason": "busy"})
        assert await _texts(dropped) == [""], "frame.dropped ends its reply"
        unreadable = await asyncio.wait_for(sess.generate_reply(), 1)
        ws.push({"type": "error", "error_type": "invalid_request_error", "message": "bad chunk"})
        ws.push({"type": "error", "frame": 2, "message": "frame unreadable"})
        assert await _texts(unreadable) == [""], "a frame's error ends its reply"
        await _until(lambda: len(errors) == 3)
        assert "busy" in str(errors[0].error)
        assert "bad chunk" in str(errors[1].error)
        assert "frame unreadable" in str(errors[2].error)
        assert all(e.recoverable for e in errors)
        assert sess._connected.is_set(), "an error event does not end the session"
    finally:
        await sess.aclose()


@pytest.mark.parametrize("audio_input", [False, True])
async def test_realtime_opens_gemma_with_a_bearer_key_and_audio_off_by_default(
    audio_input: bool, caplog: pytest.LogCaptureFixture
) -> None:
    # the gateway reads audio in a session.create without `audio`; none is sent
    ws = _FakeWS(_CREATED)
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
            assert "audio" not in create, "`audio: false` would refuse session.update"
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


async def test_realtime_frames_only_model_opens_without_audio_by_default(
    caplog: pytest.LogCaptureFixture,
) -> None:
    opened = _FakeWS({**_CREATED, "audio": None})
    sess, http = _realtime(opened, model="geopavlakos/hamer", audio_input=False)
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await _until(lambda: sess._connected.is_set())
        assert http.ws_connect.call_count == 1
        assert "audio" not in opened.sent[0]
        assert not errors
        assert not [r for r in caplog.records if r.levelname == "WARNING"]
        assert not sess.realtime_model.capabilities.user_transcription
        assert not sess.realtime_model.capabilities.mutable_instructions, (
            "session.created without `audio` marks a model that takes no session.update"
        )
        sess.push_audio(rtc.AudioFrame(b"\x01\x00" * 1600, 16000, 1, 1600))
        await asyncio.sleep(0)
        assert len(opened.sent) == 1, "no audio goes to a model that reads frames only"
    finally:
        await sess.aclose()


async def test_realtime_audio_input_on_a_model_created_without_audio_is_an_error() -> None:
    opened = _FakeWS({**_CREATED, "audio": None})
    sess, http = _realtime(opened, _FakeWS(_CREATED), model="geopavlakos/hamer", audio_input=True)
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await _until(lambda: errors)
        await _until(lambda: sess._main_atask.done())
        assert http.ws_connect.call_count == 1
        assert "audio" in opened.sent[0]
        assert opened.closed
        assert len(errors) == 1 and not errors[0].recoverable
        message = str(errors[0].error)
        assert "geopavlakos/hamer does not hear audio" in message
        assert "audio_input=False" in message
        assert not sess._connected.is_set()
    finally:
        await sess.aclose()


async def test_realtime_audio_input_on_a_frames_only_model_is_an_error() -> None:
    refused = _FakeWS()
    refused.push_error(
        1008,
        error_type="invalid_request_error",
        message="geopavlakos/hamer reads frames only: it takes no input or audio",
    )
    sess, http = _realtime(refused, _FakeWS(_CREATED), model="geopavlakos/hamer")
    errors: list[llm.RealtimeModelError] = []
    sess.on("error", errors.append)
    try:
        await _until(lambda: errors)
        await _until(lambda: sess._main_atask.done())
        assert http.ws_connect.call_count == 1, "not reopened without audio"
        assert "audio" in refused.sent[0]
        assert len(errors) == 1 and not errors[0].recoverable
        message = str(errors[0].error)
        assert "geopavlakos/hamer does not hear audio" in message
        assert "audio_input=False" in message
        assert not sess._connected.is_set()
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


async def test_realtime_frames_only_model_logs_dropped_instructions_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ws = _FakeWS({**_CREATED, "audio": None})
    sess, _ = _realtime(ws, model="some/frames-model", audio_input=False)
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
        await sess.update_chat_ctx(llm.ChatContext.empty())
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


async def test_realtime_first_typed_question_in_a_standalone_session_goes_with_the_reply() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    await sess.update_instructions("Answer about the camera.")
    sess.push_video(_frame())
    try:
        ctx = sess.chat_ctx
        # a coarse clock (15.6 ms on Windows before Python 3.13) gives it the session's time
        ctx.add_message(
            role="user", content="What color is the plate?", created_at=sess._created_at
        )
        await sess.update_chat_ctx(ctx)
        await sess.generate_reply()
        assert ws.sent[1] == {
            "type": "session.update",
            "prompt": "Answer about the camera.\nUser: What color is the plate?",
        }, "the question in the session's first update is typed input"
    finally:
        await sess.aclose()


async def test_realtime_history_seeded_in_the_session_s_clock_tick_is_not_typed_input() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    history = llm.ChatContext.empty()
    history.add_message(
        role="user", content="What color was the plate?", created_at=sess._created_at
    )
    history.add_message(role="assistant", content="Blue.", created_at=sess._created_at)
    sess.push_video(_frame())
    try:
        await sess._update_session(instructions="Answer about the camera.", chat_ctx=history)
        await sess.generate_reply(instructions="Greet the user.")
        assert ws.sent[1] == {
            "type": "session.update",
            "prompt": "Answer about the camera.\nGreet the user.",
        }, "the agent's context is history, whatever its timestamps"
        assert sess.chat_ctx.items[-1].text_content == "Blue.", "the history is recorded"
    finally:
        await sess.aclose()


async def test_realtime_history_older_than_the_session_is_not_typed_input() -> None:
    history = llm.ChatContext.empty()
    history.add_message(role="user", content="What color was the plate?")
    history.add_message(role="assistant", content="Blue.")
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    await sess.update_instructions("Answer about the camera.")
    sess.push_video(_frame())
    try:
        await sess.update_chat_ctx(history)
        await sess.generate_reply(instructions="Greet the user.")
        assert ws.sent[1] == {
            "type": "session.update",
            "prompt": "Answer about the camera.\nGreet the user.",
        }, "the old user message is not sent as typed input"
        ws.push(_reply_delta(0, "Hi."))
        await _until(lambda: not sess._replies)
        ctx = sess.chat_ctx
        ctx.add_message(role="user", content="And the cup?")
        await sess.update_chat_ctx(ctx)
        await sess.generate_reply()
        assert ws.sent[3] == {
            "type": "session.update",
            "prompt": "Answer about the camera.\nUser: And the cup?",
        }, "a message added after the history is typed input"
    finally:
        await sess.aclose()


@pytest.mark.parametrize(
    ("fallback", "same_tick"),
    # with the fallback adapter, the first session is seeded through the public
    # update_chat_ctx, so only the clock tells its history apart
    [(False, False), (True, False), (False, True)],
)
async def test_realtime_agent_history_is_not_typed_input_at_start_or_after_a_handoff(
    fallback: bool, same_tick: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    history = llm.ChatContext.empty()
    history.add_message(role="user", content="What color was the plate?")
    history.add_message(role="assistant", content="Blue.")
    if same_tick:
        tick = history.items[0].created_at
        clock = SimpleNamespace(time=lambda: tick, perf_counter=time.perf_counter)
        monkeypatch.setattr(vlmrun.realtime.realtime_model, "time", clock)
    ws1, ws2 = _FakeWS(_CREATED), _FakeWS(_CREATED)
    http_session = MagicMock(spec=aiohttp.ClientSession)
    http_session.ws_connect = AsyncMock(side_effect=[ws1, ws2])

    def wrap(model: vlmrun.RealtimeModel) -> llm.RealtimeModel:
        return llm.RealtimeModelFallbackAdapter([model]) if fallback else model

    model = vlmrun.RealtimeModel(api_key="vlm-test", http_session=http_session)
    session: AgentSession = AgentSession(llm=wrap(model))

    def vlmrun_session() -> Any:
        rt = session._activity.realtime_llm_session if session._activity else None
        return rt._active if fallback else rt

    try:
        await session.start(Agent(instructions="Answer about the camera.", chat_ctx=history))
        first = vlmrun_session()
        assert isinstance(first, vlmrun.RealtimeSession)
        assert first.chat_ctx.items[-1].text_content == "Blue.", "the history is recorded"
        assert first._user_text is None, "the history at start is not typed input"

        # a handoff to the same llm reuses its session, so the new agent gets its own model
        model2 = vlmrun.RealtimeModel(api_key="vlm-test", http_session=http_session)
        session.update_agent(
            Agent(
                instructions="Answer briefly.",
                llm=wrap(model2),
                chat_ctx=session.current_agent.chat_ctx,
            )
        )
        assert session._update_activity_atask is not None
        await asyncio.wait_for(session._update_activity_atask, 1)
        second = vlmrun_session()
        assert isinstance(second, vlmrun.RealtimeSession)
        assert second is not first, "the handoff opened a new session"
        await _until(lambda: second._ws is not None)
        assert second._ws is ws2, "the new session has its own connection"
        assert http_session.ws_connect.call_count == 2
        texts = [item.text_content for item in second.chat_ctx.items if item.type == "message"]
        assert "What color was the plate?" in texts, "the new session holds the history"
        assert second._user_text is None, "the history after a handoff is not typed input"
    finally:
        await session.aclose()


async def test_realtime_typed_message_is_dropped_with_a_failed_reply() -> None:
    ws = _FakeWS(_CREATED)
    sess, _ = _realtime(ws)
    await sess.update_instructions("Answer about the camera.")
    try:
        await sess.update_chat_ctx(llm.ChatContext.empty())
        ctx = sess.chat_ctx
        ctx.add_message(role="user", content="What color is the plate?")
        await sess.update_chat_ctx(ctx)
        with pytest.raises(llm.RealtimeError, match="video frame"):
            await asyncio.wait_for(sess.generate_reply(), 1)
        sess.push_video(_frame())
        await sess.generate_reply()
        prompts = [m["prompt"] for m in ws.sent if isinstance(m, dict) and "prompt" in m]
        assert all("User:" not in p for p in prompts), (
            "the typed message went with the reply that failed, not a later one"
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


async def test_llm_without_an_image_fails_at_once_and_names_the_fix() -> None:
    model, http = _vision_llm()
    ctx = ChatContext()
    ctx.add_message(role="user", content="what is this?")
    with pytest.raises(APIError, match="on_user_turn_completed") as exc:
        await _ask(model, ctx, max_retry=3)
    assert not exc.value.retryable
    http.ws_connect.assert_not_called()


@pytest.mark.parametrize("answered", [True, False])
async def test_llm_never_answers_with_an_earlier_turn_s_frame(answered: bool) -> None:
    model, http = _vision_llm()
    ctx = _vision_ctx("what is this?")
    ctx.add_message(role="assistant", content="a cup")
    if not answered:
        # what a preemptive generation sends: the new words, before the hook adds the frame
        ctx.add_message(role="user", content="and now?")
    with pytest.raises(APIError, match="preemptive generation"):
        await _ask(model, ctx)
    http.ws_connect.assert_not_called()


async def test_llm_refuses_an_image_url_it_would_have_to_fetch() -> None:
    model, http = _vision_llm()
    with pytest.raises(APIError, match="data: URL") as exc:
        await _ask(model, _vision_ctx("what is this?", image="https://example.com/a.jpg"))
    assert not exc.value.retryable
    http.ws_connect.assert_not_called()


async def test_llm_sends_a_data_url_image_as_jpeg() -> None:
    jpeg = utils.images.encode(_frame(), utils.images.EncodeOptions(format="JPEG"))
    jpeg_url = f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode()}"
    ws = _AnsweringWS(_CREATED, answers=("a pixel", "a frame"))
    model, _ = _vision_llm(ws)
    try:
        await _ask(model, _vision_ctx("what is this?", image=_PIXEL))
        await _ask(model, _vision_ctx("and this?", image=jpeg_url))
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
    ],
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
