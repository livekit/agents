from __future__ import annotations

import asyncio
import base64
import json

import httpx2 as httpx
import pytest

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
)
from livekit.agents.types import NOT_GIVEN, USERDATA_TIMED_TRANSCRIPT
from livekit.plugins.speechify import tts as sfy_tts

pytestmark = pytest.mark.unit

_PCM = b"\x00\x7f" * (24000 * 2)  # 0.5s of 24 kHz mono PCM silence
_AUDIO = base64.b64encode(_PCM).decode("ascii")


def _word(value: str, start_time: float | None, end_time: float | None) -> dict:
    return {
        "type": "word",
        "value": value,
        "start": 0,
        "end": len(value),
        "start_time": start_time,
        "end_time": end_time,
    }


_EVENTS: list[dict] = [
    {"type": "speech.chunk", "audio": _AUDIO, "speech_marks": [_word("Hello", 0, 320.0)]},
    {"type": "speech.chunk", "speech_marks": [_word("world", 340.0, 700.0)]},
    {"type": "speech.done", "billable_characters_count": 11, "audio_duration_ms": 700},
]


def _voice(voice_id: str, gender: str, *models: str) -> dict:
    return {
        "id": voice_id,
        "display_name": voice_id,
        "gender": gender,
        "locale": "en-US",
        "models": [{"name": m, "languages": []} for m in models],
        "type": "shared",
    }


class _SSE(httpx.AsyncByteStream):
    def __init__(self, events: list[dict]) -> None:
        self._events = events
        self.read_to_end = False

    async def __aiter__(self):  # type: ignore[no-untyped-def]
        for event in self._events:
            yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
        self.read_to_end = True


class _FakeAPI:
    """Answers the way the Speechify API does, and keeps what it was sent."""

    def __init__(self, events: list[dict] = _EVENTS) -> None:
        self.requests: list[httpx.Request] = []
        self.sse = _SSE(events)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == "/v1/audio/stream/with-timestamps":
            return httpx.Response(
                200, stream=self.sse, headers={"Content-Type": "text/event-stream"}
            )
        if path == "/v1/audio/speech":
            return httpx.Response(200, json={"audio_data": _AUDIO, "speech_marks": {"chunks": []}})
        assert path == "/v1/voices"
        if request.url.params.get("cursor") == "page-2":
            last = [_voice("sam", "not_specified", "simba-3.0")]
            return httpx.Response(200, json={"voices": last, "has_more": False})
        first = [_voice("dominic_32", "male", "simba-3.2", "simba-3.5")]
        return httpx.Response(
            200, json={"voices": first, "has_more": True, "next_cursor": "page-2"}
        )

    def sent(self, path: str) -> list[dict]:
        return [json.loads(r.content) for r in self.requests if r.url.path == path]


_STREAM = "/v1/audio/stream/with-timestamps"
_SPEECH = "/v1/audio/speech"
_NO_RETRY = APIConnectOptions(max_retry=0)
_TWO_SENTENCES = "This is the first sentence of the reply. And this is the second one, right after."


async def _run(t: sfy_tts.TTS, mode: str, conn_options: APIConnectOptions = _NO_RETRY) -> list:
    if mode == "synthesize":
        async with t.synthesize("Hello world.", conn_options=conn_options) as s:
            return [f async for f in s]
    stream = t.stream(conn_options=conn_options)
    stream.push_text("Hello world.")
    stream.end_input()
    return [f async for f in stream]


def _mock_http(monkeypatch: pytest.MonkeyPatch, handler: object) -> None:
    real_init = httpx.AsyncClient.__init__

    def init(self: httpx.AsyncClient, *args: object, **kwargs: object) -> None:
        kwargs["transport"] = httpx.MockTransport(handler)  # type: ignore[arg-type]
        real_init(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)


@pytest.mark.parametrize("mode", ["stream", "synthesize"])
async def test_streaming_model_uses_sse_with_timestamps(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    api = _FakeAPI()
    _mock_http(monkeypatch, api)
    frames = await _run(sfy_tts.TTS(api_key="sk-test", model="simba-3.2"), mode)

    assert api.sent(_STREAM) == [
        {
            "input": "Hello world.",
            "voice_id": sfy_tts.DEFAULT_VOICE_ID,
            "output_format": "pcm_24000",
            "model": "simba-3.2",
        }
    ]
    assert len(api.requests) == 1
    assert str(api.requests[0].url) == "https://api.speechify.ai" + _STREAM
    assert api.requests[0].headers["Authorization"] == "Bearer sk-test"
    assert api.requests[0].headers["Speechify-Version"] == sfy_tts.API_VERSION
    assert api.requests[0].headers[sfy_tts.CALLER_HEADER] == "livekit"

    assert sum(f.frame.duration for f in frames) > 0.4
    transcripts = [t for f in frames for t in f.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])]
    words = {str(t): t for t in transcripts}
    assert set(words) == {"Hello", "world"}
    assert words["Hello"].start_time == pytest.approx(0.0)
    assert words["Hello"].end_time == pytest.approx(0.32)
    assert words["world"].start_time == pytest.approx(0.34)

    # the body is read past speech.done, so its connection can go back to the pool
    assert api.sse.read_to_end


@pytest.mark.parametrize("mode", ["stream", "synthesize"])
async def test_legacy_model_uses_speech_endpoint(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    api = _FakeAPI()
    _mock_http(monkeypatch, api)
    frames = await _run(sfy_tts.TTS(api_key="sk-test", model="simba-english"), mode)

    assert api.sent(_STREAM) == []
    assert [body["audio_format"] for body in api.sent(_SPEECH)] == ["pcm"]
    assert sum(f.frame.duration for f in frames) > 0.4


async def test_default_model_is_sent_and_serves_the_default_voice(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    api = _FakeAPI()
    _mock_http(monkeypatch, api)
    with caplog.at_level("WARNING", "livekit.plugins.speechify"):
        await _run(sfy_tts.TTS(api_key="sk-test"), "stream")

    assert [(b["model"], b["voice_id"]) for b in api.sent(_STREAM)] == [("simba-3.5", "dominic_32")]
    assert not caplog.records


async def test_not_given_model_streams_without_model_param(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = _FakeAPI()
    _mock_http(monkeypatch, api)
    await _run(sfy_tts.TTS(api_key="sk-test", model=NOT_GIVEN), "stream")

    # the server defaults to simba-3.0, which streams
    assert len(api.sent(_STREAM)) == 1
    assert "model" not in api.sent(_STREAM)[0]


@pytest.mark.parametrize("mode", ["stream", "synthesize"])
async def test_speech_error_raises(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    error = {"code": "speech_failed", "message": "boom"}
    _mock_http(
        monkeypatch,
        _FakeAPI([{"type": "speech.error", "error": error, "request_id": "rid-1"}]),
    )

    with pytest.raises(APIStatusError, match="boom") as raised:
        await _run(sfy_tts.TTS(api_key="sk-test"), mode)
    assert raised.value.request_id == "rid-1"


@pytest.mark.virtual_time
@pytest.mark.parametrize(("model", "path"), [("simba-3.2", _STREAM), ("simba-english", _SPEECH)])
async def test_reply_waits_out_a_rate_limit_between_sentences(
    monkeypatch: pytest.MonkeyPatch, model: str, path: str
) -> None:
    api = _FakeAPI()
    refusals = [429, 503]

    def handler(request: httpx.Request) -> httpx.Response:
        if api.requests and refusals:
            return httpx.Response(refusals.pop(0), headers={"Retry-After": "1"}, json={})
        return api(request)

    _mock_http(monkeypatch, handler)
    stream = sfy_tts.TTS(api_key="sk-test", model=model).stream(conn_options=_NO_RETRY)
    stream.push_text(_TWO_SENTENCES)
    stream.end_input()
    frames = [f async for f in stream]

    assert not refusals
    inputs = [body["input"] for body in api.sent(path)]
    assert len(inputs) == 2
    assert inputs[0].startswith("This is the first") and inputs[1].startswith("And this")
    assert sum(f.frame.duration for f in frames) == pytest.approx(4.0, abs=0.1)


@pytest.mark.virtual_time
@pytest.mark.parametrize("model", ["simba-3.2", "simba-english"])
@pytest.mark.parametrize(
    ("retry_after", "requests", "waited"),
    # the second 6s wait would end past the 10s timeout, and so would the only 60s one
    [("6", 2, 6.0), ("60", 1, 0.0)],
)
async def test_rate_limit_is_not_waited_out_past_the_timeout(
    monkeypatch: pytest.MonkeyPatch, model: str, retry_after: str, requests: int, waited: float
) -> None:
    api = _FakeAPI()
    loop = asyncio.get_running_loop()
    refused_at: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if not api.requests:
            return api(request)
        refused_at.append(loop.time())
        return httpx.Response(429, headers={"Retry-After": retry_after}, json={})

    _mock_http(monkeypatch, handler)
    stream = sfy_tts.TTS(api_key="sk-test", model=model).stream(
        conn_options=APIConnectOptions(max_retry=3, timeout=10.0)
    )
    stream.push_text(_TWO_SENTENCES)
    stream.end_input()
    with pytest.raises(APIStatusError) as raised:
        async for _ in stream:
            pass

    assert raised.value.status_code == 429
    assert len(refused_at) == requests
    assert loop.time() - refused_at[0] == pytest.approx(waited, abs=0.1)


@pytest.mark.virtual_time
@pytest.mark.parametrize("mode", ["stream", "synthesize"])
@pytest.mark.parametrize("model", ["simba-3.2", "simba-english"])
async def test_refusal_before_any_audio_is_left_to_the_framework(
    monkeypatch: pytest.MonkeyPatch, model: str, mode: str
) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(500, json={})

    _mock_http(monkeypatch, handler)
    start = asyncio.get_running_loop().time()
    with pytest.raises(APIStatusError):
        await _run(
            sfy_tts.TTS(api_key="sk-test", model=model),
            mode,
            APIConnectOptions(max_retry=2, retry_interval=0),
        )

    # one request per framework attempt, so a FallbackAdapter moves on without delay
    assert attempts == 3
    assert asyncio.get_running_loop().time() - start < 1


@pytest.mark.virtual_time
@pytest.mark.parametrize("model", ["simba-3.2", "simba-english"])
@pytest.mark.parametrize(
    ("status", "retryable"), [(400, False), (401, False), (429, True), (500, True)]
)
async def test_refused_request_raises_the_api_message(
    monkeypatch: pytest.MonkeyPatch, model: str, status: int, retryable: bool
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            json={"error": {"code": "refused", "message": "no such voice"}},
            headers={"Speechify-Request-Id": "rid-2"},
        )

    _mock_http(monkeypatch, handler)
    with pytest.raises(APIStatusError, match="no such voice") as raised:
        await _run(sfy_tts.TTS(api_key="sk-test", model=model), "synthesize")
    assert raised.value.status_code == status
    assert raised.value.retryable is retryable
    assert raised.value.request_id == "rid-2"


async def test_refused_request_without_json_raises_its_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_http(monkeypatch, lambda request: httpx.Response(502, text="Bad Gateway"))
    with pytest.raises(APIStatusError, match="Bad Gateway"):
        await _run(sfy_tts.TTS(api_key="sk-test"), "synthesize")


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    ("exc", "expected"),
    [(httpx.ConnectError, APIConnectionError), (httpx.ReadTimeout, APITimeoutError)],
)
async def test_owned_client_transport_error_is_retried(
    monkeypatch: pytest.MonkeyPatch, exc: type[Exception], expected: type[Exception]
) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise exc("failed", request=request)  # type: ignore[call-arg]

    _mock_http(monkeypatch, handler)
    t = sfy_tts.TTS(api_key="sk-test", base_url="https://api.example.test/")
    try:
        with pytest.raises(expected):
            await _run(t, "synthesize", APIConnectOptions(max_retry=2, retry_interval=0))
    finally:
        await t.aclose()

    assert attempts == 3


async def test_prewarm_opens_connection_without_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"status": "ok"})

    _mock_http(monkeypatch, handler)
    t = sfy_tts.TTS(api_key="sk-test", base_url="https://api.example.test/")
    t.prewarm()
    t.prewarm()  # a second call while the first is in flight is a no-op
    assert t._prewarm_task is not None
    await t._prewarm_task

    assert [(r.method, str(r.url)) for r in requests] == [
        ("GET", "https://api.example.test/health")
    ]
    assert "authorization" not in requests[0].headers
    assert requests[0].headers[sfy_tts.CALLER_HEADER] == "livekit"
    await t.aclose()


async def test_aclose_cancels_pending_prewarm(monkeypatch: pytest.MonkeyPatch) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    _mock_http(monkeypatch, handler)
    t = sfy_tts.TTS(api_key="sk-test")
    t.prewarm()
    task = t._prewarm_task
    assert task is not None

    await asyncio.wait_for(t.aclose(), timeout=1)
    assert task.cancelled()


async def test_list_voices_reads_every_page(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_http(monkeypatch, _FakeAPI())
    voices = await sfy_tts.TTS(api_key="sk-test").list_voices()

    assert [v.id for v in voices] == ["dominic_32", "sam"]
    assert voices[0].models == ["simba-3.2", "simba-3.5"]
    assert voices[0].gender == "male"
    assert voices[1].gender == "neutral"


def test_removed_client_is_explained_before_the_missing_key(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("SPEECHIFY_API_KEY", raising=False)
    with caplog.at_level("WARNING", "livekit.plugins.speechify"):
        with pytest.raises(ValueError, match="API key is required"):
            sfy_tts.TTS(client=object())
    assert [(r.option, r.reason) for r in caplog.records] == [  # type: ignore[attr-defined]
        ("client", "pass api_key and base_url instead")
    ]


def test_supports_streaming_marks() -> None:
    assert sfy_tts._supports_streaming_marks(NOT_GIVEN)
    assert sfy_tts._supports_streaming_marks("simba-3.0")
    assert sfy_tts._supports_streaming_marks("simba-3.2")
    assert sfy_tts._supports_streaming_marks("simba-3.5")
    # a model released after this plugin streams without a plugin update
    assert sfy_tts._supports_streaming_marks("simba-9.9")
    assert not sfy_tts._supports_streaming_marks("simba-english")
    assert not sfy_tts._supports_streaming_marks("simba-multilingual")


def test_marks_to_timed_uses_start_end_time() -> None:
    marks = [
        _word("a", 0.0, 100.0),
        # character-offset-only mark (no times) must be skipped, as in the batch path
        _word("b", None, None),
    ]
    timed = sfy_tts._marks_to_timed(marks, offset=0.5)
    assert len(timed) == 1
    assert timed[0] == "a"
    assert timed[0].start_time == pytest.approx(0.5)
    assert timed[0].end_time == pytest.approx(0.6)


def test_warn_voice_model_compat(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", "livekit.plugins.speechify"):
        # curated simba-3.2 voices (id suffix "_32") warn on models older than simba-3.2
        for model in ("simba-english", "simba-multilingual", "simba-3.0"):
            caplog.clear()
            sfy_tts._warn_voice_model_compat("dominic_32", model)
            assert any(getattr(r, "voice_id", None) == "dominic_32" for r in caplog.records), model

        caplog.clear()
        # NOT_GIVEN defaults the server to simba-3.0 -> still a mismatch
        sfy_tts._warn_voice_model_compat("dominic_32", NOT_GIVEN)
        assert any(getattr(r, "voice_id", None) == "dominic_32" for r in caplog.records)

        caplog.clear()
        # simba-3.2 and every later model, including unreleased ones, are silent
        sfy_tts._warn_voice_model_compat("dominic_32", "simba-3.2")
        sfy_tts._warn_voice_model_compat("dominic_32", "simba-3.5")
        sfy_tts._warn_voice_model_compat("dominic_32", "simba-9.9")
        assert not caplog.records

        caplog.clear()
        # non "_32" voices never warn regardless of model
        sfy_tts._warn_voice_model_compat("henry", "simba-english")
        sfy_tts._warn_voice_model_compat("henry", "simba-3.2")
        assert not caplog.records
