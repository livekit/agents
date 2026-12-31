"""Tests for Fish Audio TTS plugin configuration, request building and the websocket stream."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable

import aiohttp
import msgpack
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError
from livekit.agents.types import NOT_GIVEN

from .stt_reconnect import FakeWebSocket

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]


def test_default_model_is_s3_pro():
    """A bare TTS() defaults to the s3-pro model."""
    from livekit.plugins.fishaudio import TTS

    tts = TTS(api_key="test-key")
    assert tts.model == "s3-pro"


def test_model_variants_accepted():
    """s2-pro, s2.1-pro, s3-pro, and drama-3 are all accepted."""
    from livekit.plugins.fishaudio import TTS

    for model in ("s2-pro", "s2.1-pro", "s3-pro", "drama-3"):
        assert TTS(api_key="test-key", model=model).model == model


def test_prosody_omitted_by_default():
    """Without speed/volume the request sends prosody=None (unchanged default)."""
    from livekit.plugins.fishaudio.tts import _build_tts_request

    tts = TTS_opts()
    assert tts.speed is NOT_GIVEN
    assert tts.volume is NOT_GIVEN
    assert _build_tts_request(tts, text="hi")["prosody"] is None


def test_speed_sets_prosody():
    """speed populates only prosody.speed."""
    from livekit.plugins.fishaudio.tts import _build_tts_request

    assert _build_tts_request(TTS_opts(speed=0.8), text="hi")["prosody"] == {"speed": 0.8}


def test_volume_sets_prosody():
    """volume populates only prosody.volume."""
    from livekit.plugins.fishaudio.tts import _build_tts_request

    assert _build_tts_request(TTS_opts(volume=-3.0), text="hi")["prosody"] == {"volume": -3.0}


def test_speed_and_volume_set_prosody():
    """speed and volume together populate both prosody fields."""
    from livekit.plugins.fishaudio.tts import _build_tts_request

    prosody = _build_tts_request(TTS_opts(speed=1.2, volume=-3.0), text="hi")["prosody"]
    assert prosody == {"speed": 1.2, "volume": -3.0}


def test_update_options_sets_speed_and_volume():
    """update_options forwards speed/volume onto the request."""
    from livekit.plugins.fishaudio import TTS
    from livekit.plugins.fishaudio.tts import _build_tts_request

    tts = TTS(api_key="test-key")
    assert _build_tts_request(tts._opts, text="hi")["prosody"] is None

    tts.update_options(speed=0.9, volume=2.0)
    assert _build_tts_request(tts._opts, text="hi")["prosody"] == {"speed": 0.9, "volume": 2.0}


def test_sampling_and_encoding_defaults_unchanged():
    """Without overrides the request keeps the plugin's historical defaults."""
    from livekit.plugins.fishaudio.tts import _build_tts_request

    request = _build_tts_request(TTS_opts(), text="hi")
    assert request["temperature"] == 0.7
    assert request["top_p"] == 0.7
    assert request["mp3_bitrate"] == 64
    assert request["opus_bitrate"] == 64000
    assert request["normalize"] is True


def test_constructor_sets_sampling_and_encoding_params():
    """temperature/top_p/mp3_bitrate/opus_bitrate/normalize flow onto the request."""
    from livekit.plugins.fishaudio import TTS
    from livekit.plugins.fishaudio.tts import _build_tts_request

    tts = TTS(
        api_key="test-key",
        temperature=0.3,
        top_p=0.9,
        mp3_bitrate=192,
        opus_bitrate=32000,
        normalize=False,
    )
    request = _build_tts_request(tts._opts, text="hi")
    assert request["temperature"] == 0.3
    assert request["top_p"] == 0.9
    assert request["mp3_bitrate"] == 192
    assert request["opus_bitrate"] == 32000
    assert request["normalize"] is False


def test_update_options_sets_sampling_and_encoding_params():
    """update_options forwards the new params onto the request."""
    from livekit.plugins.fishaudio import TTS
    from livekit.plugins.fishaudio.tts import _build_tts_request

    tts = TTS(api_key="test-key")
    tts.update_options(
        temperature=0.5, top_p=0.8, mp3_bitrate=128, opus_bitrate=-1000, normalize=False
    )
    request = _build_tts_request(tts._opts, text="hi")
    assert request["temperature"] == 0.5
    assert request["top_p"] == 0.8
    assert request["mp3_bitrate"] == 128
    assert request["opus_bitrate"] == -1000
    assert request["normalize"] is False


def test_temperature_and_top_p_validated():
    """Out-of-range temperature/top_p raise, in the constructor and update_options."""
    from livekit.plugins.fishaudio import TTS

    with pytest.raises(ValueError):
        TTS(api_key="test-key", temperature=1.5)
    with pytest.raises(ValueError):
        TTS(api_key="test-key", top_p=-0.1)

    tts = TTS(api_key="test-key")
    with pytest.raises(ValueError):
        tts.update_options(temperature=1.5)
    with pytest.raises(ValueError):
        tts.update_options(top_p=-0.1)


def test_normalize_loudness_sets_prosody():
    """normalize_loudness rides inside prosody, alongside speed/volume."""
    from livekit.plugins.fishaudio.tts import _build_tts_request

    prosody = _build_tts_request(TTS_opts(normalize_loudness=False), text="hi")["prosody"]
    assert prosody == {"normalize_loudness": False}


def test_normalize_loudness_with_speed_and_volume():
    """All three prosody fields are populated together."""
    from livekit.plugins.fishaudio.tts import _build_tts_request

    prosody = _build_tts_request(
        TTS_opts(speed=1.2, volume=-3.0, normalize_loudness=True), text="hi"
    )["prosody"]
    assert prosody == {"speed": 1.2, "volume": -3.0, "normalize_loudness": True}


def test_quality_guard_always_enabled():
    """Every request carries the quality-guard feature flag; it is not configurable."""
    from livekit.plugins.fishaudio.tts import _build_tts_request

    assert _build_tts_request(TTS_opts(), text="hi")["features"] == ["quality-guard"]


def test_generation_tuning_omitted_by_default():
    """Unset tuning params are absent from the request so Fish's defaults apply."""
    from livekit.plugins.fishaudio.tts import _build_tts_request

    request = _build_tts_request(TTS_opts(), text="hi")
    assert "max_new_tokens" not in request
    assert "min_chunk_length" not in request
    assert "condition_on_previous_chunks" not in request
    assert "early_stop_threshold" not in request


def test_constructor_sets_generation_tuning_params():
    """max_new_tokens/min_chunk_length/condition_on_previous_chunks/early_stop_threshold
    flow onto the request."""
    from livekit.plugins.fishaudio import TTS
    from livekit.plugins.fishaudio.tts import _build_tts_request

    tts = TTS(
        api_key="test-key",
        max_new_tokens=512,
        min_chunk_length=25,
        condition_on_previous_chunks=False,
        early_stop_threshold=0.8,
    )
    request = _build_tts_request(tts._opts, text="hi")
    assert request["max_new_tokens"] == 512
    assert request["min_chunk_length"] == 25
    assert request["condition_on_previous_chunks"] is False
    assert request["early_stop_threshold"] == 0.8


def test_update_options_sets_generation_tuning_params():
    """update_options forwards the tuning params onto the request."""
    from livekit.plugins.fishaudio import TTS
    from livekit.plugins.fishaudio.tts import _build_tts_request

    tts = TTS(api_key="test-key")
    tts.update_options(
        max_new_tokens=2048,
        min_chunk_length=30,
        condition_on_previous_chunks=False,
        early_stop_threshold=0.5,
        normalize_loudness=False,
    )
    request = _build_tts_request(tts._opts, text="hi")
    assert request["max_new_tokens"] == 2048
    assert request["min_chunk_length"] == 30
    assert request["condition_on_previous_chunks"] is False
    assert request["early_stop_threshold"] == 0.5
    assert request["prosody"] == {"normalize_loudness": False}


def test_generation_tuning_validated():
    """Out-of-range tuning params raise, in the constructor and update_options."""
    from livekit.plugins.fishaudio import TTS

    with pytest.raises(ValueError):
        TTS(api_key="test-key", max_new_tokens=-1)
    with pytest.raises(ValueError):
        TTS(api_key="test-key", min_chunk_length=150)
    with pytest.raises(ValueError):
        TTS(api_key="test-key", early_stop_threshold=1.5)

    tts = TTS(api_key="test-key")
    with pytest.raises(ValueError):
        tts.update_options(max_new_tokens=-1)
    with pytest.raises(ValueError):
        tts.update_options(min_chunk_length=-5)
    with pytest.raises(ValueError):
        tts.update_options(early_stop_threshold=-0.1)


def test_deprecated_s1_warns_once(caplog: pytest.LogCaptureFixture):
    """s1 warns when it is chosen, and the message itself names both models."""
    from livekit.plugins.fishaudio import TTS

    def warnings() -> list[tuple[str, str]]:
        for record in caplog.records:
            assert "s1" in record.getMessage() and "s3-pro" in record.getMessage()
        return [(r.model, r.replacement_model) for r in caplog.records]

    tts = TTS(api_key="test-key", model="s1")
    assert warnings() == [("s1", "s3-pro")]
    tts.update_options(model="s1", normalize_loudness=False)
    assert warnings() == [("s1", "s3-pro")]

    caplog.clear()
    tts = TTS(api_key="test-key")
    assert warnings() == []
    tts.update_options(model="s1")
    assert warnings() == [("s1", "s3-pro")]


def test_normalize_loudness_kept_on_s2_pro_family():
    """s2-pro and s2.1-pro keep normalize_loudness."""
    from livekit.plugins.fishaudio import TTS
    from livekit.plugins.fishaudio.tts import _build_tts_request

    for model in ("s2-pro", "s2.1-pro"):
        tts = TTS(api_key="test-key", model=model, normalize_loudness=False)
        prosody = _build_tts_request(tts._opts, text="hi")["prosody"]
        assert prosody == {"normalize_loudness": False}


def test_language_omitted_by_default():
    """An unset language is absent from the request so Fish detects it from the text."""
    from livekit.plugins.fishaudio.tts import _build_tts_request

    assert "language" not in _build_tts_request(TTS_opts(), text="hi")


def test_constructor_sets_language():
    """language flows onto the request, normalized to a BCP-47 tag."""
    from livekit.plugins.fishaudio import TTS
    from livekit.plugins.fishaudio.tts import _build_tts_request

    tts = TTS(api_key="test-key", language="es_mx")
    assert _build_tts_request(tts._opts, text="hi")["language"] == "es-MX"


def test_update_options_sets_language():
    """update_options forwards language onto the request."""
    from livekit.plugins.fishaudio import TTS
    from livekit.plugins.fishaudio.tts import _build_tts_request

    tts = TTS(api_key="test-key")
    tts.update_options(language="zh-TW")
    assert _build_tts_request(tts._opts, text="hi")["language"] == "zh-TW"


# ---------------------------------------------------------------------------
# websocket stream
# ---------------------------------------------------------------------------

_PCM_100MS = b"\x00\x00" * 2400


class FishSocket(FakeWebSocket):
    """A Fish Audio TTS websocket that reacts to each message the plugin sends."""

    def __init__(self, on_event: Callable[[FishSocket, str], None]) -> None:
        super().__init__()
        self._on_event = on_event

    async def send_bytes(self, data: bytes) -> None:
        await super().send_bytes(data)
        self._on_event(self, msgpack.unpackb(data)["event"])

    def respond(self, data: dict) -> None:
        payload = msgpack.packb(data)
        self.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.BINARY, payload, ""))

    def server_close(self, code: int = 1000) -> None:
        self.close_code = code
        self.incoming.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, code, ""))


class FishServer:
    """Stands in for the HTTP session: each connection gets the next script, a POST is refused."""

    def __init__(self, *scripts: Callable[[FishSocket, str], None]) -> None:
        self.sockets: list[FishSocket] = []
        self.headers: list[dict[str, str]] = []
        self.posted: list[bytes] = []
        self._scripts = scripts

    def ws_connect(self, *args, **kwargs) -> FishSocket:
        self.headers.append(kwargs["headers"])
        ws = FishSocket(self._scripts[len(self.sockets)])
        self.sockets.append(ws)
        return ws

    def post(self, *args, **kwargs):
        self.headers.append(kwargs["headers"])
        self.posted.append(kwargs["data"])
        raise aiohttp.ClientConnectionError


def _speaks(ws: FishSocket, event: str) -> None:
    if event == "stop":
        ws.respond({"event": "audio", "audio": _PCM_100MS})
        ws.respond({"event": "finish", "reason": "stop"})


def _answers_start_with(frame: dict, *, then_closes: bool = False):
    def script(ws: FishSocket, event: str) -> None:
        if event == "start":
            ws.respond(frame)
            if then_closes:
                ws.server_close()

    return script


async def _collect(stream) -> list:
    async def collect() -> list:
        return [ev async for ev in stream]

    # a stream that never ends is the failure these tests are about
    return await asyncio.wait_for(collect(), timeout=2)


@contextlib.asynccontextmanager
async def _fish(*scripts):
    """A TTS on a fake server, with the error events it emits."""
    from livekit.plugins.fishaudio import TTS

    server = FishServer(*scripts)
    tts = TTS(api_key="test-key", output_format="pcm", http_session=server)
    errors = []
    tts.on("error", errors.append)
    try:
        yield tts, server, errors
    finally:
        await tts.aclose()


@pytest.mark.parametrize("switch", [False, True])
async def test_deprecated_s1_is_sent_as_is(switch: bool):
    """Fish Audio decides what serves s1, so the name and the options reach it unchanged."""
    from livekit.agents import APIConnectionError, APIConnectOptions
    from livekit.plugins.fishaudio import TTS

    server = FishServer(_speaks)
    tts = TTS(
        api_key="test-key",
        model="s3-pro" if switch else "s1",
        normalize_loudness=False,
        output_format="pcm",
        http_session=server,
    )
    if switch:
        tts.update_options(model="s1")
    try:
        stream = tts.stream()
        stream.push_text("Hello there.")
        stream.end_input()
        await _collect(stream)
        with pytest.raises(APIConnectionError):
            await _collect(tts.synthesize("hi", conn_options=APIConnectOptions(max_retry=0)))
    finally:
        await tts.aclose()

    assert [headers["model"] for headers in server.headers] == ["s1", "s1"]
    start = msgpack.unpackb(server.sockets[0].sent[0])
    assert start["request"]["prosody"] == {"normalize_loudness": False}
    assert msgpack.unpackb(server.posted[0])["prosody"] == {"normalize_loudness": False}


async def test_error_event_fails_the_stream():
    """An `error` event that refuses the request fails the turn at once, with Fish's text."""
    frame = {"event": "error", "error": "Reference not found"}
    async with _fish(_answers_start_with(frame), _speaks) as (tts, server, errors):
        stream = tts.stream()
        stream.push_text("Hello there.")
        stream.end_input()
        with pytest.raises(APIStatusError) as exc_info:
            await _collect(stream)

        error = exc_info.value
        assert error.message == "Fish Audio TTS reported an error: Reference not found"
        assert error.retryable is False
        assert error.status_code == -1
        assert error.body == str(frame)
        assert len(server.sockets) == 1
        assert [(e.error, e.recoverable) for e in errors] == [(error, False)]

        # the socket Fish failed is not reused by the next turn
        stream = tts.stream()
        stream.push_text("Hello again.")
        stream.end_input()
        assert await _collect(stream)
        assert len(server.sockets) == 2


@pytest.mark.parametrize(
    "text",
    [
        "Invalid sample rate 12345 for format audio/pcm. "
        "Supported sample rates: 8000, 16000, 24000, 32000, 44100",
        "Reference Audio is not valid, please check your reference audio",
        "reference_id must be 1..=128 chars of [A-Za-z0-9_-]",
    ],
    ids=["invalid option", "invalid reference audio", "malformed voice id"],
)
async def test_refused_request_is_not_retried(text):
    """Fish refuses the same request again, so a refusal is not retried."""
    refusal = _answers_start_with({"event": "error", "error": text})
    async with _fish(refusal, _speaks) as (tts, server, _):
        stream = tts.stream()
        stream.push_text("Hello there.")
        stream.end_input()
        with pytest.raises(APIStatusError) as exc_info:
            await _collect(stream)

        assert exc_info.value.message == f"Fish Audio TTS reported an error: {text}"
        assert exc_info.value.retryable is False
        assert len(server.sockets) == 1


async def test_error_event_fails_a_stream_that_is_still_receiving_text():
    """The turn fails on the `error` event even though more text could still be pushed."""
    refusal = _answers_start_with({"event": "error", "error": "Reference not found"})
    async with _fish(refusal) as (tts, server, errors):
        stream = tts.stream()
        stream.push_text("Hello there.")
        with pytest.raises(APIStatusError) as exc_info:
            await _collect(stream)

        assert exc_info.value.message == "Fish Audio TTS reported an error: Reference not found"
        assert len(server.sockets) == 1
        assert [e.recoverable for e in errors] == [False]


async def test_error_event_after_audio_fails_the_stream():
    """An `error` event that follows audio still fails the turn."""

    def speaks_then_fails(ws: FishSocket, event: str) -> None:
        if event == "text":
            ws.respond({"event": "audio", "audio": _PCM_100MS})
            ws.respond({"event": "error", "error": "Failed to decode message"})

    async with _fish(speaks_then_fails) as (tts, server, errors):
        stream = tts.stream()
        stream.push_text("Hello there.")
        stream.end_input()
        with pytest.raises(APIStatusError) as exc_info:
            await _collect(stream)

        message = "Fish Audio TTS reported an error: Failed to decode message"
        assert exc_info.value.message == message
        assert len(server.sockets) == 1
        assert [e.recoverable for e in errors] == [False]


@pytest.mark.parametrize(
    ("frame", "then_closes", "message"),
    [
        # the concurrency refusal of Fish's spec; the server closes the socket after it
        (
            {"event": "error", "error": "Concurrency limit exceeded", "max_concurrency": 8},
            True,
            "Fish Audio TTS reported an error: Concurrency limit exceeded",
        ),
        (
            {"event": "error", "error": "Failed to decode message"},
            False,
            "Fish Audio TTS reported an error: Failed to decode message",
        ),
        ({"event": "error"}, False, "Fish Audio TTS reported an error"),
        ({"event": "error", "error": {"code": 1}}, False, "Fish Audio TTS reported an error"),
    ],
    ids=["concurrency refusal", "other text", "no text", "text is not a string"],
)
async def test_other_error_events_are_retried(frame, then_closes, message):
    """An `error` event that is not a refused request is retried, like a dropped connection."""
    failure = _answers_start_with(frame, then_closes=then_closes)
    async with _fish(failure, _speaks) as (tts, server, errors):
        stream = tts.stream()
        stream.push_text("Hello there.")
        stream.end_input()
        assert await _collect(stream)

        assert len(server.sockets) == 2
        assert [(e.error.message, e.error.retryable, e.recoverable) for e in errors] == [
            (message, True, True)
        ]


@pytest.mark.real_time
@pytest.mark.parametrize("caller_agent", [None, "my-app/2.0"])
async def test_http_request_names_the_plugin_in_the_user_agent(caller_agent):
    """The plugin's User-Agent replaces one the caller set on their session."""
    from livekit.plugins.fishaudio import TTS, __version__

    received: list[str] = []

    async def refuse(request: web.Request) -> web.Response:
        received.extend(request.headers.getall("User-Agent"))
        return web.Response(status=403)

    app = web.Application()
    app.router.add_post("/v1/tts", refuse)
    session_headers = {"User-Agent": caller_agent} if caller_agent else None
    async with TestServer(app) as server, aiohttp.ClientSession(headers=session_headers) as session:
        tts = TTS(api_key="test-key", base_url=str(server.make_url("")), http_session=session)
        with pytest.raises(APIStatusError):
            await tts.synthesize("hi", conn_options=APIConnectOptions(max_retry=0)).collect()

    assert received == [f"livekit-plugins-fishaudio/{__version__}"]


async def test_http_request_without_a_session_is_a_connection_error():
    """Outside a job, with no http_session, synthesize() fails with an API error and reports it."""
    from livekit.plugins.fishaudio import TTS

    tts = TTS(api_key="test-key")
    errors = []
    tts.on("error", errors.append)
    with pytest.raises(APIConnectionError, match="outside of a job context") as exc_info:
        await tts.synthesize("hi", conn_options=APIConnectOptions(max_retry=0)).collect()

    assert [(e.error, e.recoverable) for e in errors] == [(exc_info.value, False)]


def TTS_opts(**overrides):
    """Build a _TTSOptions with sensible test defaults, overriding as needed."""
    from livekit.plugins.fishaudio.tts import DEFAULT_BASE_URL, DEFAULT_MODEL, _TTSOptions

    opts = {
        "model": DEFAULT_MODEL,
        "output_format": "wav",
        "sample_rate": 24000,
        "voice_id": NOT_GIVEN,
        "language": NOT_GIVEN,
        "base_url": DEFAULT_BASE_URL,
        "api_key": "test-key",
        "latency_mode": "balanced",
        "chunk_length": 100,
        "speed": NOT_GIVEN,
        "volume": NOT_GIVEN,
        "temperature": 0.7,
        "top_p": 0.7,
        "mp3_bitrate": 64,
        "opus_bitrate": 64000,
        "normalize": True,
        "normalize_loudness": NOT_GIVEN,
        "max_new_tokens": NOT_GIVEN,
        "min_chunk_length": NOT_GIVEN,
        "condition_on_previous_chunks": NOT_GIVEN,
        "early_stop_threshold": NOT_GIVEN,
    }
    opts.update(overrides)
    return _TTSOptions(**opts)
