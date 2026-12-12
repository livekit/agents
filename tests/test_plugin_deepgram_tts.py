from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import aiohttp
import pytest

pytestmark = pytest.mark.plugin("deepgram")


class _FakeMsg:
    def __init__(self, type: aiohttp.WSMsgType, data=None, extra=None) -> None:
        self.type = type
        self.data = data
        self.extra = extra

    @classmethod
    def text(cls, payload: dict) -> _FakeMsg:
        return cls(aiohttp.WSMsgType.TEXT, json.dumps(payload))

    @classmethod
    def binary(cls, data: bytes) -> _FakeMsg:
        return cls(aiohttp.WSMsgType.BINARY, data)


class _FakeWS:
    """Minimal aiohttp.ClientWebSocketResponse stand-in for the receive loop."""

    def __init__(self, incoming: list[_FakeMsg]) -> None:
        self._incoming: deque[_FakeMsg] = deque(incoming)
        self.sent: list[str] = []

    async def send_str(self, data: str) -> None:
        self.sent.append(data)

    async def receive(self, timeout: float | None = None) -> _FakeMsg:
        if self._incoming:
            return self._incoming.popleft()
        # Nothing left to hand out: emulate a closed socket so a runaway loop
        # surfaces instead of hanging.
        return _FakeMsg(aiohttp.WSMsgType.CLOSED)

    @property
    def unconsumed(self) -> list[_FakeMsg]:
        return list(self._incoming)


class _FakePool:
    def __init__(self, ws: _FakeWS) -> None:
        self._ws = ws
        self.last_acquire_time = 0.0
        self.last_connection_reused = False

    def connection(self, timeout: float):  # noqa: ANN201
        ws = self._ws

        class _Ctx:
            async def __aenter__(self_):  # noqa: N805
                return ws

            async def __aexit__(self_, *exc):  # noqa: N805
                return False

        return _Ctx()


class _FakeEmitter:
    def __init__(self) -> None:
        self.segments_started = 0
        self.segments_ended = 0
        self.pushed: list[bytes] = []

    def start_segment(self, *, segment_id: str) -> None:
        self.segments_started += 1

    def end_segment(self) -> None:
        self.segments_ended += 1

    def push(self, data: bytes) -> None:
        self.pushed.append(data)


class _FakeWordStream:
    def __init__(self, words: list[str]) -> None:
        self._words = deque(words)

    def __aiter__(self) -> _FakeWordStream:
        return self

    async def __anext__(self):  # noqa: ANN201
        if not self._words:
            raise StopAsyncIteration
        return SimpleNamespace(token=self._words.popleft())


def _make_stream(ws: _FakeWS):  # noqa: ANN201
    # Exercise SynthesizeStreamv2._run_ws without constructing the full stream (whose
    # base __init__ wires up channels and telemetry we don't need here).
    from livekit.plugins.deepgram.tts_v2 import SynthesizeStreamv2

    stream = SimpleNamespace(
        _tts=SimpleNamespace(_pool=_FakePool(ws)),
        _conn_options=SimpleNamespace(timeout=5.0),
        _FLUSH_MSG=SynthesizeStreamv2._FLUSH_MSG,
        _mark_started=lambda: None,
    )
    stream._run_ws = SynthesizeStreamv2._run_ws.__get__(stream)
    return stream


# --- update_options / pool invalidation (DG-4b) --------------------------------------


async def test_update_options_invalidates_pool_on_change():
    from livekit.plugins.deepgram import TTSv2

    tts = TTSv2(api_key="test-key")
    calls: list[bool] = []
    tts._pool.invalidate = lambda: calls.append(True)  # type: ignore[method-assign]

    tts.update_options(sample_rate=48000)

    assert calls == [True]
    assert tts._opts.sample_rate == 48000
    # base-class property is kept in sync so downstream sizing stays correct
    assert tts.sample_rate == 48000


async def test_update_options_noop_leaves_pool_alone():
    from livekit.plugins.deepgram import TTSv2

    tts = TTSv2(api_key="test-key")
    calls: list[bool] = []
    tts._pool.invalidate = lambda: calls.append(True)  # type: ignore[method-assign]

    tts.update_options()

    assert calls == []


# --- receive loop (DG-4a, DG-6) ------------------------------------------------------


async def test_recv_ends_segment_on_speech_metadata_and_leaves_flushed():
    ws = _FakeWS(
        [
            _FakeMsg.text({"type": "SpeechStarted"}),
            _FakeMsg.binary(b"\x00\x01\x02\x03"),
            _FakeMsg.text({"type": "SpeechMetadata"}),
            # server emits Flushed after SpeechMetadata; the loop must not depend on it
            _FakeMsg.text({"type": "Flushed"}),
        ]
    )
    stream = _make_stream(ws)
    emitter = _FakeEmitter()

    await asyncio.wait_for(
        stream._run_ws(_FakeWordStream(["hello", "world"]), emitter), timeout=5.0
    )

    assert emitter.segments_started == 1
    assert emitter.segments_ended == 1
    assert emitter.pushed == [b"\x00\x01\x02\x03"]
    # SpeechMetadata is the authoritative end-of-turn marker; the trailing Flushed is
    # intentionally left in the buffer (absorbed as a no-op on the next pooled reuse).
    remaining = ws.unconsumed
    assert len(remaining) == 1
    assert json.loads(remaining[0].data)["type"] == "Flushed"


async def test_flushed_is_a_noop_before_speech_metadata():
    # A Flushed seen mid-turn must not end the segment early.
    ws = _FakeWS(
        [
            _FakeMsg.text({"type": "Flushed"}),
            _FakeMsg.binary(b"\xaa\xbb"),
            _FakeMsg.text({"type": "SpeechMetadata"}),
        ]
    )
    stream = _make_stream(ws)
    emitter = _FakeEmitter()

    await asyncio.wait_for(stream._run_ws(_FakeWordStream(["hi"]), emitter), timeout=5.0)

    assert emitter.segments_ended == 1
    assert emitter.pushed == [b"\xaa\xbb"]


# --- warning logging (DG-4c, DG-5) ---------------------------------------------------


async def test_warning_logs_redactable_description_and_code(caplog):
    ws = _FakeWS(
        [
            _FakeMsg.text(
                {
                    "type": "Warning",
                    "description": "No active speech detected",
                    "code": "NO_ACTIVE_SPEECH",
                }
            ),
            _FakeMsg.text({"type": "SpeechMetadata"}),
        ]
    )
    stream = _make_stream(ws)
    emitter = _FakeEmitter()

    with caplog.at_level(logging.DEBUG, logger="livekit.plugins.deepgram"):
        await asyncio.wait_for(stream._run_ws(_FakeWordStream(["hi"]), emitter), timeout=5.0)

    warning = next(r for r in caplog.records if r.getMessage() == "Deepgram TTS returned a warning")
    assert warning.warning_code == "NO_ACTIVE_SPEECH"
    assert getattr(warning, "lk.pii.error") == "No active speech detected"


# --- encoding / mime type (DG-2, DG-3) -----------------------------------------------


def test_encoding_to_mimetype_maps_decodable_encodings():
    from livekit.plugins.deepgram.tts_v2 import _encoding_to_mimetype

    assert _encoding_to_mimetype("linear16") == "audio/pcm"
    assert _encoding_to_mimetype("mp3") == "audio/mp3"
    assert _encoding_to_mimetype("opus") == "audio/opus"
    assert _encoding_to_mimetype("flac") == "audio/flac"
    assert _encoding_to_mimetype("aac") == "audio/aac"


def test_encoding_to_mimetype_rejects_unsupported():
    from livekit.plugins.deepgram.tts_v2 import _encoding_to_mimetype

    # mulaw/alaw aren't playable through the pipeline yet, so they're not mapped
    for enc in ("mulaw", "alaw", "bogus"):
        with pytest.raises(ValueError):
            _encoding_to_mimetype(enc)


async def test_stream_run_rejects_non_linear16_encoding():
    # The streaming path validates encoding up front (before any connection), so a
    # compressed encoding fails fast with a clear message rather than at connect time.
    from livekit.plugins.deepgram.tts_v2 import SynthesizeStreamv2

    stream = SimpleNamespace(_opts=SimpleNamespace(encoding="mp3"))
    stream._run = SynthesizeStreamv2._run.__get__(stream)

    with pytest.raises(ValueError, match="linear16"):
        await stream._run(_FakeEmitter())  # type: ignore[arg-type]


# --- speed (v1 / Aura-2) -------------------------------------------------------------


class _RecordingSession:
    """Records the URLs a TTS connects and posts to, without touching the network."""

    def __init__(self) -> None:
        self.urls: list[str] = []

    async def ws_connect(self, url: str, **kwargs):  # noqa: ANN201
        self.urls.append(url)
        return SimpleNamespace(_response=SimpleNamespace(headers={}))

    def post(self, url: str, **kwargs):  # noqa: ANN201
        self.urls.append(url)
        raise RuntimeError("stop before sending")


async def _request_urls(tts) -> list[str]:  # noqa: ANN001
    """The WebSocket URL (streaming) and the HTTP URL (synthesize) this TTS would use."""
    from livekit.agents import APIConnectionError
    from livekit.plugins.deepgram.tts import ChunkedStream
    from livekit.plugins.deepgram.tts_v2 import ChunkedStreamv2, TTSv2

    chunked_stream = ChunkedStreamv2 if isinstance(tts, TTSv2) else ChunkedStream
    await tts._connect_ws(timeout=5.0)

    stream = SimpleNamespace(
        _tts=tts,
        _opts=tts._opts,
        _input_text="hello",
        _conn_options=SimpleNamespace(timeout=5.0),
    )
    with pytest.raises(APIConnectionError):
        await chunked_stream._run.__get__(stream)(_FakeEmitter())

    return tts._session.urls


async def test_speed_is_sent_on_websocket_and_http():
    from livekit.plugins.deepgram import TTS

    tts = TTS(api_key="test-key", speed=1.2, http_session=_RecordingSession())  # type: ignore[arg-type]

    ws_url, http_url = await _request_urls(tts)

    assert parse_qs(urlparse(ws_url).query)["speed"] == ["1.2"]
    assert parse_qs(urlparse(http_url).query)["speed"] == ["1.2"]


async def test_speed_is_left_out_unless_set():
    # Aura-1 models and Aura-2 voices outside English/Spanish reject any `speed`, even 1.0,
    # so the default must not send it.
    from livekit.plugins.deepgram import TTS

    tts = TTS(api_key="test-key", model="aura-asteria-en", http_session=_RecordingSession())  # type: ignore[arg-type]

    for url in await _request_urls(tts):
        assert "speed" not in parse_qs(urlparse(url).query)


@pytest.mark.parametrize("speed", [0.69, 1.51])
async def test_speed_out_of_range_is_rejected(speed: float):
    from livekit.plugins.deepgram import TTS

    with pytest.raises(ValueError, match="speed"):
        TTS(api_key="test-key", speed=speed)

    tts = TTS(api_key="test-key")
    with pytest.raises(ValueError, match="speed"):
        tts.update_options(speed=speed)
    assert tts._opts.speed is None


async def test_update_options_speed_invalidates_pool():
    from livekit.plugins.deepgram import TTS

    tts = TTS(api_key="test-key")
    calls: list[bool] = []
    tts._pool.invalidate = lambda: calls.append(True)  # type: ignore[method-assign]

    tts.update_options(speed=0.9)
    assert tts._opts.speed == 0.9

    # None goes back to the model's normal rate by leaving `speed` out again
    tts.update_options(speed=None)
    assert tts._opts.speed is None

    assert calls == [True, True]


# --- speed (v2 / Flux) ---------------------------------------------------------------


async def test_flux_speed_is_sent_on_websocket_and_http():
    from livekit.plugins.deepgram import TTSv2

    tts = TTSv2(api_key="test-key", speed=1.15, http_session=_RecordingSession())  # type: ignore[arg-type]

    ws_url, http_url = await _request_urls(tts)

    assert parse_qs(urlparse(ws_url).query)["speed"] == ["1.15"]
    assert parse_qs(urlparse(http_url).query)["speed"] == ["1.15"]


async def test_flux_speed_is_left_out_unless_set():
    from livekit.plugins.deepgram import TTSv2

    tts = TTSv2(api_key="test-key", http_session=_RecordingSession())  # type: ignore[arg-type]

    for url in await _request_urls(tts):
        assert "speed" not in parse_qs(urlparse(url).query)


@pytest.mark.parametrize("speed", [0.5, 1.15, 1.5])
async def test_flux_speed_accepts_steps_in_range(speed: float):
    from livekit.plugins.deepgram import TTSv2

    assert TTSv2(api_key="test-key", speed=speed)._opts.speed == speed


@pytest.mark.parametrize(("speed", "sent"), [(1.00000001, "1.0"), (0.1 * 3 * 5, "1.5")])
async def test_flux_near_step_speed_is_sent_as_the_exact_step(speed: float, sent: str):
    # float noise within the tolerance must not reach the API, which only takes 0.05 steps
    from livekit.plugins.deepgram import TTSv2

    tts = TTSv2(api_key="test-key", speed=speed, http_session=_RecordingSession())  # type: ignore[arg-type]
    for url in await _request_urls(tts):
        assert parse_qs(urlparse(url).query)["speed"] == [sent]

    tts.update_options(speed=speed)
    assert str(tts._opts.speed) == sent


# out of range, not finite, or not a multiple of 0.05
@pytest.mark.parametrize(
    "speed", [0.45, 1.55, float("inf"), float("-inf"), float("nan"), 1e308, 1.12]
)
async def test_flux_invalid_speed_is_rejected(speed: float):
    from livekit.plugins.deepgram import TTSv2

    with pytest.raises(ValueError, match="speed"):
        TTSv2(api_key="test-key", speed=speed)

    tts = TTSv2(api_key="test-key")
    with pytest.raises(ValueError, match="speed"):
        tts.update_options(speed=speed)
    assert tts._opts.speed is None


async def test_flux_update_options_speed_invalidates_pool():
    from livekit.plugins.deepgram import TTSv2

    tts = TTSv2(api_key="test-key")
    calls: list[bool] = []
    tts._pool.invalidate = lambda: calls.append(True)  # type: ignore[method-assign]

    tts.update_options(speed=0.9)
    assert tts._opts.speed == 0.9

    tts.update_options(speed=None)
    assert tts._opts.speed is None

    assert calls == [True, True]


# --- audio format of synthesize() requests -------------------------------------------


@pytest.mark.parametrize("flux", [False, True])
@pytest.mark.parametrize(
    "encoding, sends_container, sends_sample_rate",
    [
        ("linear16", True, True),
        ("mp3", False, False),
        ("opus", False, False),
        ("aac", False, False),
        ("flac", False, True),
    ],
)
async def test_synthesize_sends_only_the_format_params_the_encoding_accepts(
    flux: bool, encoding: str, sends_container: bool, sends_sample_rate: bool
):
    # Deepgram answers 400 to `container` on a compressed encoding and to `sample_rate`
    # on mp3, opus and aac, so sending them made synthesize() fail for those encodings.
    from livekit.plugins.deepgram import TTS
    from livekit.plugins.deepgram.tts_v2 import TTSv2

    tts = (TTSv2 if flux else TTS)(
        api_key="test-key",
        encoding=encoding,
        sample_rate=48000,
        http_session=_RecordingSession(),  # type: ignore[arg-type]
    )

    _, http_url = await _request_urls(tts)
    query = parse_qs(urlparse(http_url).query)

    assert query["encoding"] == [encoding]
    assert query.get("container") == (["none"] if sends_container else None)
    assert query.get("sample_rate") == (["48000"] if sends_sample_rate else None)


class _AudioSession:
    """Answers post() with a fixed audio body."""

    def __init__(self, body: bytes) -> None:
        self._body = body

    def post(self, url: str, **kwargs):  # noqa: ANN201
        body = self._body

        async def iter_chunks():  # noqa: ANN202
            yield body, True

        resp = SimpleNamespace(
            raise_for_status=lambda: None,
            content=SimpleNamespace(iter_chunks=iter_chunks),
        )

        class _Ctx:
            async def __aenter__(self_):  # noqa: ANN204, N805
                return resp

            async def __aexit__(self_, *exc):  # noqa: ANN204, N805
                return False

        return _Ctx()


class _InitRecordingEmitter(_FakeEmitter):
    def __init__(self) -> None:
        super().__init__()
        self.mime_type: str | None = None

    def initialize(self, *, mime_type: str, **kwargs) -> None:  # noqa: ANN003
        self.mime_type = mime_type

    def flush(self) -> None:
        pass


def _chunked_stream(tts):  # noqa: ANN001, ANN202
    from livekit.plugins.deepgram.tts import ChunkedStream

    stream = SimpleNamespace(
        _tts=tts,
        _opts=tts._opts,
        _input_text="hello",
        _conn_options=SimpleNamespace(timeout=5.0),
    )
    return ChunkedStream._run.__get__(stream)


async def test_synthesize_decodes_compressed_audio_with_its_own_mime_type():
    # The emitter was always told the bytes were PCM, whatever encoding was requested.
    from livekit.plugins.deepgram import TTS

    tts = TTS(api_key="test-key", encoding="mp3", http_session=_AudioSession(b"mp3-bytes"))  # type: ignore[arg-type]
    emitter = _InitRecordingEmitter()

    await _chunked_stream(tts)(emitter)

    assert emitter.mime_type == "audio/mp3"
    assert emitter.pushed == [b"mp3-bytes"]


@pytest.mark.parametrize("encoding", ["mulaw", "alaw"])
async def test_synthesize_rejects_an_encoding_the_pipeline_cannot_decode(encoding: str):
    from livekit.plugins.deepgram import TTS

    session = _RecordingSession()
    tts = TTS(api_key="test-key", encoding=encoding, sample_rate=8000, http_session=session)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=encoding):
        await _chunked_stream(tts)(_InitRecordingEmitter())

    assert session.urls == []


async def test_aura_stream_run_rejects_non_linear16_encoding():
    from livekit.plugins.deepgram.tts import SynthesizeStream

    stream = SimpleNamespace(_opts=SimpleNamespace(encoding="mulaw"))
    stream._run = SynthesizeStream._run.__get__(stream)

    with pytest.raises(ValueError, match="linear16"):
        await stream._run(_FakeEmitter())  # type: ignore[arg-type]


@pytest.mark.parametrize("flux", [False, True])
async def test_streaming_capability_follows_the_encoding(flux: bool):
    # The voice agent reads this flag to choose between stream() and a StreamAdapter
    # around synthesize(), so a compressed encoding must not advertise streaming.
    from livekit.plugins.deepgram import TTS
    from livekit.plugins.deepgram.tts_v2 import TTSv2

    cls = TTSv2 if flux else TTS

    assert cls(api_key="test-key").capabilities.streaming is True

    tts = cls(api_key="test-key", encoding="mp3")
    assert tts.capabilities.streaming is False

    tts.update_options(encoding="linear16")
    assert tts.capabilities.streaming is True

    tts.update_options(encoding="opus")
    assert tts.capabilities.streaming is False
