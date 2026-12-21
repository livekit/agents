from __future__ import annotations

import asyncio
import base64
import io
import json
from collections.abc import AsyncIterator
from typing import Any, Literal, cast
from unittest.mock import Mock

import aiohttp
import av
import pytest

from livekit.agents import (
    Agent,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    tts,
)
from livekit.agents.metrics import TTSMetrics
from livekit.agents.types import USERDATA_TIMED_TRANSCRIPT
from livekit.agents.voice.agent import ModelSettings
from livekit.agents.voice.events import UserInputTranscribedEvent
from livekit.plugins.byteplus import TTS

pytestmark = pytest.mark.unit

_READY = {"event": "ready", "session_id": "test-session"}
_CLOSED = {"event": "final", "is_final": True, "reason": "TTS_STREAM_FINAL_REASON_CLOSED"}


@pytest.fixture(autouse=True)
def byteplus_test_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only region-specific tests should use a non-default synthesis endpoint."""
    monkeypatch.delenv("BYTEPLUS_TTS_BASE_URL", raising=False)


@pytest.mark.parametrize(
    "model", ["seed-tts-2.0", "seed-icl-2.0", "seed-icl-1.0", "volc.megatts.default"]
)
def test_only_overseas_v3_model_is_supported(model: str) -> None:
    with pytest.raises(ValueError, match="dola-seed-tts-3.0"):
        TTS(api_key="test-key", model=model)

    provider = TTS(api_key="test-key")
    with pytest.raises(ValueError, match="dola-seed-tts-3.0"):
        provider.update_options(model=model)
    assert provider.model == "dola-seed-tts-3.0" and provider.capabilities.streaming


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("speech_rate", 25),
        ("loudness_rate", -25),
        ("context_texts", ["Warm"]),
        ("section_id", "conversation"),
        ("disable_markdown_filter", True),
        ("explicit_language", "en"),
        ("explicit_dialect", "sichuan"),
        ("enable_timestamp", True),
        ("use_cache", True),
        ("extra_additions", {}),
    ],
)
def test_legacy_options_are_not_part_of_the_api(name: str, value: Any) -> None:
    with pytest.raises(TypeError, match=name):
        TTS(api_key="test-key", **{name: value})
    with pytest.raises(TypeError, match=name):
        TTS(api_key="test-key").update_options(**{name: value})


def test_v3_uses_api_key_and_ignores_old_environment_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BYTEPLUS_API_KEY", raising=False)
    monkeypatch.setenv("BYTEPLUS_APP_ID", "old-app")
    monkeypatch.setenv("BYTEPLUS_ACCESS_KEY", "old-key")
    with pytest.raises(ValueError, match="BYTEPLUS_API_KEY"):
        TTS()
    with pytest.raises(TypeError, match="app_id"):
        TTS(**{"app_id": "old-app", "access_key": "old-key"})
    monkeypatch.setenv("BYTEPLUS_API_KEY", "test-key")
    assert TTS()._opts.api_key == "test-key"
    assert TTS(api_key="explicit-key")._opts.api_key == "explicit-key"


def test_v3_is_default_and_subtitles_do_not_select_transport() -> None:
    provider = TTS(api_key="test-key")
    assert provider.model == "dola-seed-tts-3.0"
    assert provider._opts.voice == "multi_female_tuanzi_v3_uranus_bigtts"
    assert provider.capabilities.streaming and not provider.capabilities.aligned_transcript
    provider.update_options(enable_subtitle=True)
    assert provider.capabilities.streaming and provider.capabilities.aligned_transcript
    provider.update_options(enable_subtitle=False)
    assert provider.capabilities.streaming and not provider.capabilities.aligned_transcript


@pytest.mark.parametrize("update", [True, False])
def test_tts_accepts_the_transcription_event_language(update: bool) -> None:
    language = UserInputTranscribedEvent(transcript="hello", is_final=True, language="en").language
    assert language is not None
    if update:
        provider = TTS(api_key="test")
        provider.update_options(language_code=language)
    else:
        provider = TTS(api_key="test", language_code=language)
    assert provider._opts.language_code == "en"


def test_environment_endpoint_controls_subtitle_availability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BYTEPLUS_TTS_BASE_URL", "https://voice.eu-west.bytepluses.com")
    with pytest.raises(ValueError, match="EU"):
        TTS(api_key="test", enable_subtitle=True)
    ap = TTS(
        api_key="test", base_url="https://voice.ap-southeast-1.bytepluses.com", enable_subtitle=True
    )
    assert ap.capabilities.aligned_transcript


@pytest.mark.parametrize(
    ("options", "field"),
    [
        ({"model": "doubao-seed-tts-3.0"}, "dola-seed-tts-3.0"),
        ({"bit_rate": 64000}, "bit_rate"),
        ({"audio_format": "ogg_opus", "sample_rate": 24000}, "48000"),
        ({"audio_format": "mp3", "bit_rate": 96000}, "bit_rate"),
        ({"audio_format": "mp3", "sample_rate": 8000, "bit_rate": 160000}, "bit_rate"),
        ({"enable_subtitle": True, "language_code": "hi"}, "subtitle"),
        ({"enable_subtitle": True, "base_url": "https://voice.eu-west.bytepluses.com"}, "EU"),
        ({"enable_subtitle": True, "base_url": "https://voice.eu-west.bytepluses.com.:443"}, "EU"),
        ({"base_url": "https://example.org:bad"}, "port"),
        ({"base_url": "https://[::1]:65536"}, "port"),
        ({"voice": "multi_male_tim_v3_uranus_bigtts", "similarity_boost": True}, "cloned"),
        ({"speed": 2.1}, "speed"),
        ({"first_sentence_flush": "false"}, "first_sentence_flush"),
        ({"volume": True}, "volume"),
        ({"pronunciation_dictionary": ["missing separator"]}, "pronunciation_dictionary"),
    ],
)
def test_v3_invalid_settings_are_rejected(options: dict[str, Any], field: str) -> None:
    with pytest.raises(ValueError, match=field):
        TTS(api_key="test-key", **options)


def test_v3_options_update_atomically_and_keep_sample_rate() -> None:
    provider = TTS(api_key="test-key", audio_format="ogg_opus", language_code="pt-BR")
    assert provider.sample_rate == 48000
    provider.update_options(language_code="zh-CN-x-sichuan", enable_subtitle=True)
    with pytest.raises(ValueError, match="subtitle"):
        provider.update_options(language_code="hi", session_id="next")
    assert provider._opts.language_code == "zh-CN-x-sichuan" and provider._opts.session_id is None

    with pytest.raises(TypeError, match="sample_rate"):
        provider.update_options(**{"sample_rate": 24000})
    provider.update_options(language_code="en", instructions=["Warm"])
    provider.update_options(session_id="next", enable_markdown_filter=False)
    assert provider._opts.instructions == ["Warm"]
    assert provider._opts.session_id == "next" and provider._opts.enable_markdown_filter is False
    provider.update_options(instructions=None)
    assert provider._opts.instructions is None and provider.sample_rate == 48000


def test_http_length_rejected_before_request() -> None:
    with pytest.raises(ValueError, match="10000"):
        TTS(api_key="test-key").synthesize("a" * 10001)


class _FakeContent:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def iter_any(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


class _FakeResponse:
    headers = {"X-Request-Id": "provider-request-id"}
    status = 200

    def __init__(self, content: _FakeContent) -> None:
        self.content = content

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, *_args: object) -> None:
        pass


def _line(event: dict[str, Any]) -> bytes:
    return json.dumps(event).encode() + b"\n"


def _audio_line(pcm: bytes) -> bytes:
    return _line({"event": "audio", "audio": base64.b64encode(pcm).decode()})


@pytest.mark.virtual_time
@pytest.mark.parametrize("at_construction", [False, True])
async def test_default_agent_uses_http_for_trailing_silence(at_construction: bool) -> None:
    http = Mock(spec=aiohttp.ClientSession)
    pcm = b"\x12\x34" * 2400
    http.post.return_value = _FakeResponse(_FakeContent([_audio_line(pcm), _line(_CLOSED)]))
    async with TTS(
        api_key="fake", silence_duration=100 if at_construction else None, http_session=http
    ) as provider:
        if not at_construction:
            provider.update_options(silence_duration=100)
        agent = Mock(spec=Agent)
        activity = agent._get_activity_or_raise.return_value
        activity.tts = provider
        activity._resolve_expressive_options.return_value = None
        activity.session.conn_options.tts_conn_options = APIConnectOptions(max_retry=0)

        async def text() -> AsyncIterator[str]:
            yield "Hello world."

        frames = [frame async for frame in Agent.default.tts_node(agent, text(), ModelSettings())]
        assert b"".join(bytes(frame.data) for frame in frames).startswith(pcm)
        assert http.post.call_args.kwargs["json"]["silence_duration"] == 100
        assert not provider.capabilities.streaming
        provider.update_options(silence_duration=0)
        assert provider.capabilities.streaming


@pytest.mark.virtual_time
async def test_v3_http_sends_native_text_or_ssml_and_receives_audio() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    pcm = b"\x01\x00" * 512
    response = [_line(_READY), _audio_line(pcm), _line(_CLOSED)]

    class Session:
        def post(self, url: str, **kwargs: Any) -> _FakeResponse:
            calls.append((url, kwargs))
            return _FakeResponse(_FakeContent(response))

    provider = TTS(
        api_key="test-key",
        voice="my/clone",
        language_code="en-GB",
        speed=1.125,
        volume=0.75,
        instructions=["Warm"],
        session_id="conversation",
        enable_markdown_filter=True,
        pronunciation_dictionary=["omg/oh my god"],
        similarity_boost=True,
        silence_duration=100,
        http_session=cast(aiohttp.ClientSession, Session()),
    )
    metrics: list[TTSMetrics] = []
    provider.on("metrics_collected", metrics.append)
    with pytest.raises(ValueError, match="silence_duration"):
        provider.stream()
    texts = ((" [happy] Hi!\n", False), ("\n<speak>Hi!</speak> ", True))
    for text, is_ssml in texts:
        async with provider.synthesize(text, ssml=is_ssml) as stream:
            assert bytes((await stream.collect()).data) == pcm
        url, kwargs = calls[-1]
        assert url.endswith("/api/v3/text-to-speech/my%2Fclone/streaming")
        headers = kwargs["headers"]
        assert headers["X-Api-Key"] == "test-key" and "X-Api-Resource-Id" not in headers
        body = kwargs["json"]
        assert body["ssml" if is_ssml else "text"] == text
        assert ("text" in body) != ("ssml" in body)
        assert body["model_id"] == "dola-seed-tts-3.0"
        assert body["voice_settings"] == {
            "speed": 1.125,
            "volume": 0.75,
            "pitch": 0,
            "instructions": ["Warm"],
            "similarity_boost": True,
        }
        assert body["output_format"] == {"format": "pcm", "sample_rate": 24000}
        assert body["session_id"] == "conversation" and body["language_code"] == "en-GB"
        assert body["silence_duration"] == 100 and body["enable_markdown_filter"] is True
        assert body["pronunciation_dictionary"] == {"tone": ["omg/oh my god"]}
        assert "req_params" not in body and "fidelity_boost" not in body
    assert [metric.characters_count for metric in metrics] == [len(text) for text, _ in texts]
    assert [metric.metadata.model_name for metric in metrics] == [provider.model] * len(texts)


@pytest.mark.virtual_time
@pytest.mark.parametrize("text", ["", "\t\N{EM SPACE}\n"])
async def test_http_blank_input_skips_request(text: str) -> None:
    session = Mock(spec=aiohttp.ClientSession)
    provider = TTS(api_key="key", http_session=session)
    async with provider.synthesize(text) as stream:
        assert [event async for event in stream] == []
    session.post.assert_not_called()


@pytest.mark.virtual_time
async def test_http_remote_499_fails_synthesis_with_original_status() -> None:
    body = {"error": {"message": "upstream closed the request", "request_id": "remote-499"}}
    response = _FakeResponse(_FakeContent([_line(body)]))
    response.status = 499
    session = Mock(spec=aiohttp.ClientSession)
    session.post.return_value = response
    provider = TTS(api_key="key", http_session=session)
    errors: list[tts.TTSError] = []
    metrics: list[TTSMetrics] = []
    provider.on("error", errors.append)
    provider.on("metrics_collected", metrics.append)

    async with provider.synthesize("hello", conn_options=APIConnectOptions(max_retry=1)) as stream:
        with pytest.raises(APIConnectionError, match="499") as exc:
            async for _ in stream:
                pytest.fail("emitted audio for a failed HTTP response")
    assert not exc.value.retryable and session.post.call_count == 1
    status = exc.value.__cause__
    assert isinstance(status, APIStatusError) and status.status_code == 499
    assert status.request_id == "remote-499" and status.body == body
    assert len(errors) == 1 and errors[0].error is exc.value and not errors[0].recoverable
    assert not metrics


@pytest.mark.virtual_time
@pytest.mark.parametrize("disconnect", [False, True], ids=["local-cancel", "remote-disconnect"])
async def test_http_partial_audio_is_not_success_on_close(disconnect: bool) -> None:
    received = asyncio.Event()

    class Interrupted(_FakeContent):
        async def iter_any(self) -> AsyncIterator[bytes]:
            yield _audio_line(b"\x01\0" * 2400)
            await received.wait()
            raise aiohttp.ClientPayloadError("incomplete response")

    session = Mock(spec=aiohttp.ClientSession)
    session.post.return_value = _FakeResponse(Interrupted([]))
    provider = TTS(api_key="key", http_session=session)
    errors: list[tts.TTSError] = []
    metrics: list[TTSMetrics] = []
    provider.on("error", errors.append)
    provider.on("metrics_collected", metrics.append)

    async with provider.synthesize("hello", conn_options=APIConnectOptions(max_retry=1)) as stream:
        assert (await anext(stream)).frame.duration > 0
        if disconnect:
            received.set()
            with pytest.raises(APIConnectionError) as exc:
                await stream.collect()
            assert not exc.value.retryable
    assert session.post.call_count == 1
    if disconnect:
        assert len(errors) == 1 and not errors[0].recoverable and not metrics
    else:
        assert not errors and len(metrics) == 1 and metrics[0].cancelled


@pytest.mark.virtual_time
@pytest.mark.parametrize("after_audio", [False, True])
async def test_v3_http_retries_rate_limit_only_before_playback(after_audio: bool) -> None:
    pcm = b"\x01\x00" * 2400
    audio_line = _audio_line(pcm)
    client_received = asyncio.Event()

    class RateLimit(_FakeContent):
        async def iter_any(self) -> AsyncIterator[bytes]:
            yield _line(_READY)
            if after_audio:
                yield audio_line
                await client_received.wait()
            yield (
                b'{"event":"error","error":{"type":"rate_limit_error",'
                b'"code":"rate_limit_exceeded","request_id":"r1"}}\n'
            )

    class Session:
        calls = 0

        def post(self, _url: str, **_kwargs: Any) -> _FakeResponse:
            self.calls += 1
            content = (
                RateLimit([])
                if self.calls == 1
                else _FakeContent([_line(_READY), audio_line, _line(_CLOSED)])
            )
            return _FakeResponse(content)

    session = Session()
    provider = TTS(api_key="key", http_session=cast(aiohttp.ClientSession, session))
    async with provider.synthesize(
        "Hello", conn_options=APIConnectOptions(max_retry=1, retry_interval=0)
    ) as stream:
        if after_audio:
            assert (await anext(stream)).frame.duration > 0
            client_received.set()
            with pytest.raises(APIStatusError) as error:
                await stream.collect()
            assert error.value.status_code == 429 and error.value.request_id == "r1"
            assert not error.value.retryable and session.calls == 1
        else:
            assert bytes((await stream.collect()).data) == pcm
            assert session.calls == 2


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    "failure",
    [
        aiohttp.InvalidURL("https://invalid.test:bad"),
        aiohttp.ClientConnectorCertificateError(
            Mock(host="example.test", port=443, is_ssl=True), ValueError("certificate mismatch")
        ),
        aiohttp.ServerFingerprintMismatch(b"expected", b"actual", "example.test", 443),
    ],
)
async def test_http_does_not_retry_invalid_endpoint_or_certificate(failure: Exception) -> None:
    session = Mock(spec=aiohttp.ClientSession)
    session.post.side_effect = failure
    provider = TTS(api_key="key", http_session=session)
    async with provider.synthesize("hello", conn_options=APIConnectOptions(max_retry=1)) as stream:
        with pytest.raises(APIConnectionError) as exc:
            await stream.collect()
    assert session.post.call_count == 1
    assert not exc.value.retryable
    assert exc.value.__cause__ is failure


@pytest.mark.virtual_time
async def test_http_connect_deadline_includes_wait_for_pooled_connection() -> None:
    occupied = asyncio.Event()
    trace = aiohttp.TraceConfig()

    async def hold_slot(*_: object) -> None:
        occupied.set()
        await asyncio.Future[None]()  # Hold the only slot before DNS or socket creation.

    trace.on_connection_create_start.append(hold_slot)
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=1), trace_configs=[trace]
    ) as session:
        provider = TTS(
            api_key="key", base_url="https://127.0.0.1", request_timeout=4, http_session=session
        )
        async with provider.synthesize("first", conn_options=APIConnectOptions(max_retry=0)):
            await occupied.wait()
            clock = asyncio.get_running_loop()
            start = clock.time()
            async with provider.synthesize(
                "queued", conn_options=APIConnectOptions(timeout=0.25, max_retry=0)
            ) as stream:
                with pytest.raises(APITimeoutError):
                    await stream.collect()
            assert clock.time() - start == pytest.approx(0.25)


def _encode_mp3(*, sample_rate: int, duration: float) -> bytes:
    output = io.BytesIO()
    container = av.open(output, mode="w", format="mp3")
    stream = container.add_stream("libmp3lame", rate=sample_rate)
    frame = av.AudioFrame(format="s16", layout="mono", samples=int(sample_rate * duration))
    frame.sample_rate = sample_rate
    frame.planes[0].update(b"\0\0" * frame.samples)
    for packet in stream.encode(frame):
        container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return output.getvalue()


@pytest.mark.virtual_time
async def test_http_mp3_alignment_without_word_timings_uses_decoded_duration() -> None:
    mp3 = _encode_mp3(sample_rate=24000, duration=0.5)
    content = _FakeContent(
        [
            _audio_line(mp3),
            _line({"event": "alignment", "text": "Hello.", "words": []}),
            _line(_CLOSED),
        ]
    )
    session = Mock(spec=aiohttp.ClientSession)
    session.post.return_value = _FakeResponse(content)
    async with TTS(api_key="fake", audio_format="mp3", http_session=session) as provider:
        async with provider.synthesize("Hello.") as stream:
            frames = [event.frame async for event in stream]
    marks = [mark for frame in frames for mark in frame.userdata[USERDATA_TIMED_TRANSCRIPT]]
    duration = sum(frame.duration for frame in frames)
    assert duration == pytest.approx(0.5, abs=0.05)
    assert list(marks) == ["Hello."]
    # LiveKit can append a 10 ms final marker after its idle flush; the
    # fallback should cover the decoded audio without counting that marker.
    assert marks[0].start_time == 0
    assert marks[0].end_time == pytest.approx(duration, abs=0.0101)
    assert marks[0].end_time <= duration + 1e-9


@pytest.mark.virtual_time
@pytest.mark.parametrize("words", [[], [{"word": " ", "startTime": 0, "endTime": 0.1}]])
async def test_http_untimed_segments_sharing_audio_keep_all_text(words: list[dict]) -> None:
    session = Mock(spec=aiohttp.ClientSession)
    session.post.return_value = _FakeResponse(
        _FakeContent(
            [
                _audio_line(b"\x01\0" * 4800),
                _line({"event": "alignment", "text": "One.", "words": words}),
                _line({"event": "alignment", "text": "Two.", "words": words}),
                _line(_CLOSED),
            ]
        )
    )
    async with TTS(api_key="fake", http_session=session) as provider:
        async with provider.synthesize("One.Two.") as stream:
            marks = [
                mark
                async for event in stream
                for mark in event.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
            ]
    assert "".join(marks) == "One.Two."
    assert all(0 <= mark.start_time <= mark.end_time <= 0.2 for mark in marks)


@pytest.mark.virtual_time
@pytest.mark.parametrize(("word", "start", "end"), [("First", 0, 0.05), ("last.", 0.15, 0.2)])
async def test_partly_timed_sentence_uses_audio_bounds_for_missing_edge(
    word: str, start: float, end: float
) -> None:
    text = "First and last."
    event = {
        "event": "alignment",
        "text": text,
        "words": [{"word": word, "startTime": start, "endTime": end}],
    }
    http = Mock(spec=aiohttp.ClientSession)
    http.post.return_value = _FakeResponse(
        _FakeContent([_audio_line(b"\x12\x34" * 4800), _line(event), _line(_CLOSED)])
    )
    async with (
        TTS(api_key="fake", http_session=http) as provider,
        provider.synthesize(text) as stream,
    ):
        marks = [w async for ev in stream for w in ev.frame.userdata[USERDATA_TIMED_TRANSCRIPT]]
    assert [(str(w), w.start_time, w.end_time) for w in marks] == [(text, 0, 0.2)]


@pytest.mark.virtual_time
@pytest.mark.parametrize("audio_format", ["pcm", "mp3"])
async def test_http_untimed_then_timed_subtitles_wait_for_audio(
    audio_format: Literal["pcm", "mp3"],
) -> None:
    audio = (
        b"\x01\0" * 12000 if audio_format == "pcm" else _encode_mp3(sample_rate=24000, duration=0.5)
    )
    records = [
        _line({"event": "alignment", "text": "One.", "words": []}),
        _line(
            {
                "event": "alignment",
                "text": "Two.",
                "words": [{"word": "Two.", "startTime": 0.25, "endTime": 0.5}],
            }
        ),
    ]
    records.insert(2 if audio_format == "pcm" else 0, _audio_line(audio))
    session = Mock(spec=aiohttp.ClientSession)
    session.post.return_value = _FakeResponse(_FakeContent([*records, _line(_CLOSED)]))
    async with TTS(api_key="fake", audio_format=audio_format, http_session=session) as provider:
        async with provider.synthesize("One.Two.") as stream:
            marks = [
                mark
                async for event in stream
                for mark in event.frame.userdata[USERDATA_TIMED_TRANSCRIPT]
            ]
    assert [(str(mark), mark.start_time, mark.end_time) for mark in marks] == [
        ("One.", 0, 0.25),
        ("Two.", 0.25, 0.5),
    ]
