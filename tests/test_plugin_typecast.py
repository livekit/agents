from __future__ import annotations

import asyncio
import base64
import json
import wave
from collections.abc import AsyncIterator, Callable
from types import MappingProxyType
from typing import Any

import pytest
from aiohttp import ClientSession
from aiohttp.http import SERVER_SOFTWARE

from livekit.agents import APIConnectionError, APIConnectOptions, APIError, tts
from livekit.agents.types import USERDATA_TIMED_TRANSCRIPT
from livekit.plugins.typecast import tts as typecast_tts
from livekit.plugins.typecast.models import OutputOptions, PromptOptions
from livekit.plugins.typecast.version import __version__

pytestmark = pytest.mark.unit


def _wav_bytes(sample_rate: int = 32000) -> bytes:
    import io

    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * (sample_rate // 100))
    return output.getvalue()


def _record(audio: bytes = b"", **fields: Any) -> bytes:
    return json.dumps({"audio": base64.b64encode(audio).decode("ascii"), **fields}).encode() + b"\n"


class _FakeContent:
    def __init__(self, chunks: list[bytes], error: Exception | None = None) -> None:
        self._chunks = chunks
        self._error = error

    async def iter_any(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk
        if self._error is not None:
            raise self._error


class _FakeResponse:
    status = 200
    reason = "OK"
    content_type = "application/x-ndjson"

    def __init__(self, chunks: list[bytes], error: Exception | None = None) -> None:
        self.content = _FakeContent(chunks, error)

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


class _FakeHTTPClient:
    headers = MappingProxyType[str, str]({})
    skip_auto_headers: frozenset[str] = frozenset()


class _FakeSession(_FakeHTTPClient):
    def __init__(self, chunks: list[bytes], error: Exception | None = None) -> None:
        self.chunks = chunks
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.calls.append({"url": url, **kwargs})
        return _FakeResponse(self.chunks, self.error)


def _make_tts(session: _FakeSession, **kwargs: Any) -> typecast_tts.TTS:
    return typecast_tts.TTS(
        api_key="test-key",
        base_url="https://typecast.test/v1/text-to-speech",
        http_session=session,  # type: ignore[arg-type]
        **kwargs,
    )


async def _synthesize(tts: typecast_tts.TTS, text: str = "Hello world") -> list[Any]:
    async with tts.synthesize(text) as stream:
        return [frame async for frame in stream]


async def test_synthesize_accepts_exactly_2000_characters() -> None:
    text = "x" * 2000
    session = _FakeSession([_record(_wav_bytes(), words=[])])

    frames = await _synthesize(_make_tts(session), text)

    assert len(session.calls) == 1
    assert session.calls[0]["json"]["text"] == text
    assert sum(frame.frame.duration for frame in frames) > 0


async def test_synthesize_splits_overlong_text_at_separator_and_offsets_alignment() -> None:
    first_word, second_word = "a" * 1990, "b" * 11
    text = f"{first_word} {second_word}"

    def respond(chunk: str, _attempt: int) -> _FakeResponse:
        spans = [{"text": word, "start": 0.01, "end": 0.03} for word in chunk.split()]
        return _FakeResponse([_record(_wav_bytes(), words=spans)])

    session = _RequestAwareFakeSession(respond)
    provider = _make_tts(session)
    metrics = []
    provider.on("metrics_collected", metrics.append)
    frames = await _synthesize(provider, text)

    chunks = [call["json"]["text"] for call in session.calls]
    assert len(chunks) == 2
    assert all(len(chunk) <= 2000 for chunk in chunks)
    assert "".join(chunks) == text
    assert sum(frame.frame.duration for frame in frames) >= 0.019
    (usage,) = metrics
    assert usage.characters_count == len(text)
    assert usage.audio_duration == pytest.approx(sum(frame.frame.duration for frame in frames))
    timed = [
        item for frame in frames for item in frame.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
    ]
    assert "".join(timed) == text
    second = next(item for item in timed if str(item).strip() == second_word)
    assert second.start_time == pytest.approx(0.02, abs=0.005)


async def test_synthesize_splits_unbroken_text_over_2000_characters() -> None:
    text = "z" * 2001
    session = _FakeSession([_record(_wav_bytes(), words=[])])

    frames = await _synthesize(_make_tts(session), text)

    chunks = [call["json"]["text"] for call in session.calls]
    assert len(chunks) == 2
    assert all(len(chunk) <= 2000 for chunk in chunks)
    assert "".join(chunks) == text
    assert sum(frame.frame.duration for frame in frames) >= 0.019


async def test_synthesize_partial_chunk_failure_does_not_retry_completed_audio() -> None:
    text = "z" * 2001
    session = _RetryingFakeSession(
        [
            ([_record(_wav_bytes(), words=[])], None),
            ([_record(_wav_bytes(), words=[])], OSError("truncated second chunk")),
        ]
    )
    provider = _make_tts(session)
    frames: list[Any] = []
    errors = []
    provider.on("error", errors.append)

    with pytest.raises(APIConnectionError):
        async with provider.synthesize(
            text, conn_options=APIConnectOptions(max_retry=2, retry_interval=0)
        ) as stream:
            async for frame in stream:
                frames.append(frame)

    chunks = [call["json"]["text"] for call in session.calls]
    assert len(chunks) == 2
    assert "".join(chunks) == text
    assert sum(frame.frame.duration for frame in frames) > 0
    assert [error.recoverable for error in errors] == [False]


async def test_native_stream_splits_unbroken_text_over_2000_characters() -> None:
    text = "n" * 2001
    session = _FakeSession([_record(_wav_bytes(), words=[])])
    provider = _make_tts(session)

    async with provider.stream() as stream:
        stream.push_text(text)
        stream.end_input()
        frames = [frame async for frame in stream]

    chunks = [call["json"]["text"] for call in session.calls]
    assert len(chunks) == 2
    assert all(len(chunk) <= 2000 for chunk in chunks)
    assert "".join(chunks) == text
    assert sum(frame.frame.duration for frame in frames) >= 0.019
    timed = [
        item for frame in frames for item in frame.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
    ]
    assert "".join(timed) == text


async def test_synthesize_posts_to_timestamp_endpoint_and_emits_audio_and_word_alignment() -> None:
    audio = _wav_bytes()
    body = _record(audio, words=[{"text": "Hello", "start": 0.0, "end": 0.25}])
    # Split in the middle of the first NDJSON record to exercise transport buffering.
    session = _FakeSession([body[:17], body[17:]])
    frames = await _synthesize(_make_tts(session))

    (request,) = session.calls
    assert request["url"] == "https://typecast.test/v1/text-to-speech/stream/with-timestamps"
    assert request["headers"]["X-API-KEY"] == "test-key"
    assert (
        request["headers"]["User-Agent"]
        == f"livekit-plugins-typecast/{__version__} {SERVER_SOFTWARE}"
    )
    assert request["params"] == {"granularity": "word"}
    assert request["json"]["text"] == "Hello world"
    assert sum(frame.frame.duration for frame in frames) > 0
    timed = [
        item for frame in frames for item in frame.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
    ]
    assert [(str(item), item.start_time, item.end_time) for item in timed] == [("Hello", 0.0, 0.25)]


@pytest.mark.parametrize("header", ["User-Agent", "user-agent", "uSeR-aGeNt"])
async def test_user_agent_respects_case_insensitive_aiohttp_opt_out(header: str) -> None:
    async with ClientSession(skip_auto_headers=[header]) as session:
        headers = typecast_tts._request_headers(session, "test-key")
    assert headers["User-Agent"] == f"livekit-plugins-typecast/{__version__}"


async def test_synthesize_includes_configured_request_options_and_normalizes_base_url() -> None:
    session = _FakeSession([_record(_wav_bytes(), words=[])])
    tts = typecast_tts.TTS(
        api_key="test-key",
        base_url="https://typecast.test/v1/text-to-speech/",
        http_session=session,  # type: ignore[arg-type]
        model="ssfm-v21",
        voice="voice-test",
        language="eng",
    )
    await _synthesize(tts, "Hi")

    (request,) = session.calls
    assert request["url"] == "https://typecast.test/v1/text-to-speech/stream/with-timestamps"
    assert request["json"]["text"] == "Hi"
    assert request["json"]["voice_id"] == "voice-test"
    assert request["json"]["model"] == "ssfm-v21"
    assert request["json"]["language"] == "eng"


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("en", "eng"),
        ("en-US", "eng"),
        ("eng", "eng"),
        ("ko-KR", "kor"),
        ("zh-Hans-CN", "zho"),
        ("jpn", "jpn"),
        ("uk-UA", "ukr"),
        ("ukr", "ukr"),
        ("yue-HK", "yue"),
        ("yue", "yue"),
        ("nan-TW", "nan"),
        ("tgl-PH", "tgl"),
        ("xyz", "xyz"),
    ],
)
async def test_language_tags_are_normalized_for_typecast(language: str, expected: str) -> None:
    record = _record(_wav_bytes(), words=[])
    session = _FakeSession([record])
    provider = _make_tts(session, language=language)
    await _synthesize(provider)
    assert session.calls[-1]["json"]["language"] == expected

    provider.update_options(language=language)
    await _synthesize(provider)
    assert session.calls[-1]["json"]["language"] == expected


async def test_malformed_ndjson_raises_api_error() -> None:
    session = _FakeSession([b'{"audio": nope}\n'])

    with pytest.raises(APIError, match="Invalid Typecast streaming response"):
        await _synthesize(_make_tts(session))


async def test_response_body_failure_after_partial_audio_raises_connection_error() -> None:
    session = _FakeSession([_record(_wav_bytes(), words=[])], error=OSError("truncated body"))

    with pytest.raises(APIConnectionError):
        await _synthesize(_make_tts(session))


async def test_timestamps_only_record_emits_transcript_without_audio() -> None:
    session = _FakeSession(
        [
            _record(words=[{"text": "Only", "start": 0.1, "end": 0.4}]),
            _record(_wav_bytes(), words=[]),
        ]
    )
    frames = await _synthesize(_make_tts(session))

    transcript = [
        item for frame in frames for item in frame.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
    ]
    assert [(str(item), item.start_time, item.end_time) for item in transcript] == [
        ("Only", 0.1, 0.4)
    ]
    # The first record is timestamps-only; a following silent-but-valid WAV record
    # makes the overall synthesis satisfy the SDK's non-empty audio requirement.
    assert sum(frame.frame.duration for frame in frames) > 0


class _SequencedFakeSession(_FakeHTTPClient):
    def __init__(self, responses: list[list[bytes]]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.calls.append({"url": url, **kwargs})
        return _FakeResponse(self.responses.pop(0))


class _RetryingFakeSession(_FakeHTTPClient):
    def __init__(self, responses: list[tuple[list[bytes], Exception | None]]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.calls.append({"url": url, **kwargs})
        chunks, error = self.responses.pop(0)
        return _FakeResponse(chunks, error)


class _RequestAwareFakeSession(_FakeHTTPClient):
    def __init__(self, respond: Callable[[str, int], _FakeResponse]) -> None:
        self.respond = respond
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.calls.append({"url": url, **kwargs})
        return self.respond(kwargs["json"]["text"], len(self.calls))


async def test_stream_adapter_emits_sentence_text_with_audio_offsets() -> None:
    session = _SequencedFakeSession(
        [
            [_record(_wav_bytes(), words=[{"text": "First", "start": 0.002, "end": 0.008}])],
            [_record(_wav_bytes(), words=[{"text": "Second", "start": 0.003, "end": 0.009}])],
        ]
    )
    wrapped = _make_tts(session)  # type: ignore[arg-type]
    adapter = tts.StreamAdapter(tts=wrapped)
    async with adapter, adapter.stream() as stream:
        stream.push_text("First sentence has enough words. ")
        stream.push_text("Second sentence has enough words.")
        stream.end_input()
        frames = [frame async for frame in stream]

    timed = [
        item for frame in frames for item in frame.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
    ]
    sentences = [item for item in timed if item.strip()]
    assert [str(item) for item in sentences] == [
        "First sentence has enough words.",
        " Second sentence has enough words.",
    ]
    assert sentences[0].start_time == pytest.approx(0.0)
    assert sentences[1].start_time > sentences[0].start_time
    assert len(session.calls) == 2


async def test_stream_adapter_falls_back_to_sentence_text_without_timing() -> None:
    session = _FakeSession([_record(_wav_bytes(), words=[])])
    wrapped = _make_tts(session)
    adapter = tts.StreamAdapter(tts=wrapped)
    async with adapter, adapter.stream() as stream:
        stream.push_text("No timing is provided.")
        stream.end_input()
        frames = [frame async for frame in stream]

    sentences = [
        item
        for frame in frames
        for item in frame.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
        if item
    ]
    assert len(sentences) == 1
    assert str(sentences[0]) == "No timing is provided."
    assert sentences[0].start_time == pytest.approx(0.0)


async def test_native_stream_offsets_late_timings_and_preserves_whitespace() -> None:
    session = _SequencedFakeSession(
        [
            [
                _record(_wav_bytes(), words=[]),
                _record(words=[{"text": "First", "start": 0.002, "end": 0.008}]),
            ],
            [
                _record(_wav_bytes(), words=[]),
                _record(words=[{"text": "Second", "start": 0.003, "end": 0.009}]),
            ],
            [_record(_wav_bytes(), words=[])],
        ]
    )
    provider = _make_tts(session)  # type: ignore[arg-type]
    assert provider.capabilities.streaming and provider.capabilities.aligned_transcript
    async with provider.stream() as stream:
        stream.push_text("  First sentence has enough words.\n")
        stream.push_text(" Second sentence has enough words.  ")
        stream.push_text("Last sentence has no timing information.")
        stream.end_input()
        frames = [frame async for frame in stream]

    timed = [
        item for frame in frames for item in frame.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
    ]
    assert "".join(timed) == "  First\n Second  Last sentence has no timing information."
    words = [item for item in timed if item.strip()]
    assert words[0].start_time == pytest.approx(0.002)
    assert words[0].end_time == pytest.approx(0.008)
    assert words[1].start_time == pytest.approx(0.013)
    assert words[1].end_time == pytest.approx(0.019)
    assert words[2].start_time == pytest.approx(0.02)
    assert len(session.calls) == 3
    assert sum(frame.is_final for frame in frames) == 1


async def test_native_stream_propagates_partial_body_error_without_retry() -> None:
    session = _FakeSession([_record(_wav_bytes(), words=[])], error=OSError("truncated body"))
    provider = _make_tts(session)
    errors = []
    provider.on("error", errors.append)
    async with provider.stream() as stream:
        stream.push_text("No timing is provided.")
        stream.end_input()
        with pytest.raises(APIConnectionError):
            _ = [frame async for frame in stream]
    assert len(session.calls) == 1
    assert [error.recoverable for error in errors] == [False]


async def test_native_stream_reports_one_metric_and_keeps_its_voice() -> None:
    text = "First sentence has enough words. Second sentence has enough words."

    def respond(_text: str, attempt: int) -> _FakeResponse:
        if attempt == 1:
            provider.update_options(voice="new-voice")
        return _FakeResponse([_record(_wav_bytes(), words=[])])

    session = _RequestAwareFakeSession(respond)
    provider = _make_tts(session, voice="original-voice")
    metrics = []
    provider.on("metrics_collected", metrics.append)
    async with provider.stream() as stream:
        stream.push_text(text)
        stream.end_input()
        frames = [frame async for frame in stream]

    (usage,) = metrics
    assert usage.streamed
    assert usage.characters_count == len(text)
    assert usage.audio_duration == pytest.approx(sum(frame.frame.duration for frame in frames))
    await _synthesize(provider, "The next reply.")
    assert [request["json"]["model"] for request in session.calls] == ["ssfm-v31"] * 3
    assert [request["json"]["voice_id"] for request in session.calls] == [
        "original-voice",
        "original-voice",
        "new-voice",
    ]


async def test_native_stream_retries_only_the_sentence_that_failed_before_audio() -> None:
    first = "First sentence has enough words."
    second = "Second sentence has enough words."
    record = _record(_wav_bytes(), words=[])
    session = _RetryingFakeSession(
        [([record], None), ([], OSError("connection lost before audio")), ([record], None)]
    )
    provider = _make_tts(session)
    errors = []
    provider.on("error", errors.append)
    async with provider.stream(
        conn_options=APIConnectOptions(max_retry=1, retry_interval=0)
    ) as stream:
        stream.push_text(f"{first} {second}")
        stream.end_input()
        frames = [frame async for frame in stream]

    assert [request["json"]["text"] for request in session.calls] == [first, second, second]
    transcript = [
        item for frame in frames for item in frame.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
    ]
    assert "".join(transcript) == f"{first} {second}"
    assert errors == []


async def test_native_stream_cancellation_closes_sentence_response() -> None:
    started, exited = asyncio.Event(), asyncio.Event()

    class BlockingContent(_FakeContent):
        async def iter_any(self) -> AsyncIterator[bytes]:
            started.set()
            yield await asyncio.Future[bytes]()

    class BlockingResponse(_FakeResponse):
        def __init__(self) -> None:
            self.content = BlockingContent([])

        async def __aexit__(self, *args: object) -> None:
            exited.set()

    class BlockingSession(_FakeSession):
        def post(self, url: str, **kwargs: Any) -> _FakeResponse:
            return BlockingResponse()

    provider = _make_tts(BlockingSession([]))
    async with provider.stream() as stream:
        stream.push_text("Start a request before closing this stream. This sentence is pending.")
        await asyncio.wait_for(started.wait(), timeout=1)
    assert exited.is_set()


class _FakeVoiceResponse:
    status = 200
    reason = "OK"

    def __init__(self, voices: list[dict[str, Any]]) -> None:
        self._voices = voices

    async def __aenter__(self) -> _FakeVoiceResponse:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def json(self) -> list[dict[str, Any]]:
        return self._voices


class _FakeVoiceSession(_FakeHTTPClient):
    def __init__(self, voices: list[dict[str, Any]]) -> None:
        self.voices = voices
        self.get_calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> _FakeVoiceResponse:
        self.get_calls.append({"url": url, **kwargs})
        return _FakeVoiceResponse(self.voices)


async def test_list_voices_uses_v3_path_and_maps_mock_voice_schema() -> None:
    # This fixture exercises the client's parser contract; it does not assert provider
    # availability or make claims that the example is accepted by a live API.
    session = _FakeVoiceSession(
        [
            {
                "voice_id": "voice-1",
                "voice_name": {"en": "Sample Voice"},
                "models": [{"version": "ssfm-v30"}],
                "extra": "preserved as metadata",
            }
        ]
    )
    caller_agent = "example-client/1 typecast-integration/1 (source=api-docs; generated_by=codex)"
    session.headers = MappingProxyType({"User-Agent": caller_agent})
    tts_instance = typecast_tts.TTS(
        api_key="test-key",
        base_url="https://typecast.test/prefix/v1/text-to-speech/",
        http_session=session,  # type: ignore[arg-type]
    )

    voices = await tts_instance.list_voices(model="ssfm-v30")

    (request,) = session.get_calls
    assert request["url"] == "https://typecast.test/prefix/v3/voices"
    assert request["params"] == {"model": "ssfm-v30"}
    assert request["headers"]["X-API-KEY"] == "test-key"
    assert (
        request["headers"]["User-Agent"] == f"livekit-plugins-typecast/{__version__} {caller_agent}"
    )
    assert session.headers["User-Agent"] == caller_agent
    assert len(voices) == 1
    assert voices[0].id == "voice-1"
    assert voices[0].name == {"en": "Sample Voice"}
    assert voices[0].models == ["ssfm-v30"]
    assert voices[0].metadata == session.voices[0]


async def test_wav_stream_uses_32000_hz_emitter_rate() -> None:
    session = _FakeSession(
        [_record(_wav_bytes(32000), words=[{"text": "rate", "start": 0.0, "end": 0.01}])]
    )
    tts_instance = _make_tts(session, output_options=OutputOptions(audio_format="wav"))
    frames = await _synthesize(tts_instance, "rate")

    assert tts_instance.sample_rate == 32000
    assert frames
    assert all(frame.frame.sample_rate == 32000 for frame in frames)


@pytest.mark.parametrize(
    ("model", "prompt_options", "expected_prompt"),
    [
        (
            "ssfm-v21",
            PromptOptions(emotion_preset="happy", emotion_intensity=1.4),
            {"emotion_preset": "happy", "emotion_intensity": 1.4},
        ),
        (
            "ssfm-v30",
            PromptOptions(emotion_type="smart", previous_text="Before", next_text="After"),
            {"emotion_type": "smart", "previous_text": "Before", "next_text": "After"},
        ),
    ],
)
async def test_prompt_options_are_serialized_in_mocked_stream_request(
    model: str, prompt_options: PromptOptions, expected_prompt: dict[str, Any]
) -> None:
    # These assertions check local serialization only, not live endpoint acceptance.
    session = _FakeSession([_record(_wav_bytes(), words=[])])
    await _synthesize(
        _make_tts(session, model=model, prompt_options=prompt_options),
        "prompt check",
    )

    assert session.calls[0]["json"]["prompt"] == expected_prompt


@pytest.mark.parametrize(
    ("options", "error"),
    [
        (
            {"prompt_options": PromptOptions(emotion_type="smart")},
            "ssfm-v21 supports preset emotion only",
        ),
        (
            {"output_options": OutputOptions(volume=0, target_lufs=-16)},
            "volume and target_lufs cannot be used together",
        ),
        (
            {"prompt_options": PromptOptions(previous_text="Before")},
            "previous_text and next_text require smart emotion",
        ),
    ],
)
def test_invalid_options_fail_on_initialization_and_update(
    options: dict[str, Any], error: str
) -> None:
    session = _FakeSession([])
    with pytest.raises(ValueError, match=error):
        _make_tts(session, model="ssfm-v21", **options)

    speech = _make_tts(session, model="ssfm-v21")
    with pytest.raises(ValueError, match=error):
        speech.update_options(**options)

    assert session.calls == []


async def test_invalid_model_update_keeps_previous_options() -> None:
    record = _record(_wav_bytes(), words=[])
    session = _FakeSession([record, record])
    speech = _make_tts(
        session,
        voice="voice-1",
        model="ssfm-v31",
        prompt_options=PromptOptions(emotion_type="smart"),
    )
    with pytest.raises(ValueError, match="ssfm-v21 supports preset emotion only"):
        speech.update_options(model="ssfm-v21", voice="voice-2")

    await _synthesize(speech)
    speech.update_options(model="ssfm-v21", voice="voice-2", prompt_options=PromptOptions())
    await _synthesize(speech)

    first, second = (call["json"] for call in session.calls)
    assert (first["model"], first["voice_id"], first["prompt"]["emotion_type"]) == (
        "ssfm-v31",
        "voice-1",
        "smart",
    )
    assert (second["model"], second["voice_id"]) == ("ssfm-v21", "voice-2")
    assert "emotion_type" not in second["prompt"]


async def test_character_granularity_uses_character_spans() -> None:
    session = _FakeSession(
        [
            _record(
                _wav_bytes(),
                words=None,
                characters=[
                    {"text": "H", "start": 0.0, "end": 0.1},
                    {"text": "i", "start": 0.1, "end": 0.2},
                ],
            )
        ]
    )
    frames = await _synthesize(_make_tts(session, timestamp_granularity="character"), "Hi")
    assert session.calls[0]["params"] == {"granularity": "char"}

    transcript = [
        item for frame in frames for item in frame.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
    ]
    assert [(str(item), item.start_time, item.end_time) for item in transcript] == [
        ("H", 0.0, 0.1),
        ("i", 0.1, 0.2),
    ]


async def test_native_stream_preserves_interword_and_suffix_punctuation_at_eof() -> None:
    session = _FakeSession(
        [
            _record(
                _wav_bytes(),
                words=[
                    {"text": "Wait", "start": 0.0, "end": 0.2},
                    {"text": "now", "start": 0.3, "end": 0.5},
                ],
            )
        ]
    )
    provider = _make_tts(session)
    async with provider.stream() as stream:
        stream.push_text("Wait... now!")
        stream.end_input()
        frames = [frame async for frame in stream]

    transcript = [
        item for frame in frames for item in frame.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
    ]
    assert "".join(transcript) == "Wait... now!"
    assert len(session.calls) == 1


@pytest.mark.parametrize(
    ("source", "words", "expected"),
    [
        ("I said 1 done, now!", ["I", "said", "one", "done", "now"], "I said one done, now!"),
        ("1 onerous task, now!", ["one", "onerous", "task", "now"], "one onerous task, now!"),
        ("你好世界, again!", ["你好", "世界", "again"], "你好世界, again!"),
    ],
)
async def test_word_alignment_uses_boundaries_when_skipping_source_text(
    source: str, words: list[str], expected: str
) -> None:
    spans = [{"text": word, "start": i / 10, "end": (i + 1) / 10} for i, word in enumerate(words)]
    session = _FakeSession([_record(_wav_bytes(), words=spans)])
    frames = await _synthesize(_make_tts(session), source)

    transcript = [
        item for frame in frames for item in frame.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
    ]
    assert "".join(transcript) == expected


async def test_word_alignment_keeps_space_before_quote_after_normalized_number() -> None:
    session = _FakeSession(
        [
            _record(
                _wav_bytes(),
                words=[
                    {"text": "I", "start": 0.0, "end": 0.1},
                    {"text": "have", "start": 0.1, "end": 0.2},
                    {"text": "two", "start": 0.2, "end": 0.3},
                    {"text": '"dogs"', "start": 0.3, "end": 0.5},
                ],
            )
        ]
    )
    frames = await _synthesize(_make_tts(session), 'I have 2 "dogs".')

    transcript = [
        item for frame in frames for item in frame.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
    ]
    assert "".join(transcript) == 'I have two "dogs".'


async def test_word_alignment_attaches_possessive_after_normalized_number() -> None:
    session = _FakeSession(
        [
            _record(
                _wav_bytes(),
                words=[
                    {"text": "It's", "start": 0.0, "end": 0.2},
                    {"text": "two", "start": 0.3, "end": 0.5},
                    {"text": "'s", "start": 0.5, "end": 0.6},
                    {"text": "turn", "start": 0.7, "end": 0.9},
                ],
            )
        ]
    )
    frames = await _synthesize(_make_tts(session), "It's 2's turn.")

    transcript = [
        item for frame in frames for item in frame.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
    ]
    assert "".join(transcript) == "It's two's turn."


async def test_retry_before_audio_resets_word_alignment_cursor() -> None:
    session = _RetryingFakeSession(
        [
            (
                [_record(words=[{"text": "middle", "start": 0.1, "end": 0.2}])],
                OSError("connection lost before audio"),
            ),
            (
                [
                    _record(
                        _wav_bytes(),
                        words=[
                            {"text": "Start", "start": 0.0, "end": 0.1},
                            {"text": "middle", "start": 0.1, "end": 0.2},
                        ],
                    )
                ],
                None,
            ),
        ]
    )
    provider = _make_tts(session)  # type: ignore[arg-type]
    text = "Start middle again."
    async with provider.synthesize(
        text, conn_options=APIConnectOptions(max_retry=1, retry_interval=0)
    ) as stream:
        frames = [frame async for frame in stream]

    transcript = [
        item for frame in frames for item in frame.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
    ]
    assert "".join(transcript) == "Start middle"
    assert len(session.calls) == 2


def test_split_text_keeps_decimal_amount_together() -> None:
    text = "a " * 998 + "$12.50 is the price"
    parts = list(typecast_tts._split_text(text))

    assert "".join(parts) == text
    assert all(len(part) <= 2000 for part in parts)
    assert parts == ["a " * 998, "$12.50 is the price"]
