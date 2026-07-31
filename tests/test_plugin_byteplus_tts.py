from __future__ import annotations

import asyncio
import base64
import io
import json
from collections.abc import AsyncIterator
from typing import Any, cast

import aiohttp
import pytest

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    tokenize,
    tts,
)
from livekit.agents.metrics import TTSMetrics
from livekit.agents.types import USERDATA_TIMED_TRANSCRIPT
from livekit.agents.voice.io import TimedString
from livekit.plugins import byteplus
from livekit.plugins.byteplus import TTS, AIGCMetadata, tts as byteplus_tts

pytestmark = pytest.mark.unit


class _FakeContent:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    def __aiter__(self) -> AsyncIterator[bytes]:
        raise AssertionError("response content must be consumed with iter_any()")

    def iter_any(self) -> AsyncIterator[bytes]:
        return self._iter_chunks()

    async def _iter_chunks(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


class _FakeResponse:
    headers = {"X-Tt-Logid": "provider-request-id"}

    def __init__(self, chunks: list[bytes], *, status: int = 200) -> None:
        self.content = _FakeContent(chunks)
        self.status = status

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    async def text(self) -> str:
        return ""


class _FakeSession:
    def __init__(
        self,
        responses: list[list[bytes]],
        *,
        status: int = 200,
        statuses: list[int] | None = None,
    ) -> None:
        self._responses = iter(responses)
        self._status = status
        self._statuses = iter(statuses) if statuses is not None else None
        self.texts: list[str] = []
        self.payloads: list[dict[str, Any]] = []
        self.resource_ids: list[str] = []

    def post(self, _url: str, **_kwargs: Any) -> _FakeResponse:
        self.texts.append(_kwargs["json"]["req_params"]["text"])
        self.payloads.append(_kwargs["json"])
        self.resource_ids.append(_kwargs["headers"]["X-Api-Resource-Id"])
        status = next(self._statuses) if self._statuses is not None else self._status
        return _FakeResponse(next(self._responses), status=status)


class _PartialContent(_FakeContent):
    def __init__(self, pcm: bytes, audio_received: asyncio.Event, failure: str) -> None:
        super().__init__(
            [json.dumps({"code": 0, "data": base64.b64encode(pcm).decode("ascii")}).encode()]
        )
        self._audio_received = audio_received
        self._failure = failure

    async def _iter_chunks(self) -> AsyncIterator[bytes]:
        async for chunk in super()._iter_chunks():
            yield chunk
        await self._audio_received.wait()
        if self._failure == "connection":
            raise aiohttp.ClientConnectionError("connection lost after audio")
        if self._failure == "timeout":
            raise asyncio.TimeoutError
        if self._failure == "provider":
            yield b'{"code": 55000000, "message": "server failure"}'


class _PartialSession(_FakeSession):
    def __init__(self, pcm: bytes, audio_received: asyncio.Event, failure: str) -> None:
        super().__init__([_response_events(pcm, include_timings=False)] * 3)
        self._pcm = pcm
        self._audio_received = audio_received
        self._failure = failure

    def post(self, _url: str, **_kwargs: Any) -> _FakeResponse:
        response = super().post(_url, **_kwargs)
        if len(self.texts) == 1:
            response.content = _PartialContent(self._pcm, self._audio_received, self._failure)
        return response


class _FakeEmitter:
    def __init__(self) -> None:
        self.audio = bytearray()
        self.timed_words: list[TimedString] = []

    def push(self, data: bytes) -> None:
        self.audio.extend(data)

    def push_timed_transcript(self, words: list[TimedString]) -> None:
        self.timed_words.extend(words)

    def _note_provider_request_id(self, _request_id: str) -> None:
        pass


def _response_events(pcm: bytes, *, include_timings: bool) -> list[bytes]:
    event: dict[str, Any] = {
        "code": 0,
        "data": base64.b64encode(pcm).decode("ascii"),
    }
    if include_timings:
        event["sentence"] = {
            "words": [
                {
                    "word": "hello",
                    "startTime": 0.1,
                    "endTime": 0.4,
                    "confidence": 1.0,
                }
            ]
        }
    return [
        json.dumps(event).encode("utf-8") + b'{"code": 20000000, "message": "ok"}',
    ]


def _encode_mp3(*, sample_rate: int, duration: float) -> bytes:
    import av

    output = io.BytesIO()
    container = av.open(output, mode="w", format="mp3")
    stream = container.add_stream("libmp3lame", rate=sample_rate)
    frame = av.AudioFrame(
        format="s16",
        layout="mono",
        samples=int(sample_rate * duration),
    )
    frame.sample_rate = sample_rate
    frame.planes[0].update(b"\0\0" * frame.samples)
    for packet in stream.encode(frame):
        container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return output.getvalue()


def test_public_option_types_are_exported() -> None:
    public_types = {AIGCMetadata.__name__}
    assert public_types <= set(byteplus.__all__)
    assert public_types.isdisjoint(byteplus.__pdoc__)


@pytest.mark.parametrize(
    ("code", "include_metadata", "expected_error_code", "expected_terminal"),
    [
        pytest.param(0, True, None, False, id="audio-success"),
        pytest.param(20000000, True, None, True, id="terminal-success"),
        pytest.param(45000000, False, 45000000, None, id="business-error"),
        pytest.param(45000000, True, 45000000, None, id="business-error-with-metadata"),
        pytest.param(55000000, True, 55000000, None, id="server-error-with-metadata"),
        pytest.param(True, True, -1, None, id="invalid-boolean-code"),
        pytest.param("0", True, -1, None, id="invalid-string-code"),
    ],
)
def test_response_event_metadata_is_only_emitted_on_success(
    code: object,
    include_metadata: bool,
    expected_error_code: int | None,
    expected_terminal: bool | None,
) -> None:
    emitter = _FakeEmitter()
    pcm = b"\0\0" * 4
    event: dict[str, Any] = {
        "code": code,
        "message": "provider result",
        "data": base64.b64encode(pcm).decode("ascii"),
    }
    if include_metadata:
        event["usage"] = {"text_words": 5}
        event["sentence"] = {
            "words": [{"word": "hello", "startTime": 0.1, "endTime": 0.4, "confidence": 1.0}]
        }

    if expected_error_code is not None:
        with pytest.raises(APIStatusError) as error:
            byteplus_tts._handle_response_event(
                event=event,
                output_emitter=cast(tts.AudioEmitter, emitter),
                request_id="provider-request-id",
            )
        assert error.value.status_code == expected_error_code
        assert error.value.request_id == "provider-request-id"
        assert emitter.timed_words == []
        assert emitter.audio == bytearray()
        return

    terminal = byteplus_tts._handle_response_event(
        event=event,
        output_emitter=cast(tts.AudioEmitter, emitter),
        request_id="provider-request-id",
    )
    assert terminal is expected_terminal
    assert len(emitter.timed_words) == 1
    assert str(emitter.timed_words[0]) == "hello"
    assert emitter.timed_words[0].start_time == pytest.approx(0.1)
    assert emitter.timed_words[0].end_time == pytest.approx(0.4)
    assert emitter.audio == (bytearray() if terminal else bytearray(pcm))


@pytest.fixture
def clear_byteplus_auth_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in ("BYTEPLUS_API_KEY", "BYTEPLUS_APP_ID", "BYTEPLUS_ACCESS_KEY"):
        monkeypatch.delenv(variable, raising=False)


@pytest.mark.parametrize(
    ("app_id", "access_key"),
    [
        pytest.param("test-app-id", None, id="missing-access-key"),
        pytest.param(None, "test-access-key", id="missing-app-id"),
    ],
)
def test_legacy_auth_requires_both_credentials(
    clear_byteplus_auth_env: None,
    app_id: str | None,
    access_key: str | None,
) -> None:
    with pytest.raises(
        ValueError,
        match="^legacy authentication requires both app_id and access_key$",
    ):
        TTS(app_id=app_id, access_key=access_key)


def test_missing_authentication_uses_general_error(clear_byteplus_auth_env: None) -> None:
    with pytest.raises(ValueError, match="^BytePlus TTS authentication is required"):
        TTS()


def test_legacy_auth_accepts_complete_pair(clear_byteplus_auth_env: None) -> None:
    provider = TTS(app_id="test-app-id", access_key="test-access-key")

    assert provider._opts.app_id == "test-app-id"
    assert provider._opts.access_key == "test-access-key"


@pytest.mark.parametrize(
    ("credentials", "expected_headers"),
    [
        pytest.param({}, {"X-Api-Key": "env-key"}, id="environment-api-key"),
        pytest.param(
            {"app_id": "explicit-app", "access_key": "explicit-access"},
            {"X-Api-App-Id": "explicit-app", "X-Api-Access-Key": "explicit-access"},
            id="explicit-legacy-pair",
        ),
        pytest.param(
            {"app_id": "explicit-app"},
            {"X-Api-App-Id": "explicit-app", "X-Api-Access-Key": "env-access"},
            id="explicit-app-with-environment-access",
        ),
        pytest.param(
            {"access_key": "explicit-access"},
            {"X-Api-App-Id": "env-app", "X-Api-Access-Key": "explicit-access"},
            id="explicit-access-with-environment-app",
        ),
        pytest.param(
            {
                "api_key": "explicit-key",
                "app_id": "explicit-app",
                "access_key": "explicit-access",
            },
            {"X-Api-Key": "explicit-key"},
            id="explicit-api-key-wins",
        ),
    ],
)
def test_explicit_credentials_take_precedence_over_environment(
    monkeypatch: pytest.MonkeyPatch,
    credentials: dict[str, Any],
    expected_headers: dict[str, str],
) -> None:
    monkeypatch.setenv("BYTEPLUS_API_KEY", "env-key")
    monkeypatch.setenv("BYTEPLUS_APP_ID", "env-app")
    monkeypatch.setenv("BYTEPLUS_ACCESS_KEY", "env-access")
    provider = TTS(**credentials)

    headers = byteplus_tts._build_headers(provider._opts, request_id="test-request")
    auth_headers = {
        name: headers[name]
        for name in ("X-Api-Key", "X-Api-App-Id", "X-Api-Access-Key")
        if name in headers
    }
    assert auth_headers == expected_headers


@pytest.mark.parametrize("credentials", [{"app_id": "explicit-app"}, {"access_key": "key"}])
def test_incomplete_explicit_legacy_auth_does_not_use_environment_api_key(
    clear_byteplus_auth_env: None,
    monkeypatch: pytest.MonkeyPatch,
    credentials: dict[str, Any],
) -> None:
    monkeypatch.setenv("BYTEPLUS_API_KEY", "env-key")
    with pytest.raises(ValueError, match="legacy authentication requires both"):
        TTS(**credentials)


def test_output_sample_rate_cannot_be_updated() -> None:
    provider = TTS(api_key="test-key", sample_rate=24000)

    with pytest.raises(TypeError, match="sample_rate"):
        provider.update_options(**{"sample_rate": 48000})

    provider.update_options(speech_rate=25)
    assert provider.sample_rate == 24000
    assert provider._opts.sample_rate == 24000
    assert provider._opts.speech_rate == 25


@pytest.mark.virtual_time
async def test_sentence_retry_preserves_preceding_and_remaining_audio() -> None:
    sample_rate = 24000
    pcm_chunks = [bytes([value, 0]) * (sample_rate // 10) for value in (1, 2, 3)]
    session = _FakeSession(
        [
            _response_events(pcm_chunks[0], include_timings=False),
            [],
            _response_events(pcm_chunks[1], include_timings=False),
            _response_events(pcm_chunks[2], include_timings=False),
        ],
        statuses=[200, 429, 200, 200],
    )
    sentence_tokenizer = tokenize.basic.SentenceTokenizer(min_sentence_len=1)
    provider = TTS(api_key="test-key", http_session=cast(aiohttp.ClientSession, session))
    assert provider.capabilities.streaming is False
    adapter = tts.StreamAdapter(tts=provider, sentence_tokenizer=sentence_tokenizer)
    try:
        async with adapter.stream(
            conn_options=APIConnectOptions(max_retry=1, retry_interval=0.2, timeout=1.0)
        ) as stream:
            stream.push_text("First sentence. Second sentence. Third sentence.")
            stream.end_input()
            audio = [event async for event in stream]

        assert session.texts == [
            "First sentence.",
            "Second sentence.",
            "Second sentence.",
            "Third sentence.",
        ]
        actual_pcm = b"".join(bytes(event.frame.data) for event in audio)
        # AudioEmitter adds a 10 ms completion marker after the adapter's final flush.
        expected_pcm = b"".join(pcm_chunks) + b"\0\0" * (sample_rate // 100)
        assert len(actual_pcm) == len(expected_pcm)
        for index in range(0, len(expected_pcm), 100):
            assert actual_pcm[index : index + 100] == expected_pcm[index : index + 100]
    finally:
        await adapter.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("use_adapter", [False, True], ids=["synthesize", "stream-adapter"])
@pytest.mark.parametrize("failure", ["eof", "connection", "timeout", "provider"])
async def test_partial_audio_is_not_replayed_on_retry(failure: str, use_adapter: bool) -> None:
    pcm = b"\1\0" * 12000
    audio_received = asyncio.Event()
    session = _PartialSession(pcm, audio_received, failure)
    provider = TTS(api_key="test-key", http_session=cast(aiohttp.ClientSession, session))
    adapter = tts.StreamAdapter(
        tts=provider, sentence_tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=1)
    )
    conn_options = APIConnectOptions(max_retry=1, retry_interval=0.2, timeout=1.0)
    audio: list[tts.SynthesizedAudio] = []
    try:
        if use_adapter:
            stream = adapter.stream(conn_options=conn_options)
            stream.push_text("First sentence. Second sentence.")
            stream.end_input()
        else:
            stream = provider.synthesize("First sentence.", conn_options=conn_options)

        async with stream:
            with pytest.raises(APIError) as error:
                async for event in stream:
                    audio.append(event)
                    audio_received.set()

        assert audio_received.is_set()
        assert session.texts == ["First sentence."]
        actual_pcm = b"".join(bytes(event.frame.data) for event in audio)
        assert 0 < len(actual_pcm) <= len(pcm)
        assert actual_pcm == pcm[: len(actual_pcm)]
        assert error.value.retryable is False
        expected_error = {
            "eof": APIConnectionError,
            "connection": APIConnectionError,
            "timeout": APITimeoutError,
            "provider": APIStatusError,
        }[failure]
        assert isinstance(error.value, expected_error)
        if failure == "provider":
            assert isinstance(error.value, APIStatusError)
            assert error.value.status_code == 55000000
            assert error.value.request_id == "provider-request-id"
            assert error.value.body == {"code": 55000000, "message": "server failure"}
    finally:
        await adapter.aclose()


@pytest.mark.parametrize("invalid_value", [False, True, 0.0, 100.0])
def test_parenthesis_filter_requires_an_exact_integer_choice(invalid_value: object) -> None:
    with pytest.raises(ValueError, match="max_length_to_filter_parenthesis"):
        TTS(
            api_key="test-key",
            max_length_to_filter_parenthesis=cast(Any, invalid_value),
        )

    provider = TTS(api_key="test-key")
    with pytest.raises(ValueError, match="max_length_to_filter_parenthesis"):
        provider.update_options(
            max_length_to_filter_parenthesis=cast(Any, invalid_value),
        )


@pytest.mark.parametrize("valid_value", [0, 100])
def test_parenthesis_filter_accepts_documented_integer_choices(valid_value: int) -> None:
    provider = TTS(
        api_key="test-key",
        max_length_to_filter_parenthesis=cast(Any, valid_value),
    )
    assert provider._opts.max_length_to_filter_parenthesis == valid_value


@pytest.mark.virtual_time
async def test_stream_adapter_offsets_sentence_transcripts() -> None:
    sample_rate = 24000
    one_second_pcm = b"\0\0" * sample_rate
    session = _FakeSession(
        [
            _response_events(one_second_pcm, include_timings=False),
            _response_events(one_second_pcm, include_timings=False),
        ]
    )
    provider = TTS(
        api_key="test-key",
        http_session=cast(aiohttp.ClientSession, session),
    )
    adapter = tts.StreamAdapter(
        tts=provider, sentence_tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=1)
    )
    try:
        async with adapter.stream(
            conn_options=APIConnectOptions(max_retry=0, timeout=1.0)
        ) as stream:
            stream.push_text("First sentence. Second sentence.")
            stream.end_input()
            audio = [event async for event in stream]
        sentences = [
            word
            for event in audio
            for word in event.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
        ]

        assert [str(sentence) for sentence in sentences] == [
            "First sentence.",
            "Second sentence.",
        ]
        assert [sentence.start_time for sentence in sentences] == pytest.approx([0.0, 1.0])
        # The adapter's completion marker contributes 10 ms after the two sentences.
        assert sum(event.frame.duration for event in audio) == pytest.approx(2.01)
    finally:
        await adapter.aclose()


@pytest.mark.virtual_time
async def test_synthesis_keeps_word_timestamps_relative_to_each_request() -> None:
    one_second_pcm = b"\0\0" * 24000
    session = _FakeSession(
        [
            _response_events(one_second_pcm, include_timings=True),
            _response_events(one_second_pcm, include_timings=True),
        ]
    )
    provider = TTS(
        api_key="test-key",
        enable_subtitle=True,
        http_session=cast(aiohttp.ClientSession, session),
    )

    for text in ("First sentence.", "Second sentence."):
        async with provider.synthesize(
            text, conn_options=APIConnectOptions(max_retry=0, timeout=1.0)
        ) as stream:
            audio = [event async for event in stream]

        words = [
            word
            for event in audio
            for word in event.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
        ]
        assert [str(word) for word in words] == ["hello"]
        assert words[0].start_time == pytest.approx(0.1)
        assert words[0].end_time == pytest.approx(0.4)
        assert words[0].confidence == 1.0
        assert sum(event.frame.duration for event in audio) == pytest.approx(1.0)

    assert session.texts == ["First sentence.", "Second sentence."]


@pytest.mark.virtual_time
async def test_compressed_request_duration_uses_decoded_audio() -> None:
    sample_rate = 24000
    compressed_audio = _encode_mp3(sample_rate=sample_rate, duration=0.5)
    session = _FakeSession([_response_events(compressed_audio, include_timings=False)])
    provider = TTS(
        api_key="test-key",
        audio_format="mp3",
        sample_rate=sample_rate,
        http_session=cast(aiohttp.ClientSession, session),
    )

    async with provider.synthesize(
        "compressed", conn_options=APIConnectOptions(max_retry=0, timeout=1.0)
    ) as stream:
        audio = [event async for event in stream]

    assert sum(event.frame.duration for event in audio) == pytest.approx(0.5, abs=0.05)
    assert audio


@pytest.mark.virtual_time
async def test_synthesis_reports_http_error_and_closes_stream() -> None:
    provider = TTS(
        api_key="test-key",
        http_session=cast(
            aiohttp.ClientSession,
            _FakeSession([[b""]], status=500),
        ),
    )
    async with provider.synthesize(
        "hello", conn_options=APIConnectOptions(max_retry=0, timeout=1.0)
    ) as stream:
        with pytest.raises(APIStatusError) as error:
            await stream.collect()

    assert error.value.status_code == 500
    assert error.value.retryable is True
    assert stream.done


@pytest.mark.virtual_time
async def test_synthesis_reports_characters_through_standard_metrics() -> None:
    session = _FakeSession([_response_events(b"\0\0" * 2400, include_timings=True)])
    provider = TTS(
        api_key="test-key",
        enable_subtitle=True,
        http_session=cast(aiohttp.ClientSession, session),
    )
    metrics: list[TTSMetrics] = []
    provider.on("metrics_collected", metrics.append)

    async with provider.synthesize(
        "hello", conn_options=APIConnectOptions(max_retry=0, timeout=1.0)
    ) as stream:
        audio = [event async for event in stream]

    assert len(metrics) == 1
    assert metrics[0].characters_count == len("hello")
    words = [
        word for event in audio for word in event.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
    ]
    assert [str(word) for word in words] == ["hello"]
    assert words[0].start_time == pytest.approx(0.1)
    assert words[0].end_time == pytest.approx(0.4)


_SENTENCES = (
    "今天我们一起测试语音合成中的字级时间戳是否准确。",
    "接着检查第二句话的音频偏移和每一个字的结束时间。",
    "最后确认后续语句也能够正常合成并继续播放声音。",
)


def _subtitle_events(audio: bytes, text: str) -> list[bytes]:
    return [
        json.dumps(
            {
                "code": 0,
                "data": base64.b64encode(audio).decode("ascii"),
                "sentence": {
                    "words": [
                        {
                            "word": char,
                            "startTime": 0.05 + index * 0.02,
                            "endTime": 0.07 + index * 0.02,
                            "confidence": 0.9,
                        }
                        for index, char in enumerate(text)
                    ]
                },
            }
        ).encode()
        + b'{"code": 20000000}'
    ]


class _GatedContent(_FakeContent):
    def __init__(self, chunks: list[bytes]) -> None:
        super().__init__(chunks)
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.closed = asyncio.Event()

    async def _iter_chunks(self) -> AsyncIterator[bytes]:
        self.started.set()
        try:
            await self.release.wait()
            async for chunk in super()._iter_chunks():
                yield chunk
        finally:
            self.closed.set()


class _GatedSession(_FakeSession):
    def __init__(self, responses: list[list[bytes]]) -> None:
        super().__init__(responses)
        self.gate = _GatedContent(responses[0])

    def post(self, _url: str, **kwargs: Any) -> _FakeResponse:
        response = super().post(_url, **kwargs)
        if len(self.texts) == 1:
            response.content = self.gate
        return response


@pytest.mark.parametrize(
    ("options", "aligned"),
    [
        pytest.param({}, False, id="omitted"),
        pytest.param({"enable_subtitle": None}, False, id="subtitle-none"),
        pytest.param({"enable_subtitle": False}, False, id="subtitle-false"),
        pytest.param({"enable_subtitle": True}, True, id="subtitle-true"),
        pytest.param(
            {"model": "seed-icl-1.0", "enable_timestamp": False}, False, id="timestamp-false"
        ),
        pytest.param(
            {"model": "seed-icl-1.0", "enable_timestamp": True}, True, id="timestamp-true"
        ),
    ],
)
def test_timestamp_options_select_streaming_route(options: dict[str, Any], aligned: bool) -> None:
    provider = TTS(api_key="test-key", **options)
    assert provider.capabilities.streaming is aligned
    assert provider.capabilities.aligned_transcript is aligned
    if not aligned:
        with pytest.raises(NotImplementedError, match="StreamAdapter"):
            provider.stream()


@pytest.mark.parametrize("model", ["seed-tts-1.0", "volc.service_type.1000009"])
def test_removed_tts_resource_is_rejected_by_constructor_and_update(model: str) -> None:
    with pytest.raises(ValueError, match="seed-tts-2.0"):
        TTS(api_key="test-key", model=model)

    provider = TTS(api_key="test-key")
    with pytest.raises(ValueError, match="seed-tts-2.0"):
        provider.update_options(model=model)
    assert provider.model == "seed-tts-2.0"


def test_timestamp_route_updates_atomically() -> None:
    provider = TTS(api_key="test-key")
    provider.update_options(enable_subtitle=True)
    assert provider.capabilities.streaming
    assert provider.capabilities.aligned_transcript
    with pytest.raises(ValueError, match="cached responses"):
        provider.update_options(use_cache=True)
    assert provider.capabilities.streaming
    assert provider._opts.use_cache is None
    provider.update_options(enable_subtitle=False)
    assert not provider.capabilities.streaming
    assert not provider.capabilities.aligned_transcript
    provider.update_options(
        model="volc.megatts.default", enable_subtitle=None, enable_timestamp=True
    )
    assert provider.capabilities.streaming
    assert provider.capabilities.aligned_transcript
    assert provider.model == "volc.megatts.default"


@pytest.mark.parametrize(
    "timestamp_options",
    [{"enable_subtitle": True}, {"model": "seed-icl-1.0", "enable_timestamp": True}],
)
def test_timestamp_options_reject_effective_extra_cache_config(
    timestamp_options: dict[str, Any],
) -> None:
    extras = {"cache_config": {"text_type": 1, "use_cache": True}}
    with pytest.raises(ValueError, match="cached responses"):
        TTS(api_key="test-key", extra_additions=extras, **timestamp_options)

    provider = TTS(api_key="test-key", **timestamp_options)
    with pytest.raises(ValueError, match="cached responses"):
        provider.update_options(extra_additions=extras)

    provider.update_options(extra_additions=extras, use_cache=False)
    payload = byteplus_tts._build_request_payload(provider._opts, text="hello")
    additions = json.loads(payload["req_params"]["additions"])
    assert additions["cache_config"]["use_cache"] is False


@pytest.mark.virtual_time
@pytest.mark.parametrize("audio_format", ["pcm", "mp3"])
@pytest.mark.parametrize(
    ("model", "timestamp_option"),
    [
        ("seed-tts-2.0", "enable_subtitle"),
        ("seed-icl-1.0", "enable_timestamp"),
        ("volc.megatts.default", "enable_timestamp"),
    ],
)
async def test_native_stream_preserves_character_timings_and_decoded_offsets(
    audio_format: str,
    model: str,
    timestamp_option: str,
) -> None:
    sample_rate = 24000
    data = (
        b"\1\0" * sample_rate
        if audio_format == "pcm"
        else _encode_mp3(sample_rate=sample_rate, duration=1.0)
    )
    sentences = _SENTENCES[:2]
    session = _FakeSession([_subtitle_events(data, text) for text in sentences])
    provider = TTS(
        api_key="test-key",
        audio_format=cast(Any, audio_format),
        model=model,
        **{timestamp_option: True},
        http_session=cast(aiohttp.ClientSession, session),
    )
    metrics: list[TTSMetrics] = []
    provider.on("metrics_collected", metrics.append)
    try:
        async with provider.stream(conn_options=APIConnectOptions(max_retry=0)) as stream:
            for text in sentences:
                for char in text:
                    stream.push_text(char)
            stream.end_input()
            audio = [event async for event in stream]

        words = [
            word
            for event in audio
            for word in event.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
        ]
        assert session.texts == list(sentences)
        assert session.resource_ids == [model] * len(sentences)
        assert len(metrics) == 2
        assert [metric.characters_count for metric in metrics] == list(map(len, sentences))
        assert [str(word) for word in words] == list("".join(sentences))
        offsets = [0.0, metrics[0].audio_duration]
        expected_starts = [
            offset + 0.05 + index * 0.02
            for offset, text in zip(offsets, sentences, strict=True)
            for index in range(len(text))
        ]
        expected_ends = [start + 0.02 for start in expected_starts]
        assert [word.start_time for word in words] == pytest.approx(expected_starts)
        assert [word.end_time for word in words] == pytest.approx(expected_ends)
        assert [word.confidence for word in words] == [0.9] * len(words)
        assert metrics[0].audio_duration == pytest.approx(1.0, abs=0.05)
        assert sum(event.frame.duration for event in audio) == pytest.approx(
            sum(metric.audio_duration for metric in metrics) + 0.01
        )
        assert sum(event.is_final for event in audio) == 1
        assert all(event.frame.sample_rate == sample_rate for event in audio)
        assert all(
            payload["req_params"]["audio_params"][timestamp_option] is True
            for payload in session.payloads
        )
    finally:
        await provider.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    ("separator", "provider_space", "timed"),
    [
        pytest.param(" ", "", (True, True), id="space-between-timed-sentences"),
        pytest.param("  \n", "", (False, True), id="original-whitespace-after-fallback"),
        pytest.param(" ", "leading", (True, True), id="provider-includes-leading-space"),
        pytest.param(" ", "trailing", (True, True), id="provider-includes-trailing-space"),
        pytest.param(" ", "trailing", (True, False), id="existing-space-before-fallback"),
    ],
)
async def test_native_stream_preserves_sentence_boundary_whitespace(
    separator: str, provider_space: str, timed: tuple[bool, bool]
) -> None:
    first = "Here is the first English sentence."
    second = "Here is the second English sentence."
    marks = [
        first + (separator if provider_space == "trailing" else ""),
        (separator if provider_space == "leading" else "") + second,
    ]
    pcm = b"\1\0" * 24000
    session = _FakeSession(
        [
            _subtitle_events(pcm, text) if enabled else _response_events(pcm, include_timings=False)
            for text, enabled in zip(marks, timed, strict=True)
        ]
    )
    provider = TTS(
        api_key="test-key", enable_subtitle=True, http_session=cast(aiohttp.ClientSession, session)
    )
    async with provider, provider.stream(conn_options=APIConnectOptions(max_retry=0)) as stream:
        stream.push_text(first)
        stream.push_text(separator + second)
        stream.end_input()
        words = [
            word
            async for event in stream
            for word in event.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
        ]

    assert session.texts == [first, second]
    assert "".join(words) == first + separator + second
    if timed[1]:
        first_of_second = next(word for word in words if word.start_time >= 1.0)
        assert first_of_second.start_time == pytest.approx(1.05)
        assert first_of_second.end_time == pytest.approx(1.07)
        assert first_of_second.confidence == 0.9


@pytest.mark.virtual_time
async def test_native_stream_keeps_one_sentence_offset_for_incremental_subtitles() -> None:
    pcm = b"\1\0" * 12000
    session = _FakeSession(
        [
            [
                json.dumps(
                    {
                        "code": 0,
                        "data": base64.b64encode(pcm).decode("ascii"),
                        "sentence": {
                            "words": [
                                {
                                    "word": char,
                                    "startTime": start,
                                    "endTime": start + 0.1,
                                    "confidence": confidence,
                                }
                            ]
                        },
                    }
                ).encode()
                for char, start, confidence in (("今", 0.1, 0.8), ("天", 0.6, 0.9))
            ]
            + [b'{"code": 20000000}'],
            _subtitle_events(pcm, _SENTENCES[1]),
        ]
    )
    provider = TTS(
        api_key="test-key",
        enable_subtitle=True,
        http_session=cast(aiohttp.ClientSession, session),
    )
    try:
        async with provider.stream(conn_options=APIConnectOptions(max_retry=0)) as stream:
            stream.push_text("".join(_SENTENCES[:2]))
            stream.end_input()
            audio = [event async for event in stream]
        words = [
            word
            for event in audio
            for word in event.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
        ]
        assert [str(word) for word in words[:2]] == ["今", "天"]
        assert [word.start_time for word in words[:3]] == pytest.approx([0.1, 0.6, 1.05])
        assert [word.end_time for word in words[:3]] == pytest.approx([0.2, 0.7, 1.07])
        assert [word.confidence for word in words[:2]] == [0.8, 0.9]
        assert len(words) == 2 + len(_SENTENCES[1])
    finally:
        await provider.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("timed_sentences", [(False, False), (True, False), (False, True)])
async def test_native_stream_uses_sentence_fallback_only_without_character_data(
    timed_sentences: tuple[bool, bool],
) -> None:
    pcm = b"\1\0" * 24000
    sentences = _SENTENCES[:2]
    session = _FakeSession(
        [
            _subtitle_events(pcm, text) if timed else _response_events(pcm, include_timings=False)
            for text, timed in zip(sentences, timed_sentences, strict=True)
        ]
    )
    provider = TTS(
        api_key="test-key",
        enable_subtitle=True,
        http_session=cast(aiohttp.ClientSession, session),
    )
    try:
        async with provider.stream(conn_options=APIConnectOptions(max_retry=0)) as stream:
            stream.push_text("".join(sentences))
            stream.end_input()
            audio = [event async for event in stream]
        words = [
            word
            for event in audio
            for word in event.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
        ]
        assert [str(word) for word in words] == [
            token
            for text, timed in zip(sentences, timed_sentences, strict=True)
            for token in (list(text) if timed else [text])
        ]
        assert [word.start_time for word in words] == pytest.approx(
            [
                sentence_index + 0.05 + index * 0.02 if timed else float(sentence_index)
                for sentence_index, (text, timed) in enumerate(
                    zip(sentences, timed_sentences, strict=True)
                )
                for index in range(len(text) if timed else 1)
            ]
        )
    finally:
        await provider.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("blank_mark", [" ", "  "], ids=["matching-separator", "extra-whitespace"])
async def test_native_stream_falls_back_when_sentence_marks_are_only_whitespace(
    blank_mark: str,
) -> None:
    first = "Here is the first English sentence."
    second = "Here is the second English sentence."
    pcm = b"\1\0" * 24000
    blank_response = {
        "code": 0,
        "data": base64.b64encode(pcm).decode("ascii"),
        "sentence": {"words": [{"word": blank_mark, "startTime": 0.05, "endTime": 0.07}]},
    }
    session = _FakeSession(
        [_subtitle_events(pcm, first), [json.dumps(blank_response).encode(), b'{"code":20000000}']]
    )
    provider = TTS(
        api_key="test-key", enable_subtitle=True, http_session=cast(aiohttp.ClientSession, session)
    )
    async with provider, provider.stream(conn_options=APIConnectOptions(max_retry=0)) as stream:
        stream.push_text(f"{first} {second}")
        stream.end_input()
        marks = [
            mark
            async for event in stream
            for mark in event.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
        ]

    assert session.texts == [first, second]
    assert marks == [*first, f" {second}"]
    assert marks[-1].start_time == pytest.approx(1.0)


@pytest.mark.virtual_time
async def test_native_stream_retries_only_the_failed_sentence() -> None:
    pcm_chunks = [bytes([value, 0]) * 2400 for value in (1, 2, 3)]
    session = _FakeSession(
        [
            _subtitle_events(pcm_chunks[0], _SENTENCES[0]),
            [],
            _subtitle_events(pcm_chunks[1], _SENTENCES[1]),
            _subtitle_events(pcm_chunks[2], _SENTENCES[2]),
        ],
        statuses=[200, 429, 200, 200],
    )
    provider = TTS(
        api_key="test-key",
        enable_subtitle=True,
        http_session=cast(aiohttp.ClientSession, session),
    )
    errors: list[tts.TTSError] = []
    metrics: list[TTSMetrics] = []
    provider.on("error", errors.append)
    provider.on("metrics_collected", metrics.append)
    try:
        async with provider.stream(
            conn_options=APIConnectOptions(max_retry=1, retry_interval=0.2)
        ) as stream:
            stream.push_text("".join(_SENTENCES))
            stream.end_input()
            audio = [event async for event in stream]
        assert session.texts == [_SENTENCES[0], _SENTENCES[1], _SENTENCES[1], _SENTENCES[2]]
        assert b"".join(bytes(event.frame.data) for event in audio) == (
            b"".join(pcm_chunks) + b"\0\0" * 240
        )
        assert len(errors) == 1
        assert errors[0].recoverable
        assert len(metrics) == 3
    finally:
        await provider.aclose()


@pytest.mark.virtual_time
async def test_native_stream_does_not_multiply_exhausted_request_retries() -> None:
    session = _FakeSession([[], [], [], []], status=429)
    provider = TTS(
        api_key="test-key",
        enable_subtitle=True,
        http_session=cast(aiohttp.ClientSession, session),
    )
    errors: list[tts.TTSError] = []
    provider.on("error", errors.append)
    try:
        async with provider.stream(
            conn_options=APIConnectOptions(max_retry=1, retry_interval=0.2)
        ) as stream:
            stream.push_text("".join(_SENTENCES))
            stream.end_input()
            with pytest.raises(APIStatusError) as error:
                _ = [event async for event in stream]
        assert error.value.status_code == 429
        assert session.texts == [_SENTENCES[0]] * 2
        assert [event.recoverable for event in errors] == [True, False]
        assert errors[-1].error is error.value
    finally:
        await provider.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("failure", ["eof", "connection", "timeout", "provider"])
async def test_native_stream_does_not_replay_partial_audio(failure: str) -> None:
    pcm = b"\1\0" * 12000
    audio_received = asyncio.Event()
    session = _PartialSession(pcm, audio_received, failure)
    provider = TTS(
        api_key="test-key",
        enable_subtitle=True,
        http_session=cast(aiohttp.ClientSession, session),
    )
    errors: list[tts.TTSError] = []
    provider.on("error", errors.append)
    audio: list[tts.SynthesizedAudio] = []
    try:
        async with provider.stream(
            conn_options=APIConnectOptions(max_retry=1, retry_interval=0.2)
        ) as stream:
            stream.push_text("".join(_SENTENCES))
            stream.end_input()
            with pytest.raises(APIError) as error:
                async for event in stream:
                    audio.append(event)
                    audio_received.set()
        assert session.texts == [_SENTENCES[0]]
        actual_pcm = b"".join(bytes(event.frame.data) for event in audio)
        assert 0 < len(actual_pcm) <= len(pcm)
        assert actual_pcm == pcm[: len(actual_pcm)]
        assert error.value.retryable is False
        assert len(errors) == 1
        assert errors[0].error is error.value
        assert not errors[0].recoverable
        assert not any(event.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT) for event in audio)
        assert isinstance(
            error.value,
            {
                "eof": APIConnectionError,
                "connection": APIConnectionError,
                "timeout": APITimeoutError,
                "provider": APIStatusError,
            }[failure],
        )
        if failure == "provider":
            assert isinstance(error.value, APIStatusError)
            assert error.value.request_id == "provider-request-id"
            assert error.value.status_code == 55000000
            assert error.value.body == {"code": 55000000, "message": "server failure"}
    finally:
        await provider.aclose()


@pytest.mark.virtual_time
async def test_native_stream_keeps_options_snapshot_across_sentences() -> None:
    session = _GatedSession(
        [_subtitle_events(b"\1\0" * 2400, text) for text in _SENTENCES[:2]]
        + [_response_events(b"\2\0" * 2400, include_timings=False)]
    )
    provider = TTS(
        api_key="test-key",
        enable_subtitle=True,
        context_texts=["initial style"],
        http_session=cast(aiohttp.ClientSession, session),
    )
    try:
        async with provider.stream(conn_options=APIConnectOptions(max_retry=0)) as stream:
            stream.push_text("".join(_SENTENCES[:2]))
            stream.end_input()
            await session.gate.started.wait()
            provider.update_options(
                enable_subtitle=False, speech_rate=25, context_texts=["updated style"]
            )
            session.gate.release.set()
            audio = [event async for event in stream]
        assert audio
        assert not provider.capabilities.streaming
        for payload in session.payloads:
            params = payload["req_params"]
            assert params["audio_params"]["enable_subtitle"] is True
            assert params["audio_params"]["speech_rate"] == 0
            assert json.loads(params["additions"])["context_texts"] == ["initial style"]
        async with provider.synthesize("next request") as stream:
            _ = [event async for event in stream]
        assert session.payloads[-1]["req_params"]["audio_params"]["enable_subtitle"] is False
        assert session.payloads[-1]["req_params"]["audio_params"]["speech_rate"] == 25
    finally:
        await provider.aclose()


@pytest.mark.virtual_time
async def test_synthesis_parses_json_and_utf8_split_across_http_chunks() -> None:
    pcm = b"\1\0" * 2400
    event = json.dumps(
        {
            "code": 0,
            "data": base64.b64encode(pcm).decode("ascii"),
            "sentence": {"words": [{"word": "你", "startTime": 0.0, "endTime": 0.05}]},
        },
        ensure_ascii=False,
    ).encode("utf-8")
    split = event.index("你".encode()) + 1
    session = _FakeSession([[event[:split], event[split:] + b'{"code":20000', b'000,"data":null}']])
    provider = TTS(
        api_key="test-key", enable_subtitle=True, http_session=cast(aiohttp.ClientSession, session)
    )
    async with provider.synthesize("你") as stream:
        frames = [event.frame async for event in stream]

    assert b"".join(frame.data.tobytes() for frame in frames) == pcm
    assert [
        word for frame in frames for word in frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
    ] == ["你"]


@pytest.mark.virtual_time
@pytest.mark.parametrize(
    ("tail", "retry"),
    [
        (b"n", True),
        (b"nu", True),
        (b"nul", True),
        (b"null", True),
        (b"tr", True),
        (b"fals", True),
        (b"nux", False),
        (b"nu ", False),
    ],
)
async def test_synthesis_retries_only_a_truncated_terminal_event(tail: bytes, retry: bool) -> None:
    pcm = b"\1\0" * 2400
    response = b'{"code":20000000,"data":' + tail
    session = _FakeSession([[response], _response_events(pcm, include_timings=False)])
    provider = TTS(api_key="test-key", http_session=cast(aiohttp.ClientSession, session))
    options = APIConnectOptions(max_retry=1, retry_interval=0)
    async with provider.synthesize("hello", conn_options=options) as stream:
        if retry:
            audio = await stream.collect()
            assert audio.data.tobytes() == pcm
        else:
            with pytest.raises(APIStatusError, match="invalid JSON"):
                await stream.collect()
    assert session.texts == ["hello"] * (2 if retry else 1)


@pytest.mark.virtual_time
@pytest.mark.parametrize("native", [False, True], ids=["chunked", "native"])
async def test_model_switch_waits_until_synthesis_and_metrics_finish(native: bool) -> None:
    pcm = b"\1\0" * 2400
    text = _SENTENCES[0]
    session = _GatedSession([_subtitle_events(pcm, text)] * 2)
    provider = TTS(
        api_key="test-key",
        enable_subtitle=native,
        http_session=cast(aiohttp.ClientSession, session),
    )
    metrics: list[TTSMetrics] = []
    provider.on("metrics_collected", metrics.append)
    async with provider:
        if native:
            stream = provider.stream()
            stream.push_text(text)
            stream.end_input()
        else:
            stream = provider.synthesize(text)
        async with stream:
            await session.gate.started.wait()
            with pytest.raises(ValueError, match="active synthesis"):
                provider.update_options(model="seed-icl-2.0")
            assert provider.model == "seed-tts-2.0"
            session.gate.release.set()
            assert [event async for event in stream]

        provider.update_options(model="seed-icl-2.0")
        async with provider.synthesize(text) as next_stream:
            assert [event async for event in next_stream]
    assert session.resource_ids == ["seed-tts-2.0", "seed-icl-2.0"]
    assert [item.metadata.model_name for item in metrics] == session.resource_ids


@pytest.mark.virtual_time
@pytest.mark.parametrize("close_provider", [False, True], ids=["stream-close", "provider-close"])
async def test_native_stream_close_cancels_pending_request(close_provider: bool) -> None:
    session = _GatedSession([_subtitle_events(b"\1\0" * 2400, _SENTENCES[0])])
    provider = TTS(
        api_key="test-key",
        enable_subtitle=True,
        http_session=cast(aiohttp.ClientSession, session),
    )
    stream = provider.stream()
    try:
        stream.push_text(_SENTENCES[0])
        stream.end_input()
        await session.gate.started.wait()
        if close_provider:
            await provider.aclose()
        else:
            await stream.aclose()
        assert session.gate.closed.is_set()
        assert stream._task.done()
        assert stream._task.cancelled()
        assert session.texts == [_SENTENCES[0]]
        assert not session.gate.release.is_set()
    finally:
        await stream.aclose()
        await provider.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("text", ["", "  \n", "short text"])
async def test_native_stream_handles_empty_input_and_explicit_flush(text: str) -> None:
    session = _FakeSession([_subtitle_events(b"\1\0" * 2400, text)])
    provider = TTS(
        api_key="test-key",
        enable_subtitle=True,
        http_session=cast(aiohttp.ClientSession, session),
    )
    try:
        async with provider.stream(conn_options=APIConnectOptions(max_retry=0)) as stream:
            stream.push_text(text)
            stream.flush()
            stream.end_input()
            audio = [event async for event in stream]
        assert session.texts == ([text] if text.strip() else [])
        assert bool(audio) is bool(text.strip())
    finally:
        await provider.aclose()


@pytest.mark.virtual_time
@pytest.mark.parametrize("completed_sentences", [0, 1], ids=["first-sentence", "later-sentence"])
async def test_native_stream_stops_on_client_closed_response(completed_sentences: int) -> None:
    pcm = b"\1\0" * 2400
    session = _FakeSession(
        [_subtitle_events(pcm, text) for text in _SENTENCES],
        statuses=[200] * completed_sentences + [499] + [200] * (2 - completed_sentences),
    )
    provider = TTS(
        api_key="test-key",
        enable_subtitle=True,
        http_session=cast(aiohttp.ClientSession, session),
    )
    metrics: list[TTSMetrics] = []
    errors: list[tts.TTSError] = []
    provider.on("metrics_collected", metrics.append)
    provider.on("error", errors.append)
    try:
        async with provider.stream(conn_options=APIConnectOptions(max_retry=2)) as stream:
            stream.push_text("".join(_SENTENCES))
            stream.end_input()
            audio = [event async for event in stream]
        assert session.texts == list(_SENTENCES[: completed_sentences + 1])
        assert errors == []
        assert len(metrics) == completed_sentences
        assert all(metric.audio_duration > 0 for metric in metrics)
        words = [
            str(word)
            for event in audio
            for word in event.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
        ]
        assert "".join(words) in "".join(_SENTENCES[:completed_sentences])
        assert not any(
            str(word) == _SENTENCES[completed_sentences]
            for event in audio
            for word in event.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, [])
        )
    finally:
        await provider.aclose()


@pytest.mark.virtual_time
async def test_client_closed_synthesis_does_not_report_success_metrics() -> None:
    session = _FakeSession([[]], status=499)
    provider = TTS(
        api_key="test-key",
        http_session=cast(aiohttp.ClientSession, session),
    )
    metrics: list[TTSMetrics] = []
    errors: list[tts.TTSError] = []
    provider.on("metrics_collected", metrics.append)
    provider.on("error", errors.append)
    try:
        async with provider.synthesize(
            "client closed", conn_options=APIConnectOptions(max_retry=2)
        ) as stream:
            audio = [event async for event in stream]
        assert audio == []
        assert metrics == []
        assert errors == []
        assert session.texts == ["client closed"]
    finally:
        await provider.aclose()
