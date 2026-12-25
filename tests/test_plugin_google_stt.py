import asyncio
import contextlib
import gc
from types import SimpleNamespace

import pytest
from google.api_core.exceptions import Conflict, ServiceUnavailable
from google.cloud.speech_v1.types import cloud_speech as cloud_speech_v1
from google.cloud.speech_v2.types import cloud_speech as cloud_speech_v2
from google.protobuf.duration_pb2 import Duration

from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, LanguageCode
from livekit.agents.stt import SpeechData, SpeechEvent, SpeechEventType
from livekit.agents.types import TimedString
from livekit.agents.utils.aio import ChanClosed
from livekit.plugins.google.stt import (
    SpeechStream,
    STTOptions,
    _recognize_response_to_speech_event,  # pyright: ignore[reportPrivateUsage]
    _streaming_recognize_response_to_speech_data,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.plugin("google")


@pytest.fixture
def mock_google_adc(monkeypatch):
    from livekit.plugins.google import stt as google_stt

    monkeypatch.setattr(google_stt, "gauth_default", lambda: (None, "test-project"))


class _FakeSTT:
    _label = "google.STT"
    model = "default"
    provider = "Google Cloud Platform"

    def emit(self, *_args, **_kwargs):
        pass


class _FakeStreamingCall:
    def __init__(self, requests):
        self._requests = requests
        self._consumer_task = asyncio.create_task(self._consume_requests())
        self.awaiting_audio = asyncio.Event()
        self.consumer_done = asyncio.Event()

    async def _consume_requests(self):
        try:
            await self._requests.__anext__()
            self.awaiting_audio.set()
            await self._requests.__anext__()
        finally:
            self.consumer_done.set()

    def cancel(self):
        self._consumer_task.cancel()

    def __aiter__(self):
        return self

    async def __anext__(self):
        await self.awaiting_audio.wait()
        raise StopAsyncIteration


class _FakeSpeechClient:
    def __init__(self):
        self.call: _FakeStreamingCall | None = None
        self.call_ready = asyncio.Event()

    async def streaming_recognize(self, *, requests):
        self.call = _FakeStreamingCall(requests)
        self.call_ready.set()
        return self.call


class _FakeConnectionPool:
    last_acquire_time = 0.0
    last_connection_reused = False

    def __init__(self, client):
        self._client = client

    @contextlib.asynccontextmanager
    async def connection(self, *, timeout):
        yield self._client

    def remove(self, _client):
        pass


def _default_stt_options() -> STTOptions:
    return STTOptions(
        languages=[LanguageCode("en-US")],
        detect_language=True,
        interim_results=True,
        punctuate=True,
        spoken_punctuation=False,
        enable_word_time_offsets=True,
        enable_word_confidence=False,
        enable_voice_activity_events=False,
        model="default",
        sample_rate=16000,
        min_confidence_threshold=0.65,
        profanity_filter=False,
    )


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("offset", [0.4, 0.0])
async def test_google_endpoint_preserves_event_offset(version: int, offset: float) -> None:
    api = cloud_speech_v2 if version == 2 else cloud_speech_v1
    field = "speech_event_offset" if version == 2 else "speech_event_time"
    response = api.StreamingRecognizeResponse(
        speech_event_type=api.StreamingRecognizeResponse.SpeechEventType.SPEECH_ACTIVITY_END,
        **{field: Duration(nanos=round(offset * 1e9))},
    )

    async def responses(requests):
        async for _ in requests:
            pass
        yield response

    async def recognize(*, requests, **kwargs):
        return responses(requests)

    options = _default_stt_options()
    options.model = "chirp_3" if version == 2 else "default"
    stream = SpeechStream(
        stt=_FakeSTT(),
        conn_options=APIConnectOptions(max_retry=0, timeout=0.1),
        pool=_FakeConnectionPool(SimpleNamespace(streaming_recognize=recognize)),
        recognizer_cb=lambda _client: "",
        config=options,
    )
    stream.start_time_offset = 7.0
    # the provider may end the call only after the input ends
    stream.end_input()
    try:
        events = [event async for event in stream]
        endpoint = next(event for event in events if event.type == SpeechEventType.END_OF_SPEECH)
        if offset:
            assert endpoint.alternatives[0].end_time == pytest.approx(7.4)
        else:
            assert endpoint.alternatives == []
    finally:
        await stream.aclose()


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("end_time", [0.4, 0.0, None])
async def test_reconnect_endpoint_preserves_final_timing(monkeypatch, version, end_time):
    from livekit.plugins.google import stt as google_stt

    monkeypatch.setattr(google_stt, "_max_session_duration", -1)
    api = cloud_speech_v2 if version == 2 else cloud_speech_v1
    words = []
    if end_time is not None:
        end_field = "end_offset" if version == 2 else "end_time"
        words = [api.WordInfo(word="hello", **{end_field: Duration(nanos=round(end_time * 1e9))})]
    calls = 0

    async def responses(requests):
        nonlocal calls
        calls += 1
        async for _ in requests:
            pass
        if calls > 1:
            return
        yield api.StreamingRecognizeResponse(
            speech_event_type=api.StreamingRecognizeResponse.SpeechEventType.SPEECH_ACTIVITY_BEGIN,
        )
        yield api.StreamingRecognizeResponse(
            results=[
                api.StreamingRecognitionResult(
                    is_final=True,
                    alternatives=[
                        api.SpeechRecognitionAlternative(transcript="hello", words=words)
                    ],
                )
            ]
        )

    async def recognize(*, requests, **kwargs):
        return responses(requests)

    options = _default_stt_options()
    options.model = "chirp_3" if version == 2 else "default"
    stream = SpeechStream(
        stt=_FakeSTT(),
        conn_options=APIConnectOptions(max_retry=0, timeout=0.1),
        pool=_FakeConnectionPool(SimpleNamespace(streaming_recognize=recognize)),
        recognizer_cb=lambda _client: "",
        config=options,
    )
    stream.start_time_offset = 7.0
    stream.end_input()
    try:
        async with asyncio.timeout(2):
            events = [event async for event in stream]
        endpoint = next(event for event in events if event.type == SpeechEventType.END_OF_SPEECH)
        if end_time:
            assert endpoint.alternatives[0].end_time == pytest.approx(7.4)
        else:
            assert endpoint.alternatives == []
        assert calls == 2
    finally:
        await stream.aclose()


async def test_google_stt_stream_cancel_does_not_leak_chanclosed_task():
    client = _FakeSpeechClient()
    stream = SpeechStream(
        stt=_FakeSTT(),
        conn_options=APIConnectOptions(max_retry=0, timeout=0.1),
        pool=_FakeConnectionPool(client),
        recognizer_cb=lambda _client: "",
        config=_default_stt_options(),
    )

    loop = asyncio.get_running_loop()
    original_exception_handler = loop.get_exception_handler()
    contexts = []
    loop.set_exception_handler(lambda _loop, context: contexts.append(context))

    try:
        await asyncio.wait_for(client.call_ready.wait(), timeout=1)
        assert client.call is not None
        await asyncio.wait_for(client.call.awaiting_audio.wait(), timeout=1)

        with pytest.raises(APIConnectionError):
            await asyncio.wait_for(stream._task, timeout=1)
        await asyncio.wait_for(client.call.consumer_done.wait(), timeout=1)

        await stream.aclose()
        for _ in range(3):
            gc.collect()
            await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(original_exception_handler)

    unhandled_chanclosed = [
        context
        for context in contexts
        if context.get("message") == "Task exception was never retrieved"
        and isinstance(context.get("exception"), ChanClosed)
    ]
    assert unhandled_chanclosed == []


async def test_google_stt_stream_cancel_waits_for_cleanup_if_cancelled_twice(monkeypatch):
    from livekit.plugins.google import stt as google_stt

    client = _FakeSpeechClient()
    stream = SpeechStream(
        stt=_FakeSTT(),
        conn_options=APIConnectOptions(max_retry=0, timeout=0.1),
        pool=_FakeConnectionPool(client),
        recognizer_cb=lambda _client: "",
        config=_default_stt_options(),
    )
    cleanup_started = asyncio.Event()
    cleanup_release = asyncio.Event()
    cleanup_done = asyncio.Event()
    original_gracefully_cancel = google_stt.utils.aio.gracefully_cancel

    async def delayed_input_cleanup(*tasks):
        if any(
            isinstance(task, asyncio.Task) and task.get_coro().__qualname__ == "Chan.recv"
            for task in tasks
        ):
            cleanup_started.set()
            try:
                await cleanup_release.wait()
                await original_gracefully_cancel(*tasks)
            finally:
                cleanup_done.set()
            return

        await original_gracefully_cancel(*tasks)

    monkeypatch.setattr(google_stt.utils.aio, "gracefully_cancel", delayed_input_cleanup)

    try:
        await asyncio.wait_for(client.call_ready.wait(), timeout=1)
        assert client.call is not None
        await asyncio.wait_for(client.call.awaiting_audio.wait(), timeout=1)
        await asyncio.wait_for(cleanup_started.wait(), timeout=1)

        client.call.cancel()
        await asyncio.sleep(0)

        cleanup_release.set()
        await asyncio.wait_for(cleanup_done.wait(), timeout=1)
        await asyncio.wait_for(client.call.consumer_done.wait(), timeout=1)
    finally:
        cleanup_release.set()
        await stream.aclose()


async def test_streaming_recognize_response_to_speech_data_01():
    srr = cloud_speech_v2.StreamingRecognizeResponse(
        results=[cloud_speech_v2.StreamingRecognitionResult()]
    )
    assert (
        _streaming_recognize_response_to_speech_data(
            srr, min_confidence_threshold=1.0, start_time_offset=0.0
        )
        is None
    )

    srr = cloud_speech_v1.StreamingRecognizeResponse(
        results=[cloud_speech_v1.StreamingRecognitionResult()]
    )
    assert (
        _streaming_recognize_response_to_speech_data(
            srr, min_confidence_threshold=1.0, start_time_offset=0.0
        )
        is None
    )


async def test_streaming_recognize_response_to_speech_data_02():
    # final result should be returned regardless of confidence
    srr = cloud_speech_v2.StreamingRecognizeResponse(
        results=[
            cloud_speech_v2.StreamingRecognitionResult(
                alternatives=[
                    cloud_speech_v2.SpeechRecognitionAlternative(confidence=0.0, transcript="test")
                ],
                is_final=True,
                language_code="te-ST",
            )
        ]
    )
    result = _streaming_recognize_response_to_speech_data(
        srr, min_confidence_threshold=0.5, start_time_offset=0.0
    )
    assert type(result) is SpeechData
    assert result.text == "test"
    assert result.language == "te-ST"
    assert result.confidence == 0.0

    srr = cloud_speech_v1.StreamingRecognizeResponse(
        results=[
            cloud_speech_v1.StreamingRecognitionResult(
                alternatives=[
                    cloud_speech_v1.SpeechRecognitionAlternative(confidence=0.0, transcript="test")
                ],
                is_final=True,
                language_code="te-ST",
            )
        ]
    )
    result = _streaming_recognize_response_to_speech_data(
        srr, min_confidence_threshold=0.5, start_time_offset=0.0
    )
    assert type(result) is SpeechData
    assert result.text == "test"
    assert result.language == "te-ST"
    assert result.confidence == 0.0


async def test_streaming_recognize_response_to_speech_data_03():
    srr = cloud_speech_v2.StreamingRecognizeResponse(
        results=[
            cloud_speech_v2.StreamingRecognitionResult(
                alternatives=[
                    cloud_speech_v2.SpeechRecognitionAlternative(confidence=0.0, transcript="test")
                ],
                is_final=False,
            )
        ]
    )
    result = _streaming_recognize_response_to_speech_data(
        srr, min_confidence_threshold=0.5, start_time_offset=0.0
    )
    assert result is None

    srr = cloud_speech_v1.StreamingRecognizeResponse(
        results=[
            cloud_speech_v1.StreamingRecognitionResult(
                alternatives=[
                    cloud_speech_v1.SpeechRecognitionAlternative(confidence=0.0, transcript="test")
                ],
                is_final=False,
            )
        ]
    )
    result = _streaming_recognize_response_to_speech_data(
        srr, min_confidence_threshold=0.5, start_time_offset=0.0
    )
    assert result is None


async def test_streaming_recognize_response_to_speech_data_04():
    srr = cloud_speech_v2.StreamingRecognizeResponse(
        results=[
            cloud_speech_v2.StreamingRecognitionResult(
                alternatives=[
                    cloud_speech_v2.SpeechRecognitionAlternative(
                        confidence=1.0, transcript="test01"
                    )
                ],
                is_final=False,
                language_code="te-ST",
            ),
            cloud_speech_v2.StreamingRecognitionResult(
                alternatives=[
                    cloud_speech_v2.SpeechRecognitionAlternative(
                        confidence=1.0, transcript="test02"
                    )
                ],
                is_final=False,
                language_code="te-ST",
            ),
        ]
    )
    result = _streaming_recognize_response_to_speech_data(
        srr, min_confidence_threshold=0.5, start_time_offset=0.0
    )
    assert type(result) is SpeechData
    assert result.text == "test01test02"
    assert result.language == "te-ST"
    assert result.confidence == 1.0


async def test_streaming_recognize_response_to_speech_data_05():
    srr = cloud_speech_v2.StreamingRecognizeResponse(
        results=[
            cloud_speech_v2.StreamingRecognitionResult(
                alternatives=[
                    cloud_speech_v2.SpeechRecognitionAlternative(
                        confidence=1.0, transcript="test01"
                    )
                ],
                is_final=False,
                language_code="te-ST",
            ),
            cloud_speech_v2.StreamingRecognitionResult(
                alternatives=[
                    cloud_speech_v2.SpeechRecognitionAlternative(
                        confidence=1.0, transcript="test02"
                    )
                ],
                is_final=False,
                language_code="te-ST",
            ),
            cloud_speech_v2.StreamingRecognitionResult(
                alternatives=[
                    cloud_speech_v2.SpeechRecognitionAlternative(confidence=1.0, transcript="best")
                ],
                is_final=True,
                language_code="te-ST",
            ),
        ]
    )
    result = _streaming_recognize_response_to_speech_data(
        srr, min_confidence_threshold=0.5, start_time_offset=0.0
    )
    assert type(result) is SpeechData
    assert result.text == "best"
    assert result.language == "te-ST"
    assert result.confidence == 1.0


async def test_streaming_recognize_response_to_speech_data_words():
    srr = cloud_speech_v2.StreamingRecognizeResponse(
        results=[
            cloud_speech_v2.StreamingRecognitionResult(
                alternatives=[
                    cloud_speech_v2.SpeechRecognitionAlternative(
                        confidence=1.0,
                        transcript="test",
                        words=[
                            cloud_speech_v2.WordInfo(
                                word="test",
                                start_offset=Duration(seconds=0),
                                end_offset=Duration(seconds=1),
                                confidence=1.0,
                            )
                        ],
                    )
                ],
                is_final=True,
            )
        ]
    )
    result = _streaming_recognize_response_to_speech_data(
        srr, min_confidence_threshold=0.5, start_time_offset=0.0
    )
    assert type(result) is SpeechData
    assert result.text == "test"
    assert result.confidence == 1.0
    assert result.words == [
        TimedString(
            text="test", start_time=0.0, end_time=1.0, start_time_offset=0.0, confidence=1.0
        )
    ]

    srr = cloud_speech_v1.StreamingRecognizeResponse(
        results=[
            cloud_speech_v1.StreamingRecognitionResult(
                alternatives=[
                    cloud_speech_v1.SpeechRecognitionAlternative(
                        confidence=1.0,
                        transcript="test",
                        words=[
                            cloud_speech_v1.WordInfo(
                                word="test",
                                start_time=Duration(seconds=0),
                                end_time=Duration(seconds=1),
                                confidence=1.0,
                            )
                        ],
                    )
                ],
                is_final=True,
            )
        ]
    )
    result = _streaming_recognize_response_to_speech_data(
        srr, min_confidence_threshold=0.5, start_time_offset=0.1
    )
    assert type(result) is SpeechData
    assert result.text == "test"
    assert result.confidence == 1.0
    assert result.words == [
        TimedString(
            text="test", start_time=0.1, end_time=1.1, start_time_offset=0.1, confidence=1.0
        )
    ]


async def test_recognize_response_to_speech_event_words():
    resp = cloud_speech_v2.RecognizeResponse(
        results=[
            cloud_speech_v2.SpeechRecognitionResult(
                alternatives=[
                    cloud_speech_v2.SpeechRecognitionAlternative(
                        confidence=1.0,
                        transcript="test",
                        words=[
                            cloud_speech_v2.WordInfo(
                                word="test",
                                start_offset=Duration(seconds=0),
                                end_offset=Duration(seconds=1),
                                confidence=1.0,
                            )
                        ],
                    )
                ],
                language_code="te-ST",
            )
        ]
    )
    result = _recognize_response_to_speech_event(resp)
    assert type(result) is SpeechEvent
    assert result.type == SpeechEventType.FINAL_TRANSCRIPT
    assert result.alternatives == [
        SpeechData(
            language=LanguageCode("te-ST"),
            start_time=0.0,
            end_time=1.0,
            text="test",
            confidence=1.0,
            words=[
                TimedString(
                    text="test", start_time=0.0, end_time=1.0, start_time_offset=0.0, confidence=1.0
                )
            ],
        )
    ]

    resp = cloud_speech_v1.RecognizeResponse(
        results=[
            cloud_speech_v1.SpeechRecognitionResult(
                alternatives=[
                    cloud_speech_v1.SpeechRecognitionAlternative(
                        confidence=1.0,
                        transcript="test",
                        words=[
                            cloud_speech_v1.WordInfo(
                                word="test",
                                start_time=Duration(seconds=0),
                                end_time=Duration(seconds=1),
                                confidence=1.0,
                            )
                        ],
                    )
                ],
                language_code="te-ST",
            )
        ]
    )
    result = _recognize_response_to_speech_event(resp)
    assert type(result) is SpeechEvent
    assert result.type == SpeechEventType.FINAL_TRANSCRIPT
    assert result.alternatives == [
        SpeechData(
            language=LanguageCode("te-ST"),
            start_time=0.0,
            end_time=1.0,
            text="test",
            confidence=1.0,
            words=[
                TimedString(
                    text="test", start_time=0.0, end_time=1.0, start_time_offset=0.0, confidence=1.0
                )
            ],
        )
    ]


async def test_voice_activity_timeout_defaults(mock_google_adc):
    """Test voice activity timeouts are not set by default."""
    from livekit.agents.types import NOT_GIVEN
    from livekit.plugins.google import STT

    stt = STT()
    assert stt._config.speech_start_timeout is NOT_GIVEN
    assert stt._config.speech_end_timeout is NOT_GIVEN


async def test_voice_activity_timeout_set(mock_google_adc):
    """Test voice activity timeouts can be set."""
    from livekit.plugins.google import STT

    stt = STT(
        speech_start_timeout=10.0,
        speech_end_timeout=2.5,
    )
    assert stt._config.speech_start_timeout == 10.0
    assert stt._config.speech_end_timeout == 2.5


async def test_voice_activity_timeout_fractional_seconds(mock_google_adc):
    """Test voice activity timeouts handle fractional seconds."""
    from livekit.plugins.google import STT

    stt = STT(
        speech_start_timeout=5.5,
        speech_end_timeout=1.25,
    )
    assert stt._config.speech_start_timeout == 5.5
    assert stt._config.speech_end_timeout == 1.25


async def test_voice_activity_timeout_speech_start_only(mock_google_adc):
    """Test setting only speech_start_timeout."""
    from livekit.agents.types import NOT_GIVEN
    from livekit.plugins.google import STT

    stt = STT(speech_start_timeout=15.0)
    assert stt._config.speech_start_timeout == 15.0
    assert stt._config.speech_end_timeout is NOT_GIVEN


async def test_voice_activity_timeout_speech_end_only(mock_google_adc):
    """Test setting only speech_end_timeout."""
    from livekit.agents.types import NOT_GIVEN
    from livekit.plugins.google import STT

    stt = STT(speech_end_timeout=3.0)
    assert stt._config.speech_end_timeout == 3.0
    assert stt._config.speech_start_timeout is NOT_GIVEN


async def test_voice_activity_timeout_v2_model(mock_google_adc):
    """Test that V2 model detection works correctly."""
    from livekit.plugins.google import STT

    stt_v2 = STT(model="chirp_3")
    assert stt_v2._config.version == 2

    stt_v1 = STT(model="default")
    assert stt_v1._config.version == 1


async def test_custom_prompt_config_chirp_3(mock_google_adc):
    """Test custom_prompt_config is applied when using the chirp_3 model."""
    from livekit.plugins.google import STT

    custom_prompt_config = cloud_speech_v2.CustomPromptConfig(custom_prompt="answer briefly")
    stt = STT(model="chirp_3", custom_prompt_config=custom_prompt_config)
    assert stt._config.custom_prompt_config == custom_prompt_config


async def test_custom_prompt_config_ignored_for_non_chirp_3_model(mock_google_adc):
    """Test custom_prompt_config is ignored for models other than chirp_3."""
    from livekit.agents.types import NOT_GIVEN
    from livekit.plugins.google import STT

    custom_prompt_config = cloud_speech_v2.CustomPromptConfig(custom_prompt="answer briefly")
    stt = STT(model="long", custom_prompt_config=custom_prompt_config)
    assert stt._config.custom_prompt_config is NOT_GIVEN


async def test_custom_prompt_config_update_options(mock_google_adc):
    """Test custom_prompt_config can be updated dynamically, and new values are
    ignored for models other than chirp_3."""
    from livekit.agents.types import NOT_GIVEN
    from livekit.plugins.google import STT

    stt = STT(model="chirp_3")
    custom_prompt_config = cloud_speech_v2.CustomPromptConfig(custom_prompt="answer briefly")
    stt.update_options(custom_prompt_config=custom_prompt_config)
    assert stt._config.custom_prompt_config == custom_prompt_config

    # switching the model away from chirp_3 must drop the now-invalid prompt
    stt.update_options(model="long")
    assert stt._config.custom_prompt_config is NOT_GIVEN

    other_custom_prompt_config = cloud_speech_v2.CustomPromptConfig(custom_prompt="be verbose")
    stt.update_options(custom_prompt_config=other_custom_prompt_config)
    assert stt._config.custom_prompt_config is NOT_GIVEN


async def test_custom_prompt_config_cleared_on_model_switch_from_chirp_3(mock_google_adc):
    """Test that switching from chirp_3 to another V2 model clears a previously
    configured custom_prompt_config, so it is not forwarded to a rebuilt
    non-streaming RecognitionConfig."""
    from livekit.agents.types import NOT_GIVEN
    from livekit.plugins.google import STT

    custom_prompt_config = cloud_speech_v2.CustomPromptConfig(custom_prompt="answer briefly")
    stt = STT(model="chirp_3", custom_prompt_config=custom_prompt_config)
    assert stt._config.custom_prompt_config == custom_prompt_config

    stt.update_options(model="telephony")
    assert stt._config.custom_prompt_config is NOT_GIVEN

    config = stt._build_recognition_config(sample_rate=16000, num_channels=1)
    assert not config.features.custom_prompt_config.custom_prompt


async def test_custom_prompt_config_cleared_on_stream_model_switch_from_chirp_3(mock_google_adc):
    """Test that SpeechStream.update_options also clears a previously configured
    custom_prompt_config when the model moves away from chirp_3, so an active
    stream's rebuilt StreamingRecognitionConfig no longer carries the stale prompt."""
    from livekit.agents.types import NOT_GIVEN

    client = _FakeSpeechClient()
    custom_prompt_config = cloud_speech_v2.CustomPromptConfig(custom_prompt="answer briefly")
    options = _default_stt_options()
    options.model = "chirp_3"
    options.custom_prompt_config = custom_prompt_config
    stream = SpeechStream(
        stt=_FakeSTT(),
        conn_options=APIConnectOptions(max_retry=0, timeout=0.1),
        pool=_FakeConnectionPool(client),
        recognizer_cb=lambda _client: "",
        config=options,
    )

    try:
        assert stream._config.custom_prompt_config == custom_prompt_config

        stream.update_options(model="telephony")
        assert stream._config.custom_prompt_config is NOT_GIVEN

        streaming_config = stream._build_streaming_config()
        assert not streaming_config.config.features.custom_prompt_config.custom_prompt
    finally:
        await stream.aclose()


async def test_custom_prompt_config_in_recognition_config(mock_google_adc):
    """Test custom_prompt_config is wired into the built RecognitionConfig."""
    from livekit.plugins.google import STT

    custom_prompt_config = cloud_speech_v2.CustomPromptConfig(custom_prompt="answer briefly")
    stt = STT(model="chirp_3", custom_prompt_config=custom_prompt_config)
    config = stt._build_recognition_config(sample_rate=16000, num_channels=1)
    assert config.features.custom_prompt_config.custom_prompt == "answer briefly"


async def test_voice_activity_timeout_update(mock_google_adc):
    """Test that timeout options can be updated dynamically."""
    from livekit.plugins.google import STT

    stt = STT(
        speech_start_timeout=10.0,
        speech_end_timeout=2.0,
    )
    stt.update_options(
        speech_start_timeout=15.0,
        speech_end_timeout=3.0,
    )
    assert stt._config.speech_start_timeout == 15.0
    assert stt._config.speech_end_timeout == 3.0


async def test_voice_activity_timeout_partial_update(mock_google_adc):
    """Test updating only one timeout at a time."""
    from livekit.plugins.google import STT

    stt = STT(
        speech_start_timeout=10.0,
        speech_end_timeout=2.0,
    )
    stt.update_options(speech_start_timeout=20.0)
    assert stt._config.speech_start_timeout == 20.0
    assert stt._config.speech_end_timeout == 2.0

    stt.update_options(speech_end_timeout=5.0)
    assert stt._config.speech_start_timeout == 20.0
    assert stt._config.speech_end_timeout == 5.0


@pytest.mark.no_concurrent
@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("reason", ["options", "rotation"])
async def test_internal_reconnect_reanchors_audio_clock(monkeypatch, version, reason):
    from livekit.plugins.google import stt as google_stt

    from .stt_reconnect import ReconnectClock, wait_until

    clock = ReconnectClock(monkeypatch)
    calls = []
    api = cloud_speech_v2 if version == 2 else cloud_speech_v1

    class Call:
        def __init__(self, requests):
            self.requests = requests
            self.responses = asyncio.Queue()
            self.audio = []
            self.sender = asyncio.create_task(self.send())

        async def send(self):
            try:
                async for request in self.requests:
                    self.audio.append(request)
            finally:
                await self.requests.aclose()
            # like Google, end the RPC once the client closes its write side
            self.responses.put_nowait(None)

        def cancel(self):
            self.sender.cancel()

        def __aiter__(self):
            return self

        async def __anext__(self):
            response = await self.responses.get()
            if response is None:
                raise StopAsyncIteration
            return response

    async def recognize(*, requests):
        call = Call(requests)
        calls.append(call)
        return call

    options = _default_stt_options()
    options.model = "chirp_3" if version == 2 else "default"
    stream = SpeechStream(
        stt=_FakeSTT(),
        conn_options=APIConnectOptions(max_retry=0),
        pool=_FakeConnectionPool(SimpleNamespace(streaming_recognize=recognize)),
        recognizer_cb=lambda _client: "",
        config=options,
    )
    stream.start_time_offset = 7.0
    try:
        await clock.push(stream, captured_at=1000.0)
        assert stream.start_time_offset == pytest.approx(7.0)
        clock.now = 1010.0
        if reason == "options":
            stream.update_options(languages=["fr"])
        else:
            monkeypatch.setattr(google_stt, "_max_session_duration", 5)
            calls[0].responses.put_nowait(
                api.StreamingRecognizeResponse(
                    results=[
                        api.StreamingRecognitionResult(
                            is_final=True,
                            alternatives=[api.SpeechRecognitionAlternative(transcript="hello")],
                        )
                    ],
                )
            )
        await wait_until(lambda: len(calls) == 2)
        await clock.push(stream, captured_at=1010.0)
        await wait_until(calls[0].sender.done)
        assert stream.start_time_offset == pytest.approx(17.0)
        assert len(calls[0].audio) == 2  # configuration and only the first connection's audio
    finally:
        await stream.aclose()
        for call in calls:
            call.cancel()
        await asyncio.gather(*(call.sender for call in calls), return_exceptions=True)


class _GoogleCall:
    """A streaming RPC that behaves like Google's for a retiring connection.

    After the client closes its write side the server flushes the results for the audio it
    already received (`tail`), then ends the RPC. Cancelling the RPC discards them. The tail is
    held until `release_tail` is set, so a test controls when the server finishes.
    """

    def __init__(self, requests, *, tail=()):
        self.requests = requests
        self.tail = list(tail)
        self.audio = []
        self.responses = asyncio.Queue()
        self.write_side_closed = asyncio.Event()
        self.release_tail = asyncio.Event()
        self.sender = asyncio.create_task(self._send())

    async def _send(self):
        try:
            async for request in self.requests:
                self.audio.append(request)
        finally:
            await self.requests.aclose()
        self.write_side_closed.set()
        await self.release_tail.wait()
        for response in self.tail:
            self.responses.put_nowait(response)
        self.responses.put_nowait(None)

    def cancel(self):
        self.sender.cancel()

    def __aiter__(self):
        return self

    async def __anext__(self):
        response = await self.responses.get()
        if response is None:
            raise StopAsyncIteration
        if isinstance(response, Exception):
            raise response
        return response


def _final_response(api, text):
    return api.StreamingRecognizeResponse(
        results=[
            api.StreamingRecognitionResult(
                is_final=True,
                alternatives=[api.SpeechRecognitionAlternative(transcript=text)],
            )
        ]
    )


def _billed_response(api, seconds):
    # the last response of a stream carries the billed duration
    duration = Duration(seconds=int(seconds), nanos=round(seconds % 1 * 1e9))
    if api is cloud_speech_v2:
        return api.StreamingRecognizeResponse(
            metadata=api.RecognitionResponseMetadata(total_billed_duration=duration)
        )
    return api.StreamingRecognizeResponse(total_billed_time=duration)


def _rotation_stream(version, recognize):
    options = _default_stt_options()
    options.model = "chirp_3" if version == 2 else "default"
    return SpeechStream(
        stt=_FakeSTT(),
        conn_options=APIConnectOptions(max_retry=0),
        pool=_FakeConnectionPool(SimpleNamespace(streaming_recognize=recognize)),
        recognizer_cb=lambda _client: "",
        config=options,
    )


def _push_audio(stream):
    stream.push_frame(rtc.AudioFrame.create(16000, 1, 1600))


def _record_events(stream, log):
    """Append every event to `log` as it is emitted, so a test can order it against other steps."""
    send_nowait = stream._event_ch.send_nowait

    def record(event):
        log.append(event)
        send_nowait(event)

    stream._event_ch.send_nowait = record


def _kinds(log):
    return [item.type if isinstance(item, SpeechEvent) else item for item in log]


@pytest.mark.no_concurrent
@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("pending_keywords", [False, True])
async def test_rotation_drains_pending_results_before_switching(
    monkeypatch, version, pending_keywords
):
    from livekit.plugins.google import stt as google_stt

    from .stt_reconnect import wait_until

    monkeypatch.setattr(google_stt, "_max_session_duration", -1)
    api = cloud_speech_v2 if version == 2 else cloud_speech_v1
    begin = api.StreamingRecognizeResponse.SpeechEventType.SPEECH_ACTIVITY_BEGIN
    end = api.StreamingRecognizeResponse.SpeechEventType.SPEECH_ACTIVITY_END
    log = []
    calls = []

    async def recognize(*, requests):
        if calls:
            log.append("replacement connected")
            call = _GoogleCall(requests)
        else:
            # results still in flight when the first final arrives
            tail = [_final_response(api, "apartment five"), _billed_response(api, 1.0)]
            call = _GoogleCall(requests, tail=tail)
        calls.append(call)
        return call

    stream = _rotation_stream(version, recognize)
    _record_events(stream, log)
    # The old RPC's read and stop signal can complete in the same event-loop turn.
    monkeypatch.setattr(stream._pool, "remove", lambda _client: _push_audio(stream))
    try:
        _push_audio(stream)
        await wait_until(lambda: len(calls) == 1 and len(calls[0].audio) == 2)
        calls[0].responses.put_nowait(api.StreamingRecognizeResponse(speech_event_type=begin))
        if pending_keywords:
            stream._pending_keywords = [("apartment", 2.0)]
        calls[0].responses.put_nowait(_final_response(api, "Deliver it to"))

        # the write side is closed, but the connection is not replaced until the RPC finishes
        await wait_until(lambda: calls[0].write_side_closed.is_set())
        assert len(calls) == 1
        assert len(calls[0].audio) == 3

        # Audio pushed after the half-close is kept for the replacement.
        _push_audio(stream)
        if pending_keywords:
            calls[0].responses.put_nowait(api.StreamingRecognizeResponse(speech_event_type=end))
            await wait_until(lambda: stream._pending_keywords is None)
            assert not stream._reconnect_event.is_set()
            assert len(calls) == 1

        calls[0].release_tail.set()
        await wait_until(lambda: len(calls) == 2 and len(calls[1].audio) == 2)

        T = SpeechEventType
        assert _kinds(log) == [
            T.START_OF_SPEECH,
            T.FINAL_TRANSCRIPT,
            *([T.END_OF_SPEECH] if pending_keywords else []),
            T.FINAL_TRANSCRIPT,
            T.RECOGNITION_USAGE,
            *([] if pending_keywords else [T.END_OF_SPEECH]),
            "replacement connected",
        ]
        finals = [e.alternatives[0].text for e in log if _kinds([e]) == [T.FINAL_TRANSCRIPT]]
        assert finals == ["Deliver it to", "apartment five"]
        (usage,) = [e for e in log if _kinds([e]) == [T.RECOGNITION_USAGE]]
        assert usage.recognition_usage.audio_duration == pytest.approx(1.0)
    finally:
        await stream.aclose()
        for call in calls:
            call.cancel()
        await asyncio.gather(*(call.sender for call in calls), return_exceptions=True)


@pytest.mark.no_concurrent
@pytest.mark.virtual_time
@pytest.mark.parametrize("version", [1, 2])
async def test_rotation_does_not_wait_forever_for_a_stalled_stream(monkeypatch, version):
    from livekit.plugins.google import stt as google_stt

    from .stt_reconnect import wait_until

    monkeypatch.setattr(google_stt, "_max_session_duration", -1)
    monkeypatch.setattr(google_stt, "_rotation_drain_timeout", 0.01)
    api = cloud_speech_v2 if version == 2 else cloud_speech_v1
    calls = []

    async def recognize(*, requests):
        # the first RPC never finishes after its write side closes
        call = _GoogleCall(requests)
        calls.append(call)
        return call

    stream = _rotation_stream(version, recognize)
    try:
        _push_audio(stream)
        await wait_until(lambda: len(calls) == 1 and len(calls[0].audio) == 2)
        calls[0].responses.put_nowait(_final_response(api, "Deliver it to"))
        await wait_until(lambda: calls[0].write_side_closed.is_set())
        _push_audio(stream)
        await wait_until(lambda: len(calls) == 2 and len(calls[1].audio) == 2)
        assert not stream._task.done()
    finally:
        await stream.aclose()
        for call in calls:
            call.cancel()
        await asyncio.gather(*(call.sender for call in calls), return_exceptions=True)


@pytest.mark.no_concurrent
@pytest.mark.parametrize("version", [1, 2])
async def test_rotation_continues_when_the_retiring_stream_fails(monkeypatch, version):
    from livekit.plugins.google import stt as google_stt

    from .stt_reconnect import wait_until

    monkeypatch.setattr(google_stt, "_max_session_duration", -1)
    api = cloud_speech_v2 if version == 2 else cloud_speech_v1
    log = []
    calls = []

    async def recognize(*, requests):
        tail = [] if calls else [_final_response(api, "apartment five"), ServiceUnavailable("gone")]
        call = _GoogleCall(requests, tail=tail)
        call.release_tail.set()
        calls.append(call)
        return call

    stream = _rotation_stream(version, recognize)
    _record_events(stream, log)
    try:
        _push_audio(stream)
        await wait_until(lambda: len(calls) == 1 and len(calls[0].audio) == 2)
        calls[0].responses.put_nowait(_final_response(api, "Deliver it to"))
        await wait_until(lambda: calls[0].write_side_closed.is_set())
        _push_audio(stream)
        await wait_until(lambda: len(calls) == 2 and len(calls[1].audio) == 2)
        # what the retiring stream delivered before failing is kept, and the failure is not raised
        assert _kinds(log) == [SpeechEventType.FINAL_TRANSCRIPT, SpeechEventType.FINAL_TRANSCRIPT]
        assert not stream._task.done()
    finally:
        await stream.aclose()
        for call in calls:
            call.cancel()
        await asyncio.gather(*(call.sender for call in calls), return_exceptions=True)


@pytest.mark.parametrize("processing", [False, True])
async def test_stream_conflicts_obey_retry_limit(processing):
    attempts = []

    class Call:
        def cancel(self):
            pass

        async def __aiter__(self):
            if processing and len(attempts) == 1:
                yield cloud_speech_v2.StreamingRecognizeResponse(
                    speech_event_type=cloud_speech_v2.StreamingRecognizeResponse.SpeechEventType.SPEECH_ACTIVITY_END
                )
            raise Conflict("stream timed out")

    class Client:
        async def streaming_recognize(self, *, requests):
            attempts.append(None)
            return Call()

    stream = SpeechStream(
        stt=_FakeSTT(),
        conn_options=APIConnectOptions(max_retry=2, retry_interval=0),
        pool=_FakeConnectionPool(Client()),
        recognizer_cb=lambda client: "",
        config=_default_stt_options(),
    )
    stream._num_retries = 2
    try:
        with pytest.raises(APIConnectionError):
            await asyncio.wait_for(stream._task, 1)
        assert len(attempts) == (3 if processing else 1)
    finally:
        await stream.aclose()
