import asyncio
import copy
import json
from types import SimpleNamespace

import pytest

from livekit.agents import stt
from livekit.plugins.azure import stt as azure_stt

pytestmark = pytest.mark.plugin("azure")


@pytest.mark.parametrize("offset", [4_000_000, 0, -1])
def test_azure_endpoint_uses_event_offset_before_final(offset: int) -> None:
    events = []
    stream = object.__new__(azure_stt.SpeechStream)
    stream._speaking = True
    stream._final_alternatives = []
    stream._on_provider_progress = None
    stream._input_ch = SimpleNamespace(start_time_offset=7.0)
    stream._loop = SimpleNamespace(call_soon_threadsafe=lambda callback, *args: callback(*args))
    stream._event_ch = SimpleNamespace(send_nowait=events.append)

    stream._on_speech_end(SimpleNamespace(offset=offset))
    stream._on_speech_end(SimpleNamespace(offset=offset))

    assert len(events) == 1
    assert events[0].type == stt.SpeechEventType.END_OF_SPEECH
    if offset > 0:
        assert events[0].alternatives[0].end_time == pytest.approx(7.4)
    else:
        assert events[0].alternatives == []


def test_azure_recognized_emits_final_transcript(monkeypatch):
    events = []
    monkeypatch.setattr(
        azure_stt.speechsdk,
        "AutoDetectSourceLanguageResult",
        lambda result: SimpleNamespace(language="en-US"),
    )

    stream = azure_stt.SpeechStream.__new__(azure_stt.SpeechStream)
    stream._opts = SimpleNamespace(language=["en-US"], pronunciation_assessment=None)
    stream._on_provider_progress = None
    stream._loop = SimpleNamespace(call_soon_threadsafe=lambda callback, *args: callback(*args))
    stream._event_ch = SimpleNamespace(send_nowait=events.append)
    stream._input_ch = SimpleNamespace(start_time_offset=0.0)

    stream._on_recognized(
        SimpleNamespace(
            result=SimpleNamespace(
                text="hello",
                offset=10_000_000,
                duration=20_000_000,
                result_id="azure-result-id",
            )
        )
    )

    assert [event.type for event in events] == [stt.SpeechEventType.FINAL_TRANSCRIPT]


@pytest.fixture
def timed_stream(monkeypatch):
    monkeypatch.setattr(
        azure_stt.speechsdk,
        "AutoDetectSourceLanguageResult",
        lambda result: SimpleNamespace(language="en-US"),
    )
    stream = object.__new__(azure_stt.SpeechStream)
    events = []
    stream._opts = SimpleNamespace(language=["en-US"], pronunciation_assessment=None)
    stream._speaking = True
    stream._final_alternatives = []
    stream._on_provider_progress = None
    stream._input_ch = SimpleNamespace(start_time_offset=7.0)
    stream._loop = SimpleNamespace(call_soon_threadsafe=lambda callback, *args: callback(*args))
    stream._event_ch = SimpleNamespace(send_nowait=events.append)
    return stream, events


def test_azure_endpoint_prefers_final_speech_timing_over_terminal_silence(timed_stream):
    stream, events = timed_stream
    stream._on_recognized(
        SimpleNamespace(
            result=SimpleNamespace(text="hello", offset=301_900_000, duration=144_400_000)
        )
    )
    stream._on_speech_end(SimpleNamespace(offset=486_400_000))

    assert events[-1].type == stt.SpeechEventType.END_OF_SPEECH
    assert events[-1].alternatives[0].end_time == pytest.approx(7.0 + 44.63)


@pytest.mark.parametrize("new_activity", ["start", "interim", "untimed_final"])
def test_azure_endpoint_does_not_reuse_final_timing_after_new_speech(timed_stream, new_activity):
    stream, events = timed_stream
    stream._on_recognized(
        SimpleNamespace(
            result=SimpleNamespace(text="first", offset=10_000_000, duration=20_000_000)
        )
    )
    if new_activity == "start":
        stream._on_speech_start(SimpleNamespace(offset=40_000_000))
    else:
        callback = stream._on_recognizing if new_activity == "interim" else stream._on_recognized
        callback(
            SimpleNamespace(result=SimpleNamespace(text="next", offset=40_000_000, duration=0))
        )
    stream._on_speech_end(SimpleNamespace(offset=50_000_000))

    assert events[-1].alternatives[0].end_time == pytest.approx(7.0 + 5.0)


def test_azure_stream_emits_usage_for_processed_audio():
    events = []
    stream = azure_stt.SpeechStream.__new__(azure_stt.SpeechStream)
    stream._event_ch = SimpleNamespace(send_nowait=events.append)
    stream._audio_duration = 3.5
    stream._last_audio_duration_report_time = 0.0

    stream._emit_recognition_usage()

    assert [event.type for event in events] == [stt.SpeechEventType.RECOGNITION_USAGE]
    assert events[0].recognition_usage is not None
    assert events[0].recognition_usage.audio_duration == 3.5
    assert stream._audio_duration == 0.0


def _canceled_event(reason, code=None, error_details=""):
    return SimpleNamespace(
        cancellation_details=SimpleNamespace(reason=reason, code=code, error_details=error_details)
    )


def test_azure_canceled_error_unblocks_run():
    # An Error cancellation (e.g. a service timeout) must wake _run via the
    # stopped event and stash the details, so the base retry/fallback path runs
    # instead of the stream hanging on a dead recognizer.
    stream = azure_stt.SpeechStream.__new__(azure_stt.SpeechStream)
    stream._loop = SimpleNamespace(call_soon_threadsafe=lambda callback, *args: callback(*args))
    stream._session_stopped_event = asyncio.Event()
    stream._cancellation_error = None

    details = SimpleNamespace(
        reason=azure_stt.speechsdk.CancellationReason.Error,
        code=azure_stt.speechsdk.CancellationErrorCode.ServiceTimeout,
        error_details="timeout",
    )
    stream._on_canceled(SimpleNamespace(cancellation_details=details))

    assert stream._session_stopped_event.is_set()
    assert stream._cancellation_error is details


def test_azure_canceled_without_error_is_ignored():
    stream = azure_stt.SpeechStream.__new__(azure_stt.SpeechStream)
    stream._loop = SimpleNamespace(call_soon_threadsafe=lambda callback, *args: callback(*args))
    stream._session_stopped_event = asyncio.Event()
    stream._cancellation_error = None

    stream._on_canceled(_canceled_event(azure_stt.speechsdk.CancellationReason.EndOfStream))

    assert not stream._session_stopped_event.is_set()
    assert stream._cancellation_error is None


@pytest.mark.parametrize(
    ("code", "status_code", "attempts"),
    [
        ("BadRequest", 400, 1),
        ("AuthenticationFailure", 401, 1),
        ("Forbidden", 403, 1),
        ("TooManyRequests", 429, 2),
        ("ServiceError", 500, 2),
        ("ServiceUnavailable", 503, 2),
        ("ConnectionFailure", None, 2),
        ("ServiceTimeout", None, 2),
    ],
)
async def test_azure_cancellation_is_retried_only_when_transient(
    monkeypatch, code, status_code, attempts
):
    from unittest.mock import MagicMock

    from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError

    recognizers = []

    def create_recognizer(*, config, stream):
        recognizer = MagicMock()

        def reject():
            recognizer.session_started.connect.call_args.args[0](None)
            recognizer.canceled.connect.call_args.args[0](
                _canceled_event(
                    azure_stt.speechsdk.CancellationReason.Error,
                    code=getattr(azure_stt.speechsdk.CancellationErrorCode, code),
                    error_details="rejected",
                )
            )

        recognizer.start_continuous_recognition.side_effect = reject
        recognizers.append(recognizer)
        return recognizer

    monkeypatch.setattr(
        azure_stt.speechsdk.audio, "PushAudioInputStream", lambda **kwargs: MagicMock()
    )
    monkeypatch.setattr(azure_stt, "_create_speech_recognizer", create_recognizer)
    provider = azure_stt.STT(speech_key="test-key", speech_region="test")
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=1, retry_interval=0))
    try:
        with pytest.raises((APIConnectionError, APIStatusError)) as exc_info:
            async for _ in stream:
                pass
    finally:
        await stream.aclose()
        await provider.aclose()

    # once the retries run out, the base class wraps the last provider error
    error = exc_info.value if attempts == 1 else exc_info.value.__cause__
    assert getattr(error, "status_code", None) == status_code
    assert "rejected" in str(error)
    assert len(recognizers) == attempts


@pytest.mark.no_concurrent
async def test_internal_reconnect_reanchors_audio_clock(monkeypatch):
    from unittest.mock import MagicMock

    from livekit.agents import APIConnectOptions
    from livekit.plugins.azure import stt as azure_stt

    from .stt_reconnect import ReconnectClock

    clock = ReconnectClock(monkeypatch)

    def create_recognizer(*, config, stream):
        recognizer = MagicMock()
        recognizer.start_continuous_recognition.side_effect = lambda: (
            recognizer.session_started.connect.call_args.args[0](None)
        )
        stream.close.side_effect = lambda: recognizer.session_stopped.connect.call_args.args[0](
            None
        )
        recognizer.stop_continuous_recognition.side_effect = stream.close
        clock.sockets.append(recognizer)
        return recognizer

    monkeypatch.setattr(
        azure_stt.speechsdk.audio, "PushAudioInputStream", lambda **kwargs: MagicMock()
    )
    monkeypatch.setattr(azure_stt, "_create_speech_recognizer", create_recognizer)
    provider = azure_stt.STT(speech_key="test-key", speech_region="test")
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=0))
    try:
        await clock.check(stream, lambda: stream.update_options(language="fr"))
    finally:
        await stream.aclose()
        await provider.aclose()


def _recognized_stream(monkeypatch, *, assessment: bool, events: list) -> azure_stt.SpeechStream:
    monkeypatch.setattr(
        azure_stt.speechsdk,
        "AutoDetectSourceLanguageResult",
        lambda result: SimpleNamespace(language="ja-JP"),
    )
    stream = azure_stt.SpeechStream.__new__(azure_stt.SpeechStream)
    stream._opts = SimpleNamespace(
        language=["ja-JP"], pronunciation_assessment='{"x": 1}' if assessment else None
    )
    stream._on_provider_progress = None
    stream._loop = SimpleNamespace(call_soon_threadsafe=lambda callback, *args: callback(*args))
    stream._event_ch = SimpleNamespace(send_nowait=events.append)
    stream._input_ch = SimpleNamespace(start_time_offset=0.0)
    return stream


def _recognized_event(json_result: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        result=SimpleNamespace(text="こんにちは", offset=0, duration=10_000_000, json=json_result)
    )


ASSESSED = {
    "Display": "こんにちは",
    "PronunciationAssessment": {"AccuracyScore": 92.0, "FluencyScore": 88.0},
    "Words": [{"Word": "こんにちは", "PronunciationAssessment": {"AccuracyScore": 92.0}}],
}


def test_azure_final_transcript_carries_pronunciation_assessment(monkeypatch):
    events: list = []
    stream = _recognized_stream(monkeypatch, assessment=True, events=events)

    stream._on_recognized(_recognized_event(json.dumps({"NBest": [ASSESSED]})))

    assert [event.type for event in events] == [stt.SpeechEventType.FINAL_TRANSCRIPT]
    assert events[0].alternatives[0].metadata == {"pronunciation_assessment": ASSESSED}


def test_azure_final_transcript_has_no_metadata_without_assessment(monkeypatch):
    events: list = []
    stream = _recognized_stream(monkeypatch, assessment=False, events=events)

    stream._on_recognized(_recognized_event(json.dumps({"NBest": [ASSESSED]})))

    assert events[0].alternatives[0].metadata is None


@pytest.mark.parametrize(
    "json_result",
    [None, "", "not json", "{}", '{"NBest": []}', '{"NBest": [{"Display": "x"}]}'],
)
def test_azure_unreadable_assessment_still_emits_transcript(monkeypatch, caplog, json_result):
    events: list = []
    stream = _recognized_stream(monkeypatch, assessment=True, events=events)

    stream._on_recognized(_recognized_event(json_result))

    assert [event.type for event in events] == [stt.SpeechEventType.FINAL_TRANSCRIPT]
    assert events[0].alternatives[0].metadata is None
    assert "こんにちは" not in caplog.text


def test_azure_pronunciation_assessment_survives_stream_copy_and_applies():
    config = azure_stt.speechsdk.PronunciationAssessmentConfig(
        grading_system=azure_stt.speechsdk.PronunciationAssessmentGradingSystem.HundredMark,
        granularity=azure_stt.speechsdk.PronunciationAssessmentGranularity.Phoneme,
    )
    engine = azure_stt.STT(
        speech_key="test-key", speech_region="japaneast", pronunciation_assessment=config
    )
    opts = copy.deepcopy(engine._config)
    assert opts.pronunciation_assessment == config.to_json()

    recognizer = azure_stt._create_speech_recognizer(
        config=opts, stream=azure_stt.speechsdk.audio.PushAudioInputStream()
    )

    applied = recognizer.properties.get_property_by_name("PronunciationAssessment_Params")
    assert json.loads(applied)["granularity"] == "Phoneme"


@pytest.mark.parametrize(
    "callback", ["_on_recognized", "_on_recognizing", "_on_speech_start", "_on_speech_end"]
)
def test_provider_progress_resets_retries_without_transcript(monkeypatch, callback):
    monkeypatch.setattr(
        azure_stt.speechsdk,
        "AutoDetectSourceLanguageResult",
        lambda result: SimpleNamespace(language="en-US"),
    )
    stream = azure_stt.SpeechStream.__new__(azure_stt.SpeechStream)
    stream._loop = SimpleNamespace(call_soon_threadsafe=lambda callback, *args: callback(*args))
    stream._event_ch = SimpleNamespace(send_nowait=lambda event: None)
    stream._on_provider_progress = None
    stream._num_retries = 2
    stream._speaking = False
    getattr(stream, callback)(SimpleNamespace(result=SimpleNamespace(text="")))
    assert stream._num_retries == 0
