"""MultiSpeakerAdapter delegation contract and primary speaker detection.

The adapter wraps another STT and inherits its ``capabilities`` wholesale, so the framework
treats it as if it were the wrapped recognizer: it pushes keyterms and conversation items to
it, prewarms it, and reads ``model``/``provider`` off it for metrics. Every one of those has
to reach the wrapped STT, otherwise the capability the adapter advertises is a no-op.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import Any

import pytest

from livekit import rtc
from livekit.agents import APIConnectionError, utils
from livekit.agents.llm import ChatContext, ChatMessage
from livekit.agents.metrics import STTMetrics
from livekit.agents.stt import (
    STT,
    MultiSpeakerAdapter,
    RecognizeStream,
    SpeechData,
    SpeechEvent,
    SpeechEventType,
    STTCapabilities,
)
from livekit.agents.stt.multi_speaker_adapter import (
    PrimarySpeakerDetectionOptions,
    _PrimarySpeakerDetector,
)
from livekit.agents.stt.stt import RecognitionUsage
from livekit.agents.types import NOT_GIVEN, APIConnectOptions, NotGivenOr, TimedString
from livekit.agents.utils import AudioBuffer
from livekit.agents.voice.events import ConversationItemAddedEvent
from livekit.agents.voice.keyterm_detection import KeytermDetector

from .fake_stt import FakeSTT
from .test_transcription_delay_anchor import _make_recognition

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]

_CONN = APIConnectOptions(max_retry=0, timeout=5.0)


class _RecordingSTT(STT):
    """Diarization-capable STT that records every framework hook it receives.

    ``diarization`` is required by MultiSpeakerAdapter; ``keyterms`` and ``chat_context``
    are both offered by shipped diarization plugins (deepgram, assemblyai).
    """

    def __init__(self) -> None:
        super().__init__(
            capabilities=STTCapabilities(
                streaming=True,
                interim_results=True,
                diarization=True,
                keyterms=True,
                chat_context=True,
            )
        )
        self.pushed_keyterms: list[list[str]] = []
        self.chat_items: list[ChatMessage] = []
        self.prewarmed = False

    @property
    def model(self) -> str:
        return "recording-model-v1"

    @property
    def provider(self) -> str:
        return "recording-provider"

    def _update_session_keyterms(self, keyterms: list[str]) -> None:
        self.pushed_keyterms.append(list(keyterms))

    def _push_conversation_item(self, ev: ConversationItemAddedEvent) -> None:
        if isinstance(ev.item, ChatMessage):
            self.chat_items.append(ev.item)

    def prewarm(self) -> None:
        self.prewarmed = True

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = _CONN,
    ) -> SpeechEvent:
        return SpeechEvent(
            type=SpeechEventType.FINAL_TRANSCRIPT,
            request_id="req-1",
            alternatives=[SpeechData(language="en", text="hello")],
        )

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = _CONN,
    ) -> RecognizeStream:
        return _RecordingStream(stt=self, conn_options=conn_options)


class _RecordingStream(RecognizeStream):
    """Emits one transcript plus the provider's usage report, as a real plugin stream does."""

    async def _run(self) -> None:
        self._event_ch.send_nowait(
            SpeechEvent(
                type=SpeechEventType.FINAL_TRANSCRIPT,
                request_id="req-1",
                alternatives=[SpeechData(language="en", text="hello", speaker_id="A")],
            )
        )
        self._event_ch.send_nowait(
            SpeechEvent(
                type=SpeechEventType.RECOGNITION_USAGE,
                request_id="req-1",
                recognition_usage=RecognitionUsage(audio_duration=1.0),
            )
        )


class _HiccupSTT(_RecordingSTT):
    """Its stream delivers a good transcript and then drops the connection, every attempt.

    ``max_retry=0`` on the inner stream mirrors a plugin that has already spent its own retry
    budget, so each hiccup propagates to the adapter's wrapper.
    """

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = _CONN,
    ) -> RecognizeStream:
        return _HiccupStream(
            stt=self, conn_options=APIConnectOptions(max_retry=0, retry_interval=0.0, timeout=5.0)
        )


class _HiccupStream(RecognizeStream):
    async def _run(self) -> None:
        self._event_ch.send_nowait(
            SpeechEvent(
                type=SpeechEventType.FINAL_TRANSCRIPT,
                request_id="req-1",
                alternatives=[SpeechData(language="en", text="hello", speaker_id="A")],
            )
        )
        await asyncio.sleep(0)
        raise APIConnectionError("brief connection hiccup")


class _FakeSession(rtc.EventEmitter[Any]):
    pass


def _adapter() -> tuple[MultiSpeakerAdapter, _RecordingSTT]:
    wrapped = _RecordingSTT()
    return MultiSpeakerAdapter(stt=wrapped), wrapped


def _silence() -> rtc.AudioFrame:
    return rtc.AudioFrame(
        data=b"\x00\x00" * 160, sample_rate=16000, num_channels=1, samples_per_channel=160
    )


def _metrics(label: str) -> STTMetrics:
    return STTMetrics(
        request_id="r1",
        timestamp=0.0,
        duration=0.0,
        label=label,
        audio_duration=1.0,
        streamed=True,
    )


@pytest.mark.parametrize("timed_endpoint", [False, True])
async def test_mixed_speaker_turn_ends_after_suppressed_final(timed_endpoint: bool) -> None:
    primary = SpeechData(
        language="en", text="primary speech", speaker_id="A", start_time=0.0, end_time=0.2
    )
    background = SpeechData(
        language="en", text="background speech", speaker_id="B", start_time=0.2, end_time=0.4
    )
    events = [
        SpeechEvent(type=SpeechEventType.START_OF_SPEECH),
        SpeechEvent(type=SpeechEventType.FINAL_TRANSCRIPT, alternatives=[primary]),
        SpeechEvent(type=SpeechEventType.FINAL_TRANSCRIPT, alternatives=[background]),
        SpeechEvent(
            type=SpeechEventType.END_OF_SPEECH,
            alternatives=[background] if timed_endpoint else [],
        ),
    ]

    class _TurnStream(RecognizeStream):
        async def _run(self) -> None:
            async for _ in self._input_ch:
                pass
            for event in events:
                self._event_ch.send_nowait(event)

    class _TurnSTT(_RecordingSTT):
        def stream(self, *, language=NOT_GIVEN, conn_options=_CONN):
            return _TurnStream(stt=self, conn_options=conn_options)

    adapter = MultiSpeakerAdapter(
        stt=_TurnSTT(),
        suppress_background_speaker=True,
        primary_detection_options=PrimarySpeakerDetectionOptions(min_rms_samples=1),
    )
    stream = adapter.stream(conn_options=_CONN)
    recognition = _make_recognition(vad=None, input_started_at=100.0, mode="stt")
    recognition._eou_wait_not_committed = 0
    try:
        for amplitude in [3000, 3000, 50, 50]:
            stream.push_frame(
                rtc.AudioFrame(
                    data=amplitude.to_bytes(2, "little", signed=True) * 1600,
                    sample_rate=16000,
                    num_channels=1,
                    samples_per_channel=1600,
                )
            )
        stream.end_input()
        forwarded = [event async for event in stream]
        finals = [
            e.alternatives[0].text for e in forwarded if e.type == SpeechEventType.FINAL_TRANSCRIPT
        ]
        assert finals == ["primary speech", ""]

        for event in forwarded:
            await recognition._on_stt_event(event)

        assert recognition._audio_transcript == "primary speech"
        assert recognition._user_turn_committed
        assert not recognition._speaking
        recognition._run_eou_detection.assert_called_once()
    finally:
        await stream.aclose()
        await adapter.aclose()


@pytest.mark.no_concurrent
@pytest.mark.parametrize("declared_offset", [None, 7.0])
async def test_output_timeline_preserves_speaker_detection_and_shared_endpoints(
    monkeypatch: pytest.MonkeyPatch, declared_offset: float | None
) -> None:
    now = 1000.0
    monkeypatch.setattr(time, "time", lambda: now)
    inner = FakeSTT()
    inner.capabilities.diarization = True
    adapter = MultiSpeakerAdapter(stt=inner)
    stream = adapter.stream()
    if declared_offset is not None:
        stream.start_time_offset = declared_offset
    wrapped = await asyncio.wait_for(inner.stream_ch.recv(), 1.0)

    try:
        for turn, speaker in enumerate(("A", "B")):
            # A new connection restarts provider time; caller audio stays contiguous.
            wrapped._input_ch.restart_provider_clock()
            now = 1021.0 + turn
            volume = 1000 if turn == 0 else 100
            stream.push_frame(
                rtc.AudioFrame(
                    data=volume.to_bytes(2, "little", signed=True) * 16000,
                    sample_rate=16000,
                    num_channels=1,
                    samples_per_channel=16000,
                )
            )
            async with asyncio.timeout(1.0):
                while wrapped._input_ch._first_frame_at != 1020.0 + turn:
                    await asyncio.sleep(0)

            word = TimedString(
                "hello",
                start_time=float(turn),
                end_time=turn + 0.6,
                start_time_offset=wrapped.start_time_offset,
                confidence=0.9,
                speaker_id=speaker,
            )
            data = SpeechData(
                language="en",
                text="hello",
                speaker_id=speaker,
                start_time=float(turn),
                end_time=turn + 0.6,
                words=[word, TimedString("untimed")],
            )
            offset = 20.0 + declared_offset if declared_offset is not None else 0.0
            for event_type in (SpeechEventType.FINAL_TRANSCRIPT, SpeechEventType.END_OF_SPEECH):
                wrapped._event_ch.send_nowait(
                    SpeechEvent(
                        type=event_type,
                        alternatives=[data, SpeechData(language="en", text="")],
                        speech_start_time=1020.0 + turn,
                        speech_end_time=1020.6 + turn,
                    )
                )
                event = await asyncio.wait_for(stream.__anext__(), 1.0)
                output = event.alternatives[0]
                assert output.start_time == pytest.approx(turn + offset)
                assert output.end_time == pytest.approx(turn + 0.6 + offset)
                assert output.is_primary_speaker == (speaker == "A")
                assert event.speech_start_time == 1020.0 + turn
                assert event.speech_end_time == 1020.6 + turn
                assert event.alternatives[1].start_time == event.alternatives[1].end_time == 0.0
                assert output.words is not None
                assert output.words[0].start_time == pytest.approx(turn + offset)
                assert output.words[0].end_time == pytest.approx(turn + 0.6 + offset)
                assert output.words[0].start_time_offset == pytest.approx(turn + offset)
                assert output.words[0].confidence == 0.9
                assert output.words[0].speaker_id == speaker
                assert output.words[1].start_time is NOT_GIVEN
                assert output.words[1].end_time is NOT_GIVEN
                assert output.words[1].start_time_offset is NOT_GIVEN
                assert data.end_time == word.end_time == turn + 0.6
    finally:
        await stream.aclose()
        await adapter.aclose()


def test_keyterms_reach_the_wrapped_stt() -> None:
    adapter, wrapped = _adapter()
    # the adapter advertises keyterms=True (inherited), so the base warn-and-skip never runs:
    # a dropped push here is silent
    assert adapter.capabilities.keyterms

    adapter._update_session_keyterms(["LiveKit", "WebRTC"])
    assert wrapped.pushed_keyterms == [["LiveKit", "WebRTC"]]


async def test_keyterm_detector_reaches_the_wrapped_stt() -> None:
    """The real framework path: AgentActivity binds the detector to the session's STT."""
    adapter, wrapped = _adapter()
    detector = KeytermDetector(static_keyterms=["Acme"])

    detector.start(_FakeSession(), stt=adapter)  # type: ignore[arg-type]
    assert wrapped.pushed_keyterms == [["Acme"]]

    detector.set_static_keyterms(["Acme", "Cartesia"])  # mid-call update
    assert wrapped.pushed_keyterms[-1] == ["Acme", "Cartesia"]

    await detector.aclose()


def test_conversation_items_reach_the_wrapped_stt() -> None:
    adapter, wrapped = _adapter()
    assert adapter.capabilities.chat_context

    chat_ctx = ChatContext.empty()
    item = chat_ctx.add_message(role="assistant", content="your room is booked")
    adapter._push_conversation_item(ConversationItemAddedEvent(item=item))

    assert [i.text_content for i in wrapped.chat_items] == ["your room is booked"]


def test_prewarm_reaches_the_wrapped_stt() -> None:
    adapter, wrapped = _adapter()
    adapter.prewarm()
    assert wrapped.prewarmed


def test_model_and_provider_come_from_the_wrapped_stt() -> None:
    adapter, wrapped = _adapter()
    # "unknown" is the STT base default; reporting it would mislabel telemetry
    assert (adapter.model, adapter.provider) == ("recording-model-v1", "recording-provider")


async def test_metrics_are_forwarded_and_detached_on_aclose() -> None:
    adapter, wrapped = _adapter()
    received: list[STTMetrics] = []
    adapter.on("metrics_collected", received.append)

    metrics = _metrics(wrapped.label)
    wrapped.emit("metrics_collected", metrics)
    assert received == [metrics]

    await adapter.aclose()  # detaches, so a later emit is dropped
    wrapped.emit("metrics_collected", metrics)
    assert received == [metrics]


async def test_recognize_reports_usage_once() -> None:
    """Re-emitting the wrapped STT's metrics must not add a second measurement."""
    adapter, wrapped = _adapter()
    received: list[STTMetrics] = []
    adapter.on("metrics_collected", received.append)

    await adapter.recognize([_silence()], conn_options=_CONN)

    assert len(received) == 1, f"one recognition, {len(received)} metrics events"
    # the wrapped STT's own measurement is the accurate one: it carries its label, and its
    # model/provider rather than the adapter's
    assert received[0].label == wrapped.label


class _AlwaysFailingRecordingSTT(_RecordingSTT):
    def __init__(self) -> None:
        super().__init__()
        self.attempts = 0

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = _CONN,
    ) -> SpeechEvent:
        self.attempts += 1
        raise APIConnectionError("boom")


async def test_recognize_does_not_multiply_retries() -> None:
    wrapped = _AlwaysFailingRecordingSTT()
    adapter = MultiSpeakerAdapter(stt=wrapped)
    errors: list[Any] = []
    adapter.on("error", errors.append)

    with pytest.raises(APIConnectionError) as exc_info:
        await adapter.recognize(
            [_silence()], conn_options=APIConnectOptions(max_retry=2, retry_interval=0.0)
        )

    assert "failed to recognize speech after 3 attempts" in str(exc_info.value)
    # max_retry + 1 attempts, not (max_retry + 1) ** 2
    assert wrapped.attempts == 3
    assert [e.recoverable for e in errors] == [True, True, False]


async def test_stream_reports_usage_once() -> None:
    adapter, wrapped = _adapter()
    received: list[STTMetrics] = []
    adapter.on("metrics_collected", received.append)

    stream = adapter.stream(conn_options=_CONN)
    stream.push_frame(_silence())
    stream.end_input()
    async for _ in stream:
        pass
    await stream.aclose()

    assert len(received) == 1, f"one usage report, {len(received)} metrics events"
    assert received[0].label == wrapped.label
    assert received[0].audio_duration == 1.0


async def test_successful_transcript_forgives_earlier_hiccups() -> None:
    """Suppressing the adapter's own metrics must not drop the retry-count reset.

    ``RecognizeStream._main_task`` gives up once ``_num_retries`` exceeds ``max_retry``, and
    the base metrics monitor resets it on every final transcript. Without that reset,
    unrelated brief failures accumulate over a long call until recognition dies for good.
    """
    inner = _HiccupSTT()
    adapter = MultiSpeakerAdapter(stt=inner)
    conn = APIConnectOptions(max_retry=3, retry_interval=0.0, timeout=5.0)
    stream = adapter.stream(conn_options=conn)

    transcripts: list[str] = []
    fatal: list[BaseException] = []

    async def _read() -> None:
        try:
            async for ev in stream:
                if ev.type == SpeechEventType.FINAL_TRANSCRIPT and ev.alternatives[0].text:
                    transcripts.append(ev.alternatives[0].text)
        except Exception as e:  # noqa: BLE001 - recorded, asserted on below
            fatal.append(e)

    task = asyncio.create_task(_read())
    stream.push_frame(_silence())
    while len(transcripts) < 5 and not fatal:
        await asyncio.sleep(0.01)

    assert not fatal, f"recognition died after {len(transcripts)} good transcripts: {fatal}"
    assert stream._num_retries == 0

    await utils.aio.cancel_and_wait(task)
    with contextlib.suppress(Exception):
        await stream.aclose()


# -- primary speaker detection --

_DETECTOR_RATE = 1000
_DETECTOR_FRAME = 100  # 100ms at 1000Hz, matches frame_size_ms below


def _speech_data(speaker_id: str | None, start_time: float, end_time: float) -> SpeechData:
    return SpeechData(
        language="en", text="hello", start_time=start_time, end_time=end_time, speaker_id=speaker_id
    )


def _detector(**kwargs: Any) -> _PrimarySpeakerDetector:
    opts = PrimarySpeakerDetectionOptions(frame_size_ms=100, min_rms_samples=1)
    return _PrimarySpeakerDetector(primary_detection_options=opts, **kwargs)


def _push_speech(
    detector: _PrimarySpeakerDetector, speaker_id: str | None, amplitude: int, start_time: float
) -> None:
    frame = rtc.AudioFrame(
        data=amplitude.to_bytes(2, "little", signed=True) * _DETECTOR_FRAME,
        sample_rate=_DETECTOR_RATE,
        num_channels=1,
        samples_per_channel=_DETECTOR_FRAME,
    )
    detector.push_audio(frame)
    detector.push_audio(frame)
    detector._update_primary_speaker(_speech_data(speaker_id, start_time, start_time + 0.2))


@pytest.mark.parametrize("speaker_id", ["A", "B"])
@pytest.mark.parametrize("suppress_background", [False, True])
def test_timed_endpoint_is_forwarded_without_formatting(
    speaker_id: str, suppress_background: bool
) -> None:
    detector = _PrimarySpeakerDetector(
        suppress_background_speaker=suppress_background,
        primary_detection_options=PrimarySpeakerDetectionOptions(min_rms_samples=1),
        primary_format="primary: {text}",
        background_format="background: {text}",
    )
    _push_speech(detector, "A", amplitude=3000, start_time=0.0)
    _push_speech(detector, "B", amplitude=50, start_time=0.2)

    final = SpeechEvent(
        type=SpeechEventType.FINAL_TRANSCRIPT,
        alternatives=[_speech_data(speaker_id, 0.2, 0.4)],
    )
    updated_final = detector.on_stt_event(final)
    if speaker_id == "B" and suppress_background:
        assert updated_final is None
    else:
        assert updated_final is final
        prefix = "primary" if speaker_id == "A" else "background"
        assert final.alternatives[0].text == f"{prefix}: hello"

    final_text = final.alternatives[0].text
    endpoint = SpeechEvent(type=SpeechEventType.END_OF_SPEECH, alternatives=final.alternatives)

    assert detector.on_stt_event(endpoint) is endpoint
    assert endpoint.alternatives[0].end_time == 0.4
    assert final.alternatives[0].text == final_text


def test_unattributed_segment_keeps_primary_speaker() -> None:
    """A segment the diarizer could not attribute does not unseat the primary speaker."""
    detector = _detector()

    _push_speech(detector, "A", amplitude=3000, start_time=0.0)
    _push_speech(detector, None, amplitude=3000, start_time=0.2)
    assert detector._primary_speaker == "A"

    # a much quieter speaker must still lose the loudness comparison
    _push_speech(detector, "B", amplitude=50, start_time=0.4)
    assert detector._primary_speaker == "A"


def test_detect_primary_disabled_keeps_primary_unset() -> None:
    detector = _detector(detect_primary_speaker=False)
    _push_speech(detector, "A", amplitude=3000, start_time=0.0)
    assert detector._primary_speaker is None
