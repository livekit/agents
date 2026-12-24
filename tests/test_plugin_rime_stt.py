"""Rime STT compatibility, audio conversion, recognition, and streaming tests."""

from __future__ import annotations

import asyncio
import io
import sys
import time
import traceback
import wave
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from livekit import rtc
from livekit.agents import (
    AgentSession,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    llm,
    stt,
    utils,
    vad,
)
from livekit.agents.stt import SpeechEventType
from livekit.agents.vad import VADEventType
from livekit.agents.voice.audio_recognition import AudioRecognition
from livekit.agents.voice.endpointing import BaseEndpointing
from livekit.plugins import rime

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]


@pytest.fixture
def sdk():
    # compatibility checks must still run without the optional sdk or python 3.11
    if sys.version_info < (3, 11):
        pytest.skip("Rime STT requires Python 3.11+")
    return pytest.importorskip("rimelabs_sdk")


@pytest.fixture
async def cleanup():
    async with AsyncExitStack() as stack:
        yield stack


async def _cancel_task(task):
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


@pytest.fixture
def collect_events(cleanup):
    def start(stream, consume=None):
        observed = []

        async def collect():
            async for event in stream:
                observed.append(event)
                if consume is not None:
                    await consume(event)

        reader = asyncio.create_task(collect())
        cleanup.push_async_callback(_cancel_task, reader)
        return observed, reader

    return start


NO_RETRY = APIConnectOptions(max_retry=0, timeout=2)


@pytest.fixture
def client(sdk, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    client.stt.transcribe = AsyncMock(
        return_value=sdk.Transcription(text="Hello.", language="en", request_id="request-123")
    )
    client.close = AsyncMock()
    monkeypatch.setattr(sdk, "Rime", MagicMock(return_value=client))
    return client


@pytest.fixture
async def recognizer(client: MagicMock) -> AsyncIterator[rime.STT]:
    async with rime.STT() as recognizer:
        yield recognizer


def _frame(
    sample_rate: int = 16000,
    channels: int = 1,
    samples: int | None = None,
    *,
    data: bytes | None = None,
) -> rtc.AudioFrame:
    if data is None:
        samples = samples if samples is not None else sample_rate // 10
        # asymmetric, loud channels detect channel selection and int16 overflow
        data = np.tile(np.arange(channels, dtype=np.int16) * 1000 + 20000, (samples, 1)).tobytes()
    else:
        samples = len(data) // (channels * 2)
    return rtc.AudioFrame(
        data=data,
        sample_rate=sample_rate,
        num_channels=channels,
        samples_per_channel=samples,
    )


class _SegmentVAD(vad.VAD):
    """Emit one utterance per flush, keeping actual frames for the adapter."""

    def __init__(self) -> None:
        super().__init__(capabilities=vad.VADCapabilities(update_interval=0.1))

    def stream(self) -> vad.VADStream:
        return _SegmentStream(self)


class _SegmentStream(vad.VADStream):
    async def _main_task(self) -> None:
        frames: list[rtc.AudioFrame] = []
        async for item in self._input_ch:
            if isinstance(item, rtc.AudioFrame):
                if not frames:
                    self._emit(VADEventType.START_OF_SPEECH, [])
                frames.append(item)
            elif frames:
                self._emit(VADEventType.END_OF_SPEECH, frames)
                frames = []

    def _emit(self, event_type: vad.VADEventType, frames: list[rtc.AudioFrame]) -> None:
        self._event_ch.send_nowait(
            vad.VADEvent(
                type=event_type,
                frames=frames,
                samples_index=0,
                timestamp=0,
                speech_duration=sum(frame.duration for frame in frames),
                silence_duration=0,
            )
        )


class DetectorStream:
    def __init__(self):
        self.events = utils.aio.Chan()
        self.closed = False

    def push_frame(self, frame):
        pass

    def flush(self):
        pass

    def end_input(self):
        self.events.close()

    async def aclose(self):
        self.closed = True

    def __aiter__(self):
        return self.events

    def send(
        self,
        kind,
        data,
        *,
        timestamp=0.0,
        speech_duration=0.0,
        silence_duration=0.0,
        inference_duration=0.0,
    ):
        """``timestamp`` counts seconds of audio pushed to this detector."""
        self.events.send_nowait(
            SimpleNamespace(
                type=kind,
                frames=[_frame(data=data)],
                timestamp=timestamp,
                silence_duration=silence_duration,
                speech_duration=speech_duration,
                inference_duration=inference_duration,
            )
        )

    def utterance(self, data=b"aa"):
        self.send(VADEventType.START_OF_SPEECH, data)
        self.send(VADEventType.END_OF_SPEECH, data)


class SDKStream:
    request_id = "test-request"

    def __init__(self, source, options, fail, sdk):
        self.sdk = sdk
        self.source = source
        self.options = options
        self.audio = []
        self.closed = False
        self.fail = fail

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        self.closed = True

    async def read_audio(self):
        async for chunk in self.source:
            self.audio.append(chunk)

    async def updates(self):
        text = ""
        async for chunk in self.source:
            self.audio.append(chunk)
            delta = "Ice" if not text else "\ncream"
            text += delta
            if (
                self.options["output_contract"]
                == self.sdk.TranscriptionOutputContract.APPEND_FRAGMENTS
            ):
                yield self.sdk.TranscriptionDelta(text=delta)
            else:
                yield self.sdk.TranscriptionPartial(text=text)
            if self.fail:
                raise self.sdk.RimeUnavailableError(
                    "private-provider-content", request_id="failed-request"
                )
        yield self.sdk.TranscriptionFinal(text=text, language="en")

    def __aiter__(self):
        return self.updates()


@pytest.fixture
async def setup(sdk, client, cleanup):
    streams, events, fail, closed = [], [], [False], []
    detector = DetectorStream()

    def stream(source, **options):
        result = SDKStream(source, options, fail[0], sdk)
        streams.append(result)
        return result

    client.stt.stream.side_effect = stream
    client.close.side_effect = lambda: closed.append(True)
    # close the owner before the cleanup fixture joins readers and their consumers
    async with rime.STT(
        vad=SimpleNamespace(stream=lambda: detector), output_contract="append_fragments"
    ) as owner:
        yield owner, detector, streams, events, fail, closed


async def receive(stream, kind):
    while True:
        event = await asyncio.wait_for(anext(stream), 2)
        if event.type == kind:
            return event


async def wait_until(predicate):
    async def poll():
        while not predicate():
            await asyncio.sleep(0)

    await asyncio.wait_for(poll(), 2)


def test_stt_requires_python_311(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "version_info", (3, 10, 0))
    with pytest.raises(ImportError, match=r"Rime STT requires Python 3\.11\+"):
        rime.STT()


@pytest.mark.parametrize("sample_rate,channels", [(16000, 1), (44100, 2)])
async def test_audio_and_result_mapping(
    recognizer: rime.STT, client: MagicMock, sample_rate: int, channels: int
) -> None:
    metrics = []
    recognizer.on("metrics_collected", metrics.append)
    frames = [_frame(sample_rate, channels), _frame(sample_rate, channels)]
    result = await recognizer.recognize(frames, conn_options=NO_RETRY)

    with wave.open(io.BytesIO(client.stt.transcribe.call_args.args[0]), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        assert wav.getnframes() == 3200
        audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        # ignore the resampler's edges; steady samples carry the mean channel amplitude
        assert np.mean(audio[200:-200]) == pytest.approx(20000 + (channels - 1) * 500, abs=2)

    assert result.type == SpeechEventType.FINAL_TRANSCRIPT
    assert result.request_id == "request-123"
    assert result.alternatives[0].text == "Hello."
    assert result.alternatives[0].language == "en"
    assert result.alternatives[0].words is None
    assert len(metrics) == 1
    assert metrics[0].request_id == "request-123"
    assert metrics[0].audio_duration == pytest.approx(0.2)
    assert metrics[0].metadata.model_provider == "Rime"
    assert metrics[0].metadata.model_name == "rime-stt"
    assert client.stt.transcribe.call_args.kwargs["context_terms"] == ()
    assert not recognizer.capabilities.streaming
    assert not recognizer.capabilities.interim_results


async def test_options_are_snapshotted_and_keyterms_merged(client: MagicMock, sdk) -> None:
    terms = ["Rime"]
    async with rime.STT(language="en-US", mode="verbatim", context_terms=terms) as recognizer:
        terms.append("not part of the configuration")
        session_terms = ["Rime", "LiveKit"]
        recognizer._update_session_keyterms(session_terms)
        session_terms.clear()
        await recognizer.recognize(_frame(), language="es", conn_options=NO_RETRY)
        assert client.stt.transcribe.call_args.kwargs == {
            "language": "es",
            "mode": sdk.TranscriptionMode.VERBATIM,
            "context_terms": ("Rime", "LiveKit"),
            "timeout": 2,
        }
        await recognizer.recognize(_frame(), conn_options=NO_RETRY)
        assert client.stt.transcribe.call_args.kwargs["language"] == "en-US"

        recognizer.update_options(language="fr", mode="written", context_terms=[])
        recognizer._update_session_keyterms([])
        await recognizer.recognize(_frame(), conn_options=NO_RETRY)
        assert client.stt.transcribe.call_args.kwargs == {
            "language": "fr",
            "mode": sdk.TranscriptionMode.WRITTEN,
            "context_terms": (),
            "timeout": 2,
        }
    client.close.assert_awaited_once()


async def test_empty_transcript_and_missing_request_id(
    recognizer: rime.STT, client: MagicMock, sdk
) -> None:
    client.stt.transcribe.return_value = sdk.Transcription(text="", language="es")
    event = await recognizer.recognize(_frame(), conn_options=NO_RETRY)
    assert event.type == SpeechEventType.FINAL_TRANSCRIPT
    assert event.request_id == ""
    assert event.alternatives[0].text == ""
    assert event.alternatives[0].language == "es"


@pytest.mark.parametrize("bad_terms", ["Rime", [123]])
def test_invalid_context_terms_are_not_coerced(client: MagicMock, bad_terms: object) -> None:
    with pytest.raises(ValueError, match="sequence of strings"):
        rime.STT(context_terms=bad_terms)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "buffer",
    [[], _frame(samples=0), [_frame(), _frame(48000)], [_frame(), _frame(channels=2)]],
)
async def test_invalid_audio_is_not_retried(
    recognizer: rime.STT, client: MagicMock, buffer: utils.AudioBuffer
) -> None:
    with pytest.raises(APIError) as caught:
        await recognizer.recognize(buffer)
    assert not caught.value.retryable
    client.stt.transcribe.assert_not_called()


@pytest.mark.parametrize(
    "sdk_error,livekit_error,retryable",
    [
        ("RimeTimeoutError", APITimeoutError, True),
        ("RimeUnavailableError", APIConnectionError, True),
        ("RimeAuthenticationError", APIStatusError, False),
        ("RimeStreamError", APIStatusError, False),
    ],
)
async def test_safe_errors_and_retry_policy(
    recognizer: rime.STT,
    client: MagicMock,
    sdk_error: str,
    livekit_error: type[APIError],
    retryable: bool,
    caplog: pytest.LogCaptureFixture,
    sdk,
) -> None:
    error_type = getattr(sdk, sdk_error)
    marker = "private-request-content"
    client.stt.transcribe.side_effect = error_type(marker, request_id="request-failed")
    with pytest.raises(livekit_error) as caught:
        await recognizer.recognize(_frame(), conn_options=NO_RETRY)
    error = caught.value
    assert error.retryable is retryable
    assert error.body == {"request_id": "request-failed"}
    assert error.__cause__ is None
    assert marker not in "".join(traceback.format_exception(error))
    assert marker not in repr(error)
    assert marker not in caplog.text

    client.stt.transcribe.reset_mock()
    client.stt.transcribe.side_effect = [
        error_type(marker),
        sdk.Transcription(text="Recovered.", language="en"),
    ]
    options = APIConnectOptions(max_retry=1, retry_interval=0, timeout=2)
    if retryable:
        event = await recognizer.recognize(_frame(), conn_options=options)
        assert event.alternatives[0].text == "Recovered."
        assert client.stt.transcribe.await_count == 2
    else:
        with pytest.raises(livekit_error):
            await recognizer.recognize(_frame(), conn_options=options)
        assert client.stt.transcribe.await_count == 1
    assert marker not in caplog.text


@pytest.mark.parametrize("finish", ["timeout", "cancel", "close"])
async def test_real_sdk_pending_request_lifecycle(
    monkeypatch: pytest.MonkeyPatch, finish: str, sdk
) -> None:
    # exercise the sdk's deadline, cancellation, and close behavior without a server
    from rimelabs_sdk.stt import _transport

    connected = asyncio.Event()
    cancelled = asyncio.Event()

    async def channel_ready() -> None:
        connected.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    channel = MagicMock()
    channel.channel_ready = channel_ready
    channel.close = AsyncMock()
    monkeypatch.setattr(_transport, "make_channel", lambda _: channel)
    monkeypatch.setenv("RIME_API_KEY", "test-only")
    async with rime.STT() as recognizer:
        task = asyncio.create_task(
            recognizer.recognize(
                _frame(),
                conn_options=APIConnectOptions(
                    max_retry=0, timeout=0.05 if finish == "timeout" else 2
                ),
            )
        )
        await asyncio.wait_for(connected.wait(), timeout=1)
        if finish == "cancel":
            task.cancel()
            expected = asyncio.CancelledError
        elif finish == "close":
            await recognizer.aclose()
            expected = APIStatusError
        else:
            expected = APITimeoutError
        with pytest.raises(expected):
            await asyncio.wait_for(task, timeout=1)
        assert cancelled.is_set()
    channel.close.assert_awaited_once()


def test_sdk_without_transcribe_has_actionable_error(client: MagicMock) -> None:
    client.stt.transcribe = None
    with pytest.raises(ImportError, match="stt.transcribe"):
        rime.STT()


async def test_livekit_stream_adapter_transcribes_each_utterance(
    recognizer: rime.STT, client: MagicMock, sdk
) -> None:
    client.stt.transcribe.side_effect = [
        sdk.Transcription(text="First.", language="en"),
        sdk.Transcription(text="Second.", language="en"),
    ]
    async with stt.StreamAdapter(stt=recognizer, vad=_SegmentVAD()) as adapter:
        async with adapter.stream(conn_options=NO_RETRY) as stream:
            stream.push_frame(_frame())
            stream.push_frame(_frame())
            stream.flush()
            stream.push_frame(_frame())
            stream.end_input()
            events = [event async for event in stream]

    assert [event.type for event in events] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.END_OF_SPEECH,
        SpeechEventType.FINAL_TRANSCRIPT,
    ] * 2
    assert [event.alternatives[0].text for event in events if event.alternatives] == [
        "First.",
        "Second.",
    ]
    assert client.stt.transcribe.await_count == 2
    lengths = []
    for call in client.stt.transcribe.call_args_list:
        with wave.open(io.BytesIO(call.args[0]), "rb") as wav:
            lengths.append(wav.getnframes())
    assert lengths == [3200, 1600]


def test_append_requires_vad_and_compatible_sdk(client, monkeypatch, sdk):
    with pytest.raises(ValueError, match="requires a vad"):
        rime.STT(output_contract="append_fragments")
    monkeypatch.delattr(sdk, "TranscriptionOutputContract", raising=False)
    with pytest.raises(ImportError, match="TranscriptionOutputContract"):
        rime.STT(vad=_SegmentVAD(), output_contract="append_fragments")


@pytest.mark.parametrize("backend", ["sdk_append", "sdk_revised"])
async def test_live_audio_prefix_deltas_and_final(setup, backend):
    owner, detector, streams, events, _, _ = setup
    owner._output_contract = "append_fragments" if backend == "sdk_append" else "revised_hypotheses"
    stream = owner.stream(conn_options=APIConnectOptions(timeout=120))
    # inference before start is already part of the start prefix
    detector.send(VADEventType.INFERENCE_DONE, b"xx")
    detector.send(VADEventType.START_OF_SPEECH, b"aabb")
    first = await receive(stream, SpeechEventType.INTERIM_TRANSCRIPT)
    assert first.alternatives[0].text == "Ice"
    assert not streams[0].closed  # text arrived while input remains open
    detector.send(VADEventType.INFERENCE_DONE, b"cc")
    second = await receive(stream, SpeechEventType.INTERIM_TRANSCRIPT)
    assert second.alternatives[0].text == "Ice\ncream"
    detector.send(VADEventType.END_OF_SPEECH, b"aabbcc")
    final = await receive(stream, SpeechEventType.FINAL_TRANSCRIPT)
    assert final.alternatives[0].text == "Ice\ncream"
    assert streams[0].audio == [b"aabb", b"cc"]  # no duplicate END buffer
    assert streams[0].closed
    assert final.request_id == "test-request"

    stream.end_input()
    assert [e.type async for e in stream] == [
        SpeechEventType.RECOGNITION_USAGE,
        SpeechEventType.END_OF_SPEECH,
    ]
    assert detector.closed


async def test_options_snapshot_and_second_utterance(setup, sdk):
    owner, detector, streams, _, _, _ = setup
    owner.update_options(context_terms=["Rime"])
    owner._update_session_keyterms(["Rime", "LiveKit"])
    stream = owner.stream()
    detector.send(VADEventType.START_OF_SPEECH, b"aa")
    await receive(stream, SpeechEventType.INTERIM_TRANSCRIPT)
    owner.update_options(mode="verbatim", language="es", context_terms=["New"])
    detector.send(VADEventType.END_OF_SPEECH, b"aa")
    await receive(stream, SpeechEventType.FINAL_TRANSCRIPT)
    detector.send(VADEventType.START_OF_SPEECH, b"bb")
    await receive(stream, SpeechEventType.INTERIM_TRANSCRIPT)
    detector.send(VADEventType.END_OF_SPEECH, b"bb")
    await receive(stream, SpeechEventType.FINAL_TRANSCRIPT)
    assert streams[0].options["mode"] == sdk.TranscriptionMode.WRITTEN
    assert streams[0].options["context_terms"] == ("Rime", "LiveKit")
    assert streams[1].options["mode"] == sdk.TranscriptionMode.VERBATIM
    assert streams[1].options["language"] == "es"
    assert streams[1].options["context_terms"] == ("New", "Rime", "LiveKit")


async def test_failure_before_vad_end_is_not_retried(setup):
    owner, detector, streams, events, fail, _ = setup
    fail[0] = True
    stream = owner.stream(conn_options=APIConnectOptions(max_retry=3))
    detector.send(VADEventType.START_OF_SPEECH, b"aa")
    observed = []
    with pytest.raises(APIStatusError) as caught:
        async for event in stream:
            observed.append(event)
    assert caught.value.request_id == "failed-request"
    assert not caught.value.retryable
    assert "private-provider-content" not in str(caught.value)
    assert not any(e.type == SpeechEventType.FINAL_TRANSCRIPT for e in observed)
    assert len(streams) == 1
    assert not any(e.get("kind") == "final" for e in events)
    assert streams[0].closed


async def test_stop_cancels_active_rpc(setup):
    owner, detector, streams, events, _, closed = setup
    stream = owner.stream()
    detector.send(VADEventType.START_OF_SPEECH, b"aa")
    await receive(stream, SpeechEventType.INTERIM_TRANSCRIPT)
    await owner.aclose()
    assert streams[0].closed and detector.closed and closed
    assert not owner._streams
    assert not any(e.get("kind") == "final" for e in events)


async def test_silence_does_not_start_rpc(setup):
    owner, detector, streams, _, _, _ = setup
    stream = owner.stream()
    detector.send(VADEventType.INFERENCE_DONE, b"aa")
    stream.end_input()
    assert [e async for e in stream] == []
    assert not streams
    await owner.aclose()


async def test_end_input_finishes_active_utterance_without_vad_end(setup):
    owner, detector, streams, _, _, _ = setup
    stream = owner.stream()
    detector.send(VADEventType.START_OF_SPEECH, b"aa")
    await receive(stream, SpeechEventType.INTERIM_TRANSCRIPT)
    stream.end_input()
    events = [event async for event in stream]
    assert [e.type for e in events] == [
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.RECOGNITION_USAGE,
        SpeechEventType.END_OF_SPEECH,
    ]
    assert events[0].alternatives[0].text == "Ice"
    assert streams[0].audio == [b"aa"]


async def test_final_deadline_starts_when_the_utterance_source_ends(
    setup, monkeypatch, collect_events
):
    owner, detector, streams, _, _, _ = setup

    async def stalled(self):
        await self.read_audio()
        await asyncio.Event().wait()
        yield  # keep this an async generator

    monkeypatch.setattr(SDKStream, "updates", stalled)
    stream = owner.stream(conn_options=APIConnectOptions(timeout=0.1, final_response_timeout=1))
    _, reader = collect_events(stream)
    detector.send(VADEventType.START_OF_SPEECH, b"aa")
    # the connect timeout does not bound active speech
    await asyncio.sleep(5)
    assert not reader.done()
    assert "timeout" not in streams[0].options
    detector.send(VADEventType.END_OF_SPEECH, b"aa")
    with pytest.raises(APITimeoutError):
        await asyncio.wait_for(reader, 2)
    assert streams[0].closed


async def test_audio_rime_does_not_take_is_bounded_and_does_not_finalize(
    setup, monkeypatch, collect_events
):
    owner, detector, streams, _, _, _ = setup

    async def stalled(self):
        await asyncio.Event().wait()
        yield  # keep this an async generator

    monkeypatch.setattr(SDKStream, "updates", stalled)
    stream = owner.stream()
    observed, reader = collect_events(stream)
    detector.send(VADEventType.START_OF_SPEECH, bytes(3200))
    for _ in range(99):  # 10 s with the start's 100 ms, none of it taken
        detector.send(VADEventType.INFERENCE_DONE, bytes(3200))
    await asyncio.sleep(1)
    assert not reader.done()
    detector.send(VADEventType.INFERENCE_DONE, b"aa")
    with pytest.raises(APIError, match="backlog"):
        await asyncio.wait_for(reader, 2)
    assert len(streams) == 1
    assert [e.type for e in observed] == [SpeechEventType.START_OF_SPEECH]
    assert detector.closed


async def test_backlog_is_bounded_in_bytes_and_does_not_finalize(setup):
    owner, detector, streams, _, _, _ = setup
    stream = owner.stream()
    detector.send(VADEventType.START_OF_SPEECH, bytes(320002))
    with pytest.raises(APIError, match="backlog"):
        await receive(stream, SpeechEventType.FINAL_TRANSCRIPT)
    assert not streams
    assert detector.closed


async def test_catch_up_burst_of_queued_input_is_recognized(setup):
    # e.g. 11 s queued while a long recognition ran, all read at once
    owner, detector, streams, _, _, _ = setup
    stream = owner.stream()
    for _ in range(110):
        stream.push_frame(_frame())
    detector.utterance()
    final = await receive(stream, SpeechEventType.FINAL_TRANSCRIPT)
    assert final.alternatives[0].text == "Ice"
    await asyncio.sleep(1)
    assert not stream._task.done()
    assert len(streams) == 1


async def test_speech_waiting_behind_a_slow_final_is_bounded(setup, monkeypatch, collect_events):
    owner, detector, streams, _, _, _ = setup

    async def held(self):
        await self.read_audio()
        await asyncio.Event().wait()
        yield  # keep this an async generator

    monkeypatch.setattr(SDKStream, "updates", held)
    stream = owner.stream()
    observed, reader = collect_events(stream)
    detector.utterance()
    await wait_until(lambda: streams and streams[0].audio)
    for _ in range(10):  # 10 s of speech waiting for the first final
        detector.utterance(bytes(32000))
    await asyncio.sleep(1)
    assert not reader.done()
    detector.utterance()
    with pytest.raises(APIError, match="backlog") as caught:
        await asyncio.wait_for(reader, 2)
    assert not caught.value.retryable
    assert len(streams) == 1
    assert streams[0].closed
    assert [e.type for e in observed] == [SpeechEventType.START_OF_SPEECH]
    assert detector.closed


async def test_waiting_utterances_drain_with_a_healthy_sdk(setup, monkeypatch, collect_events):
    # 10 s of speech arrives at once; each request answers in 0.5 s
    owner, detector, streams, _, _, _ = setup

    async def answer(self):
        await self.read_audio()
        await asyncio.sleep(0.5)
        yield self.sdk.TranscriptionFinal(text="hello", language="en")

    monkeypatch.setattr(SDKStream, "updates", answer)
    stream = owner.stream()
    observed, reader = collect_events(stream)
    for _ in range(10):
        detector.utterance(bytes(32000))
    stream.end_input()
    await asyncio.wait_for(reader, 10)
    assert len([e for e in observed if e.type == SpeechEventType.FINAL_TRANSCRIPT]) == 10
    assert len(streams) == 10


async def test_vad_error_during_speech_stops_the_request(setup, collect_events):
    owner, _, streams, _, _, _ = setup

    class FailingDetector(DetectorStream):
        def __aiter__(self):
            return self.fail_after_events()

        async def fail_after_events(self):
            async for event in self.events:
                yield event
            raise RuntimeError("vad failed")

    detector = FailingDetector()
    owner._vad = SimpleNamespace(stream=lambda: detector)
    stream = owner.stream()
    observed, reader = collect_events(stream)
    detector.send(VADEventType.START_OF_SPEECH, b"aa")
    await wait_until(lambda: streams and streams[0].audio)
    detector.events.close()  # the VAD raises after reporting speech
    with pytest.raises(RuntimeError, match="vad failed"):
        await asyncio.wait_for(reader, 2)
    assert streams[0].closed
    assert detector.closed
    assert not any(e.type == SpeechEventType.FINAL_TRANSCRIPT for e in observed)


async def test_each_queued_request_has_its_own_final_deadline(setup, monkeypatch, collect_events):
    # A flush leaves two utterances to recognize, one after the other. Each final
    # comes 6 s after its audio: the second 12 s after the flush, within its own 10 s.
    owner, detector, streams, _, _, _ = setup

    async def slow(self):
        await self.read_audio()
        await asyncio.sleep(6)
        yield self.sdk.TranscriptionFinal(text="hello", language="en")

    monkeypatch.setattr(SDKStream, "updates", slow)
    stream = owner.stream()
    observed, reader = collect_events(stream)
    detector.utterance()
    detector.utterance()
    stream.flush()
    stream.end_input()
    await asyncio.wait_for(reader, 20)
    finals = [e for e in observed if e.type == SpeechEventType.FINAL_TRANSCRIPT]
    assert [f.alternatives[0].text for f in finals] == ["hello", "hello"]
    assert len(streams) == 2


async def test_waiting_utterance_takes_the_options_its_request_starts_with(setup, monkeypatch):
    owner, detector, streams, _, _, _ = setup
    release = asyncio.Event()
    answer = SDKStream.updates

    async def held(self):
        if self is streams[0]:
            await release.wait()
        async for update in answer(self):
            yield update

    monkeypatch.setattr(SDKStream, "updates", held)
    stream = owner.stream()
    detector.utterance()
    detector.utterance()  # detected while the first request waits
    await wait_until(lambda: len(streams) == 1)
    owner.update_options(language="es")
    release.set()
    await receive(stream, SpeechEventType.FINAL_TRANSCRIPT)
    await receive(stream, SpeechEventType.FINAL_TRANSCRIPT)
    assert streams[0].options["language"] != "es"
    # read when the VAD's event reaches recognition, after the first final
    assert streams[1].options["language"] == "es"


async def test_language_override_and_silence_final(setup, monkeypatch):
    owner, detector, streams, _, _, _ = setup

    async def silence(self):
        await self.read_audio()
        yield self.sdk.TranscriptionFinal(text="", language="es")

    monkeypatch.setattr(SDKStream, "updates", silence)
    stream = owner.stream(language="es")
    detector.utterance(b"aa")
    final = await receive(stream, SpeechEventType.FINAL_TRANSCRIPT)
    assert final.alternatives[0].text == ""
    assert final.alternatives[0].language == "es"
    assert streams[0].options["language"] == "es"


async def test_revised_hypotheses_replace_previous_text(setup, monkeypatch):
    owner, detector, streams, _, _, _ = setup
    owner._output_contract = "revised_hypotheses"

    async def revised(self):
        await self.read_audio()
        yield self.sdk.TranscriptionPartial(text="I scream")
        yield self.sdk.TranscriptionPartial(text="Ice cream")
        yield self.sdk.TranscriptionFinal(text="Ice cream.", language="en")

    monkeypatch.setattr(SDKStream, "updates", revised)
    stream = owner.stream()
    detector.utterance(b"aa")
    texts = []
    while True:
        event = await asyncio.wait_for(anext(stream), 2)
        if event.alternatives:
            texts.append(event.alternatives[0].text)
        if event.type == SpeechEventType.FINAL_TRANSCRIPT:
            break
    assert texts == ["I scream", "Ice cream", "Ice cream."]


async def test_flush_restarts_vad_and_resamples_live_frames(setup, monkeypatch):
    owner, _, streams, _, _, _ = setup
    detectors = []

    class LiveDetector(DetectorStream):
        def __init__(self):
            super().__init__()
            self.started = False
            detectors.append(self)

        def push_frame(self, frame):
            assert frame.sample_rate == 16000
            kind = VADEventType.INFERENCE_DONE if self.started else VADEventType.START_OF_SPEECH
            self.started = True
            self.send(kind, bytes(frame.data))

    owner._vad = SimpleNamespace(stream=LiveDetector)
    stream = owner.stream()
    frame = _frame(48000, data=bytes(9600))
    stream.push_frame(frame)
    stream.flush()
    stream.push_frame(frame)
    stream.end_input()
    events = [event async for event in stream]
    assert len([e for e in events if e.type == SpeechEventType.FINAL_TRANSCRIPT]) == 2
    assert len(streams) == 2
    assert all(sum(map(len, s.audio)) == 3200 for s in streams)
    assert all(d.closed for d in detectors)


async def test_later_utterance_waits_for_the_previous_final(
    setup, monkeypatch, collect_events, sdk
):
    owner, detector, streams, _, _, _ = setup
    release = asyncio.Event()
    first_eof = asyncio.Event()

    async def delayed(self):
        first = self is streams[0]
        self.request_id = "first" if first else "second"
        text = ""
        async for chunk in self.source:
            self.audio.append(chunk)
            text += "a" if first else "b"
            yield self.sdk.TranscriptionDelta(text="a" if first else "b")
        if first:
            first_eof.set()
            await release.wait()
        yield self.sdk.TranscriptionFinal(text=text, language=self.options["language"])

    monkeypatch.setattr(SDKStream, "updates", delayed)
    stream = owner.stream(conn_options=APIConnectOptions(timeout=120))
    observed, reader = collect_events(stream)
    detector.send(VADEventType.START_OF_SPEECH, b"aa")
    await wait_until(lambda: streams and streams[0].audio)
    detector.send(VADEventType.END_OF_SPEECH, b"aa")
    await asyncio.wait_for(first_eof.wait(), 2)
    owner.update_options(mode="verbatim", language="es", context_terms=["Second"])
    # the second utterance is spoken while the first final is still unavailable
    detector.send(VADEventType.START_OF_SPEECH, bytes(32000))
    detector.send(VADEventType.INFERENCE_DONE, bytes(32000))
    detector.send(VADEventType.END_OF_SPEECH, bytes(64000))
    stream.end_input()
    for _ in range(5):
        await asyncio.sleep(0)
    # it waits for the first final: no second request yet
    assert len(streams) == 1
    assert [e.type for e in observed] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.INTERIM_TRANSCRIPT,
    ]
    release.set()
    await asyncio.wait_for(reader, 2)
    assert streams[1].audio == [bytes(32000), bytes(32000)]
    assert streams[1].options["language"] == "es"
    assert streams[1].options["mode"] == sdk.TranscriptionMode.VERBATIM
    assert streams[1].options["context_terms"] == ("Second",)
    finals = [e for e in observed if e.type == SpeechEventType.FINAL_TRANSCRIPT]
    assert [e.request_id for e in finals] == ["first", "second"]
    assert [e.alternatives[0].text for e in finals] == ["a", "bb"]
    assert [e.type for e in observed if e.type != SpeechEventType.INTERIM_TRANSCRIPT] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.RECOGNITION_USAGE,
        SpeechEventType.END_OF_SPEECH,
    ] * 2
    usage = [e.recognition_usage.audio_duration for e in observed if e.recognition_usage]
    assert usage == pytest.approx([1 / 16000, 2])
    assert all(s.closed for s in streams)


@pytest.mark.parametrize("failing", [True, False], ids=["error", "close"])
async def test_error_or_close_cancels_the_active_request(
    setup, monkeypatch, failing, collect_events
):
    owner, detector, streams, _, _, _ = setup
    fail_now = asyncio.Event()

    async def delayed(self):
        await self.read_audio()
        await fail_now.wait()
        raise self.sdk.RimeUnavailableError("private-provider-content", request_id="failed-request")
        yield  # keep this an async generator

    monkeypatch.setattr(SDKStream, "updates", delayed)
    stream = owner.stream()
    observed, reader = collect_events(stream)
    detector.utterance(b"aa")
    await wait_until(lambda: streams and streams[0].audio)
    detector.utterance(b"bb")  # never requested
    if failing:
        fail_now.set()
        with pytest.raises(APIStatusError):
            await asyncio.wait_for(reader, 2)
    else:
        await owner.aclose()
    assert len(streams) == 1
    assert streams[0].closed
    assert detector.closed
    assert [e.type for e in observed] == [SpeechEventType.START_OF_SPEECH]


async def test_sdk_error_leaves_newly_queued_audio_unread(setup, monkeypatch):
    owner, detector, _, _, _, _ = setup
    stream = owner.stream()

    def queue_audio():
        for _ in range(5):
            stream.push_frame(_frame())

    async def fail(self):
        await self.read_audio()
        asyncio.get_running_loop().call_soon(queue_audio)
        raise self.sdk.RimeUnavailableError("unavailable", request_id="failed-request")
        yield

    monkeypatch.setattr(SDKStream, "updates", fail)
    detector.utterance()
    with pytest.raises(APIStatusError):
        await stream._task
    assert stream._input_ch.qsize() == 5


async def test_flush_waits_for_the_final_before_reading_new_audio(
    setup, monkeypatch, collect_events
):
    owner, _, streams, _, _, _ = setup
    release = asyncio.Event()
    first_eof = asyncio.Event()

    class LiveDetector(DetectorStream):
        def push_frame(self, frame):
            self.send(VADEventType.START_OF_SPEECH, bytes(frame.data))

    owner._vad = SimpleNamespace(stream=LiveDetector)

    async def delayed(self):
        await self.read_audio()
        if self is streams[0]:
            first_eof.set()
            await release.wait()
        yield self.sdk.TranscriptionFinal(text=str(streams.index(self)), language="en")

    monkeypatch.setattr(SDKStream, "updates", delayed)
    stream = owner.stream()
    frame = _frame(data=bytes(3200))
    observed, reader = collect_events(stream)
    stream.push_frame(frame)
    stream.flush()
    await asyncio.wait_for(first_eof.wait(), 2)
    stream.push_frame(frame)
    stream.end_input()
    for _ in range(5):
        await asyncio.sleep(0)
    # the flushed segment is still finishing: the next frame and flush stay unread
    assert stream._input_ch.qsize() == 2
    assert len(streams) == 1
    release.set()
    await asyncio.wait_for(reader, 2)
    assert [
        e.alternatives[0].text for e in observed if e.type == SpeechEventType.FINAL_TRANSCRIPT
    ] == ["0", "1"]
    assert all(len(s.audio) == 1 for s in streams)


@pytest.mark.parametrize("commit_between_events", [False, True])
@pytest.mark.parametrize("contract", ["append_fragments", "revised_hypotheses"])
async def test_results_reach_audio_recognition(
    setup, monkeypatch, contract, commit_between_events, cleanup, collect_events
):
    owner, detector, streams, _, _, _ = setup
    owner._output_contract = contract

    async def updates(self):
        index = streams.index(self)
        self.request_id = str(index)
        text = "first" if index == 0 else "second"
        async for chunk in self.source:
            self.audio.append(chunk)
            if contract == "append_fragments":
                yield self.sdk.TranscriptionDelta(text=text)
            else:
                yield self.sdk.TranscriptionPartial(text=text)
        yield self.sdk.TranscriptionFinal(text=text, language="en")

    monkeypatch.setattr(SDKStream, "updates", updates)
    session = AgentSession(vad=None, turn_handling={"turn_detection": "stt"})
    hooks = MagicMock()
    hooks.retrieve_chat_ctx.return_value = llm.ChatContext()
    hooks.on_end_of_turn.return_value = True
    recognition = AudioRecognition(
        session,
        hooks=hooks,
        endpointing=BaseEndpointing(min_delay=0, max_delay=0),
        stt=owner,
        vad=None,
        interruption_detection=None,
        turn_detection="stt",
    )
    stream = owner.stream()
    cleanup.push_async_callback(recognition._aclose)

    async def consume(event):
        await recognition._on_stt_event(event)
        # both committing between events and draining queued events must be safe
        if commit_between_events and event.type == SpeechEventType.END_OF_SPEECH:
            task = recognition._end_of_turn_task
            if task is not None:
                await task

    _, reader = collect_events(stream, consume)
    for _ in range(2):
        detector.utterance(b"aa")
    stream.end_input()
    await asyncio.wait_for(reader, 2)
    if recognition._end_of_turn_task is not None:
        await asyncio.wait_for(recognition._end_of_turn_task, 2)
    turns = [call.args[0].new_transcript for call in hooks.on_end_of_turn.call_args_list]
    assert " ".join(turns) == "first second"
    assert recognition._audio_transcript == ""
    if commit_between_events:
        assert turns == ["first", "second"]
    assert [
        call.args[0].alternatives[0].text for call in hooks.on_final_transcript.call_args_list
    ] == ["first", "second"]


async def _push_live_audio(stream, seconds):
    """Push 100 ms frames, each when its capture ends; return when the audio starts.

    The first two frames go in together, so the input clock starts their run exactly
    0.2 s before they are pushed. The rest follow a fixed schedule, so a late wakeup
    (with ``--real-time``) neither moves the run nor adds up to an input gap.
    """
    frame = _frame(data=bytes(3200))
    loop = asyncio.get_running_loop()
    await asyncio.sleep(2 * frame.duration)
    stream.push_frame(frame)
    stream.push_frame(frame)
    started_at = time.time() - 2 * frame.duration
    opened_at = loop.time()
    for i in range(1, round(seconds / frame.duration) - 1):
        await asyncio.sleep(max(0.0, opened_at + i * frame.duration - loop.time()))
        stream.push_frame(frame)
    return started_at


@pytest.mark.parametrize(
    ("speech_duration", "speech_end"),
    [(0.8, 1.0), (0.5, 0.7)],
    ids=["speech-to-the-flush", "quiet-windows-before-the-flush"],
)
async def test_flush_mid_speech_ends_speech_at_the_last_speech_reported(
    setup, collect_events, speech_duration, speech_end
):
    owner, _, _, _, _, _ = setup
    detectors = []

    class SegmentDetector(DetectorStream):
        def __init__(self):
            super().__init__()
            detectors.append(self)

    owner._vad = SimpleNamespace(stream=SegmentDetector)
    stream = owner.stream()
    observed, reader = collect_events(stream)
    started_at = await _push_live_audio(stream, 1.0)
    # speech from 0.2 s; the last window, at 1.0 s, reports how much of it was speech
    detectors[0].send(VADEventType.START_OF_SPEECH, b"aa", timestamp=0.6, speech_duration=0.4)
    detectors[0].send(
        VADEventType.INFERENCE_DONE, b"aa", timestamp=1.0, speech_duration=speech_duration
    )
    stream.flush()
    await wait_until(lambda: len(detectors) == 2)
    stream.end_input()
    await asyncio.wait_for(reader, 2)

    [end] = [e for e in observed if e.type == SpeechEventType.END_OF_SPEECH]
    assert end.speech_end_time == pytest.approx(started_at + speech_end, rel=0, abs=1e-4)


async def test_speech_bounds_follow_each_segment_across_a_flush_and_an_input_gap(
    setup, monkeypatch, collect_events
):
    # Each segment has its own detector, whose timestamps count from the segment's
    # first frame. A 2 s input gap separates the segments, and the first final is
    # late. The second segment's audio is not read until then, and the first
    # segment's late events keep the first segment's times.
    owner, _, streams, _, _, _ = setup
    detectors = []

    class SegmentDetector(DetectorStream):
        def __init__(self):
            super().__init__()
            detectors.append(self)

    owner._vad = SimpleNamespace(stream=SegmentDetector)
    release = asyncio.Event()
    first_eof = asyncio.Event()

    async def delayed(self):
        await self.read_audio()
        if self is streams[0]:
            first_eof.set()
            await release.wait()
        yield self.sdk.TranscriptionFinal(text="hello", language="en")

    monkeypatch.setattr(SDKStream, "updates", delayed)
    stream = owner.stream()
    observed, reader = collect_events(stream)

    def bounds(kind, field):
        return [getattr(e, field) for e in observed if e.type == kind]

    first = await _push_live_audio(stream, 1.0)
    # detected 0.4 s into the segment, after 0.3 s of speech and a slow inference
    detectors[0].send(
        VADEventType.START_OF_SPEECH,
        b"aa",
        timestamp=0.4,
        speech_duration=0.3,
        inference_duration=0.02,
    )
    detectors[0].send(VADEventType.END_OF_SPEECH, b"aa", timestamp=1.0, silence_duration=0.5)
    await asyncio.wait_for(first_eof.wait(), 2)
    await wait_until(lambda: observed)
    assert bounds(SpeechEventType.START_OF_SPEECH, "speech_start_time") == pytest.approx(
        [first + 0.1], rel=0, abs=1e-4
    )

    await asyncio.sleep(2.0)
    stream.flush()
    second = await _push_live_audio(stream, 1.0)
    await asyncio.sleep(0.5)
    # the second segment's audio waits unread for the first segment's final
    assert stream._input_ch.qsize() == 10
    assert len(detectors) == 1
    release.set()
    await wait_until(lambda: len(detectors) == 2 and stream._input_ch.empty())
    await wait_until(lambda: observed[-1].type == SpeechEventType.END_OF_SPEECH)
    assert bounds(SpeechEventType.END_OF_SPEECH, "speech_end_time") == pytest.approx(
        [first + 0.5], rel=0, abs=1e-4
    )

    detectors[1].send(VADEventType.START_OF_SPEECH, b"bb", timestamp=0.6, speech_duration=0.4)
    detectors[1].send(VADEventType.INFERENCE_DONE, b"bb", timestamp=1.0)
    stream.end_input()  # the second utterance ends with the input, without a VAD end
    await asyncio.wait_for(reader, 2)
    assert bounds(SpeechEventType.START_OF_SPEECH, "speech_start_time") == pytest.approx(
        [first + 0.1, second + 0.2], rel=0, abs=1e-4
    )
    # no speech duration after the second start: its end is the last audio reported
    ends = bounds(SpeechEventType.END_OF_SPEECH, "speech_end_time")
    assert ends == pytest.approx([first + 0.5, second + 1.0], rel=0, abs=1e-4)
    assert bounds(SpeechEventType.FINAL_TRANSCRIPT, "speech_end_time") == ends
