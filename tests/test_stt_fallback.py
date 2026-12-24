from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from livekit import rtc
from livekit.agents import APIConnectionError, APIError, APIStatusError, utils
from livekit.agents.metrics import ModelUsageCollector, STTMetrics, STTModelUsage
from livekit.agents.stt import (
    STT,
    AvailabilityChangedEvent,
    FallbackAdapter,
    RecognizeStream,
    SpeechData,
    SpeechEvent,
    SpeechEventType,
    STTCapabilities,
)
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils.aio.channel import ChanEmpty
from livekit.agents.utils.audio import AudioBuffer, silence_frame

from .fake_stt import FakeRecognizeStream, FakeSTT
from .fake_vad import FakeVAD

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]


class FallbackAdapterTester(FallbackAdapter):
    def __init__(
        self,
        stt: list[STT],
        *,
        attempt_timeout: float = 10.0,
        max_retry_per_stt: int = 1,
        retry_interval: float = 5,
    ) -> None:
        super().__init__(
            stt,
            attempt_timeout=attempt_timeout,
            max_retry_per_stt=max_retry_per_stt,
            retry_interval=retry_interval,
        )

        self.on("stt_availability_changed", self._on_stt_availability_changed)

        self._availability_changed_ch: dict[int, utils.aio.Chan[AvailabilityChangedEvent]] = {
            id(t): utils.aio.Chan[AvailabilityChangedEvent]() for t in stt
        }

    def _on_stt_availability_changed(self, ev: AvailabilityChangedEvent) -> None:
        self._availability_changed_ch[id(ev.stt)].send_nowait(ev)

    def availability_changed_ch(
        self,
        stt: STT,
    ) -> utils.aio.ChanReceiver[AvailabilityChangedEvent]:
        return self._availability_changed_ch[id(stt)]


class _NamedSTT(FakeSTT):
    """FakeSTT with a configurable model/provider so tests can tell instances apart."""

    def __init__(self, *, model: str, provider: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._model_name = model
        self._provider_name = provider

    @property
    def model(self) -> str:
        return self._model_name

    @property
    def provider(self) -> str:
        return self._provider_name


class _NonStreamingSTT(FakeSTT):
    def __init__(self) -> None:
        super().__init__()
        self._capabilities = STTCapabilities(streaming=False, interim_results=False)
        self.close_count = 0

    async def aclose(self) -> None:
        self.close_count += 1


def _metrics_listener_count(stt: STT) -> int:
    return len(stt._events.get("metrics_collected", set()))


async def test_aclose_closes_automatically_created_stream_adapters() -> None:
    stt = _NonStreamingSTT()
    baseline = _metrics_listener_count(stt)
    fallback = FallbackAdapter([stt], vad=FakeVAD())

    assert _metrics_listener_count(stt) == baseline + 1

    await fallback.aclose()

    assert _metrics_listener_count(stt) == baseline
    assert stt.close_count == 0


async def test_reports_active_instance_model_and_provider() -> None:
    fake1 = _NamedSTT(
        model="primary-model",
        provider="primary",
        fake_exception=APIConnectionError("fake1 failed"),
        fake_timeout=0.5,
    )
    fake2 = _NamedSTT(model="fallback-model", provider="fallback", fake_transcript="hello world")

    fallback_adapter = FallbackAdapterTester([fake1, fake2])

    # before any traffic, the primary is reported
    assert fallback_adapter.metrics_metadata == {
        "model_name": "primary-model",
        "model_provider": "primary",
    }

    await fallback_adapter.recognize([])

    # the fallback served the request, so metrics must be labeled with it
    assert fallback_adapter.metrics_metadata == {
        "model_name": "fallback-model",
        "model_provider": "fallback",
    }
    # once the primary recovers (its recovery task flips it back to available) the next
    # request goes to it first, so that is what model and provider report
    fallback_adapter._status[0].available = True
    assert fallback_adapter.model == "primary-model"
    assert fallback_adapter.provider == "primary"
    fallback_adapter._status[0].available = False
    assert fallback_adapter.model == "fallback-model"

    assert not fallback_adapter.availability_changed_ch(fake1).recv_nowait().available

    # a successful recovery probe must not relabel: its result is never surfaced
    fake1.update_options(fake_exception=None, fake_transcript="probe")
    assert (
        await asyncio.wait_for(fallback_adapter.availability_changed_ch(fake1).recv(), 1.0)
    ).available, "fake1 should have recovered"

    assert fallback_adapter.metrics_metadata == {
        "model_name": "fallback-model",
        "model_provider": "fallback",
    }

    # once the recovered primary serves real traffic again, the label follows
    await fallback_adapter.recognize([])

    assert fallback_adapter.metrics_metadata == {
        "model_name": "primary-model",
        "model_provider": "primary",
    }

    await fallback_adapter.aclose()


async def test_stream_reports_active_instance_model_and_provider() -> None:
    fake1 = _NamedSTT(
        model="primary-model",
        provider="primary",
        fake_exception=APIConnectionError("fake1 failed"),
    )
    fake2 = _NamedSTT(model="fallback-model", provider="fallback", fake_transcript="hello world")

    fallback_adapter = FallbackAdapterTester([fake1, fake2])

    async with fallback_adapter.stream() as stream:
        stream.end_input()

        async for _ in stream:
            pass

    assert fallback_adapter.metrics_metadata == {
        "model_name": "fallback-model",
        "model_provider": "fallback",
    }

    await fallback_adapter.aclose()


async def test_stt_fallback() -> None:
    fake1 = FakeSTT(fake_exception=APIConnectionError("fake1 failed"))
    fake2 = FakeSTT(fake_transcript="hello world")

    fallback_adapter = FallbackAdapterTester([fake1, fake2])
    ev = await fallback_adapter.recognize([])
    assert ev.alternatives[0].text == "hello world"

    assert fake1.recognize_ch.recv_nowait()
    assert fake2.recognize_ch.recv_nowait()

    assert not fallback_adapter.availability_changed_ch(fake1).recv_nowait().available

    fake2.update_options(fake_exception=APIConnectionError("fake2 failed"))

    with pytest.raises(APIConnectionError):
        await fallback_adapter.recognize([])

    assert not fallback_adapter.availability_changed_ch(fake2).recv_nowait().available

    await fallback_adapter.aclose()

    # stream
    fake1 = FakeSTT(fake_exception=APIConnectionError("fake1 failed"))
    fake2 = FakeSTT(fake_transcript="hello world")

    fallback_adapter = FallbackAdapterTester([fake1, fake2])

    async with fallback_adapter.stream() as stream:
        stream.end_input()

        last_alt = ""

        async for ev in stream:
            last_alt = ev.alternatives[0].text

        assert last_alt == "hello world"

    await fallback_adapter.aclose()


@pytest.mark.parametrize("set_late", [False, True])
async def test_stt_stream_fallback_propagates_start_time_offset(set_late: bool) -> None:
    # A mid-stream fallback must anchor each leg's timestamps to the original input
    # timeline by seeding start_time_offset; otherwise a leg created after the switch
    # emits timestamps relative to the switch moment, placing post-switch transcripts
    # far in the past for consumers that anchor them to the input start.
    fake1 = FakeSTT(fake_exception=APIConnectionError("fake1 failed"))
    fake2 = FakeSTT(fake_transcript="hello world")

    fallback_adapter = FallbackAdapterTester([fake1, fake2])

    stream = fallback_adapter.stream()
    if set_late:
        # the first leg is created before the caller sets the offset
        await asyncio.sleep(0.1)
    # simulate that audio input started 30s before this stream was created
    set_at = time.time()
    stream.start_time_offset = 30.0
    frame = utils.audio.silence_frame(0.02, 16000)

    async with stream:
        # the first leg reads its first frame 5s after creation and anchors on it;
        # fake1 fails once the input ends, and the second leg picks up the timeline there
        await asyncio.sleep(5.0)
        pushed_at = time.time()
        stream.push_frame(frame)
        stream.end_input()
        async for _ in stream:
            pass
        switched_at = time.time()

    leg1 = fake1.stream_ch.recv_nowait()
    leg2 = fake2.stream_ch.recv_nowait()
    assert leg1.start_time_offset == pytest.approx(30.0 + pushed_at - frame.duration - set_at)
    assert leg2.start_time_offset == pytest.approx(30.0 + switched_at - set_at, abs=0.05)

    await fallback_adapter.aclose()


async def test_stt_stream_fallback() -> None:
    fake1 = FakeSTT(fake_exception=APIConnectionError("fake1 failed"))
    fake2 = FakeSTT(fake_transcript="hello world")

    fallback_adapter = FallbackAdapterTester([fake1, fake2])

    async with fallback_adapter.stream() as stream:
        stream.end_input()

        async for _ in stream:
            pass

        assert fake1.stream_ch.recv_nowait()
        assert fake2.stream_ch.recv_nowait()

    assert not fallback_adapter.availability_changed_ch(fake1).recv_nowait().available

    await fallback_adapter.aclose()


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize(
    "error",
    [
        APIStatusError("request rejected", status_code=401),
        APIError("audio cannot be replayed", retryable=False),
        APIConnectionError("connection lost after audio was sent", retryable=False),
    ],
    ids=["http", "provider_message", "connection"],
)
async def test_non_retryable_error_allows_background_recovery(streamed, error):
    primary = FakeSTT(fake_exception=error)
    backup = FakeSTT(fake_transcript="backup")
    adapter = FallbackAdapterTester([primary, backup], max_retry_per_stt=3, retry_interval=0)

    @adapter.on("stt_availability_changed")
    def restore_primary(event):
        if event.stt is primary and not event.available:
            primary.update_options(fake_exception=None, fake_transcript="primary")

    availability = adapter.availability_changed_ch(primary)
    try:
        if streamed:
            async with adapter.stream() as stream:
                failed_stream = await primary.stream_ch.recv()
                # Fail the provider connection while the public stream remains open.
                failed_stream.end_input()
                event = await asyncio.wait_for(stream.__anext__(), 1)
                assert event.alternatives[0].text == "backup"
                assert not (await availability.recv()).available
                assert (await asyncio.wait_for(availability.recv(), 1)).available
                assert failed_stream.attempt == 1
                primary.stream_ch.recv_nowait()  # the recovery probe
                with pytest.raises(ChanEmpty):
                    primary.stream_ch.recv_nowait()
                stream.end_input()
                assert [event async for event in stream] == []
        else:
            event = await adapter.recognize([])
            assert event.alternatives[0].text == "backup"
            assert not (await availability.recv()).available
            assert (await asyncio.wait_for(availability.recv(), 1)).available
            primary.recognize_ch.recv_nowait()  # the failed request
            primary.recognize_ch.recv_nowait()  # the recovery probe
            with pytest.raises(ChanEmpty):
                primary.recognize_ch.recv_nowait()
            assert (await adapter.recognize([])).alternatives[0].text == "primary"
    finally:
        await adapter.aclose()


async def test_stt_recover() -> None:
    fake1 = FakeSTT(fake_exception=APIConnectionError("fake1 failed"))
    fake2 = FakeSTT(fake_exception=APIConnectionError("fake2 failed"), fake_timeout=0.5)

    fallback_adapter = FallbackAdapterTester([fake1, fake2])

    with pytest.raises(APIConnectionError):
        await fallback_adapter.recognize([])

    fake2.update_options(fake_exception=None, fake_transcript="hello world")

    assert not fallback_adapter.availability_changed_ch(fake1).recv_nowait().available
    assert not fallback_adapter.availability_changed_ch(fake2).recv_nowait().available

    assert (
        await asyncio.wait_for(fallback_adapter.availability_changed_ch(fake2).recv(), 1.0)
    ).available, "fake2 should have recovered"

    await fallback_adapter.recognize([])

    assert fake1.recognize_ch.recv_nowait()
    assert fake2.recognize_ch.recv_nowait()

    with pytest.raises(ChanEmpty):
        fallback_adapter.availability_changed_ch(fake1).recv_nowait()

    with pytest.raises(ChanEmpty):
        fallback_adapter.availability_changed_ch(fake2).recv_nowait()

    await fallback_adapter.aclose()


class _ImmediateFailStream(RecognizeStream):
    """Stream whose _run raises APIConnectionError immediately, triggering fallback."""

    async def _run(self) -> None:
        raise APIConnectionError("immediate fail")


@pytest.mark.parametrize("max_retry", [0, 1, 3])
async def test_slow_stream_failures_exhaust_budget_before_fallback(max_retry: int) -> None:
    class FailingStream(FakeRecognizeStream):
        async def _run(self) -> None:
            await asyncio.sleep(6.0)
            raise APIConnectionError("liveness timeout")

    class FailingSTT(FakeSTT):
        def stream(self, *, language=None, conn_options=DEFAULT_API_CONNECT_OPTIONS):
            return FailingStream(stt=self, conn_options=conn_options)

    primary = FailingSTT()
    backup = FakeSTT(fake_transcript="backup")
    errors: list[bool] = []
    primary.on("error", lambda event: errors.append(event.recoverable))
    fallback = FallbackAdapter(
        [primary, backup],
        # Each failure takes longer than the connect timeout. This must not reset retries.
        attempt_timeout=3.0,
        max_retry_per_stt=max_retry,
        retry_interval=0.0,
    )
    try:
        async with fallback.stream() as stream:

            async def first_transcript() -> str:
                async for event in stream:
                    if event.alternatives:
                        return event.alternatives[0].text
                raise AssertionError("no fallback transcript")

            assert await asyncio.wait_for(first_transcript(), 30.0) == "backup"
            assert errors == [True] * max_retry + [False]
    finally:
        await fallback.aclose()


async def test_provider_progress_resets_fallback_budget_without_transcripts() -> None:
    class ProgressStream(FakeRecognizeStream):
        async def _run(self) -> None:
            self._mark_provider_progress()

    class ProgressSTT(FakeSTT):
        def stream(self, *, language=None, conn_options=DEFAULT_API_CONNECT_OPTIONS):
            return ProgressStream(stt=self, conn_options=conn_options)

    fallback = FallbackAdapter([ProgressSTT()])
    stream = fallback.stream(conn_options=APIConnectOptions(max_retry=3))
    stream._num_retries = 2
    try:
        await stream._task
        assert stream._num_retries == 0
    finally:
        await stream.aclose()
        await fallback.aclose()


class _BrokenPushStream(RecognizeStream):
    """Stream that raises RuntimeError on push_frame/flush (simulates a closed/broken
    recovering stream). _run blocks forever so it stays in _recovering_streams."""

    def push_frame(self, frame: rtc.AudioFrame) -> None:
        raise RuntimeError("broken recovering stream")

    def flush(self) -> None:
        raise RuntimeError("broken recovering stream")

    async def _run(self) -> None:
        await asyncio.Future()  # block forever


class _RecoveringFailSTT(STT):
    """First stream() call returns _ImmediateFailStream (triggers fallback).
    Subsequent calls return _BrokenPushStream (simulates broken recovery stream)."""

    def __init__(self) -> None:
        super().__init__(capabilities=STTCapabilities(streaming=True, interim_results=False))
        self._call_count = 0

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: str | None,
        conn_options: APIConnectOptions,
    ) -> SpeechEvent:
        raise APIConnectionError("not implemented")

    def stream(
        self,
        *,
        language: str | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> RecognizeStream:
        self._call_count += 1
        if self._call_count == 1:
            return _ImmediateFailStream(stt=self, conn_options=conn_options)
        return _BrokenPushStream(stt=self, conn_options=conn_options)


async def test_stt_stream_recovery_failure_doesnt_block_main() -> None:
    """Regression test: RuntimeError from a broken recovering stream must not
    prevent audio data from being forwarded to the main (fallback) stream.

    With the old code, a single try/except around both recovering and main stream
    forwarding meant a RuntimeError from a recovering stream's push_frame() would
    skip the main stream's push_frame(), starving it of audio data.
    """
    fallback = FallbackAdapterTester(
        [_RecoveringFailSTT(), FakeSTT(fake_transcript="hello world", fake_require_audio=True)],
        max_retry_per_stt=0,
    )

    audio_frame = rtc.AudioFrame(
        data=b"\x00\x00" * 480,
        sample_rate=48000,
        num_channels=1,
        samples_per_channel=480,
    )

    async with fallback.stream() as stream:
        # push audio after a brief delay so the fallback adapter has time to
        # fail over from the first STT to the second STT
        async def _push_delayed() -> None:
            await asyncio.sleep(0.2)
            stream.push_frame(audio_frame)
            stream.end_input()

        push_task = asyncio.create_task(_push_delayed())

        events: list[SpeechEvent] = []
        async for ev in stream:
            events.append(ev)

        await push_task

    assert len(events) == 1, f"expected 1 event, got {len(events)}"
    assert events[0].alternatives[0].text == "hello world"

    await fallback.aclose()


async def test_fallback_stream_closes_recovering_streams_on_return() -> None:
    """Normal return from _run() must cancel forward_input_task and close recovery probes."""
    fallback = FallbackAdapterTester(
        [_RecoveringFailSTT(), FakeSTT(fake_transcript="hello world")],
        max_retry_per_stt=0,
    )
    try:
        async with fallback.stream() as stream:
            stream.end_input()
            async for _ in stream:
                pass
            recovering = list(stream._recovering_streams)
            assert all(s._task.done() for s in recovering)
    finally:
        await fallback.aclose()


async def test_fallback_stream_closes_recovering_probe_once_during_shutdown() -> None:
    """Closing the fallback stream while a recovery probe is already in cleanup
    must await the in-flight close instead of cancelling the producer a second time."""
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleanup_completed = 0
    cleanup_cancellations = 0

    class _SlowCloseProbeStream(RecognizeStream):
        async def _run(self) -> None:
            try:
                self._event_ch.send_nowait(
                    SpeechEvent(
                        type=SpeechEventType.FINAL_TRANSCRIPT,
                        alternatives=[SpeechData(text="recovered", language="en")],
                    )
                )
                await asyncio.Event().wait()
            finally:
                nonlocal cleanup_completed, cleanup_cancellations
                cleanup_started.set()
                try:
                    await release_cleanup.wait()
                except asyncio.CancelledError:
                    cleanup_cancellations += 1
                    raise
                cleanup_completed += 1

    class _SlowCloseProbeSTT(STT):
        def __init__(self) -> None:
            super().__init__(capabilities=STTCapabilities(streaming=True, interim_results=True))

        async def _recognize_impl(
            self,
            buffer,
            *,
            language=None,
            conn_options=DEFAULT_API_CONNECT_OPTIONS,
        ):
            raise NotImplementedError

        def stream(self, *, language=None, conn_options=DEFAULT_API_CONNECT_OPTIONS):
            return _SlowCloseProbeStream(stt=self, conn_options=conn_options)

    primary = _SlowCloseProbeSTT()
    fallback = FallbackAdapterTester(
        [primary, FakeSTT(fake_transcript="hello world")],
        max_retry_per_stt=0,
    )
    fallback._status[0].available = False
    try:
        async with fallback.stream() as stream:
            # Wait until _recover_stt_task receives the final transcript and
            # enters the probe producer's finally cleanup.
            await asyncio.wait_for(cleanup_started.wait(), timeout=2.0)
            assert len(stream._recovering_streams) == 1
            stream.end_input()

            # Start closing the fallback stream while probe cleanup is paused.
            async def _drain() -> None:
                async for _ in stream:
                    pass

            drain_task = asyncio.create_task(_drain())
            await asyncio.sleep(0.05)
            release_cleanup.set()
            await asyncio.wait_for(drain_task, timeout=2.0)
            recovery_task = fallback._status[0].recovering_stream_task
            assert recovery_task is not None
            await asyncio.wait_for(recovery_task, timeout=2.0)

        assert cleanup_cancellations == 0
        assert cleanup_completed == 1
    finally:
        await fallback.aclose()


@pytest.mark.parametrize("supports_flush", [(True, True), (True, False), (False, True)])
async def test_manual_flush_requires_support_from_every_fallback(supports_flush) -> None:
    instances = [FakeSTT(), FakeSTT()]
    for instance, supported in zip(instances, supports_flush, strict=True):
        instance.capabilities.manual_flush = supported
    adapter = FallbackAdapter(instances)
    try:
        assert adapter.capabilities.manual_flush is all(supports_flush)
        instances[0].capabilities.manual_flush = False
        assert adapter.capabilities.manual_flush is False
        for instance in instances:
            instance.capabilities.manual_flush = True
        assert adapter.capabilities.manual_flush is True
    finally:
        await adapter.aclose()


async def test_attempt_timeout_preserves_the_final_response_budget(monkeypatch):
    primary = FakeSTT(fake_transcript="words")
    received = []
    original_stream = primary.stream

    def stream(**kwargs):
        received.append(kwargs["conn_options"])
        return original_stream(**kwargs)

    monkeypatch.setattr(primary, "stream", stream)
    adapter = FallbackAdapter([primary], attempt_timeout=0.01)
    try:
        async with adapter.stream(
            conn_options=APIConnectOptions(final_response_timeout=3)
        ) as speech:
            speech.end_input()
            async for _ in speech:
                pass
        assert received
        assert received[0].timeout == 0.01
        assert received[0].final_response_timeout == 3
    finally:
        await adapter.aclose()
        await primary.aclose()


async def test_stream_reports_the_live_childs_manual_flush() -> None:
    class _FixedFlushStream(FakeRecognizeStream):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self._manual_flush = self._stt.capabilities.manual_flush

        @property
        def manual_flush(self) -> bool:
            return self._manual_flush

    class _FixedFlushSTT(FakeSTT):
        def stream(self, **kwargs: Any) -> FakeRecognizeStream:
            stream = _FixedFlushStream(
                stt=self, conn_options=kwargs.get("conn_options", DEFAULT_API_CONNECT_OPTIONS)
            )
            self._stream_ch.send_nowait(stream)
            return stream

    instances = [_FixedFlushSTT(), _FixedFlushSTT()]
    for instance in instances:
        instance.capabilities.manual_flush = True
    adapter = FallbackAdapter(instances)
    try:
        async with adapter.stream() as stream:
            await asyncio.wait_for(instances[0].stream_ch.recv(), timeout=1)
            # a model switch on the primary turns its capability off; the live child keeps it
            instances[0].capabilities.manual_flush = False
            assert not adapter.capabilities.manual_flush
            assert stream.manual_flush
            stream.end_input()
    finally:
        await adapter.aclose()


@pytest.mark.parametrize("primary_streams", [True, False])
async def test_prewarm_reaches_only_the_primary(primary_streams: bool) -> None:
    """A non-streaming primary is wrapped in a StreamAdapter, which must forward prewarm too."""

    class _PrewarmableSTT(FakeSTT):
        def __init__(self, *, streaming: bool) -> None:
            super().__init__()
            self._capabilities = STTCapabilities(streaming=streaming, interim_results=False)
            self.prewarm_count = 0

        def prewarm(self) -> None:
            self.prewarm_count += 1

    primary = _PrewarmableSTT(streaming=primary_streams)
    secondary = _PrewarmableSTT(streaming=True)
    fallback_adapter = FallbackAdapter([primary, secondary], vad=FakeVAD())
    try:
        fallback_adapter.prewarm()
    finally:
        await fallback_adapter.aclose()

    assert (primary.prewarm_count, secondary.prewarm_count) == (1, 0)


class _StereoStream(RecognizeStream):
    """Reads two channels and records the frames it receives."""

    def __init__(self, *, stt: STT, conn_options: APIConnectOptions) -> None:
        super().__init__(stt=stt, conn_options=conn_options, num_channels=2)
        self.frames: list[rtc.AudioFrame] = []

    async def _run(self) -> None:
        async for data in self._input_ch:
            if isinstance(data, rtc.AudioFrame):
                self.frames.append(data)


class _StereoSTT(STT):
    def __init__(self) -> None:
        super().__init__(capabilities=STTCapabilities(streaming=True, interim_results=False))
        self.streams: list[_StereoStream] = []

    async def _recognize_impl(self, buffer: AudioBuffer, *, language, conn_options) -> Any:
        raise NotImplementedError

    def stream(self, *, language=None, conn_options=DEFAULT_API_CONNECT_OPTIONS) -> _StereoStream:
        self.streams.append(_StereoStream(stt=self, conn_options=conn_options))
        return self.streams[-1]


async def test_fallback_forwards_stereo_to_a_stereo_stream() -> None:
    """The fallback stream passes stereo through, so a 2-channel child receives stereo."""
    child = _StereoSTT()
    stream = FallbackAdapter([child]).stream()
    try:
        stream.push_frame(rtc.AudioFrame(b"\x00\x00" * 1600, 16000, 2, 800))
        await asyncio.sleep(0.1)

        assert [f.num_channels for f in child.streams[0].frames] == [2]
    finally:
        await stream.aclose()


async def test_fallback_recognize_with_non_streaming_stt_reports_metrics_once_and_honors_retry_budget() -> (
    None
):
    class _CountingBatchSTT(STT):
        def __init__(self, *, error: Exception | None = None) -> None:
            super().__init__(capabilities=STTCapabilities(streaming=False, interim_results=False))
            self._error = error
            self.attempts = 0

        @property
        def model(self) -> str:
            return "whisper-1"

        @property
        def provider(self) -> str:
            return "openai"

        async def _recognize_impl(
            self,
            buffer: AudioBuffer,
            *,
            language: NotGivenOr[str] = NOT_GIVEN,
            conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        ) -> SpeechEvent:
            self.attempts += 1
            if self._error is not None:
                raise self._error
            return SpeechEvent(
                type=SpeechEventType.FINAL_TRANSCRIPT,
                request_id="req-1",
                alternatives=[SpeechData(language="en", text="hello")],
            )

    frame = silence_frame(duration=1.0, sample_rate=16_000)

    non_streaming_stt = _CountingBatchSTT()
    fallback = FallbackAdapter(
        [non_streaming_stt],
        vad=FakeVAD(),
        max_retry_per_stt=1,
        retry_interval=0.0,
    )
    received_metrics: list[STTMetrics] = []
    collector = ModelUsageCollector()
    fallback.on("metrics_collected", received_metrics.append)
    fallback.on("metrics_collected", collector.collect)
    try:
        event = await fallback.recognize(frame)
        assert event.alternatives[0].text == "hello"
        assert non_streaming_stt.attempts == 1
        assert len(received_metrics) == 1
        assert received_metrics[0].label == non_streaming_stt.label

        usage = collector.flatten()
        assert len(usage) == 1
        assert isinstance(usage[0], STTModelUsage)
        assert usage[0].audio_duration == pytest.approx(frame.duration)
    finally:
        await fallback.aclose()
        await non_streaming_stt.aclose()

    failing_batch_stt = _CountingBatchSTT(error=APIConnectionError("boom"))
    failing_fallback = FallbackAdapter(
        [failing_batch_stt],
        vad=FakeVAD(),
        max_retry_per_stt=1,
        retry_interval=0.0,
    )
    try:
        with pytest.raises(APIConnectionError):
            await failing_fallback.recognize(frame)
        assert failing_batch_stt.attempts == 2
    finally:
        await failing_fallback.aclose()
        await failing_batch_stt.aclose()
