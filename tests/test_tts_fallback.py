from __future__ import annotations

import asyncio
import contextlib
import random
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from livekit import rtc
from livekit.agents import Agent, APIConnectionError, APIConnectOptions, APIError, utils
from livekit.agents.tts import (
    TTS,
    AudioEmitter,
    AvailabilityChangedEvent,
    ChunkedStream,
    FallbackAdapter,
    StreamAdapter,
    TTSCapabilities,
    TTSError,
)
from livekit.agents.tts.tts import SynthesizedAudio, SynthesizeStream
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, USERDATA_TTS_STARTED_TIME
from livekit.agents.utils.aio.channel import ChanEmpty
from livekit.agents.voice.io import PlaybackFinishedEvent

from .fake_session import FakeActions, create_session, run_session
from .fake_tts import FakeChunkedStream, FakeSynthesizeStream, FakeTTS

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]


class FallbackAdapterTester(FallbackAdapter):
    def __init__(
        self,
        tts: list[TTS],
        *,
        max_retry_per_tts: int = 1,  # only retry once by default
        sample_rate: int | None = None,
        # no backoff: these tests expect a recovery check whenever a request finds an instance
        # unavailable and none is running
        recovery_delay: float = 0.0,
    ) -> None:
        super().__init__(
            tts,
            max_retry_per_tts=max_retry_per_tts,
            recovery_delay=recovery_delay,
            sample_rate=sample_rate,
        )

        self.on("tts_availability_changed", self._on_tts_availability_changed)

        self._availability_changed_ch: dict[int, utils.aio.Chan[AvailabilityChangedEvent]] = {
            id(t): utils.aio.Chan[AvailabilityChangedEvent]() for t in tts
        }

    def _on_tts_availability_changed(self, ev: AvailabilityChangedEvent) -> None:
        self._availability_changed_ch[id(ev.tts)].send_nowait(ev)

    def availability_changed_ch(
        self,
        tts: TTS,
    ) -> utils.aio.ChanReceiver[AvailabilityChangedEvent]:
        return self._availability_changed_ch[id(tts)]


class _NamedTTS(FakeTTS):
    """FakeTTS with a configurable model/provider so tests can tell instances apart."""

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


def _metrics_listener_count(tts_impl: TTS) -> int:
    return len(tts_impl._events.get("metrics_collected", set()))


def _set_non_streaming(tts_impl: FakeTTS) -> FakeTTS:
    tts_impl._capabilities.streaming = False
    return tts_impl


class _NotifyingTTS(FakeTTS):
    """Emits a fallback notice per request, as an inference TTS does on gateway fallback."""

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> FakeChunkedStream:
        self.emit("fallback_activated", text)
        return super().synthesize(text, conn_options=conn_options)


@pytest.mark.parametrize("sticky", [False, True])
async def test_forwards_fallback_activated_only_for_served_requests(sticky: bool) -> None:
    source = _NotifyingTTS(fake_audio_duration=1.0)
    fallback_adapter = FallbackAdapter([source], sticky=sticky)
    events: list[object] = []
    fallback_adapter.on("fallback_activated", events.append)

    async with fallback_adapter.synthesize("served") as stream:
        assert [frame async for frame in stream]
    # a recovery probe runs with no user attempt in flight
    source.emit("fallback_activated", "probe")
    await fallback_adapter.aclose()
    source.emit("fallback_activated", "after-close")

    assert events == ["served"]


class _ProbeRaceTTS(FakeTTS):
    """Fails its first request, then emits a notice from inside each later request's own task,
    as inference TTS does. The second request is the recovery probe: it emits only once the
    third (the user's retry) is serving the same instance."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.user_serving = asyncio.Event()
        self.probe_emitted = asyncio.Event()
        self._requests = 0

    async def _before_audio(self, request: int) -> None:
        if request == 2:
            await self.user_serving.wait()
            self.emit("fallback_activated", "probe")
            self.probe_emitted.set()
        else:
            self.emit("fallback_activated", "user")
            self.user_serving.set()
            await self.probe_emitted.wait()

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> FakeChunkedStream:
        self._requests += 1
        request, race = self._requests, self

        class _Chunked(FakeChunkedStream):
            async def _run(self, output_emitter: AudioEmitter) -> None:
                if request == 1:
                    raise APIConnectionError("primary down")
                await race._before_audio(request)
                await super()._run(output_emitter)

        stream = _Chunked(tts=self, input_text=text, conn_options=conn_options)
        self._synthesize_ch.send_nowait(stream)
        return stream

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> FakeSynthesizeStream:
        self._requests += 1
        request, race = self._requests, self

        class _Streamed(FakeSynthesizeStream):
            async def _run(self, output_emitter: AudioEmitter) -> None:
                if request == 1:
                    # fail after the input is read, so the adapter has text to probe with
                    async for _ in self._input_ch:
                        pass
                    raise APIConnectionError("primary down")
                await race._before_audio(request)
                await super()._run(output_emitter)

        stream = _Streamed(tts=self, conn_options=conn_options)
        self._stream_ch.send_nowait(stream)
        return stream


@pytest.mark.parametrize("streamed", [False, True])
async def test_probe_notice_through_stream_adapter_not_forwarded(streamed: bool) -> None:
    # as below, with the instance wrapped in a StreamAdapter, which re-emits its notices
    source = _ProbeRaceTTS(fake_audio_duration=0.5)
    fallback_adapter = FallbackAdapter([StreamAdapter(tts=source)], max_retry_per_tts=0)
    events: list[object] = []
    fallback_adapter.on("fallback_activated", events.append)

    async def _request() -> None:
        if streamed:
            async with fallback_adapter.stream() as stream:
                stream.push_text("hello test.")
                stream.end_input()
                async for _ in stream:
                    pass
        else:
            async with fallback_adapter.synthesize("hello test.") as chunked:
                async for _ in chunked:
                    pass

    with pytest.raises(APIConnectionError):
        await _request()
    assert await asyncio.wait_for(source.synthesize_ch.recv(), 1.0)  # the failed attempt
    assert await asyncio.wait_for(source.synthesize_ch.recv(), 1.0)  # its probe, parked

    await _request()

    assert source.probe_emitted.is_set()
    assert events == ["user"]
    await fallback_adapter.aclose()


@pytest.mark.parametrize("streamed", [False, True])
async def test_probe_notice_not_forwarded_while_user_attempt_serves(streamed: bool) -> None:
    # every instance down: the user's retry serves the instance whose probe is still running
    source = _ProbeRaceTTS(fake_audio_duration=0.5)
    fallback_adapter = FallbackAdapter([source], max_retry_per_tts=0)
    events: list[object] = []
    fallback_adapter.on("fallback_activated", events.append)
    requests = source.stream_ch if streamed else source.synthesize_ch

    async def _request() -> None:
        if streamed:
            async with fallback_adapter.stream() as stream:
                stream.push_text("hello test")
                stream.end_input()
                async for _ in stream:
                    pass
        else:
            async with fallback_adapter.synthesize("hello test") as chunked:
                async for _ in chunked:
                    pass

    with pytest.raises(APIConnectionError):
        await _request()
    assert await asyncio.wait_for(requests.recv(), 1.0)  # the failed attempt
    # its recovery check, parked; a check uses the failed request's operation
    assert await asyncio.wait_for(requests.recv(), 1.0)

    await _request()

    assert source.probe_emitted.is_set()
    assert events == ["user"]
    await fallback_adapter.aclose()


async def test_stream_adapter_forwards_fallback_activated() -> None:
    source = _NotifyingTTS(fake_audio_duration=1.0)
    adapter = StreamAdapter(tts=source)
    events: list[object] = []
    adapter.on("fallback_activated", events.append)

    async with adapter.stream() as stream:
        stream.push_text("hello test")
        stream.end_input()
        assert [frame async for frame in stream]
    await adapter.aclose()
    source.emit("fallback_activated", "after-close")

    assert len(events) == 1
    assert "after-close" not in events


async def test_streamed_fallback_through_temporary_adapter_notifies_once() -> None:
    source = _set_non_streaming(_NotifyingTTS(fake_audio_duration=1.0))
    fallback_adapter = FallbackAdapter([source])
    events: list[object] = []
    fallback_adapter.on("fallback_activated", events.append)

    try:
        async with fallback_adapter.stream() as stream:
            stream.push_text("hello test")
            stream.end_input()
            assert [frame async for frame in stream]
    finally:
        await fallback_adapter.aclose()

    assert len(events) == 1


async def test_stream_closes_temporary_adapter_after_each_request() -> None:
    non_streaming_tts = _set_non_streaming(FakeTTS(fake_audio_duration=1.0))
    fallback_adapter = FallbackAdapterTester([non_streaming_tts, FakeTTS(fake_audio_duration=1.0)])
    baseline = _metrics_listener_count(non_streaming_tts)

    try:
        for _ in range(3):
            async with fallback_adapter.stream() as stream:
                stream.push_text("hello test")
                stream.end_input()
                assert [frame async for frame in stream]

            assert _metrics_listener_count(non_streaming_tts) == baseline
    finally:
        await fallback_adapter.aclose()


async def test_stream_closes_temporary_adapter_after_failure_and_recovery() -> None:
    non_streaming_tts = _set_non_streaming(
        FakeTTS(fake_exception=APIConnectionError("primary failed"))
    )
    fallback_adapter = FallbackAdapterTester(
        [non_streaming_tts, FakeTTS(fake_audio_duration=1.0)],
        max_retry_per_tts=0,
    )
    baseline = _metrics_listener_count(non_streaming_tts)

    try:
        async with fallback_adapter.stream() as stream:
            stream.push_text("hello test")
            stream.end_input()
            assert [frame async for frame in stream]

        recovery_task = fallback_adapter._status[0].recovering_task
        assert recovery_task is not None
        await recovery_task
        assert _metrics_listener_count(non_streaming_tts) == baseline
    finally:
        await fallback_adapter.aclose()


async def test_stream_closes_temporary_adapter_after_cancellation() -> None:
    non_streaming_tts = _set_non_streaming(FakeTTS(fake_audio_duration=1.0))
    fallback_adapter = FallbackAdapterTester([non_streaming_tts, FakeTTS(fake_audio_duration=1.0)])
    baseline = _metrics_listener_count(non_streaming_tts)
    stream = fallback_adapter.stream()

    try:
        stream.push_text("hello test")
        stream.flush()
        await asyncio.wait_for(non_streaming_tts.synthesize_ch.recv(), timeout=1.0)
        await stream.aclose()
        assert _metrics_listener_count(non_streaming_tts) == baseline
    finally:
        await stream.aclose()
        await fallback_adapter.aclose()


async def test_reports_active_instance_model_and_provider() -> None:
    fake1 = _NamedTTS(
        model="primary-model",
        provider="primary",
        fake_exception=APIConnectionError("fake1 failed"),
        fake_timeout=0.5,
    )
    fake2 = _NamedTTS(model="fallback-model", provider="fallback", fake_audio_duration=5.0)

    fallback_adapter = FallbackAdapterTester([fake1, fake2])

    # before any traffic, the primary is reported
    assert fallback_adapter.metrics_metadata == {
        "model_name": "primary-model",
        "model_provider": "primary",
    }

    async with fallback_adapter.synthesize("hello test") as stream:
        async for _ in stream:
            pass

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

    # a successful recovery probe must not relabel: the caller never heard its audio
    fake1.update_options(fake_exception=None, fake_audio_duration=1.0)
    assert (
        await asyncio.wait_for(fallback_adapter.availability_changed_ch(fake1).recv(), 1.0)
    ).available, "fake1 should have recovered"

    assert fallback_adapter.metrics_metadata == {
        "model_name": "fallback-model",
        "model_provider": "fallback",
    }

    # once the recovered primary serves real traffic again, the label follows
    async with fallback_adapter.synthesize("hello again") as stream:
        async for _ in stream:
            pass

    assert fallback_adapter.metrics_metadata == {
        "model_name": "primary-model",
        "model_provider": "primary",
    }

    await fallback_adapter.aclose()


async def test_stream_reports_active_instance_model_and_provider() -> None:
    fake1 = _NamedTTS(
        model="primary-model",
        provider="primary",
        fake_exception=APIConnectionError("fake1 failed"),
    )
    fake2 = _NamedTTS(model="fallback-model", provider="fallback", fake_audio_duration=5.0)

    fallback_adapter = FallbackAdapterTester([fake1, fake2])

    async with fallback_adapter.stream() as stream:
        stream.push_text("hello test")
        stream.end_input()

        async for _ in stream:
            pass

    assert fallback_adapter.metrics_metadata == {
        "model_name": "fallback-model",
        "model_provider": "fallback",
    }

    await fallback_adapter.aclose()


async def test_tts_fallback() -> None:
    fake1 = FakeTTS(fake_exception=APIConnectionError("fake1 failed"))
    fake2 = FakeTTS(fake_audio_duration=5.0, sample_rate=48000)

    fallback_adapter = FallbackAdapterTester([fake1, fake2])

    async with fallback_adapter.synthesize("hello test") as stream:
        frames = []
        async for data in stream:
            frames.append(data.frame)

        assert fake1.synthesize_ch.recv_nowait()
        assert fake2.synthesize_ch.recv_nowait()

        assert rtc.combine_audio_frames(frames).duration == 5.01

    assert not fallback_adapter.availability_changed_ch(fake1).recv_nowait().available

    fake2.update_options(fake_audio_duration=0.0)

    with pytest.raises(APIConnectionError):
        async with fallback_adapter.synthesize("hello test") as stream:
            async for _ in stream:
                pass

    assert not fallback_adapter.availability_changed_ch(fake2).recv_nowait().available

    await fallback_adapter.aclose()


async def test_no_audio() -> None:
    fake1 = FakeTTS(fake_audio_duration=0.0)

    fallback_adapter = FallbackAdapterTester([fake1])

    with pytest.raises(APIConnectionError):
        async with fallback_adapter.synthesize("hello test chunked") as stream:
            async for _ in stream:
                pass

    # stream
    fake1.update_options(fake_audio_duration=5.0)

    async def _input_task(stream: SynthesizeStream, text: str):
        with contextlib.suppress(RuntimeError):
            stream.push_text(text)
            stream.flush()
            stream.end_input()

    async def _stream_task(text: str, audio_duration: float) -> None:
        fake1.update_options(fake_timeout=0.5, fake_audio_duration=audio_duration)

        async with fallback_adapter.stream() as stream:
            input_task = asyncio.create_task(_input_task(stream, text))

            segments = set()
            try:
                async for ev in stream:
                    segments.add(ev.segment_id)
            finally:
                await input_task

            if audio_duration > 0.0:
                assert len(segments) == 1
            else:
                assert len(segments) == 0

    await _stream_task("hello test normal", 1.0)

    with pytest.raises(APIError):
        await _stream_task("hello test no audio", 0.0)

    await fallback_adapter.aclose()


async def test_tts_stream_fallback() -> None:
    fake1 = FakeTTS(fake_exception=APIConnectionError("fake1 failed"))
    fake2 = FakeTTS(fake_audio_duration=5.0)

    fallback_adapter = FallbackAdapterTester([fake1, fake2])

    async with fallback_adapter.stream() as stream:
        stream.push_text("hello test")
        stream.end_input()

        async for _ in stream:
            pass

        assert fake1.stream_ch.recv_nowait()
        assert fake2.stream_ch.recv_nowait()

    assert not fallback_adapter.availability_changed_ch(fake1).recv_nowait().available

    await fallback_adapter.aclose()


async def test_tts_stream_ttfb_includes_failover_time() -> None:
    # the fallback adapter is measured as a single TTS node: ttfb anchors on the first
    # time a sentence was handed to any underlying TTS and is kept when falling back,
    # so time spent failing over counts towards ttfb
    fake1 = FakeTTS(fake_timeout=0.5, fake_exception=APIConnectionError("fake1 failed"))
    fake2 = FakeTTS(fake_audio_duration=5.0)

    fallback_adapter = FallbackAdapterTester([fake1, fake2])

    async with fallback_adapter.stream(
        conn_options=APIConnectOptions(timeout=10.0, max_retry=0, retry_interval=0.1)
    ) as stream:
        start = time.perf_counter()
        stream.push_text("hello test")
        stream.end_input()

        frames: list[SynthesizedAudio] = []
        async for data in stream:
            frames.append(data)

    assert frames
    started_times = {f.frame.userdata.get(USERDATA_TTS_STARTED_TIME) for f in frames}
    assert len(started_times) == 1, "all frames should carry the same started time"
    started_time = started_times.pop()
    assert started_time is not None
    # fake1 receives the sentence 0.5s in (after its fake connection delay) and fails
    # without audio after two attempts (~1.1s); the anchor must stay on fake1's first
    # attempt rather than moving to fake2's
    assert started_time == pytest.approx(start + 0.5, abs=0.1)

    await fallback_adapter.aclose()


async def test_tts_chunked_ttfb_includes_failover_time() -> None:
    # same as above for the chunked path: the ChunkedStream base stamps its creation time
    # (when the full text was submitted), which must not be overridden on failover
    fake1 = FakeTTS(fake_timeout=10.0)  # always times out
    fake2 = FakeTTS(fake_audio_duration=5.0)

    fallback_adapter = FallbackAdapterTester([fake1, fake2])

    start = time.perf_counter()
    async with fallback_adapter.synthesize(
        "hello test",
        conn_options=APIConnectOptions(timeout=0.5, max_retry=0, retry_interval=0.1),
    ) as stream:
        frames: list[SynthesizedAudio] = []
        async for data in stream:
            frames.append(data)

    assert frames
    started_times = {f.frame.userdata.get(USERDATA_TTS_STARTED_TIME) for f in frames}
    assert len(started_times) == 1, "all frames should carry the same started time"
    started_time = started_times.pop()
    assert started_time is not None
    assert started_time == pytest.approx(start, abs=0.1)

    await fallback_adapter.aclose()


async def test_tts_recover() -> None:
    fake1 = FakeTTS(fake_exception=APIConnectionError("fake1 failed"))
    fake2 = FakeTTS(fake_exception=APIConnectionError("fake2 failed"), fake_timeout=0.5)

    fallback_adapter = FallbackAdapterTester([fake1, fake2])

    with pytest.raises(APIConnectionError):
        async with fallback_adapter.synthesize("hello test") as stream:
            async for _ in stream:
                pass

        assert fake1.synthesize_ch.recv_nowait()
        assert fake2.synthesize_ch.recv_nowait()

    fake2.update_options(fake_exception=None, fake_audio_duration=5.0)

    assert not fallback_adapter.availability_changed_ch(fake1).recv_nowait().available
    assert not fallback_adapter.availability_changed_ch(fake2).recv_nowait().available

    assert (
        await asyncio.wait_for(fallback_adapter.availability_changed_ch(fake2).recv(), 1.0)
    ).available, "fake2 should have recovered"

    async with fallback_adapter.synthesize("hello test") as stream:
        async for _ in stream:
            pass

    assert fake1.synthesize_ch.recv_nowait()
    assert fake2.synthesize_ch.recv_nowait()

    with pytest.raises(ChanEmpty):
        fallback_adapter.availability_changed_ch(fake1).recv_nowait()

    with pytest.raises(ChanEmpty):
        fallback_adapter.availability_changed_ch(fake2).recv_nowait()

    await fallback_adapter.aclose()


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(("num_channels", "output_rate"), [(1, 48000), (2, 16000), (2, 48000)])
async def test_resampling_preserves_channel_content(
    streaming: bool, num_channels: int, output_rate: int
) -> None:
    input_rate = 16000
    pcm = np.tile(np.array([1000, -2000][:num_channels], dtype=np.int16), input_rate // 5)
    primary = FakeTTS(
        sample_rate=output_rate,
        num_channels=num_channels,
        fake_exception=APIConnectionError("primary unavailable"),
    )
    secondary = FakeTTS(
        sample_rate=input_rate,
        num_channels=num_channels,
        fake_audio_duration=0.2,
        fake_audio_data=pcm.tobytes(),
    )
    adapter = FallbackAdapter([primary, secondary], sample_rate=output_rate, max_retry_per_tts=0)

    async def collect_frames(tts_impl: TTS) -> list[rtc.AudioFrame]:
        if streaming:
            async with tts_impl.stream() as stream:
                stream.push_text("hello test")
                stream.end_input()
                return [event.frame async for event in stream]
        async with tts_impl.synthesize("hello test") as chunked:
            return [event.frame async for event in chunked]

    try:
        expected_frames = await collect_frames(secondary)
        if output_rate != input_rate:
            reference = rtc.AudioResampler(
                input_rate=input_rate, output_rate=output_rate, num_channels=num_channels
            )
            expected_frames = [
                resampled for frame in expected_frames for resampled in reference.push(frame)
            ] + reference.flush()
        actual_frames = await collect_frames(adapter)
        expected = np.frombuffer(
            b"".join(frame.data.tobytes() for frame in expected_frames), dtype=np.int16
        )
        actual = np.frombuffer(
            b"".join(frame.data.tobytes() for frame in actual_frames), dtype=np.int16
        )
        # Independent native resamplers can differ by two int16 quantization steps.
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2)
    finally:
        await adapter.aclose()


async def test_audio_resampled() -> None:
    fake1 = FakeTTS(sample_rate=48000, fake_exception=APIConnectionError("fake1 failed"))
    fake2 = FakeTTS(fake_audio_duration=5.0, sample_rate=16000)

    fallback_adapter = FallbackAdapterTester([fake1, fake2])

    async with fallback_adapter.synthesize("hello test") as stream:
        frames: list[SynthesizedAudio] = []
        async for data in stream:
            frames.append(data)

        assert fake1.synthesize_ch.recv_nowait()
        assert fake2.synthesize_ch.recv_nowait()

        assert not fallback_adapter.availability_changed_ch(fake1).recv_nowait().available

        assert frames[-1].is_final is True, "last frame should be final"

        combined_frame = rtc.combine_audio_frames([f.frame for f in frames])
        assert combined_frame.duration == 5.01
        assert combined_frame.sample_rate == 48000

    # the recovery check uses the failed request's operation
    assert await asyncio.wait_for(fake1.synthesize_ch.recv(), 1.0)

    async with fallback_adapter.stream() as stream:
        stream.push_text("hello test")
        stream.end_input()

        frames: list[SynthesizedAudio] = []
        async for data in stream:
            frames.append(data)

        assert fake2.stream_ch.recv_nowait()

        assert frames[-1].is_final is True, "last frame should be final"

        combined_frame = rtc.combine_audio_frames([f.frame for f in frames])
        assert combined_frame.duration == 5.01  # 5.0 + 0.01 final flag
        assert combined_frame.sample_rate == 48000

    await fallback_adapter.aclose()


async def test_timeout():
    fake1 = FakeTTS(fake_timeout=0.5, sample_rate=48000)
    fake2 = FakeTTS(fake_timeout=0.5, sample_rate=48000)

    fallback_adapter = FallbackAdapterTester([fake1, fake2])

    with pytest.raises(APIConnectionError):
        async with fallback_adapter.synthesize(
            "hello test",
            conn_options=APIConnectOptions(timeout=0.1, max_retry=0),
        ) as stream:
            async for _ in stream:
                pass

    assert fake1.synthesize_ch.recv_nowait()
    assert fake2.synthesize_ch.recv_nowait()

    assert not fallback_adapter.availability_changed_ch(fake1).recv_nowait().available
    assert not fallback_adapter.availability_changed_ch(fake2).recv_nowait().available

    # the recovery checks use the failed request's operation; let them finish
    assert await asyncio.wait_for(fake1.synthesize_ch.recv(), 1.0)
    assert await asyncio.wait_for(fake2.synthesize_ch.recv(), 1.0)
    await _wait_for_recovery(fallback_adapter)

    # stream
    with pytest.raises(APIConnectionError):
        async with fallback_adapter.stream(
            conn_options=APIConnectOptions(timeout=0.1, max_retry=0)
        ) as stream:
            stream.push_text("hello test")
            stream.end_input()

            async for _ in stream:
                pass

    assert fake1.stream_ch.recv_nowait()
    assert fake2.stream_ch.recv_nowait()

    # both are still in the outage that began with the synthesize() failures, so their checks
    # keep testing synthesize()
    assert await asyncio.wait_for(fake1.synthesize_ch.recv(), 1.0)
    assert await asyncio.wait_for(fake2.synthesize_ch.recv(), 1.0)

    await fallback_adapter.aclose()


class _GateTTS(FakeTTS):
    """FakeTTS whose recovery probe (the second `stream()`) blocks until `gate` is set.

    Blocking on an event rather than a timer keeps the probe pending for exactly as long as the
    test needs, with nothing racing it to completion.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.gate = asyncio.Event()
        self._stream_calls = 0

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> FakeSynthesizeStream:
        self._stream_calls += 1
        if self._stream_calls == 1:
            return super().stream(conn_options=conn_options)

        gate = self.gate

        class _Blocking(FakeSynthesizeStream):
            async def _run(self, output_emitter) -> None:  # type: ignore[no-untyped-def]
                await gate.wait()
                await super()._run(output_emitter)

        stream = _Blocking(tts=self, conn_options=conn_options)
        self._stream_ch.send_nowait(stream)
        return stream


async def test_one_recovery_check_per_instance_across_paths() -> None:
    """A check in flight for an instance is the only one, whichever path's request finds the
    instance unavailable next; aclose() cancels it."""
    fake1 = _GateTTS(fake_exception=APIConnectionError("fake1 failed"), fake_exception_count=99)
    fake2 = FakeTTS(fake_audio_duration=1.0)

    fallback_adapter = FallbackAdapterTester([fake1, fake2], max_retry_per_tts=0)

    # streamed request: fake1 fails, and its recovery check parks on the gate
    async with fallback_adapter.stream() as stream:
        stream.push_text("hello test")
        stream.end_input()

        async for _ in stream:
            pass

    assert not fallback_adapter.availability_changed_ch(fake1).recv_nowait().available

    assert await asyncio.wait_for(fake1.stream_ch.recv(), 1.0)  # the failing attempt
    assert await asyncio.wait_for(fake1.stream_ch.recv(), 1.0)  # the recovery check, gated
    check = fallback_adapter._status[0].recovering_task
    assert check is not None and not check.done()

    # chunked request: fake1 is skipped, and the running check is not doubled
    async with fallback_adapter.synthesize("hello test") as chunked:
        async for _ in chunked:
            pass

    with pytest.raises(ChanEmpty):
        fake1.synthesize_ch.recv_nowait()
    with pytest.raises(ChanEmpty):
        fake1.stream_ch.recv_nowait()
    assert fallback_adapter._status[0].recovering_task is check

    await fallback_adapter.aclose()
    assert check.done()

    fake1.gate.set()


async def test_tts_recover_on_streamed_path() -> None:
    # a skipped provider must still get a recovery probe, or one outage pins the fallback for good
    fake1 = FakeTTS(fake_exception=APIConnectionError("fake1 failed"))
    fake2 = FakeTTS(fake_audio_duration=1.0)

    fallback_adapter = FallbackAdapterTester([fake1, fake2])

    async def _drive() -> None:
        async with fallback_adapter.stream() as stream:
            stream.push_text("hello test")
            stream.end_input()
            async for _ in stream:
                pass

    # first request: fake1 fails and is marked unavailable
    await _drive()
    assert not fallback_adapter.availability_changed_ch(fake1).recv_nowait().available
    await _wait_for_recovery(fallback_adapter)

    fake1.update_options(fake_exception=None, fake_audio_duration=1.0)

    # second request: fake1 is skipped, and must still be probed
    await _drive()

    assert (
        await asyncio.wait_for(fallback_adapter.availability_changed_ch(fake1).recv(), 5.0)
    ).available, "fake1 should have recovered on the streamed path"

    await fallback_adapter.aclose()


async def test_no_recovery_probe_after_close() -> None:
    # aclose() cancels the recovery slots once; a stream still in flight runs
    # its finally afterwards, and a probe started there would have nothing left
    # to cancel it - a live synthesis against a provider that was just closed
    fake1 = FakeTTS(fake_exception=APIConnectionError("fake1 failed"))
    fake2 = FakeTTS(fake_audio_duration=1.0)

    fallback_adapter = FallbackAdapterTester([fake1, fake2])

    # first request: fake1 fails and is marked unavailable
    async with fallback_adapter.stream() as stream:
        stream.push_text("hello test")
        stream.end_input()
        async for _ in stream:
            pass

    assert not fallback_adapter.availability_changed_ch(fake1).recv_nowait().available

    # second request left mid-flight: _pushed_tokens is populated and fake1 has
    # been skipped, so its probe is pending when the adapter closes
    fake1.update_options(fake_timeout=30.0, fake_exception=None)
    stream = fallback_adapter.stream()
    stream.push_text("hello test")  # deliberately no end_input()

    drain = asyncio.create_task(_drain_stream(stream))
    await asyncio.sleep(0.5)

    await fallback_adapter.aclose()
    await utils.aio.cancel_and_wait(drain)
    await stream.aclose()

    for tts_status in fallback_adapter._status:
        task = tts_status.recovering_task
        assert task is None or task.done(), "a recovery probe outlived aclose()"


async def _drain_stream(stream: SynthesizeStream) -> None:
    with contextlib.suppress(Exception):
        async for _ in stream:
            pass


_SECONDS_PER_CHAR = 0.05
_REPLY_TOKENS = ["Your ", "order ", "has ", "shipped. ", "It ", "arrives ", "Monday."]
_REPLY = "".join(_REPLY_TOKENS)


class _OutageTTS(TTS):
    """Streaming TTS that refuses connections for `outage` seconds from its first connection
    attempt, failing each stream before it reads any text. Once it is back, it records the text
    each stream was given and speaks it at 50ms per character."""

    def __init__(self, *, outage: float) -> None:
        super().__init__(
            capabilities=TTSCapabilities(streaming=True), sample_rate=24000, num_channels=1
        )
        self._outage = outage
        self._down_until: float | None = None
        self.received: list[str] = []

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        raise NotImplementedError

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> SynthesizeStream:
        return _OutageStream(tts=self, conn_options=conn_options)


class _OutageStream(SynthesizeStream):
    async def _run(self, output_emitter: AudioEmitter) -> None:
        assert isinstance(self._tts, _OutageTTS)
        await asyncio.sleep(0.05)  # connecting
        now = asyncio.get_running_loop().time()
        if self._tts._down_until is None:
            self._tts._down_until = now + self._tts._outage
        if now < self._tts._down_until:
            raise APIConnectionError("connection refused")

        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=24000,
            num_channels=1,
            mime_type="audio/pcm",
            stream=True,
        )
        output_emitter.start_segment(segment_id=utils.shortuuid())
        text = ""
        async for data in self._input_ch:
            if isinstance(data, str):
                text += data
                output_emitter.push(b"\x00\x00" * int(24000 * _SECONDS_PER_CHAR * len(data)))
        output_emitter.end_segment()
        self._tts.received.append(text)


async def _speak_reply(fallback_adapter: FallbackAdapter) -> None:
    # like Agent.default.tts_node: AgentSession's default tts_conn_options (max_retry=3),
    # with the LLM tokens still arriving while the TTS is down
    async with fallback_adapter.stream(conn_options=DEFAULT_API_CONNECT_OPTIONS) as stream:

        async def _push_reply() -> None:
            for token in _REPLY_TOKENS:
                await asyncio.sleep(0.2)
                stream.push_text(token)
            stream.end_input()

        push_task = asyncio.create_task(_push_reply())
        async for _ in stream:
            pass
        await push_task


async def test_stream_retry_sends_text_once() -> None:
    # the TTS is down for 3s, longer than the adapter's retries of it (max_retry_per_tts=2,
    # ~2.2s), so the adapter's stream fails and is retried, and the TTS is back during that retry
    tts_impl = _OutageTTS(outage=3.0)
    fallback_adapter = FallbackAdapter([tts_impl])
    errors: list[TTSError] = []
    fallback_adapter.on("error", errors.append)

    await _speak_reply(fallback_adapter)
    await fallback_adapter.aclose()

    assert [e.recoverable for e in errors] == [True]  # the adapter's stream was retried once
    assert tts_impl.received == [_REPLY]


async def test_stream_retry_sends_text_once_to_secondary() -> None:
    # the primary is down for the whole call and the secondary for 3s: both fail the first
    # attempt, and the secondary serves the retry
    primary = _OutageTTS(outage=float("inf"))
    secondary = _OutageTTS(outage=3.0)
    fallback_adapter = FallbackAdapter([primary, secondary])
    errors: list[TTSError] = []
    fallback_adapter.on("error", errors.append)

    await _speak_reply(fallback_adapter)
    await fallback_adapter.aclose()

    assert [e.recoverable for e in errors] == [True]  # the adapter's stream was retried once
    assert primary.received == []
    assert secondary.received == [_REPLY]


async def test_session_speaks_reply_once_after_tts_outage() -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "Where is my order?")
    actions.add_llm(_REPLY)

    # the outage starts with the reply and outlasts the adapter's retries of the TTS, as
    # above; the session keeps its default conn_options
    fallback_adapter = FallbackAdapter([_OutageTTS(outage=3.0)])
    errors: list[TTSError] = []
    fallback_adapter.on("error", errors.append)

    session = create_session(actions)
    playback_finished_events: list[PlaybackFinishedEvent] = []
    session.output.audio.on("playback_finished", playback_finished_events.append)

    agent = Agent(instructions="You are a helpful assistant.", tts=fallback_adapter)
    await asyncio.wait_for(run_session(session, agent), timeout=60)
    await fallback_adapter.aclose()

    assert [e.recoverable for e in errors] == [True]  # the adapter's stream was retried once
    played = [ev.playback_position for ev in playback_finished_events]
    assert played == pytest.approx([len(_REPLY) * _SECONDS_PER_CHAR], abs=0.1)


# sticky routing: each scripted instance answers request n (user attempts and recovery probes
# alike, in arrival order) with responses[n]: "ok" (audio tagged with the instance), "partial"
# (some audio, then a failure) or an exception; once the script runs out it answers "ok"

_Response = str | Exception


_TAGS = {"primary": 1000, "fallback": 2000, "middle": 3000, "last": 4000}


class _ScriptedTTS(_NamedTTS):
    def __init__(self, name: str, responses: list[_Response]) -> None:
        super().__init__(model=name, provider=f"{name}-provider")
        # the sample value of this instance's audio, so a test can tell who spoke
        self.tag = _TAGS[name]
        self.responses = deque(responses)
        self.requests = 0
        # the text each request was given, user attempts and recovery probes alike
        self.texts: list[str] = []
        # set: the next request holds after its first audio until the event is set
        self.finish: asyncio.Event | None = None

    def _next_response(self) -> tuple[_Response, asyncio.Event | None]:
        self.requests += 1
        return (self.responses.popleft() if self.responses else "ok"), self.finish

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> FakeChunkedStream:
        response, finish = self._next_response()
        self.texts.append(text)
        return _ScriptedChunkedStream(
            tts=self, input_text=text, conn_options=conn_options, response=response, finish=finish
        )

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> FakeSynthesizeStream:
        response, finish = self._next_response()
        return _ScriptedSynthesizeStream(
            tts=self, conn_options=conn_options, response=response, finish=finish
        )


async def _play_script(
    tts_impl: _ScriptedTTS,
    output_emitter: AudioEmitter,
    response: _Response,
    finish: asyncio.Event | None,
) -> None:
    if isinstance(response, Exception):
        raise response
    if response == "held-failure":
        # fails without audio, once `finish` is set
        if finish is not None:
            await finish.wait()
        raise APIConnectionError(f"{tts_impl.model} failed")
    samples = np.full(tts_impl.sample_rate // 100, tts_impl.tag, dtype=np.int16).tobytes()
    for _ in range(100):  # 1 s, in 10 ms chunks
        output_emitter.push(samples)
        await asyncio.sleep(0)
    if response == "partial":
        raise APIConnectionError(f"{tts_impl.model} failed after audio")
    if finish is not None:
        await finish.wait()


class _ScriptedChunkedStream(FakeChunkedStream):
    def __init__(self, *, response: _Response, finish: asyncio.Event | None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._response = response
        self._finish = finish

    async def _run(self, output_emitter: AudioEmitter) -> None:
        assert isinstance(self._tts, _ScriptedTTS)
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=self._tts.sample_rate,
            num_channels=self._tts.num_channels,
            mime_type="audio/pcm",
        )
        await _play_script(self._tts, output_emitter, self._response, self._finish)
        output_emitter.flush()


class _ScriptedSynthesizeStream(FakeSynthesizeStream):
    def __init__(self, *, response: _Response, finish: asyncio.Event | None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._response = response
        self._finish = finish

    async def _run(self, output_emitter: AudioEmitter) -> None:
        assert isinstance(self._tts, _ScriptedTTS)
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=self._tts.sample_rate,
            num_channels=self._tts.num_channels,
            mime_type="audio/pcm",
            stream=True,
        )
        text = ""
        async for data in self._input_ch:
            if isinstance(data, str):
                text += data
        self._tts.texts.append(text)
        self._mark_started()
        output_emitter.start_segment(segment_id=utils.shortuuid())
        await _play_script(self._tts, output_emitter, self._response, self._finish)
        output_emitter.flush()


def _request(adapter: FallbackAdapter, streamed: bool) -> ChunkedStream | SynthesizeStream:
    if not streamed:
        return adapter.synthesize("hello")
    stream = adapter.stream()
    stream.push_text("hello")
    stream.end_input()
    return stream


def _served_by(frames: list[rtc.AudioFrame], *instances: _ScriptedTTS) -> str:
    tags = {
        int(v)
        for f in frames
        for v in np.unique(np.frombuffer(bytes(f.data), dtype=np.int16))
        if v != 0
    }
    served = [t.model for t in instances if t.tag in tags]
    assert len(served) == 1, f"audio from {served or 'no instance'}"
    return served[0]


async def _speak(adapter: FallbackAdapter, streamed: bool, *instances: _ScriptedTTS) -> str:
    async with _request(adapter, streamed) as stream:
        frames = [ev.frame async for ev in stream]
    return _served_by(frames, *instances)


async def _first_audio(stream: ChunkedStream | SynthesizeStream, *instances: _ScriptedTTS) -> str:
    ev = await asyncio.wait_for(anext(stream), timeout=5)
    return _served_by([ev.frame], *instances)


async def _finish_speaking(stream: ChunkedStream | SynthesizeStream) -> None:
    async for _ in stream:
        pass


async def _wait_for_recovery(adapter: FallbackAdapter) -> None:
    tasks = [status.recovering_task for status in adapter._status if status.recovering_task]
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)


def _record_availability(adapter: FallbackAdapter) -> list[tuple[str, bool]]:
    events: list[tuple[str, bool]] = []
    adapter.on(
        "tts_availability_changed",
        lambda ev: events.append((ev.tts.model, ev.available)),
    )
    return events


_streamed = pytest.mark.parametrize("streamed", [False, True], ids=["synthesize", "stream"])


@_streamed
@pytest.mark.parametrize("sticky", [None, False, True], ids=["default", "priority", "sticky"])
async def test_recovered_primary_routing(sticky: bool | None, streamed: bool) -> None:
    primary = _ScriptedTTS("primary", [APIConnectionError("down"), "ok"])
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter(
        [primary, fallback],
        max_retry_per_tts=0,
        **({"sticky": sticky} if sticky is not None else {}),
    )
    events = _record_availability(adapter)
    try:
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert adapter._status[0].available
        assert primary.requests == 2
        assert adapter.metrics_metadata == fallback.metrics_metadata

        expected = fallback if sticky else primary
        assert adapter.model == expected.model
        assert adapter.provider == expected.provider
        for _ in range(2):
            assert await _speak(adapter, streamed, primary, fallback) == expected.model
        assert primary.requests == (2 if sticky else 4)
        assert fallback.requests == (3 if sticky else 1)
        # sticky routing adds no availability events when nothing serves while unavailable
        assert events == [("primary", False), ("primary", True)]
    finally:
        await adapter.aclose()


@_streamed
@pytest.mark.parametrize("primary_recovers", [False, True])
async def test_sticky_failure_uses_remaining_priority_order(
    primary_recovers: bool, streamed: bool
) -> None:
    down = APIConnectionError("down")
    primary = _ScriptedTTS("primary", [down] + ([] if primary_recovers else [down] * 3))
    fallback = _ScriptedTTS("fallback", ["ok", down])
    last = _ScriptedTTS("last", [])
    instances = (primary, fallback, last)
    adapter = FallbackAdapter(list(instances), max_retry_per_tts=0, sticky=True)
    try:
        assert await _speak(adapter, streamed, *instances) == "fallback"
        await _wait_for_recovery(adapter)
        assert adapter._status[0].available == primary_recovers

        expected = primary if primary_recovers else last
        assert await _speak(adapter, streamed, *instances) == expected.model
        await _wait_for_recovery(adapter)
        assert fallback.requests == 3  # served, failed, recovered
        assert last.requests == (0 if primary_recovers else 1)
        assert adapter.model == expected.model
        assert adapter.provider == expected.provider
        assert adapter.metrics_metadata == expected.metrics_metadata

        assert await _speak(adapter, streamed, *instances) == expected.model
    finally:
        await adapter.aclose()


@_streamed
async def test_sticky_retries_from_primary_when_all_instances_are_unavailable(
    streamed: bool,
) -> None:
    down = APIConnectionError("down")
    primary = _ScriptedTTS("primary", [down] * 5)
    fallback = _ScriptedTTS("fallback", ["ok"] + [down] * 5)
    adapter = FallbackAdapter(
        [primary, fallback], max_retry_per_tts=0, recovery_delay=0, sticky=True
    )
    try:
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)

        with pytest.raises(APIConnectionError):
            await _speak(adapter, streamed, primary, fallback)
        await _wait_for_recovery(adapter)
        assert all(not status.available for status in adapter._status)

        primary.responses.clear()
        fallback.responses.clear()
        fallback_requests = fallback.requests
        assert adapter.model == "primary"
        assert await _speak(adapter, streamed, primary, fallback) == "primary"
        await _wait_for_recovery(adapter)
        # the fallback is not tried; it only gets a recovery probe, and recovers
        assert fallback.requests == fallback_requests + 1
        assert adapter._status[1].available
    finally:
        await adapter.aclose()


@_streamed
@pytest.mark.parametrize("sticky", [False, True])
async def test_instance_that_succeeds_after_all_failed(sticky: bool, streamed: bool) -> None:
    down = APIConnectionError("down")
    primary = _ScriptedTTS("primary", [down] * 3 + ["ok"])
    fallback = _ScriptedTTS("fallback", [down] * 2)
    adapter = FallbackAdapter(
        [primary, fallback], max_retry_per_tts=0, recovery_delay=0, sticky=sticky
    )
    events = _record_availability(adapter)
    try:
        with pytest.raises(APIConnectionError):
            await _speak(adapter, streamed, primary, fallback)
        await _wait_for_recovery(adapter)
        assert all(not status.available for status in adapter._status)

        # every instance is retried, primary first; the fallback serves
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert adapter._status[0].available
        # sticky marks the instance that served available again; the default leaves that to
        # its recovery probe, and the recovered primary takes the next request
        assert adapter._status[1].available == sticky

        expected = fallback if sticky else primary
        assert await _speak(adapter, streamed, primary, fallback) == expected.model
        assert primary.requests == (4 if sticky else 5)

        primary_events = [available for name, available in events if name == "primary"]
        fallback_events = [available for name, available in events if name == "fallback"]
        assert primary_events == [False, True]
        # the one extra event with sticky: the fallback served while marked unavailable
        assert fallback_events == ([False, True] if sticky else [False])
    finally:
        await adapter.aclose()


@pytest.mark.parametrize("newer_streamed", [False, True], ids=["newer-synthesize", "newer-stream"])
@pytest.mark.parametrize("older_streamed", [False, True], ids=["older-synthesize", "older-stream"])
@pytest.mark.parametrize("primary_recovers_first", [False, True])
async def test_sticky_success_overrides_concurrent_failed_attempt(
    primary_recovers_first: bool, older_streamed: bool, newer_streamed: bool
) -> None:
    down = APIConnectionError("down")
    primary = _ScriptedTTS("primary", [down, "ok", down, "ok"])
    fallback = _ScriptedTTS("fallback", ["ok", "ok", down, down])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0, sticky=True)
    fallback_finish = asyncio.Event()
    primary_recovery_finish = asyncio.Event()
    try:
        assert await _speak(adapter, older_streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)

        fallback.finish = fallback_finish
        async with _request(adapter, older_streamed) as older:
            assert await _first_audio(older, primary, fallback) == "fallback"
            fallback.finish = None
            primary.finish = primary_recovery_finish

            # a concurrent request fails on both instances while the older one still plays
            with pytest.raises(APIConnectionError):
                await _speak(adapter, newer_streamed, primary, fallback)

            if primary_recovers_first:
                primary_recovery_finish.set()
                await _wait_for_recovery(adapter)

            fallback_finish.set()
            await _finish_speaking(older)

        primary_recovery_finish.set()
        await _wait_for_recovery(adapter)
        assert adapter._status[1].available
        assert adapter.model == "fallback"
        assert adapter.provider == "fallback-provider"

        assert await _speak(adapter, newer_streamed, primary, fallback) == "fallback"
        # when the older request ends, the primary's check is still running or has succeeded:
        # one check per instance, whichever path the requests took
        assert primary.requests == 4
        assert fallback.requests == 5
    finally:
        fallback_finish.set()
        primary_recovery_finish.set()
        await adapter.aclose()


@_streamed
@pytest.mark.parametrize("older_finishes_first", [False, True])
async def test_sticky_older_success_preserves_newer_successful_failover(
    older_finishes_first: bool, streamed: bool
) -> None:
    down = APIConnectionError("down")
    primary = _ScriptedTTS("primary", [down, "ok", "ok"])
    fallback = _ScriptedTTS("fallback", ["ok", "ok", down, "ok"])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0, sticky=True)
    fallback_finish = asyncio.Event()
    primary_finish = asyncio.Event()
    try:
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)

        fallback.finish = fallback_finish
        async with _request(adapter, streamed) as older:
            assert await _first_audio(older, primary, fallback) == "fallback"
            fallback.finish = None
            primary.finish = primary_finish

            async with _request(adapter, streamed) as newer:
                assert await _first_audio(newer, primary, fallback) == "primary"
                await _wait_for_recovery(adapter)

                if older_finishes_first:
                    fallback_finish.set()
                    await _finish_speaking(older)

                primary_finish.set()
                await _finish_speaking(newer)

            if not older_finishes_first:
                fallback_finish.set()
                await _finish_speaking(older)

        await _wait_for_recovery(adapter)
        assert adapter.model == "primary"
        assert await _speak(adapter, streamed, primary, fallback) == "primary"
        assert primary.requests == 4
        # the newer request's failure on the fallback starts a check, except on the stream
        # path when the older request has already restored the fallback by the time the newer
        # one ends and starts its checks: no check for an instance that is available again
        assert fallback.requests == (3 if streamed and older_finishes_first else 4)
    finally:
        fallback_finish.set()
        primary_finish.set()
        await adapter.aclose()


@_streamed
@pytest.mark.parametrize("newer_recovers", [False, True])
async def test_sticky_older_success_replaces_failed_newer_selection(
    newer_recovers: bool, streamed: bool
) -> None:
    down = APIConnectionError("down")
    primary = _ScriptedTTS("primary", [down] * 3 + ["ok"])
    middle = _ScriptedTTS("middle", ["ok", "ok"] + [down] * 3)
    last = _ScriptedTTS("last", ["ok", down, "ok" if newer_recovers else down])
    instances = (primary, middle, last)
    adapter = FallbackAdapter(list(instances), max_retry_per_tts=0, recovery_delay=0, sticky=True)
    finish = asyncio.Event()
    try:
        assert await _speak(adapter, streamed, *instances) == "middle"
        await _wait_for_recovery(adapter)

        middle.finish = finish
        async with _request(adapter, streamed) as older:
            assert await _first_audio(older, *instances) == "middle"
            middle.finish = None

            assert await _speak(adapter, streamed, *instances) == "last"
            await _wait_for_recovery(adapter)

            with pytest.raises(APIConnectionError):
                await _speak(adapter, streamed, *instances)
            await _wait_for_recovery(adapter)
            assert [status.available for status in adapter._status] == [
                True,
                False,
                newer_recovers,
            ]

            finish.set()
            await _finish_speaking(older)

        assert adapter.model == "middle"
        assert await _speak(adapter, streamed, *instances) == "middle"
    finally:
        finish.set()
        await adapter.aclose()


@_streamed
async def test_sticky_instance_survives_stream_close(streamed: bool) -> None:
    primary = _ScriptedTTS("primary", [APIConnectionError("down")])
    fallback = _ScriptedTTS("fallback", [])
    finish = asyncio.Event()
    fallback.finish = finish
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0, sticky=True)
    try:
        # the caller stops listening mid-reply (barge-in) and closes the request
        async with _request(adapter, streamed) as stream:
            assert await _first_audio(stream, primary, fallback) == "fallback"
        fallback.finish = None
        await _wait_for_recovery(adapter)
        assert adapter._status[0].available

        assert adapter.model == "fallback"
        assert adapter.provider == "fallback-provider"
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        assert primary.requests == 2
    finally:
        finish.set()
        await adapter.aclose()


@_streamed
async def test_sticky_partial_audio_failure_clears_selection(streamed: bool) -> None:
    primary = _ScriptedTTS("primary", [APIConnectionError("down"), "ok"])
    fallback = _ScriptedTTS("fallback", ["ok", "partial"])
    last = _ScriptedTTS("last", [])
    instances = (primary, fallback, last)
    adapter = FallbackAdapter(list(instances), max_retry_per_tts=0, sticky=True)
    try:
        assert await _speak(adapter, streamed, *instances) == "fallback"
        await _wait_for_recovery(adapter)
        assert adapter._status[0].available

        # the caller already heard the fallback, so the request ends with its partial audio
        # rather than switching voices mid-reply; the fallback is no longer the sticky choice
        assert await _speak(adapter, streamed, *instances) == "fallback"
        assert not adapter._status[1].available
        assert adapter._status[1].selection_id == 0

        assert adapter.model == "primary"
        assert await _speak(adapter, streamed, *instances) == "primary"
        assert last.requests == 0
    finally:
        await adapter.aclose()


async def _fail_all_with_held_fallback_probe(
    adapter: FallbackAdapter,
    streamed: bool,
    primary: _ScriptedTTS,
    fallback: _ScriptedTTS,
    probe_finish: asyncio.Event,
) -> None:
    # both instances fail; the fallback's recovery probe then holds until probe_finish is set
    fallback.finish = probe_finish
    with pytest.raises(APIConnectionError):
        await _speak(adapter, streamed, primary, fallback)
    fallback.finish = None
    assert all(not status.available for status in adapter._status)
    assert fallback.requests == 2  # the failed attempt and the held probe


@_streamed
async def test_sticky_recovery_probe_after_restore_emits_no_second_event(streamed: bool) -> None:
    down = APIConnectionError("down")
    primary = _ScriptedTTS("primary", [down] * 10)
    fallback = _ScriptedTTS("fallback", [down, "ok"])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0, sticky=True)
    events = _record_availability(adapter)
    probe_finish = asyncio.Event()
    try:
        await _fail_all_with_held_fallback_probe(adapter, streamed, primary, fallback, probe_finish)

        # a request serves on the fallback while its probe still runs: sticky restores it
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        assert adapter._status[1].available

        # the probe then succeeds on an instance that is already available
        probe_finish.set()
        await _wait_for_recovery(adapter)
        assert adapter._status[1].available
        assert [available for name, available in events if name == "fallback"] == [False, True]
    finally:
        probe_finish.set()
        await adapter.aclose()


@_streamed
async def test_sticky_failure_while_recovery_probe_runs_marks_unavailable(streamed: bool) -> None:
    down = APIConnectionError("down")
    primary = _ScriptedTTS("primary", [down] * 10)
    fallback = _ScriptedTTS("fallback", [down, "ok", "ok", down])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0, sticky=True)
    events = _record_availability(adapter)
    probe_finish = asyncio.Event()
    try:
        await _fail_all_with_held_fallback_probe(adapter, streamed, primary, fallback, probe_finish)
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        assert adapter._status[1].available

        # a later request fails on the restored fallback while its probe is still running
        with pytest.raises(APIConnectionError):
            await _speak(adapter, streamed, primary, fallback)
        assert not adapter._status[1].available
        assert adapter._status[1].selection_id == 0
        probe = adapter._status[1].recovering_task
        assert probe is not None and not probe.done()
        assert [available for name, available in events if name == "fallback"] == [
            False,
            True,
            False,
        ]
    finally:
        probe_finish.set()
        await adapter.aclose()


@_streamed
async def test_sticky_probes_unavailable_primary_it_does_not_try(streamed: bool) -> None:
    down = APIConnectionError("down")
    # the primary's first request and its first recovery probe fail; then it is back
    primary = _ScriptedTTS("primary", [down, down])
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter(
        [primary, fallback], max_retry_per_tts=0, recovery_delay=0, sticky=True
    )
    events = _record_availability(adapter)
    try:
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert not adapter._status[0].available
        assert primary.requests == 2

        # the sticky fallback serves without reaching the primary; the primary is still probed
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert primary.requests == 3
        assert adapter._status[0].available
        assert [available for name, available in events if name == "primary"] == [False, True]

        # and requests stay on the fallback
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        assert primary.requests == 3
    finally:
        await adapter.aclose()


@_streamed
async def test_sticky_failure_tries_primary_recovered_while_not_tried(streamed: bool) -> None:
    down = APIConnectionError("down")
    primary = _ScriptedTTS("primary", [down, down])
    middle = _ScriptedTTS("middle", ["ok", "ok", down])
    last = _ScriptedTTS("last", [])
    instances = (primary, middle, last)
    adapter = FallbackAdapter(list(instances), max_retry_per_tts=0, recovery_delay=0, sticky=True)
    try:
        assert await _speak(adapter, streamed, *instances) == "middle"
        await _wait_for_recovery(adapter)
        assert await _speak(adapter, streamed, *instances) == "middle"
        await _wait_for_recovery(adapter)

        # the sticky instance fails: the remaining instances are tried in the given order, and
        # the primary, which recovered while the middle one served, comes before the last
        assert await _speak(adapter, streamed, *instances) == "primary"
        assert last.requests == 0
    finally:
        await adapter.aclose()


@_streamed
async def test_sticky_probes_unavailable_primary_after_interrupted_reply(streamed: bool) -> None:
    down = APIConnectionError("down")
    # the primary's first request and its first recovery probe fail; then it is back
    primary = _ScriptedTTS("primary", [down, down])
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter(
        [primary, fallback], max_retry_per_tts=0, recovery_delay=0, sticky=True
    )
    events = _record_availability(adapter)
    finish = asyncio.Event()
    try:
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert not adapter._status[0].available

        # the sticky fallback starts the next reply and the caller closes it (barge-in)
        fallback.finish = finish
        async with _request(adapter, streamed) as stream:
            assert await _first_audio(stream, primary, fallback) == "fallback"
        fallback.finish = None
        await _wait_for_recovery(adapter)

        assert primary.requests == 3
        assert adapter._status[0].available
        assert [available for name, available in events if name == "primary"] == [False, True]
        assert adapter.model == "fallback"
    finally:
        finish.set()
        await adapter.aclose()


@_streamed
async def test_sticky_keeps_instance_that_spoke_before_close_after_all_failed(
    streamed: bool,
) -> None:
    down = APIConnectionError("down")
    primary = _ScriptedTTS("primary", [down] * 10)
    fallback = _ScriptedTTS("fallback", [down, down])
    adapter = FallbackAdapter(
        [primary, fallback], max_retry_per_tts=0, recovery_delay=0, sticky=True
    )
    events = _record_availability(adapter)
    finish = asyncio.Event()
    try:
        # both instances and their recovery probes fail
        with pytest.raises(APIConnectionError):
            await _speak(adapter, streamed, primary, fallback)
        await _wait_for_recovery(adapter)
        assert all(not status.available for status in adapter._status)

        # all are retried, primary first; the fallback speaks, then the caller closes the reply
        fallback.finish = finish
        async with _request(adapter, streamed) as stream:
            assert await _first_audio(stream, primary, fallback) == "fallback"
        fallback.finish = None
        await _wait_for_recovery(adapter)

        # the fallback that spoke stays the sticky choice; the primary is not tried first
        assert adapter._status[1].available
        assert [available for name, available in events if name == "fallback"] == [False, True]
        assert adapter.model == "fallback"
        primary_requests = primary.requests
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert primary.requests == primary_requests + 1  # its recovery probe only
    finally:
        finish.set()
        await adapter.aclose()


# recovery probes: a probe's failure stays on the probe; it is not an `error` event on the
# instance, which an AgentSession using that instance directly would count toward closing


def _record_errors(tts_impl: TTS) -> list[TTSError]:
    errors: list[TTSError] = []
    tts_impl.on("error", errors.append)
    return errors


@_streamed
async def test_recovery_probe_failure_emits_no_error(streamed: bool) -> None:
    primary = _ScriptedTTS("primary", [APIConnectionError("down")] * 10)
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0)
    primary_errors = _record_errors(primary)
    adapter_errors = _record_errors(adapter)
    try:
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert primary.requests == 2  # the user attempt and its recovery probe
        assert not adapter._status[0].available

        # the user attempt's failure is reported as before; the probe's is not
        assert [e.recoverable for e in primary_errors] == [False]
        assert adapter_errors == []
    finally:
        await adapter.aclose()


async def _wait_for_all_recovery(*adapters: FallbackAdapter) -> None:
    # a probe through a nested adapter can start the inner adapter's own probes
    for _ in range(3):
        for adapter in adapters:
            await _wait_for_recovery(adapter)


@_streamed
async def test_recovery_probe_through_nested_adapter_emits_no_error(streamed: bool) -> None:
    primary = _ScriptedTTS("primary", [APIConnectionError("down")] * 10)
    fallback = _ScriptedTTS("fallback", [])
    inner = FallbackAdapter([primary], max_retry_per_tts=0)
    outer = FallbackAdapter([inner, fallback], max_retry_per_tts=0)
    primary_errors = _record_errors(primary)
    inner_errors = _record_errors(inner)
    try:
        assert await _speak(outer, streamed, primary, fallback) == "fallback"
        await _wait_for_all_recovery(outer, inner)
        assert not outer._status[0].available
        assert primary.requests >= 3  # the user attempt, then the inner and outer probes

        # only the user attempt is reported, once on each level
        assert [e.recoverable for e in primary_errors] == [False]
        assert [e.recoverable for e in inner_errors] == [False]
    finally:
        await outer.aclose()
        await inner.aclose()


async def test_stream_recovery_probe_through_stream_adapter_emits_no_error() -> None:
    # a non-streaming instance is wrapped in a StreamAdapter, which creates its synthesize
    # request later, inside its own task
    primary = _ScriptedTTS("primary", [APIConnectionError("down")] * 10)
    _set_non_streaming(primary)
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0)
    primary_errors = _record_errors(primary)
    try:
        assert await _speak(adapter, True, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert primary.requests == 2
        assert [e.recoverable for e in primary_errors] == [False]
    finally:
        await adapter.aclose()


@pytest.mark.parametrize("event", ["tts_availability_changed", "metrics_collected"])
async def test_request_started_from_probe_event_still_emits_errors(event: str) -> None:
    primary = _ScriptedTTS("primary", [APIConnectionError("down"), "ok"])
    fallback = _ScriptedTTS("fallback", [])
    other = _ScriptedTTS("last", [APIConnectionError("down")])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0)
    other_errors = _record_errors(other)
    started: list[asyncio.Task[None]] = []

    async def _real_request() -> None:
        with pytest.raises(APIConnectionError):
            async with other.synthesize(
                "hello", conn_options=APIConnectOptions(max_retry=0)
            ) as stream:
                async for _ in stream:
                    pass

    def _on_event(ev: Any) -> None:
        # a listener on an event the probe causes starts a real request in a new task; the
        # adapter's availability events include the user attempt's failure, which is skipped
        if isinstance(ev, AvailabilityChangedEvent) and not ev.available:
            return
        if not started:
            assert primary.requests == 2  # during the recovery probe, the primary's second
            started.append(asyncio.create_task(_real_request()))

    # the probe's success: the adapter's availability event, or the instance's metrics
    (adapter if event == "tts_availability_changed" else primary).on(event, _on_event)
    try:
        assert await _speak(adapter, False, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert adapter._status[0].available
        assert started
        await asyncio.wait_for(started[0], timeout=5)
        assert [e.recoverable for e in other_errors] == [False]
    finally:
        await adapter.aclose()


class _NotifyingScriptedTTS(_ScriptedTTS):
    """Emits a provider notice per request, from inside the request, as inference TTS does."""

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> FakeChunkedStream:
        self.emit("fallback_activated", text)
        return super().synthesize(text, conn_options=conn_options)

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> FakeSynthesizeStream:
        self.emit("fallback_activated", "stream")
        return super().stream(conn_options=conn_options)


async def test_request_started_from_probe_provider_notice_still_emits_errors() -> None:
    primary = _NotifyingScriptedTTS("primary", [APIConnectionError("down"), "ok"])
    fallback = _ScriptedTTS("fallback", [])
    other = _ScriptedTTS("last", [APIConnectionError("down")] * 5)
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0)
    other_errors = _record_errors(other)
    started: list[asyncio.Task[None]] = []

    async def _real_request() -> None:
        with pytest.raises(APIConnectionError):
            async with other.synthesize(
                "hello", conn_options=APIConnectOptions(max_retry=0)
            ) as stream:
                async for _ in stream:
                    pass

    # a listener attached directly to the instance starts a real request on each notice: one
    # from the user attempt, one from the recovery probe
    primary.on("fallback_activated", lambda _: started.append(asyncio.create_task(_real_request())))
    try:
        assert await _speak(adapter, False, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert primary.requests == 2
        assert len(started) == 2
        await asyncio.wait_for(asyncio.gather(*started), timeout=5)
        assert [e.recoverable for e in other_errors] == [False, False]
    finally:
        await adapter.aclose()


_RECOVERY_PHRASE = "Hello world, this is a recovery test."


@_streamed
async def test_recovery_probe_synthesizes_fixed_phrase(streamed: bool) -> None:
    primary = _ScriptedTTS("primary", [APIConnectionError("down"), "ok"])
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0)
    try:
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert adapter._status[0].available
        # the user attempt got the request's text; the probe a short fixed phrase
        assert primary.texts == ["hello", _RECOVERY_PHRASE]
    finally:
        await adapter.aclose()


async def test_stream_recovery_probe_runs_for_request_without_text() -> None:
    primary = _ScriptedTTS("primary", [APIConnectionError("down"), "ok"])
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0)
    try:
        async with adapter.stream() as stream:
            stream.end_input()
            async for _ in stream:
                pass
        await _wait_for_recovery(adapter)
        assert primary.texts == ["", _RECOVERY_PHRASE]
        assert adapter._status[0].available
    finally:
        await adapter.aclose()


async def test_probe_mark_follows_sync_re_emits_not_listener_tasks() -> None:
    from livekit.agents.tts.tts import _event_from_probe, _in_recovery_probe

    source = FakeTTS()
    wrapper = FakeTTS()
    other = FakeTTS()
    seen: dict[str, list[bool]] = {"source": [], "wrapper": [], "task": []}
    tasks: list[asyncio.Task[None]] = []

    async def _later() -> None:
        other.emit("fallback_activated", "real")

    def _on_source(*_: Any) -> None:
        seen["source"].append(_event_from_probe())
        wrapper.emit("fallback_activated", "re-emitted")  # a wrapper forwarding it, inline
        tasks.append(asyncio.create_task(_later()))  # async work a listener starts

    source.on("fallback_activated", _on_source)
    wrapper.on("fallback_activated", lambda *_: seen["wrapper"].append(_event_from_probe()))
    other.on("fallback_activated", lambda *_: seen["task"].append(_event_from_probe()))

    async def _probe() -> None:
        _in_recovery_probe.set(True)
        source.emit("fallback_activated", "probe")

    await asyncio.create_task(_probe())
    await asyncio.gather(*tasks)
    assert seen == {"source": [True], "wrapper": [True], "task": [False]}
    assert not _event_from_probe()


class _FakePolly:
    """A Polly client double: the first request fails (the outage); after that SSML requests
    must be valid SSML with a <speak> root, as the real service requires."""

    def __init__(self, *, fail_first: int = 1) -> None:
        self.texts: list[tuple[str, str]] = []
        self._fail_first = fail_first
        self._audio = (Path(__file__).parent / "long.mp3").read_bytes()[:32_000]

    def create_client(self, service: str, **_: Any) -> Any:
        assert service == "polly"
        return self

    async def __aenter__(self) -> _FakePolly:
        return self

    async def __aexit__(self, *_: Any) -> None:
        pass

    async def synthesize_speech(self, **kwargs: Any) -> dict[str, Any]:
        import xml.etree.ElementTree as ET

        text, text_type = kwargs["Text"], kwargs["TextType"]
        self.texts.append((text_type, text))
        if len(self.texts) <= self._fail_first:
            raise RuntimeError("service unavailable")
        if text_type == "ssml" and ET.fromstring(text).tag != "speak":
            raise RuntimeError("InvalidSsmlException")

        audio = self._audio

        class _Body:
            async def __aenter__(self) -> _Body:
                return self

            async def __aexit__(self, *_: Any) -> None:
                pass

            async def iter_chunks(self) -> Any:
                yield audio

        return {"AudioStream": _Body(), "ResponseMetadata": {"RequestId": "fake"}}


@_streamed
@pytest.mark.real_time  # the plugin's MP3 audio is decoded on an executor thread
async def test_recovery_probe_uses_ssml_for_aws_polly_in_ssml_mode(streamed: bool) -> None:
    from livekit.plugins import aws

    polly = _FakePolly()
    primary = aws.TTS(text_type="ssml", sample_rate=24000)
    primary._session = polly  # type: ignore[assignment]
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0)
    try:
        async with _request(adapter, streamed) as stream:
            frames = [ev.frame async for ev in stream]
        assert _served_by(frames, fallback) == "fallback"
        await _wait_for_recovery(adapter)

        # the probe is valid SSML, so Polly accepts it and the instance recovers
        assert polly.texts[1] == ("ssml", "<speak>Hello world, this is a recovery test.</speak>")
        assert adapter._status[0].available
    finally:
        await adapter.aclose()


@_streamed
async def test_recovery_probe_metrics_carry_no_speech_id(streamed: bool) -> None:
    # the probe starts inside the speech whose request failed, but its metrics are not that
    # speech's: the session reports them (usage includes them) without the speech's id
    from types import SimpleNamespace

    from livekit.agents.metrics import AgentSessionUsage, TTSMetrics
    from livekit.agents.voice.agent_activity import AgentActivity, _SpeechHandleContextVar
    from livekit.agents.voice.speech_handle import SpeechHandle

    primary = _ScriptedTTS("primary", [APIConnectionError("down"), "ok"])
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0)

    collected: list[TTSMetrics] = []
    session = SimpleNamespace(
        _usage_collector=SimpleNamespace(collect=collected.append),
        emit=lambda *_: None,
        usage=AgentSessionUsage(model_usage=[]),
    )
    activity = SimpleNamespace(_session=session, _realtime_spans=None)
    adapter.on(
        "metrics_collected",
        lambda ev: AgentActivity._on_metrics_collected(activity, ev),  # type: ignore[arg-type]
    )

    primary_own: list[TTSMetrics] = []
    primary.on("metrics_collected", primary_own.append)
    speech = SpeechHandle.create()

    async def _speech_turn() -> None:
        _SpeechHandleContextVar.set(speech)
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"

    try:
        await asyncio.create_task(_speech_turn())
        await _wait_for_recovery(adapter)
        assert adapter._status[0].available

        by_model = {m.metadata.model_name: m for m in collected if m.metadata is not None}
        assert set(by_model) == {"primary", "fallback"}
        assert by_model["fallback"].speech_id == speech.id  # the speech's own audio
        assert not by_model["fallback"].recovery
        assert by_model["primary"].speech_id is None  # the probe's
        assert by_model["primary"].recovery
        # the adapter forwards a marked copy; the instance's own event is left as it was
        assert primary_own and not primary_own[0].recovery
    finally:
        await adapter.aclose()


@pytest.mark.parametrize("direct_first", [False, True], ids=["adapter-first", "direct-first"])
async def test_recovery_metrics_copy_has_no_speech_id_with_direct_listener(
    direct_first: bool,
) -> None:
    # one session uses the instance directly and stamps its own (unmarked) metrics event;
    # the adapter's recovery copy must not carry that stamp, whichever listener runs first
    from types import SimpleNamespace

    from livekit.agents.metrics import AgentSessionUsage, TTSMetrics
    from livekit.agents.voice.agent_activity import AgentActivity, _SpeechHandleContextVar
    from livekit.agents.voice.speech_handle import SpeechHandle

    def _session_listener(collected: list[TTSMetrics]) -> Any:
        session = SimpleNamespace(
            _usage_collector=SimpleNamespace(collect=collected.append),
            emit=lambda *_: None,
            usage=AgentSessionUsage(model_usage=[]),
        )
        activity = SimpleNamespace(_session=session, _realtime_spans=None)
        return lambda ev: AgentActivity._on_metrics_collected(activity, ev)  # type: ignore[arg-type]

    primary = _ScriptedTTS("primary", [APIConnectionError("down"), "ok"])
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0)
    via_adapter: list[TTSMetrics] = []
    direct: list[TTSMetrics] = []
    adapter.on("metrics_collected", _session_listener(via_adapter))

    # listeners run in the order they were added
    if direct_first:
        primary.off("metrics_collected", adapter._on_metrics_collected)
    primary.on("metrics_collected", _session_listener(direct))
    if direct_first:
        primary.on("metrics_collected", adapter._on_metrics_collected)

    speech = SpeechHandle.create()

    async def _speech_turn() -> None:
        _SpeechHandleContextVar.set(speech)
        assert await _speak(adapter, False, primary, fallback) == "fallback"

    try:
        await asyncio.create_task(_speech_turn())
        await _wait_for_recovery(adapter)

        probe = [m for m in via_adapter if m.metadata and m.metadata.model_name == "primary"]
        assert len(probe) == 1 and direct
        assert probe[0].recovery
        assert probe[0].speech_id is None
    finally:
        await adapter.aclose()


def _ssml_polly(polly: _FakePolly) -> TTS:
    from livekit.plugins import aws

    tts_impl = aws.TTS(text_type="ssml", sample_rate=24000)
    tts_impl._session = polly  # type: ignore[assignment]
    return tts_impl


_SSML_RECOVERY = "<speak>Hello world, this is a recovery test.</speak>"


@_streamed
@pytest.mark.parametrize("depth", [2, 3])
@pytest.mark.real_time  # the plugin's MP3 audio is decoded on an executor thread
async def test_recovery_probe_through_nested_adapters_uses_instance_format(
    depth: int, streamed: bool
) -> None:
    polly = _FakePolly()
    inner: TTS = _ssml_polly(polly)
    adapters: list[FallbackAdapter] = []
    for _ in range(depth - 1):
        inner = FallbackAdapter([inner], max_retry_per_tts=0)
        adapters.append(inner)
    fallback = _ScriptedTTS("fallback", [])
    outer = FallbackAdapter([inner, fallback], max_retry_per_tts=0)
    try:
        async with _request(outer, streamed) as stream:
            frames = [ev.frame async for ev in stream]
        assert _served_by(frames, fallback) == "fallback"
        await _wait_for_all_recovery(outer, *adapters)

        # every check that reached Polly was valid SSML, and the outer adapter recovered
        assert all(text == _SSML_RECOVERY for _, text in polly.texts[1:])
        assert outer._status[0].available
    finally:
        await outer.aclose()
        for adapter in reversed(adapters):
            await adapter.aclose()


@_streamed
@pytest.mark.real_time  # the plugin's MP3 audio is decoded on an executor thread
async def test_recovery_probe_through_mixed_nested_adapter(streamed: bool) -> None:
    # the inner chain mixes an SSML-only instance with a plain one: each gets its own format.
    # Both fail the user's request and the inner adapter's own checks, so the outer adapter's
    # check reaches the inner one with both unavailable: it tries Polly (still down), then the
    # plain instance, which is back
    polly = _FakePolly(fail_first=3)
    down = APIConnectionError("down")
    plain = _ScriptedTTS("primary", [down, down])
    inner = FallbackAdapter([_ssml_polly(polly), plain], max_retry_per_tts=0)
    fallback = _ScriptedTTS("fallback", [])
    outer = FallbackAdapter([inner, fallback], max_retry_per_tts=0)
    try:
        async with _request(outer, streamed) as stream:
            frames = [ev.frame async for ev in stream]
        assert _served_by(frames, fallback) == "fallback"
        await _wait_for_all_recovery(outer, inner)

        # the user's request, the inner check, then the outer check, each in its own format
        assert [text for _, text in polly.texts] == ["hello", _SSML_RECOVERY, _SSML_RECOVERY]
        assert plain.texts == ["hello", _RECOVERY_PHRASE, _RECOVERY_PHRASE]
        assert outer._status[0].available
    finally:
        await outer.aclose()
        await inner.aclose()


# recovery check cadence: started only by a request that finds an instance unavailable, at
# once after a failure, then after a doubling backoff window with equal jitter


def _loop_time() -> float:
    return asyncio.get_running_loop().time()


@pytest.mark.parametrize(
    ("delay", "max_delay", "windows"),
    [
        (1.0, 30.0, [1, 2, 4, 8, 16, 30, 30]),
        (0.5, 4.0, [0.5, 1, 2, 4, 4]),
    ],
)
def test_recovery_backoff_windows_double_with_cap(
    delay: float, max_delay: float, windows: list[float]
) -> None:
    adapter = FallbackAdapter([FakeTTS()], recovery_delay=delay, max_recovery_delay=max_delay)
    adapter._random = lambda: 1.0  # the top of the jitter range: the full window
    assert [adapter._recovery_window(n) for n in range(1, len(windows) + 1)] == windows
    # a long outage does not overflow
    assert adapter._recovery_window(100_000) == max_delay


def test_recovery_backoff_jitter_is_half_to_all_of_the_window() -> None:
    adapter = FallbackAdapter([FakeTTS()], recovery_delay=1.0, max_recovery_delay=30.0)
    adapter._random = lambda: 0.0
    assert adapter._recovery_window(5) == 8.0
    adapter._random = lambda: 0.5
    assert adapter._recovery_window(5) == 12.0

    adapter._random = random.random
    samples = [adapter._recovery_window(4) for _ in range(1000)]
    assert all(4.0 <= window < 8.0 for window in samples)


@_streamed
async def test_recovery_check_backoff_between_requests(streamed: bool) -> None:
    primary = _ScriptedTTS("primary", [APIConnectionError("down")] * 10)
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0, recovery_delay=1.0)
    adapter._random = lambda: 1.0
    try:
        # the first check after the failure starts at once
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        assert adapter._status[0].recovering_task is not None
        await _wait_for_recovery(adapter)
        assert primary.requests == 2
        status = adapter._status[0]
        assert status.failed_checks == 1
        assert status.next_check_at == pytest.approx(_loop_time() + 1.0, abs=0.01)

        # a request inside the window skips the primary without checking it
        await asyncio.sleep(0.5)
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert primary.requests == 2

        # after the window, the next request starts a check; the window doubles after each
        # further failure (1, 2, 4, ...)
        await asyncio.sleep(0.6)
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert primary.requests == 3
        assert status.failed_checks == 2
        assert status.next_check_at == pytest.approx(_loop_time() + 2.0, abs=0.01)

        # still inside the doubled window
        await asyncio.sleep(1.1)
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert primary.requests == 3

        await asyncio.sleep(1.0)
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert primary.requests == 4
        assert status.failed_checks == 3
        assert status.next_check_at == pytest.approx(_loop_time() + 4.0, abs=0.01)

        # no request, no check: time passing alone starts nothing
        await asyncio.sleep(10)
        assert primary.requests == 4
    finally:
        await adapter.aclose()


@_streamed
async def test_recovery_backoff_resets_once_the_instance_recovers(streamed: bool) -> None:
    down = APIConnectionError("down")
    # a failed request and two failed checks, a successful check, then a failed request and a
    # successful check
    primary = _ScriptedTTS("primary", [down, down, down, "ok", down, "ok"])
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0, recovery_delay=1.0)
    adapter._random = lambda: 1.0
    status = adapter._status[0]
    try:
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        await asyncio.sleep(1.1)
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert status.failed_checks == 2

        await asyncio.sleep(2.1)
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert status.available
        assert (status.failed_checks, status.next_check_at) == (0, 0.0)
        assert primary.requests == 4

        # the primary fails a request again: with the backoff reset, its check starts at once
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert primary.requests == 6
        assert status.available
    finally:
        await adapter.aclose()


async def test_sticky_success_resets_recovery_backoff() -> None:
    down = APIConnectionError("down")
    primary = _ScriptedTTS("primary", [down] * 10)
    fallback = _ScriptedTTS("fallback", [down, down])
    adapter = FallbackAdapter(
        [primary, fallback], max_retry_per_tts=0, recovery_delay=1.0, sticky=True
    )
    status = adapter._status[1]
    try:
        with pytest.raises(APIConnectionError):
            await _speak(adapter, False, primary, fallback)
        await _wait_for_recovery(adapter)
        assert status.failed_checks == 1

        # the all-down retry: the fallback serves while marked unavailable, and sticky
        # routing restores it, which also ends its backoff
        assert await _speak(adapter, False, primary, fallback) == "fallback"
        assert status.available
        assert (status.failed_checks, status.next_check_at) == (0, 0.0)
    finally:
        await adapter.aclose()


class _ConnOptionsTTS(_ScriptedTTS):
    """Records the connection options each request was given."""

    def __init__(self, name: str, responses: list[_Response], *, streaming: bool) -> None:
        super().__init__(name, responses)
        self._capabilities.streaming = streaming
        self.conn_options: list[APIConnectOptions] = []
        # max_retry of each request made as part of a recovery check
        self.check_retries: list[int] = []

    def _record(self, conn_options: APIConnectOptions) -> None:
        from livekit.agents.tts.tts import _in_recovery_probe

        self.conn_options.append(conn_options)
        if _in_recovery_probe.get():
            self.check_retries.append(conn_options.max_retry)

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> FakeChunkedStream:
        self._record(conn_options)
        return super().synthesize(text, conn_options=conn_options)

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> FakeSynthesizeStream:
        self._record(conn_options)
        return super().stream(conn_options=conn_options)


@pytest.mark.parametrize("streaming", [False, True], ids=["chunked-instance", "streaming-instance"])
async def test_recovery_check_is_not_retried(streaming: bool) -> None:
    primary = _ConnOptionsTTS("primary", [APIConnectionError("down")], streaming=streaming)
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=2)
    try:
        assert await _speak(adapter, False, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        user, check = primary.conn_options
        assert user.max_retry == 2
        # the check: the instance's own way of serving (stream() if it streams), no retries,
        # and the check's deadline as its timeout
        assert check.max_retry == 0
        assert check.timeout == 10.0
        assert primary.texts[1] == _RECOVERY_PHRASE
    finally:
        await adapter.aclose()


@_streamed
async def test_recovery_check_fails_after_ten_seconds(streamed: bool) -> None:
    primary = _ScriptedTTS("primary", [APIConnectionError("down")])
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0)
    hang = asyncio.Event()
    # the check gets audio out, then never finishes (the failing request raises before)
    primary.finish = hang
    try:
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        status = adapter._status[0]
        check = status.recovering_task
        assert check is not None

        await asyncio.sleep(9.9)
        assert not check.done()
        await asyncio.sleep(0.2)
        assert check.done()
        assert not status.available
        assert status.failed_checks == 1
    finally:
        hang.set()
        await adapter.aclose()


@_streamed
async def test_sticky_close_after_audio_does_not_restore_once_adapter_closed(
    streamed: bool,
) -> None:
    down = APIConnectionError("down")
    primary = _ScriptedTTS("primary", [down] * 10)
    fallback = _ScriptedTTS("fallback", [down, down])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0, sticky=True)
    events = _record_availability(adapter)
    finish = asyncio.Event()
    try:
        with pytest.raises(APIConnectionError):
            await _speak(adapter, streamed, primary, fallback)
        await _wait_for_recovery(adapter)
        assert all(not status.available for status in adapter._status)

        # the all-down retry reaches the fallback, which speaks; the adapter is closed, then
        # the reply
        fallback.finish = finish
        async with _request(adapter, streamed) as stream:
            assert await _first_audio(stream, primary, fallback) == "fallback"
            await adapter.aclose()

        assert not adapter._status[1].available
        assert ("fallback", True) not in events
    finally:
        finish.set()
        await adapter.aclose()


@_streamed
@pytest.mark.parametrize("streaming", [False, True], ids=["chunked-leaf", "streaming-leaf"])
@pytest.mark.parametrize("depth", [2, 3])
async def test_recovery_check_through_nested_adapters_is_not_retried(
    depth: int, streaming: bool, streamed: bool
) -> None:
    # every adapter retries its instances twice on real requests, but nothing inside a check
    leaf = _ConnOptionsTTS("primary", [APIConnectionError("down")] * 20, streaming=streaming)
    inner: TTS = leaf
    adapters: list[FallbackAdapter] = []
    for _ in range(depth - 1):
        inner = FallbackAdapter([inner], max_retry_per_tts=2)
        adapters.append(inner)
    fallback = _ScriptedTTS("fallback", [])
    outer = FallbackAdapter([inner, fallback], max_retry_per_tts=2)
    try:
        assert await _speak(outer, streamed, leaf, fallback) == "fallback"
        await _wait_for_all_recovery(outer, *adapters)

        assert leaf.conn_options[0].max_retry == 2  # the real request
        assert leaf.check_retries  # reached by checks, through every adapter
        assert set(leaf.check_retries) == {0}
    finally:
        await outer.aclose()
        for adapter in reversed(adapters):
            await adapter.aclose()


@_streamed
async def test_stale_recovery_check_failure_imposes_no_backoff(streamed: bool) -> None:
    # a check starts; a sticky request restores the instance; another request fails on it
    # again; then the old check fails: its result belongs to the episode that already ended
    down = APIConnectionError("down")
    primary = _ScriptedTTS("primary", [down] * 20)
    fallback = _ScriptedTTS("fallback", [down, "held-failure", "ok", down, "ok"])
    adapter = FallbackAdapter(
        [primary, fallback], max_retry_per_tts=0, recovery_delay=1.0, sticky=True
    )
    status = adapter._status[1]
    hold = asyncio.Event()
    try:
        fallback.finish = hold
        with pytest.raises(APIConnectionError):
            await _speak(adapter, streamed, primary, fallback)
        fallback.finish = None
        stale_check = status.recovering_task
        assert stale_check is not None and not stale_check.done()

        # the all-down retry: the fallback serves, and sticky routing restores it
        assert await _speak(adapter, streamed, primary, fallback) == "fallback"
        assert status.available

        # it fails a request again
        with pytest.raises(APIConnectionError):
            await _speak(adapter, streamed, primary, fallback)
        assert not status.available

        # the old check now fails; it imposes no backoff on the new episode
        hold.set()
        await asyncio.wait_for(stale_check, timeout=5)
        assert (status.failed_checks, status.next_check_at) == (0, 0.0)

        # so the next request that finds the fallback unavailable can check it at once
        adapter._try_recovery(fallback)
        assert status.recovering_task is not stale_check
        await _wait_for_recovery(adapter)
        assert status.available
    finally:
        hold.set()
        await adapter.aclose()


@_streamed
@pytest.mark.parametrize("restorations", [1, 2])
@pytest.mark.parametrize("stale_result", ["failure", "success"])
async def test_stale_recovery_check_result_is_ignored_and_a_request_starts_a_fresh_one(
    stale_result: str, restorations: int, streamed: bool
) -> None:
    # a check starts; sticky requests restore the instance (once or twice) and it fails a
    # request again each time; then the old check ends. Its result, failure or success, is
    # ignored, and the next real request that finds the instance unavailable starts a fresh
    # check, which decides
    down = APIConnectionError("down")
    primary = _ScriptedTTS("primary", [down] * 40)
    fallback = _ScriptedTTS(
        "fallback",
        [down, "held-failure" if stale_result == "failure" else "ok"]
        + ["ok", down] * restorations  # restored by a sticky request, then fails one
        + [down, "ok"],  # the next request's attempt fails; its fresh check succeeds
    )
    adapter = FallbackAdapter(
        [primary, fallback], max_retry_per_tts=0, recovery_delay=1.0, sticky=True
    )
    events = _record_availability(adapter)
    status = adapter._status[1]
    hold = asyncio.Event()

    def _fallback_events() -> list[bool]:
        return [available for name, available in events if name == "fallback"]

    try:
        fallback.finish = hold
        with pytest.raises(APIConnectionError):
            await _speak(adapter, streamed, primary, fallback)
        fallback.finish = None
        stale_check = status.recovering_task
        assert stale_check is not None and not stale_check.done()

        for _ in range(restorations):
            # the all-down retry: the fallback serves, and sticky routing restores it
            assert await _speak(adapter, streamed, primary, fallback) == "fallback"
            assert status.available
            # it fails a request again
            with pytest.raises(APIConnectionError):
                await _speak(adapter, streamed, primary, fallback)
            assert not status.available
        assert status.recovering_task is stale_check  # still the one check

        hold.set()
        await asyncio.wait_for(stale_check, timeout=5)
        # ignored: no restoration from a stale success, no backoff from a stale failure
        assert not status.available
        assert (status.failed_checks, status.next_check_at) == (0, 0.0)
        assert _fallback_events() == [False] + [True, False] * restorations

        # a real request finds the fallback unavailable (the all-down retry fails on it) and
        # starts a fresh check, which succeeds
        with pytest.raises(APIConnectionError):
            await _speak(adapter, streamed, primary, fallback)
        fresh_check = status.recovering_task
        assert fresh_check is not None and fresh_check is not stale_check
        await asyncio.wait_for(fresh_check, timeout=5)
        assert status.available
        assert _fallback_events() == [False] + [True, False] * restorations + [True]
    finally:
        hold.set()
        await adapter.aclose()


@_streamed
async def test_partial_audio_failure_starts_a_recovery_check(streamed: bool) -> None:
    primary = _ScriptedTTS("primary", ["partial", "ok"])
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0)
    try:
        # the caller already heard the primary, so the request ends with its partial audio;
        # the primary is unavailable, and its check starts at once
        assert await _speak(adapter, streamed, primary, fallback) == "primary"
        status = adapter._status[0]
        assert status.recovering_task is not None
        await _wait_for_recovery(adapter)
        assert primary.requests == 2
        assert status.available
    finally:
        await adapter.aclose()


@_streamed
async def test_partial_audio_failure_check_respects_backoff(streamed: bool) -> None:
    down = APIConnectionError("down")
    # a single instance: once it is unavailable, every request still tries it
    primary = _ScriptedTTS("primary", [down, down, "partial", "partial", "ok"])
    adapter = FallbackAdapter([primary], max_retry_per_tts=0, recovery_delay=1.0)
    adapter._random = lambda: 1.0
    status = adapter._status[0]
    try:
        with pytest.raises(APIConnectionError):
            await _speak(adapter, streamed, primary)
        await _wait_for_recovery(adapter)
        assert primary.requests == 2  # the request and its failed check
        assert status.failed_checks == 1

        # inside the 1 s window: a partial-audio failure starts no check
        assert await _speak(adapter, streamed, primary) == "primary"
        await _wait_for_recovery(adapter)
        assert primary.requests == 3

        # after it: the partial-audio failure starts one, which succeeds
        await asyncio.sleep(1.1)
        assert await _speak(adapter, streamed, primary) == "primary"
        await _wait_for_recovery(adapter)
        assert primary.requests == 5
        assert status.available
    finally:
        await adapter.aclose()


class _SplitTTS(_ScriptedTTS):
    """synthesize() and stream() answer from separate scripts, as when they are separate APIs
    (an HTTP one and a WebSocket one); records which operation each recovery check used."""

    def __init__(
        self,
        name: str,
        *,
        synthesize: list[_Response],
        stream: list[_Response],
        supports_synthesize: bool = True,
    ) -> None:
        super().__init__(name, [])
        self._synthesize_script = deque(synthesize)
        self._stream_script = deque(stream)
        self._can_synthesize = supports_synthesize
        self.check_ops: list[str] = []

    @property
    def _supports_synthesize(self) -> bool:
        return self._can_synthesize

    def _note(self, op: str, script: deque[_Response]) -> None:
        from livekit.agents.tts.tts import _in_recovery_probe

        if _in_recovery_probe.get():
            self.check_ops.append(op)
        self.responses = deque([script.popleft() if script else "ok"])

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> FakeChunkedStream:
        if not self._can_synthesize:
            raise NotImplementedError("streaming only")
        self._note("synthesize", self._synthesize_script)
        return super().synthesize(text, conn_options=conn_options)

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> FakeSynthesizeStream:
        self._note("stream", self._stream_script)
        return super().stream(conn_options=conn_options)


@pytest.mark.parametrize("broken", ["synthesize", "stream"])
async def test_recovery_check_uses_the_operation_that_failed(broken: str) -> None:
    # one operation is down for good while the other works: the check must test the broken
    # one, or it would pass and send requests back to an operation that still fails
    down = APIConnectionError("down")
    primary = _SplitTTS(
        "primary",
        synthesize=[down] * 10 if broken == "synthesize" else [],
        stream=[down] * 10 if broken == "stream" else [],
    )
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0)
    try:
        assert await _speak(adapter, broken == "stream", primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert primary.check_ops == [broken]
        assert not adapter._status[0].available
    finally:
        await adapter.aclose()


async def test_streaming_only_instance_is_checked_with_stream() -> None:
    primary = _SplitTTS("primary", synthesize=[], stream=["ok"], supports_synthesize=False)
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0)
    try:
        # its synthesize() raises, so a synthesize() request fails over; the check streams
        assert await _speak(adapter, False, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert primary.check_ops == ["stream"]
        assert adapter._status[0].available
    finally:
        await adapter.aclose()


def test_streaming_only_plugins_declare_it() -> None:
    from livekit.plugins import asyncai, rime

    assert not asyncai.TTS(api_key="test")._supports_synthesize
    assert not rime.TTS(api_key="test", use_websocket=True)._supports_synthesize
    assert rime.TTS(api_key="test", use_websocket=False)._supports_synthesize
    assert FakeTTS()._supports_synthesize


async def test_no_recovery_check_for_an_instance_available_again() -> None:
    # a stream() request skips the unavailable primary and starts its check only when it
    # ends; by then the primary's earlier check has restored it, so no new check starts
    primary = _ScriptedTTS("primary", [APIConnectionError("down"), "ok"])
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0)
    status = adapter._status[0]
    check_hold = asyncio.Event()
    reply_hold = asyncio.Event()
    try:
        primary.finish = check_hold
        assert await _speak(adapter, False, primary, fallback) == "fallback"
        primary.finish = None
        first_check = status.recovering_task
        assert first_check is not None and not first_check.done()

        fallback.finish = reply_hold
        async with _request(adapter, True) as overlapping:
            assert await _first_audio(overlapping, primary, fallback) == "fallback"
            fallback.finish = None

            check_hold.set()
            await asyncio.wait_for(first_check, timeout=5)
            assert status.available

            reply_hold.set()
            await _finish_speaking(overlapping)

        assert status.recovering_task is first_check
        assert primary.requests == 2
    finally:
        check_hold.set()
        reply_hold.set()
        await adapter.aclose()


@pytest.mark.parametrize("option", ["recovery_delay", "max_recovery_delay"])
@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_recovery_delays_must_be_finite_and_not_negative(option: str, value: float) -> None:
    with pytest.raises(ValueError, match=option):
        FallbackAdapter([FakeTTS()], **{option: value})


def test_zero_recovery_delay_means_no_backoff() -> None:
    adapter = FallbackAdapter([FakeTTS()], recovery_delay=0, max_recovery_delay=0)
    assert adapter._recovery_window(1) == 0.0
    assert adapter._recovery_window(10**9) == 0.0


async def test_mixed_traffic_keeps_checking_the_operation_that_failed() -> None:
    # synthesize() (HTTP, say) is down while stream() (WebSocket) works. A synthesize()
    # request fails on the primary; later a stream() request finds it unavailable and starts a
    # check. That check must still test synthesize(): a stream() check would pass and send the
    # next synthesize() back to the broken endpoint
    down = APIConnectionError("down")
    primary = _SplitTTS("primary", synthesize=[down] * 3, stream=[])
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0, recovery_delay=1.0)
    adapter._random = lambda: 1.0
    status = adapter._status[0]
    try:
        assert await _speak(adapter, False, primary, fallback) == "fallback"  # fails, check 1
        await _wait_for_recovery(adapter)
        assert not status.available

        await asyncio.sleep(1.1)
        assert await _speak(adapter, True, primary, fallback) == "fallback"  # skips, check 2
        await _wait_for_recovery(adapter)
        assert not status.available
        assert primary.check_ops == ["synthesize", "synthesize"]

        # synthesize() works again: the next check passes and the primary recovers
        await asyncio.sleep(2.1)
        assert await _speak(adapter, True, primary, fallback) == "fallback"
        await _wait_for_recovery(adapter)
        assert primary.check_ops == ["synthesize", "synthesize", "synthesize"]
        assert status.available
        assert await _speak(adapter, False, primary, fallback) == "primary"
    finally:
        await adapter.aclose()


class _RetryingTTS(FakeTTS):
    """Builds its streams with its own connection options (three retries), ignoring the ones
    it is given, and fails every attempt; counts attempts made inside recovery checks."""

    def __init__(self) -> None:
        super().__init__(fake_exception=APIConnectionError("down"))
        self.attempts: list[bool] = []  # per attempt: whether inside a recovery check

    _OWN_OPTIONS = APIConnectOptions(max_retry=3, retry_interval=0.1)

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> FakeChunkedStream:
        tts_impl = self

        class _Counting(FakeChunkedStream):
            async def _run(self, output_emitter: AudioEmitter) -> None:
                from livekit.agents.tts.tts import _in_recovery_probe

                tts_impl.attempts.append(_in_recovery_probe.get())
                await super()._run(output_emitter)

        return _Counting(tts=self, input_text=text, conn_options=self._OWN_OPTIONS)

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> FakeSynthesizeStream:
        tts_impl = self

        class _Counting(FakeSynthesizeStream):
            async def _run(self, output_emitter: AudioEmitter) -> None:
                from livekit.agents.tts.tts import _in_recovery_probe

                tts_impl.attempts.append(_in_recovery_probe.get())
                await super()._run(output_emitter)

        return _Counting(tts=self, conn_options=self._OWN_OPTIONS)


@_streamed
async def test_recovery_check_makes_one_attempt_whatever_options_a_tts_uses(
    streamed: bool,
) -> None:
    primary = _RetryingTTS()
    fallback = _ScriptedTTS("fallback", [])
    adapter = FallbackAdapter([primary, fallback], max_retry_per_tts=0)
    try:
        async with _request(adapter, streamed) as stream:
            assert [ev async for ev in stream]
        await _wait_for_recovery(adapter)

        real = [a for a in primary.attempts if not a]
        checks = [a for a in primary.attempts if a]
        assert len(real) == 4  # the real request still retries as the TTS chose
        assert len(checks) == 1  # the recovery check makes one attempt
    finally:
        await adapter.aclose()
