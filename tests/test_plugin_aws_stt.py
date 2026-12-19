from __future__ import annotations

import asyncio
import sys
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError, stt
from livekit.agents.metrics import STTMetrics
from livekit.plugins.aws import stt as aws_stt

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        sys.version_info < (3, 12),
        reason="AWS Transcribe Streaming SDK requires Python 3.12 or later",
    ),
]


class _FakeAudioStream:
    def __init__(self) -> None:
        self.events: list[Any] = []
        self.event_sent = asyncio.Event()
        self.closed = asyncio.Event()

    async def send(self, event: Any) -> None:
        self.events.append(event)
        self.event_sent.set()

    async def close(self) -> None:
        self.closed.set()


class _FakeOutputStream:
    def __init__(self, input_stream: _FakeAudioStream, error: Exception | None = None) -> None:
        self._input_stream = input_stream
        self._error = error

    def __aiter__(self) -> _FakeOutputStream:
        return self

    async def __anext__(self) -> Any:
        if self._error is not None:
            error, self._error = self._error, None
            raise error
        # like AWS, the output ends once the input stream is closed
        await self._input_stream.closed.wait()
        raise StopAsyncIteration


class _FakeTranscribeStream:
    def __init__(self, output_error: Exception | None = None) -> None:
        self.input_stream = _FakeAudioStream()
        self.configs: list[Any] = []
        self.restarted = asyncio.Event()
        self._output_error = output_error

    async def await_output(self) -> tuple[None, _FakeOutputStream]:
        # the error is one-shot, so only the first attempt fails
        error, self._output_error = self._output_error, None
        return None, _FakeOutputStream(self.input_stream, error)


def _frame(duration_ms: int, sample_rate: int = 16000) -> rtc.AudioFrame:
    samples = sample_rate * duration_ms // 1000
    return rtc.AudioFrame(
        data=b"\x00\x00" * samples,
        sample_rate=sample_rate,
        num_channels=1,
        samples_per_channel=samples,
    )


def _make_stream(
    monkeypatch: pytest.MonkeyPatch,
    *,
    output_error: Exception | None = None,
    max_retry: int = 0,
) -> tuple[aws_stt.STT, aws_stt.SpeechStream, _FakeTranscribeStream]:
    transcribe_stream = _FakeTranscribeStream(output_error)

    class _FakeTranscribeClient:
        def __init__(self, *, config: Any) -> None:
            transcribe_stream.configs.append(config)

        async def start_stream_transcription(self, *, input: Any) -> _FakeTranscribeStream:
            # each attempt's output ends when that attempt closes its input
            transcribe_stream.input_stream.closed = asyncio.Event()
            if len(transcribe_stream.configs) > 1:
                transcribe_stream.restarted.set()
            return transcribe_stream

    monkeypatch.setattr(aws_stt, "TranscribeStreamingClient", _FakeTranscribeClient)
    provider = aws_stt.STT(
        region="us-east-1",
        sample_rate=16000,
        credentials=aws_stt.Credentials(
            access_key_id="test-access-key",
            secret_access_key="test-secret-key",
        ),
    )
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=max_retry, retry_interval=0))
    return provider, stream, transcribe_stream


def _capture_metrics(provider: aws_stt.STT) -> tuple[list[STTMetrics], asyncio.Event]:
    metrics: list[STTMetrics] = []
    metrics_ready = asyncio.Event()

    def on_metrics_collected(metric: STTMetrics) -> None:
        metrics.append(metric)
        metrics_ready.set()

    provider.on("metrics_collected", on_metrics_collected)
    return metrics, metrics_ready


async def test_configuration_failure_closes_the_transport(monkeypatch):
    closed = []

    async def close(transport):
        closed.append(transport)

    monkeypatch.setattr(aws_stt.AWSCRTHTTPClient, "close", close)
    monkeypatch.setattr(
        aws_stt.Config, "resolve", AsyncMock(side_effect=RuntimeError("test config failure"))
    )
    provider, stream, _ = _make_stream(monkeypatch)
    try:
        with pytest.raises(RuntimeError, match="test config failure"):
            await asyncio.wait_for(anext(stream), 1)
        assert len(closed) == 1
    finally:
        await stream.aclose()
        await provider.aclose()


async def test_aws_stream_emits_periodic_usage_for_sent_audio(monkeypatch: pytest.MonkeyPatch):
    provider, stream, _ = _make_stream(monkeypatch)
    metrics, metrics_ready = _capture_metrics(provider)
    stream._last_audio_duration_report_time = 0.0

    try:
        stream.push_frame(_frame(100))

        event = await asyncio.wait_for(anext(stream), timeout=1.0)

        assert event.type == stt.SpeechEventType.RECOGNITION_USAGE
        assert event.recognition_usage is not None
        assert event.recognition_usage.audio_duration == pytest.approx(0.1)
        await asyncio.wait_for(metrics_ready.wait(), timeout=1.0)
        assert metrics[0].audio_duration == pytest.approx(0.1)
        assert metrics[0].streamed is True
    finally:
        await stream.aclose()
        await provider.aclose()


async def test_aws_stream_flushes_aggregated_usage_without_ending_input(
    monkeypatch: pytest.MonkeyPatch,
):
    provider, stream, _ = _make_stream(monkeypatch)
    metrics, metrics_ready = _capture_metrics(provider)
    stream._last_audio_duration_report_time = time.monotonic()

    try:
        stream.push_frame(_frame(100))
        stream.push_frame(_frame(100))
        stream.flush()

        event = await asyncio.wait_for(anext(stream), timeout=1.0)

        assert event.type == stt.SpeechEventType.RECOGNITION_USAGE
        assert event.recognition_usage is not None
        assert event.recognition_usage.audio_duration == pytest.approx(0.2)
        await asyncio.wait_for(metrics_ready.wait(), timeout=1.0)
        assert len(metrics) == 1
        assert metrics[0].audio_duration == pytest.approx(0.2)
        assert metrics[0].streamed is True
        assert not stream._task.done()
    finally:
        await stream.aclose()
        await provider.aclose()


async def test_aws_stream_flushes_pending_usage_when_input_channel_closes(
    monkeypatch: pytest.MonkeyPatch,
):
    provider, stream, _ = _make_stream(monkeypatch)
    metrics, metrics_ready = _capture_metrics(provider)
    stream._last_audio_duration_report_time = time.monotonic()

    try:
        stream.push_frame(_frame(100))
        stream._input_ch.close()

        event = await asyncio.wait_for(anext(stream), timeout=1.0)

        assert event.type == stt.SpeechEventType.RECOGNITION_USAGE
        assert event.recognition_usage is not None
        assert event.recognition_usage.audio_duration == pytest.approx(0.1)
        await asyncio.wait_for(metrics_ready.wait(), timeout=1.0)
        assert len(metrics) == 1
        assert metrics[0].audio_duration == pytest.approx(0.1)
        assert metrics[0].streamed is True
    finally:
        await stream.aclose()
        await provider.aclose()


async def test_aws_stream_cleanup_survives_closed_event_channel(
    monkeypatch: pytest.MonkeyPatch,
):
    transport_closed = asyncio.Event()
    original_close = aws_stt.AWSCRTHTTPClient.close

    async def close_transport(client):
        await original_close(client)
        transport_closed.set()

    monkeypatch.setattr(aws_stt.AWSCRTHTTPClient, "close", close_transport)
    provider, stream, transcribe_stream = _make_stream(monkeypatch)
    stream._last_audio_duration_report_time = time.monotonic()

    try:
        stream.push_frame(_frame(100))
        await asyncio.wait_for(transcribe_stream.input_stream.event_sent.wait(), timeout=1.0)
        stream._event_ch.close()

        await stream.aclose()

        assert transport_closed.is_set()
    finally:
        if not stream._task.done():
            await stream.aclose()
        await provider.aclose()


async def test_aws_stream_gives_each_attempt_its_own_crt_transport(
    monkeypatch: pytest.MonkeyPatch,
):
    closed: list[Any] = []
    crt_close = aws_stt.AWSCRTHTTPClient.close

    async def tracking_close(self: Any) -> None:
        closed.append(self)
        await crt_close(self)

    monkeypatch.setattr(aws_stt.AWSCRTHTTPClient, "close", tracking_close)

    provider, stream, transcribe_stream = _make_stream(
        monkeypatch,
        output_error=aws_stt.BadRequestException(
            "Your request timed out because no new audio was received for 15 seconds."
        ),
        max_retry=1,
    )

    try:
        stream.push_frame(_frame(100))
        await asyncio.wait_for(transcribe_stream.restarted.wait(), timeout=1.0)

        first, second = transcribe_stream.configs
        # StartStreamTranscription is bidirectional, which only the CRT transport carries
        assert isinstance(first.transport, aws_stt.AWSCRTHTTPClient)
        # the pooled connection dies with the idle-timed-out stream, so a restart needs its own
        assert second.transport is not first.transport
        assert second.transport is stream._http_client
        assert closed == [first.transport]
    finally:
        await stream.aclose()
        await provider.aclose()

    assert closed == [first.transport, second.transport]


@pytest.mark.no_concurrent
async def test_aws_transcript_after_idle_restart_uses_new_audio_offset(
    monkeypatch: pytest.MonkeyPatch,
):
    now = 100.0
    monkeypatch.setattr(time, "time", lambda: now)
    provider, stream, transcribe_stream = _make_stream(
        monkeypatch,
        output_error=aws_stt.BadRequestException(
            "Your request timed out because no new audio was received for 15 seconds."
        ),
        max_retry=1,
    )

    try:
        stream.push_frame(_frame(100))
        await asyncio.wait_for(transcribe_stream.restarted.wait(), timeout=1.0)

        now = 120.0
        transcribe_stream.input_stream.event_sent.clear()
        stream.push_frame(_frame(100))
        await asyncio.wait_for(transcribe_stream.input_stream.event_sent.wait(), timeout=1.0)

        result = SimpleNamespace(
            start_time=0.0,
            end_time=0.1,
            is_partial=False,
            language_code="en-US",
            alternatives=[SimpleNamespace(transcript="hello", items=[])],
        )
        stream._process_transcript_event(
            SimpleNamespace(transcript=SimpleNamespace(results=[result]))
        )
        async with asyncio.timeout(1.0):
            async for event in stream:
                if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
                    assert event.alternatives[0].end_time == pytest.approx(20.1)
                    break
            else:
                pytest.fail("No FINAL_TRANSCRIPT from the restarted stream")
    finally:
        await stream.aclose()
        await provider.aclose()


@pytest.mark.virtual_time
async def test_aws_stream_accepts_audio_after_repeated_idle_timeouts(monkeypatch):
    provider, stream, transport = _make_stream(monkeypatch, max_retry=1)
    errors = []
    provider.on("error", errors.append)
    original_anext = _FakeOutputStream.__anext__
    frame = _frame(100)

    async def receive(output):
        if len(transport.configs) <= 2:
            await asyncio.sleep(15)
            raise aws_stt.BadRequestException(
                "Your request timed out because no new audio was received for 15 seconds."
            )
        stream.push_frame(frame)
        stream.end_input()
        return await original_anext(output)

    monkeypatch.setattr(_FakeOutputStream, "__anext__", receive)
    try:
        events = [event async for event in stream]
        assert any(event.type == stt.SpeechEventType.RECOGNITION_USAGE for event in events)
        assert [event.value.audio_chunk for event in transport.input_stream.events] == [
            frame.data.tobytes(),
            b"",
        ]
        assert not errors
    finally:
        await stream.aclose()
        await provider.aclose()


@pytest.mark.parametrize("processing", [False, True])
async def test_idle_timeouts_obey_retry_limit(monkeypatch, processing):
    provider, stream, transport = _make_stream(monkeypatch, max_retry=2)
    stream._num_retries = 2

    async def output_events():
        if processing and len(transport.configs) == 1:
            yield SimpleNamespace(value=aws_stt.TranscriptEvent())
        raise aws_stt.BadRequestException("Your request timed out because no audio was received")

    async def await_output():
        return None, output_events()

    monkeypatch.setattr(transport, "await_output", await_output)
    try:
        with pytest.raises(APIConnectionError):
            await asyncio.wait_for(stream._task, 1)
        assert len(transport.configs) == (3 if processing else 1)
    finally:
        await stream.aclose()
        await provider.aclose()


@pytest.mark.virtual_time
async def test_aws_stream_times_out_when_recently_sent_audio_is_not_received(monkeypatch):
    provider, stream, transport = _make_stream(monkeypatch)

    async def receive(output):
        await asyncio.sleep(14)
        stream.push_frame(_frame(100))
        await transport.input_stream.event_sent.wait()
        await asyncio.sleep(1)
        raise aws_stt.BadRequestException(
            "Your request timed out because no new audio was received for 15 seconds."
        )

    monkeypatch.setattr(_FakeOutputStream, "__anext__", receive)
    try:
        with pytest.raises(APIConnectionError, match="AWS Transcribe stream timed out"):
            async for _ in stream:
                pass
        assert len(transport.configs) == 1
    finally:
        await stream.aclose()
        await provider.aclose()


async def test_bad_request_preserves_details_without_retrying(monkeypatch):
    detail = "The specified vocabulary does not exist"
    provider, stream, transport = _make_stream(
        monkeypatch, output_error=aws_stt.BadRequestException(detail), max_retry=2
    )
    errors = []
    provider.on("error", errors.append)
    try:
        with pytest.raises(APIStatusError) as failure:
            async for _ in stream:
                pass
        assert failure.value.status_code == 400
        assert failure.value.body == detail
        assert not failure.value.retryable
        assert len(transport.configs) == 1
        assert errors and not errors[-1].recoverable
    finally:
        await stream.aclose()
        await provider.aclose()


@pytest.mark.parametrize(
    ("error", "status_code", "retryable"),
    [
        ("InternalFailureException", 500, True),
        ("ServiceUnavailableException", 503, True),
        ("LimitExceededException", 429, True),
        ("ConflictException", 400, False),
    ],
)
async def test_service_error_obeys_retry_policy(monkeypatch, error, status_code, retryable):
    from aws_sdk_transcribe_streaming import models

    provider, stream, transport = _make_stream(
        monkeypatch, output_error=getattr(models, error)("detail"), max_retry=2
    )
    errors = []
    provider.on("error", errors.append)
    try:
        if retryable:
            # the fake error is one-shot, so the retry recovers
            await asyncio.wait_for(transport.restarted.wait(), 1)
            assert errors[0].recoverable
        else:
            with pytest.raises(APIStatusError):
                async for _ in stream:
                    pass
            assert len(transport.configs) == 1
            assert not errors[0].recoverable
        assert errors[0].error.status_code == status_code
        assert errors[0].error.body == "detail"
        assert errors[0].error.retryable is retryable
    finally:
        await stream.aclose()
        await provider.aclose()


@pytest.mark.parametrize(
    ("kwargs", "status_code", "retryable"),
    [
        ({"fault": "client"}, 400, False),
        ({"fault": "server"}, 500, True),
        ({"fault": "client", "is_throttling_error": True}, 429, True),
        ({"fault": "client", "is_timeout_error": True}, 408, True),
    ],
)
async def test_unmodeled_call_error_obeys_retry_policy(monkeypatch, kwargs, status_code, retryable):
    from smithy_core.exceptions import CallError

    provider, stream, transport = _make_stream(
        monkeypatch, output_error=CallError("detail", **kwargs), max_retry=2
    )
    errors = []
    provider.on("error", errors.append)
    try:
        if retryable:
            # the fake error is one-shot, so the retry recovers
            await asyncio.wait_for(transport.restarted.wait(), 1)
            assert errors[0].recoverable
        else:
            with pytest.raises(APIStatusError):
                async for _ in stream:
                    pass
            assert len(transport.configs) == 1
            assert not errors[0].recoverable
        assert errors[0].error.status_code == status_code
        assert errors[0].error.body == "detail"
        assert errors[0].error.retryable is retryable
    finally:
        await stream.aclose()
        await provider.aclose()


async def test_input_stream_closed_when_await_output_fails(monkeypatch):
    provider, stream, transport = _make_stream(monkeypatch, max_retry=0)

    async def failing_await_output():
        raise aws_stt.BadRequestException(
            "Your request timed out because no new audio was received for 15 seconds."
        )

    monkeypatch.setattr(transport, "await_output", failing_await_output)
    try:
        with pytest.raises(APIConnectionError):
            await asyncio.wait_for(stream._task, 1)
        assert transport.input_stream.closed.is_set()
    finally:
        await stream.aclose()
        await provider.aclose()
