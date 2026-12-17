from __future__ import annotations

import asyncio

import pytest

from livekit.agents import DEFAULT_API_CONNECT_OPTIONS
from livekit.agents.metrics import TTSMetrics

from .fake_tts import FakeTTS, FakeTTSResponse

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]


def _collect(tts: FakeTTS) -> list[TTSMetrics]:
    collected: list[TTSMetrics] = []
    tts.on("metrics_collected", collected.append)
    return collected


async def test_cancelled_stream_emits_cancelled_metrics() -> None:
    tts = FakeTTS(
        fake_responses=[
            FakeTTSResponse(input="hello world", audio_duration=1.0, ttfb=10, duration=10)
        ]
    )
    collected = _collect(tts)

    stream = tts.stream()
    stream.push_text("hello world")
    stream.flush()
    await asyncio.sleep(1)
    await stream.aclose()

    assert len(collected) == 1
    assert collected[0].cancelled is True
    assert collected[0].characters_count == len("hello world")
    assert collected[0].ttfb == -1


async def test_completed_stream_emits_once() -> None:
    tts = FakeTTS(fake_audio_duration=1.0)
    collected = _collect(tts)

    stream = tts.stream()
    stream.push_text("hello world")
    stream.end_input()
    async for _ in stream:
        pass
    await stream.aclose()

    assert len(collected) == 1
    assert collected[0].cancelled is False
    assert collected[0].characters_count == len("hello world")


class _StreamOnlyTTS(FakeTTS):
    def synthesize(self, text, *, conn_options=DEFAULT_API_CONNECT_OPTIONS):
        return self._synthesize_with_stream(text, conn_options=conn_options)


async def test_synthesize_from_stream_emits_once() -> None:
    tts = _StreamOnlyTTS(fake_audio_duration=1.0)
    collected = _collect(tts)

    async with tts.synthesize("hello world") as chunked:
        async for _ in chunked:
            pass

    assert len(collected) == 1
    assert collected[0].characters_count == len("hello world")


async def test_empty_stream_emits_nothing() -> None:
    tts = FakeTTS(fake_audio_duration=1.0)
    collected = _collect(tts)

    stream = tts.stream()
    await stream.aclose()

    assert collected == []
