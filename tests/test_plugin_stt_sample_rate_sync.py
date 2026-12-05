from __future__ import annotations

import importlib

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("plugin", "cls"),
    [
        ("deepgram", "STT"),
        ("deepgram", "STTv2"),
        ("gladia", "STT"),
        ("xai", "STT"),
        ("smallestai", "STT"),
    ],
)
async def test_update_options_keeps_live_stream_sample_rate(plugin: str, cls: str) -> None:
    """A live stream resamples to the rate it was created with, so it must keep announcing it."""
    stt_cls = getattr(importlib.import_module(f"livekit.plugins.{plugin}"), cls)
    stt = stt_cls(api_key="test-key", sample_rate=16000, http_session=object())
    stream = stt.stream()
    try:
        stt.update_options(sample_rate=8000)
        assert stream._opts.sample_rate == stream._needed_sr
    finally:
        await stream.aclose()
        await stt.aclose()
