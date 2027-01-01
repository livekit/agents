import asyncio

import pytest

from livekit.plugins.upliftai import TTS

pytestmark = pytest.mark.plugin("upliftai")


class _FakeClient:
    """Stands in for the socket.io client and answers every request with the same audio."""

    def __init__(self, audio: bytes) -> None:
        self._audio = audio

    async def synthesize(self, text: str, request_id: str | None = None) -> asyncio.Queue:
        queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        queue.put_nowait(self._audio)
        queue.put_nowait(None)
        return queue

    async def disconnect(self) -> None:
        pass


def test_reports_provider():
    assert TTS(api_key="test-key").provider == "UpliftAI"


def test_sample_rate_follows_output_format():
    assert TTS(api_key="test-key").sample_rate == 22050

    tts = TTS(api_key="test-key", output_format="ULAW_8000_8")
    assert tts.sample_rate == 8000

    tts.update_options(output_format="MP3_22050_32")
    assert tts._opts.sample_rate == 22050
    assert tts.sample_rate == 22050

    tts.update_options(output_format="ULAW_8000_8")
    assert tts._opts.sample_rate == 8000
    assert tts.sample_rate == 8000


async def test_ulaw_plays_at_its_own_speed():
    tts = TTS(api_key="test-key", output_format="ULAW_8000_8")
    # one second of 8 kHz mu-law
    tts._client = _FakeClient(bytes(range(256)) * 31 + bytes(64))

    frames = [ev.frame async for ev in tts.synthesize("hello")]
    await tts.aclose()

    assert {f.sample_rate for f in frames} == {8000}
    assert sum(f.samples_per_channel for f in frames) == 8000
