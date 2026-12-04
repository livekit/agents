"""Tests for the WellSaid Labs TTS plugin, against a local server that speaks its HTTP API.

The fake server answers ``POST /v1/tts/stream`` the way WellSaid does: a chunked MP3 body on
success, or a JSON ``{"message": ..., "http_status_code": ...}`` body on failure.
"""

from __future__ import annotations

import asyncio
import io
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any
from unittest.mock import patch

import aiohttp
import av
import numpy as np
import pytest
from aiohttp import web

from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError

pytestmark = pytest.mark.unit

API_KEY = "wsl_test_key"
NO_RETRY = APIConnectOptions(max_retry=0, timeout=5)
MP3_RATE = 44100
MP3_SECONDS = 0.25


def _encode_mp3() -> bytes:
    samples = int(MP3_RATE * MP3_SECONDS)
    tone = (8000 * np.sin(2 * np.pi * 440 * np.arange(samples) / MP3_RATE)).astype(np.int16)
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp3") as container:
        stream = container.add_stream("mp3", rate=MP3_RATE)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(tone[None, :], format="s16", layout="mono")
        frame.sample_rate = MP3_RATE
        frame.pts = 0
        frame.time_base = Fraction(1, MP3_RATE)
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return buffer.getvalue()


MP3 = _encode_mp3()


@dataclass
class FakeWellSaid:
    base_url: str = ""
    requests: list[dict[str, Any]] = field(default_factory=list)
    headers: list[dict[str, str]] = field(default_factory=list)
    status: int = 200
    drop: bool = False
    trickle: bool = False
    disconnected: asyncio.Event = field(default_factory=asyncio.Event)


@pytest.fixture
async def server() -> AsyncIterator[FakeWellSaid]:
    fake = FakeWellSaid()

    async def render(request: web.Request) -> web.StreamResponse:
        fake.headers.append(dict(request.headers))
        fake.requests.append(await request.json())
        if fake.drop:
            assert request.transport is not None
            request.transport.close()
            return web.Response()
        if fake.status != 200:
            return web.json_response(
                {"message": "Unauthorized", "http_status_code": fake.status},
                status=fake.status,
                headers={"X-Gravitee-Request-Id": "req-123"},
            )
        resp = web.StreamResponse(headers={"Content-Type": "audio/mpeg"})
        await resp.prepare(request)
        try:
            if fake.trickle:  # keep streaming until the client goes away
                while True:
                    await resp.write(MP3[:256])
                    await asyncio.sleep(0.005)
            half = len(MP3) // 2
            await resp.write(MP3[:half])
            await resp.write(MP3[half:])
            await resp.write_eof()
        except ConnectionResetError:
            fake.disconnected.set()
        return resp

    app = web.Application()
    app.router.add_post("/v1/tts/stream", render)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    fake.base_url = f"http://127.0.0.1:{port}/v1"
    try:
        yield fake
    finally:
        await runner.cleanup()


@pytest.fixture
async def session() -> AsyncIterator[aiohttp.ClientSession]:
    async with aiohttp.ClientSession() as s:
        yield s


def _tts(server: FakeWellSaid, session: aiohttp.ClientSession, **kwargs: Any):  # type: ignore[no-untyped-def]
    from livekit.plugins.wellsaid import TTS

    return TTS(api_key=API_KEY, base_url=server.base_url, http_session=session, **kwargs)


async def _duration(stream: Any) -> float:
    total = 0.0
    async with stream:
        async for ev in stream:
            assert ev.frame.sample_rate == 24000
            assert ev.frame.num_channels == 1
            total += ev.frame.duration
    return total


# ---- configuration ------------------------------------------------------------------------


def test_requires_api_key() -> None:
    from livekit.plugins.wellsaid import TTS

    with patch.dict("os.environ", {}, clear=True):
        with pytest.raises(ValueError, match="WELLSAID_API_KEY"):
            TTS()


def test_defaults_and_env_key() -> None:
    from livekit.plugins.wellsaid import TTS

    with patch.dict("os.environ", {"WELLSAID_API_KEY": "from_env"}):
        tts = TTS()
    assert tts._opts.api_key == "from_env"
    assert tts.provider == "WellSaid Labs"
    assert tts.model == "unknown"
    assert tts.capabilities.streaming is False
    assert (tts.sample_rate, tts.num_channels) == (24000, 1)


def test_split_text_prefers_sentence_then_word_boundaries() -> None:
    from livekit.plugins.wellsaid.tts import _split_text

    assert _split_text("  ", 10) == []
    assert _split_text("One. Two three.", 10) == ["One.", "Two three."]
    assert _split_text("alpha beta gamma", 11) == ["alpha beta", "gamma"]
    assert _split_text("abcdefghij", 4) == ["abcd", "efgh", "ij"]
    parts = _split_text("Sentence number one. " * 120, 1000)
    assert all(len(p) <= 1000 and p.endswith(".") for p in parts)
    assert " ".join(parts) == ("Sentence number one. " * 120).strip()


# ---- synthesis ----------------------------------------------------------------------------


async def test_renders_mp3_as_resampled_frames(
    server: FakeWellSaid, session: aiohttp.ClientSession
) -> None:
    tts = _tts(server, session, speaker_id=42)

    duration = await _duration(tts.synthesize("Hello there.", conn_options=NO_RETRY))

    assert duration == pytest.approx(MP3_SECONDS, abs=0.06)
    assert server.requests == [{"text": "Hello there.", "speaker_id": "42"}]
    assert server.headers[0]["X-Api-Key"] == API_KEY
    assert server.headers[0]["Accept"] == "audio/mpeg"


async def test_update_options_applies_to_next_request(
    server: FakeWellSaid, session: aiohttp.ClientSession
) -> None:
    tts = _tts(server, session, model="legacy")
    await _duration(tts.synthesize("First.", conn_options=NO_RETRY))
    tts.update_options(speaker_id=7, model="caruso")
    await _duration(tts.synthesize("Second.", conn_options=NO_RETRY))

    assert server.requests == [
        {"text": "First.", "speaker_id": "3", "model": "legacy"},
        {"text": "Second.", "speaker_id": "7", "model": "caruso"},
    ]
    assert tts.model == "caruso"


async def test_long_text_is_split_across_requests(
    server: FakeWellSaid, session: aiohttp.ClientSession
) -> None:
    text = "This sentence is exactly forty chars...  " * 60
    tts = _tts(server, session)

    duration = await _duration(tts.synthesize(text, conn_options=NO_RETRY))

    sent = [r["text"] for r in server.requests]
    assert len(sent) == 3
    assert all(len(t) <= 1000 for t in sent)
    assert duration == pytest.approx(3 * MP3_SECONDS, abs=0.1)


# ---- failures -----------------------------------------------------------------------------


@pytest.mark.parametrize(("status", "retryable"), [(401, False), (429, True), (508, True)])
async def test_http_errors_map_to_api_status_error(
    server: FakeWellSaid, session: aiohttp.ClientSession, status: int, retryable: bool
) -> None:
    server.status = status
    tts = _tts(server, session)

    with pytest.raises(APIStatusError) as exc_info:
        await _duration(tts.synthesize("Hello.", conn_options=NO_RETRY))

    err = exc_info.value
    assert err.status_code == status
    assert err.retryable is retryable
    assert err.request_id == "req-123"
    assert API_KEY not in str(err)


async def test_dropped_connection_raises_connection_error(
    server: FakeWellSaid, session: aiohttp.ClientSession
) -> None:
    server.drop = True
    tts = _tts(server, session)

    with pytest.raises(APIConnectionError) as exc_info:
        await _duration(tts.synthesize("Hello.", conn_options=NO_RETRY))
    assert API_KEY not in str(exc_info.value)


async def test_close_mid_render_drops_the_request(
    server: FakeWellSaid, session: aiohttp.ClientSession
) -> None:
    server.trickle = True
    tts = _tts(server, session)
    stream = tts.synthesize("Hello.", conn_options=NO_RETRY)

    while not server.requests:
        await asyncio.sleep(0.005)
    await stream.aclose()

    await asyncio.wait_for(server.disconnected.wait(), timeout=1)
