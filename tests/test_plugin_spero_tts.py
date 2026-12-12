"""Unit tests for the Spero Audio TTS plugin against a local aiohttp server."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError, tokenize, tts
from livekit.plugins import spero
from livekit.plugins.spero.tts import _split_streaming_text

pytestmark = [pytest.mark.unit, pytest.mark.no_concurrent]

API_KEY = "test-spero-key"
NO_RETRY = APIConnectOptions(max_retry=0, timeout=5.0)
ONE_RETRY = APIConnectOptions(max_retry=1, timeout=5.0)
PCM_24K = b"\x01\x02\x03\x04" * 2400  # 0.2 s of 24 kHz mono PCM16

Reply = Callable[[web.Request], Awaitable[web.StreamResponse]]


@pytest.fixture(autouse=True)
def _no_retry_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(APIConnectOptions, "_interval_for_retry", lambda self, n: 0.0)


class _FakeSperoTTS:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.reply: Reply = _stream_pcm

    async def speech(self, request: web.Request) -> web.StreamResponse:
        raw = await request.read()
        self.requests.append(
            {
                "headers": dict(request.headers),
                "json": json.loads(raw),
            }
        )
        return await self.reply(request)


async def _stream_pcm(request: web.Request) -> web.StreamResponse:
    response = web.StreamResponse(headers={"Content-Type": "audio/pcm"})
    await response.prepare(request)
    await response.write(PCM_24K[:4095])
    await asyncio.sleep(0.01)
    await response.write(PCM_24K[4095:])
    await response.write_eof()
    return response


@pytest.fixture
async def server() -> AsyncIterator[tuple[_FakeSperoTTS, str]]:
    fake = _FakeSperoTTS()
    app = web.Application()
    app.router.add_post("/v1/audio/speech", fake.speech)
    srv = TestServer(app)
    await srv.start_server()
    try:
        yield fake, str(srv.make_url("/v1"))
    finally:
        await srv.close()


@pytest.fixture
async def http() -> AsyncIterator[aiohttp.ClientSession]:
    session = aiohttp.ClientSession()
    try:
        yield session
    finally:
        await session.close()


def _make_tts(http: aiohttp.ClientSession, base_url: str, **kwargs: Any) -> spero.TTS:
    return spero.TTS(api_key=API_KEY, base_url=base_url, http_session=http, **kwargs)


async def _synthesize(
    provider: spero.TTS, text: str, conn_options: APIConnectOptions = NO_RETRY
) -> bytes:
    audio = bytearray()
    async with provider.synthesize(text, conn_options=conn_options) as stream:
        async for event in stream:
            assert event.frame.sample_rate == provider.sample_rate
            assert event.frame.num_channels == 1
            audio += bytes(event.frame.data)
    return bytes(audio)


def test_construction_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPERO_API_KEY", raising=False)
    with pytest.raises(ValueError, match="SPERO_API_KEY"):
        spero.TTS()

    monkeypatch.setenv("SPERO_API_KEY", "env-key")
    provider = spero.TTS()
    assert provider.model == "spero-v1"
    assert provider.provider == "Spero Audio"
    assert provider.sample_rate == 24000
    assert provider.num_channels == 1
    assert provider.capabilities.streaming is False
    assert provider._opts.voice == "spero-f1"
    assert provider._opts.stream is True

    with pytest.raises(ValueError, match="speed"):
        spero.TTS(api_key="k", speed=1.5)
    with pytest.raises(ValueError, match="speed"):
        spero.TTS(api_key="k", stream=True, speed=1.05)
    with pytest.raises(ValueError, match="sample_rate"):
        spero.TTS(api_key="k", sample_rate=44100)
    with pytest.raises(ValueError, match="sample_rate"):
        spero.TTS(api_key="k", stream=True, sample_rate=16000)
    with pytest.raises(ValueError, match="response_format"):
        spero.TTS(api_key="k", stream=True, response_format="mp3")
    with pytest.raises(ValueError, match="response_format"):
        spero.TTS(api_key="k", response_format="aac")


async def test_streaming_tts_24khz_pcm_and_headers(
    server: Any, http: aiohttp.ClientSession
) -> None:
    fake, base = server
    provider = _make_tts(http, base, voice="spero-m1", zero_data_retention=True)
    audio = await _synthesize(provider, "Hello from Spero.")

    assert audio[: len(PCM_24K)] == PCM_24K
    assert not any(audio[len(PCM_24K) :])

    req = fake.requests[0]
    assert req["headers"]["Authorization"] == f"Bearer {API_KEY}"
    assert req["headers"]["Content-Type"] == "application/json"
    assert req["headers"]["X-Data-Retention"] == "zero"
    assert req["json"] == {
        "model": "spero-v1",
        "input": "Hello from Spero.",
        "voice": "spero-m1",
        "response_format": "pcm",
        "stream": True,
    }
    assert "speed" not in req["json"]
    assert "sample_rate" not in req["json"]


async def test_streaming_tts_splits_paragraphs_and_long_text(
    server: Any, http: aiohttp.ClientSession
) -> None:
    fake, base = server
    long_sentence = ("word " * 140).strip() + "."
    text = f"First paragraph.\n\n{long_sentence}"
    pieces = _split_streaming_text(text)
    assert len(pieces) >= 3
    assert all(len(p) <= 600 and "\n" not in p for p in pieces)

    provider = _make_tts(http, base)
    await _synthesize(provider, text)

    sent_inputs = [r["json"]["input"] for r in fake.requests]
    assert sent_inputs == pieces
    assert all(r["json"]["stream"] is True for r in fake.requests)
    assert all("speed" not in r["json"] and "sample_rate" not in r["json"] for r in fake.requests)


async def test_file_mode_includes_speed_and_sample_rate(
    server: Any, http: aiohttp.ClientSession
) -> None:
    fake, base = server
    provider = _make_tts(
        http,
        base,
        voice="spero-f1",
        response_format="pcm",
        stream=False,
        speed=1.05,
        sample_rate=16000,
    )
    await _synthesize(provider, "File mode request.")

    req = fake.requests[0]
    assert "X-Data-Retention" not in req["headers"]
    assert req["json"] == {
        "model": "spero-v1",
        "input": "File mode request.",
        "voice": "spero-f1",
        "response_format": "pcm",
        "stream": False,
        "speed": 1.05,
        "sample_rate": 16000,
    }


async def test_stream_adapter_compatibility(server: Any, http: aiohttp.ClientSession) -> None:
    fake, base = server
    provider = _make_tts(http, base)
    adapter = tts.StreamAdapter(
        tts=provider,
        sentence_tokenizer=tokenize.basic.SentenceTokenizer(),
    )

    audio = bytearray()
    async with adapter.stream() as stream:
        stream.push_text("Hello there, welcome to Spero Audio! ")
        stream.push_text("How can I help you today?")
        stream.end_input()
        async for ev in stream:
            assert ev.frame.sample_rate == 24000
            audio += bytes(ev.frame.data)

    await adapter.aclose()
    assert len(audio) >= len(PCM_24K) * 2
    assert [r["json"]["input"] for r in fake.requests] == [
        "Hello there, welcome to Spero Audio!",
        "How can I help you today?",
    ]


async def test_error_mapping_and_retry(server: Any, http: aiohttp.ClientSession) -> None:
    fake, base = server

    async def reject(_request: web.Request) -> web.Response:
        return web.json_response({"error": {"message": "Invalid voice"}}, status=400)

    fake.reply = reject
    with pytest.raises(APIStatusError) as exc_info:
        await _synthesize(_make_tts(http, base), "Hi.", ONE_RETRY)

    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False
    assert "Invalid voice" in exc_info.value.message
    assert API_KEY not in str(exc_info.value)
    assert len(fake.requests) == 1

    fake.requests.clear()

    async def rate_limit_once(request: web.Request) -> web.StreamResponse:
        if len(fake.requests) == 1:
            return web.json_response({"error": {"message": "Too many requests"}}, status=429)
        return await _stream_pcm(request)

    fake.reply = rate_limit_once
    audio = await _synthesize(_make_tts(http, base), "Retry me.", ONE_RETRY)
    assert audio[: len(PCM_24K)] == PCM_24K
    assert len(fake.requests) == 2


async def test_early_stream_close_raises_connection_error(
    server: Any, http: aiohttp.ClientSession
) -> None:
    fake, base = server

    async def cut_off(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "audio/pcm"})
        await response.prepare(request)
        await response.write(PCM_24K[:1024])
        await asyncio.sleep(0.01)
        assert request.transport is not None
        request.transport.close()
        return response

    fake.reply = cut_off
    with pytest.raises(APIConnectionError, match="ended early"):
        await _synthesize(_make_tts(http, base), "Cut off.")
