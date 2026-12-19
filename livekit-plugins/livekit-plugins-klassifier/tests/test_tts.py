import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError
from livekit.plugins import klassifier
from livekit.plugins.klassifier.tts import sniff_mime_type

from .conftest import make_wav

NO_RETRY = APIConnectOptions(max_retry=0, retry_interval=0, timeout=5)


async def _serve(handler):
    app = web.Application()
    app.router.add_post("/klassifier/tts/generate-stream", handler)
    server = TestServer(app)
    await server.start_server()
    return server


@pytest.fixture
async def http():
    async with aiohttp.ClientSession() as session:
        yield session


async def test_synthesize_streamed_wav_is_resampled(http):
    seen = {}
    wav = make_wav(0.5, sample_rate=16000, streaming_header=True)

    async def handler(request: web.Request) -> web.StreamResponse:
        seen["key"] = request.headers.get("NEV-API-KEY")
        seen["body"] = await request.json()
        resp = web.StreamResponse(headers={"Content-Type": "application/octet-stream"})
        await resp.prepare(request)
        for i in range(0, len(wav), 1000):  # chunked, header split across writes
            await resp.write(wav[i : i + 1000])
        await resp.write_eof()
        return resp

    server = await _serve(handler)
    try:
        tts = klassifier.TTS(
            voice="sarah",
            language="en-US",
            speed=1.1,
            api_key="test-key",
            base_url=str(server.make_url("/klassifier")),
            http_session=http,
        )
        frame = await tts.synthesize("hello. how are you?", conn_options=NO_RETRY).collect()
    finally:
        await server.close()

    assert seen["key"] == "test-key"
    assert seen["body"] == {
        "text": "hello. how are you?",
        "voice": "sarah",
        "target_language": "en-US",
        "tts_type": "voicifier",
        "speed": 1.1,
    }
    assert frame.sample_rate == 24000
    assert frame.num_channels == 1
    assert frame.duration == pytest.approx(0.5, abs=0.03)


async def test_client_error_is_not_retried(http):
    calls = 0

    async def handler(request: web.Request) -> web.Response:
        nonlocal calls
        calls += 1
        return web.Response(status=402, text="no credit")

    server = await _serve(handler)
    try:
        tts = klassifier.TTS(
            api_key="k", base_url=str(server.make_url("/klassifier")), http_session=http
        )
        with pytest.raises(APIStatusError) as err:
            await tts.synthesize(
                "hi", conn_options=APIConnectOptions(max_retry=2, retry_interval=0)
            ).collect()
    finally:
        await server.close()
    assert err.value.status_code == 402
    assert not err.value.retryable
    assert calls == 1


async def test_server_error_is_retried(http):
    calls = 0
    wav = make_wav(0.2)

    async def handler(request: web.Request) -> web.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return web.Response(status=500, text="boom")
        return web.Response(body=wav, content_type="application/octet-stream")

    server = await _serve(handler)
    try:
        tts = klassifier.TTS(
            api_key="k", base_url=str(server.make_url("/klassifier")), http_session=http
        )
        frame = await tts.synthesize(
            "hi", conn_options=APIConnectOptions(max_retry=2, retry_interval=0)
        ).collect()
    finally:
        await server.close()
    assert calls == 2
    assert frame.duration == pytest.approx(0.2, abs=0.03)


async def test_empty_answer_is_a_connection_error(http):
    async def handler(request: web.Request) -> web.Response:
        return web.Response(body=b"", content_type="application/octet-stream")

    server = await _serve(handler)
    try:
        tts = klassifier.TTS(
            api_key="k", base_url=str(server.make_url("/klassifier")), http_session=http
        )
        with pytest.raises(APIConnectionError):
            await tts.synthesize("hi", conn_options=NO_RETRY).collect()
    finally:
        await server.close()


def test_sniff_mime_type():
    assert sniff_mime_type(make_wav(0.01)[:12]) == "audio/wav"
    assert sniff_mime_type(b"ID3\x04\x00\x00\x00\x00\x00\x00\x00\x00") == "audio/mpeg"
    assert sniff_mime_type(b"\xff\xfb\x90\x64" + b"\x00" * 8) == "audio/mpeg"
    assert sniff_mime_type(b"OggS" + b"\x00" * 8) == "audio/ogg"
    assert sniff_mime_type(b"\x00" * 12, "audio/aac") == "audio/aac"
    assert sniff_mime_type(b"\x00" * 12, "application/octet-stream") == "application/octet-stream"


def test_update_options():
    tts = klassifier.TTS(api_key="k")
    tts.update_options(voice="john", language="tr-TR", speed=0.9)
    assert (tts._opts.voice, tts._opts.language, tts._opts.speed) == ("john", "tr-TR", 0.9)
