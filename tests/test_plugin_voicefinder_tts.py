from __future__ import annotations

import contextlib
import struct
from collections.abc import AsyncIterator
from typing import Any

import aiohttp
import pytest
from aiohttp import web

from livekit.agents import APIConnectionError, APIConnectOptions, APIError, APIStatusError
from livekit.plugins import voicefinder
from livekit.plugins.voicefinder._wav import WavFormatError, WavParser

pytestmark = pytest.mark.unit

NO_RETRY = APIConnectOptions(max_retry=0, timeout=2.0)
PCM = bytes(range(256)) * 15  # 3840 bytes: 80 ms of 16-bit mono at 24 kHz


def _chunk(chunk_id: bytes, payload: bytes) -> bytes:
    return (
        chunk_id
        + struct.pack("<I", len(payload))
        + payload
        + (b"\x00" if len(payload) & 1 else b"")
    )


PCM_GUID = bytes.fromhex("0100000000001000800000aa00389b71")
FLOAT_GUID = bytes.fromhex("0300000000001000800000aa00389b71")


def make_wav(
    pcm: bytes,
    *,
    sample_rate: int = 24000,
    channels: int = 1,
    bits: int = 16,
    extra: bool = True,
    subformat: bytes | None = None,
    data_size: int | None = None,
) -> bytes:
    """A WAV file shaped like the API's: an odd-sized chunk before `data` and a C2PA manifest after.

    `subformat` writes a WAVE_FORMAT_EXTENSIBLE header with that SubFormat GUID; `data_size`
    overrides the size the `data` chunk announces."""
    block = channels * bits // 8
    tag = 1 if subformat is None else 0xFFFE
    fmt = struct.pack("<HHIIHH", tag, channels, sample_rate, sample_rate * block, block, bits)
    if subformat is not None:
        fmt += struct.pack("<HHI", 22, bits, 0x4) + subformat
    body = b"WAVE" + _chunk(b"fmt ", fmt)
    if extra:
        body += _chunk(b"LIST", b"INFOodd")
    if data_size is None:
        body += _chunk(b"data", pcm)
    else:
        body += b"data" + struct.pack("<I", data_size) + pcm
    if extra:
        body += _chunk(b"C2PA", b"\xff" * 1001)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _short_extensible_wav(pcm: bytes) -> bytes:
    """WAVE_FORMAT_EXTENSIBLE whose fmt chunk stops before the SubFormat GUID."""
    fmt = struct.pack("<HHIIHHH", 0xFFFE, 1, 24000, 48000, 2, 16, 0)
    body = b"WAVE" + _chunk(b"fmt ", fmt) + _chunk(b"data", pcm)
    return b"RIFF" + struct.pack("<I", len(body)) + body


class FakeVoicefinder:
    """A minimal `POST /v1/text-to-speech/{voice_id}/stream` that writes its WAV in small pieces."""

    def __init__(
        self, *, body: bytes | None = None, status: int = 200, error_code: str = ""
    ) -> None:
        self.body = make_wav(PCM) if body is None else body
        self.status = status
        self.error_code = error_code
        self.requests: list[dict[str, Any]] = []

    async def post(self, request: web.Request) -> web.StreamResponse:
        self.requests.append(
            {
                "voice": request.match_info["voice"],
                "query": dict(request.query),
                "api_key": request.headers.get("xi-api-key"),
                "json": await request.json(),
            }
        )
        if self.status != 200:
            return web.json_response(
                {
                    "error": {"status": self.status, "message": "The text was: secret"},
                    "detail": {"code": self.error_code, "message": "The text was: secret"},
                },
                status=self.status,
                headers={"request-id": "req_123"},
            )
        resp = web.StreamResponse(headers={"Content-Type": "audio/wav", "request-id": "req_123"})
        await resp.prepare(request)
        for i in range(0, len(self.body), 333):
            await resp.write(self.body[i : i + 333])
        return resp


@contextlib.asynccontextmanager
async def serve(fake: FakeVoicefinder, **kwargs: Any) -> AsyncIterator[voicefinder.TTS]:
    app = web.Application()
    app.router.add_post("/v1/text-to-speech/{voice}/stream", fake.post)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    async with aiohttp.ClientSession() as session:
        tts = voicefinder.TTS(
            api_key="vf_test",
            base_url=f"http://127.0.0.1:{port}/v1",
            http_session=session,
            **kwargs,
        )
        try:
            yield tts
        finally:
            await tts.aclose()
            await runner.cleanup()


async def _synthesize(tts: voicefinder.TTS, text: str) -> tuple[bytes, set[int]]:
    pcm = b""
    rates: set[int] = set()
    async with tts.synthesize(text, conn_options=NO_RETRY) as stream:
        async for ev in stream:
            pcm += bytes(ev.frame.data.cast("b"))
            rates.add(ev.frame.sample_rate)
    return pcm, rates


async def test_plays_only_the_data_chunk() -> None:
    fake = FakeVoicefinder()
    async with serve(fake) as tts:
        pcm, rates = await _synthesize(tts, "Hello there.")
    assert pcm[: len(PCM)] == PCM  # the C2PA manifest is never played
    assert not any(pcm[len(PCM) :])  # anything after it is the emitter's silence padding
    assert rates == {24000}
    (req,) = fake.requests
    assert req["voice"] == "ece473e1-5f02-44b3-9042-3f25d79f6679"
    assert req["query"] == {"output_format": "wav_24000"}
    assert req["api_key"] == "vf_test"
    assert req["json"] == {"text": "Hello there.", "model_id": "voyager-1"}


async def test_options_and_updates_reach_the_request() -> None:
    fake = FakeVoicefinder(body=make_wav(PCM, sample_rate=8000))
    async with serve(
        fake, voice="v1", language="es", speed=1.1, emotion_intensity=2, instruct="warm"
    ) as tts:
        tts.update_options(voice="v2", sample_rate=8000, style_id="s1")
        assert tts.sample_rate == 8000
        _, rates = await _synthesize(tts, "Hola.")
    assert rates == {8000}
    (req,) = fake.requests
    assert req["voice"] == "v2"
    assert req["query"] == {"output_format": "wav_8000"}
    assert req["json"] == {
        "text": "Hola.",
        "model_id": "voyager-1",
        "language": "es",
        "voice_settings": {"speed": 1.1},
        "style_id": "s1",
        "emotion_intensity": 2,
        "instruct": "warm",
    }


@pytest.mark.parametrize(
    ("status", "code", "retryable"),
    [(401, "unauthorized", False), (404, "voice_not_found", False), (503, "", True)],
)
async def test_errors_map_to_status(status: int, code: str, retryable: bool) -> None:
    fake = FakeVoicefinder(status=status, error_code=code)
    async with serve(fake) as tts:
        with pytest.raises(APIStatusError) as exc:
            await _synthesize(tts, "Hello there.")
    assert (exc.value.status_code, exc.value.retryable) == (status, retryable)
    assert exc.value.request_id == "req_123"
    assert code in exc.value.message
    assert "secret" not in str(exc.value)  # the provider's free-text message is not surfaced


@pytest.mark.parametrize(
    "body",
    [
        b'{"not": "audio"}' * 4,
        make_wav(PCM, sample_rate=44100),
        make_wav(PCM, channels=2),
        make_wav(PCM, bits=8),
        make_wav(PCM, subformat=FLOAT_GUID),  # same rate, channels and 16 bits, but not PCM
        _short_extensible_wav(PCM),
    ],
)
async def test_unexpected_audio_is_not_played(body: bytes) -> None:
    fake = FakeVoicefinder(body=body)
    async with serve(fake) as tts:
        with pytest.raises(APIError) as exc:
            await _synthesize(tts, "Hello there.")
    assert not exc.value.retryable


async def test_extensible_pcm_is_played() -> None:
    fake = FakeVoicefinder(body=make_wav(PCM, subformat=PCM_GUID))
    async with serve(fake) as tts:
        pcm, rates = await _synthesize(tts, "Hello there.")
    assert pcm[: len(PCM)] == PCM
    assert rates == {24000}


async def test_body_cut_before_audio_is_retried() -> None:
    fake = FakeVoicefinder(body=make_wav(PCM, extra=False)[:30])  # cut before `data`
    async with serve(fake) as tts:
        with pytest.raises(APIConnectionError) as exc:
            await _synthesize(tts, "Hello there.")
    assert exc.value.retryable


async def test_body_cut_after_audio_is_not_replayed() -> None:
    # part of the sentence was already played: a retry would repeat its opening words
    fake = FakeVoicefinder(body=make_wav(PCM, extra=False)[:-100])  # cut inside `data`
    retries = APIConnectOptions(max_retry=2, timeout=2.0, retry_interval=0.0)
    async with serve(fake) as tts:
        pcm = b""
        with pytest.raises(APIError) as exc:
            async with tts.synthesize("Hello there.", conn_options=retries) as stream:
                async for ev in stream:
                    pcm += bytes(ev.frame.data.cast("b"))
    assert not exc.value.retryable
    assert len(fake.requests) == 1
    assert len(pcm) < 2 * len(PCM)  # the audio was not played a second time


async def test_rejected_model_switch_keeps_the_voice() -> None:
    fake = FakeVoicefinder()
    async with serve(fake, voice="v1") as tts:
        with pytest.raises(ValueError):
            tts.update_options(model="pulsar-1", voice="v2")
        await _synthesize(tts, "Hello there.")
    (req,) = fake.requests
    assert req["voice"] == "v1"
    assert req["json"]["model_id"] == "voyager-1"


async def test_data_of_unknown_size_reads_to_the_end() -> None:
    fake = FakeVoicefinder(body=make_wav(PCM, extra=False, data_size=0xFFFFFFFF))
    async with serve(fake) as tts:
        pcm, _ = await _synthesize(tts, "Hello there.")
    assert pcm[: len(PCM)] == PCM


async def test_blank_text_sends_no_request() -> None:
    fake = FakeVoicefinder()
    async with serve(fake) as tts:
        pcm, _ = await _synthesize(tts, "  ")
    assert pcm == b""
    assert fake.requests == []


def test_api_key_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICEFINDER_API_KEY", raising=False)
    with pytest.raises(ValueError):
        voicefinder.TTS()


def test_parser_handles_any_split() -> None:
    wav = make_wav(PCM[:-2] + b"\x01\x02")
    for size in (1, 7, 44, len(wav)):
        parser = WavParser()
        out = b"".join(parser.feed(wav[i : i + size]) for i in range(0, len(wav), size))
        assert out == PCM[:-2] + b"\x01\x02"
        assert parser.format is not None
        assert (parser.format.sample_rate, parser.format.num_channels) == (24000, 1)


def test_parser_rejects_data_before_fmt() -> None:
    wav = b"RIFF" + struct.pack("<I", 0) + b"WAVE" + _chunk(b"data", PCM)
    with pytest.raises(WavFormatError):
        WavParser().feed(wav)
