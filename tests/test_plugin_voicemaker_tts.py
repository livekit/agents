from __future__ import annotations

import contextlib
import io
import wave
from collections.abc import AsyncIterator

import aiohttp
import pytest
from aiohttp import web

from livekit.agents import APIConnectOptions, APIStatusError
from livekit.plugins import voicemaker

pytestmark = pytest.mark.unit

NO_RETRY = APIConnectOptions(max_retry=0, timeout=2.0)


def _wav(sample_rate: int = 24000, ms: int = 100) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(b"\x01\x00" * (sample_rate * ms // 1000))
    return buf.getvalue()


class FakeVoicemaker:
    """A minimal Voicemaker API: /api/v1/voice/convert streams a WAV file, or replies
    with a JSON error the way the real API does (sometimes with a 200 status)."""

    def __init__(
        self, *, error: str | None = None, error_status: int = 400, audio_type: str = "audio/wav"
    ) -> None:
        self.error = error
        self.error_status = error_status
        self.audio_type = audio_type
        self.received: list[dict] = []
        self.auth: list[str | None] = []
        self.clones = 0  # number of ready voice clones on the account
        self.clone_pages: list[str] = []

    async def convert(self, request: web.Request) -> web.StreamResponse:
        self.received.append(await request.json())
        self.auth.append(request.headers.get("Authorization"))
        if self.error:
            return web.json_response(
                {"success": False, "message": self.error}, status=self.error_status
            )
        resp = web.StreamResponse(headers={"Content-Type": self.audio_type})
        await resp.prepare(request)
        # Raw PCM has no header: 100 ms of 16-bit mono samples at 24 kHz.
        audio = bytes(4800) if self.audio_type.startswith("audio/pcm") else _wav()
        for i in range(0, len(audio), 1024):
            await resp.write(audio[i : i + 1024])
        return resp

    async def voice_clones(self, request: web.Request) -> web.Response:
        page, limit = int(request.query["page"]), int(request.query["limit"])
        self.clone_pages.append(request.query["page"])
        ids = range((page - 1) * limit, min(page * limit, self.clones))
        clones = [{"VoiceId": f"clone-{i}", "name": f"Clone {i}", "Engine": "pro"} for i in ids]
        return web.json_response({"success": True, "data": clones, "count": self.clones})

    async def voices(self, request: web.Request) -> web.Response:
        self.received.append(await request.json())
        return web.json_response(
            {
                "success": True,
                "data": {
                    "voices_list": [
                        {
                            "Engine": "neural",
                            "VoiceId": "ai3-Jony",
                            "VoiceGender": "Male",
                            "VoiceWebname": "Jony",
                            "Country": "US",
                            "Language": "en-US",
                            "LanguageName": "English, US",
                            "VoiceEffects": ["default"],
                            "SupportedLanguages": [],
                        }
                    ],
                    "count": 1,
                },
            }
        )


async def _empty_voices(request: web.Request) -> web.Response:
    # The real API answers "no voices found" with a bare 400 {"success": false}.
    return web.json_response({"success": False}, status=400)


@contextlib.asynccontextmanager
async def serve(
    fake: FakeVoicemaker, encoding: str = "wav", **kwargs: object
) -> AsyncIterator[voicemaker.TTS]:
    app = web.Application()
    app.router.add_post("/api/v1/voice/convert", fake.convert)
    app.router.add_post("/api/v1/voice/list", fake.voices)
    app.router.add_get("/api/v1/voice-clones", fake.voice_clones)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    async with aiohttp.ClientSession() as session:
        tts = voicemaker.TTS(
            api_key="key",
            base_url=f"http://127.0.0.1:{port}",
            http_session=session,
            encoding=encoding,  # type: ignore[arg-type]
            **kwargs,  # type: ignore[arg-type]
        )
        try:
            yield tts
        finally:
            await tts.aclose()
            await runner.cleanup()


async def test_synthesize_streams_audio() -> None:
    fake = FakeVoicemaker()
    async with serve(fake) as tts:
        frames = [ev.frame async for ev in tts.synthesize("Hello there.", conn_options=NO_RETRY)]

    assert frames
    assert sum(f.samples_per_channel for f in frames) == pytest.approx(2400, abs=480)
    assert fake.auth == ["Bearer key"]
    body = fake.received[0]
    assert body["Text"] == "Hello there."
    assert body["VoiceId"] == voicemaker.DEFAULT_VOICE_ID
    assert body["LanguageCode"] == "en-US"
    assert body["ResponseType"] == "stream"
    assert body["OutputFormat"] == "wav"
    assert body["SampleRate"] == "24000"
    assert body["MasterSpeed"] == "0"
    assert "model" not in body
    assert "AccentCode" not in body


async def test_options_are_sent() -> None:
    fake = FakeVoicemaker()
    async with serve(fake, voice_id="proplus-Richard", language="fr-FR") as tts:
        tts.update_options(model="turbo", stability=60, speed=10)
        assert tts.model == "proplus-turbo"
        assert tts.provider == "Voicemaker"
        async for _ in tts.synthesize("Hi.", conn_options=NO_RETRY):
            pass

    body = fake.received[0]
    assert body["VoiceId"] == "proplus-Richard"
    assert body["AccentCode"] == "fr-FR"
    assert body["model"] == "turbo"
    assert body["Stability"] == 60
    assert body["MasterSpeed"] == "10"


async def test_cleared_options_are_not_sent() -> None:
    fake = FakeVoicemaker()
    async with serve(fake, voice_id="proplus-Richard", model="turbo", stability=60) as tts:
        tts.update_options(voice_id="ai3-Jony", model=None, stability=None)
        assert tts.model == "ai3"
        async for _ in tts.synthesize("Hi.", conn_options=NO_RETRY):
            pass

    body = fake.received[0]
    assert body["VoiceId"] == "ai3-Jony"
    assert "model" not in body
    assert "Stability" not in body


async def test_model_follows_the_voice_family() -> None:
    fake = FakeVoicemaker()
    async with serve(fake, voice_id="proplus-Richard", model="turbo") as tts:
        for options in (
            {"speed": 10},
            {"voice_id": "proplus-SakshiT"},
            {"voice_id": "ai3-Jony"},
            {"voice_id": "pro2-Avery", "model": "dynamic"},
            {"model": None},
        ):
            tts.update_options(**options)  # type: ignore[arg-type]
            async for _ in tts.synthesize("Hi.", conn_options=NO_RETRY):
                pass

    # Kept within a family, dropped with a voice of another one.
    assert [body.get("model") for body in fake.received] == [
        "turbo",
        "turbo",
        None,
        "dynamic",
        None,
    ]


async def test_error_status_is_raised() -> None:
    fake = FakeVoicemaker(error="Authorization failed.", error_status=401)
    async with serve(fake) as tts:
        with pytest.raises(APIStatusError) as exc:
            async for _ in tts.synthesize("Hi.", conn_options=NO_RETRY):
                pass

    assert exc.value.status_code == 401
    assert exc.value.retryable is False
    assert "Authorization failed." in exc.value.message


async def test_json_error_with_200_status_is_raised() -> None:
    fake = FakeVoicemaker(error="Error 012", error_status=200)
    async with serve(fake) as tts:
        with pytest.raises(APIStatusError) as exc:
            async for _ in tts.synthesize("Hi.", conn_options=NO_RETRY):
                pass

    assert exc.value.status_code == 400
    assert exc.value.retryable is False


async def test_list_voices() -> None:
    fake = FakeVoicemaker()
    async with serve(fake) as tts:
        voices = await tts.list_voices(language="en-US")

    assert [v.voice_id for v in voices] == ["ai3-Jony"]
    assert voices[0].gender == "Male"
    assert fake.received[0] == {"language": "en-US"}


async def test_list_voices_empty() -> None:
    fake = FakeVoicemaker()
    fake.voices = _empty_voices  # type: ignore[method-assign]
    async with serve(fake) as tts:
        assert await tts.list_voices(custom_only=True) == []
    assert fake.received == []


async def test_list_voice_clones_pages() -> None:
    fake = FakeVoicemaker()
    fake.clones = 60
    async with serve(fake) as tts:
        clones = await tts.list_voice_clones()

    assert [c.voice_id for c in clones] == [f"clone-{i}" for i in range(60)]
    assert clones[0].name == "Clone 0"
    assert all(c.custom for c in clones)
    assert fake.clone_pages == ["1", "2"]


async def test_list_voice_clones_empty() -> None:
    fake = FakeVoicemaker()
    async with serve(fake) as tts:
        assert await tts.list_voice_clones() == []
    assert fake.clone_pages == ["1"]


def test_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICEMAKER_API_KEY", raising=False)
    with pytest.raises(ValueError):
        voicemaker.TTS()


async def test_pcm_is_passed_on_without_decoding() -> None:
    fake = FakeVoicemaker(audio_type="audio/pcm;rate=24000;channels=1")
    async with serve(fake, encoding="pcm") as tts:
        frames = [ev.frame async for ev in tts.synthesize("Hello there.", conn_options=NO_RETRY)]

    # 100 ms of audio, plus the 10 ms end-of-segment marker LiveKit may add.
    assert 2400 <= sum(f.samples_per_channel for f in frames) <= 2640
    assert all(f.sample_rate == 24000 and f.num_channels == 1 for f in frames)
    assert fake.received[0]["OutputFormat"] == "pcm"


def test_pcm_is_the_default() -> None:
    assert voicemaker.TTS(api_key="key")._opts.encoding == "pcm"


def test_bad_encoding() -> None:
    with pytest.raises(ValueError):
        voicemaker.TTS(api_key="key", encoding="ogg")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("voice_id", "options", "model"),
    [
        ("ai3-Jony", {}, "ai3"),
        ("pro1-Catherine", {}, "pro1"),
        ("proplus-Richard", {}, "proplus"),
        ("flashx-Ara", {}, "flashx"),
        ("proplus-Richard", {"model": "turbo"}, "proplus-turbo"),
        ("pro2-Avery", {"model": "dynamic-v2"}, "pro2-dynamic-v2"),
        ("aura-Edward", {"model": "aura-prime"}, "aura-prime"),
    ],
)
def test_reported_model(voice_id: str, options: dict[str, str], model: str) -> None:
    tts = voicemaker.TTS(api_key="key", voice_id=voice_id, **options)  # type: ignore[arg-type]
    assert tts.model == model


@pytest.mark.parametrize(
    ("language", "sent"),
    [
        ("en_us", "en-US"),
        ("fr-FR", "fr-FR"),
        ("cmn-CN", "cmn-CN"),
        # Not languages to speak: the voice's default is used
        ("multi-lang", None),
        ("Multi-Lang", None),
        ("", None),
    ],
)
async def test_language_is_the_spoken_language(language: str, sent: str | None) -> None:
    fake = FakeVoicemaker()
    async with serve(fake, voice_id="proplus-Richard", language=language) as tts:
        for options in ({}, {"language": "es-ES"}, {"speed": 10}, {"language": language}):
            tts.update_options(**options)  # type: ignore[arg-type]
            async for _ in tts.synthesize("Hi.", conn_options=NO_RETRY):
                pass

    # Kept when left out of update_options()
    assert [body.get("AccentCode") for body in fake.received] == [sent, "es-ES", "es-ES", sent]
    assert all(body["LanguageCode"] for body in fake.received)


async def test_language_can_be_cleared() -> None:
    fake = FakeVoicemaker()
    async with serve(fake, voice_id="proplus-Richard", language="fr-FR") as tts:
        tts.update_options(language=None)
        async for _ in tts.synthesize("Hi.", conn_options=NO_RETRY):
            pass

    assert "AccentCode" not in fake.received[0]
