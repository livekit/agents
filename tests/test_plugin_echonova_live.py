"""Live tests for the EchoNova plugin: text-to-speech audio transcribed back by speech-to-text.

Skipped unless ECHONOVA_API_KEY is set. Set ECHONOVA_TEST_VOICE_FUSHA, _EGYPTIAN or _GULF
to test with other voices.

    uv run pytest tests/test_plugin_echonova_live.py --plugin echonova
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import AsyncIterator

import aiohttp
import pytest

from livekit import rtc
from livekit.agents.stt import SpeechEventType
from livekit.plugins import echonova
from livekit.plugins.echonova.models import DEFAULT_VOICE_ID

pytestmark = [
    pytest.mark.plugin("echonova"),
    pytest.mark.skipif(not os.environ.get("ECHONOVA_API_KEY"), reason="ECHONOVA_API_KEY not set"),
]

FUSHA_VOICE = os.environ.get("ECHONOVA_TEST_VOICE_FUSHA", DEFAULT_VOICE_ID)
EGYPTIAN_VOICE = os.environ.get(
    "ECHONOVA_TEST_VOICE_EGYPTIAN", "6aafc81c4c8eeaac0d388c8d"
)  # eg_ayman
GULF_VOICE = os.environ.get("ECHONOVA_TEST_VOICE_GULF", "6aafc81f4c8eeaac0d388c94")  # kw_noor

CASES = [
    pytest.param(
        FUSHA_VOICE,
        "مرحبا بكم في خدمة العملاء. كيف يمكنني مساعدتكم اليوم؟",
        ["مرحبا", "خدمه", "العملاء", "مساعدتكم", "اليوم"],
        id="msa",
    ),
    pytest.param(
        EGYPTIAN_VOICE,
        "إزيك يا صاحبي؟ عامل إيه النهارده؟",
        ["ازيك", "صاحبي", "عامل", "النهارده"],
        id="egyptian",
    ),
    pytest.param(
        GULF_VOICE,
        "شلونك اليوم؟ وش تبي نسوي بعدين؟",
        ["شلونك", "اليوم", "تبي", "بعدين"],
        id="gulf",
    ),
    pytest.param(
        FUSHA_VOICE,
        # Whole English clauses come back in Latin script; single English loanwords
        # inside Arabic are written in Arabic script (الباسورد), so the switch is per clause.
        "شكرا جزيلا على المساعدة. Thank you so much, see you tomorrow.",
        ["شكرا", "جزيلا", "المساعده", "thank", "tomorrow"],
        id="code-switching",
    ),
]

_DIACRITICS = re.compile(r"[\u064b-\u0652\u0670\u0640]")


def normalize(text: str) -> str:
    """Fold spelling variants so a transcript compares with the source text."""
    text = _DIACRITICS.sub("", unicodedata.normalize("NFKC", text.lower()))
    text = re.sub("[أإآ]", "ا", text).replace("ة", "ه").replace("ى", "ي")
    return re.sub(r"[^\w\s]", " ", text)


def assert_heard(transcript: str, expected: list[str]) -> None:
    words = normalize(transcript).split()
    heard = [w for w in expected if any(w in word for word in words)]
    # dialect spellings vary; most key words must come back
    assert len(heard) >= len(expected) - 1, f"heard {heard} of {expected} in {transcript!r}"


@pytest.fixture
async def http() -> AsyncIterator[aiohttp.ClientSession]:
    async with aiohttp.ClientSession() as session:
        yield session


async def synthesize(http: aiohttp.ClientSession, voice: str, text: str) -> list[rtc.AudioFrame]:
    tts = echonova.TTS(voice=voice, http_session=http)
    try:
        async with tts.stream() as stream:
            stream.push_text(text)
            stream.end_input()
            return [ev.frame async for ev in stream]
    finally:
        await tts.aclose()


async def transcribe_stream(http: aiohttp.ClientSession, frames: list[rtc.AudioFrame]) -> str:
    stt = echonova.STT(language="auto", http_session=http)
    stream = stt.stream()
    try:
        for frame in frames:
            stream.push_frame(frame)
        stream.end_input()
        finals = [
            ev.alternatives[0].text
            async for ev in stream
            if ev.type == SpeechEventType.FINAL_TRANSCRIPT and ev.alternatives
        ]
    finally:
        await stream.aclose()
    return " ".join(t for t in finals if t)


@pytest.mark.parametrize("voice, text, expected", CASES)
async def test_round_trip_stream(
    http: aiohttp.ClientSession, voice: str, text: str, expected: list[str]
) -> None:
    frames = await synthesize(http, voice, text)
    assert frames and {f.sample_rate for f in frames} == {frames[0].sample_rate}
    assert sum(f.duration for f in frames) > 1.0
    assert_heard(await transcribe_stream(http, frames), expected)


async def test_batch_recognition(http: aiohttp.ClientSession) -> None:
    frames = await synthesize(http, FUSHA_VOICE, "مرحبا بكم في خدمة العملاء.")
    stt = echonova.STT(language="ar", http_session=http)
    event = await stt.recognize(frames)
    assert event.type == SpeechEventType.FINAL_TRANSCRIPT
    assert_heard(event.alternatives[0].text, ["مرحبا", "خدمه", "العملاء"])


async def test_chunked_synthesis(http: aiohttp.ClientSession) -> None:
    tts = echonova.TTS(voice=FUSHA_VOICE, http_session=http)
    try:
        frames = [ev.frame async for ev in tts.synthesize("شكرا لاتصالكم.")]
    finally:
        await tts.aclose()
    assert sum(f.duration for f in frames) > 0.5


async def test_list_voices(http: aiohttp.ClientSession) -> None:
    tts = echonova.TTS(http_session=http)
    try:
        voices = await tts.list_voices()
    finally:
        await tts.aclose()
    assert voices and all(v.id and v.language for v in voices)
    assert DEFAULT_VOICE_ID in {v.id for v in voices}
