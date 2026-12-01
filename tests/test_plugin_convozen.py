"""Smoke tests for the ConvoZen Akshara STT / Ragini TTS plugin.

Hermetic: every HTTP call is served by a fake aiohttp session, so no API key and
no network are needed.
"""

from __future__ import annotations

import io
import wave
from typing import Any
from unittest.mock import patch

import pytest

from livekit import rtc
from livekit.agents import APIConnectOptions, APIStatusError
from livekit.plugins.convozen import STT, TTS

pytestmark = pytest.mark.unit


class _FakeContent:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def iter_chunks(self):  # noqa: ANN202
        for chunk in self._chunks:
            yield chunk, True


class _FakeResponse:
    def __init__(
        self,
        *,
        status: int = 200,
        json_body: dict | None = None,
        chunks: list[bytes] | None = None,
        text_body: str = "",
    ) -> None:
        self.status = status
        self._json = json_body or {}
        self._text = text_body
        self.content = _FakeContent(chunks or [])

    async def json(self) -> dict:
        return self._json

    async def text(self) -> str:
        return self._text

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None


class _FakeSession:
    """Stands in for aiohttp.ClientSession, recording every request."""

    def __init__(self, response: _FakeResponse) -> None:
        self._response = response
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str | None = None, **kwargs: Any) -> _FakeResponse:
        self.calls.append({"url": url, **kwargs})
        return self._response


def _audio(duration: float = 1.0, sample_rate: int = 16000) -> rtc.AudioFrame:
    samples = int(duration * sample_rate)
    return rtc.AudioFrame(b"\x00\x00" * samples, sample_rate, 1, samples)


def _wav(duration: float = 0.2, sample_rate: int = 48000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(b"\x00\x00" * int(duration * sample_rate))
    return buf.getvalue()


def test_requires_api_key() -> None:
    with patch.dict("os.environ", {}, clear=True):
        with pytest.raises(ValueError, match="API key"):
            STT()
        with pytest.raises(ValueError, match="API key"):
            TTS()


def test_language_normalization() -> None:
    """Region tags and names map to the base code; unsupported TTS languages raise."""
    assert STT(api_key="k", language="hi-IN")._opts.lang_tags == ["hi"]
    assert STT(api_key="k", lang_tags=["hi-IN", "en-IN"])._opts.lang_tags == ["hi", "en"]
    assert STT(api_key="k", language="fr")._opts.lang_tags is None

    tts = TTS(api_key="k", language="Hindi")
    assert tts._opts.language == "hi"
    assert tts._opts.voice == "shrajay"
    tts.update_options(language="ta-IN")
    assert (tts._opts.language, tts._opts.voice) == ("ta", "amaya")

    with pytest.raises(ValueError, match="unsupported language"):
        TTS(api_key="k", language="mr")


async def test_stt_recognize() -> None:
    session = _FakeSession(
        _FakeResponse(
            json_body={
                "text": "namaste duniya",
                "score": -2.45,
                "word_timestamps": [
                    {"word": "namaste", "start_s": 0.1, "end_s": 0.4},
                    {"word": "duniya", "start_s": 0.5, "end_s": 0.9},
                ],
            }
        )
    )
    stt = STT(
        api_key="test-key",
        language="hi",
        keywords=["ConvoZen"],
        word_timestamps=True,
        http_session=session,  # type: ignore[arg-type]
    )

    event = await stt.recognize(_audio())

    call = session.calls[0]
    assert call["url"].endswith("/v2/akshara/transcribe")
    assert call["headers"] == {"x-api-key": "test-key"}
    fields = {opts["name"]: value for opts, _, value in call["data"]._fields}
    assert fields["model"] == "akshara-pro"
    assert fields["lang_tags"] == '["hi"]'
    assert fields["keywords"] == '["ConvoZen"]'
    assert fields["word_timestamps"] == "true"
    assert fields["file"].startswith(b"RIFF")

    alt = event.alternatives[0]
    assert alt.text == "namaste duniya"
    assert alt.language == "hi"
    # `score` is a log-probability, not a [0, 1] confidence
    assert alt.metadata == {"score": -2.45}
    assert alt.words is not None and [str(w) for w in alt.words] == ["namaste", "duniya"]
    # word timings are utterance-relative, so the transcript's own times stay unset
    assert alt.start_time == 0.0 and alt.end_time == 0.0


async def test_stt_http_error() -> None:
    session = _FakeSession(_FakeResponse(status=401, text_body="invalid api key"))
    stt = STT(api_key="k", http_session=session)  # type: ignore[arg-type]

    with pytest.raises(APIStatusError) as exc:
        await stt.recognize(_audio(), conn_options=APIConnectOptions(max_retry=0, timeout=10))

    assert exc.value.status_code == 401
    assert exc.value.retryable is False
    assert exc.value.body == "invalid api key"
    assert "invalid api key" not in exc.value.message


async def test_tts_synthesize() -> None:
    wav = _wav(duration=0.2, sample_rate=48000)
    # split across chunks, the way a chunked response arrives
    session = _FakeSession(_FakeResponse(chunks=[wav[:100], wav[100:]]))
    tts = TTS(
        api_key="test-key",
        voice="sherin",
        language="hi",
        http_session=session,  # type: ignore[arg-type]
    )

    frames = [ev.frame async for ev in tts.synthesize("namaste")]

    call = session.calls[0]
    assert call["url"].endswith("/v1/ragini/tts")
    assert call["headers"] == {"x-api-key": "test-key"}
    assert call["data"] == {
        "text": "namaste",
        "language": "hi",
        "speaker": "sherin",  # wire name is `speaker`, not `voice`
        "model": "ragini-v2",
        "sample_rate": "48000",
        "stream": "true",
    }
    assert sum(f.samples_per_channel for f in frames) / 48000 == pytest.approx(0.2, abs=0.05)


async def test_tts_custom_sample_rate_is_resampled() -> None:
    """ragini-v2 rejects most non-native rates, so the plugin resamples locally."""
    session = _FakeSession(_FakeResponse(chunks=[_wav(duration=0.2, sample_rate=48000)]))
    tts = TTS(api_key="k", sample_rate=24000, http_session=session)  # type: ignore[arg-type]

    frames = [ev.frame async for ev in tts.synthesize("hello")]

    assert session.calls[0]["data"]["sample_rate"] == "48000"
    assert {f.sample_rate for f in frames} == {24000}


async def test_tts_http_error() -> None:
    session = _FakeSession(_FakeResponse(status=422, text_body="unsupported speaker"))
    tts = TTS(api_key="k", http_session=session)  # type: ignore[arg-type]

    with pytest.raises(APIStatusError) as exc:
        async for _ in tts.synthesize("hello"):
            pass

    assert exc.value.status_code == 422
    assert exc.value.body == "unsupported speaker"
    assert "unsupported speaker" not in exc.value.message
