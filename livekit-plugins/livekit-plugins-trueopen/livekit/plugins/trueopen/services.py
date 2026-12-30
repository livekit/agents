from __future__ import annotations

import os
import re
from collections.abc import Iterator

import httpx2 as httpx

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    tts,
    utils,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr
from livekit.plugins import openai

_NUMBER = re.compile(r"[$€£¥￥₹₩]?\d+(?:[.,，．]\d+)*")
_BASE = "https://llm.trueopen.ai/v1"
_VOICES = ("alloy", "nova", "echo", "fable", "onyx", "shimmer")


def _key(value: str | None) -> str:
    key = value if value is not None else os.getenv("TRUEOPEN_API_KEY")
    if not key or not key.strip():
        raise ValueError("Pass api_key or set TRUEOPEN_API_KEY")
    return key.strip()


class LLM(openai.LLM):
    """Use Huihui 27B via TrueOpen's streaming chat completions API."""

    def __init__(
        self, *, api_key: str | None = None, temperature: NotGivenOr[float] = NOT_GIVEN
    ) -> None:
        super().__init__(
            api_key=_key(api_key),
            base_url=_BASE,
            model="huihui-ai/huihui-qwen3.8-27b-abliterated",
            temperature=temperature,
        )


def _phrases(text: str) -> Iterator[str]:
    """Prefer phrase boundaries within both provider limits."""
    start = 0
    while start < len(text):
        size = boundary = 0
        stop = start
        while stop < len(text) and stop - start < 200:
            char = text[stop]
            size += len(char.encode("utf-8"))
            if size > 600:
                break
            stop += 1
            if (
                char in ".,，．"
                and stop >= 2
                and stop < len(text)
                and text[stop - 2].isdecimal()
                and text[stop].isdecimal()
            ):
                continue
            if char.isspace() or char in ".!?。！？,，":
                boundary = stop
        if stop < len(text):
            if boundary > start:
                stop = boundary
            else:
                # No natural break (e.g. CJK text). Look ahead just far enough
                # to catch a price crossing the hard cutoff, even after a currency sign.
                for number in _NUMBER.finditer(text, start, stop + 2):
                    if start < number.start() < stop < number.end():
                        stop = number.start()
                        break
        phrase = text[start:stop].strip()
        if phrase:
            yield phrase
        start = stop


class TTS(tts.TTS):
    """Synthesize multilingual text with Qwen3-TTS 1.7B CustomVoice."""

    def __init__(
        self, *, api_key: str | None = None, voice: str = "alloy", speed: float = 1.0
    ) -> None:
        if voice not in _VOICES:
            raise ValueError(f"Expected a voice from {_VOICES}")
        if not 0.25 <= speed <= 4:
            raise ValueError("speed must be between 0.25 and 4")
        key = _key(api_key)
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False), sample_rate=24000, num_channels=1
        )
        self._voice = voice
        self._speed = speed
        self._client = httpx.AsyncClient(
            base_url=_BASE, headers={"Authorization": f"Bearer {key}"}, follow_redirects=False
        )

    @property
    def model(self) -> str:
        return "qwen/qwen3-tts-1.7b"

    @property
    def provider(self) -> str:
        return "llm.trueopen.ai"

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        """Return PCM frames for the supplied utterance."""
        if not text.strip():
            raise ValueError("text must contain speech")
        return _Stream(tts=self, input_text=text, conn_options=conn_options)

    async def aclose(self) -> None:
        """Close the speech HTTP client."""
        await self._client.aclose()


class _Stream(tts.ChunkedStream):
    _tts: TTS

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        engine = self._tts
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=engine.sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
        )
        started = False
        try:
            for phrase in _phrases(self.input_text):
                async with engine._client.stream(
                    "POST",
                    "audio/speech",
                    json={
                        "model": engine.model,
                        "input": phrase,
                        "voice": engine._voice,
                        "speed": engine._speed,
                        "response_format": "pcm",
                    },
                    timeout=self._conn_options.timeout,
                ) as response:
                    if not response.is_success:
                        raise APIStatusError(
                            "TrueOpen speech request failed",
                            status_code=response.status_code,
                            request_id=response.headers.get("x-request-id"),
                            retryable=not started,
                        )
                    mime = response.headers.get("content-type", "").split(";")[0].strip().lower()
                    if mime not in ("audio/pcm", "audio/x-pcm", "application/octet-stream"):
                        raise APIConnectionError("Invalid TrueOpen PCM response", retryable=False)
                    # A transport chunk may split a 16-bit PCM sample.
                    pending = b""
                    emitted = False
                    async for chunk in response.aiter_bytes():
                        data = pending + chunk
                        end = len(data) - len(data) % 2
                        pending = data[end:]
                        if end:
                            output_emitter.push(data[:end])
                            started = emitted = True
                    if pending or not emitted:
                        raise APIConnectionError("Invalid TrueOpen PCM response", retryable=False)
        except httpx.TimeoutException as exc:
            raise APITimeoutError(retryable=not started) from exc
        except httpx.HTTPError as exc:
            raise APIConnectionError(retryable=not started) from exc
