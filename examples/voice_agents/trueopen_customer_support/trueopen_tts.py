"""TrueOpen TTS chunking and serialized LiveKit TTS wrapper.

TrueOpen's ``qwen/qwen3-tts-1.7b`` endpoint enforces strict per-request input
limits of at most 200 Unicode characters AND at most 600 UTF-8 bytes, returning
HTTP 400 if either limit is exceeded. It also runs with single-concurrency
admission site-wide (returning HTTP 429 when concurrent requests overlap).

This module provides:
- ``chunk_tts_text``: sentence-aware, clause-aware, word-aware, and UTF-8
  code-point-safe splitting that guarantees every chunk satisfies both limits
  without dropping text.
- ``BoundedSentenceTokenizer``: streaming LiveKit ``SentenceTokenizer`` that
  emits sentence chunks within both limits as tokens arrive from the LLM.
- ``TrueOpenTTS``: ``tts.TTS`` wrapper around ``livekit.plugins.openai.TTS``
  that chunks every request and serializes upstream synthesis calls with an
  ``asyncio.Lock``.
- ``create_trueopen_tts``: factory returning a streaming ``tts.StreamAdapter``
  combining ``TrueOpenTTS`` and ``BoundedSentenceTokenizer``.
"""

from __future__ import annotations

import asyncio
import re
from typing import Final

from livekit.agents import APIConnectOptions, tokenize, tts, utils
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS
from livekit.plugins import openai

DEFAULT_TRUEOPEN_BASE_URL: Final[str] = "https://llm.trueopen.ai/v1"
DEFAULT_TRUEOPEN_TTS_MODEL: Final[str] = "qwen/qwen3-tts-1.7b"
DEFAULT_TRUEOPEN_TTS_VOICE: Final[str] = "alloy"
DEFAULT_TTS_SAMPLE_RATE: Final[int] = 24_000
MAX_TTS_CHARS: Final[int] = 200
MAX_TTS_BYTES: Final[int] = 600

# Sentence boundary regex that avoids splitting after common English titles
# (Mr., Mrs., Ms., Dr., St., Jr., Sr.) and inside decimal numbers ($19.99).
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bSt\.)(?<!\bJr\.)(?<!\bSr\.)"
    r"(?<=[.!?])(?:\s+|$)|\n+"
)
_STREAM_SENTENCE_BREAK_RE = re.compile(
    r"(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bSt)(?<!\bJr)(?<!\bSr)(?:[.!?]+\s+|\n+)"
)
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:\u2014\u2013])\s+")


def utf8_byte_len(text: str) -> int:
    """Return the UTF-8 encoded byte length of ``text``."""
    return len(text.encode("utf-8"))


def fits_tts_limits(
    text: str,
    *,
    max_chars: int = MAX_TTS_CHARS,
    max_bytes: int = MAX_TTS_BYTES,
) -> bool:
    """Return True if ``text`` satisfies both character and UTF-8 byte limits."""
    return len(text) <= max_chars and utf8_byte_len(text) <= max_bytes


def _validate_limits(max_chars: int, max_bytes: int) -> None:
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if max_bytes < 4:
        raise ValueError("max_bytes must be >= 4 to hold any Unicode code point")


def _hard_split_token(token: str, max_chars: int, max_bytes: int) -> list[str]:
    """Split a single unspaced token along Unicode code-point boundaries."""
    parts: list[str] = []
    buf: list[str] = []
    char_count = 0
    byte_count = 0

    for ch in token:
        ch_bytes = utf8_byte_len(ch)
        if buf and (char_count + 1 > max_chars or byte_count + ch_bytes > max_bytes):
            parts.append("".join(buf))
            buf = [ch]
            char_count = 1
            byte_count = ch_bytes
        else:
            buf.append(ch)
            char_count += 1
            byte_count += ch_bytes

    if buf:
        parts.append("".join(buf))
    return parts


def _split_by_words(text: str, max_chars: int, max_bytes: int) -> list[str]:
    """Split text on whitespace boundaries, falling back to hard UTF-8 splits."""
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    current = ""

    for word in words:
        if not fits_tts_limits(word, max_chars=max_chars, max_bytes=max_bytes):
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_hard_split_token(word, max_chars, max_bytes))
            continue

        candidate = f"{current} {word}" if current else word
        if fits_tts_limits(candidate, max_chars=max_chars, max_bytes=max_bytes):
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = word

    if current:
        chunks.append(current)
    return chunks


def _split_oversized_sentence(sentence: str, max_chars: int, max_bytes: int) -> list[str]:
    """Split an oversized sentence by clause punctuation, then words, then UTF-8."""
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    if len(clauses) <= 1:
        return _split_by_words(sentence, max_chars, max_bytes)

    chunks: list[str] = []
    current = ""

    for clause in clauses:
        if not fits_tts_limits(clause, max_chars=max_chars, max_bytes=max_bytes):
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_by_words(clause, max_chars, max_bytes))
            continue

        candidate = f"{current} {clause}" if current else clause
        if fits_tts_limits(candidate, max_chars=max_chars, max_bytes=max_bytes):
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = clause

    if current:
        chunks.append(current)
    return chunks


def chunk_tts_text(
    text: str,
    *,
    max_chars: int = MAX_TTS_CHARS,
    max_bytes: int = MAX_TTS_BYTES,
) -> list[str]:
    """Split ``text`` into TTS-safe chunks within character and UTF-8 byte limits.

    Splits first on natural sentence boundaries to minimize time-to-first-audio
    (TTFA), then falls back to clause boundaries, word boundaries, and finally
    Unicode code-point boundaries for long unpunctuated or multi-byte spans.
    No non-whitespace text is dropped.
    """
    _validate_limits(max_chars, max_bytes)
    cleaned = text.strip()
    if not cleaned:
        return []

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    chunks: list[str] = []

    for sentence in sentences:
        if fits_tts_limits(sentence, max_chars=max_chars, max_bytes=max_bytes):
            chunks.append(sentence)
        else:
            chunks.extend(_split_oversized_sentence(sentence, max_chars, max_bytes))

    return chunks


def _split_streaming_prefix(text: str, max_chars: int, max_bytes: int) -> tuple[str, str]:
    """Pop a safe prefix from an oversized unpunctuated streaming buffer."""
    trimmed = text.lstrip()
    if not trimmed:
        return "", ""

    # Walk code points up to the strict limit, remembering the last whitespace.
    byte_count = 0
    last_space_idx = -1
    limit_idx = 0

    for idx, ch in enumerate(trimmed):
        ch_bytes = utf8_byte_len(ch)
        if idx + 1 > max_chars or byte_count + ch_bytes > max_bytes:
            break
        byte_count += ch_bytes
        limit_idx = idx + 1
        if ch.isspace():
            last_space_idx = idx

    if last_space_idx > 0:
        prefix = trimmed[:last_space_idx].strip()
        rest = trimmed[last_space_idx:].lstrip()
        if prefix:
            return prefix, rest

    # Unspaced token exceeding limits: hard split at the last valid code point.
    return trimmed[:limit_idx].strip(), trimmed[limit_idx:]


class _BoundedSentenceStream(tokenize.SentenceStream):
    """Streaming sentence splitter enforcing TrueOpen character and byte limits."""

    def __init__(self, *, max_chars: int, max_bytes: int) -> None:
        super().__init__()
        self._max_chars = max_chars
        self._max_bytes = max_bytes
        self._buf = ""
        self._segment_id = utils.shortuuid()

    def _emit_text(self, text: str) -> None:
        for chunk in chunk_tts_text(text, max_chars=self._max_chars, max_bytes=self._max_bytes):
            self._event_ch.send_nowait(tokenize.TokenData(token=chunk, segment_id=self._segment_id))

    def push_text(self, text: str) -> None:
        self._check_not_closed()
        if not text:
            return
        self._buf += text

        while self._buf:
            match = _STREAM_SENTENCE_BREAK_RE.search(self._buf)
            if match is not None:
                sentence = self._buf[: match.end()].strip()
                self._buf = self._buf[match.end() :]
                if sentence:
                    self._emit_text(sentence)
                continue

            stripped = self._buf.strip()
            if not stripped or fits_tts_limits(
                stripped, max_chars=self._max_chars, max_bytes=self._max_bytes
            ):
                break

            prefix, rest = _split_streaming_prefix(self._buf, self._max_chars, self._max_bytes)
            if not prefix:
                break
            self._emit_text(prefix)
            self._buf = rest

    def flush(self) -> None:
        self._check_not_closed()
        if self._buf.strip():
            self._emit_text(self._buf)
        self._buf = ""
        self._segment_id = utils.shortuuid()

    def end_input(self) -> None:
        self.flush()
        self._event_ch.close()

    async def aclose(self) -> None:
        self._event_ch.close()


class BoundedSentenceTokenizer(tokenize.SentenceTokenizer):
    """LiveKit SentenceTokenizer that guarantees every emitted chunk fits TTS limits."""

    def __init__(
        self,
        *,
        max_chars: int = MAX_TTS_CHARS,
        max_bytes: int = MAX_TTS_BYTES,
    ) -> None:
        _validate_limits(max_chars, max_bytes)
        self._max_chars = max_chars
        self._max_bytes = max_bytes

    def tokenize(self, text: str, *, language: str | None = None) -> list[str]:
        del language
        return chunk_tts_text(text, max_chars=self._max_chars, max_bytes=self._max_bytes)

    def stream(self, *, language: str | None = None) -> tokenize.SentenceStream:
        del language
        return _BoundedSentenceStream(max_chars=self._max_chars, max_bytes=self._max_bytes)


class TrueOpenTTS(tts.TTS):
    """Chunked, serialized TTS wrapper around ``livekit.plugins.openai.TTS``.

    Guarantees that:
    1. Every upstream ``/v1/audio/speech`` request has ``<= max_chars`` code
       points and ``<= max_bytes`` UTF-8 bytes.
    2. Upstream synthesis requests are strictly serialized via an
       ``asyncio.Lock`` to avoid self-inflicted HTTP 429 errors against
       TrueOpen's single-concurrency TTS queue.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_TRUEOPEN_BASE_URL,
        model: str = DEFAULT_TRUEOPEN_TTS_MODEL,
        voice: str = DEFAULT_TRUEOPEN_TTS_VOICE,
        speed: float = 1.0,
        sample_rate: int = DEFAULT_TTS_SAMPLE_RATE,
        max_chars: int = MAX_TTS_CHARS,
        max_bytes: int = MAX_TTS_BYTES,
        inner: tts.TTS | None = None,
    ) -> None:
        _validate_limits(max_chars, max_bytes)
        if inner is not None:
            self._inner = inner
            self._owns_inner = False
        else:
            if not api_key:
                raise ValueError("api_key is required when inner TTS is not provided")
            self._inner = openai.TTS(
                model=model,
                voice=voice,
                speed=speed,
                sample_rate=sample_rate,
                response_format="pcm",
                base_url=base_url,
                api_key=api_key,
            )
            self._owns_inner = True

        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=self._inner.sample_rate,
            num_channels=self._inner.num_channels,
        )
        self._model_name = model
        self._max_chars = max_chars
        self._max_bytes = max_bytes
        self._synth_lock = asyncio.Lock()

    @property
    def model(self) -> str:
        return self._model_name

    @property
    def provider(self) -> str:
        return "trueopen"

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> tts.ChunkedStream:
        return _ChunkedTrueOpenStream(
            tts_engine=self,
            input_text=text,
            conn_options=conn_options,
        )

    async def aclose(self) -> None:
        if self._owns_inner:
            await self._inner.aclose()


class _ChunkedTrueOpenStream(tts.ChunkedStream):
    """Synthesizes chunked text sequentially and emits framed PCM audio."""

    def __init__(
        self,
        *,
        tts_engine: TrueOpenTTS,
        input_text: str,
        conn_options: APIConnectOptions,
    ) -> None:
        super().__init__(tts=tts_engine, input_text=input_text, conn_options=conn_options)
        self._engine = tts_engine

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        chunks = chunk_tts_text(
            self.input_text,
            max_chars=self._engine._max_chars,
            max_bytes=self._engine._max_bytes,
        )
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=self._engine.sample_rate,
            num_channels=self._engine.num_channels,
            mime_type="audio/pcm",
        )
        if not chunks:
            output_emitter.flush()
            return

        for chunk in chunks:
            async with (
                self._engine._synth_lock,
                self._engine._inner.synthesize(
                    chunk, conn_options=self._conn_options
                ) as inner_stream,
            ):
                async for audio in inner_stream:
                    output_emitter.push_frame(audio.frame)

        output_emitter.flush()


class TrueOpenStreamAdapter(tts.StreamAdapter):
    """StreamAdapter that also closes its wrapped TrueOpenTTS on ``aclose``."""

    def __init__(
        self,
        *,
        tts_engine: TrueOpenTTS,
        max_chars: int = MAX_TTS_CHARS,
        max_bytes: int = MAX_TTS_BYTES,
    ) -> None:
        super().__init__(
            tts=tts_engine,
            sentence_tokenizer=BoundedSentenceTokenizer(max_chars=max_chars, max_bytes=max_bytes),
        )

    async def aclose(self) -> None:
        await super().aclose()
        await self._wrapped_tts.aclose()


def create_trueopen_tts(
    *,
    api_key: str | None = None,
    base_url: str = DEFAULT_TRUEOPEN_BASE_URL,
    model: str = DEFAULT_TRUEOPEN_TTS_MODEL,
    voice: str = DEFAULT_TRUEOPEN_TTS_VOICE,
    speed: float = 1.0,
    max_chars: int = MAX_TTS_CHARS,
    max_bytes: int = MAX_TTS_BYTES,
    inner: tts.TTS | None = None,
) -> TrueOpenStreamAdapter:
    """Create a streaming-capable TrueOpen TTS adapter with strict chunk limits."""
    engine = TrueOpenTTS(
        api_key=api_key,
        base_url=base_url,
        model=model,
        voice=voice,
        speed=speed,
        max_chars=max_chars,
        max_bytes=max_bytes,
        inner=inner,
    )
    return TrueOpenStreamAdapter(
        tts_engine=engine,
        max_chars=max_chars,
        max_bytes=max_bytes,
    )
