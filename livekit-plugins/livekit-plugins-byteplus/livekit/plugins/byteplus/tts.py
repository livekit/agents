# Copyright 2026 LiveKit, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import asyncio
import base64
import binascii
import copy
import json
import math
import os
import re
import sys
import unicodedata
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Collection
from contextlib import aclosing, suppress
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import cache
from itertools import accumulate
from types import SimpleNamespace
from typing import Any, TypeVar
from urllib.parse import quote, urlsplit
from uuid import uuid4
from weakref import WeakSet

import aiohttp
from yarl import URL

from livekit import rtc
from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    tokenize,
    tts,
    utils,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr, TimedString
from livekit.agents.utils import is_given

from .log import logger
from .models import (
    SUPPORTED_AUDIO_FORMATS,
    SUPPORTED_SAMPLE_RATES,
    V3_DEFAULT_VOICE,
    V3_LANGUAGES,
    V3_MODEL,
    V3_SUBTITLE_LANGUAGES,
    V3_VOICES,
    TTSAudioFormat,
    TTSModel,
    TTSSampleRate,
    TTSVoice,
)

if sys.version_info >= (3, 11):
    from asyncio import timeout
else:
    from async_timeout import timeout

DEFAULT_BASE_URL = "https://voice.ap-southeast-1.bytepluses.com"
NUM_CHANNELS = 1
_T = TypeVar("_T")
_WS_HANDSHAKE: ContextVar[tuple[str, URL] | None] = ContextVar(
    "byteplus_ws_handshake", default=None
)


_MAX_EVENT_BYTES = 32 * 1024 * 1024
_MAX_ERROR_BYTES = 4096
_BLANK_RECORD = re.compile(rb"[ \t\r]*")
# Native directives in the overseas API's "Tag Parsing Limitations" table:
# https://docs.byteplus.com/en/docs/byteplusvoice/audiotags
_WS_TAGS = (
    "happy|excited|sad|angry|nervous|fearful|panicked|surprised|disgusted|desperate|frustrated|"
    "sarcastic|stammering|whispering|shouting|muttering|tired|crying|trembling|"
    "laughs|chuckles|"
    "giggles|sobs|scoffs|inhales deeply|gasps|exhales sharply|sighs|pants|wheezing|clears throat|"
    "coughs|groans|sniffs|sneezes|yawns"
).split("|")
_HTTP_ONLY_TAGS = (
    "bored|distressed|disappointed|hopeless|worried|embarrassed|guilty|curious|puzzled|thoughtful|"
    "confident|serious|commanding|pleading|reassuring|sympathetic|indifferent|very low pitch|"
    "low pitch|high pitch|very high pitch|very slow|slow|fast|very fast|very quiet|quiet|loud|"
    "very loud|hurried|soft|weak|in pain|panting|laughing|whimpers|cries|wails|screams|inhales|"
    "exhales|grunts|smacks lips|clicks tongue|laughing hysterically|swallows"
).split("|")
_WS_TAG_PATTERN = re.compile(r"\[(?:" + "|".join(_WS_TAGS) + r")\]")
_HTTP_TAG_PATTERN = re.compile(r"\[(?:" + "|".join(_WS_TAGS + _HTTP_ONLY_TAGS) + r")\]")

# WS and in-band HTTP error events have no failing HTTP status to inspect.
_ERROR_STATUS = {
    name: status
    for status, names in (
        (
            400,
            "validation_error invalid_parameters missing_required_field invalid_voice_id "
            "invalid_voice_settings unsupported_model text_too_long empty_text invalid_text "
            "invalid_output_format invalid_request bad_request malformed_json invalid_content_type "
            "request_too_large",
        ),
        (
            401,
            "authentication_error invalid_api_key missing_api_key invalid_authorization_header "
            "unauthorized",
        ),
        (402, "payment_required insufficient_credits"),
        (
            403,
            "authorization_error forbidden insufficient_permissions voice_access_denied "
            "model_access_denied",
        ),
        (404, "not_found voice_not_found model_not_found pronunciation_dictionary_not_found"),
        (429, "rate_limit_error rate_limit_exceeded concurrent_limit_exceeded"),
        (500, "internal_error"),
    )
    for name in names.split()
}

_CLEANUP_TIMEOUT = 1.0
_LANGUAGE_IDS = {code.lower(): code for code in V3_LANGUAGES}


@dataclass(frozen=True, slots=True)
class _TTSOptions:
    api_key: str
    base_url: str
    request_timeout: float
    voice: str
    audio_format: TTSAudioFormat
    sample_rate: TTSSampleRate
    bit_rate: int | None
    language_code: str | None
    instructions: list[str] | None
    speed: float | None
    volume: float | None
    pitch: int
    similarity_boost: bool | None
    enable_subtitle: bool | None
    pronunciation_dictionary: list[str] | None
    session_id: str | None
    text_normalization: bool | None
    enable_markdown_filter: bool | None
    silence_duration: int | None


class TTS(tts.TTS):
    """Overseas Seed TTS 3.0 with HTTP and bidirectional WebSocket synthesis."""

    def __init__(
        self,
        *,
        voice: TTSVoice | str = V3_DEFAULT_VOICE,
        model: TTSModel | str = V3_MODEL,
        api_key: str | None = None,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        request_timeout: float = 60.0,
        audio_format: TTSAudioFormat = "pcm",
        sample_rate: NotGivenOr[TTSSampleRate] = NOT_GIVEN,
        bit_rate: int | None = None,
        language_code: str | None = None,
        instructions: list[str] | None = None,
        speed: float | None = None,
        volume: float | None = None,
        pitch: int = 0,
        similarity_boost: bool | None = None,
        enable_subtitle: bool | None = None,
        pronunciation_dictionary: list[str] | None = None,
        session_id: str | None = None,
        text_normalization: bool | None = None,
        enable_markdown_filter: bool | None = None,
        silence_duration: int | None = None,
        first_sentence_flush: bool = False,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a BytePlus Seed TTS 3.0 provider.

        Args:
            voice: Overseas 3.0 speaker ID or an authorized cloned voice ID.
            model: The supported overseas model, ``dola-seed-tts-3.0``.
            api_key: API key. If omitted, read ``BYTEPLUS_API_KEY``.
            base_url: HTTPS API origin. Defaults to Asia Pacific; may also be set via
                ``BYTEPLUS_TTS_BASE_URL``.
            request_timeout: Timeout in seconds for an HTTP request or WebSocket operation.
            audio_format: ``pcm``, ``mp3``, or ``ogg_opus``. PCM is the default.
            sample_rate: Sample rate in Hz. Defaults to 24000, or 48000 for Ogg Opus.
            bit_rate: MP3/Opus bitrate in bits per second, or ``None`` for the service default.
            language_code: Language or dialect code. Defaults to ``auto`` on the service.
            instructions: Delivery instructions, e.g. ``["Warm and natural"]``.
            speed: Speed multiplier from 0.5 to 2.0. Defaults to 1.0.
            volume: Volume multiplier from 0.5 to 2.0. Defaults to 1.0.
            pitch: Pitch adjustment from -12 to 12.
            similarity_boost: Optional similarity boost for cloned voices.
            enable_subtitle: Request provider word timings. Not available at the EU endpoint.
            pronunciation_dictionary: Pronunciation or replacement rules in ``term/correction``
                form.
            session_id: ID used to connect sequential requests within a conversation.
            text_normalization: Normalize numbers, dates, and similar text.
            enable_markdown_filter: Parse Markdown in the text.
            silence_duration: Trailing silence from 0 to 30000 ms, for HTTP only.
            first_sentence_flush: Submit the first spoken sentence early while input is open.
                Both settings use LiveKit's streaming sentence tokenizer for the entire input.
            http_session: Optional caller-managed session used by both transports.

        Raises:
            ValueError: If any option violates the provider contract.
        """
        _validate_model(model)
        if not isinstance(first_sentence_flush, bool):
            raise ValueError("first_sentence_flush must be a boolean")
        key = api_key if api_key is not None else os.getenv("BYTEPLUS_API_KEY")
        if not key:
            raise ValueError("BytePlus 3.0 requires api_key or BYTEPLUS_API_KEY")
        origin = (
            base_url
            if is_given(base_url)
            else os.getenv("BYTEPLUS_TTS_BASE_URL") or DEFAULT_BASE_URL
        )
        rate: TTSSampleRate = (
            sample_rate
            if is_given(sample_rate)
            else (48000 if audio_format == "ogg_opus" else 24000)
        )
        self._opts = _validate_options(
            _TTSOptions(
                api_key=key,
                base_url=origin,
                request_timeout=request_timeout,
                voice=voice,
                audio_format=audio_format,
                sample_rate=rate,
                bit_rate=bit_rate,
                language_code=language_code,
                instructions=copy.deepcopy(instructions),
                speed=speed,
                volume=volume,
                pitch=pitch,
                similarity_boost=similarity_boost,
                enable_subtitle=enable_subtitle,
                pronunciation_dictionary=copy.deepcopy(pronunciation_dictionary),
                session_id=session_id,
                text_normalization=text_normalization,
                enable_markdown_filter=enable_markdown_filter,
                silence_duration=silence_duration,
            )
        )
        super().__init__(
            capabilities=tts.TTSCapabilities(
                streaming=not self._opts.silence_duration,
                aligned_transcript=enable_subtitle is True,
            ),
            sample_rate=rate,
            num_channels=NUM_CHANNELS,
        )
        self._session = http_session
        self._first_sentence_flush = first_sentence_flush
        self._streams: WeakSet[_WebSocketStream] = WeakSet()
        self._chunked_streams: WeakSet[ChunkedStream] = WeakSet()

    @property
    def model(self) -> str:
        return V3_MODEL

    @property
    def provider(self) -> str:
        return "BytePlus"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._session = utils.http_context.http_session()
        return self._session

    def update_options(
        self,
        *,
        voice: NotGivenOr[TTSVoice | str] = NOT_GIVEN,
        model: NotGivenOr[TTSModel | str] = NOT_GIVEN,
        audio_format: NotGivenOr[TTSAudioFormat] = NOT_GIVEN,
        bit_rate: NotGivenOr[int | None] = NOT_GIVEN,
        language_code: NotGivenOr[str | None] = NOT_GIVEN,
        instructions: NotGivenOr[list[str] | None] = NOT_GIVEN,
        speed: NotGivenOr[float | None] = NOT_GIVEN,
        volume: NotGivenOr[float | None] = NOT_GIVEN,
        pitch: NotGivenOr[int] = NOT_GIVEN,
        similarity_boost: NotGivenOr[bool | None] = NOT_GIVEN,
        enable_subtitle: NotGivenOr[bool | None] = NOT_GIVEN,
        pronunciation_dictionary: NotGivenOr[list[str] | None] = NOT_GIVEN,
        session_id: NotGivenOr[str | None] = NOT_GIVEN,
        text_normalization: NotGivenOr[bool | None] = NOT_GIVEN,
        enable_markdown_filter: NotGivenOr[bool | None] = NOT_GIVEN,
        silence_duration: NotGivenOr[int | None] = NOT_GIVEN,
    ) -> None:
        """Validate and apply updates to subsequently created streams.

        Omitted options keep their values. Pass ``None`` to clear an optional setting.
        The sample rate is fixed at construction, and the model must remain Seed TTS 3.0.
        """
        if is_given(model):
            _validate_model(model)
        opts = self._opts
        self._opts = _validate_options(
            replace(
                opts,
                voice=_updated(opts.voice, voice),
                audio_format=_updated(opts.audio_format, audio_format),
                bit_rate=_updated(opts.bit_rate, bit_rate),
                language_code=_updated(opts.language_code, language_code),
                instructions=_updated(opts.instructions, instructions),
                speed=_updated(opts.speed, speed),
                volume=_updated(opts.volume, volume),
                pitch=_updated(opts.pitch, pitch),
                similarity_boost=_updated(opts.similarity_boost, similarity_boost),
                enable_subtitle=_updated(opts.enable_subtitle, enable_subtitle),
                pronunciation_dictionary=_updated(
                    opts.pronunciation_dictionary, pronunciation_dictionary
                ),
                session_id=_updated(opts.session_id, session_id),
                text_normalization=_updated(opts.text_normalization, text_normalization),
                enable_markdown_filter=_updated(
                    opts.enable_markdown_filter, enable_markdown_filter
                ),
                silence_duration=_updated(opts.silence_duration, silence_duration),
            )
        )
        self._capabilities.streaming = not self._opts.silence_duration
        self._capabilities.aligned_transcript = self._opts.enable_subtitle is True

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        ssml: bool = False,
    ) -> ChunkedStream:
        """Stream audio over HTTP for a complete text or SSML document."""
        if not ssml and len(text) > 10000:
            raise ValueError("BytePlus 3.0 HTTP text cannot exceed 10000 characters")
        stream = ChunkedStream(tts=self, input_text=text, conn_options=conn_options, ssml=ssml)
        self._chunked_streams.add(stream)
        return stream

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.SynthesizeStream:
        """Send incremental text and receive audio on a bidirectional WebSocket.

        Use one stream per LiveKit segment. Whitespace-only input ends normally.
        """
        if self._opts.silence_duration:
            raise ValueError("silence_duration is only supported by the 3.0 HTTP endpoint")
        stream = _WebSocketStream(tts=self, conn_options=conn_options)
        self._streams.add(stream)
        return stream

    async def aclose(self) -> None:
        """Cancel outstanding synthesis without closing the caller-managed session."""
        await asyncio.gather(
            *(stream.aclose() for stream in list(self._streams)),
            *(stream.aclose() for stream in list(self._chunked_streams) if not stream.done),
        )


class ChunkedStream(tts.ChunkedStream):
    """Single-request HTTP stream for complete text or SSML."""

    def __init__(
        self,
        *,
        tts: TTS,
        input_text: str,
        conn_options: APIConnectOptions,
        ssml: bool = False,
    ) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = tts._opts
        self._ssml = ssml

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        request_id = str(uuid4())
        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._opts.sample_rate,
            num_channels=NUM_CHANNELS,
            mime_type="audio/pcm",
        )
        if not self._input_text or self._input_text.isspace():
            return

        try:
            await _request_http(
                session=self._tts._ensure_session(),
                opts=self._opts,
                text=self._input_text,
                output_emitter=output_emitter,
                conn_options=self._conn_options,
                request_id=request_id,
                ssml=self._ssml,
            )
        except APIError as exc:
            # Settle the emitter before deciding whether a retry would replay audio.
            await output_emitter.aclose()
            if isinstance(exc, APIStatusError) and exc.status_code == 499:
                # Core swallows a bare 499 as local cancellation. Retain the remote response.
                raise APIConnectionError("BytePlus TTS returned HTTP 499", retryable=False) from exc
            if output_emitter.pushed_duration() > 0.0:
                exc.retryable = False
            raise


class _WebSocketStream(tts.SynthesizeStream):
    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions) -> None:
        self._opts = tts._opts
        self._session = tts._ensure_session()
        self._first_sentence_flush = tts._first_sentence_flush
        super().__init__(tts=tts, conn_options=conn_options)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        # _run is invoked again on SDK retries: never reuse a consumed tokenizer.
        sentences = tokenize.blingfire.SentenceTokenizer(
            min_sentence_len=1, stream_context_len=1, retain_format=True
        ).stream()
        input_done = asyncio.Event()
        first_batch_chars = 0 if self._first_sentence_flush else None

        async def forward_input() -> None:
            nonlocal first_batch_chars
            has_input = False
            whitespace = ""
            async for item in self._input_ch:
                if isinstance(item, str):
                    has_input = True
                    if first_batch_chars is not None:
                        first_batch_chars += sum(map(str.isalnum, item))
                    # With retain_format a trailing space can look like a second sentence.
                    # Carry it into the next chunk so "Dr. " does not end a sentence.
                    text = whitespace + item
                    content = text.rstrip()
                    whitespace = text[len(content) :]
                    if content:
                        sentences.push_text(content)
                elif has_input and not sentences.closed:
                    # The SDK supports one nonempty segment per stream. Drain its tokenizer
                    # on flush even if the caller leaves the input channel open for now.
                    if whitespace:
                        sentences.push_text(whitespace)
                    sentences.end_input()
            if not sentences.closed:
                sentences.end_input()
            input_done.set()

        async def sentence_batches() -> AsyncGenerator[str | None, None]:
            nonlocal first_batch_chars
            has_pending = False
            async for ev in sentences:
                # A trailing dash or space does not start the next sentence.
                early = (
                    first_batch_chars is not None
                    and not sentences.closed
                    and first_batch_chars > sum(map(str.isalnum, ev.token))
                )
                first_batch_chars = None
                yield ev.token
                if early:
                    yield None
                has_pending = not early
            if has_pending and not input_done.is_set():
                yield None  # explicit SDK flush before end_input()
            await input_done.wait()

        async with aclosing(sentence_batches()) as batches:
            tasks = [
                asyncio.create_task(forward_input()),
                asyncio.create_task(self._synthesize(output_emitter, batches)),
            ]
            try:
                await asyncio.gather(*tasks)
            finally:
                await utils.aio.cancel_and_wait(*tasks)
                await sentences.aclose()

    async def _synthesize(
        self, output_emitter: tts.AudioEmitter, batches: AsyncIterator[str | None]
    ) -> None:
        request_id = str(uuid4())
        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._opts.sample_rate,
            num_channels=NUM_CHANNELS,
            mime_type="audio/pcm",
            stream=True,
        )
        first = await anext(batches, None)
        if first is None:
            return
        output_emitter.start_segment(segment_id=request_id)
        audio = _AudioSink(output_emitter, self._opts)
        ws = None
        try:
            start = asyncio.get_running_loop().time()
            async with timeout(self._conn_options.timeout):
                ws = await _connect_ws(self._session, self._opts, request_id)
                async with timeout(self._opts.request_timeout):
                    await ws.send_json({"event": "init", **_build_config(self._opts)})
                    while True:
                        event = await _receive(ws, request_id)
                        kind = _event_kind(event, request_id)
                        if kind == "ready":
                            if session_id := event.get("session_id"):
                                output_emitter._note_provider_request_id(session_id)
                            break
                        if kind == "error":
                            raise _status_error(event, request_id=request_id)
                        if kind != "unknown":
                            raise _invalid("received a synthesis event before ready", request_id)
            self._acquire_time = asyncio.get_running_loop().time() - start
            await self._exchange(ws, first, batches, audio, output_emitter, request_id)
        except asyncio.CancelledError:
            if ws is not None and not ws.closed:
                with suppress(Exception):
                    async with timeout(_CLEANUP_TIMEOUT):
                        await ws.send_json({"event": "interrupt"})
            raise
        except asyncio.TimeoutError as exc:
            raise APITimeoutError(
                "BytePlus WebSocket timed out", retryable=not audio.samples
            ) from exc
        except aiohttp.ClientResponseError as exc:
            if exc.status == 499:
                raise APIConnectionError(
                    "BytePlus handshake rejected (499)", retryable=False
                ) from exc
            raise APIStatusError(
                f"BytePlus WebSocket handshake failed: {exc.message}",
                status_code=exc.status,
                request_id=request_id,
                retryable=not audio.samples and (exc.status in (408, 429) or exc.status >= 500),
            ) from exc
        except (aiohttp.ClientError, OSError) as exc:
            raise APIConnectionError(
                "BytePlus WebSocket failed", retryable=not audio.samples
            ) from exc
        except APIError as exc:
            if audio.samples:
                exc.retryable = False
            raise
        finally:
            await audio.aclose()
            if ws is not None:
                with suppress(Exception):
                    async with timeout(_CLEANUP_TIMEOUT):
                        await ws.close()

    async def _exchange(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        first: str,
        batches: AsyncIterator[str | None],
        audio: _AudioSink,
        output: tts.AudioEmitter,
        request_id: str,
    ) -> None:
        pending = 0
        progress = asyncio.Event()
        closing = closed = reading = final_expects_audio = False

        async def send() -> None:
            nonlocal closing, final_expects_audio, pending
            item: str | None = first
            while True:
                async with timeout(self._opts.request_timeout):
                    if item is None:
                        pending += 1
                        progress.set()
                        await ws.send_json({"event": "flush"})
                        final_expects_audio = False
                    else:
                        self._mark_started()
                        await ws.send_json({"event": "text", "content": item})
                        final_expects_audio = True
                try:
                    item = await anext(batches)
                except StopAsyncIteration:
                    break
            closing = True
            progress.set()
            async with timeout(self._opts.request_timeout):
                await ws.send_json({"event": "close"})

        async def receive() -> None:
            nonlocal closed, reading, pending
            while True:
                reading = True
                progress.set()
                event = await _receive(ws, request_id)
                reading = False
                progress.set()
                kind = _handle_event(
                    event,
                    output_emitter=output,
                    request_id=request_id,
                    audio=audio,
                    tags=_WS_TAG_PATTERN,
                )
                if kind == "flushed":
                    if pending:
                        pending -= 1
                        await audio.finish_batch(expected=True)
                    output.flush()
                elif kind == "closed":
                    if not closing:
                        raise _invalid("session ended before close", request_id)
                    await audio.finish_batch(
                        expected=final_expects_audio or pending > 0, final=True
                    )
                    closed = True
                    progress.set()
                    return
                elif kind == "ready":
                    raise _invalid("received ready twice", request_id)

        async def watch_response() -> None:
            # A producer can pause indefinitely. Time only outstanding server responses.
            while not closed:
                progress.clear()
                if reading and (pending or closing):
                    async with timeout(self._opts.request_timeout):
                        await progress.wait()
                else:
                    await progress.wait()

        tasks = [asyncio.create_task(coro) for coro in (receive(), send(), watch_response())]
        try:
            await asyncio.gather(*tasks)
        finally:
            await utils.aio.cancel_and_wait(*tasks)


class _OggAudioPages:
    """Detect completed Opus audio pages without retaining their payload or waiting for PyAV."""

    def __init__(self) -> None:
        self._header = bytearray()
        self._body_left = 0
        self._audio_page = False

    def push(self, data: bytes) -> bool:
        completed_audio = False
        pos = 0
        while pos < len(data):
            if self._body_left:
                n = min(self._body_left, len(data) - pos)
                pos += n
                self._body_left -= n
                if not self._body_left:
                    completed_audio |= self._audio_page
                continue
            # An Ogg page has a 27-byte header and at most 255 lacing values.
            header = self._header
            size = 27 if len(header) < 27 else 27 + header[26]
            n = min(size - len(header), len(data) - pos)
            header.extend(data[pos : pos + n])
            pos += n
            if len(header) < 27 or len(header) < 27 + header[26]:
                continue
            if header[:5] != b"OggS\x00":
                raise APIConnectionError("BytePlus returned an invalid Ogg page")
            self._body_left = sum(header[27:])
            # OpusHead and OpusTags pages have granule 0; -1 denotes a
            # continuation page on which no packet finishes.
            self._audio_page = int.from_bytes(header[6:14], "little", signed=True) > 0
            header.clear()
        return completed_audio


class _AudioSink:
    """Track playable PCM independently of the emitter's asynchronous buffering."""

    def __init__(self, output: tts.AudioEmitter, opts: _TTSOptions) -> None:
        self._output = output
        self._format = opts.audio_format
        self._rate = opts.sample_rate
        self._decoder: utils.codecs.AudioStreamDecoder | None = None
        self._forward_task: asyncio.Task[None] | None = None
        self._partial_pcm = b""
        self._batch_start = 0
        self._batch_has_bytes = False
        self._ogg = _OggAudioPages() if self._format == "ogg_opus" else None
        self._ogg_audio_in_batch = False
        self._ogg_spoken_pending = False
        self.samples = 0

    @property
    def sample_rate(self) -> int:
        return self._rate

    def push(self, data: bytes) -> None:
        self._batch_has_bytes = True
        if self._format == "pcm":
            data = self._partial_pcm + data
            samples, remainder = divmod(len(data), 2 * NUM_CHANNELS)
            self._partial_pcm = data[-remainder:] if remainder else b""
            if samples:
                self._output.push(data[:-remainder] if remainder else data)
                self.samples += samples
            return
        if self._decoder is None:
            self._decoder = utils.codecs.AudioStreamDecoder(
                sample_rate=self._rate,
                num_channels=NUM_CHANNELS,
                format="audio/ogg" if self._format == "ogg_opus" else "audio/mp3",
            )
            self._forward_task = asyncio.create_task(self._forward(self._decoder))
        if self._ogg:
            self._ogg_audio_in_batch |= self._ogg.push(data)
        self._decoder.push(data)

    async def _forward(self, decoder: utils.codecs.AudioStreamDecoder) -> None:
        async for frame in decoder:
            if frame.samples_per_channel:
                self._output.push_frame(frame)
                self.samples += frame.samples_per_channel

    async def finish_batch(self, *, expected: bool, final: bool = False) -> None:
        # MP3 files are independent per batch; Ogg pages can span flush boundaries.
        if self._decoder is not None and (final or self._format == "mp3"):
            self._decoder.end_input()
            assert self._forward_task is not None
            await self._forward_task
            await self.aclose()
        has_samples = self.samples > self._batch_start
        if self._format == "mp3" and self._batch_has_bytes and not has_samples:
            raise APIConnectionError("BytePlus MP3 batch contained no decodable audio")
        # Keep the Ogg decoder open: an identification header in one batch can
        # be followed by audio pages in the next. Validate decoded samples at EOF.
        # An empty batch has no payload to validate. Keep reading for the provider's
        # final result; LiveKit checks for no audio if the entire request ends empty.
        expected = expected and self._batch_has_bytes
        if expected and (
            (self._format != "ogg_opus" and not has_samples) or (final and not self.samples)
        ):
            raise APIConnectionError("BytePlus audio batch contained no decodable samples")
        if self._ogg:
            self._ogg_spoken_pending = (self._ogg_spoken_pending or expected) and not (
                self._ogg_audio_in_batch
            )
            self._ogg_audio_in_batch = False
            if final and self._ogg_spoken_pending:
                raise APIConnectionError("BytePlus ended a spoken Ogg batch without audio")
        self._partial_pcm = b""
        self._batch_start = self.samples
        self._batch_has_bytes = False

    async def aclose(self) -> None:
        if self._forward_task is not None:
            await utils.aio.cancel_and_wait(self._forward_task)
            self._forward_task = None
        if self._decoder is not None:
            await self._decoder.aclose()
            self._decoder = None


@cache
def _websocket_trace() -> aiohttp.TraceConfig:
    # aiohttp.ws_connect has no allow_redirects argument. Capture request-local
    # identity before any redirect instead of relying on mutable request headers.
    trace = aiohttp.TraceConfig()

    async def request_start(
        _session: aiohttp.ClientSession,
        context: SimpleNamespace,
        params: aiohttp.TraceRequestStartParams,
    ) -> None:
        attempt = _WS_HANDSHAKE.get()
        context.byteplus_request_id = (
            attempt[0] if attempt and params.method == "GET" and params.url == attempt[1] else None
        )

    async def reject_redirect(
        _session: aiohttp.ClientSession,
        context: SimpleNamespace,
        params: aiohttp.TraceRequestRedirectParams,
    ) -> None:
        if context.byteplus_request_id is not None:
            params.response.close()
            raise APIStatusError(
                "BytePlus WebSocket handshake returned a redirect",
                status_code=params.response.status,
                request_id=context.byteplus_request_id,
                retryable=False,
            )

    trace.on_request_start.append(request_start)
    trace.on_request_redirect.append(reject_redirect)
    trace.freeze()
    return trace


async def _connect_ws(
    session: aiohttp.ClientSession, opts: _TTSOptions, request_id: str
) -> aiohttp.ClientWebSocketResponse:
    trace = _websocket_trace()
    if trace not in session.trace_configs:
        # Install once for the session's lifetime. Append does not shift an
        # in-flight request's iterator over caller-supplied TraceConfigs.
        session.trace_configs.append(trace)
    url = _request_url(opts, websocket=True)
    token = _WS_HANDSHAKE.set((request_id, URL(url)))
    try:
        return await session.ws_connect(url, headers=_request_headers(opts, request_id=request_id))
    finally:
        _WS_HANDSHAKE.reset(token)


async def _receive(ws: aiohttp.ClientWebSocketResponse, request_id: str) -> dict[str, Any]:
    message = await ws.receive()
    if message.type not in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
        raise APIConnectionError(f"BytePlus WebSocket ended before final CLOSED ({message.type!s})")
    return _parse_event(message.data, request_id=request_id)


def _updated(current: _T, value: NotGivenOr[_T]) -> _T:
    return copy.deepcopy(value) if is_given(value) else current


def _validate_model(model: str) -> None:
    if model != V3_MODEL:
        raise ValueError(f"BytePlus TTS only supports model='{V3_MODEL}'")


def _validate_options(opts: _TTSOptions) -> _TTSOptions:
    _validate_non_empty_string("api_key", opts.api_key)
    _validate_non_empty_string("voice", opts.voice)
    origin = _validate_base_url(opts.base_url)
    _validate_number_range("request_timeout", opts.request_timeout, (0.001, float("inf")))
    _validate_choice("audio_format", opts.audio_format, SUPPORTED_AUDIO_FORMATS)
    _validate_choice("sample_rate", opts.sample_rate, SUPPORTED_SAMPLE_RATES)
    if opts.audio_format == "ogg_opus" and opts.sample_rate != 48000:
        raise ValueError("BytePlus 3.0 ogg_opus requires sample_rate=48000")
    if opts.bit_rate is not None:
        if opts.audio_format == "pcm":
            raise ValueError("bit_rate is only supported with MP3 or Ogg Opus")
        allowed = (64000,) if opts.sample_rate == 8000 else (64000, 160000)
        _validate_choice("bit_rate", opts.bit_rate, allowed)

    for name, value in (("speed", opts.speed), ("volume", opts.volume)):
        if value is not None:
            _validate_number_range(name, value, (0.5, 2.0))
    _validate_int_range("pitch", opts.pitch, (-12, 12))
    if opts.silence_duration is not None:
        _validate_int_range("silence_duration", opts.silence_duration, (0, 30000))
    if opts.instructions is not None and (
        not isinstance(opts.instructions, list)
        or any(not isinstance(item, str) or not item.strip() for item in opts.instructions)
    ):
        raise ValueError("instructions must be a list of non-empty strings")
    if opts.session_id is not None:
        _validate_non_empty_string("session_id", opts.session_id)
    if opts.language_code is not None:
        _validate_non_empty_string("language_code", opts.language_code)
        lang = LanguageCode(opts.language_code)
        # Keep provider-specific casing (e.g. zh-CN-x-sichuan) for accepted variants.
        language_code = _LANGUAGE_IDS.get(lang.lower(), lang.language)
        _validate_choice("language_code", language_code, V3_LANGUAGES)
        opts = replace(opts, language_code=language_code)
    for name, value in (
        ("text_normalization", opts.text_normalization),
        ("enable_markdown_filter", opts.enable_markdown_filter),
        ("similarity_boost", opts.similarity_boost),
        ("enable_subtitle", opts.enable_subtitle),
    ):
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean or None")
    if opts.enable_subtitle:
        if origin == "voice.eu-west.bytepluses.com":
            raise ValueError("BytePlus 3.0 subtitles are not supported at the EU endpoint")
        if opts.language_code is not None and opts.language_code not in V3_SUBTITLE_LANGUAGES:
            raise ValueError(f"BytePlus 3.0 subtitles are not supported for {opts.language_code!r}")
    if opts.similarity_boost is True and opts.voice in V3_VOICES:
        raise ValueError("similarity_boost is only supported for cloned voices")
    rules = opts.pronunciation_dictionary
    if rules is not None and (
        not isinstance(rules, list)
        or any(
            not isinstance(rule, str)
            or "/" not in rule
            or not all(part.strip() for part in rule.split("/", 1))
            for rule in rules
        )
    ):
        raise ValueError("pronunciation_dictionary must be a list of 'term/correction' rules")
    return opts


def _validate_non_empty_string(name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError(f"{name} must not contain control characters")


def _validate_base_url(value: str) -> str:
    _validate_non_empty_string("base_url", value)
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("base_url must be an absolute HTTPS URL to protect API credentials")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("base_url must not contain embedded credentials")
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise ValueError("base_url must be an origin without a path, query string, or fragment")
    try:
        _ = parsed.port  # urlsplit defers port validation until this property is accessed.
    except ValueError as exc:
        raise ValueError("base_url must contain a valid port") from exc
    return parsed.hostname.removesuffix(".")


def _validate_choice(name: str, value: object, choices: Collection[object]) -> None:
    # SDK language codes are str subclasses; numeric choices still exclude bool and floats.
    if isinstance(value, str):
        valid = value in choices
    else:
        valid = any(type(value) is type(choice) and value == choice for choice in choices)
    if not valid:
        raise ValueError(f"{name} must be one of {sorted(choices, key=str)}")


def _validate_int_range(name: str, value: object, bounds: tuple[int, int]) -> None:
    minimum, maximum = bounds
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")


def _validate_number_range(name: str, value: object, bounds: tuple[float, float]) -> None:
    minimum, maximum = bounds
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not minimum <= value <= maximum
        or (isinstance(value, float) and not math.isfinite(value))
    ):
        raise ValueError(f"{name} must be a finite number between {minimum} and {maximum}")


def _build_config(opts: _TTSOptions) -> dict[str, Any]:
    """Build the shared HTTP body / WebSocket init fields, without input or framing."""
    output: dict[str, Any] = {"format": opts.audio_format, "sample_rate": opts.sample_rate}
    if opts.bit_rate is not None:
        output["bit_rate"] = opts.bit_rate
    voice: dict[str, Any] = {
        "speed": opts.speed if opts.speed is not None else 1.0,
        "volume": opts.volume if opts.volume is not None else 1.0,
        "pitch": opts.pitch,
    }
    if opts.instructions is not None:
        voice["instructions"] = opts.instructions
    if opts.similarity_boost is not None:
        voice["similarity_boost"] = opts.similarity_boost

    optional = {
        "language_code": opts.language_code,
        "session_id": opts.session_id,
        "enable_subtitle": opts.enable_subtitle,
        "text_normalization": opts.text_normalization,
        "enable_markdown_filter": opts.enable_markdown_filter,
        "pronunciation_dictionary": (
            {"tone": opts.pronunciation_dictionary}
            if opts.pronunciation_dictionary is not None
            else None
        ),
    }
    return {
        "model_id": V3_MODEL,
        "output_format": output,
        "voice_settings": voice,
        **{key: value for key, value in optional.items() if value is not None},
    }


def _request_url(opts: _TTSOptions, *, websocket: bool) -> str:
    origin = urlsplit(opts.base_url)
    path = f"/api/v3/text-to-speech/{quote(opts.voice, safe='')}/streaming"
    if websocket:
        return origin._replace(scheme="wss", path=path + "-input").geturl()
    return origin._replace(path=path).geturl()


def _request_headers(opts: _TTSOptions, *, request_id: str) -> dict[str, str]:
    return {
        "Content-Type": "application/json",
        "X-Api-Key": opts.api_key,
        "X-Request-Id": request_id,
    }


def _invalid(detail: str, request_id: str) -> APIStatusError:
    return APIStatusError(f"BytePlus TTS: {detail}", request_id=request_id, retryable=False)


def _seconds(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 <= value <= sys.float_info.max
    )


def _event_kind(event: dict[str, Any], request_id: str) -> str:
    kind = event.get("event")
    if kind == "ready":
        if isinstance(event.get("session_id", ""), str):
            return "ready"
    elif kind == "audio":
        if isinstance(event.get("audio"), str) and event["audio"]:
            return "audio"
    elif kind == "alignment":
        words = event.get("words")
        if not isinstance(words, list) or not isinstance(event.get("text", ""), str):
            raise _invalid("invalid alignment event", request_id)
        for word in words:
            if (
                not isinstance(word, dict)
                or not isinstance(word.get("word"), str)
                or not _seconds(word.get("startTime"))
                or not _seconds(word.get("endTime"))
                or word["endTime"] < word["startTime"]
            ):
                raise _invalid("invalid alignment word or timestamps", request_id)
        return "alignment"
    elif kind == "final":
        if event.get("is_final", True) is True:
            if event.get("reason") == "TTS_STREAM_FINAL_REASON_FLUSHED":
                return "flushed"
            if event.get("reason") == "TTS_STREAM_FINAL_REASON_CLOSED":
                return "closed"
    elif kind == "error":
        details = event.get("error")
        if (
            isinstance(details, dict)
            and (details.get("code") or details.get("type"))
            and all(
                isinstance(details.get(k, ""), str)
                for k in ("code", "type", "message", "request_id")
            )
            and (details.get("param") is None or isinstance(details["param"], str))
        ):
            return "error"
    elif (
        isinstance(kind, str)
        and kind.strip()
        and kind.isprintable()
        and kind not in ("init", "text", "flush", "close", "interrupt")
    ):
        logger.debug("Ignoring unknown BytePlus TTS event: %.64s", kind)
        return "unknown"
    raise _invalid("malformed or unexpected server event", request_id)


def _visible_tokens(tokens: list[str], segment: str, tags: re.Pattern[str]) -> list[str]:
    if not any("[" in token for token in tokens):
        return tokens
    # A directive can span provider words. Use the subtitle's own spacing if available.
    offsets: list[int] = []
    pos = 0
    for token in tokens:
        start = segment.find(token, pos)
        if start < 0:
            segment = "".join(tokens)
            offsets = list(accumulate(map(len, tokens[:-1]), initial=0))
            break
        offsets.append(start)
        pos = start + len(token)
    hidden = bytearray(len(segment))
    for match in tags.finditer(segment):
        hidden[match.start() : match.end()] = b"\1" * len(match[0])
    return [
        "".join(c for i, c in enumerate(token, start) if not hidden[i])
        for token, start in zip(tokens, offsets, strict=True)
    ]


def _timed_words(event: dict[str, Any], tags: re.Pattern[str]) -> list[TimedString]:
    """Format one provider alignment. Never look up the LLM text or offset the audio clock."""
    words = event["words"]
    raw = event.get("text", "")
    tokens = _visible_tokens([w["word"] for w in words], raw, tags)
    pairs = [(w, t) for w, t in zip(words, tokens, strict=True) if t]
    text = tags.sub("", raw)
    if not any(token.strip() for _, token in pairs):
        return [TimedString(text)] if text.strip() else []

    def separators(s: str) -> bool:
        return all(c.isspace() or unicodedata.category(c).startswith(("P", "S")) for c in s)

    parts: list[str] = []
    pos = 0
    for _, token in pairs:
        start = text.find(token, pos)
        if start < 0:
            # The service can spell out a number in words but use digits in its text.
            # In that case the spoken tokens, with their actual timings, are authoritative.
            parts = []
            for _, spoken in pairs:
                boundary = parts[-1][-1] + spoken[0] if parts else ""
                space = " " if boundary.isascii() and boundary.isalnum() else ""
                parts.append(space + spoken)
            break
        if not separators(text[pos:start]):
            return [TimedString(text)]  # Provider text has a gap in word coverage.
        end = start + len(token)
        parts.append(text[pos:end])
        pos = end
    else:
        if not separators(text[pos:]):
            return [TimedString(text)]
        parts[-1] += text[pos:]
    return [
        TimedString(piece, start_time=w["startTime"], end_time=w["endTime"])
        for piece, (w, _) in zip(parts, pairs, strict=True)
    ]


def _reject_constant(token: str) -> None:
    raise ValueError(f"invalid JSON constant {token}")


def _parse_event(raw: str | bytes, *, request_id: str) -> dict[str, Any]:
    """Decode a complete JSONL record or WS message; a framed partial JSON is invalid."""
    return _parse_record(raw, request_id=request_id, eof=False)


def _parse_record(raw: str | bytes, *, request_id: str, eof: bool) -> dict[str, Any]:
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    except UnicodeDecodeError as exc:
        if not eof or exc.reason != "unexpected end of data":
            raise _invalid("invalid UTF-8 in server event", request_id) from exc
        # A split code point is recoverable only inside an otherwise valid JSON prefix.
        text = exc.object[: exc.start].decode() + "\ufffd"
    try:
        event = json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        if eof and _truncated_json(exc):
            raise APIConnectionError(f"BytePlus TTS truncated JSON at EOF ({request_id})") from exc
        raise _invalid("invalid JSON in server event", request_id) from exc
    except (ValueError, RecursionError) as exc:
        raise _invalid("invalid JSON in server event", request_id) from exc
    if not isinstance(event, dict):
        raise _invalid("expected a JSON object", request_id)
    return event


def _truncated_json(exc: json.JSONDecodeError) -> bool:
    tail = exc.doc[exc.pos :]
    if not tail or exc.msg.startswith("Unterminated string"):
        return True
    if exc.msg == "Expecting value":
        return tail == "-" or any(word.startswith(tail) for word in ("true", "false", "null"))
    if exc.msg == "Invalid \\uXXXX escape":
        return re.fullmatch(r"u[0-9A-Fa-f]{0,3}", tail) is not None
    if exc.msg == "Expecting ',' delimiter" and tail in (".", "e", "E", "e+", "E+", "e-", "E-"):
        # json treats a partial fraction/exponent as trailing data. A digit must
        # actually complete the number: e.g. `{"n":true.` is corrupt, not truncated.
        try:
            json.loads(exc.doc + "0", parse_constant=_reject_constant)
        except json.JSONDecodeError as complete:
            return complete.pos == len(complete.doc)
    return False


def _status_error(
    body: object, *, request_id: str, http_status: int | None = None
) -> APIStatusError:
    details = body.get("error") if isinstance(body, dict) else None
    details = details if isinstance(details, dict) else {}
    code, kind = details.get("code"), details.get("type")
    status = http_status
    if status is None:
        status = _ERROR_STATUS.get(str(code), _ERROR_STATUS.get(str(kind), -1))
    provider_id = details.get("request_id")
    return APIStatusError(
        f"BytePlus TTS {code or kind or status}: {details.get('message') or 'request failed'}",
        status_code=status,
        body=body,
        request_id=provider_id if isinstance(provider_id, str) and provider_id else request_id,
        retryable=status in (408, 429) or 500 <= status < 600,
    )


def _handle_event(
    event: dict[str, Any],
    *,
    output_emitter: tts.AudioEmitter,
    request_id: str,
    audio: _AudioSink,
    tags: re.Pattern[str],
) -> str:
    """Forward provider audio and subtitles on the same stream-wide audio clock."""
    kind = _event_kind(event, request_id)
    if kind == "error":
        raise _status_error(event, request_id=request_id)
    if kind == "ready" and event.get("session_id"):
        output_emitter._note_provider_request_id(event["session_id"])
    elif kind == "audio":
        try:
            data = base64.b64decode(event["audio"], validate=True)
        except (binascii.Error, ValueError) as exc:
            raise _invalid("invalid base64 audio", request_id) from exc
        audio.push(data)
    elif kind == "alignment":
        if marks := _timed_words(event, tags):
            output_emitter.push_timed_transcript(marks)
            if audio.samples:
                # Late alignment may follow the last PCM frame, even after FLUSHED.
                # Give the emitter a carrier without adding any playback time.
                output_emitter.push_frame(rtc.AudioFrame.create(audio.sample_rate, NUM_CHANNELS, 0))
                output_emitter.flush()
    return kind


async def _records(content: AsyncIterable[bytes], request_id: str) -> AsyncIterator[dict[str, Any]]:
    pending = bytearray()
    async for chunk in content:
        start = 0
        while start < len(chunk):
            newline = chunk.find(b"\n", start)
            end = newline if newline >= 0 else len(chunk)
            if len(pending) + end - start > _MAX_EVENT_BYTES:
                raise _invalid("JSONL event exceeds the maximum size", request_id)
            if newline == -1:
                pending.extend(memoryview(chunk)[start:end])
                break
            # Keep the LF so a one-record chunk needs no slice copy.
            if pending:
                record = b"".join((pending, memoryview(chunk)[start : end + 1]))
                pending.clear()
            else:
                record = chunk[start : end + 1]
            start = end + 1
            if not _BLANK_RECORD.fullmatch(record, 0, len(record) - 1):
                yield _parse_event(record, request_id=request_id)
            del record
    if not _BLANK_RECORD.fullmatch(pending):
        yield _parse_record(bytes(pending), request_id=request_id, eof=True)


async def _error_body(response: aiohttp.ClientResponse) -> object:
    data = bytearray()
    try:
        async for chunk in response.content.iter_any():
            data.extend(chunk[: _MAX_ERROR_BYTES - len(data)])
            if len(data) == _MAX_ERROR_BYTES:
                break
    except (aiohttp.ClientError, OSError, asyncio.TimeoutError):
        pass  # The HTTP status is authoritative even if the error body was lost.
    try:
        return json.loads(data)
    except (ValueError, RecursionError):
        return data.decode("utf-8", errors="replace") or None


async def _request_http(
    *,
    session: aiohttp.ClientSession,
    opts: _TTSOptions,
    text: str,
    output_emitter: tts.AudioEmitter,
    conn_options: APIConnectOptions,
    request_id: str,
    ssml: bool = False,
) -> None:
    """Stream one complete input over HTTP. The caller owns the emitter and retries."""
    body = _build_config(opts)
    body["ssml" if ssml else "text"] = text
    if opts.silence_duration is not None:
        body["silence_duration"] = opts.silence_duration
    provider_id = request_id
    audio = _AudioSink(output_emitter, opts)
    try:
        async with session.post(
            _request_url(opts, websocket=False),
            json=body,
            headers=_request_headers(opts, request_id=request_id),
            timeout=aiohttp.ClientTimeout(
                total=opts.request_timeout,
                connect=conn_options.timeout,
                sock_connect=conn_options.timeout,
            ),
            allow_redirects=False,
            raise_for_status=False,
        ) as response:
            provider_id = response.headers.get("X-Request-Id") or request_id
            output_emitter._note_provider_request_id(provider_id)
            if not 200 <= response.status < 300:
                raise _status_error(
                    await _error_body(response), http_status=response.status, request_id=provider_id
                )
            async for event in _records(response.content.iter_any(), provider_id):
                kind = _handle_event(
                    event,
                    output_emitter=output_emitter,
                    request_id=provider_id,
                    audio=audio,
                    tags=_HTTP_TAG_PATTERN,
                )
                if kind == "closed":
                    await audio.finish_batch(expected=False, final=True)
                    return
            raise APIConnectionError(f"BytePlus TTS response ended before CLOSED ({provider_id})")
    except asyncio.TimeoutError as exc:
        raise APITimeoutError(f"BytePlus TTS HTTP request timed out ({provider_id})") from exc
    except aiohttp.ClientResponseError as exc:
        raise _status_error(exc.message, http_status=exc.status, request_id=provider_id) from exc
    except (aiohttp.ClientError, OSError) as exc:
        permanent = (
            aiohttp.InvalidURL,
            aiohttp.ClientConnectorCertificateError,
            aiohttp.ServerFingerprintMismatch,
        )
        raise APIConnectionError(
            f"BytePlus TTS HTTP connection failed ({provider_id})",
            retryable=not isinstance(exc, permanent),
        ) from exc
    finally:
        await audio.aclose()
