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
from bisect import bisect_right
from collections import deque
from collections.abc import AsyncIterable, AsyncIterator, Callable, Collection, Iterator
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import cache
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
    tts,
    utils,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr, TimedString
from livekit.agents.utils import is_given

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
_WS_STYLE_TAGS = (
    "happy|excited|sad|angry|nervous|fearful|panicked|surprised|disgusted|desperate|frustrated|"
    "sarcastic|stammering|whispering|shouting|muttering|tired|crying|trembling"
).split("|")
_WS_TAGS = _WS_STYLE_TAGS + (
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
_WS_STYLE_PATTERN = re.compile(r"\[(?:" + "|".join(_WS_STYLE_TAGS) + r")\]")
_HTTP_TAG_PATTERN = re.compile(r"\[(?:" + "|".join(_WS_TAGS + _HTTP_ONLY_TAGS) + r")\]")

_FINAL_REASONS = {
    "TTS_STREAM_FINAL_REASON_FLUSHED": "flushed",
    "TTS_STREAM_FINAL_REASON_CLOSED": "closed",
}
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

# Only retain a suffix that can still become a documented WebSocket audio tag.
_TAG_PREFIXES = {"[" + tag[:n] for tag in _WS_TAGS for n in range(len(tag) + 1)}
_MAX_TAG_PREFIX = max(map(len, _TAG_PREFIXES))
_CLEANUP_TIMEOUT = 1.0
_FIRST_SENTENCE_IDLE = 0.12
_LAUGH_TAG = "[laughs]"
_TERMINAL_WORD = re.compile(r"(?<![\w.])([A-Za-z]{3,})\.$")
_ABBREVIATIONS = frozenset(
    "mrs prof rev gen sen gov rep inc ltd etc jan feb mar apr jun jul aug sep sept oct nov dec".split()
)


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
            first_sentence_flush: Submit the first complete sentence during a pause in streamed
                text, so the server can start speaking while the producer is still running.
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

        A loose ``[laughs]`` waits for spoken text, even across a flush. If input
        ends first, the tag is discarded instead of sending a tag-only request.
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


class _Batch(tts.SynthesizeStream._FlushSentinel):
    """An explicit wire flush, distinct from the base class's end-of-input sentinel."""


class _WebSocketText:
    """Keep split directives intact and send a laugh only alongside spoken text."""

    def __init__(self) -> None:
        self._partial = ""
        self._held: list[str] = []
        self._has_laugh = False
        self._sent_in_batch = False

    def push(self, token: str) -> str:
        text = self._partial + token
        left = text.rfind("[", -_MAX_TAG_PREFIX)
        if left != -1 and text[left:] in _TAG_PREFIXES:
            text, self._partial = text[:left], text[left:]
        else:
            self._partial = ""
        ready = self._ready(text)
        if ready:
            self._sent_in_batch = True
        return ready

    def _ready(self, text: str) -> str:
        if not text:
            return ""
        self._has_laugh |= _LAUGH_TAG in text
        if text.isspace() or (
            self._has_laugh and not any(c.isalnum() for c in _WS_TAG_PATTERN.sub("", text))
        ):
            self._held.append(text)
            return ""
        if self._held:
            self._held.append(text)
            text = "".join(self._held)
            self._held.clear()
        self._has_laugh = False
        return text

    def boundary(self, *, final: bool) -> str:
        had_text, self._sent_in_batch = self._sent_in_batch, False
        if not had_text and not self._partial and not self._has_laugh:
            # Only whitespace is buffered. It belongs to the next text, not to
            # a separate synthesis; at EOF there is nothing left to attach it to.
            if final:
                self._held.clear()
            return ""
        if (
            not final
            and self._partial
            and (self._has_laugh or _LAUGH_TAG.startswith(self._partial))
        ):
            return ""  # A partial directive can't establish that a laugh has spoken context.
        text = self._ready(self._partial)
        self._partial = ""
        if not self._held or (self._has_laugh and not final):
            return text
        tail = "".join(self._held)
        self._held.clear()
        if self._has_laugh:
            self._has_laugh = False
            tail = tail.replace(_LAUGH_TAG, "")
            return tail if tail.strip() else ""
        return tail


class _WebSocketStream(tts.SynthesizeStream):
    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions) -> None:
        self._opts = tts._opts
        self._session = tts._ensure_session()
        self._audio: _AudioSink | None = None
        self._auto_submit = tts._first_sentence_flush
        self._idle_timer: asyncio.TimerHandle | None = None
        self._wire_text = _WebSocketText()
        self._input_decided = asyncio.Event()  # first wire-ready text, or empty EOF
        super().__init__(tts=tts, conn_options=conn_options)

    def _cancel_idle_timer(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _on_input_idle(self) -> None:
        self._idle_timer = None
        if not self._task.done() and not self._received_audio:
            self.flush()

    @property
    def _received_audio(self) -> bool:
        return self._audio is not None and self._audio.samples > 0

    def _push_wire_text(self, text: str) -> None:
        if text:
            super().push_text(text)
            self._input_decided.set()

    def push_text(self, token: str) -> None:
        if not token or self._input_ch.closed:
            return
        # Buffer only wire-ready text for the base class: retries, metrics and
        # alignment source offsets must see the same text that BytePlus sees.
        self._push_wire_text(self._wire_text.push(token))
        if not self._auto_submit:
            return
        self._cancel_idle_timer()
        if self._received_audio or "[" in token:
            # Do not introduce a batch boundary inside text using native style tags.
            self._auto_submit = False
            return
        tail = self._pushed_text[-64:].rstrip().rstrip("\"'”’»」』")
        if tail.endswith("."):
            # A decimal point, initial, acronym or common abbreviation isn't a safe boundary.
            match = _TERMINAL_WORD.search(tail)
            if not match or match[1].lower() in _ABBREVIATIONS:
                return
        elif not tail.endswith(("?", "!", "。", "？", "！")):
            return
        self._idle_timer = asyncio.get_running_loop().call_later(
            _FIRST_SENTENCE_IDLE, self._on_input_idle
        )

    def flush(self) -> None:
        self._cancel_idle_timer()
        self._auto_submit = False
        # A wire batch is not a new LiveKit segment. Keep accumulating text and metrics
        # until end_input, including tokens that arrive after this explicit flush.
        if not self._input_ch.closed:
            self._push_wire_text(self._wire_text.boundary(final=False))
            event = _Batch()
            self._input_ch.send_nowait(event)
            self._input_buffer.append(event)

    def end_input(self) -> None:
        self._cancel_idle_timer()
        self._push_wire_text(self._wire_text.boundary(final=True))
        super().flush()
        self._input_ch.close()
        self._input_ended = True
        self._input_decided.set()

    async def aclose(self) -> None:
        self._cancel_idle_timer()
        await super().aclose()

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        request_id = str(uuid4())
        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._opts.sample_rate,
            num_channels=self._tts.num_channels,
            mime_type="audio/pcm",
            stream=True,
        )
        output_emitter.start_segment(segment_id=request_id)
        if self._input_ended and not self._pushed_text:
            return
        audio = self._audio = _AudioSink(output_emitter, self._opts)
        ws: aiohttp.ClientWebSocketResponse | None = None

        async def handshake() -> None:
            nonlocal ws
            start = asyncio.get_running_loop().time()
            async with timeout(self._conn_options.timeout):
                ws = await _connect_ws(self._session, self._opts, request_id)
                async with timeout(self._opts.request_timeout):
                    await ws.send_json({"event": "init", **_build_config(self._opts)})
                async with timeout(self._opts.request_timeout):
                    ready = await _receive(ws, request_id)
                if ready.get("event") not in ("ready", "error"):
                    raise APIConnectionError("BytePlus sent a synthesis event before ready")
                _handle_event(ready, output_emitter=output_emitter, request_id=request_id)
            self._acquire_time = asyncio.get_running_loop().time() - start

        # Preconnect while the producer is working. A discarded turn needs neither
        # a successful connection nor an error/retry from that speculative handshake.
        acquiring = asyncio.create_task(handshake())
        try:
            await self._input_decided.wait()
            if not self._pushed_text:
                return
            await acquiring
            assert ws is not None
            await self._exchange(ws, output_emitter, audio, request_id)
        except asyncio.CancelledError:
            if ws is not None and not ws.closed:
                # An interrupted session has no documented resume sequence; never pool it.
                with suppress(Exception):
                    async with timeout(_CLEANUP_TIMEOUT):
                        await ws.send_json({"event": "interrupt"})
            raise
        except asyncio.TimeoutError as exc:
            raise APITimeoutError(
                "BytePlus WebSocket timed out", retryable=not self._received_audio
            ) from exc
        except aiohttp.ClientResponseError as exc:
            if exc.status == 499:
                # LiveKit treats APIStatusError(499) as a locally cancelled synthesis.
                raise APIConnectionError(
                    "BytePlus WebSocket handshake rejected (499)", retryable=False
                ) from exc
            raise APIStatusError(
                f"BytePlus WebSocket handshake failed: {exc.message}",
                status_code=exc.status,
                request_id=request_id,
                retryable=not self._received_audio
                and (exc.status in (408, 429) or exc.status >= 500),
            ) from exc
        except (aiohttp.ClientError, OSError) as exc:
            raise APIConnectionError(
                "BytePlus WebSocket failed", retryable=not self._received_audio
            ) from exc
        except APIError as exc:
            # Playable samples are already queued. The emitter may still be draining them.
            if self._received_audio:
                exc.retryable = False
            raise
        finally:
            acquiring.cancel()
            await asyncio.gather(acquiring, return_exceptions=True)
            if ws is not None:
                with suppress(Exception):
                    async with timeout(_CLEANUP_TIMEOUT):
                        await ws.close()

    async def _exchange(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        output: tts.AudioEmitter,
        audio: _AudioSink,
        request_id: str,
    ) -> None:
        progress = asyncio.Event()
        closed = False
        closing = False
        reading = False
        final_expects_audio = False
        final_text_end = 0
        pending_batches: deque[tuple[bool, int]] = deque()

        def submitted(expects_audio: bool, text_end: int) -> None:
            pending_batches.append((expects_audio, text_end))
            if len(pending_batches) == 1:
                progress.set()

        async def watch_response() -> None:
            # An idle text producer has no deadline. Once flush or close submits
            # work, bound the time to the next result without blocking further sends.
            while not closed:
                progress.clear()
                if reading and (pending_batches or closing):
                    async with timeout(self._opts.request_timeout):
                        await progress.wait()
                else:
                    await progress.wait()

        async def send() -> None:
            nonlocal closing, final_expects_audio, final_text_end
            final_expects_audio, final_text_end = await self._send_batches(ws, submitted)
            closing = True
            progress.set()
            async with timeout(self._opts.request_timeout):
                await ws.send_json({"event": "close"})

        async def receive() -> None:
            nonlocal closed, reading
            captions = _AlignmentOutput(
                output,
                self._opts.sample_rate,
                _WS_TAG_PATTERN,
                allow_carrier=True,
                streaming=_StreamingAlignment(
                    lambda: self._pushed_text,
                    awaiting_boundary=lambda: bool(pending_batches) or closing,
                    pcm=self._opts.audio_format == "pcm",
                    sample_rate=self._opts.sample_rate,
                ),
            )
            expects_any_audio = False
            while True:
                reading = True
                progress.set()
                try:
                    event = await _receive(ws, request_id)
                finally:
                    # Decode failures and file boundaries are local work. The
                    # network response deadline applies only while reading.
                    reading = False
                    progress.set()
                kind = _handle_event(
                    event,
                    output_emitter=output,
                    request_id=request_id,
                    audio=audio,
                    captions=captions,
                )
                if kind == "flushed":
                    if pending_batches:
                        expected, text_end = pending_batches.popleft()
                        await audio.finish_batch(expected=expected)
                        expects_any_audio |= expected
                        captions.finish(audio.duration, text_end=text_end, expects_audio=expected)
                    output.flush()
                elif kind == "closed":
                    if not closing:
                        raise APIConnectionError("BytePlus ended the session before close")
                    # Without intervening FLUSHED events, only the combined interval
                    # can be checked. Alignment may arrive outside its audio interval.
                    remaining_spoken = int(final_expects_audio) + sum(e for e, _ in pending_batches)
                    await audio.finish_batch(expected=remaining_spoken > 0, final=True)
                    if not self._received_audio:
                        if expects_any_audio:
                            raise APIConnectionError("BytePlus ended a spoken batch without audio")
                        # Only non-spoken input remains valid here. Core's aggregate
                        # no-frames check would otherwise reject e.g. a lone style tag.
                        self._pushed_text = ""
                    captions.finish(
                        audio.duration,
                        text_end=final_text_end,
                        final=True,
                        expects_audio=remaining_spoken == 1,
                    )
                    closed = True
                    progress.set()
                    return
                elif kind == "ready":
                    raise APIConnectionError("BytePlus sent ready twice", retryable=False)

        tasks = [asyncio.create_task(coro) for coro in (receive(), send(), watch_response())]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await audio.aclose()

    async def _send_batches(
        self, ws: aiohttp.ClientWebSocketResponse, submitted: Callable[[bool, int], None]
    ) -> tuple[bool, int]:
        dirty = False
        expects_audio = False
        text_end = 0
        async for item in self._input_ch:
            if isinstance(item, str):
                text_end += len(item)
                if not expects_audio:
                    # Directions are silent; other spoken or vocal text normally produces audio.
                    literal = _WS_STYLE_PATTERN.sub("", item) if "[" in item else item
                    expects_audio = any(c.isalnum() for c in literal)
                self._mark_started()
                async with timeout(self._opts.request_timeout):
                    await ws.send_json({"event": "text", "content": item})
                dirty = True
                # Uncongested aiohttp writes and buffered channel reads need not suspend.
                if not self._input_ch.empty():
                    await asyncio.sleep(0)
            elif isinstance(item, _Batch) and dirty:
                submitted(expects_audio, text_end)
                async with timeout(self._opts.request_timeout):
                    await ws.send_json({"event": "flush"})
                dirty = False
                expects_audio = False
        return expects_audio, text_end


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
    def duration(self) -> float:
        return self.samples / self._rate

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
        has_audio = self._batch_has_bytes if self._format == "ogg_opus" else has_samples
        if expected and (not has_audio or (final and not self.samples)):
            raise APIConnectionError("BytePlus ended a spoken batch without audio")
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
        _validate_choice("language_code", opts.language_code, V3_LANGUAGES)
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
    if kind == "ready" and isinstance(event.get("session_id", ""), str):
        return "ready"
    if kind == "audio" and isinstance(event.get("audio"), str) and event["audio"]:
        return "audio"
    if kind == "alignment":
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
    if kind == "final" and event.get("is_final", True) is True:
        reason = event.get("reason")
        if isinstance(reason, str) and reason in _FINAL_REASONS:
            return _FINAL_REASONS[reason]
    if kind == "error":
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
    raise _invalid("unknown or malformed server event", request_id)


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
    _event_kind(event, request_id)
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


class _AlignmentCursor:
    """Recover sentence-edge whitespace only while provider and source text agree."""

    def __init__(self, source: Callable[[], str], *, offset: int = 0) -> None:
        self._source = source
        self._pos: int | None = offset
        self.matched_end: int | None = None
        self.consumed = offset

    @property
    def exhausted(self) -> bool:
        return self._pos is not None and self._pos == len(self._source())

    def restore(self, segment: str, tags: re.Pattern[str] | None = None) -> str:
        self.matched_end = None
        if self._pos is None:
            return segment
        source = self._source()

        def skip_ignored(pos: int) -> int:
            while pos < len(source):
                if source[pos].isspace():
                    pos += 1
                elif tags and source[pos] == "[" and (tag := tags.match(source, pos)):
                    pos = tag.end()
                else:
                    break
            return pos

        start = skip_ignored(self._pos)
        body = segment.strip()
        if not body:
            return segment
        end = start
        if source.startswith(body, start):
            end += len(body)
        else:
            # Compare spoken characters in place: skipping a known directive
            # must not lose the wire offsets or search ahead to another phrase.
            position = 0
            while position < len(body):
                char = body[position]
                while tags and (tag := tags.match(source, end)):
                    end = tag.end()
                if end < len(source) and char.isspace() and source[end].isspace():
                    end = skip_ignored(end)
                    while position < len(body) and body[position].isspace():
                        position += 1
                    continue
                if end >= len(source) or source[end] != char:
                    self._pos = None
                    return segment
                end += 1
                position += 1
        self.matched_end = end
        end = skip_ignored(end)
        restored = source[self._pos : end]
        self._pos = end
        self.consumed = end
        return tags.sub("", restored) if tags else restored

    def restore_words(self, tokens: list[str], tags: re.Pattern[str] | None) -> list[str]:
        # With no segment text, only commit the source offsets when every word
        # matches in sequence. An ambiguous packet must not disable later matches.
        pos, consumed = self._pos, self.consumed
        restored = []
        self.matched_end = None
        for token in tokens:
            restored.append(self.restore(token, tags))
            if self.matched_end is None:
                self._pos, self.consumed = pos, consumed
                return tokens
        return restored


def _strip_timed_tags(tokens: list[str], segment: str, tags: re.Pattern[str]) -> list[str]:
    # Prefer the full segment: "[inhales", "deeply]" may omit a separator,
    # and "[hap", "py]" must not turn the literal "[hap py]" into a directive.
    offsets: list[int] = []
    pos = 0
    for token in tokens:
        pos = segment.find(token, pos)
        if pos < 0:
            segment = "".join(tokens)
            offsets.clear()
            pos = 0
            for part in tokens:
                offsets.append(pos)
                pos += len(part)
            break
        offsets.append(pos)
        pos += len(token)
    hidden = bytearray(len(segment))
    for match in tags.finditer(segment):
        hidden[match.start() : match.end()] = b"\1" * len(match[0])
    return [
        "".join(c for j, c in enumerate(token, offset) if not hidden[j])
        for token, offset in zip(tokens, offsets, strict=True)
    ]


def _timed_words(
    event: dict[str, Any],
    tag_pattern: re.Pattern[str] | None,
    alignment: _AlignmentCursor | None = None,
) -> tuple[str, list[TimedString], float | None]:
    def spoken(text: str) -> str:
        return tag_pattern.sub("", text) if tag_pattern and "[" in text else text

    def separators(text: str) -> bool:
        # The provider can omit a currency sign from a timed number ("$2.50" → "2.50").
        return all(c.isspace() or unicodedata.category(c).startswith(("P", "S")) for c in text)

    words = event["words"]
    tokens = [w["word"] for w in words]
    raw_text = event.get("text", "")
    if tag_pattern and any("[" in t for t in tokens):
        tokens = _strip_timed_tags(tokens, raw_text, tag_pattern)
    words = [w for w, token in zip(words, tokens, strict=True) if token]
    tokens = [token for token in tokens if token]
    # A partial list can locate a packet in the audio even when it cannot
    # render the whole segment at word precision.
    start = next(
        (float(w["startTime"]) for token, w in zip(tokens, words, strict=True) if token.strip()),
        None,
    )
    segment = spoken(raw_text)
    text = alignment.restore(segment, tag_pattern) if alignment and segment else segment
    if not raw_text and alignment is not None:
        tokens = alignment.restore_words(tokens, tag_pattern)
    if start is None:
        return text, [], None
    if text and tokens:
        # Some voices tokenize away spaces/punctuation. Restore them only if the
        # provider's words match its own segment text in order (normalization can differ).
        restored: list[str] = []
        cursor = 0
        for token in tokens:
            index = text.find(token, cursor)
            if index == -1 or not separators(text[cursor:index]):
                if index >= 0 and not restored:
                    return text, [], start  # Untimed spoken prefix.
                break
            end = index + len(token)
            restored.append(text[cursor:end])
            cursor = end
        else:
            if separators(text[cursor:]):
                restored[-1] += text[cursor:]
                marks = [
                    TimedString(t, start_time=float(w["startTime"]), end_time=float(w["endTime"]))
                    for t, w in zip(restored, words, strict=True)
                ]
                return text, marks, start
            return text, [], start  # Untimed spoken suffix.
        # Normalization or an untimed gap can prevent a word-for-word match.
        # If an edge is visibly missing, use the audio bounds at batch completion.
        last = text.rfind(tokens[-1])
        if last >= 0 and not separators(text[last + len(tokens[-1]) :]):
            return text, [], start
        marks = [
            TimedString(
                text,
                start_time=float(words[0]["startTime"]),
                end_time=float(words[-1]["endTime"]),
            )
        ]
        return text, marks, start
    marks = [
        TimedString(token, start_time=float(w["startTime"]), end_time=float(w["endTime"]))
        for token, w in zip(tokens, words, strict=True)
    ]
    return text, marks, start


@dataclass
class _Caption:
    text: str
    words: list[TimedString]
    source_end: int | None
    source_start: int


@dataclass(frozen=True)
class _CaptionBatch:
    text_end: int
    start: float
    end: float
    can_fallback: bool


@dataclass(frozen=True)
class _NormalizedCoverage:
    end: float
    trailing_space: str


@dataclass(frozen=True)
class _CaptionPacket:
    event: dict[str, Any]
    text: str
    words: list[TimedString]
    start: float | None

    @property
    def spoken(self) -> str:
        return (self.text or "".join(self.words)).strip()

    def match(self, source: Callable[[], str], offset: int) -> tuple[_Caption, int] | None:
        cursor = _AlignmentCursor(source, offset=offset)
        text, words, _ = _timed_words(self.event, _WS_TAG_PATTERN, cursor)
        if cursor.matched_end is None:
            return None
        return _Caption(text, words, cursor.matched_end, offset), cursor.consumed


class _StreamingAlignment:
    """Resolve packets at the first uncovered source position on one audio timeline."""

    def __init__(
        self,
        source: Callable[[], str],
        *,
        awaiting_boundary: Callable[[], bool],
        pcm: bool,
        sample_rate: int,
    ) -> None:
        self._source = source
        self._awaiting_boundary = awaiting_boundary
        self._pcm = pcm
        # BytePlus rounds alignment seconds separately from the exact PCM sample count.
        # Match on the sample grid without changing the original word timestamps.
        self._clock_slop = 0.5 / sample_rate if pcm else 0.0
        self.boundaries: list[_CaptionBatch] = []
        self.consumed = 0
        self._packets: list[_CaptionPacket] = []
        # Audio coverage can arrive before it proves any literal source offsets.
        self._normalized: _NormalizedCoverage | None = None
        self._timed_end = 0.0
        self._received = False

    def push(self, event: dict[str, Any]) -> Iterator[_Caption]:
        text, words, start = _timed_words(event, _WS_TAG_PATTERN)
        if not words and not any(c.isalnum() for c in text):
            return
        self._packets.append(_CaptionPacket(event, text, words, start))
        self._received = True
        yield from self._resolve(final=False)

    def finish(
        self, duration: float, text_end: int, *, expects_audio: bool, final: bool
    ) -> Iterator[_Caption]:
        start = self.boundaries[-1].end if self.boundaries else 0.0
        if duration > start or not expects_audio or final:
            # An Ogg page can straddle FLUSHED; don't invent an audio boundary
            # for a batch that has not yielded any decodable samples yet.
            self.boundaries.append(_CaptionBatch(text_end, start, duration, expects_audio))
        yield from self._resolve(final=final)

    def _later_match(self, packet: _CaptionPacket, index: int) -> int | None:
        return next(
            (
                i + 1
                for i in range(index, len(self.boundaries))
                if packet.match(self._source, self.boundaries[i].text_end) is not None
            ),
            None,
        )

    def _clock(self, packet: _CaptionPacket) -> int | None:
        if packet.start is None:
            return None
        return bisect_right(self.boundaries, packet.start + self._clock_slop, key=lambda b: b.end)

    def audio_covers(self, duration: float, end: float) -> bool:
        return end <= duration + self._clock_slop

    def _repeat_is_resolved(
        self, packet: _CaptionPacket, caption: _Caption, end: int, batch: _CaptionBatch | None
    ) -> bool:
        """Can the queued clocks place this literal before its other possible occurrences?"""
        assert packet.start is not None and caption.source_end is not None
        source = self._source()
        limit = batch.text_end if batch else len(source)

        def spoken(raw: str) -> str:
            # Literal segment matching collapses whitespace runs but does not erase
            # word boundaries ("any one" != "anyone"). Word-only packets can omit them.
            sep = " " if packet.text.strip() else ""
            return sep.join((_WS_TAG_PATTERN.sub("", raw) if "[" in raw else raw).split())

        literal = spoken(source[self.consumed : caption.source_end])
        region = spoken(source[self.consumed : limit])
        last = region.rfind(literal)
        if not literal or last <= 0:
            return True

        # Account for the other possible placements using source coverage, not packet
        # counts: the second "Take care." may arrive as separate "Take" / "care." events.
        needed = last - region.count(" ", 0, last)
        compact = region.replace(" ", "")
        following = sorted(
            (p.start, i)
            for i, p in enumerate(self._packets)
            if p is not packet and p.start is not None and p.start >= packet.start
        )
        for start, i in following:
            if self._pcm and batch is not None and start + self._clock_slop >= batch.end:
                break
            match = self._packets[i].match(self._source, end)
            if match is None:
                return False
            _, next_end = match
            span = spoken(source[end : min(next_end, limit)]).replace(" ", "")
            needed -= len(span)
            if needed <= 0 or (span and compact.find(span) == compact.rfind(span)):
                return True  # Covered the last copy, or reached a uniquely placed later anchor.
            end = next_end
        return False

    def _pick(
        self, index: int, batch: _CaptionBatch | None, *, final: bool
    ) -> tuple[int, _Caption, int] | None:
        exact: tuple[int, _Caption, int] | None = None
        exact_start = float("inf")
        alternative: tuple[int, _Caption, int] | None = None
        earliest = float("inf")
        source = self._source()
        for i, packet in enumerate(self._packets):
            clock = self._clock(packet)
            match = packet.match(self._source, self.consumed)
            if match is not None:
                caption, end = match
                if self._pcm and clock is not None and clock != index:
                    # A segment with an unmarked prefix can span earlier audio
                    # than its first word. Literal repetition alone proves no such span.
                    if (
                        packet.words
                        or clock < index
                        or caption.source_end is None
                        or caption.source_end <= self.boundaries[clock - 1].text_end
                    ):
                        continue
                if (
                    not final
                    and not packet.words
                    and (clock is None or not self._pcm)
                    and (batch is None or end < batch.text_end)
                    and self._later_match(packet, index) is not None
                ):
                    continue  # An untimed prefix can belong to either batch.
                start = packet.start if packet.start is not None else float("inf")
                if (
                    exact is None
                    or start < exact_start
                    or (start == exact_start and end > exact[2])
                ):
                    exact = i, caption, end
                    exact_start = start
                continue

            if not packet.words or packet.start is None or clock != index:
                continue
            if not self._pcm and self._later_match(packet, index) is not None:
                continue  # A compressed codec can pad the preceding interval.
            if packet.start >= earliest:
                continue
            batch_start = self.boundaries[index - 1].end if index else 0.0
            if not final and not self.audio_covers(max(batch_start, self._timed_end), packet.start):
                # This could be a normalized suffix after an earlier late packet.
                continue
            if batch is None and (
                not self._pcm or self._awaiting_boundary() or not source[self.consumed :].strip()
            ):
                continue
            suffix = source.find(packet.spoken, self.consumed + 1)
            if self.consumed < suffix < (batch.text_end if batch else len(source)):
                # A timed suffix can identify a gap, but the preceding caption
                # may still arrive. Only fill that gap at CLOSED.
                match = packet.match(self._source, suffix) if final else None
                if match is None:
                    continue
                alternative = i, *match
            else:
                caption = _Caption(packet.text, packet.words, None, self.consumed)
                alternative = i, caption, self.consumed
            earliest = packet.start
        if exact is not None and not final:
            i, caption, end = exact
            limit = batch.text_end if batch else len(source)
            frontier = max(self._timed_end, self.boundaries[index - 1].end if index else 0.0)
            if (
                end < limit
                and self._packets[i].start is not None
                and not self.audio_covers(frontier, exact_start)
                and not self._repeat_is_resolved(self._packets[i], caption, end, batch)
            ):
                return None
        return exact or alternative

    def _cover_normalized(self, index: int) -> _CaptionBatch | None:
        coverage = self._normalized
        if coverage is None:
            return None
        covered = bisect_right(
            self.boundaries, coverage.end + self._clock_slop, lo=index, key=lambda b: b.end
        )
        if covered == index:
            return None
        batch = self.boundaries[covered - 1]
        self.consumed = batch.text_end
        if self.audio_covers(batch.end, coverage.end):
            self._normalized = None
        return batch

    def _missing_separator(self, coverage: _NormalizedCoverage, start: int, end: int) -> str:
        raw = _WS_TAG_PATTERN.sub("", self._source()[start:end])
        suffix = raw[len(raw.rstrip()) :]
        if not suffix.startswith(coverage.trailing_space):
            return ""
        return suffix[len(coverage.trailing_space) :]

    def _normalized_caption(self, caption: _Caption, index: int) -> _Caption:
        last = caption.words[-1]
        end = last.end_time
        assert is_given(end)
        coverage = _NormalizedCoverage(end, last[len(last.rstrip()) :])
        if self._normalized is None or end >= self._normalized.end:
            self._normalized = coverage
        batch = self._cover_normalized(index)
        if batch is None or self._normalized is not None:
            return caption
        # Keep the original separator at the end of a fully covered batch.
        suffix = self._missing_separator(coverage, caption.source_start, batch.text_end)
        if suffix:
            return replace(
                caption,
                words=[
                    *caption.words[:-1],
                    TimedString(
                        str(last) + suffix, start_time=last.start_time, end_time=last.end_time
                    ),
                ],
            )
        return caption

    def _gap(
        self, batch: _CaptionBatch, index: int, *, anchor: _Caption | None = None
    ) -> Iterator[_Caption]:
        # Segments may be missing word times and have normalized spelling. Keep
        # their text at segment precision, across the unresolved range up to
        # the next known anchor. Don't assign them to one batch and replay
        # original text for the others.
        unplaced: list[str] = []
        waiting: list[_CaptionPacket] = []
        next_index = len(self.boundaries)
        for packet in self._packets:
            clock = self._clock(packet)
            match = None if self._pcm and clock is not None else self._later_match(packet, index)
            if match is None and (clock is None or (clock == index and not packet.words)):
                unplaced.append(packet.text)
                if clock is not None:
                    next_index = min(next_index, clock + 1)
            else:
                waiting.append(packet)
                if match is not None:
                    next_index = min(next_index, match)
                if clock is not None and clock > index:
                    next_index = min(next_index, clock)
        if anchor is not None:
            end = anchor.source_start
        elif unplaced:
            end = self.boundaries[next_index - 1].text_end
        else:
            end = batch.text_end

        self._packets = waiting
        text = "".join(unplaced)
        start = self.consumed
        self.consumed = end
        if not text and self._normalized is not None:
            # The next literal anchor or CLOSED proves this source edge even if
            # the normalized word finished before its batch's trailing silence.
            if suffix := self._missing_separator(self._normalized, start, end):
                at = self._normalized.end
                yield _Caption(
                    suffix, [TimedString(suffix, start_time=at, end_time=at)], end, start
                )
            return
        if not text and batch.can_fallback and batch.end > batch.start:
            text = _WS_TAG_PATTERN.sub("", self._source()[start:end])
        if any(c.isalnum() for c in text):
            yield _Caption(text, [], end, start)

    def _resolve(self, *, final: bool) -> Iterator[_Caption]:
        if not self._received:
            return  # Leave the whole-turn fallback to LiveKit.
        while True:
            index = bisect_right(self.boundaries, self.consumed, key=lambda b: b.text_end)
            coverage, start = self._normalized, self.consumed
            if (covered := self._cover_normalized(index)) is not None:
                # The timed text was already emitted. The new boundary can
                # supply its separator, without replaying text or audio.
                if (
                    self._normalized is None
                    and coverage is not None
                    and (suffix := self._missing_separator(coverage, start, covered.text_end))
                ):
                    mark = TimedString(suffix, start_time=covered.end, end_time=covered.end)
                    yield _Caption(suffix, [mark], None, start)
                continue
            batch = self.boundaries[index] if index < len(self.boundaries) else None
            if batch is not None:
                raw = self._source()[self.consumed : batch.text_end]
                remaining = _WS_TAG_PATTERN.sub("", raw)
                if not any(c.isalnum() for c in remaining):
                    self.consumed = batch.text_end
                    continue

            selected = self._pick(index, batch, final=final)
            if selected is not None:
                i, caption, end = selected
                self._packets.pop(i)
                if end > self.consumed:
                    if caption.source_start > self.consumed:
                        assert batch is not None
                        yield from self._gap(batch, index, anchor=caption)
                    self.consumed = end
                    if batch is not None and end >= batch.text_end:
                        self._normalized = None
                else:
                    caption = self._normalized_caption(caption, index)
                if caption.words and is_given(timed_end := caption.words[-1].end_time):
                    self._timed_end = max(self._timed_end, timed_end)
                yield caption
                continue

            if not final or batch is None:
                return
            yield from self._gap(batch, index)
            self._normalized = None


class _AlignmentOutput:
    def __init__(
        self,
        output: tts.AudioEmitter,
        sample_rate: int,
        tag_pattern: re.Pattern[str] | None,
        alignment: _AlignmentCursor | None = None,
        *,
        allow_carrier: bool = False,
        streaming: _StreamingAlignment | None = None,
    ) -> None:
        self._output = output
        self._sample_rate = sample_rate
        self._tag_pattern = tag_pattern
        self._alignment = alignment
        self._allow_carrier = allow_carrier
        self._streaming = streaming
        self._end = 0.0
        self._pending: deque[_Caption] = deque()
        # Completed wire batches: source-text end offset and actual audio interval.
        self._http_boundary: _CaptionBatch | None = None
        self._final = False

    def push(self, event: dict[str, Any], duration: float) -> None:
        if self._streaming is None:
            self._enqueue(event)
        else:
            self._pending.extend(self._streaming.push(event))
        self._drain(duration)

    def _enqueue(self, event: dict[str, Any]) -> None:
        exhausted = self._alignment is not None and self._alignment.exhausted
        source_start = self._alignment.consumed if self._alignment else 0
        text, words, _ = _timed_words(event, self._tag_pattern, self._alignment)
        if not words and (exhausted or not any(char.isalnum() for char in text)):
            return
        source_end = self._alignment.matched_end if self._alignment and event.get("text") else None
        self._pending.append(_Caption(text, words, source_end, source_start))

    def finish(
        self,
        duration: float,
        *,
        text_end: int,
        final: bool = False,
        expects_audio: bool = True,
    ) -> None:
        self._final = final
        if self._streaming is not None:
            self._pending.extend(
                self._streaming.finish(duration, text_end, expects_audio=expects_audio, final=final)
            )
        elif duration > 0:
            self._http_boundary = _CaptionBatch(text_end, 0.0, duration, False)
        self._drain(duration)

    def _interval(self, caption: _Caption) -> tuple[int, float, float] | None:
        if self._streaming is None:
            batch = self._http_boundary
            return (batch.text_end, batch.start, batch.end) if batch else None
        start = None
        if caption.source_end is not None:
            for batch in self._streaming.boundaries:
                if start is None and caption.source_start < batch.text_end:
                    start = batch.start
                if start is not None and caption.source_end <= batch.text_end:
                    return batch.text_end, start, batch.end
        return None

    def _drain(self, duration: float) -> None:
        # PCM can drain before FLUSHED. A zero-sample frame follows the audio in
        # the emitter queue, so covered words need not wait for the batch boundary.
        can_carry = self._allow_carrier and duration > 0 and not self._final
        while self._pending:
            caption = self._pending[0]
            if caption.words:
                self._pending.popleft()
                covered = 0
                for i, word in enumerate(caption.words):
                    if is_given(word.end_time):
                        self._end = max(self._end, word.end_time)
                    if (
                        can_carry
                        and self._streaming is not None
                        and self._streaming.audio_covers(duration, self._end)
                    ):
                        covered = i + 1
                if covered:
                    self._emit(caption.words[:covered], carrier=True)
                if covered < len(caption.words):
                    # The next real audio can carry these marks. Queue them after
                    # flushing the covered prefix so they cannot ride its empty frame.
                    self._emit(caption.words[covered:], carrier=False)
                continue

            interval = self._interval(caption)
            if interval is None:
                # Keep subsequent timed captions queued too, preserving text
                # order until this segment's audio boundary is available.
                return
            text_end, start, end = interval
            if (
                not self._final
                and self._streaming is not None
                and self._streaming.consumed < text_end
                and not any(part.words for part in self._pending)
            ):
                # FLUSHED completes the audio, not its alignment. Keep a partial
                # untimed caption until the next word or the rest of this batch
                # establishes its end; otherwise it can overlap later words.
                return
            texts = []
            while self._pending:
                part = self._pending[0]
                if part.words or self._interval(part) != interval:
                    break
                texts.append(self._pending.popleft().text)

            if self._pending and self._pending[0].words:
                following = self._pending[0].words[0].start_time
                if is_given(following):
                    end = max(start, min(end, following))
            # Several late segments may share a boundary already consumed by a
            # prior fallback. Keep their text at that boundary instead of dropping it.
            start = min(end, max(start, self._end))
            self._end = max(self._end, end)
            self._emit(
                [TimedString("".join(texts), start_time=start, end_time=end)],
                carrier=can_carry,
                flush=can_carry,
            )

    def _emit(self, marks: list[TimedString], *, carrier: bool, flush: bool = True) -> None:
        self._output.push_timed_transcript(marks)
        if carrier:
            # The public PCM emitter processes this after the batch audio.
            self._output.push_frame(rtc.AudioFrame.create(self._sample_rate, NUM_CHANNELS, 0))
        if flush:
            self._output.flush()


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
    audio: _AudioSink | None = None,
    captions: _AlignmentOutput | None = None,
) -> str:
    """Emit a record already validated by _parse_record. Only CLOSED ends the stream."""
    kind: str = event["event"]
    if kind == "final":
        return _FINAL_REASONS[event["reason"]]
    if kind == "error":
        raise _status_error(event, request_id=request_id)
    if kind == "ready" and event.get("session_id"):
        output_emitter._note_provider_request_id(event["session_id"])
    elif kind == "audio":
        assert audio is not None
        try:
            data = base64.b64decode(event["audio"], validate=True)
        except (binascii.Error, ValueError) as exc:
            raise _invalid("invalid base64 audio", request_id) from exc
        audio.push(data)
    elif kind == "alignment":
        assert audio is not None and captions is not None
        captions.push(event, audio.duration)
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
    alignment = None if ssml else _AlignmentCursor(lambda: text)
    audio = _AudioSink(output_emitter, opts)
    captions = _AlignmentOutput(
        output_emitter, opts.sample_rate, None if ssml else _HTTP_TAG_PATTERN, alignment
    )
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
                    captions=captions,
                )
                if kind == "closed":
                    await audio.finish_batch(expected=False, final=True)
                    captions.finish(audio.duration, text_end=len(text), final=True)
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
