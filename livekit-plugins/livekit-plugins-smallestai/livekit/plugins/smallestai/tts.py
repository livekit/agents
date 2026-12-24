# Copyright 2025 LiveKit, Inc.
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
import contextlib
import json
import os
import re
from dataclasses import dataclass, replace
from typing import Any

import aiohttp

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    create_api_error_from_http,
    tokenize,
    tts,
    utils,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given
from livekit.agents.voice.io import TimedString

from .log import logger
from .models import TTSEncoding, TTSModels
from .version import __version__

NUM_CHANNELS = 1
SMALLEST_BASE_URL = "https://api.smallest.ai/waves/v1"
SMALLEST_WS_URL = "wss://api.smallest.ai/waves/v1/tts/live"

# Continuations gives no terminal marker for the last `complete` frame, so completion
# is inferred: this many idle seconds after the closing fragment, with no further
# frames, means done. The connection is never reused after an inferred completion
# (see _run), so a too-short value costs a truncated tail, not a corrupted response.
_CONTINUATIONS_IDLE_TIMEOUT = 0.6

_SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*\s")
_CLAUSE_END = re.compile(r"[,;:—]\s")


class _EagerChunker:
    """Turns an LLM token stream into speakable chunks for ``auto_mode``.

    The first chunk is released early so audio can start sooner: at the first sentence
    end, or at the first clause break (``,`` ``;`` ``:`` or an em dash) once it holds
    ``first_chunk_min_chars``. A first sentence with no punctuation is cut at a word
    boundary once it reaches ``first_chunk_max_chars``. After that, text goes out one
    sentence at a time, each at least ``min_chunk_chars`` long, and run-on text is cut at
    a word boundary at ``max_chunk_chars``. Punctuation only counts once whitespace follows it,
    so decimals and thousands separators ("3.5", "1,000") are never split. Continuations
    carry prosody across chunks, so an early first chunk still sounds continuous.
    """

    def __init__(
        self,
        *,
        first_chunk_min_chars: int,
        first_chunk_max_chars: int = 60,
        min_chunk_chars: int = 20,
        max_chunk_chars: int = 150,
    ) -> None:
        self._first_min = first_chunk_min_chars
        self._first_max = first_chunk_max_chars
        self._min = min_chunk_chars
        self._max = max_chunk_chars
        self._buf = ""
        self._sent_first = False

    def push(self, text: str) -> list[str]:
        self._buf += text
        out: list[str] = []
        while True:
            cut = self._next_cut()
            if cut is None:
                return out
            chunk, self._buf = self._buf[:cut].strip(), self._buf[cut:]
            if chunk:
                out.append(chunk)
                self._sent_first = True

    def flush(self) -> str:
        chunk, self._buf = self._buf.strip(), ""
        return chunk

    def _next_cut(self) -> int | None:
        for m in _SENTENCE_END.finditer(self._buf):
            if not self._sent_first or m.end() >= self._min:
                return m.end()
        if not self._sent_first:
            for m in _CLAUSE_END.finditer(self._buf):
                if m.end() >= self._first_min:
                    return m.end()
        cap = self._max if self._sent_first else self._first_max
        if len(self._buf) >= cap:
            space = self._buf.rfind(" ", 0, cap)
            if space > 0:
                return space + 1
        return None


@dataclass
class _TTSOptions:
    model: TTSModels | str
    api_key: str
    voice_id: str
    sample_rate: int
    speed: float
    language: LanguageCode
    number_pronunciation_language: LanguageCode | None
    output_format: TTSEncoding | str
    word_timestamps: bool
    max_buffer_flush_ms: int
    use_continuations: bool
    # None means "not explicitly set": resolved against `auto_mode` at payload-build time
    # (see `_resolve_max_buffer_delay_ms`) so toggling `auto_mode` later via
    # `update_options` keeps picking the right mode-dependent default instead of being
    # stuck with whichever default applied when the option was first resolved.
    max_buffer_delay_ms: int | None
    pronunciation_dicts: list[str] | None
    auto_mode: bool
    sentence_tokenizer: tokenize.SentenceTokenizer | None
    first_chunk_min_chars: int
    base_url: str
    ws_url: str


class TTS(tts.TTS):
    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: TTSModels | str = "lightning_v3.1_pro",
        voice_id: str | None = None,
        sample_rate: int = 24000,
        speed: float = 1.0,
        language: str = "en",
        number_pronunciation_language: str | None = None,
        output_format: TTSEncoding | str = "pcm",
        word_timestamps: bool = False,
        max_buffer_flush_ms: int = 0,
        use_continuations: bool = True,
        max_buffer_delay_ms: NotGivenOr[int] = NOT_GIVEN,
        pronunciation_dicts: list[str] | None = None,
        auto_mode: bool = False,
        sentence_tokenizer: NotGivenOr[tokenize.SentenceTokenizer] = NOT_GIVEN,
        first_chunk_min_chars: int = 25,
        base_url: str = SMALLEST_BASE_URL,
        ws_url: str = SMALLEST_WS_URL,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """
        Create a new instance of Smallest AI Lightning TTS.

        Args:
            api_key: Your Smallest AI API key.
            model: The TTS model to use. Use "lightning_v3.1" for the standard model with
                217 voices across 12 languages, or "lightning_v3.1_pro" (default) for the
                premium pool with curated American, British, and Indian voices at 44.1 kHz.
            voice_id: The voice ID to use for synthesis. Defaults to "meher" for
                "lightning_v3.1_pro" and "sophia" for all other models. Pro voices must be
                paired with "lightning_v3.1_pro"; standard voices with "lightning_v3.1".
            sample_rate: Sample rate for the audio output. Both models are natively 44.1 kHz;
                supported rates are 8000, 16000, 24000, and 44100.
            speed: Speed of the speech synthesis (0.5–2.0).
            language: Language of the text to be synthesized. Use "auto" for automatic
                detection and code-switching. Pro supports "en", "hi", and "auto" only.
            number_pronunciation_language: Language used to pronounce numeric content
                (numbers, currency, times, date numerals), independent of the voice
                language — e.g. pronounce numbers in Hindi under an English voice.
                Defaults to following ``language`` when omitted.
            output_format: Output format for HTTP synthesize() calls ("pcm", "mp3", "wav",
                "ulaw", "alaw"). WebSocket streaming always returns PCM.
            word_timestamps: Request per-word timing events from the server and emit them
                as timed transcript entries alongside audio. Applies to WebSocket streaming
                only; HTTP synthesize() returns raw audio without word events. Disabled by
                default. Supported on base-queue English + Hindi voices (meher, devansh,
                kartik, maithili, liam, avery); other voices silently emit no word events.
            max_buffer_flush_ms: Server-side buffer bound (milliseconds) for the legacy
                ``continue``/``flush`` WebSocket protocol (used when ``use_continuations``
                is False). As text tokens are streamed in with ``continue: true``, the
                server accumulates them and forces partial audio output once this many
                milliseconds of text have buffered, without waiting for an explicit flush.
                ``0`` (default) disables time-based forced flushing, so audio for a segment
                is produced when the segment's end-of-input flush is sent. Ignored when
                ``use_continuations`` is True.
            use_continuations: Use the ``context_id``-based continuations protocol instead
                of the legacy ``continue``/``flush`` fields. Continuations let the server
                release buffered text as soon as it hits a natural sentence boundary (or
                ``max_buffer_delay_ms`` elapses, whichever comes first) instead of holding
                everything until an explicit flush, and carry prosody across fragments by
                priming each release with the audio of the previous one. Defaults to True;
                set False to fall back to the legacy protocol.
            max_buffer_delay_ms: Upper bound (0-5000ms) on how long the server holds a
                buffered fragment waiting for a clean sentence boundary before speaking it
                anyway. Only applies when ``use_continuations`` is True. Defaults to 0 when
                ``auto_mode`` is on (whole sentences are sent, so nothing needs holding) and
                to 3000ms (the server default) otherwise.
            pronunciation_dicts: IDs of pronunciation dictionaries (created via the
                Smallest AI ``/pronunciation-dicts`` endpoint) to apply during synthesis,
                overriding how specific words are pronounced. Applies to both HTTP
                synthesize() and WebSocket streaming.
            auto_mode: Split the LLM token stream into sentences in the plugin and send each
                sentence as one continuation fragment, so the server can speak it right away
                without holding text back to find a sentence boundary. Only applies when
                ``use_continuations`` is True. Defaults to False (the server's own
                sentence-boundary buffering, via ``max_buffer_delay_ms``); set True to opt in.
            sentence_tokenizer: Optional LiveKit sentence tokenizer for ``auto_mode`` (for
                example ``tokenize.blingfire.SentenceTokenizer()``, which is what the
                ElevenLabs plugin uses). By default the plugin's own chunker is used: it
                sends the first chunk early (first sentence end, or first clause break once
                ``first_chunk_min_chars`` long) and whole sentences after that, which starts
                audio sooner than a lookahead sentence tokenizer.
            first_chunk_min_chars: Minimum length of an early first chunk cut at a clause
                break, for the default ``auto_mode`` chunker. Defaults to 25.
            base_url: Base URL for the Smallest AI HTTP API.
            ws_url: WebSocket URL for low-latency streaming synthesis.
            http_session: An existing aiohttp ClientSession to use.
        """
        super().__init__(
            capabilities=tts.TTSCapabilities(
                streaming=True,
                aligned_transcript=word_timestamps,
            ),
            sample_rate=sample_rate,
            num_channels=NUM_CHANNELS,
        )

        api_key = api_key or os.environ.get("SMALLEST_API_KEY")
        if not api_key:
            raise ValueError(
                "Smallest.ai API key is required, either as argument or set"
                " SMALLEST_API_KEY environment variable"
            )

        if voice_id is None:
            voice_id = "meher" if model == "lightning_v3.1_pro" else "sophia"

        self._opts = _TTSOptions(
            model=model,
            api_key=api_key,
            voice_id=voice_id,
            sample_rate=sample_rate,
            speed=speed,
            language=LanguageCode(language),
            number_pronunciation_language=LanguageCode(number_pronunciation_language)
            if number_pronunciation_language
            else None,
            output_format=output_format,
            word_timestamps=word_timestamps,
            max_buffer_flush_ms=max_buffer_flush_ms,
            use_continuations=use_continuations,
            max_buffer_delay_ms=max_buffer_delay_ms if is_given(max_buffer_delay_ms) else None,
            pronunciation_dicts=list(pronunciation_dicts) if pronunciation_dicts else None,
            auto_mode=auto_mode,
            sentence_tokenizer=sentence_tokenizer if is_given(sentence_tokenizer) else None,
            first_chunk_min_chars=first_chunk_min_chars,
            base_url=base_url,
            ws_url=ws_url,
        )
        self._session = http_session
        self._pool = utils.ConnectionPool[aiohttp.ClientWebSocketResponse](
            connect_cb=self._connect_ws,
            close_cb=self._close_ws,
            max_session_duration=3600,
            mark_refreshed_on_get=False,
        )

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "SmallestAI"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    async def _connect_ws(self, timeout: float) -> aiohttp.ClientWebSocketResponse:
        return await asyncio.wait_for(
            self._ensure_session().ws_connect(
                self._opts.ws_url,
                headers={
                    "Authorization": f"Bearer {self._opts.api_key}",
                    "X-Source": "livekit",
                    "X-LiveKit-Version": __version__,
                },
            ),
            timeout,
        )

    async def _close_ws(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        await ws.close()

    def update_options(
        self,
        *,
        model: NotGivenOr[TTSModels | str] = NOT_GIVEN,
        voice_id: NotGivenOr[str] = NOT_GIVEN,
        speed: NotGivenOr[float] = NOT_GIVEN,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        number_pronunciation_language: NotGivenOr[str | None] = NOT_GIVEN,
        output_format: NotGivenOr[TTSEncoding | str] = NOT_GIVEN,
        word_timestamps: NotGivenOr[bool] = NOT_GIVEN,
        max_buffer_flush_ms: NotGivenOr[int] = NOT_GIVEN,
        use_continuations: NotGivenOr[bool] = NOT_GIVEN,
        max_buffer_delay_ms: NotGivenOr[int] = NOT_GIVEN,
        pronunciation_dicts: NotGivenOr[list[str] | None] = NOT_GIVEN,
        auto_mode: NotGivenOr[bool] = NOT_GIVEN,
    ) -> None:
        """Update TTS options."""
        if is_given(model):
            self._opts.model = model
        if is_given(voice_id):
            self._opts.voice_id = voice_id
        if is_given(speed):
            self._opts.speed = speed
        if is_given(sample_rate):
            self._opts.sample_rate = sample_rate
            # keep the base class property in sync; the framework reads tts.sample_rate
            self._sample_rate = sample_rate
        if is_given(language):
            self._opts.language = LanguageCode(language)
        if is_given(number_pronunciation_language):
            self._opts.number_pronunciation_language = (
                LanguageCode(number_pronunciation_language)
                if number_pronunciation_language
                else None
            )
        if is_given(output_format):
            self._opts.output_format = output_format
        if is_given(word_timestamps):
            self._opts.word_timestamps = word_timestamps
            self._capabilities.aligned_transcript = word_timestamps
        if is_given(max_buffer_flush_ms):
            self._opts.max_buffer_flush_ms = max_buffer_flush_ms
        if is_given(use_continuations):
            self._opts.use_continuations = use_continuations
        if is_given(max_buffer_delay_ms):
            self._opts.max_buffer_delay_ms = max_buffer_delay_ms
        if is_given(pronunciation_dicts):
            self._opts.pronunciation_dicts = (
                list(pronunciation_dicts) if pronunciation_dicts else None
            )
        if is_given(auto_mode):
            self._opts.auto_mode = auto_mode

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> ChunkedStream:
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def stream(
        self,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SynthesizeStream:
        return SynthesizeStream(tts=self, conn_options=conn_options)

    def prewarm(self) -> None:
        self._pool.prewarm()

    async def aclose(self) -> None:
        await self._pool.aclose()


class ChunkedStream(tts.ChunkedStream):
    """HTTP-based synthesis — used when synthesize() is called directly."""

    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        try:
            data = _to_smallest_options(self._opts)
            data["text"] = self._input_text

            headers = {
                "Authorization": f"Bearer {self._opts.api_key}",
                "Content-Type": "application/json",
                "X-Source": "livekit",
                "X-LiveKit-Version": __version__,
            }
            async with self._tts._ensure_session().post(
                f"{self._opts.base_url}/tts",
                headers=headers,
                json=data,
                timeout=aiohttp.ClientTimeout(total=self._conn_options.timeout),
            ) as resp:
                if resp.status >= 400:
                    body = await resp.text()
                    raise create_api_error_from_http(body, status=resp.status)

                output_emitter.initialize(
                    request_id=utils.shortuuid(),
                    sample_rate=self._opts.sample_rate,
                    num_channels=NUM_CHANNELS,
                    mime_type=f"audio/{self._opts.output_format}",
                )

                async for chunk, _ in resp.content.iter_chunks():
                    output_emitter.push(chunk)

                output_emitter.flush()

        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except aiohttp.ClientResponseError as e:
            raise create_api_error_from_http(e.message, status=e.status) from None
        except APIStatusError:
            raise
        except Exception as e:
            raise APIConnectionError() from e


class SynthesizeStream(tts.SynthesizeStream):
    """WebSocket-based streaming synthesis — primary path used by the agent pipeline.

    Defaults to the continuations protocol: text fragments are sent under a shared
    ``context_id`` and the server releases audio at natural sentence boundaries (or
    ``max_buffer_delay_ms``, whichever comes first) instead of waiting for the whole
    segment, priming each release with the previous one's audio so prosody stays
    continuous. Falls back to the legacy ``continue``/``flush`` protocol when
    ``use_continuations`` is False.
    """

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        request_id = utils.shortuuid()
        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._opts.sample_rate,
            num_channels=NUM_CHANNELS,
            mime_type="audio/pcm",
            stream=True,
        )
        # One stream instance = one segment (the agent creates a new stream per segment).
        output_emitter.start_segment(segment_id=request_id)

        # Reused as the continuations `context_id`; shortuuid()'s output satisfies the
        # server's alphanumeric/length constraints.
        context_id = request_id
        # opened: a fragment was sent under context_id. finalized: the closing
        # (`continue: false`) fragment was sent. finalized_at: when that happened (used by
        # _recv_task to measure a drain window that starts *after* finalization). Used to
        # detect an interrupted context (e.g. barge-in cancels this stream mid-way) so we
        # can tell the server to drop it.
        ctx_state: dict[str, Any] = {"opened": False, "finalized": False, "finalized_at": None}

        try:
            async with self._tts._pool.connection(timeout=self._conn_options.timeout) as ws:
                self._acquire_time = self._tts._pool.last_acquire_time
                self._connection_reused = self._tts._pool.last_connection_reused

                send_task = asyncio.create_task(self._send_task(ws, context_id, ctx_state))
                recv_task = asyncio.create_task(self._recv_task(ws, output_emitter, ctx_state))
                # Whether recv_task ended on a protocol-confirmed signal (legacy's
                # explicit `complete`) vs. the continuations idle-drain heuristic, which
                # is never fully certain - see _recv_task and the pool.remove() below.
                drained_confidently = True
                try:
                    # send_task reports whether any text was actually sent; if the
                    # segment was empty (no non-whitespace tokens) no context was opened
                    # and the server produces no `complete`, so don't wait on recv_task.
                    sent_any = await send_task
                    if sent_any:
                        drained_confidently = await recv_task
                    else:
                        await utils.aio.gracefully_cancel(recv_task)
                finally:
                    await utils.aio.gracefully_cancel(send_task, recv_task)
                    if self._opts.use_continuations and ctx_state["opened"]:
                        removed = False
                        if not ctx_state["finalized"]:
                            # Interrupted (e.g. barge-in) before the context was closed.
                            await self._try_cancel_context(ws, context_id)
                            self._tts._pool.remove(ws)
                            removed = True
                        elif not drained_confidently:
                            # Completion was inferred, not confirmed by the server (no
                            # terminal marker exists in this protocol - see _recv_task).
                            # Don't let a possibly-still-active context leak trailing
                            # frames into the next request that reuses this connection.
                            self._tts._pool.remove(ws)
                            removed = True
                        if removed:
                            # A removed connection always needs replacing. Continuations
                            # never reuses a used socket (see above), so without this,
                            # every turn after the first would pay a full reconnect
                            # handshake on the next turn's critical path. Kick the
                            # reconnect off now, in the background, so it's already warm
                            # by the time the next segment needs a connection.
                            self._tts._pool.prewarm()
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except aiohttp.ClientResponseError as e:
            raise APIStatusError(
                message=e.message, status_code=e.status, request_id=request_id, body=None
            ) from None
        except APIStatusError:
            raise
        except Exception as e:
            raise APIConnectionError() from e

        output_emitter.end_segment()

    async def _try_cancel_context(
        self, ws: aiohttp.ClientWebSocketResponse, context_id: str
    ) -> None:
        # Best-effort: interrupted before the context was closed cleanly (e.g. the
        # agent's speech was cut off by user barge-in). Tell the server to drop
        # whatever's still buffered instead of leaving the context open.
        with contextlib.suppress(Exception):
            pkt = {**self._base_payload(context_id), "cancel_request": True}
            await asyncio.wait_for(ws.send_str(json.dumps(pkt)), timeout=1.0)

    def _base_payload(self, context_id: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._opts.model,
            "voice_id": self._opts.voice_id,
            "sample_rate": self._opts.sample_rate,
            "speed": self._opts.speed,
            "language": self._opts.language.language
            if isinstance(self._opts.language, LanguageCode)
            else self._opts.language,
        }
        if self._opts.number_pronunciation_language:
            payload["number_pronunciation_language"] = (
                self._opts.number_pronunciation_language.language
                if isinstance(self._opts.number_pronunciation_language, LanguageCode)
                else self._opts.number_pronunciation_language
            )
        if self._opts.word_timestamps:
            payload["word_timestamps"] = True
        if self._opts.pronunciation_dicts:
            payload["pronunciation_dicts"] = self._opts.pronunciation_dicts
        if self._opts.use_continuations:
            payload["context_id"] = context_id
            payload["max_buffer_delay_ms"] = _resolve_max_buffer_delay_ms(self._opts)
        else:
            payload["max_buffer_flush_ms"] = self._opts.max_buffer_flush_ms
        return payload

    async def _send_task(
        self, ws: aiohttp.ClientWebSocketResponse, context_id: str, ctx_state: dict[str, Any]
    ) -> bool:
        # Forward each token as it arrives (continuous streaming) instead of buffering
        # the whole segment, so the server can begin synthesis before the text is
        # complete. The flush sentinel (or end of input) closes the segment. Returns
        # whether any non-whitespace text was actually sent.
        sent_any = False
        if self._opts.use_continuations and self._opts.auto_mode:
            # Chunk on the client, like the ElevenLabs plugin's auto_mode: buffer LLM
            # tokens into sentences and send each whole sentence as one fragment. The
            # server never has to wait for a boundary (max_buffer_delay_ms defaults to 0
            # here), and it never synthesizes a word-sized fragment on its own.

            async def _send_chunk(text: str) -> None:
                nonlocal sent_any
                if not text.strip():
                    return
                pkt = {**self._base_payload(context_id), "text": text + " ", "continue": True}
                self._mark_started()
                await ws.send_str(json.dumps(pkt))
                sent_any = True
                ctx_state["opened"] = True

            if self._opts.sentence_tokenizer is not None:
                sent_stream = self._opts.sentence_tokenizer.stream()

                async def _feed() -> None:
                    async for data in self._input_ch:
                        if isinstance(data, self._FlushSentinel):
                            break
                        sent_stream.push_text(data)
                    sent_stream.end_input()

                async def _consume() -> None:
                    async for ev in sent_stream:
                        await _send_chunk(ev.token)

                feed_task = asyncio.create_task(_feed())
                consume_task = asyncio.create_task(_consume())
                try:
                    # Supervise both together: if push_text()/end_input() raises inside
                    # _feed, sent_stream's channel never closes, so _consume would hang
                    # forever waiting on it (and vice versa if _consume raises). Waiting
                    # for the first exception - rather than just the one we happen to
                    # await - cancels whichever side is still running and surfaces the
                    # failure instead of leaving this turn open indefinitely.
                    done, pending = await asyncio.wait(
                        [feed_task, consume_task], return_when=asyncio.FIRST_EXCEPTION
                    )
                    for task in pending:
                        await utils.aio.gracefully_cancel(task)
                    for task in done:
                        task.result()
                finally:
                    await utils.aio.gracefully_cancel(feed_task, consume_task)
                    await sent_stream.aclose()
            else:
                chunker = _EagerChunker(first_chunk_min_chars=self._opts.first_chunk_min_chars)
                async for data in self._input_ch:
                    if isinstance(data, self._FlushSentinel):
                        break
                    for chunk in chunker.push(data):
                        await _send_chunk(chunk)
                await _send_chunk(chunker.flush())
        else:
            async for data in self._input_ch:
                if isinstance(data, self._FlushSentinel):
                    break
                if not data.strip():
                    continue
                token_pkt = {**self._base_payload(context_id), "text": data, "continue": True}
                if not self._opts.use_continuations:
                    token_pkt["flush"] = False
                self._mark_started()
                await ws.send_str(json.dumps(token_pkt))
                sent_any = True
                ctx_state["opened"] = True

        # Only close when text was sent; an empty segment produces no `complete`, so
        # closing it would leave _recv_task waiting until the connection timeout.
        if sent_any:
            final_pkt = {**self._base_payload(context_id), "text": "", "continue": False}
            if not self._opts.use_continuations:
                final_pkt["flush"] = True
            await ws.send_str(json.dumps(final_pkt))
            ctx_state["finalized"] = True
            ctx_state["finalized_at"] = asyncio.get_event_loop().time()
        return sent_any

    async def _recv_task(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        output_emitter: tts.AudioEmitter,
        ctx_state: dict[str, Any],
    ) -> bool:
        """Returns whether completion was protocol-confirmed (safe to reuse the pooled
        connection) — always True for legacy, never True for continuations, which has
        no way to confirm it (see the loop below and _run's handling of the result).
        """
        if not self._opts.use_continuations:
            while True:
                msg = await self._recv_one(ws, timeout=self._conn_options.timeout)
                status, event = self._parse_status_event(msg, output_emitter)
                if status == "complete":
                    return True

        # Continuations gives no marker for which `complete` is the truly last one (a
        # context can release audio in more than one frame at natural sentence
        # boundaries), so instead of reacting to a specific `complete` event, poll with
        # a short idle timeout and re-check `ctx_state["finalized"]` fresh on every
        # tick. This also sidesteps any race between the closing fragment's send (which
        # flips `finalized`) and an early `complete` reply for it: we never depend on
        # which of the two concurrent tasks the event loop happens to run first, only
        # on the current value of `finalized` at each poll. Because there's still no
        # way to be certain we've drained everything, the caller must never reuse the
        # underlying connection when this heuristic (rather than an explicit signal) is
        # what ended the loop - see _run.
        #
        # Before the closing fragment is sent, `conn_options.timeout` bounds inactivity
        # (like it does for legacy's single `ws.receive(timeout=...)`), not the whole
        # pre-finalize phase: a long input segment can legitimately take longer than
        # that to finish streaming from the caller, and each received frame proves the
        # connection is still alive, so the deadline is pushed out on every frame
        # instead of being measured once from task startup.
        #
        # `finalized` alone isn't enough to call it done, either: a short segment can
        # finalize within milliseconds of the first token, well before the server's
        # TTFB. If the idle timeout fired before any `chunk` ever arrived, that's the
        # server still warming up, not silence after completion - keep polling (bounded
        # by the same rolling `inactivity_deadline`) until either audio shows up or the
        # deadline raises a real timeout, instead of returning a silent empty segment.
        # See `_is_drained` for how "finalized" vs. "actually drained" is told apart.
        event_loop = asyncio.get_event_loop()
        inactivity_deadline = event_loop.time() + self._conn_options.timeout
        received_chunk = False
        last_event_time = event_loop.time()
        while True:
            now = event_loop.time()
            finalized_at = ctx_state["finalized_at"]
            if _is_drained(
                received_chunk=received_chunk,
                finalized_at=finalized_at,
                last_event_time=last_event_time,
                now=now,
            ):
                return False
            wait_timeout = _drain_wait_timeout(
                received_chunk=received_chunk,
                finalized_at=finalized_at,
                last_event_time=last_event_time,
                now=now,
            )
            try:
                msg = await self._recv_one(ws, timeout=wait_timeout)
            except asyncio.TimeoutError:
                if event_loop.time() >= inactivity_deadline:
                    raise
                continue
            inactivity_deadline = event_loop.time() + self._conn_options.timeout
            last_event_time = event_loop.time()
            status, _ = self._parse_status_event(msg, output_emitter)
            if status == "chunk":
                received_chunk = True

    async def _recv_one(
        self, ws: aiohttp.ClientWebSocketResponse, *, timeout: float
    ) -> aiohttp.WSMessage:
        msg = await ws.receive(timeout=timeout)
        if msg.type in (
            aiohttp.WSMsgType.CLOSE,
            aiohttp.WSMsgType.CLOSED,
            aiohttp.WSMsgType.CLOSING,
        ):
            raise APIStatusError(
                "SmallestAI WebSocket closed unexpectedly",
                status_code=ws.close_code or -1,
                body=str(msg.data),
            )
        return msg

    def _parse_status_event(
        self, msg: aiohttp.WSMessage, output_emitter: tts.AudioEmitter
    ) -> tuple[str | None, dict[str, Any]]:
        if msg.type != aiohttp.WSMsgType.TEXT:
            return None, {}

        event = json.loads(msg.data)
        status = event.get("status")

        if status == "chunk":
            audio_b64 = event.get("data", {}).get("audio")
            if audio_b64:
                output_emitter.push(base64.b64decode(audio_b64))
        elif status == "word_timestamp":
            data = event.get("data", {})
            word = data.get("word")
            start = data.get("start")
            end = data.get("end")
            if word is not None and start is not None and end is not None:
                output_emitter.push_timed_transcript(
                    TimedString(text=word, start_time=start, end_time=end)
                )
        elif status == "error":
            # The provider's error message may echo back a fragment of the input text
            # (e.g. "unsupported character in text: ..."), so it's logged separately
            # under a PII-tagged key instead of being embedded in the exception message,
            # which flows into TTS telemetry/traces.
            provider_message = event.get("message", "unknown error")
            logger.error(
                "SmallestAI TTS error", extra={"lk.pii.provider_message": provider_message}
            )
            raise APIConnectionError("SmallestAI TTS error")
        return status, event


def _is_drained(
    *, received_chunk: bool, finalized_at: float | None, last_event_time: float, now: float
) -> bool:
    """Whether a continuations context can be considered fully drained.

    Not "any idle timeout after finalization" - a full ``_CONTINUATIONS_IDLE_TIMEOUT`` of
    silence must have elapsed since the *later* of finalization and the last frame actually
    received, so a wait that was already in flight when finalization happened gets topped up
    instead of being credited retroactively (see the caller for the scenario this prevents).
    """
    return (
        received_chunk
        and finalized_at is not None
        and now - max(finalized_at, last_event_time) >= _CONTINUATIONS_IDLE_TIMEOUT
    )


def _drain_wait_timeout(
    *, received_chunk: bool, finalized_at: float | None, last_event_time: float, now: float
) -> float:
    """How long the next receive should wait, once eligible to drain.

    Caps the wait at however much of the idle window is actually left, instead of always
    waiting a full `_CONTINUATIONS_IDLE_TIMEOUT`: finalizing mid-poll shouldn't tack on an
    extra, unneeded pause before `_is_drained` would next return True - the agent's next
    speech segment is blocked on this task returning.
    """
    if finalized_at is None or not received_chunk:
        return _CONTINUATIONS_IDLE_TIMEOUT
    drain_deadline = max(finalized_at, last_event_time) + _CONTINUATIONS_IDLE_TIMEOUT
    return max(0.0, min(_CONTINUATIONS_IDLE_TIMEOUT, drain_deadline - now))


def _resolve_max_buffer_delay_ms(opts: _TTSOptions) -> int:
    if opts.max_buffer_delay_ms is not None:
        return opts.max_buffer_delay_ms
    return 0 if opts.auto_mode else 3000


def _to_smallest_options(opts: _TTSOptions) -> dict[str, Any]:
    data: dict[str, Any] = {
        "model": opts.model,
        "voice_id": opts.voice_id,
        "sample_rate": opts.sample_rate,
        "speed": opts.speed,
        "language": opts.language.language
        if isinstance(opts.language, LanguageCode)
        else opts.language,
        "output_format": opts.output_format,
    }
    if opts.number_pronunciation_language:
        data["number_pronunciation_language"] = (
            opts.number_pronunciation_language.language
            if isinstance(opts.number_pronunciation_language, LanguageCode)
            else opts.number_pronunciation_language
        )
    if opts.pronunciation_dicts:
        data["pronunciation_dicts"] = opts.pronunciation_dicts
    return data
