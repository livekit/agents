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

"""AssemblyAI Streaming TTS, see https://www.assemblyai.com/docs/tts/message-frames.

Sessions are pooled and reused across streams, since opening one costs a handshake and
new sessions per minute are rate limited. Each pooled socket owns a reader that keeps
draining it and drops frames left over from an earlier holder.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import re
import time
import unicodedata
import weakref
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlencode

import aiohttp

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
from livekit.agents.telemetry.trace_types import ATTR_LK_ERROR
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given
from livekit.agents.utils.aio.websocket import WebSocketCloseError
from livekit.agents.voice.io import TimedString

from .log import logger

DEFAULT_BASE_URL = "wss://tts.us.assemblyai.com"
# used when no `voice` is set and the language is English, or not set
DEFAULT_VOICE = "aai-montgomery"
# The model the server runs without `model_id`, in every language. Never sent: only
# reported by `TTS.model` until a session's Begin names the model it runs.
DEFAULT_MODEL = "assemblyai-tts-1-1"
SUPPORTED_SAMPLE_RATES = (8000, 16000, 22050, 24000, 44100, 48000)

# Generate's limit, in code points. A longer sentence becomes several requests rather
# than several Generates under one Flush: together with _MAX_IN_FLIGHT_REQUESTS that
# keeps the unsynthesized backlog under the 8000 chars that close the session (3010).
_MAX_REQUEST_CHARS = 2000
_MAX_IN_FLIGHT_REQUESTS = 3

_LAST_SPACE = re.compile(r"\s(?=\S*$)")

# Han, kana, and the CJK and full-width punctuation around them: Japanese, Chinese and
# Cantonese are written without spaces between words or sentences.
_NO_SPACE_SCRIPT = re.compile(
    r"[\u3000-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef"
    r"\U00020000-\U0003ffff]"
)

# Codes and names that LanguageCode has no English name for, or that the API files under
# another language. Cantonese has a `language` value of its own, so Hong Kong and Macau
# Chinese are read as Cantonese (send "zh" or "chinese" for Mandarin); the API calls
# Mandarin "chinese". Its Norwegian is Bokmål, the closest it has to Nynorsk as well;
# "iw" is the former code for Hebrew.
_LANGUAGE_ALIASES = {
    "yue": "cantonese",
    "zh-HK": "cantonese",
    "zh-MO": "cantonese",
    "mandarin": "chinese",
    "nb": "norwegian",
    "nob": "norwegian",
    "nn": "norwegian",
    "nno": "norwegian",
    "iw": "hebrew",
}

# don't start a reply on a session about to be closed at its `expires_at` (3008)
_EXPIRY_MARGIN = 60.0

# how long the end of a segment waits for the WordTimestamps trailing its FlushDone
_WORD_TIMESTAMPS_GRACE = 0.5

# A request's word timings. A session that sends `word_timestamps` gets WordTimestamps;
# servers that predate that name ignore it and send WordBoundaries, the same frame under
# its earlier name.
_WORD_TIMESTAMPS_FRAMES = ("WordTimestamps", "WordBoundaries")

# For Error frames without `retryable`: a rejected credential, a bad parameter, frame or
# voice, input sent / audio read at the wrong pace, a custom voice that is gone (3012) or
# not paired with the model (3014). Retrying unchanged can't help.
_NON_RETRYABLE_CODES = (1008, 3006, 3010, 3011, 3012, 3014)

_NOT_PAIRED_HINT = (
    "No `model` was set, so the session ran the server's default model; for a voice "
    'ready only on assemblyai-tts-1, set model="assemblyai-tts-1"'
)

_FLUSH_FRAME = json.dumps({"type": "Flush"})
_CANCEL_FRAME = json.dumps({"type": "Cancel"})


@dataclass
class _TTSOptions:
    # a catalog voice id or slug, sent as `voice_id`; None when not set, see _voice_id()
    voice: str | None
    language: str | None
    # sent as `model_id`; None lets the server run its default model
    model: str | None
    sample_rate: int
    word_timestamps: bool
    api_key: str
    base_url: str


class TTS(tts.TTS):
    def __init__(
        self,
        *,
        voice: NotGivenOr[str | None] = NOT_GIVEN,
        language: NotGivenOr[str | None] = NOT_GIVEN,
        model: NotGivenOr[str | None] = NOT_GIVEN,
        sample_rate: int = 24000,
        word_timestamps: bool = True,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: str = DEFAULT_BASE_URL,
        tokenizer: NotGivenOr[tokenize.SentenceTokenizer] = NOT_GIVEN,
        text_pacing: tts.SentenceStreamPacer | bool = False,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a new instance of AssemblyAI Streaming TTS.

        See https://www.assemblyai.com/docs/tts/getting-started/quickstart for more
        information on the API.

        Args:
            voice: The voice, by its catalog ``id`` (a UUID): a voice from the library
                (see https://www.assemblyai.com/docs/tts/voices) or a custom (cloned)
                voice. A slug such as ``"aai-montgomery"`` also works, but slugs can change
                and ids do not. Without a voice, Montgomery speaks in English (and when
                ``language`` is not set); in another language, the server picks that
                language's default voice. A custom voice can only be used on a host in
                the data zone that created it, and only on a model it is ready on: a
                session on another model is refused (3014 ``voice_not_paired``). Without
                ``model``, that is the server's default model, so a custom voice ready
                only on ``assemblyai-tts-1`` needs ``model="assemblyai-tts-1"``.
            language: The language to synthesize, as a code (``"es"``, ``"es-MX"``,
                ``"ja"``, ``"yue"``) or an English name (``"spanish"``, ``"cantonese"``).
                ``assemblyai-tts-1-1`` speaks 25 languages: English, Spanish, German,
                French, Italian, Portuguese, Japanese, Vietnamese, Chinese (Mandarin),
                Swedish, Dutch, Russian, Danish, Hindi, Arabic, Norwegian, Romanian,
                Finnish, Korean, Urdu, Catalan, Hebrew, Turkish, Cantonese and Afrikaans.
                ``"zh-HK"`` and ``"zh-MO"`` are read as Cantonese and other Chinese codes
                as Mandarin, unless they name the variety (``"zh-yue"``, ``"cmn-HK"``).
                Set it to the language of the text you send: the server does not detect
                it. Defaults to English; with a voice, to the voice's own language (for a
                custom voice, that of its reference clip).
            model: The model to synthesize with, by name (``"assemblyai-tts-1"``,
                ``"assemblyai-tts-1-1"``) or alias (``"latest"``). Leave it out unless
                you need a particular model: the server then runs its default model,
                ``assemblyai-tts-1-1`` in every language, and the ``model`` property
                reports the model it chose. ``assemblyai-tts-1`` speaks only the first
                six languages above, and voices recorded in the other 19 don't speak on
                it. Set ``model="assemblyai-tts-1"`` to keep the model the plugin used
                before ``assemblyai-tts-1-1``, for instance for a custom voice that is
                ready only on it.
            sample_rate: Output sample rate in Hz, one of 8000, 16000, 22050, 24000,
                44100 or 48000. Defaults to 24000, the service's native rate.
            word_timestamps: Request per-word timings and publish them as an aligned
                transcript. Defaults to True. In Japanese, Chinese and Cantonese each Han
                or kana character is timed on its own. The transcript keeps the text
                and whitespace pushed into the stream, which the sentence tokenizer
                normalizes in the text sent.
            api_key: AssemblyAI API key. Defaults to the ``ASSEMBLYAI_API_KEY``
                environment variable.
            base_url: The Streaming TTS host. Defaults to the US data zone; use
                ``"wss://tts.eu.assemblyai.com"`` to keep text and audio in the EU.
            tokenizer: Splits the LLM output into the requests sent to the server; each
                sentence is synthesized as its own request. Defaults to
                ``livekit.agents.tokenize.blingfire.SentenceTokenizer``.
            text_pacing: Stream pacer for the TTS. Set to True to use the default
                pacer, False to disable.
            http_session: An existing aiohttp ClientSession to use.
        """
        super().__init__(
            capabilities=tts.TTSCapabilities(
                streaming=True,
                aligned_transcript=word_timestamps,
            ),
            sample_rate=sample_rate,
            num_channels=1,
        )

        if sample_rate not in SUPPORTED_SAMPLE_RATES:
            raise ValueError(
                f"sample_rate must be one of {SUPPORTED_SAMPLE_RATES}, but got {sample_rate}"
            )

        assemblyai_api_key = api_key if is_given(api_key) else os.environ.get("ASSEMBLYAI_API_KEY")
        if not assemblyai_api_key:
            raise ValueError(
                "AssemblyAI API key is required. "
                "Pass one in via the `api_key` parameter, "
                "or set it as the `ASSEMBLYAI_API_KEY` environment variable"
            )

        self._opts = _TTSOptions(
            voice=_optional(voice, lambda v: _require(v, "voice")),
            language=_optional(language, _language_name),
            model=_optional(model, lambda m: _require(m, "model")),
            sample_rate=sample_rate,
            word_timestamps=word_timestamps,
            api_key=assemblyai_api_key,
            base_url=base_url.rstrip("/"),
        )
        self._session = http_session
        # the model the latest session runs on, from its Begin; None until one opens with
        # the current options
        self._session_model: str | None = None
        self._streams = weakref.WeakSet[SynthesizeStream]()
        # monotonic time before which no session is opened, see _note_retry_after()
        self._connect_not_before = 0.0
        self._sentence_tokenizer = (
            tokenizer if is_given(tokenizer) else tokenize.blingfire.SentenceTokenizer()
        )
        self._stream_pacer: tts.SentenceStreamPacer | None = None
        if text_pacing is True:
            self._stream_pacer = tts.SentenceStreamPacer()
        elif isinstance(text_pacing, tts.SentenceStreamPacer):
            self._stream_pacer = text_pacing

        # Session lifetime is enforced from each socket's own `expires_at`, see _acquire().
        self._pool = utils.ConnectionPool[_Connection](
            connect_cb=self._connect,
            close_cb=self._close,
        )

    @property
    def model(self) -> str:
        """The model the latest session runs on, as the server reported it in ``Begin``.

        After ``update_options()`` it still names the previous session's model, so a reply
        that finishes on that session is reported with the model that spoke it, until a
        session opens with the new options. Before any session: the ``model`` set, or
        the server's default model (``assemblyai-tts-1-1``) when none is.
        """
        return self._session_model or self._opts.model or DEFAULT_MODEL

    @property
    def provider(self) -> str:
        return "AssemblyAI"

    def update_options(
        self,
        *,
        voice: NotGivenOr[str | None] = NOT_GIVEN,
        language: NotGivenOr[str | None] = NOT_GIVEN,
        model: NotGivenOr[str | None] = NOT_GIVEN,
    ) -> None:
        """Change the voice, language or model of the sessions opened from now on.

        The configuration is fixed when a session opens, so pooled sockets are retired:
        every stream that has not connected yet, including one already created, opens a
        new session with these options. A stream already speaking keeps its voice until
        it finishes.

        Args:
            voice: A catalog voice id or slug, or None for the default (see ``TTS``).
            language: A language code or English name, or None for the server's default.
            model: A model name or alias, or None for the server's default model.
        """
        opts = self._opts
        new_voice, new_language, new_model = opts.voice, opts.language, opts.model
        if is_given(voice):
            new_voice = _optional(voice, lambda v: _require(v, "voice"))
        if is_given(language):
            new_language = _optional(language, _language_name)
        if is_given(model):
            new_model = _optional(model, lambda m: _require(m, "model"))

        new = (new_voice, new_language, new_model)
        if new != (opts.voice, opts.language, opts.model):
            opts.voice, opts.language, opts.model = new
            self._pool.invalidate()

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        # a one-shot synthesis runs over the pooled socket too, skipping a handshake
        return self._synthesize_with_stream(text, conn_options=conn_options)

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> SynthesizeStream:
        stream = SynthesizeStream(tts=self, conn_options=conn_options)
        self._streams.add(stream)
        return stream

    def prewarm(self) -> None:
        self._pool.prewarm()

    async def aclose(self) -> None:
        for stream in list(self._streams):
            await stream.aclose()

        self._streams.clear()
        await self._pool.aclose()

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    def _note_retry_after(self, error: APIError) -> None:
        """Hold off new sessions for as long as the server asked (`retry_after_seconds`)."""
        body = error.body if isinstance(error, APIStatusError) else None
        retry_after = body.get("retry_after_seconds") if isinstance(body, dict) else None
        if isinstance(retry_after, (int, float)) and retry_after > 0:
            self._connect_not_before = max(self._connect_not_before, time.monotonic() + retry_after)

    async def _connect(self, timeout: float) -> _Connection:
        # Every refused reconnect still counts against the per-minute session allowance,
        # so retrying sooner than asked can turn a transient error into a 3009.
        if (wait := self._connect_not_before - time.monotonic()) > 0:
            if wait > timeout:
                # longer than a reply can wait: stop the retries (a FallbackAdapter moves on)
                raise APIConnectionError(
                    f"AssemblyAI TTS asked to wait {wait:.1f}s before opening a session",
                    retryable=False,
                )
            await asyncio.sleep(wait)

        opts = self._opts
        requested = (opts.voice, opts.language, opts.model)
        params: dict[str, Any] = {
            "sample_rate": opts.sample_rate,
            "encoding": "pcm_s16le",
            "word_timestamps": "true" if opts.word_timestamps else "false",
        }
        if (voice_id := _voice_id(opts)) is not None:
            # left out, the server speaks the language's default voice
            params["voice_id"] = voice_id
        if opts.language is not None:
            # left out, the server speaks the voice's own language
            params["language"] = opts.language
        if opts.model is not None:
            # left out, the server runs its default model; a model that doesn't speak
            # the session's language is refused (3006 model_not_found)
            params["model_id"] = opts.model
        url = f"{opts.base_url}/v1/ws?{urlencode(params)}"

        try:
            ws = await asyncio.wait_for(
                # the key goes in raw: the service rejects "Bearer <key>" as an invalid key
                self._ensure_session().ws_connect(
                    url, headers={"Authorization": opts.api_key}, autoping=False
                ),
                timeout,
            )
        except asyncio.TimeoutError:
            raise APITimeoutError("timed out connecting to AssemblyAI TTS") from None
        except aiohttp.ClientResponseError as e:
            # RequestInfo carries the request headers, including the API key.
            raise APIStatusError(
                message=e.message, status_code=e.status, request_id=None, body=None
            ) from None
        except Exception as e:
            raise APIConnectionError("failed to connect to AssemblyAI TTS") from e

        # credentials and parameters are checked after the upgrade: a failure arrives as
        # an Error frame in place of Begin
        try:
            try:
                msg = await _receive_first(ws, timeout)
            except asyncio.TimeoutError:
                raise APITimeoutError("timed out waiting for AssemblyAI TTS Begin") from None

            begin = _parse_frame(msg)
            if begin is None:
                raise APIStatusError(
                    "AssemblyAI TTS connection closed before Begin",
                    status_code=ws.close_code or -1,
                    retryable=True,
                )
            if begin.get("type") == "Error":
                error = _error_from_frame(
                    begin,
                    session_id=None,
                    # a custom voice ready only on the model the plugin used to send
                    hint=_NOT_PAIRED_HINT if requested[2] is None else "",
                )
                self._note_retry_after(error)
                raise error
            if begin.get("type") != "Begin":
                raise APIConnectionError(
                    f"expected Begin from AssemblyAI TTS, got {begin.get('type')!r}"
                )
        except BaseException:
            await ws.close()
            raise

        conn = _Connection(ws, begin)
        logger.debug(
            "connected to AssemblyAI TTS",
            extra={"session_id": conn.session_id, "configuration": conn.configuration},
        )
        session_model = conn.configuration.get("model")
        if (
            isinstance(session_model, str)
            and session_model
            and requested == (opts.voice, opts.language, opts.model)
        ):
            # unless update_options() changed the options while this session opened
            self._session_model = session_model

        if opts.word_timestamps and not conn.word_timestamps:
            logger.warning(
                "AssemblyAI TTS cannot supply word timings for this session, "
                "the transcript will be paced per sentence",
                extra={"session_id": conn.session_id},
            )
        return conn

    async def _close(self, conn: _Connection) -> None:
        await conn.aclose()

    async def _acquire(self, *, timeout: float) -> _Connection:
        while True:
            conn = await self._pool.get(timeout=timeout)
            if conn.usable:
                return conn
            self._pool.remove(conn)
            if conn.error is not None:
                self._note_retry_after(conn.error)
            if not self._pool.last_connection_reused:
                # unusable from the start: another session would only spend a session start
                raise conn.error or APIConnectionError(
                    f"AssemblyAI TTS session {conn.session_id} was unusable as soon as it opened"
                )
            # closed by the server while idle, or too close to its expires_at

    def _release(self, conn: _Connection, *, discard: bool) -> None:
        if discard or not conn.usable:
            self._pool.remove(conn)
        else:
            self._pool.put(conn)


class SynthesizeStream(tts.SynthesizeStream):
    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions):
        super().__init__(tts=tts, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        request_id = utils.shortuuid()
        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._opts.sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
            stream=True,
        )

        # Acquire before any text arrives, so the handshake overlaps the LLM's first token
        # (text waits in the input channel meanwhile).
        try:
            conn = await self._tts._acquire(timeout=self._conn_options.timeout)
        except APIError as e:
            self._tts._note_retry_after(e)
            raise
        except Exception as e:
            raise APIConnectionError("failed to acquire an AssemblyAI TTS connection") from e

        self._acquire_time = self._tts._pool.last_acquire_time
        self._connection_reused = self._tts._pool.last_connection_reused
        if conn.session_id:
            output_emitter._note_provider_request_id(conn.session_id)

        sent_stream = self._tts._sentence_tokenizer.stream()
        if self._tts._stream_pacer:
            sent_stream = self._tts._stream_pacer.wrap(
                sent_stream=sent_stream, audio_emitter=output_emitter
            )

        input_text = _InputText()

        async def _input_task() -> None:
            async for data in self._input_ch:
                if isinstance(data, self._FlushSentinel):
                    # SynthesizeStream drops text pushed after a flush that ends a segment
                    # (one each); a flush before any text ends nothing
                    if input_text.text:
                        input_text.ended = True
                    sent_stream.flush()
                else:
                    # before the tokenizer, which may emit a sentence of it right away
                    input_text.push(data)
                    sent_stream.push_text(data)
            input_text.ended = True
            sent_stream.end_input()

        run = _StreamRun(
            conn=conn,
            listener=conn.attach(),
            emitter=output_emitter,
            stream=self,
            input_text=input_text,
        )
        tasks = [
            asyncio.create_task(_input_task()),
            asyncio.create_task(run.run(sent_stream)),
        ]
        discard = True
        try:
            await asyncio.gather(*tasks)
            discard = False
        except asyncio.CancelledError:
            # Interrupted (barge-in). Cancel whatever the server still has for us and
            # hand the socket back: frames it already sent for this stream are dropped
            # by the reader until `Cancelled` confirms the server moved on.
            if run.has_outstanding:
                with contextlib.suppress(APIError):
                    conn.cancel()
            discard = False
            raise
        except APIError as e:
            self._tts._note_retry_after(e)
            raise
        except Exception as e:
            raise APIConnectionError(
                f"AssemblyAI TTS stream failed (session {conn.session_id})"
            ) from e
        finally:
            await utils.aio.gracefully_cancel(*tasks)
            await sent_stream.aclose()
            conn.detach(run.listener)
            self._tts._release(conn, discard=discard)


class _InputText:
    """The text pushed into a stream, as written, for the transcript.

    The sentence tokenizer normalizes whitespace: it drops what separates two sentences
    and joins the sentences it emits together (at a flush) with a space, which Japanese,
    Chinese and Cantonese text never has. Each request is located in the text as
    written, so the transcript keeps the input's own whitespace.
    """

    def __init__(self) -> None:
        self.text = ""
        # no more text will be pushed
        self.ended = False
        # where the next request's text is looked for
        self._pos = 0
        # False once a request is not found: a tokenizer that changes more than
        # whitespace; the transcript then falls back to the requests' own text
        self._aligned = True

    def push(self, text: str) -> None:
        self.text += text

    def locate(self, request_text: str) -> tuple[int, int] | None:
        """The span of `request_text` in the input: its characters, in order, with the
        whitespace on both sides ignored. None if they don't match."""
        if not self._aligned:
            return None
        text, pos = self.text, self._pos
        start: int | None = None
        for ch in request_text:
            if ch.isspace():
                continue
            pos = _skip_spaces(text, pos)
            if pos >= len(text) or text[pos] != ch:
                self._aligned = False
                logger.debug(
                    "AssemblyAI TTS: the tokenizer changed the text beyond its whitespace, "
                    "the transcript keeps the spacing of the text sent for the rest of "
                    "this stream"
                )
                return None
            if start is None:
                start = pos
            pos += 1
        if start is None:
            return None
        self._pos = pos
        return start, pos

    def separator_after(self, end: int) -> str | None:
        """The whitespace that follows `end` in the input, or None while no text follows
        it yet (the end of the input so far)."""
        next_start = _skip_spaces(self.text, end)
        return self.text[end:next_start] if next_start < len(self.text) else None


@dataclass(eq=False)
class _Request:
    text: str
    # where the text sits in the stream's input, see _InputText.locate()
    span: tuple[int, int] | None = None
    # where this request's audio starts in the stream, set by its first Audio frame
    segment_offset: float | None = None
    duration: float = 0.0
    done: bool = False
    transcript_pushed: bool = False


class _StreamRun:
    """One attempt of a SynthesizeStream on one connection."""

    def __init__(
        self,
        *,
        conn: _Connection,
        listener: _Listener,
        emitter: tts.AudioEmitter,
        stream: SynthesizeStream,
        input_text: _InputText,
    ) -> None:
        self.conn = conn
        self.listener = listener
        self._emitter = emitter
        self._input_text = input_text
        self._stream = stream
        self._timeout = stream._conn_options.timeout
        self._bytes_per_second = stream._opts.sample_rate * 2  # pcm_s16le, mono
        self._push_transcript = stream._opts.word_timestamps
        self._word_timings = stream._opts.word_timestamps and conn.word_timestamps
        # requests in send order: the n-th one gets flush_id `listener.base_flush_id + n`
        self._requests: list[_Request] = []
        self._num_done = 0
        # the request whose transcript went out before any input followed it: the
        # whitespace after it goes before the next transcript pushed, or ends the segment
        self._separator_pending: _Request | None = None

    @property
    def has_outstanding(self) -> bool:
        return self._num_done < len(self._requests)

    async def run(self, sent_stream: tokenize.SentenceStream) -> None:
        segment_id = utils.shortuuid()
        segment_bytes = 0
        in_flight = asyncio.Semaphore(_MAX_IN_FLIGHT_REQUESTS)
        input_done = False
        progress = asyncio.Event()
        started = False

        async def _send_task() -> None:
            nonlocal input_done, started
            async for ev in sent_stream:
                for text in _split_request_text(ev.token):
                    await in_flight.acquire()
                    if not started:
                        self._emitter.start_segment(segment_id=segment_id)
                        started = True
                    self.conn.send(json.dumps({"type": "Generate", "text": text}))
                    self.conn.send(_FLUSH_FRAME)
                    self._requests.append(_Request(text=text, span=self._input_text.locate(text)))
                    self._stream._mark_started()
                    progress.set()
            input_done = True
            progress.set()

        async def _recv_task() -> None:
            nonlocal segment_bytes
            while True:
                if self._num_done == len(self._requests):
                    if input_done:
                        break
                    # Nothing outstanding: wait for the next sentence without a timeout,
                    # since the LLM may still be thinking, but keep reading meanwhile, so
                    # the finished sentences' trailing WordTimestamps reach the transcript
                    # while they play.
                    progress.clear()
                    item = await self._recv_until(progress)
                    if item is None:
                        continue
                else:
                    try:
                        item = await asyncio.wait_for(self.listener.recv(), self._timeout)
                    except asyncio.TimeoutError:
                        raise APITimeoutError(
                            f"AssemblyAI TTS sent nothing for {self._timeout}s "
                            f"(session {self.conn.session_id})"
                        ) from None
                if isinstance(item, APIError):
                    raise item

                request = self._request_for(item)
                if request is None:
                    continue

                kind = item["type"]
                if kind == "Audio":
                    audio = base64.b64decode(item["audio"])
                    if request.segment_offset is None:
                        request.segment_offset = segment_bytes / self._bytes_per_second
                    self._emitter.push(audio)
                    segment_bytes += len(audio)
                elif kind == "FlushDone":
                    request.done = True
                    request.duration = (item.get("audio_duration_ms") or 0) / 1000
                    self._num_done += 1
                    in_flight.release()
                    if not self._word_timings:
                        self._push_untimed(request)
                elif kind in _WORD_TIMESTAMPS_FRAMES:
                    self._push_word_timestamps(request, item)

            if started:
                # release the buffered audio now; only the end of the segment waits for timings
                self._emitter.flush()
            await self._await_word_timestamps()
            if started:
                self._push_pending_separator()
                self._emitter.end_segment()

        tasks = [asyncio.create_task(_send_task()), asyncio.create_task(_recv_task())]
        try:
            await asyncio.gather(*tasks)
        finally:
            await utils.aio.gracefully_cancel(*tasks)

    async def _recv_until(self, event: asyncio.Event) -> dict[str, Any] | APIError | None:
        """The next frame, or None if `event` is set first."""
        recv = asyncio.ensure_future(self.listener.recv())
        wait = asyncio.ensure_future(event.wait())
        try:
            await asyncio.wait((recv, wait), return_when=asyncio.FIRST_COMPLETED)
        finally:
            # a cancelled recv leaves its frame in the channel
            wait.cancel()
            if not recv.done():
                recv.cancel()
        return recv.result() if recv.done() and not recv.cancelled() else None

    def _request_for(self, item: dict[str, Any]) -> _Request | None:
        flush_id = item.get("flush_id")
        base = self.listener.base_flush_id
        if not isinstance(flush_id, int) or base is None:
            return None
        index = flush_id - base
        if index < 0:
            return None  # word timings trailing the previous holder's last request
        if index >= len(self._requests):
            logger.warning(
                "AssemblyAI TTS sent a frame for an unknown request",
                extra={"session_id": self.conn.session_id, "flush_id": flush_id},
            )
            return None
        return self._requests[index]

    async def _await_word_timestamps(self) -> None:
        """Give the trailing WordTimestamps frames a moment before the segment ends."""
        if not self._word_timings:
            return

        deadline = time.monotonic() + _WORD_TIMESTAMPS_GRACE
        while any(self._awaiting_words(r) for r in self._requests):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                item = await asyncio.wait_for(self.listener.recv(), remaining)
            except asyncio.TimeoutError:
                break
            if isinstance(item, APIError):
                # the audio is all delivered; only the timings are lost
                logger.warning(
                    "AssemblyAI TTS failed while waiting for word timestamps",
                    extra={ATTR_LK_ERROR: item},
                )
                break
            if item.get("type") in _WORD_TIMESTAMPS_FRAMES and (request := self._request_for(item)):
                self._push_word_timestamps(request, item)

        for request in self._requests:
            self._push_untimed(request)

    @staticmethod
    def _awaiting_words(request: _Request) -> bool:
        # a request that produced no audio gets no WordTimestamps
        return request.segment_offset is not None and not request.transcript_pushed

    def _push_word_timestamps(self, request: _Request, item: dict[str, Any]) -> None:
        if request.transcript_pushed or request.segment_offset is None:
            return

        # timings are best-effort: earlier requests still without any get their text
        # untimed now, so the transcript keeps its order
        index = self._requests.index(request)
        for earlier in self._requests[:index]:
            self._push_untimed(earlier)

        # `start`/`end` are on the session timeline, where this request begins at
        # `audio_start_ms`; re-anchor them on the request's position in this segment
        audio_start = (item.get("audio_start_ms") or 0) / 1000
        offset = request.segment_offset - audio_start
        timed: list[dict[str, Any]] = []
        for word in item.get("words") or []:
            text, start, end = word.get("word"), word.get("start"), word.get("end")
            if (
                not isinstance(text, str)
                or not text
                or not isinstance(start, (int, float))
                or not isinstance(end, (int, float))
            ):
                continue
            timed.append(word)

        leading, text, separator = self._transcript_text(request)
        texts = _word_texts(text, [word["word"] for word in timed], separator)
        if texts:
            texts[0] = leading + texts[0]
        words = [
            TimedString(
                text=text,
                start_time=offset + word["start"] / 1000,
                end_time=offset + word["end"] / 1000,
                confidence=word.get("confidence", NOT_GIVEN),
            )
            for text, word in zip(texts, timed, strict=True)
        ]
        request.transcript_pushed = True
        if words:
            self._emitter.push_timed_transcript(words)
        else:
            self._push_whole(request, leading + text + separator)

    def _push_untimed(self, request: _Request) -> None:
        """Push a request's text spanning its whole audio, for when word timings are missing."""
        if request.transcript_pushed or not request.done:
            return
        request.transcript_pushed = True
        self._push_text(request)

    def _push_text(self, request: _Request) -> None:
        if not self._push_transcript or request.segment_offset is None:
            return
        leading, text, separator = self._transcript_text(request)
        self._push_whole(request, leading + text + separator)

    def _push_whole(self, request: _Request, text: str) -> None:
        """Push `text` spanning the request's whole audio."""
        assert request.segment_offset is not None
        self._emitter.push_timed_transcript(
            TimedString(
                text=text,
                start_time=request.segment_offset,
                end_time=request.segment_offset + request.duration,
            )
        )

    def _push_pending_separator(self) -> None:
        """End the segment's transcript with the whitespace still owed after the last
        request pushed, as at the end of the input (see _request_separator)."""
        request, self._separator_pending = self._separator_pending, None
        if request is None or request.segment_offset is None or not self._push_transcript:
            return
        end = request.segment_offset + request.duration
        self._emitter.push_timed_transcript(
            TimedString(text=_request_separator(request.text), start_time=end, end_time=end)
        )

    def _transcript_text(self, request: _Request) -> tuple[str, str, str]:
        """A request's transcript, to push now: what goes before it, its text and what
        follows it.

        The text and the whitespace around it are the input's. When no text follows the
        request in the input yet, nothing follows it, and the next transcript pushed
        starts with the whitespace after it once it is known (or the segment ends with
        it). At the end of the input, and for a request not found in it (see
        _InputText), the request is followed by a space unless it ends in a script
        written without spaces.
        """
        leading = ""
        if (pending := self._separator_pending) is not None:
            self._separator_pending = None
            known = (
                self._input_text.separator_after(pending.span[1])
                if pending.span is not None
                else None
            )
            leading = known if known is not None else _request_separator(pending.text)

        if request.span is None:
            return leading, request.text, _request_separator(request.text)
        start, end = request.span
        separator = self._input_text.separator_after(end)
        if separator is None:
            if self._input_text.ended:
                separator = _request_separator(request.text)
            else:
                self._separator_pending = request
                separator = ""
        return leading, self._input_text.text[start:end], separator


class _Listener:
    """The receiving end of a connection for the stream currently holding it."""

    def __init__(self) -> None:
        self._ch = utils.aio.Chan[dict[str, Any] | APIError]()
        # flush_id of the holder's first request, read from its first Audio or FlushDone
        self.base_flush_id: int | None = None

    def push(self, item: dict[str, Any] | APIError) -> None:
        if not self._ch.closed:
            self._ch.send_nowait(item)

    async def recv(self) -> dict[str, Any] | APIError:
        return await self._ch.recv()

    def close(self) -> None:
        self._ch.close()


class _Connection:
    """A Streaming TTS session: one socket, its reader and its writer.

    The reader runs for the socket's whole life, independent of which stream holds it,
    so the socket keeps being drained (the server closes with 3011 when audio piles
    up), a close or Error is noticed while it sits idle in the pool, and frames left
    over from a previous holder never reach the next one.
    """

    def __init__(self, ws: aiohttp.ClientWebSocketResponse, begin: dict[str, Any]) -> None:
        self._ws = ws
        self.session_id: str | None = begin.get("id")
        self.configuration: dict[str, Any] = begin.get("configuration") or {}
        expires_at = begin.get("expires_at")
        self.expires_at = (
            float(expires_at) if isinstance(expires_at, (int, float)) else time.time() + 3600
        )
        # servers that predate `word_timestamps` echo it as `word_boundaries`
        self.word_timestamps = (
            self.configuration.get("word_timestamps", self.configuration.get("word_boundaries"))
            is True
        )

        self._cancels_pending = 0
        self._listener: _Listener | None = None
        self._error: APIError | None = None
        self._closed = False
        # don't let a short session (a temporary token can cap it) be unusable from the start
        self._expiry_margin = min(_EXPIRY_MARGIN, (self.expires_at - time.time()) / 2)

        self._send_ch = utils.aio.Chan[str]()
        self._recv_atask = asyncio.create_task(self._recv_loop(), name="AssemblyAITTS.recv")
        self._send_atask = asyncio.create_task(self._send_loop(), name="AssemblyAITTS.send")

    @property
    def usable(self) -> bool:
        return (
            not self._closed
            and self._error is None
            and time.time() < self.expires_at - self._expiry_margin
        )

    @property
    def error(self) -> APIError | None:
        return self._error

    def attach(self) -> _Listener:
        listener = _Listener()
        if self._error is not None:
            listener.push(self._error)
        self._listener = listener
        return listener

    def detach(self, listener: _Listener) -> None:
        if self._listener is listener:
            self._listener = None
        listener.close()

    def send(self, frame: str) -> None:
        if self._error is not None:
            raise self._error
        if self._closed or self._send_ch.closed:
            raise APIConnectionError(f"AssemblyAI TTS session {self.session_id} is closed")
        self._send_ch.send_nowait(frame)

    def cancel(self) -> None:
        """Barge-in: drop every request the server has not finished yet."""
        self.send(_CANCEL_FRAME)
        self._cancels_pending += 1

    async def aclose(self) -> None:
        self._closed = True
        self._send_ch.close()
        await utils.aio.gracefully_cancel(self._send_atask, self._recv_atask)
        # closing without Terminate makes the server drop whatever is still in flight
        await self._ws.close()

    def _fail(self, error: APIError) -> None:
        if self._error is not None:
            return
        self._error = error
        if self._listener is not None:
            self._listener.push(error)

    async def _send_loop(self) -> None:
        # sessions are opened without `inactivity_timeout`, so an idle one needs no KeepAlive
        try:
            async for frame in self._send_ch:
                await self._ws.send_str(frame)
        except Exception as e:
            self._fail(
                APIConnectionError(
                    f"failed to send to AssemblyAI TTS session {self.session_id}: "
                    f"{type(e).__name__}"
                )
            )

    async def _recv_loop(self) -> None:
        # fails the session when its peer is gone without a close, also while it is idle
        monitor = utils.aio.WebSocketMonitor(self._ws)
        try:
            while True:
                msg = await monitor.receive()
                data = _parse_frame(msg)
                if data is None:
                    if msg.type in (
                        aiohttp.WSMsgType.CLOSE,
                        aiohttp.WSMsgType.CLOSED,
                        aiohttp.WSMsgType.CLOSING,
                        aiohttp.WSMsgType.ERROR,
                    ):
                        break
                    continue
                self._on_frame(data)
        except WebSocketCloseError:
            pass  # reported below, with the close code
        except Exception as e:
            self._fail(
                APIConnectionError(
                    f"failed to read from AssemblyAI TTS session {self.session_id}: "
                    f"{type(e.__cause__ or e).__name__}"
                )
            )
            return
        finally:
            self._send_ch.close()

        # Every server-initiated failure close is preceded by an Error frame, which
        # _on_frame has already recorded; anything else was a dropped connection.
        if not self._closed:
            self._fail(
                APIStatusError(
                    f"AssemblyAI TTS session {self.session_id} closed unexpectedly",
                    status_code=self._ws.close_code or 1006,
                    request_id=self.session_id,
                    retryable=True,
                )
            )

    def _on_frame(self, data: dict[str, Any]) -> None:
        kind = data.get("type")
        if kind == "Error":
            error = _error_from_frame(data, session_id=self.session_id)
            logger.warning(
                "AssemblyAI TTS error",
                extra={
                    "session_id": self.session_id,
                    "error_code": data.get("error_code"),
                    "error_type": data.get("error_type"),
                },
                exc_info=error,
            )
            self._fail(error)
            return

        if kind == "Cancelled":
            if self._cancels_pending == 0:
                logger.warning(
                    "AssemblyAI TTS sent an unexpected Cancelled",
                    extra={"session_id": self.session_id},
                )
            else:
                self._cancels_pending -= 1
            return

        if kind not in ("Audio", "FlushDone", *_WORD_TIMESTAMPS_FRAMES):
            return  # Begin, Termination, and frame types added later

        flush_id = data.get("flush_id")
        listener = self._listener
        if not isinstance(flush_id, int) or self._cancels_pending or listener is None:
            # until `Cancelled`, everything belongs to the requests being cancelled (the
            # server sends nothing of theirs after it)
            return
        if listener.base_flush_id is None:
            if kind in _WORD_TIMESTAMPS_FRAMES:
                return  # trails the previous holder's last request
            # A previous holder either saw every one of its requests done or cancelled
            # them, so the first Audio or FlushDone is this holder's first request. Reading
            # the id instead of counting holds however the server numbers after a Cancel.
            listener.base_flush_id = flush_id
        listener.push(data)


async def _receive_first(ws: aiohttp.ClientWebSocketResponse, timeout: float) -> aiohttp.WSMessage:
    """The first message of a session. The socket is opened with autoping off, so the
    pings and pongs that may come ahead of it are handled here."""
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        msg = await ws.receive(timeout=remaining)
        if msg.type == aiohttp.WSMsgType.PING:
            await ws.pong(msg.data)
        elif msg.type != aiohttp.WSMsgType.PONG:
            return msg
    raise asyncio.TimeoutError


def _parse_frame(msg: aiohttp.WSMessage) -> dict[str, Any] | None:
    if msg.type != aiohttp.WSMsgType.TEXT:
        return None
    try:
        data = json.loads(msg.data)
    except json.JSONDecodeError:
        logger.warning("AssemblyAI TTS sent a frame that is not JSON")
        return None
    return data if isinstance(data, dict) else None


def _error_from_frame(
    data: dict[str, Any], *, session_id: str | None, hint: str = ""
) -> APIStatusError:
    """The error an Error frame reports; `hint` is added to a 3014 (voice not paired)."""
    code = data.get("error_code")
    code = code if isinstance(code, int) else -1
    text = str(data.get("error") or "")
    error_type = data.get("error_type")
    retryable = data.get("retryable")
    if not isinstance(retryable, bool):
        # servers that send only the code and the text
        retryable = code not in _NON_RETRYABLE_CODES
    kind = f" ({error_type})" if isinstance(error_type, str) else ""
    if hint and code == 3014:
        text = f"{text} ({hint})"
    return APIStatusError(
        f"AssemblyAI TTS error {code}{kind}: {text}",
        status_code=code,
        request_id=session_id,
        body=data,
        retryable=retryable,
    )


def _optional(value: NotGivenOr[str | None], convert: Callable[[str], str]) -> str | None:
    """An option's value: None when not given or None, else `value` converted."""
    return convert(value) if is_given(value) and value is not None else None


def _require(value: str, name: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError(f"`{name}` must not be empty")
    return value


def _language_name(language: str) -> str:
    """The API takes a language's English name (``"spanish"``), not a code."""
    language = _require(language, "language")
    # A tag that names the variety: "zh-yue" is Cantonese, and "cmn-HK" Mandarin,
    # whatever the region says (LanguageCode reads "cmn" as "zh", keeping the region).
    subtags = language.lower().replace("_", "-").split("-")[:2]
    if "yue" in subtags:
        return "cantonese"
    if "cmn" in subtags:
        return "chinese"
    code = LanguageCode(language)
    return (
        _LANGUAGE_ALIASES.get(code.iso)  # "zh-HK", also from "zh-Hant-HK"
        or _LANGUAGE_ALIASES.get(code.language)  # "nb", also from "nb-NO"
        or code.to_language_name()
        or language.lower()
    )


def _voice_id(opts: _TTSOptions) -> str | None:
    """The `voice_id` to send, or None to let the server pick the language's default voice.

    Without a voice, English (also when no language is set) is spoken with Montgomery.
    """
    if opts.voice is not None:
        return opts.voice
    return DEFAULT_VOICE if opts.language in (None, "english") else None


def _split_request_text(text: str) -> list[str]:
    """Split text into requests of at most _MAX_REQUEST_CHARS, breaking at whitespace."""
    text = text.strip()
    pieces: list[str] = []
    while len(text) > _MAX_REQUEST_CHARS:
        space = _LAST_SPACE.search(text, 0, _MAX_REQUEST_CHARS + 1)
        # a window without whitespace, such as Japanese or Chinese text, is cut at the limit
        cut = space.start() if space else _MAX_REQUEST_CHARS
        pieces.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        pieces.append(text)
    return pieces


def _request_separator(text: str) -> str:
    """What follows a request's text in the transcript when the input can't tell.

    Used at the end of the input and for a request not found in it: a space, except
    after text written without spaces (Japanese, Chinese, Cantonese). Trailing
    punctuation and symbols shared with spaced scripts, such as a closing quote, an
    ellipsis or a half-width ``?``, don't decide: the character before them does. CJK
    punctuation (``。``, ``」``) does.
    """
    for ch in reversed(text):
        if _NO_SPACE_SCRIPT.match(ch):
            return ""
        if unicodedata.category(ch)[0] not in "PSZ":
            return " "
    return " "


def _skip_spaces(text: str, pos: int) -> int:
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def _word_texts(text: str, units: list[str], separator: str) -> list[str]:
    """The transcript text of each WordTimestamps unit of a request.

    `text` is the request's text as the input wrote it, which differs from the text sent
    only in whitespace. The server lists the units of the request's text verbatim and in
    order, without the whitespace between them. In Japanese, Chinese and Cantonese a
    unit is a single Han or kana character, or a run of other letters or digits, so
    units are not words with a space after each. Each unit's text is sliced from `text`
    instead, with the whitespace that follows it there; the last one ends with
    `separator`. If a unit is not found where expected, it and the units after it are
    each followed by a space, as is the unit before it.
    """
    texts: list[str] = []
    pos = 0
    last_start = 0
    for i, unit in enumerate(units):
        start = _skip_spaces(text, pos)
        if not text.startswith(unit, start):
            if texts and not texts[-1][-1:].isspace():
                texts[-1] += " "
            return texts + [f"{u} " for u in units[i:]]
        pos = _skip_spaces(text, start + len(unit))
        texts.append(text[start:pos])
        last_start = start
    if texts:
        # anything the units left out of the end stays in the transcript
        texts[-1] = text[last_start:].rstrip() + separator
    return texts
