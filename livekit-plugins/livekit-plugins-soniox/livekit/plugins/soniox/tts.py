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
import json
import os
import time
import weakref
from dataclasses import dataclass, field, replace
from typing import Any

import aiohttp

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    tokenize,
    tts,
    utils,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given
from livekit.agents.voice.io import TimedString

from .log import logger

WEBSOCKET_URL = "wss://tts-rt.soniox.com/tts-websocket"
NUM_CHANNELS = 1
DEFAULT_MODEL = "tts-rt-v1-preview"
DEFAULT_LANGUAGE = "en"
DEFAULT_VOICE = "Maya"
DEFAULT_AUDIO_FORMAT = "pcm_s16le"
DEFAULT_SAMPLE_RATE = 24000
DEFAULT_SPEED = 1.0
# Speaking rate bounds accepted by the Soniox TTS API (values below 1.0 slow
# speech down, above 1.0 speed it up).
MIN_SPEED = 0.7
MAX_SPEED = 1.3
KEEPALIVE_INTERVAL = 10  # seconds
KEEPALIVE_MESSAGE = json.dumps({"keep_alive": True})
# Must stay under Soniox's observed ~8-18s per-stream timeout (livekit/agents#6225).
DEFAULT_STREAM_IDLE_TIMEOUT = 5.0  # seconds
# Rotate to a fresh stream at a sentence boundary
# well before Soniox's fixed 2-minute per-stream cap.
MAX_STREAM_AGE = 90.0  # seconds
# Models that report supports_silence_reduction: false in the List models API
# (https://soniox.com/docs/api-reference/tts/get_tts_models). Newer models are
# assumed to support reduce_silence; the server still rejects unknown models.
MODELS_WITHOUT_SILENCE_REDUCTION = frozenset({"tts-rt-v1", "tts-rt-v1-preview"})
# Audio tags ([laughs], [warm], [pause], ...) arrived with tts-rt-v2
# (https://docs.soniox.com/tts/concepts/emotion-and-tone); older models would read them aloud.
MODELS_WITHOUT_AUDIO_TAGS = frozenset({"tts-rt-v1", "tts-rt-v1-preview"})


def _validate_reduce_silence(model: str, reduce_silence: bool) -> None:
    if reduce_silence and model in MODELS_WITHOUT_SILENCE_REDUCTION:
        raise ValueError(
            f"reduce_silence is not supported on model {model!r}; use a model with "
            "supports_silence_reduction (e.g. tts-rt-v2). "
            "See https://soniox.com/docs/tts/concepts/reduce-silence"
        )


def _audio_format_to_mime_type(audio_format: str) -> str:
    if audio_format.startswith("pcm"):
        return "audio/pcm"
    if audio_format == "mp3":
        return "audio/mpeg"
    return f"audio/{audio_format}"


class TTS(tts.TTS):
    """Text-to-Speech service using Soniox Text-to-Speech API.

    This service connects to Soniox Text-to-Speech API for real-time speech synthesis
    with support for multiple languages, voices, and audio formats.

    For complete API documentation, see: https://soniox.com/docs/api-reference/tts/websocket-api
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        language: str = DEFAULT_LANGUAGE,
        voice: str = DEFAULT_VOICE,
        audio_format: str = DEFAULT_AUDIO_FORMAT,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        bitrate: int | None = None,
        speed: float = DEFAULT_SPEED,
        reduce_silence: bool = False,
        api_key: str | None = None,
        websocket_url: str = WEBSOCKET_URL,
        http_session: aiohttp.ClientSession | None = None,
        tokenizer: NotGivenOr[tokenize.SentenceTokenizer] = NOT_GIVEN,
        stream_idle_timeout: float = DEFAULT_STREAM_IDLE_TIMEOUT,
        client_reference_id: str | None = None,
        word_timestamps: bool = False,
    ) -> None:
        """Initialize instance of Soniox Text-to-Speech API service.

        Args:
            model (str): Soniox TTS model to use. Defaults to "tts-rt-v1-preview".
            language (str): Language code (e.g., "en", "es", "fr"). Defaults to "en".
            voice (str): Voice name (e.g., "Maya", "Adrian"). Defaults to "Maya".
            audio_format (str): Audio format (e.g., "pcm_s16le", "mp3"). Defaults to "pcm_s16le".
            sample_rate (int): Sample rate in Hz. Required for raw audio formats. Defaults to 24000.
            bitrate (int): Codec bitrate in bps for compressed formats. Optional.
            speed (float): Speaking rate. 1.0 is the normal rate; values below 1.0 slow speech
                down and values above 1.0 speed it up. Range is [0.7, 1.3]. Defaults to 1.0.
            reduce_silence (bool): Shorten the pauses between words. Only supported on
                models that report supports_silence_reduction (e.g. tts-rt-v2); the server
                rejects it on other models. Defaults to False.
            api_key (str): Soniox API key. If not provided, will look for SONIOX_API_KEY env variable.
            websocket_url (str): Base WebSocket URL for Soniox TTS API.
            http_session (aiohttp.ClientSession): Optional aiohttp.ClientSession to use for requests.
            tokenizer (tokenize.SentenceTokenizer): Tokenizer used to buffer input into complete
                sentences before sending. Defaults to
                `livekit.agents.tokenize.blingfire.SentenceTokenizer`.
            stream_idle_timeout (float): Seconds without a new sentence before the current
                stream is finalized; the next sentence starts a fresh stream. Prevents slow
                LLM gaps from hitting the server's per-stream timeout (observed ~8-18s).
                Defaults to 5.0.
            client_reference_id (str): Optional client-defined identifier recorded with each
                request in Soniox usage logs, e.g. to attribute cost to a session. Does not need
                to be unique. Optional.
            word_timestamps (bool): Return word timestamps with the audio. Soniox times each
                character; the words are assembled from those times. Nothing consumes them
                until the session or agent also sets ``use_tts_aligned_transcript=True``,
                which is what paces the transcript against playback and lets the Soniox STT
                plugin send agent text in time with the voice. Defaults to False.
        """
        super().__init__(
            capabilities=tts.TTSCapabilities(
                streaming=True,
                aligned_transcript=word_timestamps,
            ),
            sample_rate=sample_rate,
            num_channels=NUM_CHANNELS,
        )

        api_key = api_key or os.environ.get("SONIOX_API_KEY")
        if not api_key:
            raise ValueError("Soniox API key is required. Set SONIOX_API_KEY or provide api_key.")

        if not MIN_SPEED <= speed <= MAX_SPEED:
            raise ValueError(f"speed must be between {MIN_SPEED} and {MAX_SPEED}, but got {speed}")

        if stream_idle_timeout <= 0:
            raise ValueError(f"stream_idle_timeout must be > 0, but got {stream_idle_timeout}")

        _validate_reduce_silence(model, reduce_silence)

        self._opts = _TTSOptions(
            model=model,
            language=language,
            voice=voice,
            reduce_silence=reduce_silence,
            audio_format=audio_format,
            sample_rate=sample_rate,
            bitrate=bitrate,
            speed=speed,
            websocket_url=websocket_url,
            api_key=api_key,
            stream_idle_timeout=stream_idle_timeout,
            client_reference_id=client_reference_id,
            word_timestamps=word_timestamps,
        )
        self._session = http_session
        self._sentence_tokenizer = (
            tokenizer
            if is_given(tokenizer)
            else tokenize.blingfire.SentenceTokenizer(retain_format=True)
        )
        self._streams = weakref.WeakSet[SynthesizeStream]()

        # One persistent connection shared across streams (see _Connection).
        self.__current_connection: _Connection | None = None
        self._prewarm_task: asyncio.Task[None] | None = None
        self.__conn_lock = asyncio.Lock()

    class Markup(tts.TTS.Markup):
        # markup delegation lives in the base class, keyed on _provider_key(); only a
        # model that reads audio tags declares the dialect
        def _provider_key(self) -> str:
            assert isinstance(self._tts, TTS)
            return "" if self._tts._opts.model in MODELS_WITHOUT_AUDIO_TAGS else "soniox"

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "Soniox"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    async def _current_connection(self, *, timeout: float) -> tuple[_Connection, float, bool]:
        """Return the live connection, creating one if needed.

        Returns ``(connection, acquire_time, reused)`` — matches the
        ``ConnectionPool`` surface used by other plugins' metrics.
        """
        async with self.__conn_lock:
            conn = self.__current_connection
            if conn is not None and conn.is_current and not conn.closed:
                return conn, 0.0, True

            # Discard any stale connection reference so it can drain and close
            # itself once any outstanding streams finish.
            if conn is not None and not conn.closed:
                conn.mark_non_current()

            t0 = time.perf_counter()
            new_conn = _Connection(self._opts, self._ensure_session())
            await asyncio.wait_for(new_conn.connect(), timeout=timeout)
            self.__current_connection = new_conn
            return new_conn, time.perf_counter() - t0, False

    def update_options(
        self,
        *,
        model: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        voice: NotGivenOr[str] = NOT_GIVEN,
        speed: NotGivenOr[float] = NOT_GIVEN,
        reduce_silence: NotGivenOr[bool] = NOT_GIVEN,
        stream_idle_timeout: NotGivenOr[float] = NOT_GIVEN,
    ) -> None:
        """
        Args:
            model: TTS model to use.
            language: Language code to use.
            voice: Voice to use.
            speed: Speaking rate in the range [0.7, 1.3]; 1.0 is the normal rate.
            reduce_silence: Shorten the pauses between words (models with
                supports_silence_reduction only).
            stream_idle_timeout: Idle seconds before the current stream is finalized.
        """
        _validate_reduce_silence(
            model if is_given(model) else self._opts.model,
            reduce_silence if is_given(reduce_silence) else self._opts.reduce_silence,
        )
        if is_given(model):
            self._opts.model = model
        if is_given(language):
            self._opts.language = language
        if is_given(voice):
            self._opts.voice = voice
        if is_given(speed):
            if not MIN_SPEED <= speed <= MAX_SPEED:
                raise ValueError(
                    f"speed must be between {MIN_SPEED} and {MAX_SPEED}, but got {speed}"
                )
            self._opts.speed = speed
        if is_given(reduce_silence):
            self._opts.reduce_silence = reduce_silence
        if is_given(stream_idle_timeout):
            if stream_idle_timeout <= 0:
                raise ValueError(f"stream_idle_timeout must be > 0, but got {stream_idle_timeout}")
            self._opts.stream_idle_timeout = stream_idle_timeout
            # _run re-reads this every loop iteration, so live streams pick it up
            for stream in list(self._streams):
                stream._opts.stream_idle_timeout = stream_idle_timeout

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        return self._synthesize_with_stream(text, conn_options=conn_options)

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> SynthesizeStream:
        """Create a streaming TTS session."""
        stream = SynthesizeStream(tts=self, conn_options=conn_options)
        self._streams.add(stream)
        return stream

    def prewarm(self) -> None:
        """Pre-warm the persistent connection in the background."""

        async def _task() -> None:
            try:
                await self._current_connection(timeout=20.0)
            except Exception as e:
                logger.debug("Soniox TTS prewarm failed", exc_info=e)

        try:
            # Don't replace a prewarm still in flight: the old task would lose its only
            # reference, and aclose() cancels just the latest one, so it could open a
            # connection after shutdown. utils.ConnectionPool.prewarm guards the same way.
            if self._prewarm_task is None or self._prewarm_task.done():
                self._prewarm_task = asyncio.create_task(_task(), name="soniox-tts-prewarm")
        except RuntimeError:
            # No running event loop (e.g. called outside async context) — skip.
            pass

    async def aclose(self) -> None:
        """Close all streams and the persistent connection."""
        # Cancel first: the prewarm task calls _current_connection, which opens a new
        # connection when there is none. A prewarm still in flight here would otherwise
        # reconnect after close, leaving a live WebSocket nothing owns.
        if self._prewarm_task is not None:
            await utils.aio.cancel_and_wait(self._prewarm_task)
            self._prewarm_task = None

        for stream in list(self._streams):
            await stream.aclose()
        self._streams.clear()

        if self.__current_connection is not None:
            await self.__current_connection.aclose()
            self.__current_connection = None


@dataclass
class _ActiveStream:
    """One Soniox stream carrying a batch of sentences; kept for replay on failure."""

    connection: _Connection
    stream_id: str
    waiter: asyncio.Future[None]
    opened_at: float
    baseline: float  # emitter duration at open; audio beyond it belongs to this stream
    attempt: int = 0
    texts: list[str] = field(default_factory=list)


class SynthesizeStream(tts.SynthesizeStream):
    """Streaming TTS implementation on a shared _Connection."""

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions):
        super().__init__(tts=tts, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)
        self._stream_id: str = ""
        self._connection: _Connection | None = None
        self._cancelled = asyncio.Event()
        # Where the words of the streams before this one reached, so a rotation
        # cannot time its first word before the previous one's last.
        self._timed_end: float = 0.0

    async def aclose(self) -> None:
        """Close the stream, signalling cancel to the server if still active.

        Cancelling only affects this stream's ``stream_id``; the underlying
        WebSocket stays alive for subsequent streams.
        """
        if self._cancelled.is_set():
            await super().aclose()
            return

        self._cancelled.set()
        if self._connection is not None and not self._connection.closed and self._stream_id:
            self._connection.cancel_stream(self._stream_id)
            logger.debug(
                "sent cancellation for Soniox TTS stream",
                extra={"stream_id": self._stream_id},
            )

        await super().aclose()

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        """Feed sentences into a shared stream, rotating on idle gaps and age.

        Soniox keeps prosody continuous only within a stream, so sentences are
        pushed into one open stream while the LLM produces them steadily. When
        no sentence arrives for ``stream_idle_timeout``, the stream is
        finalized (text_end) before the server's own timer can kill it
        mid-synthesis; the next sentence starts a fresh stream. Only complete
        sentences are ever sent, so every rotation lands on a natural boundary.
        """
        request_id = utils.shortuuid()

        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._opts.sample_rate,
            num_channels=NUM_CHANNELS,
            mime_type=_audio_format_to_mime_type(self._opts.audio_format),
            stream=True,
        )
        output_emitter.start_segment(segment_id=utils.shortuuid())

        sent_stream = self._tts._sentence_tokenizer.stream()

        async def _input_task() -> None:
            async for data in self._input_ch:
                if self._cancelled.is_set():
                    break
                if isinstance(data, self._FlushSentinel):
                    sent_stream.flush()
                    continue
                sent_stream.push_text(data)
            sent_stream.end_input()

        input_t = asyncio.create_task(_input_task(), name="soniox-tts-stream-input")

        active: _ActiveStream | None = None
        next_task: asyncio.Future[tokenize.TokenData] | None = None
        sent_iter = sent_stream.__aiter__()

        try:
            while not self._cancelled.is_set():
                if next_task is None:
                    next_task = asyncio.ensure_future(sent_iter.__anext__())

                waiters: set[asyncio.Future[Any]] = {next_task}
                if active is not None:
                    waiters.add(active.waiter)
                await asyncio.wait(
                    waiters,
                    timeout=self._opts.stream_idle_timeout if active is not None else None,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if active is not None and active.waiter.done():
                    active = await self._settle_stream(active, output_emitter, request_id)
                    continue

                if not next_task.done():
                    # LLM stalled: finalize before the server times the stream out
                    if active is not None:
                        await self._finalize_stream(active, output_emitter, request_id)
                        active = None
                    continue

                try:
                    ev = next_task.result()
                except StopAsyncIteration:
                    break
                finally:
                    next_task = None

                if not ev.token.strip():
                    continue

                self._mark_started()

                # rotate to a new stream before the fixed 2-minute stream lifespan
                if active is not None and time.monotonic() - active.opened_at > MAX_STREAM_AGE:
                    await self._finalize_stream(active, output_emitter, request_id)
                    active = None

                if active is None:
                    active = await self._open_stream(output_emitter, request_id)

                active.texts.append(ev.token)
                active.connection.send_text(active.stream_id, ev.token, text_end=False)

            if active is not None and not self._cancelled.is_set():
                await self._finalize_stream(active, output_emitter, request_id)
                active = None
        finally:
            if next_task is not None:
                await utils.aio.gracefully_cancel(next_task)
            if active is not None:
                # Flushing: a turn cut short never sees `audio_end`, and the
                # word held back has had its audio pushed already.
                self._note_timed_end(
                    active.connection.unregister_stream(active.stream_id, flush=True)
                )
            output_emitter.end_segment()
            await utils.aio.gracefully_cancel(input_t)
            await sent_stream.aclose()

    async def _open_stream(
        self, output_emitter: tts.AudioEmitter, request_id: str, *, attempt: int = 0
    ) -> _ActiveStream:
        try:
            (
                connection,
                self._acquire_time,
                self._connection_reused,
            ) = await self._tts._current_connection(timeout=self._conn_options.timeout)
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except aiohttp.ClientResponseError as e:
            raise APIStatusError(
                message=e.message, status_code=e.status, request_id=request_id, body=None
            ) from None
        except Exception as e:
            raise APIConnectionError() from e

        self._connection = connection
        self._stream_id = stream_id = utils.shortuuid()

        waiter: asyncio.Future[None] = asyncio.get_event_loop().create_future()
        baseline = output_emitter.pushed_duration()
        # The time offset, not the baseline: `pushed_duration` counts only the
        # frames the emitter has handed on, so audio still queued is missing from
        # it and a rotation would place this stream's first word before the
        # previous stream's last one ended. The baseline stays the emitter's own
        # number, because what it answers is whether the user has heard anything.
        connection.register_stream(
            stream_id,
            output_emitter,
            waiter,
            opts=self._opts,
            time_offset=max(baseline, self._timed_end),
        )
        return _ActiveStream(
            connection=connection,
            stream_id=stream_id,
            waiter=waiter,
            opened_at=time.monotonic(),
            baseline=baseline,
            attempt=attempt,
        )

    def _note_timed_end(self, timed_end: float) -> None:
        """Remember how far a released stream's words reached."""
        self._timed_end = max(self._timed_end, timed_end)

    async def _finalize_stream(
        self, active: _ActiveStream, output_emitter: tts.AudioEmitter, request_id: str
    ) -> None:
        """Send text_end and wait for termination, replaying the batch if it fails."""
        current: _ActiveStream | None = active
        while current is not None:
            current.connection.send_text(current.stream_id, "", text_end=True)
            current = await self._settle_stream(current, output_emitter, request_id)

    async def _settle_stream(
        self, active: _ActiveStream, output_emitter: tts.AudioEmitter, request_id: str
    ) -> _ActiveStream | None:
        """Wait for the stream's terminal event and interpret it.

        Returns None when the stream ended cleanly (everything sent was
        spoken), or a fresh stream with the batch replayed when it failed
        transiently.
        """
        failure: APIError | None = None
        interrupted = False
        try:
            await active.waiter
        except asyncio.CancelledError:
            interrupted = True
            raise
        except APIError as e:
            failure = e
        except Exception as e:
            raise APIConnectionError() from e
        finally:
            # release before any replay so only one stream is ever registered;
            # an interrupted stream flushes its held word, as `_run` would have
            self._note_timed_end(
                active.connection.unregister_stream(active.stream_id, flush=interrupted)
            )

        if failure is None:
            return None
        return await self._retry_stream(active, output_emitter, request_id, failure)

    async def _retry_stream(
        self,
        active: _ActiveStream,
        output_emitter: tts.AudioEmitter,
        request_id: str,
        exc: APIError,
    ) -> _ActiveStream:
        """Replay the failed stream's sentences on a fresh stream_id.

        The framework never retries once any audio reached the user, so a
        transient failure would otherwise mute the rest of the reply. Replaying
        is safe only while the failed stream itself produced no audio.
        """
        can_retry = (
            exc.retryable
            and output_emitter.pushed_duration() == active.baseline
            and active.attempt < self._conn_options.max_retry
            and not self._cancelled.is_set()
        )
        if not can_retry:
            raise exc

        retry_interval = self._conn_options._interval_for_retry(active.attempt)
        logger.warning(
            "Soniox TTS stream failed; retrying",
            extra={
                "stream_id": active.stream_id,
                "attempt": active.attempt + 1,
                "retry_interval_s": retry_interval,
            },
            exc_info=exc,
        )
        await asyncio.sleep(retry_interval)

        replacement = await self._open_stream(
            output_emitter, request_id, attempt=active.attempt + 1
        )
        for text in active.texts:
            replacement.texts.append(text)
            replacement.connection.send_text(replacement.stream_id, text, text_end=False)
        return replacement


@dataclass
class _TTSOptions:
    model: str
    language: str
    voice: str
    reduce_silence: bool
    audio_format: str
    sample_rate: int
    bitrate: int | None
    speed: float
    websocket_url: str
    api_key: str
    stream_idle_timeout: float
    word_timestamps: bool
    client_reference_id: str | None = None


@dataclass
class _StartConfig:
    stream_id: str
    opts: _TTSOptions


@dataclass
class _SendText:
    stream_id: str
    text: str
    text_end: bool


@dataclass
class _CancelStream:
    stream_id: str


_OutboundMsg = _StartConfig | _SendText | _CancelStream


def _push_timed_words(stream: _StreamData, timestamps: dict[str, Any]) -> None:
    """Assemble Soniox's timed characters into words and emit each finished one.

    Soniox times every character of the spoken text and never splits a character
    across frames, but a word can straddle two frames, so the last word of the
    buffer waits for the next one to start. The framework's own tokenizer decides
    where the words are, so punctuation is kept, every kind of whitespace is a
    boundary and a script written without spaces - CJK and Thai - is split per
    character. The words join back into exactly what was spoken, which is what
    both the transcript and Soniox agent text need.
    """
    characters: list[str] = timestamps.get("characters", [])
    starts: list[float] = timestamps.get("character_start_times_seconds", [])
    ends: list[float] = timestamps.get("character_end_times_seconds", [])

    if not len(characters) == len(starts) == len(ends):
        # The three arrays are documented as parallel and equal-length. Taking
        # the short one would truncate the word in progress and silently corrupt
        # it, so drop the frame instead.
        logger.warning(
            "Soniox TTS timestamps arrays disagree in length, dropping the frame",
            extra={"characters": len(characters), "starts": len(starts), "ends": len(ends)},
        )
        return

    stream.text += "".join(characters)
    stream.starts += starts
    stream.ends += ends
    _emit_timed_words(stream, flush=False)


def _emit_timed_words(stream: _StreamData, *, flush: bool) -> None:
    """Emit the buffered words, as `livekit-plugins-elevenlabs` maps its own.

    A word's text runs to where the next one starts, so the whitespace between
    them rides with the word before it and the words join back into exactly what
    was spoken. Its times are its own first and last character, so a pause
    between sentences belongs to neither word. Whether the last word is whole is
    unknowable until the next one starts, so it stays buffered until the audio
    ends.
    """
    words = tokenize.basic.split_words(stream.text, ignore_punctuation=False, split_character=True)
    if not words:
        return

    def push(text: str, first: int, last: int) -> None:
        # Character times restart with each Soniox stream, while the emitter's
        # segment runs across the rotations inside one reply.
        end = stream.time_offset + stream.ends[last]
        stream.emitter.push_timed_transcript(
            TimedString(text, start_time=stream.time_offset + stream.starts[first], end_time=end)
        )
        stream.timed_end = max(stream.timed_end, end)

    cursor = 0
    next_starts = [word_start for _, word_start, _ in words[1:]]
    for (_, word_start, word_end), next_start in zip(words[:-1], next_starts, strict=True):
        # From the cursor, not from the word: a rotated stream's text begins
        # with the separator the sentence tokenizer put there, and slicing from
        # the word would drop it, gluing the sentence onto the one before it.
        push(stream.text[cursor:next_start], word_start, word_end - 1)
        cursor = next_start

    if flush:
        # The word's own last character, not the buffer's: a separator trailing
        # the text would otherwise stretch the word's end past where it spoke.
        _, word_start, word_end = words[-1]
        push(stream.text[cursor:], word_start, word_end - 1)
        cursor = len(stream.text)

    stream.text = stream.text[cursor:]
    stream.starts = stream.starts[cursor:]
    stream.ends = stream.ends[cursor:]


def _flush_timed_word(stream: _StreamData) -> None:
    """Emit what is left in the buffer, now that nothing more will be timed."""
    if stream.text:
        _emit_timed_words(stream, flush=True)


@dataclass
class _StreamData:
    emitter: tts.AudioEmitter
    waiter: asyncio.Future[None]
    opts: _TTSOptions
    # Where this stream's character times sit on the emitter's timeline.
    time_offset: float = 0.0
    # The timed characters not yet emitted as words: the text and, per
    # character, when it starts and ends.
    text: str = ""
    starts: list[float] = field(default_factory=list)
    ends: list[float] = field(default_factory=list)
    # Where this stream's last emitted word ended, on the emitter's timeline.
    timed_end: float = 0.0
    audio_ended: bool = False
    # Client cancel and server abort produce identical `terminated` messages.
    # This flag is how recv loop tells them apart.
    cancel_sent: bool = False
    config_sent: bool = False


class _Connection:
    """Persistent Soniox TTS WebSocket connection with multi stream support.

    The connection is independent of any single ``SynthesizeStream``: cancelling
    a stream only sends ``{"cancel": true}`` for that ``stream_id`` — the
    WebSocket stays open and remains available for subsequent streams.
    """

    def __init__(self, opts: _TTSOptions, session: aiohttp.ClientSession) -> None:
        self._opts = opts
        self._session = session
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._streams: dict[str, _StreamData] = {}
        # The recv loop releases a stream on `terminated`, before the stream's
        # own task asks where its words reached, so the answer outlives the entry.
        self._released_timed_ends: dict[str, float] = {}
        self._input_queue = utils.aio.Chan[_OutboundMsg]()
        self._send_task: asyncio.Task[None] | None = None
        self._recv_task: asyncio.Task[None] | None = None
        self._keepalive_task: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._is_current = True
        self._closed = False
        self._error: BaseException | None = None

    @property
    def is_current(self) -> bool:
        return self._is_current

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def num_active_streams(self) -> int:
        return len(self._streams)

    def has_stream(self, stream_id: str) -> bool:
        return stream_id in self._streams

    def _schedule_close(self, name: str) -> None:
        """Close in the background, holding on to the task.

        The event loop only keeps a weak reference to a bare task, so a discarded
        one can be collected before it runs and the WebSocket would stay open.
        """
        if self._close_task is not None and not self._close_task.done():
            return
        self._close_task = asyncio.create_task(self.aclose(), name=name)

    def mark_non_current(self) -> None:
        """Flag this connection to be replaced; self-closes once idle."""
        self._is_current = False
        if not self._streams and not self._closed:
            self._schedule_close("soniox-tts-conn-drain-close")

    async def connect(self) -> None:
        """Open the WebSocket and start the send/recv/keepalive loops."""
        if self._ws is not None or self._closed:
            return

        try:
            self._ws = await self._session.ws_connect(
                self._opts.websocket_url,
                headers={"Authorization": f"Bearer {self._opts.api_key}"},
            )
        except Exception:
            self._closed = True
            self._is_current = False
            raise

        logger.debug("Soniox TTS WebSocket connection established")
        self._send_task = asyncio.create_task(self._send_loop(), name="soniox-tts-send")
        self._recv_task = asyncio.create_task(self._recv_loop(), name="soniox-tts-recv")
        self._keepalive_task = asyncio.create_task(
            self._keepalive_loop(), name="soniox-tts-keepalive"
        )

    def register_stream(
        self,
        stream_id: str,
        emitter: tts.AudioEmitter,
        waiter: asyncio.Future[None],
        *,
        opts: _TTSOptions,
        time_offset: float = 0.0,
    ) -> None:
        """Register a new stream and queue its config message.

        Args:
            stream_id: Soniox stream id to register.
            emitter: Audio emitter this stream feeds.
            waiter: Future resolved when the stream terminates.
            opts: Options the stream was opened with.
            time_offset: Seconds of audio the emitter's segment already holds,
                which is where this stream's own timestamps begin.
        """
        if self._closed or self._error is not None:
            if not waiter.done():
                waiter.set_exception(
                    self._error or APIConnectionError("Soniox TTS connection is closed")
                )
            return

        if stream_id in self._streams:
            raise ValueError(f"stream_id {stream_id} already registered")

        # Server starts a per-stream timeout on _StartConfig receipt; we queue it lazily in send_text.
        self._streams[stream_id] = _StreamData(
            emitter=emitter, waiter=waiter, opts=opts, time_offset=time_offset
        )

    def unregister_stream(self, stream_id: str, *, flush: bool = False) -> float:
        """Release the stream, and say where its words reached on the timeline.

        `flush` emits the word the stream was holding back, for a turn that ends
        without `audio_end` - an interruption - whose audio was pushed already.
        A stream being replayed is released without it, since its text is about
        to be spoken again.
        """
        stream = self._streams.pop(stream_id, None)
        # Only a normal end records one, so a failed stream reports 0.0.
        timed_end = self._released_timed_ends.pop(stream_id, 0.0)
        if stream is not None and flush:
            _flush_timed_word(stream)
            # Interrupted: these words were heard and are not spoken again.
            timed_end = stream.timed_end
        # If flagged non-current and idle, self-close.
        if not self._is_current and not self._streams and not self._closed:
            self._schedule_close("soniox-tts-conn-drain-close")
        return timed_end

    def send_text(self, stream_id: str, text: str, *, text_end: bool = False) -> None:
        if self._closed or stream_id not in self._streams:
            return

        stream = self._streams[stream_id]

        # Empty text would make the server hallucinate audio; handle the two cases locally.
        if not text:
            if not text_end:
                return
            if not stream.config_sent:
                # Server doesn't know about this stream; resolve locally.
                if not stream.waiter.done():
                    stream.waiter.set_result(None)
                self._streams.pop(stream_id, None)
                return

        if not stream.config_sent:
            stream.config_sent = True
            self._input_queue.send_nowait(_StartConfig(stream_id=stream_id, opts=stream.opts))
        self._input_queue.send_nowait(_SendText(stream_id=stream_id, text=text, text_end=text_end))

    def cancel_stream(self, stream_id: str) -> None:
        if self._closed:
            return
        stream = self._streams.get(stream_id)
        if stream is None:
            return
        if not stream.config_sent:
            # Server doesn't know about this stream; resolve locally.
            if not stream.waiter.done():
                stream.waiter.set_result(None)
            self._streams.pop(stream_id, None)
            return
        self._streams[stream_id].cancel_sent = True
        self._input_queue.send_nowait(_CancelStream(stream_id=stream_id))

    async def _send_loop(self) -> None:
        try:
            async for msg in self._input_queue:
                if self._ws is None or self._ws.closed:
                    break

                if isinstance(msg, _StartConfig):
                    config: dict[str, Any] = {
                        "model": msg.opts.model,
                        "language": msg.opts.language,
                        "voice": msg.opts.voice,
                        "audio_format": msg.opts.audio_format,
                        "sample_rate": msg.opts.sample_rate,
                        "speed": msg.opts.speed,
                        "stream_id": msg.stream_id,
                    }
                    if msg.opts.bitrate is not None:
                        config["bitrate"] = msg.opts.bitrate
                    if msg.opts.reduce_silence:
                        config["reduce_silence"] = True
                    if msg.opts.client_reference_id is not None:
                        config["client_reference_id"] = msg.opts.client_reference_id
                    if msg.opts.word_timestamps:
                        config["return_timestamps"] = True
                    await self._ws.send_str(json.dumps(config))
                elif isinstance(msg, _SendText):
                    payload: dict[str, Any] = {"stream_id": msg.stream_id}
                    if msg.text:
                        payload["text"] = msg.text
                    if msg.text_end:
                        payload["text_end"] = True
                    await self._ws.send_str(json.dumps(payload))
                elif isinstance(msg, _CancelStream):
                    await self._ws.send_str(
                        json.dumps({"stream_id": msg.stream_id, "cancel": True})
                    )
        except Exception as e:
            logger.warning("Soniox TTS send loop error", exc_info=e)
            self._fail_all(APIConnectionError("Soniox TTS send loop error"))
        finally:
            if not self._closed:
                self._schedule_close("soniox-tts-conn-fail-close")

    async def _recv_loop(self) -> None:
        try:
            while not self._closed and self._ws is not None and not self._ws.closed:
                msg = await self._ws.receive()

                if msg.type in (
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    self._fail_all(
                        APIStatusError(
                            "Soniox TTS WebSocket connection closed unexpectedly",
                            status_code=(self._ws.close_code if self._ws else -1) or -1,
                            body=f"{msg.data=} {msg.extra=}",
                        )
                    )
                    break

                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue

                resp = json.loads(msg.data)
                stream_id = resp.get("stream_id")

                if not stream_id:
                    # Connection-level message (only errors are expected here).
                    if resp.get("error_code"):
                        self._fail_all(
                            APIStatusError(
                                message=resp.get("error_message", "Unknown error"),
                                status_code=resp["error_code"],
                                request_id=resp.get("request_id"),
                                body=resp,
                            )
                        )
                        break
                    continue

                stream = self._streams.get(stream_id)
                if stream is None:
                    logger.debug(
                        "ignored a message for an unknown stream", extra={"stream_id": stream_id}
                    )
                    continue

                # Per-stream error.
                if resp.get("error_code"):
                    if not stream.waiter.done():
                        code: int = resp.get("error_code", 500)
                        # 408/429 are transient (timeout, rate limit); 5xx is
                        # server-side. Other 4xx (400/401/402) is config/auth
                        # and retrying won't help.
                        retryable = code in (408, 429) or code >= 500
                        stream.waiter.set_exception(
                            APIStatusError(
                                message=resp.get("error_message", "Unknown error"),
                                status_code=code,
                                body=f"stream_id={stream_id} {msg.data}",
                                retryable=retryable,
                            )
                        )
                    continue

                if timestamps := resp.get("timestamps"):
                    # Before the audio: the emitter attaches queued words to the
                    # next frame it sends, so pushing after would lag them by one.
                    _push_timed_words(stream, timestamps)

                if resp.get("audio_end"):
                    # Nothing more will be timed, so the word in progress is
                    # whole: flush it before this frame's audio, so it rides the
                    # audio it describes rather than a later frame.
                    _flush_timed_word(stream)
                    stream.audio_ended = True
                    # end_segment() is called from SynthesizeStream._run's finally
                    # block (covers cancel/error paths too).

                audio_b64 = resp.get("audio")
                if audio_b64:
                    stream.emitter.push(base64.b64decode(audio_b64))

                if resp.get("terminated"):
                    # Don't clobber an exception already raised on the error_code path.
                    if not stream.waiter.done():
                        # Server aborted on its own - no audio_end, no cancel from us.
                        server_error = not stream.audio_ended and not stream.cancel_sent
                        if server_error:
                            # Raise so the framework retries, otherwise the
                            # turn completes with no audio (silent muteness).
                            logger.warning(
                                "Soniox TTS stream terminated without audio_end",
                                extra={"stream_id": stream_id},
                            )
                            stream.waiter.set_exception(
                                APIStatusError(
                                    message=(
                                        "Soniox TTS stream terminated without producing audio"
                                    ),
                                    body=f"stream_id={stream_id}",
                                    retryable=True,
                                )
                            )
                        else:
                            # Normal end: audio_end seen, or our own cancel landed.
                            # The entry is about to go, so where its words reached
                            # has to outlive it: the stream's own task asks for it
                            # only after this, and a replayed stream must not count
                            # - its text is about to be spoken again.
                            self._released_timed_ends[stream_id] = stream.timed_end
                            stream.waiter.set_result(None)
                    self._streams.pop(stream_id, None)
        except Exception as e:
            logger.warning("Soniox TTS recv loop error", exc_info=e)
            self._fail_all(APIConnectionError("Soniox TTS recv loop error"))
        finally:
            if not self._closed:
                self._schedule_close("soniox-tts-conn-fail-close")

    async def _keepalive_loop(self) -> None:
        try:
            while not self._closed and self._ws is not None and not self._ws.closed:
                await asyncio.sleep(KEEPALIVE_INTERVAL)
                if self._ws is not None and not self._ws.closed:
                    await self._ws.send_str(KEEPALIVE_MESSAGE)
        except Exception as e:
            logger.warning("Soniox TTS keepalive error", exc_info=e)

    def _fail_all(self, err: BaseException) -> None:
        """Fail all registered streams and mark the connection non-current."""
        self._error = self._error or err
        for stream in list(self._streams.values()):
            if not stream.waiter.done():
                stream.waiter.set_exception(self._error)
        self._streams.clear()
        self._is_current = False

    async def aclose(self) -> None:
        """Close the connection, failing any remaining streams."""
        if self._closed:
            return
        self._closed = True
        self._is_current = False

        for stream in list(self._streams.values()):
            if not stream.waiter.done():
                stream.waiter.set_exception(APIConnectionError("Soniox TTS connection closed"))
        self._streams.clear()

        self._input_queue.close()

        if self._ws is not None and not self._ws.closed:
            try:
                await self._ws.close()
            except Exception as e:
                logger.debug("failed to close Soniox TTS WebSocket", exc_info=e)

        # Cancel all loops except the current task (avoid self-deadlock).
        current = asyncio.current_task()
        to_cancel = [
            t
            for t in (self._send_task, self._recv_task, self._keepalive_task)
            if t is not None and t is not current
        ]
        if to_cancel:
            await utils.aio.gracefully_cancel(*to_cancel)
