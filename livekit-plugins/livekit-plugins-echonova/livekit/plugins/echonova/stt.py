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

"""EchoNova speech-to-text.

Streaming uses ``WS /v1/speech-to-text/stream``. Wire contract:

    client -> server   upgrade: ?sample_rate=&language=&encoding=pcm_s16le, bearer auth
    server -> client   {"type": "session.started", "sessionId", "maxSessionSeconds", ...}
    client -> server   {"type": "terminology", "terminology": {...} | null}   (any time)
    client -> server   binary frames: 16-bit PCM, mono, about 100 ms each
    client -> server   {"type": "end_segment"}   transcribe the open segment
    server -> client   {"type": "transcript", "segmentId", "text", "durationSeconds", ...}
    client -> server   {"type": "stop"}          end of input
    server -> client   the last transcripts, then {"type": "session.ended"}, then close

There are no interim results and no server-side voice activity detection: a segment
ends on ``end_segment``, after 15 s of audio, or on ``stop``. The framework flushes
the stream when VAD or the turn detector ends the user's turn, and each flush sends
``end_segment``. Single-shot recognition uses ``POST /v1/speech-to-text/sync``.

See https://echonova.ai/docs/reference/stt-stream.
"""

from __future__ import annotations

import asyncio
import json
import time
import weakref
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import aiohttp

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    stt,
    utils,
)
from livekit.agents.language import LanguageCode
from livekit.agents.telemetry.trace_types import ATTR_LK_ERROR
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import AudioBuffer, is_given
from livekit.agents.utils.aio.websocket import WebSocketCloseError

from . import _utils
from .log import logger
from .models import (
    DEFAULT_STT_SAMPLE_RATE,
    MAX_KEYWORD_CHARACTERS,
    MAX_STT_SAMPLE_RATE,
    MIN_STT_SAMPLE_RATE,
    STT_MODEL,
    Keyword,
    STTLanguages,
)

STREAM_PATH = "/v1/speech-to-text/stream"
SYNC_PATH = "/v1/speech-to-text/sync"

# Write a ping when nothing else was written for this long; the server closes a
# session after 120 s without any frame.
_KEEPALIVE_INTERVAL = 30.0
# Sessions last at most `maxSessionSeconds` (25 minutes). Rotate at the first segment
# boundary inside this window before the limit, and unconditionally this close to it.
_ROTATE_AT_BOUNDARY_BEFORE = 120.0
_ROTATE_NOW_BEFORE = 15.0
# A session the server ends this quickly is not an idle timeout: stop reconnecting.
_QUICK_CLOSE_S = 2.0
_MAX_QUICK_CLOSES = 3
# Audio is held until its transcript arrives, to resend it when the server ends a
# session early. The server transcribes a segment after 15 s at most.
_MAX_HELD_AUDIO_S = 30.0
# Transcript durations are rounded, so a segment counts as transcribed within this.
_DURATION_TOLERANCE_S = 0.01

_END_SEGMENT = json.dumps({"type": "end_segment"})
_STOP = json.dumps({"type": "stop"})
_PING = json.dumps({"type": "ping"})

_SessionEnd = Literal["done", "rotate", "server"]


class _SessionBoundary(stt.RecognizeStream._FlushSentinel):
    """Queued with the input where a language change takes effect: audio before it
    goes to the current session, audio after it to a session in the new language."""

    def __init__(self, language: str) -> None:
        self.language = language


_FAILED_SESSION_REASONS = frozenset(("insufficient_balance", "spending_limit", "upstream_error"))


@dataclass
class _STTOptions:
    language: STTLanguages | str
    sample_rate: int
    keywords: list[Keyword] | None
    numbers_as_digits: bool


class STT(stt.STT):
    """EchoNova speech-to-text, for Modern Standard Arabic, Arabic dialects and English.

    Streaming recognition returns one final transcript per segment, with no interim
    results. EchoNova has no server-side voice activity detection, so pair the STT
    with a VAD (and optionally a turn detector) in ``AgentSession``: when they end the
    user's turn, the framework flushes the stream, which asks EchoNova to transcribe
    the segment right away.

    Args:
        language: ``"auto"`` (default) detects Arabic or English and handles
            code-switching; ``"ar"`` or ``"en"`` fix the language.
        sample_rate: Sample rate of the audio sent to EchoNova, 8000-48000 Hz. Input
            audio is resampled to it. Defaults to 16000.
        keywords: Custom terminology: terms (or
            :class:`~livekit.plugins.echonova.TerminologyKeyword` entries with
            variants and context) to correct in transcripts. At most 500.
        numbers_as_digits: Write numbers as digits. Applies to :meth:`recognize`
            only; the stream does not take the option. Defaults to True.
        api_key: EchoNova API key. Defaults to the ``ECHONOVA_API_KEY`` environment
            variable.
        base_url: API base URL. Defaults to ``ECHONOVA_BASE_URL`` or
            ``https://api.echonova.ai``.
        http_session: Optional shared ``aiohttp.ClientSession``.

    Raises:
        ValueError: If no API key is available, or an option is out of range.
    """

    def __init__(
        self,
        *,
        language: STTLanguages | str = "auto",
        sample_rate: int = DEFAULT_STT_SAMPLE_RATE,
        keywords: Sequence[Keyword] | None = None,
        numbers_as_digits: bool = True,
        api_key: str | None = None,
        base_url: str | None = None,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=False,
                aligned_transcript=False,
                offline_recognize=True,
                keyterms=True,
                # each flush sends `end_segment`, which transcribes the open segment now
                manual_flush=True,
            )
        )
        if not MIN_STT_SAMPLE_RATE <= sample_rate <= MAX_STT_SAMPLE_RATE:
            raise ValueError(
                f"sample_rate must be between {MIN_STT_SAMPLE_RATE} and {MAX_STT_SAMPLE_RATE}"
            )
        self._api_key = _utils.resolve_api_key(api_key)
        self._base_url = _utils.resolve_base_url(base_url)
        keyword_list = _keyword_list(keywords)
        _utils.terminology_payload(keyword_list)
        self._opts = _STTOptions(
            language=_wire_language(language),
            sample_rate=sample_rate,
            keywords=keyword_list,
            numbers_as_digits=numbers_as_digits,
        )
        self._session = http_session
        self._session_keyterms: list[str] = []
        self._streams = weakref.WeakSet[SpeechStream]()

    @property
    def model(self) -> str:
        """The model name, ``"sada-asr"``."""
        return STT_MODEL

    @property
    def provider(self) -> str:
        """The provider name, ``"EchoNova"``."""
        return "EchoNova"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    def _terminology(self) -> dict[str, Any] | None:
        """The terminology to send: user keywords merged with the session's keyterms."""
        return _utils.terminology_payload(
            _utils.merge_keywords(self._opts.keywords, self._session_keyterms)
        )

    def update_options(
        self,
        *,
        language: NotGivenOr[STTLanguages | str] = NOT_GIVEN,
        keywords: NotGivenOr[Sequence[Keyword] | None] = NOT_GIVEN,
    ) -> None:
        """Update recognition options, for new and active streams.

        Keywords apply to the next segment of each active stream without reconnecting.
        A new language starts a new EchoNova session: the open segment is transcribed
        first, so no audio is lost.

        Args:
            language: ``"auto"``, ``"ar"`` or ``"en"``.
            keywords: The new terminology list, replacing the previous one. ``None``
                or ``[]`` clears it.

        Raises:
            ValueError: If the keywords break a documented limit. Nothing changes then.
        """
        terminology: NotGivenOr[dict[str, Any] | None] = NOT_GIVEN
        if is_given(keywords):
            keyword_list = _keyword_list(keywords)
            # validate the user's list, which merging would truncate, then the merged
            # list, before changing anything
            _utils.terminology_payload(keyword_list)
            terminology = _utils.terminology_payload(
                _utils.merge_keywords(keyword_list, self._session_keyterms)
            )
            self._opts.keywords = keyword_list
        if is_given(language):
            language = _wire_language(language)
            self._opts.language = language

        for stream in self._streams:
            stream._apply_options(
                language=language,
                terminology=terminology,
            )

    def _update_session_keyterms(self, keyterms: list[str]) -> None:
        # Framework-managed terms (session config, auto-detected entities), applied
        # alongside the user's keywords. Terms the API would reject are dropped.
        session_terms = [
            term
            for term in keyterms
            if isinstance(term, str) and term.strip() and len(term) <= MAX_KEYWORD_CHARACTERS
        ]
        try:
            terminology = _utils.terminology_payload(
                _utils.merge_keywords(self._opts.keywords, session_terms)
            )
        except ValueError as e:
            logger.warning("ignoring session keyterms update", extra={ATTR_LK_ERROR: str(e)})
            return
        self._session_keyterms = session_terms
        for stream in self._streams:
            stream._apply_options(terminology=terminology)

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.SpeechEvent:
        lang = _wire_language(language) if is_given(language) else self._opts.language
        frame = utils.audio.downmix_to_mono(rtc.combine_audio_frames(buffer))
        form = aiohttp.FormData()
        form.add_field("file", frame.to_wav_bytes(), filename="audio.wav", content_type="audio/wav")
        form.add_field("language", str(lang))
        form.add_field("numbers_as_digits", "true" if self._opts.numbers_as_digits else "false")
        terminology = self._terminology()
        if terminology is not None:
            form.add_field("terminology", json.dumps(terminology, ensure_ascii=False))

        try:
            async with self._ensure_session().post(
                _utils.http_url(self._base_url, SYNC_PATH),
                data=form,
                headers=_utils.auth_headers(self._api_key),
                timeout=aiohttp.ClientTimeout(
                    total=conn_options.timeout, sock_connect=conn_options.timeout
                ),
            ) as resp:
                body = await resp.text()
                if resp.status == 202:
                    raise APIStatusError(
                        "EchoNova STT did not finish transcribing within the request; "
                        "recognize() is meant for short clips",
                        status_code=202,
                        retryable=False,
                    )
                if resp.status >= 300:
                    raise _utils.error_from_response("STT", resp.status, body)
                try:
                    payload = json.loads(body)
                except ValueError:
                    raise APIError("EchoNova STT returned invalid JSON", retryable=False) from None
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except APIError:
            raise
        except Exception as e:
            # Keep only the exception type: a transport error can carry the request URL.
            raise APIConnectionError(type(e).__name__) from None

        data = _utils.unwrap_envelope(payload)
        text = _corrected_text(data, str(data.get("transcription") or ""))
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id=str(data.get("jobId") or utils.shortuuid("echonova-")),
            alternatives=[
                stt.SpeechData(
                    language=_language_code(data.get("language"), lang),
                    text=text,
                    start_time=0.0,
                    end_time=_as_float(data.get("durationSeconds")) or frame.duration,
                    confidence=1.0,
                )
            ],
        )

    async def aclose(self) -> None:
        """Close the STT and every stream it opened."""
        streams = list(self._streams)
        self._streams.clear()
        await asyncio.gather(*(stream.aclose() for stream in streams), return_exceptions=True)

    def stream(
        self,
        *,
        language: NotGivenOr[STTLanguages | str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        """Open a streaming recognition session.

        Args:
            language: Override the STT's language for this stream.
            conn_options: Connection and retry options.
        """
        opts = replace(self._opts)
        if is_given(language):
            opts.language = _wire_language(language)
        stream = SpeechStream(stt=self, opts=opts, conn_options=conn_options)
        self._streams.add(stream)
        return stream


class SpeechStream(stt.SpeechStream):
    """A streaming EchoNova recognition session.

    Audio is sent in frames of about 100 ms. Each flush ends the open segment, and
    each segment produces one final transcript (empty when there was no speech).
    """

    def __init__(self, *, stt: STT, opts: _STTOptions, conn_options: APIConnectOptions) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=opts.sample_rate)
        self._stt: STT = stt
        self._opts = opts
        self._terminology = stt._terminology()
        self._send_lock = asyncio.Lock()
        # The language at the input's read position; queued changes move it.
        self._language = opts.language
        # Time on the caller's timeline of the stream's first audio. Transcripts are
        # placed by the position of their audio in the stream, which a session that
        # starts by resending held audio does not change.
        self._clock_offset: float | None = None
        self._control_queue: asyncio.Queue[str] = asyncio.Queue()
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        # A new session is wanted: now (new language, session limit), or at the next
        # segment boundary (session limit approaching).
        self._rotate_now = asyncio.Event()
        self._rotate_at_boundary = False
        # Audio is sent in frames of about 100 ms; a partial frame waits here, also
        # across sessions.
        self._audio_bstream = utils.audio.AudioByteStream(
            sample_rate=opts.sample_rate,
            num_channels=1,
            samples_per_channel=opts.sample_rate // 10,
        )
        # Audio sent but not transcribed yet: a session the server ends early gets it
        # again on the next session. Positions are byte offsets in all the audio this
        # stream sent, so dropping old audio never shifts them.
        self._held_audio = bytearray()
        self._held_from = 0  # position of the first held byte
        self._transcribed_to = 0  # transcripts cover the audio before this position
        self._held_segment_ends: deque[int] = deque()  # ends not transcribed yet
        self._session_start = 0  # position of this session's first byte
        self._reset_session_state()

    def _reset_session_state(self) -> None:
        self._session_id = ""
        self._session_language = self._language
        self._max_session_seconds = 0.0
        self._last_error_code: str | None = None
        self._session_end: _SessionEnd = "server"
        self._rotating = False
        self._segment_audio = False  # audio was sent since the last end_segment
        self._made_progress = False  # a transcript arrived on this session
        self._last_write = 0.0
        # Seconds of audio sent and reported as usage on this session. The provider
        # counts segment time from the session's first frame.
        self._audio_sent = 0.0
        self._audio_reported = 0.0
        self._segment_floor = 0.0

    def _apply_options(
        self,
        *,
        language: NotGivenOr[STTLanguages | str] = NOT_GIVEN,
        terminology: NotGivenOr[dict[str, Any] | None] = NOT_GIVEN,
    ) -> None:
        if is_given(terminology):
            self._terminology = terminology
            if self._ws is not None:
                self._control_queue.put_nowait(
                    json.dumps(
                        {"type": "terminology", "terminology": terminology}, ensure_ascii=False
                    )
                )
        if is_given(language) and language != self._opts.language:
            self._opts.language = language
            if not self._input_ch.closed:
                # audio still held by the resampler was spoken before the change
                if self._resampler:
                    for frame in self._resampler.flush():
                        self._input_ch.send_nowait(frame)
                # in order with the audio, so no frame lands in the wrong session
                self._input_ch.send_nowait(_SessionBoundary(language))

    async def _run(self) -> None:
        quick_closes = 0
        while True:
            started = time.monotonic()
            end = await self._run_session()
            if end == "done":
                return
            if end == "server":
                # The server ended the session (restart, idle timeout, length limit)
                # while input is still open. Audio pushed meanwhile waits in the input.
                if time.monotonic() - started < _QUICK_CLOSE_S and not self._made_progress:
                    quick_closes += 1
                    if quick_closes >= _MAX_QUICK_CLOSES:
                        raise APIConnectionError(
                            "EchoNova STT session keeps closing right after it opens"
                        )
                    await asyncio.sleep(self._conn_options.retry_interval)
                else:
                    quick_closes = 0
                logger.debug("EchoNova STT session ended by the server, reconnecting")
            else:
                quick_closes = 0
                logger.debug("EchoNova STT starting a new session")

    async def _run_session(self) -> _SessionEnd:
        """Run one EchoNova session; return why it ended."""
        self._reset_session_state()
        # the new session is built from the current options
        self._rotate_now.clear()
        self._rotate_at_boundary = False
        ws = await self._connect_ws()
        try:
            monitor = utils.aio.WebSocketMonitor(
                ws, liveness_timeout=self._conn_options.liveness_timeout
            )
            await asyncio.wait_for(
                self._await_session_started(ws, monitor), self._conn_options.timeout
            )
            # the session starts with the latest terminology; queued updates are stale
            while not self._control_queue.empty():
                self._control_queue.get_nowait()
            if self._terminology is not None:
                await self._send_text(
                    ws,
                    json.dumps(
                        {"type": "terminology", "terminology": self._terminology},
                        ensure_ascii=False,
                    ),
                )
            self._ws = ws

            drain_started = asyncio.Event()
            reconnect = asyncio.Event()
            await self._run_connection_tasks(
                asyncio.create_task(self._send_task(ws, drain_started)),
                asyncio.create_task(self._recv_task(ws, monitor, drain_started, reconnect)),
                reconnect=reconnect,
                background=[
                    asyncio.create_task(self._control_task(ws, drain_started)),
                    asyncio.create_task(self._rotation_timer()),
                ],
                drain_started=drain_started,
            )
            return self._session_end
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except aiohttp.ClientError as e:
            # Keep only the exception type: a transport error can carry the request URL.
            raise APIConnectionError(type(e).__name__) from None
        finally:
            self._ws = None
            self._report_usage()
            await ws.close()

    async def _connect_ws(self) -> aiohttp.ClientWebSocketResponse:
        params = {
            "sample_rate": str(self._opts.sample_rate),
            "language": str(self._session_language),
            "encoding": "pcm_s16le",
        }
        t0 = time.perf_counter()
        try:
            ws = await asyncio.wait_for(
                self._stt._ensure_session().ws_connect(
                    _utils.ws_url(self._stt._base_url, STREAM_PATH),
                    params=params,
                    # In a header, not the query string, so the key stays out of
                    # exception messages, tracing and access logs.
                    headers=_utils.auth_headers(self._stt._api_key),
                    # The monitor answers pings and probes an idle socket.
                    autoping=False,
                ),
                self._conn_options.timeout,
            )
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except aiohttp.WSServerHandshakeError as e:
            raise _utils.handshake_error("STT", e.status) from None
        except Exception as e:
            raise APIConnectionError(type(e).__name__) from None
        self._report_connection_acquired(time.perf_counter() - t0, False)
        return ws

    async def _receive(self, monitor: utils.aio.WebSocketMonitor) -> aiohttp.WSMessage:
        try:
            return await monitor.receive()
        except WebSocketCloseError as e:
            if e.close_code in (_utils.CLOSE_POLICY_VIOLATION, _utils.CLOSE_TOO_BIG):
                raise _utils.close_error("STT", e.close_code, self._last_error_code) from None
            # 1011 (upstream error) and other failures retry after a short wait
            raise

    async def _await_session_started(
        self, ws: aiohttp.ClientWebSocketResponse, monitor: utils.aio.WebSocketMonitor
    ) -> None:
        while True:
            msg = await self._receive(monitor)
            if msg.type in (
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.CLOSING,
            ):
                raise _utils.close_error("STT", _close_code(msg, ws), self._last_error_code)
            data = _parse_json(msg)
            if data is None:
                continue
            kind = data.get("type")
            if kind == "error":
                self._note_error(data)
            elif kind == "session.started":
                self._session_id = str(data.get("sessionId") or "")
                self._max_session_seconds = _as_float(data.get("maxSessionSeconds"))
                server_rate = data.get("sampleRate")
                if isinstance(server_rate, int) and server_rate != self._opts.sample_rate:
                    logger.warning(
                        "EchoNova STT session uses a different sample rate",
                        extra={"requested": self._opts.sample_rate, "session": server_rate},
                    )
                return

    async def _send_text(self, ws: aiohttp.ClientWebSocketResponse, data: str) -> None:
        async with self._send_lock:
            await ws.send_str(data)
            self._last_write = time.monotonic()

    async def _write(self, ws: aiohttp.ClientWebSocketResponse, data: str | bytes) -> None:
        """Write a frame; on a closed socket, wait for the receiver to report why."""
        try:
            if isinstance(data, bytes):
                async with self._send_lock:
                    await ws.send_bytes(data)
                    self._last_write = time.monotonic()
            else:
                await self._send_text(ws, data)
        except (aiohttp.ClientError, ConnectionError) as e:
            if ws.closed or ws.close_code is not None:
                # the server closed the session; its close code says why
                await asyncio.Event().wait()
            raise APIConnectionError("EchoNova STT connection lost") from e

    async def _send_task(
        self, ws: aiohttp.ClientWebSocketResponse, drain_started: asyncio.Event
    ) -> None:
        async def send_audio(frames: list[rtc.AudioFrame]) -> None:
            for frame in frames:
                audio = frame.data.tobytes()
                if audio:
                    self._hold(audio)
                    await self._send_audio(ws, audio)

        self._session_start = self._held_from
        await self._resend_held_audio(ws)

        async for data in self._input_ch:
            at_boundary = False
            if isinstance(data, _SessionBoundary):
                self._language = data.language
                if self._language != self._session_language:
                    self._rotate_now.set()
            elif isinstance(data, rtc.AudioFrame):
                if self._clock_offset is None:
                    # reading the first frame anchors the offset on its capture time
                    self._clock_offset = self.start_time_offset
                await send_audio(self._audio_bstream.write(data.data.tobytes()))
            else:
                await self._end_segment(ws, self._audio_bstream.flush())
                at_boundary = True

            if self._rotate_now.is_set() or (at_boundary and self._rotate_at_boundary):
                # `stop` transcribes the remaining audio; the receiver drains to
                # `session.ended` and the next session takes the queued input.
                await send_audio(self._audio_bstream.flush())
                self._rotating = True
                drain_started.set()
                await self._write(ws, _STOP)
                return

        await send_audio(self._audio_bstream.flush())
        drain_started.set()
        await self._write(ws, _STOP)

    async def _send_audio(self, ws: aiohttp.ClientWebSocketResponse, audio: bytes) -> None:
        self._audio_sent += len(audio) / (2 * self._opts.sample_rate)
        self._segment_audio = True
        await self._write(ws, audio)

    async def _end_segment(
        self, ws: aiohttp.ClientWebSocketResponse, frames: list[rtc.AudioFrame]
    ) -> None:
        """Send the segment's last audio and end it, when it has any audio.

        Both are held before anything is written, so a session lost meanwhile ends
        the segment on the next one instead of merging it with the next turn.
        """
        audio = [data for data in (frame.data.tobytes() for frame in frames) if data]
        for data in audio:
            self._hold(data)
        if not (self._segment_audio or audio):
            return
        end = self._held_from + len(self._held_audio)
        if end > self._transcribed_to:
            self._held_segment_ends.append(end)
        for data in audio:
            await self._send_audio(ws, data)
        self._segment_audio = False
        await self._write(ws, _END_SEGMENT)

    def _hold(self, audio: bytes) -> None:
        """Keep sent audio until its transcript arrives, within a bounded window."""
        self._held_audio += audio
        excess = len(self._held_audio) - int(_MAX_HELD_AUDIO_S * self._opts.sample_rate) * 2
        if excess > 0:
            self._release_held_audio(self._held_from + excess)

    def _release_held_audio(self, position: int) -> None:
        """Drop the held audio before ``position``."""
        position = min(position, self._held_from + len(self._held_audio))
        if position > self._held_from:
            del self._held_audio[: position - self._held_from]
            self._held_from = position

    def _on_segment_transcribed(self, duration: float) -> None:
        """Mark the audio a transcript covered, the oldest first, and release it."""
        ends = self._held_segment_ends
        position: int | None = None
        if duration > 0:
            position = self._transcribed_to + round(duration * self._opts.sample_rate) * 2
        tolerance = round(_DURATION_TOLERANCE_S * self._opts.sample_rate) * 2
        if ends and (position is None or position >= ends[0] - tolerance):
            # the segment we ended (a longer segment is cut by the server at 15 s)
            position = ends.popleft()
        elif position is None:
            return
        held_end = self._held_from + len(self._held_audio)
        self._transcribed_to = min(max(self._transcribed_to, position), held_end)
        while ends and ends[0] <= self._transcribed_to:
            ends.popleft()
        self._release_held_audio(self._transcribed_to)
        if not ends and self._transcribed_to == held_end:
            # The server ended the segment itself, at 15 s: a flush now has nothing
            # to end, and EchoNova would not answer an empty end_segment.
            self._segment_audio = False

    def _release_all_held_audio(self) -> None:
        self._transcribed_to = self._held_from + len(self._held_audio)
        self._held_segment_ends.clear()
        self._release_held_audio(self._transcribed_to)

    async def _resend_held_audio(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        """Send the audio the previous session took but never transcribed again.

        A server restart (1001) or an idle close (4008) ends a session without
        transcribing what it received, which can be the user's whole turn so far.
        """
        if not self._held_audio:
            return
        # Audio dropped from the window before its transcript is lost; this session's
        # segments start at the first held byte.
        self._transcribed_to = max(self._transcribed_to, self._held_from)
        while self._held_segment_ends and self._held_segment_ends[0] <= self._transcribed_to:
            self._held_segment_ends.popleft()
        audio = bytes(self._held_audio)
        ends = [end - self._held_from for end in self._held_segment_ends]
        chunk = self._opts.sample_rate // 10 * 2
        start = 0
        for end in [*ends, len(audio)]:
            for i in range(start, end, chunk):
                await self._send_audio(ws, audio[i : min(i + chunk, end)])
            if end in ends and self._segment_audio:
                # the end is held already
                self._segment_audio = False
                await self._write(ws, _END_SEGMENT)
            start = end

    async def _control_task(
        self, ws: aiohttp.ClientWebSocketResponse, drain_started: asyncio.Event
    ) -> None:
        """Send terminology updates, and a ping whenever the socket was quiet."""
        while not drain_started.is_set():
            wait = max(0.0, self._last_write + _KEEPALIVE_INTERVAL - time.monotonic())
            try:
                msg = await asyncio.wait_for(self._control_queue.get(), timeout=wait)
            except asyncio.TimeoutError:
                msg = _PING
            if drain_started.is_set():
                return
            await self._write(ws, msg)

    async def _rotation_timer(self) -> None:
        """Start a new session before the server's session length limit."""
        if self._max_session_seconds <= 0:
            return
        at_boundary = max(0.0, self._max_session_seconds - _ROTATE_AT_BOUNDARY_BEFORE)
        now = max(at_boundary, self._max_session_seconds - _ROTATE_NOW_BEFORE)
        await asyncio.sleep(at_boundary)
        self._rotate_at_boundary = True
        await asyncio.sleep(now - at_boundary)
        self._rotate_now.set()

    async def _recv_task(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        monitor: utils.aio.WebSocketMonitor,
        drain_started: asyncio.Event,
        reconnect: asyncio.Event,
    ) -> None:
        while True:
            msg = await self._receive(monitor)

            if msg.type in (
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.CLOSING,
            ):
                code = _close_code(msg, ws)
                if code in (_utils.CLOSE_GOING_AWAY, _utils.CLOSE_SESSION_EXPIRED) and (
                    self._rotating or not drain_started.is_set()
                ):
                    self._end_session("rotate" if self._rotating else "server", reconnect)
                    return
                # Only `session.ended` completes the input: a close before it may have
                # lost the last transcripts.
                raise _utils.close_error("STT", code, self._last_error_code)

            data = _parse_json(msg)
            if data is None:
                continue
            kind = data.get("type")
            if kind == "transcript":
                self._on_transcript(data)
            elif kind == "session.ended":
                if data.get("reason") in _FAILED_SESSION_REASONS:
                    # a billing or upstream failure; the close code that follows says which
                    continue
                if self._rotating or drain_started.is_set():
                    # `stop` was answered: every segment was transcribed
                    self._release_all_held_audio()
                if self._rotating:
                    self._end_session("rotate", reconnect)
                elif drain_started.is_set():
                    self._session_end = "done"
                else:
                    # idle timeout or session length limit while input is still open
                    self._end_session("server", reconnect)
                return
            elif kind == "error":
                self._note_error(data)
            elif kind == "terminology.set":
                logger.debug("EchoNova STT terminology updated")

    def _end_session(self, end: _SessionEnd, reconnect: asyncio.Event) -> None:
        self._session_end = end
        reconnect.set()

    def _note_error(self, data: dict[str, Any]) -> None:
        code = data.get("code")
        code = code if isinstance(code, str) else None
        if code == "validation_failed":
            # a rejected terminology list; the session keeps the previous terms
            logger.warning("EchoNova STT rejected the terminology list")
            return
        # The message may echo customer content, so only the code is kept. The server
        # closes the session next, and the close code decides the error.
        self._last_error_code = code
        logger.debug("EchoNova STT error", extra={"code": code})

    def _on_transcript(self, data: dict[str, Any]) -> None:
        self._mark_provider_progress()
        self._made_progress = True
        duration = _as_float(data.get("durationSeconds"))
        self._on_segment_transcribed(duration)
        clock = self.start_time_offset if self._clock_offset is None else self._clock_offset
        offset = clock + self._session_start / (2 * self._opts.sample_rate)
        start = self._segment_floor
        end = min(start + duration, self._audio_sent) if duration > 0 else self._audio_sent
        self._segment_floor = max(end, start)
        segment_id = data.get("segmentId")
        request_id = f"{self._session_id}-{segment_id}" if segment_id is not None else ""
        text = _corrected_text(data, str(data.get("text") or ""))
        # An empty transcript is still delivered: it answers the flush that asked for it.
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                request_id=request_id,
                alternatives=[
                    stt.SpeechData(
                        language=_language_code(data.get("language"), self._session_language),
                        text=text,
                        start_time=offset + start,
                        end_time=offset + self._segment_floor,
                        confidence=1.0,
                    )
                ],
            )
        )
        self._report_usage(request_id)

    def _report_usage(self, request_id: str = "") -> None:
        duration = self._audio_sent - self._audio_reported
        if duration <= 0:
            return
        self._audio_reported = self._audio_sent
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=stt.SpeechEventType.RECOGNITION_USAGE,
                request_id=request_id,
                recognition_usage=stt.RecognitionUsage(audio_duration=duration),
            )
        )


def _keyword_list(keywords: Sequence[Keyword] | None) -> list[Keyword] | None:
    if keywords is None:
        return None
    if isinstance(keywords, (str, dict)):
        raise ValueError("keywords must be a list of terms, not a single term")
    return list(keywords)


def _wire_language(language: str) -> str:
    """The language as EchoNova takes it (``auto``, ``ar`` or ``en``), from any form
    LiveKit understands, such as ``"ar-EG"`` or ``"arabic"``."""
    return LanguageCode(language).language


def _corrected_text(data: dict[str, Any], text: str) -> str:
    """The transcript with custom terminology applied, when the server corrected it."""
    terminology = data.get("terminology")
    if isinstance(terminology, dict):
        corrected = terminology.get("corrected")
        if isinstance(corrected, str):
            return corrected.strip()
    return text.strip()


def _language_code(reported: object, requested: str) -> LanguageCode:
    if isinstance(reported, str) and reported and reported != "auto":
        return LanguageCode(reported)
    return LanguageCode(requested if requested != "auto" else "multi")


def _as_float(value: object) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return 0.0


def _close_code(msg: aiohttp.WSMessage, ws: aiohttp.ClientWebSocketResponse) -> int | None:
    return msg.data if isinstance(msg.data, int) else ws.close_code


def _parse_json(msg: aiohttp.WSMessage) -> dict[str, Any] | None:
    if msg.type != aiohttp.WSMsgType.TEXT:
        return None
    try:
        data = json.loads(msg.data)
    except ValueError:
        logger.debug("ignoring a non-JSON frame from EchoNova STT")
        return None
    return data if isinstance(data, dict) else None
