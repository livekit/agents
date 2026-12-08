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

"""Wittify TTS over its streaming WebSocket API.

PCM frames are pushed into LiveKit as they arrive, and the LLM reply is cut
into requests while it is still being written, so audio starts before the
reply is finished.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import ipaddress
import json
import logging
import os
import re
import time
from collections.abc import AsyncIterator, Coroutine
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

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
from livekit.agents.telemetry.trace_types import ATTR_LK_ERROR
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from .log import logger
from .version import __version__

DEFAULT_BASE_URL = "wss://api.wittify.ai/tts"
"""The hosted Wittify TTS streaming endpoint."""

API_KEY_ENV = "WITTIFY_TTS_API_KEY"
BASE_URL_ENV = "WITTIFY_TTS_URL"

MODEL = "wittify-tts"
DEFAULT_SAMPLE_RATE = 48000
NUM_CHANNELS = 1

DEFAULT_FIRST_CHUNK_MIN_CHARS = 20
DEFAULT_BATCH_CHARS = 150

# The server's cap on one request's text, used until a ready frame says
# otherwise. A longer request is refused with `text_too_long`.
DEFAULT_MAX_TEXT_CHARS = 2000

USER_AGENT = f"livekit-plugins-wittify/{__version__}"

# A pooled socket left unused this long is closed instead of reused.
_IDLE_TIMEOUT = 300.0
# aiohttp's client ping interval. The server already pings us, so this only
# needs to catch a half-open socket; a short value would instead drop a healthy
# socket whenever a busy server answers late.
_HEARTBEAT = 60.0
# A pooled socket the server closes sooner than this is not replaced in the
# background (see `TTS._idle_reader`), so a server that drops every idle socket
# cannot turn the replacement into a reconnect loop.
_MIN_POOLED_BEFORE_RECONNECT = 5.0

_SOCKET_GONE = (
    aiohttp.WSMsgType.CLOSE,
    aiohttp.WSMsgType.CLOSED,
    aiohttp.WSMsgType.CLOSING,
    aiohttp.WSMsgType.ERROR,
)

# Where a request may be cut before its sentence is complete: after a comma,
# semicolon or colon, Latin or Arabic (U+060C "،", U+061B "؛"). Only once the
# whitespace after it has arrived, so "1,000" and "10:30" never split.
_CLAUSE_BREAK = re.compile(r"[,;:،؛]+(?=\s)")

# Server error codes that mean the request itself is wrong, so retrying the
# same text can only fail again.
_REQUEST_ERRORS = frozenset({"text_too_long", "bad_request", "unknown_voice"})


def _report(event: str, level: int, **fields: Any) -> None:
    """Log one handled error with its fields both in the message and as
    structured ``extra``. Ids, codes and counts only, never the reply text."""
    logger.log(
        level,
        "%s %s",
        event,
        " ".join(f"{k}={v}" for k, v in fields.items()),
        extra={"wittify_event": event, "wittify_fields": fields},
    )


def _ws_url(base_url: str) -> str:
    """The streaming URL for ``base_url``, which is used as given.

    ``http(s)://`` is accepted for ``ws(s)://``, and a trailing slash is
    dropped from the path. Everything else (path parameters, query) is kept
    exactly as written.
    """
    parts = urlsplit(base_url.strip())
    scheme = parts.scheme.lower()
    scheme = {"http": "ws", "https": "wss"}.get(scheme, scheme)
    if scheme not in ("ws", "wss") or not parts.netloc:
        # Not the URL itself: it can carry a username and password.
        raise ValueError(
            f"base_url must be an absolute ws(s):// or http(s):// URL, "
            f"got scheme {parts.scheme or '(none)'!r} and host {_safe_host(parts.netloc)!r}"
        )
    return urlunsplit((scheme, parts.netloc, parts.path.rstrip("/"), parts.query, ""))


def _safe_host(netloc: str) -> str:
    """``netloc`` without any ``user:password@`` part, safe to log."""
    return netloc.rpartition("@")[2]


def _is_plaintext_remote(ws_url: str) -> bool:
    """Whether ``ws_url`` sends the key and text unencrypted to another machine.

    ``ws://`` to this machine (``localhost``, a loopback address) is fine.
    """
    parts = urlsplit(ws_url)
    if parts.scheme != "ws":
        return False
    host = (parts.hostname or "").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        return not ipaddress.ip_address(host).is_loopback
    except ValueError:
        return True  # a host name other than localhost


def _sentence_tokenizer() -> tokenize.SentenceTokenizer:
    """Finds the sentence boundaries `_RequestChunker` cuts the reply at.

    `retain_format` is load-bearing: its sentences concatenate back to exactly
    the input, which the chunker relies on. `min_sentence_len=1` keeps a short
    opener ("Hi!", "أهلاً!") a sentence of its own, so it is sent at once
    instead of waiting for the end of the sentence after it.
    """
    return tokenize.blingfire.SentenceTokenizer(retain_format=True, min_sentence_len=1)


@dataclass
class _TTSOptions:
    ws_url: str
    api_key: str
    voice: str | None
    first_chunk_min_chars: int
    batch_chars: int


class TTS(tts.TTS):
    def __init__(
        self,
        *,
        voice: str | None = None,
        api_key: str | None = None,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        first_chunk_min_chars: int = DEFAULT_FIRST_CHUNK_MIN_CHARS,
        batch_chars: int = DEFAULT_BATCH_CHARS,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a new instance of Wittify TTS.

        Wittify TTS streams speech over a WebSocket. Its main language is
        Saudi (Najdi) Arabic, and it also speaks Burmese, Chinese, Danish, Dutch, English, Finnish, French, German, Greek, Polish, Portuguese, Russian and Spanish; there is no language
        setting, the text is spoken in the language it is written in. See
        https://wittify.ai for more information.

        Args:
            voice: The voice to speak with. Left to the server's default voice
                when ``None``. The voices your key can use are listed in
                ``server_voices`` once a connection is open. A voice the
                server does not offer is never replaced by another one: it
                fails with a non-retryable ``APIStatusError`` that lists the
                available voices, logged at ``prewarm()``, raised by
                ``wait_until_ready()``, and raised by every reply.
            api_key: Your Wittify TTS API key, created at
                https://app.wittify.ai/en/api-management/api-keys. Falls back
                to the ``WITTIFY_TTS_API_KEY`` environment variable.
            base_url: The streaming endpoint to connect to, used as given.
                Falls back to the ``WITTIFY_TTS_URL`` environment variable,
                then to ``wss://api.wittify.ai/tts``. An unencrypted
                ``ws://`` URL to another machine logs a warning, since the
                API key and the text would be readable on the network.
            sample_rate: The output sample rate in Hz. Must match the rate the
                endpoint streams (48000 for the hosted API); a mismatch fails
                the connection rather than playing audio at the wrong speed.
            first_chunk_min_chars: While the reply's first sentence is still
                being written, the first request is sent at the first clause
                break (comma, semicolon or colon) at least this many
                characters in. Smaller values start audio sooner.
            batch_chars: After the first sentence, sentences are batched into
                requests of at least this many characters. Larger batches give
                the model more context for natural prosody.
            http_session: An existing aiohttp ClientSession to use. One is
                taken from the job context when not given.
        """
        key = api_key or os.environ.get(API_KEY_ENV)
        if not key:
            raise ValueError(
                f"Wittify TTS API key is required, either as argument or set "
                f"{API_KEY_ENV} environment variable"
            )
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if first_chunk_min_chars < 1:
            raise ValueError("first_chunk_min_chars must be at least 1")
        if batch_chars < 1:
            raise ValueError("batch_chars must be at least 1")

        url = base_url if is_given(base_url) else os.environ.get(BASE_URL_ENV, DEFAULT_BASE_URL)

        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True),
            sample_rate=sample_rate,
            num_channels=NUM_CHANNELS,
        )

        self._opts = _TTSOptions(
            ws_url=_ws_url(url),
            api_key=key,
            voice=voice or None,
            first_chunk_min_chars=first_chunk_min_chars,
            batch_chars=batch_chars,
        )
        if _is_plaintext_remote(self._opts.ws_url):
            logger.warning(
                "Wittify TTS base_url is not encrypted (ws://): the API key and the text "
                "are sent in plain text to %s. Use wss:// unless the network is trusted.",
                _safe_host(urlsplit(self._opts.ws_url).netloc),
            )
        self._session = http_session
        self._sentence_tokenizer = _sentence_tokenizer()
        self._pool = utils.ConnectionPool[aiohttp.ClientWebSocketResponse](
            connect_cb=self._connect_ws,
            close_cb=self._close_ws,
            max_session_duration=_IDLE_TIMEOUT,
            mark_refreshed_on_get=True,
        )
        self._max_text_chars = DEFAULT_MAX_TEXT_CHARS
        # Pooled sockets with nothing else reading them (see `_idle_reader`).
        self._idle_readers: dict[aiohttp.ClientWebSocketResponse, asyncio.Task[None]] = {}
        # Strong references: a task held only by the event loop can be
        # collected mid-flight.
        self._background: set[asyncio.Task[Any]] = set()
        self._reconnect_task: asyncio.Task[None] | None = None
        self._closed = False
        self._server_voices: tuple[str, ...] | None = None

    @property
    def model(self) -> str:
        return MODEL

    @property
    def provider(self) -> str:
        return "Wittify"

    @property
    def voice(self) -> str | None:
        """The voice sent with each request; ``None`` means the server's default."""
        return self._opts.voice

    @property
    def server_voices(self) -> tuple[str, ...] | None:
        """The voices the server announced, or ``None`` before the first connection."""
        return self._server_voices

    def update_options(self, *, voice: NotGivenOr[str | None] = NOT_GIVEN) -> None:
        """Update the TTS options.

        The voice is sent with every request, so nothing reconnects: a request
        already sent keeps its voice and every later one carries the new one.

        Args:
            voice: The voice to speak with, or ``None`` for the server's default.

        Raises:
            ValueError: The server has announced its voices and ``voice`` is not
                one of them. The current voice is kept.
        """
        if not is_given(voice):
            return
        voices = self._server_voices
        if voice and voices and voice not in voices:
            raise ValueError(_unknown_voice_message(voice, voices))
        self._opts.voice = voice or None

    # ── connections ──────────────────────────────────────────────────────────

    def _request_headers(self) -> dict[str, str]:
        return {
            "X-API-Key": self._opts.api_key,
            # Cloudflare in front of the API rejects some default user agents.
            "User-Agent": USER_AGENT,
        }

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    async def _open_ws(self, timeout: float) -> aiohttp.ClientWebSocketResponse:
        """The authenticated WebSocket handshake, errors mapped to APIErrors."""

        async def connect() -> aiohttp.ClientWebSocketResponse:
            ws = await self._ensure_session().ws_connect(
                self._opts.ws_url,
                headers=self._request_headers(),
                heartbeat=_HEARTBEAT,
                max_msg_size=0,
            )
            # Typed `ClientWebSocketResponse[bool]` on Python 3.10 only; text
            # frames are always decoded here.
            return ws  # type: ignore[return-value, unused-ignore]

        try:
            return await asyncio.wait_for(connect(), timeout)
        except aiohttp.WSServerHandshakeError as e:
            _report("tts.handshake_failed", logging.WARNING, status=e.status, cause="rejected")
            if e.status in (401, 403):
                raise APIStatusError(
                    "Wittify TTS rejected the API key", status_code=e.status
                ) from e
            raise APIStatusError(
                f"Wittify TTS handshake failed ({e.status})", status_code=e.status
            ) from e
        except asyncio.TimeoutError as e:
            _report("tts.handshake_failed", logging.WARNING, status=None, cause="timeout")
            raise APITimeoutError("Wittify TTS connection timed out") from e
        except aiohttp.ClientError as e:
            _report("tts.handshake_failed", logging.WARNING, status=None, cause=type(e).__name__)
            raise APIConnectionError("Wittify TTS connection error") from e

    async def _connect_ws(self, timeout: float) -> aiohttp.ClientWebSocketResponse:
        ws = await self._open_ws(timeout)
        if self._closed:  # a background reconnect raced aclose()
            self._discard(ws)
            raise APIConnectionError("Wittify TTS is closed", retryable=False)
        # The server announces its format before accepting any work. Reading it
        # here keeps connection-level messages out of the per-request loops.
        try:
            # One deadline for the whole wait: `receive(timeout=...)` restarts its
            # timeout after every ping it answers, so a server that pings but
            # never sends `ready` would hold the pool's connect lock forever.
            hello = await asyncio.wait_for(ws.receive(), timeout)
            info = json.loads(hello.data) if hello.type is aiohttp.WSMsgType.TEXT else {}
            if not isinstance(info, dict) or info.get("type") != "ready":
                raise APIConnectionError("Wittify TTS did not send a ready frame")
        except BaseException as e:
            self._discard(ws)
            if isinstance(e, asyncio.CancelledError):
                raise
            _report(
                "tts.handshake_failed",
                logging.WARNING,
                status=None,
                cause=f"ready_frame:{type(e).__name__}",
            )
            if isinstance(e, APIError):
                raise
            if isinstance(e, asyncio.TimeoutError):
                raise APITimeoutError("Wittify TTS ready frame timed out") from e
            if isinstance(e, ValueError):
                raise APIConnectionError("Wittify TTS sent an unreadable ready frame") from e
            if isinstance(e, (aiohttp.ClientError, ConnectionError)):
                raise APIConnectionError("Wittify TTS connection lost") from e
            raise

        server_rate = info.get("sample_rate")
        if isinstance(server_rate, int) and server_rate != self.sample_rate:
            self._discard(ws)
            raise APIConnectionError(
                f"Wittify TTS streams {server_rate} Hz but the plugin was created with "
                f"sample_rate={self.sample_rate}; pass sample_rate={server_rate}",
                retryable=False,
            )
        max_chars = info.get("max_text_chars")
        if isinstance(max_chars, int) and max_chars > 0:
            self._max_text_chars = max_chars
        voices = info.get("voices")
        if isinstance(voices, list) and voices:
            self._server_voices = tuple(str(v) for v in voices)
            voice = self._opts.voice
            if voice and voice not in self._server_voices:
                # Logged here so a typo shows up when the session starts
                # (prewarm), not only on the first reply; every reply raises.
                _report(
                    "tts.unknown_voice",
                    logging.ERROR,
                    voice=voice,
                    available=",".join(self._server_voices),
                )
        return ws

    def _check_voice(self) -> None:
        """Raise if the configured voice is one the server does not offer.

        Never falls back to another voice: for a dialect-specific product a
        different voice on a live call is worse than a clear failure.
        """
        voice, voices = self._opts.voice, self._server_voices
        if voice and voices and voice not in voices:
            raise APIStatusError(_unknown_voice_message(voice, voices), status_code=400)

    async def _close_ws(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        # The pool calls this under its connect lock, right in front of the
        # next turn's handshake, so it must not wait for the server's side of
        # the close (up to aiohttp's 10 s cap).
        self._discard(ws)

    def _discard(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        """Stop reading the socket and close it in the background."""
        reader = self._idle_readers.pop(ws, None)
        if reader:
            reader.cancel()
        self._spawn(ws.close())

    def _spawn(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        # Retrieve failures so they never surface as "exception never retrieved".
        task.add_done_callback(lambda t: t.cancelled() or t.exception())
        return task

    async def _idle_reader(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        """Read a pooled socket while no stream is using it.

        The endpoint pings every client and drops one that does not answer.
        aiohttp answers a ping only inside ``receive()``, and a socket waiting
        in the pool has no other reader, so without this it would be dropped
        between turns and the next turn would fail. Reading also notices the
        server closing the socket, so the replacement is opened now rather
        than in front of the caller's next turn. Nothing else arrives on an
        idle socket: it is only pooled once every request on it has ended.

        Because it keeps the socket alive, it also has to end it: a session's
        TTS is not always closed, so it closes the socket after ``_IDLE_TIMEOUT``
        unused, when the pool would have expired it on the next turn anyway.
        """

        async def read_until_gone() -> None:
            while (await ws.receive()).type not in _SOCKET_GONE:
                pass

        expired = False
        pooled_at = time.monotonic()
        try:
            # One deadline around the whole wait, not a per-read timeout:
            # aiohttp answers each server ping inside `receive()`, which would
            # restart a per-read timeout so it never expired.
            await asyncio.wait_for(read_until_gone(), _IDLE_TIMEOUT)
        except asyncio.TimeoutError:
            expired = True
        except (aiohttp.ClientError, ConnectionError):
            pass
        if self._idle_readers.pop(ws, None) is None:
            return  # handed to a stream, or discarded, meanwhile
        self._pool.remove(ws)
        if expired:
            self._discard(ws)  # unused for that long: close it, open nothing
        elif time.monotonic() - pooled_at >= _MIN_POOLED_BEFORE_RECONNECT:
            self._reconnect_soon()
        # else: closed as soon as it was pooled. Replacing it would only loop;
        # the next turn connects on its own.

    def _start_reading(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        if not self._closed and not ws.closed:
            self._idle_readers[ws] = self._spawn(self._idle_reader(ws))

    async def _stop_reading(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        """Hand the socket over: aiohttp allows only one ``receive()`` at a time."""
        reader = self._idle_readers.pop(ws, None)
        if reader:
            reader.cancel()
            # `wait`, not `await reader`: it neither raises the reader's
            # CancelledError nor swallows one aimed at this task.
            await asyncio.wait({reader})

    def _reconnect_soon(self) -> None:
        """Make sure a warm socket is in the pool, without waiting for it."""
        if self._closed or (self._session is not None and self._session.closed):
            return  # shut down, or the job's HTTP session ended with the call
        if self._reconnect_task and not self._reconnect_task.done():
            return
        self._reconnect_task = self._spawn(self.wait_until_ready())

    async def _acquire_ws(self, timeout: float) -> aiohttp.ClientWebSocketResponse:
        """A pooled socket, handed over from its idle reader and still writable."""
        while True:
            ws = await self._pool.get(timeout=timeout)
            reused = self._pool.last_connection_reused
            try:
                await self._stop_reading(ws)
            except BaseException:
                self._pool.remove(ws)
                raise
            if not reused or _usable(ws):
                return ws
            self._pool.remove(ws)  # died in the pool

    @contextlib.asynccontextmanager
    async def _connection(self, timeout: float) -> AsyncIterator[aiohttp.ClientWebSocketResponse]:
        """A pooled socket for one stream, replaced in the background if it fails.

        A socket is dropped on any error, since an interrupted reply leaves the
        server streaming into it. The replacement is opened right away rather
        than on the next turn: after a barge-in the caller is still talking for
        about as long as a fresh handshake takes.
        """
        ws = await self._acquire_ws(timeout)
        try:
            yield ws
        except BaseException:
            self._pool.remove(ws)
            self._reconnect_soon()
            raise
        else:
            self._pool.put(ws)
            self._start_reading(ws)

    def prewarm(self) -> None:
        """Open a pooled connection in the background so the first turn does not
        pay the handshake."""
        self._reconnect_soon()

    async def wait_until_ready(self) -> None:
        """Open a pooled connection now and wait for it.

        Connection failures are logged, not raised; the next turn connects on
        its own.

        Raises:
            APIStatusError: The configured voice is not one the server offers.
        """
        try:
            async with self._connection(timeout=10):
                pass
        except Exception as e:
            # The error text goes in a structured field, where log redaction
            # can reach it; only the exception's type is in the message.
            logger.warning(
                "Wittify TTS prewarm failed (%s), will connect on demand",
                type(e).__name__,
                extra={ATTR_LK_ERROR: str(e)},
            )
            return
        self._check_voice()

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> SynthesizeStream:
        return SynthesizeStream(tts=self, conn_options=conn_options)

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    async def aclose(self) -> None:
        self._closed = True
        if self._reconnect_task:
            self._reconnect_task.cancel()
        await self._pool.aclose()
        for reader in self._idle_readers.values():
            reader.cancel()
        if self._background:
            # Let the background closes finish before the HTTP session goes away.
            await asyncio.wait(set(self._background), timeout=2)

    def _build_request(self, request_id: str, text: str) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": "synthesize", "request_id": request_id, "text": text}
        if self._opts.voice is not None:
            payload["voice"] = self._opts.voice
        return payload


# ── wire helpers ─────────────────────────────────────────────────────────────


def _split_long(text: str, max_chars: int) -> list[str]:
    """Split ``text`` into pieces the server accepts.

    Cuts after the last clause break, else the last space, inside the limit;
    only a single unbroken run longer than the limit is cut mid-word.
    """
    pieces: list[str] = []
    while len(text) > max_chars:
        window = text[:max_chars]
        breaks = [m.end() for m in _CLAUSE_BREAK.finditer(window)]
        cut = breaks[-1] if breaks else window.rfind(" ")
        if cut <= 0:
            cut = max_chars
        pieces.append(text[:cut])
        text = text[cut:]
    pieces.append(text)
    return pieces


def _no_audio_error() -> APIConnectionError:
    """Raised before the framework's own check, whose message embeds the whole
    reply text, which can hold what the caller read out (an ID, a phone
    number). This one is just as retryable and carries none of it."""
    return APIConnectionError("Wittify TTS returned no audio")


def _usable(ws: aiohttp.ClientWebSocketResponse) -> bool:
    """Whether a pooled socket can still be written to.

    ``ws.closed`` stays False while the transport is already closing but the
    close frame has not been read yet, and writing then raises. The transport
    is private aiohttp API, so it is looked up defensively. ``close_code`` is
    no help: aiohttp sets 1006 on every cancelled ``receive()``.
    """
    if ws.closed or getattr(ws, "_closing", False):
        return False
    transport = getattr(getattr(ws, "_writer", None), "transport", None)
    return not (transport is not None and transport.is_closing())


async def _send(ws: aiohttp.ClientWebSocketResponse, payload: dict[str, Any]) -> None:
    try:
        await ws.send_str(json.dumps(payload))
    except (aiohttp.ClientError, ConnectionError) as e:
        _report("tts.send_failed", logging.WARNING, request_id=payload.get("request_id"))
        raise APIConnectionError("Wittify TTS connection lost") from e


def _parse_event(message: aiohttp.WSMessage) -> dict[str, Any]:
    try:
        event = json.loads(message.data)
    except ValueError as e:
        raise APIConnectionError("Wittify TTS sent an unreadable frame") from e
    if not isinstance(event, dict):
        raise APIConnectionError("Wittify TTS sent an unreadable frame")
    return event


def _check_frame(
    message: aiohttp.WSMessage, segment_open: bool, head_request: str | None
) -> dict[str, Any]:
    """The frame's event, or an error if it does not belong to this reply.

    Audio is valid only inside the head request's ``start``/``end``, and
    ``start``/``end`` must name the head request: audio from any other
    request would play as this reply.
    """
    if message.type is aiohttp.WSMsgType.BINARY:
        if not segment_open:
            raise APIConnectionError("Wittify TTS sent unrequested audio")
        return {}
    event = _parse_event(message)
    if event.get("type") in ("start", "end") and (
        head_request is None or event.get("request_id") not in (None, head_request)
    ):
        raise APIConnectionError("Wittify TTS answered a different request")
    return event


def _unknown_voice_message(voice: str, voices: tuple[str, ...]) -> str:
    return (
        f"Wittify TTS has no voice {voice!r}. Available voices: {', '.join(voices)}. "
        f"Pass one of them, or voice=None for the server's default."
    )


def _server_error(event: dict[str, Any]) -> APIError:
    code = event.get("code")
    detail = f"Wittify TTS error ({code}): {event.get('message')}"
    error: APIError
    if code in _REQUEST_ERRORS:
        error = APIStatusError(detail, status_code=400, request_id=event.get("request_id"))
    else:
        error = APIConnectionError(detail)
    _report(
        "tts.server_error",
        logging.ERROR,
        code=code,
        retryable=error.retryable,
        request_id=event.get("request_id"),
    )
    return error


def _log_segment_done(request_id: str, started: float, event: dict[str, Any]) -> None:
    logger.debug(
        "segment %s done: %.2fs wall, %.2fs audio%s",
        request_id,
        time.perf_counter() - started,
        event.get("audio_seconds", 0.0),
        " (cancelled)" if event.get("cancelled") else "",
    )


def _socket_gone_error(
    ws: aiohttp.ClientWebSocketResponse, message: aiohttp.WSMessage | None = None
) -> APIConnectionError:
    if message is not None and message.type is aiohttp.WSMsgType.ERROR:
        return APIConnectionError(f"Wittify TTS socket error: {ws.exception()}")
    return APIConnectionError(f"Wittify TTS closed the connection (code {ws.close_code})")


async def _receive_segment(
    ws: aiohttp.ClientWebSocketResponse,
    request_id: str,
    output_emitter: tts.AudioEmitter,
    *,
    timeout: float,
) -> int:
    """Consume one ``start`` → PCM frames → ``end`` exchange and return the
    PCM bytes pushed. ``timeout`` bounds the wait for each message, so a
    stalled server fails (and is retried) instead of leaving the turn silent.
    It is applied around the whole ``receive()``: aiohttp restarts its own
    ``receive(timeout=...)`` after every ping, so pings alone would never let
    it expire."""
    started = time.perf_counter()
    audio_bytes = 0
    segment_open = False
    while True:
        try:
            message = await asyncio.wait_for(ws.receive(), timeout)
        except asyncio.TimeoutError as e:
            raise APITimeoutError("Wittify TTS stopped streaming") from e
        except (aiohttp.ClientError, ConnectionError) as e:
            raise _socket_gone_error(ws) from e

        if message.type in _SOCKET_GONE:
            raise _socket_gone_error(ws, message)
        if message.type not in (aiohttp.WSMsgType.BINARY, aiohttp.WSMsgType.TEXT):
            continue
        event = _check_frame(message, segment_open, request_id)
        if message.type is aiohttp.WSMsgType.BINARY:
            audio_bytes += len(message.data)
            output_emitter.push(message.data)
            continue
        kind = event.get("type")
        if kind == "start":
            segment_open = True
        elif kind == "error":
            raise _server_error(event)
        elif kind == "end":
            _log_segment_done(request_id, started, event)
            return audio_bytes


class _RequestChunker:
    """Cuts the streamed reply text into synthesis requests.

    Nothing plays until the first request is sent, and a sentence boundary is
    only known once the *next* sentence has started. A reply that opens with
    one long comma-joined sentence, as Arabic replies often do, would hold the
    first request back for that whole sentence.

    So while the first sentence is still arriving, the first request is cut at
    the first clause break at least ``first_min_chars`` in, and the rest of
    that sentence is sent the moment the sentence completes, which is exactly
    when a sentence-only rule would have sent the first request. Later
    sentences are batched to ``batch_chars``. No text is ever sent later than
    under the sentence-only rule, and a first sentence that is already complete
    (a ``session.say()`` line arrives whole) is never cut.

    Synchronous and I/O-free, so its boundaries are unit-testable.
    """

    def __init__(
        self,
        tokenizer: tokenize.SentenceTokenizer,
        *,
        first_min_chars: int,
        batch_chars: int,
    ) -> None:
        self._tokenizer = tokenizer
        self._first_min_chars = first_min_chars
        self._batch_chars = batch_chars
        self._reset()

    def _reset(self) -> None:
        # Received but not yet in a request or the batch.
        self._text = ""
        # The part of the first sentence already sent as its opening clause,
        # tokenized together with the rest so sentence boundaries fall exactly
        # where they would have without the cut.
        self._head = ""
        self._batch: list[str] = []
        self._opening = True  # no request sent yet
        self._release_next = False  # send the next sentence without batching

    def push(self, text: str, *, more_coming: bool = True) -> list[str]:
        """Add streamed text and return the requests it completes, in order.

        ``more_coming=False`` says the input ends with this text, so a lone
        first sentence is complete even though no next sentence has started,
        and must not be cut as if it were still being written.
        """
        self._text += text
        sentences = self._tokenizer.tokenize(self._head + self._text)
        # The tokenizer returns trailing whitespace as a span of its own, which
        # would read as "the next sentence has started". It hasn't: the next
        # word may still continue this sentence ("Hello...  then how are you?"),
        # so a sentence is final only once real text follows it.
        trailing_space = len(sentences) > 1 and not sentences[-1].strip()
        if trailing_space:
            sentences = sentences[:-1]
        if self._opening and len(sentences) < 2:
            # The tokenizer only splits whitespace off after a sentence end, so a
            # trailing space here means the first sentence is already complete:
            # send it whole once the next word arrives, rather than cutting it at
            # a comma.
            if not more_coming or trailing_space:
                return []
            return self._cut_opening_clause()
        # The last sentence may still be growing; everything before it is final.
        return self._add_sentences(sentences[:-1])

    def flush(self) -> list[str]:
        """End of input: return everything left, then start over."""
        requests = self._add_sentences(self._tokenizer.tokenize(self._head + self._text))
        if self._batch:
            requests.append("".join(self._batch))
        self._reset()
        return requests

    def _cut_opening_clause(self) -> list[str]:
        for match in _CLAUSE_BREAK.finditer(self._text):
            if len(self._text[: match.end()].strip()) >= self._first_min_chars:
                self._head, self._text = self._text[: match.end()], self._text[match.end() :]
                self._opening = False
                self._release_next = True
                return [self._head]
        return []

    def _add_sentences(self, sentences: list[str]) -> list[str]:
        requests: list[str] = []
        for sentence in sentences:
            # `retain_format` sentences partition their input, so the sentence
            # (minus the already-sent head) is exactly the front of `_text`.
            sentence = sentence[len(self._head) :]
            self._head = ""
            self._text = self._text[len(sentence) :]
            self._batch.append(sentence)
            if (
                self._opening
                or self._release_next
                or sum(len(s) for s in self._batch) >= self._batch_chars
            ):
                requests.append("".join(self._batch))
                self._batch.clear()
                self._opening = self._release_next = False
        return requests


class SynthesizeStream(tts.SynthesizeStream):
    """Streaming synthesis for agent replies and ``session.say()`` lines.

    The incoming text is cut into requests as it arrives (`_RequestChunker`)
    and each is sent as soon as it is complete. Requests are pipelined on one
    socket: the server renders request N+1 while request N is still playing,
    and answers them in the order they were sent.
    """

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, conn_options=conn_options)
        self._tts: TTS = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        request_id = utils.shortuuid()
        timeout = self._conn_options.timeout
        chunker = _RequestChunker(
            self._tts._sentence_tokenizer,
            first_min_chars=self._tts._opts.first_chunk_min_chars,
            batch_chars=self._tts._opts.batch_chars,
        )

        self._tts._check_voice()  # without a socket, once the voices are known
        acquire_started = time.perf_counter()
        async with self._tts._connection(timeout=timeout) as ws:
            # Reported in TTSMetrics, so a reconnect shows up as TTS time.
            self._acquire_time = time.perf_counter() - acquire_started
            self._connection_reused = self._tts._pool.last_connection_reused
            self._tts._check_voice()  # the first connection announces the voices
            output_emitter.initialize(
                request_id=request_id,
                sample_rate=self._tts.sample_rate,
                num_channels=NUM_CHANNELS,
                mime_type="audio/pcm",
                stream=True,
            )
            output_emitter.start_segment(segment_id=utils.shortuuid())

            # Requests sent and not yet answered, oldest first.
            pending: collections.deque[str] = collections.deque()
            wake = asyncio.Event()
            sending_done = False
            sent = 0
            audio_bytes = 0

            async def send(text: str) -> None:
                nonlocal sent
                for piece in _split_long(text.strip(), self._tts._max_text_chars):
                    piece = piece.strip()
                    if not piece:
                        continue
                    batch_id = utils.shortuuid()
                    # TTFB is measured from the first request, so it reflects the
                    # endpoint rather than how long the LLM took to write it.
                    self._mark_started()
                    # The reply can arrive before `_send` returns.
                    pending.append(batch_id)
                    output_emitter._note_provider_request_id(batch_id)
                    wake.set()
                    await _send(ws, self._tts._build_request(batch_id, piece))
                    sent += 1

            async def send_task() -> None:
                nonlocal sending_done
                try:
                    async for data in self._input_ch:
                        # Take whatever is already queued too. A `session.say()`
                        # line (and a retry's replay) arrives whole with the end
                        # of input right behind it, so its lone sentence is
                        # complete, not still being written.
                        items = [data]
                        while not self._input_ch.empty():
                            items.append(self._input_ch.recv_nowait())
                        ended = self._input_ch.closed
                        requests: list[str] = []
                        for item in items:
                            if isinstance(item, self._FlushSentinel):
                                requests += chunker.flush()
                            else:
                                requests += chunker.push(item, more_coming=not ended)
                        for text in requests:
                            await send(text)
                    for text in chunker.flush():
                        await send(text)
                finally:
                    sending_done = True
                    wake.set()

            async def recv_task() -> None:
                """The only ``receive()`` caller for the stream, so server pings
                are answered while requests are pending."""
                nonlocal audio_bytes
                recv: asyncio.Future[aiohttp.WSMessage] | None = None
                segment_started = 0.0
                segment_bytes = 0
                segment_open = False
                try:
                    while pending or not sending_done:
                        if recv is None:
                            recv = asyncio.ensure_future(ws.receive())
                        if not recv.done():
                            wake.clear()
                            woken = asyncio.ensure_future(wake.wait())
                            waiters: set[asyncio.Future[Any]] = {recv, woken}
                            try:
                                # Time out only while a reply is owed.
                                done, _ = await asyncio.wait(
                                    waiters,
                                    timeout=timeout if pending else None,
                                    return_when=asyncio.FIRST_COMPLETED,
                                )
                            finally:
                                # Also when this task is cancelled, or it leaks.
                                woken.cancel()
                            if not done:
                                _report(
                                    "tts.stalled",
                                    logging.WARNING,
                                    request_id=pending[0],
                                    mid_audio=segment_bytes > 0,
                                )
                                raise APITimeoutError("Wittify TTS stopped streaming")
                            if recv not in done:
                                continue
                        try:
                            message = recv.result()
                        except (aiohttp.ClientError, ConnectionError) as e:
                            # A pong written into a dropped socket raises here.
                            raise _socket_gone_error(ws) from e
                        finally:
                            recv = None

                        if message.type in _SOCKET_GONE:
                            raise _socket_gone_error(ws, message)
                        if message.type not in (aiohttp.WSMsgType.BINARY, aiohttp.WSMsgType.TEXT):
                            continue
                        event = _check_frame(message, segment_open, pending[0] if pending else None)
                        if message.type is aiohttp.WSMsgType.BINARY:
                            segment_bytes += len(message.data)
                            output_emitter.push(message.data)
                            continue

                        kind = event.get("type")
                        if kind == "start":
                            segment_open = True
                            segment_started = time.perf_counter()
                        elif kind == "error":
                            raise _server_error(event)
                        elif kind == "end":
                            segment_open = False
                            _log_segment_done(pending.popleft(), segment_started, event)
                            audio_bytes += segment_bytes
                            segment_bytes = 0
                finally:
                    if recv is not None:
                        recv.cancel()
                        await asyncio.wait({recv})

            tasks = [asyncio.create_task(send_task()), asyncio.create_task(recv_task())]
            try:
                await asyncio.gather(*tasks)
            finally:
                await utils.aio.cancel_and_wait(*tasks)

            output_emitter.flush()
            output_emitter.end_segment()

        if sent and not audio_bytes:
            _report("tts.no_audio", logging.ERROR, requests=sent)
            raise _no_audio_error()


class ChunkedStream(tts.ChunkedStream):
    """One-shot synthesis (``tts.synthesize(...)``), still streamed frame by frame."""

    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        request_id = utils.shortuuid()
        text = self._input_text.strip()

        self._tts._check_voice()
        acquire_started = time.perf_counter()
        async with self._tts._connection(timeout=self._conn_options.timeout) as ws:
            self._acquire_time = time.perf_counter() - acquire_started
            self._connection_reused = self._tts._pool.last_connection_reused
            self._tts._check_voice()
            output_emitter.initialize(
                request_id=request_id,
                sample_rate=self._tts.sample_rate,
                num_channels=NUM_CHANNELS,
                mime_type="audio/pcm",
            )
            if not text:
                output_emitter.flush()
                return

            audio_bytes = 0
            for piece in _split_long(text, self._tts._max_text_chars):
                piece_id = utils.shortuuid()
                await _send(ws, self._tts._build_request(piece_id, piece))
                audio_bytes += await _receive_segment(
                    ws, piece_id, output_emitter, timeout=self._conn_options.timeout
                )
            output_emitter.flush()

        if not audio_bytes:
            raise _no_audio_error()
