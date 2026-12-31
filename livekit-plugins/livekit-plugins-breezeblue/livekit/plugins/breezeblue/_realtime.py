from __future__ import annotations

import asyncio
import logging
import time
import unicodedata
from collections.abc import AsyncIterator, Iterator
from typing import Any

import aiohttp
from async_timeout import timeout as timeout_scope

from livekit.agents import APIConnectionError, APIError, APIStatusError, APITimeoutError, tts, utils
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions

logger = logging.getLogger(__name__)


def _retry_after(meta: object) -> float:
    if not isinstance(meta, dict):
        return 0
    delay = 0.0
    for key, scale in (("retry_after_seconds", 1), ("retry_after_ms", 1000)):
        value = meta.get(key)
        if type(value) is int and 0 <= value <= 3600 * scale:
            delay = max(delay, value / scale)
    return delay


def _limit(ready: dict[str, Any], key: str, default: int) -> int:
    value = ready.get(key, default)
    if type(value) is not int or value <= 0:
        raise APIConnectionError(f"Invalid Breeze {key}")
    return min(value, default)


# Only hold a possible partial word near a turn boundary. Normal deltas pass straight through.
_WORD_LOOKAHEAD = 64


def _word_char(char: str) -> bool:
    return char.isalnum() or char in "'’" or unicodedata.category(char).startswith("M")


def _prefix_length(text: str, room: int, previous: str, *, final: bool) -> int:
    """Keep the trailing word for the next delta or turn if it may cross the limit."""
    end = min(len(text), room)
    if len(text) > room:
        if not _word_char(text[room]):
            return end
    elif final or room - end >= _WORD_LOOKAHEAD:
        return end

    boundary = end
    while boundary and _word_char(text[boundary - 1]):
        boundary -= 1
    # A word longer than one turn, or already partially submitted, must be split.
    if not previous and not text[:boundary].strip():
        return end
    if not boundary and previous and _word_char(previous):
        return end
    return boundary


def _chunks(text: str, limit: int) -> Iterator[str]:
    """Split only when a single delta exceeds the UTF-8 payload limit."""
    if not text:
        return
    if len(text.encode()) <= limit:
        yield text
        return
    start = size = 0
    for i, char in enumerate(text):
        width = len(char.encode())
        if width > limit:
            raise APIConnectionError(
                "Breeze append limit smaller than a character", retryable=False
            )
        if size + width > limit:
            yield text[start:i]
            start, size = i, 0
        size += width
    yield text[start:]


class Connection:
    """One socket can synthesize many successive turns, one at a time."""

    def __init__(self, socket: aiohttp.ClientWebSocketResponse, ready: dict[str, Any]) -> None:
        self.socket = socket
        self.max_bytes = _limit(ready, "max_append_bytes", 2048)
        self.max_chars = _limit(ready, "max_turn_characters", 2000)
        self.remaining = _limit(ready, "max_turns", 1024)
        self.idle = _limit(ready, "inactivity_timeout_seconds", 30)
        self.last_used = time.monotonic()
        lifetime = _limit(ready, "max_session_seconds", 1800)
        self.expires = self.last_used + lifetime - min(1.0, lifetime / 10)
        self.instructions: str | None = None

    @classmethod
    async def connect(
        cls,
        session: aiohttp.ClientSession,
        url: str,
        headers: dict[str, str],
        params: dict[str, str],
        timeout: float,
    ) -> Connection:
        async with timeout_scope(timeout):
            socket = await session.ws_connect(
                url, headers=headers, params=params, timeout=aiohttp.ClientWSTimeout(ws_close=2)
            )
            try:
                ready = await cls._read(socket)
                if not isinstance(ready, dict) or ready["type"] != "session.ready":
                    raise APIConnectionError("Breeze did not send session.ready")
                return cls(socket, ready)
            except BaseException:
                await socket.close()
                raise

    def reusable(self) -> bool:
        now = time.monotonic()
        return (
            not self.socket.closed
            and self.remaining > 0
            and now < self.expires
            and now - self.last_used < self.idle * 0.9
        )

    async def close(self) -> None:
        await self.socket.close()

    @staticmethod
    async def _read(
        socket: aiohttp.ClientWebSocketResponse, *, turn: str | None = None
    ) -> bytes | dict[str, Any]:
        while True:
            message = await socket.receive()
            if message.type == aiohttp.WSMsgType.BINARY:
                return bytes(message.data)
            if message.type != aiohttp.WSMsgType.TEXT:
                raise APIConnectionError("Breeze WebSocket closed")
            try:
                event = message.json()
            except ValueError:
                raise APIConnectionError("Invalid Breeze JSON") from None
            if not isinstance(event, dict) or not isinstance(event.get("type"), str):
                raise APIConnectionError("Invalid Breeze event")
            if event["type"] != "error":
                return event
            # A cancelled turn may still report an error after the socket is reused.
            error_turn = event.get("turn_id")
            if turn and isinstance(error_turn, str) and error_turn.strip() and error_turn != turn:
                continue
            # Never echo arbitrary provider messages, which can include the input text.
            statuses = {
                "VALIDATION_ERROR": 400,
                "MODEL_NOT_SUPPORTED": 400,
                "AUTH_REQUIRED": 401,
                "AUTH_SESSION_EXPIRED": 502,
                "BILLING_INSUFFICIENT_CREDITS": 402,
                "API_KEY_CREDIT_LIMIT_EXCEEDED": 402,
                "RESOURCE_NOT_FOUND": 404,
                "RATE_LIMITED": 429,
                "GENERATION_CONCURRENCY_EXCEEDED": 429,
                "CAPACITY_EXCEEDED": 503,
                "GENERATION_CAPACITY_EXCEEDED": 503,
                "UPSTREAM_TIMEOUT": 504,
            }
            code = event.get("code")
            if not isinstance(code, str) or code not in statuses:
                code = "UNKNOWN"
            status = statuses.get(code, 502)
            raise APIStatusError(
                f"Breeze error: {code}",
                status_code=status,
                body={"code": code, "retry_after": _retry_after(event.get("meta"))},
                retryable=status == 429 or status >= 500,
            )

    async def receive(self, turn: str) -> bytes | dict[str, Any]:
        event = await self._read(self.socket, turn=turn)
        self.last_used = time.monotonic()
        if isinstance(event, dict) and event["type"] == "session.expiring":
            self.expires = self.last_used
        return event

    async def expect(self, kind: str, turn: str) -> None:
        while True:
            event = await self.receive(turn)
            if isinstance(event, dict) and event["type"] == kind:
                if kind == "turn.started" and event.get("turn_id") != turn:
                    raise APIConnectionError("Breeze acknowledged a different turn")
                return

    async def start(self, turn: str, instructions: str | None) -> None:
        # Send directions in a WebSocket frame so they never appear in the URL.
        if instructions and instructions != self.instructions:
            await self.socket.send_json({"type": "session.update", "instructions": instructions})
            await self.expect("session.updated", turn)
            self.instructions = instructions
        await self.socket.send_json({"type": "turn.start", "turn_id": turn})
        await self.expect("turn.started", turn)
        self.remaining -= 1


class BreezePool(utils.ConnectionPool[Connection]):
    """Share provider cooldowns with subsequent requests and fallback recovery probes."""

    _cooldown: tuple[float, int] | None = None

    def defer(self, status: int, delay: float) -> None:
        until = asyncio.get_running_loop().time() + delay
        if self._cooldown is None or until > self._cooldown[0]:
            self._cooldown = until, status

    def check_cooldown(self) -> None:
        if self._cooldown is not None:
            until, status = self._cooldown
            remaining = until - asyncio.get_running_loop().time()
            if remaining > 0:
                raise APIStatusError(
                    "Breeze is cooling down",
                    status_code=status,
                    body={"retry_after": remaining},
                    retryable=False,
                )
            self._cooldown = None

    async def get(self, *, timeout: float) -> Connection:
        self.check_cooldown()
        return await super().get(timeout=timeout)


class Synthesis:
    """One LiveKit request, with one Breeze turn per segment or server limit."""

    def __init__(
        self,
        pool: BreezePool,
        instructions: str | None,
        options: APIConnectOptions,
    ) -> None:
        self.pool = pool
        self.instructions = instructions
        self.timeout = options.timeout
        self.conn: Connection | None = None
        self.reader: asyncio.Task[None] | None = None
        self.turn = ""
        self.options = options
        self.retries = 0
        self.ending = False
        self.chars = 0
        self.last_audio = 0.0

    async def run(
        self, source: AsyncIterator[str | None], emitter: tts.AudioEmitter, *, streaming: bool
    ) -> None:
        emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=24000,
            num_channels=1,
            mime_type="audio/pcm",
            frame_size_ms=20,
            stream=streaming,
        )
        try:
            await self._feed(source, emitter, streaming)
        except asyncio.CancelledError:
            await self._cancel()
            raise
        except asyncio.TimeoutError:
            raise APITimeoutError("Breeze timed out", retryable=False) from None
        except aiohttp.ClientError:
            raise APIConnectionError("Breeze WebSocket failed", retryable=False) from None
        except APIError as exc:
            if isinstance(exc, APIStatusError) and exc.retryable and isinstance(exc.body, dict):
                if delay := exc.body.get("retry_after"):
                    self.pool.defer(exc.status_code, delay)
            # Admission owns the retry budget. Never replay submitted text in LiveKit.
            exc.retryable = False
            raise
        finally:
            if self.reader:
                await utils.aio.cancel_and_wait(self.reader)
            if self.conn:
                self.pool.remove(self.conn)
                await self.conn.close()

    async def _feed(
        self, source: AsyncIterator[str | None], emitter: tts.AudioEmitter, streaming: bool
    ) -> None:
        segment = False
        buffered = previous = ""
        done = False
        while not done:
            try:
                delta = await self._next(source)
            except StopAsyncIteration:
                delta = None
                done = True
            text, buffered = buffered + (delta or ""), ""
            while text:
                if self.conn is None:
                    if not text.strip():
                        if delta is not None:
                            buffered = text
                        break
                    await self._start(emitter)
                    previous = ""
                    if not segment and streaming:
                        emitter.start_segment(segment_id=self.turn)
                        segment = True
                assert self.conn is not None
                room = self.conn.max_chars - self.chars
                if not self.chars and not text[:room].strip():
                    text = text.lstrip()
                fits = len(text) <= room
                end = _prefix_length(text, room, previous, final=delta is None)
                part, text = text[:end], text[end:]
                for chunk in _chunks(part, self.conn.max_bytes):
                    async with timeout_scope(self.timeout):
                        await self.conn.socket.send_json(
                            {"type": "text.append", "turn_id": self.turn, "text": chunk}
                        )
                self.chars += len(part)
                if part:
                    previous = part[-1]
                if fits and text:
                    buffered = text
                    break
                if text or self.chars == self.conn.max_chars:
                    await self._finish()
            if delta is None:
                await self._finish()
                if segment and streaming:
                    emitter.end_segment()
                segment = False

    async def _next(self, source: AsyncIterator[str | None]) -> str | None:
        if not self.reader:
            return await anext(source)
        # Propagate server errors even if the LLM has stopped producing tokens.
        pending = asyncio.ensure_future(anext(source))
        try:
            done, _ = await asyncio.wait(
                (pending, self.reader), return_when=asyncio.FIRST_COMPLETED
            )
            if self.reader in done:
                self.reader.result()
                raise APIConnectionError("Breeze ended the turn before input finished")
            return await pending
        finally:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)

    async def _start(self, emitter: tts.AudioEmitter) -> None:
        self.chars = 0
        self.ending = False
        # Leave time for first audio or a fallback provider within the speech read window.
        budget = min(self.timeout, DEFAULT_API_CONNECT_OPTIONS.timeout) / 2
        async with timeout_scope(budget):
            conn = await self._admit_with_retry(asyncio.get_running_loop().time() + budget)
        self.reader = asyncio.create_task(self._receive(conn, emitter))

    async def _admit_with_retry(self, deadline: float) -> Connection:
        # Retry here, while the current delta is still unsent. Replaying the source
        # would duplicate earlier turns when a long reply crosses the character cap.
        while True:
            self.turn = utils.shortuuid()
            delay = 0.0
            error: APIError
            try:
                return await self._admit()
            except aiohttp.WSServerHandshakeError as exc:
                header = exc.headers.get("Retry-After", "").strip() if exc.headers else ""
                if len(header) <= 4 and header.isdecimal():
                    delay = _retry_after({"retry_after_seconds": int(header)})
                error = APIStatusError(
                    f"Breeze handshake returned HTTP {exc.status}",
                    status_code=exc.status,
                    body={"retry_after": delay},
                    retryable=exc.status in (408, 429) or 500 <= exc.status < 600,
                )
            except asyncio.TimeoutError:
                error = APITimeoutError("Breeze timed out")
            except aiohttp.ClientError:
                error = APIConnectionError("Breeze WebSocket failed")
            except APIError as exc:
                error = exc
                if isinstance(exc.body, dict):
                    delay = exc.body.get("retry_after", 0)
            retry_delay = max(delay, self.options._interval_for_retry(self.retries))
            if (
                not error.retryable
                or self.retries >= self.options.max_retry
                or asyncio.get_running_loop().time() + retry_delay >= deadline
            ):
                raise error from None
            if delay and isinstance(error, APIStatusError):
                self.pool.defer(error.status_code, delay)
            if self.conn:
                self.pool.remove(self.conn)
                await self.conn.close()
                self.conn = None
            self.retries += 1
            await asyncio.sleep(retry_delay)

    async def _admit(self) -> Connection:
        while True:
            conn = await self.pool.get(timeout=self.timeout)
            self.conn = conn
            # The service rejects an empty session.update. Clear style by reconnecting.
            if conn.reusable() and (self.instructions or not conn.instructions):
                break
            self.pool.remove(conn)
            self.conn = None
        await conn.start(self.turn, self.instructions)
        return conn

    async def _receive(self, conn: Connection, emitter: tts.AudioEmitter) -> None:
        started = False
        size = 0
        while True:
            try:
                async with timeout_scope(min(self.timeout, conn.idle / 2)):
                    event = await conn.receive(self.turn)
            except asyncio.TimeoutError:
                # Input may pause mid-phrase before the server has enough context to speak.
                async with timeout_scope(self.timeout):
                    await conn.socket.send_json({"type": "ping"})
                    event = await conn.receive(self.turn)
            if isinstance(event, bytes):
                # PCM is untagged. Late frames from a cancelled turn must not leak through.
                if started and event:
                    self.last_audio = conn.last_used
                    size += len(event)
                    emitter.push(event)
            elif event.get("turn_id") == self.turn:
                if event["type"] == "audio.started":
                    started = True
                elif event["type"] == "turn.cancelled":
                    raise APIConnectionError("Breeze cancelled the active turn")
                elif event["type"] == "turn.done":
                    if not self.ending or not size or size % 2:
                        raise APIConnectionError("Breeze returned incomplete or missing audio")
                    return

    async def _finish(self) -> None:
        if self.conn is None:
            return
        assert self.reader is not None
        self.ending = True
        async with timeout_scope(self.timeout):
            await self.conn.socket.send_json({"type": "turn.end", "turn_id": self.turn})
        self.last_audio = time.monotonic()
        while not self.reader.done():
            remaining = self.timeout - (time.monotonic() - self.last_audio)
            if remaining <= 0:
                raise asyncio.TimeoutError
            await asyncio.wait((self.reader,), timeout=remaining)
        self.reader.result()
        self.reader = None
        self.pool.put(self.conn)
        self.conn = None

    async def _cancel(self) -> None:
        if self.conn is None or not self.reader or self.reader.done():
            return
        await utils.aio.cancel_and_wait(self.reader)
        self.reader = None
        try:
            async with timeout_scope(min(1.0, self.timeout)):
                await self.conn.socket.send_json({"type": "turn.cancel", "turn_id": self.turn})
        except (asyncio.TimeoutError, aiohttp.ClientError) as exc:
            logger.debug("Breeze turn cancellation failed (%s)", type(exc).__name__)
            return
        # The next turn may start immediately, without waiting for turn.cancelled.
        self.pool.put(self.conn)
        self.conn = None
