from __future__ import annotations

import asyncio
import math
import re
import sys
import time
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import aiohttp
from async_timeout import timeout as timeout_scope

from livekit.agents import APIConnectionError, APIStatusError, APITimeoutError, tokenize, tts, utils
from livekit.agents.types import APIConnectOptions

from ._text import scheduled_segments, take_prefix, utf8_chunks

if TYPE_CHECKING:
    from .tts import TTS


_PROTOCOL = "breeze-realtime-v1"


class RealtimeConnection:
    """Reuse a public Breeze session for a serial sequence of turns."""

    def __init__(
        self,
        socket: aiohttp.ClientWebSocketResponse,
        ready: dict[str, Any],
        options: dict[str, Any],
    ) -> None:
        self.socket = socket
        self.options = options
        self.max_append_bytes: int = ready.get("max_append_bytes", 2048)
        self.max_characters: int = ready.get("max_turn_characters", 1000)
        if any(
            type(limit) is not int or limit <= 0
            for limit in (
                self.max_append_bytes,
                self.max_characters,
            )
        ):
            raise APIConnectionError("Invalid Breeze realtime text limits")
        try:
            self.idle_timeout = float(ready.get("inactivity_timeout_seconds", 30))
            lifetime = float(ready.get("max_session_seconds", 1800))
        except (TypeError, ValueError, OverflowError):
            raise APIConnectionError("Invalid Breeze realtime session timeout") from None
        if any(not math.isfinite(limit) or limit <= 0 for limit in (self.idle_timeout, lifetime)):
            raise APIConnectionError("Invalid Breeze realtime session timeout")
        expires_at = ready.get("expires_at")
        if expires_at is not None:
            try:
                deadline = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
                lifetime = min(lifetime, (deadline - datetime.now(timezone.utc)).total_seconds())
            except (AttributeError, TypeError, ValueError, OverflowError):
                raise APIConnectionError("Invalid Breeze realtime session expiry") from None
        self.expires = time.monotonic() + min(600, lifetime)
        self.last_used = time.monotonic()

    @classmethod
    async def connect(
        cls, provider: TTS, voice: str, options: dict[str, Any], timeout: float
    ) -> RealtimeConnection:
        from .tts import _raise_for_status

        url = f"{provider._base_url}/v1/text-to-speech/{quote(voice, safe='')}/realtime-sessions"
        http = provider._http_session()
        async with http.post(
            url,
            headers=provider._headers,
            json={**options, "output_format": "pcm"},
            timeout=aiohttp.ClientTimeout(total=timeout),
            allow_redirects=False,
        ) as response:
            if response.status != 200 and response.status != 201:
                await _raise_for_status(response, timeout)
            try:
                credentials = await response.json()
            except ValueError:
                raise APIConnectionError("Invalid Breeze realtime session response") from None

        if not isinstance(credentials, dict):
            raise APIConnectionError("Invalid Breeze realtime session response")
        direct = credentials.get("direct_websocket_url")
        websocket_url = direct or credentials.get("websocket_url")
        secret = credentials.get("client_secret")
        if not isinstance(websocket_url, str) or not websocket_url:
            raise APIConnectionError("Breeze realtime session did not provide a WebSocket URL")
        if direct and (not isinstance(secret, str) or not secret):
            raise APIConnectionError("Breeze realtime session did not provide a client secret")
        socket = await http.ws_connect(
            websocket_url,
            protocols=(_PROTOCOL, f"breeze-realtime-token.{secret}") if direct else (_PROTOCOL,),
            timeout=aiohttp.ClientWSTimeout(ws_close=2),
            headers={"User-Agent": provider._headers["User-Agent"]},
        )
        try:
            if socket.protocol != _PROTOCOL:
                raise APIConnectionError("Breeze did not negotiate the realtime subprotocol")
            async with timeout_scope(timeout):
                ready = await cls.receive(socket)
            if not isinstance(ready, dict) or ready.get("type") != "session.ready":
                raise APIConnectionError("Breeze realtime session did not send session.ready")
            return cls(socket, ready, options)
        except BaseException:
            await socket.close()
            raise

    def reusable(self) -> bool:
        now = time.monotonic()
        return (
            not self.socket.closed
            and now < self.expires - 2
            and now < self.last_used + self.idle_timeout - 2
        )

    @staticmethod
    async def receive(socket: aiohttp.ClientWebSocketResponse) -> bytes | dict[str, Any]:
        message = await socket.receive()
        if message.type == aiohttp.WSMsgType.BINARY:
            return bytes(message.data)
        if message.type != aiohttp.WSMsgType.TEXT:
            raise APIConnectionError("Breeze realtime connection closed")
        try:
            event = message.json()
        except ValueError:
            raise APIConnectionError("Invalid Breeze realtime JSON") from None
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise APIConnectionError("Invalid Breeze realtime event")
        if event.get("type") == "error":
            code = event.get("code")
            error_types = {
                "AUTH_REQUIRED": (401, False),
                # The next attempt creates a new session with fresh credentials.
                "AUTH_SESSION_EXPIRED": (502, True),
                "VALIDATION_ERROR": (400, False),
                "BAD_REQUEST": (400, False),
                "RESOURCE_NOT_FOUND": (404, False),
                "BILLING_INSUFFICIENT_CREDITS": (402, False),
                "API_KEY_CREDIT_LIMIT_EXCEEDED": (402, False),
                "RATE_LIMITED": (429, True),
                "GENERATION_CONCURRENCY_EXCEEDED": (429, True),
                "GENERATION_CAPACITY_EXCEEDED": (429, True),
                "UPSTREAM_TIMEOUT": (504, True),
            }
            known_code = code if isinstance(code, str) and code in error_types else None
            status, retryable = error_types.get(known_code or "", (502, True))
            retry_after = 0.0
            meta = event.get("meta")
            if isinstance(meta, dict):
                seconds = meta.get("retry_after_seconds")
                milliseconds = meta.get("retry_after_ms")
                if (
                    isinstance(seconds, (int, float))
                    and not isinstance(seconds, bool)
                    and 0 < seconds <= sys.float_info.max
                ):
                    retry_after = float(seconds)
                elif (
                    isinstance(milliseconds, (int, float))
                    and not isinstance(milliseconds, bool)
                    and 0 < milliseconds <= sys.float_info.max
                ):
                    retry_after = milliseconds / 1000
            raise APIStatusError(
                f"Breeze realtime error: {known_code or 'UNKNOWN'}",
                status_code=status,
                body={"code": known_code, "retry_after": retry_after},
                retryable=retryable,
            )
        return event

    async def send(self, kind: str, **fields: str) -> None:
        await self.socket.send_json({"type": kind, **fields})

    async def receive_event(self, timeout: float) -> bytes | dict[str, Any]:
        # During an open turn the LLM may pause; probe instead of timing out healthy input.
        try:
            async with timeout_scope(min(10, self.idle_timeout / 3)):
                event = await self.receive(self.socket)
        except asyncio.TimeoutError:
            async with timeout_scope(min(5, timeout)):
                await self.send("ping")
                event = await self.receive(self.socket)
        self.last_used = time.monotonic()
        if isinstance(event, dict) and event["type"] == "session.expiring":
            self.expires = self.last_used
        return event

    async def probe(self, timeout: float) -> None:
        async with timeout_scope(timeout):
            await self.send("ping")
            while True:
                event = await self.receive_event(timeout)
                if isinstance(event, dict) and event["type"] == "pong":
                    return

    async def update(self, instructions: str, timeout: float) -> None:
        async with timeout_scope(timeout):
            await self.send("session.update", instructions=instructions)
            while True:
                event = await self.receive(self.socket)
                if isinstance(event, dict) and event["type"] == "session.updated":
                    if event.get("instructions") != instructions:
                        raise APIConnectionError(
                            "Breeze did not confirm the requested instructions", retryable=False
                        )
                    self.options = {**self.options, "instructions": instructions}
                    self.last_used = time.monotonic()
                    return

    async def close(self) -> None:
        await self.socket.close()


class RealtimeStream(tts.SynthesizeStream):
    def __init__(
        self, provider: TTS, voice: str, options: dict[str, Any], conn_options: APIConnectOptions
    ) -> None:
        super().__init__(tts=provider, conn_options=conn_options)
        self.provider = provider
        self.voice = voice
        self.options = options

    async def _run(self, emitter: tts.AudioEmitter) -> None:
        self._wire: RealtimeConnection | None = None
        self._turn: str | None = None
        self._reader: asyncio.Task[str] | None = None
        self._discard_audio = False
        self._chars = 0
        self._submitted = False
        self._start_retries = 0
        timeout = self._conn_options.timeout
        try:
            async with self.provider._realtime_lock:
                try:
                    await self._synthesize(emitter, timeout)
                except asyncio.CancelledError:
                    if self._turn:
                        await self._cancel_turn(timeout)
                    raise
                except BaseException:
                    await self.provider._close_realtime()
                    raise
                finally:
                    if self._reader:
                        self._reader.cancel()
                        await asyncio.gather(self._reader, return_exceptions=True)
        except asyncio.TimeoutError as error:
            raise APITimeoutError(
                "Breeze realtime timed out", retryable=not self._submitted
            ) from error
        except aiohttp.WSServerHandshakeError as error:
            raise APIStatusError(
                f"Breeze realtime handshake returned HTTP {error.status}",
                status_code=error.status,
                retryable=not self._submitted
                and (error.status in (408, 429) or error.status >= 500),
            ) from None
        except aiohttp.ClientError:
            raise APIConnectionError(
                "Breeze realtime connection failed", retryable=not self._submitted
            ) from None
        except (APIConnectionError, APIStatusError) as error:
            if isinstance(error, APIStatusError) and isinstance(error.body, dict):
                self.provider._retry_at = max(
                    self.provider._retry_at,
                    asyncio.get_running_loop().time() + error.body.get("retry_after", 0),
                )
            if self._submitted:
                error.retryable = False
            if (
                isinstance(error, APIStatusError)
                and error.retryable
                and isinstance(error.body, dict)
            ):
                delay = error.body.get("retry_after", 0)
                if delay > timeout:
                    error.retryable = False
                elif delay > 0:
                    await asyncio.sleep(delay)
            raise

    async def _synthesize(self, emitter: tts.AudioEmitter, timeout: float) -> None:
        request_id = utils.shortuuid()
        emitter.initialize(
            request_id=request_id,
            sample_rate=24000,
            num_channels=1,
            mime_type="audio/pcm",
            frame_size_ms=20,
            stream=True,
        )
        segment = False
        if self.provider._input_chunk_length_schedule is not None:
            source = scheduled_segments(self._input_ch, self.provider._input_chunk_length_schedule)
        else:
            source = self._sentences()
        async with aclosing(source) as texts:
            while True:
                try:
                    text = await self._next_text(texts)
                except StopAsyncIteration:
                    break
                if text is None:
                    await self._finish_turn(timeout)
                    if segment:
                        emitter.end_segment()
                        segment = False
                else:
                    if not segment:
                        emitter.start_segment(segment_id=utils.shortuuid())
                        segment = True
                    await self._append(text, emitter, timeout)
        await self._finish_turn(timeout)
        if segment:
            emitter.end_segment()

    async def _sentences(self) -> AsyncGenerator[str | None, None]:
        output = utils.aio.Chan[str | None]()

        async def feed() -> None:
            tokenizer = tokenize.blingfire.SentenceTokenizer(min_sentence_len=1)
            stream = tokenizer.stream()
            pending = ""

            async def forward() -> None:
                nonlocal pending
                async for event in stream:
                    # The tokenizer normalizes whitespace, including when flushing short
                    # sentences. Use its boundaries while sending only original text.
                    words = event.token.split()
                    if not words:
                        continue
                    match = re.match(r"\s*" + r"\s*".join(map(re.escape, words)) + r"\s*", pending)
                    if match is None:
                        raise APIConnectionError(
                            "Breeze sentence boundary does not match the input", retryable=False
                        )
                    output.send_nowait(pending[: match.end()])
                    pending = pending[match.end() :]
                if pending.strip():
                    raise APIConnectionError(
                        "Breeze sentence tokenizer left unconsumed input", retryable=False
                    )

            forward_task = asyncio.create_task(forward())
            try:
                async for data in self._input_ch:
                    if isinstance(data, str):
                        pending += data
                        stream.push_text(data)
                    else:
                        stream.end_input()
                        await forward_task
                        await stream.aclose()
                        pending = ""
                        output.send_nowait(None)
                        stream = tokenizer.stream()
                        forward_task = asyncio.create_task(forward())
                stream.end_input()
                await forward_task
            finally:
                await utils.aio.cancel_and_wait(forward_task)
                await stream.aclose()
                output.close()

        task = asyncio.create_task(feed())
        try:
            async for text in output:
                yield text
            await task
        finally:
            await utils.aio.cancel_and_wait(task)

    async def _next_text(self, texts: AsyncIterator[str | None]) -> str | None:
        pending = asyncio.ensure_future(anext(texts))
        try:
            if self._reader is not None:
                done, _ = await asyncio.wait(
                    (pending, self._reader), return_when=asyncio.FIRST_COMPLETED
                )
                if self._reader in done:
                    self._reader.result()
                    raise APIConnectionError("Breeze ended the turn before input finished")
            return await pending
        finally:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)

    async def _append(self, text: str, emitter: tts.AudioEmitter, timeout: float) -> None:
        while text:
            if self._reader and self._reader.done():
                self._reader.result()
                raise APIConnectionError("Breeze ended the turn before input finished")
            if not self._wire or (self._turn is None and not self._wire.reusable()):
                self._wire = await self._acquire_connection(timeout)
            wire = self._wire
            limit = min(wire.max_characters, self.provider._max_characters)
            if self._turn and self._chars + len(text) > limit:
                await self._finish_turn(timeout)
                continue
            part, text = take_prefix(text, limit)
            if not part.strip() and not self._turn:
                continue
            async with timeout_scope(timeout):
                if not self._turn:
                    self._mark_started()
                    await self._start_turn(wire, timeout)
                    self._chars = 0
                    self._last_frame = asyncio.get_running_loop().time()
                    assert self._turn is not None
                    self._reader = asyncio.create_task(
                        self._receive_turn(wire, self._turn, emitter)
                    )
                for chunk in utf8_chunks(part, wire.max_append_bytes):
                    await wire.send("text.append", text=chunk)
                self._chars += len(part)
                if part.strip():
                    await wire.send("text.flush")

    async def _acquire_connection(self, timeout: float) -> RealtimeConnection:
        attempt = 0
        while True:
            try:
                return await self.provider._get_realtime(self.voice, self.options, timeout)
            except (
                APIConnectionError,
                APIStatusError,
                aiohttp.ClientError,
                asyncio.TimeoutError,
            ) as error:
                # Before the first turn, core owns retries. After a completed turn, retry
                # only this idle connection setup: core must not replay the spoken prefix.
                if not self._submitted or attempt >= self._conn_options.max_retry:
                    raise
                if isinstance(error, (APIConnectionError, APIStatusError)) and not error.retryable:
                    raise
                if isinstance(error, aiohttp.WSServerHandshakeError) and not (
                    error.status in (408, 429) or error.status >= 500
                ):
                    raise
                delay = self._conn_options._interval_for_retry(attempt)
                if isinstance(error, APIStatusError) and isinstance(error.body, dict):
                    delay = max(delay, error.body.get("retry_after", 0))
                if delay > timeout:
                    raise
                attempt += 1
                await asyncio.sleep(delay)

    async def _start_turn(self, wire: RealtimeConnection, timeout: float) -> None:
        # Wait for admission before sending text. Only an explicitly rejected start is safe
        # to retry; an uncertain write or an accepted turn must never replay the reply.
        while True:
            self._turn = utils.shortuuid()
            self._submitted = True
            try:
                await wire.send("turn.start", turn_id=self._turn)
                while True:
                    event = await wire.receive_event(timeout)
                    if isinstance(event, dict) and event["type"] == "turn.started":
                        if event.get("turn_id") != self._turn:
                            raise APIConnectionError("Breeze acknowledged an unexpected turn")
                        return
            except APIStatusError as error:
                body = error.body if isinstance(error.body, dict) else {}
                if body.get("code") != "GENERATION_CONCURRENCY_EXCEEDED":
                    raise
                self._turn = None
                delay = max(
                    body.get("retry_after", 0),
                    self._conn_options._interval_for_retry(self._start_retries),
                )
                if self._start_retries >= self._conn_options.max_retry or delay > timeout:
                    error.retryable = False
                    raise
                self._start_retries += 1
                await asyncio.sleep(delay)

    async def _receive_turn(
        self, wire: RealtimeConnection, turn_id: str, emitter: tts.AudioEmitter
    ) -> str:
        loop = asyncio.get_running_loop()
        first_audio_deadline = loop.time() + self._conn_options.timeout
        received_audio = False
        audio_bytes = 0
        while True:
            if not received_audio:
                async with timeout_scope(max(0, first_audio_deadline - loop.time())):
                    event = await wire.receive_event(self._conn_options.timeout)
            else:
                event = await wire.receive_event(self._conn_options.timeout)
            if isinstance(event, bytes):
                audio_bytes += len(event)
                if event:
                    received_audio = True
                    self._last_frame = loop.time()
                if event and not self._discard_audio:
                    emitter.push(event)
            elif (
                event["type"] in {"turn.done", "turn.cancelled"} and event.get("turn_id") == turn_id
            ):
                if not self._discard_audio and event["type"] == "turn.done" and not received_audio:
                    raise APIConnectionError("Breeze returned no audio for the turn")
                if not self._discard_audio and audio_bytes % 2:
                    raise APIConnectionError("Breeze returned an incomplete PCM sample")
                return str(event["type"])

    async def _finish_turn(self, timeout: float) -> None:
        if self._turn is None:
            return
        wire, reader = self._wire, self._reader
        if wire is None or reader is None:
            raise APIConnectionError("Breeze realtime turn was not started")
        async with timeout_scope(timeout):
            await wire.send("turn.end")
        loop = asyncio.get_running_loop()
        self._last_frame = loop.time()
        while not reader.done():
            remaining = timeout - (loop.time() - self._last_frame)
            if remaining <= 0:
                raise asyncio.TimeoutError
            await asyncio.wait((reader,), timeout=remaining)
        result = reader.result()
        wire.last_used = time.monotonic()
        self._turn = None
        self._reader = None
        if result != "turn.done":
            raise APIConnectionError("Breeze cancelled the turn before synthesis completed")

    async def _cancel_turn(self, timeout: float) -> None:
        self._discard_audio = True
        wire, reader = self._wire, self._reader
        if wire is None or reader is None:
            await self.provider._close_realtime()
            return
        try:
            if not reader.done():
                async with timeout_scope(min(2, timeout)):
                    await wire.send("turn.cancel")
                    await asyncio.shield(reader)
            reader.result()
            wire.last_used = time.monotonic()
        except (
            APIConnectionError,
            APIStatusError,
            aiohttp.ClientError,
            asyncio.TimeoutError,
            ValueError,
        ):
            await self.provider._close_realtime()
