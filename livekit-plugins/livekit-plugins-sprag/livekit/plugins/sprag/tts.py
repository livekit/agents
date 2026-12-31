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
import json
import time
import weakref
from collections import deque
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import aiohttp

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    tokenize,
    tts,
    utils,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from ._utils import SPRAG_BASE_URL, connect_ws, resolve_api_key
from .log import logger
from .models import TTSModels

NUM_CHANNELS = 1

# the server closes a socket that leaves its pings unanswered for 60s
IDLE_SOCKET_MAX_AGE = 45
# the server ends a session after an hour
SOCKET_MAX_LIFETIME = 3000
_CLOSE_TIMEOUT = 2.0

# error codes that describe a transient server fault rather than a bad request
_RETRYABLE_ERROR_CODES = frozenset({"backend_error", "model_at_capacity"})
_RETRYABLE_CLOSE_CODES = frozenset({1000, 1001, 1006, 1011, 1012, 1013})

_SEGMENT_KEY = "segment_id"


@dataclass
class _TTSOptions:
    model: TTSModels | str
    voice: str
    tokenizer: tokenize.SentenceTokenizer


class TTS(tts.TTS):
    def __init__(
        self,
        *,
        model: TTSModels | str = "chorus",
        voice: str = "wade",
        sample_rate: int = 24000,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: str = SPRAG_BASE_URL,
        tokenizer: tokenize.SentenceTokenizer | None = None,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """
        Create a new instance of Sprag TTS.

        Speech streams over Sprag's streaming speech socket, which stays open across turns.

        Args:
            model: The Sprag speech model.
            voice: A voice the model lists, or the id of a voice you stored (``voice_...``).
            sample_rate: The output sample rate in Hz.
            api_key: Your Sprag API key. If not provided, will use the SPRAG_API_KEY
                environment variable.
            base_url: The Sprag API base URL.
            tokenizer: Splits streamed text into the sentences synthesized one at a time.
                Defaults to ``tokenize.blingfire.SentenceTokenizer()``.
            http_session: Optional aiohttp ClientSession to use for the WebSocket.
        """
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True),
            sample_rate=sample_rate,
            num_channels=NUM_CHANNELS,
        )
        self._api_key = resolve_api_key(api_key)
        self._ws_url = (
            base_url.rstrip("/").replace("https://", "wss://", 1).replace("http://", "ws://", 1)
        )
        self._opts = _TTSOptions(
            model=model,
            voice=voice,
            tokenizer=tokenizer or tokenize.blingfire.SentenceTokenizer(),
        )
        self._session = http_session
        self._streams = weakref.WeakSet[SynthesizeStream]()
        self._connected_at: dict[aiohttp.ClientWebSocketResponse, float] = {}
        self._closing: set[asyncio.Task[None]] = set()
        self._pool = utils.ConnectionPool[aiohttp.ClientWebSocketResponse](
            connect_cb=self._connect_ws,
            close_cb=self._close_ws,
            # a pooled socket is only read while synthesizing, so it cannot answer pings
            max_session_duration=IDLE_SOCKET_MAX_AGE,
            mark_refreshed_on_get=True,
        )

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "Sprag"

    async def _connect_ws(self, timeout: float) -> aiohttp.ClientWebSocketResponse:
        url = f"{self._ws_url}/audio/speech?{urlencode({'model': self._opts.model})}"
        ws = await connect_ws(
            self._ensure_session(),
            url,
            api_key=self._api_key,
            connect_timeout=timeout,
            timeout=aiohttp.ClientWSTimeout(ws_close=_CLOSE_TIMEOUT),
        )

        try:
            await asyncio.wait_for(self._configure(ws), timeout)
        except BaseException:
            await ws.close()
            raise
        self._connected_at[ws] = time.perf_counter()
        return ws

    async def _configure(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        output = {
            "voice": self._opts.voice,
            "format": {"type": "audio/pcm", "rate": self.sample_rate},
        }
        session = {"type": "realtime", "audio": {"output": output}}
        await ws.send_str(json.dumps({"type": "session.update", "session": session}))
        while True:
            data = await _receive_event(ws, timeout=None)
            if data["type"] == "session.updated":
                return
            if data["type"] == "error":
                raise _event_error(data)

    async def _close_ws(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        self._connected_at.pop(ws, None)
        await ws.close()

    def _close_soon(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        """Close a socket the pool dropped now, so the server stops serving it."""
        task = asyncio.create_task(self._close_ws(ws))
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)

    def _expired(self, ws: aiohttp.ClientWebSocketResponse) -> bool:
        connected_at = self._connected_at.get(ws)
        return connected_at is not None and time.perf_counter() - connected_at > SOCKET_MAX_LIFETIME

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    def update_options(
        self,
        *,
        model: NotGivenOr[TTSModels | str] = NOT_GIVEN,
        voice: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """
        Update the TTS options. Open connections are replaced on their next use.

        Args:
            model: The Sprag speech model.
            voice: A voice the model lists, or the id of a voice you stored (``voice_...``).
        """
        before = (self._opts.model, self._opts.voice)
        if is_given(model):
            self._opts.model = model
        if is_given(voice):
            self._opts.voice = voice
        if (self._opts.model, self._opts.voice) != before:
            self._pool.invalidate()

    def prewarm(self) -> None:
        self._pool.prewarm()

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> tts.ChunkedStream:
        return self._synthesize_with_stream(text, conn_options=conn_options)

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> SynthesizeStream:
        stream = SynthesizeStream(tts=self, conn_options=conn_options)
        self._streams.add(stream)
        return stream

    async def aclose(self) -> None:
        for stream in list(self._streams):
            await stream.aclose()

        self._streams.clear()
        await self._pool.aclose()
        await asyncio.gather(*self._closing, return_exceptions=True)


class SynthesizeStream(tts.SynthesizeStream):
    """Streams synthesis over a Sprag speech session, one sentence per response.

    Each sentence is sent as soon as the tokenizer produces it; the session queues
    responses and speaks them in order.
    """

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions):
        self._tts: TTS = tts
        self._tokenizer = tts._opts.tokenizer
        self._remaining_attempts = conn_options.max_retry + 1
        self._last_error: APIConnectionError | APIStatusError | None = None
        super().__init__(tts=tts, conn_options=conn_options)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        if self._in_recovery_check:
            self._remaining_attempts = min(self._remaining_attempts, 1)
        if self._remaining_attempts == 0:
            assert self._last_error is not None
            raise self._last_error
        self._remaining_attempts -= 1

        request_id = utils.shortuuid()
        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._tts.sample_rate,
            num_channels=NUM_CHANNELS,
            stream=True,
            mime_type="audio/pcm",
        )

        segments_ch = utils.aio.Chan[tokenize.SentenceStream]()

        async def _tokenize_input() -> None:
            input_stream = None
            async for input in self._input_ch:
                if isinstance(input, str):
                    if input_stream is None:
                        input_stream = self._tokenizer.stream()
                        segments_ch.send_nowait(input_stream)
                    input_stream.push_text(input)
                elif isinstance(input, self._FlushSentinel):
                    if input_stream:
                        input_stream.end_input()
                    input_stream = None

            if input_stream:
                input_stream.end_input()
            segments_ch.close()

        async def _run_segments() -> None:
            async for input_stream in segments_ch:
                await self._run_segment(input_stream, output_emitter)

        tasks = [
            asyncio.create_task(_tokenize_input()),
            asyncio.create_task(_run_segments()),
        ]
        try:
            await asyncio.gather(*tasks)
        except asyncio.TimeoutError:
            self._last_error = APITimeoutError()
            raise self._last_error from None
        except (APIStatusError, APIConnectionError) as e:
            self._last_error = e
            raise
        except Exception as e:
            self._last_error = APIConnectionError()
            raise self._last_error from e
        finally:
            await utils.aio.gracefully_cancel(*tasks)

    async def _acquire(self) -> aiohttp.ClientWebSocketResponse:
        pool = self._tts._pool
        while True:
            ws = await pool.get(timeout=self._conn_options.timeout)
            if not self._tts._expired(ws):
                break
            pool.remove(ws)
            self._tts._close_soon(ws)
        self._acquire_time = pool.last_acquire_time
        self._connection_reused = pool.last_connection_reused
        return ws

    async def _run_segment(
        self, input_stream: tokenize.SentenceStream, output_emitter: tts.AudioEmitter
    ) -> None:
        """Speak one segment, moving to a new socket when the current one drops.

        Once the segment has played audio, a drop sends every sentence that had produced
        no audio again on a new socket; the sentence that was playing is cut where the
        audio stopped. A drop before any audio is left to the framework's retry.
        """
        segment_id = utils.shortuuid()
        output_emitter.start_segment(segment_id=segment_id)
        # a queue, so cancelling a read on a dropped socket never loses a sentence
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def _pump() -> None:
            async for sentence in input_stream:
                if sentence.token.strip():
                    queue.put_nowait(sentence.token)
            queue.put_nowait(None)

        pump = asyncio.create_task(_pump())
        try:
            first = await queue.get()
            if first is None:
                output_emitter.end_segment()
                return
            state = _SegmentState(pending=[first])
            while state.pending or not state.exhausted:
                try:
                    await self._speak(segment_id, state, queue, output_emitter)
                    break
                except _Dropped as dropped:
                    self._last_error = dropped.error
                    if (
                        not dropped.error.retryable
                        or not state.spoke
                        or self._remaining_attempts == 0
                        or (not state.pending and state.exhausted)
                    ):
                        raise dropped.error from None
                    if not state.pending:
                        sentence = await queue.get()
                        if sentence is None:
                            raise dropped.error from None
                        state.pending.append(sentence)

                    attempt = self._conn_options.max_retry - self._remaining_attempts
                    self._remaining_attempts -= 1
                    logger.warning(
                        "Sprag speech connection dropped; resending unspoken sentences",
                        extra={"attempt": attempt + 1, "sentences": len(state.pending)},
                    )
                    await asyncio.sleep(self._conn_options._interval_for_retry(attempt))
        finally:
            await utils.aio.gracefully_cancel(pump)
        output_emitter.end_segment()

    async def _speak(
        self,
        segment_id: str,
        state: _SegmentState,
        queue: asyncio.Queue[str | None],
        output_emitter: tts.AudioEmitter,
    ) -> None:
        """Speak ``state.pending`` and then the queue on one socket until the input ends.

        Raises:
            _Dropped: The socket failed; ``state.pending`` then holds every sentence that
                produced no audio, in order.
        """
        try:
            ws = await self._acquire()
        except (APIStatusError, APIConnectionError) as e:
            raise _Dropped(e) from None
        except asyncio.TimeoutError:
            raise _Dropped(APITimeoutError()) from None
        except (aiohttp.ClientError, ConnectionError) as e:
            raise _Dropped(
                APIConnectionError(f"Sprag connection failed ({type(e).__name__})")
            ) from None

        pending = state.pending
        unstarted: deque[str] = deque()
        current: str | None = None
        current_spoke = False
        unfinished = 0
        send_done = False
        sent = asyncio.Event()

        async def _send() -> None:
            nonlocal unfinished, send_done
            while True:
                if pending:
                    text = pending.pop(0)
                elif state.exhausted:
                    break
                else:
                    queued = await queue.get()
                    if queued is None:
                        state.exhausted = True
                        break
                    text = queued
                self._mark_started()
                # recorded first: the response can start before the send returns
                unstarted.append(text)
                unfinished += 1
                sent.set()
                try:
                    await _request(ws, text, segment_id)
                except (aiohttp.ClientError, ConnectionError) as e:
                    raise _SocketLost(
                        APIConnectionError(f"Sprag connection failed ({type(e).__name__})")
                    ) from None
            send_done = True
            sent.set()

        async def _receive() -> None:
            nonlocal unfinished, current, current_spoke
            while True:
                if unfinished == 0:
                    if send_done:
                        return
                    sent.clear()
                    await sent.wait()
                    continue
                try:
                    data = await _receive_event(ws, timeout=self._conn_options.timeout)
                except (APIStatusError, APIConnectionError) as e:
                    raise _SocketLost(e) from None
                except asyncio.TimeoutError:
                    raise _SocketLost(APITimeoutError()) from None
                event_type = data["type"]
                if event_type == "response.created":
                    if _segment_of(data) == segment_id and unstarted:
                        current, current_spoke = unstarted.popleft(), False
                elif event_type == "response.output_audio.delta":
                    if current is not None:
                        current_spoke = state.spoke = True
                        output_emitter.push(base64.b64decode(data["delta"]))
                elif event_type == "response.done":
                    current = None
                    if _segment_of(data) != segment_id:
                        continue
                    response = data.get("response") or {}
                    status = response.get("status")
                    if status != "completed":
                        error = (response.get("status_details") or {}).get("error") or {}
                        raise APIStatusError(
                            f"Sprag speech response ended as {status}",
                            status_code=-1,
                            body=str(data),
                            retryable=error.get("code") in _RETRYABLE_ERROR_CODES,
                        )
                    unfinished -= 1
                elif event_type == "error":
                    raise _event_error(data)

        tasks = [asyncio.create_task(_send()), asyncio.create_task(_receive())]
        try:
            await asyncio.gather(*tasks)
        except _SocketLost as lost:
            await utils.aio.gracefully_cancel(*tasks)
            self._tts._pool.remove(ws)
            self._tts._close_soon(ws)
            unspoken = [current] if current is not None and not current_spoke else []
            state.pending = unspoken + list(unstarted) + pending
            raise _Dropped(lost.error) from None
        except BaseException:
            # an interrupted socket may still hold queued responses, so it is never reused
            self._tts._pool.remove(ws)
            self._tts._close_soon(ws)
            raise
        else:
            self._tts._pool.put(ws)
        finally:
            await utils.aio.gracefully_cancel(*tasks)


@dataclass
class _SegmentState:
    """Sentences of one segment still to be spoken, carried across sockets."""

    pending: list[str]
    exhausted: bool = False
    spoke: bool = False


class _SocketLost(Exception):
    """Raised inside a socket's tasks when the socket itself fails."""

    def __init__(self, error: APIConnectionError | APIStatusError) -> None:
        super().__init__(str(error))
        self.error = error


class _Dropped(Exception):
    """Raised by ``_speak`` when its socket failed with sentences still unspoken."""

    def __init__(self, error: APIConnectionError | APIStatusError) -> None:
        super().__init__(str(error))
        self.error = error


async def _request(ws: aiohttp.ClientWebSocketResponse, text: str, segment_id: str) -> None:
    item = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": text}],
    }
    create = {"type": "response.create", "response": {"metadata": {_SEGMENT_KEY: segment_id}}}
    await ws.send_str(json.dumps({"type": "conversation.item.create", "item": item}))
    await ws.send_str(json.dumps(create))


def _segment_of(data: dict[str, Any]) -> str:
    metadata = (data.get("response") or {}).get("metadata") or {}
    segment_id = metadata.get(_SEGMENT_KEY)
    if not isinstance(segment_id, str):
        raise APIStatusError(
            "Sprag response is missing its segment_id metadata",
            status_code=-1,
            body=str(data),
            retryable=False,
        )
    return segment_id


async def _receive_event(
    ws: aiohttp.ClientWebSocketResponse, *, timeout: float | None
) -> dict[str, Any]:
    while True:
        msg = await ws.receive(timeout=timeout)
        if msg.type == aiohttp.WSMsgType.TEXT:
            data: dict[str, Any] = json.loads(msg.data)
            return data
        if msg.type in (
            aiohttp.WSMsgType.CLOSED,
            aiohttp.WSMsgType.CLOSE,
            aiohttp.WSMsgType.CLOSING,
        ):
            code = ws.close_code
            raise APIStatusError(
                "Sprag connection closed unexpectedly",
                status_code=code or -1,
                body=f"{msg.data=} {msg.extra=}",
                retryable=code is None or code in _RETRYABLE_CLOSE_CODES,
            )
        if msg.type == aiohttp.WSMsgType.ERROR:
            raise APIConnectionError(f"Sprag connection failed ({type(msg.data).__name__})")
        logger.debug("ignoring Sprag message of type %s", msg.type)


def _event_error(data: dict[str, Any]) -> APIStatusError:
    error = data.get("error") or {}
    return APIStatusError(
        error.get("message", "unknown Sprag error"),
        status_code=-1,
        body=str(data),
        retryable=error.get("code") in _RETRYABLE_ERROR_CODES,
    )
