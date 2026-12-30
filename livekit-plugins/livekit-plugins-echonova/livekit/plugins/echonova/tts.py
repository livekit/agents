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

"""EchoNova text-to-speech.

Synthesis uses ``WS /v1/text-to-speech/stream``. Wire contract, per request:

    client -> server   {"type": "synthesize", "requestId", "text" (1-500 chars), "voiceId", ...}
    server -> client   {"type": "start", "requestId", "sampleRate", "encoding", "channels"}
    server -> client   binary frames: 16-bit PCM, mono (no request id)
    server -> client   {"type": "done", "requestId", "characters", "creditsConsumed", ...}

A socket runs one synthesis at a time, and a new ``synthesize`` cancels the running
one, so text is sent sentence by sentence, each after the previous ``done``. To stop
early the client sends ``{"type": "cancel"}`` and drops audio until ``cancelled``.
Sockets are pooled and reused across streams.

See https://echonova.ai/docs/reference/tts-stream.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import weakref
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import aiohttp

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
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
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from . import _utils
from .log import logger
from .models import (
    DEFAULT_TTS_SAMPLE_RATE,
    DEFAULT_VOICE_ID,
    MAX_TTS_TEXT_CHARACTERS,
    TTS_MODEL,
    TTSExpressiveness,
    TTSNumSteps,
)

STREAM_PATH = "/v1/text-to-speech/stream"
VOICES_PATH = "/v1/text-to-speech/voices"

# The server closes a socket after 120 s without a frame. An idle pooled socket is
# retired before that rather than kept alive, since every open socket holds one of
# the workspace's concurrent streams.
_POOL_IDLE_TIMEOUT = 90.0
# Bounds the wait for `cancelled` after an interruption: a socket that does not
# answer must not hold up the barge-in that is waiting on this teardown.
_CANCEL_DRAIN_TIMEOUT = 0.5
# `upstream_error` leaves the socket open and asks for the text again.
_UPSTREAM_RESENDS = 1

_CANCEL = json.dumps({"type": "cancel"})
_SOCKET_KEPT_ERRORS = frozenset(("validation_failed", "voice_not_found", "voice_withdrawn"))
_NUM_STEPS = (16, 32, 48, 64, 128)


@dataclass
class _TTSOptions:
    voice: str
    speed: float
    cfg: float
    num_steps: TTSNumSteps | int
    normalize: bool
    tashkeel: bool
    expressiveness: TTSExpressiveness | int

    def validate(self) -> None:
        if not isinstance(self.voice, str) or not self.voice:
            raise ValueError("voice must be a voice id from list_voices()")
        if not 0.5 <= self.speed <= 2.0:
            raise ValueError("speed must be between 0.5 and 2.0")
        if not 1.0 <= self.cfg <= 5.0:
            raise ValueError("cfg must be between 1 and 5")
        if self.num_steps not in _NUM_STEPS:
            raise ValueError(f"num_steps must be one of {', '.join(map(str, _NUM_STEPS))}")
        if self.expressiveness not in (0, 1, 2, 3):
            raise ValueError("expressiveness must be 0, 1, 2 or 3")

    def synthesize_message(self, request_id: str, text: str) -> str:
        return json.dumps(
            {
                "type": "synthesize",
                "requestId": request_id,
                "text": text,
                "voiceId": self.voice,
                "speed": self.speed,
                "cfg": self.cfg,
                "numSteps": self.num_steps,
                "normalize": self.normalize,
                "tashkeel": self.tashkeel,
                "expressiveness": self.expressiveness,
            },
            ensure_ascii=False,
        )


@dataclass(frozen=True)
class Voice:
    """A voice from ``GET /v1/text-to-speech/voices``.

    The dialect is a property of the voice, so pick the voice that speaks the dialect
    you want and pass its :attr:`id` as ``voice``.
    """

    id: str
    """The id to pass as ``voice``."""
    name: str
    """The unique voice name, for example ``ae_ahmed``."""
    display_name: str
    """The name to show to people, for example ``Ahmed``."""
    language: str
    """``"ar"`` or ``"en"``."""
    gender: str
    """For example ``"Male"`` or ``"Female"``."""


class TTS(tts.TTS):
    """EchoNova text-to-speech, with Arabic dialect and English voices.

    Streaming input is split into sentences, and each sentence is synthesized in
    turn over a pooled WebSocket. Audio is 16-bit mono PCM at the rate the server
    reports (24 kHz today).

    Args:
        voice: Voice id. The voice sets the dialect (Egyptian, Gulf, Levantine,
            Fusha, English, ...); see :meth:`list_voices`. Defaults to ``fu_ayman``, a
            Fusha voice.
        speed: Speaking rate, 0.5-2.0. Defaults to 1.0.
        cfg: Guidance strength, 1-5. Higher follows the voice more closely.
            Defaults to 2.0.
        num_steps: Synthesis steps: 16, 32, 48, 64 or 128. More steps are slower
            and smoother. Defaults to 48.
        normalize: Spell out numbers, dates and symbols before reading. Defaults
            to True.
        tashkeel: Add Arabic diacritics before reading (Fusha voices only).
            Defaults to False.
        expressiveness: How strongly emotions tagged in the text are performed,
            0-3. Defaults to 0.
        tokenizer: Sentence tokenizer for streamed text. Defaults to
            ``livekit.agents.tokenize.blingfire.SentenceTokenizer``.
        text_pacing: Batch sentences while earlier audio is still playing, to send
            fewer, longer requests. ``True`` uses the default
            ``tts.SentenceStreamPacer``. Defaults to False.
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
        voice: str = DEFAULT_VOICE_ID,
        speed: float = 1.0,
        cfg: float = 2.0,
        num_steps: TTSNumSteps = 48,
        normalize: bool = True,
        tashkeel: bool = False,
        expressiveness: TTSExpressiveness = 0,
        tokenizer: NotGivenOr[tokenize.SentenceTokenizer] = NOT_GIVEN,
        text_pacing: tts.SentenceStreamPacer | bool = False,
        api_key: str | None = None,
        base_url: str | None = None,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True),
            sample_rate=DEFAULT_TTS_SAMPLE_RATE,
            num_channels=1,
        )
        self._opts = _TTSOptions(
            voice=voice,
            speed=speed,
            cfg=cfg,
            num_steps=num_steps,
            normalize=normalize,
            tashkeel=tashkeel,
            expressiveness=expressiveness,
        )
        self._opts.validate()
        self._api_key = _utils.resolve_api_key(api_key)
        self._base_url = _utils.resolve_base_url(base_url)
        self._session = http_session
        self._pool = utils.ConnectionPool[aiohttp.ClientWebSocketResponse](
            connect_cb=self._connect_ws,
            close_cb=self._close_ws,
            max_session_duration=_POOL_IDLE_TIMEOUT,
            mark_refreshed_on_get=True,
        )
        self._streams = weakref.WeakSet[ChunkedStream | SynthesizeStream]()
        self._sentence_tokenizer = (
            tokenizer if is_given(tokenizer) else tokenize.blingfire.SentenceTokenizer()
        )
        self._stream_pacer: tts.SentenceStreamPacer | None = None
        if text_pacing is True:
            self._stream_pacer = tts.SentenceStreamPacer()
        elif isinstance(text_pacing, tts.SentenceStreamPacer):
            self._stream_pacer = text_pacing

    @property
    def model(self) -> str:
        """The model name, ``"echonova-tts"``."""
        return TTS_MODEL

    @property
    def provider(self) -> str:
        """The provider name, ``"EchoNova"``."""
        return "EchoNova"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    async def _connect_ws(self, timeout: float) -> aiohttp.ClientWebSocketResponse:
        try:
            return await asyncio.wait_for(
                self._ensure_session().ws_connect(
                    _utils.ws_url(self._base_url, STREAM_PATH),
                    headers=_utils.auth_headers(self._api_key),
                ),
                timeout,
            )
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except aiohttp.WSServerHandshakeError as e:
            raise _utils.handshake_error("TTS", e.status) from None
        except Exception as e:
            raise APIConnectionError(type(e).__name__) from None

    async def _close_ws(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        await ws.close()

    async def _acquire(self, timeout: float) -> tuple[aiohttp.ClientWebSocketResponse, float, bool]:
        """Get an open pooled socket, with its acquire time and whether it was reused."""
        while True:
            ws = await self._pool.get(timeout=timeout)
            # Read right after get(), with no await in between: the pool shares these.
            acquire_time, reused = self._pool.last_acquire_time, self._pool.last_connection_reused
            if not ws.closed:
                return ws, acquire_time, reused
            self._pool.remove(ws)

    def prewarm(self) -> None:
        """Open a pooled connection ahead of the first synthesis."""
        self._pool.prewarm()

    def update_options(
        self,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        speed: NotGivenOr[float] = NOT_GIVEN,
        cfg: NotGivenOr[float] = NOT_GIVEN,
        num_steps: NotGivenOr[TTSNumSteps] = NOT_GIVEN,
        normalize: NotGivenOr[bool] = NOT_GIVEN,
        tashkeel: NotGivenOr[bool] = NOT_GIVEN,
        expressiveness: NotGivenOr[TTSExpressiveness] = NOT_GIVEN,
    ) -> None:
        """Update synthesis options for streams created afterwards.

        Options left unset keep their value. The update is atomic: if any value is
        invalid, nothing changes.

        Args:
            voice: Voice id; see :meth:`list_voices`.
            speed: Speaking rate, 0.5-2.0.
            cfg: Guidance strength, 1-5.
            num_steps: Synthesis steps: 16, 32, 48, 64 or 128.
            normalize: Spell out numbers, dates and symbols before reading.
            tashkeel: Add Arabic diacritics before reading (Fusha voices only).
            expressiveness: How strongly tagged emotions are performed, 0-3.

        Raises:
            ValueError: If a value is out of range.
        """
        updated = replace(self._opts)
        if is_given(voice):
            updated.voice = voice
        if is_given(speed):
            updated.speed = speed
        if is_given(cfg):
            updated.cfg = cfg
        if is_given(num_steps):
            updated.num_steps = num_steps
        if is_given(normalize):
            updated.normalize = normalize
        if is_given(tashkeel):
            updated.tashkeel = tashkeel
        if is_given(expressiveness):
            updated.expressiveness = expressiveness
        updated.validate()
        self._opts = updated

    async def list_voices(self) -> list[Voice]:
        """List the active voices from ``GET /v1/text-to-speech/voices``.

        Returns:
            The voices, newest first.

        Raises:
            APIStatusError: If the request is refused.
            APIConnectionError: If the request fails.
        """
        try:
            async with self._ensure_session().get(
                _utils.http_url(self._base_url, VOICES_PATH),
                headers=_utils.auth_headers(self._api_key),
                timeout=aiohttp.ClientTimeout(total=DEFAULT_API_CONNECT_OPTIONS.timeout),
            ) as resp:
                body = await resp.text()
                if resp.status >= 300:
                    raise _utils.error_from_response("TTS", resp.status, body)
                try:
                    payload = json.loads(body)
                except ValueError:
                    raise APIError("EchoNova returned invalid JSON", retryable=False) from None
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except APIError:
            raise
        except Exception as e:
            raise APIConnectionError(type(e).__name__) from None

        items = _utils.unwrap_envelope(payload).get("items")
        voices: list[Voice] = []
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            name = str(item.get("name") or "")
            voices.append(
                Voice(
                    id=str(item["id"]),
                    name=name,
                    display_name=str(item.get("displayName") or name),
                    language=str(item.get("language") or ""),
                    gender=str(item.get("gender") or ""),
                )
            )
        return voices

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        """Synthesize a complete text over the same pooled WebSocket as streams.

        Args:
            text: The text to speak. Text over 500 characters is split.
            conn_options: Connection and retry options.
        """
        stream = ChunkedStream(tts=self, input_text=text, conn_options=conn_options)
        self._streams.add(stream)
        return stream

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> SynthesizeStream:
        """Open a stream that synthesizes text as it is pushed, sentence by sentence.

        Args:
            conn_options: Connection and retry options.
        """
        stream = SynthesizeStream(tts=self, conn_options=conn_options)
        self._streams.add(stream)
        return stream

    async def aclose(self) -> None:
        """Close every stream and pooled connection."""
        for stream in list(self._streams):
            await stream.aclose()
        self._streams.clear()
        await self._pool.aclose()


class ChunkedStream(tts.ChunkedStream):
    """Synthesizes one complete text."""

    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        runner = _RequestRunner(self, output_emitter, streaming=False, mark_started=lambda: None)
        try:
            for chunk in _utils.split_text(
                self._input_text, max_characters=MAX_TTS_TEXT_CHARACTERS
            ):
                await runner.synthesize(chunk)
            runner.finish()
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except APIError:
            raise
        except Exception as e:
            raise APIConnectionError(type(e).__name__) from e


class SynthesizeStream(tts.SynthesizeStream):
    """Synthesizes pushed text sentence by sentence, one request at a time."""

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        runner = _RequestRunner(
            self, output_emitter, streaming=True, mark_started=self._mark_started
        )
        sentence_stream = self._tts._sentence_tokenizer.stream()
        if self._tts._stream_pacer:
            sentence_stream = self._tts._stream_pacer.wrap(
                sent_stream=sentence_stream, audio_emitter=output_emitter
            )

        async def input_task() -> None:
            async for data in self._input_ch:
                if isinstance(data, self._FlushSentinel):
                    sentence_stream.flush()
                    continue
                sentence_stream.push_text(data)
            sentence_stream.end_input()

        async def synthesis_task() -> None:
            async for ev in sentence_stream:
                for chunk in _utils.split_text(ev.token, max_characters=MAX_TTS_TEXT_CHARACTERS):
                    await runner.synthesize(chunk)
            runner.finish()

        tasks = [asyncio.create_task(input_task()), asyncio.create_task(synthesis_task())]
        try:
            await asyncio.gather(*tasks)
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except APIError:
            raise
        except Exception as e:
            raise APIConnectionError(type(e).__name__) from e
        finally:
            await sentence_stream.aclose()
            await utils.aio.gracefully_cancel(*tasks)


class _SocketKeptError(Exception):
    """A rejected request after which the socket is still clean and reusable."""

    def __init__(self, error: APIError) -> None:
        super().__init__(str(error))
        self.error = error


@dataclass
class _Request:
    request_id: str = ""
    sent: bool = False  # the synthesize message was written
    in_flight: bool = False  # sent, and no terminal message read yet
    pushed: bool = False  # audio for this chunk reached the emitter


class _RequestRunner:
    """Runs one stream attempt's synthesis requests, one at a time, on pooled sockets.

    The audio emitter is initialized on the first ``start`` message, at the sample
    rate the server reports there.
    """

    def __init__(
        self,
        stream: ChunkedStream | SynthesizeStream,
        output_emitter: tts.AudioEmitter,
        *,
        streaming: bool,
        mark_started: Callable[[], None],
    ) -> None:
        self._stream = stream
        self._tts = stream._tts
        self._opts = stream._opts
        self._timeout = stream._conn_options.timeout
        self._emitter = output_emitter
        self._streaming = streaming
        self._mark_started = mark_started
        self._emitter_id = utils.shortuuid()
        self._sample_rate: int | None = None

    async def synthesize(self, text: str) -> None:
        """Synthesize one piece of text (at most 500 characters) into the emitter."""
        pool = self._tts._pool
        for attempt in range(2):
            ws, acquire_time, reused = await self._tts._acquire(self._timeout)
            self._stream._acquire_time = acquire_time
            self._stream._connection_reused = reused
            request = _Request()
            try:
                await self._run_request(ws, text, request)
            except asyncio.CancelledError:
                await self._abandon(ws, request)
                raise
            except _SocketKeptError as e:
                pool.put(ws)
                raise e.error from None
            except Exception as e:
                await _discard(pool, ws)
                fatal = isinstance(e, APIStatusError) and not e.retryable
                if attempt == 0 and reused and not request.pushed and not fatal:
                    # a pooled socket the server closed since its last use
                    logger.debug("EchoNova TTS pooled connection was stale, reconnecting")
                    continue
                raise
            if ws.closed:
                pool.remove(ws)
            else:
                pool.put(ws)
            return

    def finish(self) -> None:
        """End the stream's audio, initializing the emitter if no request ever ran.

        A chunked synthesis is ended by the base class, which flushes its segment.
        """
        self._initialize(DEFAULT_TTS_SAMPLE_RATE)
        if self._streaming:
            self._emitter.end_input()

    def _initialize(self, sample_rate: int) -> None:
        if self._sample_rate is not None:
            return
        self._emitter.initialize(
            request_id=self._emitter_id,
            sample_rate=sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
            stream=self._streaming,
        )
        if self._streaming:
            self._emitter.start_segment(segment_id=self._emitter_id)
        self._sample_rate = sample_rate

    async def _run_request(
        self, ws: aiohttp.ClientWebSocketResponse, text: str, request: _Request
    ) -> None:
        for resend in range(_UPSTREAM_RESENDS + 1):
            request.request_id = utils.shortuuid("lk-")
            request.sent = False
            request.in_flight = True
            self._mark_started()
            await ws.send_str(self._opts.synthesize_message(request.request_id, text))
            request.sent = True
            if await self._receive(ws, request):
                request.in_flight = False
                return
            request.in_flight = False
            # upstream_error: the socket is open and the text may be sent again, unless
            # part of its audio already played
            if request.pushed or resend == _UPSTREAM_RESENDS:
                raise APIStatusError(
                    "EchoNova TTS synthesis failed upstream",
                    status_code=502,
                    retryable=not request.pushed,
                )
            logger.debug("EchoNova TTS upstream error, sending the text again")

    async def _receive(self, ws: aiohttp.ClientWebSocketResponse, request: _Request) -> bool:
        """Read one request's messages; True on ``done``, False on ``upstream_error``."""
        started = False
        error_code: str | None = None
        while True:
            msg = await ws.receive(timeout=self._timeout)
            if msg.type in (
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.CLOSING,
            ):
                raise _utils.close_error("TTS", ws.close_code, error_code)
            if msg.type == aiohttp.WSMsgType.ERROR:
                raise APIConnectionError("EchoNova TTS connection lost")
            if msg.type == aiohttp.WSMsgType.BINARY:
                # frames before our `start` belong to an earlier, cancelled request
                if started and msg.data:
                    self._emitter.push(msg.data)
                    request.pushed = True
                continue
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            try:
                data = json.loads(msg.data)
            except ValueError:
                logger.debug("ignoring a non-JSON frame from EchoNova TTS")
                continue
            if not isinstance(data, dict):
                continue

            kind = data.get("type")
            request_id = data.get("requestId")
            if kind == "pong" or (request_id is not None and request_id != request.request_id):
                continue  # a keepalive reply, or a message about an earlier request
            if kind == "start":
                self._on_start(data, request)
                started = True
            elif kind == "done":
                logger.debug(
                    "EchoNova TTS request done",
                    extra={
                        "request_id": request.request_id,
                        "characters": data.get("characters"),
                        "credits": data.get("creditsConsumed"),
                    },
                )
                return True
            elif kind == "cancelled":
                raise APIConnectionError("EchoNova TTS cancelled the request")
            elif kind == "error":
                code = data.get("code")
                error_code = code if isinstance(code, str) else None
                if error_code == "upstream_error":
                    return False
                if error_code in _SOCKET_KEPT_ERRORS:
                    # The message describes a rejected option, not the text.
                    message = data.get("message")
                    raise _SocketKeptError(
                        APIStatusError(
                            f"EchoNova TTS rejected the request ({error_code})"
                            + (f": {message}" if isinstance(message, str) else ""),
                            status_code=_utils.error_status(error_code),
                            body=error_code,
                            retryable=False,
                        )
                    )
                # any other error closes the socket next; the close code decides

    def _on_start(self, data: dict[str, Any], request: _Request) -> None:
        sample_rate = data.get("sampleRate")
        encoding = data.get("encoding", "pcm_s16le")
        channels = data.get("channels", 1)
        if not isinstance(sample_rate, int) or sample_rate <= 0:
            raise APIError("EchoNova TTS sent no sample rate", retryable=False)
        if encoding != "pcm_s16le" or channels != 1:
            raise APIError(
                f"EchoNova TTS sent unsupported audio ({encoding}, {channels} channels)",
                retryable=False,
            )
        if self._sample_rate is None:
            self._initialize(sample_rate)
        elif sample_rate != self._sample_rate:
            raise APIError("EchoNova TTS changed the sample rate mid-stream", retryable=False)
        self._emitter._note_provider_request_id(request.request_id)

    async def _abandon(self, ws: aiohttp.ClientWebSocketResponse, request: _Request) -> None:
        """Stop the running synthesis after an interruption, keeping the socket if clean.

        Never raises anything but a new cancellation: a failed cancel still closes the
        socket, and the caller re-raises the original cancellation, so the framework
        does not replay the interrupted text.
        """
        pool = self._tts._pool
        if not request.in_flight:
            if ws.closed:
                pool.remove(ws)
            else:
                pool.put(ws)
            return
        if not request.sent:
            # interrupted mid-write: whether the server has the request is unknown
            await _discard(pool, ws)
            return
        try:
            await asyncio.wait_for(
                _cancel_and_drain(ws, request.request_id), timeout=_CANCEL_DRAIN_TIMEOUT
            )
        except asyncio.CancelledError:
            await _discard(pool, ws)
            raise
        except BaseException as e:
            logger.debug("EchoNova TTS cancel was not acknowledged", extra={ATTR_LK_ERROR: str(e)})
            # close now so the server stops synthesizing (and billing) this request
            await _discard(pool, ws)
            return
        pool.put(ws)


async def _cancel_and_drain(ws: aiohttp.ClientWebSocketResponse, request_id: str) -> None:
    """Cancel the running request and read up to its terminal message."""
    await ws.send_str(_CANCEL)
    while True:
        msg = await ws.receive()
        if msg.type in (
            aiohttp.WSMsgType.CLOSE,
            aiohttp.WSMsgType.CLOSED,
            aiohttp.WSMsgType.CLOSING,
            aiohttp.WSMsgType.ERROR,
        ):
            raise APIConnectionError("EchoNova TTS closed while cancelling")
        if msg.type != aiohttp.WSMsgType.TEXT:
            continue  # audio of the cancelled request
        try:
            data = json.loads(msg.data)
        except ValueError:
            continue
        if not isinstance(data, dict) or data.get("requestId") not in (None, request_id):
            continue
        kind = data.get("type")
        if kind in ("cancelled", "done"):
            # After `done` the cancel found nothing running, and the server sends no
            # reply to it, so the socket is clean for the next request.
            return
        if kind == "error":
            raise APIError("EchoNova TTS failed to cancel", retryable=False)


async def _discard(
    pool: utils.ConnectionPool[aiohttp.ClientWebSocketResponse],
    ws: aiohttp.ClientWebSocketResponse,
) -> None:
    """Drop a socket from the pool and close it now, without waiting long on the peer."""
    pool.remove(ws)
    with contextlib.suppress(Exception):
        await asyncio.wait_for(ws.close(), _CANCEL_DRAIN_TIMEOUT)
