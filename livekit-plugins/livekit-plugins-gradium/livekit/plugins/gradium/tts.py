# Copyright 2023 LiveKit, Inc.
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
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any, TypeVar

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
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr, TimedString
from livekit.agents.utils import is_given

from .api import ws_headers
from .log import log_server_message, logger
from .models import LogLevel

SUPPORTED_SAMPLE_RATE = 48000
# The rate is named rather than left to the server: a bare "pcm" is the model's own rate,
# which is not 48 kHz on every server (a self-hosted Phonon server speaks at 24 kHz).
OUTPUT_FORMAT = f"pcm_{SUPPORTED_SAMPLE_RATE}"
# Catalog voice "Everly" (en-us), used when neither `voice` nor `voice_id` is given.
DEFAULT_VOICE_ID = "vjFyp2BcCyTlUmYb"

_T = TypeVar("_T")

# Client-side ping interval. The server answers with pongs; a missing pong (aiohttp
# allows half the interval) closes the socket, which is how a dead transport is
# detected while sessions wait for the server, silent itself while it waits for text
# (a slow LLM, a tool call mid-reply). The server closes sessions that produce nothing
# for 120s on its own. A false alarm fails the reply in progress, so the 5s pong
# window leaves room for an event loop stalled by inference or GC.
WS_HEARTBEAT_S = 10.0

# Websocket close codes the server uses for requests it would reject again verbatim:
# protocol error and unsupported data (unknown model, setup validation). Everything
# else is worth a retry. 1008 (policy violation) covers the org's concurrency cap,
# which frees up when another session ends, next to credits and API-key failures
# that will not; the frame does not tell them apart, so the transient reading wins.
# 1011 covers worker failures and "no worker available" (but also unknown voice ids,
# which the server does not distinguish for clients either). The server's idle and
# duration limits close with 1008 after an error frame; a 1000/1001 before
# end_of_stream means the server shut the socket mid-session, also worth a retry.
_NON_RETRYABLE_CLOSE_CODES = frozenset({1002, 1003})


def _close_error(
    message: str, *, code: int | None, body: Any, reason: Any = None
) -> APIStatusError:
    code = code if isinstance(code, int) else -1
    if isinstance(reason, str) and reason:
        # the close frame's reason is the server's own explanation of the failure
        message = f"{message}: {reason}"
    return APIStatusError(
        message,
        status_code=code,
        body=body,
        retryable=code not in _NON_RETRYABLE_CLOSE_CODES,
    )


def _api_error(msg_data: dict[str, Any]) -> APIStatusError:
    """Build the error for a `{"type": "error"}` frame.

    The server sends it right before closing the socket, so the message is the only
    place the actual failure reason (invalid voice, no credits, worker failure, ...)
    shows up. Its `code` is the websocket close code that follows.
    """
    message = msg_data.get("message") or "unknown error"
    return _close_error(
        f"Gradium returned error: {message}", code=msg_data.get("code"), body=msg_data
    )


def _timed_text(msg_data: dict[str, Any]) -> TimedString:
    """Build the timed transcript for a `{"type": "text"}` frame.

    The server sends the synthesized text word by word (the first frame can hold a few
    words), with timings in seconds from the start of the stream.
    """
    return TimedString(
        text=f"{msg_data['text']} ",
        start_time=msg_data.get("start_s", NOT_GIVEN),
        end_time=msg_data.get("stop_s", NOT_GIVEN),
    )


@dataclass
class _TTSOptions:
    voice: str | None
    voice_id: str | None
    pronunciation_id: str | None
    word_tokenizer: tokenize.WordTokenizer
    json_config: dict[str, Any] | None = None
    log_level: LogLevel | None = None


def _setup_msg(opts: _TTSOptions, model_name: str, client_req_id: str) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "type": "setup",
        "model_name": model_name,
        "output_format": OUTPUT_FORMAT,
        "client_req_id": client_req_id,
    }
    if opts.voice is not None:
        msg["voice"] = opts.voice
    if opts.voice_id is not None:
        msg["voice_id"] = opts.voice_id
    if opts.pronunciation_id is not None:
        msg["pronunciation_id"] = opts.pronunciation_id
    if opts.json_config is not None:
        msg["json_config"] = json.dumps(opts.json_config)
    if opts.log_level is not None:
        msg["log_level"] = opts.log_level
    return msg


async def _next_frame(
    receive: Callable[[], Awaitable[_T]],
    pending: asyncio.Future[_T] | None,
    *,
    timeout: float | None,
    input_ended: asyncio.Event,
) -> asyncio.Future[_T]:
    """Wait for the next frame of a session and return the finished receive.

    `timeout` None waits as long as the text source is open, then `input_ended` wakes
    the wait up and the still pending receive is returned for the caller to time.
    """
    recv = pending if pending is not None else asyncio.ensure_future(receive())
    try:
        if timeout is not None:
            done, _ = await asyncio.wait({recv}, timeout=max(0.0, timeout))
            if not done:
                raise asyncio.TimeoutError
        else:
            ended = asyncio.ensure_future(input_ended.wait())
            waiters: list[asyncio.Future[Any]] = [recv, ended]
            try:
                await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            finally:
                ended.cancel()
    except BaseException:
        recv.cancel()
        raise
    return recv


async def _consume_session(
    ws: aiohttp.ClientWebSocketResponse,
    *,
    timeout: float,
    input_ended: asyncio.Event,
    on_audio: Callable[[bytes], None],
    on_text: Callable[[TimedString], None],
) -> None:
    """Consume one session's frames until its end_of_stream.

    `timeout` bounds the wait for the server's `ready`, as one deadline whatever else
    arrives first, and the wait for each frame once `input_ended` is set: the server
    has all the text then, and nothing to wait for. In between the session waits as
    long as the socket lives: the server is silent while it waits for text (a slow
    LLM), and a dead socket is noticed by the heartbeat.
    """
    loop = asyncio.get_running_loop()
    ready_deadline = loop.time() + timeout
    ready = False
    pending: asyncio.Future[aiohttp.WSMessage] | None = None
    while True:
        wait: float | None = None
        if not ready:
            wait = ready_deadline - loop.time()
        elif input_ended.is_set():
            wait = timeout
        pending = await _next_frame(ws.receive, pending, timeout=wait, input_ended=input_ended)
        if not pending.done():
            continue  # the input just ended: wait again, with the timeout
        msg, pending = pending.result(), None
        if msg.type == aiohttp.WSMsgType.ERROR:
            raise APIConnectionError("Gradium websocket error") from ws.exception()
        if msg.type in (
            aiohttp.WSMsgType.CLOSE,
            aiohttp.WSMsgType.CLOSED,
            aiohttp.WSMsgType.CLOSING,
        ):
            raise _close_error(
                "Gradium connection closed unexpectedly",
                code=ws.close_code,
                body=f"{msg.data=} {msg.extra=}",
                reason=msg.extra,
            )
        if msg.type != aiohttp.WSMsgType.TEXT:
            continue

        msg_data = json.loads(msg.data)
        type_ = msg_data.get("type")
        if type_ == "audio":
            on_audio(base64.b64decode(msg_data["audio"]))
        elif type_ == "end_of_stream":
            return
        elif type_ == "error":
            raise _api_error(msg_data)
        elif type_ == "ready":
            ready = True
        elif type_ == "text":
            on_text(_timed_text(msg_data))
        elif type_ == "log":
            log_server_message(msg_data)
        else:
            logger.debug(
                "ignored an unknown Gradium message",
                extra={"lk.pii.message_type": type_},
            )


class TTS(tts.TTS):
    def __init__(
        self,
        *,
        api_key: str | None = None,
        model_endpoint: str | None = None,
        model_name: str = "default",
        voice: str | None = None,
        voice_id: str | None = None,
        pronunciation_id: str | None = None,
        json_config: dict[str, Any] | None = None,
        http_session: aiohttp.ClientSession | None = None,
        word_tokenizer: tokenize.WordTokenizer | None = None,
        log_level: LogLevel | None = None,
    ) -> None:
        """
        Initialize the Gradium TTS.

        Args:
            api_key (str): Gradium API key, or `GRADIUM_API_KEY` env var.
            model_endpoint (str): Gradium model endpoint, or `GRADIUM_MODEL_ENDPOINT` env var.
            model_name (str): Model name.
            voice (str): Speaker voice name. Mutually exclusive with `voice_id`.
            voice_id (str): Speaker voice ID. Mutually exclusive with `voice`; used by
                default (`DEFAULT_VOICE_ID`) when neither is given.
            pronunciation_id (str): Optional pronunciation ID for controlling TTS pronunciation.
            word_tokenizer (tokenize.WordTokenizer): Tokenizer for processing text. Defaults to basic WordTokenizer.
            log_level (LogLevel): Opt in to the server's log messages, such as a warning about an
                unknown or deprecated `json_config` key: the lowest level to receive ("debug",
                "info", "warning" or "error"). They are written to the `livekit.plugins.gradium`
                logger at their own level. Off by default.
        """
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True, aligned_transcript=True),
            sample_rate=SUPPORTED_SAMPLE_RATE,
            num_channels=1,
        )

        api_key = api_key or os.environ.get("GRADIUM_API_KEY")

        if not api_key:
            raise ValueError(
                "Gradium API key is required. "
                "Pass one in via the `api_key` parameter, "
                "or set it as the `GRADIUM_API_KEY` environment variable"
            )

        model_endpoint = (
            model_endpoint
            or os.environ.get("GRADIUM_MODEL_ENDPOINT")
            or "wss://api.gradium.ai/api/speech/tts"
        )

        self._api_key = api_key
        self._model_endpoint = model_endpoint
        self._model_name = model_name

        # The server resolves `voice_id` to an embedding and then ignores `voice`, so
        # sending both would silently discard the voice name.
        if voice is not None and voice_id is not None:
            raise ValueError("`voice` and `voice_id` are mutually exclusive")
        if voice is None and voice_id is None:
            voice_id = DEFAULT_VOICE_ID

        if not word_tokenizer:
            word_tokenizer = tokenize.basic.WordTokenizer(ignore_punctuation=False)
        self._opts = _TTSOptions(
            voice=voice,
            voice_id=voice_id,
            pronunciation_id=pronunciation_id,
            word_tokenizer=word_tokenizer,
            json_config=json_config,
            log_level=log_level,
        )
        self._session = http_session

    @property
    def model(self) -> str:
        return self._model_name

    @property
    def provider(self) -> str:
        return "Gradium"

    async def _connect_ws(self, timeout: float) -> aiohttp.ClientWebSocketResponse:
        """Open the websocket, bounding the handshake by `timeout`.

        The shared aiohttp session has no connect timeout of its own, so a hung
        handshake would otherwise block for aiohttp's default of five minutes.
        """
        return await asyncio.wait_for(
            self._ensure_session().ws_connect(
                self._model_endpoint,
                headers=ws_headers(self._api_key),
                heartbeat=WS_HEARTBEAT_S,
                timeout=aiohttp.ClientWSTimeout(ws_close=10),
            ),
            timeout,
        )

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()

        return self._session

    def update_options(
        self,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        voice_id: NotGivenOr[str] = NOT_GIVEN,
        json_config: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> None:
        if is_given(voice) and is_given(voice_id):
            raise ValueError("`voice` and `voice_id` are mutually exclusive")
        if is_given(voice):
            self._opts.voice = voice
            self._opts.voice_id = None
        if is_given(voice_id):
            self._opts.voice_id = voice_id
            self._opts.voice = None
        if is_given(json_config):
            self._opts.json_config = json_config

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> SynthesizeStream:
        return SynthesizeStream(tts=self, conn_options=conn_options)

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)


class ChunkedStream(tts.ChunkedStream):
    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)

        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        # TODO(laurent): once we support the POST requests, we should use it here rather than the websocket API.
        client_req_id = utils.shortuuid()
        try:
            async with await self._tts._connect_ws(self._conn_options.timeout) as ws:
                output_emitter.initialize(
                    request_id=client_req_id,
                    sample_rate=SUPPORTED_SAMPLE_RATE,
                    num_channels=1,
                    mime_type="audio/pcm",
                )

                await ws.send_str(
                    json.dumps(_setup_msg(self._opts, self._tts._model_name, client_req_id))
                )
                text_msg = {
                    "type": "text",
                    "text": self._input_text,
                    "client_req_id": client_req_id,
                }
                await ws.send_str(json.dumps(text_msg))
                flush_msg = {"type": "end_of_stream", "client_req_id": client_req_id}
                await ws.send_str(json.dumps(flush_msg))

                # the whole text is out already, so every wait is bounded
                input_ended = asyncio.Event()
                input_ended.set()
                await _consume_session(
                    ws,
                    timeout=self._conn_options.timeout,
                    input_ended=input_ended,
                    on_audio=output_emitter.push,
                    on_text=output_emitter.push_timed_transcript,
                )
                output_emitter.flush()

        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except APIError:
            raise
        except aiohttp.ClientResponseError as e:
            raise APIStatusError(
                message=e.message, status_code=e.status, request_id=None, body=None
            ) from None
        except Exception as e:
            raise APIConnectionError() from e


class SynthesizeStream(tts.SynthesizeStream):
    """Stream-based text-to-speech synthesis using Gradium WebSocket API."""

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions):
        super().__init__(tts=tts, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        segments_ch = utils.aio.Chan[tokenize.WordStream]()
        request_id = utils.shortuuid()
        output_emitter.initialize(
            request_id=request_id,
            sample_rate=SUPPORTED_SAMPLE_RATE,
            num_channels=1,
            mime_type="audio/pcm",
            stream=True,
        )

        async def _tokenize_input() -> None:
            # Converts incoming text into WordStreams and sends them into _segments_ch
            word_stream = None
            async for input in self._input_ch:
                if isinstance(input, str):
                    if word_stream is None:
                        word_stream = self._opts.word_tokenizer.stream()
                        segments_ch.send_nowait(word_stream)
                    word_stream.push_text(input)
                elif isinstance(input, self._FlushSentinel):
                    if word_stream:
                        word_stream.end_input()
                    word_stream = None

            segments_ch.close()

        async def _run_segments() -> None:
            async for word_stream in segments_ch:
                await self._run_session(word_stream, output_emitter)

        tasks = [
            asyncio.create_task(_tokenize_input()),
            asyncio.create_task(_run_segments()),
        ]
        try:
            await asyncio.gather(*tasks)
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except APIError:
            raise
        except aiohttp.ClientResponseError as e:
            raise APIStatusError(
                message=e.message, status_code=e.status, request_id=request_id, body=None
            ) from None
        except Exception as e:
            raise APIConnectionError() from e
        finally:
            await utils.aio.gracefully_cancel(*tasks)

    async def _run_session(
        self, word_stream: tokenize.WordStream, output_emitter: tts.AudioEmitter
    ) -> None:
        client_req_id = utils.shortuuid()
        output_emitter.start_segment(segment_id=client_req_id)
        input_ended = asyncio.Event()

        async def send_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            await ws.send_str(
                json.dumps(_setup_msg(self._opts, self._tts._model_name, client_req_id))
            )

            async for word in word_stream:
                text_msg = {
                    "type": "text",
                    "text": f"{word.token} ",
                    "client_req_id": client_req_id,
                }
                self._mark_started()
                await ws.send_str(json.dumps(text_msg))

            flush_msg = {"type": "end_of_stream", "client_req_id": client_req_id}
            await ws.send_str(json.dumps(flush_msg))
            input_ended.set()

        async def recv_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            await _consume_session(
                ws,
                timeout=self._conn_options.timeout,
                input_ended=input_ended,
                on_audio=output_emitter.push,
                on_text=output_emitter.push_timed_transcript,
            )
            output_emitter.end_segment()

        async with await self._tts._connect_ws(self._conn_options.timeout) as ws:
            tasks = [
                asyncio.create_task(send_task(ws)),
                asyncio.create_task(recv_task(ws)),
            ]

            try:
                await asyncio.gather(*tasks)
            finally:
                await utils.aio.gracefully_cancel(*tasks)
