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
import binascii
import json
import os
import weakref
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import urlsplit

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

from .log import logger
from .models import TTSModels, TTSSampleRates
from .utils import _MarkupFilter, _speaks

BASE_URL = "https://aniwaffle.com"
DEFAULT_VOICE = "builtin_voice_062"  # Nagi
DEFAULT_MODEL = "waffle:0.1-flash-preview"  # Waffle Mono Flash
# POST /v1/tts answers once the whole utterance is generated
HTTP_READ_TIMEOUT = 60.0

# HTTP status for each error code, as documented at https://aniwaffle.com/docs/errors
_ERROR_STATUS = {
    "invalid_request": 400,
    "invalid_voice": 400,
    "unsupported_output_format": 400,
    "unauthorized": 401,
    "api_key_disabled": 401,
    "insufficient_credit": 402,
    "capability_disabled": 403,
    "organization_suspended": 403,
    "rate_limited": 429,
}


@dataclass
class _TTSOptions:
    voice: str
    model: TTSModels | str
    sample_rate: int
    api_key: str = field(repr=False)
    base_url: str

    @property
    def num_channels(self) -> int:
        return _num_channels(self.model)

    def request(self) -> dict[str, Any]:
        return {
            "voice_id": self.voice,
            "model": self.model,
            "output_format": f"pcm_{self.sample_rate}",
        }


def _num_channels(model: str) -> int:
    # Waffle Stereo returns two interleaved channels, the other models one
    return 2 if "stereo" in model else 1


class TTS(tts.TTS):
    def __init__(
        self,
        *,
        voice: str = DEFAULT_VOICE,
        model: TTSModels | str = DEFAULT_MODEL,
        sample_rate: TTSSampleRates = 24000,
        api_key: str | None = None,
        base_url: str = BASE_URL,
        tokenizer: NotGivenOr[tokenize.SentenceTokenizer] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """
        Create a new instance of Aniwaffle TTS.

        Text may carry Waffle tags such as ``<happy>...</happy>``, ``<whispering>...</whispering>``
        or ``[laughing]``. Other markup is removed before synthesis, and spans left open at the
        end of the text are closed.

        Args:
            voice (str): Voice ID, from `GET /v1/voices`. Defaults to the built-in voice Nagi.
            model (TTSModels | str): Waffle model. Defaults to "waffle:0.1-flash-preview" (Waffle Mono Flash).
                "waffle:0.1-stereo-preview" returns two-channel audio and accepts position tags.
                Set `AudioOutputOptions(num_channels=2)` in the room options to use it.
            sample_rate (TTSSampleRates): Output sample rate in Hz: 24000, 44100 or 48000.
                Defaults to 24000. The others need an Aniwaffle Creator or Pro plan.
            api_key (str): Aniwaffle API key. Defaults to the ANIWAFFLE_API_KEY environment
                variable.
            base_url (str): HTTPS API base URL. HTTP is only supported on loopback for local
                testing.
            tokenizer (tokenize.SentenceTokenizer): Decides where a streamed reply is divided for
                synthesis. It must keep the words as they are. Tagged spans are never divided.
                Defaults to `livekit.agents.tokenize.blingfire.SentenceTokenizer`.
            http_session (aiohttp.ClientSession): Optional aiohttp session to use for requests.
        """
        if sample_rate not in (24000, 44100, 48000):
            raise ValueError("Aniwaffle sample_rate must be 24000, 44100 or 48000.")

        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True),
            sample_rate=sample_rate,
            num_channels=_num_channels(model),
        )

        base_url = base_url.rstrip("/")
        endpoint = urlsplit(base_url)
        local = endpoint.hostname in {"127.0.0.1", "localhost", "::1"}
        if (
            not endpoint.hostname
            or endpoint.username is not None
            or endpoint.password is not None
            or endpoint.query
            or endpoint.fragment
            or (endpoint.scheme != "https" and not (local and endpoint.scheme == "http"))
        ):
            raise ValueError("Aniwaffle requires HTTPS or a loopback HTTP endpoint.")
        api_key = api_key or os.environ.get("ANIWAFFLE_API_KEY")
        if not api_key:
            raise ValueError(
                "Aniwaffle API key is required. Pass api_key or set ANIWAFFLE_API_KEY."
            )

        self._opts = _TTSOptions(
            voice=voice,
            model=model,
            sample_rate=sample_rate,
            api_key=api_key,
            base_url=base_url,
        )
        self._sentence_tokenizer = (
            tokenizer if is_given(tokenizer) else tokenize.blingfire.SentenceTokenizer()
        )
        self._session = http_session
        self._streams = weakref.WeakSet[SynthesizeStream]()

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "Aniwaffle"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    def update_options(
        self,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        model: NotGivenOr[TTSModels | str] = NOT_GIVEN,
    ) -> None:
        """
        Update the voice or model. Replies already being synthesized keep the old ones.

        Args:
            voice (str): Voice ID, from `GET /v1/voices`.
            model (TTSModels | str): Waffle model. It must have as many channels as the current
                one, because the session's audio output cannot change. Otherwise the current
                model is kept.
        """
        if is_given(voice):
            self._opts.voice = voice
        if is_given(model):
            if _num_channels(model) == self.num_channels:
                self._opts.model = model
            else:
                logger.warning(
                    "Aniwaffle model has a different channel count; keeping the current model",
                    extra={
                        "current_model": self._opts.model,
                        "current_channels": self.num_channels,
                        "requested_model": model,
                        "requested_channels": _num_channels(model),
                        "hint": "start a new session with a new TTS to use this model",
                    },
                )

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)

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


class ChunkedStream(tts.ChunkedStream):
    """Synthesizes the whole text with one `POST /v1/tts`, which returns raw PCM."""

    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=self._opts.sample_rate,
            num_channels=self._opts.num_channels,
            mime_type="audio/pcm",
        )
        markup = _MarkupFilter(stereo=self._opts.num_channels == 2)
        markup.push(self._input_text)
        markup.end()
        text = markup.rest()
        if not text.strip():
            return  # the API rejects blank text, and there is nothing to say

        try:
            async with self._tts._ensure_session().post(
                f"{self._opts.base_url}/v1/tts",
                headers={"Authorization": f"Bearer {self._opts.api_key}"},
                json={"text": text, "realtime": True, **self._opts.request()},
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(
                    sock_connect=self._conn_options.timeout, sock_read=HTTP_READ_TIMEOUT
                ),
            ) as resp:
                if resp.status != 200:
                    try:
                        error = await resp.json(content_type=None)
                    except Exception:
                        error = {}
                    raise _status_error(error, status=resp.status)

                mime = aiohttp.helpers.parse_mimetype(resp.headers.get("Content-Type", ""))
                expected_rate = str(self._opts.sample_rate)
                expected_channels = str(self._opts.num_channels)
                if (
                    (mime.type, mime.subtype) != ("audio", "pcm")
                    or mime.parameters.get("rate", expected_rate) != expected_rate
                    or mime.parameters.get("channels", expected_channels) != expected_channels
                    or resp.headers.get("X-Audio-Format", "pcm_" + expected_rate)
                    != "pcm_" + expected_rate
                    or resp.headers.get("X-Audio-Channels", expected_channels) != expected_channels
                ):
                    raise APIError("Unexpected Aniwaffle PCM format", retryable=False)
                output_emitter._note_provider_request_id(resp.headers.get("X-Request-Id", ""))
                size = 0
                async for data, _ in resp.content.iter_chunks():
                    size += len(data)
                    output_emitter.push(data)
                if size == 0 or size % (2 * self._opts.num_channels):
                    raise APIError("Invalid Aniwaffle PCM length", retryable=False)
                # ChunkedStream ends input on return. An extra flush adds a 10 ms silent marker.
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except APIError:
            raise
        except Exception as e:
            raise APIConnectionError() from e


class SynthesizeStream(tts.SynthesizeStream):
    """Streams one reply over a `WSS /v1/tts/stream` connection, which carries one request.
    The sentence tokenizer divides the text, and a flush after each part lets audio start while
    the reply is still being written."""

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        request_id = utils.shortuuid()
        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._opts.sample_rate,
            num_channels=self._opts.num_channels,
            mime_type="audio/pcm",
            stream=True,
        )
        output_emitter.start_segment(segment_id=request_id)

        url = f"{self._opts.base_url.replace('http', 'ws', 1)}/v1/tts/stream"
        try:
            # connect before the first text arrives, so the handshake overlaps the LLM
            ws = await asyncio.wait_for(
                self._tts._ensure_session().ws_connect(
                    url, headers={"Authorization": f"Bearer {self._opts.api_key}"}
                ),
                self._conn_options.timeout,
            )
            async with ws:  # closing the socket early stops generation
                await self._run_ws(ws, output_emitter)
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except aiohttp.WSServerHandshakeError as e:
            raise APIStatusError(e.message, status_code=e.status) from None
        except APIError:
            raise
        except Exception as e:
            raise APIConnectionError() from e

        output_emitter.end_segment()

    async def _run_ws(
        self, ws: aiohttp.ClientWebSocketResponse, output_emitter: tts.AudioEmitter
    ) -> None:
        markup = _MarkupFilter(stereo=self._opts.num_channels == 2)
        stopping = False
        timeout = self._conn_options.timeout

        async def _send_task() -> bool:
            """Forward the reply's text and return whether there was any."""
            nonlocal stopping
            await ws.send_json({"event": "start", "request": self._opts.request()})
            sentences = self._tts._sentence_tokenizer.stream()
            sent = False
            silent = ""  # text with nothing to speak, for the next part

            async def _read_input() -> None:
                has_input = False
                try:
                    async for data in self._input_ch:
                        if isinstance(data, self._FlushSentinel):
                            if has_input:
                                # SynthesizeStream drops text pushed after this flush and logs a
                                # warning. Stop here, so that the stream also ends when the
                                # caller never calls end_input().
                                break
                            continue
                        has_input = True
                        sentences.push_text(markup.push(data))
                    sentences.push_text(markup.end())
                    sentences.end_input()
                finally:
                    await sentences.aclose()  # also ends the loop below after an error

            async def _send_text(text: str, *, last: bool = False) -> None:
                nonlocal sent, silent
                text, silent = silent + text, ""
                if not _speaks(text) and (sent or not last):
                    silent = text  # sent alone, it would add a short noise
                elif text.strip():
                    self._mark_started()
                    sent = True
                    await ws.send_json({"event": "text", "text": text})
                    await ws.send_json({"event": "flush"})  # generate this part now

            read = asyncio.create_task(_read_input())
            try:
                async for sentence in sentences:
                    await _send_text(markup.take(sentence.token))
                await read
            finally:
                await utils.aio.cancel_and_wait(read)
            await _send_text(markup.rest(), last=True)
            if sent:
                stopping = True
                await asyncio.wait_for(ws.send_json({"event": "stop"}), timeout)
            return sent

        async def _receive() -> aiohttp.WSMessage | None:
            if send.done():
                return await ws.receive(timeout=timeout) if send.result() else None

            # The LLM can pause for longer than the provider timeout. Keep a single
            # read pending and start its timeout only once stop has been written.
            read = asyncio.create_task(ws.receive())
            try:
                await asyncio.wait((read, send), return_when=asyncio.FIRST_COMPLETED)
                if send.done() and not send.result():
                    return None
                return await asyncio.wait_for(read, timeout)
            finally:
                # Both directions may fail together. Drain any outstanding read.
                read.cancel()
                await asyncio.gather(read, return_exceptions=True)

        send = asyncio.create_task(_send_task())
        try:
            while (msg := await _receive()) is not None:
                if msg.type in (
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.ERROR,
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    raise APIConnectionError(
                        f"Aniwaffle connection closed unexpectedly (code {ws.close_code})"
                    )
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue

                event = json.loads(msg.data)
                output_emitter._note_provider_request_id(event.get("request_id") or "")
                if event["event"] == "audio":
                    if event.get("channels", 1) != self._opts.num_channels:
                        raise APIError(
                            f"Aniwaffle sent {event.get('channels', 1)}-channel audio, "
                            f"expected {self._opts.num_channels}",
                            retryable=False,
                        )
                    if event.get("format") != f"pcm_{self._opts.sample_rate}":
                        raise APIError("Unexpected Aniwaffle PCM format", retryable=False)
                    try:
                        pcm = base64.b64decode(event["audio"], validate=True)
                    except (binascii.Error, ValueError, TypeError, KeyError):
                        raise APIError("Invalid Aniwaffle audio data", retryable=False) from None
                    if not pcm or len(pcm) % (2 * self._opts.num_channels):
                        raise APIError("Invalid Aniwaffle PCM length", retryable=False)
                    output_emitter.push(pcm)
                elif event["event"] == "finish":
                    if not stopping:
                        raise APIConnectionError("Aniwaffle finished before stop")
                    # A fast peer may reply while the stop write is still draining.
                    await send
                    return
                elif event["event"] == "error":
                    raise _status_error(event)
        finally:
            send.cancel()
            await asyncio.gather(send, return_exceptions=True)


def _status_error(error: dict[str, Any], *, status: int | None = None) -> APIStatusError:
    code = error.get("code") or "unknown_error"
    message = f"Aniwaffle error: {code}"
    # Explains the field, limit or tag at fault. It cannot quote the reply, since everything that
    # is not a Waffle tag was escaped.
    if detail := error.get("detail"):
        message += f": {detail}"
    return APIStatusError(
        message,
        status_code=status or _ERROR_STATUS.get(code, 500),
        request_id=error.get("request_id"),
        body=code,
        retryable=error.get("retryable"),
    )
