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
import os
import weakref
from dataclasses import dataclass, replace
from typing import Any

import aiohttp

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    create_api_error_from_http,
    tokenize,
    tts,
    utils,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given
from livekit.agents.voice.io import TimedString

from ._wav import WavFormatError, WavParser, WavTruncatedError
from .log import logger
from .models import TTSModels, TTSSampleRates
from .version import __version__

BASE_URL = "https://api.voicefinder.io/v1"
DEFAULT_MODEL: TTSModels = "voyager-1"
DEFAULT_VOICE = "ece473e1-5f02-44b3-9042-3f25d79f6679"  # Abigail, English (United States)
DEFAULT_SAMPLE_RATE: TTSSampleRates = 24000
NUM_CHANNELS = 1
# The API renders and marks a whole sentence before sending its first byte, so allow longer
# than the connect timeout for the response to start.
MIN_READ_TIMEOUT = 30.0

PULSAR_PREVIEW_NOTE = (
    "Pulsar is in preview (early access); general availability is planned for Q1 2027. "
    "Request access at https://voicefinder.io/contact-sales?product=pulsar"
)
USER_AGENT = f"livekit-plugins-voicefinder/{__version__}"
# The Pulsar gateway ends a session after about 13 minutes; recycle pooled sockets before that.
PULSAR_MAX_SESSION_DURATION = 600
# Error codes of the Pulsar WebSocket worth retrying on a new connection.
PULSAR_RETRYABLE_CODES = frozenset(
    {
        "service_unavailable",
        "engine_unavailable",
        "engine_error",
        "rate_limited",
        "concurrency_limited",
    }
)


def _is_pulsar(model: str) -> bool:
    return model.startswith("pulsar")


@dataclass
class _TTSOptions:
    model: TTSModels | str
    voice: str
    language: str | None
    sample_rate: TTSSampleRates
    speed: float | None
    style_id: str | None
    emotion_intensity: float | None
    instruct: str | None
    api_key: str
    base_url: str

    def pulsar_url(self) -> str:
        if self.base_url.startswith("https://"):
            url = "wss://" + self.base_url[len("https://") :]
        elif self.base_url.startswith("http://"):
            url = "ws://" + self.base_url[len("http://") :]
        else:
            url = self.base_url
        return f"{url}/pulsar?format=json"


class TTS(tts.TTS):
    def __init__(
        self,
        *,
        voice: str = DEFAULT_VOICE,
        model: TTSModels | str = DEFAULT_MODEL,
        language: NotGivenOr[str] = NOT_GIVEN,
        sample_rate: TTSSampleRates = DEFAULT_SAMPLE_RATE,
        speed: NotGivenOr[float] = NOT_GIVEN,
        style_id: NotGivenOr[str] = NOT_GIVEN,
        emotion_intensity: NotGivenOr[float] = NOT_GIVEN,
        instruct: NotGivenOr[str] = NOT_GIVEN,
        api_key: str | None = None,
        base_url: str = BASE_URL,
        http_session: aiohttp.ClientSession | None = None,
        tokenizer: NotGivenOr[tokenize.SentenceTokenizer] = NOT_GIVEN,
    ) -> None:
        """
        Create a new instance of Voicefinder TTS.

        With `model="voyager-1"` (the default) each call synthesizes one piece of text with
        `POST /v1/text-to-speech/{voice_id}/stream`. The API renders the whole text before it
        sends audio, so `AgentSession` wraps this TTS in a `tts.StreamAdapter` that sends the
        reply sentence by sentence.

        With `model="pulsar-1"` the TTS streams over the Pulsar WebSocket
        (`wss://api.voicefinder.io/v1/pulsar`): text is sent as the LLM writes it, audio comes
        back as it is rendered with word timestamps, and an interruption cancels the turn on the
        server. Pulsar is in preview (early access), with general availability planned for
        Q1 2027: the API key's account needs preview access, which you can request at
        https://voicefinder.io/contact-sales?product=pulsar. Without it the connection fails with an
        `APIStatusError`. Pulsar takes `voice`, `language` and `sample_rate`; `speed`,
        `style_id`, `emotion_intensity` and `instruct` apply to Voyager 1 only.

        Args:
            voice (str): Voice id, from `GET /v1/voices`. Defaults to Abigail (US English).
            model (TTSModels | str): "voyager-1" (HTTP, the default) or "pulsar-1"
                (low-latency streaming over a WebSocket, preview).
            language (str): Language of the text, such as "en", "es" or "pt-BR". The accent
                comes from the voice. Not sent when omitted.
            sample_rate (TTSSampleRates): Output sample rate: 8000, 16000, 24000, 44100 or 48000.
                Defaults to 24000.
            speed (float): Speaking rate, 0.85 to 1.25. Defaults to the API's 1.0.
            style_id (str): One of the voice's recorded styles, from `styles` in `GET /v1/voices`.
            emotion_intensity (float): How strongly emotion tags such as `[excited]` come
                through, 1 (natural) to 6.
            instruct (str): A short read-style hint in plain words, up to 100 characters.
            api_key (str): Voicefinder API key. Defaults to the VOICEFINDER_API_KEY environment
                variable.
            base_url (str): API base URL. Defaults to "https://api.voicefinder.io/v1".
            http_session (aiohttp.ClientSession): Optional aiohttp session to use for requests.
            tokenizer (tokenize.SentenceTokenizer): Sentence tokenizer for `pulsar-1` streaming.
                Defaults to `livekit.agents.tokenize.blingfire.SentenceTokenizer`.
        """
        pulsar = _is_pulsar(model)
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=pulsar, aligned_transcript=pulsar),
            sample_rate=sample_rate,
            num_channels=NUM_CHANNELS,
        )

        api_key = api_key or os.environ.get("VOICEFINDER_API_KEY")
        if not api_key:
            raise ValueError(
                "Voicefinder API key required. Set VOICEFINDER_API_KEY or provide api_key."
            )

        self._opts = _TTSOptions(
            model=model,
            voice=voice,
            language=language if is_given(language) else None,
            sample_rate=sample_rate,
            speed=speed if is_given(speed) else None,
            style_id=style_id if is_given(style_id) else None,
            emotion_intensity=emotion_intensity if is_given(emotion_intensity) else None,
            instruct=instruct if is_given(instruct) else None,
            api_key=api_key,
            base_url=base_url.rstrip("/"),
        )
        self._session = http_session
        if pulsar:
            _warn_ignored_options(self._opts)
        self._pool = utils.ConnectionPool[aiohttp.ClientWebSocketResponse](
            connect_cb=self._connect_ws,
            close_cb=self._close_ws,
            max_session_duration=PULSAR_MAX_SESSION_DURATION,
            # the gateway closes sockets after PULSAR_MAX_SESSION_DURATION, so a socket's age
            # must not reset on reuse, or a busy conversation keeps it past that point
            mark_refreshed_on_get=False,
        )
        self._streams = weakref.WeakSet[SynthesizeStream]()
        self._sentence_tokenizer = (
            tokenizer if is_given(tokenizer) else tokenize.blingfire.SentenceTokenizer()
        )

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "Voicefinder"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    async def _connect_ws(self, timeout: float) -> aiohttp.ClientWebSocketResponse:
        session = self._ensure_session()
        try:
            ws = await asyncio.wait_for(
                session.ws_connect(
                    self._opts.pulsar_url(),
                    headers={"xi-api-key": self._opts.api_key, "User-Agent": USER_AGENT},
                ),
                timeout,
            )
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except aiohttp.ClientResponseError as e:
            # the request info can carry the API key, so only the status is kept
            raise _pulsar_handshake_error(e.status) from None
        except Exception as e:
            raise APIConnectionError(type(e).__name__) from None
        logger.debug("established new Voicefinder Pulsar WebSocket connection")
        return ws

    async def _close_ws(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        await ws.close()

    def prewarm(self) -> None:
        if _is_pulsar(self._opts.model):
            self._pool.prewarm()

    def update_options(
        self,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        model: NotGivenOr[TTSModels | str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        sample_rate: NotGivenOr[TTSSampleRates] = NOT_GIVEN,
        speed: NotGivenOr[float] = NOT_GIVEN,
        style_id: NotGivenOr[str] = NOT_GIVEN,
        emotion_intensity: NotGivenOr[float] = NOT_GIVEN,
        instruct: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """
        Update the TTS options. They apply to the next synthesis.

        Args:
            voice (str): Voice id, from `GET /v1/voices`.
            model (TTSModels | str): TTS model. It cannot switch between Voyager 1 (HTTP) and
                Pulsar (WebSocket), which have different capabilities: create a new TTS instead.
            language (str): Language of the text, such as "en", "es" or "pt-BR".
            sample_rate (TTSSampleRates): Output sample rate: 8000, 16000, 24000, 44100 or 48000.
            speed (float): Speaking rate, 0.85 to 1.25.
            style_id (str): One of the voice's recorded styles.
            emotion_intensity (float): How strongly emotion tags come through, 1 to 6.
            instruct (str): A short read-style hint, up to 100 characters.
        """
        # validate before writing anything, so a rejected call leaves every option unchanged
        if is_given(model) and _is_pulsar(model) != _is_pulsar(self._opts.model):
            raise ValueError(
                "model cannot switch between voyager-1 and pulsar-1 on an existing TTS; "
                "create a new voicefinder.TTS instead"
            )
        if is_given(voice):
            self._opts.voice = voice
        if is_given(model):
            self._opts.model = model
        if is_given(language):
            self._opts.language = language
        if is_given(sample_rate):
            self._opts.sample_rate = sample_rate
            # keep the base class property in sync; the framework reads tts.sample_rate
            self._sample_rate = int(sample_rate)
        if is_given(speed):
            self._opts.speed = speed
        if is_given(style_id):
            self._opts.style_id = style_id
        if is_given(emotion_intensity):
            self._opts.emotion_intensity = emotion_intensity
        if is_given(instruct):
            self._opts.instruct = instruct
        if _is_pulsar(self._opts.model):
            _warn_ignored_options(self._opts)

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        if _is_pulsar(self._opts.model):
            return PulsarChunkedStream(tts=self, input_text=text, conn_options=conn_options)
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> SynthesizeStream:
        if not _is_pulsar(self._opts.model):
            raise NotImplementedError(
                "voyager-1 does not stream: AgentSession sends it sentence by sentence. "
                'Use model="pulsar-1" for streaming.'
            )
        stream = SynthesizeStream(tts=self, conn_options=conn_options)
        self._streams.add(stream)
        return stream

    async def aclose(self) -> None:
        for stream in list(self._streams):
            await stream.aclose()
        self._streams.clear()
        await self._pool.aclose()


def _warn_ignored_options(opts: _TTSOptions) -> None:
    ignored = [
        name
        for name, value in (
            ("speed", opts.speed),
            ("style_id", opts.style_id),
            ("emotion_intensity", opts.emotion_intensity),
            ("instruct", opts.instruct),
        )
        if value is not None
    ]
    if ignored:
        logger.warning(
            "these options apply to voyager-1 only and are ignored by pulsar-1",
            extra={"options": ignored},
        )


def _pulsar_handshake_error(status: int) -> APIStatusError:
    if status in (401, 403, 503):
        reason = {
            401: "the API key is invalid or revoked",
            403: "this account has no Pulsar preview access",
            503: "Pulsar is not available to this account yet",
        }[status]
        return APIStatusError(
            f"Voicefinder Pulsar refused the connection: {reason}. {PULSAR_PREVIEW_NOTE}",
            status_code=status,
            # a gateway that is not serving Pulsar yet will not start on a retry
            retryable=False,
        )
    return create_api_error_from_http("Voicefinder Pulsar refused the connection", status=status)


def _request_body(opts: _TTSOptions, text: str) -> dict[str, Any]:
    body: dict[str, Any] = {"text": text, "model_id": opts.model}
    if opts.language:
        body["language"] = opts.language
    if opts.speed is not None:
        body["voice_settings"] = {"speed": opts.speed}
    if opts.style_id:
        body["style_id"] = opts.style_id
    if opts.emotion_intensity is not None:
        body["emotion_intensity"] = opts.emotion_intensity
    if opts.instruct:
        body["instruct"] = opts.instruct
    return body


async def _error_code(resp: aiohttp.ClientResponse) -> str:
    """The API's machine-readable error code, such as `voice_not_found`. The free-text message is
    left out because it can carry request details."""
    try:
        data = await resp.json(content_type=None)
        code = data["detail"]["code"]
    except Exception:
        return ""
    return code if isinstance(code, str) else ""


class ChunkedStream(tts.ChunkedStream):
    """Synthesizes one text with `POST /v1/text-to-speech/{voice_id}/stream`, which returns a WAV
    file; the plugin forwards the samples of its `data` chunk as they arrive."""

    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        sample_rate = self._opts.sample_rate
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=sample_rate,
            num_channels=NUM_CHANNELS,
            mime_type="audio/pcm",
        )
        if not self._input_text.strip():
            return  # nothing to say

        try:
            async with self._tts._ensure_session().post(
                f"{self._opts.base_url}/text-to-speech/{self._opts.voice}/stream",
                params={"output_format": f"wav_{sample_rate}"},
                headers={"xi-api-key": self._opts.api_key},
                json=_request_body(self._opts, self._input_text),
                timeout=aiohttp.ClientTimeout(
                    sock_connect=self._conn_options.timeout,
                    sock_read=max(self._conn_options.timeout, MIN_READ_TIMEOUT),
                ),
            ) as resp:
                request_id = resp.headers.get("request-id") or None
                if resp.status != 200:
                    raise create_api_error_from_http(
                        await _error_code(resp), status=resp.status, request_id=request_id
                    )
                output_emitter._note_provider_request_id(request_id or "")

                parser = WavParser()
                emitted = False
                async for data, _ in resp.content.iter_chunks():
                    pcm = parser.feed(data)
                    fmt = parser.format
                    if fmt is not None and (
                        fmt.sample_rate != sample_rate or fmt.num_channels != NUM_CHANNELS
                    ):
                        raise APIError(
                            "Voicefinder returned audio in an unexpected format",
                            body={"sample_rate": fmt.sample_rate, "channels": fmt.num_channels},
                            retryable=False,
                        )
                    if pcm:
                        output_emitter.push(pcm)
                        emitted = True
                try:
                    parser.finish()
                except WavTruncatedError as e:
                    if emitted:
                        # part of the sentence has already been played: a retry would start it
                        # again from the beginning and repeat those words, so fail instead
                        raise APIError(str(e), retryable=False) from None
                    raise
                output_emitter.flush()
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except WavTruncatedError as e:
            # the body ended before any audio: a transport failure, retried like one
            raise APIConnectionError(str(e)) from None
        except WavFormatError as e:
            raise APIError(str(e), retryable=False) from None
        except APIError:
            raise
        except Exception as e:
            raise APIConnectionError() from e


# --- Pulsar (pulsar-1): low-latency streaming over a WebSocket, preview ---------------------
#
# Each synthesis is one `context_id` on a pooled socket. Text goes in with `speak` messages
# (`"continue": true` while more is coming), `flush` renders what is buffered right away, and a
# last `speak` with `"continue": false` ends the turn, which the server confirms with `done`.
# With `?format=json` audio arrives as `{"type": "audio", "context_id", "seq", "audio": <base64
# PCM>, "sample_rate"}`, and each phrase is followed by `{"type": "timestamps", "seq", "words",
# "start", "end"}`, in seconds from the start of that phrase. `cancel` stops a turn.


def _speak_msg(opts: _TTSOptions, context_id: str, text: str, *, cont: bool) -> str:
    msg: dict[str, Any] = {
        "type": "speak",
        "context_id": context_id,
        "voice_id": opts.voice,
        "text": text,
        "continue": cont,
        "output_format": f"pcm_{opts.sample_rate}",
    }
    if opts.language:
        msg["language"] = opts.language
    return json.dumps(msg)


def _context_msg(msg_type: str, context_id: str) -> str:
    return json.dumps({"type": msg_type, "context_id": context_id})


class _PulsarReceiver:
    """Reads one context's messages from a shared socket and feeds the emitter."""

    def __init__(self, output_emitter: tts.AudioEmitter, context_id: str, sample_rate: int):
        self._emitter = output_emitter
        self._context_id = context_id
        self._sample_rate = sample_rate
        self._audio_duration = 0.0
        self._phrase_start: dict[int, float] = {}

    async def run(self, ws: aiohttp.ClientWebSocketResponse, timeout: float) -> None:
        while True:
            msg = await ws.receive(timeout=timeout)
            if msg.type in (
                aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSING,
            ):
                raise APIStatusError(
                    "Voicefinder Pulsar connection closed unexpectedly",
                    status_code=ws.close_code or -1,
                    request_id=self._context_id,
                    body=f"{msg.data=} {msg.extra=}",
                )
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue

            data = json.loads(msg.data)
            msg_type = data.get("type")
            context_id = data.get("context_id")
            if msg_type == "error" and context_id in (None, self._context_id):
                code = str(data.get("code") or "error")
                raise APIError(
                    f"Voicefinder Pulsar error ({code}): {data.get('message', '')}",
                    body={"code": code},
                    retryable=code in PULSAR_RETRYABLE_CODES,
                )
            if msg_type == "closing":
                raise APIConnectionError(
                    f"Voicefinder Pulsar closed the session ({data.get('reason', '')})"
                )
            # a pooled socket can still carry messages of an interrupted earlier context
            if context_id != self._context_id:
                continue

            if msg_type == "audio":
                rate = data.get("sample_rate")
                if rate is not None and int(rate) != self._sample_rate:
                    raise APIError(
                        "Voicefinder returned audio in an unexpected format",
                        body={"sample_rate": rate},
                        retryable=False,
                    )
                pcm = base64.b64decode(data.get("audio") or "")
                self._phrase_start[int(data.get("seq", 0))] = self._audio_duration
                self._audio_duration += len(pcm) / 2 / self._sample_rate
                if pcm:
                    self._emitter.push(pcm)
            elif msg_type == "timestamps":
                offset = self._phrase_start.get(int(data.get("seq", 0)), 0.0)
                for word, start, end in zip(
                    data.get("words") or [],
                    data.get("start") or [],
                    data.get("end") or [],
                    strict=False,
                ):
                    self._emitter.push_timed_transcript(
                        TimedString(
                            text=f"{word} ", start_time=offset + start, end_time=offset + end
                        )
                    )
            elif msg_type == "done":
                return


async def _send_cancel(ws: aiohttp.ClientWebSocketResponse, context_id: str) -> None:
    if ws.closed:
        return
    try:
        await ws.send_str(_context_msg("cancel", context_id))
    except Exception:
        pass  # the socket is going away; the server drops the context with it


class PulsarChunkedStream(tts.ChunkedStream):
    """Synthesizes one complete text with `pulsar-1` over the Pulsar WebSocket."""

    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        context_id = utils.shortuuid()
        output_emitter.initialize(
            request_id=context_id,
            sample_rate=self._opts.sample_rate,
            num_channels=NUM_CHANNELS,
            mime_type="audio/pcm",
        )
        if not self._input_text.strip():
            return  # nothing to say

        try:
            async with self._tts._pool.connection(timeout=self._conn_options.timeout) as ws:
                done = False
                try:
                    await ws.send_str(
                        _speak_msg(self._opts, context_id, self._input_text, cont=False)
                    )
                    await _PulsarReceiver(output_emitter, context_id, self._opts.sample_rate).run(
                        ws, timeout=max(self._conn_options.timeout, MIN_READ_TIMEOUT)
                    )
                    done = True
                finally:
                    if not done:
                        await _send_cancel(ws, context_id)
            output_emitter.flush()
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except APIError:
            raise
        except Exception as e:
            raise APIConnectionError() from e


class SynthesizeStream(tts.SynthesizeStream):
    """Streams LLM text to `pulsar-1` sentence by sentence and returns audio as it renders."""

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions):
        super().__init__(tts=tts, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        context_id = utils.shortuuid()
        output_emitter.initialize(
            request_id=context_id,
            sample_rate=self._opts.sample_rate,
            num_channels=NUM_CHANNELS,
            mime_type="audio/pcm",
            stream=True,
        )
        sent_stream = self._tts._sentence_tokenizer.stream()
        input_sent = asyncio.Event()
        finished = False

        async def _input_task() -> None:
            async for data in self._input_ch:
                if isinstance(data, self._FlushSentinel):
                    sent_stream.flush()
                    continue
                sent_stream.push_text(data)
            sent_stream.end_input()

        async def _send_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            async for ev in sent_stream:
                self._mark_started()
                await ws.send_str(_speak_msg(self._opts, context_id, ev.token + " ", cont=True))
                # a complete sentence: render it now instead of waiting for more text
                await ws.send_str(_context_msg("flush", context_id))
                input_sent.set()
            await ws.send_str(_speak_msg(self._opts, context_id, "", cont=False))
            input_sent.set()

        async def _recv_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            nonlocal finished
            await input_sent.wait()
            output_emitter.start_segment(segment_id=context_id)
            await _PulsarReceiver(output_emitter, context_id, self._opts.sample_rate).run(
                ws, timeout=max(self._conn_options.timeout, MIN_READ_TIMEOUT)
            )
            finished = True
            output_emitter.end_input()

        try:
            async with self._tts._pool.connection(timeout=self._conn_options.timeout) as ws:
                self._acquire_time = self._tts._pool.last_acquire_time
                self._connection_reused = self._tts._pool.last_connection_reused
                tasks = [
                    asyncio.create_task(_input_task()),
                    asyncio.create_task(_send_task(ws)),
                    asyncio.create_task(_recv_task(ws)),
                ]
                try:
                    await asyncio.gather(*tasks)
                finally:
                    input_sent.set()
                    await sent_stream.aclose()
                    await utils.aio.gracefully_cancel(*tasks)
                    # interrupted before `done` (barge-in): stop rendering on the server
                    if not finished:
                        await _send_cancel(ws, context_id)
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except APIError:
            raise
        except Exception as e:
            raise APIConnectionError() from e
