from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import time
from dataclasses import dataclass, replace
from typing import Any, Literal

import httpx2  # mistralai raises httpx2.TimeoutException from its http client
import numpy as np
from websockets.exceptions import ConcurrencyError, ConnectionClosed
from websockets.protocol import State

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    tts,
    utils,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given
from mistralai.client import Mistral, models
from mistralai.client.errors import HTTPValidationError, SDKError
from mistralai.extra.exceptions import RealtimeSpeechException, RealtimeSpeechWSError
from mistralai.extra.realtime.speech import RealtimeSpeech, RealtimeSpeechConnection

from .models import HOP_BY_HOP_HEADERS, TTSModels, TTSVoices, warn_if_deprecated_model

DEFAULT_MODEL: TTSModels = "voxtral-mini-tts-3"
DEFAULT_VOICE: TTSVoices = "en_paul_neutral"

SAMPLE_RATE: int = 24000
NUM_CHANNELS: int = 1

RESPONSE_FORMAT = Literal["mp3", "wav", "pcm", "opus", "flac"]
DEFAULT_RESPONSE_FORMAT: RESPONSE_FORMAT = "pcm"


@dataclass
class _TTSOptions:
    model: TTSModels | str
    voice: TTSVoices | str | None
    response_format: RESPONSE_FORMAT
    ref_audio: str | None
    voice_locale: str | None = None
    expressiveness: float | None = None
    phoneme_hints: dict[str, list[models.IPAPhoneme]] | None = None
    use_realtime: bool = True


class TTS(tts.TTS):
    def __init__(
        self,
        client: Mistral | None = None,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        model: NotGivenOr[TTSModels | str] = NOT_GIVEN,
        voice: NotGivenOr[TTSVoices | str] = NOT_GIVEN,
        voice_locale: NotGivenOr[str | None] = NOT_GIVEN,
        ref_audio: NotGivenOr[str] = NOT_GIVEN,
        response_format: NotGivenOr[RESPONSE_FORMAT] = NOT_GIVEN,
        expressiveness: NotGivenOr[float] = NOT_GIVEN,
        phoneme_hints: NotGivenOr[dict[str, list[models.IPAPhoneme]]] = NOT_GIVEN,
        use_realtime: NotGivenOr[bool] = NOT_GIVEN,
    ) -> None:
        """
        Create a new instance of MistralAI TTS.

        Args:
            client: Optional pre-configured MistralAI client instance.
            api_key: Your Mistral AI API key. If not provided, will use the MISTRAL_API_KEY environment variable.
            model: The Mistral AI model to use for text-to-speech, default is "voxtral-mini-tts-3".
            voice: The voice ID to use for synthesis. Mutually exclusive with ``ref_audio``. Defaults to ``en_paul_neutral`` when neither is given.
            voice_locale: Optional language or accent locale for a localized custom voice (e.g. ``"fr"``, ``"en_gb"``).
            ref_audio: Base64-encoded audio sample (3–25 s) for zero-shot voice cloning. Mutually exclusive with ``voice``.
            response_format: The audio format of synthesized speech, between ``mp3``, ``wav``, ``pcm``, ``opus`` or ``flac``. Defaults to ``pcm``.
                Ignored with ``use_realtime``: the speech streamed over the websocket is PCM.
            expressiveness: How expressive the speech is, between 1 and 5.
            phoneme_hints: Pronunciation hints mapping a (case-sensitive) word to its ordered list of IPA phones, e.g.
                ``{"tomato": ["t", "ə", "m", "ɑ", "t", "oʊ"]}``.
            use_realtime: Whether to stream the speech over a realtime websocket while the text is generated,
                instead of synthesizing it sentence by sentence over http. Defaults to ``True``
                (``False`` for legacy ``voxtral-mini-tts-2603``).
        """
        mistral_api_key = api_key if is_given(api_key) else os.environ.get("MISTRAL_API_KEY")
        if not client and not mistral_api_key:
            raise ValueError("Mistral AI API key is required. Set MISTRAL_API_KEY or pass api_key")

        resolved_model = model if is_given(model) else DEFAULT_MODEL
        resolved_use_realtime = (
            use_realtime if is_given(use_realtime) else resolved_model != "voxtral-mini-tts-2603"
        )

        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=resolved_use_realtime),
            sample_rate=SAMPLE_RATE,
            num_channels=NUM_CHANNELS,
        )
        self._opts = _TTSOptions(
            model=DEFAULT_MODEL,
            voice=DEFAULT_VOICE,
            response_format=DEFAULT_RESPONSE_FORMAT,
            ref_audio=None,
            use_realtime=resolved_use_realtime,
        )
        self._client = client or Mistral(api_key=mistral_api_key)
        self._closing = False
        self._initialized = False
        self._use_realtime_explicit = is_given(use_realtime)
        self._closing_ws: set[asyncio.Task[None]] = set()
        self._pool = utils.ConnectionPool[RealtimeSpeechConnection](
            connect_cb=self._connect_ws,
            close_cb=self._close_ws,
        )
        self.update_options(
            model=model,
            voice=voice,
            voice_locale=voice_locale,
            ref_audio=ref_audio,
            response_format=response_format,
            expressiveness=expressiveness,
            phoneme_hints=phoneme_hints,
            use_realtime=use_realtime,
        )
        self._initialized = True

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "MistralAI"

    def update_options(
        self,
        *,
        model: NotGivenOr[TTSModels | str] = NOT_GIVEN,
        voice: NotGivenOr[TTSVoices | str] = NOT_GIVEN,
        voice_locale: NotGivenOr[str | None] = NOT_GIVEN,
        ref_audio: NotGivenOr[str] = NOT_GIVEN,
        response_format: NotGivenOr[RESPONSE_FORMAT] = NOT_GIVEN,
        expressiveness: NotGivenOr[float] = NOT_GIVEN,
        phoneme_hints: NotGivenOr[dict[str, list[models.IPAPhoneme]]] = NOT_GIVEN,
        use_realtime: NotGivenOr[bool] = NOT_GIVEN,
    ) -> None:
        """
        Update the TTS options.

        Args:
            model: The model to use for text-to-speech.
            voice: The voice ID to use for synthesis. Clears ``ref_audio``.
            voice_locale: Optional language or accent locale for a localized custom voice (e.g. ``"fr"``, ``"en_gb"``).
            ref_audio: Base64-encoded audio sample for zero-shot voice cloning. Clears ``voice`` and ``voice_locale``.
            response_format: The audio format of synthesized speech, between ``mp3``, ``wav``, ``pcm``, ``opus`` or ``flac``. Defaults to ``pcm``.
            expressiveness: How expressive the speech is, between 1 and 5.
            phoneme_hints: Pronunciation hints mapping a word to its IPA phones.
            use_realtime: Whether to stream the speech over the realtime websocket api.
        """
        if is_given(voice) and is_given(ref_audio):
            raise ValueError("Only one of 'voice' or 'ref_audio' may be provided, not both")

        resolved_model = model if is_given(model) else self._opts.model
        resolved_expressiveness = (
            expressiveness if is_given(expressiveness) else self._opts.expressiveness
        )
        resolved_hints = (
            {word: phones.copy() for word, phones in phoneme_hints.items()}
            if is_given(phoneme_hints)
            else self._opts.phoneme_hints
        ) or None
        if is_given(use_realtime):
            self._use_realtime_explicit = True
            resolved_realtime = use_realtime
        elif not self._use_realtime_explicit:
            resolved_realtime = resolved_model != "voxtral-mini-tts-2603"
        else:
            resolved_realtime = self._opts.use_realtime

        session = (self._opts.model, self._opts.use_realtime, self._session())

        if is_given(model):
            warn_if_deprecated_model(model)
            self._opts.model = model
        if is_given(voice):
            self._opts.voice = voice
            self._opts.ref_audio = None
        if is_given(voice_locale):
            self._opts.voice_locale = voice_locale or None
        if is_given(ref_audio):
            self._opts.ref_audio = ref_audio
            self._opts.voice = None
            self._opts.voice_locale = None
        if is_given(response_format):
            self._opts.response_format = response_format
        self._opts.expressiveness = resolved_expressiveness
        self._opts.phoneme_hints = resolved_hints
        self._opts.use_realtime = resolved_realtime

        self._capabilities.streaming = resolved_realtime
        if session != (self._opts.model, self._opts.use_realtime, self._session()):
            self._pool.invalidate()
            if self._initialized:
                self.prewarm()

    def prewarm(self) -> None:
        if self._capabilities.streaming and not self._closing:
            self._pool.prewarm()

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.SynthesizeStream:
        if not self._capabilities.streaming:
            return super().stream(conn_options=conn_options)
        return SynthesizeStream(tts=self, conn_options=conn_options)

    async def aclose(self) -> None:
        self._closing = True
        await self._pool.aclose()
        if self._closing_ws:
            await asyncio.gather(*self._closing_ws, return_exceptions=True)
        await super().aclose()

    async def _acquire(self, timeout: float) -> tuple[RealtimeSpeechConnection, float, bool]:
        started = time.perf_counter()
        while True:
            conn = await self._pool.get(timeout=timeout)
            if not conn.is_closed and conn._websocket.state is State.OPEN:
                return conn, time.perf_counter() - started, self._pool.last_connection_reused
            self._pool.remove(conn)

    def _discard(self, conn: RealtimeSpeechConnection) -> None:
        """Drop a socket cut off mid-request (e.g. barge-in) and warm the next one."""
        self._pool.remove(conn)
        self.prewarm()

    async def _connect_ws(self, timeout: float) -> RealtimeSpeechConnection:
        cfg = self._client.sdk_configuration
        rt = RealtimeSpeech(cfg)
        client_headers = getattr(cfg.async_client, "headers", None) or getattr(
            cfg.client, "headers", None
        )
        security = cfg.security() if callable(cfg.security) else cfg.security
        excluded = HOP_BY_HOP_HEADERS | (
            {"authorization"} if getattr(security, "api_key", None) else set()
        )
        http_headers = (
            {k: v for k, v in client_headers.items() if k.lower() not in excluded}
            if client_headers
            else None
        ) or None
        task = asyncio.create_task(
            rt.connect(
                model=self._opts.model,
                voice_id=self._opts.voice if self._opts.ref_audio is None else None,
                voice_locale=self._opts.voice_locale if self._opts.ref_audio is None else None,
                ref_audio=self._opts.ref_audio,
                response_format="pcm",
                streaming_mode="responsive",
                expressiveness=self._opts.expressiveness,
                phoneme_hints=self._opts.phoneme_hints,
                timeout_ms=int(timeout * 1000),
                http_headers=http_headers,
            )
        )
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except BaseException:

            async def _drain() -> None:
                try:
                    conn = await task
                except BaseException:
                    return
                await _close_quietly(conn)

            close_task = asyncio.create_task(_drain())
            self._closing_ws.add(close_task)
            close_task.add_done_callback(self._closing_ws.discard)
            raise

    def _session(self) -> dict[str, Any]:
        """The settings of the realtime session, used to detect when the pool must be invalidated."""
        session: dict[str, Any] = {"streaming_mode": "responsive", "response_format": "pcm"}
        if self._opts.ref_audio is not None:
            session["ref_audio"] = self._opts.ref_audio
        elif self._opts.voice is not None:
            session["voice"] = self._opts.voice
            if self._opts.voice_locale is not None:
                session["voice_locale"] = self._opts.voice_locale
        if self._opts.expressiveness is not None:
            session["expressiveness"] = self._opts.expressiveness
        if self._opts.phoneme_hints is not None:
            session["phoneme_hints"] = self._opts.phoneme_hints
        return session

    async def _close_ws(self, conn: RealtimeSpeechConnection) -> None:
        """Run the closing handshake off the critical path so the next reply does not wait."""
        task = asyncio.create_task(_close_quietly(conn))
        self._closing_ws.add(task)
        task.add_done_callback(self._closing_ws.discard)


class ChunkedStream(tts.ChunkedStream):
    """ChunkedStream for MistralAI TTS. Sends the full text to the API and
    returns the synthesized audio as a single chunk."""

    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        try:
            output_emitter.initialize(
                request_id=utils.shortuuid(),
                sample_rate=SAMPLE_RATE,
                num_channels=NUM_CHANNELS,
                mime_type=f"audio/{self._opts.response_format}",
            )
            params: dict[str, Any] = (
                {"ref_audio": self._opts.ref_audio}
                if self._opts.ref_audio is not None
                else {"voice_id": self._opts.voice or DEFAULT_VOICE}
            )
            if self._opts.ref_audio is None and self._opts.voice_locale is not None:
                params["voice_locale"] = self._opts.voice_locale
            if self._opts.expressiveness is not None:
                params["expressiveness"] = self._opts.expressiveness
            if self._opts.phoneme_hints is not None:
                params["phoneme_hints"] = self._opts.phoneme_hints

            stream = await self._tts._client.audio.speech.complete_async(
                model=self._opts.model,
                input=self.input_text,
                response_format=self._opts.response_format,
                timeout_ms=int(self._conn_options.timeout * 1000),
                stream=True,
                **params,
            )
            pcm = _Float32ToInt16() if self._opts.response_format == "pcm" else None
            async for ev in stream:
                if ev.event == "speech.audio.delta":
                    data = base64.b64decode(ev.data.audio_data)
                    if pcm is not None:
                        data = pcm.convert(data)
                    output_emitter.push(data)
                elif ev.event == "speech.audio.done":
                    self._set_token_usage(
                        input_tokens=ev.data.usage.prompt_tokens,
                        output_tokens=ev.data.usage.completion_tokens,
                    )

            output_emitter.flush()

        except (asyncio.TimeoutError, httpx2.TimeoutException) as e:
            raise APITimeoutError() from e
        except (SDKError, HTTPValidationError) as e:
            raise APIStatusError(
                e.message,
                status_code=e.status_code,
                request_id=e.headers.get("x-request-id"),
                body=e.body,
                retryable=e.status_code == 408 or e.status_code >= 500,
            ) from e
        except Exception as e:
            raise APIConnectionError() from e


class SynthesizeStream(tts.SynthesizeStream):
    """SynthesizeStream for MistralAI TTS: streams the text to the realtime websocket
    API as it is generated, and the speech back as it is synthesized."""

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, conn_options=conn_options)
        self._tts: TTS = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=SAMPLE_RATE,
            num_channels=NUM_CHANNELS,
            mime_type="audio/pcm",
            stream=True,
        )

        text = await self._next_text(until_flush=False)
        if text is None:
            return

        try:
            conn, acquire_s, reused = await self._tts._acquire(self._conn_options.timeout)
            self._acquire_time = acquire_s
            self._connection_reused = reused
            try:
                await self._synthesize(conn, text, output_emitter)
            except BaseException:
                self._tts._discard(conn)
                raise
            self._tts._pool.put(conn)

        except APIError:
            raise
        except RealtimeSpeechWSError as e:
            if isinstance(e.payload_raw, dict):
                raise _realtime_error(e.payload_raw) from e
            raise APIStatusError(
                str(e),
                status_code=e.code if isinstance(e.code, int) else -1,
                body=e.payload_typed.model_dump() if e.payload_typed is not None else None,
                retryable=False,
            ) from e
        except RealtimeSpeechException as e:
            if (status_error := _handshake_status_error(e)) is not None:
                raise status_error from e
            close = e.__cause__.rcvd if isinstance(e.__cause__, ConnectionClosed) else None
            code = e.code if e.code is not None else (close.code if close is not None else None)
            reason = (close.reason if close is not None else None) or str(e)
            if (close_error := _ws_close_error(code, reason)) is not None:
                raise close_error from e
            raise APIConnectionError() from e
        except ConnectionClosed as e:
            if (
                e.rcvd is not None
                and (close_error := _ws_close_error(e.rcvd.code, e.rcvd.reason or "")) is not None
            ):
                raise close_error from e
            raise APIConnectionError() from e
        except (asyncio.TimeoutError, TimeoutError) as e:
            raise APITimeoutError() from e
        except Exception as e:
            raise APIConnectionError() from e

    async def _synthesize(
        self, conn: RealtimeSpeechConnection, first_text: str, output_emitter: tts.AudioEmitter
    ) -> None:
        output_emitter.start_segment(segment_id=utils.shortuuid())
        input_tokens = output_tokens = 0
        text: str | None = first_text

        while text is not None:
            flushed = asyncio.Event()
            send = asyncio.create_task(self._send_text(conn, text, flushed))
            recv = asyncio.create_task(self._recv_audio(conn, flushed, output_emitter))
            try:
                (split, rest), usage = await asyncio.gather(send, recv)
            finally:
                await utils.aio.gracefully_cancel(send, recv)

            input_tokens += usage.get("prompt_tokens", 0)
            output_tokens += usage.get("completion_tokens", 0)
            if rest:
                text = rest
            else:
                text = await self._next_text(until_flush=True) if split else None

        self._set_token_usage(input_tokens=input_tokens, output_tokens=output_tokens)
        output_emitter.end_segment()

    async def _next_text(self, *, until_flush: bool) -> str | None:
        """The next text to synthesize, or None when the segment (with `until_flush`) or the
        input ended."""
        async for item in self._input_ch:
            if isinstance(item, self._FlushSentinel):
                if until_flush:
                    return None
            elif item.strip():
                return item
        return None

    async def _send_text(
        self, conn: RealtimeSpeechConnection, text: str, flushed: asyncio.Event
    ) -> tuple[bool, str]:
        """Send the text of a request up to the end of the segment, coalescing queued chunks into
        one append per `_APPEND_INTERVAL_S` and riding trailing text on `input_text.flush`. Returns
        whether the request was cut short, so that the segment goes on, and the part of the text
        which didn't fit in it, to send first in the next request."""
        self._mark_started()
        head, rest = _cut(text, _MAX_REQUEST_CHARS, force=True)
        pending = head
        taken = len(head)
        split = bool(rest)

        if not split:
            loop = asyncio.get_running_loop()
            due = loop.time() + _APPEND_INTERVAL_S
            while True:
                item = await self._next_input(due if pending else None)
                if isinstance(item, _AppendDue):
                    await conn.send_text(pending)
                    pending = ""
                    due = loop.time() + _APPEND_INTERVAL_S
                    continue
                if not isinstance(item, str):
                    break

                chunk_head, chunk_rest = _cut(item, _MAX_REQUEST_CHARS - taken, force=False)
                if chunk_head:
                    if not pending:
                        due = loop.time() + _APPEND_INTERVAL_S
                    pending += chunk_head
                    taken += len(chunk_head)
                if (
                    chunk_rest
                    or taken >= _MAX_REQUEST_CHARS
                    or (
                        taken >= _SPLIT_AFTER_CHARS
                        and chunk_head.rstrip(" ").endswith(_SENTENCE_ENDS)
                    )
                ):
                    rest = chunk_rest
                    split = True
                    break

        await conn.flush(pending or None)
        flushed.set()
        return split, rest

    async def _next_input(
        self, due: float | None
    ) -> str | tts.SynthesizeStream._FlushSentinel | _AppendDue | None:
        if not self._input_ch.empty():
            return self._input_ch.recv_nowait()
        if self._input_ch.closed:
            return None
        if due is None:
            try:
                return await self._input_ch.recv()
            except utils.aio.ChanClosed:
                return None
        remaining = due - asyncio.get_running_loop().time()
        if remaining <= 0:
            return _AppendDue()
        try:
            return await asyncio.wait_for(self._input_ch.recv(), timeout=remaining)
        except (asyncio.TimeoutError, TimeoutError):
            return _AppendDue()
        except utils.aio.ChanClosed:
            return None

    async def _recv_audio(
        self,
        conn: RealtimeSpeechConnection,
        flushed: asyncio.Event,
        output_emitter: tts.AudioEmitter,
    ) -> dict[str, int]:
        pcm = _Float32ToInt16()
        while True:
            try:
                message = await asyncio.wait_for(conn._websocket.recv(), self._conn_options.timeout)
            except (asyncio.TimeoutError, TimeoutError):
                # nothing is expected until the text is flushed, it can still be generated
                if flushed.is_set():
                    raise
                continue

            event = json.loads(message)
            event_type = event.get("type")
            if event_type == "speech.audio.delta":
                output_emitter.push(pcm.convert(base64.b64decode(event["audio_data"])))
            elif event_type == "speech.audio.done":
                usage: dict[str, int] = event.get("usage") or {}
                return usage
            elif event_type == "error":
                raise _realtime_error(event)


class _AppendDue:
    """Marker returned when the coalescing window elapses with no further queued input."""


async def _close_quietly(conn: RealtimeSpeechConnection) -> None:
    reader = asyncio.create_task(_drain_ws(conn))
    try:
        await conn.close()
    finally:
        await utils.aio.gracefully_cancel(reader)


async def _drain_ws(conn: RealtimeSpeechConnection) -> None:
    with contextlib.suppress(ConnectionClosed, ConcurrencyError):
        async for _ in conn._websocket:
            pass


class _Float32ToInt16:
    """Converts the float32 PCM of the realtime API to 16-bit PCM, whatever how it is chunked."""

    def __init__(self) -> None:
        self._remainder = b""

    def convert(self, data: bytes) -> bytes:
        data = self._remainder + data
        usable = len(data) - len(data) % 4
        self._remainder = data[usable:]
        samples = np.frombuffer(data[:usable], dtype="<f4")
        pcm: bytes = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        return pcm


def _handshake_status_error(e: RealtimeSpeechException) -> APIStatusError | None:
    """Map a websocket handshake rejection (e.g. HTTP 401/403/404) to an APIStatusError."""
    response = getattr(e.__cause__, "response", None)
    status_code = getattr(response, "status_code", None)
    if not isinstance(status_code, int):
        return None

    headers = getattr(response, "headers", None)
    body = getattr(response, "body", None)
    return APIStatusError(
        str(e),
        status_code=status_code,
        request_id=headers.get("x-request-id") if headers is not None else None,
        body=body.decode(errors="replace") if isinstance(body, bytes) else body,
        retryable=status_code == 408 or status_code >= 500,
    )


def _ws_close_error(code: int | None, reason: str) -> APIStatusError | None:
    if code == _FORBIDDEN_CLOSE_CODE:
        return APIStatusError(
            reason or "the realtime speech connection was refused",
            status_code=403,
            body=reason,
            retryable=False,
        )
    if code == 1008:
        return APIStatusError(
            reason or "the realtime speech connection was rejected",
            status_code=code,
            body=reason,
            retryable="internal server error" in reason.lower(),
        )
    return None


def _realtime_error(event: dict[str, Any]) -> APIStatusError:
    error = event.get("error") or {}
    code = error.get("code")
    return APIStatusError(
        str(error.get("message", "realtime speech error")),
        status_code=code if isinstance(code, int) else -1,
        body=error,
        retryable=False,
    )


_FORBIDDEN_CLOSE_CODE = 4403
_APPEND_INTERVAL_S = 0.05
_SPLIT_AFTER_CHARS = 1500
_MAX_REQUEST_CHARS = 2500
_SENTENCE_ENDS = (".", "!", "?", "…", "\n")


def _cut(text: str, room: int, *, force: bool) -> tuple[str, str]:
    """Cut `text` to at most `room` characters, at the last sentence end, else at the last
    space. Without such a boundary the text is cut anywhere if `force` is set, and kept whole
    for the next request otherwise."""
    if len(text) <= room:
        return text, ""
    window = text[: max(room, 0)]
    for i in range(len(window) - 1, -1, -1):
        if window[i] in _SENTENCE_ENDS:
            return text[: i + 1], text[i + 1 :]
    i = window.rfind(" ")
    if i > 0:
        return text[:i], text[i:]
    return (window, text[len(window) :]) if force else ("", text)
