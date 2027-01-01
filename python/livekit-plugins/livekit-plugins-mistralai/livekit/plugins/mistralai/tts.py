from __future__ import annotations

import asyncio
import base64
import os
import uuid
import weakref
from collections import deque
from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal, NotRequired, TypedDict, assert_never

import httpx2  # mistralai raises httpx2.TimeoutException from its http client
import numpy as np
from pydantic import Field, JsonValue

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    TokenUsage,
    tokenize,
    tts,
)
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given
from mistralai.client import Mistral, models
from mistralai.client.errors import HTTPValidationError, SDKError
from mistralai.client.models import SpeechStreamAudioDelta, SpeechStreamDone

from ._http import close_client, realtime_ws_target, request_timeout_ms
from .models import TTSModels, TTSVoices, warn_if_deprecated_model

DEFAULT_MODEL: TTSModels = "voxtral-mini-tts-3"
DEFAULT_VOICE: TTSVoices = "en_paul_neutral"

SAMPLE_RATE: int = 24000
NUM_CHANNELS: int = 1
_APPEND_INTERVAL_S: float = 0.08

RESPONSE_FORMAT = Literal["mp3", "wav", "pcm", "opus", "flac"]
DEFAULT_RESPONSE_FORMAT: RESPONSE_FORMAT = "pcm"


@dataclass
class _TTSOptions:
    model: TTSModels | str = DEFAULT_MODEL
    voice: TTSVoices | str | None = DEFAULT_VOICE
    response_format: RESPONSE_FORMAT = DEFAULT_RESPONSE_FORMAT
    ref_audio: str | None = None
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
        self._opts = _TTSOptions(use_realtime=resolved_use_realtime)
        self._owns_client = client is None
        self._client = client or Mistral(api_key=mistral_api_key)
        self._initialized = False
        self._streams = weakref.WeakSet[tts.SynthesizeStream]()
        self._mux = _Mux(self._client, self._opts)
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

    def prewarm(self) -> None:
        if self._capabilities.streaming:
            self._mux.prewarm()

    async def aclose(self) -> None:
        for stream in list(self._streams):
            await stream.aclose()
        self._streams.clear()
        await self._mux.aclose()
        if self._owns_client:
            await close_client(self._client)

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "mistralai"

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
        sentence_tokenizer: NotGivenOr[tokenize.SentenceTokenizer] = NOT_GIVEN,
        pacing: NotGivenOr[tts.SentenceStreamPacer | None] = NOT_GIVEN,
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
            sentence_tokenizer: What splits the text into the chunks the TTS is sent.
            pacing: A ``SentenceStreamPacer``, or ``None`` to send each chunk as soon as it is
                split.
        """
        resolved_model = model if is_given(model) else self._opts.model
        resolved_realtime = use_realtime if is_given(use_realtime) else self._opts.use_realtime
        with self._updating_options(sentence_tokenizer=sentence_tokenizer, pacing=pacing):
            if is_given(voice) and is_given(ref_audio):
                raise ValueError("Only one of 'voice' or 'ref_audio' may be provided, not both")
            if self._initialized and resolved_realtime != self._opts.use_realtime:
                raise ValueError(
                    "can't change use_realtime after initialization; create a new TTS instance"
                )
            if resolved_realtime and resolved_model == "voxtral-mini-tts-2603":
                raise ValueError(
                    "voxtral-mini-tts-2603 does not support realtime streaming; "
                    "create a TTS instance with use_realtime=False"
                )

        resolved_hints = (
            {word: phones.copy() for word, phones in phoneme_hints.items()}
            if is_given(phoneme_hints)
            else self._opts.phoneme_hints
        ) or None

        before = (self._opts.model, self._opts.use_realtime, _realtime_session_payload(self._opts))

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
        if is_given(expressiveness):
            self._opts.expressiveness = expressiveness
        self._opts.phoneme_hints = resolved_hints
        self._opts.use_realtime = resolved_realtime

        after = (self._opts.model, self._opts.use_realtime, _realtime_session_payload(self._opts))
        if before != after:
            self._mux.invalidate()
            if self._initialized and resolved_realtime:
                self.prewarm()

    def _synthesize(
        self, chunk: tts.SpeechChunk, *, conn_options: APIConnectOptions
    ) -> tts.ChunkedStream:
        return ChunkedStream(
            tts=self,
            input_text=chunk.text,
            conn_options=conn_options,
            opts=replace(self._opts),
            client=self._client,
        )

    def _stream(self, *, conn_options: APIConnectOptions) -> tts.SynthesizeStream:
        if not self._opts.use_realtime:
            return super()._stream(conn_options=conn_options)
        stream = SynthesizeStream(tts=self, conn_options=conn_options)
        self._streams.add(stream)
        return stream


class _Session(TypedDict):
    request_id: NotRequired[str]


class _SessionCreated(TypedDict):
    type: Literal["session.created"]
    session: NotRequired[_Session | None]


class _SessionUpdated(TypedDict):
    type: Literal["session.updated"]


class _AudioDelta(TypedDict):
    type: Literal["speech.audio.delta"]
    audio_data: str


class _Usage(TypedDict):
    prompt_tokens: NotRequired[int | None]
    completion_tokens: NotRequired[int | None]


class _AudioDone(TypedDict):
    type: Literal["speech.audio.done"]
    usage: NotRequired[_Usage | None]


class _ErrorDetail(TypedDict):
    message: NotRequired[JsonValue]
    code: NotRequired[int]


class _Error(TypedDict):
    type: Literal["error"]
    error: _ErrorDetail


_Frame = Annotated[
    _SessionCreated | _SessionUpdated | _AudioDelta | _AudioDone | _Error,
    Field(discriminator="type"),
]


class _SessionUpdate(TypedDict):
    type: Literal["session.update"]
    session: dict[str, Any]


class _TextAppend(TypedDict):
    type: Literal["input_text.append"]
    text: str


class _TextFlush(TypedDict):
    type: Literal["input_text.flush"]
    text: NotRequired[str]


_Command = _SessionUpdate | _TextAppend | _TextFlush


class _Float32ToInt16:
    """Converts the float32 PCM of the Mistral speech API to 16-bit PCM across arbitrary chunk boundaries."""

    def __init__(self) -> None:
        self._remainder = b""

    def convert(self, data: bytes) -> bytes:
        data = self._remainder + data
        usable = len(data) - len(data) % 4
        self._remainder = data[usable:]
        samples = np.frombuffer(data[:usable], dtype="<f4")
        pcm: bytes = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        return pcm


def _realtime_session_payload(opts: _TTSOptions) -> dict[str, Any]:
    payload: dict[str, Any] = {"response_format": "pcm"}
    if opts.ref_audio is not None:
        payload["ref_audio"] = opts.ref_audio
    else:
        payload["voice"] = opts.voice or DEFAULT_VOICE
        if opts.voice_locale is not None:
            payload["voice_locale"] = opts.voice_locale
    if opts.expressiveness is not None:
        payload["expressiveness"] = opts.expressiveness
    if opts.phoneme_hints is not None:
        payload["phoneme_hints"] = opts.phoneme_hints
    return payload


class _Mux(tts.WebSocketMultiplexer[_Frame, _Command]):
    """Pool of configured Voxtral realtime TTS sockets, each carrying one stream at a time and
    reused across turns after ``speech.audio.done``."""

    routed = False
    awaits_ready = True

    def __init__(self, client: Mistral, opts: _TTSOptions) -> None:
        self._client = client
        self._opts = opts

    async def connect(self, conn_options: APIConnectOptions) -> tts.WebSocketTarget:
        url, headers = realtime_ws_target(
            self._client, path="/v1/audio/speech/realtime", model=self._opts.model
        )
        return tts.WebSocketTarget(url, headers=headers)

    def setup(self) -> _SessionUpdate:
        return _SessionUpdate(
            type="session.update",
            session=_realtime_session_payload(self._opts),
        )

    def ready(self, message: _Frame) -> bool:
        return message["type"] == "session.updated"

    def route(self, message: _Frame) -> str | None:
        if message["type"] == "error":
            error = message["error"]
            raise APIStatusError(
                "Mistral speech error",
                status_code=error.get("code", -1),
                body=error,
                detail=str(error.get("message")),
            )
        return None


class SynthesizeStream(tts.WebSocketStream[_Frame, _Command]):
    """Realtime speech synthesis stream for Voxtral TTS."""

    mime_type = "audio/pcm"

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, conn_options=conn_options)
        self.multiplexer = tts._mux
        self._open = deque[str]()
        self._pcm = _Float32ToInt16()
        self._pending_text: list[str] = []
        self._flush_handle: asyncio.TimerHandle | None = None

    def _cancel_flush_timer(self) -> None:
        if self._flush_handle is not None:
            self._flush_handle.cancel()
            self._flush_handle = None

    def _drain_pending_text(self) -> str:
        self._cancel_flush_timer()
        text = "".join(self._pending_text)
        self._pending_text.clear()
        return text

    def _flush_pending_text(self) -> None:
        self._flush_handle = None
        if text := self._drain_pending_text():
            self.send_now(_TextAppend(type="input_text.append", text=text))

    def encode(self, item: tts.SegmentInput | tts.EndOfText) -> _Command | None:
        match item:
            case tts.SegmentStart(segment_id=segment_id):
                self._open.append(segment_id)
                self._drain_pending_text()
                return None
            case tts.SegmentText(chunk=chunk):
                self._pending_text.append(chunk.text)
                if self._flush_handle is None:
                    self._flush_handle = asyncio.get_running_loop().call_later(
                        _APPEND_INTERVAL_S, self._flush_pending_text
                    )
                return None
            case tts.SegmentEnd():
                trailing = self._drain_pending_text()
                if trailing:
                    return _TextFlush(type="input_text.flush", text=trailing)
                return _TextFlush(type="input_text.flush")
            case tts.EndOfText():
                self._drain_pending_text()
                return None
            case _:
                assert_never(item)

    async def aclose(self) -> None:
        self._cancel_flush_timer()
        await super().aclose()

    def on_message(
        self,
        message: _SessionCreated | _SessionUpdated | _AudioDelta | _AudioDone | _Error,
    ) -> None:
        if message["type"] == "session.created":
            if request_id := (message.get("session") or _Session()).get("request_id"):
                self.report(tts.ProviderRequestId(request_id))
        elif message["type"] == "session.updated":
            return
        elif message["type"] == "speech.audio.delta":
            pcm = self._pcm.convert(base64.b64decode(message["audio_data"]))
            if pcm and self._open:
                self.report(tts.SegmentAudio(segment_id=self._open[0], data=pcm))
        elif message["type"] == "speech.audio.done":
            if not self._open:
                return
            segment_id = self._open.popleft()
            self._pcm = _Float32ToInt16()
            if usage := message.get("usage"):
                self.report(
                    tts.SegmentUsage(
                        segment_id=segment_id,
                        usage=TokenUsage(
                            input_tokens=usage.get("prompt_tokens") or 0,
                            output_tokens=usage.get("completion_tokens") or 0,
                        ),
                    )
                )
            self.report(tts.SegmentDone(segment_id=segment_id))
        elif message["type"] == "error":
            error = message["error"]
            raise APIStatusError(
                "Mistral speech error",
                status_code=error.get("code", -1),
                body=error,
                detail=str(error.get("message")),
            )
        else:
            self._skip_unknown_message(message)


class ChunkedStream(tts.ChunkedStream):
    """ChunkedStream for MistralAI TTS. Sends the full text to the API and
    returns the synthesized audio as a single chunk."""

    def __init__(
        self,
        *,
        tts: TTS,
        input_text: str,
        conn_options: APIConnectOptions,
        opts: _TTSOptions,
        client: Mistral,
    ) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._opts = opts
        self._client = client

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        timeout_ms = request_timeout_ms(self._conn_options)
        try:
            output_emitter.initialize(
                request_id=str(uuid.uuid4()),
                sample_rate=SAMPLE_RATE,
                num_channels=NUM_CHANNELS,
                mime_type=f"audio/{self._opts.response_format}",
            )
            kwargs: dict[str, Any] = {
                "model": self._opts.model,
                "input": self.input_text,
                "response_format": self._opts.response_format,
                "timeout_ms": timeout_ms,
                "retries": None,
                "stream": True,
            }
            if self._opts.ref_audio is not None:
                kwargs["ref_audio"] = self._opts.ref_audio
            else:
                kwargs["voice_id"] = self._opts.voice or DEFAULT_VOICE
                if self._opts.voice_locale is not None:
                    kwargs["voice_locale"] = self._opts.voice_locale
            if self._opts.expressiveness is not None:
                kwargs["expressiveness"] = self._opts.expressiveness
            if self._opts.phoneme_hints is not None:
                kwargs["phoneme_hints"] = self._opts.phoneme_hints

            stream = await self._client.audio.speech.complete_async(**kwargs)
            pcm = _Float32ToInt16() if self._opts.response_format == "pcm" else None
            async with stream:
                async for ev in stream:
                    if isinstance(ev.data, SpeechStreamAudioDelta):
                        data = base64.b64decode(ev.data.audio_data)
                        if pcm is not None:
                            data = pcm.convert(data)
                        output_emitter.push(data)
                    elif isinstance(ev.data, SpeechStreamDone):
                        usage = ev.data.usage
                        output_emitter.report_usage(
                            TokenUsage(
                                input_tokens=usage.prompt_tokens or 0,
                                output_tokens=usage.completion_tokens or 0,
                            )
                        )

            output_emitter.flush()

        except APIError:
            raise
        except (TimeoutError, httpx2.TimeoutException) as e:
            raise APITimeoutError() from e
        except (SDKError, HTTPValidationError) as e:
            raise APIStatusError(
                e.message,
                status_code=e.status_code,
                request_id=e.headers.get("x-request-id"),
                body=e.body,
            ) from e
        except Exception as e:
            raise APIConnectionError() from e
