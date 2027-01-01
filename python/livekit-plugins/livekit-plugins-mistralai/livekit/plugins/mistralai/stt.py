from __future__ import annotations

import asyncio
import base64
import os
import re
import weakref
from dataclasses import dataclass
from typing import Annotated, Any, Literal, NotRequired, TypedDict, assert_never

import httpx2  # mistralai raises httpx2.TimeoutException from its http client
from pydantic import Field, JsonValue

from livekit import rtc
from livekit.agents import (
    VAD,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    TokenUsage,
    VADEventType,
    VADStream,
    stt,
    utils,
)
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    NotGivenOr,
)
from livekit.agents.utils import is_given
from livekit.agents.voice.io import TranscriptChunk
from mistralai.client import Mistral
from mistralai.client.errors import HTTPValidationError, SDKError

from ._http import close_client, realtime_ws_target, request_timeout_ms
from .models import STTModels, warn_if_deprecated_model

DEFAULT_MODEL: STTModels = "voxtral-mini-transcribe-realtime-3"
_V3_REALTIME_RE = re.compile(r"-transcribe-realtime-3(-|$)")

SAMPLE_RATE: int = 16000
NUM_CHANNELS: int = 1
_DEFAULT_TURN_END_TIMEOUT_S: float = 3.0
_WATCHDOG_MARGIN_S: float = 0.5


class TurnDetection(TypedDict, total=False):
    """Server-side turn detection settings for realtime STT models.

    All fields are optional; the server applies its defaults to the ones left out.
    The thresholds must satisfy ``start_threshold >= eager_end_threshold > end_threshold``
    and ``end_timeout_ms`` must be at least ``min_silence_ms``.
    """

    start_threshold: float
    eager_end_threshold: float
    end_threshold: float
    min_silence_ms: int
    end_timeout_ms: int | None


@dataclass
class _STTOptions:
    model: STTModels | str = DEFAULT_MODEL
    language: LanguageCode | None = None
    context_bias: list[str] | None = None
    target_streaming_delay_ms: int | None = None
    diarize: bool = False
    turn_detection: TurnDetection | None = None


class STT(stt.STT):
    def __init__(
        self,
        client: Mistral | None = None,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        model: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        context_bias: NotGivenOr[list[str]] = NOT_GIVEN,
        target_streaming_delay_ms: NotGivenOr[int] = NOT_GIVEN,
        diarize: NotGivenOr[bool] = NOT_GIVEN,
        turn_detection: NotGivenOr[TurnDetection | None] = NOT_GIVEN,
        vad: VAD | None = None,
    ):
        """
        Create a new instance of MistralAI STT.

        Args:
            client: Optional pre-configured MistralAI client instance.
            api_key: Your Mistral AI API key. If not provided, will use the MISTRAL_API_KEY environment variable.
            model: The Mistral AI model to use for transcription, default is the realtime
                "voxtral-mini-transcribe-realtime-3".
            language: The optional language code to use for better transcription accuracy if language is already known (e.g., "fr" for French).
            context_bias: Up to 100 words or phrases to guide the model toward good spelling or names or domain-specific vocabulary.
            target_streaming_delay_ms: Target streaming delay in milliseconds for realtime mode.
            diarize: Label each piece of text with its speaker (``speaker_id``).
                Diarization can't be used together with server-side turn detection, so enabling ``diarize``
                disables ``turn_detection`` by default, and passing both raises a ``ValueError``.
            turn_detection: Server-side turn detection for realtime transcription. Enabled with the server
                defaults on Voxtral 3 realtime models when not provided, unless ``diarize`` is enabled or a
                ``vad`` is given. Pass a :class:`TurnDetection` dict to tune it, or ``None`` to disable it.
            vad: Optional Voice Activity Detector run by the plugin in realtime mode. Takes precedence over
                server-side turn detection and can't be used with an explicit ``turn_detection``.
        """
        resolved_model = model if is_given(model) else DEFAULT_MODEL
        is_realtime = "realtime" in resolved_model
        resolved_diarize = diarize if is_given(diarize) else False

        mistral_api_key = api_key if is_given(api_key) else os.environ.get("MISTRAL_API_KEY")
        if not client and not mistral_api_key:
            raise ValueError("Mistral AI API key is required. Set MISTRAL_API_KEY or pass api_key")

        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=is_realtime,
                interim_results=is_realtime,
                diarization=resolved_diarize,
                aligned_transcript=False,
                offline_recognize=not is_realtime,
                reports_usage=True,
                transcribes_after_speech_ends=True,
            )
        )
        self._opts = _STTOptions(model=resolved_model, diarize=resolved_diarize)
        self._vad = vad if is_realtime else None
        self._turn_detection_explicit = is_given(turn_detection)
        self._owns_client = client is None
        self._client = client or Mistral(api_key=mistral_api_key)
        self._streams = weakref.WeakSet[SpeechStream]()
        self.update_options(
            model=resolved_model,
            language=language,
            context_bias=context_bias,
            target_streaming_delay_ms=target_streaming_delay_ms,
            turn_detection=turn_detection,
        )

    def _realtime_target(self) -> stt.WebSocketTarget:
        url, headers = realtime_ws_target(
            self._client, path="/v1/audio/transcriptions/realtime", model=self._opts.model
        )
        return stt.WebSocketTarget(url, headers=headers)

    def _turn_end_timeout(self) -> float | None:
        td = self._opts.turn_detection
        if td is None:
            return None
        timeout_ms = td.get("end_timeout_ms")
        if timeout_ms is None:
            return _DEFAULT_TURN_END_TIMEOUT_S + _WATCHDOG_MARGIN_S
        return timeout_ms / 1000.0 + _WATCHDOG_MARGIN_S

    async def aclose(self) -> None:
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
        model: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        context_bias: NotGivenOr[list[str]] = NOT_GIVEN,
        target_streaming_delay_ms: NotGivenOr[int] = NOT_GIVEN,
        turn_detection: NotGivenOr[TurnDetection | None] = NOT_GIVEN,
    ) -> None:
        """
        Update the STT options.

        Args:
            model: The Mistral AI model to use for transcription (must stay batch or realtime).
            language: The optional language code to use for better transcription accuracy (e.g., "fr").
            context_bias: Up to 100 words or phrases to guide spelling or domain-specific vocabulary.
            target_streaming_delay_ms: Target streaming delay in milliseconds for realtime mode.
            turn_detection: Server-side turn detection settings for realtime transcription.
        """
        if is_given(model):
            warn_if_deprecated_model(model)
        resolved_model = model if is_given(model) else self._opts.model
        is_v3 = _V3_REALTIME_RE.search(resolved_model) is not None

        new_turn_detection: TurnDetection | None
        if is_given(turn_detection):
            new_turn_detection = turn_detection.copy() if turn_detection is not None else None
        elif not is_v3 or self._opts.diarize or self._vad is not None:
            new_turn_detection = None
        elif self._turn_detection_explicit:
            new_turn_detection = self._opts.turn_detection
        else:
            new_turn_detection = (
                self._opts.turn_detection if self._opts.turn_detection is not None else {}
            )

        if ("realtime" in resolved_model) != self.capabilities.streaming:
            raise ValueError(
                f"can't switch from {self._opts.model} to {resolved_model}: this STT was created "
                f"with a {'realtime' if self.capabilities.streaming else 'batch'} model, "
                "create a new STT to use the other kind"
            )
        if self.capabilities.streaming and not is_v3:
            if self._opts.diarize:
                raise ValueError(f"diarization is not supported by {resolved_model}")
            if new_turn_detection is not None:
                raise ValueError(f"turn detection is not supported by {resolved_model}")
        if self._opts.diarize and new_turn_detection is not None:
            raise ValueError("diarization and turn detection can't be used together")
        if self._vad is not None and new_turn_detection is not None:
            raise ValueError("a vad and turn detection can't be used together")
        if any(not stream.closed for stream in self._streams) and (
            (new_turn_detection is not None) != (self._opts.turn_detection is not None)
        ):
            raise ValueError(
                "can't enable or disable turn_detection while a stream is active; "
                "create a new STT or stream"
            )

        new_context_bias = (
            (list(context_bias) if context_bias else None)
            if is_given(context_bias)
            else self._opts.context_bias
        )

        session_changed = (
            resolved_model != self._opts.model
            or new_turn_detection != self._opts.turn_detection
            or (
                is_given(target_streaming_delay_ms)
                and target_streaming_delay_ms != self._opts.target_streaming_delay_ms
            )
            or (
                is_given(language)
                and (LanguageCode(language) if language else None) != self._opts.language
            )
            or new_context_bias != self._opts.context_bias
        )

        self._opts.model = resolved_model
        if is_given(turn_detection):
            self._turn_detection_explicit = True
        self._opts.turn_detection = new_turn_detection
        if is_given(language):
            self._opts.language = LanguageCode(language) if language else None
        self._opts.context_bias = new_context_bias
        if is_given(target_streaming_delay_ms):
            self._opts.target_streaming_delay_ms = target_streaming_delay_ms

        if session_changed and self.capabilities.streaming:
            for stream in list(self._streams):
                stream.reconnect("options changed")

    async def update_turn_detection(self, turn_detection: TurnDetection) -> None:
        """Update server-side ``turn_detection`` thresholds mid-session without reconnecting.

        To enable or disable turn detection, use :meth:`update_options` instead.
        """
        if self._opts.turn_detection is None:
            raise ValueError(
                "turn detection is not enabled; use update_options(turn_detection=...) to enable it"
            )
        new_td = turn_detection.copy()
        self._opts.turn_detection = new_td
        turn_end_timeout = self._turn_end_timeout()
        for stream in list(self._streams):
            stream._update_turn_detection(new_td, turn_end_timeout=turn_end_timeout)

    async def _recognize_impl(
        self,
        buffer: list[rtc.AudioFrame] | rtc.AudioFrame,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        timeout_ms = request_timeout_ms(conn_options)
        try:
            # a per-call language applies to this request only
            language_code = LanguageCode(language) if is_given(language) else self._opts.language
            data = rtc.combine_audio_frames(buffer).to_wav_bytes()

            resp = await self._client.audio.transcriptions.complete_async(
                model=self._opts.model,
                file={"content": data, "file_name": "audio.wav"},
                language=language_code if language_code else None,
                context_bias=self._opts.context_bias if self._opts.context_bias else None,
                diarize=self._opts.diarize,
                timestamp_granularities=["segment"] if not language_code else None,
                timeout_ms=timeout_ms,
                retries=None,
            )

            return stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[
                    stt.SpeechData(
                        text=resp.text,
                        language=LanguageCode(resp.language)
                        if resp.language
                        else language_code or LanguageCode(""),
                        start_time=(resp.segments[0].start or 0.0) if resp.segments else 0.0,
                        end_time=(resp.segments[-1].end or 0.0) if resp.segments else 0.0,
                        speaker_id=next(
                            (seg.speaker_id for seg in resp.segments or [] if seg.speaker_id), None
                        ),
                        words=[
                            TranscriptChunk(
                                text=segment.text,
                                start_time=segment.start if segment.start is not None else None,
                                end_time=segment.end if segment.end is not None else None,
                                speaker_id=segment.speaker_id or None,
                            )
                            for segment in resp.segments
                        ]
                        if resp.segments
                        else None,
                    ),
                ],
            )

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

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        stream_cls = (
            _ProviderVadSpeechStream
            if (self._opts.turn_detection is not None or self._vad is not None)
            else SpeechStream
        )
        stream = stream_cls(
            stt=self, conn_options=conn_options, language=language, vad_instance=self._vad
        )
        self._streams.add(stream)
        return stream


class _Session(TypedDict):
    request_id: NotRequired[str]


class _SessionCreated(TypedDict):
    type: Literal["session.created"]
    session: NotRequired[_Session | None]


class _SessionUpdated(TypedDict):
    type: Literal["session.updated"]


class _Language(TypedDict):
    type: Literal["transcription.language"]
    audio_language: NotRequired[str | None]


class _TextDelta(TypedDict):
    type: Literal["transcription.text.delta"]
    text: str
    speaker_id: NotRequired[str | None]


class _Segment(TypedDict):
    text: str
    start: NotRequired[float | None]
    end: NotRequired[float | None]
    speaker_id: NotRequired[str | None]


class _SegmentDelta(TypedDict):
    type: Literal["transcription.segment"]
    text: str
    start: NotRequired[float | None]
    end: NotRequired[float | None]
    speaker_id: NotRequired[str | None]


class _Usage(TypedDict):
    prompt_tokens: NotRequired[int | None]
    completion_tokens: NotRequired[int | None]
    prompt_audio_seconds: NotRequired[int | None]


class _Done(TypedDict):
    type: Literal["transcription.done", "transcription.flush_done"]
    text: NotRequired[str | None]
    language: NotRequired[str | None]
    segments: NotRequired[list[_Segment] | None]
    usage: NotRequired[_Usage | None]


class _TurnStart(TypedDict):
    type: Literal["turn.start"]


class _TurnEagerEnd(TypedDict):
    type: Literal["turn.eager_end"]
    text: NotRequired[str | None]


class _TurnResume(TypedDict):
    type: Literal["turn.resume"]


class _TurnEnd(TypedDict):
    type: Literal["turn.end"]
    text: NotRequired[str | None]
    language: NotRequired[str | None]
    usage: NotRequired[_Usage | None]


class _ErrorDetail(TypedDict):
    message: NotRequired[JsonValue]
    code: NotRequired[int]


class _Error(TypedDict):
    type: Literal["error"]
    error: _ErrorDetail


_Message = Annotated[
    _SessionCreated
    | _SessionUpdated
    | _Language
    | _TextDelta
    | _SegmentDelta
    | _Done
    | _TurnStart
    | _TurnEagerEnd
    | _TurnResume
    | _TurnEnd
    | _Error,
    Field(discriminator="type"),
]


class _AudioAppend(TypedDict):
    type: Literal["input_audio.append"]
    audio: str


class _AudioControl(TypedDict):
    type: Literal["input_audio.flush", "input_audio.flush_now", "input_audio.end"]


class _SessionUpdate(TypedDict):
    type: Literal["session.update"]
    session: dict[str, Any]


_Command = _AudioAppend | _AudioControl | _SessionUpdate


class SpeechStream(stt.WebSocketStream[_Message, _Command]):
    """Realtime speech recognition stream for Voxtral Realtime."""

    frame_ms = 50
    # audio waits for session.created
    awaits_ready = True

    def __init__(
        self,
        *,
        stt: STT,
        conn_options: APIConnectOptions,
        language: NotGivenOr[str] = NOT_GIVEN,
        vad_instance: VAD | None = None,
    ) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=SAMPLE_RATE)
        self._mistral = stt
        self._vad = vad_instance
        self._vad_stream: VADStream | None = None
        self._request_id = ""
        self._text = ""
        self._speaker_id: str | None = None
        self._segments: list[_Segment] = []
        self._audio_duration = 0.0
        self._reported_audio_duration = 0.0
        self._stream_language = LanguageCode(language) if is_given(language) else None
        self._detected_language: LanguageCode | None = None
        self._speaking = False
        self._audio_ended = False
        self._flushed_with_flush_now = False
        self._watchdog_flushing = False
        self._turn_end_timeout = stt._turn_end_timeout()
        self._watchdog_handle: asyncio.TimerHandle | None = None

    @property
    def _current_language(self) -> LanguageCode:
        opts = self._mistral._opts
        session_language = opts.language if _V3_REALTIME_RE.search(opts.model) is not None else None
        return (
            self._detected_language or self._stream_language or session_language or LanguageCode("")
        )

    def _cancel_watchdog(self) -> None:
        if self._watchdog_handle is not None:
            self._watchdog_handle.cancel()
            self._watchdog_handle = None

    def _reset_watchdog(self) -> None:
        self._cancel_watchdog()
        if not self._speaking or self._turn_end_timeout is None:
            return
        self._watchdog_handle = asyncio.get_running_loop().call_later(
            self._turn_end_timeout, self._on_watchdog_timeout
        )

    def _on_watchdog_timeout(self) -> None:
        self._watchdog_handle = None
        if not self._speaking:
            return
        self._watchdog_flushing = True
        self._flushed_with_flush_now = True
        self.send_now(_AudioControl(type="input_audio.flush_now"))

    def _update_turn_detection(
        self, turn_detection: TurnDetection, *, turn_end_timeout: float | None
    ) -> None:
        self._turn_end_timeout = turn_end_timeout
        self.send_now(
            _SessionUpdate(type="session.update", session={"turn_detection": dict(turn_detection)})
        )
        if self._speaking:
            self._reset_watchdog()

    def _session_payload(self) -> dict[str, Any]:
        opts = self._mistral._opts
        session: dict[str, Any] = {}
        if opts.target_streaming_delay_ms is not None:
            session["target_streaming_delay_ms"] = opts.target_streaming_delay_ms
        if _V3_REALTIME_RE.search(opts.model) is not None:
            lang = self._stream_language or opts.language
            if lang:
                session["language"] = str(lang)
            if opts.context_bias:
                session["context_bias"] = opts.context_bias
            if opts.diarize:
                session["diarize"] = True
            if opts.turn_detection is not None:
                session["turn_detection"] = dict(opts.turn_detection)
        return session

    async def _run(self) -> None:
        try:
            if self._vad is None:
                await super()._run()
                return
            vad_stream = self._vad_stream = self._vad.stream()
            try:
                async with utils.aio.TaskSet() as tasks:
                    await tasks.first_completed(super()._run(), self._listen(vad_stream))
            finally:
                self._vad_stream = None
                await vad_stream.aclose()
        finally:
            self._cancel_watchdog()
            self._emit_pending_audio_usage()

    async def _listen(self, vad_stream: VADStream) -> None:
        async for ev in vad_stream:
            if ev.type == VADEventType.START_OF_SPEECH:
                self.report(stt.SpeechStarted())
            elif ev.type == VADEventType.END_OF_SPEECH:
                self.report(stt.SpeechEnded())
                self.send_now(self._flush_command())

    def _flush_command(self) -> _AudioControl:
        if _V3_REALTIME_RE.search(self._mistral._opts.model) is not None:
            self._flushed_with_flush_now = True
            return _AudioControl(type="input_audio.flush_now")
        return _AudioControl(type="input_audio.flush")

    async def connect(self, conn_options: APIConnectOptions) -> stt.WebSocketTarget:
        self._cancel_watchdog()
        self._emit_pending_audio_usage()
        self._text = ""
        self._speaker_id = None
        self._segments = []
        self._detected_language = None
        self._audio_duration = 0.0
        self._reported_audio_duration = 0.0
        self._speaking = False
        self._audio_ended = False
        self._flushed_with_flush_now = False
        self._watchdog_flushing = False
        self._turn_end_timeout = self._mistral._turn_end_timeout()
        return self._mistral._realtime_target()

    def encode(self, item: rtc.AudioFrame | stt.Flush | stt.EndOfAudio) -> _Command:
        match item:
            case rtc.AudioFrame():
                if self._vad_stream is not None:
                    self._vad_stream.push_frame(item)
                self._audio_duration += item.duration
                return _AudioAppend(
                    type="input_audio.append", audio=base64.b64encode(item.data).decode("ascii")
                )
            case stt.Flush():
                return self._flush_command()
            case stt.EndOfAudio():
                self._audio_ended = True
                return _AudioControl(type="input_audio.end")
            case _:
                assert_never(item)

    def on_message(
        self,
        message: _SessionCreated
        | _SessionUpdated
        | _Language
        | _TextDelta
        | _SegmentDelta
        | _Done
        | _TurnStart
        | _TurnEagerEnd
        | _TurnResume
        | _TurnEnd
        | _Error,
    ) -> None:
        if message["type"] == "session.created":
            self._request_id = (message.get("session") or _Session()).get("request_id", "")
            if session := self._session_payload():
                self.send_now(_SessionUpdate(type="session.update", session=session))
            self.report(stt.Ready())
        elif message["type"] == "session.updated":
            return
        elif message["type"] == "transcription.language":
            if language := message.get("audio_language"):
                self._detected_language = LanguageCode(language)
        elif (
            message["type"] == "transcription.text.delta"
            or message["type"] == "transcription.segment"
        ):
            self._text += message["text"]
            if speaker := message.get("speaker_id"):
                self._speaker_id = speaker
            if message["type"] == "transcription.segment":
                self._segments.append(
                    _Segment(
                        text=message["text"],
                        start=message.get("start"),
                        end=message.get("end"),
                        speaker_id=message.get("speaker_id"),
                    )
                )
            self._reset_watchdog()
            self.report(
                stt.Transcript(
                    self._text,
                    self._current_language,
                    request_id=self._request_id,
                    speaker_id=self._speaker_id,
                )
            )
        elif message["type"] == "turn.start":
            self._speaking = True
            self._text = ""
            self._speaker_id = None
            self._segments = []
            self._reset_watchdog()
            self.report(stt.SpeechStarted())
        elif message["type"] == "turn.eager_end":
            self._reset_watchdog()
            text = message.get("text") or self._text
            if text:
                self.report(
                    stt.Transcript(
                        text,
                        self._current_language,
                        preflight=True,
                        request_id=self._request_id,
                        speaker_id=self._speaker_id,
                    )
                )
        elif message["type"] == "turn.resume":
            self._reset_watchdog()
            if self._speaking and self._text:
                self.report(
                    stt.Transcript(
                        self._text,
                        self._current_language,
                        request_id=self._request_id,
                        speaker_id=self._speaker_id,
                    )
                )
        elif message["type"] == "turn.end":
            self._cancel_watchdog()
            self._watchdog_flushing = False
            self.send_now(self._flush_command())
            if self._speaking:
                self._speaking = False
                self.report(stt.SpeechEnded())
        elif message["type"] == "transcription.flush_done":
            self._cancel_watchdog()
            text = message.get("text") or self._text
            self._text = ""
            if usage := message.get("usage"):
                self._report_usage(usage)
            else:
                self._emit_pending_audio_usage()
            self.report(self._final(message, text=text))
            self._speaker_id = None
            self._segments = []
            if self._watchdog_flushing:
                self._watchdog_flushing = False
                self._speaking = False
                self.report(stt.SpeechEnded())
        elif message["type"] == "transcription.done":
            self._cancel_watchdog()
            if usage := message.get("usage"):
                self._report_usage(usage)
            else:
                self._emit_pending_audio_usage()
            if self._flushed_with_flush_now:
                remaining = self._text
                self._text = ""
                if remaining:
                    self.report(self._final(message, text=remaining, segments=self._segments))
            else:
                text = message.get("text") or self._text
                self._text = ""
                self.report(self._final(message, text=text))
            self._speaker_id = None
            self._segments = []
            if self._audio_ended:
                self.report(stt.SessionFinished())
        elif message["type"] == "error":
            error = message["error"]
            raise APIStatusError(
                "Mistral transcription error",
                status_code=error.get("code", -1),
                body=error,
                detail=str(error.get("message")),
            )
        else:
            self._skip_unknown_message(message)

    def _final(
        self, message: _Done, *, text: str, segments: list[_Segment] | None = None
    ) -> stt.Transcript:
        offset = self.start_time_offset
        resolved_segments = (
            segments if segments is not None else (message.get("segments") or self._segments)
        )
        language = message.get("language")
        speaker_id = (
            next((spk for seg in resolved_segments if (spk := seg.get("speaker_id"))), None)
            or self._speaker_id
        )
        return stt.Transcript(
            text,
            LanguageCode(language) if language else self._current_language,
            final=True,
            request_id=self._request_id,
            speaker_id=speaker_id,
            words=[
                TranscriptChunk(
                    text=seg["text"],
                    start_time=start + offset if (start := seg.get("start")) is not None else None,
                    end_time=end + offset if (end := seg.get("end")) is not None else None,
                    speaker_id=seg.get("speaker_id") or None,
                )
                for seg in resolved_segments
            ]
            or None,
        )

    def _emit_pending_audio_usage(self) -> None:
        if self._audio_duration <= 0:
            return
        duration = self._audio_duration
        self._audio_duration = 0.0
        self._reported_audio_duration += duration
        self.send(
            stt.SpeechEvent(
                type=stt.SpeechEventType.RECOGNITION_USAGE,
                request_id=self._request_id,
                recognition_usage=stt.RecognitionUsage(audio_duration=duration),
            )
        )

    def _report_usage(self, usage: _Usage) -> None:
        server_audio = usage.get("prompt_audio_seconds")
        remaining_audio: float | None
        if server_audio is not None and self._reported_audio_duration > 0:
            remaining_audio = max(0.0, float(server_audio) - self._reported_audio_duration)
        elif server_audio is not None:
            remaining_audio = float(server_audio)
        else:
            remaining_audio = self._audio_duration or None
        self._audio_duration = 0.0
        self._reported_audio_duration = 0.0
        self.send(
            stt.SpeechEvent(
                type=stt.SpeechEventType.RECOGNITION_USAGE,
                request_id=self._request_id,
                recognition_usage=stt.RecognitionUsage(
                    audio_duration=remaining_audio,
                    tokens=TokenUsage(
                        input_tokens=usage.get("prompt_tokens") or 0,
                        output_tokens=usage.get("completion_tokens") or 0,
                    ),
                ),
            )
        )


class _ProviderVadSpeechStream(SpeechStream):
    provider_vad = True
