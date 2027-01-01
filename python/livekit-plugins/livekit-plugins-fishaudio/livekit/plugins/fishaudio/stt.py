from __future__ import annotations

import logging
import os
import time
import weakref
from collections import deque
from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal, NotRequired, assert_never

import msgpack
from pydantic import Field, TypeAdapter, ValidationError
from typing_extensions import TypedDict  # pydantic refuses typing's own before Python 3.12

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    LanguageCode,
    NotGivenOr,
    stt,
)
from livekit.agents.types import ErrorKind
from livekit.agents.utils import is_given
from livekit.agents.utils.media import AudioConverter
from livekit.agents.voice.io import TranscriptChunk

from .log import logger
from .models import STTModels, TurnDetectionMode
from .tts import DEFAULT_BASE_URL, USER_AGENT

DEFAULT_STT_MODEL: STTModels = "transcribe-stream-2"

_SAMPLE_RATES = (8000, 12000, 16000, 22050, 24000, 32000, 44100, 48000)
_PROTOCOL_VERSION = 1
_MAX_TERMS = 100
_MAX_TERM_CHARS = 32
_MAX_HISTORY_ITEMS = 32
_MAX_HISTORY_CHARS = 2000
_SILENCE_TIMEOUT_RANGE_MS: dict[TurnDetectionMode, tuple[int, int]] = {
    "auto": (3000, 60000),
    "vad": (300, 60000),
    "manual": (300, 60000),
}
# the errors that announce the end of a session, and what the close that follows reads as
_SESSION_ENDS: dict[str, ErrorKind] = {
    "server_restarting": "server",  # 1012
    "max_duration_exceeded": "invalid_request",  # 4413
}


@dataclass
class _STTOptions:
    model: STTModels | str
    sample_rate: int
    base_url: str
    turn_detection_mode: TurnDetectionMode
    eager_eot: bool
    silence_timeout_ms: NotGivenOr[int]
    interim_results: bool
    tag_audio_events: bool
    keyterms: list[str]

    def get_ws_url(self, path: str) -> str:
        return f"{self.base_url.replace('http', 'ws', 1)}{path}"


@dataclass
class _Turn:
    index: int
    start_ms: int
    user_turn: bool = False
    draft: str = ""
    language_code: str | None = None


# Fish Audio's realtime ASR speaks msgpack. Each message declares only the fields read.


class _SessionStarted(TypedDict):
    type: Literal["session_started"]
    session_id: NotRequired[str]
    request_id: NotRequired[str]


class _Configured(TypedDict):
    type: Literal["configured"]
    ok: NotRequired[bool]
    message: NotRequired[str | None]


class _TurnStarted(TypedDict):
    type: Literal["speech_start", "user_turn_taken"]
    turn_index: int
    audio_ms: NotRequired[int]


class _Text(TypedDict):
    type: Literal["draft", "eager_end_of_turn"]
    turn_index: int
    text: NotRequired[str | None]
    language_code: NotRequired[str | None]


class _Word(TypedDict):
    text: str
    start_ms: int
    end_ms: int


class _Committed(TypedDict):
    type: Literal["committed"]
    turn_index: int
    text: NotRequired[str | None]
    language_code: NotRequired[str | None]
    user_turn: NotRequired[bool]
    turn_kind: NotRequired[str | None]
    audio_start_ms: NotRequired[int]
    audio_end_ms: NotRequired[int]
    words: NotRequired[list[_Word] | None]


class _Error(TypedDict):
    type: Literal["error"]
    code: NotRequired[int]
    error_type: NotRequired[str]
    message: NotRequired[str | None]
    request_id: NotRequired[str | None]
    recoverable: NotRequired[bool]


class _SessionDone(TypedDict):
    type: Literal["session_done"]


_Message = Annotated[
    _SessionStarted | _Configured | _TurnStarted | _Text | _Committed | _Error | _SessionDone,
    Field(discriminator="type"),
]
_MESSAGE: TypeAdapter[_Message] = TypeAdapter(_Message)
_MESSAGE_TYPES = (
    "session_started",
    "configured",
    "speech_start",
    "user_turn_taken",
    "draft",
    "eager_end_of_turn",
    "committed",
    "error",
    "session_done",
)


class _HistoryItem(TypedDict):
    role: Literal["user", "assistant"]
    text: str


class _Audio(TypedDict):
    type: Literal["audio"]
    data: bytes


class _AudioFormat(TypedDict):
    format: Literal["pcm_s16le"]
    sample_rate: int
    channels: Literal[1]


class _TurnDetection(TypedDict, total=False):
    mode: TurnDetectionMode
    eager: bool
    silence_timeout_ms: int


class _Results(TypedDict, total=False):
    drafts: bool
    ignore_timestamps: bool
    diarize: bool
    tag_audio_events: bool


class _Context(TypedDict, total=False):
    history: list[_HistoryItem]
    terms: list[str]


class _Config(TypedDict):
    type: Literal["config"]
    protocol_version: int
    audio: _AudioFormat
    turn_detection: _TurnDetection
    results: _Results
    context: NotRequired[_Context]


class _Configure(TypedDict):
    type: Literal["configure"]
    turn_detection: NotRequired[_TurnDetection]
    results: NotRequired[_Results]
    context: NotRequired[_Context]


class _Control(TypedDict):
    type: Literal["finalize", "audio_done", "keepalive"]


def _pack(message: _Audio | _Config | _Configure | _Control) -> bytes:
    # msgpack is untyped; packb returns the packed bytes unless autoreset is off
    packed = msgpack.packb(message, use_bin_type=True)
    if not isinstance(packed, bytes):
        raise TypeError(f"msgpack.packb returned {type(packed).__name__}")
    return packed


class STT(stt.STT):
    def __init__(
        self,
        *,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        model: STTModels | str = DEFAULT_STT_MODEL,
        sample_rate: int = 16000,
        turn_detection_mode: TurnDetectionMode = "auto",
        eager_eot: bool = True,
        silence_timeout_ms: NotGivenOr[int] = NOT_GIVEN,
        interim_results: bool = True,
        tag_audio_events: bool = False,
        keyterms: NotGivenOr[list[str]] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """
        Create a new instance of Fish Audio realtime STT.

        See https://docs.fish.audio/api-reference/endpoint/websocket/asr-realtime for more
        details on the Fish Audio realtime ASR WebSocket API.

        It works with the session's own VAD and turn detection, though the final transcript
        comes when Fish Audio ends its turn. To let Fish Audio decide when the user is done, use
        ``VoiceSession(turn_handling={"turn_detection": "stt"})``.

        Fish Audio detects the language from the transcript; ``stream(language=...)`` has no
        effect.

        Args:
            api_key (NotGivenOr[str]): Fish Audio API key. Reads ``FISH_API_KEY`` if unset.
            model (STTModels | str): Realtime ASR model: ``"transcribe-stream-1"`` or
                ``"transcribe-stream-2"``. Defaults to ``"transcribe-stream-2"``.
            sample_rate (int): Sample rate of the audio sent to Fish Audio, in Hz: 8000,
                12000, 16000, 22050, 24000, 32000, 44100 or 48000. Defaults to 16000.
            turn_detection_mode (TurnDetectionMode): How Fish Audio ends a turn. ``"auto"``
                judges when the user has finished and ignores turns that aren't the user's
                (noise, other speakers), though a flush of the stream commits the open
                turn as the user's. ``"vad"`` ends a turn after ``silence_timeout_ms`` of
                silence. ``"manual"`` ends a turn only when the stream is flushed or its input
                ends, as it does at the end of a push-to-talk turn
                (``VoiceSession.start_user_turn()``). The session's VAD and turn detectors don't
                flush the stream, so use ``"auto"`` or ``"vad"`` with those. Defaults to
                ``"auto"``.
            eager_eot (bool): Emit a preflight transcript when the turn has probably ended, so
                preemptive generation can start early. ``"auto"`` mode only. Defaults to True.
            silence_timeout_ms (NotGivenOr[int]): Silence that ends a turn. In ``"auto"``
                mode it is a safety net (3000-60000, server default 5000); in ``"vad"`` mode
                it is the endpointing delay (300-60000, server default 700); in ``"manual"``
                mode it is a safety net (300-60000, server default 60000).
            interim_results (bool): Whether to emit interim transcripts. Defaults to True.
            tag_audio_events (bool): Keep sound tags such as ``[laughter]`` in transcripts.
                Defaults to False.
            keyterms (NotGivenOr[list[str]]): Terms to bias recognition toward, with the
                session's own after them. Sessions that share this STT share those too: the
                last ones set apply to all. Terms longer than 32 characters are dropped, and
                only the first 100 are kept.
            base_url (NotGivenOr[str]): Custom base URL. Defaults to ``https://api.fish.audio``.
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=interim_results,
                aligned_transcript="word",
                offline_recognize=False,
                keyterms=True,
                # An STT isn't told which session a turn is from. With sessions that share one,
                # Fish Audio would get the agent's words of one call as the context of another.
                chat_context=False,
            )
        )

        fish_api_key = api_key if is_given(api_key) else os.getenv("FISH_API_KEY")
        if not fish_api_key:
            raise ValueError(
                "Fish Audio API key is required, either as argument or set "
                "FISH_API_KEY environment variable"
            )
        self._api_key = fish_api_key

        if sample_rate not in _SAMPLE_RATES:
            raise ValueError(f"sample_rate must be one of {_SAMPLE_RATES}")
        if is_given(silence_timeout_ms):
            _validate_silence_timeout(turn_detection_mode, silence_timeout_ms)

        self._user_keyterms = list(keyterms) if is_given(keyterms) else []
        self._session_keyterms: list[str] = []
        self._opts = _STTOptions(
            model=model,
            sample_rate=sample_rate,
            base_url=base_url if is_given(base_url) else DEFAULT_BASE_URL,
            turn_detection_mode=turn_detection_mode,
            eager_eot=eager_eot,
            silence_timeout_ms=silence_timeout_ms,
            interim_results=interim_results,
            tag_audio_events=tag_audio_events,
            keyterms=_sanitize_terms(self._user_keyterms),
        )
        self._streams = weakref.WeakSet[SpeechStream]()

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "fishaudio"

    async def _recognize_impl(
        self,
        buffer: list[rtc.AudioFrame] | rtc.AudioFrame,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        raise NotImplementedError(
            "Fish Audio realtime STT does not support non-streaming recognize"
        )

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        stream = SpeechStream(
            stt=self, opts=self._opts, conn_options=conn_options, api_key=self._api_key
        )
        self._streams.add(stream)
        return stream

    def update_options(
        self,
        *,
        eager_eot: NotGivenOr[bool] = NOT_GIVEN,
        silence_timeout_ms: NotGivenOr[int] = NOT_GIVEN,
        tag_audio_events: NotGivenOr[bool] = NOT_GIVEN,
        keyterms: NotGivenOr[list[str]] = NOT_GIVEN,
    ) -> None:
        """Update options mid-session. Active streams apply them without reconnecting."""
        if is_given(silence_timeout_ms):
            _validate_silence_timeout(self._opts.turn_detection_mode, silence_timeout_ms)
            self._opts.silence_timeout_ms = silence_timeout_ms
        if is_given(eager_eot):
            self._opts.eager_eot = eager_eot
        if is_given(tag_audio_events):
            self._opts.tag_audio_events = tag_audio_events
        new_keyterms: NotGivenOr[list[str]] = NOT_GIVEN
        if is_given(keyterms):
            self._user_keyterms = list(keyterms)
            new_keyterms = self._merge_keyterms()

        for stream in self._streams:
            stream._update_options(
                eager_eot=eager_eot,
                silence_timeout_ms=silence_timeout_ms,
                tag_audio_events=tag_audio_events,
                keyterms=new_keyterms,
            )

    def _update_session_keyterms(self, keyterms: list[str]) -> None:
        if keyterms == self._session_keyterms:
            return
        self._session_keyterms = list(keyterms)
        new_keyterms = self._merge_keyterms()
        for stream in self._streams:
            stream._update_options(keyterms=new_keyterms)

    async def aclose(self) -> None:
        for stream in list(self._streams):
            await stream.aclose()
        self._streams.clear()
        await super().aclose()

    def _merge_keyterms(self) -> list[str]:
        merged = _sanitize_terms(self._user_keyterms + self._session_keyterms)
        self._opts.keyterms = merged
        return merged


class SpeechStream(stt.WebSocketStream[_Message, bytes]):
    # session_done, after audio_done
    completion: ClassVar[stt.Completion] = "session_finished"
    # Fish Audio's own turns bound the speech
    provider_vad = True
    # Fish Audio recommends sending 20-40 ms of audio per message
    frame_ms = 20
    # the server closes a session after 30 s without a client message
    keepalive = stt.Keepalive(every=10.0, frame=_pack(_Control(type="keepalive")))

    def __init__(
        self, *, stt: STT, opts: _STTOptions, conn_options: APIConnectOptions, api_key: str
    ) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=opts.sample_rate)
        self._opts = opts
        self._api_key = api_key
        # the user's turns so far, sent as context when a new session goes on with them
        self._history: deque[_HistoryItem] = deque(maxlen=_MAX_HISTORY_ITEMS)
        self._language = LanguageCode("en")
        self._session_id: str | None = None
        self._request_id = ""
        self._turn: _Turn | None = None
        # the session has its config: a later option change is a message of its own
        self._configured = False
        self._made_progress = False
        # the server said that it ends the session, acted on or not
        self._end_announced = False
        # the announced end that the plugin acts on: the kind of the close that follows
        self._ending: ErrorKind | None = None
        # audio_done went: the server commits the open turn and ends the session
        self._draining = False
        # when the audio of this attempt, and of its current connection, began
        self._attempt_audio_at: float | None = None
        self._audio_at: float | None = None

    async def _run(self) -> None:
        self._attempt_audio_at = None
        try:
            await super()._run()
        except APIConnectionError as e:
            # the planned close refuses nothing that was sent, though 4413 reads as if it did:
            # while there is input to go on with, it is retried
            if (
                self._end_announced
                and not self.input.closed
                and e.kind == "invalid_request"
                and e.message.endswith("(close code 4413)")
            ):
                raise APIConnectionError(
                    e.message, kind="server", detail=e.detail, request_id=e.request_id
                ) from None
            # a session that ends after the last audio has nothing to go on with: the close it
            # announced completes the stream as session_done does. A turn still open, or any
            # other failure, means that words may be lost.
            if not (self._draining and self._turn is None and e.kind == self._ending):
                raise

    def _resampled(self, frame: rtc.AudioFrame) -> list[rtc.AudioFrame]:
        # the base converts the sample rate only, and Fish Audio takes mono
        if frame.num_channels != 1:
            (frame,) = AudioConverter(frame.sample_rate, 1).push(frame)
        return super()._resampled(frame)

    def _input_received(self, item: rtc.AudioFrame | stt.Flush) -> None:
        # Fish Audio ignores a finalize while no turn is open. The base would wait for its
        # answer, and fail a healthy connection at the read timeout.
        if isinstance(item, stt.Flush) and self._turn is None:
            return
        super()._input_received(item)

    def _nothing_owed(self) -> None:
        """The turn that a flush was to end is gone without a final transcript."""
        # the end of the input is still owed its answer
        if not self.input.closed:
            self._core_attempts.complete_response()

    async def connect(self, conn_options: APIConnectOptions) -> stt.WebSocketTarget:
        self._turn = None
        self._session_id = None
        self._request_id = ""
        self._made_progress = self._draining = self._end_announced = False
        self._ending = None
        self._audio_at = None
        self._nothing_owed()
        return stt.WebSocketTarget(
            self._opts.get_ws_url("/v1/asr/realtime"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "User-Agent": USER_AGENT,
                "model": self._opts.model,
            },
            request_id_header="x-request-id",
        )

    def setup(self) -> bytes:
        self._configured = True
        turn_detection = _TurnDetection(mode=self._opts.turn_detection_mode)
        if self._opts.turn_detection_mode == "auto":
            turn_detection["eager"] = self._opts.eager_eot
        if is_given(self._opts.silence_timeout_ms):
            turn_detection["silence_timeout_ms"] = self._opts.silence_timeout_ms

        config = _Config(
            type="config",
            protocol_version=_PROTOCOL_VERSION,
            audio=_AudioFormat(format="pcm_s16le", sample_rate=self._opts.sample_rate, channels=1),
            turn_detection=turn_detection,
            results=_Results(
                drafts=self._opts.interim_results,
                ignore_timestamps=False,
                diarize=False,
                tag_audio_events=self._opts.tag_audio_events,
            ),
        )
        context = _Context()
        if self._history:
            context["history"] = list(self._history)
        if self._opts.keyterms:
            context["terms"] = self._opts.keyterms
        if context:
            config["context"] = context
        return _pack(config)

    def encode(self, item: rtc.AudioFrame | stt.Flush | stt.EndOfAudio) -> bytes:
        match item:
            case rtc.AudioFrame():
                if self._audio_at is None:
                    self._audio_at = time.time()
                    if self._attempt_audio_at is None:
                        self._attempt_audio_at = self.start_time = self._audio_at
                return _pack(_Audio(type="audio", data=item.data.tobytes()))
            case stt.Flush():
                return _pack(_Control(type="finalize"))
            case stt.EndOfAudio():
                # the server commits the open turn, sends session_done, then closes
                self._draining = True
                return _pack(_Control(type="audio_done"))
            case _:
                assert_never(item)

    def decode(self, frame: bytes | str) -> _Message | None:
        if isinstance(frame, str):
            return None
        try:
            value = msgpack.unpackb(frame, raw=False)
        except ValueError as e:
            raise stt.protocol_error(self, str(e)) from e
        message_type = value.get("type") if isinstance(value, dict) else None
        if message_type not in _MESSAGE_TYPES:
            # turn_resumed, user_backchannel, progress, ... need no handling: after a
            # turn_resumed, the next draft stops the preemptive reply
            stt.log_skipped("Fish Audio", str(message_type))
            return None
        try:
            return _MESSAGE.validate_python(value)
        except ValidationError as e:
            raise stt.protocol_error(self, str(e)) from e

    def _update_options(
        self,
        *,
        eager_eot: NotGivenOr[bool] = NOT_GIVEN,
        silence_timeout_ms: NotGivenOr[int] = NOT_GIVEN,
        tag_audio_events: NotGivenOr[bool] = NOT_GIVEN,
        keyterms: NotGivenOr[list[str]] = NOT_GIVEN,
    ) -> None:
        """Send changed options over the live connection; omitted fields keep their values."""
        message = _Configure(type="configure")
        turn_detection = _TurnDetection()
        if is_given(eager_eot) and self._opts.turn_detection_mode == "auto":
            turn_detection["eager"] = eager_eot
        if is_given(silence_timeout_ms):
            turn_detection["silence_timeout_ms"] = silence_timeout_ms
        if turn_detection:
            message["turn_detection"] = turn_detection
        if is_given(tag_audio_events):
            message["results"] = _Results(tag_audio_events=tag_audio_events)
        if is_given(keyterms):
            # replaces the whole list
            message["context"] = _Context(terms=keyterms)
        # the next session's config carries a change made while none is open
        if len(message) > 1 and self._configured and not self._draining:
            self.send_now(_pack(message))

    def on_message(self, message: _Message) -> None:
        match message["type"]:
            case "session_started":
                self._session_id = message.get("session_id")
                self._request_id = message.get("request_id", "")
                logger.debug(
                    "fish audio stt session started",
                    extra={"session_id": self._session_id, "request_id": self._request_id},
                )
                return
            case "configured":
                if not message.get("ok"):
                    logger.warning(
                        "fish audio stt rejected an options update",
                        extra={"lk.pii.error": message.get("message")},
                    )
                return
            case "error":
                self._on_error(message)
                return
            case "session_done":
                if self._draining:
                    self.report(stt.SessionFinished())
                return
            case "speech_start":
                self._turn = _Turn(message["turn_index"], message.get("audio_ms", 0))
                # in "auto" mode, speech may be noise or another speaker until user_turn_taken
                if self._opts.turn_detection_mode != "auto":
                    self._start_user_turn(self._turn)
            case "user_turn_taken":
                turn = self._current_turn(message["turn_index"])
                if turn is None:
                    turn = self._turn = _Turn(message["turn_index"], message.get("audio_ms", 0))
                self._start_user_turn(turn)
            case "draft":
                turn = self._current_turn(message["turn_index"])
                if turn is not None:
                    turn.draft = (message.get("text") or "").strip()
                    turn.language_code = message.get("language_code")
                    self._report_draft(turn)
            case "eager_end_of_turn":
                turn = self._current_turn(message["turn_index"])
                text = (message.get("text") or "").strip()
                if turn is not None and turn.user_turn and text:
                    self._detect_language(message.get("language_code"))
                    self.report(self._transcript(text, preflight=True))
            case "committed":
                self._on_committed(message)
            case _:
                self._skip_unknown_message(message)
                return
        self._made_progress = True

    def _current_turn(self, index: int) -> _Turn | None:
        turn = self._turn
        return turn if turn is not None and turn.index == index else None

    def _start_user_turn(self, turn: _Turn) -> None:
        turn.user_turn = True
        self._start_speech(turn.start_ms)
        self._report_draft(turn)

    def _report_draft(self, turn: _Turn) -> None:
        # until the user takes the turn, neither its words nor its language are theirs
        if turn.user_turn and turn.draft:
            self._detect_language(turn.language_code)
            self.report(self._transcript(turn.draft))

    def _transcript(
        self, text: str, *, final: bool = False, preflight: bool = False
    ) -> stt.Transcript:
        return stt.Transcript(
            text, self._language, final=final, preflight=preflight, request_id=self._request_id
        )

    def _start_speech(self, audio_ms: int) -> None:
        if not self.speaking:
            started_at = None if self._audio_at is None else self._audio_at + audio_ms / 1000
            self.report(stt.SpeechStarted(speech_start_time=started_at))

    def _on_committed(self, message: _Committed) -> None:
        if self._current_turn(message["turn_index"]) is not None:
            self._turn = None

        # a missing value counts as a user turn
        if message.get("user_turn", True):
            self._start_speech(message.get("audio_start_ms", 0))
            # an empty one takes back the interim words, if there were any
            transcript = self._final_transcript(message)
            self.report(transcript)
            self.report(stt.SpeechEnded())
            if transcript.text:
                self._history.append(
                    _HistoryItem(role="user", text=transcript.text[-_MAX_HISTORY_CHARS:])
                )
        else:
            logger.debug(
                "ignoring a turn that isn't the user's",
                extra={"turn_kind": message.get("turn_kind"), "session_id": self._session_id},
            )
            if self.speaking:
                # an empty final takes back what was heard of it
                self.report(self._transcript("", final=True))
                self.report(stt.SpeechEnded())
            self._nothing_owed()
        self._go_on()

    def _final_transcript(self, message: _Committed) -> stt.Transcript:
        self._detect_language(message.get("language_code"))
        offset = self._audio_offset()
        words = [
            TranscriptChunk(
                text=word["text"],
                start_time=word["start_ms"] / 1000 + offset,
                end_time=word["end_ms"] / 1000 + offset,
                start_time_offset=offset,
            )
            for word in message.get("words") or []
        ]
        start_time = end_time = 0.0
        if words:
            start_time = words[0].start_time or 0.0
            end_time = words[-1].end_time or 0.0
        elif "audio_end_ms" in message:
            # degraded commit: no word timings
            start_time = message.get("audio_start_ms", 0) / 1000 + offset
            end_time = message["audio_end_ms"] / 1000 + offset
        return stt.Transcript(
            (message.get("text") or "").strip(),
            self._language,
            final=True,
            request_id=self._request_id,
            start_time=start_time,
            end_time=end_time,
            words=words or None,
        )

    def _detect_language(self, language_code: str | None) -> None:
        # the language stays as last detected when a message is too short to tell
        if language_code:
            self._language = LanguageCode(language_code)

    def _audio_offset(self) -> float:
        """Where this connection's audio, which Fish Audio times from 0, sits in the stream's."""
        if self._audio_at is None or self._attempt_audio_at is None:
            return self.start_time_offset
        return self.start_time_offset + self._audio_at - self._attempt_audio_at

    def _on_error(self, message: _Error) -> None:
        error_type = message.get("error_type")
        ending = _SESSION_ENDS.get(error_type or "")
        if message.get("recoverable") or ending:
            # the plugin handles a planned end itself
            logger.log(
                logging.DEBUG if ending else logging.WARNING,
                "fish audio stt error",
                extra={
                    "error_type": error_type,
                    "request_id": message.get("request_id"),
                    "lk.pii.error": message.get("message"),
                },
            )
            if ending:
                self._end_announced = True
            # a session that reached its maximum duration ran its course, even an idle one;
            # one restarted before it recognized anything fails with its close, as a retry
            if ending and (
                self._draining or self._made_progress or error_type == "max_duration_exceeded"
            ):
                self._ending = ending
                self._go_on()
            return

        raise APIStatusError(
            f"Fish Audio STT error: {error_type}",
            status_code=message.get("code", -1),
            request_id=message.get("request_id"),
            body=error_type,
            detail=message.get("message"),
        )

    def _go_on(self) -> None:
        """Replace a session that the server ends, once it has committed its open turn."""
        if self._ending and self._turn is None and not self._draining:
            self._configured = False
            self.reconnect("the server ended the session")


def _validate_silence_timeout(
    turn_detection_mode: TurnDetectionMode, silence_timeout_ms: int
) -> None:
    allowed_range = _SILENCE_TIMEOUT_RANGE_MS[turn_detection_mode]
    low = allowed_range[0]
    high = allowed_range[1]
    if not low <= silence_timeout_ms <= high:
        raise ValueError(
            f"silence_timeout_ms must be between {low} and {high} "
            f"in {turn_detection_mode!r} turn detection mode"
        )


def _sanitize_terms(terms: list[str]) -> list[str]:
    """Drop terms Fish Audio would reject, since an invalid config ends the session."""
    sanitized: list[str] = []
    seen: set[str] = set()
    too_long = 0
    for raw_term in terms:
        term = raw_term.strip()
        if not term or term in seen:
            continue
        if len(term) > _MAX_TERM_CHARS:
            too_long += 1
            continue
        seen.add(term)
        sanitized.append(term)

    if too_long:
        logger.warning(
            "dropped keyterms that exceed the character limit",
            extra={"dropped_count": too_long, "max_term_chars": _MAX_TERM_CHARS},
        )
    if len(sanitized) > _MAX_TERMS:
        logger.warning(
            "truncated keyterms to the maximum count",
            extra={"max_keyterms": _MAX_TERMS, "keyterm_count": len(sanitized)},
        )
        sanitized = sanitized[:_MAX_TERMS]
    return sanitized
