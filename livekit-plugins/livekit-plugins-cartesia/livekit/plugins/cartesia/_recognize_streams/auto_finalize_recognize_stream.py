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
import json
from typing import TYPE_CHECKING
from urllib.parse import urlencode

import aiohttp

from livekit import rtc
from livekit.agents import (
    APIConnectionError,
    APIStatusError,
    LanguageCode,
    stt,
    utils,
)
from livekit.agents.types import NOT_GIVEN, TimedString

from .._stt_languages import (
    accepts_language_hints,
    effective_language_hints,
    normalize_language_hints,
)
from ..constants import (
    API_AUTH_HEADER,
    API_VERSION,
    API_VERSION_HEADER,
    REQUEST_ID_HEADER,
    USER_AGENT,
)
from ..log import logger
from .cartesia_recognize_stream import CartesiaRecognizeStream

if TYPE_CHECKING:
    from typing import Literal

    from typing_extensions import NotRequired, TypedDict

    from livekit.agents import APIConnectOptions
    from livekit.agents.types import NotGivenOr

    from ..models import STTEncoding, STTLanguages, TurnDetectingSTTModel

    class STTConnectedEvent(TypedDict):
        """Fires once when the WebSocket connection is established.

        You do not need to wait for this event before sending audio.

        Attributes:
            type: Event discriminator.
            request_id: Unique identifier for this connection. Does not change between turns.

        See also:
            https://docs.cartesia.ai/api-reference/stt/turns/websocket
        """

        type: Literal["connected"]
        request_id: str

    class STTTurnStartEvent(TypedDict):
        """Model predicts the start of a user turn.

        Attributes:
            type: Event discriminator.
            request_id: Unique identifier for this connection. Does not change between turns.

        See also:
            https://docs.cartesia.ai/api-reference/stt/turns/websocket
        """

        type: Literal["turn.start"]
        request_id: str

    class STTWord(TypedDict):
        """A word with timestamps in seconds from the first audio on the connection.

        Sent by models that return word timestamps, such as ``ink-preview``.
        """

        word: str
        start: float
        end: float

    class STTDetectedLanguage(TypedDict):
        """A detected language. Lists are sorted by confidence, highest first."""

        language: str
        confidence: NotRequired[float]

    class STTTurnUpdateEvent(TypedDict):
        """Fires repeatedly as the model transcribes the current user turn.

        Used for interim transcript events.

        Attributes:
            type: Event discriminator.
            transcript: Cumulative text for the current turn, i.e. the full text transcribed
                so far in this turn, not a delta.
            words: Words in the turn so far, for models that return word timestamps.
            request_id: Unique identifier for this connection. Does not change between turns.

        See also:
            https://docs.cartesia.ai/api-reference/stt/turns/websocket
        """

        type: Literal["turn.update"]
        transcript: str
        words: NotRequired[list[STTWord]]
        request_id: str

    class STTTurnEagerEndEvent(TypedDict):
        """Fires when the model predicts the user might be done speaking.

        Used for preflight transcript events.

        Attributes:
            type: Event discriminator.
            transcript: Cumulative text for the current turn, i.e. the full text transcribed
                so far in this turn, not a delta.
            words: Every word in the turn, for models that return word timestamps.
            languages: Detected languages, for models that detect languages.
            request_id: Unique identifier for this connection. Does not change between turns.

        See also:
            https://docs.cartesia.ai/api-reference/stt/turns/websocket
        """

        type: Literal["turn.eager_end"]
        transcript: str
        words: NotRequired[list[STTWord]]
        languages: NotRequired[list[STTDetectedLanguage]]
        request_id: str

    class STTTurnResumeEvent(TypedDict):
        """Fires after ``turn.eager_end`` if the user turn has not actually ended.

        Attributes:
            type: Event discriminator.
            request_id: Unique identifier for this connection. Does not change between turns.

        See also:
            https://docs.cartesia.ai/api-reference/stt/turns/websocket
        """

        type: Literal["turn.resume"]
        request_id: str

    class STTTurnEndEvent(TypedDict):
        """Marks the end of a user turn.

        Used for end-of-speech and final transcript events.

        Attributes:
            type: Event discriminator.
            transcript: Cumulative text for the current turn, i.e. the full text transcribed
                so far in this turn, not a delta.
            words: Every word in the turn, for models that return word timestamps.
            languages: Detected languages, for models that detect languages.
            request_id: Unique identifier for this connection. Does not change between turns.

        See also:
            https://docs.cartesia.ai/api-reference/stt/turns/websocket
        """

        type: Literal["turn.end"]
        transcript: str
        words: NotRequired[list[STTWord]]
        languages: NotRequired[list[STTDetectedLanguage]]
        request_id: str

    class STTErrorEvent(TypedDict):
        """Error event sent by the server.

        Attributes:
            type: Event discriminator.
            error_code: Stable code identifying the error.
            status_code: HTTP-style status code. Before ``connected``, the connection was
                rejected. After it, 400 means a message such as a configuration update was
                rejected and the session continues; other codes end the session.
            title: Short human-readable error title.
            message: Detailed human-readable error message.
            doc_url: URL to documentation describing this error.
            request_id: Unique identifier for this connection. Does not change between turns.

        See also:
            https://docs.cartesia.ai/api-reference/stt/turns/websocket
        """

        type: Literal["error"]
        error_code: NotRequired[str]
        status_code: NotRequired[int]
        title: NotRequired[str]
        message: NotRequired[str]
        doc_url: NotRequired[str]
        request_id: NotRequired[str]

    STTEventMessage = (
        STTConnectedEvent
        | STTTurnStartEvent
        | STTTurnUpdateEvent
        | STTTurnEagerEndEvent
        | STTTurnResumeEvent
        | STTTurnEndEvent
        | STTErrorEvent
    )
    """Server-sent message on the ``/stt/turns/websocket`` endpoint.

    See also:
        https://docs.cartesia.ai/api-reference/stt/turns/websocket
    """


class AutoFinalizeRecognizeStream(CartesiaRecognizeStream):
    """
    Cartesia STT stream implementation with turn detection.

    This implementation ignores :meth:`flush`.
    Final transcripts are emitted when the STT model detects :class:`~stt.SpeechEventType.END_OF_SPEECH`.

    Transcripts carry the model's top detected language in :attr:`stt.SpeechData.language` and
    every detected language in :attr:`stt.SpeechData.source_languages`, when the model detects
    languages. Otherwise they carry the configured language, or ``multi`` on ``ink-preview`` and
    ``en`` on other models.
    Detection can be wrong on short utterances and right after the caller switches languages,
    even with language hints.

    See also:
        - [API Reference](https://docs.cartesia.ai/api-reference/stt/turns/websocket)
        - [Compare STT Endpoints](https://docs.cartesia.ai/use-the-api/compare-stt-endpoints)
    """

    def __init__(
        self,
        *,
        stt: stt.STT,
        conn_options: APIConnectOptions,
        sample_rate: int,
        encoding: STTEncoding,
        audio_chunk_duration_ms: int,
        model: TurnDetectingSTTModel | str,
        api_key: str,
        ws_base_url: str,
        session: aiohttp.ClientSession,
        language: LanguageCode | None,
        language_hint: list[str] | None = None,
        turn_start_threshold: NotGivenOr[float] = NOT_GIVEN,
        turn_eager_end_threshold: NotGivenOr[float] = NOT_GIVEN,
        turn_end_threshold: NotGivenOr[float] = NOT_GIVEN,
        turn_end_timeout_ms: NotGivenOr[int] = NOT_GIVEN,
        keyterm: NotGivenOr[list[str]] = NOT_GIVEN,
    ) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=sample_rate)
        self._encoding = encoding
        self._sample_rate = sample_rate
        self._audio_chunk_duration_ms = audio_chunk_duration_ms
        self._model = model
        self._api_key = api_key
        self._ws_base_url = ws_base_url
        self._session = session
        # the developer's language; None when they did not set one
        self._language = language
        self._turn_start_threshold = turn_start_threshold
        self._turn_eager_end_threshold = turn_eager_end_threshold
        self._turn_end_threshold = turn_end_threshold
        self._turn_end_timeout_ms = turn_end_timeout_ms
        self._keyterm = keyterm
        self._request_id = ""
        self._speaking = False
        self._speech_duration: float = 0.0
        self._drain_started = asyncio.Event()
        # cumulative transcript for the current turn; used to re-emit on turn.resume
        self._current_transcript = ""
        self._current_words: list[TimedString] = []

        # Language hints. The plugin keeps what the developer requested; Cartesia does not
        # acknowledge a successful update, so it cannot know which hints a connection holds
        # after a rejection.
        # - _language_hint: the developer's explicit list, or None when not given.
        # - _language_hints: the requested hints; the next connection sends them in its URL.
        # - _language_hints_dirty: the open connection has not been sent _language_hints yet.
        # Each connection runs one hint sender that wakes on _language_hints_changed.
        self._accepts_language_hints = accepts_language_hints(str(model))
        self._language_hint = language_hint
        self._language_hint_warned = False
        self._language_hints = effective_language_hints(
            model=str(model), language_hint=language_hint, language=language
        )
        self._language_hints_dirty = False
        self._language_hints_changed = asyncio.Event()
        self._connected = False
        self._connected_event = asyncio.Event()

    async def _run(self) -> None:
        async def language_hint_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            # one sender per connection: it never waits on an earlier connection, and the
            # connection coordinator cancels it at teardown
            await self._connected_event.wait()
            while True:
                if self._language_hints_dirty:
                    # updates made during a send are combined into the next message
                    self._language_hints_dirty = False
                    language_hints = list(self._language_hints)
                    try:
                        await ws.send_str(
                            json.dumps({"type": "config", "language_hints": language_hints})
                        )
                    except Exception:
                        # likely closing; the next connection sends the latest hints in its
                        # URL, and an explicit update can retry on this one
                        logger.debug("failed to send language hints to Cartesia STT", exc_info=True)
                    continue
                self._language_hints_changed.clear()
                await self._language_hints_changed.wait()

        async def keepalive_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            try:
                while not self._drain_started.is_set():
                    await ws.ping()
                    await asyncio.sleep(30)
            except Exception:
                return

        @utils.log_exceptions(logger=logger)
        async def send_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            samples_per_chunk = self._sample_rate * self._audio_chunk_duration_ms // 1000
            audio_bstream = utils.audio.AudioByteStream(
                sample_rate=self._sample_rate,
                num_channels=1,
                samples_per_channel=samples_per_chunk,
            )

            try:
                async for data in self._input_ch:
                    if isinstance(data, rtc.AudioFrame):
                        for frame in audio_bstream.write(data.data.tobytes()):
                            self._speech_duration += frame.duration
                            await ws.send_bytes(frame.data.tobytes())
                    elif isinstance(data, self._FlushSentinel):
                        if not self._input_ch.closed:
                            logger.warning(
                                "Cartesia STT stream.flush() was ignored. See https://docs.cartesia.ai/use-the-api/compare-stt-endpoints for details"
                            )

                for frame in audio_bstream.flush():
                    self._speech_duration += frame.duration
                    await ws.send_bytes(frame.data.tobytes())

                self._drain_started.set()
                await ws.send_str('{"type":"close"}')
            except (aiohttp.ClientError, ConnectionError) as e:
                raise APIConnectionError(
                    message="Cartesia STT connection closed unexpectedly",
                    retryable=True,
                ) from e

        @utils.log_exceptions(logger=logger)
        async def recv_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            monitor = utils.aio.WebSocketMonitor(
                ws, liveness_timeout=self._conn_options.liveness_timeout
            )
            while True:
                msg = await monitor.receive()
                if msg.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    return

                if msg.type != aiohttp.WSMsgType.TEXT:
                    logger.debug(
                        "ignored an unexpected Cartesia STT message",
                        extra={"message_type": msg.type},
                    )
                    continue

                try:
                    data: STTEventMessage = json.loads(msg.data)
                except Exception:
                    logger.exception("failed to parse Cartesia STT message")
                else:
                    self._process_stream_event(data)
                    if data["type"] in (
                        "turn.start",
                        "turn.update",
                        "turn.eager_end",
                        "turn.resume",
                        "turn.end",
                    ):
                        self._mark_provider_progress()

        # Reset per-connection state so a transport-error retry (a new _run
        # invocation by the base class) starts fresh. Without this, stale
        # `_speaking=True` silently drops the next turn.start,
        # `_current_transcript` can leak into turn.eager_end / turn.end
        # transcript fallbacks, and a stale `_drain_started` event stops the keepalive
        # and hides an early close on the new connection from the coordinator.
        self._speaking = False
        self._current_transcript = ""
        self._current_words = []
        self._speech_duration = 0.0
        self._drain_started.clear()
        self._connected = False
        self._connected_event.clear()

        ws: aiohttp.ClientWebSocketResponse | None = None

        try:
            ws = await self._connect_ws()
            try:
                await self._run_connection_tasks(
                    asyncio.create_task(send_task(ws)),
                    asyncio.create_task(recv_task(ws)),
                    background=[
                        asyncio.create_task(keepalive_task(ws)),
                        asyncio.create_task(language_hint_task(ws)),
                    ],
                    drain_started=self._drain_started,
                )
            finally:
                self._send_recognition_usage_event()
                # If the websocket dropped mid-turn, flush the partial
                # transcript as a FINAL_TRANSCRIPT so the consumer can finalize
                # the turn instead of losing it. In the normal close path the
                # server sends turn.end first and _speaking is already False.
                if self._speaking:
                    if not self._event_ch.closed:
                        if self._current_transcript:
                            self._send_transcript_event(
                                stt.SpeechEventType.FINAL_TRANSCRIPT,
                                self._current_transcript,
                                words=self._current_words,
                            )
                        self._event_ch.send_nowait(
                            stt.SpeechEvent(type=stt.SpeechEventType.END_OF_SPEECH)
                        )
                    self._speaking = False
                    self._current_transcript = ""
                    self._current_words = []
        finally:
            self._connected = False
            self._connected_event.clear()
            if ws is not None:
                await ws.close()

    async def _connect_ws(self) -> aiohttp.ClientWebSocketResponse:
        # keyterm may repeat, so params is a list of pairs rather than a dict
        params: list[tuple[str, str]] = [
            ("model", str(self._model)),
            ("sample_rate", str(self._sample_rate)),
            ("encoding", str(self._encoding)),
        ]
        if utils.is_given(self._turn_start_threshold):
            params.append(("turn_start_threshold", str(self._turn_start_threshold)))
        if utils.is_given(self._turn_eager_end_threshold):
            params.append(("turn_eager_end_threshold", str(self._turn_eager_end_threshold)))
        if utils.is_given(self._turn_end_threshold):
            params.append(("turn_end_threshold", str(self._turn_end_threshold)))
        if utils.is_given(self._turn_end_timeout_ms):
            params.append(("turn_end_timeout_ms", str(self._turn_end_timeout_ms)))
        if utils.is_given(self._keyterm):
            params.extend(("keyterm", term) for term in self._keyterm)
        language_hints = list(self._language_hints)
        # the URL carries the requested hints; an update during the connect is sent after
        # `connected`
        self._language_hints_dirty = False
        params.extend(("language_hint", code) for code in language_hints)

        ws_url = f"{self._ws_base_url}/stt/turns/websocket?{urlencode(params)}"

        try:
            ws = await asyncio.wait_for(
                self._session.ws_connect(
                    ws_url,
                    headers={
                        API_VERSION_HEADER: API_VERSION,
                        API_AUTH_HEADER: self._api_key,
                        "User-Agent": USER_AGENT,
                    },
                    autoping=False,
                ),
                self._conn_options.timeout,
            )
            c_request_id = ws._response.headers.get(REQUEST_ID_HEADER)
            logger.debug(
                "established new Cartesia STT WebSocket connection",
                extra={"cartesia_request_id": c_request_id},
            )
        except asyncio.TimeoutError:
            raise APIConnectionError("failed to connect to cartesia", retryable=True) from None
        except aiohttp.ClientResponseError as e:
            # authentication headers can appear in RequestInfo.
            raise APIStatusError(
                message=e.message, status_code=e.status, request_id=None, body=None
            ) from None
        except Exception as e:
            # transport errors can contain credentials in URLs.
            raise APIConnectionError(
                f"failed to connect to cartesia ({type(e).__name__})",
                retryable=True,
            ) from None
        return ws

    def _fallback_language(self) -> LanguageCode:
        """Label for transcripts that carry no detected language."""
        if self._language is not None:
            return self._language
        # ink-preview transcribes many languages; other models keep the historical English
        # label, so pinned and future models don't change behavior on upgrade
        return LanguageCode("multi") if self._model == "ink-preview" else LanguageCode("en")

    def _parse_words(
        self, data: STTTurnUpdateEvent | STTTurnEagerEndEvent | STTTurnEndEvent
    ) -> list[TimedString]:
        words = data.get("words") or []
        offset = self.start_time_offset
        return [
            TimedString(
                text=word.get("word", ""),
                start_time=word.get("start", 0) + offset,
                end_time=word.get("end", 0) + offset,
                start_time_offset=offset,
            )
            for word in words
        ]

    def _send_transcript_event(
        self,
        event_type: stt.SpeechEventType,
        transcript: str,
        *,
        words: list[TimedString] | None = None,
        detected_languages: list[STTDetectedLanguage] | None = None,
    ) -> stt.SpeechData | None:
        if self._event_ch.closed:
            return None

        language = self._fallback_language()
        source_languages: list[LanguageCode] | None = None
        if not transcript:
            # never label an empty turn with a detected language: LiveKit records the
            # language of the first transcript even when it is empty
            language = self._language or LanguageCode("multi")
        else:
            codes = [
                LanguageCode(entry["language"])
                for entry in detected_languages or []
                if entry.get("language")
            ]
            if codes:
                language = codes[0]
                source_languages = codes

        start_time = 0.0
        end_time = 0.0
        if words:
            start_time = float(words[0].start_time) if utils.is_given(words[0].start_time) else 0.0
            end_time = float(words[-1].end_time) if utils.is_given(words[-1].end_time) else 0.0

        speech_data = stt.SpeechData(
            text=transcript,
            language=language,
            start_time=start_time,
            end_time=end_time,
            words=list(words) if words else None,
            source_languages=source_languages,
        )
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=event_type,
                request_id=self._request_id,
                alternatives=[speech_data],
            )
        )
        return speech_data

    def _send_recognition_usage_event(self) -> None:
        if self._speech_duration > 0 and not self._event_ch.closed:
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.RECOGNITION_USAGE,
                    request_id=self._request_id,
                    recognition_usage=stt.RecognitionUsage(
                        audio_duration=self._speech_duration,
                    ),
                )
            )
            self._speech_duration = 0

    def _process_stream_event(self, data: STTEventMessage) -> None:
        if request_id := data.get("request_id"):
            self._request_id = request_id

        if data["type"] == "connected":
            self._connected = True
            # starts this connection's hint sender, which sends hints changed while connecting
            self._connected_event.set()
            return

        if data["type"] == "turn.start":
            if self._speaking:
                return
            self._speaking = True
            self._current_transcript = ""
            self._current_words = []
            if not self._event_ch.closed:
                self._event_ch.send_nowait(
                    stt.SpeechEvent(type=stt.SpeechEventType.START_OF_SPEECH)
                )
            return

        if data["type"] == "turn.update":
            if not self._speaking:
                return
            transcript = data["transcript"]
            if not transcript:
                return
            # only send interim transcript events if there's a change
            # this avoids canceling the preflight transcript if there's no change
            if self._current_transcript == transcript:
                return
            self._current_transcript = transcript
            self._current_words = self._parse_words(data)
            self._send_transcript_event(
                stt.SpeechEventType.INTERIM_TRANSCRIPT, transcript, words=self._current_words
            )
            return

        if data["type"] == "turn.eager_end":
            if not self._speaking:
                return
            transcript = data["transcript"] or self._current_transcript
            if not transcript:
                return
            self._current_transcript = transcript
            self._current_words = self._parse_words(data) or self._current_words
            self._send_transcript_event(
                stt.SpeechEventType.PREFLIGHT_TRANSCRIPT,
                transcript,
                words=self._current_words,
                detected_languages=data.get("languages"),
            )
            return

        if data["type"] == "turn.resume":
            # turn.resume has no transcript; re-emit the most recent cumulative
            # transcript as an interim. it matches the preflight, so the pipeline keeps the
            # preemptive generation until a turn.update moves the transcript past it.
            if not self._speaking or not self._current_transcript:
                return
            self._send_transcript_event(
                stt.SpeechEventType.INTERIM_TRANSCRIPT,
                self._current_transcript,
                words=self._current_words,
            )
            return

        if data["type"] == "turn.end":
            if not self._speaking:
                return
            transcript = data["transcript"] or self._current_transcript
            words = self._parse_words(data) or self._current_words

            self._send_recognition_usage_event()
            speech_data = self._send_transcript_event(
                stt.SpeechEventType.FINAL_TRANSCRIPT,
                transcript,
                words=words,
                detected_languages=data.get("languages"),
            )
            if not self._event_ch.closed:
                # word timings bound the speech; the turn itself can include silence
                end_alternatives = (
                    [speech_data] if speech_data is not None and speech_data.end_time > 0 else []
                )
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.END_OF_SPEECH, alternatives=end_alternatives
                    )
                )

            self._speaking = False
            self._current_transcript = ""
            self._current_words = []
            return

        if data["type"] == "error":
            message = data.get("message") or data.get("title") or "unknown error from cartesia"
            status_code = data.get("status_code") or 500
            if self._connected and status_code == 400:
                # a rejected message, such as a configuration update. The server keeps its
                # previous settings and the session continues. Successful updates are not
                # acknowledged, so the requested hints stay as they are.
                logger.warning(
                    "Cartesia STT rejected a message; the session continues",
                    extra={
                        "status_code": status_code,
                        "error_code": data.get("error_code"),
                        "lk.pii.data": data,
                    },
                )
                return
            # before `connected`, the server rejected the connection; after it, any other
            # status ends the session. Retry follows the status code.
            raise APIStatusError(
                message=message,
                status_code=status_code,
                request_id=self._request_id or None,
                body=None,
            )

        logger.warning("received unexpected message from Cartesia STT", extra={"lk.pii.data": data})

    def update_options(
        self,
        *,
        language: NotGivenOr[STTLanguages | str] = NOT_GIVEN,
        model: NotGivenOr[str] = NOT_GIVEN,
        language_hint: NotGivenOr[list[str]] = NOT_GIVEN,
    ) -> None:
        """Change Cartesia STT options for this stream without reconnecting.

        Hint updates are sent right away, in order; rapid updates can be combined into one.
        Cartesia does not acknowledge a successful update. A rejected one logs a warning and
        the connection keeps its previous hints, while this stream keeps the requested hints:
        a reconnect sends them in its URL. Passing ``language_hint`` sends it even when it
        matches the current hints, so a rejected update can be retried.

        Args:
            language: Changes the fallback language in :class:`~stt.SpeechData`. On models
                that accept language hints, it is also sent as a hint unless
                ``language_hint`` was given.
            model: Deprecated. This is a no-op. Construct a new STT instance to change the model.
            language_hint: Replaces the language hints; ``[]`` clears them. Ignored, with a
                warning, on ``ink-2``.

        Raises:
            ValueError: If ``language_hint`` is invalid. Nothing changes.
        """
        normalized_language_hint = (
            normalize_language_hints(language_hint, model=str(self._model))
            if utils.is_given(language_hint)
            else None
        )

        if utils.is_given(model) and model != self._model:
            # not changing the model and reconnecting since that is likely unexpected behavior
            logger.warning(
                "Cartesia STT update_options() ignores the model kwarg. Construct a new STT instance to change the model"
            )

        if utils.is_given(language):
            self._language = LanguageCode(language)

        if normalized_language_hint is not None:
            if self._accepts_language_hints:
                self._language_hint = normalized_language_hint
            elif normalized_language_hint and not self._language_hint_warned:
                self._language_hint_warned = True
                logger.warning(
                    "Cartesia STT model does not accept language hints; ignoring language_hint",
                    extra={
                        "model": self._model,
                        "hint": "use model='ink-preview' to send language hints",
                    },
                )

        language_hints = effective_language_hints(
            model=str(self._model), language_hint=self._language_hint, language=self._language
        )
        # an explicit language_hint is sent even if unchanged, so a rejected update can be
        # retried
        resend = normalized_language_hint is not None and self._accepts_language_hints
        if resend or language_hints != self._language_hints:
            self._language_hints = language_hints
            # the open connection's hint sender picks this up; if none is open, the next
            # connection sends the hints in its URL
            self._language_hints_dirty = True
            self._language_hints_changed.set()
