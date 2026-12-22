# Copyright 2025 LiveKit, Inc.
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
import contextlib
import json
import os
import time
import weakref
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Literal, NamedTuple

import aiohttp

from livekit import rtc
from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    stt,
    utils,
)
from livekit.agents.stt import SpeechEventType
from livekit.agents.tts._provider_format import drop_bracket_cues
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    NotGivenOr,
    TimedString,
)
from livekit.agents.utils import is_given
from livekit.agents.voice.events import ConversationItemAddedEvent
from livekit.agents.voice.io import (
    AudioOutput,
    AudioOutputCapabilities,
    PlaybackFinishedEvent,
    PlaybackProgressedEvent,
    PlaybackStartedEvent,
    TextOutput,
)

from .log import logger

# Base URL for Soniox Speech-to-Text API.
BASE_URL = "wss://stt-rt.soniox.com/transcribe-websocket"

# WebSocket messages and tokens.
KEEPALIVE_MESSAGE = '{"type": "keepalive"}'
END_TOKEN = "<end>"
FINALIZED_TOKEN = "<fin>"

# Soniox closes the stream on an agent_text message longer than this.
AGENT_TEXT_MAX_BYTES = 1000


def is_end_token(token: dict) -> bool:
    """Return True if the given token marks an end or finalized event."""
    return token.get("text") in (END_TOKEN, FINALIZED_TOKEN)


@dataclass
class ContextGeneralItem:
    key: str
    value: str


@dataclass
class ContextTranslationTerm:
    source: str
    target: str


@dataclass
class ContextObject:
    """Context object for models with context_version 2, for Soniox stt-rt-v3-preview and higher.

    Learn more about context in the documentation:
    https://soniox.com/docs/stt/concepts/context
    """

    general: list[ContextGeneralItem] | None = None
    text: str | None = None
    terms: list[str] | None = None
    translation_terms: list[ContextTranslationTerm] | None = None


@dataclass
class TranslationConfig:
    """Translation configuration for the Soniox Speech-to-Text API.

    See: https://soniox.com/docs/stt/api-reference/websocket-api
    """

    type: Literal["one_way", "two_way"]
    target_language: str | None = None
    """Target language for one-way translation."""
    language_a: str | None = None
    """First language for two-way translation."""
    language_b: str | None = None
    """Second language for two-way translation."""

    def __post_init__(self) -> None:
        if self.type == "one_way" and not self.target_language:
            raise ValueError("target_language is required for one_way translation")
        if self.type == "two_way" and not (self.language_a and self.language_b):
            raise ValueError("language_a and language_b are both required for two_way translation")


@dataclass
class STTOptions:
    """Configuration options for Soniox Speech-to-Text service."""

    model: str = "stt-rt-v6"

    language_hints: list[str] | None = None
    language_hints_strict: bool = False
    context: ContextObject | str | None = None

    num_channels: int = 1
    sample_rate: int = 16000

    enable_speaker_diarization: bool = False
    enable_language_identification: bool = True

    max_endpoint_delay_ms: int = 2000
    """Maximum delay in milliseconds between speech cessation and endpoint detection.
    Range: 500–3000.
    See: https://soniox.com/docs/stt/rt/endpoint-detection"""

    endpoint_sensitivity: float | None = None
    """How readily the model emits speech endpoints. Range: -1.0 to 1.0.
    Higher values make endpoints more likely (finalize sooner); lower values make them
    less likely. Leave as None to use the server-side default.
    Introduced in the Soniox v5 model; earlier models reject it."""

    endpoint_latency_adjustment_level: int | None = None
    """How aggressively the model reduces endpoint latency. Range: 0 to 3.
    Higher values reduce latency but may emit more endpoints and slightly reduce accuracy.
    Leave as None to use the server-side default.
    Introduced in the Soniox v5 model; earlier models reject it."""

    client_reference_id: str | None = None
    translation: TranslationConfig | None = None

    enable_agent_text_input: bool = False
    """Send each agent reply added to the conversation to Soniox as agent text, so words
    the agent says (e.g. a corrected product name) are recognized when the user says them.
    The model must support it."""

    enable_echo_cancellation: bool = False
    """Send the agent's speech to Soniox as agent text while it plays, which also lets Soniox
    cancel the agent's echo in the user's audio. Implies ``enable_agent_text_input``. Put
    ``STT.agent_text_output()`` in front of the session's transcription output so it receives
    the agent's words with their Text-to-Speech timestamps, and its ``audio_output`` in front
    of the session's audio output."""

    agent_text_lead_ms: int = 700
    """How far ahead of playback each of the agent's words is sent, in milliseconds.

    Soniox places agent text where it sits among the audio frames and recognizes the caller's
    reply better when the words arrive a little before the caller hears them; 500 to 1000 is
    the documented range. Only used with ``enable_echo_cancellation``."""

    def __post_init__(self) -> None:
        if not (500 <= self.max_endpoint_delay_ms <= 3000):
            raise ValueError("max_endpoint_delay_ms must be between 500 and 3000")
        if self.agent_text_lead_ms < 0:
            raise ValueError("agent_text_lead_ms cannot be negative")
        if self.endpoint_sensitivity is not None and not (-1.0 <= self.endpoint_sensitivity <= 1.0):
            raise ValueError("endpoint_sensitivity must be between -1.0 and 1.0")
        if self.endpoint_latency_adjustment_level is not None and not (
            0 <= self.endpoint_latency_adjustment_level <= 3
        ):
            raise ValueError("endpoint_latency_adjustment_level must be between 0 and 3")


class STT(stt.STT):
    """Speech-to-Text service using Soniox Speech-to-Text API.

    This service connects to Soniox Speech-to-Text API for real-time transcription
    with support for multiple languages, custom context, speaker diarization,
    and more.

    For complete API documentation, see: https://soniox.com/docs/stt/api-reference/websocket-api
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = BASE_URL,
        http_session: aiohttp.ClientSession | None = None,
        params: STTOptions | None = None,
    ):
        """Initialize instance of Soniox Speech-to-Text API service.

        Args:
            api_key: Soniox API key, if not provided, will look for SONIOX_API_KEY env variable.
            base_url: Base URL for Soniox Speech-to-Text API, default to BASE_URL defined in this
                module.
            http_session: Optional aiohttp.ClientSession to use for requests.
            params: Additional configuration parameters, such as model, language hints, context and
                speaker diarization.
        """
        params = params or STTOptions()
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                aligned_transcript="chunk",
                offline_recognize=False,
                diarization=params.enable_speaker_diarization,
                # with echo cancellation each reply is already sent while it plays
                chat_context=params.enable_agent_text_input and not params.enable_echo_cancellation,
            )
        )

        self._api_key = api_key or os.getenv("SONIOX_API_KEY")
        if not self._api_key:
            raise ValueError("Soniox API key is required. Set SONIOX_API_KEY or pass api_key")
        self._base_url = base_url
        self._http_session = http_session
        self._params = params
        self._streams = weakref.WeakSet[SpeechStream]()

    @property
    def model(self) -> str:
        return self._params.model

    @property
    def provider(self) -> str:
        return "Soniox"

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        """Raise error since single-frame recognition is not supported
        by Soniox Speech-to-Text API."""
        raise NotImplementedError(
            "Soniox Speech-to-Text API does not support single frame recognition"
        )

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        """Return a new LiveKit streaming speech-to-text session."""
        stream = SpeechStream(
            stt=self,
            conn_options=conn_options,
            language=language,
        )
        self._streams.add(stream)
        return stream

    def _push_conversation_item(self, ev: ConversationItemAddedEvent) -> None:
        # With echo cancellation each reply is already sent while it plays.
        if not self._params.enable_agent_text_input or self._params.enable_echo_cancellation:
            return
        if (
            (item := ev.item).type == "message"
            and item.role == "assistant"
            and (text := item.text_content)
        ):
            for stream in self._streams:
                stream._push_agent_text(text, end_of_segment=True)

    def agent_text_output(
        self,
        audio_output: AudioOutput,
        next_in_chain: TextOutput | None = None,
        transform: Callable[..., list[TimedString]] = drop_bracket_cues,
    ) -> _AgentTextOutput:
        """Return a text output that sends the agent's speech to Soniox as it is spoken.

        It paces the agent's words against playback itself, sending each one
        ``agent_text_lead_ms`` before the caller hears it, so it goes *ahead* of the
        transcript synchronizer rather than after it - that is where the words still
        carry the Text-to-Speech timestamps - and forwards everything on unchanged.
        Its ``audio_output`` goes in front of the session's audio, so it can see the
        session pause the voice while the caller may be interrupting::

            agent_text = stt.agent_text_output(
                session.output.audio, next_in_chain=session.output.transcription
            )
            session.output.audio = agent_text.audio_output
            session.output.transcription = agent_text

        Requires ``STTOptions.enable_echo_cancellation``, and, for the pacing to have
        anything to work from, ``use_tts_aligned_transcript=True`` on the session with a
        TTS that reports word timestamps (Soniox TTS does with ``word_timestamps=True``).

        The agent's words are only sent while this output is attached, so turning
        transcription off (``session.output.set_transcription_enabled(False)``) also
        turns off echo cancellation until it is turned back on.

        One service per session: the agent's words go to every recognition stream the
        service has open, so a service shared between sessions would send each session
        the other's speech.

        Soniox cancels the echo in the transcript only. A VAD still hears the agent's
        voice in the microphone and interrupts it, so without acoustic echo
        cancellation on the audio, turn detection and interruptions need to come
        from the STT (``turn_detection="stt"`` and no VAD).

        Args:
            audio_output: The session's audio output, whose playback reports say how much
                of the reply the caller has heard.
            next_in_chain: Text output that receives the transcript after this one,
                normally whatever was on the session already.
            transform: Decides which of the Text-to-Speech's words are sent to Soniox,
                called as ``transform(words, held, final=False)`` with the words that
                arrived and a list it keeps between calls for words it holds back,
                such as the start of a tag that has not closed yet. It returns the
                words to send, each keeping its timestamps; ``final=True`` at the end
                of the reply releases what it held. Defaults to dropping bracket
                cues such as ``[laughs]``, which the voice performs rather than says.

        Returns:
            The text output to put in front of the transcript synchronizer. Its
            ``audio_output`` goes in front of the session's audio output; without it
            a pause is not seen, and the agent's words are sent on while the voice is
            stopped.
        """
        return _AgentTextOutput(
            self, audio_output=audio_output, next_in_chain=next_in_chain, transform=transform
        )


class SpeechStream(stt.SpeechStream):
    def __init__(
        self,
        stt: STT,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        language: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """Set up state and queues for a WebSocket-based transcription stream."""
        self._drain_started = asyncio.Event()
        super().__init__(
            stt=stt,
            conn_options=conn_options,
            sample_rate=stt._params.sample_rate,
            num_channels=stt._params.num_channels or 1,
        )
        self._stt: STT = stt
        self._language_hints = [LanguageCode(language).language] if language else None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._reconnect_event = asyncio.Event()

        self.audio_queue: asyncio.Queue[bytes | str | _AgentText] = asyncio.Queue()
        # Whether this connection has been sent agent text whose segment is still open.
        self._agent_segment_open = False

        self._reported_duration_ms = 0
        self._num_output_tokens = 0
        self._reported_output_tokens = 0

    def _ensure_session(self) -> aiohttp.ClientSession:
        """Get or create an aiohttp ClientSession for WebSocket connections."""
        if not self._stt._http_session:
            self._stt._http_session = utils.http_context.http_session()

        return self._stt._http_session

    async def _connect_ws(self) -> aiohttp.ClientWebSocketResponse:
        """Open a WebSocket connection to the Soniox Speech-to-Text API and send the
        initial configuration."""
        context_raw = self._stt._params.context
        context_value: dict[str, Any] | str | None
        if isinstance(context_raw, ContextObject):
            context_value = asdict(context_raw)
        else:
            context_value = context_raw

        # Create initial config object.
        config: dict[str, Any] = {
            "model": self._stt._params.model,
            "audio_format": "pcm_s16le",
            "num_channels": self._stt._params.num_channels or 1,
            "enable_endpoint_detection": True,
            "sample_rate": self._stt._params.sample_rate,
            "language_hints": self._language_hints or self._stt._params.language_hints,
            "language_hints_strict": self._stt._params.language_hints_strict,
            "context": context_value,
            "enable_speaker_diarization": self._stt._params.enable_speaker_diarization,
            "enable_language_identification": self._stt._params.enable_language_identification,
            "client_reference_id": self._stt._params.client_reference_id,
        }
        config["max_endpoint_delay_ms"] = self._stt._params.max_endpoint_delay_ms
        if self._stt._params.endpoint_sensitivity is not None:
            config["endpoint_sensitivity"] = self._stt._params.endpoint_sensitivity
        if self._stt._params.endpoint_latency_adjustment_level is not None:
            config["endpoint_latency_adjustment_level"] = (
                self._stt._params.endpoint_latency_adjustment_level
            )
        if self._stt._params.enable_agent_text_input or self._stt._params.enable_echo_cancellation:
            config["enable_agent_text_input"] = True
        if self._stt._params.translation is not None:
            tr = self._stt._params.translation
            translation_dict: dict[str, Any] = {"type": tr.type}
            if tr.type == "one_way":
                translation_dict["target_language"] = tr.target_language
            elif tr.type == "two_way":
                translation_dict["language_a"] = tr.language_a
                translation_dict["language_b"] = tr.language_b
            config["translation"] = translation_dict
        # Connect to the Soniox Speech-to-Text API.
        ws = await asyncio.wait_for(
            self._ensure_session().ws_connect(
                self._stt._base_url,
                headers={"Authorization": f"Bearer {self._stt._api_key}"},
                autoping=False,
            ),
            timeout=self._conn_options.timeout,
        )
        # Set initial configuration message.
        await ws.send_str(json.dumps(config))
        logger.debug("Soniox Speech-to-Text API connection established")

        self._reported_duration_ms = 0
        self._num_output_tokens = 0
        self._reported_output_tokens = 0
        self._agent_segment_open = False
        # Audio queued for the old connection is stale, but agent text still has to
        # reach Soniox: it may have been queued before the first connection opened.
        stale = self.audio_queue
        self.audio_queue = asyncio.Queue()
        while not stale.empty():
            if isinstance(item := stale.get_nowait(), _AgentText):
                self.audio_queue.put_nowait(item)
        return ws

    def _push_agent_text(self, text: str, *, end_of_segment: bool) -> None:
        # rides the audio queue: Soniox places agent text by its position among the audio
        pieces = _split_utf8(text, AGENT_TEXT_MAX_BYTES)
        if len(pieces) > 1:
            logger.warning(
                "Soniox agent text is over %d bytes; sending it as %d messages",
                AGENT_TEXT_MAX_BYTES,
                len(pieces),
            )
        for piece in pieces[:-1]:
            self.audio_queue.put_nowait(_AgentText(piece, False))
        self.audio_queue.put_nowait(_AgentText(pieces[-1], end_of_segment))

    def _report_processed_audio_duration(self, total_audio_proc_ms: float) -> None:
        """Report the audio duration and output tokens processed by the STT engine."""
        to_report_ms = total_audio_proc_ms - self._reported_duration_ms
        to_report_output_tokens = self._num_output_tokens - self._reported_output_tokens
        if to_report_ms <= 0 and to_report_output_tokens <= 0:
            return

        usage_event = stt.SpeechEvent(
            type=stt.SpeechEventType.RECOGNITION_USAGE,
            alternatives=[],
            recognition_usage=stt.RecognitionUsage(
                audio_duration=max(to_report_ms, 0) / 1000,
                output_tokens=max(to_report_output_tokens, 0),
            ),
        )
        self._event_ch.send_nowait(usage_event)
        self._reported_duration_ms = max(int(total_audio_proc_ms), self._reported_duration_ms)
        self._reported_output_tokens = self._num_output_tokens

    async def _run(self) -> None:
        """Manage connection lifecycle, spawning tasks and handling reconnection."""
        while True:
            try:
                ws = await self._connect_ws()
                self._input_ch.restart_provider_clock()
                self._ws = ws
                self._drain_started.clear()
                prepare = asyncio.create_task(self._prepare_audio_task())
                send = asyncio.create_task(self._send_audio_task())
                reconnect = await self._run_connection_tasks(
                    asyncio.gather(prepare, send),
                    asyncio.create_task(self._recv_messages_task()),
                    reconnect=self._reconnect_event,
                    background=[prepare, send, asyncio.create_task(self._keepalive_task())],
                    drain_started=self._drain_started,
                )
                if not reconnect:
                    break
                self._reconnect_event.clear()
                if ws.closed:
                    if self._input_ch.closed:
                        return
                    raise APIConnectionError(
                        "Soniox STT connection closed unexpectedly"
                    ) from ws.exception()

            except APIError:
                raise
            except asyncio.TimeoutError as e:
                raise APITimeoutError(
                    "Timeout connecting to or initializing Soniox Speech-to-Text API session"
                ) from e

            except aiohttp.ClientResponseError as e:
                raise APIStatusError(
                    message=e.message, status_code=e.status, request_id=None, body=None
                ) from e

            except aiohttp.ClientError as e:
                raise APIConnectionError(f"Soniox Speech-to-Text API connection error: {e}") from e

            except Exception as e:
                raise APIConnectionError(f"An unexpected error occurred: {e}") from e
            # Close the WebSocket connection on finish.
            finally:
                if self._ws is not None:
                    await self._ws.close()
                    self._ws = None

    async def _keepalive_task(self) -> None:
        """Periodically send keepalive messages (while no audio is being sent)
        to maintain the WebSocket connection."""
        try:
            while self._ws:
                await self._ws.send_str(KEEPALIVE_MESSAGE)
                await asyncio.sleep(5)
        except (aiohttp.ClientError, ConnectionError) as e:
            raise APIConnectionError("Soniox STT keepalive write failed") from e
        except Exception as e:
            logger.error("failed to send Soniox STT keepalive", exc_info=e)

    async def _prepare_audio_task(self) -> None:
        """Read audio frames and enqueue PCM data for sending."""
        if not self._ws:
            logger.error("WebSocket connection to Soniox Speech-to-Text API is not established")
            return

        async for data in self._input_ch:
            if isinstance(data, rtc.AudioFrame):
                # Get the raw bytes from the audio frame.
                pcm_data = data.data.tobytes()
                self.audio_queue.put_nowait(pcm_data)
        self.audio_queue.put_nowait("")

    async def _send_audio_task(self) -> None:
        """Take queued audio data and transmit it over the WebSocket."""
        if not self._ws:
            logger.error("WebSocket connection to Soniox Speech-to-Text API is not established")
            return

        while self._ws:
            try:
                data = await self.audio_queue.get()

                if isinstance(data, bytes):
                    await self._ws.send_bytes(data)
                elif isinstance(data, _AgentText):
                    if data.text or self._agent_segment_open:
                        # A bare end_of_segment closes a segment that began before a
                        # reconnect, which this connection never saw, so it is not sent.
                        self._agent_segment_open = not data.end_of_segment
                        await self._ws.send_str(
                            json.dumps({"type": "agent_text", **data._asdict()})
                        )
                else:
                    if data == "":
                        self._drain_started.set()
                    await self._ws.send_str(data)
                    if data == "":
                        return
            except asyncio.CancelledError:
                raise
            except (aiohttp.ClientError, ConnectionError) as e:
                raise APIConnectionError("Soniox STT audio write failed") from e
            except Exception as e:
                raise APIConnectionError("Soniox STT audio write failed") from e

    async def _recv_messages_task(self) -> None:
        """Receive transcription messages, handle tokens, errors, and dispatch events."""

        # Translation routes original-language tokens to `final_original` and translated
        # tokens to `final`. In non-translation mode, all tokens go to `final` and
        # `final_original` stays empty (so `final` IS the source side there).
        is_translation_mode = self._stt._params.translation is not None

        # final tokens are accumulated across messages until an endpoint is detected.
        final = _TokenAccumulator()
        final_original = _TokenAccumulator()
        is_speaking = False

        def send_endpoint_transcript(*, force: bool = False) -> None:
            nonlocal is_speaking
            if final.text:
                # Translation mode determines the role of each accumulator:
                # when on, `final_original` carries the source side and
                # `final` carries the target side -- even across flush windows
                # where the originals were finalized in a prior message and
                # only translation tokens land in this one. When translation
                # is off, `final` IS the source side and `final_original`
                # stays empty.
                src_segs, tgt_segs = (
                    (final_original._lang_segments, final._lang_segments)
                    if is_translation_mode
                    else (final._lang_segments, [])
                )
                source_languages, source_texts = _lang_segments_to_fields(src_segs)
                target_languages, target_texts = _lang_segments_to_fields(tgt_segs)
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=SpeechEventType.FINAL_TRANSCRIPT,
                        alternatives=[
                            final.to_speech_data(
                                self.start_time_offset,
                                source_languages=source_languages,
                                source_texts=source_texts,
                                target_languages=target_languages,
                                target_texts=target_texts,
                            )
                        ],
                    )
                )
                # Translation tokens can omit timing; the source tokens carry the speech span.
                endpoint_tokens = final_original if final_original.end_time > 0 else final
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=SpeechEventType.END_OF_SPEECH,
                        alternatives=[endpoint_tokens.to_speech_data(self.start_time_offset)]
                        if endpoint_tokens.end_time > 0
                        else [],
                    )
                )

                # Reset buffers.
                final.reset()
                final_original.reset()

                # Reset speaking state, so the next transcript will send START_OF_SPEECH again.
                is_speaking = False
            else:
                if not force and is_translation_mode and final_original.expects_translation:
                    # The endpoint landed before the translation tokens: keep
                    # the pending source side so the next frame's translation
                    # pairs with it instead of dropping `source_texts`. The
                    # utterance is not closed yet. A source side made only of
                    # untranslated ("none") tokens expects no translation, so
                    # it must not leak into the next utterance.
                    return
                final_original.reset()
                if is_speaking:
                    # All tokens of the segment were retracted (non-final
                    # tokens are not retained across messages): the endpoint
                    # must still close the utterance, otherwise the session
                    # stays stuck in speaking and the next utterance never
                    # gets its own START_OF_SPEECH.
                    self._event_ch.send_nowait(
                        stt.SpeechEvent(
                            type=SpeechEventType.END_OF_SPEECH,
                        )
                    )
                    is_speaking = False

        if not self._ws:
            return

        try:
            async for msg in utils.aio.WebSocketMonitor(
                self._ws, liveness_timeout=self._conn_options.liveness_timeout
            ):
                if msg.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    raise APIConnectionError(
                        "soniox STT closed before its final response completed"
                    )

                if msg.type != aiohttp.WSMsgType.TEXT:
                    logger.debug(
                        "ignored an unexpected Soniox STT message", extra={"message_type": msg.type}
                    )
                    continue

                try:
                    content = json.loads(msg.data)
                    has_error = bool(content.get("error_code") or content.get("error_message"))
                    tokens = content.get("tokens", []) if has_error else content["tokens"]

                    non_final = _TokenAccumulator()
                    non_final_original = _TokenAccumulator()
                    total_audio_proc_ms = content.get("total_audio_proc_ms", 0)

                    # 1) process tokens: accumulate final/non-final,
                    #    flush immediately on endpoint tokens.
                    for token in tokens:
                        # Non-final tokens are re-sent as final later, so only
                        # final tokens count toward output usage. <end>/<fin>
                        # markers are control tokens, not transcription output.
                        if token["is_final"] and not is_end_token(token):
                            self._num_output_tokens += 1
                        is_translated = token.get("translation_status") == "translation"
                        if is_translation_mode and not is_end_token(token) and not is_translated:
                            # Original-language token: capture text for source_text only.
                            if token["is_final"]:
                                final_original.update(token)
                            else:
                                non_final_original.update(token)
                            continue
                        if token["is_final"]:
                            if is_end_token(token):
                                send_endpoint_transcript()
                            else:
                                final.update(token)
                        else:
                            non_final.update(token)

                    # 2) emit START_OF_SPEECH + transcript for remaining content.
                    if final.text or non_final.text:
                        if not is_speaking:
                            is_speaking = True
                            self._event_ch.send_nowait(
                                stt.SpeechEvent(type=SpeechEventType.START_OF_SPEECH)
                            )
                        # Same source/target classification as in
                        # `send_endpoint_transcript`: in translation mode the
                        # `_original` buckets carry the source side and `final` /
                        # `non_final` carry the translation; in non-translation
                        # mode the `_original` buckets are empty and `final` /
                        # `non_final` ARE the source.
                        merged_originals = _merge_lang_segments(
                            final_original._lang_segments,
                            non_final_original._lang_segments,
                        )
                        merged_primary = _merge_lang_segments(
                            final._lang_segments, non_final._lang_segments
                        )
                        interim_src_segs, interim_tgt_segs = (
                            (merged_originals, merged_primary)
                            if is_translation_mode
                            else (merged_primary, [])
                        )
                        interim_src_langs, interim_src_texts = _lang_segments_to_fields(
                            interim_src_segs
                        )
                        interim_tgt_langs, interim_tgt_texts = _lang_segments_to_fields(
                            interim_tgt_segs
                        )

                        # When all tokens in this batch are final (no non-final pending),
                        # speech has reached a stable state — emit PREFLIGHT_TRANSCRIPT to
                        # allow preemptive LLM generation. This mirrors Deepgram v2's
                        # EagerEndOfTurn behavior.
                        event_type = (
                            SpeechEventType.PREFLIGHT_TRANSCRIPT
                            if final.text and not non_final.text
                            else SpeechEventType.INTERIM_TRANSCRIPT
                        )
                        self._event_ch.send_nowait(
                            stt.SpeechEvent(
                                type=event_type,
                                alternatives=[
                                    final.merged_speech_data(
                                        non_final,
                                        self.start_time_offset,
                                        source_languages=interim_src_langs,
                                        source_texts=interim_src_texts,
                                        target_languages=interim_tgt_langs,
                                        target_texts=interim_tgt_texts,
                                    )
                                ],
                            )
                        )

                    # 3) on error or finish, flush any remaining final tokens.
                    if content.get("finished") or has_error:
                        send_endpoint_transcript(force=True)

                    # 4) report processed audio for every frame; gating on
                    #    endpoint/finish frames dropped whatever never reached one.
                    self._report_processed_audio_duration(total_audio_proc_ms)
                    if not has_error and not content.get("finished"):
                        self._mark_provider_progress()

                    if has_error:
                        err_code = content.get("error_code")
                        err_msg = content.get("error_message", "Unknown Soniox STT error")
                        status_code = int(err_code) if isinstance(err_code, int) else -1
                        if isinstance(err_code, str) and err_code.isdigit():
                            status_code = int(err_code)
                        raise APIStatusError(
                            f"Soniox STT error: {err_code} - {err_msg}",
                            status_code=status_code,
                            body=content,
                        )

                    if content.get("finished"):
                        logger.debug("transcription finished")
                        return

                except APIError:
                    raise
                except Exception as e:
                    logger.debug("failed to process Soniox STT message; skipping it", exc_info=e)

        except asyncio.CancelledError:
            # Normal shutdown — don't trigger reconnect.
            raise
        except APIError:
            raise
        except aiohttp.ClientError as e:
            raise APIConnectionError("Soniox STT receive failed") from e

        raise APIConnectionError("Soniox STT closed before transcription finished")


def _merge_lang_segments(
    a: list[tuple[str, str]], b: list[tuple[str, str]]
) -> list[tuple[str, str]]:
    """Merge two (language, text) segment lists, combining adjacent segments of the same language."""
    result = list(a)
    for lang, text in b:
        if result and result[-1][0] == lang:
            lang, t = result[-1]
            result[-1] = (lang, t + text)
        else:
            result.append((lang, text))
    return result


def _lang_segments_to_fields(
    segments: list[tuple[str, str]],
) -> tuple[list[LanguageCode] | None, list[str] | None]:
    """Convert `(lang, text)` runs to the parallel `SpeechData` field pair,
    or `(None, None)` when empty."""
    if not segments:
        return None, None
    return (
        [LanguageCode(lang) for lang, _ in segments],
        [t for _, t in segments],
    )


def _split_utf8(text: str, limit: int) -> list[str]:
    """Split text into pieces of at most `limit` UTF-8 bytes, never inside a character."""
    pieces: list[str] = []
    start = size = 0
    for i, ch in enumerate(text):
        # An unpaired surrogate (valid in JSON-decoded text) must not raise here.
        n = len(ch.encode(errors="surrogatepass"))
        if size + n > limit:
            pieces.append(text[start:i])
            start, size = i, 0
        size += n
    pieces.append(text[start:])
    return pieces


class _AgentText(NamedTuple):
    text: str
    end_of_segment: bool


@dataclass
class _Playback:
    """How much of the reply being spoken the caller has heard.

    Counts from the last point known: the start of playback, or the end of the
    last stretch the audio output reported played. A stretch is reported when it
    ends, so after an underrun the report comes as the audio resumes, and the
    count goes on from there. A pause is reported too, but the audio stays
    stopped, so the count is frozen from `pause()` to `resume()`, which only an
    `_AgentTextAudioOutput` in the session's audio chain can see.
    """

    # When counting from `offset` began, 0.0 while the count is stopped.
    began_at: float = 0.0
    offset: float = 0.0
    # Where the last stretch the audio output reported played ended.
    reported: float | None = None
    playing: bool = False
    paused: bool = False

    def reset(self) -> None:
        """Forget the last reply, so the next one is not paced against where it ended."""
        self.began_at = self.offset = 0.0
        self.reported = None
        self.playing = False

    def on_started(self, ev: PlaybackStartedEvent) -> None:
        self.playing = True
        self.offset = 0.0
        self.reported = None
        self._count_on()

    def on_progressed(self, ev: PlaybackProgressedEvent) -> None:
        self.playing = True
        self.reported = self.offset = ev.offset + ev.duration
        self._count_on()

    def pause(self) -> None:
        if not self.paused:
            self.offset = self.seconds()
            self.paused = True
            self.began_at = 0.0

    def resume(self) -> None:
        # The session resumes the audio before every segment, paused or not.
        if self.paused:
            self.paused = False
            self._count_on()

    def _count_on(self) -> None:
        self.began_at = time.time() if self.playing and not self.paused else 0.0

    def seconds(self) -> float:
        if not self.began_at:
            return self.offset
        return self.offset + time.time() - self.began_at


class _AgentTextAudioOutput(AudioOutput):
    """Passes the agent's audio through, and tells the pacing when playback pauses.

    The session pauses the audio output while the caller may be interrupting,
    and no playback report says when it resumes, so this sits in the audio chain
    as the framework's own `TranscriptSynchronizer` does.
    """

    def __init__(self, text_output: _AgentTextOutput, *, next_in_chain: AudioOutput) -> None:
        super().__init__(
            label="SonioxAgentText",
            next_in_chain=next_in_chain,
            capabilities=AudioOutputCapabilities(pause=True),
        )
        self._text_output = text_output
        # Whether the session's audio passes through here, so its pauses are seen.
        self.captured = False

    @property
    def sample_rate(self) -> int | None:
        if self._sample_rate is not None:
            return self._sample_rate
        return self.next_in_chain.sample_rate if self.next_in_chain else None

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        self.captured = True
        if self.next_in_chain:
            await self.next_in_chain.capture_frame(frame)
        await super().capture_frame(frame)

    def flush(self) -> None:
        super().flush()
        if self.next_in_chain:
            self.next_in_chain.flush()

    def clear_buffer(self) -> None:
        if self.next_in_chain:
            self.next_in_chain.clear_buffer()

    def pause(self) -> None:
        self._text_output._on_pause()
        super().pause()

    def resume(self) -> None:
        super().resume()
        self._text_output._on_resume()


class _AgentTextOutput(TextOutput):
    """Sends the agent's words to Soniox a little before the caller hears them.

    Soniox places agent text where it sits among the audio frames and recognizes
    the caller's reply better when the words arrive early, so this sits ahead of
    the transcript synchronizer, where the words still carry the timestamps the
    Text-to-Speech gave them, and paces them itself against playback. Everything
    is forwarded on unchanged, so the transcript the caller sees is untouched.

    The text of a reply is complete (``flush``) as soon as the Text-to-Speech has
    finished with it, which is usually well before the caller has heard it, so
    the reply ends with its playback instead: every word is sent when playback
    finishes, or only the words the caller heard when it was interrupted, and
    then ``end_of_segment``. A reply that never plays is closed, unsent, when
    the next one begins.
    """

    def __init__(
        self,
        stt: STT,
        *,
        audio_output: AudioOutput,
        next_in_chain: TextOutput | None,
        transform: Callable[..., list[TimedString]],
    ) -> None:
        super().__init__(label="SonioxAgentText", next_in_chain=next_in_chain)
        self._stt = stt
        self._audio_output = audio_output
        self._pause_output: _AgentTextAudioOutput | None = None
        self._segment_open = False
        # The reply's text is all here and only its playback is left.
        self._text_complete = False
        self._transform = transform
        # Words the transform holds back until it can tell what they are.
        self._held: list[TimedString] = []
        self._playback = _Playback()
        # Words still to send, in the order the Text-to-Speech reported them,
        # each with the second of the reply it is heard at.
        self._pending: list[tuple[float, str]] = []
        self._last_start = 0.0
        # Whitespace left on its own, such as the space a dropped tag leaves,
        # waits for the next word; Soniox cancels the echo more reliably
        # without whitespace-only messages.
        self._space = ""
        self._pacing: asyncio.Task[None] | None = None
        self._warned_untimed = False
        self._warned_no_pause_output = False
        self._warned_detached = False
        # Set when the audio output revises the playback position, so a word
        # waiting on the old estimate is reconsidered against the new one.
        self._revised = asyncio.Event()
        self._attached = True
        # A reply keeps the output it started with, so the rest of one cut off by
        # a detach still arrives here, and its playback can no longer be followed.
        self._skipping_reply = False
        self._listen_to_playback()

    def _listen_to_playback(self) -> None:
        # The emitter keys listeners by callback, so registering twice is a no-op.
        self._audio_output.on("playback_started", self._on_playback_started)
        self._audio_output.on("playback_progressed", self._on_playback_progressed)
        self._audio_output.on("playback_finished", self._on_playback_finished)

    def on_attached(self) -> None:
        # Toggling transcription detaches and reattaches this output.
        self._attached = True
        self._listen_to_playback()
        super().on_attached()

    def on_detached(self) -> None:
        if self._stt._params.enable_echo_cancellation and not self._warned_detached:
            self._warned_detached = True
            logger.warning(
                "Soniox agent text output detached, echo cancellation is off until it is "
                "attached again"
            )
        self._audio_output.off("playback_started", self._on_playback_started)
        self._audio_output.off("playback_progressed", self._on_playback_progressed)
        self._audio_output.off("playback_finished", self._on_playback_finished)
        self._attached = False
        self._skipping_reply = self._segment_open and not self._text_complete
        self._end_segment()
        super().on_detached()

    async def capture_text(self, text: str) -> None:
        if (
            self._stt._params.enable_echo_cancellation
            and self._attached
            and not self._skipping_reply
        ):
            if self._text_complete:
                # The last reply's playback never finished, so nothing says how
                # much of it was heard.
                self._end_segment()
            # The segment is open from the first text of it, not from the first
            # text the transform lets through: a chunk ending mid-tag is held
            # back, and its segment still has to be closed.
            self._segment_open = True
            words = [text if isinstance(text, TimedString) else TimedString(text)]
            self._queue(self._transform(words, self._held))
        if self.next_in_chain:
            await self.next_in_chain.capture_text(text)

    def flush(self) -> None:
        self._skipping_reply = False
        if self._segment_open:
            self._text_complete = True
        if self.next_in_chain:
            self.next_in_chain.flush()

    @property
    def audio_output(self) -> AudioOutput:
        """The audio output to put in front of the session's, so pauses are seen."""
        if self._pause_output is None:
            self._pause_output = _AgentTextAudioOutput(self, next_in_chain=self._audio_output)
        return self._pause_output

    def _on_pause(self) -> None:
        self._playback.pause()

    def _on_resume(self) -> None:
        # No wake-up needed: a paused count only makes the pacing's wait too short.
        self._playback.resume()

    def _on_playback_started(self, ev: PlaybackStartedEvent) -> None:
        if not self._warned_no_pause_output and (
            self._pause_output is None or not self._pause_output.captured
        ):
            self._warned_no_pause_output = True
            logger.warning(
                "Soniox agent text cannot see the session pause the agent's voice, so "
                "it sends the agent's words on while the voice is paused; set "
                "session.output.audio to the agent text output's audio_output"
            )
        self._playback.on_started(ev)

    def _on_playback_progressed(self, ev: PlaybackProgressedEvent) -> None:
        """Take the revised position, and let a word waiting on the old one go."""
        self._playback.on_progressed(ev)
        self._revised.set()

    def _on_playback_finished(self, ev: PlaybackFinishedEvent) -> None:
        if self._segment_open:
            if ev.interrupted:
                # The words the caller heard are sent. The rest of the reply is
                # dropped, and so is what the transform still holds back, such
                # as a tag that was cut off. After a pause `playback_position`
                # is the time played rather than the position in the reply, so
                # the stretch reported just before it is trusted first.
                reported = self._playback.reported
                self._send_until(ev.playback_position if reported is None else reported)
            else:
                self._queue(self._transform([], self._held, final=True))
                self._send_until(float("inf"))
            self._end_segment()
        # A reply can play with no segment open, and its count must not run on.
        self._playback.reset()

    def _end_segment(self) -> None:
        """Close the open segment, dropping whatever of it is still unsent."""
        self._pending.clear()
        self._held.clear()
        self._last_start = 0.0
        self._space = ""
        self._stop_pacing()
        self._playback.reset()
        self._text_complete = False
        if self._segment_open:
            self._segment_open = False
            for stream in self._stt._streams:
                stream._push_agent_text("", end_of_segment=True)

    def _start_of(self, text: TimedString) -> float:
        """The second of the reply this text is heard at."""
        if is_given(text.start_time):
            return text.start_time

        if not self._warned_untimed:
            self._warned_untimed = True
            logger.warning(
                "Soniox agent text has no word timestamps to pace against; set "
                "use_tts_aligned_transcript=True on the session and word timestamps "
                "on the TTS, or the agent's words are sent as they are generated"
            )
        # Nothing to pace against, so this is as late as it gets: a word whose
        # time is unknown is due now.
        return self._playback.seconds()

    def _queue(self, words: list[TimedString]) -> None:
        """Hold spoken words until the caller is about to hear them."""
        for word in words:
            if not word.strip():
                self._space += word
                continue
            start = self._start_of(word)
            if is_given(word.start_time):
                if start < self._last_start:
                    logger.warning(
                        "the Text-to-Speech reported a word timestamp earlier than the "
                        "previous one; Soniox agent text keeps the order the words arrived in"
                    )
                self._last_start = start
            self._pending.append((start, self._space + word))
            self._space = ""
        if not self._pending:
            return
        self._send_due()
        if self._pending and self._pacing is None:
            self._pacing = asyncio.create_task(self._pace())

    def _send_due(self) -> None:
        """Send every word the caller is about to hear."""
        self._send_until(self._horizon())

    def _horizon(self) -> float:
        """How far into the reply the words sent by now have to reach."""
        return self._playback.seconds() + self._stt._params.agent_text_lead_ms / 1000

    def _send_until(self, horizon: float) -> None:
        """Send every word heard by `horizon`, and nothing beyond them."""
        while self._pending and self._pending[0][0] <= horizon:
            _, text = self._pending.pop(0)
            for stream in self._stt._streams:
                stream._push_agent_text(text, end_of_segment=False)

    @utils.log_exceptions(logger=logger)
    async def _pace(self) -> None:
        """Send each word when its moment comes, until none are left.

        The wait is computed from the playback position each time round, as the
        framework's own `TranscriptSynchronizer` recomputes its delay per word.
        A revision of that position cuts the wait short rather than waiting it
        out: when the audio output reports a run, the position it reports can be
        ahead of the estimate, and a word that is due by then has to go now or
        the caller hears it first.
        """
        try:
            while self._pending:
                self._revised.clear()
                due = self._pending[0][0] - self._horizon()
                if due > 0:
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(self._revised.wait(), due)
                self._send_due()
        finally:
            # A reply that ends while this one is cancelled has already started
            # the next pacing task.
            if self._pacing is asyncio.current_task():
                self._pacing = None

    def _stop_pacing(self) -> None:
        if self._pacing is not None:
            self._pacing.cancel()
            self._pacing = None


class _LangStats(NamedTuple):
    num_chars: int
    updated_at: float


class _TokenAccumulator:
    """Accumulates token metadata (text, language, speaker, timing, confidence).

    Tokens are assumed to arrive in chronological order, but individual tokens
    may omit timing keys. start_time is the earliest ``start_ms`` seen and
    end_time the latest ``end_ms`` seen, so a token that carries timing late
    (or regresses) cannot collapse the span onto itself.
    """

    def __init__(self) -> None:
        self.text: str = ""
        self.language: str = ""
        self.speaker_id: str | None = None
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self._confidence_sum: float = 0.0
        self._confidence_count: int = 0
        self._has_start_time: bool = False
        self._lang_segments: list[tuple[str, str]] = []  # (language, text) pairs
        self._lang_stats: dict[str, _LangStats] = {}
        # True once an "original" token lands: in translation mode a
        # translation for it is still expected. "none" tokens (speech
        # outside the language pair) never get one.
        self.expects_translation: bool = False

    def _get_language(self) -> str:
        """Language with the most characters; ties go to the one that reached the count first."""
        if not self._lang_stats:
            return ""
        most_chars = max(s.num_chars for s in self._lang_stats.values())
        tied = [
            (lang_code, stats)
            for lang_code, stats in self._lang_stats.items()
            if stats.num_chars == most_chars
        ]
        return min(tied, key=lambda t: t[1].updated_at)[0]

    def update(self, token: dict[str, Any]) -> None:
        if token.get("translation_status") == "original":
            self.expects_translation = True
        text = token["text"]
        lang = token.get("language", "")
        self.text += text
        if lang and text:
            chars, _ = self._lang_stats.get(lang, (0, 0.0))
            self._lang_stats[lang] = _LangStats(chars + len(text), time.monotonic())
            self.language = self._get_language()
        if "speaker" in token and self.speaker_id is None:
            self.speaker_id = str(token["speaker"])
        if "start_ms" in token:
            start_ms = float(token["start_ms"])
            if not self._has_start_time or start_ms < self.start_time:
                self._has_start_time = True
                self.start_time = start_ms
        if "end_ms" in token:
            self.end_time = max(self.end_time, float(token["end_ms"]))
        if "confidence" in token:
            self._confidence_sum += token["confidence"]
            self._confidence_count += 1
        if text:
            if self._lang_segments and self._lang_segments[-1][0] == lang:
                lang, t = self._lang_segments[-1]
                self._lang_segments[-1] = (lang, t + text)
            else:
                self._lang_segments.append((lang, text))

    @property
    def confidence(self) -> float:
        if self._confidence_count == 0:
            return 0.0
        return self._confidence_sum / self._confidence_count

    def reset(self) -> None:
        self.text = ""
        self.language = ""
        self.speaker_id = None
        self.start_time = 0.0
        self.end_time = 0.0
        self._confidence_sum = 0.0
        self._confidence_count = 0
        self._has_start_time = False
        self._lang_segments = []
        self._lang_stats = {}
        self.expects_translation = False

    def to_speech_data(
        self,
        start_time_offset: float = 0.0,
        source_languages: list[LanguageCode] | None = None,
        source_texts: list[str] | None = None,
        target_languages: list[LanguageCode] | None = None,
        target_texts: list[str] | None = None,
    ) -> stt.SpeechData:
        return stt.SpeechData(
            text=self.text,
            language=LanguageCode(self.language),
            source_languages=source_languages,
            source_texts=source_texts,
            target_languages=target_languages,
            target_texts=target_texts,
            speaker_id=self.speaker_id,
            start_time=self.start_time / 1000 + start_time_offset,
            end_time=self.end_time / 1000 + start_time_offset,
            confidence=self.confidence,
        )

    def merged_speech_data(
        self,
        other: _TokenAccumulator,
        start_time_offset: float = 0.0,
        source_languages: list[LanguageCode] | None = None,
        source_texts: list[str] | None = None,
        target_languages: list[LanguageCode] | None = None,
        target_texts: list[str] | None = None,
    ) -> stt.SpeechData:
        """Build a SpeechData combining self (final) with other (non-final)."""
        candidates = [acc.start_time for acc in (self, other) if acc._has_start_time]
        start = min(candidates) if candidates else 0.0
        end = max(self.end_time, other.end_time)
        total_count = self._confidence_count + other._confidence_count
        total_sum = self._confidence_sum + other._confidence_sum
        return stt.SpeechData(
            text=self.text + other.text,
            language=LanguageCode(self.language if self.language else other.language),
            source_languages=source_languages,
            source_texts=source_texts,
            target_languages=target_languages,
            target_texts=target_texts,
            speaker_id=self.speaker_id if self.speaker_id is not None else other.speaker_id,
            start_time=start / 1000 + start_time_offset,
            end_time=end / 1000 + start_time_offset,
            confidence=total_sum / total_count if total_count > 0 else 0.0,
        )
