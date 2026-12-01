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
import time
import weakref
from dataclasses import dataclass, replace

import aiohttp

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    stt,
    utils,
)
from livekit.agents.types import (
    NOT_GIVEN,
    NotGivenOr,
)
from livekit.agents.voice.io import TimedString

from .log import logger
from .rtzrapi import (
    DEFAULT_SAMPLE_RATE,
    RTZRConnectionError,
    RTZROpenAPIClient,
    RTZRStatusError,
    _format_keywords,
)

_STREAMING_CHUNK_MS = 200
_IDLE_TIMEOUT_SECONDS = 25.0
_RECV_COMPLETION_TIMEOUT = 5.0
# RTZR does not answer a Finalize when its endpointing already finalized the speech, so a
# flush this soon after a final, with no speech since, gets an empty final instead. The value
# matches the 0.5 s rule that AgentSession._commit_user_turn applies to other STTs.
_RECENT_FINAL_WINDOW = 0.5
_FINALIZE_MESSAGE = '{"type":"Finalize"}'
_SUPPORTED_PLUGIN_WS_ENCODINGS = {"LINEAR16"}
_SUPPORTED_DOMAINS = {"CALL", "MEETING"}


@dataclass
class _STTOptions:
    model_name: str = "sommers_ko"  # sommers_ko: "ko", sommers_ja: "ja"
    language: LanguageCode = LanguageCode("ko")  # ko, ja, en
    sample_rate: int = DEFAULT_SAMPLE_RATE
    encoding: str = "LINEAR16"  # or "OGG_OPUS" in future
    domain: str = "CALL"  # CALL, MEETING
    epd_time: float = 0.8  # endpoint detection time in seconds
    noise_threshold: float = 0.60
    active_threshold: float = 0.80
    use_itn: bool = True
    use_disfluency_filter: bool = False
    use_profanity_filter: bool = False
    use_punctuation: bool = False
    keywords: list[str] | list[tuple[str, float]] | None = None


class STT(stt.STT):
    """RTZR Streaming STT over WebSocket."""

    def __init__(
        self,
        *,
        model: str = "sommers_ko",
        language: str = "ko",
        sample_rate: int = 8000,
        encoding: str = "LINEAR16",
        domain: str = "CALL",
        epd_time: float = 0.8,
        noise_threshold: float = 0.60,
        active_threshold: float = 0.80,
        use_itn: bool = True,
        use_disfluency_filter: bool = False,
        use_profanity_filter: bool = False,
        use_punctuation: bool = False,
        keywords: list[str] | list[tuple[str, float]] | None = None,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                aligned_transcript="chunk",
                offline_recognize=False,
                manual_flush=True,
            )
        )

        normalized_encoding = encoding.upper()
        normalized_domain = domain.upper()
        if not 8000 <= sample_rate <= 48000:
            raise ValueError("RTZR sample_rate must be between 8000 and 48000 Hz")
        if normalized_encoding not in _SUPPORTED_PLUGIN_WS_ENCODINGS:
            raise ValueError("RTZR encoding must be LINEAR16")
        if normalized_domain not in _SUPPORTED_DOMAINS:
            raise ValueError("RTZR domain must be CALL or MEETING")
        if keywords:
            _format_keywords(keywords)

        self._params = _STTOptions(
            model_name=model,
            language=LanguageCode({"sommers_ko": "ko", "sommers_ja": "ja"}.get(model, language)),
            sample_rate=sample_rate,
            encoding=normalized_encoding,
            domain=normalized_domain,
            epd_time=epd_time,
            noise_threshold=noise_threshold,
            active_threshold=active_threshold,
            use_itn=use_itn,
            use_disfluency_filter=use_disfluency_filter,
            use_profanity_filter=use_profanity_filter,
            use_punctuation=use_punctuation,
            keywords=keywords,
        )
        self._client = RTZROpenAPIClient(http_session=http_session)
        self._streams: weakref.WeakSet[SpeechStream] = weakref.WeakSet()

    @property
    def model(self) -> str:
        return self._params.model_name

    @property
    def provider(self) -> str:
        return "RTZR"

    async def aclose(self) -> None:
        """Close the RTZR client and cleanup resources."""
        await asyncio.gather(*(stream.aclose() for stream in self._streams))
        await self._client.close()

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.SpeechEvent:
        raise NotImplementedError("Single-shot recognition is not supported; use stream().")

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        """Create a stream, optionally overriding the Whisper language for this stream."""
        stream = SpeechStream(
            stt=self,
            conn_options=conn_options,
            language=language,
        )
        self._streams.add(stream)
        return stream


class SpeechStream(stt.RecognizeStream):
    def __init__(
        self, *, stt: STT, conn_options: APIConnectOptions, language: NotGivenOr[str] = NOT_GIVEN
    ) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=stt._params.sample_rate)
        self._rtzr_stt = stt
        self._opts = replace(stt._params)
        if utils.is_given(language) and self._opts.model_name == "whisper":
            self._opts.language = LanguageCode(language)
        if self._opts.keywords and not (
            self._opts.model_name in ("sommers_ko", "whisper")
            and self._opts.language.language == "ko"
        ):
            logger.warning("RTZR keyword boosting requires sommers_ko or Korean whisper; ignoring")
            self._opts.keywords = None
        self._pending_usage_audio_duration = 0.0
        self._idle_timeout = _IDLE_TIMEOUT_SECONDS
        # perf_counter time of the last final transcript, cleared by speech or a flush ack
        self._final_at: float | None = None

    async def _connect_ws(self) -> aiohttp.ClientWebSocketResponse:
        config = self._rtzr_stt._client.build_config(
            model_name=self._opts.model_name,
            domain=self._opts.domain,
            sample_rate=self._opts.sample_rate,
            encoding=self._opts.encoding,
            epd_time=self._opts.epd_time,
            noise_threshold=self._opts.noise_threshold,
            active_threshold=self._opts.active_threshold,
            use_itn=self._opts.use_itn,
            use_disfluency_filter=self._opts.use_disfluency_filter,
            use_profanity_filter=self._opts.use_profanity_filter,
            use_punctuation=self._opts.use_punctuation,
            keywords=self._opts.keywords,
            language=self._opts.language.language,
        )

        try:
            ws = await asyncio.wait_for(
                self._rtzr_stt._client.connect_websocket(config, autoping=False),
                timeout=self._conn_options.timeout,
            )
            logger.debug(
                "RTZR STT WS connected (model=%s, sr=%s, enc=%s, domain=%s, epd=%.2fs, "
                "noise=%.2f, active=%.2f, itn=%s, disfluency=%s, profanity=%s, punct=%s)",
                self._opts.model_name,
                self._opts.sample_rate,
                self._opts.encoding,
                self._opts.domain,
                self._opts.epd_time,
                self._opts.noise_threshold,
                self._opts.active_threshold,
                self._opts.use_itn,
                self._opts.use_disfluency_filter,
                self._opts.use_profanity_filter,
                self._opts.use_punctuation,
            )
            return ws
        except asyncio.TimeoutError:
            raise APITimeoutError("WebSocket connection timeout") from None
        except RTZRStatusError as e:
            raise APIStatusError(
                message=e.message,
                status_code=e.status_code or 500,
                request_id=None,
                body=None,
            ) from None
        except RTZRConnectionError:
            raise APIConnectionError("RTZR API connection failed") from None

    async def _run(self) -> None:
        try:
            async for data in self._input_ch:
                if not isinstance(data, rtc.AudioFrame):
                    continue
                ws = await self._connect_ws()
                try:
                    await self._run_connection(ws, data)
                finally:
                    self._emit_usage_event_if_needed()
                    try:
                        await asyncio.wait_for(ws.close(), timeout=_RECV_COMPLETION_TIMEOUT)
                    except (aiohttp.ClientError, OSError, asyncio.TimeoutError) as error:
                        logger.warning(
                            "RTZR WebSocket cleanup failed",
                            extra={"error_type": type(error).__name__},
                        )
                self._input_ch.restart_provider_clock()
        except APIError as error:
            if self._input_ch.closed and self._input_ch.empty():
                # A retry with exhausted input would hide a missing final response.
                error.retryable = False
            raise

    async def _run_connection(
        self, ws: aiohttp.ClientWebSocketResponse, first_frame: rtc.AudioFrame
    ) -> None:
        send = asyncio.create_task(self._send_audio(ws, first_frame))
        recv = asyncio.create_task(self._recv_loop(ws))
        try:
            done, _ = await asyncio.wait((send, recv), return_when=asyncio.FIRST_COMPLETED)
            if recv in done:
                await recv
                raise APIConnectionError("RTZR WebSocket closed before EOS")
            await send
            await ws.send_str("EOS")
            try:
                await asyncio.wait_for(recv, timeout=_RECV_COMPLETION_TIMEOUT)
            except asyncio.TimeoutError:
                raise APITimeoutError("RTZR final response timed out") from None
        except (aiohttp.ClientError, OSError):
            raise APIConnectionError("RTZR WebSocket I/O failed") from None
        finally:
            send.cancel()
            recv.cancel()
            await asyncio.gather(send, recv, return_exceptions=True)

    async def _send_audio(
        self, ws: aiohttp.ClientWebSocketResponse, first_frame: rtc.AudioFrame
    ) -> None:
        chunker = utils.audio.AudioByteStream(
            sample_rate=self._opts.sample_rate,
            num_channels=1,
            samples_per_channel=self._opts.sample_rate * _STREAMING_CHUNK_MS // 1000,
            progressive=True,
        )
        data: rtc.AudioFrame | stt.RecognizeStream._FlushSentinel | None = first_frame
        while True:
            frames = (
                chunker.write(data.data.tobytes())
                if isinstance(data, rtc.AudioFrame)
                else chunker.flush()
            )
            for frame in frames:
                await ws.send_bytes(frame.data.tobytes())
                self._pending_usage_audio_duration += frame.duration
            if data is None:
                return
            if isinstance(data, self._FlushSentinel) and self._pending_usage_audio_duration:
                await ws.send_str(_FINALIZE_MESSAGE)
                self._emit_usage_event_if_needed()
                chunker.reset_progressive()
            try:
                data = await asyncio.wait_for(self._input_ch.recv(), timeout=self._idle_timeout)
            except (asyncio.TimeoutError, utils.aio.ChanClosed):
                data = None

    def flush(self) -> None:
        super().flush()
        if (
            self._final_at is not None
            and time.perf_counter() - self._final_at < _RECENT_FINAL_WINDOW
        ):
            self._final_at = None
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                    alternatives=[stt.SpeechData(text="", language=self._opts.language)],
                )
            )

    def _emit_usage_event_if_needed(self) -> None:
        if self._pending_usage_audio_duration <= 0.0:
            return

        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=stt.SpeechEventType.RECOGNITION_USAGE,
                alternatives=[],
                recognition_usage=stt.RecognitionUsage(
                    audio_duration=self._pending_usage_audio_duration
                ),
            )
        )
        self._pending_usage_audio_duration = 0.0

    def push_frame(self, frame: rtc.AudioFrame) -> None:
        """Validate channels before the base stream resamples input audio."""
        if frame.num_channels != 1:
            raise ValueError("RTZR streaming requires mono audio")
        super().push_frame(frame)

    def _parse_words(self, words: list[dict]) -> list[TimedString]:
        """Parse word timing data from RTZR response; word times count from the stream start."""
        return [
            TimedString(
                text=w.get("text", ""),
                start_time=w.get("start_at", 0) / 1000.0 + self.start_time_offset,
                end_time=(w.get("start_at", 0) + w.get("duration", 0)) / 1000.0
                + self.start_time_offset,
            )
            for w in words
        ]

    def _check_error_response(self, data: dict) -> None:
        """Reject server errors without exposing response contents in logs."""
        if "error" in data or data.get("type") == "error":
            raise APIStatusError(message="RTZR server returned an error", status_code=500)

    def _process_transcript_event(
        self,
        data: dict,
        in_speech: bool,
    ) -> tuple[list[stt.SpeechEvent], bool]:
        """Parse RTZR response into SpeechEvents.

        Returns: (events, in_speech)
        """
        start_time = data.get("start_at", 0) / 1000.0
        duration = data.get("duration", 0) / 1000.0

        if "alternatives" not in data or not data["alternatives"]:
            return [], in_speech

        alternative = data["alternatives"][0]
        words = alternative.get("words", [])
        text = alternative.get("text", "")
        is_final = bool(data.get("final", False))

        if not text:
            return [], in_speech

        events: list[stt.SpeechEvent] = []

        if not in_speech:
            in_speech = True
            events.append(stt.SpeechEvent(type=stt.SpeechEventType.START_OF_SPEECH))

        event_type = (
            stt.SpeechEventType.FINAL_TRANSCRIPT
            if is_final
            else stt.SpeechEventType.INTERIM_TRANSCRIPT
        )

        events.append(
            stt.SpeechEvent(
                type=event_type,
                alternatives=[
                    stt.SpeechData(
                        text=text,
                        language=self._opts.language,
                        start_time=start_time + self.start_time_offset,
                        end_time=start_time + duration + self.start_time_offset,
                        words=self._parse_words(words) if words else None,
                        confidence=alternative.get("confidence", 0.0),
                    )
                ],
            )
        )

        if is_final:
            end_alternatives = []
            # Utterance duration includes endpointing silence; word times exclude it.
            if words and words[-1].get("duration", 0) > 0:
                end_time = (
                    words[-1].get("start_at", 0) + words[-1]["duration"]
                ) / 1000.0 + self.start_time_offset
                end_alternatives = [replace(events[-1].alternatives[0], end_time=end_time)]
            events.append(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.END_OF_SPEECH,
                    alternatives=end_alternatives,
                )
            )
            in_speech = False

        return events, in_speech

    async def _recv_loop(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        in_speech = False
        try:
            async for msg in utils.aio.WebSocketMonitor(
                ws, liveness_timeout=self._conn_options.liveness_timeout
            ):
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except json.JSONDecodeError:
                        raise APIConnectionError("Invalid RTZR JSON response") from None
                    if not isinstance(data, dict):
                        raise APIConnectionError("Invalid RTZR response object")
                    self._check_error_response(data)
                    events, in_speech = self._process_transcript_event(data, in_speech)
                    if "alternatives" in data:
                        self._mark_provider_progress()
                    for event in events:
                        if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
                            self._final_at = time.perf_counter()
                        elif event.type == stt.SpeechEventType.INTERIM_TRANSCRIPT:
                            self._final_at = None
                        self._event_ch.send_nowait(event)
                elif msg.type in (
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                    aiohttp.WSMsgType.CLOSED,
                ):
                    break
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    raise APIConnectionError("RTZR WebSocket receive failed")
        except (aiohttp.ClientError, OSError):
            raise APIConnectionError("RTZR WebSocket receive failed") from None
