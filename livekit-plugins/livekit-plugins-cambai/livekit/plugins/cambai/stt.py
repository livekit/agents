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
import dataclasses
import json
import os
import time
import weakref
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import aiohttp
import numpy as np

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    LanguageCode,
    stt,
    utils,
)
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import AudioBuffer, is_given
from livekit.agents.voice.io import TimedString

from .log import logger
from .models import DEFAULT_LANGUAGE, STTMode

STT_BASE_URL = "wss://realtime.camb.ai"
STT_PATH = "/streaming-transcription/listen"
API_KEY_HEADER = "x-api-key"
DEFAULT_STT_SAMPLE_RATE = 16000
# audio is reported as recognition usage in batches of this many seconds
_USAGE_REPORT_INTERVAL = 5.0


@dataclass
class STTOptions:
    language: str
    mode: STTMode | None
    model: str | None
    sample_rate: int
    num_channels: int
    base_url: str


class STT(stt.STT):
    def __init__(
        self,
        *,
        api_key: str | None = None,
        language: str = DEFAULT_LANGUAGE,
        mode: NotGivenOr[STTMode] = NOT_GIVEN,
        model: NotGivenOr[str] = NOT_GIVEN,
        sample_rate: int = DEFAULT_STT_SAMPLE_RATE,
        base_url: str = STT_BASE_URL,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a Camb.ai streaming speech-to-text instance.

        Audio is streamed over one WebSocket per stream to Camb.ai live transcription.
        Interim transcripts are emitted while the user speaks, and a final transcript ends
        each utterance. When the agent decides the user has finished their turn, the stream
        asks the server to finalize the current utterance instead of waiting for the server
        to detect the silence itself.

        Args:
            api_key: Camb.ai API key. Defaults to the ``CAMB_API_KEY`` environment variable.
            language: BCP-47 locale of the speech, for example ``"en-us"`` or ``"ms-my"``.
            mode: ``"fast"`` for the lowest latency or ``"slow"`` for higher accuracy. When
                omitted the server default is used.
            model: Transcription model name. When omitted the server default is used.
            sample_rate: Sample rate in Hz of the audio sent to Camb.ai. Input frames are
                resampled to it.
            base_url: WebSocket origin of the Camb.ai realtime service.
            http_session: Optional aiohttp session to reuse.
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                aligned_transcript="word",
                offline_recognize=False,
                manual_flush=True,
            )
        )

        self._api_key = api_key or os.environ.get("CAMB_API_KEY")
        if not self._api_key:
            raise ValueError(
                "Camb.ai API key must be provided via api_key parameter or "
                "CAMB_API_KEY environment variable"
            )

        self._opts = STTOptions(
            language=language,
            mode=mode if is_given(mode) else None,
            model=model if is_given(model) else None,
            sample_rate=sample_rate,
            num_channels=1,
            base_url=base_url,
        )
        self._session = http_session
        self._streams = weakref.WeakSet[SpeechStream]()

    @property
    def model(self) -> str:
        return self._opts.model or "unknown"

    @property
    def provider(self) -> str:
        return "Camb.ai"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        raise NotImplementedError("Camb.ai STT supports streaming recognition only")

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        opts = dataclasses.replace(self._opts)
        if is_given(language):
            opts.language = language
        stream = SpeechStream(
            stt=self,
            opts=opts,
            conn_options=conn_options,
            api_key=self._api_key,  # type: ignore[arg-type]
            http_session=self._ensure_session(),
        )
        self._streams.add(stream)
        return stream

    def update_options(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        mode: NotGivenOr[STTMode | None] = NOT_GIVEN,
        model: NotGivenOr[str | None] = NOT_GIVEN,
    ) -> None:
        """Update options for new streams and reconnect the open ones with them.

        Pass ``mode=None`` or ``model=None`` to go back to the server default.
        """
        if is_given(language):
            self._opts.language = language
        if is_given(mode):
            self._opts.mode = mode
        if is_given(model):
            self._opts.model = model
        for stream in self._streams:
            stream.update_options(language=language, mode=mode, model=model)

    async def aclose(self) -> None:
        """Close every stream opened by :meth:`stream`.

        The HTTP session is left open: it is either supplied by the caller or owned by the
        job's HTTP context.
        """
        streams = list(self._streams)
        self._streams.clear()
        # one stream failing to close must not leave the others open
        await asyncio.gather(*(stream.aclose() for stream in streams), return_exceptions=True)
        await super().aclose()


def _to_mono(frame: rtc.AudioFrame) -> rtc.AudioFrame:
    """Average the channels of an interleaved PCM16 frame into one."""
    samples = np.frombuffer(frame.data, dtype=np.int16).reshape(-1, frame.num_channels)
    # average in floating point so loud channels do not overflow
    mono = samples.mean(axis=1).astype(np.int16)
    return rtc.AudioFrame(
        data=mono.tobytes(),
        sample_rate=frame.sample_rate,
        num_channels=1,
        samples_per_channel=frame.samples_per_channel,
    )


class SpeechStream(stt.SpeechStream):
    _KEEPALIVE_MSG: str = json.dumps({"type": "KeepAlive"})
    _FINALIZE_MSG: str = json.dumps({"type": "Finalize"})
    _CLOSE_MSG: str = json.dumps({"type": "CloseStream"})

    def __init__(
        self,
        *,
        stt: STT,
        opts: STTOptions,
        conn_options: APIConnectOptions,
        api_key: str,
        http_session: aiohttp.ClientSession,
    ) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=opts.sample_rate)
        self._opts = opts
        self._api_key = api_key
        self._session = http_session
        self._reconnect_event = asyncio.Event()
        self._request_id = ""
        self._speaking = False
        # text of the latest interim result that no final has replaced yet
        self._pending_interim = ""
        self._unreported_audio = 0.0

    def update_options(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        mode: NotGivenOr[STTMode | None] = NOT_GIVEN,
        model: NotGivenOr[str | None] = NOT_GIVEN,
    ) -> None:
        if is_given(language):
            self._opts.language = language
        if is_given(mode):
            self._opts.mode = mode
        if is_given(model):
            self._opts.model = model
        self._reconnect_event.set()

    def push_frame(self, frame: rtc.AudioFrame) -> None:
        """Push audio, mixing multichannel input down to the mono audio Camb.ai receives."""
        if frame.num_channels > 1:
            frame = _to_mono(frame)
        super().push_frame(frame)

    async def _run(self) -> None:
        drain_started = asyncio.Event()

        async def keepalive_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            # keeps the session open while no audio is flowing
            try:
                while True:
                    await asyncio.sleep(5)
                    await ws.send_str(SpeechStream._KEEPALIVE_MSG)
            except (aiohttp.ClientError, ConnectionError) as e:
                if drain_started.is_set() or self._session.closed:
                    return
                raise APIConnectionError("Camb.ai STT connection closed unexpectedly") from e

        @utils.log_exceptions(logger=logger)
        async def send_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            # forward audio in 50 ms chunks
            audio_bstream = utils.audio.AudioByteStream(
                sample_rate=self._opts.sample_rate,
                num_channels=self._opts.num_channels,
                samples_per_channel=self._opts.sample_rate // 20,
            )
            try:
                async for data in self._input_ch:
                    frames: list[rtc.AudioFrame] = []
                    flushed = False
                    if isinstance(data, rtc.AudioFrame):
                        frames.extend(audio_bstream.write(data.data.tobytes()))
                    elif isinstance(data, self._FlushSentinel):
                        frames.extend(audio_bstream.flush())
                        flushed = True

                    for frame in frames:
                        await ws.send_bytes(frame.data.tobytes())
                        self._add_audio_usage(frame.duration)

                    if flushed:
                        self._report_audio_usage()
                        # finalize the current utterance and keep the session open
                        await ws.send_str(SpeechStream._FINALIZE_MSG)

                drain_started.set()
                # the server sends any pending transcript, then closes the socket
                await ws.send_str(SpeechStream._CLOSE_MSG)
            except (aiohttp.ClientError, ConnectionError) as e:
                raise APIConnectionError("Camb.ai STT connection closed unexpectedly") from e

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
                    logger.warning(
                        "unexpected Camb.ai STT message type", extra={"type": msg.type.name}
                    )
                    continue

                try:
                    data = json.loads(msg.data)
                except json.JSONDecodeError:
                    logger.warning("failed to parse Camb.ai STT message")
                    continue
                self._process_stream_event(data)

        ws: aiohttp.ClientWebSocketResponse | None = None
        while True:
            try:
                ws = await self._connect_ws()
                drain_started.clear()
                self._input_ch.restart_provider_clock()
                self._pending_interim = ""
                reconnect = await self._run_connection_tasks(
                    asyncio.create_task(send_task(ws)),
                    asyncio.create_task(recv_task(ws)),
                    reconnect=self._reconnect_event,
                    background=[asyncio.create_task(keepalive_task(ws))],
                    drain_started=drain_started,
                )
                if not reconnect:
                    break
                self._reconnect_event.clear()
            finally:
                self._report_audio_usage()
                if ws is not None:
                    await ws.close()

    def _connect_url(self) -> str:
        params: dict[str, Any] = {
            "language": self._opts.language,
            "encoding": "linear16",
            "sample_rate": self._opts.sample_rate,
            "channels": self._opts.num_channels,
        }
        if self._opts.mode:
            params["mode"] = self._opts.mode
        if self._opts.model:
            params["model"] = self._opts.model
        return f"{self._opts.base_url.rstrip('/')}{STT_PATH}?{urlencode(params)}"

    async def _connect_ws(self) -> aiohttp.ClientWebSocketResponse:
        t0 = time.perf_counter()
        try:
            ws = await asyncio.wait_for(
                self._session.ws_connect(
                    self._connect_url(),
                    headers={API_KEY_HEADER: self._api_key},
                    # WebSocketMonitor sends the pings and detects a silently dropped socket
                    autoping=False,
                ),
                self._conn_options.timeout,
            )
        except asyncio.TimeoutError:
            raise APIConnectionError("failed to connect to Camb.ai STT") from None
        except aiohttp.ClientResponseError as e:
            # the request info on this error holds the API key header, so it is not chained
            raise APIStatusError(
                message=e.message, status_code=e.status, request_id=None, body=None
            ) from None
        except Exception as e:
            raise APIConnectionError(
                f"failed to connect to Camb.ai STT ({type(e).__name__})"
            ) from None

        self._report_connection_acquired(time.perf_counter() - t0, False)
        return ws

    def _add_audio_usage(self, duration: float) -> None:
        self._unreported_audio += duration
        if self._unreported_audio >= _USAGE_REPORT_INTERVAL:
            self._report_audio_usage()

    def _report_audio_usage(self) -> None:
        if self._unreported_audio <= 0:
            return
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=stt.SpeechEventType.RECOGNITION_USAGE,
                request_id=self._request_id,
                alternatives=[],
                recognition_usage=stt.RecognitionUsage(audio_duration=self._unreported_audio),
            )
        )
        self._unreported_audio = 0.0

    def _start_speech(self) -> None:
        if self._speaking:
            return
        self._speaking = True
        self._event_ch.send_nowait(stt.SpeechEvent(type=stt.SpeechEventType.START_OF_SPEECH))

    def _end_speech(self) -> None:
        if not self._speaking:
            return
        self._speaking = False
        self._event_ch.send_nowait(stt.SpeechEvent(type=stt.SpeechEventType.END_OF_SPEECH))

    def _process_stream_event(self, data: dict[str, Any]) -> None:
        kind = data.get("type")
        if kind == "Results":
            self._mark_provider_progress()
            self._process_results(data)
        elif kind == "SpeechStarted":
            self._mark_provider_progress()
            self._start_speech()
        elif kind == "UtteranceEnd":
            self._mark_provider_progress()
            # A final may still follow for text the server has not finalized yet; that
            # final then ends the speech instead.
            if not self._pending_interim:
                self._end_speech()
        elif kind == "Ready":
            pass
        elif kind == "Error":
            # The server ends the session after an error, sometimes with a normal close code,
            # and its errors (such as a rejected key or an unsupported language) recur on
            # every new session. Retrying would reconnect without end, since each session's
            # transcripts reset the retry count, so the error is final.
            description = data.get("description") or "unknown error"
            raise APIError(f"Camb.ai STT error: {description}", body=data, retryable=False)
        else:
            logger.debug("ignoring Camb.ai STT message", extra={"type": kind})

    def _process_results(self, data: dict[str, Any]) -> None:
        metadata = data.get("metadata") or {}
        self._request_id = metadata.get("request_id") or self._request_id
        is_final = bool(data.get("is_final"))
        speech_final = bool(data.get("speech_final"))

        channel = data.get("channel")
        alternatives = channel.get("alternatives") if isinstance(channel, dict) else None
        alt = alternatives[0] if alternatives else {}
        text = (alt.get("transcript") or "").strip()

        if text and not is_final and text == self._pending_interim:
            # the server can repeat an unchanged interim result
            return
        if text:
            self._start_speech()
            speech = self._speech_data(data, alt, text)
            if is_final:
                self._pending_interim = ""
                event_type = stt.SpeechEventType.FINAL_TRANSCRIPT
            else:
                self._pending_interim = text
                event_type = stt.SpeechEventType.INTERIM_TRANSCRIPT
            self._event_ch.send_nowait(
                stt.SpeechEvent(type=event_type, request_id=self._request_id, alternatives=[speech])
            )
        elif is_final:
            # an empty final closes an utterance that had no recognizable words
            self._pending_interim = ""

        if is_final and (speech_final or not text):
            self._end_speech()

    def _speech_data(self, data: dict[str, Any], alt: dict[str, Any], text: str) -> stt.SpeechData:
        offset = self.start_time_offset
        words = [w for w in alt.get("words") or [] if isinstance(w, dict)]
        if words:
            start = float(words[0].get("start", 0.0))
            end = float(words[-1].get("end", 0.0))
        else:
            start = float(data.get("start") or 0.0)
            end = start + float(data.get("duration") or 0.0)
        confidence = alt.get("confidence")
        return stt.SpeechData(
            language=LanguageCode(self._opts.language),
            text=text,
            start_time=start + offset,
            end_time=end + offset,
            confidence=float(confidence) if confidence is not None else 0.0,
            words=[
                TimedString(
                    text=str(w.get("word", "")),
                    start_time=float(w.get("start", 0.0)) + offset,
                    end_time=float(w.get("end", 0.0)) + offset,
                    confidence=w.get("confidence", NOT_GIVEN),
                    start_time_offset=offset,
                )
                for w in words
            ]
            or None,
        )
