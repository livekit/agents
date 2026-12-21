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
import contextlib
import dataclasses
import json
from abc import abstractmethod
from typing import Any

import aiohttp

from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, stt, utils

from .log import logger
from .tts import _status_error
from .version import __version__

USER_AGENT = f"livekit-plugins-plivo/{__version__}"

KEEPALIVE_INTERVAL = 5.0  # the server closes a stream that gets nothing for about 10 s
_KEEPALIVE = json.dumps({"type": "KeepAlive"})
_FINALIZE = json.dumps({"type": "Finalize"})
_CLOSE_STREAM = json.dumps({"type": "CloseStream"})
_RECONNECT = object()  # in the input queue: new options, after the audio already queued


class PlivoConnection(stt.RecognizeStream):
    """The WebSocket connections of a stream: what is sent, how it ends, when it reconnects."""

    _final_alternatives: list[stt.SpeechData]  # the speech's last final, for its end

    def __init__(self, *, stt: stt.STT, conn_options: APIConnectOptions, sample_rate: int) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=sample_rate)
        self._sample_rate = sample_rate
        self._speaking = False
        self._request_id = ""
        self._unreported_audio = 0.0  # seconds sent on the connection and not yet in a usage event
        self._reported_audio = 0.0  # seconds of the connection already in a usage event
        self._final_alternatives = []
        self._reconnect_pending = False  # new options wait for the end of the speech
        self._error: dict[str, Any] | None = None  # the server's `error` event, before it closes
        self._reconnect_event = asyncio.Event()

    @abstractmethod
    async def _connect(self) -> aiohttp.ClientWebSocketResponse: ...

    @abstractmethod
    def _on_event(self, event: dict[str, Any]) -> None: ...

    async def _run(self) -> None:
        reconnect = True
        while reconnect:
            self._reconnect_event.clear()  # the options are read as the connection opens
            reconnect = await self._run_connection()

    async def _run_connection(self) -> bool:
        """Run one connection; return True when new options ask for another."""
        drain_started = asyncio.Event()
        self._error = None
        self._reported_audio = 0.0
        ws = await self._connect()
        self._input_ch.restart_provider_clock()
        reconnect = False

        async def send_task() -> None:
            nonlocal reconnect
            audio = utils.audio.AudioByteStream(
                sample_rate=self._sample_rate,
                num_channels=1,
                samples_per_channel=self._sample_rate // 20,
            )
            # a failed write is not classified here: recv_task reads why the connection closed
            with contextlib.suppress(ConnectionError, aiohttp.ClientError):
                async for data in self._input_ch:
                    if data is _RECONNECT:
                        if not self._reconnect_event.is_set():
                            continue  # this connection already opened with those options
                        reconnect = True
                        break
                    if isinstance(data, rtc.AudioFrame):
                        frames, flush = audio.write(data.data.tobytes()), False
                    else:
                        frames, flush = audio.flush(), True
                    for frame in frames:
                        await ws.send_bytes(frame.data.tobytes())
                        self._unreported_audio += frame.duration
                    if flush:
                        await ws.send_str(_FINALIZE)
                for frame in audio.flush():  # nothing left after end_input, which flushes
                    await ws.send_bytes(frame.data.tobytes())
                    self._unreported_audio += frame.duration
                drain_started.set()
                await ws.send_str(_CLOSE_STREAM)  # the server sends its last text, then closes

        async def keepalive_task() -> None:
            with contextlib.suppress(ConnectionError, aiohttp.ClientError):
                while True:
                    await asyncio.sleep(KEEPALIVE_INTERVAL)
                    if drain_started.is_set():  # no KeepAlive after CloseStream
                        return
                    self._report_usage(self._unreported_audio)  # the Metadata comes at the end
                    await ws.send_str(_KEEPALIVE)

        async def recv_task() -> None:
            monitor = utils.aio.WebSocketMonitor(
                ws, liveness_timeout=self._conn_options.liveness_timeout
            )
            try:
                while True:
                    msg = await monitor.receive()
                    if msg.type in (
                        aiohttp.WSMsgType.CLOSE,
                        aiohttp.WSMsgType.CLOSED,
                        aiohttp.WSMsgType.CLOSING,
                    ):
                        # The received close code survives aiohttp's close-handshake cleanup.
                        close_code = (
                            msg.data if msg.type == aiohttp.WSMsgType.CLOSE else ws.close_code
                        )
                        break
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        continue
                    try:
                        self._on_event(json.loads(msg.data))
                    except Exception as e:
                        # only the type: the message may hold a transcript
                        logger.warning(
                            "failed to process a Plivo STT event",
                            extra={"exception_type": type(e).__name__},
                        )
            except APIConnectionError:
                if self._error is None:
                    raise  # WebSocketCloseError: retryable unless the close code says otherwise
            if self._error is not None:
                raise _status_error(self._error)  # a 4xx is not retried
            if not (drain_started.is_set() and close_code == 1000):
                raise APIConnectionError(f"Plivo connection closed: close code {close_code}")

        try:
            await self._run_connection_tasks(
                asyncio.create_task(send_task()),
                asyncio.create_task(recv_task()),
                background=[asyncio.create_task(keepalive_task())],
                drain_started=drain_started,
            )
            return reconnect
        finally:
            self._set_speaking(False)  # the next connection's SpeechStarted starts a new speech
            # a connection that ended with no Metadata, such as an aclose(): count what was sent
            self._report_usage(self._unreported_audio)
            await ws.close()

    def _report_usage(self, duration: float) -> None:
        self._unreported_audio = 0.0
        self._reported_audio += duration
        if duration:
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.RECOGNITION_USAGE,
                    request_id=self._request_id,
                    recognition_usage=stt.RecognitionUsage(audio_duration=duration),
                )
            )

    def _report_total_usage(self, duration: float | None) -> None:
        """Report the server's total for the connection, less what usage events already counted."""
        if self._unreported_audio or self._reported_audio:  # none if no audio was sent
            self._report_usage(
                max(duration - self._reported_audio, 0.0) if duration else self._unreported_audio
            )

    def _request_reconnect(self) -> None:
        """Reconnect with the new options after the audio already queued, once no one speaks."""
        if self._speaking:  # a reconnect would end the speech, and the user's turn with it
            self._reconnect_pending = True
            return
        self._reconnect_event.set()
        if not self._input_ch.closed:
            self._input_ch.send_nowait(_RECONNECT)  # type: ignore[arg-type]

    def _set_speaking(
        self, speaking: bool, alternatives: list[stt.SpeechData] | None = None
    ) -> None:
        """Emit the start or the end of speech, once each; the end carries the last final."""
        if speaking != self._speaking:
            self._speaking = speaking
            if alternatives is None:  # the speech ends with its last word, not its result's window
                alternatives = [
                    dataclasses.replace(a, end_time=a.words[-1].end_time)
                    if a.words and utils.is_given(a.words[-1].end_time)
                    else a
                    for a in self._final_alternatives
                ]
            event_type = (
                stt.SpeechEventType.START_OF_SPEECH
                if speaking
                else stt.SpeechEventType.END_OF_SPEECH
            )
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=event_type,
                    request_id=self._request_id,
                    # none at a start: the speech's finals come after it
                    alternatives=alternatives,
                )
            )
            if not speaking:
                self._final_alternatives = []
                if self._reconnect_pending:
                    self._reconnect_pending = False
                    self._request_reconnect()
