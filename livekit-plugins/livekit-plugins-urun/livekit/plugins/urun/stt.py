# Copyright 2026 Urun Platform, Inc.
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

"""Streaming speech-to-text on uRun's realtime transcription session.

The session speaks the OpenAI Realtime transcription events over one WebSocket:

- the model is bound on the connect URL (``?intent=transcription&model=...``), so the
  ``session.update`` names no model and turns server-side turn detection off;
- audio sent before ``session.updated`` would configure a plain realtime session, so the
  stream holds input until the update is acknowledged;
- the server transcribes a turn when the client commits it. The stream commits on every
  ``flush()`` that follows audio, and at the end of input; empty turns are never committed.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote_plus, urlparse, urlunparse

import aiohttp
from yarl import URL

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

from .log import logger
from .models import DEFAULT_BASE_URL, STTModels

SAMPLE_RATE = 24000
"""Input format of the transcription session: 24 kHz mono PCM16."""

NUM_CHANNELS = 1

DEFAULT_STT_MODEL: STTModels = "nemotron-3.5-asr:fp16"

_RETRYABLE_ERROR_CODES = frozenset({"queue_timeout"})
"""Error codes after which a new session can still succeed."""


def _transcription_url(base_url: str, model: str) -> str:
    """Derive the transcription WebSocket URL from an HTTP ``/v1`` root.

    ``https://host/v1`` dials ``wss://host/v1/realtime`` and ``http`` dials ``ws``. The model
    is URL-encoded because the session is bound to it at upgrade time.
    """
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"base_url must be an absolute http(s) URL, got {base_url!r}")
    scheme = "wss" if parsed.scheme == "https" else "ws"
    path = parsed.path.rstrip("/") + "/realtime"
    query = f"intent=transcription&model={quote_plus(model)}"
    return urlunparse((scheme, parsed.netloc, path, "", query, ""))


def _session_update(language: str) -> dict[str, Any]:
    return {
        "type": "session.update",
        "session": {
            "type": "transcription",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
                    "transcription": {"language": language},
                    # the AgentSession's VAD or turn detector decides when a turn ends
                    "turn_detection": None,
                }
            },
        },
    }


def _error_body(event: dict[str, Any]) -> dict[str, Any]:
    """The error object of an ``error`` event, nested or at the top level."""
    nested = event.get("error")
    return nested if isinstance(nested, dict) else event


@dataclass
class _STTOptions:
    model: str
    api_key: str
    base_url: str
    language: str


class STT(stt.STT):
    def __init__(
        self,
        *,
        model: STTModels | str = DEFAULT_STT_MODEL,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        language: str = "en",
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a streaming uRun STT.

        Args:
            model: The uRun transcription model.
            api_key: A uRun API key. Defaults to the ``URUN_API_KEY`` environment variable.
            base_url: The HTTP API root ending in ``/v1``. The WebSocket URL is derived
                from it.
            language: The language of the speech, sent with the session configuration.
            http_session: The aiohttp session to connect with. Defaults to the job's
                shared session.
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                manual_flush=True,
                offline_recognize=False,
            )
        )
        if not model.strip():
            raise ValueError("model must not be empty")
        api_key = api_key or os.environ.get("URUN_API_KEY")
        if not api_key:
            raise ValueError(
                "api_key must be set explicitly or through the URUN_API_KEY environment variable"
            )
        # a malformed base_url fails here rather than on the first stream
        _transcription_url(base_url, model)
        self._opts = _STTOptions(model=model, api_key=api_key, base_url=base_url, language=language)
        self._session = http_session

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "urun"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._session = utils.http_context.http_session()
        return self._session

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        raise NotImplementedError("uRun STT only supports streaming; use stream()")

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        return SpeechStream(
            stt=self,
            conn_options=conn_options,
            language=language if is_given(language) else self._opts.language,
        )


class SpeechStream(stt.SpeechStream):
    def __init__(self, *, stt: STT, conn_options: APIConnectOptions, language: str) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=SAMPLE_RATE)
        self._stt: STT = stt
        self._language = language

    async def _connect(self) -> aiohttp.ClientWebSocketResponse:
        opts = self._stt._opts
        url = URL(_transcription_url(opts.base_url, opts.model), encoded=True)
        try:
            return await asyncio.wait_for(
                self._stt._ensure_session().ws_connect(
                    url,
                    headers={"Authorization": f"Bearer {opts.api_key}"},
                    autoping=False,
                ),
                self._conn_options.timeout,
            )
        except aiohttp.WSServerHandshakeError as e:
            raise APIStatusError(
                "uRun refused the transcription session", status_code=e.status
            ) from None
        except (aiohttp.ClientError, OSError) as e:
            raise APIConnectionError("failed to connect to uRun") from e

    @utils.log_exceptions(logger=logger)
    async def _run(self) -> None:
        configured = asyncio.Event()
        drain_started = asyncio.Event()
        completed = asyncio.Event()
        commits = 0
        finals = 0

        def check_completed() -> None:
            if drain_started.is_set() and finals >= commits:
                completed.set()

        async def send_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            nonlocal commits
            # input stays in the channel until the session is configured
            await asyncio.wait_for(configured.wait(), self._conn_options.timeout)
            bstream = utils.audio.AudioByteStream(
                sample_rate=SAMPLE_RATE,
                num_channels=NUM_CHANNELS,
                samples_per_channel=SAMPLE_RATE // 20,
            )
            turn_open = False

            async def commit() -> None:
                nonlocal commits, turn_open
                for frame in bstream.flush():
                    await send_audio(frame)
                if turn_open:
                    turn_open = False
                    commits += 1
                    await ws.send_str(json.dumps({"type": "input_audio_buffer.commit"}))

            async def send_audio(frame: rtc.AudioFrame) -> None:
                nonlocal turn_open
                turn_open = True
                await ws.send_str(
                    json.dumps(
                        {
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(frame.data.tobytes()).decode("utf-8"),
                        }
                    )
                )

            async for data in self._input_ch:
                if isinstance(data, rtc.AudioFrame):
                    for frame in bstream.write(data.data.tobytes()):
                        await send_audio(frame)
                elif isinstance(data, self._FlushSentinel):
                    await commit()
            drain_started.set()
            await commit()
            check_completed()
            await completed.wait()

        async def recv_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            nonlocal finals
            monitor = utils.aio.WebSocketMonitor(
                ws, liveness_timeout=self._conn_options.liveness_timeout
            )
            interim: dict[str, str] = {}
            while True:
                msg = await monitor.receive()
                if msg.type in (
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    raise APIConnectionError(
                        f"uRun closed the transcription session (code={ws.close_code})"
                    )
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                try:
                    event = json.loads(msg.data)
                except json.JSONDecodeError:
                    logger.warning("ignored a malformed uRun transcription message")
                    continue
                if not isinstance(event, dict):
                    continue
                kind = event.get("type")
                if kind == "session.created":
                    await ws.send_str(json.dumps(_session_update(self._language)))
                elif kind == "session.updated":
                    configured.set()
                elif kind == "conversation.item.input_audio_transcription.delta":
                    self._mark_provider_progress()
                    item_id = str(event.get("item_id") or "")
                    delta = event.get("delta")
                    if isinstance(delta, str) and delta:
                        text = interim.get(item_id, "") + delta
                        interim[item_id] = text
                        self._send_transcript(stt.SpeechEventType.INTERIM_TRANSCRIPT, item_id, text)
                elif kind == "conversation.item.input_audio_transcription.completed":
                    self._mark_provider_progress()
                    item_id = str(event.get("item_id") or "")
                    transcript = event.get("transcript")
                    if not isinstance(transcript, str):
                        raise APIError(
                            "uRun sent a completed transcription without a transcript",
                            body=event,
                            retryable=False,
                        )
                    interim.pop(item_id, None)
                    finals += 1
                    if transcript:
                        self._send_transcript(
                            stt.SpeechEventType.FINAL_TRANSCRIPT, item_id, transcript
                        )
                    check_completed()
                elif kind == "conversation.item.input_audio_transcription.failed":
                    # the committed turn has no transcript; a new session serves the next one
                    error = _error_body(event)
                    raise APIError(
                        f"uRun transcription failed: {error.get('message', 'unknown error')}",
                        body=event,
                        retryable=True,
                    )
                elif kind == "error":
                    error = _error_body(event)
                    raise APIError(
                        f"uRun transcription session error: {error.get('message', 'unknown')}",
                        body=event,
                        retryable=error.get("code") in _RETRYABLE_ERROR_CODES,
                    )

        acquire_started = time.perf_counter()
        ws = await self._connect()
        try:
            self._report_connection_acquired(time.perf_counter() - acquire_started, False)
            await self._run_connection_tasks(
                asyncio.create_task(send_task(ws)),
                asyncio.create_task(recv_task(ws)),
                sender_waits_for_completion=True,
                drain_started=drain_started,
            )
        finally:
            await ws.close()

    def _send_transcript(self, event_type: stt.SpeechEventType, item_id: str, text: str) -> None:
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=event_type,
                request_id=item_id,
                alternatives=[stt.SpeechData(language=LanguageCode(self._language), text=text)],
            )
        )
