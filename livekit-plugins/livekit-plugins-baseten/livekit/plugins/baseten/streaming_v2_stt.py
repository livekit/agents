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

"""Baseten Real-time transcription API (v2) support for `STT` (``model="streaming-v2"``).

One wire protocol in front of every model Baseten serves through its STT
server (Whisper, Qwen3-ASR, and later ones), so a deployment's model no
longer decides which plugin code talks to it. The per-model protocols that
came before it (``whisper``, ``qwen3-asr``) are v1.

Protocol: the server speaks first with ``session.created``. The client asks for
its configuration with ``session.update`` and is answered by
``session.updated``, whose ``refusals`` list anything it did not grant. Audio
goes up as ``{"type": "input_audio_buffer.append", "audio": <base64 PCM16 16kHz
mono>}``; ``input_audio_buffer.flush`` ends a turn, and ``close`` asks the
server to deliver what it still owes and close the socket. Every event is
strict: an unknown field ends the session with ``error`` and a 1008 close.

Each turn emits revisable partials (``transcription.delta``, replace-style) and
then one ``transcription.done``, or ``transcription.failed`` if that turn alone
could not be decoded. Who ends a turn is negotiated per session:
``server_vad`` (trailing silence) or ``client_flush`` (only a flush does).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
from dataclasses import dataclass, replace
from typing import Any, Literal

import aiohttp

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    stt as stt_module,
    utils,
)
from livekit.agents.language import LanguageCode
from livekit.agents.telemetry.trace_types import ATTR_LK_ERROR
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import AudioBuffer, is_given

from ._endpoint import resolve_endpoint
from .log import logger

SAMPLE_RATE = 16000
NUM_CHANNELS = 1
_SAMPLES_PER_CHUNK = SAMPLE_RATE // 10  # 100 ms; the server re-frames any size

SegmentationMode = Literal["server_vad", "client_flush"]

# The error codes the server sends before it closes, as the status a retry
# decision is made on: a malformed request fails the same way every time, while
# a full replica or a server fault may not on the next connection.
_ERROR_STATUS = {"invalid_event": 400, "at_capacity": 503, "internal_error": 500}


@dataclass
class _STTOptions:
    segmentation_mode: SegmentationMode
    language: str | None
    enable_partial_transcripts: bool
    partial_transcript_interval_s: float
    vad_threshold: float | None
    vad_min_silence_duration_ms: int | None

    def session_update(self) -> dict[str, Any]:
        # Omitted fields take the deployment's defaults, which differ per model,
        # so only what the caller actually chose is sent. `language` especially:
        # servers older than v0.2.0 have no such field and would close on it.
        session: dict[str, Any] = {
            "input_format": {
                "encoding": "pcm_s16le",
                "sample_rate_hz": SAMPLE_RATE,
                "channels": NUM_CHANNELS,
            },
            "segmentation_mode": self.segmentation_mode,
        }
        if self.enable_partial_transcripts:
            session["partial_interval_s"] = self.partial_transcript_interval_s
        if self.language is not None:
            session["language"] = self.language
        # The server refuses VAD settings under client_flush, where no silence
        # ends a turn, so they are only sent where they do something.
        vad: dict[str, Any] = {}
        if self.vad_threshold is not None:
            vad["threshold"] = self.vad_threshold
        if self.vad_min_silence_duration_ms is not None:
            vad["silence_s"] = self.vad_min_silence_duration_ms / 1000
        if vad and self.segmentation_mode == "server_vad":
            session["vad"] = vad
        return {"type": "session.update", "session": session}


class _StreamingV2Backend:
    """Connection settings for a Baseten v2 STT deployment, owned by `STT`.

    Not an `stt.STT` itself — `STT` selects this when ``model="streaming-v2"`` and
    keeps the public surface.
    """

    def __init__(
        self,
        *,
        model_endpoint: str | None = None,
        model_id: str | None = None,
        chain_id: str | None = None,
        api_key: str | None = None,
        segmentation_mode: SegmentationMode = "server_vad",
        language: str | None = None,
        interim_results: bool = True,
        partial_transcript_interval_s: float = 0.5,
        vad_threshold: float | None = None,
        vad_min_silence_duration_ms: int | None = None,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """
        Args:
            model_endpoint: Full ``wss://`` URL of the deployment. Takes priority
                over ``model_id`` and ``chain_id``; falls back to
                ``BASETEN_MODEL_ENDPOINT``.
            model_id: Baseten truss model ID; builds the endpoint URL for you.
            chain_id: Baseten chain ID; builds the endpoint URL for you.
            api_key: Baseten API key, or ``BASETEN_API_KEY``.
            segmentation_mode: Who ends a turn. ``server_vad`` (the default):
                the server's VAD, on trailing silence. ``client_flush``: only a
                flush does, which `STT` requests from LiveKit's own turn
                handling through ``manual_flush``.
            language: A BCP-47 code (``"en"``, ``"en-US"``) or ``"auto"``.
                ``None`` takes the deployment's default. Needs a server at
                v0.2.0 or newer; older ones close the session on it.
            interim_results: Emit revisable partials during a turn. Partials are
                replace-style: each re-states the whole current hypothesis.
            partial_transcript_interval_s: Cadence of those partials. The
                server raises it to its own floor and says so in a refusal.
            vad_threshold: Server-side VAD speech probability threshold.
                ``None`` takes the deployment's default. ``server_vad`` only.
            vad_min_silence_duration_ms: Silence needed to end a turn. ``None``
                takes the deployment's default. ``server_vad`` only.
            http_session: Optional aiohttp session to reuse.

        Raises:
            ValueError: If no API key or endpoint can be resolved.
        """
        api_key = api_key or os.environ.get("BASETEN_API_KEY")
        if not api_key:
            raise ValueError("Pass `api_key` or set BASETEN_API_KEY.")

        model_endpoint = resolve_endpoint(
            model_endpoint, model_id, chain_id, "BASETEN_MODEL_ENDPOINT"
        )

        self._api_key = api_key
        self._model_endpoint = model_endpoint
        self._session = http_session
        self._opts = _STTOptions(
            segmentation_mode=segmentation_mode,
            language=language,
            enable_partial_transcripts=interim_results,
            partial_transcript_interval_s=partial_transcript_interval_s,
            vad_threshold=vad_threshold,
            vad_min_silence_duration_ms=vad_min_silence_duration_ms,
        )
        self._warn_unused_vad()

    def _warn_unused_vad(self) -> None:
        """Warn about VAD settings that `client_flush` never sends: no silence ends its turns."""
        if self._opts.segmentation_mode != "client_flush":
            return
        for name, value in (
            ("vad_threshold", self._opts.vad_threshold),
            ("vad_min_silence_duration_ms", self._opts.vad_min_silence_duration_ms),
        ):
            if value is not None:
                logger.warning(
                    "option does not apply to client_flush segmentation; ignoring it",
                    extra={"option": name},
                )

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    def update_options(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        vad_threshold: NotGivenOr[float] = NOT_GIVEN,
        vad_min_silence_duration_ms: NotGivenOr[int] = NOT_GIVEN,
        partial_transcript_interval_s: NotGivenOr[float] = NOT_GIVEN,
    ) -> None:
        """Applies to streams opened after this call; the session is per-socket."""
        if is_given(language):
            self._opts.language = language
        if is_given(vad_threshold):
            self._opts.vad_threshold = vad_threshold
        if is_given(vad_min_silence_duration_ms):
            self._opts.vad_min_silence_duration_ms = vad_min_silence_duration_ms
        if is_given(partial_transcript_interval_s):
            self._opts.partial_transcript_interval_s = partial_transcript_interval_s
        if is_given(vad_threshold) or is_given(vad_min_silence_duration_ms):
            self._warn_unused_vad()

    def make_stream(
        self,
        owner: stt_module.STT,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> StreamingV2SpeechStream:
        """Build a recognition stream owned by the public `STT`."""
        opts = replace(self._opts)
        if is_given(language):
            opts.language = language
        return StreamingV2SpeechStream(
            stt=owner, backend=self, opts=opts, conn_options=conn_options
        )

    async def recognize_via_stream(
        self,
        owner: stt_module.STT,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt_module.SpeechEvent:
        """One-shot recognition, run over the same streaming session."""
        # The buffer is queued once, and a stream's own reconnect would resume
        # after the audio its first socket consumed, so it could finish cleanly
        # on nothing. No retries here: STT.recognize() retries with a fresh
        # stream and the whole buffer instead.
        stream = self.make_stream(
            owner, language=language, conn_options=replace(conn_options, max_retry=0)
        )
        stream.push_frame(rtc.combine_audio_frames(buffer))
        stream.end_input()

        texts: list[str] = []
        code = ""
        try:
            async for ev in stream:
                if (
                    ev.type is stt_module.SpeechEventType.FINAL_TRANSCRIPT
                    and ev.alternatives
                    and ev.alternatives[0].text
                ):
                    texts.append(ev.alternatives[0].text)
                    code = ev.alternatives[0].language or code
        finally:
            await stream.aclose()

        # A failed turn would otherwise come back as a successful, shorter (or
        # empty) transcript. As an error, STT.recognize() can retry it.
        if stream._failed_turns:
            raise APIStatusError(
                message=f"Baseten STT could not transcribe {stream._failed_turns} turn(s)",
                status_code=500,
                request_id=None,
                body=None,
            )

        return stt_module.SpeechEvent(
            type=stt_module.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[
                stt_module.SpeechData(language=LanguageCode(code), text=" ".join(texts).strip())
            ],
        )


class StreamingV2SpeechStream(stt_module.SpeechStream):
    """A single recognition session: audio frames in, speech events out."""

    def __init__(
        self,
        *,
        stt: stt_module.STT,
        backend: _StreamingV2Backend,
        opts: _STTOptions,
        conn_options: APIConnectOptions,
    ) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=SAMPLE_RATE)
        self._backend = backend
        self._opts = opts
        self._failed_turns = 0
        # Whether a turn is open on the event channel.
        self._speaking = False

    async def _run(self) -> None:
        try:
            ws = await asyncio.wait_for(
                self._backend._ensure_session().ws_connect(
                    self._backend._model_endpoint,
                    headers={"Authorization": f"Api-Key {self._backend._api_key}"},
                    autoping=False,
                ),
                timeout=self._conn_options.timeout,
            )
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except aiohttp.ClientResponseError as e:
            raise APIStatusError(
                message=e.message, status_code=e.status, request_id=None, body=None
            ) from None
        except Exception as e:
            raise APIConnectionError() from e

        drain_started = asyncio.Event()
        close_sent = asyncio.Event()
        recv_ended = False
        # Under client_flush the server answers each flush with one final. A flush
        # this socket took but did not answer is answered locally when it ends.
        unanswered_flushes = 0

        async def _send() -> None:
            # LiveKit resamples to SAMPLE_RATE for us; the chunker only re-chunks.
            # It belongs to this socket: a partial chunk it holds when the socket
            # drops was read on this socket's clock and is not sent on the next.
            chunker = utils.audio.AudioByteStream(
                sample_rate=SAMPLE_RATE,
                num_channels=NUM_CHANNELS,
                samples_per_channel=_SAMPLES_PER_CHUNK,
            )

            async def send_item(item: bytes | None) -> None:
                if item is None:
                    await ws.send_str(json.dumps({"type": "input_audio_buffer.flush"}))
                    return
                await ws.send_str(
                    json.dumps(
                        {
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(item).decode(),
                        }
                    )
                )

            async def append(frames: list[rtc.AudioFrame]) -> None:
                for frame in frames:
                    await send_item(frame.data.tobytes())

            async def flush() -> None:
                nonlocal unanswered_flushes
                # Counted once this socket takes the flush: the socket can drop while the
                # buffered audio is sent, and the final can arrive during the flush send.
                if self._opts.segmentation_mode == "client_flush":
                    unanswered_flushes += 1
                await append(chunker.flush())
                if self._input_ch.closed and self._input_ch.empty():
                    drain_started.set()
                await send_item(None)

            # `end_input()` pushes a flush sentinel *and then* closes the channel,
            # so this has to remember whether the last thing it did was flush —
            # otherwise the trailing flush below doubles it and the server
            # answers an extra, empty turn.
            flushed = False
            try:
                async for data in self._input_ch:
                    if isinstance(data, self._FlushSentinel):
                        await flush()
                        flushed = True
                    else:
                        await append(chunker.write(data.data.tobytes()))
                        flushed = False
            except asyncio.CancelledError:
                if not recv_ended:
                    raise
                return  # the connection ended; the input left unread stays queued
            if not flushed:
                await flush()
            drain_started.set()
            # The server drains the work it still owes, then closes with 1000;
            # that close is what ends `_recv`.
            await ws.send_str(json.dumps({"type": "close"}))
            close_sent.set()

        async def _recv() -> None:
            nonlocal recv_ended, unanswered_flushes
            try:
                monitor = utils.aio.WebSocketMonitor(
                    ws, liveness_timeout=self._conn_options.liveness_timeout
                )
                while True:
                    msg = await monitor.receive()
                    if msg.type in (
                        aiohttp.WSMsgType.CLOSE,
                        aiohttp.WSMsgType.CLOSED,
                        aiohttp.WSMsgType.CLOSING,
                    ):
                        # The server closes with 1000 only in answer to `close`, after
                        # draining the work it owed. Any other close, even once the
                        # input has ended, may have taken a final with it. The monitor
                        # raises for transport errors and failure close codes.
                        code = msg.data if isinstance(msg.data, int) else ws.close_code
                        if close_sent.is_set() and code == aiohttp.WSCloseCode.OK:
                            return
                        raise APIConnectionError(f"Baseten closed the STT websocket (code {code})")
                    if msg.type is not aiohttp.WSMsgType.TEXT:
                        continue

                    event = json.loads(msg.data)
                    kind = event.get("type")

                    if kind == "error":
                        # Always followed by the server's close. at_capacity is the
                        # one a caller should retry elsewhere, so it keeps a 5xx.
                        code = event.get("code", "")
                        raise APIStatusError(
                            message=f"{code}: {event.get('message', 'unknown STT error')}",
                            status_code=_ERROR_STATUS.get(code, 500),
                            request_id=None,
                            body=None,
                        )

                    if kind == "session.updated":
                        # `granted` is authoritative; each refusal says what was
                        # changed from the request and why. The session goes on.
                        for refusal in event.get("refusals") or []:
                            logger.warning(
                                "Baseten STT did not grant a requested setting",
                                extra={
                                    "option": refusal.get("parameter"),
                                    "lk.pii.requested": refusal.get("requested"),
                                    "lk.pii.granted": refusal.get("granted"),
                                    "lk.pii.reason": refusal.get("reason"),
                                },
                            )
                        continue

                    if kind == "transcription.failed":
                        # One turn could not be decoded; the session goes on, so
                        # answer its flush, close the turn its partials opened and
                        # keep reading.
                        self._failed_turns += 1
                        unanswered_flushes = max(unanswered_flushes - 1, 0)
                        logger.warning(
                            "Baseten could not transcribe the turn",
                            extra={
                                "turn_id": event.get("turn_id"),
                                ATTR_LK_ERROR: event.get("message"),
                            },
                        )
                        self._event_ch.send_nowait(
                            stt_module.SpeechEvent(
                                type=stt_module.SpeechEventType.FINAL_TRANSCRIPT,
                                alternatives=[self._speech_data({}, [], "")],
                            )
                        )
                        if self._speaking:
                            self._event_ch.send_nowait(
                                stt_module.SpeechEvent(
                                    type=stt_module.SpeechEventType.END_OF_SPEECH
                                )
                            )
                            self._speaking = False
                        continue

                    if kind not in ("transcription.delta", "transcription.done"):
                        continue

                    transcript = event.get("transcript") or {}
                    segments = transcript.get("segments") or []
                    # Each segment carries its own leading separator, so joining
                    # with "" is right for every script, spaced or not.
                    text = "".join(s.get("text", "") for s in segments).strip()
                    is_final = kind == "transcription.done"
                    self._mark_provider_progress()
                    if is_final and event.get("ended_by") != "max_turn_length":
                        unanswered_flushes = max(unanswered_flushes - 1, 0)
                    # Leaving out partial_interval_s is how partials are turned off,
                    # but a deployment may send them anyway; interim_results=False
                    # is a promise to the caller, so it is kept here too.
                    if not is_final and not self._opts.enable_partial_transcripts:
                        continue

                    # Only real words open a turn. An empty final (a flush with no
                    # speech behind it) would otherwise emit START/END_OF_SPEECH and,
                    # under turn_detection="stt", commit the user's turn so the agent
                    # answers silence.
                    if not self._speaking and text:
                        self._speaking = True
                        self._event_ch.send_nowait(
                            stt_module.SpeechEvent(type=stt_module.SpeechEventType.START_OF_SPEECH)
                        )

                    # A final is sent even when empty: under client_flush it is how
                    # the framework learns its flush was answered.
                    if text or is_final:
                        self._event_ch.send_nowait(
                            stt_module.SpeechEvent(
                                type=stt_module.SpeechEventType.FINAL_TRANSCRIPT
                                if is_final
                                else stt_module.SpeechEventType.INTERIM_TRANSCRIPT,
                                alternatives=[self._speech_data(transcript, segments, text)],
                            )
                        )

                    # A turn cut at the server's length limit is not the end of
                    # speech: the speaker carries straight on into the next turn.
                    if is_final and self._speaking and event.get("ended_by") != "max_turn_length":
                        self._event_ch.send_nowait(
                            stt_module.SpeechEvent(type=stt_module.SpeechEventType.END_OF_SPEECH)
                        )
                        self._speaking = False
            finally:
                # Stop the blocked sender before queued input can wake it.
                recv_ended = True
                send_task.cancel()

        try:
            await ws.send_str(json.dumps(self._opts.session_update()))
            send_task = asyncio.create_task(_send(), name="streaming-v2-stt-send")
            # Every flush is answered and `close` drains the rest before its 1000
            # close, so that close is required.
            await self._run_connection_tasks(
                send_task,
                asyncio.create_task(_recv(), name="streaming-v2-stt-recv"),
                drain_started=drain_started,
            )
        except (APIConnectionError, APIStatusError, APITimeoutError):
            raise
        except Exception as e:
            raise APIConnectionError() from e
        finally:
            await ws.close()
            # Audio is not replayed, so the next socket cannot answer this socket's
            # flushes or continue its turn.
            for _ in range(unanswered_flushes):
                self._event_ch.send_nowait(
                    stt_module.SpeechEvent(
                        type=stt_module.SpeechEventType.FINAL_TRANSCRIPT,
                        alternatives=[self._speech_data({}, [], "")],
                    )
                )
            if self._speaking:
                self._speaking = False
                self._event_ch.send_nowait(
                    stt_module.SpeechEvent(type=stt_module.SpeechEventType.END_OF_SPEECH)
                )

    def _speech_data(
        self,
        transcript: dict[str, Any],
        segments: list[dict[str, Any]],
        text: str,
    ) -> stt_module.SpeechData:
        # Server times count the audio this socket was sent, from its first frame.
        return stt_module.SpeechData(
            # The language this turn was decoded in; absent when the server
            # cannot say (detection that does not report what it found).
            language=LanguageCode(transcript.get("language") or ""),
            text=text,
            start_time=float(segments[0].get("start", 0.0)) if segments else 0.0,
            end_time=float(segments[-1].get("end", 0.0)) if segments else 0.0,
        )
