# Copyright 2026 Nevitech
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

"""Klassifier speech to text.

Batch recognition posts the audio to ``POST /tts/file-transcribe`` (multipart form).
Streaming recognition uses Klassifier's Socket.IO live transcription: ``join.room`` with
the room ``solo_<socket id>``, ``solo.audio.pcm`` with base64 16 kHz mono 16-bit PCM,
``solo.transcript`` with the segments, ``leave.room`` at the end.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import weakref
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlencode

import aiohttp
import socketio  # type: ignore[import-untyped]

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    stt,
    utils,
)
from livekit.agents.language import LanguageCode
from livekit.agents.types import NOT_GIVEN, NotGivenOr, TimedString
from livekit.agents.utils import AudioBuffer, is_given

from .log import logger
from .models import (
    API_KEY_ENV,
    DEFAULT_BASE_URL,
    DEFAULT_STREAM_URL,
    STT_SAMPLE_RATE,
    STTLanguages,
    STTModels,
    is_retryable_status,
)

# ~100 ms of 16 kHz audio per solo.audio.pcm message, as the API documents
_CHUNK_SAMPLES = STT_SAMPLE_RATE // 10
_USAGE_REPORT_INTERVAL = 5.0  # seconds of audio between RECOGNITION_USAGE events


@dataclass
class STTOptions:
    language: LanguageCode
    model: str
    use_vad: bool
    multilingual: bool
    diarization: bool
    num_speakers: int | None
    final_timeout: float


def _resolve_api_key(api_key: NotGivenOr[str]) -> str:
    key = api_key if is_given(api_key) else os.environ.get(API_KEY_ENV)
    if not key:
        raise ValueError(
            "Klassifier API key is required, either as argument or set the "
            f"{API_KEY_ENV} environment variable"
        )
    return key


class STT(stt.STT):
    def __init__(
        self,
        *,
        language: STTLanguages | str = "en",
        model: STTModels | str = "large-v2",
        use_vad: bool = True,
        multilingual: bool = False,
        diarization: bool = False,
        num_speakers: NotGivenOr[int] = NOT_GIVEN,
        final_timeout: float = 3.0,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: str = DEFAULT_BASE_URL,
        stream_url: str = DEFAULT_STREAM_URL,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a new instance of Klassifier STT.

        Args:
            language: Spoken language code, e.g. "en" or "tr".
            model: Model of batch (file) transcription, e.g. "large-v2".
            use_vad: Streaming: let the server skip silence with voice activity detection.
            multilingual: Streaming: detect language changes during the session.
            diarization: Batch: label the speakers of the transcript.
            num_speakers: Batch: number of speakers when diarization is on.
            final_timeout: Streaming: seconds to wait for the last transcript after the
                input ends, before leaving the room.
            api_key: Klassifier API key. Defaults to the KLASSIFIER_API_KEY environment variable.
            base_url: REST base of the Klassifier API.
            stream_url: Socket.IO server of live transcription.
            http_session: aiohttp session to use; the job's shared session by default.
        """
        super().__init__(
            capabilities=stt.STTCapabilities(streaming=True, interim_results=True),
        )
        self._api_key = _resolve_api_key(api_key)
        self._base_url = base_url.rstrip("/")
        self._stream_url = stream_url.rstrip("/")
        self._opts = STTOptions(
            language=LanguageCode(language),
            model=model,
            use_vad=use_vad,
            multilingual=multilingual,
            diarization=diarization,
            num_speakers=num_speakers if is_given(num_speakers) else None,
            final_timeout=final_timeout,
        )
        self._session = http_session
        self._streams: weakref.WeakSet[SpeechStream] = weakref.WeakSet()

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "Klassifier"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    def update_options(
        self,
        *,
        language: NotGivenOr[STTLanguages | str] = NOT_GIVEN,
        model: NotGivenOr[STTModels | str] = NOT_GIVEN,
        use_vad: NotGivenOr[bool] = NOT_GIVEN,
        multilingual: NotGivenOr[bool] = NOT_GIVEN,
    ) -> None:
        """Change the options; open streams rejoin with the new ones."""
        if is_given(language):
            self._opts.language = LanguageCode(language)
        if is_given(model):
            self._opts.model = model
        if is_given(use_vad):
            self._opts.use_vad = use_vad
        if is_given(multilingual):
            self._opts.multilingual = multilingual

        for stream in self._streams:
            stream.update_options(language=language, use_vad=use_vad, multilingual=multilingual)

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        opts = replace(self._opts)
        if is_given(language) and language:
            opts.language = LanguageCode(language)

        wav = rtc.combine_audio_frames(buffer).to_wav_bytes()

        form = aiohttp.FormData()
        form.add_field("audioFile", wav, filename="audio.wav", content_type="audio/wav")
        form.add_field("modelName", opts.model)
        # Klassifier recognition takes the base code ("en"), not a regional one ("en-US")
        form.add_field("language", opts.language.language)
        form.add_field("fileExtension", "audio/wav")
        form.add_field("fileName", "audio.wav")
        form.add_field("diarization", "true" if opts.diarization else "false")
        if opts.diarization and opts.num_speakers:
            form.add_field("numOfSpeakers", str(opts.num_speakers))
        form.add_field("translate", "false")
        for flag in ("sentiment", "emotion", "profanity", "offensive", "topic"):
            form.add_field(flag, "false")

        try:
            async with self._ensure_session().post(
                f"{self._base_url}/tts/file-transcribe",
                data=form,
                headers={"NEV-API-KEY": self._api_key, "Accept": "application/json"},
                timeout=aiohttp.ClientTimeout(total=60, sock_connect=conn_options.timeout),
            ) as resp:
                body = await resp.text()
                if resp.status >= 400:
                    raise APIStatusError(
                        f"Klassifier transcription failed: {body[:200] or resp.reason}",
                        status_code=resp.status,
                        body=body,
                        retryable=is_retryable_status(resp.status),
                    )
        except asyncio.TimeoutError as e:
            raise APITimeoutError() from e
        except aiohttp.ClientResponseError as e:
            raise APIStatusError(
                e.message,
                status_code=e.status,
                body=None,
                retryable=is_retryable_status(e.status),
            ) from e
        except aiohttp.ClientError as e:
            raise APIConnectionError() from e

        return _transcript_to_event(_parse_transcript(body), opts.language)

    def stream(
        self,
        *,
        language: NotGivenOr[STTLanguages | str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        opts = replace(self._opts)
        if is_given(language) and language:
            opts.language = LanguageCode(language)
        stream = SpeechStream(
            stt=self,
            opts=opts,
            conn_options=conn_options,
            api_key=self._api_key,
            stream_url=self._stream_url,
        )
        self._streams.add(stream)
        return stream

    async def aclose(self) -> None:
        for stream in list(self._streams):
            await stream.aclose()
        self._streams.clear()


def _parse_transcript(body: str) -> dict[str, Any]:
    """The file-transcribe answer: JSON (Accept: application/json) or the documented XML."""
    text = body.strip()
    if not text:
        return {}
    if text.startswith("<"):
        root = ET.fromstring(text)
        segments = []
        holder = root.find("segments")
        for seg in holder if holder is not None else []:
            segments.append(
                {
                    "start": seg.findtext("start"),
                    "end": seg.findtext("end"),
                    "speaker": seg.findtext("speaker"),
                    "text": seg.findtext("text") or "",
                }
            )
        return {"language": root.findtext("language"), "segments": segments}
    data = json.loads(text)
    return data if isinstance(data, dict) else {}


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _transcript_to_event(data: dict[str, Any], language: str) -> stt.SpeechEvent:
    segments = [s for s in data.get("segments") or [] if isinstance(s, dict)]
    text = " ".join(str(s.get("text") or "").strip() for s in segments).strip()
    scores = [
        _float(w.get("score"), -1.0)
        for s in segments
        for w in s.get("words") or []
        if isinstance(w, dict)
    ]
    scores = [s for s in scores if s >= 0.0]
    speakers = {s.get("speaker") for s in segments if s.get("speaker")}
    # one timed entry per segment, so diarized results keep who said what
    words = [
        TimedString(
            str(s.get("text") or "").strip(),
            start_time=_float(s.get("start")),
            end_time=_float(s.get("end")),
            speaker_id=str(s["speaker"]) if s.get("speaker") else None,
        )
        for s in segments
        if str(s.get("text") or "").strip()
    ]
    return stt.SpeechEvent(
        type=stt.SpeechEventType.FINAL_TRANSCRIPT,
        request_id=str(data.get("s3_key") or utils.shortuuid()),
        alternatives=[
            stt.SpeechData(
                language=LanguageCode(str(data.get("language") or language)),
                text=text,
                start_time=_float(segments[0].get("start")) if segments else 0.0,
                end_time=_float(segments[-1].get("end")) if segments else 0.0,
                confidence=sum(scores) / len(scores) if scores else 0.0,
                speaker_id=next(iter(speakers)) if len(speakers) == 1 else None,
                words=words or None,
            )
        ],
    )


@dataclass
class _Segment:
    start: float
    end: float
    text: str


class _SegmentTracker:
    """Turns the cumulative solo.transcript segment lists into new final and interim text.

    Every message carries the recent segments again: the completed ones (final) and the
    one still being spoken (completed false). A completed segment is reported once, keyed
    like the server keys it (rounded engine start + text). Without the engine start, the
    segment start keeps two decimals, so a phrase repeated within a second is kept.
    """

    def __init__(self, max_keys: int = 512) -> None:
        self._seen: set[str] = set()
        self._order: deque[str] = deque()
        self._max_keys = max_keys
        self.interim: list[_Segment] = []

    def update(self, segments: list[Any]) -> tuple[list[_Segment], list[_Segment]]:
        finals: list[_Segment] = []
        interim: list[_Segment] = []
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            text = str(seg.get("text") or "").strip()
            item = _Segment(_float(seg.get("start")), _float(seg.get("end")), text)
            if seg.get("completed"):
                if seg.get("raw_start") is not None:
                    key = f"{round(_float(seg.get('raw_start')))}_{text}"
                else:
                    key = f"{_float(seg.get('start')):.2f}_{text}"
                if key in self._seen:
                    continue
                self._remember(key)
                if text:
                    finals.append(item)
            elif text:
                interim.append(item)
        finals.sort(key=lambda s: s.start)
        self.interim = interim
        return finals, interim

    def _remember(self, key: str) -> None:
        self._seen.add(key)
        self._order.append(key)
        while len(self._order) > self._max_keys:
            self._seen.discard(self._order.popleft())


def _status_error(message: str, status_code: int, body: Any) -> APIStatusError:
    return APIStatusError(
        message, status_code=status_code, body=body, retryable=is_retryable_status(status_code)
    )


def _room_error(data: Any) -> Exception:
    """APIStatusError for a refusal with a code (e.g. no credit), else a retryable error."""
    if not isinstance(data, dict):
        return APIConnectionError(f"Klassifier live transcription error: {data}")
    message = str(data.get("message") or data.get("error") or "Klassifier live transcription error")
    code = data.get("code")
    if isinstance(code, int) and not isinstance(code, bool):
        return _status_error(message, code, data)
    if isinstance(code, str) and "CREDIT" in code.upper():
        return _status_error(message, 402, data)
    if isinstance(code, str) and code.upper() == "PERMISSION_DENIED":
        return _status_error(message, 403, data)
    return APIConnectionError(message)


def _connect_error(error: Exception) -> Exception:
    """A refused handshake keeps its HTTP status (401: bad key, final); others are retried."""
    seen: set[int] = set()
    cause: BaseException | None = error
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, aiohttp.WSServerHandshakeError):
            return _status_error(
                f"Klassifier live transcription refused the connection ({cause.status})",
                cause.status,
                cause.message,
            )
        cause = cause.__cause__ or cause.__context__
    return APIConnectionError(f"Klassifier live transcription connect failed: {error}")


def _closed_cleanly(sio: socketio.AsyncClient, reason: Any) -> bool:
    """The server ended the session (Socket.IO disconnect or a normal WebSocket close)."""
    server_disconnect = getattr(getattr(sio, "reason", None), "SERVER_DISCONNECT", None)
    if server_disconnect is not None and reason == server_disconnect:
        return True
    ws = getattr(getattr(sio, "eio", None), "ws", None)
    return getattr(ws, "close_code", None) == aiohttp.WSCloseCode.OK


class SpeechStream(stt.RecognizeStream):
    def __init__(
        self,
        *,
        stt: STT,
        opts: STTOptions,
        conn_options: APIConnectOptions,
        api_key: str,
        stream_url: str,
    ) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=STT_SAMPLE_RATE)
        self._opts = opts
        self._api_key = api_key
        self._stream_url = stream_url
        self._reconnect_event = asyncio.Event()
        self._speaking = False
        self._usage = 0.0

    def update_options(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        use_vad: NotGivenOr[bool] = NOT_GIVEN,
        multilingual: NotGivenOr[bool] = NOT_GIVEN,
    ) -> None:
        if is_given(language):
            self._opts.language = LanguageCode(language)
        if is_given(use_vad):
            self._opts.use_vad = use_vad
        if is_given(multilingual):
            self._opts.multilingual = multilingual
        self._reconnect_event.set()

    async def _run(self) -> None:
        while True:
            self._reconnect_event.clear()
            # each room starts its own timeline: re-anchor the offset on its first frame
            self._input_ch.restart_provider_clock()
            if not await self._run_connection():
                return

    def _offset(self) -> float:
        return self.start_time_offset

    def _speech_data(self, seg: _Segment, language: str) -> stt.SpeechData:
        # live segments carry no word scores, so confidence keeps its default
        offset = self._offset()
        return stt.SpeechData(
            language=LanguageCode(language),
            text=seg.text,
            start_time=seg.start + offset,
            end_time=seg.end + offset,
        )

    def _emit(self, ev_type: stt.SpeechEventType, request_id: str, data: list) -> None:
        self._event_ch.send_nowait(
            stt.SpeechEvent(type=ev_type, request_id=request_id, alternatives=data)
        )

    def _handle_segments(
        self,
        tracker: _SegmentTracker,
        segments: list[Any],
        language: str,
        request_id: str,
    ) -> bool:
        """Emit the new final and interim text; True when a segment was completed."""
        finals, interim = tracker.update(segments)
        if not finals and not interim:
            return False

        self._mark_provider_progress()

        if not self._speaking:
            self._speaking = True
            self._emit(stt.SpeechEventType.START_OF_SPEECH, request_id, [])

        for seg in finals:
            self._emit(
                stt.SpeechEventType.FINAL_TRANSCRIPT,
                request_id,
                [self._speech_data(seg, language)],
            )

        if interim:
            joined = _Segment(
                start=interim[0].start,
                end=interim[-1].end,
                text=" ".join(s.text for s in interim),
            )
            self._emit(
                stt.SpeechEventType.INTERIM_TRANSCRIPT,
                request_id,
                [self._speech_data(joined, language)],
            )
        elif finals:
            self._speaking = False
            self._emit(stt.SpeechEventType.END_OF_SPEECH, request_id, [])
        return bool(finals)

    def _finish_pending(self, tracker: _SegmentTracker, language: str, request_id: str) -> None:
        """The room is left with words still in progress: report them as final."""
        if tracker.interim:
            seg = _Segment(
                start=tracker.interim[0].start,
                end=tracker.interim[-1].end,
                text=" ".join(s.text for s in tracker.interim),
            )
            tracker.interim = []
            self._emit(
                stt.SpeechEventType.FINAL_TRANSCRIPT, request_id, [self._speech_data(seg, language)]
            )
        if self._speaking:
            self._speaking = False
            self._emit(stt.SpeechEventType.END_OF_SPEECH, request_id, [])

    def _report_usage(self, request_id: str) -> None:
        if self._usage <= 0.0:
            return
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=stt.SpeechEventType.RECOGNITION_USAGE,
                request_id=request_id,
                recognition_usage=stt.RecognitionUsage(audio_duration=self._usage),
            )
        )
        self._usage = 0.0

    async def _run_connection(self) -> bool:
        """One Socket.IO session; True when update_options asks for a new one."""
        opts = replace(self._opts)
        loop = asyncio.get_running_loop()
        sio = socketio.AsyncClient(reconnection=False, logger=False, engineio_logger=False)
        ready = asyncio.Event()
        # resolves when the session ends: None for a clean server close, else the error
        ended: asyncio.Future[None] = loop.create_future()
        input_ended = asyncio.Event()
        # a segment was completed after the input ended and no words are pending
        drained = asyncio.Event()
        tracker = _SegmentTracker()
        # closing: we end the session, so losing the room or connection is not a failure
        # accepting: transcripts still count; also while leave.room awaits its acknowledgement
        # deadline: when the final response is due, counted from the last audio sent
        state: dict[str, Any] = {
            "closing": False,
            "accepting": True,
            "room_id": "",
            "deadline": None,
        }

        def end(exc: Exception | None) -> None:
            if ended.done():
                return
            if exc is None:
                ended.set_result(None)
            else:
                ended.set_exception(exc)

        async def on_status(data: Any) -> None:
            status = data.get("status") if isinstance(data, dict) else None
            if status == "ready":
                ready.set()
            elif status == "error":
                end(_room_error(data))
            elif status in ("disconnected", "disconnected_owner") and not state["closing"]:
                if ready.is_set():
                    end(APIConnectionError("Klassifier live transcription room was closed"))

        async def on_room_error(data: Any) -> None:
            end(_room_error(data))

        async def on_transcript(data: Any) -> None:
            # once the room is left, pending words have been reported final: a later
            # transcript of the same words would duplicate them
            if not state["accepting"] or not isinstance(data, dict):
                return
            raw = data.get("originalText")
            try:
                payload = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError:
                # never the payload itself: it holds the user's transcript text
                logger.warning("unparsable Klassifier transcript")
                return
            if not isinstance(payload, dict):
                return
            language = str(payload.get("language") or opts.language)
            completed = self._handle_segments(
                tracker, payload.get("segments") or [], language, state["room_id"]
            )
            if completed and input_ended.is_set() and not tracker.interim:
                drained.set()

        async def on_disconnect(*args: Any) -> None:
            if state["closing"]:
                return
            if _closed_cleanly(sio, args[0] if args else None):
                end(None)
            else:
                end(APIConnectionError("Klassifier live transcription connection lost"))

        sio.on("room.status", on_status)
        sio.on("room.error", on_room_error)
        sio.on("solo.transcript", on_transcript)
        sio.on("disconnect", on_disconnect)

        url = f"{self._stream_url}?{urlencode({'apiKey': self._api_key})}"
        try:
            await asyncio.wait_for(
                self._connect(sio, url), timeout=self._conn_options.timeout + 1.0
            )
        except asyncio.TimeoutError as e:
            state["closing"] = True
            await self._disconnect(sio)
            raise APITimeoutError("Klassifier live transcription connect timed out") from e
        except socketio.exceptions.ConnectionError as e:
            state["closing"] = True
            await self._disconnect(sio)
            raise _connect_error(e) from e

        leaving = False
        try:
            state["room_id"] = room_id = f"solo_{sio.get_sid()}"
            await sio.emit(
                "join.room",
                {
                    "roomId": room_id,
                    "connectionOptions": {
                        # live recognition takes the base code ("en"), not "en-US"
                        "language": opts.language.language,
                        "task": "transcribe",
                        "multilingual": opts.multilingual,
                        "use_vad": opts.use_vad,
                    },
                },
            )

            ready_wait = asyncio.ensure_future(ready.wait())
            setup: set[asyncio.Future[Any]] = {ready_wait, ended}
            try:
                await asyncio.wait(
                    setup,
                    timeout=self._conn_options.timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                ready_wait.cancel()
            if ended.done():
                ended.result()
                raise APIConnectionError("Klassifier live transcription room closed before ready")
            if not ready.is_set():
                raise APITimeoutError("Klassifier live transcription room did not become ready")

            async def receive() -> None:
                # The service has no end-of-input acknowledgement: after the input ends, wait
                # (at most final_timeout) for the words in progress to be completed.
                async def drain() -> None:
                    await input_ended.wait()
                    state["deadline"] = loop.time() + self._conn_options.final_response_timeout
                    try:
                        await asyncio.wait_for(drained.wait(), opts.final_timeout)
                    except asyncio.TimeoutError:
                        pass

                drain_task = asyncio.create_task(drain())
                try:
                    await asyncio.wait({ended, drain_task}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    drain_task.cancel()
                    await asyncio.gather(drain_task, return_exceptions=True)
                if ended.done():
                    ended.result()

            reconnect = await self._run_connection_tasks(
                asyncio.create_task(self._send_audio(sio, room_id, input_ended)),
                asyncio.create_task(receive()),
                reconnect=self._reconnect_event,
                require_completion=False,
            )
            # the final of the words in progress may still arrive, and may add words, while
            # leave.room is acknowledged: only what is pending after that is promoted. The
            # drain already used part of the response budget, so wait for the remainder
            # only: a slow acknowledgement must not delay the final transcript.
            state["closing"] = leaving = True
            deadline = state["deadline"]
            if deadline is None:  # reconnecting: the input goes on
                deadline = loop.time() + self._conn_options.final_response_timeout
            leave_task = asyncio.create_task(self._leave_room(sio, room_id))
            try:
                await asyncio.wait({leave_task}, timeout=max(0.0, deadline - loop.time()))
                state["accepting"] = False
                self._finish_pending(tracker, opts.language, room_id)
                await leave_task
            finally:
                if not leave_task.done():
                    leave_task.cancel()
                    await asyncio.gather(leave_task, return_exceptions=True)
            return reconnect
        finally:
            state["closing"] = True
            state["accepting"] = False
            if not ended.done():
                ended.cancel()
            elif not ended.cancelled():
                ended.exception()  # retrieved: a late failure is not an unhandled error
            if not leaving:
                await self._leave_room(sio, state["room_id"])
            await self._disconnect(sio)

    async def _connect(self, sio: socketio.AsyncClient, url: str) -> None:
        """Connect; fail as soon as the transport drops during the namespace handshake.

        python-socketio otherwise waits the whole wait_timeout for a connect reply that
        can no longer arrive.
        """
        connect = asyncio.ensure_future(
            sio.connect(
                url,
                transports=["websocket"],
                wait_timeout=max(1, int(self._conn_options.timeout)),
            )
        )
        try:
            while not connect.done():
                # the Engine.IO read loop runs while the transport is open
                read_loop = getattr(sio.eio, "read_loop_task", None)
                waits: set[asyncio.Future[Any]] = {connect}
                if read_loop is not None:
                    waits.add(read_loop)
                done, _ = await asyncio.wait(
                    waits,
                    timeout=None if read_loop is not None else 0.05,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if read_loop is not None and read_loop in done and not connect.done():
                    raise socketio.exceptions.ConnectionError(
                        "the connection closed during the Socket.IO handshake"
                    )
            connect.result()
        finally:
            if not connect.done():
                connect.cancel()
                await asyncio.gather(connect, return_exceptions=True)

    async def _send_audio(
        self, sio: socketio.AsyncClient, room_id: str, input_ended: asyncio.Event
    ) -> None:
        bstream = utils.audio.AudioByteStream(
            sample_rate=STT_SAMPLE_RATE, num_channels=1, samples_per_channel=_CHUNK_SAMPLES
        )
        async for data in self._input_ch:
            if isinstance(data, self._FlushSentinel):
                frames = bstream.flush()
            else:
                frames = bstream.push(data.data.tobytes())
            for frame in frames:
                await self._send_frame(sio, frame)
                if self._usage >= _USAGE_REPORT_INTERVAL:
                    self._report_usage(room_id)
        for frame in bstream.flush():
            await self._send_frame(sio, frame)
        self._report_usage(room_id)
        input_ended.set()

    async def _send_frame(self, sio: socketio.AsyncClient, frame: rtc.AudioFrame) -> None:
        # the server cannot parse binary socket.io frames: base64 text only
        payload = base64.b64encode(frame.data.tobytes()).decode("ascii")
        try:
            await sio.emit("solo.audio.pcm", payload)
        except socketio.exceptions.SocketIOError as e:
            raise APIConnectionError("Klassifier live transcription connection lost") from e
        self._usage += frame.duration

    async def _leave_room(self, sio: socketio.AsyncClient, room_id: str) -> None:
        # The acknowledgement of leave.room also confirms that the audio before it arrived.
        timeout = min(2.0, self._conn_options.final_response_timeout)
        try:
            if room_id and sio.connected:
                await sio.call("leave.room", {"roomId": room_id}, timeout=timeout)
        except Exception as e:  # leaving is best effort
            logger.debug("Klassifier leave.room failed", exc_info=e)

    async def _disconnect(self, sio: socketio.AsyncClient) -> None:
        try:
            await asyncio.wait_for(sio.disconnect(), 2.0)
        except Exception as e:
            logger.debug("Klassifier disconnect failed", exc_info=e)
