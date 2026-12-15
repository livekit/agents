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
import bisect
import json
import math
import os
from dataclasses import dataclass

import aiohttp
import numpy as np
import numpy.typing as npt

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    NotGivenOr,
    utils,
)
from livekit.agents.stt import (
    STT,
    RecognizeStream,
    SpeechData,
    SpeechEvent,
    SpeechEventType,
    STTCapabilities,
)
from livekit.agents.utils import AudioBuffer, aio

from .log import logger

LIVE_URL = "https://api.pyannote.ai/v1/live"
SAMPLE_RATE = 16_000
CHUNK_SAMPLES = 1_600  # Live-1 expects 100 ms chunks of 16 kHz mono float32
KEEP_AUDIO_SECONDS = 120.0  # audio kept to cut speaker turns from


@dataclass
class _Turn:
    speaker: str
    start: float  # seconds on the Live-1 session's clock (0 = first audio of the connection)
    end: float
    continued: bool = False  # starts where a long turn was split (it continues earlier speech)
    split: bool = False  # ends where a long turn was split (the same speech goes on)


@dataclass
class _Segment:
    """One stretch of speech as Live-1 reported it, on the session's clock."""

    speaker: str
    start: float
    end: float | None = None  # None while the speaker is still talking


class DiarizationAdapter(STT):
    def __init__(
        self,
        *,
        stt: STT,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: str = LIVE_URL,
        merge_gap: float = 0.6,
        min_turn: float = 0.3,
        max_turn: float = 15.0,
        pad: float = 0.25,
        max_concurrent: int = 2,
        heartbeat_interval: int = 500,
        keepalive_interval: float = 1.0,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Speaker diarization with pyannoteAI Live-1, for any STT.

        Each audio stream is sent to a Live-1 session, which reports when each speaker starts
        and stops. When a speaker's turn ends, that stretch of audio is transcribed by the
        wrapped STT, and the transcript is emitted as a final transcript whose
        ``SpeechData.speaker_id`` is the Live-1 speaker label. The adapter reports
        ``capabilities.diarization = True``, so it can be wrapped in
        ``stt.MultiSpeakerAdapter`` for primary speaker detection.

        The wrapped STT doesn't need diarization of its own, since it only ever receives one
        speaker's turn. Batch STTs get one ``recognize()`` call per turn; streaming-only STTs get
        one short stream per turn.

        Args:
            stt: The STT that transcribes each speaker turn.
            api_key: pyannoteAI API key. Defaults to the ``PYANNOTE_API_KEY`` environment
                variable.
            base_url: Live-1 stream creation endpoint.
            merge_gap: When a speaker resumes less than this many seconds after their turn
                ended, the turn continues, so a sentence with a short pause is transcribed in
                one piece. Adds up to this much latency per turn.
            min_turn: Turns shorter than this (seconds) are not transcribed.
            max_turn: Long turns are committed in pieces of about this length (seconds),
                cut without padding so no words are transcribed twice.
            pad: Seconds of audio added where a speaker starts and stops, so words at the
                edges aren't clipped. Other speakers' audio in it is silenced; a turn waits
                at least this long after it ends, for Live-1 to report who spoke there.
            max_concurrent: How many turns are transcribed at once. Keeps streaming STTs
                under a provider's limit on concurrent connections.
            heartbeat_interval: How often (milliseconds) Live-1 confirms its progress, from 200
                to 60000. Ended and long turns are committed on heartbeats.
            keepalive_interval: Live-1 closes a stream after 5 seconds without audio. When no
                audio arrives for this many seconds (for example, a muted track), the stream
                sends 100 ms of silence to keep the session and its speaker labels alive.
            http_session: Optional aiohttp session to use for requests.

        Raises:
            ValueError: If no pyannoteAI API key is set.
        """
        super().__init__(
            capabilities=STTCapabilities(
                streaming=True, interim_results=False, diarization=True, offline_recognize=False
            )
        )
        pyannote_api_key = (
            api_key if utils.is_given(api_key) else os.environ.get("PYANNOTE_API_KEY")
        )
        if not pyannote_api_key:
            raise ValueError("pyannoteAI API key is required: pass api_key or set PYANNOTE_API_KEY")
        self._api_key = pyannote_api_key
        self._wrapped = stt
        self._base_url = base_url
        self._merge_gap = merge_gap
        self._min_turn = min_turn
        self._max_turn = max_turn
        self._pad = pad
        self._limit = asyncio.Semaphore(max(1, max_concurrent))
        self._heartbeat_interval = heartbeat_interval
        self._keepalive_interval = keepalive_interval
        self._session = http_session

    @property
    def wrapped_stt(self) -> STT:
        return self._wrapped

    @property
    def model(self) -> str:
        return f"live-1+{self._wrapped.model}"

    @property
    def provider(self) -> str:
        return "pyannoteAI"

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
    ) -> SpeechEvent:
        raise NotImplementedError("DiarizationAdapter only supports streaming, use stream()")

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> DiarizationStream:
        return DiarizationStream(stt=self, language=language, conn_options=conn_options)

    def prewarm(self) -> None:
        self._wrapped.prewarm()

    async def aclose(self) -> None:
        await self._wrapped.aclose()


class DiarizationStream(RecognizeStream):
    def __init__(
        self,
        *,
        stt: DiarizationAdapter,
        language: NotGivenOr[str],
        conn_options: APIConnectOptions,
    ) -> None:
        """A diarized recognition stream for one audio track. Created by
        ``DiarizationAdapter.stream()``."""
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=SAMPLE_RATE)
        self._adapter = stt
        self._language = language
        self._audio: npt.NDArray[np.int16] = np.zeros(0, dtype=np.int16)
        self._audio_start = 0  # stream-clock sample index of self._audio[0]
        self._sent = 0  # samples sent to Live-1, across connections
        self._session_start = 0  # value of self._sent when the current Live-1 connection began
        self._open: dict[str, float] = {}  # speaker -> start of their current turn
        self._continued: set[str] = set()  # speakers whose open turn was committed in pieces
        self._ended: dict[str, _Turn] = {}  # ended turns, held merge_gap for the speaker to resume
        self._segments: list[_Segment] = []  # who spoke when, to keep other voices out of a cut
        self._turns: asyncio.Queue[_Turn | None] = asyncio.Queue()
        # keepalive silence sent to Live-1, which isn't in the input audio: where it starts (in
        # samples sent, across connections), how long it is, and the total up to and including it
        self._synthetic_at: list[int] = []
        self._synthetic: list[tuple[int, int]] = []  # (length, running total)

    async def _run(self) -> None:
        session = self._adapter._ensure_session()
        try:
            async with session.post(
                self._adapter._base_url,
                headers={"Authorization": f"Bearer {self._adapter._api_key}"},
                json={
                    "heartbeat": {"enabled": True, "interval": self._adapter._heartbeat_interval}
                },
                timeout=aiohttp.ClientTimeout(total=self._conn_options.timeout),
            ) as resp:
                if resp.status >= 400:
                    raise APIStatusError(
                        "pyannoteAI could not create a Live-1 stream",
                        status_code=resp.status,
                        body=await resp.text(),
                    )
                ws_url: str = (await resp.json())["url"]  # single-use, carries no credentials
        except aiohttp.ClientError as e:
            # a response error keeps the request headers (the API key): don't chain it
            raise APIConnectionError("could not reach pyannoteAI") from (
                None if _has_headers(e) else e
            )

        try:
            async with session.ws_connect(ws_url) as ws:
                # a new connection (first attempt or a retry): Live-1 counts from 0 again
                self._session_start = self._sent
                self._open.clear()
                self._continued.clear()
                self._ended.clear()
                self._segments.clear()
                self._turns = asyncio.Queue()
                receive = asyncio.create_task(
                    self._receive_events(ws), name="pyannoteai.receive_events"
                )
                tasks = [
                    asyncio.create_task(
                        self._send_audio_then_drain(ws, receive), name="pyannoteai.send_audio"
                    ),
                    receive,
                    asyncio.create_task(
                        self._transcribe_turns(), name="pyannoteai.transcribe_turns"
                    ),
                ]
                try:
                    await asyncio.gather(*tasks)
                finally:
                    await utils.aio.cancel_and_wait(*tasks)
        except aiohttp.ClientError as e:
            raise APIConnectionError("pyannoteAI Live-1 connection failed") from e

    async def _send_audio_then_drain(
        self, ws: aiohttp.ClientWebSocketResponse, receive: asyncio.Task[None]
    ) -> None:
        await self._send_audio(ws)
        # Live-1 sends its last events and closes the socket after end_of_stream. Don't wait
        # for that longer than final_response_timeout: close it ourselves, which ends
        # _receive_events, and the turns it still holds are committed.
        try:
            await asyncio.wait_for(
                asyncio.shield(receive), timeout=self._conn_options.final_response_timeout
            )
        except asyncio.TimeoutError:
            logger.warning("pyannoteAI Live-1 didn't close the stream after its end, closing it")
            await ws.close()

    async def _send_audio(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        pending: npt.NDArray[np.int16] = np.zeros(0, dtype=np.int16)
        while True:
            try:
                item = await asyncio.wait_for(
                    self._input_ch.recv(), timeout=self._adapter._keepalive_interval
                )
            except asyncio.TimeoutError:
                # no audio (e.g. a muted track): send silence so Live-1 keeps the session open,
                # topping up any partial chunk so it isn't held back
                silence = CHUNK_SAMPLES - len(pending)
                await self._send_chunk(ws, np.pad(pending, (0, silence)), synthetic=silence)
                pending = pending[:0]
                continue
            except aio.ChanClosed:
                break
            if isinstance(item, self._FlushSentinel):
                continue  # Live-1 decides where turns end
            samples = np.frombuffer(item.data, dtype=np.int16)
            if item.num_channels > 1:
                samples = samples.reshape(-1, item.num_channels).mean(axis=1).astype(np.int16)
            pending = np.concatenate([pending, samples])

            while len(pending) >= CHUNK_SAMPLES:
                await self._send_chunk(ws, pending[:CHUNK_SAMPLES])
                pending = pending[CHUNK_SAMPLES:]

        if len(pending):  # pad the last partial chunk to 100 ms
            silence = CHUNK_SAMPLES - len(pending)
            await self._send_chunk(ws, np.pad(pending, (0, silence)), synthetic=silence)
        await ws.send_str(json.dumps({"type": "end_of_stream"}))

    async def _send_chunk(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        chunk: npt.NDArray[np.int16],
        *,
        synthetic: int = 0,
    ) -> None:
        """Send one chunk to Live-1 and keep it to cut turns from. `synthetic` is how many of its
        last samples are silence the plugin added, which isn't in the input audio."""
        # stored before the write so a turn Live-1 reports right away can be cut from it
        self._audio = np.concatenate([self._audio, chunk])
        try:
            await ws.send_bytes((chunk.astype(np.float32) / 32768.0).astype("<f4").tobytes())
        except BaseException:
            # not sent: a retry's Live-1 clock starts at the next chunk, so drop this one too,
            # or every cut after the retry would be shifted by it
            self._audio = self._audio[: len(self._audio) - len(chunk)]
            raise
        if synthetic:
            total = (self._synthetic[-1][1] if self._synthetic else 0) + synthetic
            self._synthetic_at.append(self._sent + len(chunk) - synthetic)
            self._synthetic.append((synthetic, total))
        self._sent += len(chunk)
        overflow = len(self._audio) - int(KEEP_AUDIO_SECONDS * SAMPLE_RATE)
        if overflow > 0:
            self._audio = self._audio[overflow:]
            self._audio_start += overflow

    def _input_time(self, t: float) -> float:
        """Convert a time on the Live-1 session's clock to seconds of input audio since the
        stream began, leaving out the keepalive silence, as MultiSpeakerAdapter counts it."""
        sent = self._session_start + round(t * SAMPLE_RATE)
        i = bisect.bisect_right(self._synthetic_at, sent) - 1
        synthetic = 0
        if i >= 0:
            length, total = self._synthetic[i]
            synthetic = total - length + min(length, sent - self._synthetic_at[i])
        return (sent - synthetic) / SAMPLE_RATE

    async def _receive_events(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        async for msg in ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
                continue
            event = json.loads(msg.data)
            kind, data = event.get("type"), event.get("data", {})

            if kind == "diarization_speaker_start":
                self._mark_provider_progress()
                if not self._open:
                    self._event_ch.send_nowait(SpeechEvent(type=SpeechEventType.START_OF_SPEECH))
                speaker, t = data["speaker"], data["timestamp"]
                self._segments.append(_Segment(speaker, t))
                ended = self._ended.pop(speaker, None)
                if (
                    ended
                    and t - ended.end <= self._adapter._merge_gap
                    and t - ended.start < self._adapter._max_turn
                ):
                    self._open[speaker] = ended.start  # a short pause: the same turn continues
                    if ended.continued:
                        self._continued.add(speaker)
                else:
                    if ended:
                        self._turns.put_nowait(ended)
                    self._open[speaker] = t
                    self._continued.discard(speaker)

            elif kind == "diarization_speaker_end":
                self._mark_provider_progress()
                speaker, t = data["speaker"], data["timestamp"]
                for segment in reversed(self._segments):
                    if segment.speaker == speaker and segment.end is None:
                        segment.end = t
                        break
                start = self._open.pop(speaker, None)
                if start is not None:
                    self._ended[speaker] = _Turn(speaker, start, t, speaker in self._continued)
                    self._continued.discard(speaker)
                if not self._open:
                    self._event_ch.send_nowait(SpeechEvent(type=SpeechEventType.END_OF_SPEECH))

            elif kind == "heartbeat":
                confirmed = data.get("last_predicted_timestamp")  # no earlier events will come
                if confirmed is None:
                    continue
                # commit an ended turn once the speaker didn't resume and Live-1 has reported
                # everyone who spoke in its padding, so their audio can be left out of it
                hold = max(self._adapter._merge_gap, self._adapter._pad)
                for speaker, turn in list(self._ended.items()):
                    if confirmed - turn.end > hold:
                        self._turns.put_nowait(self._ended.pop(speaker))
                for speaker, start in list(self._open.items()):
                    if confirmed - start >= self._adapter._max_turn:  # commit long turns in pieces
                        continued = speaker in self._continued
                        self._turns.put_nowait(
                            _Turn(speaker, start, confirmed, continued, split=True)
                        )
                        self._open[speaker] = confirmed
                        self._continued.add(speaker)
                # forget speech older than the audio kept, but keep the segments a held or open
                # turn still needs
                horizon = confirmed - KEEP_AUDIO_SECONDS
                self._segments = [s for s in self._segments if s.end is None or s.end > horizon]

            elif kind == "error":
                # "message" is reserved by logging.LogRecord: passing it in `extra` raises
                logger.warning("pyannoteAI Live-1 error", extra={"error": event.get("message")})

        # the stream has ended: commit every held and open turn
        for turn in sorted(self._ended.values(), key=lambda t: t.end):
            self._turns.put_nowait(turn)
        self._ended.clear()
        end = (self._sent - self._session_start) / SAMPLE_RATE
        for speaker, start in self._open.items():
            self._turns.put_nowait(_Turn(speaker, start, end, speaker in self._continued))
        self._open.clear()
        self._continued.clear()
        self._turns.put_nowait(None)

    async def _transcribe_turns(self) -> None:
        """Transcribe turns concurrently and emit them in the order they were committed."""
        order: asyncio.Queue[asyncio.Task[SpeechEvent | None] | None] = asyncio.Queue()

        async def emit() -> None:
            while (task := await order.get()) is not None:
                event = await task
                if event is not None:
                    self._event_ch.send_nowait(event)

        emitter = asyncio.create_task(emit(), name="pyannoteai.emit_turns")
        pending: list[asyncio.Task[SpeechEvent | None]] = []
        try:
            while (turn := await self._turns.get()) is not None:
                task = asyncio.create_task(self._transcribe(turn), name="pyannoteai.transcribe")
                pending.append(task)
                order.put_nowait(task)
            order.put_nowait(None)
            await emitter
        finally:
            await utils.aio.cancel_and_wait(emitter, *pending)

    async def _transcribe(self, turn: _Turn) -> SpeechEvent | None:
        # the last piece of a long turn is kept however short: it ends speech already under way
        if turn.end - turn.start < self._adapter._min_turn and not turn.continued:
            return None
        # pad only where the speaker starts or stops: at a split the speech goes on, so padding
        # there would transcribe words twice, and reach past what Live-1 has confirmed
        pad = self._adapter._pad
        origin = self._session_start - self._audio_start  # buffer index of the session's 0 s
        first = max(int((turn.start - (0.0 if turn.continued else pad)) * SAMPLE_RATE) + origin, 0)
        last = int((turn.end + (0.0 if turn.split else pad)) * SAMPLE_RATE) + origin
        if last <= first:
            return None
        samples = self._audio[first:last].copy()  # copied now: the buffer keeps moving
        # the microphone is shared: keep the padding and a merged turn's pauses free of others
        _silence_other_speakers(samples, (first - origin) / SAMPLE_RATE, turn, self._segments)
        try:
            async with self._adapter._limit:
                alt = await self._recognize(samples)
        except Exception:
            # one failed turn must not end the whole stream: skip it (no transcript in the log)
            logger.warning(
                "transcribing a speaker turn failed, skipping it",
                extra={"speaker": turn.speaker, "duration": round(turn.end - turn.start, 2)},
                exc_info=True,
            )
            return None
        if alt is None or not alt.text.strip():
            return None
        offset = self.start_time_offset
        return SpeechEvent(
            type=SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[
                SpeechData(
                    language=alt.language,
                    text=alt.text.strip(),
                    start_time=self._input_time(turn.start) + offset,
                    end_time=self._input_time(turn.end) + offset,
                    confidence=alt.confidence,
                    speaker_id=turn.speaker,
                )
            ],
        )

    async def _recognize(self, samples: npt.NDArray[np.int16]) -> SpeechData | None:
        """Transcribe one turn: one request for a batch STT, one short stream otherwise."""
        wrapped = self._adapter._wrapped
        if wrapped.capabilities.offline_recognize:
            frame = rtc.AudioFrame(samples.tobytes(), SAMPLE_RATE, 1, len(samples))
            result = await wrapped.recognize(
                buffer=frame, language=self._language, conn_options=self._conn_options
            )
            return result.alternatives[0] if result.alternatives else None

        stream = wrapped.stream(language=self._language, conn_options=self._conn_options)
        finals: list[SpeechData] = []
        try:
            for i in range(0, len(samples), CHUNK_SAMPLES):
                chunk = samples[i : i + CHUNK_SAMPLES]
                stream.push_frame(rtc.AudioFrame(chunk.tobytes(), SAMPLE_RATE, 1, len(chunk)))
            stream.end_input()
            async for ev in stream:
                if ev.type == SpeechEventType.FINAL_TRANSCRIPT and ev.alternatives:
                    if ev.alternatives[0].text.strip():
                        finals.append(ev.alternatives[0])
        finally:
            await stream.aclose()
        if not finals:
            return None
        return SpeechData(
            language=finals[0].language,
            text=" ".join(f.text.strip() for f in finals),
            confidence=min(f.confidence for f in finals),
        )


def _silence_other_speakers(
    samples: npt.NDArray[np.int16], start: float, turn: _Turn, segments: list[_Segment]
) -> None:
    """Zero the samples (starting at `start` on the session's clock) where other speakers talk
    and the turn's speaker doesn't. Where they overlap, the audio is kept."""
    end = start + len(samples) / SAMPLE_RATE
    own = [
        (s.start, math.inf if s.end is None else s.end)
        for s in segments
        if s.speaker == turn.speaker
    ]
    for segment in segments:
        if segment.speaker == turn.speaker:
            continue
        other = (
            max(segment.start, start),
            min(math.inf if segment.end is None else segment.end, end),
        )
        for lo, hi in _subtract(other, own):
            samples[round((lo - start) * SAMPLE_RATE) : round((hi - start) * SAMPLE_RATE)] = 0


def _subtract(
    span: tuple[float, float], cuts: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """The parts of `span` outside every span in `cuts`."""
    pieces = [span] if span[0] < span[1] else []
    for a, b in cuts:
        rest = []
        for lo, hi in pieces:
            if b <= lo or a >= hi:
                rest.append((lo, hi))
                continue
            if lo < a:
                rest.append((lo, a))
            if b < hi:
                rest.append((b, hi))
        pieces = rest
    return pieces


def _has_headers(e: aiohttp.ClientError) -> bool:
    """aiohttp's response errors keep the request info, which holds the API key header."""
    return isinstance(e, aiohttp.ClientResponseError)
