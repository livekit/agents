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
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from livekit.agents import (
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    stt,
    utils,
    vad,
)
from livekit.agents.language import LanguageCode
from livekit.agents.types import NotGivenOr

if TYPE_CHECKING:
    from .stt import STT

# Speech waiting for its request, and a request's audio the SDK has not taken: each
# at most 10 s of 16 kHz PCM16.
_MAX_PENDING_BYTES = 320000


class SpeechStream(stt.RecognizeStream):
    """Recognize one utterance at a time, sending its audio as the VAD reports it.

    The current utterance's audio is queued for the SDK as the VAD reports it; more
    than ``_MAX_PENDING_BYTES`` the SDK has not taken fails the stream. Speech the VAD
    reports before the previous final transcript arrives waits here, and more than
    ``_MAX_PENDING_BYTES`` of it fails the stream too. A waiting utterance's request
    takes the options in effect when that request starts, not when the VAD detected
    it. Each request has ``final_response_timeout`` for its final once all of its
    audio is queued.

    Speech bounds are the VAD's own timestamps. A VAD stream counts from its first
    frame, and a flush resets that count without saying when it took effect. Each
    flush therefore ends the VAD stream, and the next one starts with the stream's
    connection clock, after every event of the flushed segment is emitted.
    """

    def __init__(
        self, owner: STT, detector: vad.VAD, language: NotGivenOr[str], options: APIConnectOptions
    ) -> None:
        super().__init__(
            stt=owner,
            sample_rate=16000,
            # consumed utterance audio cannot be replayed on a new request
            conn_options=replace(options, max_retry=0),
        )
        self._owner = owner
        self._vad = detector
        self._language = language

    async def _run(self) -> None:
        while not await self._recognize_segment():
            # The next frame read is the next VAD stream's first.
            self._restart_connection_clock()

    async def _recognize_segment(self) -> bool:
        """Recognize the input up to the next flush. Return whether the input ended."""
        detector = self._vad.stream()
        input_ended = False
        recognize_ended = False
        drained = asyncio.Event()  # every request of the segment has its final
        # Speech events not yet read by recognition, each with the bytes of audio it adds.
        waiting: asyncio.Queue[tuple[vad.VADEvent, int] | None] = asyncio.Queue()
        waiting_bytes = 0

        async def send() -> None:
            nonlocal input_ended
            try:
                async for frame in self._input_ch:
                    if isinstance(frame, self._FlushSentinel):
                        break
                    if frame.num_channels != 1:
                        raise APIError("Rime streaming requires mono audio", retryable=False)
                    detector.push_frame(frame)
                else:
                    input_ended = True
                detector.end_input()
                # Each request bounds its own final (see _recognize_utterance). Ending
                # here would start one drain deadline for all the requests still queued.
                await drained.wait()
            except asyncio.CancelledError:
                if not recognize_ended:
                    raise
                # recognition failed; the input left unread stays queued

        async def detect() -> None:
            # Read the VAD as it reports: speech waiting behind a slow final is bounded
            # here, not left to grow in the VAD's event stream.
            nonlocal waiting_bytes
            speaking = False
            async for event in detector:
                if event.type == vad.VADEventType.INFERENCE_DONE and not speaking:
                    continue  # silence outside an utterance is never sent
                speaking = event.type != vad.VADEventType.END_OF_SPEECH
                # END repeats the utterance's audio, which is not sent again.
                size = sum(frame.data.nbytes for frame in event.frames) if speaking else 0
                if waiting_bytes + size > _MAX_PENDING_BYTES:
                    raise APIError(
                        "Rime streaming audio backlog exceeded 10 seconds", retryable=False
                    )
                waiting_bytes += size
                waiting.put_nowait((event, size))
            waiting.put_nowait(None)

        async def next_event() -> vad.VADEvent | None:
            nonlocal waiting_bytes
            if (item := await waiting.get()) is None:
                waiting.put_nowait(None)  # later reads see the end too
                return None
            waiting_bytes -= item[1]
            return item[0]

        async def recognize() -> None:
            nonlocal recognize_ended
            try:
                while (event := await next_event()) is not None:
                    if event.type == vad.VADEventType.START_OF_SPEECH:
                        await self._recognize_utterance(event, next_event)
                drained.set()
            finally:
                # Stop the blocked reader before queued input can wake it.
                recognize_ended = True
                sender.cancel()

        sender = asyncio.create_task(send())
        try:
            # A VAD failure in detect() stops the active request and ends the stream.
            await self._run_connection_tasks(
                sender,
                asyncio.create_task(recognize()),
                background=[asyncio.create_task(detect())],
                drain_started=drained,
            )
            return input_ended
        finally:
            await detector.aclose()

    async def _recognize_utterance(
        self, start: vad.VADEvent, next_event: Callable[[], Awaitable[vad.VADEvent | None]]
    ) -> None:
        """Transcribe the utterance ``start`` opens, reading ``next_event`` through its end."""
        owner = self._owner
        options: dict[str, Any] = {
            "language": self._language if utils.is_given(self._language) else owner._language,
            "mode": owner._mode,
            "context_terms": tuple(
                dict.fromkeys((*owner._context_terms, *owner._session_keyterms))
            ),
            # No overall deadline: active speech is unbounded, and the final is bounded
            # once all of the utterance's audio is queued (see below).
        }
        contract_type = getattr(owner._sdk, "TranscriptionOutputContract", None)
        if contract_type is not None:
            options["output_contract"] = contract_type(owner._output_contract)

        speech_end_time: float | None = None
        audio_duration = 0.0
        loop = asyncio.get_running_loop()
        recognizing = asyncio.current_task()
        assert recognizing is not None
        failure: Exception | None = None
        final_deadline: asyncio.TimerHandle | None = None
        queued: asyncio.Queue[bytes | None] = asyncio.Queue()
        pending_bytes = 0

        def fail(error: Exception) -> None:
            nonlocal failure
            if failure is None:
                failure = error
                recognizing.cancel()

        def pcm(event: vad.VADEvent) -> bytes:
            nonlocal audio_duration
            for frame in event.frames:
                if frame.num_channels != 1 or frame.sample_rate != 16000:
                    raise APIError(
                        "Rime streaming requires mono 16 kHz VAD frames", retryable=False
                    )
                audio_duration += frame.duration
            return b"".join(bytes(frame.data) for frame in event.frames)

        def queue(data: bytes) -> None:
            nonlocal pending_bytes
            # SDK request limits don't cover audio it has not taken.
            if pending_bytes + len(data) > _MAX_PENDING_BYTES:
                raise APIError("Rime streaming audio backlog exceeded 10 seconds", retryable=False)
            pending_bytes += len(data)
            queued.put_nowait(data)

        async def read_utterance() -> None:
            nonlocal speech_end_time, final_deadline
            last = start
            try:
                while (event := await next_event()) is not None:
                    last = event
                    if event.type == vad.VADEventType.END_OF_SPEECH:
                        # END contains the whole utterance; don't upload it again.
                        speech_end_time = event.timestamp - event.silence_duration
                        break
                    if event.type == vad.VADEventType.INFERENCE_DONE and (data := pcm(event)):
                        queue(data)
                else:
                    # A flush ended the detector mid-speech. The last event's speech
                    # duration leaves out the quiet windows after the speech; a VAD that
                    # reports none ends it at the last audio it reported.
                    speech_end_time = (
                        start.timestamp - start.speech_duration + last.speech_duration
                        if last.speech_duration > 0
                        else last.timestamp
                    )
            except Exception as error:
                # this task is detached: the request must fail with what stopped it
                fail(error)
                return
            queued.put_nowait(None)
            # All of the utterance's audio is queued: Rime now owes its final. An SDK
            # that stopped taking audio is bounded by the same deadline.
            final_deadline = loop.call_later(
                self._conn_options.final_response_timeout,
                fail,
                APITimeoutError("Rime final transcript timed out", retryable=False),
            )

        async def audio() -> AsyncIterator[bytes]:
            nonlocal pending_bytes
            while (chunk := await queued.get()) is not None:
                pending_bytes -= len(chunk)
                yield chunk

        if data := pcm(start):
            queue(data)
        reader = asyncio.create_task(read_utterance())
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                stt.SpeechEventType.START_OF_SPEECH,
                speech_start_time=start.timestamp - start.speech_duration,
            )
        )
        text = ""
        try:
            async with owner._client.stt.stream(audio(), **options) as stream:
                async for update in stream:
                    kind = str(update.kind)
                    if kind == "delta":
                        text += update.text
                    else:
                        text = update.text
                    final = kind == "final"
                    self._event_ch.send_nowait(
                        stt.SpeechEvent(
                            type=stt.SpeechEventType.FINAL_TRANSCRIPT
                            if final
                            else stt.SpeechEventType.INTERIM_TRANSCRIPT,
                            request_id=stream.request_id or "",
                            alternatives=[
                                stt.SpeechData(
                                    text=text,
                                    language=LanguageCode(
                                        getattr(update, "language", options["language"])
                                    ),
                                )
                            ],
                            # The final follows the end of the audio.
                            speech_end_time=speech_end_time if final else None,
                        )
                    )
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.RECOGNITION_USAGE,
                        request_id=stream.request_id or "",
                        recognition_usage=stt.RecognitionUsage(audio_duration=audio_duration),
                    )
                )
        except owner._sdk.RimeError as exc:
            raise APIStatusError(
                "Rime streaming STT failed",
                request_id=exc.request_id,
                retryable=False,
            ) from None
        except asyncio.CancelledError:
            if failure is None:
                raise
            if sys.version_info >= (3, 11):
                recognizing.uncancel()
            raise failure from None
        finally:
            if final_deadline is not None:
                final_deadline.cancel()
            # not awaited: a wait here would let queued input wake the segment's reader
            reader.cancel()

        # Closing the audio source is not a transcript completion signal.
        # Publish the end only after the final.
        self._event_ch.send_nowait(
            stt.SpeechEvent(stt.SpeechEventType.END_OF_SPEECH, speech_end_time=speech_end_time)
        )

    async def aclose(self) -> None:
        try:
            await super().aclose()
        finally:
            self._owner._streams.discard(self)
