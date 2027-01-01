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

"""Speech-to-text over the Vartaloop API.

``STT.stream()`` keeps one WebSocket (``WS /v1/stt/stream``) per conversation: audio goes in as it
comes from the room, partials come back while the user speaks and a final at every pause.
``STT.recognize()`` sends one recording to ``POST /v1/stt``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import weakref
from dataclasses import dataclass, replace
from typing import Any, get_args

import aiohttp

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    stt,
    utils,
)
from livekit.agents.types import NOT_GIVEN, NotGivenOr, TimedString
from livekit.agents.utils import AudioBuffer, is_given

from .log import logger
from .models import STTExpect, STTLanguages, STTScripts
from .version import __version__

MODEL = "vartaloop-stt"
DEFAULT_BASE_URL = "https://api.vartaloop.ai"
# Speech-to-text is in alpha and has keys of its own; the account's key is the fallback.
API_KEY_ENVS = ("VARTALOOP_STT_API_KEY", "VARTALOOP_API_KEY")
USER_AGENT = f"livekit-plugins-vartaloop/{__version__}"

LANGUAGES: tuple[str, ...] = get_args(STTLanguages)
SCRIPTS: tuple[str, ...] = get_args(STTScripts)
EXPECTS: tuple[str, ...] = get_args(STTExpect)

# The most audio kept to be sent again if the connection breaks: all of it while the user speaks,
# otherwise this much more than it takes to notice that the connection is dead.
_REPLAY_SPEECH_S = 30.0
_REPLAY_QUIET_S = 2.0
_USAGE_INTERVAL_S = 5.0
# A dead connection does not answer a close frame.
_CLOSE_TIMEOUT = 1.0
# Wall-time ceiling for one recording (at most 2 minutes of audio).
_HTTP_TOTAL_TIMEOUT = 60.0

_FINALIZE = json.dumps({"type": "finalize"})
_END = json.dumps({"type": "end"})


@dataclass
class _STTOptions:
    language: STTLanguages | str
    script: STTScripts | str
    interim_results: bool
    endpointing_ms: int
    expect: STTExpect | str
    verbatim: bool
    api_key: str
    base_url: str

    def query(self) -> dict[str, str]:
        """The settings both endpoints take; only what differs from the server's defaults."""
        query = {"language": str(self.language)}
        if self.script != "native":
            query["script"] = self.script
        if self.expect != "free":
            query["expect"] = self.expect
        if self.verbatim:
            query["verbatim"] = "true"
        return query

    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "User-Agent": USER_AGENT}


def _language(language: str) -> str:
    """The server's name for ``language``: a region (``hi-IN``) makes no difference to it."""
    code = "auto" if language in ("auto", "multi") else LanguageCode(language).language
    if code not in LANGUAGES:
        # the server does not refuse it, and may answer with empty transcripts
        logger.warning(
            "language %r is not one of %s, Vartaloop may not recognize it",
            language,
            ", ".join(LANGUAGES),
        )
    return code


def _check_options(o: _STTOptions) -> None:
    if o.script not in SCRIPTS:
        raise ValueError(f"script must be one of {', '.join(SCRIPTS)}")
    if o.expect not in EXPECTS:
        raise ValueError(f"expect must be one of {', '.join(EXPECTS)}")
    if o.endpointing_ms < 0:
        raise ValueError("endpointing_ms must be 0 (off) or more")


class STT(stt.STT):
    def __init__(
        self,
        *,
        language: STTLanguages | str = "hi",
        script: STTScripts | str = "native",
        interim_results: bool = True,
        endpointing_ms: int = 160,
        expect: STTExpect | str = "free",
        verbatim: bool = False,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: str = DEFAULT_BASE_URL,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a new instance of Vartaloop STT.

        Args:
            language (STTLanguages | str, optional): ``hi`` (default) for Hindi and Hinglish, English
                words included, ``en`` for English, ``auto`` for callers who may speak either.
            script (STTScripts | str, optional): How the transcript is written: ``native`` (default,
                Hindi in Devanagari and English in Latin), ``roman`` or ``deva``.
            interim_results (bool, optional): Emit interim transcripts. Defaults to True.
            endpointing_ms (int, optional): The pause after which the server ends an utterance and
                sends its final transcript. Defaults to 160: the text is there early, and the
                session's turn detection still decides when to answer. Use a longer pause with
                ``turn_detection="stt"``, and 0 with ``turn_detection="manual"``: the session then
                flushes the stream at the end of a turn.
            expect (STTExpect | str, optional): What the user is asked for, which decides how numbers
                are written: ``digits`` (phone numbers, codes), ``amount``, ``date``, ``time`` or
                ``free`` (default). :meth:`update_options` changes it in the middle of a call.
            verbatim (bool, optional): Keep numbers as words. Defaults to False.
            api_key (str, optional): Vartaloop API key. Read from ``VARTALOOP_STT_API_KEY``, then from
                ``VARTALOOP_API_KEY``, when not given.
            base_url (str, optional): The API's base URL.
            http_session (aiohttp.ClientSession, optional): An existing aiohttp session to use.
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=interim_results,
                aligned_transcript="word",
                # A flush comes after the turn detector, when the user may be speaking again, and
                # would cut that word in two: ask for it only if nothing else ends an utterance.
                manual_flush=not endpointing_ms,
            )
        )

        vartaloop_api_key = (
            api_key
            if is_given(api_key)
            else next((key for name in API_KEY_ENVS if (key := os.environ.get(name))), None)
        )
        if not vartaloop_api_key:
            raise ValueError(
                "Vartaloop API key is required, either as argument or set "
                f"{' or '.join(API_KEY_ENVS)} environment variable"
            )

        self._opts = _STTOptions(
            language=_language(language),
            script=script,
            interim_results=interim_results,
            endpointing_ms=endpointing_ms,
            expect=expect,
            verbatim=verbatim,
            api_key=vartaloop_api_key,
            base_url=base_url.rstrip("/"),
        )
        _check_options(self._opts)
        self._session = http_session
        self._streams = weakref.WeakSet[SpeechStream]()

    @property
    def model(self) -> str:
        return MODEL

    @property
    def provider(self) -> str:
        return "Vartaloop"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    def update_options(
        self,
        *,
        language: NotGivenOr[STTLanguages | str] = NOT_GIVEN,
        script: NotGivenOr[STTScripts | str] = NOT_GIVEN,
        endpointing_ms: NotGivenOr[int] = NOT_GIVEN,
        expect: NotGivenOr[STTExpect | str] = NOT_GIVEN,
        verbatim: NotGivenOr[bool] = NOT_GIVEN,
    ) -> None:
        """Change options, also of the open streams.

        ``expect`` applies at once. The others open a new connection, which takes over the
        utterance in progress.
        """
        opts = replace(self._opts)
        if is_given(language):
            opts.language = _language(language)
        if is_given(script):
            opts.script = script
        if is_given(endpointing_ms):
            opts.endpointing_ms = endpointing_ms
        if is_given(expect):
            opts.expect = expect
        if is_given(verbatim):
            opts.verbatim = verbatim
        _check_options(opts)
        self._opts = opts
        self._capabilities.manual_flush = not opts.endpointing_ms

        for stream in self._streams:
            # a stream keeps the language it was opened with until another one is given
            spoken = opts.language if is_given(language) else stream._opts.language
            stream._update_options(replace(opts, language=spoken))

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        opts = replace(self._opts)
        if is_given(language):
            opts.language = _language(language)
        frame = utils.audio.downmix_to_mono(rtc.combine_audio_frames(buffer))

        try:
            async with self._ensure_session().post(
                f"{opts.base_url}/v1/stt",
                params=opts.query(),
                headers={**opts.headers(), "Content-Type": "audio/wav"},
                data=frame.to_wav_bytes(),
                timeout=aiohttp.ClientTimeout(
                    total=_HTTP_TOTAL_TIMEOUT, sock_connect=conn_options.timeout
                ),
            ) as resp:
                if resp.status != 200:
                    raise _status_error(resp.status, await resp.text())
                event = await resp.json()
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except aiohttp.ClientError as e:
            raise APIConnectionError() from e

        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[_speech_data(event, language=opts.language, offset=0.0)],
        )

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        opts = replace(self._opts)
        if is_given(language):
            opts.language = _language(language)
        stream = SpeechStream(
            stt=self, opts=opts, conn_options=conn_options, http_session=self._ensure_session()
        )
        self._streams.add(stream)
        return stream

    async def aclose(self) -> None:
        for stream in list(self._streams):
            await stream.aclose()
        self._streams.clear()


class SpeechStream(stt.SpeechStream):
    """One conversation over ``WS /v1/stt/stream``.

    The server ends an utterance by itself after ``endpointing_ms`` of silence; a flush asks for
    what is still open (``finalize``). Nothing is lost when the connection breaks or is replaced:
    the audio that no final has covered yet is sent again on the next one.
    """

    def __init__(
        self,
        *,
        stt: STT,
        opts: _STTOptions,
        conn_options: APIConnectOptions,
        http_session: aiohttp.ClientSession,
    ) -> None:
        # No sample_rate: the audio is sent at the rate it comes in and the server resamples it.
        # A resampler on this side holds back 20 to 40 ms of the newest audio, at 8 kHz over 100.
        super().__init__(stt=stt, conn_options=conn_options)
        self._opts = opts
        self._session = http_session
        self._reconnect = asyncio.Event()
        self._control_ch = utils.aio.Chan[str]()
        self._speaking = False
        self._finalizing = False  # a finalize is waiting for its final
        self._unreported_s = 0.0

        self._rate = 0  # Hz, known from the first frame
        # audio without a final, and where it starts on the connection's clock
        self._open_audio = bytearray()
        self._open_from_ms = 0.0
        # the connection's first sample on the framework's clock (see start_time_offset)
        self._connection_ms = 0.0

    def _update_options(self, opts: _STTOptions) -> None:
        live = replace(self._opts, expect=opts.expect)
        if opts.expect != self._opts.expect:
            self._control_ch.send_nowait(json.dumps({"type": "expect", "expect": opts.expect}))
        self._opts = opts
        if opts != live:
            self._reconnect.set()

    async def _run(self) -> None:
        # the framework's clock starts again with the next frame, and the open audio came before it
        self._open_from_ms = 0.0
        self._connection_ms = -self._duration_ms(len(self._open_audio))
        while True:
            ws = await self._connect()
            draining = asyncio.Event()
            try:
                reconnect = await self._run_connection_tasks(
                    asyncio.create_task(self._send_task(ws, draining)),
                    asyncio.create_task(self._recv_task(ws, draining)),
                    reconnect=self._reconnect,
                    background=(asyncio.create_task(self._control_task(ws)),),
                    drain_started=draining,
                )
            finally:
                self._report_usage()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(ws.close(), _CLOSE_TIMEOUT)
            if not reconnect:
                return
            self._connection_ms += self._open_from_ms
            self._open_from_ms = 0.0

    async def _connect(self) -> aiohttp.ClientWebSocketResponse:
        # what was changed so far is in the query
        self._reconnect.clear()
        while not self._control_ch.empty():
            self._control_ch.recv_nowait()
        query = self._opts.query()
        if self._opts.endpointing_ms:
            query["endpointing"] = str(self._opts.endpointing_ms)

        started_at = asyncio.get_running_loop().time()
        try:
            ws = await asyncio.wait_for(
                self._session.ws_connect(
                    f"{self._opts.base_url.replace('http', 'ws', 1)}/v1/stt/stream",
                    params=query,
                    headers=self._opts.headers(),
                    autoping=False,  # the WebSocketMonitor answers and sends pings
                ),
                self._conn_options.timeout,
            )
        except asyncio.TimeoutError:
            raise APITimeoutError("connecting to Vartaloop timed out") from None
        except aiohttp.ClientResponseError as e:
            # the original error carries the request headers, and with them the API key
            raise _status_error(e.status, e.message) from None
        except Exception as e:
            raise APIConnectionError(
                f"failed to connect to Vartaloop ({type(e).__name__})"
            ) from None
        self._report_connection_acquired(asyncio.get_running_loop().time() - started_at, False)
        return ws

    async def _send_task(
        self, ws: aiohttp.ClientWebSocketResponse, draining: asyncio.Event
    ) -> None:
        format_sent = False

        async def send_audio(pcm: bytes) -> None:
            nonlocal format_sent
            if not format_sent:
                await ws.send_str(
                    json.dumps({"type": "start", "format": f"audio/l16;rate={self._rate}"})
                )
                format_sent = True
            await ws.send_bytes(pcm)
            self._unreported_s += self._duration_ms(len(pcm)) / 1000
            if self._unreported_s >= _USAGE_INTERVAL_S:
                self._report_usage()

        # what the previous connection left open
        if self._open_audio:
            await send_audio(bytes(self._open_audio))
        if self._finalizing:
            await ws.send_str(_FINALIZE)

        async for data in self._input_ch:
            # noted before it is sent, so that nothing is lost if this connection ends here
            if isinstance(data, rtc.AudioFrame):
                self._rate = data.sample_rate
                pcm = data.data.tobytes()
                self._keep(pcm)
                await send_audio(pcm)
            else:
                self._finalizing = True
                await ws.send_str(_FINALIZE)

        # the server answers with the last final and closes
        draining.set()
        self._finalizing = True
        await ws.send_str(_END)

    async def _control_task(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        async for message in self._control_ch:
            await ws.send_str(message)

    async def _recv_task(
        self, ws: aiohttp.ClientWebSocketResponse, draining: asyncio.Event
    ) -> None:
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
                if draining.is_set() and self._finalizing:
                    raise APIConnectionError(
                        "Vartaloop closed the connection before the last final"
                    )
                return  # an end that was not asked for is an error to _run_connection_tasks
            if msg.type == aiohttp.WSMsgType.TEXT:
                self._on_event(json.loads(msg.data))

    def _on_event(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "error":
            raise _status_error(int(event.get("status") or 500), str(event.get("error")))

        if kind == "speech_started":
            self._mark_provider_progress()
            self._start_speaking(event["start_ms"])
        elif kind == "partial" and event.get("text"):
            self._mark_provider_progress()
            data = self._speech_data(event)
            # without endpointing the first words are the first sign of speech
            words = event.get("words")
            self._start_speaking(words[0]["start_ms"] if words else event["start_ms"])
            if self._opts.interim_results:
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.INTERIM_TRANSCRIPT, alternatives=[data]
                    )
                )
        elif kind == "final":
            self._mark_provider_progress()
            self._forget_until(event["end_ms"])
            data = self._speech_data(event)
            if event.get("from_finalize"):
                self._finalizing = False
            # A flush is answered also when nothing was left to say, since committing a turn waits
            # for the answer. Once the input has ended nobody does.
            answers_flush = event.get("from_finalize") and not self._input_ch.closed
            if data.text or answers_flush:
                self._event_ch.send_nowait(
                    stt.SpeechEvent(type=stt.SpeechEventType.FINAL_TRANSCRIPT, alternatives=[data])
                )
            if self._speaking:
                self._speaking = False
                # with the time the voice ended, from which the session counts its delays
                self._event_ch.send_nowait(
                    stt.SpeechEvent(type=stt.SpeechEventType.END_OF_SPEECH, alternatives=[data])
                )

    def _speech_data(self, event: dict[str, Any]) -> stt.SpeechData:
        return _speech_data(
            event,
            language=self._opts.language,
            offset=self.start_time_offset + self._connection_ms / 1000,
        )

    def _start_speaking(self, start_ms: float) -> None:
        if self._speaking:
            return
        self._speaking = True
        speech_start_time = None
        if (session_started_at := self._input_ch.input_started_at) is not None:
            speech_start_time = (
                session_started_at
                + self.start_time_offset
                + (self._connection_ms + start_ms) / 1000
            )
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=stt.SpeechEventType.START_OF_SPEECH, speech_start_time=speech_start_time
            )
        )

    def _report_usage(self) -> None:
        if self._unreported_s:
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.RECOGNITION_USAGE,
                    recognition_usage=stt.RecognitionUsage(audio_duration=self._unreported_s),
                )
            )
            self._unreported_s = 0.0

    def _duration_ms(self, size: int) -> float:
        return size / 2 / self._rate * 1000 if self._rate else 0.0

    def _keep(self, pcm: bytes) -> None:
        self._open_audio += pcm
        most = (
            _REPLAY_SPEECH_S
            if self._speaking
            else self._conn_options.liveness_timeout + _REPLAY_QUIET_S
        )
        self._forget(len(self._open_audio) // 2 - int(most * self._rate))

    def _forget_until(self, end_ms: float) -> None:
        self._forget(int((end_ms - self._open_from_ms) / 1000 * self._rate))

    def _forget(self, samples: int) -> None:
        size = min(samples * 2, len(self._open_audio))
        if size > 0:
            del self._open_audio[:size]
            self._open_from_ms += self._duration_ms(size)


def _speech_data(event: dict[str, Any], *, language: str, offset: float) -> stt.SpeechData:
    """A ``partial`` or ``final``. ``offset`` puts the server's clock on the session's."""
    if language == "auto":
        # the server does not name the language it heard; it writes Hindi in Devanagari
        spoken = str(event.get("spoken") or "")
        language = "hi" if not spoken or any("\u0900" <= c <= "\u097f" for c in spoken) else "en"
    words = [
        TimedString(
            word["word"],
            start_time=word["start_ms"] / 1000 + offset,
            end_time=word["end_ms"] / 1000 + offset,
            confidence=word["confidence"],
            start_time_offset=offset,
        )
        for word in event.get("words") or ()
    ]
    start_ms = event["words"][0]["start_ms"] if words else None
    # where the voice ended, if a pause ended the utterance, is exact; the end of a word is not
    end_ms = event.get("speech_end_ms") or (event["words"][-1]["end_ms"] if words else None)
    return stt.SpeechData(
        language=LanguageCode(language),
        text=event.get("text") or "",
        start_time=start_ms / 1000 + offset if start_ms is not None else 0.0,
        end_time=end_ms / 1000 + offset if end_ms is not None else 0.0,
        confidence=event.get("confidence") or 0.0,
        words=words or None,
    )


def _status_error(status: int, message: str) -> APIStatusError:
    """An API error with the server's status, which decides whether it is worth a retry: 503 (every
    stream is taken) is, a wrong key or setting is not."""
    try:
        body: object = json.loads(message)
    except ValueError:
        body = message
    if isinstance(body, dict) and "error" in body:
        message = str(body["error"])
    if status == 401:
        message = "Vartaloop refused the API key (speech-to-text may need a key of its own)"
    return APIStatusError(message=message, status_code=status, request_id=None, body=body)
