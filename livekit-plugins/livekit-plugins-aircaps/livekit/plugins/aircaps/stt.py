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

"""AirCaps Live 1 speech-to-text.

Each stream is one AirCaps Live 1 session: the plugin asks the AirCaps AI API where to
connect, opens a WebSocket there, sends 16 kHz mono PCM16 and turns the
session's transcript events into LiveKit speech events. AirCaps Live 1 transcribes
English, Spanish, French, German, Portuguese, Hindi, Japanese, Korean and Chinese, or
detects the language ("auto"), including changes of language mid-sentence.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import os
import weakref
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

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
from livekit.agents.telemetry.trace_types import ATTR_LK_ERROR
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import AudioBuffer, is_given

from .log import logger
from .models import EndOfTurnMode, STTModels
from .version import __version__

SAMPLE_RATE = 16000
"""The model takes 16 kHz mono PCM16; other input rates are resampled to it."""

_CHUNK_SAMPLES = SAMPLE_RATE // 50  # 20 ms of audio per WebSocket frame
_DEFAULT_BASE_URL = "https://api.aircaps.com"

# The server refuses audio sent more than 2 s ahead of real time, counted from just after
# `ready` (a 1.75 s burst at `ready` passes, 1.9 s does not). Audio is paced to stay within
# _MAX_BURST_S, and a (re)connection sends at most _MAX_BACKLOG_S of the audio that queued
# while it connected (a burst that does not delay later transcripts): older audio could only
# be sent late, adding its length to the latency of every later transcript.
_MAX_BURST_S = 1.5
_MAX_BACKLOG_S = 1.5

# The server closes a session that receives nothing for 45 s.
_KEEPALIVE_INTERVAL_S = 20.0

# New start settings open a new session. The open one first transcribes the audio it has heard:
# the server answers each `finalize` with one final, in order, usually within a quarter of a
# second; a switch waits up to this long for the answers still due.
_SWITCH_FINAL_WAIT_S = 1.0

# The model may punctuate the end of the previous turn once it hears more ("evening"
# becomes "evening. Actually ..."): that punctuation belongs to the previous turn.
_LEADING_PUNCTUATION = " .,!?;:\u3002\uff01\uff1f\u3001\uff0c\uff1b\uff1a\uff0e\u0964\u0965"

# The languages AirCaps Live 1 transcribes: English on its English engine, the others and
# "auto" (detection, with code-switching) on its multilingual engine.
LIVE1_LANGUAGES = ("en", "es", "fr", "de", "pt", "hi", "ja", "ko", "zh")
# Key terms: the API's limits for one session.
_MAX_KEYTERMS = 60
_MAX_KEYTERM_LENGTH = 100
# Labels in a final's token_languages that name no language.
_NO_LANGUAGE = ("neutral", "?")

# Session errors that a new attempt does not fix.
_PERMANENT_ERRORS = frozenset(
    {
        "unauthorized",
        "unsupported_model",
        "unsupported_option",
        "invalid_start",
        "invalid_message",
        "invalid_audio_frame",
        "frame_too_large",
        "unsupported_language",
    }
)

_END_OF_TURN_OVERRIDES = (
    "end_of_turn_threshold",
    "min_turn_silence_ms",
    "max_turn_silence_ms",
    "vad_threshold",
)


def live1_language(language: str | None) -> str:
    """The AirCaps language code: ``"en"``, ``"es"``, ... or ``"auto"`` (detection).

    ``None``, ``"auto"`` and ``"multi"`` mean detection; regional codes map to their
    language (``"es-MX"`` -> ``"es"``).

    Raises:
        ValueError: The language is not one AirCaps Live 1 transcribes.
    """
    if language is None or str(language).strip().lower() in ("auto", "multi"):
        return "auto"
    base = str(language).strip().replace("_", "-").split("-")[0].lower()
    if base not in LIVE1_LANGUAGES:
        supported = ", ".join(f'"{code}"' for code in LIVE1_LANGUAGES)
        raise ValueError(
            f"AirCaps Live 1 does not transcribe language {language!r}; "
            f'supported: {supported}, or "auto" to detect it'
        )
    return base


def clean_keyterms(keyterms: list[str] | None) -> list[str]:
    """The key terms as the API takes them: whitespace collapsed, duplicates dropped.

    Raises:
        ValueError: More than 60 terms, or a term that is empty, longer than 100
            characters, or contains a line break or chat-control marker.
    """
    terms: list[str] = []
    for term in keyterms or []:
        if not isinstance(term, str):
            raise ValueError(f"key terms must be strings, not {type(term).__name__}")
        if "\n" in term or "\r" in term or "<|" in term or "|>" in term:
            raise ValueError(f"key term {term!r} contains a line break or a chat-control marker")
        text = " ".join(term.split())
        if not text:
            raise ValueError("key terms must not be empty")
        if len(text) > _MAX_KEYTERM_LENGTH:
            raise ValueError(
                f"key term {text[:20]!r}... is longer than {_MAX_KEYTERM_LENGTH} characters"
            )
        if text not in terms:
            terms.append(text)
    if len(terms) > _MAX_KEYTERMS:
        raise ValueError(f"AirCaps Live 1 takes up to {_MAX_KEYTERMS} key terms, not {len(terms)}")
    return terms


def _check_suppression(value: bool | None) -> None:
    if value is not None and not isinstance(value, bool):
        raise ValueError("background_suppression must be True, False or None")


def _check_smart_format(smart_format: bool, language: str) -> None:
    if smart_format and language != "en":
        raise ValueError("smart_format is experimental and English only: use language='en'")


def _token_language_ranking(token_languages: Any) -> list[str]:
    """The languages of a final's tokens, most common first (neutral and unknown left out)."""
    if not isinstance(token_languages, list):
        return []
    counts = Counter(
        entry[1]
        for entry in token_languages
        if isinstance(entry, (list, tuple))
        and len(entry) == 3
        and isinstance(entry[1], str)
        and entry[1] not in _NO_LANGUAGE
    )
    return [label for label, _ in counts.most_common()]


@dataclass
class STTOptions:
    model: STTModels | str
    end_of_turn: bool
    end_of_turn_mode: EndOfTurnMode
    end_of_turn_threshold: NotGivenOr[float]
    min_turn_silence_ms: NotGivenOr[int]
    max_turn_silence_ms: NotGivenOr[int]
    vad_threshold: NotGivenOr[float]
    language: str = "en"
    keyterms: list[str] = field(default_factory=list)
    smart_format: bool = False
    background_suppression: bool | None = None

    def session_fields(self) -> dict[str, Any]:
        """The language, key-term and formatting fields of a ``start`` message (start only)."""
        fields: dict[str, Any] = {"language": self.language}
        if self.keyterms:
            fields["keyterms"] = list(self.keyterms)
        if self.smart_format:
            fields["smart_format"] = True
        if self.background_suppression is not None:
            fields["background_suppression"] = self.background_suppression
        return fields

    def end_of_turn_fields(self) -> dict[str, Any]:
        """The end-of-turn fields of a ``start`` or ``configure`` message."""
        if not self.end_of_turn:
            return {"end_of_turn": False}
        fields: dict[str, Any] = {"end_of_turn": True, "end_of_turn_mode": self.end_of_turn_mode}
        for name in _END_OF_TURN_OVERRIDES:
            value = getattr(self, name)
            if is_given(value):
                fields[name] = value
        return fields


class STT(stt.STT):
    def __init__(
        self,
        *,
        model: STTModels | str = "aircaps-live-1",
        end_of_turn: bool = False,
        end_of_turn_mode: EndOfTurnMode = "balanced",
        end_of_turn_threshold: NotGivenOr[float] = NOT_GIVEN,
        min_turn_silence_ms: NotGivenOr[int] = NOT_GIVEN,
        max_turn_silence_ms: NotGivenOr[int] = NOT_GIVEN,
        vad_threshold: NotGivenOr[float] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        keyterms: NotGivenOr[list[str]] = NOT_GIVEN,
        smart_format: bool = False,
        background_suppression: bool | None = None,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: str = _DEFAULT_BASE_URL,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a new instance of AirCaps Live 1 STT.

        Turns end in one of two ways. By default the session's turn handling decides:
        LiveKit flushes the stream when its VAD or turn detector says the user stopped
        speaking, and the final transcript comes back at once. With ``end_of_turn=True``
        the model detects the end of each turn itself; use it with
        ``turn_detection="stt"`` on the ``AgentSession``.

        Args:
            model: The AirCaps AI model. Defaults to ``"aircaps-live-1"``.
            end_of_turn: Let the model detect the end of each turn. Defaults to False.
            end_of_turn_mode: With ``end_of_turn``, how the model trades speed for
                certainty: ``"min_latency"``, ``"balanced"`` (default) or ``"max_accuracy"``.
                The settings below override single values of the mode.
            end_of_turn_threshold: How sure the model must be that the turn ended,
                0.2 to 0.9.
            min_turn_silence_ms: The shortest pause that can end a turn, 0 to 1000 ms.
            max_turn_silence_ms: A pause this long always ends the turn, 500 to 5000 ms,
                or 0 for no limit.
            vad_threshold: How sure the model's voice detector must be that a sound is
                speech, 0.3 to 0.9.
            language: The language of the audio: ``"en"`` (default), ``"es"``, ``"fr"``,
                ``"de"``, ``"pt"``, ``"hi"``, ``"ja"``, ``"ko"`` or ``"zh"`` (regional
                codes such as ``"es-MX"`` map to their language), or ``"auto"`` to detect
                it, including changes of language mid-sentence.
            keyterms: Up to 60 words or phrases to bias recognition toward (names, brands,
                product terms), each up to 100 characters. Merged with the keyterms the
                session manages, up to 60 in all.
            smart_format: Written forms for money, numbers and times in finals ("$25.50").
                Experimental, English only. Defaults to False.
            background_suppression: Leave background voices (a television, people nearby)
                out of the transcript. None inherits the Live-1 default (off).
            api_key: AirCaps AI API key. Defaults to the ``AIRCAPS_API_KEY`` environment
                variable.
            base_url: The AirCaps AI API address. Defaults to ``"https://api.aircaps.com"``.
            http_session: Optional aiohttp session to use for requests.
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                offline_recognize=False,
                manual_flush=True,
                keyterms=True,
            )
        )
        aircaps_api_key = api_key if is_given(api_key) else os.environ.get("AIRCAPS_API_KEY")
        if not aircaps_api_key:
            raise ValueError(
                "AirCaps AI API key is required, either as argument or set "
                "AIRCAPS_API_KEY environment variable"
            )
        self._api_key = aircaps_api_key
        self._base_url = base_url.rstrip("/")
        session_language = live1_language(language if is_given(language) else "en")
        _check_smart_format(smart_format, session_language)
        _check_suppression(background_suppression)
        # the user's keyterms (constructor, update_options) and the session's (the framework's
        # keyterm management); streams use them merged
        self._user_keyterms = clean_keyterms(keyterms if is_given(keyterms) else None)
        self._session_keyterms: list[str] = []
        self._opts = STTOptions(
            model=model,
            end_of_turn=end_of_turn,
            end_of_turn_mode=end_of_turn_mode,
            end_of_turn_threshold=end_of_turn_threshold,
            min_turn_silence_ms=min_turn_silence_ms,
            max_turn_silence_ms=max_turn_silence_ms,
            vad_threshold=vad_threshold,
            language=session_language,
            keyterms=list(self._user_keyterms),
            smart_format=smart_format,
            background_suppression=background_suppression,
        )
        self._session = http_session
        self._streams = weakref.WeakSet[SpeechStream]()

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "AirCaps AI"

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
        raise NotImplementedError("AirCaps Live 1 STT supports streaming recognition only")

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        """Open a streaming session, in ``language`` when given (else the STT's language)."""
        opts = dataclasses.replace(self._opts, keyterms=list(self._opts.keyterms))
        if is_given(language):
            opts.language = live1_language(language)
            _check_smart_format(opts.smart_format, opts.language)
        stream = SpeechStream(
            stt=self,
            opts=opts,
            conn_options=conn_options,
            api_key=self._api_key,
            base_url=self._base_url,
            http_session=self._ensure_session(),
        )
        self._streams.add(stream)
        return stream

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

    def update_options(
        self,
        *,
        end_of_turn: NotGivenOr[bool] = NOT_GIVEN,
        end_of_turn_mode: NotGivenOr[EndOfTurnMode] = NOT_GIVEN,
        end_of_turn_threshold: NotGivenOr[float] = NOT_GIVEN,
        min_turn_silence_ms: NotGivenOr[int] = NOT_GIVEN,
        max_turn_silence_ms: NotGivenOr[int] = NOT_GIVEN,
        vad_threshold: NotGivenOr[float] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        keyterms: NotGivenOr[list[str]] = NOT_GIVEN,
        smart_format: NotGivenOr[bool] = NOT_GIVEN,
        background_suppression: NotGivenOr[bool | None] = NOT_GIVEN,
    ) -> None:
        """Change settings for new streams and for open ones.

        End-of-turn settings apply to open sessions at once. The language, keyterms,
        smart_format and background_suppression are set when a session starts: open streams
        start a new session for them, after the current turn.

        Args:
            end_of_turn: Let the model detect the end of each turn.
            end_of_turn_mode: ``"min_latency"``, ``"balanced"`` or ``"max_accuracy"``.
            end_of_turn_threshold: How sure the model must be that the turn ended, 0.2 to 0.9.
            min_turn_silence_ms: The shortest pause that can end a turn, 0 to 1000 ms.
            max_turn_silence_ms: A pause this long always ends the turn, 500 to 5000 ms,
                or 0 for no limit.
            vad_threshold: How sure the model's voice detector must be that a sound is
                speech, 0.3 to 0.9.
            language: ``"en"``, ``"es"``, ``"fr"``, ``"de"``, ``"pt"``, ``"hi"``, ``"ja"``,
                ``"ko"``, ``"zh"`` or ``"auto"``.
            keyterms: The user's keyterms (merged with the session's), up to 60.
            smart_format: Written forms for money, numbers and times (English only).
            background_suppression: Suppress background voices. None resets to the API default.
        """
        session: dict[str, Any] = {}
        if is_given(language):
            session["language"] = live1_language(language)
        if is_given(smart_format):
            session["smart_format"] = smart_format
        if is_given(background_suppression):
            _check_suppression(background_suppression)
            session["background_suppression"] = background_suppression
        if is_given(keyterms):
            user_keyterms = clean_keyterms(keyterms)
            session["keyterms"] = self._merged_keyterms(user_keyterms, self._session_keyterms)
        # new streams and every open one (a stream can have its own language) must take the
        # change: check them all before changing any
        open_streams = [stream for stream in self._streams if not stream._task.done()]
        for opts in (self._opts, *(stream._opts for stream in open_streams)):
            _check_smart_format(
                session.get("smart_format", opts.smart_format),
                session.get("language", opts.language),
            )
        if is_given(keyterms):
            self._user_keyterms = user_keyterms
        if session:
            self._opts = dataclasses.replace(self._opts, **session)
            for stream in self._streams:
                stream._update_session(session)
        changes: dict[str, Any] = {
            name: value
            for name, value in (
                ("end_of_turn", end_of_turn),
                ("end_of_turn_mode", end_of_turn_mode),
                ("end_of_turn_threshold", end_of_turn_threshold),
                ("min_turn_silence_ms", min_turn_silence_ms),
                ("max_turn_silence_ms", max_turn_silence_ms),
                ("vad_threshold", vad_threshold),
            )
            if is_given(value)
        }
        if not changes:
            return
        self._opts = dataclasses.replace(self._opts, **changes)
        for stream in self._streams:
            stream._update_options(changes)

    @staticmethod
    def _merged_keyterms(user: list[str], session: list[str]) -> list[str]:
        merged = list(dict.fromkeys([*user, *session]))
        if len(merged) > _MAX_KEYTERMS:
            logger.warning(
                "AirCaps Live 1 takes up to 60 keyterms: the extra session keyterms are left out",
                extra={"keyterms": len(merged)},
            )
        return merged[:_MAX_KEYTERMS]

    def _update_session_keyterms(self, keyterms: list[str]) -> None:
        """The framework's keyterms for the session (its config and automatic detection)."""
        terms: list[str] = []
        for term in keyterms:
            try:
                terms.extend(clean_keyterms([term]))
            except ValueError:
                logger.warning("ignoring a keyterm AirCaps Live 1 does not take")
        terms = list(dict.fromkeys(terms))
        if terms == self._session_keyterms:
            return
        self._session_keyterms = terms
        merged = self._merged_keyterms(self._user_keyterms, terms)
        if merged == self._opts.keyterms:
            return
        self._opts = dataclasses.replace(self._opts, keyterms=merged)
        for stream in self._streams:
            stream._update_session({"keyterms": merged})


class SpeechStream(stt.SpeechStream):
    def __init__(
        self,
        *,
        stt: STT,
        opts: STTOptions,
        conn_options: APIConnectOptions,
        api_key: str,
        base_url: str,
        http_session: aiohttp.ClientSession,
    ) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=SAMPLE_RATE)
        # the settings for the next session, and those the open session started with
        self._opts = opts
        self._session_opts = opts
        self._api_key = api_key
        self._base_url = base_url
        self._session = http_session
        # `configure` messages for the open session
        self._control_ch = utils.aio.Chan[str]()
        self._usage_s = 0.0  # audio sent and not yet reported
        # per session: the transcript so far, and how much of it the last final covered
        self._text = ""
        self._final_length = 0
        self._last_interim = ""
        self._in_turn = False
        # a new session for changed start settings: now, or after the current turn
        self._reconnect_event = asyncio.Event()
        self._session_pending = False
        # with language "auto": the latest final's languages, most common first
        self._languages: list[str] = []

    def _update_session(self, changes: dict[str, Any]) -> None:
        """Start settings changed: they need a new session, opened between turns.

        The open session keeps its settings until it ends: it finishes transcribing the
        audio it has heard, and the new session takes the audio that follows.
        """
        self._opts = dataclasses.replace(self._opts, **changes)
        if self._in_turn:
            self._session_pending = True
        else:
            self._reconnect_event.set()

    def _update_options(self, changes: dict[str, Any]) -> None:
        self._opts = dataclasses.replace(self._opts, **changes)
        # a session that is not open yet starts with the new options
        self._control_ch.send_nowait(
            json.dumps({"type": "configure", **self._opts.end_of_turn_fields()})
        )

    async def _run(self) -> None:
        # one session after another while start settings change (update_options, keyterms)
        while await self._run_session():
            self._reconnect_event.clear()

    async def _run_session(self) -> bool:
        """Run one AirCaps Live 1 session; True when a new one is wanted."""
        # this session starts with the settings as they are now, for its lookup, its start
        # message and its transcripts; a change from here on asks for the next session
        self._reconnect_event.clear()
        opts = self._opts
        if opts.language != self._session_opts.language:
            self._languages = []
        self._session_opts = opts
        # control messages queued before this session opened are covered by its start message
        while not self._control_ch.empty():
            self._control_ch.recv_nowait()
        ws, monitor = await self._connect(opts)
        self._text, self._final_length, self._last_interim = "", 0, ""
        closing = False  # `finish` sent: the session ends with `finished`
        drain_started = asyncio.Event()
        finals_due = 0  # `finalize` messages sent and not answered yet
        answered = asyncio.Event()
        switched = asyncio.Event()  # the next session, with the new start settings, opens now

        async def send_task() -> None:
            nonlocal closing, finals_due
            loop = asyncio.get_running_loop()
            started = loop.time()
            sent_s = 0.0
            audio_bstream = utils.audio.AudioByteStream(
                sample_rate=SAMPLE_RATE, num_channels=1, samples_per_channel=_CHUNK_SAMPLES
            )
            backlog = self._take_backlog()
            switch = asyncio.ensure_future(self._reconnect_event.wait())
            recv: asyncio.Future[Any] | None = None
            try:
                while True:
                    if backlog:
                        data = backlog.pop(0)
                    elif self._reconnect_event.is_set():
                        break
                    else:
                        # the next audio, unless the start settings change first: audio not
                        # taken yet stays queued for the next session
                        recv = asyncio.ensure_future(self._input_ch.recv())
                        await asyncio.wait((recv, switch), return_when=asyncio.FIRST_COMPLETED)
                        if not recv.done():
                            await utils.aio.cancel_and_wait(recv)
                            break
                        try:
                            data = recv.result()
                        except utils.aio.ChanClosed:
                            # the end of the input: the session transcribes the rest and ends
                            closing = True
                            drain_started.set()
                            await ws.send_str(json.dumps({"type": "finish"}))
                            return
                    if isinstance(data, self._FlushSentinel):
                        frames = audio_bstream.flush()
                    else:
                        frames = audio_bstream.write(data.data.tobytes())
                    for frame in frames:
                        ahead = sent_s + frame.duration - (loop.time() - started)
                        if ahead > _MAX_BURST_S:
                            await asyncio.sleep(ahead - _MAX_BURST_S)
                        await ws.send_bytes(frame.data.tobytes())
                        sent_s += frame.duration
                        self._usage_s += frame.duration
                    if isinstance(data, self._FlushSentinel):
                        finals_due += 1
                        await ws.send_str(json.dumps({"type": "finalize"}))

                # new start settings: the session first transcribes all the audio it has heard
                # (every `finalize` sent has its final), then the framework closes it and the
                # next session takes the audio queued since
                finals_due += 1
                answered.clear()
                await ws.send_str(json.dumps({"type": "finalize"}))
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(answered.wait(), _SWITCH_FINAL_WAIT_S)
                switched.set()
            except (aiohttp.ClientError, ConnectionError) as e:
                raise APIConnectionError("AirCaps AI connection closed unexpectedly") from e
            finally:
                # a receive left waiting would take the next session's audio
                for future in (switch, recv):
                    if future is not None:
                        future.cancel()

        # a failed send of these ends nothing: the receive side reports the closed connection
        async def control_task() -> None:
            async for message in self._control_ch:
                if not closing:
                    with contextlib.suppress(aiohttp.ClientError, ConnectionError):
                        await ws.send_str(message)

        async def keepalive_task() -> None:
            while not closing:
                await asyncio.sleep(_KEEPALIVE_INTERVAL_S)
                if not closing:
                    with contextlib.suppress(aiohttp.ClientError, ConnectionError):
                        await ws.send_str(json.dumps({"type": "ping"}))

        async def recv_task() -> None:
            nonlocal finals_due
            while True:
                msg = await monitor.receive()
                if msg.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    if closing:
                        return
                    raise APIStatusError(
                        "AirCaps AI connection closed unexpectedly",
                        status_code=ws.close_code or -1,
                        body=f"{msg.data=} {msg.extra=}",
                        retryable=True,
                    )
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                try:
                    data = json.loads(msg.data)
                except ValueError:
                    logger.warning("AirCaps AI sent a message that is not JSON")
                    continue
                kind = data.get("type")
                if kind == "transcript":
                    self._mark_provider_progress()
                    self._on_transcript(data)
                    # a final answers the oldest `finalize`, unless the model ended the turn
                    if data.get("is_final") and data.get("reason", "manual") == "manual":
                        finals_due = max(0, finals_due - 1)
                        if not finals_due:
                            answered.set()
                elif kind == "finished":
                    return
                elif kind == "error":
                    raise _session_error(data, ws.close_code)
                elif kind == "session_limit":
                    # the server ends the session next; the stream then opens a new one
                    logger.warning(
                        "AirCaps AI session limit reached",
                        extra={ATTR_LK_ERROR: data.get("message")},
                    )

        try:
            # the session is over when the receive side sees `finished` after `finish`, or
            # when it has transcribed what it heard before new start settings
            switching = await self._run_connection_tasks(
                asyncio.create_task(send_task(), name="AirCaps.send"),
                asyncio.create_task(recv_task(), name="AirCaps.recv"),
                reconnect=switched,
                background=(
                    asyncio.create_task(control_task(), name="AirCaps.control"),
                    asyncio.create_task(keepalive_task(), name="AirCaps.keepalive"),
                ),
                drain_started=drain_started,
            )
        finally:
            await ws.close()
            # a turn lives in one session: one cut short ends with its text so far
            self._end_turn(self._turn_text())
        return switching

    async def _connect(
        self, opts: STTOptions
    ) -> tuple[aiohttp.ClientWebSocketResponse, utils.aio.WebSocketMonitor]:
        """Look up the session address, open the WebSocket and wait until the session is ready.

        The address is looked up before every session: it is the server with the lowest
        latency that can take a session now, and can differ from one session to the next.
        """
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "X-AirCaps-Client": "livekit",
            "X-AirCaps-Client-Version": __version__,
        }
        try:
            async with self._session.get(
                f"{self._base_url}/v1/realtime/endpoint",
                # the lookup and the session name the same language: it picks the engine
                params={"model": opts.model, "language": opts.language},
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=self._conn_options.timeout),
            ) as resp:
                text = await resp.text()
                try:
                    body = json.loads(text)
                except ValueError:
                    body = text
                if resp.status != 200:
                    raise APIStatusError(
                        f"AirCaps AI endpoint lookup failed: {_error_message(body)}",
                        status_code=resp.status,
                        body=body,
                    )
                url = body["websocket_url"]
            ws = await asyncio.wait_for(
                self._session.ws_connect(url, headers=headers, autoping=False),
                self._conn_options.timeout,
            )
        except aiohttp.WSServerHandshakeError as e:
            raise APIStatusError(
                "AirCaps AI refused the connection", status_code=e.status, body=e.message
            ) from e
        except asyncio.TimeoutError as e:
            raise APITimeoutError("AirCaps AI connection timed out") from e
        except (aiohttp.ClientError, KeyError, TypeError) as e:
            raise APIConnectionError("failed to connect to AirCaps AI") from e

        start = {
            "type": "start",
            "model": opts.model,
            "encoding": "pcm_s16le",
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            **opts.session_fields(),
        }
        if opts.end_of_turn:
            start.update(opts.end_of_turn_fields())
        monitor = utils.aio.WebSocketMonitor(
            ws, liveness_timeout=self._conn_options.liveness_timeout
        )

        async def ready() -> None:
            # status messages can come before `ready`; audio must not
            while True:
                msg = await monitor.receive()
                if msg.type != aiohttp.WSMsgType.TEXT:
                    raise APIStatusError(
                        "AirCaps AI closed the session before it was ready",
                        status_code=ws.close_code or -1,
                        retryable=True,
                    )
                data = json.loads(msg.data)
                if data.get("type") == "ready":
                    return
                if data.get("type") == "error":
                    raise _session_error(data, ws.close_code)

        try:
            await ws.send_str(json.dumps(start))
            await asyncio.wait_for(ready(), self._conn_options.timeout)
        except BaseException as e:
            await ws.close()
            if isinstance(e, asyncio.TimeoutError):
                raise APITimeoutError("AirCaps AI session was not ready in time") from e
            if isinstance(e, (aiohttp.ClientError, ConnectionError, ValueError)):
                raise APIConnectionError("AirCaps AI session failed to start") from e
            raise
        return ws, monitor

    def _take_backlog(self) -> list[Any]:
        """Take the input queued so far, keeping at most _MAX_BACKLOG_S of its newest audio."""
        queued: list[Any] = []
        while not self._input_ch.empty():
            queued.append(self._input_ch.recv_nowait())
        # walk back from the newest audio; a frame across the cutoff keeps its newest samples
        budget = round(_MAX_BACKLOG_S * SAMPLE_RATE)
        dropped_s = 0.0
        kept: list[Any] = []
        for item in reversed(queued):
            if isinstance(item, self._FlushSentinel):
                kept.append(item)
                continue
            samples = item.samples_per_channel
            if samples > budget:
                dropped_s += (samples - budget) / item.sample_rate
                if budget == 0:
                    continue
                item = rtc.AudioFrame(
                    data=item.data[(samples - budget) * item.num_channels :].tobytes(),
                    sample_rate=item.sample_rate,
                    num_channels=item.num_channels,
                    samples_per_channel=budget,
                )
                samples = budget
            budget -= samples
            kept.append(item)
        kept.reverse()
        if dropped_s:
            logger.warning(
                "dropped audio buffered while connecting to AirCaps AI",
                extra={"dropped_duration_s": dropped_s},
            )
        return kept

    def _turn_text(self) -> str:
        """The current turn's words: the transcript after the last final."""
        turn = self._text[self._final_length :].lstrip(_LEADING_PUNCTUATION).strip()
        # punctuation alone is not speech: the model can add "?" to the end of the previous
        # turn after its final
        return turn if any(c.isalnum() for c in turn) else ""

    def _on_transcript(self, data: dict[str, Any]) -> None:
        # each event carries the session's whole transcript; the characters before the last
        # final never change, so the current turn is the rest
        self._text = str(data.get("text") or "")
        if data.get("is_final") and self._session_opts.language == "auto":
            self._languages = (
                _token_language_ranking(data.get("token_languages")) or self._languages
            )
        turn = self._turn_text()
        if turn and not self._in_turn:
            self._in_turn = True
            self._event_ch.send_nowait(stt.SpeechEvent(type=stt.SpeechEventType.START_OF_SPEECH))

        if not data.get("is_final"):
            if turn and turn != self._last_interim:
                self._last_interim = turn
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.INTERIM_TRANSCRIPT,
                        alternatives=[self._speech_data(turn)],
                    )
                )
            return

        # the answer to a flush, or the model ended the turn: all of the text is final
        self._final_length = len(self._text)
        self._end_turn(turn, final=True)

    def _end_turn(self, turn: str, *, final: bool = False) -> None:
        """Send the turn's final transcript and close the turn.

        ``final`` is False for a turn cut short by its session ending: it is closed only
        when it has words. A final with no words still answers a flush.
        """
        self._last_interim = ""
        if self._usage_s:
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.RECOGNITION_USAGE,
                    recognition_usage=stt.RecognitionUsage(audio_duration=self._usage_s),
                )
            )
            self._usage_s = 0.0
        if final or turn:
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                    alternatives=[self._speech_data(turn, final=True)],
                )
            )
        if self._in_turn:
            self._in_turn = False
            self._event_ch.send_nowait(stt.SpeechEvent(type=stt.SpeechEventType.END_OF_SPEECH))
        if self._session_pending:
            # start settings changed during the turn: the new session opens now
            self._session_pending = False
            self._reconnect_event.set()

    def _speech_data(self, text: str, *, final: bool = False) -> stt.SpeechData:
        """The session's language; with "auto", the latest final's most common language
        (English until a final says), and on finals every detected language."""
        if self._session_opts.language != "auto":
            return stt.SpeechData(language=LanguageCode(self._session_opts.language), text=text)
        languages = [LanguageCode(code) for code in self._languages]
        return stt.SpeechData(
            language=languages[0] if languages else LanguageCode("en"),
            text=text,
            source_languages=languages if final and languages else None,
        )


def _error_message(body: Any) -> str:
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        return f"{error.get('code', 'error')}: {error.get('message', '')}"
    return str(body)


def _session_error(data: dict[str, Any], close_code: int | None) -> APIStatusError:
    code = str(data.get("code") or "error")
    return APIStatusError(
        f"AirCaps AI error {code}: {data.get('message', '')}",
        status_code=close_code or -1,
        body=data,
        retryable=code not in _PERMANENT_ERRORS,
    )
