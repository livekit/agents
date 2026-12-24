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
import base64
import functools
import json
import math
import os
import re
import time
import weakref
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import aiohttp

from livekit import rtc
from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    stt,
    utils,
)
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    NotGivenOr,
    TimedString,
)
from livekit.agents.utils import AudioBuffer, is_given

from ._recognize_stream import USER_AGENT, PlivoConnection
from .log import logger
from .models import STTLanguages, STTModels
from .tts import _abort, _api_errors, _open_within

# punctuation the server leaves at the start of a phrase, after a pause
_LEADING_PUNCTUATION = re.compile(r"^(?:[,.;:!?\u0964]+(?:\s+|$))+")
# the server refuses keyterms of more distinct words (HTTP 400, not retried); commas part words
_KEYTERM_WORDS = 100


@dataclass
class _STTOptions:
    model: STTModels | str
    languages: list[LanguageCode]
    sample_rate: int
    endpointing_ms: int
    utterance_end_ms: int
    punct_hold: int | None
    keyterms: list[str]


class STT(stt.STT):
    def __init__(
        self,
        *,
        model: STTModels | str = "mayna-v1",
        language: STTLanguages | str | Sequence[str] = "en",
        sample_rate: int = 16000,
        endpointing_ms: int = 200,
        utterance_end_ms: int = 1000,
        punct_hold: int | None = 0,
        keyterms: Sequence[str] = (),
        auth_id: str | None = None,
        auth_token: str | None = None,
        base_url: str = "https://api.plivo.com",
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """
        Create a new instance of Plivo STT.

        Args:
            model (STTModels | str): STT model to use. Defaults to "mayna-v1".
            language (STTLanguages | str | Sequence[str]): Language of the speech, or up to 4,
                such as ["en", "hi"]. Defaults to "en".
            sample_rate (int): Sample rate in Hz of the audio sent by a stream. Input at another
                rate is resampled. Defaults to 16000.
            endpointing_ms (int): Silence, in milliseconds, that ends a phrase. Streams only.
                Defaults to 200.
            utterance_end_ms (int): Silence after the last word, from 1000 to 5000 milliseconds,
                that ends the speech when endpointing did not. Streams only. Defaults to 1000.
            punct_hold (int | None): How long the server holds back the full stop at the end of
                a phrase. 0 sends it with the phrase; None leaves the server's default. Streams
                only. Defaults to 0.
            keyterms (Sequence[str]): Words to expect, such as names, up to 100 words in all.
                Defaults to none.
            auth_id (str | None): Plivo auth ID. If not given, it is read from the
                `PLIVO_AUTH_ID` environment variable.
            auth_token (str | None): Plivo auth token. If not given, it is read from the
                `PLIVO_AUTH_TOKEN` environment variable.
            base_url (str): Base URL of the API. Defaults to "https://api.plivo.com".
            http_session (aiohttp.ClientSession | None): Session for the HTTP and WebSocket
                requests. Defaults to the job's session.
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                manual_flush=True,
                keyterms=True,
                aligned_transcript="word",
            )
        )
        auth_id = auth_id or os.environ.get("PLIVO_AUTH_ID")
        auth_token = auth_token or os.environ.get("PLIVO_AUTH_TOKEN")
        if not auth_id or not auth_token:
            raise ValueError(
                "Plivo credentials are required: pass auth_id and auth_token, or set "
                "PLIVO_AUTH_ID and PLIVO_AUTH_TOKEN"
            )

        self._opts = _STTOptions(
            model=model,
            languages=_languages(language),
            sample_rate=sample_rate,
            endpointing_ms=endpointing_ms,
            utterance_end_ms=utterance_end_ms,
            punct_hold=punct_hold,
            keyterms=_terms(keyterms),
        )
        credentials = base64.b64encode(f"{auth_id}:{auth_token}".encode()).decode()
        self._headers = {"Authorization": f"Basic {credentials}", "User-Agent": USER_AGENT}
        self._stt_url = f"{base_url.rstrip('/')}/v1/Account/{auth_id}/STT/"
        self._session = http_session
        self._streams = weakref.WeakSet[SpeechStream]()
        # _opts.keyterms adds the session's keyterms to the user's
        self._user_keyterms = self._opts.keyterms
        self._session_keyterms: list[str] = []

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "Plivo"

    def _ensure_session(self) -> aiohttp.ClientSession:
        return self._session or utils.http_context.http_session()

    def _options(self, language: NotGivenOr[str | Sequence[str]]) -> _STTOptions:
        if is_given(language):
            return replace(self._opts, languages=_languages(language))
        return replace(self._opts)

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str | Sequence[str]] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        opts = self._options(language)
        timeout = conn_options.timeout
        if not timeout:  # aiohttp takes 0 as no limit
            raise APITimeoutError()
        with _api_errors():
            request = functools.partial(
                self._ensure_session().post,
                self._stt_url,
                params={"model": opts.model, **_language_params(opts.languages), **_keyterm(opts)},
                headers={**self._headers, "Content-Type": "audio/wav"},
                data=rtc.combine_audio_frames(buffer).to_wav_bytes(),
                timeout=aiohttp.ClientTimeout(total=None, connect=timeout, sock_read=timeout),
            )
            # own task and no `async with resp`, as in the TTS: Python 3.10 drops the caller's cancel.
            # No limit of its own: the request's connect and sock_read timeouts bound it
            resp = await _open_within(math.inf, request, aiohttp.ClientResponse.close)
            try:
                body = (await resp.content.read()).decode(errors="replace")
            finally:
                resp.release()

        try:
            result = json.loads(body)
        except json.JSONDecodeError:
            result = None
        if not isinstance(result, dict):
            result = {}
        request_id = result.get("request_id") or resp.headers.get("api-id") or ""
        if resp.status != 200:
            raise APIStatusError(
                f"Plivo error {result.get('code')}: {result.get('error')}"
                if result
                else f"Plivo error: HTTP {resp.status}",  # such as a proxy's HTML page
                status_code=resp.status,
                request_id=request_id,
                body=body,
            )
        if not result:
            raise APIConnectionError("Plivo returned an unreadable response")

        channels = result.get("channels")
        channel = channels[0] if isinstance(channels, list) and channels else {}
        found = result.get("language")
        if not found or found == "multi":  # a list's request names no one language
            found = opts.languages[0]
        data = _speech_data(channel, found, offset=0.0)
        data.end_time = result.get("duration") or 0.0
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id=request_id,
            alternatives=[data],
        )

    def stream(
        self,
        *,
        language: NotGivenOr[str | Sequence[str]] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        stream = SpeechStream(stt=self, opts=self._options(language), conn_options=conn_options)
        self._streams.add(stream)
        return stream

    def update_options(
        self,
        *,
        model: NotGivenOr[STTModels | str] = NOT_GIVEN,
        language: NotGivenOr[STTLanguages | str | Sequence[str]] = NOT_GIVEN,
        endpointing_ms: NotGivenOr[int] = NOT_GIVEN,
        punct_hold: NotGivenOr[int | None] = NOT_GIVEN,
        keyterms: NotGivenOr[Sequence[str]] = NOT_GIVEN,
    ) -> None:
        """
        Update the STT options, also of the open streams, which reconnect after the text of the
        audio already given to them, once the speech in progress ends.

        An option that is not given keeps its value. See the constructor for the options.
        """
        user_keyterms = _terms(keyterms) if is_given(keyterms) else self._user_keyterms
        if is_given(keyterms):
            keyterms = _merge_keyterms(user_keyterms, self._session_keyterms)
        _update(self._opts, model, language, endpointing_ms, punct_hold, keyterms)
        self._user_keyterms = user_keyterms
        for stream in self._streams:
            stream.update_options(
                model=model,
                language=language,
                endpointing_ms=endpointing_ms,
                punct_hold=punct_hold,
                keyterms=keyterms,
            )

    def _update_session_keyterms(self, keyterms: list[str]) -> None:
        if keyterms == self._session_keyterms:
            return
        self._session_keyterms = list(keyterms)
        merged = _merge_keyterms(self._user_keyterms, keyterms)
        if merged == self._opts.keyterms:  # no reconnect for nothing
            return
        self._opts.keyterms = merged
        for stream in self._streams:
            stream.update_options(keyterms=self._opts.keyterms)

    async def aclose(self) -> None:
        """Close the open streams; the HTTP session is the caller's or the job's."""
        streams = list(self._streams)
        await asyncio.gather(*(stream.aclose() for stream in streams), return_exceptions=True)


def _languages(language: str | Sequence[str]) -> list[LanguageCode]:
    codes = [language] if isinstance(language, str) else list(language)
    if not 1 <= len(codes) <= 4 or any(code.lower() == "multi" for code in codes):
        raise ValueError("language takes one language or a list of up to 4: no automatic detection")
    return [LanguageCode(code) for code in codes]


def _language_params(languages: list[LanguageCode]) -> dict[str, str]:
    if len(languages) == 1:
        return {"language": languages[0]}
    return {"language": "multi", "languages": ",".join(languages)}


def _terms(keyterms: Sequence[str]) -> list[str]:
    return [keyterms] if isinstance(keyterms, str) else list(keyterms)  # not one per letter


def _merge_keyterms(user: list[str], session: list[str]) -> list[str]:
    """The user's keyterms, then the session's that keep the words within the server's limit."""
    merged = list(dict.fromkeys(user))
    words = {word for term in merged for word in term.replace(",", " ").split()}
    for term in dict.fromkeys(session):
        term_words = set(term.replace(",", " ").split())
        if term not in merged and len(words | term_words) <= _KEYTERM_WORDS:
            merged.append(term)
            words |= term_words
    return merged


def _keyterm(opts: _STTOptions) -> dict[str, str]:
    return {"keyterm": ",".join(opts.keyterms)} if opts.keyterms else {}


def _update(
    opts: _STTOptions,
    model: NotGivenOr[str],
    language: NotGivenOr[str | Sequence[str]],
    endpointing_ms: NotGivenOr[int],
    punct_hold: NotGivenOr[int | None],
    keyterms: NotGivenOr[Sequence[str]],
) -> None:
    languages = _languages(language) if is_given(language) else opts.languages  # may raise: first
    if is_given(model):
        opts.model = model
    opts.languages = languages
    if is_given(endpointing_ms):
        opts.endpointing_ms = endpointing_ms
    if is_given(punct_hold):
        opts.punct_hold = punct_hold
    if is_given(keyterms):
        opts.keyterms = _terms(keyterms)


def _speech_data(alternative: dict[str, Any], language: str, *, offset: float) -> stt.SpeechData:
    """Read a transcript of the stream's `alternatives` or of the batch response's `channels`."""
    words = [
        TimedString(
            word.get("punctuated_word") or word.get("word") or "",
            start_time=(word.get("start") or 0.0) + offset,
            end_time=(word.get("end") or 0.0) + offset,
            confidence=word.get("confidence") or 0.0,
            start_time_offset=offset,
        )
        for word in alternative.get("words") or []
    ]
    spans = [span for span in alternative.get("language_spans") or [] if isinstance(span, dict)]
    # as the text's leading punctuation
    while words and not any(char.isalnum() for char in words[0]):
        words.pop(0)
    return stt.SpeechData(
        language=LanguageCode(language),
        text=_LEADING_PUNCTUATION.sub("", alternative.get("transcript") or ""),
        confidence=alternative.get("confidence") or 0.0,
        words=words or None,
        # language=multi: the text cut where the language changes, in order
        source_languages=[LanguageCode(span.get("language") or "") for span in spans] or None,
        source_texts=[span.get("transcript") or "" for span in spans] or None,
    )


class SpeechStream(PlivoConnection):
    """Recognize streamed audio with the Realtime API, one WebSocket connection per stream."""

    def __init__(self, *, stt: STT, opts: _STTOptions, conn_options: APIConnectOptions) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=opts.sample_rate)
        self._plivo = stt
        self._opts = opts

    def update_options(
        self,
        *,
        model: NotGivenOr[STTModels | str] = NOT_GIVEN,
        language: NotGivenOr[STTLanguages | str | Sequence[str]] = NOT_GIVEN,
        endpointing_ms: NotGivenOr[int] = NOT_GIVEN,
        punct_hold: NotGivenOr[int | None] = NOT_GIVEN,
        keyterms: NotGivenOr[Sequence[str]] = NOT_GIVEN,
    ) -> None:
        """Update the options of this stream, which reconnects once the speech ends. See STT."""
        _update(self._opts, model, language, endpointing_ms, punct_hold, keyterms)
        self._request_reconnect()

    async def _connect(self) -> aiohttp.ClientWebSocketResponse:
        params: dict[str, str | int] = {
            "model": self._opts.model,
            **_language_params(self._opts.languages),
            "encoding": "linear16",
            "sample_rate": self._opts.sample_rate,
            "interim_results": "true",
            "vad_events": "true",
            "endpointing": self._opts.endpointing_ms,
            "utterance_end_ms": self._opts.utterance_end_ms,
            **_keyterm(self._opts),
        }
        if self._opts.punct_hold is not None:
            params["punct_hold"] = self._opts.punct_hold
        # update_options changes the options while this connection still sends its last text
        self._language = self._opts.languages[0]
        started = time.perf_counter()
        with _api_errors():
            opening = functools.partial(
                self._plivo._ensure_session().ws_connect,
                f"{self._plivo._stt_url.replace('http', 'ws', 1)}Realtime/",
                params=params,
                headers=self._plivo._headers,
                autoping=False,  # WebSocketMonitor answers pings and finds a dead connection
            )
            try:
                ws = await _open_within(self._conn_options.timeout, opening, _abort)
            except aiohttp.WSServerHandshakeError as e:
                request_id = e.headers.get("api-id") if e.headers else None
                # aiohttp drops the body of a refused handshake, and the server's reason with it
                raise APIStatusError(
                    f"Plivo refused the stream with HTTP {e.status}: check the credentials (401) "
                    "or the options (400), or quote the request ID to Plivo support",
                    status_code=e.status,
                    request_id=request_id,
                ) from None
        self._report_connection_acquired(time.perf_counter() - started, False)
        logger.debug(
            "Plivo STT connection opened",
            extra={"plivo_api_id": ws._response.headers.get("api-id")},
        )
        return ws

    def _on_event(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "SpeechStarted":
            self._mark_provider_progress()
            self._set_speaking(True)
        elif kind == "Results":
            self._mark_provider_progress()
            self._request_id = (event.get("metadata") or {}).get("request_id") or self._request_id
            alternatives = (event.get("channel") or {}).get("alternatives") or [{}]
            alternative = alternatives[0]
            languages = alternative.get("languages")  # sent for a language list
            data = _speech_data(
                alternative,
                languages[0] if languages else self._language,
                offset=self.start_time_offset,
            )
            data.start_time = (event.get("start") or 0.0) + self.start_time_offset
            data.end_time = data.start_time + (event.get("duration") or 0.0)
            # no letter or digit: nothing, or a full stop that follows its phrase. Kept as the
            # answer to a Finalize, which a flush waits for
            spoken = any(char.isalnum() for char in data.text)
            if spoken:
                self._set_speaking(True)
            if spoken and event.get("is_final"):
                self._final_alternatives = [data]
            if spoken or (event.get("is_final") and event.get("from_finalize")):
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.FINAL_TRANSCRIPT
                        if event.get("is_final")
                        else stt.SpeechEventType.INTERIM_TRANSCRIPT,
                        request_id=self._request_id,
                        alternatives=[data],
                    )
                )
            if event.get("speech_final"):
                self._set_speaking(False)
        elif kind == "UtteranceEnd":
            self._mark_provider_progress()
            last_word_end = event.get("last_word_end") or 0.0
            end = stt.SpeechData(
                language=LanguageCode(self._language),
                text="",
                end_time=self.start_time_offset + last_word_end,
            )
            self._set_speaking(False, [end] if last_word_end > 0 else None)
        elif kind == "Metadata":
            self._request_id = event.get("request_id") or self._request_id
            self._report_total_usage(event.get("duration"))
        elif kind == "error":
            self._error = event
            logger.warning("Plivo STT error event", extra={"plivo_error_code": event.get("code")})
