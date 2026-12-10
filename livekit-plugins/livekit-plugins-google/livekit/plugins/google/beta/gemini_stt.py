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
import difflib
import json
import os
import re
from dataclasses import dataclass, replace
from typing import Any, Literal

from websockets.exceptions import ConnectionClosed

from google.genai import Client, types
from google.genai.errors import APIError, ClientError, ServerError
from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    LanguageCode,
    stt,
    utils,
)
from livekit.agents.types import (
    NOT_GIVEN,
    NotGivenOr,
)
from livekit.agents.utils import is_given
from livekit.agents.utils.aio.websocket import WebSocketCloseError

from ..log import logger

# Must be a Live-capable model: the plain chat models (e.g. gemini-2.5-flash) are
# rejected by the Live endpoint with "not supported for bidiGenerateContent".
DEFAULT_MODEL = "gemini-3.5-transcribe-live"
DEFAULT_SAMPLE_RATE = 16000

GeminiSTTModels = Literal[
    "gemini-transcribe-live-1",
    "gemini-3.5-transcribe-live",
]

TranscriptionMode = Literal["verbatim", "smart"]

# google-genai defaults the Gemini API to v1, where Live transcription isn't served: a
# connect there fails with a bare 404 on the websocket handshake.
GEMINI_API_VERSION = "v1beta"

# Usage is reported at each final, and also once this much audio goes unreported, so a
# long stretch without a final (silence before the session ends) isn't held back until
# teardown, when the session may no longer be listening for metrics.
MAX_UNREPORTED_AUDIO = 5.0


def _is_session_duration_close(e: BaseException) -> bool:
    """True when the socket closed because a session hit its duration cap.

    Live transcription sessions stream for up to 10 minutes, then the server sends a
    GoAway and closes with 1008. The retry layer above reconnects within ~0.1s and
    events keep flowing until the actual close, so this is routine rather than a
    failure and shouldn't be logged as one every ten minutes.
    """
    text = str(e)
    return "GoAway" in text or "session duration" in text


# Sentence punctuation and quotes only: symbols such as "+", "#" and "-" change what a
# word means ("C++" vs "C#", "-5" vs "5"), so they stay part of it.
_SENTENCE_PUNCTUATION = ".,;:!?\"'()[]\u3001\u3002\uff01\uff0c\uff1a\uff1b\uff1f"

# Scripts written without spaces between words (CJK ideographs, kana, Thai, and their
# punctuation) are diffed character by character; everything else word by word.
_UNSPACED = (
    "\u0e00-\u0e7f"  # Thai
    "\u3000-\u303f"  # CJK punctuation
    "\u3040-\u30ff"  # hiragana, katakana
    "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"  # CJK ideographs
    "\uff00-\uffef"  # fullwidth forms
)
# Thai vowel and tone marks combine with the letter before them, so they stay on it
_THAI_MARKS = "\u0e31\u0e34-\u0e3a\u0e47-\u0e4e"
# a fullwidth number is one token, so editing a digit reports the whole number
_FULLWIDTH_NUMBER = "[\uff0b\uff0d]?[\uff10-\uff19]+(?:[\uff0c\uff0e][\uff10-\uff19]+)*"
_TOKEN = re.compile(f"{_FULLWIDTH_NUMBER}|[{_UNSPACED}][{_THAI_MARKS}]*|[^\\s{_UNSPACED}]+")


def _is_thai_letter(char: str) -> bool:
    return "\u0e01" <= char <= "\u0e4e"


def _word_key(word: str) -> str:
    # the model re-punctuates and re-cases as the document grows ("flight." becomes
    # "flight to Paris."), so words are matched without either
    return word.strip(_SENTENCE_PUNCTUATION).casefold()


def _smart_turn_text(previous: str, document: str) -> str:
    """The text a smart-mode document gained in the latest turn.

    In smart mode every finalized ``input_transcription`` is the whole document so far,
    not the turn, and a voice edit can rewrite earlier text. A turn-based STT can only
    report what changed, so this diffs the two documents token by token (words, or
    characters in unspaced scripts) and returns the inserted and replacement text, as
    written in the new document. An edit that only deleted text adds nothing.
    """
    old = [_word_key(m.group()) for m in _TOKEN.finditer(previous)]
    new = list(_TOKEN.finditer(document))
    matcher = difflib.SequenceMatcher(a=old, b=[_word_key(m.group()) for m in new], autojunk=False)
    changed = []
    for tag, _, _, j1, j2 in matcher.get_opcodes():
        if tag not in ("insert", "replace"):
            continue
        start, end = new[j1].start(), new[j2 - 1].end()
        if tag == "replace" and any(map(_is_thai_letter, document[start:end])):
            # Thai has no spaces between words, so a rewritten syllable alone isn't
            # readable: report the whole run of Thai around it
            while start > 0 and _is_thai_letter(document[start - 1]):
                start -= 1
            while end < len(document) and _is_thai_letter(document[end]):
                end += 1
        changed.append(document[start:end])
    return " ".join(changed)


@dataclass
class _STTOptions:
    model: str
    language: LanguageCode | str | None
    language_codes: list[str] | None
    custom_vocabulary: list[str] | None
    sample_rate: int
    mode: TranscriptionMode | None = None


def _build_client(
    *,
    api_key: str | None,
    vertexai: bool | None,
    credentials: Any | None,
    credentials_path: str | None,
    project: str | None,
    location: str | None,
    http_options: Any | None,
) -> Client:
    creds = None
    if credentials:
        if isinstance(credentials, str):
            from google.oauth2 import service_account

            json_account_info = json.loads(credentials)
            project = project or json_account_info.get("project_id")
            creds = service_account.Credentials.from_service_account_info(  # type: ignore[no-untyped-call]
                json_account_info,
                scopes=["https://www.googleapis.com/auth/cloud-platform"],
            )
        else:
            creds = credentials
    elif credentials_path:
        from google.oauth2 import service_account

        with open(credentials_path) as f:
            json_account_info = json.load(f)
            project = project or json_account_info.get("project_id")
        creds = service_account.Credentials.from_service_account_file(  # type: ignore[no-untyped-call]
            credentials_path,
            scopes=["https://www.googleapis.com/auth/cloud-platform"],
        )

    is_enterprise = vertexai
    if is_enterprise is None:
        if api_key is not None:
            is_enterprise = False
        elif creds or project or location:
            is_enterprise = True

    client_kwargs: dict[str, Any] = {"api_key": api_key, "http_options": http_options}
    if is_enterprise:
        client_kwargs["enterprise"] = True
        if project:
            client_kwargs["project"] = project
        client_kwargs["location"] = location or "global"
        if creds:
            client_kwargs["credentials"] = creds

    client = Client(**client_kwargs)
    # The SDK can also pick Vertex from the environment (GOOGLE_GENAI_USE_VERTEXAI), so the
    # client says which backend it chose; Vertex builds its own versioned path. A version
    # the caller chose wins: in http_options, or GOOGLE_GENAI_API_VERSION (a blank one
    # leaves the SDK on v1, so it doesn't count).
    options = types.HttpOptions.model_validate(http_options or {})
    if (
        not client.vertexai
        and not options.api_version
        and not os.environ.get("GOOGLE_GENAI_API_VERSION")
    ):
        client_kwargs["http_options"] = options.model_copy(
            update={"api_version": GEMINI_API_VERSION}
        )
        client = Client(**client_kwargs)
    return client


class STT(stt.STT):
    def __init__(
        self,
        *,
        model: GeminiSTTModels | str = DEFAULT_MODEL,
        language: LanguageCode | str | None = "en-US",
        language_codes: list[str] | None = None,
        custom_vocabulary: list[str] | None = None,
        mode: TranscriptionMode | None = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        vertexai: NotGivenOr[bool] = NOT_GIVEN,
        credentials: Any | None = None,
        credentials_path: str | None = None,
        project: NotGivenOr[str] = NOT_GIVEN,
        location: NotGivenOr[str] = NOT_GIVEN,
        http_options: Any | None = None,
    ) -> None:
        """Create a new instance of Gemini STT.

        Args:
            model: Live-capable Gemini transcription model, e.g.
                "gemini-transcribe-live-1" or "gemini-3.5-transcribe-live". Defaults to
                "gemini-3.5-transcribe-live". Plain chat models are not accepted by the
                Live endpoint.
            language: Target language BCP-47 code or LanguageCode. Defaults to "en-US".
            language_codes: BCP-47 codes for the languages in the audio. Omit, or pass an
                empty list, to let the model detect the language.
            custom_vocabulary: Up to 1000 terms that bias recognition -- names, acronyms
                and jargon the model would otherwise mishear.
            mode: "verbatim" transcribes exactly what was said, disfluencies included.
                "smart" returns a cleaned-up transcript with fillers and false starts
                removed, and turns on voice editing ("actually, change Paris to Rome").
                Unset leaves it to the model, which defaults to verbatim. In smart mode
                each final from the model is the whole document so far, so this STT
                reports the words the turn added or rewrote, and puts the full document
                in the final's ``metadata["document"]``. An edit that only deletes text
                arrives as a final with empty text and the new document. The document
                starts over when the Live session reconnects, e.g. at its duration limit.
            sample_rate: Sample rate in Hz. Defaults to 16000.
            api_key: Optional Gemini API key. If not set, uses environment variables.
            vertexai: Whether to use Vertex AI backend.
            credentials: Service account credentials object or JSON string.
            credentials_path: Path to service account credentials JSON file.
            project: Google Cloud project ID (required for Vertex AI).
            location: Google Cloud region (e.g. "us-central1").
            http_options: Optional HTTP options for Client.
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                offline_recognize=False,
            )
        )

        lang_code = LanguageCode(language) if language is not None else None

        self._opts = _STTOptions(
            model=model,
            language=lang_code,
            language_codes=language_codes,
            custom_vocabulary=custom_vocabulary,
            sample_rate=sample_rate,
            mode=mode,
        )

        # one client for every stream, rather than one per connection
        self._client = _build_client(
            api_key=api_key if is_given(api_key) else None,
            vertexai=vertexai if is_given(vertexai) else None,
            credentials=credentials,
            credentials_path=credentials_path,
            project=project if is_given(project) else None,
            location=location if is_given(location) else None,
            http_options=http_options,
        )

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "google"

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> RecognizeStream:
        opts = self._opts
        if is_given(language):
            opts = replace(self._opts, language=LanguageCode(language))

        return RecognizeStream(stt=self, opts=opts, conn_options=conn_options)

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.SpeechEvent:
        raise NotImplementedError("Gemini STT only supports streaming recognition")

    async def aclose(self) -> None:
        await self._client.aio.aclose()
        await super().aclose()


class RecognizeStream(stt.RecognizeStream):
    def __init__(
        self,
        *,
        stt: STT,
        opts: _STTOptions,
        conn_options: APIConnectOptions,
    ) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=opts.sample_rate)
        self._client = stt._client
        self._opts = opts
        # seconds of audio sent since the last RECOGNITION_USAGE event
        self._unreported_audio = 0.0
        # smart mode: the last document final, to work out what the next turn changed.
        # Kept here rather than in _receive_loop, which runs once per turn.
        self._document = ""

    def _report_usage(self) -> None:
        """Report the audio sent since the last report, once per turn rather than per frame.

        Live transcription returns no token counts, so usage is the audio duration.
        """
        if self._unreported_audio <= 0:
            return
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=stt.SpeechEventType.RECOGNITION_USAGE,
                alternatives=[],
                recognition_usage=stt.RecognitionUsage(audio_duration=self._unreported_audio),
            )
        )
        self._unreported_audio = 0.0

    async def _run(self) -> None:
        lang_codes = self._opts.language_codes
        if lang_codes is None and self._opts.language:
            lang_codes = [str(self._opts.language)]

        # An empty list means "detect the language", per
        # https://ai.google.dev/gemini-api/docs/live-api/live-transcribe
        # Both backends accept these -- verified against gemini-3.5-transcribe-live on the
        # Gemini Developer API, which takes them the same as Vertex.
        input_audio_transcription = types.AudioTranscriptionConfig(
            language_codes=lang_codes or [],
            custom_vocabulary=self._opts.custom_vocabulary or None,
            mode=(
                types.AudioTranscriptionConfigMode(self._opts.mode.upper())
                if self._opts.mode
                else None
            ),
        )

        config = types.LiveConnectConfig(
            response_modalities=["TEXT"],
            input_audio_transcription=input_audio_transcription,
        )

        # a new Live session starts a new smart-mode document
        self._document = ""
        try:
            async with self._client.aio.live.connect(
                model=self._opts.model, config=config
            ) as session:
                drain_started = asyncio.Event()
                final_required = asyncio.Event()

                async def send() -> None:
                    await self._send_loop(session)
                    drain_started.set()
                    await session.send_realtime_input(audio_stream_end=True)

                async def receive() -> None:
                    while True:
                        completed = await self._receive_loop(session, final_required=final_required)
                        if not completed:
                            raise APIConnectionError("Gemini STT connection closed unexpectedly")

                try:
                    await self._run_connection_tasks(
                        asyncio.create_task(send()),
                        asyncio.create_task(receive()),
                        drain_started=drain_started,
                        require_completion=final_required,
                        drain_quiet_timeout=2.0,
                    )
                finally:
                    # audio after the last final, e.g. trailing silence or a dropped session
                    self._report_usage()

        # Provider errors can quote the audio payload or transcript, so the text is logged
        # as a redactable attribute and kept out of the raised message, whose body the
        # framework interpolates into its retry log (see REVIEW.md).
        except (ClientError, ServerError, APIError, ConnectionClosed) as e:
            log = logger.debug if _is_session_duration_close(e) else logger.warning
            log(
                "Gemini STT request failed",
                extra={"error_type": type(e).__name__, "lk.pii.error": str(e)},
            )
            code = (e.rcvd.code if e.rcvd else 1006) if isinstance(e, ConnectionClosed) else e.code
            if code >= 1000:
                error = WebSocketCloseError(code, None)
                if _is_session_duration_close(e):
                    error.retryable = True
                raise error from None
            raise APIStatusError(
                message=f"Gemini STT request failed ({type(e).__name__})",
                status_code=code,
                body=None,
            ) from None
        except asyncio.CancelledError:
            raise
        except (APIConnectionError, APIStatusError):
            # livekit errors from the connection tasks keep their type and retry policy
            raise
        except Exception as e:
            log = logger.debug if _is_session_duration_close(e) else logger.warning
            log(
                "Gemini STT connection failed",
                extra={"error_type": type(e).__name__, "lk.pii.error": str(e)},
            )
            raise APIConnectionError(f"Gemini STT connection failed ({type(e).__name__})") from None

    async def _send_loop(self, session: Any) -> None:
        sample_rate = self._opts.sample_rate

        async for data in self._input_ch:
            if isinstance(data, rtc.AudioFrame):
                pcm_data = data.data.tobytes()
                if pcm_data:
                    await session.send_realtime_input(
                        audio=types.Blob(
                            data=pcm_data,
                            mime_type=f"audio/pcm;rate={sample_rate}",
                        )
                    )
                    self._unreported_audio += data.duration
                    if self._unreported_audio >= MAX_UNREPORTED_AUDIO:
                        self._report_usage()
            elif isinstance(data, self._FlushSentinel):
                pass

    def _send(
        self,
        event_type: stt.SpeechEventType,
        text: str,
        language: LanguageCode,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=event_type,
                alternatives=[
                    stt.SpeechData(language=language, text=text, confidence=1.0, metadata=metadata)
                ],
            )
        )
        if event_type == stt.SpeechEventType.FINAL_TRANSCRIPT:
            self._report_usage()

    async def _receive_loop(
        self, session: Any, *, final_required: asyncio.Event | None = None
    ) -> bool:
        default_lang = (
            self._opts.language
            if isinstance(self._opts.language, LanguageCode)
            else LanguageCode(str(self._opts.language or "en-US"))
        )
        # Both streams carry a complete hypothesis, not deltas -- neither is accumulated:
        #   interim_input_transcription - speculative, resent in full while the user speaks
        #   input_transcription - the finalized, authoritative transcript, emitted once the
        #     speech turn ends. One per turn, so a session yields several.
        # See https://ai.google.dev/gemini-api/docs/live-api/live-transcribe
        # In smart mode each final is the whole document so far (voice editing), so the
        # last one is kept (self._document) to work out what the next turn changed.
        smart = self._opts.mode == "smart"
        pending_interim = ""
        lang = default_lang

        completed = False
        try:
            turn = session.receive()
            async for message in turn:
                sc = getattr(message, "server_content", None)
                if not sc:
                    continue

                # interim first: when a message carries both, the final supersedes it
                if interim := getattr(sc, "interim_input_transcription", None):
                    completed = False
                    self._mark_provider_progress()
                    if code := getattr(interim, "language_code", None):
                        lang = LanguageCode(code)
                    if text := (interim.text or "").strip():
                        if final_required is not None:
                            final_required.set()
                        pending_interim = text
                        self._send(stt.SpeechEventType.INTERIM_TRANSCRIPT, text, lang)

                if transcription := getattr(sc, "input_transcription", None):
                    if final_required is not None:
                        final_required.clear()
                    completed = False
                    self._mark_provider_progress()
                    if code := getattr(transcription, "language_code", None):
                        # the model detects the language when no hints are configured
                        lang = LanguageCode(code)
                    text = (transcription.text or "").strip()
                    metadata = None
                    if smart:
                        # a voice edit that clears the document leaves `text` unset
                        metadata = {"document": text}
                        previous, self._document = self._document, text
                        text = _smart_turn_text(previous, text)
                        # the interim was the spoken instruction, not the result
                        pending_interim = ""
                        if not text and self._document != previous:
                            # An edit that only deleted text still changed the document,
                            # so it's delivered as an empty final. The empty interim first
                            # clears the spoken instruction, which a consumer would
                            # otherwise commit as the user's turn.
                            self._send(stt.SpeechEventType.INTERIM_TRANSCRIPT, "", lang)
                            self._send(stt.SpeechEventType.FINAL_TRANSCRIPT, "", lang, metadata)
                            lang = default_lang
                        elif not text:
                            # an unchanged document: the edit was discarded, so only the
                            # spoken instruction is cleared
                            self._send(stt.SpeechEventType.INTERIM_TRANSCRIPT, "", lang)
                    if text:
                        pending_interim = ""
                        self._send(stt.SpeechEventType.FINAL_TRANSCRIPT, text, lang, metadata)
                        lang = default_lang

                # a turn that produced only interims would otherwise be dropped. Not in
                # smart mode: there the interim is the spoken instruction ("delete that"),
                # and the document final carries the result.
                if getattr(sc, "generation_complete", False) or getattr(sc, "turn_complete", False):
                    if final_required is not None:
                        final_required.clear()
                    completed = True
                    self._mark_provider_progress()
                    if pending_interim and not smart:
                        self._send(stt.SpeechEventType.FINAL_TRANSCRIPT, pending_interim, lang)
                    elif pending_interim:
                        # A smart turn that ended without a document final (an edit the
                        # model discarded) leaves its instruction as the last interim,
                        # which a manual commit would send as the user's turn. Clear it.
                        self._send(stt.SpeechEventType.INTERIM_TRANSCRIPT, "", lang)
                    pending_interim = ""
                    lang = default_lang

            return completed

        except APIError as e:
            # Provider errors can quote the audio payload or transcript, so the text stays
            # out of the message body (see REVIEW.md).
            if getattr(e, "code", None) == 1000 or "1000" in str(e):
                logger.debug("Gemini ASR session closed normally", extra={"lk.pii.error": str(e)})
                return completed
            elif _is_session_duration_close(e):
                logger.debug(
                    "Gemini ASR session reached its duration limit, reconnecting",
                    extra={"lk.pii.error": str(e)},
                )
                raise
            else:
                logger.warning("Gemini ASR receive error", extra={"lk.pii.error": str(e)})
                raise
        except Exception as e:
            logger.debug("Gemini ASR receive loop ended", extra={"lk.pii.error": str(e)})
            raise
