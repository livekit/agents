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
import base64
import difflib
import json
import os
import re
import unicodedata
import weakref
from dataclasses import dataclass, replace
from typing import Any, Literal

from websockets.exceptions import ConnectionClosed

from google.genai import Client, _interactions as interactions_errors, types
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
    vad,
)
from livekit.agents.types import (
    NOT_GIVEN,
    NotGivenOr,
    TimedString,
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
    "gemini-transcribe-1",
    "gemini-3.5-transcribe-live",
]

TranscriptionMode = Literal["verbatim", "smart"]

# Models that transcribe a whole clip in one request through the Interactions API
# rather than over a Live session. They only support recognize(); an AgentSession with a
# VAD wraps them in stt.StreamAdapter itself.
UNARY_MODELS: frozenset[str] = frozenset({"gemini-transcribe-1"})

# Vertex serves these models in the "us" and "eu" multi-regions, not in "global";
# gemini-3.5-transcribe-live is also served in "global", which stays the default.
# https://docs.cloud.google.com/gemini/platform/models/gemini/transcribe-1#regional-availability
US_EU_MODELS: frozenset[str] = frozenset({"gemini-transcribe-1", "gemini-transcribe-live-1"})

# Diarization covers at most 15 minutes per request. Plain transcription and word
# timestamps go to 8 hours, but audio here is sent inline, and an inline request is capped
# at 100 MB (about 39 minutes of 16 kHz mono once base64 encoded), so that cap binds first.
# Both are checked up front, so an oversized clip fails with a hint to split it.
# https://ai.google.dev/gemini-api/docs/transcribe#limitations
# https://ai.google.dev/gemini-api/docs/file-input-methods
MAX_DIARIZATION_DURATION = 15 * 60.0
MAX_INLINE_REQUEST_BYTES = 100 * 1000 * 1000

# google-genai defaults the Gemini API to v1, where Live transcription isn't served: a
# connect there fails with a bare 404 on the websocket handshake.
GEMINI_API_VERSION = "v1beta"

# Usage is reported at each final, and also once this much audio goes unreported, so a
# long stretch without a final (silence before the session ends) isn't held back until
# teardown, when the session may no longer be listening for metrics.
MAX_UNREPORTED_AUDIO = 5.0
# the Live API and gemini-transcribe-1 take up to 1000 custom vocabulary terms
MAX_CUSTOM_VOCABULARY = 1000


def _is_unary_model(model: str) -> bool:
    return model.removeprefix("models/") in UNARY_MODELS


def _default_vertex_location(model: str) -> str:
    """The Vertex location to fall back on when the caller doesn't pass one.

    GOOGLE_CLOUD_LOCATION is shared with other Google clients (often "global" or
    "us-central1" for the Gemini LLM), so for the us/eu-only models it's used only when it
    names one of those multi-regions.
    """
    env_location = os.environ.get("GOOGLE_CLOUD_LOCATION")
    if model.removeprefix("models/") in US_EU_MODELS:
        return env_location if env_location in ("us", "eu") else "us"
    return env_location or "global"


def _parse_offset(offset: str | None) -> NotGivenOr[float]:
    """Parse a protobuf Duration string such as "1.250s" into seconds."""
    if not offset:
        return NOT_GIVEN
    try:
        return float(offset.removesuffix("s"))
    except ValueError:
        return NOT_GIVEN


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

# Thai, Lao, Burmese and Khmer: alphabets written without spaces between words
_ABUGIDAS = "\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff"
# Scripts written without spaces between words (CJK ideographs, kana, the alphabets
# above, and their punctuation) are diffed character by character; everything else word
# by word.
_UNSPACED = (
    _ABUGIDAS + "\u3000-\u303f"  # CJK punctuation
    "\u3040-\u30ff"  # hiragana, katakana
    "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"  # CJK ideographs
    "\uff00-\uffef"  # fullwidth forms
)
# In those alphabets vowel signs and tone marks combine with the letter before them, and
# a virama (Burmese, Khmer) stacks the next consonant under it, so a token is the letter
# with all of these
_ABUGIDA_MARKS = "".join(
    re.escape(chr(c))
    for lo, hi in ((0x0E00, 0x0EFF), (0x1000, 0x109F), (0x1780, 0x17FF))
    for c in range(lo, hi + 1)
    if unicodedata.category(chr(c)) in ("Mn", "Mc")
)
_VIRAMAS = "\u1039\u17d2"
# a fullwidth number is one token, so editing a digit reports the whole number. A comma
# joins it only as a thousands separator (followed by exactly three digits); otherwise
# it separates list items
_FULLWIDTH_NUMBER = (
    "[\uff0b\uff0d]?[\uff10-\uff19]+"
    "(?:\uff0c[\uff10-\uff19]{3}(?![\uff10-\uff19]))*"
    "(?:\uff0e[\uff10-\uff19]+)?"
)
# the same for numbers in Thai, Lao, Burmese and Khmer digits, which would otherwise be
# split per digit like the letters around them
_LOCAL_DIGITS = "\u0e50-\u0e59\u0ed0-\u0ed9\u1040-\u1049\u1090-\u1099\u17e0-\u17e9"
_LOCAL_NUMBER = (
    f"[{_LOCAL_DIGITS}]+(?:,[{_LOCAL_DIGITS}]{{3}}(?![{_LOCAL_DIGITS}]))*(?:\\.[{_LOCAL_DIGITS}]+)?"
)
_TOKEN = re.compile(
    f"{_FULLWIDTH_NUMBER}|{_LOCAL_NUMBER}"
    f"|[{_UNSPACED}](?:[{_VIRAMAS}]\\S|[{_ABUGIDA_MARKS}])*"
    f"|[^\\s{_UNSPACED}]+"
)
_ABUGIDA = re.compile(f"[{_ABUGIDAS}]")


def _is_abugida_letter(char: str) -> bool:
    return bool(_ABUGIDA.match(char)) and unicodedata.category(char)[0] in "LM"


def _word_key(word: str) -> str:
    # the model re-punctuates and re-cases as the document grows ("flight." becomes
    # "flight to Paris."), so words are matched without either. A period right before
    # a digit is part of the number (".5" isn't "5").
    start = len(word) - len(word.lstrip(_SENTENCE_PUNCTUATION))
    if start and word[start - 1] == "." and word[start : start + 1].isdigit():
        start -= 1
    return word[start:].rstrip(_SENTENCE_PUNCTUATION).casefold()


def _is_subsequence(tokens: list[str], of: list[str]) -> bool:
    remaining = iter(of)
    return all(token in remaining for token in tokens)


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
    new_keys = [_word_key(m.group()) for m in new]
    if _is_subsequence(new_keys, old):
        # only deletions: the matcher can still align repeated words ("yes no yes yes"
        # to "yes yes yes") as an insertion
        return ""
    matcher = difflib.SequenceMatcher(a=old, b=new_keys, autojunk=False)
    spans: list[tuple[int, int]] = []
    for tag, _, _, j1, j2 in matcher.get_opcodes():
        if tag not in ("insert", "replace"):
            continue
        start, end = new[j1].start(), new[j2 - 1].end()
        if tag == "replace" and any(map(_is_abugida_letter, document[start:end])):
            # these alphabets have no spaces between words, so a rewritten syllable
            # alone isn't readable: report the whole run of the script around it
            while start > 0 and _is_abugida_letter(document[start - 1]):
                start -= 1
            while end < len(document) and _is_abugida_letter(document[end]):
                end += 1
        spans.append((start, end))

    # run expansion can make spans overlap (two edits in one phrase), so merge them
    # rather than report the same text twice
    merged: list[list[int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return " ".join(document[start:end] for start, end in merged)


@dataclass
class _STTOptions:
    model: str
    language: LanguageCode | str | None
    language_codes: list[str] | None
    custom_vocabulary: list[str] | None
    sample_rate: int
    mode: TranscriptionMode | None = None
    word_timestamps: bool = False
    diarization: bool = False
    realtime_input_config: types.RealtimeInputConfig | None = None

    def resolved_language_codes(self) -> list[str]:
        if self.language_codes is not None:
            return self.language_codes
        return [str(self.language)] if self.language else []


def _build_client(
    *,
    api_key: str | None,
    vertexai: bool | None,
    credentials: Any | None,
    credentials_path: str | None,
    project: str | None,
    location: str | None,
    http_options: Any | None,
    default_location: str = "global",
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
        client_kwargs["location"] = location or default_location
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
        word_timestamps: bool = False,
        diarization: bool = False,
        realtime_input_config: types.RealtimeInputConfig | None = None,
        vad: vad.VAD | None = None,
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
            model: Gemini transcription model. Defaults to "gemini-3.5-transcribe-live".
                "gemini-transcribe-live-1" and "gemini-3.5-transcribe-live" stream over a
                Live session. "gemini-transcribe-1" transcribes a whole clip per request,
                so it supports only recognize(); in an AgentSession, give the session a
                VAD and it streams through ``stt.StreamAdapter``. Plain chat models are not
                accepted.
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
                On "gemini-transcribe-1", "smart" applies to the clip's transcript.
            word_timestamps: Return per-word start and end times. "gemini-transcribe-1"
                only, verbatim mode, no custom_vocabulary.
            diarization: Label each word with its speaker (up to 8 speakers), with word
                timestamps included. "gemini-transcribe-1" only, verbatim mode, no
                custom_vocabulary, and clips of at most 15 minutes. Without diarization,
                a clip is limited by the 100 MB inline request size, about 39 minutes at
                16 kHz.
            realtime_input_config: Live input settings. Disabling automatic activity
                detection without a local ``vad`` starts activity on the first nonempty
                audio frame, including silence. Call ``flush()`` or ``end_input()`` to end it.
            vad: Local voice activity detector for Live models. Supplying one disables
                Google's automatic detection. Audio streams continuously while the VAD
                signals speech start and end. A flush also closes active speech.
            sample_rate: Sample rate in Hz. Defaults to 16000.
            api_key: Optional Gemini API key. If not set, uses environment variables.
            vertexai: Whether to use Vertex AI backend.
            credentials: Service account credentials object or JSON string.
            credentials_path: Path to service account credentials JSON file.
            project: Google Cloud project ID (required for Vertex AI).
            location: Google Cloud region (e.g. "us-central1"). Defaults to
                ``GOOGLE_CLOUD_LOCATION``, then to "global". The models Vertex serves only
                in the "us" and "eu" multi-regions ("gemini-transcribe-1",
                "gemini-transcribe-live-1") take ``GOOGLE_CLOUD_LOCATION`` only when it is
                "us" or "eu", and default to "us" otherwise.
            http_options: Optional HTTP options for Client.
        """
        unary = _is_unary_model(model)
        if realtime_input_config is not None:
            if unary:
                raise ValueError("realtime_input_config requires a Live transcription model")
            realtime_input_config = realtime_input_config.model_copy(deep=True)
        activity_detection = (
            realtime_input_config.automatic_activity_detection
            if realtime_input_config is not None
            else None
        )
        if vad is not None:
            if unary:
                raise ValueError("vad requires a Live transcription model")
            if activity_detection is not None and activity_detection.disabled is False:
                raise ValueError("vad conflicts with enabled automatic activity detection")
            if realtime_input_config is None:
                realtime_input_config = types.RealtimeInputConfig()
            if activity_detection is None:
                activity_detection = types.AutomaticActivityDetection()
                realtime_input_config.automatic_activity_detection = activity_detection
            activity_detection.disabled = True
        if (word_timestamps or diarization) and not unary:
            raise ValueError(
                "word_timestamps and diarization are only supported by gemini-transcribe-1"
            )
        if (word_timestamps or diarization) and mode == "smart":
            raise ValueError("word_timestamps and diarization require verbatim mode")
        if (word_timestamps or diarization) and custom_vocabulary:
            raise ValueError(
                "custom_vocabulary can't be combined with word_timestamps or diarization"
            )

        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=not unary,
                interim_results=not unary,
                diarization=diarization,
                offline_recognize=unary,
                # gemini-transcribe-1 can't combine custom_vocabulary with these
                keyterms=not (word_timestamps or diarization),
                manual_flush=vad is None
                and activity_detection is not None
                and activity_detection.disabled is True,
            )
        )

        self._vad = vad
        lang_code = LanguageCode(language) if language is not None else None

        self._opts = _STTOptions(
            model=model,
            language=lang_code,
            language_codes=language_codes,
            custom_vocabulary=custom_vocabulary,
            sample_rate=sample_rate,
            mode=mode,
            word_timestamps=word_timestamps,
            diarization=diarization,
            realtime_input_config=realtime_input_config,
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
            # a location is always passed to Client, so it never reads the env var itself
            default_location=_default_vertex_location(model),
        )

        # the user's own terms (constructor / update_options) and the framework's session
        # keyterms are kept apart and merged when a request or session is configured
        self._user_vocabulary = list(custom_vocabulary or [])
        self._session_keyterms: list[str] = []
        self._streams = weakref.WeakSet[RecognizeStream]()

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
        if _is_unary_model(self._opts.model):
            raise NotImplementedError(
                f"{self._opts.model} does not stream; give the AgentSession a VAD, wrap this "
                "STT in stt.StreamAdapter, or use a Live model"
            )

        # each stream gets its own copy, so a vocabulary update reaches it explicitly
        opts = replace(self._opts)
        if is_given(language):
            opts.language = LanguageCode(language)

        stream = RecognizeStream(stt=self, opts=opts, conn_options=conn_options)
        self._streams.add(stream)
        return stream

    def update_options(
        self, *, custom_vocabulary: NotGivenOr[list[str] | None] = NOT_GIVEN
    ) -> None:
        """Update the custom vocabulary for new requests and streams, and the open streams.

        An open stream reconnects to apply it, after the current utterance if the user is
        speaking. In smart mode it waits for the next Live session instead, so the document
        is kept. Session keyterms set by the framework are kept and merged in.
        """
        if not is_given(custom_vocabulary):
            return
        if custom_vocabulary and (self._opts.word_timestamps or self._opts.diarization):
            raise ValueError(
                "custom_vocabulary can't be combined with word_timestamps or diarization"
            )
        self._user_vocabulary = list(custom_vocabulary or [])
        self._opts.custom_vocabulary = self._merged_vocabulary()
        for stream in self._streams:
            stream.update_options(custom_vocabulary=self._opts.custom_vocabulary)

    def _update_session_keyterms(self, keyterms: list[str]) -> None:
        if not self._capabilities.keyterms:
            super()._update_session_keyterms(keyterms)
            return
        if keyterms == self._session_keyterms:
            return
        self._session_keyterms = list(keyterms)
        self._opts.custom_vocabulary = self._merged_vocabulary()
        for stream in self._streams:
            stream.update_options(custom_vocabulary=self._opts.custom_vocabulary)

    def _merged_vocabulary(self) -> list[str] | None:
        merged = list(dict.fromkeys([*self._user_vocabulary, *self._session_keyterms]))
        if len(merged) > MAX_CUSTOM_VOCABULARY:
            # the user's own terms come first, so it is session keyterms that are dropped
            logger.warning(
                "Gemini STT accepts up to %d custom vocabulary terms, dropping %d",
                MAX_CUSTOM_VOCABULARY,
                len(merged) - MAX_CUSTOM_VOCABULARY,
            )
            merged = merged[:MAX_CUSTOM_VOCABULARY]
        return merged or None

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.SpeechEvent:
        if not _is_unary_model(self._opts.model):
            raise NotImplementedError(
                f"{self._opts.model} only supports streaming; use gemini-transcribe-1 "
                "for recognize()"
            )

        opts = self._opts
        if is_given(language):
            opts = replace(self._opts, language=LanguageCode(language))

        frame = _resample(rtc.combine_audio_frames(buffer), opts.sample_rate)
        duration = frame.samples_per_channel / frame.sample_rate
        if opts.diarization and duration > MAX_DIARIZATION_DURATION:
            raise ValueError(
                f"{opts.model} diarizes at most {MAX_DIARIZATION_DURATION / 60:.0f} minutes"
                f" per request, and this clip is {duration / 60:.1f} minutes; split it into"
                " shorter clips"
            )
        # sized from the samples (44-byte WAV header, 16-bit PCM, base64) so an oversized
        # clip is rejected before its payload is built
        wav_size = 44 + frame.samples_per_channel * frame.num_channels * 2
        encoded_size = 4 * ((wav_size + 2) // 3)
        if encoded_size > MAX_INLINE_REQUEST_BYTES:
            raise ValueError(
                f"this {duration / 60:.1f} minute clip is {encoded_size / 1e6:.0f} MB encoded,"
                f" over the {MAX_INLINE_REQUEST_BYTES / 1e6:.0f} MB inline request limit;"
                " split it into shorter clips"
            )
        data = base64.b64encode(frame.to_wav_bytes()).decode("ascii")

        audio_input = [{"type": "audio", "mime_type": "audio/wav", "data": data}]
        create_kwargs: dict[str, Any] = {
            "model": opts.model,
            "input": audio_input,
            "generation_config": {"transcription_config": _transcription_config(opts)},
            "timeout": conn_options.timeout,
            # the interaction is never read back, so don't keep the audio and transcript
            "store": False,
        }
        # Provider errors can quote the audio payload or transcript, so the text is logged
        # as a redactable attribute and kept out of the raised message (see REVIEW.md).
        # Interactions raises its own error hierarchy, apart from google.genai.errors, with
        # the HTTP status on `status_code` rather than `code`.
        try:
            interaction = await self._client.aio.interactions.create(**create_kwargs)
        except interactions_errors.APIConnectionError as e:
            logger.warning(
                "Gemini STT connection failed",
                extra={"error_type": type(e).__name__, "lk.pii.error": str(e)},
            )
            raise APIConnectionError(f"Gemini STT connection failed ({type(e).__name__})") from None
        except (interactions_errors.APIError, APIError) as e:
            logger.warning(
                "Gemini STT request failed",
                extra={"error_type": type(e).__name__, "lk.pii.error": str(e)},
            )
            status = getattr(e, "status_code", None) or getattr(e, "code", None)
            raise APIStatusError(
                message=f"Gemini STT request failed ({type(e).__name__})",
                status_code=status if isinstance(status, int) else -1,
                body=None,
            ) from None
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(
                "Gemini STT connection failed",
                extra={"error_type": type(e).__name__, "lk.pii.error": str(e)},
            )
            raise APIConnectionError(f"Gemini STT connection failed ({type(e).__name__})") from None

        # an HTTP success can still carry an interaction that failed or stopped early,
        # whose text would be missing or partial
        status = getattr(interaction, "status", None)
        if status is not None and status != "completed":
            raise APIConnectionError(f"Gemini STT interaction ended with status {status!r}")

        return _speech_event_from_interaction(interaction, opts)

    async def aclose(self) -> None:
        await self._client.aio.aclose()
        await super().aclose()


def _resample(frame: rtc.AudioFrame, sample_rate: int) -> rtc.AudioFrame:
    """Resample to the configured rate, so a 48 kHz room track isn't sent at 3x the size."""
    if frame.sample_rate == sample_rate:
        return frame
    resampler = rtc.AudioResampler(frame.sample_rate, sample_rate, num_channels=frame.num_channels)
    return rtc.combine_audio_frames([*resampler.push(frame), *resampler.flush()])


def _transcription_config(opts: _STTOptions) -> dict[str, Any]:
    config: dict[str, Any] = {}
    if lang_codes := opts.resolved_language_codes():
        config["language_codes"] = lang_codes
    if opts.custom_vocabulary:
        config["custom_vocabulary"] = opts.custom_vocabulary

    if opts.word_timestamps or opts.diarization:
        # timestamps and speaker labels are options of the verbatim mode object. Without
        # timestamps, speaker labels come per segment rather than per word, so diarization
        # always asks for word timestamps too
        config["mode"] = {
            "type": "verbatim",
            "timestamp_granularities": ["word"],
            **({"diarization_mode": "speaker"} if opts.diarization else {}),
        }
    else:
        # an explicit mode, even the default verbatim, makes the response carry the
        # detected language
        config["mode"] = opts.mode or "verbatim"

    return config


def _speech_event_from_interaction(interaction: Any, opts: _STTOptions) -> stt.SpeechEvent:
    # Annotations ride on the content of the final (model output) step. Each carries the
    # language the model detected; with word timestamps each is one word, otherwise one
    # segment, which isn't reported as a word.
    words: list[TimedString] = []
    detected: str | None = None
    steps = getattr(interaction, "steps", None) or []
    for content in (getattr(steps[-1], "content", None) or []) if steps else []:
        for annotation in getattr(content, "annotations", None) or []:
            if getattr(annotation, "type", None) != "word_info" or not annotation.text:
                continue
            detected = detected or getattr(annotation, "language_code", None)
            if not getattr(annotation, "start_offset", None):
                continue
            words.append(
                TimedString(
                    annotation.text,
                    start_time=_parse_offset(annotation.start_offset),
                    end_time=_parse_offset(annotation.end_offset),
                    speaker_id=annotation.speaker,
                )
            )

    lang_codes = opts.resolved_language_codes()
    language = LanguageCode(detected or (lang_codes[0] if lang_codes else "en-US"))

    text = (getattr(interaction, "output_text", None) or "").strip()
    speakers = {w.speaker_id for w in words if w.speaker_id is not None}
    starts = [w.start_time for w in words if is_given(w.start_time)]
    ends = [w.end_time for w in words if is_given(w.end_time)]

    return stt.SpeechEvent(
        type=stt.SpeechEventType.FINAL_TRANSCRIPT,
        alternatives=[
            stt.SpeechData(
                language=language,
                text=text,
                start_time=min(starts, default=0.0),
                end_time=max(ends, default=0.0),
                speaker_id=next(iter(speakers)) if len(speakers) == 1 else None,
                words=words or None,
            )
        ],
    )


class RecognizeStream(stt.RecognizeStream):
    # a vocabulary update the current Live session doesn't have yet
    _pending_vocabulary: NotGivenOr[list[str] | None] = NOT_GIVEN
    _pending_vad_turns: int = 0
    _speaking: bool = False
    _explicit_activity: bool = False
    _speech_has_final: bool = False
    _awaiting_late_final: bool = False

    def __init__(
        self,
        *,
        stt: STT,
        opts: _STTOptions,
        conn_options: APIConnectOptions,
    ) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=opts.sample_rate)
        self._client = stt._client
        self._vad = stt._vad
        self._opts = opts
        # seconds of audio sent since the last RECOGNITION_USAGE event
        self._unreported_audio = 0.0
        # smart mode: the last document final, to work out what the next turn changed.
        # Kept here rather than in _receive_loop, which runs once per turn.
        self._document = ""
        self._speaking = False
        self._explicit_activity = False
        self._speech_has_final = False
        self._awaiting_late_final = False
        self._reconnect_event = asyncio.Event()

    def update_options(self, *, custom_vocabulary: list[str] | None) -> None:
        """Reconnect with a new custom vocabulary, once the current utterance is done.

        Smart mode doesn't reconnect for it: the next Live session picks it up.
        """
        if (custom_vocabulary or None) == (self._opts.custom_vocabulary or None):
            # The latest update can also undo a change held during speech.
            self._pending_vocabulary = NOT_GIVEN
            return
        self._pending_vocabulary = custom_vocabulary
        self._apply_pending_vocabulary()

    @property
    def _speech_open(self) -> bool:
        # the user is speaking (ACTIVITY_START, or a transcript without one), or speech
        # ended and its final transcript hasn't arrived yet
        return self._speaking or self._awaiting_late_final or self._pending_vad_turns > 0

    def _apply_pending_vocabulary(self) -> None:
        if not is_given(self._pending_vocabulary) or self._speech_open:
            # reconnecting mid-speech would cut off the words the user is saying
            return
        if self._opts.mode == "smart":
            # a new Live session starts a new document, which would drop the text the
            # user has dictated so far
            return
        self._reconnect_event.set()

    def _start_speaking(
        self, *, audio_offset: NotGivenOr[float] = NOT_GIVEN, explicit: bool = False
    ) -> None:
        if explicit:
            self._explicit_activity = True
        if self._speaking:
            return
        self._speaking = True
        self._speech_has_final = False
        speech_start_time: float | None = None
        input_ch = getattr(self, "_input_ch", None)
        if (
            is_given(audio_offset)
            and audio_offset >= 0
            and input_ch is not None
            and input_ch.input_started_at is not None
        ):
            speech_start_time = input_ch.input_started_at + self.start_time_offset + audio_offset
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=stt.SpeechEventType.START_OF_SPEECH,
                speech_start_time=speech_start_time,
            )
        )

    def _stop_speaking(self, *, audio_offset: NotGivenOr[float] = NOT_GIVEN) -> None:
        self._explicit_activity = False
        if not self._speaking:
            return
        self._speaking = False
        self._speech_has_final = False
        end_time = audio_offset if is_given(audio_offset) and audio_offset > 0 else 0.0
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=stt.SpeechEventType.END_OF_SPEECH,
                alternatives=[
                    stt.SpeechData(
                        language=LanguageCode(""),
                        text="",
                        end_time=end_time + self.start_time_offset,
                    )
                ]
                if end_time > 0
                else [],
            )
        )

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

    def _live_config(self) -> types.LiveConnectConfig:
        # rebuilt for every session, so a vocabulary update applies on reconnect
        # An empty list means "detect the language", per
        # https://ai.google.dev/gemini-api/docs/live-api/live-transcribe
        # Both backends accept these -- verified against gemini-3.5-transcribe-live on the
        # Gemini Developer API, which takes them the same as Vertex.
        input_audio_transcription = types.AudioTranscriptionConfig(
            language_codes=self._opts.resolved_language_codes(),
            custom_vocabulary=self._opts.custom_vocabulary or None,
            mode=(
                types.AudioTranscriptionConfigMode(self._opts.mode.upper())
                if self._opts.mode
                else None
            ),
        )

        return types.LiveConnectConfig(
            response_modalities=["TEXT"],
            input_audio_transcription=input_audio_transcription,
            realtime_input_config=self._opts.realtime_input_config,
        )

    async def _run_session(self, config: types.LiveConnectConfig) -> bool:
        """Run one Live session; return True when a reconnect was requested."""
        self._pending_vad_turns = 0
        # a new Live session starts a new smart-mode document
        self._document = ""
        self._speaking = False
        self._explicit_activity = False
        self._speech_has_final = False
        self._awaiting_late_final = False
        async with self._client.aio.live.connect(model=self._opts.model, config=config) as session:
            drain_started = asyncio.Event()
            final_required = asyncio.Event()
            # Custom STT nodes can opt out of framework flushes and still flush explicitly.
            inputs = config.realtime_input_config
            detection = inputs.automatic_activity_detection if inputs is not None else None
            activity_ended = (
                asyncio.Event() if detection is not None and detection.disabled else None
            )

            async def send() -> None:
                await self._send_loop(session, activity_ended=activity_ended)
                drain_started.set()
                if activity_ended is None:
                    await session.send_realtime_input(audio_stream_end=True)

            async def receive() -> None:
                while True:
                    completed = await self._receive_loop(
                        session, final_required=final_required, activity_ended=activity_ended
                    )
                    if not completed:
                        raise APIConnectionError("Gemini STT connection closed unexpectedly")

            try:
                return await self._run_connection_tasks(
                    asyncio.create_task(send()),
                    asyncio.create_task(receive()),
                    reconnect=self._reconnect_event,
                    drain_started=drain_started,
                    require_completion=final_required,
                    drain_quiet_timeout=2.0,
                )
            finally:
                # close any open speech segment before reporting trailing usage or reconnecting
                self._stop_speaking()
                # audio after the last final, e.g. trailing silence or a dropped session
                self._report_usage()

    async def _run(self) -> None:
        try:
            while True:
                # every new session takes the held update, whatever the reason for it
                self._reconnect_event.clear()
                if is_given(self._pending_vocabulary):
                    self._opts.custom_vocabulary = self._pending_vocabulary
                    self._pending_vocabulary = NOT_GIVEN
                if not await self._run_session(self._live_config()):
                    break
                self._input_ch.restart_provider_clock()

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

    async def _send_loop(self, session: Any, *, activity_ended: asyncio.Event | None) -> None:
        if self._vad is None:
            await self._send_audio(session, manual_end=activity_ended)
            return

        assert activity_ended is not None
        while not (self._input_ch.closed and self._input_ch.empty()):
            detector = self._vad.stream()
            boundaries = utils.aio.Chan[bool]()
            tasks = [
                asyncio.create_task(self._send_audio(session, detector)),
                asyncio.create_task(self._read_activity(detector, boundaries)),
                asyncio.create_task(self._send_activity(session, boundaries, activity_ended)),
            ]
            try:
                await asyncio.gather(*tasks)
            finally:
                await utils.aio.cancel_and_wait(*tasks)
                await detector.aclose()

    async def _send_audio(
        self,
        session: Any,
        detector: vad.VADStream | None = None,
        *,
        manual_end: asyncio.Event | None = None,
    ) -> None:
        active = False
        async for data in self._input_ch:
            if isinstance(data, self._FlushSentinel):
                if detector is not None:
                    # Drain the detector before starting a fresh segment. A VAD flush
                    # alone can discard active speech without emitting END_OF_SPEECH.
                    break
                if manual_end is not None and active:
                    await self._end_activity(
                        session,
                        manual_end,
                        wait=not (self._input_ch.closed and self._input_ch.empty()),
                    )
                    active = False
                continue
            if detector is not None:
                detector.push_frame(data)
            if data.samples_per_channel:
                if manual_end is not None and not active:
                    await session.send_realtime_input(activity_start=types.ActivityStart())
                    active = True
                await session.send_realtime_input(
                    audio=types.Blob(
                        data=data.data.tobytes(),
                        mime_type=f"audio/pcm;rate={self._opts.sample_rate}",
                    )
                )
                self._unreported_audio += data.duration
                if self._unreported_audio >= MAX_UNREPORTED_AUDIO:
                    self._report_usage()
        if detector is not None:
            detector.end_input()

    async def _read_activity(
        self, detector: vad.VADStream, boundaries: utils.aio.Chan[bool]
    ) -> None:
        # Keep reading starts while the sender waits for Gemini to acknowledge the
        # previous end. A vocabulary reconnect would discard audio already sent.
        speaking = False
        async for event in detector:
            if event.type == vad.VADEventType.START_OF_SPEECH and not speaking:
                self._pending_vad_turns += 1
                speaking = True
                boundaries.send_nowait(True)
            elif event.type == vad.VADEventType.END_OF_SPEECH and speaking:
                speaking = False
                boundaries.send_nowait(False)
        boundaries.close()

    async def _send_activity(
        self, session: Any, boundaries: utils.aio.Chan[bool], activity_ended: asyncio.Event
    ) -> None:
        speaking = False
        async for speaking in boundaries:
            if speaking:
                await session.send_realtime_input(activity_start=types.ActivityStart())
            else:
                await self._end_activity(session, activity_ended, wait=True)

        if speaking:
            await self._end_activity(
                session, activity_ended, wait=not (self._input_ch.closed and self._input_ch.empty())
            )

    async def _end_activity(
        self, session: Any, activity_ended: asyncio.Event, *, wait: bool
    ) -> None:
        activity_ended.clear()
        await session.send_realtime_input(activity_end=types.ActivityEnd())
        # Gemini can drop a new activity_start until it acknowledges the previous end.
        if wait:
            await asyncio.wait_for(
                activity_ended.wait(), timeout=self._conn_options.final_response_timeout
            )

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
        self,
        session: Any,
        *,
        final_required: asyncio.Event | None = None,
        activity_ended: asyncio.Event | None = None,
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
                va = getattr(message, "voice_activity", None)
                va_type = getattr(va, "voice_activity_type", None) if va is not None else None
                va_offset = (
                    _parse_offset(getattr(va, "audio_offset", None))
                    if va is not None
                    else NOT_GIVEN
                )

                if va_type == types.VoiceActivityType.ACTIVITY_START:
                    completed = False
                    self._mark_provider_progress()
                    self._awaiting_late_final = False
                    self._start_speaking(audio_offset=va_offset, explicit=True)

                sc = getattr(message, "server_content", None)
                turn_completed = False
                if sc:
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
                            if not self._awaiting_late_final:
                                self._start_speaking()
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
                                if not self._awaiting_late_final:
                                    self._start_speaking()
                                self._send(stt.SpeechEventType.INTERIM_TRANSCRIPT, "", lang)
                                self._send(stt.SpeechEventType.FINAL_TRANSCRIPT, "", lang, metadata)
                                self._speech_has_final = True
                                self._awaiting_late_final = False
                                if (
                                    not self._explicit_activity
                                    and va_type != types.VoiceActivityType.ACTIVITY_END
                                ):
                                    self._stop_speaking()
                                lang = default_lang
                            elif not text:
                                # an unchanged document: the edit was discarded, so only the
                                # spoken instruction is cleared
                                self._send(stt.SpeechEventType.INTERIM_TRANSCRIPT, "", lang)
                                self._speech_has_final = True
                                self._awaiting_late_final = False
                                if (
                                    not self._explicit_activity
                                    and va_type != types.VoiceActivityType.ACTIVITY_END
                                ):
                                    self._stop_speaking()
                        if text:
                            pending_interim = ""
                            if not self._awaiting_late_final:
                                self._start_speaking()
                            self._send(stt.SpeechEventType.FINAL_TRANSCRIPT, text, lang, metadata)
                            self._speech_has_final = True
                            self._awaiting_late_final = False
                            if (
                                not self._explicit_activity
                                and va_type != types.VoiceActivityType.ACTIVITY_END
                            ):
                                self._stop_speaking()
                            lang = default_lang

                    # a turn that produced only interims would otherwise be dropped. Not in
                    # smart mode: there the interim is the spoken instruction ("delete that"),
                    # and the document final carries the result.
                    if getattr(sc, "generation_complete", False) or getattr(
                        sc, "turn_complete", False
                    ):
                        if final_required is not None:
                            final_required.clear()
                        completed = True
                        turn_completed = True
                        self._mark_provider_progress()
                        if pending_interim and not smart:
                            if not self._awaiting_late_final:
                                self._start_speaking()
                            self._send(stt.SpeechEventType.FINAL_TRANSCRIPT, pending_interim, lang)
                            self._speech_has_final = True
                            self._awaiting_late_final = False
                        elif pending_interim:
                            # A smart turn that ended without a document final (an edit the
                            # model discarded) leaves its instruction as the last interim,
                            # which a manual commit would send as the user's turn. Clear it.
                            self._send(stt.SpeechEventType.INTERIM_TRANSCRIPT, "", lang)
                        pending_interim = ""
                        lang = default_lang

                if va_type == types.VoiceActivityType.ACTIVITY_END:
                    if activity_ended is not None:
                        activity_ended.set()
                    if self._pending_vad_turns:
                        self._pending_vad_turns -= 1
                    self._mark_provider_progress()
                    was_speaking = self._speaking
                    had_final = self._speech_has_final
                    self._stop_speaking(audio_offset=va_offset)
                    if was_speaking and not had_final:
                        self._awaiting_late_final = True

                if turn_completed and not self._explicit_activity:
                    self._stop_speaking()

                # a vocabulary update held during speech applies once it has finalized
                self._apply_pending_vocabulary()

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
