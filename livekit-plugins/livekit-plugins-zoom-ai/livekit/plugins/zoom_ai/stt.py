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

"""Zoom Scribe speech-to-text for LiveKit Agents.

* ``zoom_ai.STT()`` — **Scribe Live**: streaming recognition over WebSocket. Scribe's own
  VAD ends each turn and returns its final transcript; use
  ``turn_handling={"turn_detection": "stt"}``.
* ``zoom_ai.STT(turn_detection="none")`` — **Scribe Live with LiveKit turn detection**:
  Scribe's VAD is off, and each flush from LiveKit's VAD or turn detector commits the
  audio so far for its final transcript.
* ``zoom_ai.STT(mode="fast")`` — **Scribe Fast**: one HTTP request per utterance. Not
  streaming, so ``AgentSession`` wraps it with its VAD automatically.

Built on the public Scribe docs:
https://developers.zoom.us/docs/ai-services/scribe/live-mode/ and
https://developers.zoom.us/docs/ai-services/scribe/fast-mode/
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import copy
import dataclasses
import json
import os
import re
import time
import uuid
import weakref
from dataclasses import dataclass
from typing import Any, Literal, NoReturn
from urllib.parse import urlparse

import aiohttp

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    stt,
    utils,
)
from livekit.agents.types import NOT_GIVEN, NotGivenOr, TimedString
from livekit.agents.utils import AudioBuffer, is_given

from .log import logger
from .version import __version__

BASE_URL = "https://api.zoom.us/v2/aiservices/scribe"
USER_AGENT = f"livekit-plugins-zoom-ai/{__version__}"
SAMPLE_RATE = 16000  # Scribe Live accepts 16 kHz mono PCM16 only
# Scribe closes a session after 30 s without audio. After this long without input, the
# plugin closes the session itself; the next one starts with the next input.
IDLE_CLOSE_S = 20.0
# When input stops mid-turn (e.g. the user muted), Scribe's VAD hears no silence and
# the turn stays open. After this long without input, close the session for its final.
INPUT_GAP_S = 1.0
# Silence that ends a Scribe Live turn, tuned for voice agents.
DEFAULT_SILENCE_DURATION_MS = 350

# The Scribe locale for each language code. For the supported languages of each model, see
# https://developers.zoom.us/docs/ai-services/scribe/speech-understanding/
_LANGUAGE_MAP = {
    # zoom-scribe-multilingual (and whisper)
    "ar": "ar-SA", "ar-AE": "ar-AE", "ar-SA": "ar-SA",
    "de": "de-DE", "de-DE": "de-DE",
    "en": "en-US", "en-US": "en-US",
    "es": "es-ES", "es-ES": "es-ES",
    "fr": "fr-FR", "fr-FR": "fr-FR",
    "it": "it-IT", "it-IT": "it-IT",
    "ja": "ja-JP", "ja-JP": "ja-JP",
    "ko": "ko-KR", "ko-KR": "ko-KR",
    "pt": "pt-BR", "pt-BR": "pt-BR", "pt-PT": "pt-PT",
    "zh": "zh-CN", "zh-CN": "zh-CN",
    # whisper only
    "bn": "bn-IN", "bn-IN": "bn-IN",
    "ca": "ca-ES", "ca-ES": "ca-ES",
    "cs": "cs-CZ", "cs-CZ": "cs-CZ",
    "da": "da-DK", "da-DK": "da-DK",
    "el": "el-GR", "el-GR": "el-GR",
    "et": "et-EE", "et-EE": "et-EE",
    "fa": "fa-IR", "fa-IR": "fa-IR",
    "fi": "fi-FI", "fi-FI": "fi-FI",
    "fil": "tl-PH", "fil-PH": "tl-PH",
    "he": "he-IL", "he-IL": "he-IL",
    "hi": "hi-IN", "hi-IN": "hi-IN",
    "hu": "hu-HU", "hu-HU": "hu-HU",
    "id": "id-ID", "id-ID": "id-ID",
    "ms": "ms-MY", "ms-MY": "ms-MY",
    "nl": "nl-NL", "nl-NL": "nl-NL",
    "pl": "pl-PL", "pl-PL": "pl-PL",
    "ro": "ro-RO", "ro-RO": "ro-RO",
    "ru": "ru-RU", "ru-RU": "ru-RU",
    "sv": "sv-SE", "sv-SE": "sv-SE",
    "ta": "ta-IN", "ta-IN": "ta-IN",
    "te": "te-IN", "te-IN": "te-IN",
    "th": "th-TH", "th-TH": "th-TH",
    "tl": "tl-PH", "tl-PH": "tl-PH",
    "tr": "tr-TR", "tr-TR": "tr-TR",
    "uk": "uk-UA", "uk-UA": "uk-UA",
    "vi": "vi-VN", "vi-VN": "vi-VN",
    "yue": "zh-HK", "zh-HK": "zh-HK",
}  # fmt: skip
# Speaker and channel tags Scribe adds to the text: [Speaker 1], and [Speaker 1L] /
# [Speaker 1R] with channel-separated diarization.
_TAG = re.compile(r"\[(?:speaker[ _]?\d+[LR]?|spk_\d+|channel\d+)\]\s*", re.IGNORECASE)


def _clean(text: str | None) -> str:
    """Remove the [Speaker N] / [channelN] tags Scribe adds when diarization is on."""
    return _TAG.sub("", text or "").strip()


def _tracking_id() -> str:
    """A new ``x-zm-trackingid``, which Zoom support uses to find a session or request."""
    return f"zoom_ai_community_livekit_{uuid.uuid4()}"


def _zoom_reason(body: str) -> str | None:
    """The reason Zoom gives for refusing a request (``message`` in its JSON body), if any."""
    try:
        reason = json.loads(body).get("message")
    except (TypeError, ValueError, AttributeError):  # no body, or not a JSON object
        return None
    return reason if isinstance(reason, str) and reason else None


_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")


def _check_url(url: str, name: str, data: str = "audio") -> str:
    """Return ``url``, warning if it sends the API key and ``data`` unencrypted to a remote host."""
    parsed = urlparse(url)
    if parsed.scheme.lower() in ("http", "ws") and parsed.hostname not in _LOOPBACK_HOSTS:
        logger.warning(
            "endpoint uses an unencrypted transport; configure TLS to protect credentials and session data",
            extra={"option": name, "scheme": parsed.scheme},
        )
    return url


def _polished_text(payload: dict[str, Any]) -> str | None:
    """Scribe's polished text (``outputs.text_polishing.text``), or None if absent or failed.

    When polishing fails, Scribe still returns the transcription and puts a
    ``[polishing_failed: <reason>]`` marker in place of the polished text.
    """
    polishing = (payload.get("outputs") or {}).get("text_polishing") or {}
    text = polishing.get("text")
    if not isinstance(text, str) or text.lstrip().startswith("[polishing_failed"):
        return None
    return _clean(text)


def _reported_language(scribe_language: object, detecting: bool, configured: str) -> LanguageCode:
    """The language to report: Scribe's, else empty when detecting, else the configured one.

    With language detection on and no language from Scribe, the language isn't known, so it
    is left empty (LiveKit treats an empty language as non-specific) rather than guessed.
    """
    if isinstance(scribe_language, str) and scribe_language:
        return LanguageCode(scribe_language)
    return LanguageCode("" if detecting else configured)


def _to_locale(language: str) -> str:
    """The Scribe locale for ``language``: ``"en"`` and ``"en_us"`` -> ``"en-US"``.

    A regional variant Scribe doesn't list resolves to the locale of its base language
    (``"en-GB"`` -> ``"en-US"``, ``"fr-CA"`` -> ``"fr-FR"``). Anything else is sent as
    given, normalized, for Scribe to validate.
    """
    code = LanguageCode(language)
    locale = _LANGUAGE_MAP.get(code) or _LANGUAGE_MAP.get(code.iso)
    if locale:
        return locale
    locale = _LANGUAGE_MAP.get(code.language) or str(code)
    logger.warning(
        "using a fallback locale for an unsupported Zoom AI language",
        extra={"language": language, "locale": locale},
    )
    return locale


@dataclass
class STTOptions:
    language: str
    turn_detection: Literal["server", "none"]
    diarization: bool
    silence_duration_ms: int | None
    word_time_offsets: bool
    channel_separation: bool
    vocabulary: list[str] | None
    text_polishing: bool
    model: str | None
    language_detection: str | None
    extra_kwargs: dict[str, Any]


def _recognition_config(opts: STTOptions) -> dict[str, Any]:
    """The optional ``config`` fields shared by Scribe Live and Fast."""
    config: dict[str, Any] = {}
    if opts.model:
        config["model"] = opts.model
    if opts.language_detection:
        config["language_detection"] = {"mode": opts.language_detection}
    if opts.diarization:
        config["diarization"] = True
    if opts.vocabulary:
        config["vocabulary"] = {"phrases": list(opts.vocabulary)}
    return config


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """``base`` with ``extra`` merged in, nested objects merged key by key; ``extra`` wins."""
    merged = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


@dataclass(frozen=True)
class _RequestView:
    """What the plugin acts on, read from the final request (options plus extra_kwargs)."""

    diarization: bool
    word_time_offsets: bool
    channel_separation: bool
    text_polishing: bool
    language_detection: bool
    silence_duration_ms: int | None

    @classmethod
    def of(cls, request: dict[str, Any]) -> _RequestView:
        config = request.get("config") or {}
        polishing = (request.get("outputs") or {}).get("text_polishing") or {}
        silence = (request.get("turn_detection") or {}).get("silence_duration_ms")
        return cls(
            diarization=bool(config.get("diarization")),
            word_time_offsets=bool(config.get("word_time_offsets")),
            channel_separation=bool(config.get("channel_separation")),
            text_polishing=bool(polishing.get("enabled")),
            language_detection=bool(config.get("language_detection")),
            silence_duration_ms=silence if isinstance(silence, int) else None,
        )


class STT(stt.STT):
    """Zoom Scribe speech-to-text: streaming (Scribe Live) or per-utterance (Scribe Fast).

    Scribe Live detects the end of each turn itself, so use STT turn detection::

        session = AgentSession(
            stt=zoom_ai.STT(),
            turn_handling={"turn_detection": "stt"},
            ...
        )

    Without it, LiveKit's VAD and turn detector add their own delay on top of Scribe's,
    and a turn can be committed before a later final arrives.

    To let LiveKit's VAD (and turn detector) decide when the user is done instead, turn
    Scribe's VAD off with ``turn_detection="none"``. Each time LiveKit ends the user's
    speech, the plugin commits the audio so far and Scribe returns its final transcript::

        session = AgentSession(
            stt=zoom_ai.STT(turn_detection="none"),
            vad=silero.VAD.load(),
            turn_handling={"turn_detection": inference.TurnDetector()},  # or "vad"
            ...
        )

    In Live mode, ``recognize()`` (batch recognition) uses Scribe Fast.
    """

    def __init__(
        self,
        *,
        mode: Literal["live", "fast"] = "live",
        api_key: NotGivenOr[str] = NOT_GIVEN,
        language: str = "en-US",
        model: str | None = None,
        language_detection: str | None = None,
        turn_detection: Literal["server", "none"] = "server",
        silence_duration_ms: int | None = DEFAULT_SILENCE_DURATION_MS,
        diarization: bool = False,
        word_time_offsets: bool = False,
        channel_separation: bool = False,
        vocabulary: list[str] | None = None,
        text_polishing: bool = False,
        extra_kwargs: dict[str, Any] | None = None,
        base_url: str = BASE_URL,
        live_url: NotGivenOr[str] = NOT_GIVEN,
        fast_url: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a Zoom Scribe STT.

        Options map to the Scribe API fields of the same name. For what each feature
        does, and its availability, pricing and enablement, see
        https://developers.zoom.us/docs/ai-services/scribe/ and https://www.zoom.ai/

        Args:
            mode: ``"live"`` (streaming, default) or ``"fast"`` (one request per utterance).
            api_key: Zoom AI Services API key (from https://www.zoom.ai/). Defaults to
                ``$ZOOM_AI_API_KEY``. It is sent on every request and reconnect, so it
                must stay valid for as long as the agent runs.
            language: A Scribe locale, e.g. ``"en-US"``; base codes such as ``"en"`` map to
                their locale. A regional variant Scribe doesn't list resolves to the locale
                of its base language (``"en-GB"`` to ``"en-US"``); anything else is sent as
                given, for Scribe to validate. For the supported languages of each model, see
                https://developers.zoom.us/docs/ai-services/scribe/speech-understanding/
            model: Scribe speech recognition model (``config.model``). ``None`` uses
                Scribe's default model.
            language_detection: Scribe language detection mode
                (``config.language_detection.mode``; Live supports ``"continuous"``). ``None``
                turns it off. A detected language Scribe reports is in
                ``SpeechData.language``; when Scribe reports none, it is empty. With
                ``zoom-scribe-multilingual`` in Live, set it to get each final's language.
            turn_detection: Live only: who ends each turn. ``"server"`` (default):
                Scribe's voice activity detection, with ``silence_duration_ms``; use
                ``turn_handling={"turn_detection": "stt"}``. ``"none"``: Scribe's voice
                activity detection is off (``turn_detection.type``), and each STT flush
                from LiveKit (at the end of speech from its VAD, or at the end of turn from
                its turn detector) sends ``input_audio_buffer.commit``, for which Scribe
                returns the final transcript. Use it with a VAD and
                ``turn_handling={"turn_detection": "vad"}`` or a turn detector model, not
                ``"stt"``: in this mode the STT sends no start or end of speech events,
                and finals have no ``speech_end_time`` (LiveKit's VAD times the turn).
                Every flush gets one final; a flush after only digital silence gets an
                empty one without a commit.
            silence_duration_ms: Live only: milliseconds of silence that end a turn in
                Scribe's voice activity detection; not used with ``turn_detection="none"``.
                Defaults to 350, tuned for voice agents;
                lower is faster, higher keeps sentences with longer pauses together. For
                transcription without an agent, a longer value such as 600 can improve
                accuracy. ``None`` uses Scribe's default (see the Scribe docs).
            diarization: Label each final transcript with a speaker. Off by default.
                With one speaker in the utterance, ``SpeechData.speaker_id`` is Scribe's
                label. With several, ``speaker_id`` is empty and
                ``metadata["speaker_segments"]`` has each one's span. In Fast mode labels
                are per request, so they aren't consistent across utterances.
                ``MultiSpeakerAdapter`` works with Live mode only.
            word_time_offsets: Fast only: word timings (``config.word_time_offsets``), in
                ``SpeechData.words``. Off by default.
            channel_separation: Fast only: recognize each channel of stereo audio
                separately (``config.channel_separation``); each segment's channel is in
                ``metadata["channel_segments"]``. Off by default.
            vocabulary: Words and phrases that customize recognition
                (``config.vocabulary.phrases``).
            text_polishing: Scribe's text polishing (``outputs.text_polishing``). The
                polished text is the transcript, and the recognized text is in
                ``metadata["transcript"]``; if polishing fails, the recognized text is
                used. Word timings aren't returned with polished text. ``en-US`` only, and not
                with language detection. Off by default.
            extra_kwargs: Scribe request fields to add or override, shaped like the
                request, e.g. ``{"config": {"language_detection": {"candidate_languages":
                ["en-US", "fr-FR"]}}}`` to restrict language detection. Merged into the Live ``session.update`` and the Fast
                request, over the options above, so Scribe fields this plugin has no option
                for can be used. ``audio.format`` stays ``pcm16``.
            base_url: Scribe API base URL; Live uses ``<base>/live`` (as ``wss``) and Fast
                uses ``<base>/transcribe``. A plaintext (``http``/``ws``) URL to a host other
                than localhost logs a warning.
            live_url: Override the Scribe Live WebSocket URL.
            fast_url: Override the Scribe Fast HTTP URL.
            http_session: Optional aiohttp session; the job's session is used otherwise.
        """
        if mode not in ("live", "fast"):
            raise ValueError(f'mode must be "live" or "fast", got {mode!r}')
        if turn_detection not in ("server", "none"):
            raise ValueError(f'turn_detection must be "server" or "none", got {turn_detection!r}')
        if mode == "fast" and turn_detection == "none":
            logger.warning(
                'turn_detection="none" is ignored with mode="fast": Scribe Fast transcribes '
                "one utterance per request"
            )
        if extra_kwargs is not None and not isinstance(extra_kwargs, dict):
            raise ValueError(f"extra_kwargs must be a dict, got {type(extra_kwargs).__name__}")
        extra_kwargs = dict(extra_kwargs or {})
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=mode == "live",
                interim_results=False,  # not in the GA Scribe Live API
                diarization=diarization
                or bool((extra_kwargs.get("config") or {}).get("diarization")),
                offline_recognize=True,
                # With Scribe's VAD off, LiveKit flushes the stream to end each turn.
                manual_flush=mode == "live" and turn_detection == "none",
            ),
        )
        api_key = api_key if is_given(api_key) else os.environ.get("ZOOM_AI_API_KEY", "")
        if not api_key:
            raise ValueError("Zoom AI API key is required: pass api_key or set ZOOM_AI_API_KEY")
        self._api_key = api_key
        self._mode = mode
        base = base_url.rstrip("/")
        scheme, sep, rest = base.partition("://")
        if not sep or scheme.lower() not in ("http", "https"):
            raise ValueError(f"base_url must be an http(s) URL, got {base_url!r}")
        _check_url(base, "base_url")
        ws_scheme = "wss" if scheme.lower() == "https" else "ws"
        self._live_url = _check_url(
            live_url if is_given(live_url) else f"{ws_scheme}://{rest}/live", "live_url"
        )
        self._fast_url = _check_url(
            fast_url if is_given(fast_url) else base + "/transcribe", "fast_url"
        )
        self._session = http_session
        self._opts = STTOptions(
            language=_to_locale(language),
            turn_detection=turn_detection,
            diarization=diarization,
            silence_duration_ms=silence_duration_ms,
            word_time_offsets=word_time_offsets,
            channel_separation=channel_separation,
            vocabulary=vocabulary,
            text_polishing=text_polishing,
            model=model,
            language_detection=language_detection,
            extra_kwargs=extra_kwargs,
        )
        self._streams = weakref.WeakSet[SpeechStream]()

    @property
    def model(self) -> str:
        """The Scribe model set with ``model``, else the mode: ``"scribe-live"`` or ``"scribe-fast"``."""
        return self._opts.model or f"scribe-{self._mode}"

    @property
    def provider(self) -> str:
        """The provider name, ``"Zoom"``."""
        return "Zoom"

    @property
    def _http(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    def _headers(self, tracking_id: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "User-Agent": USER_AGENT,
            "x-zm-trackingid": tracking_id,
        }

    def _fast_request(self, locale: str) -> dict[str, Any]:
        """The Fast request fields besides the audio: the options, then extra_kwargs."""
        config: dict[str, Any] = {"language": locale, **_recognition_config(self._opts)}
        if self._opts.word_time_offsets:
            config["word_time_offsets"] = True
        if self._opts.channel_separation:
            config["channel_separation"] = True
        request: dict[str, Any] = {"config": config}
        if self._opts.text_polishing:
            request["outputs"] = {"text_polishing": {"enabled": True}}
        request = _merge(request, self._opts.extra_kwargs)
        request.pop("file", None)  # the plugin uploads the audio
        return request

    # ---------------------------------------------------------------- Scribe Fast
    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        locale = _to_locale(language) if is_given(language) else self._opts.language
        request = self._fast_request(locale)
        view = _RequestView.of(request)
        # Upload the utterance as multipart form data: `file`, then one JSON field per
        # top-level request field (`config`, `outputs`, ...).
        form = aiohttp.FormData()
        form.add_field(
            "file",
            rtc.combine_audio_frames(buffer).to_wav_bytes(),
            filename="utterance.wav",
            content_type="audio/wav",
        )
        for field, value in request.items():
            form.add_field(field, json.dumps(value))
        # Each request has its own tracking ID; it is the request_id of an error, so a
        # failure can be matched in Zoom's logs.
        tracking_id = _tracking_id()
        try:
            async with self._http.post(
                self._fast_url,
                data=form,
                headers=self._headers(tracking_id),
                timeout=aiohttp.ClientTimeout(total=30, sock_connect=conn_options.timeout),
            ) as resp:
                body = await resp.text()
                if resp.status != 200:
                    # Zoom explains a refusal (a bad API key, say) in the JSON body.
                    reason = _zoom_reason(body)
                    raise APIStatusError(
                        f"Zoom Scribe Fast error (HTTP {resp.status})"
                        + (f": {reason}" if reason else ""),
                        status_code=resp.status,
                        request_id=tracking_id,
                        body=body,
                    )
                try:
                    result = json.loads(body)
                except json.JSONDecodeError:
                    raise APIStatusError(
                        "Zoom Scribe Fast returned a non-JSON response",
                        status_code=resp.status,
                        request_id=tracking_id,
                    ) from None
        except asyncio.TimeoutError as e:
            raise APITimeoutError() from e
        except aiohttp.ClientError as e:
            raise APIConnectionError() from e

        text = _clean((result.get("result") or {}).get("text_display"))
        segments = (result.get("result") or {}).get("segments") or []
        # The detected language, when Scribe reports one. Scribe Fast reports it as
        # result.language with one-time detection; with continuous detection, production
        # omits it from the result and the segments (as the docs say), so the language is
        # then empty. A segment's language is used if Scribe ever sends one.
        detected = (result.get("result") or {}).get("language") or next(
            (s["language"] for s in segments if s.get("language")), None
        )
        speaker_id: str | None = None
        metadata: dict[str, Any] | None = None
        polished = _polished_text(result) if view.text_polishing else None
        if polished is not None:
            metadata = {"transcript": text}
            text = polished
        if view.diarization:
            # One speaker: speaker_id. Several: speaker_id is empty and each one's span is
            # in metadata["speaker_segments"] (as Scribe Live does).
            speakers = {sg["speaker"] for sg in segments if sg.get("speaker")}
            if len(speakers) == 1:
                speaker_id = next(iter(speakers))
            elif len(speakers) > 1:
                metadata = {
                    **(metadata or {}),
                    "speaker_segments": [
                        {k: s.get(k) for k in ("speaker", "text", "start", "end")} for s in segments
                    ],
                }
        if view.channel_separation:
            metadata = {
                **(metadata or {}),
                "channel_segments": [
                    {k: s.get(k) for k in ("channel", "text", "start", "end")} for s in segments
                ],
            }
        words = None
        # Word timings belong to the recognized text, not the polished one.
        if view.word_time_offsets and polished is None:
            words = [
                TimedString(text=w.get("word", ""), start_time=w["start"], end_time=w["end"])
                for s in segments
                for w in s.get("words") or []
                if "start" in w and "end" in w
            ] or None
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id=result.get("request_id", ""),
            alternatives=[
                stt.SpeechData(
                    language=_reported_language(detected, view.language_detection, locale),
                    text=text,
                    start_time=segments[0].get("start", 0.0) if segments else 0.0,
                    end_time=segments[-1].get("end", 0.0) if segments else 0.0,
                    speaker_id=speaker_id,
                    words=words,
                    metadata=metadata,
                )
            ],
        )

    # ---------------------------------------------------------------- Scribe Live
    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        """Open a Scribe Live streaming session.

        Args:
            language: Override the STT's language for this stream.
            conn_options: Connection timeout and retry options.

        Raises:
            NotImplementedError: When the STT was created with ``mode="fast"``.
        """
        if self._mode != "live":
            raise NotImplementedError(
                'mode="fast" is not streaming; AgentSession wraps it with a VAD'
            )
        opts = dataclasses.replace(self._opts)
        if is_given(language):
            opts.language = _to_locale(language)
        stream = SpeechStream(stt=self, opts=opts, conn_options=conn_options)
        self._streams.add(stream)
        return stream

    async def aclose(self) -> None:
        """Close every Live stream opened by :meth:`stream`.

        The HTTP session is left open: it is either supplied by the caller or owned by the
        job's HTTP context.
        """
        streams = list(self._streams)
        self._streams.clear()
        # return_exceptions=True so one stream failing to close doesn't leave the rest open
        await asyncio.gather(*(stream.aclose() for stream in streams), return_exceptions=True)

    def update_options(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        silence_duration_ms: NotGivenOr[int | None] = NOT_GIVEN,
    ) -> None:
        """Change options; open Live streams reconnect with the new session config.

        Args:
            language: Scribe locale, e.g. ``"en-US"``.
            silence_duration_ms: Silence (ms) that ends a turn; ``None`` uses Scribe's
                default. Not used with ``turn_detection="none"``.

        Each stream stops reading input at once and closes its session. Scribe returns the
        final transcript of the audio it already has before the session closes; input not
        yet read goes to the new session. With ``turn_detection="none"``, audio sent since
        the last flush was never committed, so it is lost with the old session.
        """
        if not is_given(language) and not is_given(silence_duration_ms):
            return
        if is_given(language):
            self._opts.language = _to_locale(language)
        if is_given(silence_duration_ms):
            self._opts.silence_duration_ms = silence_duration_ms
        for stream in self._streams:
            stream.update_options(language=language, silence_duration_ms=silence_duration_ms)


class SpeechStream(stt.SpeechStream):
    """Scribe Live sessions, one at a time; a new one follows an options change or an idle close.

    Scribe counts a session's ``audio_*_ms`` from the first audio it receives, and each
    session starts at the first frame read after the previous session ended. Audio is
    sent once: speech sent to a session that ends without its final transcript is lost,
    and input not yet read stays queued for the next session.
    """

    def __init__(self, *, stt: STT, opts: STTOptions, conn_options: APIConnectOptions) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=SAMPLE_RATE)
        self._zoom = stt
        self._opts = opts
        # turn_detection can't change after the stream starts (see update_options).
        self._manual_commit = opts.turn_detection == "none"
        # What the current session was configured with (options plus extra_kwargs).
        self._view = _RequestView.of(self._session_update())
        self._reconnect_event = asyncio.Event()
        self._send_task: asyncio.Task[None] | None = None  # reads the input for the session
        self._audio_duration = 0.0
        self._speech_started = False
        # turn_detection="none" (manual commit) state:
        # - flushes the current session still owes an answer, in order: "commit" (a flush
        #   that sent a commit) and "silent" (a flush after only digital silence: no
        #   commit, answered once the finals before it arrive);
        self._flushes: collections.deque[Literal["commit", "silent"]] = collections.deque()
        # - non-silent audio sent to the current session since its last commit.
        self._uncommitted = False
        self._tracking_id: str | None = None  # the current session's x-zm-trackingid
        self._session_updated = False  # Scribe accepted the current session's settings
        self._closing = False  # the current session's end is ours: Scribe closing it is expected
        self._close_confirmed = False  # Scribe sent session.closed after our session.close
        # Seconds sent to the current session, keepalive silence included: Scribe's clock.
        self._sent_s = 0.0
        # (Scribe time where keepalive silence starts, its seconds). The input has none of
        # it, so it is taken out of Scribe's times.
        self._padding: list[tuple[float, float]] = []

    def update_options(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        silence_duration_ms: NotGivenOr[int | None] = NOT_GIVEN,
    ) -> None:
        """Change this stream's options; it reconnects with the new session config.

        Args:
            language: Scribe locale, e.g. ``"en-US"``.
            silence_duration_ms: Silence (ms) that ends a turn; ``None`` uses Scribe's
                default.

        The stream stops reading input at once and closes its session. Scribe returns the
        final transcript of the audio it already has before the session closes; a flush
        (``turn_detection="none"``) the session leaves unanswered gets an empty one. Input
        not yet read goes to the new session. With ``turn_detection="none"``, audio sent
        since the last flush was never committed, so it is lost with the old session.
        ``silence_duration_ms`` isn't used with ``turn_detection="none"``, so changing only
        it doesn't reconnect.
        """
        if not is_given(language) and not is_given(silence_duration_ms):
            return
        if is_given(language):
            self._opts.language = _to_locale(language)
        if is_given(silence_duration_ms):
            self._opts.silence_duration_ms = silence_duration_ms
            if self._manual_commit and not is_given(language):
                logger.warning(
                    'silence_duration_ms is not used with turn_detection="none"; '
                    "the Zoom Scribe Live session is unchanged"
                )
                return
        self._reconnect_event.set()
        self._stop_sending()

    def _stop_sending(self) -> None:
        """Stop reading input now; what is unread stays queued for the next session."""
        if self._send_task is not None:
            self._send_task.cancel()

    def _session_update(self) -> dict[str, Any]:
        """The session.update for this stream's options."""
        update: dict[str, Any] = {
            "type": "session.update",
            "language": self._opts.language,
            "audio": {"format": "pcm16"},
        }
        config = _recognition_config(self._opts)
        if config:
            update["config"] = config
        if self._opts.turn_detection == "server" and self._opts.silence_duration_ms is not None:
            update["turn_detection"] = {"silence_duration_ms": self._opts.silence_duration_ms}
        if self._opts.text_polishing:
            update["outputs"] = {"text_polishing": {"enabled": True}}
        update = _merge(update, self._opts.extra_kwargs)
        # Fields the plugin depends on, whatever extra_kwargs says.
        update["type"] = "session.update"
        update["audio"] = {**(update.get("audio") or {}), "format": "pcm16"}
        if self._opts.turn_detection == "none":
            # Scribe's VAD is off; each flush from LiveKit commits the turn.
            update["turn_detection"] = {"type": "none"}
        polishing = (update.get("outputs") or {}).get("text_polishing")
        if isinstance(polishing, dict) and polishing.get("enabled"):
            # Live returns only the polished text unless the transcript is asked for too,
            # and the transcript is the fallback when polishing fails.
            polishing["include_transcript"] = True
        return update

    async def _connect_ws(self) -> aiohttp.ClientWebSocketResponse:
        started_at = time.perf_counter()
        # Each session has its own tracking ID. It is logged on connect and is the
        # request_id of the session's errors, so a failure can be matched in Zoom's logs.
        tracking_id = self._tracking_id = _tracking_id()
        self._session_updated = False
        try:
            ws = await asyncio.wait_for(
                self._zoom._http.ws_connect(
                    self._zoom._live_url,
                    protocols=("live-asr",),
                    headers=self._zoom._headers(tracking_id),
                    # WebSocketMonitor probes the connection; audio keeps Scribe's session alive
                    autoping=False,
                ),
                self._conn_options.timeout,
            )
        except aiohttp.WSServerHandshakeError as e:
            # aiohttp discards the response body, where Zoom gives its reason (e.g. "Invalid
            # Access token"), so only the status is reported. `from None`: the handshake
            # error's repr keeps the request headers (the API key).
            raise APIStatusError(
                f"Zoom refused the connection (HTTP {e.status})",
                status_code=e.status,
                request_id=tracking_id,
            ) from None
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            raise APIConnectionError("failed to connect to Zoom Scribe Live") from e
        try:
            update = self._session_update()
            self._view = _RequestView.of(update)
            await ws.send_str(json.dumps(update))
        except (aiohttp.ClientError, ConnectionError) as e:
            await ws.close()
            raise APIConnectionError("failed to configure the Zoom Scribe Live session") from e
        logger.debug("connected to Zoom Scribe Live", extra={"tracking_id": tracking_id})
        self._report_connection_acquired(time.perf_counter() - started_at, False)
        return ws

    def _answer_flush(self, data: stt.SpeechData | None = None, request_id: str = "") -> None:
        """Answer a flush (turn_detection="none") with its final, or with an empty one."""
        if data is None:
            data = stt.SpeechData(
                language=_reported_language(
                    None, self._view.language_detection, self._opts.language
                ),
                text="",
            )
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                request_id=request_id,
                alternatives=[data],
            )
        )

    async def _commit(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        """Commit the audio sent since the last commit; Scribe answers with one final."""
        # Recorded before the send: Scribe's final can arrive while the send is awaited.
        # If the send fails, the session ends and answers the flush with an empty final.
        self._flushes.append("commit")
        await ws.send_str(json.dumps({"type": "input_audio_buffer.commit"}))
        self._uncommitted = False

    def _end_open_utterance(self) -> None:
        """Close what a session left open when it ended, so turn detection doesn't wait."""
        # With turn_detection="none", answer each flush the session left unanswered with an
        # empty final, so a flush (e.g. commit_user_turn()) doesn't wait for one.
        for _ in self._flushes:
            self._answer_flush()
        self._flushes.clear()
        self._uncommitted = False  # audio not committed on the old session is gone with it
        if self._speech_started:
            self._speech_started = False
            self._event_ch.send_nowait(stt.SpeechEvent(type=stt.SpeechEventType.END_OF_SPEECH))

    async def _next_audio(self) -> rtc.AudioFrame | None:
        """With no session open, wait for the next audio frame; None when the input ended."""
        async for item in self._input_ch:
            if isinstance(item, self._FlushSentinel):
                if self._manual_commit:
                    self._answer_flush()  # no audio since the last session: nothing to commit
            elif item.samples_per_channel:
                return item
        return None

    async def _run(self) -> None:
        # Read while no session was open, for the next session. Audio is never carried
        # into a later session: a failed connect or an options change drops this frame.
        first: rtc.AudioFrame | None = None
        try:
            while True:
                self._reconnect_event.clear()  # this connect reads the current options
                ws = await self._connect_ws()
                try:
                    outcome = await self._run_session(ws, first)
                finally:
                    # The session's tasks have stopped: nothing of it is emitted after this.
                    self._end_open_utterance()
                    # usage a final or session.closed didn't report, e.g. after a timeout
                    self._report_usage()
                    await ws.close()
                if outcome == "ended":
                    return
                # The next frame read is the next session's first.
                first = None
                self._restart_connection_clock()
                input_closed = self._input_ch.closed
                if outcome == "idle" or input_closed:
                    # The next session waits for audio: Scribe would close an idle session
                    # again, and each of those closes would count as a failed attempt.
                    # Once the input ended, a session with no audio would only end cleanly.
                    first = await self._next_audio()
                    if first is None:
                        if input_closed and not self._close_confirmed:
                            # No later session can return what this one still owed.
                            raise APITimeoutError("Zoom Scribe Live did not confirm session.close")
                        return
        except APIError as e:
            session_clock = self._session_clock
            if (
                self._input_ch.closed
                and session_clock._enqueued_duration - session_clock.dequeued_duration <= 1e-6
            ):
                # Every audio frame was read: a retry would open a session with no audio,
                # which ends cleanly and hides the failure. Queued flushes need no session.
                e.retryable = False
            raise

    async def _run_session(
        self, ws: aiohttp.ClientWebSocketResponse, first: rtc.AudioFrame | None
    ) -> Literal["ended", "reconnect", "idle"]:
        """Run one session until the input ends, the options change or the input goes idle.

        Input is read only while the session accepts audio. An options change, an error
        or the session closing stops the read at once, and unread input stays in the
        channel for the next session.
        """
        loop = asyncio.get_running_loop()
        self._closing = False
        self._close_confirmed = False
        self._sent_s = 0.0
        self._padding = []
        last_input_at = loop.time()  # last input audio sent
        outcome: Literal["ended", "reconnect", "idle"] = "ended"
        drain_started = asyncio.Event()  # the input is no longer read; session.close follows
        input_ended = asyncio.Event()  # no later session can return what this one owes
        receiver_done = asyncio.Event()

        async def send_audio(frame: rtc.AudioFrame) -> None:
            nonlocal last_input_at
            # Each frame is sent as it arrives (10-20 ms in an agent). The docs suggest
            # about 100 ms per message, but smaller messages end turns slightly sooner.
            data = frame.data.tobytes()
            # counted before the write, which goes out before it yields: Scribe's clock follows
            # the order of writes, keepalive silence included
            self._sent_s += frame.duration
            await ws.send_bytes(data)
            self._audio_duration += frame.duration
            if self._manual_commit and not self._uncommitted and data.strip(b"\0"):
                self._uncommitted = True
            last_input_at = loop.time()

        async def send_input() -> None:
            """Send input as it arrives. Return when the input ends."""
            try:
                if first is not None:
                    await send_audio(first)
                async for frame in self._input_ch:
                    if isinstance(frame, self._FlushSentinel):
                        # LiveKit ended the user's speech. With Scribe's VAD off, commit the
                        # audio so far for its final; otherwise Scribe's VAD ends the turn.
                        if not self._manual_commit:
                            continue
                        if self._uncommitted:
                            await self._commit(ws)
                        elif self._flushes:
                            # Only digital silence since the last commit (e.g. end_input()
                            # after a long pause): Scribe can return made-up text for
                            # that, so this flush gets an empty final instead, after the
                            # finals still due for earlier commits.
                            self._flushes.append("silent")
                        else:
                            self._answer_flush()
                    elif frame.samples_per_channel:
                        await send_audio(frame)
            except (aiohttp.ClientError, ConnectionError) as e:
                if self._zoom._http.closed:
                    return
                raise APIConnectionError("Zoom Scribe Live connection closed unexpectedly") from e

        async def idle_wait() -> None:
            """Return once the input has been quiet for too long to keep the session."""
            # Scribe Live ends a session after 30 s without audio (e.g. the user muted) and
            # has no keepalive message. A quiet session is closed, and the next one starts
            # with the next input. While Scribe's VAD has a turn open it hears no silence to
            # end it, so the session is closed after a short gap: the close returns the
            # turn's final.
            keepalive = bytes(SAMPLE_RATE * 2 // 10)  # 100 ms
            while True:
                await asyncio.sleep(INPUT_GAP_S / 2)
                quiet = loop.time() - last_input_at
                if self._manual_commit and self._uncommitted:
                    # Speech awaits the caller's flush, which only this session can commit:
                    # keep the session with silence instead of closing it. Scribe counts the
                    # silence in its times, so it is recorded and taken out of them.
                    if quiet >= INPUT_GAP_S:
                        if self._padding and abs(sum(self._padding[-1]) - self._sent_s) < 1e-9:
                            # no audio since the last keepalive: one longer stretch
                            start, padded = self._padding[-1]
                            self._padding[-1] = (start, padded + 0.1)
                        else:
                            self._padding.append((self._sent_s, 0.1))
                        self._sent_s += 0.1
                        await ws.send_bytes(keepalive)
                        self._audio_duration += 0.1
                    continue
                if quiet >= IDLE_CLOSE_S:
                    return
                if not self._manual_commit and self._speech_started and quiet >= INPUT_GAP_S:
                    return

        async def send_failed(e: BaseException) -> NoReturn:
            # A failed write usually means Scribe closed the socket. Give the receiver a
            # moment to report the error event Scribe sent first (e.g. an unsupported
            # language). A failed session.close waits only for an event already received
            # (e.g. a fatal error), so ending the input isn't held up.
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(receiver_done.wait(), 0.1 if self._closing else 1.0)
            raise APIConnectionError("Zoom Scribe Live connection closed unexpectedly") from e

        async def sender() -> None:
            """Send input until it ends, goes idle or the options change, then close the session.

            Scribe answers session.close with the finals it owes, then session.closed.
            """
            nonlocal outcome
            send = self._send_task = asyncio.create_task(send_input())
            if self._reconnect_event.is_set():
                self._stop_sending()  # the options changed while this session was connecting
            idle = asyncio.create_task(idle_wait())
            wait_reconnect = asyncio.create_task(self._reconnect_event.wait())
            try:
                await asyncio.wait(
                    {send, idle, wait_reconnect}, return_when=asyncio.FIRST_COMPLETED
                )
                if send.done() and not send.cancelled():
                    send.result()
                    outcome = "ended"
                    input_ended.set()
                else:
                    if idle.done():
                        idle.result()  # a failed keepalive write
                    outcome = "reconnect" if self._reconnect_event.is_set() else "idle"
                await utils.aio.gracefully_cancel(send, idle, wait_reconnect)
                self._closing = True
                drain_started.set()
                await ws.send_str(json.dumps({"type": "session.close"}))
            except (APIConnectionError, aiohttp.ClientError, ConnectionError) as e:
                await send_failed(e)
            finally:
                self._send_task = None
                await utils.aio.gracefully_cancel(send, idle, wait_reconnect)

        async def recv_task() -> None:
            try:
                await receive()
            finally:
                receiver_done.set()
                # The session ended or failed: the blocked sender must not read more input.
                self._stop_sending()

        async def receive() -> None:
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
                    if self._closing and not input_ended.is_set():
                        # Best effort: _run reports it if no later session follows.
                        return
                    if self._closing:
                        # Closed before session.closed: the finals Scribe owed are lost.
                        raise APIConnectionError(
                            "Zoom Scribe Live closed before confirming session.close"
                        )
                    raise APIStatusError(
                        "Zoom Scribe Live connection closed unexpectedly",
                        status_code=ws.close_code or -1,
                        request_id=self._tracking_id,
                        body=f"{msg.data=} {msg.extra=}",
                    )
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                try:
                    ev = json.loads(msg.data)
                except json.JSONDecodeError:
                    logger.warning("ignoring non-JSON message from Zoom Scribe")
                    continue
                if ev.get("type") == "session.closed" and not self._closing:
                    # Server-side end (session time limit, idle timeout):
                    # raise a retryable error so the base class reconnects with a new session.
                    raise APIStatusError(
                        f"Zoom Scribe Live {ev['type']} ({ev.get('reason')})",
                        status_code=-1,
                        request_id=self._tracking_id,
                        body=ev,
                        retryable=True,
                    )
                try:
                    if self._process_event(ev):
                        self._close_confirmed = True
                        return  # session.closed after our session.close
                except APIStatusError:
                    raise
                except Exception:
                    logger.exception("failed to process Zoom Scribe message")

        await self._run_connection_tasks(
            asyncio.create_task(sender()),
            asyncio.create_task(recv_task()),
            drain_started=drain_started,
            # A session closed for idle input or new options owes finals a timeout can drop.
            require_completion=input_ended,
        )
        return outcome

    def _speech_end_time(self, end_ms: int) -> float | None:
        """Session audio time of the end of speech for a final ending at ``end_ms``.

        Scribe ends a segment after ``silence_duration_ms`` of silence, so ``audio_end_ms``
        is that much later than the end of speech. With ``silence_duration_ms=None`` the
        window is Scribe's, so ``audio_end_ms`` is used as is.

        With ``turn_detection="none"`` the segment ends where the flush committed it, after
        LiveKit's VAD silence (and any turn detector hold), not at the end of speech. Only
        LiveKit's VAD knows when speech ended, so no time is reported.

        A segment the session's close ends has no silence window after it, so
        ``audio_end_ms`` is used as is.
        """
        if not end_ms or self._manual_commit:
            return None
        silence_ms = 0 if self._closing else self._view.silence_duration_ms or 0
        return max(0, end_ms - silence_ms) / 1000

    def _process_event(self, ev: dict[str, Any]) -> bool:
        # Scribe's audio_*_ms count the audio sent to this session, which is the audio
        # read since the stream's connection clock restarted, plus keepalive silence.
        kind = ev.get("type")

        def input_time(scribe_ms: float) -> float:
            # Scribe also timed the keepalive silence; the input has none
            scribe_time = scribe_ms / 1000
            shift = 0.0
            for start, duration in self._padding:
                if scribe_time <= start:
                    break
                shift += min(duration, scribe_time - start)
            return scribe_time - shift

        if kind in (
            "input_audio_buffer.speech_started",
            "input_audio_buffer.speech_stopped",
            "transcription.delta",
            "transcription.completed",
        ):
            self._mark_provider_progress()
        if kind == "input_audio_buffer.speech_started":
            # With turn_detection="none", Scribe opens its next turn right after each
            # commit; LiveKit's VAD owns the user's turn.
            if not self._speech_started and not self._manual_commit:
                self._speech_started = True
                start_ms = ev.get("audio_start_ms")
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.START_OF_SPEECH,
                        speech_start_time=None if start_ms is None else input_time(start_ms),
                    )
                )
        elif kind == "transcription.completed":
            text = _clean(ev.get("transcript"))
            start_ms, end_ms = ev.get("audio_start_ms") or 0, ev.get("audio_end_ms") or 0
            speaker_id: str | None = None
            metadata: dict[str, Any] | None = None
            if self._view.text_polishing:
                polished = _polished_text(ev)
                if polished is not None:
                    metadata = {"transcript": text}
                    text = polished
            if self._view.diarization:
                # One speaker: speaker_id. Several: Scribe sends `speaker_segments`, and
                # speaker_id is left empty (one field can't name several speakers).
                spans = ev.get("speaker_segments") or []
                if spans:
                    metadata = {**(metadata or {}), "speaker_segments": spans}
                else:
                    speaker_id = ev.get("speaker") or None
            if not self._manual_commit and text and not self._speech_started:
                # No speech_started for this transcript: open the turn so
                # turn_detection="stt" still commits it.
                self._speech_started = True
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.START_OF_SPEECH,
                        speech_start_time=input_time(start_ms) if "audio_start_ms" in ev else None,
                    )
                )
            speech_end_time = self._speech_end_time(end_ms)
            if speech_end_time is not None:
                speech_end_time = input_time(speech_end_time * 1000)
            data = stt.SpeechData(
                language=_reported_language(
                    ev.get("language"), self._view.language_detection, self._opts.language
                ),
                text=text,
                start_time=input_time(start_ms),
                end_time=input_time(max(start_ms, end_ms)),
                speaker_id=speaker_id,
                metadata=metadata,
            )
            if self._manual_commit:
                # Each final answers the oldest commit, so an empty one is sent too: it
                # tells LiveKit the flush is done (e.g. commit_user_turn() waits).
                if self._flushes:
                    self._flushes.popleft()
                self._answer_flush(data, ev.get("item_id", ""))
                # Then answer the silence-only flushes that were waiting behind this one.
                while self._flushes and self._flushes[0] == "silent":
                    self._flushes.popleft()
                    self._answer_flush()
            elif text:
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                        request_id=ev.get("item_id", ""),
                        alternatives=[data],
                        speech_end_time=speech_end_time,
                    )
                )
            # Scribe's final closes the utterance: end of speech comes after the transcript,
            # so turn_detection="stt" commits the turn with the text already in hand.
            if self._speech_started:
                self._speech_started = False
                # speech_end_time lets turn_detection="stt" count its endpointing delay from
                # when the user stopped speaking, not from when the final arrived.
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.END_OF_SPEECH,
                        speech_end_time=speech_end_time,
                    )
                )
            self._report_usage()
        elif kind == "session.updated":
            self._session_updated = True
            # Scribe never rejects diarization; it reports whether labels will come.
            if self._view.diarization and ev.get("diarization_enabled") is False:
                logger.warning("Zoom Scribe Live can't label speakers for this session")
        elif kind == "error":
            err = ev.get("error") or {}
            code = err.get("code")
            if err.get("fatal"):
                # Scribe rejects a session's settings (e.g. an unsupported language) with a
                # fatal error in place of session.updated, then closes. A new session would be
                # rejected the same way, so that isn't retried, and a FallbackAdapter can take
                # over. A fatal error after session.updated is retried with a new session.
                raise APIStatusError(
                    f"Zoom Scribe Live error {code}: {err.get('message')}",
                    status_code=-1,
                    request_id=self._tracking_id,
                    body=err,
                    retryable=self._session_updated,
                )
            # A non-fatal error leaves the session running. (A non-fatal invalid_config, e.g.
            # text polishing for an unsupported locale, is followed by Scribe's own fatal
            # error.) Scribe's message is kept out of the log text in case it quotes user
            # content.
            logger.warning(
                "Zoom Scribe Live reported a recoverable error",
                extra={
                    "lk.pii.message": err.get("message"),
                    "error_code": code,
                    "tracking_id": self._tracking_id,
                },
            )
        elif kind == "session.closed":
            self._report_usage()  # audio sent after the last final transcript
            return True
        return False

    def _report_usage(self) -> None:
        if self._audio_duration > 0:
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.RECOGNITION_USAGE,
                    recognition_usage=stt.RecognitionUsage(audio_duration=self._audio_duration),
                )
            )
            self._audio_duration = 0.0
