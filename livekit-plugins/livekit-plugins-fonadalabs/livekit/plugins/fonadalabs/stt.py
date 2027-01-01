"""FonadaLabs STT plugin for LiveKit — Komet v4 / Kapture 3.1 REST implementation.

The framework buffers each utterance with VAD and calls ``_recognize_impl``
with the complete segment, which is sent as a WAV file to:

    POST https://api.fonada.ai/v1/speech-to-text
    Authorization: Bearer <api_key>
    multipart: file=<wav>, model=<komet_latest|komet_v4|kapture_v3_1>, language=<code|auto>,
               mode=<native|codemix>

Docs: https://fonadalabs.ai/docs/speech-to-text/komet-v4
      https://fonadalabs.ai/docs/speech-to-text/kapture-v3-1
"""

from __future__ import annotations

import asyncio
import json
import os

import aiohttp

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
from livekit.agents.types import NOT_GIVEN, NotGivenOr

from ._utils import parse_error
from .log import logger
from .models import (
    CODEMIX_LANGUAGES,
    KOMET_CODEMIX_LANGUAGES,
    KOMET_V4_LANGUAGES,
    STTLanguages,
    STTModels,
    STTModes,
    resolve_language,
)

FONADALABS_API_BASE_URL = "https://api.fonada.ai"

_MAX_HOTWORDS = 500

_STT_MODEL_NAMES = {
    "komet_v4": "Komet v4",
    "komet_latest": "Komet (latest)",
    "kapture_v3_1": "Kapture 3.1",
}


class STT(stt.STT):
    """FonadaLabs Speech-to-Text plugin for LiveKit (Komet v4 / Kapture 3.1).

    Uses VAD-buffered (non-streaming) recognition: each complete utterance is
    transcribed with a single REST request.

    Args:
        api_key:      FonadaLabs API key (or ``FONADALABS_API_KEY`` env var).
        model:        ``"komet_latest"`` (default: always the newest Komet model, chosen
                      by the server), ``"komet_v4"`` (pinned to Komet v4) or
                      ``"kapture_v3_1"`` (Kapture 3.1).
        language:     Language code, display name or tag — ``"hi"``, ``"Tamil"``,
                      ``"hi-IN"``, ... — or ``"auto"`` to detect it.
                      See :data:`~.models.KOMET_V4_LANGUAGES`.
        mode:         ``"native"`` (default): every word in the language's own script.
                      ``"codemix"``: English words stay in Latin script
                      (every language except English on Komet; Hindi, Tamil, Telugu and
                      ``"auto"`` only on Kapture 3.1).
        hotwords:     Names or terms to favour when spoken (up to 500). Write them in
                      the script they should appear in.
        hotword_boost: How strongly to favour ``hotwords``, 0–20 (server default 3).
                      Keep it near 3; high values distort the transcript.
        fallback_language: Language to use when ``language="auto"`` is not confident.
        base_url:     Override the API base URL.
        http_session: Reuse an existing :class:`aiohttp.ClientSession`.
    """

    def __init__(
        self,
        *,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        model: STTModels | str = "komet_latest",
        language: STTLanguages | str = "hi",
        mode: STTModes | str = "native",
        hotwords: NotGivenOr[list[str]] = NOT_GIVEN,
        hotword_boost: NotGivenOr[float] = NOT_GIVEN,
        fallback_language: NotGivenOr[STTLanguages | str] = NOT_GIVEN,
        base_url: str = FONADALABS_API_BASE_URL,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=False,
                interim_results=False,
            )
        )

        fonada_api_key = (
            api_key if utils.is_given(api_key) else os.environ.get("FONADALABS_API_KEY")
        )
        if not fonada_api_key:
            raise ValueError(
                "FonadaLabs API key is required. "
                "Pass it directly or set the FONADALABS_API_KEY environment variable."
            )
        self._api_key = fonada_api_key

        if model not in _STT_MODEL_NAMES:
            raise ValueError(
                f"Unsupported STT model {model!r}. Supported: {', '.join(_STT_MODEL_NAMES)}"
            )
        self._model = model
        self._served_model: str | None = None  # model the server actually ran
        self._language = _resolve_stt_language(language)
        self._mode = _validate_mode(mode, self._language, self._model)
        self._hotwords = _validate_hotwords(hotwords if utils.is_given(hotwords) else None)
        self._hotword_boost = _validate_hotword_boost(
            hotword_boost if utils.is_given(hotword_boost) else None
        )
        self._fallback_language = _resolve_fallback_language(
            fallback_language if utils.is_given(fallback_language) else None
        )
        self._url = f"{base_url.rstrip('/')}/v1/speech-to-text"
        self._session = http_session

    @property
    def model(self) -> str:
        # komet_latest resolves on the server; report the model that actually ran.
        return self._served_model or self._model

    @property
    def provider(self) -> str:
        return "FonadaLabs"

    def update_options(
        self,
        *,
        language: NotGivenOr[STTLanguages | str] = NOT_GIVEN,
        mode: NotGivenOr[STTModes | str] = NOT_GIVEN,
        hotwords: NotGivenOr[list[str] | None] = NOT_GIVEN,
        hotword_boost: NotGivenOr[float | None] = NOT_GIVEN,
        fallback_language: NotGivenOr[STTLanguages | str | None] = NOT_GIVEN,
    ) -> None:
        """Change the recognition options for later utterances."""
        new_language = _resolve_stt_language(language) if utils.is_given(language) else None
        new_mode = mode if utils.is_given(mode) else self._mode
        lang = new_language or self._language
        self._mode = _validate_mode(new_mode, lang, self._model)
        self._language = lang
        if utils.is_given(hotwords):
            self._hotwords = _validate_hotwords(hotwords)
        if utils.is_given(hotword_boost):
            self._hotword_boost = _validate_hotword_boost(hotword_boost)
        if utils.is_given(fallback_language):
            self._fallback_language = _resolve_fallback_language(fallback_language)

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._session = utils.http_context.http_session()
        return self._session

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.SpeechEvent:
        lang = _resolve_stt_language(language) if utils.is_given(language) else self._language
        # Code-mix isn't available for every language; fall back to native for the rest.
        mode = self._mode if _codemix_supported(lang, self._model) else "native"

        combined = rtc.combine_audio_frames(buffer)
        wav_bytes = combined.to_wav_bytes()
        duration = combined.samples_per_channel / combined.sample_rate

        form = aiohttp.FormData()
        form.add_field("file", wav_bytes, filename="audio.wav", content_type="audio/wav")
        form.add_field("model", self._model)
        form.add_field("language", lang)
        form.add_field("mode", mode)
        if self._hotwords:
            form.add_field("hotwords", json.dumps(self._hotwords, ensure_ascii=False))
            # The API refuses hotword_boost without hotwords.
            if self._hotword_boost is not None:
                form.add_field("hotword_boost", str(self._hotword_boost))
        # The API refuses fallback_language unless language is "auto".
        if lang == "auto" and self._fallback_language:
            form.add_field("fallback_language", self._fallback_language)

        logger.debug(
            "STT request sent",
            extra={
                "wav_bytes": len(wav_bytes),
                "duration_s": duration,
                "sample_rate": combined.sample_rate,
            },
        )

        try:
            async with self._ensure_session().post(
                self._url,
                data=form,
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=aiohttp.ClientTimeout(total=conn_options.timeout),
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    code, msg = parse_error(body)
                    raise APIStatusError(
                        message=f"FonadaLabs STT error [{code}]: {msg}",
                        status_code=resp.status,
                        body=body,
                    )
                data = await resp.json()
        except asyncio.TimeoutError as e:
            raise APITimeoutError("FonadaLabs STT request timed out") from e
        except aiohttp.ClientError as e:
            raise APIConnectionError(f"FonadaLabs STT connection failed: {e}") from e

        self._served_model = data.get("model") or self._served_model
        text = (data.get("text") or "").strip()
        detected = data.get("language") or ("" if lang == "auto" else lang)
        # Never log the transcript itself: it is user speech.
        logger.debug(
            "STT transcript received",
            extra={
                "model": data.get("model"),
                "text_chars": len(text),
                "language": detected,
                "language_source": data.get("language_source"),
                "audio_duration_s": data.get("audio_duration_s"),
                "processing_ms": data.get("processing_time_ms"),
            },
        )

        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id=data.get("request_id") or data.get("job_id") or "",
            alternatives=[stt.SpeechData(language=LanguageCode(detected), text=text)],
        )


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _resolve_stt_language(language: str) -> LanguageCode:
    if language.strip().lower() == "auto":
        return LanguageCode("auto")
    code = resolve_language(language, KOMET_V4_LANGUAGES)
    if code is None:
        raise ValueError(
            f"Language {language!r} is not supported by FonadaLabs STT. Supported: auto, "
            f"{', '.join(f'{c} ({n})' for c, n in KOMET_V4_LANGUAGES.items())}"
        )
    return code


def _resolve_fallback_language(language: str | None) -> LanguageCode | None:
    if not language:
        return None
    code = _resolve_stt_language(language)
    if code == "auto":
        raise ValueError("fallback_language must be a language, not 'auto'")
    return code


def _validate_hotword_boost(boost: float | None) -> float | None:
    if boost is not None and not 0 <= boost <= 20:
        raise ValueError("hotword_boost must be between 0 and 20")
    return boost


def _codemix_languages(model: str) -> frozenset[str]:
    return CODEMIX_LANGUAGES if model == "kapture_v3_1" else KOMET_CODEMIX_LANGUAGES


def _codemix_supported(language: str, model: str) -> bool:
    return language in _codemix_languages(model)


def _validate_mode(mode: str, language: str, model: str) -> str:
    if mode not in ("native", "codemix"):
        raise ValueError(f"Unsupported STT mode {mode!r}. Supported: native, codemix")
    if mode == "codemix" and not _codemix_supported(language, model):
        raise ValueError(
            f"mode='codemix' on {_STT_MODEL_NAMES[model]} supports "
            f"{', '.join(sorted(_codemix_languages(model)))}; got {language!r}"
        )
    return mode


def _validate_hotwords(hotwords: list[str] | None) -> list[str]:
    words = [w.strip() for w in hotwords or [] if w and w.strip()]
    if len(words) > _MAX_HOTWORDS:
        raise ValueError(f"At most {_MAX_HOTWORDS} hotwords are supported, got {len(words)}")
    return words
