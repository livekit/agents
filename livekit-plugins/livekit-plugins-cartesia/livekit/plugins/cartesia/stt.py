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
import os
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING

import aiohttp

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    LanguageCode,
    stt,
    utils,
)
from livekit.agents.types import NOT_GIVEN

from ._recognize_streams.auto_finalize_recognize_stream import AutoFinalizeRecognizeStream
from ._recognize_streams.cartesia_recognize_stream import CartesiaRecognizeStream
from ._recognize_streams.legacy_recognize_stream import LegacyRecognizeStream
from ._stt_languages import (
    accepts_language_hints,
    is_specific_language,
    is_whisper_model,
    normalize_language_hints,
    returns_words,
    select_model,
    supports_language,
)
from .constants import AUDIO_ENCODING
from .log import logger

if TYPE_CHECKING:
    from typing import Literal

    from typing_extensions import Never

    from livekit.agents import APIConnectOptions
    from livekit.agents.types import NotGivenOr

    from .models import STTEncoding, STTLanguages, STTModels

    _ResolvedFinalTranscriptMode = Literal["auto", "legacy"]


def _is_whisper_model(model: STTModels | str) -> bool:
    return is_whisper_model(str(model))


def _base_url_to_ws_base_url(base_url: str) -> str:
    # If base_url already has a protocol, replace it, otherwise add wss://
    if base_url.startswith(("http://", "https://")):
        return base_url.replace("http", "ws", 1)
    else:
        return f"wss://{base_url}"


class STT(stt.STT):
    """Cartesia speech to text.

    Model ``ink-2`` supports:
        - Streaming
        - Turn detection
        - Interim results
        - English, French, Hindi, Japanese, and Spanish

    Model ``ink-preview`` supports:
        - Streaming
        - Turn detection
        - Interim results
        - 44 languages, language hints, and detected languages
        - Word aligned transcripts

    Model ``ink-whisper`` supports:
        - Streaming
        - Word aligned transcripts

    See also:
        https://docs.cartesia.ai/build-with-cartesia/stt-models/latest

    Examples:

        ```# Turn detecting
        from livekit.agents import AgentSession
        from livekit.plugins import cartesia

        session = AgentSession(
            stt=cartesia.STT(),
            llm=LLM(),  # choose your favorite LLM
            tts=cartesia.TTS(),
            turn_handling={
                "turn_detection": "stt",
            },
        )
        ```
    """

    def __init__(
        self,
        *,
        model: NotGivenOr[STTModels | str] = NOT_GIVEN,
        sample_rate: int = 16000,
        api_key: str | None = None,
        audio_chunk_duration_ms: int = 160,
        http_session: aiohttp.ClientSession | None = None,
        base_url: str = "https://api.cartesia.ai",
        language: STTLanguages | str | None = None,
        encoding: STTEncoding = AUDIO_ENCODING,
        turn_start_threshold: NotGivenOr[float] = NOT_GIVEN,
        turn_eager_end_threshold: NotGivenOr[float] = NOT_GIVEN,
        turn_end_threshold: NotGivenOr[float] = NOT_GIVEN,
        turn_end_timeout_ms: NotGivenOr[int] = NOT_GIVEN,
        keyterm: NotGivenOr[list[str]] = NOT_GIVEN,
        language_hint: NotGivenOr[list[str]] = NOT_GIVEN,
    ) -> None:
        """
        Create a new instance of Cartesia STT.

        Model ``ink-2`` supports:
            - Streaming
            - Turn detection
            - Interim results
            - English, French, Hindi, Japanese, and Spanish

        Model ``ink-preview`` supports:
            - Streaming
            - Turn detection
            - Interim results
            - 44 languages, language hints, and detected languages
            - Word aligned transcripts

        Model ``ink-whisper`` supports:
            - Streaming
            - Word aligned transcripts

        ``language`` and ``language_hint``:
            - ``language`` picks the default model and labels transcripts when the model
              does not detect a language.
            - On ``ink-preview``, an explicitly set, supported ``language`` is also sent as a
              language hint, unless ``language_hint`` is given.
            - ``language_hint`` lists the languages to expect. It always takes precedence over
              ``language`` and selects ``ink-preview`` when no model is given.
            - ``ink-2`` does not accept language hints.
            - Reconnects send the stream's latest requested hints. New streams start from
              this instance's hints, as last set here or with :meth:`update_options`.
            - On models that detect languages, preflight and final transcripts are labelled
              with the top detected language. Detection can be wrong on short utterances and
              right after the caller switches languages, even with hints. Hints bias the
              transcript, not the detected languages.

        See also:
            https://docs.cartesia.ai/build-with-cartesia/stt-models/latest
            https://docs.cartesia.ai/use-the-api/stt/languages

        Args:
            model: The Cartesia STT model to use. When not given, the first matching rule
                picks it: ``ink-preview`` if ``language_hint`` is nonempty; ``ink-2`` if no
                language is set or the language is English, French, Hindi, Japanese, or
                Spanish; ``ink-preview`` for its other languages; otherwise ``ink-whisper``.
            sample_rate: The sample rate of the audio in Hz. Defaults to 16 kHz.
            api_key: The Cartesia API key. If not provided, it will be read from
                the ``CARTESIA_API_KEY`` environment variable.
            audio_chunk_duration_ms: Duration in milliseconds of each audio chunk
                sent to the Cartesia STT websocket. Defaults to 160 ms.
            http_session: Optional aiohttp ClientSession to use for requests.
            base_url: The base URL for the Cartesia API.
                Defaults to ``https://api.cartesia.ai``.
            language: The language code for recognition. See ``language`` and
                ``language_hint`` above.
            encoding: The audio encoding format. Must be ``pcm_s16le``.
            turn_start_threshold: Likelihood above which the model starts a turn.
                Range 0.5-0.9, Cartesia default 0.8. Must stay above
                ``turn_eager_end_threshold``. Turn-detecting models (e.g. ``ink-2``) only.
            turn_eager_end_threshold: Likelihood below which the model emits
                ``turn.eager_end``, the early might-be-done signal. Range 0.3-0.8,
                Cartesia default 0.6. Must stay between the end and start thresholds.
                Turn-detecting models only.
            turn_end_threshold: Likelihood below which the model ends the turn.
                Range 0.05-0.5, Cartesia default 0.3. Must stay below
                ``turn_eager_end_threshold``. Turn-detecting models only.
            turn_end_timeout_ms: The longest a turn can go without new transcript text
                before the model ends it, in milliseconds. The clock restarts each time new
                text arrives, so it does not wait for the user to stop speaking, and low
                values can end a turn while the user is still talking. We recommend not
                setting it below the default. Range 640-11200, Cartesia default 5600.
                Turn-detecting models only.
            keyterm: Key terms to improve recall of specific words and phrases. ``ink-2``
                accepts up to 100 terms totaling 1200 characters; ``ink-preview`` accepts up
                to 500 terms totaling 5000 characters. Turn-detecting models only.
            language_hint: Languages to expect, for example ``["es", "en"]``. Up to 6
                distinct base codes; regional codes such as ``es-AR`` are sent as ``es``.
                Selects ``ink-preview`` when no model is given. Ignored, with a warning, on
                ``ink-2``. Turn-detecting models only.

        Raises:
            ValueError: If no API key is provided or found in environment variables,
                if a turn-detection parameter is passed with a model that does not
                support turn detection (e.g. ``ink-whisper``), or if ``language_hint``
                has more than 6 languages or, on ``ink-preview``, a language it does not
                support.

        Examples:

            ```# Turn detecting
            from livekit.agents import AgentSession
            from livekit.plugins import cartesia

            session = AgentSession(
                stt=cartesia.STT(),
                llm=LLM(),  # choose your favorite LLM
                tts=cartesia.TTS(),
                turn_handling={
                    "turn_detection": "stt",
                },
            )
            ```
        """
        resolved_api_key = api_key or os.environ.get("CARTESIA_API_KEY")
        if not resolved_api_key:
            raise ValueError(
                "Cartesia API key is required, either as argument or set"
                " CARTESIA_API_KEY environment variable"
            )

        language_code = None if language is None else LanguageCode(language)

        resolved_model: STTModels | str
        if utils.is_given(model):
            resolved_model = model
        else:
            resolved_model = select_model(
                language=language_code,
                language_hint=list(language_hint) if utils.is_given(language_hint) else None,
            )

        is_whisper = _is_whisper_model(resolved_model)

        resolved_final_transcript_mode: _ResolvedFinalTranscriptMode
        if is_whisper:
            resolved_final_transcript_mode = "legacy"
        else:
            resolved_final_transcript_mode = "auto"

        if resolved_final_transcript_mode == "legacy":
            _turns_only_params = {
                "turn_start_threshold": turn_start_threshold,
                "turn_eager_end_threshold": turn_eager_end_threshold,
                "turn_end_threshold": turn_end_threshold,
                "turn_end_timeout_ms": turn_end_timeout_ms,
                "keyterm": keyterm,
                "language_hint": language_hint,
            }
            for _param_name, _param_value in _turns_only_params.items():
                if utils.is_given(_param_value):
                    raise ValueError(
                        f"The {_param_name!r} parameter is only supported by turn-detecting"
                        f" models (e.g. ink-2); model {resolved_model!r} does not support it."
                    )

        normalized_language_hint = (
            normalize_language_hints(language_hint, model=str(resolved_model))
            if utils.is_given(language_hint)
            else None
        )

        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=resolved_final_transcript_mode != "legacy",
                aligned_transcript="word" if returns_words(str(resolved_model)) else False,
                offline_recognize=False,
                diarization=False,
            )
        )

        self._api_key = resolved_api_key
        self._audio_chunk_duration_ms = audio_chunk_duration_ms
        self._final_transcript_mode: _ResolvedFinalTranscriptMode = resolved_final_transcript_mode
        self._encoding: STTEncoding = encoding
        self._language = language_code
        self._model = resolved_model
        self._sample_rate = sample_rate
        self._session = http_session
        self._ws_base_url = _base_url_to_ws_base_url(base_url=base_url)
        self._turn_start_threshold = turn_start_threshold
        self._turn_eager_end_threshold = turn_eager_end_threshold
        self._turn_end_threshold = turn_end_threshold
        self._turn_end_timeout_ms = turn_end_timeout_ms
        self._keyterm = keyterm
        self._language_hint = normalized_language_hint
        self._language_hint_warned = False

        self._streams = weakref.WeakSet[CartesiaRecognizeStream]()

        self._warn_on_unexpected_args(language=self._language)
        if normalized_language_hint and not accepts_language_hints(str(resolved_model)):
            self._warn_language_hint_ignored()

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return "Cartesia"

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        raise NotImplementedError(
            "Cartesia STT does not support batch recognition, use stream() instead"
        )

    def stream(
        self,
        *,
        language: NotGivenOr[STTLanguages | str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> CartesiaRecognizeStream:
        if utils.is_given(language):
            resolved_language = LanguageCode(language)
        elif self._language is not None:
            resolved_language = LanguageCode(self._language)
        else:
            resolved_language = None

        if utils.is_given(language):
            self._warn_on_unexpected_args(language=resolved_language)

        if self._session is None:
            session = utils.http_context.http_session()
            self._session = session
        else:
            session = self._session

        stream: CartesiaRecognizeStream
        match self._final_transcript_mode:
            case "auto":
                stream = AutoFinalizeRecognizeStream(
                    stt=self,
                    conn_options=conn_options,
                    sample_rate=self._sample_rate,
                    encoding=self._encoding,
                    audio_chunk_duration_ms=self._audio_chunk_duration_ms,
                    model=self._model,
                    api_key=self._api_key,
                    ws_base_url=self._ws_base_url,
                    session=session,
                    language=resolved_language,
                    language_hint=self._language_hint
                    if accepts_language_hints(str(self._model))
                    else None,
                    turn_start_threshold=self._turn_start_threshold,
                    turn_eager_end_threshold=self._turn_eager_end_threshold,
                    turn_end_threshold=self._turn_end_threshold,
                    turn_end_timeout_ms=self._turn_end_timeout_ms,
                    keyterm=self._keyterm,
                )
            case "legacy":
                stream = LegacyRecognizeStream(
                    stt=self,
                    conn_options=conn_options,
                    sample_rate=self._sample_rate,
                    encoding=self._encoding,
                    audio_chunk_duration_ms=self._audio_chunk_duration_ms,
                    model=self._model,
                    api_key=self._api_key,
                    ws_base_url=self._ws_base_url,
                    session=session,
                    language=resolved_language,
                )
            case _:
                _exhaustive_check: Never = self._final_transcript_mode
                raise RuntimeError(
                    f"Cartesia STT has unexpected final_transcript_mode={_exhaustive_check}"
                )

        self._streams.add(stream)
        return stream

    async def aclose(self) -> None:
        """Close every stream created by :meth:`stream`.

        The HTTP session is left open: it is either supplied by the caller or
        owned by the shared HTTP context, so it is not ours to close.
        """
        streams = list(self._streams)
        self._streams.clear()
        # return_exceptions=True so one stream failing to close doesn't abandon the rest
        await asyncio.gather(*(stream.aclose() for stream in streams), return_exceptions=True)

    def update_options(
        self,
        *,
        language: NotGivenOr[STTLanguages | str] = NOT_GIVEN,
        model: NotGivenOr[STTModels | str] = NOT_GIVEN,
        language_hint: NotGivenOr[list[str]] = NOT_GIVEN,
    ) -> None:
        """Change Cartesia STT options.

        Also propagates changes to all :class:`SpeechStream` created by :meth:`stream`, and
        sets the defaults for streams created later. Open streams send new language hints
        right away without reconnecting. Cartesia does not acknowledge a successful update; a
        rejected one logs a warning and that connection keeps its previous hints. Each stream
        keeps the requested hints and sends them in its URL when it reconnects. To change
        only one stream, call its ``update_options()``.

        Args:
            language: Used to change the language to match what the user is speaking.
                On ``ink-preview``, it is also sent as a language hint unless
                ``language_hint`` was given.
            model: Deprecated. This is a no-op. Construct a new STT instance to change the model.
            language_hint: Replaces the language hints. Pass ``[]`` to clear them. Changing
                hints does not change the model. Ignored, with a warning, on ``ink-2``.

        Raises:
            ValueError: If ``language_hint`` has more than 6 languages or, on
                ``ink-preview``, a language it does not support. Nothing changes.
        """
        normalized_language_hint = (
            normalize_language_hints(language_hint, model=str(self._model))
            if utils.is_given(language_hint)
            else None
        )

        if utils.is_given(model) and model != self._model:
            logger.warning(
                "Cartesia STT update_options() ignores the model kwarg. Construct a new STT instance to change the model"
            )

        if utils.is_given(language):
            self._language = LanguageCode(language)
            self._warn_on_unexpected_args(language=self._language)

        stream_language_hint: NotGivenOr[list[str]] = NOT_GIVEN
        if normalized_language_hint is not None:
            if accepts_language_hints(str(self._model)):
                self._language_hint = normalized_language_hint
                stream_language_hint = normalized_language_hint
            elif normalized_language_hint:
                self._warn_language_hint_ignored()

        for stream in self._streams:
            # do not update model since this is likely user error
            stream.update_options(language=language, language_hint=stream_language_hint)

    def _warn_on_unexpected_args(self, language: LanguageCode | None) -> None:
        """Logs a warning when the model does not transcribe the configured language.

        This is not necessarily an error since the API may support languages in the future.
        """
        if (
            self._final_transcript_mode == "auto"
            and language is not None
            and is_specific_language(language)
            and not supports_language(str(self._model), language)
        ):
            logger.warning(
                "Cartesia STT model does not support the configured language; transcripts may be inaccurate",
                extra={
                    "model": self._model,
                    "language": language,
                    "hint": "omit model to choose one for this language;"
                    " see https://docs.cartesia.ai/use-the-api/stt/languages",
                },
            )

    def _warn_language_hint_ignored(self) -> None:
        if self._language_hint_warned:
            return
        self._language_hint_warned = True
        logger.warning(
            "Cartesia STT model does not accept language hints; ignoring language_hint",
            extra={"model": self._model, "hint": "use model='ink-preview' to send language hints"},
        )


@dataclass
class STTOptions:
    """
    .. deprecated::
        1.5.12 Not used anymore. Kept for backward compatibility.
    """

    model: STTModels | str
    language: LanguageCode | None
    encoding: STTEncoding
    sample_rate: int
    api_key: str
    base_url: str

    def get_http_url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def get_ws_url(self, path: str) -> str:
        return f"{_base_url_to_ws_base_url(self.base_url)}{path}"


SpeechStream = CartesiaRecognizeStream
