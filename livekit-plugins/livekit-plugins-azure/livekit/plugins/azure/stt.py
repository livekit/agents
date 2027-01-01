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
import contextlib
import json
import os
import time
import weakref
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from typing import Any

import azure.cognitiveservices.speech as speechsdk  # type: ignore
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
from livekit.agents.stt import SpeechData
from livekit.agents.telemetry.trace_types import ATTR_LK_ERROR
from livekit.agents.types import (
    NOT_GIVEN,
    NotGivenOr,
)
from livekit.agents.utils import is_given

from .log import logger


@dataclass
class STTOptions:
    speech_key: NotGivenOr[str]
    speech_region: NotGivenOr[str]
    # see https://learn.microsoft.com/en-us/azure/ai-services/speech-service/speech-container-stt?tabs=container#use-the-container
    speech_host: NotGivenOr[str]
    # for using Microsoft Entra auth (see https://learn.microsoft.com/en-us/azure/ai-services/speech-service/how-to-configure-azure-ad-auth?tabs=portal&pivots=programming-language-python)
    speech_auth_token: NotGivenOr[str]
    sample_rate: int
    num_channels: int
    segmentation_silence_timeout_ms: NotGivenOr[int]
    segmentation_max_time_ms: NotGivenOr[int]
    segmentation_strategy: NotGivenOr[str]
    language: list[
        str
    ]  # see https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=stt
    speech_endpoint: NotGivenOr[str] = NOT_GIVEN
    profanity: NotGivenOr[speechsdk.enums.ProfanityOption] = NOT_GIVEN
    phrase_list: NotGivenOr[list[str] | None] = NOT_GIVEN
    explicit_punctuation: bool = False
    true_text_post_processing: bool = False
    # stored as JSON: the SDK config wraps a native handle, which can't be deep-copied per stream
    pronunciation_assessment: str | None = None


class STT(stt.STT):
    def __init__(
        self,
        *,
        speech_key: NotGivenOr[str] = NOT_GIVEN,
        speech_region: NotGivenOr[str] = NOT_GIVEN,
        speech_host: NotGivenOr[str] = NOT_GIVEN,
        speech_auth_token: NotGivenOr[str] = NOT_GIVEN,
        sample_rate: int = 16000,
        num_channels: int = 1,
        segmentation_silence_timeout_ms: NotGivenOr[int] = NOT_GIVEN,
        segmentation_max_time_ms: NotGivenOr[int] = NOT_GIVEN,
        segmentation_strategy: NotGivenOr[str] = NOT_GIVEN,
        # Azure handles multiple languages and can auto-detect the language used. It requires the candidate set to be set.  # noqa: E501
        language: NotGivenOr[str | list[str] | None] = NOT_GIVEN,
        profanity: NotGivenOr[speechsdk.enums.ProfanityOption] = NOT_GIVEN,
        speech_endpoint: NotGivenOr[str] = NOT_GIVEN,
        phrase_list: NotGivenOr[list[str] | None] = NOT_GIVEN,
        explicit_punctuation: bool = False,
        true_text_post_processing: bool = False,
        pronunciation_assessment: speechsdk.PronunciationAssessmentConfig | None = None,
    ):
        """
        Create a new instance of Azure STT.

        Either ``speech_host`` or ``speech_key`` and ``speech_region`` or
        ``speech_auth_token`` and ``speech_region`` or
        ``speech_key`` and ``speech_endpoint``
        must be set using arguments.
         Alternatively,  set the ``AZURE_SPEECH_HOST``, ``AZURE_SPEECH_KEY``
        and ``AZURE_SPEECH_REGION`` environmental variables, respectively.
        ``speech_auth_token`` must be set using the arguments as it's an ephemeral token.

        Args:
            phrase_list: List of words or phrases to boost recognition accuracy.
                        Azure will give higher priority to these phrases during recognition.
            explicit_punctuation: Controls punctuation behavior. If True, enables explicit punctuation mode
                        where punctuation marks are added explicitly. If False (default), uses Azure's
                        default punctuation behavior.
            true_text_post_processing: Enables Azure "TrueText" post-processing in the recognition result.
            pronunciation_assessment: Assess pronunciation on the streaming recognition itself,
                        so the same audio isn't sent (and billed) twice. Each final transcript then
                        carries Azure's assessment in ``SpeechData.metadata["pronunciation_assessment"]``
                        (scores and per-word breakdown, as returned by Azure). Leave
                        ``reference_text`` empty for unscripted assessment.
        """

        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                aligned_transcript="chunk",
                offline_recognize=False,
            )
        )
        if not language or not is_given(language):
            language = ["en-US"]

        if isinstance(language, str):
            language = [LanguageCode(language)]
        else:
            language = [LanguageCode(lg) for lg in language]

        if not is_given(speech_host):
            speech_host = os.environ.get("AZURE_SPEECH_HOST") or NOT_GIVEN

        if not is_given(speech_key):
            speech_key = os.environ.get("AZURE_SPEECH_KEY") or NOT_GIVEN

        if not is_given(speech_region):
            speech_region = os.environ.get("AZURE_SPEECH_REGION") or NOT_GIVEN

        if not (
            is_given(speech_host)
            or (is_given(speech_key) and is_given(speech_region))
            or (is_given(speech_auth_token) and is_given(speech_region))
            or (is_given(speech_key) and is_given(speech_endpoint))
        ):
            raise ValueError(
                "AZURE_SPEECH_HOST or AZURE_SPEECH_KEY and AZURE_SPEECH_REGION or speech_auth_token and AZURE_SPEECH_REGION or AZURE_SPEECH_KEY and speech_endpoint must be set"  # noqa: E501
            )

        if speech_region and speech_endpoint:
            logger.warning("speech_region and speech_endpoint both are set, using speech_endpoint")
            speech_region = NOT_GIVEN

        self._config = STTOptions(
            speech_key=speech_key,
            speech_region=speech_region,
            speech_host=speech_host,
            speech_auth_token=speech_auth_token,
            language=language,
            sample_rate=sample_rate,
            num_channels=num_channels,
            segmentation_silence_timeout_ms=segmentation_silence_timeout_ms,
            segmentation_max_time_ms=segmentation_max_time_ms,
            segmentation_strategy=segmentation_strategy,
            profanity=profanity,
            speech_endpoint=speech_endpoint,
            phrase_list=phrase_list,
            explicit_punctuation=explicit_punctuation,
            true_text_post_processing=true_text_post_processing,
            pronunciation_assessment=(
                pronunciation_assessment.to_json() if pronunciation_assessment else None
            ),
        )
        self._streams = weakref.WeakSet[SpeechStream]()

    @property
    def model(self) -> str:
        return "unknown"

    @property
    def provider(self) -> str:
        return "Azure STT"

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        raise NotImplementedError("Azure STT does not support single frame recognition")

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        config = deepcopy(self._config)
        if is_given(language):
            config.language = [LanguageCode(language)]
        stream = SpeechStream(stt=self, opts=config, conn_options=conn_options)
        self._streams.add(stream)
        return stream

    def update_options(
        self,
        *,
        language: NotGivenOr[list[str] | str] = NOT_GIVEN,
        segmentation_silence_timeout_ms: NotGivenOr[int] = NOT_GIVEN,
        segmentation_max_time_ms: NotGivenOr[int] = NOT_GIVEN,
        segmentation_strategy: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        if is_given(language):
            if isinstance(language, str):
                language = [LanguageCode(language)]
            else:
                language = [LanguageCode(lg) for lg in language]
            self._config.language = language
        if is_given(segmentation_silence_timeout_ms):
            self._config.segmentation_silence_timeout_ms = segmentation_silence_timeout_ms
        if is_given(segmentation_max_time_ms):
            self._config.segmentation_max_time_ms = segmentation_max_time_ms
        if is_given(segmentation_strategy):
            self._config.segmentation_strategy = segmentation_strategy

        for stream in self._streams:
            stream.update_options(
                language=language,
                segmentation_silence_timeout_ms=segmentation_silence_timeout_ms,
                segmentation_max_time_ms=segmentation_max_time_ms,
                segmentation_strategy=segmentation_strategy,
            )


class SpeechStream(stt.SpeechStream):
    def __init__(self, *, stt: STT, opts: STTOptions, conn_options: APIConnectOptions) -> None:
        super().__init__(
            stt=stt,
            conn_options=conn_options,
            sample_rate=opts.sample_rate,
            num_channels=opts.num_channels,
        )
        self._opts = opts
        self._speaking = False
        self._final_alternatives: list[SpeechData] = []

        self._session_stopped_event = asyncio.Event()
        self._session_started_event = asyncio.Event()

        self._loop = asyncio.get_running_loop()
        self._reconnect_event = asyncio.Event()
        self._cancellation_error: speechsdk.CancellationDetails | None = None
        self._audio_duration = 0.0
        self._last_audio_duration_report_time = time.monotonic()

    def update_options(
        self,
        *,
        language: NotGivenOr[list[str]] = NOT_GIVEN,
        segmentation_silence_timeout_ms: NotGivenOr[int] = NOT_GIVEN,
        segmentation_max_time_ms: NotGivenOr[int] = NOT_GIVEN,
        segmentation_strategy: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        if is_given(language):
            self._opts.language = language
        if is_given(segmentation_silence_timeout_ms):
            self._opts.segmentation_silence_timeout_ms = segmentation_silence_timeout_ms
        if is_given(segmentation_max_time_ms):
            self._opts.segmentation_max_time_ms = segmentation_max_time_ms
        if is_given(segmentation_strategy):
            self._opts.segmentation_strategy = segmentation_strategy
        self._reconnect_event.set()

    async def _run(self) -> None:
        drain_started = asyncio.Event()

        async def process_input() -> None:
            async for input in self._input_ch:
                if isinstance(input, rtc.AudioFrame):
                    self._audio_duration += input.duration
                    self._maybe_emit_recognition_usage()
                    self._stream.write(input.data.tobytes())
                elif isinstance(input, self._FlushSentinel):
                    self._emit_recognition_usage()
            self._emit_recognition_usage()

        async def send() -> None:
            await process_input()
            drain_started.set()
            self._stream.close()

        async def receive() -> None:
            await self._session_stopped_event.wait()
            if self._cancellation_error is not None:
                raise _cancellation_to_api_error(self._cancellation_error)

        while True:
            self._session_started_event = asyncio.Event()
            self._session_stopped_event = asyncio.Event()
            self._cancellation_error = None
            self._final_alternatives = []

            self._stream = speechsdk.audio.PushAudioInputStream(
                stream_format=speechsdk.audio.AudioStreamFormat(
                    samples_per_second=self._opts.sample_rate,
                    bits_per_sample=16,
                    channels=self._opts.num_channels,
                )
            )
            self._recognizer = _create_speech_recognizer(config=self._opts, stream=self._stream)
            for signal, callback in (
                (self._recognizer.recognizing, self._on_recognizing),
                (self._recognizer.recognized, self._on_recognized),
                (self._recognizer.speech_start_detected, self._on_speech_start),
                (self._recognizer.speech_end_detected, self._on_speech_end),
                (self._recognizer.session_started, self._on_session_started),
                (self._recognizer.session_stopped, self._on_session_stopped),
                (self._recognizer.canceled, self._on_canceled),
            ):
                signal.connect(partial(self._dispatch_event, self._recognizer, callback))
            self._recognizer.start_continuous_recognition()

            try:
                await asyncio.wait_for(
                    self._session_started_event.wait(), self._conn_options.timeout
                )

                drain_started.clear()
                self._input_ch.restart_provider_clock()

                reconnect = await self._run_connection_tasks(
                    asyncio.create_task(send()),
                    asyncio.create_task(receive()),
                    reconnect=self._reconnect_event,
                    drain_started=drain_started,
                )
                if reconnect:
                    self._reconnect_event.clear()
                    self._stream.close()
                    try:
                        await asyncio.wait_for(receive(), self._conn_options.final_response_timeout)
                    except asyncio.TimeoutError as e:
                        raise APITimeoutError("Azure STT final response timed out") from e

                if not reconnect:
                    break
            finally:

                def _cleanup() -> None:
                    self._recognizer.stop_continuous_recognition()
                    del self._recognizer

                await asyncio.to_thread(_cleanup)

    def _dispatch_event(
        self, recognizer: speechsdk.SpeechRecognizer, callback: Callable[[Any], None], evt: Any
    ) -> None:
        def dispatch() -> None:
            if getattr(self, "_recognizer", None) is recognizer:
                callback(evt)

        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(dispatch)

    def _on_recognized(self, evt: speechsdk.SpeechRecognitionEventArgs) -> None:
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self._mark_provider_progress)
        res = speechsdk.AutoDetectSourceLanguageResult(evt.result)
        detected_lg = LanguageCode(res.language or "")
        text = evt.result.text.strip()
        if not text:
            return

        if not detected_lg and self._opts.language:
            detected_lg = LanguageCode(self._opts.language[0])

        metadata = None
        if self._opts.pronunciation_assessment:
            assessment = _pronunciation_assessment(evt.result)
            if assessment is not None:
                metadata = {"pronunciation_assessment": assessment}

        # TODO: @chenghao-mou get confidence from NBest with `detailed` output format
        final_data = stt.SpeechData(
            language=detected_lg,
            confidence=1.0,
            text=evt.result.text,
            start_time=evt.result.offset / 10**7 + self.start_time_offset,
            end_time=(evt.result.offset + evt.result.duration) / 10**7 + self.start_time_offset,
            metadata=metadata,
        )
        self._final_alternatives = [final_data] if evt.result.duration > 0 else []

        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(
                self._event_ch.send_nowait,
                stt.SpeechEvent(
                    type=stt.SpeechEventType.FINAL_TRANSCRIPT, alternatives=[final_data]
                ),
            )

    def _maybe_emit_recognition_usage(self) -> None:
        if time.monotonic() - self._last_audio_duration_report_time >= 5.0:
            self._emit_recognition_usage()

    def _emit_recognition_usage(self) -> None:
        if self._audio_duration <= 0.0:
            return

        audio_duration = self._audio_duration
        self._audio_duration = 0.0
        self._last_audio_duration_report_time = time.monotonic()
        with contextlib.suppress(RuntimeError):
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.RECOGNITION_USAGE,
                    recognition_usage=stt.RecognitionUsage(audio_duration=audio_duration),
                )
            )

    def _on_recognizing(self, evt: speechsdk.SpeechRecognitionEventArgs) -> None:
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self._mark_provider_progress)
        res = speechsdk.AutoDetectSourceLanguageResult(evt.result)
        detected_lg = LanguageCode(res.language or "")
        text = evt.result.text.strip()
        if not text:
            return

        if not detected_lg and self._opts.language:
            detected_lg = LanguageCode(self._opts.language[0])

        interim_data = stt.SpeechData(
            language=detected_lg,
            confidence=0.0,
            text=evt.result.text,
            start_time=evt.result.offset / 10**7 + self.start_time_offset,
            end_time=(evt.result.offset + evt.result.duration) / 10**7 + self.start_time_offset,
        )
        self._final_alternatives = []

        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(
                self._event_ch.send_nowait,
                stt.SpeechEvent(
                    type=stt.SpeechEventType.INTERIM_TRANSCRIPT,
                    alternatives=[interim_data],
                ),
            )

    def _on_speech_start(self, evt: speechsdk.SpeechRecognitionEventArgs) -> None:
        self._final_alternatives = []
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self._mark_provider_progress)
        if self._speaking:
            return

        self._speaking = True

        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(
                self._event_ch.send_nowait,
                stt.SpeechEvent(type=stt.SpeechEventType.START_OF_SPEECH),
            )

    def _on_speech_end(self, evt: speechsdk.RecognitionEventArgs) -> None:
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self._mark_provider_progress)
        if not self._speaking:
            return

        self._speaking = False
        # At stream close, the SDK's event offset can include trailing silence.
        # A completed transcript reports the duration of recognized speech.
        alternatives = self._final_alternatives
        if not alternatives and evt.offset > 0:
            alternatives = [
                stt.SpeechData(
                    language=LanguageCode(""),
                    text="",
                    end_time=evt.offset / 10**7 + self.start_time_offset,
                )
            ]
        self._final_alternatives = []

        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(
                self._event_ch.send_nowait,
                stt.SpeechEvent(
                    type=stt.SpeechEventType.END_OF_SPEECH,
                    alternatives=alternatives,
                ),
            )

    def _on_session_started(self, evt: speechsdk.SpeechRecognitionEventArgs) -> None:
        self._session_started_event.set()

        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self._session_started_event.set)

    def _on_session_stopped(self, evt: speechsdk.SpeechRecognitionEventArgs) -> None:
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self._session_stopped_event.set)

    def _on_canceled(self, evt: speechsdk.SpeechRecognitionCanceledEventArgs) -> None:
        if evt.cancellation_details.reason == speechsdk.CancellationReason.Error:
            logger.warning(
                "Azure canceled speech recognition",
                extra={
                    "code": evt.cancellation_details.code,
                    "reason": evt.cancellation_details.reason,
                    "error_details": evt.cancellation_details.error_details,
                    ATTR_LK_ERROR: evt.cancellation_details,
                },
            )
            # Azure does not always emit session_stopped after an error cancellation, so
            # surface it here to wake _run; the base class then retries and can fall back.
            self._cancellation_error = evt.cancellation_details
            with contextlib.suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._session_stopped_event.set)


# Azure reports why it canceled a stream as an error code, not an HTTP status. The codes that
# are missing here (connection failures, timeouts, SDK errors) stay connection errors.
_CANCELLATION_STATUS_CODES = {
    speechsdk.CancellationErrorCode.BadRequest: 400,
    speechsdk.CancellationErrorCode.AuthenticationFailure: 401,
    speechsdk.CancellationErrorCode.Forbidden: 403,
    speechsdk.CancellationErrorCode.TooManyRequests: 429,
    speechsdk.CancellationErrorCode.ServiceError: 500,
    speechsdk.CancellationErrorCode.ServiceUnavailable: 503,
}


def _cancellation_to_api_error(details: speechsdk.CancellationDetails) -> APIError:
    """Convert an Azure error cancellation to the matching API error.

    A rejected key or request becomes a 4xx status error, which the base class does not retry.
    """
    message = f"Azure STT canceled: {details.error_details or details.reason} ({details.code})"
    status_code = _CANCELLATION_STATUS_CODES.get(details.code)
    if status_code is None:
        return APIConnectionError(message)
    return APIStatusError(message, status_code=status_code, body=details.error_details)


def _create_speech_recognizer(
    *, config: STTOptions, stream: speechsdk.audio.AudioInputStream
) -> speechsdk.SpeechRecognizer:
    # let the SpeechConfig constructor to validate the arguments
    speech_config = speechsdk.SpeechConfig(
        subscription=config.speech_key if is_given(config.speech_key) else None,
        region=config.speech_region if is_given(config.speech_region) else None,
        endpoint=config.speech_endpoint if is_given(config.speech_endpoint) else None,
        host=config.speech_host if is_given(config.speech_host) else None,
        auth_token=config.speech_auth_token if is_given(config.speech_auth_token) else None,
    )

    if config.segmentation_silence_timeout_ms:
        speech_config.set_property(
            speechsdk.enums.PropertyId.Speech_SegmentationSilenceTimeoutMs,
            str(config.segmentation_silence_timeout_ms),
        )
    if config.segmentation_max_time_ms:
        speech_config.set_property(
            speechsdk.enums.PropertyId.Speech_SegmentationMaximumTimeMs,
            str(config.segmentation_max_time_ms),
        )
    if config.segmentation_strategy:
        speech_config.set_property(
            speechsdk.enums.PropertyId.Speech_SegmentationStrategy,
            str(config.segmentation_strategy),
        )
    if is_given(config.profanity):
        speech_config.set_profanity(config.profanity)

    # Set punctuation behavior if specified
    if config.explicit_punctuation:
        speech_config.set_service_property(
            "punctuation", "explicit", speechsdk.ServicePropertyChannel.UriQueryParameter
        )
    if config.true_text_post_processing:
        speech_config.set_property(
            speechsdk.enums.PropertyId.SpeechServiceResponse_PostProcessingOption, "TrueText"
        )

    kwargs: dict[str, Any] = {}
    if config.language and len(config.language) > 1:
        # Enable Continuous LanguageCode ID for multiple languages
        # This ensures language detection updates throughout the streaming session
        speech_config.set_property(
            speechsdk.PropertyId.SpeechServiceConnection_LanguageIdMode, "Continuous"
        )
        kwargs["auto_detect_source_language_config"] = (
            speechsdk.languageconfig.AutoDetectSourceLanguageConfig(languages=config.language)
        )
    elif config.language and len(config.language) == 1:
        kwargs["language"] = config.language[0]

    audio_config = speechsdk.audio.AudioConfig(stream=stream)
    speech_recognizer = speechsdk.SpeechRecognizer(
        speech_config=speech_config, audio_config=audio_config, **kwargs
    )

    # Add phrase list for keyword boosting if provided
    if is_given(config.phrase_list) and isinstance(config.phrase_list, list) and config.phrase_list:
        phrase_list_grammar = speechsdk.PhraseListGrammar.from_recognizer(speech_recognizer)
        for phrase in config.phrase_list:
            phrase_list_grammar.addPhrase(phrase)

    if config.pronunciation_assessment:
        speechsdk.PronunciationAssessmentConfig(
            json_string=config.pronunciation_assessment
        ).apply_to(speech_recognizer)

    return speech_recognizer


def _pronunciation_assessment(result: speechsdk.SpeechRecognitionResult) -> dict[str, Any] | None:
    """Best hypothesis of Azure's detailed result: assessment scores and per-word breakdown."""
    if not result.json:
        return None
    try:
        best = json.loads(result.json)["NBest"][0]
    except (ValueError, KeyError, IndexError, TypeError):
        # the payload holds the transcript, so keep it out of the log
        logger.warning("could not read the Azure pronunciation assessment result")
        return None
    return best if isinstance(best, dict) and "PronunciationAssessment" in best else None
