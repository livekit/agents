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
import concurrent.futures
import contextlib
import os
import time
from dataclasses import dataclass, replace
from typing import Any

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
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given
from livekit.agents.voice.io import TimedString

from .log import logger
from .utils import DEFAULT_REGION

# Transcribe expires a streaming request after 15 seconds without audio.
_TRANSCRIBE_IDLE_TIMEOUT = 15.0

try:
    from aws_sdk_transcribe_streaming.client import (
        AsyncTranscribeStreamingClient as TranscribeStreamingClient,
    )
    from aws_sdk_transcribe_streaming.config import AsyncTranscribeStreamingConfig as Config
    from aws_sdk_transcribe_streaming.models import (
        AudioEvent,
        AudioStream,
        AudioStreamAudioEvent,
        BadRequestException,
        LimitExceededException,
        Result,
        ServiceError,
        ServiceUnavailableException,
        StartStreamTranscriptionInput,
        TranscriptEvent,
        TranscriptResultStream,
    )
    from smithy_aws_core.identity import (
        AWSCredentialsIdentity,
        ContainerCredentialsResolver,
        EnvironmentCredentialsResolver,
        IMDSCredentialsResolver,
        StaticCredentialsResolver,
    )
    from smithy_core.aio.identity import ChainedIdentityResolver
    from smithy_core.aio.interfaces.eventstream import EventPublisher, EventReceiver
    from smithy_core.exceptions import CallError
    from smithy_http.aio.crt import AWSCRTHTTPClient

    _AWS_SDK_AVAILABLE = True
except ImportError:
    _AWS_SDK_AVAILABLE = False


@dataclass
class Credentials:
    access_key_id: str
    secret_access_key: str
    session_token: str | None = None


@dataclass
class STTOptions:
    sample_rate: int
    language: LanguageCode | None
    encoding: str
    vocabulary_name: NotGivenOr[str]
    session_id: NotGivenOr[str]
    vocab_filter_method: NotGivenOr[str]
    vocab_filter_name: NotGivenOr[str]
    show_speaker_label: NotGivenOr[bool]
    enable_channel_identification: NotGivenOr[bool]
    number_of_channels: NotGivenOr[int]
    enable_partial_results_stabilization: NotGivenOr[bool]
    partial_results_stability: NotGivenOr[str]
    language_model_name: NotGivenOr[str]
    region: str
    identify_language: bool
    identify_multiple_languages: bool
    language_options: NotGivenOr[str]
    preferred_language: NotGivenOr[str]
    vocabulary_names: NotGivenOr[str]
    vocabulary_filter_names: NotGivenOr[str]


class STT(stt.STT):
    def __init__(
        self,
        *,
        region: NotGivenOr[str] = NOT_GIVEN,
        sample_rate: int = 24000,
        language: str | None = "en-US",
        encoding: str = "pcm",
        vocabulary_name: NotGivenOr[str] = NOT_GIVEN,
        session_id: NotGivenOr[str] = NOT_GIVEN,
        vocab_filter_method: NotGivenOr[str] = NOT_GIVEN,
        vocab_filter_name: NotGivenOr[str] = NOT_GIVEN,
        show_speaker_label: NotGivenOr[bool] = NOT_GIVEN,
        enable_channel_identification: NotGivenOr[bool] = NOT_GIVEN,
        number_of_channels: NotGivenOr[int] = NOT_GIVEN,
        enable_partial_results_stabilization: NotGivenOr[bool] = NOT_GIVEN,
        partial_results_stability: NotGivenOr[str] = NOT_GIVEN,
        language_model_name: NotGivenOr[str] = NOT_GIVEN,
        credentials: NotGivenOr[Credentials] = NOT_GIVEN,
        identify_language: bool = False,
        identify_multiple_languages: bool = False,
        language_options: NotGivenOr[str] = NOT_GIVEN,
        preferred_language: NotGivenOr[str] = NOT_GIVEN,
        vocabulary_names: NotGivenOr[str] = NOT_GIVEN,
        vocabulary_filter_names: NotGivenOr[str] = NOT_GIVEN,
    ):
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                aligned_transcript="word",
                offline_recognize=False,
            )
        )

        if not _AWS_SDK_AVAILABLE:
            raise ImportError(
                "The 'aws_sdk_transcribe_streaming' package is not installed. "
                "This implementation requires Python 3.12+ and the 'aws_sdk_transcribe_streaming' dependency."
            )

        if not is_given(region):
            region = os.getenv("AWS_REGION") or DEFAULT_REGION

        if identify_language and identify_multiple_languages:
            raise ValueError(
                "identify_language and identify_multiple_languages are mutually exclusive. "
                "Set only one to True."
            )

        # When auto language detection is enabled, language_code must not be set
        lang: LanguageCode | None = None
        if not identify_language and not identify_multiple_languages:
            lang = LanguageCode(language) if language else LanguageCode("en-US")

        self._config = STTOptions(
            language=lang,
            sample_rate=sample_rate,
            encoding=encoding,
            vocabulary_name=vocabulary_name,
            session_id=session_id,
            vocab_filter_method=vocab_filter_method,
            vocab_filter_name=vocab_filter_name,
            show_speaker_label=show_speaker_label,
            enable_channel_identification=enable_channel_identification,
            number_of_channels=number_of_channels,
            enable_partial_results_stabilization=enable_partial_results_stabilization,
            partial_results_stability=partial_results_stability,
            language_model_name=language_model_name,
            region=region,
            identify_language=identify_language,
            identify_multiple_languages=identify_multiple_languages,
            language_options=language_options,
            preferred_language=preferred_language,
            vocabulary_names=vocabulary_names,
            vocabulary_filter_names=vocabulary_filter_names,
        )

        self._credentials = credentials if is_given(credentials) else None

    @property
    def model(self) -> str:
        return (
            self._config.language_model_name
            if is_given(self._config.language_model_name)
            else "unknown"
        )

    @property
    def provider(self) -> str:
        return "Amazon Transcribe"

    async def aclose(self) -> None:
        await super().aclose()

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        raise NotImplementedError("Amazon Transcribe does not support single frame recognition")

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        opts = self._config
        # language_code cannot be combined with automatic language identification
        if language and (opts.identify_language or opts.identify_multiple_languages):
            logger.warning(
                "language is ignored when identify_language or identify_multiple_languages is enabled"
            )
        elif language:
            opts = replace(opts, language=LanguageCode(language))
        return SpeechStream(
            stt=self,
            conn_options=conn_options,
            opts=opts,
            credentials=self._credentials,
        )


class SpeechStream(stt.SpeechStream):
    def __init__(
        self,
        stt: STT,
        opts: STTOptions,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        credentials: Credentials | None = None,
    ) -> None:
        super().__init__(
            stt=stt,
            conn_options=conn_options,
            sample_rate=opts.sample_rate,
            num_channels=opts.number_of_channels if is_given(opts.number_of_channels) else 1,
        )
        self._opts = opts
        self._credentials = credentials
        self._http_client: AWSCRTHTTPClient | None = None
        self._audio_duration = 0.0
        self._last_audio_duration_report_time = time.monotonic()

    async def aclose(self) -> None:
        await super().aclose()
        if self._http_client is not None:
            await self._http_client.close()

    async def _run(self) -> None:
        while await self._run_connection():
            self.start_time = time.time()

    async def _run_connection(self) -> bool:
        """Return True when Transcribe expires an idle connection and input can continue."""
        # a restarted attempt needs its own transport: the pooled HTTP/2 connection
        # of the finished stream cannot carry a second StartStreamTranscription
        if self._http_client is not None:
            await self._http_client.close()
        self._http_client = AWSCRTHTTPClient()

        stream = None
        loop = asyncio.get_running_loop()
        last_audio_at: float | None = None
        try:
            config_kwargs: dict[str, Any] = {"region": self._opts.region}
            if self._credentials:
                # Use a credentials resolver for explicit credentials
                # for some reason, Config with direct values doesn't work
                class StaticCredsResolver:
                    def __init__(self, creds: Credentials):
                        self._identity = AWSCredentialsIdentity(
                            access_key_id=creds.access_key_id,
                            secret_access_key=creds.secret_access_key,
                            session_token=creds.session_token,
                        )

                    async def get_identity(self, **kwargs: Any) -> AWSCredentialsIdentity:
                        return self._identity

                config_kwargs["aws_credentials_identity_resolver"] = StaticCredsResolver(
                    self._credentials
                )
            else:
                config_kwargs["aws_credentials_identity_resolver"] = ChainedIdentityResolver(
                    resolvers=(
                        StaticCredentialsResolver(),
                        EnvironmentCredentialsResolver(),
                        ContainerCredentialsResolver(http_client=self._http_client),
                        IMDSCredentialsResolver(http_client=self._http_client),
                    )
                )

            client: TranscribeStreamingClient = TranscribeStreamingClient(
                config=await Config.resolve(transport=self._http_client, **config_kwargs)
            )

            live_config = {
                "media_sample_rate_hertz": self._opts.sample_rate,
                "media_encoding": self._opts.encoding,
                "vocabulary_name": self._opts.vocabulary_name,
                "session_id": self._opts.session_id,
                "vocab_filter_method": self._opts.vocab_filter_method,
                "vocab_filter_name": self._opts.vocab_filter_name,
                "show_speaker_label": self._opts.show_speaker_label,
                "enable_channel_identification": self._opts.enable_channel_identification,
                "number_of_channels": self._opts.number_of_channels,
                "enable_partial_results_stabilization": self._opts.enable_partial_results_stabilization,
                "partial_results_stability": self._opts.partial_results_stability,
                "language_model_name": self._opts.language_model_name,
            }

            # Auto language detection is mutually exclusive with language_code
            if self._opts.identify_language:
                live_config["identify_language"] = True
                if is_given(self._opts.language_options):
                    live_config["language_options"] = self._opts.language_options
                if is_given(self._opts.preferred_language):
                    live_config["preferred_language"] = self._opts.preferred_language
                if is_given(self._opts.vocabulary_names):
                    live_config["vocabulary_names"] = self._opts.vocabulary_names
                if is_given(self._opts.vocabulary_filter_names):
                    live_config["vocabulary_filter_names"] = self._opts.vocabulary_filter_names
            elif self._opts.identify_multiple_languages:
                live_config["identify_multiple_languages"] = True
                if is_given(self._opts.language_options):
                    live_config["language_options"] = self._opts.language_options
                if is_given(self._opts.preferred_language):
                    live_config["preferred_language"] = self._opts.preferred_language
                if is_given(self._opts.vocabulary_names):
                    live_config["vocabulary_names"] = self._opts.vocabulary_names
                if is_given(self._opts.vocabulary_filter_names):
                    live_config["vocabulary_filter_names"] = self._opts.vocabulary_filter_names
            else:
                if self._opts.language:
                    live_config["language_code"] = self._opts.language

            filtered_config: dict[str, Any] = {}
            for k, v in live_config.items():
                if isinstance(v, bool):
                    filtered_config[k] = v
                elif isinstance(v, (int, float)):
                    filtered_config[k] = v
                elif v is not None and is_given(v):
                    filtered_config[k] = v

            drain_started = asyncio.Event()

            connection_started = loop.time()
            stream = await client.start_stream_transcription(
                input=StartStreamTranscriptionInput(**filtered_config)
            )
            self._input_ch.restart_provider_clock()

            # Get the output stream
            _, output_stream = await stream.await_output()
            last_audio_at = connection_started

            async def input_generator(
                audio_stream: EventPublisher[AudioStream],
            ) -> None:
                nonlocal last_audio_at
                try:
                    async for frame in self._input_ch:
                        if isinstance(frame, rtc.AudioFrame):
                            last_audio_at = None
                            await audio_stream.send(
                                AudioStreamAudioEvent(
                                    value=AudioEvent(audio_chunk=frame.data.tobytes())
                                )
                            )
                            last_audio_at = loop.time()
                            self._audio_duration += frame.duration
                            self._maybe_emit_recognition_usage()
                        elif isinstance(frame, self._FlushSentinel):
                            self._emit_recognition_usage()
                finally:
                    self._emit_recognition_usage()
                # End the write side only after all queued audio was accepted.
                drain_started.set()
                try:
                    await audio_stream.send(
                        AudioStreamAudioEvent(value=AudioEvent(audio_chunk=b""))
                    )
                    await audio_stream.close()
                except Exception as e:
                    raise APIConnectionError("AWS Transcribe end-of-stream send failed") from e

            async def handle_transcript_events(
                output_stream: EventReceiver[TranscriptResultStream],
            ) -> None:
                try:
                    async for event in output_stream:
                        if isinstance(event.value, TranscriptEvent):
                            self._process_transcript_event(event.value)
                            self._mark_provider_progress()
                except concurrent.futures.InvalidStateError as e:
                    raise APIConnectionError("AWS Transcribe output stream failed") from e

            await self._run_connection_tasks(
                asyncio.create_task(input_generator(stream.input_stream)),
                asyncio.create_task(handle_transcript_events(output_stream)),
                drain_started=drain_started,
            )
            return False
        except BadRequestException as e:
            if e.message and e.message.startswith("Your request timed out"):
                if (
                    "no new audio was received" in e.message
                    and last_audio_at is not None
                    and loop.time() - last_audio_at >= _TRANSCRIBE_IDLE_TIMEOUT
                    and not (self._input_ch.closed and self._input_ch.empty())
                ):
                    return True
                raise APIConnectionError("AWS Transcribe stream timed out") from e
            raise APIStatusError(
                "AWS Transcribe rejected the stream", status_code=400, body=e.message
            ) from None
        except ServiceError as e:
            # The event stream raises these at connect time and mid-stream. The stream quota
            # and server faults are transient, so they are retryable as 429 and 5xx.
            if isinstance(e, LimitExceededException):
                status_code = 429
            elif isinstance(e, ServiceUnavailableException):
                status_code = 503
            elif e.fault == "server":
                status_code = 500
            else:
                status_code = 400
            raise APIStatusError(
                f"AWS Transcribe failed ({type(e).__name__})",
                status_code=status_code,
                body=e.message,
            ) from None
        except CallError as e:
            # Errors the service model doesn't name, such as a 403 for rejected credentials.
            # The SDK sets fault from the HTTP status: client below 500, server otherwise.
            if e.is_throttling_error:
                status_code = 429
            elif e.is_timeout_error:
                status_code = 408
            elif e.fault == "server":
                status_code = 500
            elif e.fault == "client":
                status_code = 400
            else:
                raise APIConnectionError("AWS Transcribe failed") from e
            raise APIStatusError(
                "AWS Transcribe failed", status_code=status_code, body=e.message
            ) from None
        finally:
            # Close the input stream even if await_output() failed before the tasks started.
            if stream is not None:
                with contextlib.suppress(Exception):
                    await stream.input_stream.close()
            if self._http_client is not None:
                await self._http_client.close()
                self._http_client = None

    def _maybe_emit_recognition_usage(self) -> None:
        if time.monotonic() - self._last_audio_duration_report_time >= 5.0:
            self._emit_recognition_usage()

    def _emit_recognition_usage(self) -> None:
        if self._audio_duration <= 0.0:
            return

        audio_duration = self._audio_duration
        self._audio_duration = 0.0
        self._last_audio_duration_report_time = time.monotonic()
        with contextlib.suppress(utils.aio.ChanClosed):
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.RECOGNITION_USAGE,
                    recognition_usage=stt.RecognitionUsage(audio_duration=audio_duration),
                )
            )

    def _process_transcript_event(self, transcript_event: TranscriptEvent) -> None:
        if not transcript_event.transcript or not transcript_event.transcript.results:
            return

        stream = transcript_event.transcript.results
        for resp in stream:
            if resp.start_time is not None and resp.start_time == 0.0:
                self._event_ch.send_nowait(
                    stt.SpeechEvent(type=stt.SpeechEventType.START_OF_SPEECH)
                )

            if resp.end_time is not None and resp.end_time > 0.0:
                if resp.is_partial:
                    self._event_ch.send_nowait(
                        stt.SpeechEvent(
                            type=stt.SpeechEventType.INTERIM_TRANSCRIPT,
                            alternatives=[self._streaming_recognize_response_to_speech_data(resp)],
                        )
                    )

                else:
                    self._event_ch.send_nowait(
                        stt.SpeechEvent(
                            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                            alternatives=[self._streaming_recognize_response_to_speech_data(resp)],
                        )
                    )

            if not resp.is_partial:
                self._event_ch.send_nowait(stt.SpeechEvent(type=stt.SpeechEventType.END_OF_SPEECH))

    def _streaming_recognize_response_to_speech_data(self, resp: Result) -> stt.SpeechData:
        confidence = 0.0
        if resp.alternatives and (items := resp.alternatives[0].items):
            confidence = items[0].confidence or 0.0

        detected_lang = resp.language_code or self._opts.language or "en-US"

        # Populate source_languages when language identification is active
        source_languages: list[LanguageCode] | None = None
        if (
            self._opts.identify_language or self._opts.identify_multiple_languages
        ) and resp.language_code:
            source_languages = [LanguageCode(resp.language_code)]

        return stt.SpeechData(
            language=LanguageCode(detected_lang),
            start_time=(resp.start_time or 0.0) + self.start_time_offset,
            end_time=(resp.end_time or 0.0) + self.start_time_offset,
            text=resp.alternatives[0].transcript if resp.alternatives else "",
            confidence=confidence,
            source_languages=source_languages,
            words=[
                TimedString(
                    text=item.content,
                    start_time=item.start_time + self.start_time_offset,
                    end_time=item.end_time + self.start_time_offset,
                    start_time_offset=self.start_time_offset,
                    confidence=item.confidence or 0.0,
                )
                for item in resp.alternatives[0].items
            ]
            if resp.alternatives and resp.alternatives[0].items
            else None,
        )
