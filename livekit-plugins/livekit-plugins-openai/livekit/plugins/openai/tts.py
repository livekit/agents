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
import json
from contextlib import AsyncExitStack
from dataclasses import dataclass, replace
from typing import Literal

import httpx2 as httpx
from websockets.exceptions import InvalidStatus

import openai
from livekit import rtc
from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    tokenize,
    tts,
    utils,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr
from livekit.agents.utils import aio, is_given
from openai.resources.realtime.realtime import AsyncRealtimeConnection

from .log import logger
from .models import TTSModels, TTSVoices
from .utils import AsyncAzureADTokenProvider, get_base_url

SAMPLE_RATE = 24000
NUM_CHANNELS = 1

REALTIME_MODEL = "gpt-realtime-2.1-mini"
LEGACY_DEFAULT_SPEECH_MODEL = "gpt-4o-mini-tts"
DEFAULT_VOICE = "ash"

RESPONSE_FORMATS = Literal["mp3", "opus", "aac", "flac", "wav", "pcm"] | str

# Models that use audio stream format (character-based billing)
AUDIO_STREAM_MODELS = {"tts-1", "tts-1-hd"}
_RATE_LIMIT_CODES = {"rate_limit_exceeded", "inference_rate_limit_exceeded"}

SSE_CONTENT_TYPE = "text/event-stream"

# Content types `AudioEmitter` knows how to decode, mirroring the codecs decoder table.
DECODABLE_CONTENT_TYPES = frozenset(
    {
        "audio/mpeg",
        "audio/mp3",
        "audio/x-mpeg",
        "audio/aac",
        "audio/x-aac",
        "audio/flac",
        "audio/x-flac",
        "audio/wav",
        "audio/wave",
        "audio/x-wav",
        "audio/opus",
        "audio/ogg",
        "audio/webm",
        "audio/mp4",
        "audio/pcm",
    }
)


@dataclass
class _TTSOptions:
    model: TTSModels | str
    voice: TTSVoices | str
    speed: float
    instructions: str | None
    response_format: RESPONSE_FORMATS


class TTS(tts.TTS):
    def __init__(
        self,
        *,
        model: NotGivenOr[TTSModels | str] = NOT_GIVEN,
        voice: TTSVoices | str = DEFAULT_VOICE,
        speed: float = 1.0,
        sample_rate: int = SAMPLE_RATE,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        client: openai.AsyncClient | None = None,
        response_format: NotGivenOr[RESPONSE_FORMATS] = NOT_GIVEN,
    ) -> None:
        """
        Create a new instance of OpenAI TTS.

        ``api_key`` must be set to your OpenAI API key, either using the argument or by setting the
        ``OPENAI_API_KEY`` environmental variable.

        Hosted OpenAI defaults to ``gpt-realtime-2.1-mini`` and logs a migration warning
        if you omit ``model``. Selecting a retiring model raises ``ValueError``. Realtime
        may rephrase text. It uses Realtime voices and speeds (0.25 to 1.5) and
        returns 24 kHz PCM, resampled to ``sample_rate``. Streaming sends complete
        sentences over one WebSocket. Azure and custom endpoints keep the HTTP
        Speech API default. Only HTTP uses ``response_format``.

        For the Speech API, ``sample_rate`` is the output sample rate, in Hz. Encoded audio, including the default MP3
        format, is decoded and resampled to this rate. For raw PCM, it must match the provider's
        sample rate; raw PCM is not resampled.
        """
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate < 10:
            raise ValueError(
                f"OpenAI TTS sample_rate must be an integer of at least 10 Hz, got {sample_rate}"
            )

        self._is_azure = isinstance(client, openai.AsyncAzureOpenAI)
        endpoint = (
            client.base_url
            if client
            else httpx.URL(get_base_url(base_url if is_given(base_url) else None))
        )
        host = endpoint.host.rstrip(".")
        self._is_hosted = not self._is_azure and (
            host == "api.openai.com" or host.endswith(".api.openai.com")
        )
        if not is_given(model):
            model = REALTIME_MODEL if self._is_hosted else LEGACY_DEFAULT_SPEECH_MODEL
            if self._is_hosted:
                logger.warning(
                    "Hosted OpenAI TTS now defaults to %s. Realtime may rephrase text "
                    "and supports different voices and speeds. "
                    "The transcription node receives text without sentence timestamps "
                    "even when use_tts_aligned_transcript=True. "
                    'Set model="%s" explicitly to silence this warning.',
                    REALTIME_MODEL,
                    REALTIME_MODEL,
                )
        self._validate_model(model)
        super().__init__(
            capabilities=tts.TTSCapabilities(
                streaming=not self._is_azure and model == REALTIME_MODEL
            ),
            sample_rate=sample_rate,
            num_channels=NUM_CHANNELS,
        )

        if is_given(api_key) and not api_key:
            raise ValueError(
                "OpenAI API key is required, either as argument or set"
                " OPENAI_API_KEY environment variable"
            )
        self._owns_client = client is None
        self._client = client or openai.AsyncClient(
            max_retries=0,
            api_key=api_key if is_given(api_key) else None,
            base_url=base_url if is_given(base_url) else None,
            http_client=httpx.AsyncClient(
                timeout=httpx.Timeout(connect=15.0, read=5.0, write=5.0, pool=5.0),
                follow_redirects=True,
                limits=httpx.Limits(
                    max_connections=50, max_keepalive_connections=50, keepalive_expiry=120
                ),
            ),
        )

        self._opts = _TTSOptions(
            model=model,
            voice=voice,
            speed=speed,
            instructions=instructions if is_given(instructions) else None,
            response_format=response_format if is_given(response_format) else "mp3",
        )

        self._prewarm_task: asyncio.Task | None = None

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return self._client._base_url.netloc.decode("utf-8")

    def _validate_model(self, model: str) -> None:
        if self._is_hosted and model in {
            *AUDIO_STREAM_MODELS,
            LEGACY_DEFAULT_SPEECH_MODEL,
            "gpt-4o-mini-tts-2025-03-20",
            "gpt-4o-mini-tts-2025-12-15",
        }:
            raise ValueError(
                f"OpenAI is retiring {model!r} on January 6, 2027. "
                f'Use openai.TTS(model="{REALTIME_MODEL}") instead. '
                "Realtime may rephrase the input."
            )

    def update_options(
        self,
        *,
        model: NotGivenOr[TTSModels | str] = NOT_GIVEN,
        voice: NotGivenOr[TTSVoices | str] = NOT_GIVEN,
        speed: NotGivenOr[float] = NOT_GIVEN,
        instructions: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        if is_given(model):
            self._validate_model(model)
            self._opts.model = model
            self.capabilities.streaming = not self._is_azure and model == REALTIME_MODEL
        if is_given(voice):
            self._opts.voice = voice
        if is_given(speed):
            self._opts.speed = speed
        if is_given(instructions):
            self._opts.instructions = instructions

    @staticmethod
    def with_azure(
        *,
        model: TTSModels | str = LEGACY_DEFAULT_SPEECH_MODEL,
        voice: TTSVoices | str = DEFAULT_VOICE,
        speed: float = 1.0,
        sample_rate: int = SAMPLE_RATE,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        azure_endpoint: str | None = None,
        azure_deployment: str | None = None,
        api_version: str | None = None,
        api_key: str | None = None,
        azure_ad_token: str | None = None,
        azure_ad_token_provider: AsyncAzureADTokenProvider | None = None,
        organization: str | None = None,
        project: str | None = None,
        base_url: str | None = None,
        response_format: NotGivenOr[RESPONSE_FORMATS] = NOT_GIVEN,
        timeout: httpx.Timeout | None = None,
    ) -> TTS:
        """
        Create a new instance of Azure OpenAI TTS.

        This automatically infers the following arguments from their corresponding environment
        variables if they are not provided:
        - `api_key` from `AZURE_OPENAI_API_KEY`
        - `organization` from `OPENAI_ORG_ID`
        - `project` from `OPENAI_PROJECT_ID`
        - `azure_ad_token` from `AZURE_OPENAI_AD_TOKEN`
        - `api_version` from `OPENAI_API_VERSION`
        - `azure_endpoint` from `AZURE_OPENAI_ENDPOINT`
        """

        timeout = timeout or httpx.Timeout(connect=15.0, read=5.0, write=5.0, pool=5.0)
        azure_client = openai.AsyncAzureOpenAI(
            max_retries=0,
            azure_endpoint=azure_endpoint,
            azure_deployment=azure_deployment,
            api_version=api_version,
            api_key=api_key,
            azure_ad_token=azure_ad_token,
            azure_ad_token_provider=azure_ad_token_provider,
            organization=organization,
            project=project,
            base_url=base_url,
            timeout=timeout,
            http_client=httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=True,
                limits=httpx.Limits(
                    max_connections=50,
                    max_keepalive_connections=50,
                    keepalive_expiry=120,
                ),
            ),
        )  # type: ignore

        tts = TTS(
            model=model,
            voice=voice,
            speed=speed,
            sample_rate=sample_rate,
            instructions=instructions,
            client=azure_client,
            response_format=response_format,
        )
        tts._owns_client = True
        return tts

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        if self.capabilities.streaming:
            return self._synthesize_with_stream(text, conn_options=conn_options)
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.SynthesizeStream:
        if not self.capabilities.streaming:
            return super().stream(conn_options=conn_options)
        return SynthesizeStream(tts=self, conn_options=conn_options)

    def prewarm(self) -> None:
        if self.capabilities.streaming:
            return

        async def _prewarm() -> None:
            try:
                await self._client.get("/", cast_to=str)
            except Exception:
                logger.debug("OpenAI TTS connection prewarm failed", exc_info=True)

        # Don't replace a prewarm still in flight: the old task would lose its only reference,
        # and aclose() cancels just the latest one, so it could still be using the client after
        # close. utils.ConnectionPool.prewarm guards the same way.
        if self._prewarm_task is None or self._prewarm_task.done():
            self._prewarm_task = asyncio.create_task(_prewarm())

    async def aclose(self) -> None:
        if self._prewarm_task:
            await aio.cancel_and_wait(self._prewarm_task)

        if self._owns_client:
            await self._client.close()


class ChunkedStream(tts.ChunkedStream):
    """ChunkedStream that reads the body according to what the server actually returned.

    `stream_format` is an OpenAI-specific extension. OpenAI-compatible servers ignore it and
    answer with the audio bytes of `response_format` rather than an SSE stream, so the response
    `Content-Type` -- not the requested `stream_format` -- decides how the body is parsed.
    """

    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        oai_stream = self._tts._client.audio.speech.with_streaming_response.create(
            input=self.input_text,
            model=self._opts.model,
            voice=self._opts.voice,
            response_format=self._opts.response_format,  # type: ignore
            speed=self._opts.speed,
            instructions=self._opts.instructions or openai.omit,
            # `sse` is not supported for tts-1/tts-1-hd (character-based billing)
            stream_format="audio" if self._opts.model in AUDIO_STREAM_MODELS else "sse",
            timeout=httpx.Timeout(30, connect=self._conn_options.timeout),
        )

        try:
            async with oai_stream as stream:
                media_type = stream.headers.get("content-type", "").split(";")[0].strip().lower()
                # a server that ignored response_format still declares what it sent
                mime_type = (
                    media_type
                    if media_type in DECODABLE_CONTENT_TYPES
                    else f"audio/{self._opts.response_format}"
                )
                output_emitter.initialize(
                    request_id=stream.request_id or "",
                    sample_rate=self._tts.sample_rate,
                    num_channels=NUM_CHANNELS,
                    mime_type=mime_type,
                )

                if media_type != SSE_CONTENT_TYPE:
                    # An OpenAI-compatible server that ignored stream_format and returned the
                    # audio bytes of response_format directly.
                    async for chunk in stream.iter_bytes():
                        output_emitter.push(chunk)
                else:
                    async for line in stream.iter_lines():
                        if not line or not line.startswith("data: "):
                            continue

                        data = line[6:]  # Remove "data: " prefix
                        if data == "[DONE]":
                            break

                        try:
                            event = json.loads(data)
                        except json.JSONDecodeError:
                            continue

                        event_type = event.get("type", "")

                        if event_type == "speech.audio.delta":
                            # Decode base64 audio and push to emitter
                            audio_b64 = event.get("delta", "") or event.get("audio", "")
                            if audio_b64:
                                audio_data = base64.b64decode(audio_b64)
                                output_emitter.push(audio_data)

                        elif event_type == "speech.audio.done":
                            # Extract token usage from the done event
                            usage = event.get("usage", {})
                            input_tokens = usage.get("input_tokens", 0)
                            output_tokens = usage.get("output_tokens", 0)
                            if input_tokens or output_tokens:
                                self._set_token_usage(
                                    input_tokens=input_tokens,
                                    output_tokens=output_tokens,
                                )

            output_emitter.flush()

        except openai.APITimeoutError:
            raise APITimeoutError() from None
        except openai.APIStatusError as e:
            raise APIStatusError(
                e.message, status_code=e.status_code, request_id=e.request_id, body=e.body
            ) from None
        except Exception as e:
            raise APIConnectionError() from e


class SynthesizeStream(tts.SynthesizeStream):
    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, conn_options=conn_options)
        self._client = tts._client
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        sentences = tokenize.blingfire.SentenceTokenizer(retain_format=True).stream()

        async def forward_input() -> None:
            has_text = False
            async for data in self._input_ch:
                if isinstance(data, self._FlushSentinel):
                    # A stream accepts one segment. Drain it on flush even if input stays open.
                    if has_text:
                        break
                    continue
                has_text = True
                sentences.push_text(data)
            sentences.end_input()

        task = asyncio.create_task(forward_input())
        synthesis = asyncio.create_task(self._synthesize(sentences, output_emitter))
        try:
            await asyncio.gather(task, synthesis)
        finally:
            await aio.cancel_and_wait(task, synthesis)
            await sentences.aclose()

    async def _synthesize(
        self, sentences: tokenize.SentenceStream, output_emitter: tts.AudioEmitter
    ) -> None:
        opts = self._opts
        instructions = "Read the supplied text aloud exactly as written. Do not answer it."
        if opts.instructions:
            instructions += f"\nDelivery instructions: {opts.instructions}"

        resampler = (
            rtc.AudioResampler(SAMPLE_RATE, self._tts.sample_rate)
            if self._tts.sample_rate != SAMPLE_RATE
            else None
        )
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=self._tts.sample_rate,
            num_channels=NUM_CHANNELS,
            mime_type="audio/pcm",
            stream=True,
        )
        self._started_audio = False
        try:
            async with AsyncExitStack() as stack:
                conn = None
                async for sentence in sentences:
                    if not sentence.token.strip():
                        continue
                    if conn is None:
                        self._mark_started()
                        output_emitter.start_segment(segment_id=utils.shortuuid())
                        conn = await self._connect(stack)
                    await self._speak(conn, sentence.token, instructions, output_emitter, resampler)
                if self._started_audio:
                    if resampler:
                        for frame in resampler.flush():
                            output_emitter.push(frame.data.tobytes())
                    output_emitter.end_segment()
        except InvalidStatus as e:
            raise APIStatusError(
                str(e), status_code=e.response.status_code, body=e.response.body
            ) from e
        except APIStatusError:
            raise
        except asyncio.TimeoutError as e:
            raise APITimeoutError(retryable=not self._started_audio) from e
        except Exception as e:
            raise APIConnectionError(retryable=not self._started_audio) from e

    async def _connect(self, stack: AsyncExitStack) -> AsyncRealtimeConnection:
        manager = self._client.realtime.connect(
            model=self._opts.model,
            # The SDK forwards close_timeout to websockets but omits it from its TypedDict.
            websocket_connection_options={"close_timeout": 1},  # type: ignore[typeddict-unknown-key]
        )
        conn = await asyncio.wait_for(
            stack.enter_async_context(manager), timeout=self._conn_options.timeout
        )
        await conn.session.update(
            session={
                "type": "realtime",
                "audio": {
                    "output": {
                        "format": {"type": "audio/pcm", "rate": 24000},
                        "voice": self._opts.voice,
                        "speed": self._opts.speed,
                    }
                },
            }
        )
        return conn

    async def _speak(
        self,
        conn: AsyncRealtimeConnection,
        text: str,
        instructions: str,
        output_emitter: tts.AudioEmitter,
        resampler: rtc.AudioResampler | None,
    ) -> None:
        received_audio = False
        await conn.response.create(
            response={
                "conversation": "none",
                "output_modalities": ["audio"],
                "instructions": instructions,
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": text}],
                    }
                ],
            }
        )
        while True:
            event = await asyncio.wait_for(conn.recv(), timeout=30)
            if event.type == "error":
                raise APIStatusError(
                    event.error.message,
                    retryable=not self._started_audio
                    and (
                        event.error.type != "invalid_request_error"
                        or event.error.code in _RATE_LIMIT_CODES
                    ),
                )
            if event.type == "response.output_audio.delta":
                pcm = base64.b64decode(event.delta, validate=True)
                if not pcm:
                    continue
                self._started_audio = True
                received_audio = True
                if resampler:
                    for frame in resampler.push(bytearray(pcm)):
                        output_emitter.push(frame.data.tobytes())
                else:
                    output_emitter.push(pcm)
            elif event.type == "response.done":
                response = event.response
                if response.status != "completed" or not received_audio:
                    error = response.status_details.error if response.status_details else None
                    transient = error is not None and (
                        error.type == "server_error"
                        or error.code in _RATE_LIMIT_CODES
                        or error.type == "rate_limit_exceeded"
                    )
                    raise APIStatusError(
                        f"Realtime speech did not complete with audio (status={response.status})",
                        request_id=response.id,
                        body=response.status_details,
                        retryable=not self._started_audio
                        and response.status == "failed"
                        and transient,
                    )
                if response.usage:
                    self._set_token_usage(
                        input_tokens=self._input_tokens + (response.usage.input_tokens or 0),
                        output_tokens=self._output_tokens + (response.usage.output_tokens or 0),
                    )
                return
