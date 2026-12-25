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
import os
from collections.abc import AsyncIterable, Iterator
from dataclasses import dataclass, replace
from urllib.parse import urlsplit, urlunsplit

import aiohttp
from aiohttp.http import SERVER_SOFTWARE

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    tokenize,
    tts,
    utils,
)
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    USERDATA_TIMED_TRANSCRIPT,
    NotGivenOr,
)
from livekit.agents.utils import is_given
from livekit.agents.voice.io import TimedString

from .log import logger
from .models import (
    DEFAULT_VOICE_ID,
    OutputOptions,
    PromptOptions,
    TimestampGranularity,
    TTSLanguages,
    TTSModels,
    Voice,
)
from .version import __version__

API_BASE_URL = "https://api.typecast.ai/v1/text-to-speech"
AUTHORIZATION_HEADER = "X-API-KEY"
NUM_CHANNELS = 1
_MAX_TEXT_LENGTH = 2000
_USER_AGENT = f"livekit-plugins-typecast/{__version__}"
_LANGUAGE_CODES = {
    "en": "eng",
    "ko": "kor",
    "ja": "jpn",
    "zh": "zho",
    "es": "spa",
    "de": "deu",
    "fr": "fra",
    "it": "ita",
    "ru": "rus",
    "ar": "ara",
    "pt": "por",
    "nl": "nld",
    "pl": "pol",
    "sv": "swe",
    "tr": "tur",
    "hi": "hin",
    "th": "tha",
    "vi": "vie",
    "id": "ind",
    "el": "ell",
    "ta": "tam",
    "tl": "tgl",
    "tgl": "tgl",
    "fi": "fin",
    "sk": "slk",
    "hr": "hrv",
    "uk": "ukr",
    "da": "dan",
    "ms": "msa",
    "cs": "ces",
    "bg": "bul",
    "ro": "ron",
    "bn": "ben",
    "hu": "hun",
    "no": "nor",
    "pa": "pan",
    "nan": "nan",
    "yue": "yue",
}


def _request_headers(session: aiohttp.ClientSession, api_key: str) -> dict[str, str]:
    base = session.headers.get(aiohttp.hdrs.USER_AGENT)
    if base is None and not any(name.lower() == "user-agent" for name in session.skip_auto_headers):
        base = SERVER_SOFTWARE
    return {
        AUTHORIZATION_HEADER: api_key,
        aiohttp.hdrs.USER_AGENT: f"{_USER_AGENT} {base}" if base else _USER_AGENT,
    }


def _split_text(text: str) -> Iterator[str]:
    start = 0
    while len(text) - start > _MAX_TEXT_LENGTH:
        end = start + _MAX_TEXT_LENGTH
        cut = end
        if not text[end].isspace():
            cut = next(
                (
                    i
                    for i in range(end, start, -1)
                    if text[i - 1].isspace()
                    or (
                        text[i - 1] in ".!?。！？"
                        and not (
                            text[i - 1] == "."
                            and i >= 2
                            and text[i - 2].isdigit()
                            and text[i].isdigit()
                        )
                    )
                ),
                end,
            )
        yield text[start:cut]
        start = cut
    yield text[start:]


@dataclass
class _TTSOptions:
    model: str
    voice: str
    api_key: str
    base_url: str
    sample_rate: int
    language: str | None
    prompt_options: PromptOptions
    output_options: OutputOptions
    timestamp_granularity: TimestampGranularity

    def snapshot(self) -> _TTSOptions:
        return replace(
            self,
            prompt_options=replace(self.prompt_options),
            output_options=replace(self.output_options),
        )

    def serialize_options(self) -> tuple[dict[str, object], dict[str, object]]:
        prompt = self.prompt_options.to_dict()
        if self.model == "ssfm-v21":
            if prompt.pop("emotion_type") != "preset":
                raise ValueError("ssfm-v21 supports preset emotion only")
        return prompt, self.output_options.to_dict()


class TTS(tts.TTS):
    def __init__(
        self,
        *,
        model: TTSModels | str = "ssfm-v31",
        voice: str = DEFAULT_VOICE_ID,
        api_key: str | None = None,
        language: NotGivenOr[TTSLanguages | str] = NOT_GIVEN,
        prompt_options: NotGivenOr[PromptOptions] = NOT_GIVEN,
        output_options: NotGivenOr[OutputOptions] = NOT_GIVEN,
        timestamp_granularity: TimestampGranularity = "word",
        http_session: aiohttp.ClientSession | None = None,
        base_url: str = API_BASE_URL,
    ) -> None:
        """
        Create a new instance of Typecast TTS.

        Args:
            model: TTS model to use (default: "ssfm-v31")
            voice: Voice ID for synthesis (default: DEFAULT_VOICE_ID)
            api_key: Typecast API key. If not provided, will use TYPECAST_API_KEY environment variable
            language: ISO 639-3 code or language tag (e.g., "eng", "en", "en-US")
            prompt_options: Options for emotional expression (emotion_preset, emotion_intensity)
            output_options: Options for audio output (volume, audio_pitch, audio_tempo, audio_format)
            timestamp_granularity: Emit word or character alignment.
            http_session: Optional aiohttp ClientSession
            base_url: API endpoint URL
        """
        output = output_options if is_given(output_options) else OutputOptions()
        if output.audio_format not in ("wav", "mp3"):
            raise ValueError("audio_format must be 'wav' or 'mp3'")
        actual_sample_rate = 32000 if output.audio_format == "wav" else 44100
        if timestamp_granularity not in ("word", "character"):
            raise ValueError("timestamp_granularity must be 'word' or 'character'")
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True, aligned_transcript=True),
            sample_rate=actual_sample_rate,
            num_channels=NUM_CHANNELS,
        )

        api_key = api_key or os.environ.get("TYPECAST_API_KEY")
        if not api_key:
            raise ValueError(
                "Typecast API key is required. "
                "Set TYPECAST_API_KEY environment variable or provide api_key parameter."
            )

        self._opts = _TTSOptions(
            model=model,
            voice=voice,
            api_key=api_key,
            base_url=base_url,
            sample_rate=actual_sample_rate,
            language=language if is_given(language) else None,
            prompt_options=prompt_options if is_given(prompt_options) else PromptOptions(),
            output_options=output,
            timestamp_granularity=timestamp_granularity,
        )
        self._opts.serialize_options()
        self._session = http_session

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "Typecast"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    async def list_voices(self, *, model: TTSModels | str | None = None) -> list[Voice]:
        """
        List all available Typecast voices.

        Args:
            model: Optional model filter (e.g., "ssfm-v21"). If not provided, returns voices for all models.

        Returns:
            Voices with localized names, supported models, and the original API metadata.
        """
        parts = urlsplit(self._opts.base_url.rstrip("/"))
        prefix = parts.path.removesuffix("/v1/text-to-speech")
        url = urlunsplit((parts.scheme, parts.netloc, f"{prefix}/v3/voices", "", ""))

        params = {}
        if model:
            params["model"] = model

        try:
            session = self._ensure_session()
            async with session.get(
                url,
                headers=_request_headers(session, self._opts.api_key),
                params=params,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status != 200:
                    error_body = None
                    try:
                        error_body = await resp.json()
                    except Exception:
                        error_body = await resp.text()

                    raise APIStatusError(
                        message=resp.reason or "Failed to list voices",
                        status_code=resp.status,
                        request_id=None,
                        body=error_body,
                    )

                data = await resp.json()

                return [
                    Voice(
                        id=v["voice_id"],
                        name=v["voice_name"],
                        models=[item["version"] for item in v["models"]],
                        metadata=v,
                    )
                    for v in data
                ]

        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except aiohttp.ClientResponseError as e:
            raise APIStatusError(
                message=e.message,
                status_code=e.status,
                request_id=None,
                body=None,
            ) from None
        except Exception as e:
            if isinstance(e, APIError):
                raise
            raise APIConnectionError() from e

    def update_options(
        self,
        *,
        model: NotGivenOr[str] = NOT_GIVEN,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[TTSLanguages | str] = NOT_GIVEN,
        prompt_options: NotGivenOr[PromptOptions] = NOT_GIVEN,
        output_options: NotGivenOr[OutputOptions] = NOT_GIVEN,
    ) -> None:
        """
        Update TTS options.

        Args:
            model: TTS model
            voice: Voice ID
            language: ISO 639-3 code or language tag (e.g., "eng", "en", "en-US")
            prompt_options: Emotion settings
            output_options: Audio output settings
        """
        if (
            is_given(output_options)
            and output_options.audio_format != self._opts.output_options.audio_format
        ):
            raise ValueError("audio_format cannot be changed after initialization")
        options = replace(
            self._opts,
            model=model if is_given(model) else self._opts.model,
            voice=voice if is_given(voice) else self._opts.voice,
            language=language if is_given(language) else self._opts.language,
            prompt_options=prompt_options
            if is_given(prompt_options)
            else self._opts.prompt_options,
            output_options=output_options
            if is_given(output_options)
            else self._opts.output_options,
        )
        options.serialize_options()
        self._opts = options

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> ChunkedStream:
        """
        Synthesize text to speech.

        Args:
            text: Text to synthesize
            conn_options: API connection options

        Returns:
            ChunkedStream: Audio stream
        """
        return ChunkedStream(
            tts=self,
            input_text=text,
            conn_options=conn_options,
        )

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.SynthesizeStream:
        return _SynthesizeStream(tts=self, conn_options=conn_options)


class _SynthesizeStream(tts.SynthesizeStream):
    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, conn_options=replace(conn_options, max_retry=0))
        self._typecast = tts
        self._opts = tts._opts.snapshot()
        self._sentence_conn_options = conn_options

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        request_id = utils.shortuuid()
        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._typecast.sample_rate,
            num_channels=self._typecast.num_channels,
            mime_type="audio/pcm",
            stream=True,
        )
        output_emitter.start_segment(segment_id=request_id)
        sentences = tokenize.blingfire.SentenceTokenizer(retain_format=True).stream()

        async def _forward_text() -> None:
            try:
                async for item in self._input_ch:
                    if isinstance(item, self._FlushSentinel):
                        sentences.flush()
                    else:
                        sentences.push_text(item)
            finally:
                sentences.end_input()

        producer = asyncio.create_task(_forward_text())
        duration = 0.0
        try:
            async for event in sentences:
                for part in _split_text(event.token):
                    text = part.strip()
                    if not text:
                        if part:
                            output_emitter.push_timed_transcript(
                                TimedString(part, start_time=duration)
                            )
                        continue
                    self._mark_started()
                    duration = await _forward_chunk(
                        output_emitter,
                        _RequestStream(
                            tts=self._typecast,
                            input_text=text,
                            conn_options=self._sentence_conn_options,
                            opts=self._opts,
                        ),
                        duration,
                        leading=part[: len(part) - len(part.lstrip())],
                        trailing=part[len(part.rstrip()) :],
                    )
            await producer
        finally:
            await utils.aio.cancel_and_wait(producer)
            await sentences.aclose()


async def _forward_chunk(
    emitter: tts.AudioEmitter,
    chunked: ChunkedStream,
    duration: float,
    *,
    leading: str = "",
    trailing: str = "",
) -> float:
    start = duration
    has_timing = False
    async with chunked:
        async for audio in chunked:
            for timed in audio.frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, []):
                if not isinstance(timed, TimedString):
                    continue
                emitter.push_timed_transcript(
                    TimedString(
                        (leading if not has_timing else "") + timed,
                        start_time=start + timed.start_time
                        if is_given(timed.start_time)
                        else NOT_GIVEN,
                        end_time=start + timed.end_time if is_given(timed.end_time) else NOT_GIVEN,
                    )
                )
                has_timing = True
            emitter.push_frame(audio.frame)
            duration += audio.frame.duration
    if not has_timing:
        emitter.push_timed_transcript(
            TimedString(leading + chunked.input_text + trailing, start_time=start)
        )
    elif trailing:
        emitter.push_timed_transcript(TimedString(trailing, start_time=duration))
    return duration


class ChunkedStream(tts.ChunkedStream):
    """Receive streamed audio and alignment for one complete text input."""

    def __init__(
        self,
        *,
        tts: TTS,
        input_text: str,
        conn_options: APIConnectOptions,
        opts: _TTSOptions | None = None,
    ) -> None:
        self._part_conn_options = conn_options
        if len(input_text) > _MAX_TEXT_LENGTH:
            # Retry individual HTTP requests, not the whole sequence after audio was sent.
            conn_options = replace(conn_options, max_retry=0)
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = opts if opts is not None else tts._opts.snapshot()
        self._word_cursor = 0
        self._word_tracking = True
        self._last_word = ""
        self._last_word_end: float | None = None

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        """
        Internal method to run TTS synthesis.
        Fetches audio from Typecast API and emits it in chunks.
        """
        if len(self._input_text) > _MAX_TEXT_LENGTH:
            output_emitter.initialize(
                request_id=utils.shortuuid(),
                sample_rate=self._opts.sample_rate,
                num_channels=NUM_CHANNELS,
                mime_type="audio/pcm",
            )
            duration = 0.0
            for part in _split_text(self._input_text):
                if not part.strip():
                    output_emitter.push_timed_transcript(TimedString(part, start_time=duration))
                    continue
                duration = await _forward_chunk(
                    output_emitter,
                    _RequestStream(
                        tts=self._tts,
                        input_text=part,
                        conn_options=self._part_conn_options,
                        opts=self._opts,
                    ),
                    duration,
                )
            return

        await self._request_audio(output_emitter)

    async def _request_audio(self, output_emitter: tts.AudioEmitter) -> None:
        request_id = utils.shortuuid()
        self._word_cursor = 0
        self._word_tracking = True
        self._last_word = ""
        self._last_word_end = None

        # Build API payload
        prompt, output = self._opts.serialize_options()
        payload: dict = {
            "text": self._input_text,
            "model": self._opts.model,
            "voice_id": self._opts.voice,
            "prompt": prompt,
            "output": output,
        }

        # Add optional parameters
        if self._opts.language is not None:
            base_language = LanguageCode(self._opts.language).language
            payload["language"] = _LANGUAGE_CODES.get(base_language, self._opts.language)

        logger.debug(
            "Typecast TTS request",
            extra={
                "text_length": len(self._input_text),
                "model": self._opts.model,
                "voice": self._opts.voice,
                "language": self._opts.language,
            },
        )

        sent_audio = False
        try:
            session = self._tts._ensure_session()
            headers = _request_headers(session, self._opts.api_key)
            headers["Content-Type"] = "application/json"
            async with session.post(
                f"{self._opts.base_url.rstrip('/')}/stream/with-timestamps",
                headers=headers,
                json=payload,
                params={
                    "granularity": "word" if self._opts.timestamp_granularity == "word" else "char"
                },
                timeout=aiohttp.ClientTimeout(
                    total=30,
                    sock_connect=self._conn_options.timeout,
                ),
            ) as resp:
                if resp.status != 200:
                    error_body = None
                    try:
                        error_body = await resp.json()
                    except Exception:
                        error_body = await resp.text()

                    raise APIStatusError(
                        message=resp.reason or "Unknown error occurred",
                        status_code=resp.status,
                        request_id=request_id,
                        body=error_body,
                    )

                if resp.content_type != "application/x-ndjson":
                    raise APIError("Typecast returned an unexpected content type", retryable=False)
                audio_format = self._opts.output_options.audio_format
                if audio_format not in ("wav", "mp3"):
                    raise ValueError(f"Unsupported audio format: {audio_format}")
                output_emitter.initialize(
                    request_id=request_id,
                    sample_rate=self._opts.sample_rate,
                    num_channels=NUM_CHANNELS,
                    mime_type="audio/mpeg" if audio_format == "mp3" else "audio/wav",
                )

                buffer = bytearray()
                async for chunk in resp.content.iter_any():
                    buffer.extend(chunk)
                    while b"\n" in buffer:
                        line, _, remainder = buffer.partition(b"\n")
                        buffer = bytearray(remainder)
                        if len(line) > 16 * 1024 * 1024:
                            raise APIError(
                                "Typecast streaming record is too large", retryable=False
                            )
                        if line.strip():
                            sent_audio = self._emit_line(line, output_emitter) or sent_audio
                    if len(buffer) > 16 * 1024 * 1024:
                        raise APIError("Typecast streaming record is too large", retryable=False)
                if buffer.strip():
                    sent_audio = self._emit_line(buffer, output_emitter) or sent_audio
                if (
                    self._opts.timestamp_granularity == "word"
                    and self._word_tracking
                    and self._last_word
                ):
                    suffix = self._input_text[self._word_cursor :]
                    if suffix and not any(char.isalnum() for char in suffix):
                        output_emitter.push_timed_transcript(
                            TimedString(
                                suffix,
                                start_time=self._last_word_end
                                if self._last_word_end is not None
                                else NOT_GIVEN,
                            )
                        )
                output_emitter.flush()

        except asyncio.TimeoutError:
            raise APITimeoutError(retryable=not sent_audio) from None
        except aiohttp.ClientResponseError as e:
            raise APIStatusError(
                message=e.message,
                status_code=e.status,
                request_id=request_id,
                body=None,
                retryable=not sent_audio,
            ) from None
        except Exception as e:
            if isinstance(e, APIError):
                raise
            raise APIConnectionError(retryable=not sent_audio) from e

    def _emit_line(self, line: bytes | bytearray, emitter: tts.AudioEmitter) -> bool:
        try:
            event = json.loads(line)
            audio = base64.b64decode(event["audio"], validate=True)
            field = "words" if self._opts.timestamp_granularity == "word" else "characters"
            spans = event[field] or []
            timed = []
            for span in spans:
                text = span["text"]
                if field == "words":
                    source = self._input_text
                    position = source.find(text, self._word_cursor)
                    end = position + len(text)
                    at_word_boundary = (
                        position >= 0
                        and (position == 0 or not source[position - 1].isalnum())
                        and (end == len(source) or not source[end].isalnum())
                    )
                    prefix = source[self._word_cursor : position] if position >= 0 else ""
                    skipped_word = any(char.isalnum() for char in prefix)
                    # Adjacent spans can be parts of a word. A jump past source text needs
                    # both boundaries so a normalized span cannot land inside another word.
                    if (
                        self._word_tracking
                        and position >= 0
                        and (not skipped_word or at_word_boundary)
                    ):
                        separator = (
                            "".join(char for char in prefix if char.isspace())
                            if skipped_word
                            else prefix
                        )
                        text = separator + text
                        self._word_cursor = end
                    else:
                        self._word_tracking = False
                        previous = self._last_word
                        if (
                            previous
                            and any(char.isspace() for char in source)
                            and not previous[-1].isspace()
                            and text
                            and not text[0].isspace()
                            and (text[0].isalnum() or text[0] in "\"'([{‘“")
                            and text.lower()
                            not in (
                                "'s",
                                "’s",
                                "'re",
                                "’re",
                                "'ve",
                                "’ve",
                                "'ll",
                                "’ll",
                                "'d",
                                "’d",
                                "'m",
                                "’m",
                                "n't",
                                "n’t",
                            )
                        ):
                            text = " " + text
                        if at_word_boundary:
                            self._word_cursor = end
                            self._word_tracking = True
                    self._last_word = text
                    self._last_word_end = span["end"]
                timed.append(TimedString(text=text, start_time=span["start"], end_time=span["end"]))
        except (ValueError, TypeError, KeyError) as e:
            raise APIError("Invalid Typecast streaming response", retryable=False) from e
        if timed:
            emitter.push_timed_transcript(timed)
        if audio:
            emitter.push(audio)
        return bool(audio)


class _RequestStream(ChunkedStream):
    """Reuse request retries and decoding while the outer stream emits events."""

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        await self._request_audio(output_emitter)

    async def _metrics_monitor_task(self, event_aiter: AsyncIterable[tts.SynthesizedAudio]) -> None:
        async for _ in event_aiter:
            pass

    def _emit_error(self, api_error: Exception, recoverable: bool) -> None:
        self._current_attempt_has_error = True
