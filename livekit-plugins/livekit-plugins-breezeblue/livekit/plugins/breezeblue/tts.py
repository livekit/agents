import asyncio
import contextlib
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Literal
from urllib.parse import quote
from weakref import WeakSet

import aiohttp
from async_timeout import timeout as timeout_scope

from livekit.agents import APIConnectionError, APIStatusError, APITimeoutError, tts, utils
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectOptions,
)

from ._realtime import RealtimeConnection, RealtimeStream
from .version import __version__


@dataclass
class VoiceSettings:
    """Breeze synthesis controls; speed and volume apply only to HTTP."""

    guidance_scale: float | None = None
    speed: float | None = None
    volume: float | None = None


class TTS(tts.TTS):
    """Stream Breeze Developer API speech into LiveKit."""

    def __init__(
        self,
        *,
        voice: str,
        instructions: str | None = None,
        model: str | None = None,
        language: str | None = None,
        api_key: str | None = None,
        base_url: str = "https://api.breeze.blue",
        http_session: aiohttp.ClientSession | None = None,
        transport: Literal["http", "websocket"] = "http",
        voice_settings: VoiceSettings | None = None,
        max_characters: int = 1000,
        input_chunk_length_schedule: Sequence[int] | None = None,
    ) -> None:
        """Configure a Breeze synthesis provider.

        Args:
            voice: Saved Breeze voice ID.
            instructions: Optional natural-language delivery style. Omitted from API requests
                by default; leave unset to start with the saved voice's original style.
            model: Any Breeze model ID, passed through as model_id without a whitelist.
                Prefer an explicit model ID for predictable model selection. When omitted,
                the API selects its default; telemetry reports the model the API documents
                for the language.
            language: Two-letter speech language code.
            api_key: Key for the public API. Defaults to BREEZE_API_KEY.
            base_url: Breeze Developer API base URL.
            http_session: Existing aiohttp session managed by the caller.
            transport: HTTP or Realtime WebSocket for streaming LiveKit input.
            voice_settings: Synthesis controls passed to Breeze.
            max_characters: Client-side length limit per synthesis request.
            input_chunk_length_schedule: WebSocket only: character counts for streaming text
                chunks. Repeats the final count until the reply ends. Defaults to sentence
                boundaries. Chunks share a turn until flush, end of input, or the turn limit.
        """
        if transport not in ("http", "websocket"):
            raise ValueError("transport must be http or websocket")
        if transport == "http" and input_chunk_length_schedule is not None:
            raise ValueError("input_chunk_length_schedule requires websocket")
        if (
            transport == "websocket"
            and voice_settings is not None
            and (voice_settings.speed is not None or voice_settings.volume is not None)
        ):
            raise ValueError("speed and volume require the HTTP transport")
        if type(max_characters) is not int or not 1 <= max_characters <= 2000:
            raise ValueError("max_characters must be an integer between 1 and 2000")
        schedule = (
            tuple(input_chunk_length_schedule) if input_chunk_length_schedule is not None else None
        )
        if schedule is not None and (
            not schedule
            or any(
                type(length) is not int or not 1 <= length <= max_characters for length in schedule
            )
        ):
            raise ValueError(
                "input_chunk_length_schedule must contain integers between 1 and max_characters"
            )
        super().__init__(
            capabilities=tts.TTSCapabilities(
                streaming=transport == "websocket",
            ),
            sample_rate=24000,
            num_channels=1,
        )
        self._api_key = api_key or os.getenv("BREEZE_API_KEY") or os.getenv("BREEZEBLUE_API_KEY")
        if not self._api_key:
            raise ValueError("Set BREEZE_API_KEY or pass api_key")
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise ValueError("A non-empty Breeze model ID is required")
        if not voice:
            raise ValueError("A Breeze voice ID is required")
        self._transport = transport
        self._input_chunk_length_schedule = schedule
        self._voice_settings = (
            None
            if voice_settings is None
            else {k: v for k, v in asdict(voice_settings).items() if v is not None}
        )
        self._max_characters = max_characters
        self._headers = {
            "xi-api-key": self._api_key,
            "User-Agent": f"livekit-plugins-breezeblue/{__version__}",
        }
        self._realtime: tuple[str, RealtimeConnection] | None = None
        self._realtime_lock = asyncio.Lock()
        self._retry_at = 0.0
        self._active_streams: WeakSet[tts.ChunkedStream | tts.SynthesizeStream] = WeakSet()
        self._prewarm_task: asyncio.Task[None] | None = None
        self._voice = voice
        self._instructions = instructions
        self._model = model
        self._language = language
        self._base_url = base_url.rstrip("/")
        self._session = http_session
        self._owned_session: aiohttp.ClientSession | None = None

    @property
    def model(self) -> str:
        if self._model is not None:
            return self._model
        # the API's default when model_id is omitted, per its text-to-speech guide
        return "breeze-tts-2" if self._language in ("en", "zh") else "breeze-tts-2-multilingual"

    @property
    def provider(self) -> str:
        return "BreezeBlue"

    def update_options(self, *, voice: str | None = None, instructions: str | None = None) -> None:
        """Update the voice or speaking instructions for subsequent synthesis."""
        if voice is not None:
            if not voice:
                raise ValueError("A Breeze voice ID is required")
            self._voice = voice
        if instructions is not None:
            self._instructions = instructions or None

    def _options(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in {
                "model_id": self._model,
                "language_code": self._language,
                "instructions": self._instructions,
                "voice_settings": self._voice_settings,
            }.items()
            if value is not None
        }

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        stream = HttpChunkedStream(
            self, text, conn_options, quote(self._voice, safe=""), self._options()
        )
        self._active_streams.add(stream)
        return stream

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.SynthesizeStream:
        stream: tts.SynthesizeStream
        if self._transport == "websocket":
            stream = RealtimeStream(self, self._voice, self._options(), conn_options)
        else:
            return super().stream(conn_options=conn_options)
        self._active_streams.add(stream)
        return stream

    async def _get_realtime(
        self, voice: str, options: dict[str, Any], timeout: float
    ) -> RealtimeConnection:
        delay = self._retry_at - asyncio.get_running_loop().time()
        if delay > timeout:
            raise APIStatusError(
                "Breeze retry delay exceeds the timeout", status_code=429, retryable=False
            )
        if delay > 0:
            await asyncio.sleep(delay)
        if self._realtime:
            previous_voice, connection = self._realtime
            if previous_voice == voice and connection.reusable():
                instructions = options.get("instructions")
                if connection.options == options:
                    try:
                        await connection.probe(timeout)
                    except BaseException:
                        await self._close_realtime()
                        raise
                    if connection.reusable():
                        return connection
                elif (
                    instructions
                    and {**connection.options, "instructions": instructions} == options
                    # A session created without instructions may have speaker boost enabled.
                    # At guidance > 1 it must be recreated before adding instructions.
                    and (
                        (connection.options.get("instructions") or "").strip()
                        or (connection.options.get("voice_settings") or {}).get("guidance_scale", 1)
                        <= 1
                    )
                ):
                    try:
                        await connection.update(instructions, timeout)
                    except BaseException:
                        await self._close_realtime()
                        raise
                    else:
                        return connection
            await self._close_realtime()
        async with timeout_scope(timeout):
            connection = await RealtimeConnection.connect(self, voice, options, timeout)
        self._realtime = voice, connection
        return connection

    async def _close_realtime(self) -> None:
        if self._realtime:
            _, connection = self._realtime
            self._realtime = None
            await connection.close()

    def prewarm(self) -> None:
        if self._transport == "websocket" and (
            self._prewarm_task is None or self._prewarm_task.done()
        ):
            self._prewarm_task = asyncio.create_task(self._prewarm())

    async def _prewarm(self) -> None:
        async with self._realtime_lock:
            with contextlib.suppress(
                APIStatusError, APIConnectionError, aiohttp.ClientError, asyncio.TimeoutError
            ):
                await self._get_realtime(
                    self._voice, self._options(), DEFAULT_API_CONNECT_OPTIONS.timeout
                )

    def _http_session(self) -> aiohttp.ClientSession:
        if self._session is not None:
            return self._session
        try:
            return utils.http_context.http_session()
        except RuntimeError:
            if self._owned_session is None or self._owned_session.closed:
                self._owned_session = aiohttp.ClientSession()
            return self._owned_session

    async def aclose(self) -> None:
        if self._prewarm_task:
            self._prewarm_task.cancel()
            await asyncio.gather(self._prewarm_task, return_exceptions=True)
        await asyncio.gather(*(stream.aclose() for stream in list(self._active_streams)))
        async with self._realtime_lock:
            await self._close_realtime()
        if self._owned_session is not None:
            await self._owned_session.close()


class HttpChunkedStream(tts.ChunkedStream):
    def __init__(
        self,
        provider: TTS,
        text: str,
        conn_options: APIConnectOptions,
        voice: str,
        options: dict[str, Any],
    ) -> None:
        super().__init__(tts=provider, input_text=text, conn_options=conn_options)
        self._provider = provider
        self._voice = voice
        self._options = options

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        provider = self._provider
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=provider.sample_rate,
            num_channels=provider.num_channels,
            mime_type="audio/pcm",
            frame_size_ms=20,
        )
        if not self._input_text.strip():
            return
        if len(self._input_text) > provider._max_characters:
            raise APIStatusError(
                "Breeze input exceeds max_characters", status_code=400, retryable=False
            )
        received_bytes = 0
        try:
            async with provider._http_session().post(
                f"{provider._base_url}/v1/text-to-speech/{self._voice}/stream",
                params={"output_format": "pcm"},
                json={"text": self._input_text, **self._options},
                headers=provider._headers,
                timeout=aiohttp.ClientTimeout(
                    total=None,
                    connect=self._conn_options.timeout,
                    sock_read=self._conn_options.timeout,
                ),
                allow_redirects=False,
            ) as response:
                if response.status != 200:
                    await _raise_for_status(response, self._conn_options.timeout)
                if response.content_type not in ("audio/pcm", "application/octet-stream"):
                    raise APIStatusError(
                        f"Unexpected Breeze audio content type {response.content_type}",
                        status_code=response.status,
                        retryable=False,
                    )
                async for chunk in response.content.iter_any():
                    received_bytes += len(chunk)
                    output_emitter.push(chunk)
                if not received_bytes:
                    raise APIConnectionError("Breeze returned no audio")
                if received_bytes % 2:
                    raise APIConnectionError(
                        "Breeze returned an incomplete PCM sample", retryable=False
                    )
                output_emitter.flush()
        except asyncio.TimeoutError as error:
            raise APITimeoutError("Breeze TTS timed out", retryable=not received_bytes) from error
        except aiohttp.ClientError:
            raise APIConnectionError(
                "Breeze TTS connection failed", retryable=not received_bytes
            ) from None
        except (APIConnectionError, APIStatusError) as error:
            if received_bytes:
                error.retryable = False
            raise


async def _raise_for_status(response: aiohttp.ClientResponse, timeout: float) -> None:
    retryable = response.status in (408, 429) or response.status >= 500
    retry_after = response.headers.get("Retry-After")
    if retryable and retry_after:
        try:
            delay = float(retry_after)
        except ValueError:
            try:
                delay = (
                    parsedate_to_datetime(retry_after) - datetime.now(timezone.utc)
                ).total_seconds()
            except (ValueError, TypeError, OverflowError):
                delay = 0
        if delay > timeout:
            retryable = False
        elif delay > 0:
            response.release()
            await asyncio.sleep(delay)
    raise APIStatusError(
        f"Breeze TTS returned HTTP {response.status}",
        status_code=response.status,
        request_id=response.headers.get("history-item-id"),
        retryable=retryable,
    )
