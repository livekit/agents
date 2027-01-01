"""PyAI Speak (text-to-speech) for LiveKit Agents.

Chunked TTS over the PyAI Speak endpoint, requesting raw `pcm` at the session's
sample rate and streaming it straight into the agent's audio output. Use as
`pyai.TTS(voice="stock_emma_en_gb")` in an AgentSession.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass

import aiohttp

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    NotGivenOr,
    tts,
    utils,
)
from livekit.agents.tts import ChunkedStream, TTSCapabilities

from ._utils import Connection
from .log import logger

DEFAULT_SAMPLE_RATE = 24000
_MAX_INPUT_LENGTH = 2000


def _segments(text: str) -> Iterator[str]:
    """Keep Speak requests within the input limit, preferring a word boundary."""
    start = 0
    while len(text) - start > _MAX_INPUT_LENGTH:
        limit = start + _MAX_INPUT_LENGTH
        boundary = text.rfind(" ", start, limit)
        end = boundary + 1 if boundary > start else limit
        yield text[start:end]
        start = end
    if start < len(text):
        yield text[start:]


@dataclass
class _TTSOptions:
    voice: str
    model: str
    sample_rate: int


class TTS(tts.TTS):
    """Synthesize text with PyAI Speak, receiving mono PCM as it is generated.

    Args:
        voice: PyAI voice ID, for example `stock_emma_en_gb`.
        api_key: Server-side credential. Defaults to `PYAI_API_KEY`.
        base_url: API origin without the /v1 suffix.
        model: Speech synthesis model ID.
        sample_rate: Output sample rate in Hz.
        http_session: Optional caller-managed HTTP session.
    """

    def __init__(
        self,
        *,
        voice: str,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: str = "https://api.pyai.com",
        model: str = "pyai-speak",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        super().__init__(
            capabilities=TTSCapabilities(streaming=False),
            sample_rate=sample_rate,
            num_channels=1,
        )
        if not voice:
            raise ValueError("A PyAI voice id is required (list them at GET /v1/voices).")
        self._client = Connection.create(base_url, api_key)
        self._opts = _TTSOptions(voice=voice, model=model, sample_rate=sample_rate)
        self._session = http_session

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "PyAI"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._session = utils.http_context.http_session()
        return self._session

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        """Synthesize one complete text segment."""
        return PyAIChunkedStream(
            tts=self,
            input_text=text,
            conn_options=conn_options,
            client=self._client,
            opts=self._opts,
            session=self._ensure_session(),
        )


class PyAIChunkedStream(ChunkedStream):
    """Stream Speak audio into LiveKit's audio emitter."""

    def __init__(
        self,
        *,
        tts: TTS,
        input_text: str,
        conn_options: APIConnectOptions,
        client: Connection,
        opts: _TTSOptions,
        session: aiohttp.ClientSession,
    ) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._client = client
        self._opts = opts
        self._session = session
        self._retries = 0

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=self._opts.sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
        )
        max_retry = 0 if self._in_recovery_check else self._conn_options.max_retry
        started = False
        for segment in _segments(self._input_text):
            if not segment.strip():
                continue
            sent = False
            while True:
                try:
                    async for chunk in self._synthesize_segment(segment):
                        output_emitter.push(chunk)
                        sent = started = True
                    if not sent:
                        raise APIError("PyAI Speak returned no audio for a segment")
                    break
                except APIError as exc:
                    # Let ChunkedStream end a cancelled request without resending it.
                    if isinstance(exc, APIStatusError) and exc.status_code == 499:
                        raise
                    # Before the first byte LiveKit can safely retry the entire input.
                    # Afterwards keep the same emitter and retry only an unplayed segment.
                    if not started:
                        self._retries += 1
                        raise
                    if sent or not exc.retryable or self._retries >= max_retry:
                        exc.retryable = False
                        raise
                    delay = self._conn_options._interval_for_retry(self._retries)
                    self._retries += 1
                    await asyncio.sleep(delay)

    async def _synthesize_segment(self, text: str) -> AsyncIterator[bytes]:
        payload = {
            "model": self._opts.model,
            "input": text,
            "voice": self._opts.voice,
            "response_format": "pcm",
            "sample_rate": self._opts.sample_rate,
        }
        try:
            async with self._session.post(
                f"{self._client.base_url}/v1/audio/speech",
                headers=self._client.headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=30, connect=self._conn_options.timeout),
            ) as resp:
                if resp.status != 200:
                    raise APIStatusError(
                        message="PyAI Speak synthesis failed.", status_code=resp.status
                    )

                async for chunk in resp.content.iter_chunked(4096):
                    if chunk:
                        yield chunk
        except asyncio.TimeoutError as e:
            raise APITimeoutError() from e
        except aiohttp.ClientError as e:
            raise APIConnectionError() from e
        logger.debug("PyAI Speak synthesis complete")
