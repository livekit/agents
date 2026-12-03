from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass
from urllib.parse import quote
from weakref import WeakSet

import aiohttp

from livekit.agents import LanguageCode, tts, utils
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions

from ._realtime import BreezePool, Connection, Synthesis
from .version import __version__


@dataclass
class VoiceSettings:
    """Optional Breeze speech rate and volume multipliers."""

    speed: float | None = None
    volume: float | None = None


class TTS(tts.TTS):
    """BreezeBlue bidirectional text-to-speech."""

    def __init__(
        self,
        *,
        voice: str,
        model: str = "breeze-tts-2.6",
        language: str | None = None,
        instructions: str | None = None,
        voice_settings: VoiceSettings | None = None,
        api_key: str | None = None,
        base_url: str = "https://api.breeze.blue",
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Configure Breeze bidirectional synthesis.

        Args:
            voice: Saved Breeze voice ID.
            model: Model ID supported by the bidirectional endpoint.
            language: Optional language hint, such as "en".
            instructions: Optional speaking style. Omit to use the saved voice's style.
            voice_settings: Speech rate and volume. Unset values use the server defaults.
            api_key: Breeze API key. Defaults to BREEZE_API_KEY.
            base_url: Breeze Developer API base URL.
            http_session: Optional aiohttp session managed by the caller.
        """
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True), sample_rate=24000, num_channels=1
        )
        key = api_key or os.getenv("BREEZE_API_KEY") or os.getenv("BREEZEBLUE_API_KEY")
        if not key:
            raise ValueError("Set BREEZE_API_KEY or pass api_key")
        if not voice or not voice.strip():
            raise ValueError("A Breeze voice ID is required")
        if not model or not model.strip():
            raise ValueError("A Breeze model ID is required")
        self._headers = {
            "xi-api-key": key,
            "User-Agent": f"livekit-plugins-breezeblue/{__version__}",
        }
        self._base_url = base_url.rstrip("/")
        self._voice = voice
        self._model = model
        self._instructions = instructions or None
        self._params = {"model_id": model, "enable_logging": "false"}
        if language:
            self._params["language_code"] = LanguageCode(language).language
        if voice_settings is not None:
            if voice_settings.speed is not None:
                self._params["speed"] = str(voice_settings.speed)
            if voice_settings.volume is not None:
                self._params["volume"] = str(voice_settings.volume)
        self._session = http_session
        self._owned_session: aiohttp.ClientSession | None = None
        self._active_streams: WeakSet[tts.ChunkedStream | tts.SynthesizeStream] = WeakSet()
        self._pool = BreezePool(connect_cb=self._connect, close_cb=Connection.close)

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return "BreezeBlue"

    def update_options(self, *, voice: str | None = None, instructions: str | None = None) -> None:
        """Change the voice or speaking style for subsequent requests. Use "" to clear the style."""
        if voice is not None and voice != self._voice:
            if not voice.strip():
                raise ValueError("A Breeze voice ID is required")
            self._voice = voice
            self._pool.invalidate()
        if instructions is not None:
            self._instructions = instructions or None

    def _http_session(self) -> aiohttp.ClientSession:
        if self._session is not None:
            return self._session
        try:
            return utils.http_context.http_session()
        except RuntimeError:
            if self._owned_session is None or self._owned_session.closed:
                self._owned_session = aiohttp.ClientSession()
            return self._owned_session

    async def _connect(self, timeout: float) -> Connection:
        # The preceding handshake can be rate-limited while we wait for the pool lock.
        self._pool.check_cooldown()
        voice = quote(self._voice, safe="")
        url = f"{self._base_url}/v1/text-to-speech/{voice}/stream-input-bidi"
        return await Connection.connect(
            self._http_session(), url, self._headers, self._params, timeout
        )

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        stream = _ChunkedStream(tts=self, input_text=text, conn_options=conn_options)
        self._active_streams.add(stream)
        return stream

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.SynthesizeStream:
        stream = _SynthesizeStream(tts=self, conn_options=conn_options)
        self._active_streams.add(stream)
        return stream

    async def aclose(self) -> None:
        await asyncio.gather(*(stream.aclose() for stream in list(self._active_streams)))
        await self._pool.aclose()
        if self._owned_session is not None:
            await self._owned_session.close()


class _ChunkedStream(tts.ChunkedStream):
    _tts: TTS

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        async def text() -> AsyncIterator[str | None]:
            yield self._input_text

        await Synthesis(self._tts._pool, self._tts._instructions, self._conn_options).run(
            text(), output_emitter, streaming=False
        )


class _SynthesizeStream(tts.SynthesizeStream):
    _tts: TTS

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        async def deltas() -> AsyncIterator[str | None]:
            async for token in self._input_ch:
                if isinstance(token, str):
                    if token.strip():
                        self._mark_started()
                    yield token
                else:
                    yield None

        await Synthesis(self._tts._pool, self._tts._instructions, self._conn_options).run(
            deltas(), output_emitter, streaming=True
        )
