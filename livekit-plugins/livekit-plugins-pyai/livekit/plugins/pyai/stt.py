"""PyAI Hear (speech-to-text) for LiveKit Agents.

Streaming STT over the PyAI Hear WebSocket, plus a batch `recognize()` fallback
over the sync transcription endpoint. Use as `pyai.STT(...)` in an AgentSession.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, replace

import aiohttp

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    NotGivenOr,
    stt,
    utils,
)
from livekit.agents.stt import (
    RecognizeStream,
    SpeechData,
    SpeechEvent,
    SpeechEventType,
    STTCapabilities,
)
from livekit.agents.utils import AudioBuffer

from ._utils import Connection

DEFAULT_SAMPLE_RATE = 16000


@dataclass
class _STTOptions:
    model: str
    language: str
    sample_rate: int


class STT(stt.STT):
    """Transcribe streaming or recorded audio with PyAI Hear.

    Args:
        api_key: Server-side credential. Defaults to `PYAI_API_KEY`.
        base_url: API origin without the /v1 suffix.
        model: Speech recognition model ID.
        language: Optional language hint. Omit for automatic detection.
        sample_rate: Streaming PCM sample rate in Hz.
        http_session: Optional caller-managed HTTP session.
    """

    def __init__(
        self,
        *,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: str = "https://api.pyai.com",
        model: str = "pyai-hear",
        language: str = "",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        super().__init__(
            capabilities=STTCapabilities(streaming=True, interim_results=True, manual_flush=True)
        )
        self._client = Connection.create(base_url, api_key)
        self._opts = _STTOptions(model=model, language=language, sample_rate=sample_rate)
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

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechEvent:
        lang = language if isinstance(language, str) and language else self._opts.language
        wav = rtc.combine_audio_frames(buffer).to_wav_bytes()

        form = aiohttp.FormData()
        form.add_field("model", self._opts.model)
        if lang:
            form.add_field("language", lang)
        form.add_field("file", wav, filename="audio.wav", content_type="audio/wav")

        try:
            async with self._ensure_session().post(
                f"{self._client.base_url}/v1/audio/transcriptions",
                headers=self._client.headers,
                data=form,
                timeout=aiohttp.ClientTimeout(total=conn_options.timeout),
            ) as resp:
                if resp.status != 200:
                    raise APIStatusError(
                        message="PyAI Hear transcription failed.", status_code=resp.status
                    )
                data = await resp.json()
        except asyncio.TimeoutError as e:
            raise APITimeoutError() from e
        except aiohttp.ClientError as e:
            raise APIConnectionError() from e

        text = (data.get("text") or "") if isinstance(data, dict) else ""
        detected_language = (data.get("language") or lang) if isinstance(data, dict) else lang
        return SpeechEvent(
            type=SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[SpeechData(language=LanguageCode(detected_language), text=text)],
        )

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        """Create a streaming recognizer for one audio input."""
        lang = language if isinstance(language, str) and language else self._opts.language
        return SpeechStream(
            stt=self,
            conn_options=conn_options,
            client=self._client,
            opts=replace(self._opts, language=lang),
            session=self._ensure_session(),
        )


class SpeechStream(RecognizeStream):
    """Maintain one Hear connection across multiple speech segments."""

    def __init__(
        self,
        *,
        stt: STT,
        conn_options: APIConnectOptions,
        client: Connection,
        opts: _STTOptions,
        session: aiohttp.ClientSession,
    ) -> None:
        # Ask the base to resample inbound frames to the rate PyAI Hear expects.
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=opts.sample_rate)
        self._client = client
        self._opts = opts
        self._session = session

    async def _run(self) -> None:
        url = self._client.hear_stream_url(
            model=self._opts.model,
            sample_rate=self._opts.sample_rate,
            language=self._opts.language,
        )
        # Offer the public marker first so the server can negotiate a protocol
        # without echoing the credential in its response.
        ws = await asyncio.wait_for(
            self._session.ws_connect(
                url, protocols=["pyai.v1", f"pyai-key.{self._client.api_key}"], autoping=False
            ),
            timeout=self._conn_options.timeout,
        )
        pending = 0
        drained = asyncio.Event()
        drained.set()
        drain_started = asyncio.Event()

        async def send_audio() -> None:
            nonlocal pending
            has_audio = False
            async for data in self._input_ch:
                if isinstance(data, self._FlushSentinel):
                    if has_audio:
                        pending += 1
                        drained.clear()
                        await ws.send_json({"type": "commit"})
                        has_audio = False
                else:
                    await ws.send_bytes(data.data.tobytes())
                    has_audio = True

            # end_input() enqueues a flush. Process the whole queue before
            # waiting, as several segments can be in flight simultaneously.
            drain_started.set()
            await drained.wait()

        async def recv_events() -> None:
            nonlocal pending
            speaking = False
            monitor = utils.aio.WebSocketMonitor(
                ws, liveness_timeout=self._conn_options.liveness_timeout
            )
            async for msg in monitor:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                data = json.loads(msg.data)
                kind = data.get("type")
                if kind == "error":
                    code = (data.get("error") or {}).get("code") or data.get("code", "stream_error")
                    raise APIStatusError(
                        f"PyAI Hear stream error ({code})", status_code=400, retryable=False
                    )
                # Only final contains the corrected full-context transcript.
                if kind not in ("partial", "partial_stable", "speech_final", "final"):
                    continue
                self._mark_provider_progress()
                final = kind == "final"
                # A delayed automatic endpoint can arrive after a newer flush.
                # Only a commit completion acknowledges that flush.
                if (
                    final
                    and pending
                    and data.get("endpoint_reason") in (None, "commit", "client_commit", "eof")
                ):
                    pending -= 1
                    if not pending:
                        drained.set()
                text = (data.get("text") or "").strip()
                if text:
                    if not speaking:
                        speaking = True
                        self._event_ch.send_nowait(
                            SpeechEvent(type=SpeechEventType.START_OF_SPEECH)
                        )
                    language = LanguageCode(
                        data.get("detected_language") or data.get("language") or self._opts.language
                    )
                    self._event_ch.send_nowait(
                        SpeechEvent(
                            type=SpeechEventType.FINAL_TRANSCRIPT
                            if final
                            else SpeechEventType.INTERIM_TRANSCRIPT,
                            alternatives=[SpeechData(language=language, text=text)],
                        )
                    )
                if final and speaking:
                    speaking = False
                    self._event_ch.send_nowait(SpeechEvent(type=SpeechEventType.END_OF_SPEECH))
            if pending:
                raise APIConnectionError("PyAI Hear closed before sending the final transcript")

        try:
            await self._run_connection_tasks(
                asyncio.create_task(send_audio()),
                asyncio.create_task(recv_events()),
                drain_started=drain_started,
                sender_waits_for_completion=True,
            )
        finally:
            await ws.close()
