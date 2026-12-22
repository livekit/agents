"""Speech-to-speech translation through LiveKit Inference, as a :class:`TranslationModel`.

The gateway serves its translate models on the same realtime websocket as its conversational
ones, so a session here runs an inference :class:`RealtimeSession` underneath. What it sends is
narrower: a target language, never instructions, tools or chat history. The gateway cuts the
model's continuous output into responses at its pauses, so each response is one translation.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterable, Sequence
from typing import Any

import aiohttp
from openai.types.realtime import ConversationItemAdded

from livekit import rtc

from ... import llm, utils
from ...beta.translation import (
    InputTranscript,
    OutputSpeechStopped,
    OutputTranscript,
    TranslatedAudioFrame,
    TranslationCapabilities,
    TranslationModel as _TranslationModel,
    TranslationModelError,
    TranslationModelSession as _TranslationModelSession,
)
from ...log import logger
from ...types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, APIConnectOptions
from .._realtime_models import TranslationModels
from .._utils import RegionRestriction
from .openai import RealtimeModel, RealtimeSession


class TranslationModel(_TranslationModel):
    """Speech-to-speech translation through LiveKit Inference.

    The source language is detected by the model, so only the language to translate into is
    set. Run it with :class:`~livekit.agents.beta.translation.TranslationSession`.

    Example:
        ```python
        session = TranslationSession(
            model=inference.TranslationModel(
                "google/gemini-4-live-translate", target_language="es"
            )
        )
        await session.start(room=ctx.room)
        ```
    """

    def __init__(
        self,
        model: TranslationModels | str,
        *,
        target_language: str,
        voice: str | None = None,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        api_secret: str | None = None,
        http_session: aiohttp.ClientSession | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """
        Args:
            model: The translation model, provider-prefixed.
            target_language: The language to translate into, as a BCP-47 code such as
                ``"es"``.
            voice: A prebuilt voice for the translation, or ``None`` to speak it in the
                speaker's own voice.
            region_restrictions: Region whose provider endpoints may serve this model, such as
                ``"eu"``. It also covers fallback models. A request that no endpoint there
                can serve fails. See :data:`RegionRestriction`.
            base_url: LiveKit Inference URL; read from ``LIVEKIT_INFERENCE_URL`` when omitted.
            api_key: LiveKit API key; read from the environment when omitted.
            api_secret: LiveKit API secret; read from the environment when omitted.
            http_session: Shared HTTP session for the websocket.
            conn_options: Retry and timeout settings for the connection.
        """
        super().__init__(
            capabilities=TranslationCapabilities(
                input_transcription=True,
                output_transcription=True,
                turn_reporting=False,
                output_segmentation=True,
                retargetable=True,
            ),
            target_language=target_language,
            source_language=None,
        )
        self._clone_voice = voice is None
        self._realtime_model = _TranslationRealtimeModel(
            model,
            voice=voice if voice is not None else NOT_GIVEN,
            region_restrictions=region_restrictions,
            base_url=base_url,
            api_key=api_key,
            api_secret=api_secret,
            http_session=http_session,
            conn_options=conn_options,
        )

    @property
    def model(self) -> str:
        return self._realtime_model.model

    @property
    def provider(self) -> str:
        return "livekit"

    def session(self) -> TranslationModelSession:
        return TranslationModelSession(self)

    async def aclose(self) -> None:
        await self._realtime_model.aclose()


class TranslationModelSession(_TranslationModelSession[Any]):
    """One translation session on LiveKit Inference."""

    def __init__(self, translation_model: TranslationModel) -> None:
        super().__init__(translation_model)
        self._model: TranslationModel = translation_model
        self._audio_ch = utils.aio.Chan[TranslatedAudioFrame | OutputSpeechStopped]()
        self._generation_ch = utils.aio.Chan[llm.GenerationCreatedEvent]()

        self._rt = _TranslationRealtimeSession(
            translation_model._realtime_model,
            target_language=translation_model.target_language,
            clone_voice=translation_model._clone_voice,
        )
        self._rt.on("generation_created", self._generation_ch.send_nowait)
        self._rt.on("input_audio_transcription_completed", self._on_input_transcription)
        self._rt.on("error", self._on_error)
        self._forward_atask = asyncio.create_task(
            self._forward_generations(), name="TranslationModelSession._forward_generations"
        )

    @property
    def audio_stream(self) -> AsyncIterable[TranslatedAudioFrame | OutputSpeechStopped]:
        return self._audio_ch

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        self._rt.push_audio(frame)

    def clear_audio(self) -> None:
        # the gateway drops the rest of the phrase being translated
        self._rt.interrupt()
        dropped = False
        with contextlib.suppress(utils.aio.channel.ChanEmpty, utils.aio.channel.ChanClosed):
            while True:
                self._audio_ch.recv_nowait()
                dropped = True
        if dropped:
            # the end of the translation may have been dropped with its audio
            with contextlib.suppress(utils.aio.channel.ChanClosed):
                self._audio_ch.send_nowait(OutputSpeechStopped())

    def update_options(self, *, target_language: str) -> None:
        self._rt.update_target_language(target_language)

    async def aclose(self) -> None:
        if self._closing:
            return
        self._closing = True
        try:
            # a failure that ended the session was already emitted as an error
            with contextlib.suppress(Exception):
                await self._rt.aclose()
        finally:
            self._generation_ch.close()
            # a failure was already logged
            with contextlib.suppress(Exception):
                await self._forward_atask
            self._audio_ch.close()

    @utils.log_exceptions(logger=logger)
    async def _forward_generations(self) -> None:
        # one at a time, so a translation's audio never interleaves with the next one's
        async for generation in self._generation_ch:
            had_audio = had_text = False
            async for message in generation.message_stream:
                text_atask = asyncio.create_task(self._forward_text(message.text_stream))
                async for frame in message.audio_stream:
                    had_audio = True
                    with contextlib.suppress(utils.aio.channel.ChanClosed):
                        self._audio_ch.send_nowait(TranslatedAudioFrame(frame=frame))
                had_text = await text_atask or had_text
            if had_text:
                self.emit("output_transcript", OutputTranscript(text="", is_final=True))
            if had_audio:
                with contextlib.suppress(utils.aio.channel.ChanClosed):
                    self._audio_ch.send_nowait(OutputSpeechStopped())

    async def _forward_text(self, text_stream: AsyncIterable[str]) -> bool:
        had_text = False
        async for delta in text_stream:
            if delta:
                had_text = True
                self.emit("output_transcript", OutputTranscript(text=delta, is_final=False))
        return had_text

    def _on_input_transcription(self, ev: llm.InputTranscriptionCompleted) -> None:
        self.emit("input_transcript", InputTranscript(text=ev.transcript, is_final=ev.is_final))

    def _on_error(self, ev: llm.RealtimeModelError) -> None:
        self.emit(
            "error",
            TranslationModelError(
                timestamp=time.time(),
                label=self._model.label,
                error=ev.error,
                recoverable=ev.recoverable,
            ),
        )


class _TranslationRealtimeModel(RealtimeModel):
    _serves_translation = True


class _TranslationRealtimeSession(RealtimeSession):
    """The realtime session a translation runs on: a target language, and no conversation."""

    def __init__(
        self,
        realtime_model: _TranslationRealtimeModel,
        *,
        target_language: str,
        clone_voice: bool,
    ) -> None:
        # read by the session update the base __init__ sends
        self._target_language = target_language
        self._clone_voice = clone_voice
        super().__init__(realtime_model)

    def update_target_language(self, target_language: str) -> None:
        if target_language == self._target_language:
            return
        self._target_language = target_language
        self.send_event(
            {
                "type": "session.update",
                "session": {"type": "realtime", "audio": {"output": {"language": target_language}}},
            }
        )

    def _wrap_session_update(self, event_id: str, session: Any) -> dict[str, Any]:
        event = super()._wrap_session_update(event_id, session)
        audio = event.get("session", {}).get("audio")
        # a tools-only update carries no audio, and needs no language
        if isinstance(audio, dict):
            output = audio.get("output")
            if not isinstance(output, dict):
                output = audio["output"] = {}
            output["language"] = self._target_language
            if self._clone_voice:
                # the model speaks in the speaker's own voice when given no prebuilt one
                output.pop("voice", None)
        return event

    def _handle_conversion_item_added(self, event: ConversationItemAdded) -> None:
        # a translation keeps no history: the gateway refuses conversation items on a
        # translate model, so a reconnection must replay none, and over a long session it
        # would only grow
        pass
