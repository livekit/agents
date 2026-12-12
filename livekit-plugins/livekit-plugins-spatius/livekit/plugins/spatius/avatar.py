# Copyright 2026 LiveKit, Inc.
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
import json
import math
import os
from collections import deque
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any, Literal
from weakref import WeakKeyDictionary

from livekit import api, rtc
from livekit.agents import (
    NOT_GIVEN,
    AgentSession,
    NotGivenOr,
    RunContext,
    ToolError,
    UserStateChangedEvent,
    get_job_context,
    llm,
    utils,
)
from livekit.agents.voice import SpeechHandle
from livekit.agents.voice.avatar import (
    AudioSegmentEnd,
    AvatarSession as BaseAvatarSession,
    QueueAudioOutput,
)
from livekit.agents.voice.room_io import ATTRIBUTE_PUBLISH_ON_BEHALF
from spatius import (
    AudioFormat,
    AvatarSDKError,
    LiveKitEgressConfig,
    LiveKitTransportConfig,
    OggOpusEncoderConfig,
    PrismSession,
    SpectrumSession,
    new_prism_session,
    new_spectrum_session,
)

from .log import logger

# "auto" resolves the ingress region via the Spatius bootstrap API, falling back
# to us-west if resolution fails; set region/SPATIUS_REGION to pin a concrete region
DEFAULT_REGION = "auto"
DEFAULT_SAMPLE_RATE = 24000
DEFAULT_AUDIO_FORMAT = AudioFormat.OGG_OPUS
DEFAULT_OPUS_FRAME_DURATION_MS = 20
DEFAULT_OPUS_APPLICATION = "audio"
SUPPORTED_OPUS_SAMPLE_RATES = {8000, 12000, 16000, 24000, 48000}
DEFAULT_SESSION_TTL = timedelta(hours=1)

_AVATAR_AGENT_IDENTITY = "spatius-avatar-agent"
_AVATAR_AGENT_NAME = "spatius-avatar-agent"
# the backend egress consumes this participant attribute to route the playback
# lifecycle RPCs back to the dispatched LiveKit Agents participant
_LIVEKIT_AGENT_IDENTITY_ATTRIBUTE = "livekit_agent_identity"
_RPC_PLAYBACK_STARTED = "lk.playback_started"
_RPC_PLAYBACK_FINISHED = "lk.playback_finished"
# fall back to finishing the segment locally if the worker never confirms an
# interrupt, so AgentSession.wait_for_playout() cannot hang
_CLEAR_BUFFER_TIMEOUT = 2.0


class SpatiusException(Exception):
    """Exception raised for Spatius avatar integration errors."""


class _ReplyFrame(rtc.AudioFrame):
    """First frame of a reply with an explicit expression; shares its PCM buffer."""

    def __init__(self, frame: rtc.AudioFrame, expression: str) -> None:
        super().__init__(
            frame.data, frame.sample_rate, frame.num_channels, frame.samples_per_channel
        )
        self.expression = expression


class _SpectrumAudioOutput(QueueAudioOutput):
    def __init__(self, session: AgentSession, sample_rate: int) -> None:
        super().__init__(sample_rate=sample_rate, wait_playback_start=True)
        self._session = session
        self._expressions: WeakKeyDictionary[SpeechHandle, str] = WeakKeyDictionary()

    def select_expression(self, speech: SpeechHandle, emotion: str) -> None:
        if speech.done() or speech.interrupted:
            raise SpatiusException("This reply has already ended")
        if self._capturing and self._session.current_speech is speech:
            raise SpatiusException("This reply's audio has already started")
        self._expressions[speech] = emotion

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        # At capture the scheduler still owns the handle; the forwarder runs independently.
        if not self._capturing and (speech := self._session.current_speech) is not None:
            expression = self._expressions.pop(speech, None)
            if expression is not None and not speech.interrupted:
                frame = _ReplyFrame(frame, expression)
        await super().capture_frame(frame)


class _SpectrumTurns:
    """Order detected speech boundaries before reply audio, without interrupting on overlap."""

    def __init__(self, sdk: SpectrumSession, on_error: Callable[[], None]) -> None:
        self._sdk = sdk
        self._on_error = on_error
        self._listening = False
        # None: no overlap; True/False: overlapping speech is ongoing/already ended.
        self._overlap: bool | None = None
        self._boundaries: deque[bool] = deque()
        self._sender: asyncio.Task[None] | None = None
        self._playback_stopped = asyncio.Event()
        self._playback_stopped.set()
        self._clear_epoch = 0
        self._sending_segment = False
        self.sent_segments = 0

    def speech_changed(self, speaking: bool, *, busy: bool) -> None:
        if speaking and busy:
            self._overlap = True
        elif not speaking and self._overlap is not None:
            self._overlap = False
        else:
            self._set_listening(speaking)

    def clearing(self) -> None:
        self._clear_epoch += 1
        self._sending_segment = False
        self._playback_stopped.clear()

    def playback_finished(self, *, interrupted: bool) -> None:
        self._playback_stopped.set()
        overlap, self._overlap = self._overlap, None
        if overlap is True or (overlap is False and interrupted):
            self._set_listening(True)
            if not overlap:
                self._set_listening(False)

    def _set_listening(self, listening: bool) -> None:
        if listening == self._listening:
            return
        self._listening = listening
        self._boundaries.append(listening)
        if self._sender is None or self._sender.done():
            self._sender = asyncio.create_task(self._send_boundaries())

    async def _send_boundaries(self) -> None:
        try:
            while self._boundaries:
                if self._boundaries.popleft():
                    await self._sdk.user_speak_start()
                else:
                    await self._sdk.user_speak_end()
        except Exception as e:
            logger.warning(
                "failed to forward Spatius speech boundary; closing AgentSession", exc_info=e
            )
            self._on_error()

    async def before_audio(self, *, end: bool) -> bool:
        epoch = self._clear_epoch
        await self._playback_stopped.wait()
        if epoch != self._clear_epoch:
            return False
        # A greeting or scripted reply can start before LiveKit reports speech end.
        if self._listening:
            self._overlap = True
            self._set_listening(False)
        if self._sender is not None:
            await asyncio.shield(self._sender)
        if epoch != self._clear_epoch:
            return False
        if not self._sending_segment and not end:
            self.sent_segments += 1
        self._sending_segment = not end
        return True

    async def aclose(self) -> None:
        if self._sender is not None:
            await utils.aio.cancel_and_wait(self._sender)


class AvatarSession(BaseAvatarSession):
    """A Spatius avatar session.

    The LiveKit agent produces speech as usual. This plugin forwards the TTS audio
    to Spatius motion server, it joins the LiveKit room to publish synchronized
    avatar audio and motion data. The worker reports playback started and finished
    back to the agent over LiveKit RPC.

    Set ``model="spectrum"`` to forward user speech boundaries and select expressions
    per reply. The default is ``"prism"``. If Spectrum loses its audio transport or
    cannot confirm an interruption, the plugin shuts down the agent session.

    By default the ingress region is resolved automatically through the Spatius
    bootstrap API (``region="auto"``). Pass ``region`` or set the ``SPATIUS_REGION``
    environment variable to pin a concrete region such as ``us-west``.
    """

    def __init__(
        self,
        *,
        model: Literal["prism", "spectrum"] = "prism",
        api_key: NotGivenOr[str] = NOT_GIVEN,
        app_id: NotGivenOr[str] = NOT_GIVEN,
        avatar_id: NotGivenOr[str] = NOT_GIVEN,
        region: NotGivenOr[str] = NOT_GIVEN,
        console_endpoint_url: NotGivenOr[str] = NOT_GIVEN,
        ingress_endpoint_url: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_identity: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_name: NotGivenOr[str] = NOT_GIVEN,
        idle_timeout_seconds: int = 0,
        sample_rate: NotGivenOr[int] = NOT_GIVEN,
        audio_format: NotGivenOr[AudioFormat | str] = NOT_GIVEN,
        bitrate: int = 0,
        opus_frame_duration_ms: int = DEFAULT_OPUS_FRAME_DURATION_MS,
        opus_application: str = DEFAULT_OPUS_APPLICATION,
        extra_params: dict[str, str] | None = None,
    ) -> None:
        super().__init__()

        if model not in ("prism", "spectrum"):
            raise SpatiusException(f"unsupported avatar model: {model}")
        self._model = model
        self._api_key = _require(api_key, "SPATIUS_API_KEY", "api_key")
        self._app_id = _require(app_id, "SPATIUS_APP_ID", "app_id")
        self._avatar_id = _require(avatar_id, "SPATIUS_AVATAR_ID", "avatar_id")
        self._region = str(_optional(region, "SPATIUS_REGION", DEFAULT_REGION))
        self._console_endpoint_url = str(
            _optional(console_endpoint_url, "SPATIUS_CONSOLE_ENDPOINT", "")
        )
        self._ingress_endpoint_url = str(
            _optional(ingress_endpoint_url, "SPATIUS_INGRESS_ENDPOINT", "")
        )

        self._avatar_identity = str(
            avatar_participant_identity
            if utils.is_given(avatar_participant_identity)
            else _AVATAR_AGENT_IDENTITY
        )
        self._avatar_name = str(
            avatar_participant_name
            if utils.is_given(avatar_participant_name)
            else _AVATAR_AGENT_NAME
        )

        if idle_timeout_seconds < 0:
            raise SpatiusException("idle_timeout_seconds must be greater than or equal to 0")
        if utils.is_given(sample_rate) and sample_rate <= 0:
            raise SpatiusException("sample_rate must be greater than 0")
        if bitrate < 0:
            raise SpatiusException("bitrate must be greater than or equal to 0")

        audio_format_value = _optional(audio_format, "SPATIUS_AUDIO_FORMAT", DEFAULT_AUDIO_FORMAT)
        try:
            self._audio_format = AudioFormat(audio_format_value)
        except ValueError as e:
            raise SpatiusException(f"unsupported audio_format: {audio_format_value}") from e

        self._idle_timeout_seconds = idle_timeout_seconds
        self._sample_rate = int(sample_rate) if utils.is_given(sample_rate) else None
        self._bitrate = bitrate
        self._extra_params = dict(extra_params or {})
        self._opus_encoder = (
            OggOpusEncoderConfig(
                frame_duration_ms=opus_frame_duration_ms,
                application=opus_application,
            )
            if self._audio_format == AudioFormat.OGG_OPUS
            else None
        )

        self._spatius_session: PrismSession | SpectrumSession | None = None
        self._available_emotions: tuple[str, ...] = ()
        self._reply_lock = asyncio.Lock()
        self._turns: _SpectrumTurns | None = None
        self._audio: QueueAudioOutput | None = None
        self._forward_atask: asyncio.Task[None] | None = None
        self._interrupt_atask: asyncio.Task[None] | None = None
        self._aclose_atask: asyncio.Task[None] | None = None
        self._clear_buffer_timer: asyncio.TimerHandle | None = None
        self._closed = False

    @property
    def avatar_identity(self) -> str:
        return self._avatar_identity

    @property
    def provider(self) -> str:
        return "spatius"

    @property
    def available_emotions(self) -> tuple[str, ...]:
        """Labels reported by the running Spectrum avatar, or an empty tuple otherwise."""
        return () if self._closed else self._available_emotions

    def set_reply_expression(self, emotion: str, *, speech_handle: SpeechHandle) -> None:
        """Select an expression for this handle's next audio segment before its first frame."""
        if self._closed or not isinstance(self._audio, _SpectrumAudioOutput):
            raise SpatiusException("Reply expressions require a running Spectrum session")
        if emotion not in self.available_emotions:
            raise SpatiusException(f"Unsupported emotion; choose from {self.available_emotions}")
        self._audio.select_expression(speech_handle, emotion)

    def expression_tool(self) -> llm.RawFunctionTool:
        """Build an opt-in LiveKit tool with this Spectrum avatar's expression vocabulary."""
        if not self.available_emotions:
            raise SpatiusException("Start a Spectrum avatar before creating its expression tool")

        @llm.function_tool(
            raw_schema={
                "name": "set_reply_expression",
                "description": "Choose a facial expression before speaking this reply. Skip for the default expression.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "emotion": {"type": "string", "enum": list(self.available_emotions)}
                    },
                    "required": ["emotion"],
                    "additionalProperties": False,
                },
            }
        )
        async def select(raw_arguments: dict[str, object], context: RunContext) -> str:
            emotion = raw_arguments.get("emotion")
            if not isinstance(emotion, str):
                raise ToolError("Provide one emotion label")
            try:
                self.set_reply_expression(emotion, speech_handle=context.speech_handle)
            except SpatiusException as exc:
                raise ToolError(str(exc)) from exc
            return f"Selected {emotion} for this reply. Continue with the spoken answer."

        return select

    async def start(
        self,
        agent_session: AgentSession,
        room: rtc.Room,
        *,
        livekit_url: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_key: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_secret: NotGivenOr[str] = NOT_GIVEN,
        livekit_room_name: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """Start the Spatius avatar session and attach it to the agent audio output."""
        if self._closed:
            raise SpatiusException("Spatius avatar session is closed")
        if self._spatius_session is not None:
            logger.warning("Spatius avatar session already started")
            return

        lk_url = _optional(livekit_url, "LIVEKIT_URL", "")
        lk_api_key = _optional(livekit_api_key, "LIVEKIT_API_KEY", "")
        lk_api_secret = _optional(livekit_api_secret, "LIVEKIT_API_SECRET", "")
        job_ctx = get_job_context(required=False)
        if not lk_url or (job_ctx is None and (not lk_api_key or not lk_api_secret)):
            raise SpatiusException(
                "livekit_url, livekit_api_key, and livekit_api_secret must be set "
                "by arguments or environment variables"
            )

        room_name = str(livekit_room_name) if utils.is_given(livekit_room_name) else room.name
        if not room_name:
            raise SpatiusException("livekit_room_name must not be empty")

        sample_rate = self._resolve_sample_rate(agent_session)
        agent_identity = self._local_participant_identity(room)

        logger.debug(
            "starting Spatius avatar session",
            extra={
                "room": room_name,
                "agent_identity": agent_identity,
                "region": self._region,
                "sample_rate": sample_rate,
            },
        )

        # the egress token joins the room as an agent, publishes the avatar tracks,
        # and publishes data so the worker can send the playback lifecycle RPCs
        grants = api.VideoGrants(
            room_join=True,
            room=room_name,
            can_subscribe=False,
            can_publish_data=True,
            # the worker publishes exactly one avatar video and one audio track
            can_publish_sources=["camera", "microphone"],
        )
        attributes = {ATTRIBUTE_PUBLISH_ON_BEHALF: agent_identity}
        if job_ctx is not None:
            egress_token = await job_ctx.create_participant_token(
                kind="agent",
                identity=self._avatar_identity,
                name=self._avatar_name,
                ttl=DEFAULT_SESSION_TTL,
                attributes=attributes,
                grants=grants,
                api_key=lk_api_key or None,
                api_secret=lk_api_secret or None,
            )
        else:
            egress_token = (
                api.AccessToken(api_key=lk_api_key, api_secret=lk_api_secret)
                .with_kind("agent")
                .with_identity(self._avatar_identity)
                .with_name(self._avatar_name)
                .with_ttl(DEFAULT_SESSION_TTL)
                .with_attributes(attributes)
                .with_grants(grants)
                .to_jwt()
            )
        try:
            await super().start(agent_session, room)
            create_session: partial[PrismSession] | partial[SpectrumSession]
            if self._model == "spectrum":
                create_session = partial(
                    new_spectrum_session,
                    transport=LiveKitTransportConfig(
                        url=lk_url,
                        token=egress_token,
                        agent_identity=agent_identity,
                        idle_timeout=self._idle_timeout_seconds,
                    ),
                )
            else:
                create_session = partial(
                    new_prism_session,
                    livekit_egress=LiveKitEgressConfig(
                        url=lk_url,
                        api_token=egress_token,
                        room_name=room_name,
                        publisher_id=self._avatar_identity,
                        extra_attributes={
                            **attributes,
                            _LIVEKIT_AGENT_IDENTITY_ATTRIBUTE: agent_identity,
                        },
                        idle_timeout=self._idle_timeout_seconds,
                    ),
                )
            self._spatius_session = create_session(
                api_key=self._api_key,
                app_id=self._app_id,
                avatar_id=self._avatar_id,
                region=self._region,
                console_endpoint_url=self._console_endpoint_url,
                ingress_endpoint_url=self._ingress_endpoint_url,
                expire_at=datetime.now(timezone.utc) + DEFAULT_SESSION_TTL,
                sample_rate=sample_rate,
                bitrate=self._bitrate,
                audio_format=self._audio_format,
                ogg_opus_encoder=self._opus_encoder,
                extra_params=self._extra_params,
                on_error=self._on_spatius_error,
                on_close=self._on_spatius_close,
            )
            await self._spatius_session.init()
            await self._spatius_session.start()

            if isinstance(self._spatius_session, SpectrumSession):
                detail = await self._spatius_session.get_avatar_detail()  # cached by SDK init()
                self._available_emotions = detail.available_emotions
                self._audio = _SpectrumAudioOutput(agent_session, sample_rate)
            else:
                self._audio = QueueAudioOutput(sample_rate=sample_rate, wait_playback_start=True)
            await self._audio.start()
            self._audio.on("clear_buffer", self._on_clear_buffer)  # type: ignore[arg-type]

            room.local_participant.register_rpc_method(
                _RPC_PLAYBACK_STARTED, self._on_playback_started_rpc
            )
            room.local_participant.register_rpc_method(
                _RPC_PLAYBACK_FINISHED, self._on_playback_finished_rpc
            )
            agent_session.on("close", self._on_session_close)

            if isinstance(self._spatius_session, SpectrumSession):
                self._turns = _SpectrumTurns(self._spatius_session, self._on_spatius_close)
                agent_session.on("user_state_changed", self._on_user_state_changed)
                if agent_session.user_state == "speaking":
                    self._turns.speech_changed(True, busy=False)

            agent_session.output.replace_audio_tail(self._audio)
            self._forward_atask = asyncio.create_task(
                self._forward_audio(), name="spatius_avatar_audio_forwarder"
            )
        except asyncio.CancelledError:
            await self.aclose()
            raise
        except Exception as e:
            logger.debug("Spatius avatar session startup failed", exc_info=True)
            await self.aclose()
            if isinstance(e, AvatarSDKError):
                raise SpatiusException(str(e)) from e
            raise SpatiusException(
                "Failed to start Spatius avatar session. Check Spatius credentials, LiveKit "
                "room auth, region/endpoint URLs, and outbound network access. "
                f"room={room_name}, avatar_id={self._avatar_id}, region={self._region}, "
                f"sample_rate={sample_rate}, audio_format={self._audio_format.value}"
            ) from e

    async def _forward_audio(self) -> None:
        assert self._audio is not None and self._spatius_session is not None
        audio, spatius = self._audio, self._spatius_session
        try:
            async for item in audio:
                if self._turns is not None:
                    if isinstance(item, AudioSegmentEnd) and item.interrupted:
                        continue  # the interrupt already ended this request
                    if not await self._turns.before_audio(end=isinstance(item, AudioSegmentEnd)):
                        continue  # cleared while waiting for a boundary or playback acknowledgement
                    if self._aclose_atask is not None or self._closed:
                        return
                if isinstance(item, _ReplyFrame) and isinstance(spatius, SpectrumSession):
                    # An interrupt must not land between opening a reply and its first audio.
                    async with self._reply_lock:
                        await spatius.begin_reply(item.expression)
                        await spatius.send_audio(audio=bytes(item.data), end=False)
                elif isinstance(item, rtc.AudioFrame):
                    await spatius.send_audio(audio=bytes(item.data), end=False)
                elif isinstance(item, AudioSegmentEnd):
                    await spatius.send_audio(audio=b"", end=True)
        except asyncio.CancelledError:
            raise
        except Exception:
            # the ingress connection likely dropped; the SDK on_close callback
            # tears the session down and releases any pending playback
            logger.warning("Spatius avatar audio forwarding stopped", exc_info=True)
            if self._turns is not None:
                self._on_spatius_close()  # begin_reply can also fail before sending any audio

    def _on_user_state_changed(self, ev: UserStateChangedEvent) -> None:
        if self._turns is None or self._audio is None:
            return
        if ev.new_state == "speaking" or ev.old_state == "speaking":
            self._turns.speech_changed(
                ev.new_state == "speaking", busy=self._audio._pending_playback_count > 0
            )

    def _on_playback_started_rpc(self, data: rtc.RpcInvocationData) -> str:
        if not self._is_avatar_caller(data, "playback-started"):
            return "reject"

        logger.debug("Spatius avatar playback started")
        if self._audio is not None:
            self._audio.notify_playback_started()
        return "ok"

    def _on_playback_finished_rpc(self, data: rtc.RpcInvocationData) -> str:
        if not self._is_avatar_caller(data, "playback-finished"):
            return "reject"

        try:
            payload = json.loads(data.payload)
            playback_position = float(payload["playback_position"])
            interrupted = payload["interrupted"]
            if not isinstance(interrupted, bool) or not math.isfinite(playback_position):
                raise ValueError("invalid playback-finished payload")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as e:
            logger.debug(
                "ignored an invalid Spatius playback-finished RPC payload",
                exc_info=e,
            )
            return "reject"

        logger.debug(
            "Spatius avatar playback finished",
            extra={"playback_position": playback_position, "interrupted": interrupted},
        )
        if self._audio is not None:
            if self._turns is not None:
                if not self._turns.sent_segments:
                    return "ok"
                self._turns.sent_segments -= 1
            self._audio.notify_playback_finished(
                playback_position=max(0.0, playback_position),
                interrupted=interrupted,
            )
            if self._turns is not None:
                if self._clear_buffer_timer is not None:
                    if self._turns.sent_segments:
                        return "ok"  # other cleared segments still await their playback RPC
                    self._turns.playback_finished(interrupted=True)
                elif not self._audio._pending_playback_count:
                    self._turns.playback_finished(interrupted=False)
        self._cancel_clear_buffer_timeout()
        return "ok"

    def _is_avatar_caller(self, data: rtc.RpcInvocationData, event: str) -> bool:
        if data.caller_identity == self._avatar_identity:
            return True
        logger.warning(
            "ignored a Spatius RPC from an unexpected participant",
            extra={
                "caller_identity": data.caller_identity,
                "expected_identity": self._avatar_identity,
                "event": event,
            },
        )
        return False

    def _on_clear_buffer(self) -> None:
        # the framework signals an interruption by clearing the output buffer:
        # interrupt the avatar worker and wait for its playback-finished RPC,
        # with a timeout fallback so wait_for_playout() cannot hang
        if self._audio is None or self._audio._pending_playback_count == 0:
            return

        if self._turns is not None:
            self._turns.clearing()
            # No remote playback RPC will arrive for frames discarded before their first send.
            for _ in range(self._audio._pending_playback_count - self._turns.sent_segments):
                self._audio.notify_playback_finished(playback_position=0.0, interrupted=True)
            if not self._turns.sent_segments:
                self._turns.playback_finished(interrupted=True)
                return
        if self._spatius_session is not None and (
            self._interrupt_atask is None or self._interrupt_atask.done()
        ):
            self._interrupt_atask = asyncio.create_task(self._interrupt())

        self._cancel_clear_buffer_timeout()
        self._clear_buffer_timer = asyncio.get_event_loop().call_later(
            _CLEAR_BUFFER_TIMEOUT, self._on_clear_buffer_timeout
        )

    def _on_clear_buffer_timeout(self) -> None:
        self._clear_buffer_timer = None
        if self._audio is None or self._audio._pending_playback_count == 0:
            return
        if self._turns is not None:
            logger.warning("Spatius did not confirm the interruption; closing AgentSession")
            self._on_spatius_close()
            return
        logger.warning("no Spatius playback-finished RPC after interrupt; marking playout done")
        self._audio.notify_playback_finished(playback_position=0.0, interrupted=True)
        self._audio._reset_playback_count()

    def _cancel_clear_buffer_timeout(self) -> None:
        if self._clear_buffer_timer is not None:
            self._clear_buffer_timer.cancel()
            self._clear_buffer_timer = None

    async def _interrupt(self) -> None:
        if self._spatius_session is None:
            return
        try:
            async with self._reply_lock:
                req_id = await self._spatius_session.interrupt()
            logger.debug("interrupted Spatius avatar playback", extra={"request_id": req_id})
        except Exception:
            logger.debug("failed to interrupt Spatius avatar", exc_info=True)

    def _on_spatius_error(self, error: Exception) -> None:
        logger.warning("Spatius avatar session error", exc_info=error)

    def _on_spatius_close(self) -> None:
        if self._closed or self._aclose_atask is not None:
            return
        logger.warning("Spatius avatar session closed unexpectedly")
        if self._turns is not None and self._agent_session is not None:
            # Draining would wait for playback RPCs that Spectrum can no longer deliver.
            self._agent_session.shutdown(drain=False)
        self._aclose_atask = asyncio.create_task(self.aclose())

    def _on_session_close(self, _: Any) -> None:
        if self._closed or self._aclose_atask is not None:
            return
        self._aclose_atask = asyncio.create_task(self.aclose())

    def _resolve_sample_rate(self, agent_session: AgentSession) -> int:
        sample_rate = self._sample_rate
        if sample_rate is None:
            sample_rate = (
                agent_session.tts.sample_rate if agent_session.tts else DEFAULT_SAMPLE_RATE
            )
        if sample_rate <= 0:
            raise SpatiusException("sample_rate must be greater than 0")
        if (
            self._audio_format == AudioFormat.OGG_OPUS
            and sample_rate not in SUPPORTED_OPUS_SAMPLE_RATES
        ):
            if self._sample_rate is None:
                # LiveKit resamples TTS frames to the audio output's rate.
                return DEFAULT_SAMPLE_RATE
            supported = ", ".join(str(rate) for rate in sorted(SUPPORTED_OPUS_SAMPLE_RATES))
            raise SpatiusException(
                f"Ogg Opus encoding supports sample rates: {supported} Hz; got {sample_rate} Hz"
            )
        return sample_rate

    @staticmethod
    def _local_participant_identity(room: rtc.Room) -> str:
        job_ctx = get_job_context(required=False)
        if job_ctx is not None:
            return job_ctx.local_participant_identity
        if room.isconnected():
            return room.local_participant.identity
        raise SpatiusException("failed to get local participant identity")

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True

        if self._agent_session is not None:
            self._agent_session.off("close", self._on_session_close)
            if self._turns is not None:
                self._agent_session.off("user_state_changed", self._on_user_state_changed)

        self._cancel_clear_buffer_timeout()
        if self._interrupt_atask is not None:
            await utils.aio.cancel_and_wait(self._interrupt_atask)
            self._interrupt_atask = None
        if self._forward_atask is not None:
            await utils.aio.cancel_and_wait(self._forward_atask)
            self._forward_atask = None
        if self._turns is not None:
            await self._turns.aclose()
            self._turns = None

        # release any segment still awaiting a playback-finished RPC so that
        # AgentSession.wait_for_playout() cannot hang during teardown
        if self._audio is not None:
            for _ in range(self._audio._pending_playback_count):
                self._audio.notify_playback_finished(playback_position=0.0, interrupted=True)
            await self._audio.aclose()
            self._audio = None

        if self._spatius_session is not None:
            try:
                await self._spatius_session.close()
            except Exception:
                logger.warning("error closing Spatius avatar session", exc_info=True)
            self._spatius_session = None

        await super().aclose()


def _require(value: NotGivenOr[str], env_var: str, name: str) -> str:
    resolved = value if utils.is_given(value) else os.getenv(env_var)
    if not resolved:
        raise SpatiusException(
            f"{name} must be set either by passing it to AvatarSession or "
            f"by setting the {env_var} environment variable"
        )
    return str(resolved)


def _optional(value: NotGivenOr[Any], env_var: str, default: Any) -> Any:
    return value if utils.is_given(value) else os.getenv(env_var, default)
