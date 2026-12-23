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

"""Soniox Omnio speech-to-speech model over the Interactions WebSocket.

Omnio listens, decides when to speak, speaks, calls tools and stops itself when
the user talks over it. The session streams the user's audio in, turns each of
Omnio's outputs into a generation, and reports to Omnio how much of each output
the user has heard (``position``), so Omnio knows what was heard if it is cut short.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from typing import Any, Literal

import aiohttp

from livekit import rtc
from livekit.agents import LanguageCode, llm, utils
from livekit.agents.metrics import RealtimeModelMetrics
from livekit.agents.metrics.base import Metadata
from livekit.agents.types import NOT_GIVEN, NotGivenOr, TimedString
from livekit.agents.utils import is_given

from ..log import logger
from . import events

DEFAULT_BASE_URL = "wss://interactions-rt.soniox.com/v1/interactions-websocket"
DEFAULT_MODEL = "omnio-v1"
DEFAULT_VOICE = "Emma"
DEFAULT_PLAYOUT_DELAY = 0.3

SAMPLE_RATE = 24000
NUM_CHANNELS = 1
AUDIO_FORMAT = "pcm_s16le"
MAX_AUDIO_MESSAGE_BYTES = 65536

REPORT_INTERVAL = 0.25
REPORT_POLL_INTERVAL = 0.1
CONNECT_TIMEOUT = 10.0
HEARTBEAT_INTERVAL = 10.0
READY_TIMEOUT = 10.0
REPLY_TIMEOUT = 10.0
STOP_TIMEOUT = 3.0
CANCEL_SETTLE_TIME = 0.1

MAX_HISTORY_ITEMS = 500
MAX_HISTORY_CHARS = 50_000
_HISTORY_TEXT_FIELDS = ("text", "content", "call_id", "name", "arguments", "output")
_FUNCTION_TOOL_FIELDS = ("type", "name", "description", "parameters")


@dataclass
class _Output:
    """One of Omnio's outputs, from ``agent_output_start`` until its ``done`` is sent."""

    index: int
    message_ch: utils.aio.Chan[llm.MessageGeneration]
    function_ch: utils.aio.Chan[llm.FunctionCall]
    text_ch: utils.aio.Chan[str]
    audio_ch: utils.aio.Chan[rtc.AudioFrame]
    created_at: float
    ended: bool = False
    cancelled: bool = False
    text_sent: bool = False
    # The whole text, for an output whose audio carries no timestamps.
    full_text: str = ""
    # The playback clock: when the framework took the first audio, how much it has taken,
    # and when what it has taken will have played.
    started_at: float | None = None
    pulled_s: float = 0.0
    play_end: float = 0.0
    pulled_all: bool = False
    reported_s: float = 0.0
    received_s: float = 0.0
    first_audio_at: float | None = None

    def close(self) -> None:
        for ch in (self.text_ch, self.audio_ch, self.function_ch, self.message_ch):
            if not ch.closed:
                ch.close()


class RealtimeModel(llm.RealtimeModel):
    """Soniox Omnio, a speech-to-speech model that runs the conversation itself.

    Omnio decides when the user's turn ends, when to speak and when to stop for
    the user, and its settings, instructions and tools are fixed when the
    interaction starts. An agent handoff therefore starts a new interaction,
    whose history is the new agent's ``chat_ctx``, unless all of these stay the same.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        voice: str = DEFAULT_VOICE,
        speed: NotGivenOr[float] = NOT_GIVEN,
        language_hints: NotGivenOr[list[str]] = NOT_GIVEN,
        initial_language: NotGivenOr[str] = NOT_GIVEN,
        single_language: NotGivenOr[bool] = NOT_GIVEN,
        timezone: NotGivenOr[str] = NOT_GIVEN,
        recognition_context: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
        voice_isolation_enabled: NotGivenOr[bool] = NOT_GIVEN,
        opening: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
        typing_enabled: NotGivenOr[bool] = NOT_GIVEN,
        user_events_enabled: NotGivenOr[bool] = NOT_GIVEN,
        system_events_enabled: NotGivenOr[bool] = NOT_GIVEN,
        max_duration_ms: NotGivenOr[int] = NOT_GIVEN,
        client_reference_id: NotGivenOr[str] = NOT_GIVEN,
        initial_state: NotGivenOr[dict[str, str | None]] = NOT_GIVEN,
        tool_timeout_secs: NotGivenOr[int] = NOT_GIVEN,
        playout_delay: float = DEFAULT_PLAYOUT_DELAY,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create the model.

        Args:
            api_key: Soniox API key; defaults to the ``SONIOX_API_KEY`` environment variable.
            base_url: Interactions WebSocket URL.
            model: The interaction model.
            voice: The voice Omnio speaks with.
            speed: Speech rate, 0.7 to 1.3.
            language_hints: Languages the user is expected to speak.
            initial_language: The language Omnio starts in.
            single_language: Whether to keep the whole interaction in one language.
            timezone: IANA time zone of the user.
            recognition_context: Domain, names and terms the user may say.
            voice_isolation_enabled: Whether to hear only the user.
            opening: Who speaks first (``{"mode": "user" | "agent", "text": ...}``).
            typing_enabled: Whether typed user text is accepted.
            user_events_enabled: Whether user events are accepted.
            system_events_enabled: Whether system events are accepted, which
                ``generate_reply(instructions=...)`` needs.
            max_duration_ms: Longest time the interaction can stay connected.
            client_reference_id: Identifier the client chooses for the interaction.
            initial_state: Application state as the interaction starts.
            tool_timeout_secs: How long Omnio waits for each function tool's result.
            playout_delay: Seconds audio takes from the agent to the listener's ear,
                subtracted from the playback the session reports to Omnio.
            http_session: aiohttp session for the WebSocket.
        """
        super().__init__(
            capabilities=llm.RealtimeCapabilities(
                message_truncation=False,
                turn_detection=True,
                user_transcription=True,
                auto_tool_reply_generation=True,
                eager_tool_outputs=True,
                audio_output=True,
                manual_function_calls=False,
                # Omnio can talk over the user, but with True the framework would ignore
                # input_speech_started, which is how Omnio's cancel stops the playback.
                supports_overlapping_speech=False,
                mutable_chat_context=False,
                mutable_instructions=False,
                mutable_tools=False,
                per_response_tool_choice=False,
                supports_say=False,
            )
        )
        resolved_key = api_key or os.environ.get("SONIOX_API_KEY")
        if not resolved_key:
            raise ValueError("Soniox API key is required. Set SONIOX_API_KEY or pass api_key")
        self._api_key = resolved_key
        self._base_url = base_url
        self._model = model
        self._voice = voice
        self._playout_delay = playout_delay
        self._http_session = http_session
        self._tool_timeout_secs = tool_timeout_secs
        if is_given(language_hints):
            # Omnio rejects repeated hints, and "en-US" and "en-GB" are both "en"
            language_hints = list(dict.fromkeys(LanguageCode(h).language for h in language_hints))
        if is_given(initial_language):
            initial_language = LanguageCode(initial_language).language
        self._create_options: dict[str, Any] = {
            k: v
            for k, v in {
                "speed": speed,
                "language_hints": language_hints,
                "initial_language": initial_language,
                "single_language": single_language,
                "timezone": timezone,
                "recognition_context": recognition_context,
                "voice_isolation_enabled": voice_isolation_enabled,
                "opening": opening,
                "typing_enabled": typing_enabled,
                "user_events_enabled": user_events_enabled,
                "system_events_enabled": system_events_enabled,
                "max_duration_ms": max_duration_ms,
                "client_reference_id": client_reference_id,
                "initial_state": initial_state,
            }.items()
            if is_given(v)
        }

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return "Soniox"

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        if turn_detection_disabled:
            raise ValueError("Omnio always detects turns itself")
        return RealtimeSession(self)

    async def aclose(self) -> None:
        pass


class RealtimeSession(llm.RealtimeSession):
    """One Omnio interaction."""

    def __init__(self, realtime_model: RealtimeModel) -> None:
        super().__init__(realtime_model)
        self._omnio = realtime_model
        self._chat_ctx = llm.ChatContext.empty()
        self._tools = llm.ToolContext.empty()

        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._send_ch = utils.aio.Chan[events.ClientEvent | bytes]()
        self._send_task: asyncio.Task[None] | None = None
        self._recv_task: asyncio.Task[None] | None = None
        self._report_task: asyncio.Task[None] | None = None
        self._ready = asyncio.Event()
        self._ended = asyncio.Event()
        self._closing = False
        self._interaction_id: str | None = None

        self._input_resampler: rtc.AudioResampler | None = None
        self._outputs: dict[int, _Output] = {}
        # Highest finished output index: a late message must not reopen one.
        self._newest_finished = -1
        self._open_tool_calls: set[str] = set()
        self._pending_reply: asyncio.Future[llm.GenerationCreatedEvent] | None = None
        self._user_text_sent = False
        # Typed texts Omnio has not returned as user input yet.
        self._typed_texts: list[str] = []
        self._omnio_cancelling = False
        self._send_failed = False
        # Generations to emit once the framework can play them; None while it can.
        self._held_generations: (
            list[
                tuple[llm.GenerationCreatedEvent, asyncio.Future[llm.GenerationCreatedEvent] | None]
            ]
            | None
        ) = []
        self._create_error: str | None = None
        self._user_speaking = False
        self._user_turn_started_at: float | None = None
        self._user_turn = 0

    @property
    def chat_ctx(self) -> llm.ChatContext:
        return self._chat_ctx.copy()

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools.copy()

    @property
    def interaction_id(self) -> str | None:
        """The ID of the interaction, once it is ready."""
        return self._interaction_id

    #
    # session setup
    #

    async def _update_session(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        chat_ctx: NotGivenOr[llm.ChatContext] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> None:
        """Start the interaction with the agent's instructions, conversation and tools."""
        if self._ws is not None:
            # the framework reuses the session, with nothing to update, when nothing changed
            if is_given(instructions) or is_given(chat_ctx) or is_given(tools):
                logger.warning(
                    "Omnio cannot change its instructions, context or tools during an interaction"
                )
            return
        if is_given(chat_ctx):
            self._chat_ctx = chat_ctx.copy()
        if is_given(tools):
            self._tools = llm.ToolContext(tools)
        try:
            await self._connect(instructions if is_given(instructions) else "")
        except Exception as e:
            if self._closing:
                logger.debug("session closed before the Omnio interaction started", exc_info=e)
                return
            self._emit_error(e, recoverable=False)

    async def update_instructions(self, instructions: str) -> None:
        logger.warning("Omnio cannot change its instructions during an interaction")

    async def update_tools(self, tools: list[llm.Tool]) -> None:
        logger.warning("Omnio cannot change its tools during an interaction")

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        """Send Omnio the new tool results, system messages (as events) and last user message."""
        known_ids = {item.id for item in self._chat_ctx.items}
        last_id = chat_ctx.items[-1].id if chat_ctx.items else None
        for item in chat_ctx.items:
            if item.id in known_ids:
                continue
            if isinstance(item, llm.FunctionCallOutput):
                if item.call_id in self._open_tool_calls:
                    self._open_tool_calls.discard(item.call_id)
                    self._send(
                        events.ToolResultEvent(
                            call_id=item.call_id,
                            # a tool that returns nothing has an empty output: say it completed
                            result=None if item.is_error else (item.output or "COMPLETED"),
                            error=item.output if item.is_error else None,
                        )
                    )
            elif isinstance(item, llm.ChatMessage) and (text := item.text_content):
                # only a last user message is a new turn: earlier ones are history, which
                # Omnio takes only when the interaction starts
                if item.role == "user" and item.id == last_id:
                    self._user_text_sent = True
                    self._typed_texts.append(text.strip())
                    self._send(events.UserTextEvent(text=text))
                elif item.role in ("system", "developer"):
                    self._send(events.EventReportEvent(content=text, source="system"))
        self._chat_ctx = chat_ctx.copy()

    def update_options(self, *, tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN) -> None:
        pass

    async def _connect(self, instructions: str) -> None:
        if not instructions:
            raise llm.RealtimeError("Omnio needs instructions: set them on the Agent")
        http = self._omnio._http_session or utils.http_context.http_session()
        t0 = time.perf_counter()
        try:
            self._ws = await asyncio.wait_for(
                http.ws_connect(
                    self._omnio._base_url,
                    headers={"Authorization": f"Bearer {self._omnio._api_key}"},
                    heartbeat=HEARTBEAT_INTERVAL,
                ),
                CONNECT_TIMEOUT,
            )
        except asyncio.TimeoutError as e:
            raise llm.RealtimeError("Omnio connection timed out") from e
        self._report_connection_acquired(time.perf_counter() - t0)
        if self._closing:
            await self._ws.close()
            raise llm.RealtimeError("the session closed")
        self._recv_task = asyncio.create_task(self._recv_loop(), name="omnio-recv")
        # create must be the first message: anything queued meanwhile waits for the send loop
        await self._write(self._create_event(instructions))
        waits = [asyncio.ensure_future(e.wait()) for e in (self._ready, self._ended)]
        try:
            await asyncio.wait(waits, timeout=READY_TIMEOUT, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for w in waits:
                w.cancel()
        if self._closing:
            raise llm.RealtimeError("the session closed")
        if not self._ready.is_set():
            reason = self._create_error or f"no answer within {READY_TIMEOUT:.0f} s"
            raise llm.RealtimeError(f"Omnio did not start the interaction: {reason}")
        self._send_task = asyncio.create_task(self._send_loop(), name="omnio-send")
        self._report_task = asyncio.create_task(self._report_loop(), name="omnio-report")
        # the framework starts scheduling speech right after this returns, and drops earlier ones
        asyncio.get_running_loop().call_soon(self._release_generations)

    def _release_generations(self) -> None:
        held, self._held_generations = self._held_generations or [], None
        self._omnio_cancelling = False
        for ev, reply in held:
            self._deliver_generation(ev, reply)

    def _create_event(self, instructions: str) -> events.CreateEvent:
        tools = [
            # Omnio requires a description; MCP and raw-schema tools may have none
            {k: tool[k] for k in _FUNCTION_TOOL_FIELDS if k in tool}
            | {"description": tool.get("description") or ""}
            for tool in self._tools.parse_function_tools("openai.responses", strict=False)
            if tool.get("type") == "function"
        ]
        if is_given(self._omnio._tool_timeout_secs):
            tools = [{**t, "timeout_seconds": self._omnio._tool_timeout_secs} for t in tools]
        return events.CreateEvent(
            model=self._omnio._model,
            voice=self._omnio._voice,
            instructions=instructions,
            tools=tools or None,
            history=_to_history(self._chat_ctx) or None,
            input_audio_format=AUDIO_FORMAT,
            input_sample_rate=SAMPLE_RATE,
            output_audio_format=AUDIO_FORMAT,
            output_sample_rate=SAMPLE_RATE,
            return_timestamps=True,
            **self._omnio._create_options,
        )

    async def aclose(self) -> None:
        """Send ``stop``, wait for ``interaction_ended``, then close."""
        if self._closing:
            return
        self._closing = True
        if not self._ready.is_set():
            # wakes a _connect that is waiting for Omnio
            self._ended.set()
        elif not self._ended.is_set():
            if self._send_task is None:
                await self._write(events.StopEvent())
            else:
                self._send(events.StopEvent())
            try:
                await asyncio.wait_for(self._ended.wait(), STOP_TIMEOUT)
            except asyncio.TimeoutError:
                logger.warning("timed out waiting for interaction_ended")
        for output in self._outputs.values():
            output.close()
        self._outputs.clear()
        self._send_ch.close()
        # the send loop has sent everything up to stop, unless the connection is stalled
        await utils.aio.cancel_and_wait(
            *[t for t in (self._send_task, self._report_task) if t is not None]
        )
        if self._ws is not None:
            try:
                await asyncio.wait_for(self._ws.close(), STOP_TIMEOUT)
            except asyncio.TimeoutError:
                logger.warning("timed out closing the Omnio connection")
        if self._recv_task is not None:
            await utils.aio.cancel_and_wait(self._recv_task)
        if self._pending_reply is not None and not self._pending_reply.done():
            self._pending_reply.set_exception(llm.RealtimeError("the session closed"))

    #
    # input
    #

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if not self._ready.is_set() or self._ended.is_set():
            return
        frame = utils.audio.downmix_to_mono(frame)
        if frame.sample_rate != SAMPLE_RATE:
            if self._input_resampler is None:
                self._input_resampler = rtc.AudioResampler(
                    input_rate=frame.sample_rate,
                    output_rate=SAMPLE_RATE,
                    num_channels=NUM_CHANNELS,
                )
            frames = self._input_resampler.push(frame)
        else:
            frames = [frame]
        for f in frames:
            data = bytes(f.data)
            for i in range(0, len(data), MAX_AUDIO_MESSAGE_BYTES):
                self._send(data[i : i + MAX_AUDIO_MESSAGE_BYTES])

    def push_video(self, frame: rtc.VideoFrame) -> None:
        pass

    def commit_audio(self) -> None:
        pass

    def clear_audio(self) -> None:
        pass

    def send_event(
        self,
        content: str,
        *,
        source: Literal["user", "system"] = "system",
        allow_interrupting_user: bool | None = None,
    ) -> None:
        """Send Omnio an event.

        Needs ``user_events_enabled`` or ``system_events_enabled``, to match ``source``.
        ``allow_interrupting_user`` lets Omnio talk over the user to respond.
        """
        self._send(
            events.EventReportEvent(
                content=content, source=source, allow_interrupting_user=allow_interrupting_user
            )
        )

    def set_state(self, name: str, content: str | None) -> None:
        """Set one named part of the application state; ``None`` removes it."""
        self._send(events.StateEvent(name=name, content=content))

    def generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> asyncio.Future[llm.GenerationCreatedEvent]:
        """Ask Omnio to respond, and resolve with its next output.

        Omnio answers typed text on its own; otherwise the instructions go to it
        as a system event. Omnio decides itself whether to speak: the future fails
        if nothing comes within 10 s. ``tool_choice`` and ``tools`` are ignored.
        """
        if self._pending_reply is not None and not self._pending_reply.done():
            self._pending_reply.cancel()
        fut: asyncio.Future[llm.GenerationCreatedEvent] = asyncio.Future()
        self._pending_reply = fut
        options = self._omnio._create_options
        if self._user_text_sent:
            self._user_text_sent = False
            if not options.get("typing_enabled"):
                fut.set_exception(llm.RealtimeError("typed input needs typing_enabled=True"))
                return fut
            if is_given(instructions) and instructions:
                logger.warning("Omnio answers typed text itself: the instructions are not sent")
        elif is_given(instructions) and instructions:
            if not options.get("system_events_enabled"):
                fut.set_exception(llm.RealtimeError("instructions need system_events_enabled=True"))
                return fut
            self._send(events.EventReportEvent(content=instructions, source="system"))
        else:
            logger.warning("generate_reply without instructions or user text: Omnio may not speak")

        def _on_timeout() -> None:
            if not fut.done():
                fut.set_exception(llm.RealtimeError("Omnio did not respond to generate_reply"))

        handle = asyncio.get_running_loop().call_later(REPLY_TIMEOUT, _on_timeout)
        fut.add_done_callback(lambda _: handle.cancel())
        return fut

    def interrupt(self) -> None:
        """Stop Omnio's outputs: ``stop_agent_output``, then each one's final report."""
        # the framework calls this while it handles Omnio's own cancel, and once more if a tool
        # call was pending; Omnio has already stopped that output, and its other outputs go on
        if self._omnio_cancelling:
            return
        live = [o for o in self._outputs.values() if not o.cancelled]
        if not live:
            return
        self._send(events.StopAgentOutputEvent())
        for output in live:
            self._cancel_output(output)

    def truncate(
        self,
        *,
        message_id: str,
        modalities: list[Literal["text", "audio"]],
        audio_end_ms: int,
        audio_transcript: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        pass

    #
    # sending
    #

    def _send(self, message: events.ClientEvent | bytes) -> None:
        if not self._send_ch.closed:
            self._send_ch.send_nowait(message)

    async def _send_loop(self) -> None:
        async for message in self._send_ch:
            await self._write(message)

    async def _write(self, message: events.ClientEvent | bytes) -> None:
        if self._ws is None or self._ws.closed:
            return
        try:
            if isinstance(message, bytes):
                await self._ws.send_bytes(message)
            else:
                await self._ws.send_str(json.dumps(message.to_payload()))
        except Exception as e:
            if not self._closing and not self._send_failed:
                self._send_failed = True
                logger.warning("failed to send to Omnio", exc_info=e)

    #
    # receiving
    #

    async def _recv_loop(self) -> None:
        assert self._ws is not None
        async for msg in self._ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            try:
                evt = events.parse_server_event(msg.data)
            except ValueError as e:
                logger.warning("ignoring unparseable Omnio message", exc_info=e)
                continue
            try:
                self._handle(evt)
            except Exception:
                logger.exception("failed to handle Omnio message", extra={"event_type": evt.type})
            if isinstance(evt, events.InteractionEndedEvent):
                # interaction_ended is the last message
                await self._ws.close()
                break
        if not self._closing and not self._ended.is_set():
            self._ended.set()
            reason = f"connection closed (code {self._ws.close_code})"
            # aiohttp keeps the cause here, such as a missing heartbeat pong
            if (exc := self._ws.exception()) is not None:
                reason += f": {exc}"
            if self._ready.is_set():
                self._emit_error(llm.RealtimeError(f"Omnio {reason}"), recoverable=False)
            else:
                self._create_error = reason

    def _handle(self, evt: events.ServerEvent) -> None:
        if isinstance(evt, events.InteractionReadyEvent):
            self._interaction_id = evt.interaction_id
            logger.info("Omnio interaction ready", extra={"interaction_id": evt.interaction_id})
            self._ready.set()
        elif isinstance(evt, events.InteractionEndedEvent):
            if self._ended.is_set():
                return  # it follows an error, which is already reported
            self._ended.set()
            if not self._ready.is_set():
                self._create_error = f"{evt.reason} {evt.message or ''}"
            elif evt.reason != "client_stop":
                self._emit_error(
                    llm.RealtimeError(f"Omnio interaction ended: {evt.reason} {evt.message or ''}"),
                    recoverable=False,
                )
        elif isinstance(evt, events.ErrorEvent):
            details = f"{evt.error_code} {evt.error_type}: {evt.error_message}"
            if evt.validation_errors:
                details += f" {evt.validation_errors}"
            self._ended.set()
            if self._ready.is_set():
                self._emit_error(llm.RealtimeError(f"Omnio error {details}"), recoverable=False)
            else:
                # the interaction did not start: _connect raises this
                self._create_error = details
        elif isinstance(evt, events.RejectedEvent):
            self._on_rejected(evt)
        elif isinstance(evt, events.UserHearingEvent):
            self._on_user_hearing(evt)
        elif isinstance(evt, events.UserInputEvent):
            self._on_user_input(evt)
        elif isinstance(evt, events.AgentOutputStartEvent):
            self._on_output_start(evt)
        elif isinstance(evt, events.AgentOutputAudioEvent):
            self._on_output_audio(evt)
        elif isinstance(evt, events.AgentOutputTextEndEvent):
            self._on_output_text_end(evt)
        elif isinstance(evt, events.AgentOutputEndEvent):
            self._on_output_end(evt)
        elif isinstance(evt, events.AgentOutputCancelEvent):
            self._on_output_cancel(evt)
        elif isinstance(evt, events.ToolCallEvent):
            self._on_tool_call(evt)
        elif isinstance(evt, events.ToolCancelEvent):
            self._open_tool_calls.discard(evt.call_id)
        else:
            logger.debug("unhandled Omnio message", extra={"event_type": evt.type})

    #
    # user
    #

    def _on_rejected(self, evt: events.RejectedEvent) -> None:
        logger.warning(
            "Omnio rejected a message",
            extra={
                "event_type": evt.type,
                "reason": evt.reason,
                "lk.pii.message": evt.message,
            },
        )
        if evt.type == "user_text_rejected":
            self._user_text_sent = False
            if self._typed_texts:
                self._typed_texts.pop()

    def _on_user_hearing(self, evt: events.UserHearingEvent) -> None:
        text = evt.final + evt.nonfinal
        # not a transcript: the framework already has the typed text
        for typed in self._typed_texts:
            text = _remove_words(text, typed)
        if not text.strip():
            # the words were dropped or are now in the conversation: the next ones start a turn
            self._user_turn_started_at = None
            self._end_user_speech()
            return
        if self._user_turn_started_at is None:
            self._user_turn_started_at = time.time()
        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=self._user_item_id(), transcript=text, is_final=False
            ),
        )

    def _on_user_input(self, evt: events.UserInputEvent) -> None:
        self._end_user_speech()
        if evt.typed:
            self._user_text_sent = False
        started_at, self._user_turn_started_at = self._user_turn_started_at, None
        text = self._spoken_part(evt.text) if evt.typed else evt.text
        if not text.strip():
            return
        item_id = self._user_item_id()
        self._user_turn += 1
        # so that update_chat_ctx does not take the turn for typed text
        self._chat_ctx.insert(
            llm.ChatMessage(
                id=item_id, role="user", content=[text], created_at=started_at or time.time()
            )
        )
        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=item_id, transcript=text, is_final=True, turn_started_at=started_at
            ),
        )

    def _spoken_part(self, text: str) -> str:
        """The words of a typed input that were spoken: the framework already has the typed ones."""
        rest, matched = text, 0
        for i, typed in enumerate(self._typed_texts):
            without = _remove_words(rest, typed)
            if without != rest:
                rest, matched = without, i + 1
        # typed texts come back in order: any before the last match will not come anymore
        del self._typed_texts[: max(matched, 1)]
        return rest.strip() if matched else ""

    def _user_item_id(self) -> str:
        # unique across interactions: a handoff carries the conversation into the next one
        return f"user-{self._interaction_id}-{self._user_turn}"

    def _end_user_speech(self) -> None:
        if self._user_speaking:
            self._user_speaking = False
            self.emit(
                "input_speech_stopped",
                llm.InputSpeechStoppedEvent(user_transcription_enabled=True),
            )

    #
    # outputs
    #

    def _find(self, index: int, *, create: bool = False) -> _Output | None:
        output = self._outputs.get(index)
        if output is None and create and index > self._newest_finished:
            output = self._open_output(index)
        if output is None or output.cancelled:
            return None
        return output

    def _open_output(self, index: int) -> _Output:
        # take this output as the answer to any typed text
        self._user_text_sent = False
        output = self._outputs[index] = _Output(
            index=index,
            message_ch=utils.aio.Chan(),
            function_ch=utils.aio.Chan(),
            text_ch=utils.aio.Chan(),
            audio_ch=utils.aio.Chan(),
            created_at=time.time(),
        )
        self._send_message(output)
        self._emit_generation(output.message_ch, output.function_ch, f"omnio-{index}")
        return output

    def _send_message(self, output: _Output) -> None:
        modalities: asyncio.Future[list[Literal["text", "audio"]]] = asyncio.Future()
        modalities.set_result(["audio", "text"])
        output.message_ch.send_nowait(
            llm.MessageGeneration(
                message_id=f"omnio-{self._interaction_id}-{output.index}",
                text_stream=self._played_text(output),
                audio_stream=self._played_audio(output),
                modalities=modalities,
            )
        )

    def _requeue_output(self, output: _Output) -> None:
        """Move an output that has not played to a new generation, as its speech was interrupted."""
        requeued = replace(output, message_ch=utils.aio.Chan(), function_ch=utils.aio.Chan())
        self._outputs[output.index] = requeued
        output.cancelled = True
        output.message_ch.close()
        output.function_ch.close()
        self._send_message(requeued)
        if requeued.ended:
            requeued.message_ch.close()
        self._deliver_generation(
            llm.GenerationCreatedEvent(
                message_stream=requeued.message_ch,
                function_stream=requeued.function_ch,
                user_initiated=False,
                response_id=f"omnio-{output.index}",
            ),
            None,
        )

    def _emit_generation(
        self,
        message_ch: utils.aio.Chan[llm.MessageGeneration],
        function_ch: utils.aio.Chan[llm.FunctionCall],
        response_id: str,
    ) -> None:
        self._end_user_speech()
        ev = llm.GenerationCreatedEvent(
            message_stream=message_ch,
            function_stream=function_ch,
            user_initiated=False,
            response_id=response_id,
        )
        reply, self._pending_reply = self._pending_reply, None
        self._deliver_generation(ev, reply)

    def _deliver_generation(
        self,
        ev: llm.GenerationCreatedEvent,
        reply: asyncio.Future[llm.GenerationCreatedEvent] | None,
    ) -> None:
        if self._held_generations is not None:
            self._held_generations.append((ev, reply))
            return
        if reply is not None and not reply.done():
            ev.user_initiated = True
            reply.set_result(ev)
            return
        # The framework drops this during an agent handoff, so the output never gets its
        # ``done``; its interaction stops with the handoff.
        self.emit("generation_created", ev)

    async def _played_audio(self, output: _Output) -> AsyncIterator[rtc.AudioFrame]:
        """The output's audio, timing the playback from when the framework takes it."""
        if output.cancelled:
            return  # a requeued output's audio belongs to its new generation
        async for frame in output.audio_ch:
            if output.cancelled:
                break
            now = time.perf_counter()
            if output.started_at is None:
                output.started_at = now
            elif output.pulled_all:
                # _played_text took this for an output without audio: time it from here instead
                output.started_at = output.play_end = now
                output.pulled_s = 0.0
                output.pulled_all = False
            # after a gap in Omnio's audio, playback resumes now, not where it ran dry
            output.play_end = max(output.play_end, now) + frame.duration
            output.pulled_s += frame.duration
            yield frame
        if output.started_at is None and not output.cancelled:
            # an output without audio: it has played once its turn comes
            output.started_at = output.play_end = time.perf_counter()
        output.pulled_all = True

    async def _played_text(self, output: _Output) -> AsyncIterator[str]:
        """The output's text; none of it once the output is cancelled before it plays."""
        if output.cancelled:
            return
        async for text in output.text_ch:
            if output.cancelled and output.started_at is None:
                break
            yield text
        if output.started_at is None and not output.cancelled:
            # give the audio output time to take the first frame: if none is taken, there is no
            # audio output
            await asyncio.sleep(REPORT_POLL_INTERVAL)
            if output.started_at is None and not output.cancelled:
                output.started_at = output.play_end = time.perf_counter()
                # the user got the whole text
                output.pulled_s = output.received_s
                output.pulled_all = True

    def _on_output_start(self, evt: events.AgentOutputStartEvent) -> None:
        self._find(evt.output_index, create=True)

    def _on_output_audio(self, evt: events.AgentOutputAudioEvent) -> None:
        output = self._find(evt.output_index, create=True)
        if output is None:
            return
        audio = base64.b64decode(evt.audio)
        ts = evt.timestamps
        if ts and ts.characters:
            output.text_sent = True
            output.text_ch.send_nowait(
                TimedString(
                    "".join(ts.characters),
                    start_time=ts.character_start_times_seconds[0],
                    end_time=ts.character_end_times_seconds[-1],
                )
            )
        if audio:
            samples = len(audio) // 2
            if output.first_audio_at is None:
                output.first_audio_at = time.time()
            output.received_s += samples / SAMPLE_RATE
            output.audio_ch.send_nowait(
                rtc.AudioFrame(
                    data=audio,
                    sample_rate=SAMPLE_RATE,
                    num_channels=NUM_CHANNELS,
                    samples_per_channel=samples,
                )
            )

    def _on_output_text_end(self, evt: events.AgentOutputTextEndEvent) -> None:
        output = self._find(evt.output_index)
        if output is not None:
            output.full_text = evt.text

    def _on_output_end(self, evt: events.AgentOutputEndEvent) -> None:
        output = self._find(evt.output_index)
        if output is not None:
            output.ended = True
            self._emit_metrics(output)
            if not output.text_sent and output.full_text:
                output.text_ch.send_nowait(output.full_text)
            # the function stream stays open until playback ends: a tool call can follow its
            # output. So an app that interrupts a queued speech stops the playing one too: the
            # framework takes the open stream for an unfinished response and calls interrupt()
            for ch in (output.text_ch, output.audio_ch, output.message_ch):
                ch.close()

    def _on_output_cancel(self, evt: events.AgentOutputCancelEvent) -> None:
        output = self._find(evt.output_index, create=True)
        if output is None:
            return
        logger.debug(
            "Omnio output cancelled", extra={"output_index": output.index, "cause": evt.cause}
        )
        if output.started_at is not None and not self._played_out(output):
            # the framework stops the speech and drops its buffered audio on a user
            # speech start; interrupt() then finds the output already cancelled
            self._cancel_output(output)
            self._user_speaking = True
            self._omnio_cancelling = True
            # Omnio cancels its queued outputs one by one: none may start before its own cancel
            self._held_generations = self._held_generations or []
            asyncio.get_running_loop().call_later(CANCEL_SETTLE_TIME, self._release_generations)
            self.emit("input_speech_started", llm.InputSpeechStartedEvent())
            if evt.cause != "user":
                self._end_user_speech()
            # the framework interrupts the queued speeches too
            for queued in list(self._outputs.values()):
                if queued.started_at is None:
                    self._requeue_output(queued)
        else:
            self._cancel_output(output)

    def _cancel_output(self, output: _Output) -> None:
        """Stop the output and send its final report: what has played so far."""
        output.cancelled = True
        output.close()
        if not output.ended:
            self._emit_metrics(output)
        if output.index in self._outputs:
            self._finish(output, self._played_s(output))

    def _emit_metrics(self, output: _Output) -> None:
        if output.first_audio_at is None:
            return
        self.emit(
            "metrics_collected",
            RealtimeModelMetrics(
                timestamp=output.created_at,
                request_id=f"omnio-{output.index}",
                ttft=output.first_audio_at - output.created_at,
                duration=time.time() - output.created_at,
                cancelled=output.cancelled,
                label=self._omnio.label,
                # Omnio reports no token counts
                input_token_details=RealtimeModelMetrics.InputTokenDetails(),
                output_token_details=RealtimeModelMetrics.OutputTokenDetails(),
                metadata=Metadata(
                    model_name=self._omnio.model, model_provider=self._omnio.provider
                ),
            ),
        )

    #
    # playback reports
    #

    def _played_s(self, output: _Output) -> float:
        """Estimated seconds of the output the listener has heard."""
        if output.started_at is None:
            return 0.0
        played = output.pulled_s - max(0.0, output.play_end - time.perf_counter())
        return max(0.0, played - self._omnio._playout_delay)

    def _played_out(self, output: _Output) -> bool:
        if not (output.ended and output.pulled_all and output.started_at is not None):
            return False
        return time.perf_counter() >= output.play_end

    def _finish(self, output: _Output, played_s: float) -> None:
        """Send the output's ``done``, at most once per output."""
        del self._outputs[output.index]
        self._newest_finished = max(self._newest_finished, output.index)
        played_s = max(played_s, output.reported_s)
        self._send(events.PositionEvent(output_index=output.index, played_s=played_s, done=True))

    async def _report_loop(self) -> None:
        """Report each playing output's progress, and its ``done`` once it has reached the ear."""
        while True:
            await asyncio.sleep(REPORT_POLL_INTERVAL)
            now = time.perf_counter()
            for output in list(self._outputs.values()):
                if output.cancelled or output.started_at is None:
                    continue
                if self._played_out(output):
                    if not output.function_ch.closed:
                        output.function_ch.close()
                    # the last sample needs the playout delay to reach the listener
                    if now >= output.play_end + self._omnio._playout_delay:
                        self._finish(output, output.pulled_s)
                    continue
                played = self._played_s(output)
                if played - output.reported_s >= REPORT_INTERVAL:
                    output.reported_s = played
                    self._send(
                        events.PositionEvent(output_index=output.index, played_s=played, done=False)
                    )

    #
    # tools
    #

    def _on_tool_call(self, evt: events.ToolCallEvent) -> None:
        self._open_tool_calls.add(evt.call_id)
        call = llm.FunctionCall(call_id=evt.call_id, name=evt.name, arguments=evt.arguments or "{}")
        open_outputs = [
            o for o in self._outputs.values() if not o.cancelled and not o.function_ch.closed
        ]
        if open_outputs:
            # the earliest is the one playing: a queued one would hold the call until its turn
            open_outputs[0].function_ch.send_nowait(call)
            return
        message_ch = utils.aio.Chan[llm.MessageGeneration]()
        function_ch = utils.aio.Chan[llm.FunctionCall]()
        message_ch.close()
        function_ch.send_nowait(call)
        function_ch.close()
        self._emit_generation(message_ch, function_ch, f"omnio-tool-{evt.call_id}")

    def _emit_error(self, error: Exception, recoverable: bool) -> None:
        self.emit(
            "error",
            llm.RealtimeModelError(
                timestamp=time.time(),
                label=self._omnio.label,
                error=error,
                recoverable=recoverable,
            ),
        )


def _remove_words(text: str, words: str) -> str:
    """``text`` without the last occurrence of ``words`` that stands on its own."""
    matches = list(re.finditer(rf"(?<!\S){re.escape(words)}(?!\S)", text))
    if not matches:
        return text
    return text[: matches[-1].start()].rstrip() + text[matches[-1].end() :]


def _to_history(chat_ctx: llm.ChatContext) -> list[dict[str, Any]]:
    """The conversation as ``create.history`` items: the most recent that fit Omnio's limits."""
    items: list[dict[str, Any]] = []
    for item in chat_ctx.items:
        if isinstance(item, llm.ChatMessage):
            text = item.text_content
            if not text:
                continue
            if item.role == "user":
                items.append({"type": "user_input", "text": text})
            elif item.role == "assistant":
                items.append({"type": "agent_output", "text": text})
            else:
                items.append({"type": "event", "source": "system", "content": text})
        elif isinstance(item, llm.FunctionCall):
            items.append(
                {
                    "type": "tool_call",
                    "call_id": item.call_id,
                    "name": item.name,
                    "arguments": item.arguments,
                }
            )
        elif isinstance(item, llm.FunctionCallOutput):
            items.append(
                {
                    "type": "tool_result",
                    "call_id": item.call_id,
                    "output": item.output,
                    "status": "error" if item.is_error else "ok",
                }
            )

    kept: list[dict[str, Any]] = []
    chars = 0
    for entry in reversed(items):
        size = sum(len(entry.get(f) or "") for f in _HISTORY_TEXT_FIELDS)
        if size > MAX_HISTORY_CHARS:
            continue
        chars += size
        if len(kept) == MAX_HISTORY_ITEMS or chars > MAX_HISTORY_CHARS:
            break
        kept.append(entry)
    kept.reverse()
    if len(kept) < len(items):
        call_ids = {e["call_id"] for e in kept if e["type"] == "tool_call"}
        kept = [e for e in kept if e["type"] != "tool_result" or e["call_id"] in call_ids]
        logger.warning(
            "the history is too long for Omnio; leaving out some items",
            extra={"sent_items": len(kept), "total_items": len(items)},
        )
    return kept
