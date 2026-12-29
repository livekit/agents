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

"""Trelis Voice Agent (cascaded) for LiveKit Agents: speech in, speech out, over one WebSocket.

The server transcribes, decides when the caller has finished or interrupted, replies and speaks. The
``AgentSession`` therefore needs no STT, TTS, VAD or turn detection of its own.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import time
from typing import Any, Literal
from urllib.parse import urlencode

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from livekit import rtc
from livekit.agents import llm, utils
from livekit.agents.metrics import RealtimeModelMetrics
from livekit.agents.metrics.base import Metadata
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from .log import logger

INPUT_SAMPLE_RATE = 16000
OPEN_TIMEOUT_S = 120.0  # Some languages start their speech server on demand.
START_TIMEOUT_S = 30.0
RETRY_DELAYS_S = (0.5, 1.0)
PING_AFTER_S = 60.0  # The server hangs up after 180 s without a message.
LIVENESS_TIMEOUT_S = 90.0  # Idle probe fires at 1/3; any inbound message or pong resets it.
REPLY_TIMEOUT_S = 10.0
END_TIMEOUT_S = 3.0
TOOL_GAP_S = 0.6
MAX_EARLY_AUDIO_BYTES = 5 * INPUT_SAMPLE_RATE * 2
MAX_PROMPT_CHARS = 32_768


class TrelisVoiceAgentError(llm.RealtimeError):
    """The voice agent refused or ended the call."""

    def __init__(self, message: str, *, code: str | None = None, retryable: bool = False) -> None:
        super().__init__(message, code=code)
        self.retryable = retryable


def _build_prompt(instructions: str, history: list[str]) -> str:
    """Add an earlier conversation to the instructions, dropping its oldest part if it is too long."""
    if not history:
        return instructions
    head = f"{instructions}\n\nThe conversation so far:\n".lstrip()
    lines = "\n".join(history)
    return head + lines[-max(1, MAX_PROMPT_CHARS - len(head)) :]


class RealtimeModel(llm.RealtimeModel):
    """Trelis Voice Agent (cascaded) as one speech-to-speech realtime model (English-only preview).

    Instructions, tools and any earlier conversation are read when the session starts and cannot change
    during the call. An agent handoff starts a new call that carries the conversation over.
    """

    def __init__(
        self,
        *,
        model: str = "cascade",
        language: str = "en",
        voice: str | None = None,
        greeting: str | None = None,
        api_key: str | None = None,
        base_url: str = "https://api.trelis.com",
    ) -> None:
        """Create the model.

        Args:
            model: Cascaded voice agent model (defaults to ``"cascade"``).
            language: Language the caller and the agent speak.
            voice: Voice preset. Defaults to the language's own voice.
            greeting: Words the agent speaks as soon as a new conversation starts.
            api_key: Trelis API key. Defaults to the ``TRELIS_API_KEY`` environment variable.
            base_url: API root.
        """
        super().__init__(
            capabilities=llm.RealtimeCapabilities(
                message_truncation=False,
                turn_detection=True,
                user_transcription=True,
                auto_tool_reply_generation=True,
                audio_output=True,
                manual_function_calls=False,
                eager_tool_outputs=True,
            )
        )
        self._model = model
        self._language = language
        self._voice = voice
        self._greeting = greeting
        self._api_key = (api_key or os.environ.get("TRELIS_API_KEY", "")).strip()
        self._base_url = base_url.rstrip("/")

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return "trelis"

    def _build_ws_url(self) -> str:
        """Return the WebSocket address for this model's settings."""
        query = {
            "model": self._model,
            "language": self._language,
            "input_sample_rate": INPUT_SAMPLE_RATE,
        }
        return f"{self._base_url.replace('http', 'ws', 1)}/v1/duplex/speech?{urlencode(query)}"

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        return RealtimeSession(self)

    async def aclose(self) -> None:
        """Nothing to release: each session owns its connection."""


class _Generation:
    """One reply as LiveKit sees it: at most one message, plus tool calls."""

    def __init__(self) -> None:
        self.message_id = utils.shortuuid("item_")
        self.text = ""
        self.created_at = time.time()
        self.messages = utils.aio.Chan[llm.MessageGeneration]()
        self.functions = utils.aio.Chan[llm.FunctionCall]()
        self._text_ch: utils.aio.Chan[str] | None = None
        self._audio_ch: utils.aio.Chan[rtc.AudioFrame] | None = None

    def _open_message(self) -> tuple[utils.aio.Chan[str], utils.aio.Chan[rtc.AudioFrame]]:
        if self._text_ch is None or self._audio_ch is None:
            self._text_ch, self._audio_ch = utils.aio.Chan[str](), utils.aio.Chan[rtc.AudioFrame]()
            modalities: asyncio.Future[list[Literal["text", "audio"]]] = (
                asyncio.get_running_loop().create_future()
            )
            modalities.set_result(["audio", "text"])
            self.messages.send_nowait(
                llm.MessageGeneration(
                    message_id=self.message_id,
                    text_stream=self._text_ch,
                    audio_stream=self._audio_ch,
                    modalities=modalities,
                )
            )
        return self._text_ch, self._audio_ch

    def add_text(self, text: str) -> None:
        self._open_message()[0].send_nowait(text)
        self.text += text

    def add_audio(self, pcm: bytes, sample_rate: int) -> None:
        self._open_message()[1].send_nowait(rtc.AudioFrame(pcm, sample_rate, 1, len(pcm) // 2))

    def close(self) -> None:
        for channel in (self._text_ch, self._audio_ch, self.messages, self.functions):
            if channel is not None:
                channel.close()


class RealtimeSession(llm.RealtimeSession[Any]):
    """One call. It starts once LiveKit has handed over the instructions, conversation and tools."""

    def __init__(self, realtime_model: RealtimeModel) -> None:
        super().__init__(realtime_model)
        self._model = realtime_model
        self._instructions = ""
        self._chat_ctx = llm.ChatContext.empty()
        self._tools = llm.ToolContext.empty()
        self._configured = asyncio.Event()

        self._resampler: rtc.AudioResampler | None = None
        self._resampler_rate = INPUT_SAMPLE_RATE
        self._early_audio = bytearray()
        self._outgoing: asyncio.Queue[bytes | dict[str, Any]] = asyncio.Queue()
        self._started = False
        self._closing = False
        self._connected_seconds: float | None = None  # As billed, once the server confirms the end.

        self._caller_speaking = False
        self._caller_text: list[str] = []  # Pieces of the caller's turn, until the server ends it.
        self._caller_item_id = ""
        self._generation: _Generation | None = None
        self._gap_timer: asyncio.TimerHandle | None = None
        # The reply the server is sending now. LiveKit may see it as more than one generation.
        self._replying = False
        self._audible = False
        self._skip_replies = (
            0  # The server cannot cancel a reply, so an interrupted one is dropped here.
        )
        self._open_calls: set[str] = set()
        self._held_text: list[str] = []
        self._requests: list[asyncio.Future[llm.GenerationCreatedEvent]] = []

        self._main_task = asyncio.create_task(self._run(), name="trelis.RealtimeSession")

    # What LiveKit asks for.

    @property
    def chat_ctx(self) -> llm.ChatContext:
        return self._chat_ctx.copy()

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools.copy()

    async def update_instructions(self, instructions: str) -> None:
        if self._configured.is_set():
            logger.warning("instructions cannot change during a call; ignoring update")
            return
        self._instructions = instructions

    async def update_tools(self, tools: list[llm.Tool]) -> None:
        """Set the tools. LiveKit does this last when it opens a session, so the call starts here."""
        if self._configured.is_set():
            logger.warning("tools cannot change during a call; ignoring update")
            return
        self._tools = llm.ToolContext(tools)
        self._configured.set()

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        """Send new tool results now, and keep new messages for the next ``generate_reply``."""
        if self._configured.is_set():
            known = {item.id for item in self._chat_ctx.items}
            for item in chat_ctx.items:
                if item.id in known:
                    continue
                if item.type == "function_call_output" and item.call_id in self._open_calls:
                    self._open_calls.discard(item.call_id)
                    self._send(
                        {"type": "tool.result", "call_id": item.call_id, "content": item.output}
                    )
                elif item.type == "message" and item.role != "assistant" and item.text_content:
                    self._held_text.append(item.text_content)
        self._chat_ctx = chat_ctx.copy()

    def update_options(self, *, tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN) -> None:
        if is_given(tool_choice) and tool_choice not in (None, "auto"):
            logger.warning("tool_choice is not supported; ignoring option")

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if self._closing:
            return
        for resampled in self._resample(frame):
            audio = bytes(resampled.data.cast("b"))
            if self._started:
                self._send(audio)
            elif not self._opening():
                # Keep a caller's first words. With a greeting they would only interrupt it.
                self._early_audio += audio
                del self._early_audio[:-MAX_EARLY_AUDIO_BYTES]

    def push_video(self, frame: rtc.VideoFrame) -> None:
        pass

    def commit_audio(self) -> None:
        pass

    def clear_audio(self) -> None:
        pass

    def truncate(
        self,
        *,
        message_id: str,
        modalities: list[Literal["text", "audio"]],
        audio_end_ms: int,
        audio_transcript: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """Nothing to do: the server remembers only the words it sent before an interruption."""

    def generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> asyncio.Future[llm.GenerationCreatedEvent]:
        """Ask the agent to speak, answering any message added since it last did."""
        parts, self._held_text = self._held_text, []
        if is_given(instructions) or not parts:
            note = instructions if is_given(instructions) else "Continue the conversation."
            parts.append(
                f"[Note from the application, not the caller. Act on it without mentioning it: {note}]"
            )
        # If a skipped reply was never heard, the server ends it without saying so.
        self._skip_replies = min(self._skip_replies, int(self._audible))

        loop = asyncio.get_running_loop()
        request: asyncio.Future[llm.GenerationCreatedEvent] = loop.create_future()
        self._requests.append(request)

        def _time_out() -> None:
            if request in self._requests:
                self._requests.remove(request)
                request.set_exception(llm.RealtimeError("generate_reply timed out."))

        timer = loop.call_later(REPLY_TIMEOUT_S if self._started else OPEN_TIMEOUT_S, _time_out)

        def _done(_: asyncio.Future[llm.GenerationCreatedEvent]) -> None:
            timer.cancel()
            if request in self._requests:  # Cancelled by the caller of this method.
                self._requests.remove(request)
                self._skip_replies = int(self._audible) + 1

        request.add_done_callback(_done)
        self._send({"type": "user.text", "delta": "\n".join(parts)})
        return request

    def interrupt(self) -> None:
        if self._replying:
            self._skip_replies = 1
            self._close_generation(cancelled=True)

    async def aclose(self) -> None:
        """End the call and wait for the server to confirm it."""
        if self._closing:
            return
        self._closing = True
        if self._started:
            self._send({"type": "end"})
            await asyncio.wait({self._main_task}, timeout=END_TIMEOUT_S)
        await utils.aio.cancel_and_wait(self._main_task)
        self._close_generation()
        self._fail_requests("The session was closed.")

    def _resample(self, frame: rtc.AudioFrame) -> list[rtc.AudioFrame]:
        if frame.sample_rate != self._resampler_rate:
            self._resampler_rate = frame.sample_rate
            self._resampler = None
            if frame.sample_rate != INPUT_SAMPLE_RATE:
                self._resampler = rtc.AudioResampler(
                    frame.sample_rate, INPUT_SAMPLE_RATE, num_channels=1
                )
        return self._resampler.push(frame) if self._resampler else [frame]

    def _send(self, message: bytes | dict[str, Any]) -> None:
        self._outgoing.put_nowait(message)

    # The connection.

    async def _run(self) -> None:
        await self._configured.wait()
        try:
            websocket = await self._open_call(self._call_config())
            connected_at = time.time()
            try:
                self._started = True
                if self._early_audio:
                    await websocket.send(bytes(self._early_audio))
                sender = asyncio.create_task(self._send_loop(websocket))
                try:
                    await self._receive_loop(websocket)
                finally:
                    await utils.aio.cancel_and_wait(sender)
            finally:
                seconds = self._connected_seconds
                self._emit_metrics(
                    request_id="session_close",
                    session_duration=time.time() - connected_at if seconds is None else seconds,
                )
                await websocket.close()
        except Exception as exc:
            if self._closing:
                return
            self._closing = True
            self._close_generation()
            self._fail_requests(str(exc))
            self._emit_error(exc, recoverable=False)

    def _opening(self) -> str | None:
        """Return the greeting, unless this call carries on an earlier conversation."""
        spoken = any(
            item.type == "message" and item.role in _SPEAKERS for item in self._chat_ctx.items
        )
        return None if spoken else self._model._greeting

    def _call_config(self) -> dict[str, Any]:
        history = []
        for item in self._chat_ctx.items:
            if item.type == "message" and item.text_content:
                history.append(f"{_SPEAKERS.get(item.role, 'Note')}: {item.text_content}")
            elif item.type == "function_call":
                history.append(f"Agent used the tool {item.name} with {item.arguments}")
            elif item.type == "function_call_output":
                history.append(f"The tool {item.name} returned: {item.output}")
        start = {
            "type": "session.start",
            "system_prompt": _build_prompt(self._instructions, history),
            "tools": self._tools.parse_function_tools("openai", strict=False),
            "voice_preset": self._model._voice,
            "greeting": self._opening(),
            # Keep playback_hold off: LiveKit interruptions discard buffered audio rather than pausing
            # and resuming it, and the server already pauses sending new chunks on speech.start.
        }
        return {key: value for key, value in start.items() if value}

    async def _open_call(self, start: dict[str, Any]) -> ClientConnection:
        if not self._model._api_key:
            raise TrelisVoiceAgentError("Missing API key. Pass api_key=... or set TRELIS_API_KEY.")
        for delay in (*RETRY_DELAYS_S, None):
            try:
                return await self._try_open_call(start)
            except (TrelisVoiceAgentError, InvalidStatus, OSError, asyncio.TimeoutError) as exc:
                error: Exception = exc
                if isinstance(exc, InvalidStatus):
                    retryable = exc.response.status_code >= 500
                    if not retryable:
                        error = TrelisVoiceAgentError(
                            f"The server refused the call (HTTP {exc.response.status_code}). Check that the API "
                            "key is valid and that the account has credit."
                        )
                else:
                    retryable = getattr(exc, "retryable", True)
                if delay is None or not retryable:
                    raise error from None
                logger.warning("failed to start call; retrying", exc_info=exc)
                await asyncio.sleep(delay)
        raise AssertionError("unreachable")

    async def _try_open_call(self, start: dict[str, Any]) -> ClientConnection:
        websocket = await connect(
            self._model._build_ws_url(),
            additional_headers={"Authorization": f"Bearer {self._model._api_key}"},
            open_timeout=OPEN_TIMEOUT_S,
            ping_interval=None,
            ping_timeout=None,
            max_size=None,
        )
        try:
            while True:
                event = json.loads(await asyncio.wait_for(websocket.recv(), START_TIMEOUT_S))
                if event["type"] == "ready":
                    await websocket.send(json.dumps(start))
                elif event["type"] == "session.started":
                    return websocket
                elif event["type"] == "error":
                    raise _error(event)
        except ConnectionClosed as exc:
            raise TrelisVoiceAgentError(
                "The server closed the connection.", retryable=True
            ) from exc
        except BaseException:
            await websocket.close()
            raise

    async def _send_loop(self, websocket: ClientConnection) -> None:
        with contextlib.suppress(ConnectionClosed):  # The receiving side reports it.
            while True:
                try:
                    message = await asyncio.wait_for(self._outgoing.get(), PING_AFTER_S)
                except asyncio.TimeoutError:
                    message = {"type": "ping"}
                await websocket.send(message if isinstance(message, bytes) else json.dumps(message))

    async def _receive_loop(self, websocket: ClientConnection) -> None:
        loop = asyncio.get_running_loop()
        liveness_timeout = LIVENESS_TIMEOUT_S
        ping_interval = liveness_timeout / 3
        last_received = loop.time()
        recv_task: asyncio.Task[str | bytes] = asyncio.create_task(websocket.recv())
        probe: asyncio.Task[None] | None = None

        async def _probe() -> None:
            # Sending can block too, when the peer has stopped reading and the write buffer is full.
            await (await websocket.ping())

        try:
            while True:
                deadline = last_received + (liveness_timeout if probe else ping_interval)
                tasks: list[asyncio.Task[Any]] = [recv_task]
                if probe is not None:
                    tasks.append(probe)
                done, _ = await asyncio.wait(
                    tasks,
                    timeout=max(0.0, deadline - loop.time()),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if recv_task in done:
                    try:
                        message = recv_task.result()
                    except ConnectionClosed:
                        break
                    last_received = loop.time()
                    if probe is not None:
                        probe.cancel()
                        await asyncio.gather(probe, return_exceptions=True)
                        probe = None
                    event = json.loads(message)
                    if event["type"] == "done":
                        self._connected_seconds = event.get("connected_seconds")
                        break
                    self._handle_event(event)
                    recv_task = asyncio.create_task(websocket.recv())
                    continue

                if probe is not None and probe in done:
                    try:
                        probe.result()
                    except ConnectionClosed:
                        break
                    last_received = loop.time()
                    probe = None
                    continue

                if loop.time() - last_received >= liveness_timeout:
                    raise TrelisVoiceAgentError(
                        f"No messages received from the voice agent for {liveness_timeout:g} seconds."
                    )
                probe = asyncio.create_task(_probe())
        finally:
            pending = [task for task in (recv_task, probe) if task is not None]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        if not self._closing:
            raise TrelisVoiceAgentError("The server ended the call.")

    # What the server says.

    def _handle_event(self, event: dict[str, Any]) -> None:
        kind = event["type"]
        if kind == "agent.audio.delta":
            self._audible = True
            if generation := self._current_generation():
                generation.add_audio(base64.b64decode(event["audio"]), event["sample_rate"])
        elif kind == "agent.text.delta":
            if generation := self._current_generation():
                generation.add_text(event["delta"])
        elif kind == "agent.speech.pause":
            self._skip_replies = max(0, self._skip_replies - 1)
            self._end_reply(cancelled=event.get("reason") == "barge_in")
            # Text sent by generate_reply also ends the current reply with a barge-in.
            if event.get("reason") == "barge_in" and not self._requests:
                self._caller_started()
        elif kind == "user.text.delta":
            self._on_caller_text(event["delta"])
        elif kind == "user.speech.pause":
            self._on_caller_turn_end()
        elif kind == "agent.tool_call":
            self._on_tool_call(event)
        elif kind == "error":
            error = _error(event)
            if error.code not in (
                "invalid_audio",
                "invalid_json",
                "invalid_payload",
                "unknown_type",
            ):
                raise error
            self._emit_error(error, recoverable=True)

    def _on_caller_text(self, delta: str) -> None:
        """Collect one piece of the caller's turn.

        A turn usually arrives whole. If the caller asks for a moment, the server sends what they have
        said so far and the rest later, without surrounding spaces, and ends the turn only then.
        """
        if not self._caller_text:
            self._caller_item_id = utils.shortuuid("item_")
            self._drop_unheard_reply()
            self._caller_started()
        self._caller_text.append(delta.strip())
        self._emit_transcript(is_final=False)

    def _on_caller_turn_end(self) -> None:
        if not self._caller_text:
            return
        self._drop_unheard_reply()
        self._caller_started()
        self._caller_stopped()
        self._skip_replies = 0
        self._chat_ctx.add_message(
            role="user", content=" ".join(self._caller_text), id=self._caller_item_id
        )
        self._emit_transcript(is_final=True)
        self._caller_text = []

    def _drop_unheard_reply(self) -> None:
        # The server drops a reply the caller has not heard without a pause event, so it may be open.
        self._end_reply(cancelled=True)
        self._fail_requests("The caller spoke first.")

    def _emit_transcript(self, *, is_final: bool) -> None:
        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=self._caller_item_id,
                transcript=" ".join(self._caller_text),
                is_final=is_final,
            ),
        )

    def _on_tool_call(self, event: dict[str, Any]) -> None:
        call_id = event["call_id"]
        generation = self._current_generation()
        if generation is None:
            self._send({"type": "tool.cancel", "call_ids": [call_id]})
            return
        self._open_calls.add(call_id)
        call = llm.FunctionCall(
            call_id=call_id, name=event["name"], arguments=json.dumps(event.get("arguments") or {})
        )
        self._chat_ctx.items.append(call)
        generation.functions.send_nowait(call)
        self._start_gap_timer()

    def _caller_started(self) -> None:
        if not self._caller_speaking:
            self._caller_speaking = True
            self.emit("input_speech_started", llm.InputSpeechStartedEvent())

    def _caller_stopped(self) -> None:
        if self._caller_speaking:
            self._caller_speaking = False
            self.emit(
                "input_speech_stopped",
                llm.InputSpeechStoppedEvent(user_transcription_enabled=False),
            )

    def _current_generation(self) -> _Generation | None:
        """Return the open generation, opening one if needed, or None while a reply is being dropped."""
        if self._skip_replies:
            return None
        self._replying = True
        if self._generation is None:
            self._caller_stopped()
            self._generation = _Generation()
            request = self._requests.pop(0) if self._requests else None
            event = llm.GenerationCreatedEvent(
                message_stream=self._generation.messages,
                function_stream=self._generation.functions,
                user_initiated=request is not None,
                response_id=self._generation.message_id,
            )
            self.emit("generation_created", event)
            if request and not request.done():
                request.set_result(event)
        elif self._gap_timer:
            self._gap_timer.cancel()
            self._gap_timer = None
            if self._open_calls:
                self._start_gap_timer()
        return self._generation

    def _start_gap_timer(self) -> None:
        """Close the generation if a tool leaves the agent silent.

        LiveKit performs a handoff, and sends a result that comes after the agent's last word, only once
        the generation has closed. The rest of the reply then opens another one.
        """
        if self._gap_timer:  # A second call straight after the first.
            self._gap_timer.cancel()
        self._gap_timer = asyncio.get_running_loop().call_later(TOOL_GAP_S, self._close_generation)

    def _close_generation(self, *, cancelled: bool = False) -> None:
        if self._gap_timer:
            self._gap_timer.cancel()
            self._gap_timer = None
        generation, self._generation = self._generation, None
        if generation:
            generation.close()
            if generation.text.strip():
                self._chat_ctx.add_message(
                    role="assistant", content=generation.text.strip(), id=generation.message_id
                )
            self._emit_metrics(
                request_id=generation.message_id,
                timestamp=generation.created_at,
                duration=time.time() - generation.created_at,
                cancelled=cancelled,
            )

    def _emit_metrics(self, *, request_id: str, **fields: Any) -> None:
        """Report one reply, or the connected time the call is billed by.

        There are no token counts. ``ttft`` stays unset: the server prepares a reply before it ends the
        caller's turn, so timing it from that event would hide most of the wait.
        """
        self.emit(
            "metrics_collected",
            RealtimeModelMetrics(
                label=self._model.label,
                request_id=request_id,
                timestamp=fields.pop("timestamp", time.time()),
                input_token_details=RealtimeModelMetrics.InputTokenDetails(),
                output_token_details=RealtimeModelMetrics.OutputTokenDetails(),
                metadata=Metadata(
                    model_name=self._model.model, model_provider=self._model.provider
                ),
                **fields,
            ),
        )

    def _end_reply(self, *, cancelled: bool = False) -> None:
        self._close_generation(cancelled=cancelled)
        self._replying = self._audible = False

    def _fail_requests(self, reason: str) -> None:
        requests, self._requests = self._requests, []
        for request in requests:
            if not request.done():
                request.set_exception(llm.RealtimeError(reason))
                request.exception()  # LiveKit may have stopped waiting for it.

    def _emit_error(self, error: Exception, *, recoverable: bool) -> None:
        self.emit(
            "error",
            llm.RealtimeModelError(
                timestamp=time.time(), label=self._model.label, error=error, recoverable=recoverable
            ),
        )


_SPEAKERS = {"user": "Caller", "assistant": "Agent"}


def _error(event: dict[str, Any]) -> TrelisVoiceAgentError:
    code = str(event.get("code") or "")
    message = str(event.get("detail") or code or "Unknown error.")
    return TrelisVoiceAgentError(message, code=code, retryable=code == "backend_unavailable")
