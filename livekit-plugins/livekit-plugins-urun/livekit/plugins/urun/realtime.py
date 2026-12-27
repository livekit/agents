# Copyright 2026 Urun Platform, Inc.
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

"""uRun RealtimeModel for LiveKit Agents.

Implements uRun's deployed realtime voice wire on LiveKit's public
``llm.RealtimeModel`` / ``llm.RealtimeSession`` interfaces, ready for
``AgentSession(llm=RealtimeModel())`` — one WebSocket session carries the
whole turn: the client appends audio continuously, the server detects
speech, commits the turn and streams the spoken reply back.

WebSocket protocol:

- ``wss://<base>/v1/realtime?model=voice-agent``, bearer auth at upgrade
  time — the session's model is bound on the connect URL, so no
  ``session.update`` names a model;
- ``session.update`` carrying the agent's ``instructions``, its function
  ``tools``, ``tool_choice`` and ``output_modalities: ["audio"]`` (the
  agent's replies are spoken), sent when the agent configures the session
  and again first thing on every reconnect. The server merges each update
  into the session, so once configured every update carries all three
  fields, ``null`` instructions and an empty tool list included. A session
  never configured sends none and keeps the endpoint's default behavior;
- continuous ``input_audio_buffer.append`` of 24 kHz mono PCM16, silence
  included — the server runs its own VAD and never asks the client to
  commit or clear;
- server-driven turns: ``input_audio_buffer.committed`` and
  ``input_audio_buffer.speech_stopped`` arrive around the reply, together
  with ``conversation.item.done`` for the caller's turn, which carries the
  server's transcript of it; the reply's events include
  ``response.created`` … ``response.output_audio.delta``,
  ``response.output_audio_transcript.delta`` (the reply's text, streamed as
  it is spoken), ``response.output_audio_transcript.done``,
  ``response.done``. The server also streams the same text as
  ``response.output_text.delta``; the adapter reads only the audio
  transcript, so the reply's text is not doubled;
- function calls: a response ends with a ``function_call`` output item;
  the client answers with ``conversation.item.create`` carrying a
  ``function_call_output``, and the server speaks the result in its own
  next response (no ``response.create``).

LiveKit adapter capabilities:

- **Server turn detection** (``turn_detection=True``): the server commits
  turns and starts replies on its own.
- **Direct audio output** (``audio_output=True``): reply audio streams
  back as ``response.output_audio.delta`` — no TTS leg.
- **User transcription** (``user_transcription=True``): the server's
  transcript of each caller turn reaches the session as a final user
  transcript and joins the chat history.
- **Server-side interruption**: speaking over a reply makes the server
  send ``input_audio_buffer.speech_started`` and cancel the reply
  (``response.done`` with status ``cancelled``); LiveKit stops the local
  playout on that event. The server keeps only the heard part of the reply
  in its own history, so ``interrupt()`` and ``truncate()`` send nothing
  and ``message_truncation=False``.
- **Function calling**: server function calls reach LiveKit's tool
  runner and their outputs go back to the server, which continues the
  turn itself (``auto_tool_reply_generation=True``).
- **Instructions and tools sync**: ``update_instructions`` and
  ``update_tools`` send a ``session.update``; ``update_chat_ctx`` sends
  the outputs of the server's open function calls and new user text
  messages, which the server answers as typed turns. The server owns the
  rest of the conversation: the history an agent starts with stays local.
- **Reply instructions**: the server starts its own replies, so
  ``generate_reply(instructions=...)`` fails with ``RealtimeError``.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import time
from dataclasses import dataclass, replace
from typing import Literal
from urllib.parse import quote_plus, urlparse, urlunparse

import aiohttp

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    llm,
    utils,
)
from livekit.agents.llm.realtime import (
    GenerationCreatedEvent,
    InputSpeechStartedEvent,
    InputSpeechStoppedEvent,
    InputTranscriptionCompleted,
    MessageGeneration,
    RealtimeCapabilities,
    RealtimeModelError,
)
from livekit.agents.metrics import RealtimeModelMetrics
from livekit.agents.metrics.base import Metadata
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils.aio import Chan, ChanClosed

from .log import logger
from .models import DEFAULT_BASE_URL, RealtimeModels
from .stt import _error_body

__all__ = ["RealtimeModel", "RealtimeSession"]

SAMPLE_RATE = 24000
"""The uRun realtime voice session's audio format: 24 kHz mono PCM16."""

NUM_CHANNELS = 1

DEFAULT_REALTIME_MODEL: RealtimeModels = "voice-agent"
"""Default realtime model id, bound to the session at WebSocket upgrade time."""

_GENERATE_REPLY_TIMEOUT = 10.0
"""Seconds a generate_reply future waits for the server's response.created."""

_STABLE_CONNECTION_S = 5.0
"""A connection lost after listening this long starts the retry budget over."""


def _realtime_url(base_url: str, model: str) -> str:
    """Derive the realtime voice WebSocket URL from an HTTP ``/v1`` root.

    ``https://host/v1`` dials ``wss://host/v1/realtime``, ``http`` dials
    ``ws``, and the model rides the URL fully URL-encoded — the session
    is bound to it at upgrade time.
    """
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"base_url must be an http(s) /v1 API root, got {base_url!r}")
    if not parsed.netloc:
        raise ValueError(f"base_url must be an absolute URL, got {base_url!r}")
    scheme = "wss" if parsed.scheme == "https" else "ws"
    path = parsed.path.rstrip("/") + "/realtime"
    query = f"model={quote_plus(model)}"
    return urlunparse((scheme, parsed.netloc, path, "", query, ""))


_TOOL_CHOICES = ("auto", "none")
"""The ``tool_choice`` values the voice agent honors; it runs its own turns,
so there is no forcing a call, and other choices are not sent."""


def _tool_schemas(tools: list[llm.Tool]) -> list[dict]:
    """The session's function tools in the realtime ``tools`` shape."""
    schemas: list[dict] = []
    for tool in tools:
        if isinstance(tool, llm.FunctionTool):
            schemas.append(llm.utils.build_legacy_openai_schema(tool, internally_tagged=True))
        elif isinstance(tool, llm.RawFunctionTool):
            schema = dict(tool.info.raw_schema)
            schema.pop("meta", None)
            schema["type"] = "function"
            schemas.append(schema)
        else:
            logger.warning(
                "dropping a tool the uRun voice wire cannot carry: only function tools are sent",
                extra={"tool": type(tool).__name__},
            )
    return schemas


@dataclass
class _RealtimeOptions:
    model: str
    api_key: str
    base_url: str
    conn_options: APIConnectOptions


@dataclass
class _MessageGeneration:
    message_id: str
    text_ch: Chan[str]
    audio_ch: Chan[rtc.AudioFrame]
    modalities: asyncio.Future[list[Literal["text", "audio"]]]


@dataclass
class _ResponseGeneration:
    message_ch: Chan[MessageGeneration]
    function_ch: Chan[llm.FunctionCall]
    messages: dict[str, _MessageGeneration]
    _created_timestamp: float
    _first_token_timestamp: float | None = None

    def _close(self) -> None:
        for generation in self.messages.values():
            generation.text_ch.close()
            generation.audio_ch.close()
            if not generation.modalities.done():
                generation.modalities.set_result(["audio", "text"])
        self.function_ch.close()
        self.message_ch.close()


class RealtimeModel(llm.RealtimeModel):
    def __init__(
        self,
        *,
        model: RealtimeModels | str = DEFAULT_REALTIME_MODEL,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        http_session: aiohttp.ClientSession | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """Create a uRun realtime voice model, ready to pass to ``AgentSession(llm=...)``.

        Args:
            model: The uRun voice model, bound to the session at WebSocket upgrade time.
            api_key: A uRun API key. Defaults to the ``URUN_API_KEY`` environment variable.
            base_url: The HTTP API root ending in ``/v1``. The WebSocket URL is derived
                from it.
            http_session: The aiohttp session to connect with. Defaults to the job's
                shared session.
            conn_options: Connection timeout and retry budget for each session.
        """
        super().__init__(
            capabilities=RealtimeCapabilities(
                message_truncation=False,
                turn_detection=True,
                user_transcription=True,
                # the server speaks a function's result itself once it has
                # the output; the client never sends response.create for it
                auto_tool_reply_generation=True,
                audio_output=True,
                manual_function_calls=False,
                mutable_instructions=True,
                mutable_tools=True,
            )
        )
        api_key = api_key or os.environ.get("URUN_API_KEY")
        if not api_key:
            raise ValueError(
                "api_key must be set explicitly or through the URUN_API_KEY environment variable"
            )
        # a malformed base_url fails here rather than on the first session
        _realtime_url(base_url, model)
        self._opts = _RealtimeOptions(
            model=model, api_key=api_key, base_url=base_url, conn_options=conn_options
        )
        self._http_session = http_session

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "urun"

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        # the wire has no way to turn its server-side VAD off
        return RealtimeSession(self)

    async def aclose(self) -> None:
        pass

    def _ensure_http_session(self) -> aiohttp.ClientSession:
        if self._http_session is None:
            self._http_session = utils.http_context.http_session()
        return self._http_session


class RealtimeSession(llm.RealtimeSession):
    """One WebSocket session on uRun's realtime voice wire.

    Events emitted for the ``AgentSession``: ``generation_created`` for
    every server reply, ``input_speech_started`` / ``input_speech_stopped``
    when the server reports them,
    ``input_audio_transcription_completed`` for each caller turn,
    ``metrics_collected`` per reply, and ``error`` when the wire fails.

    The server may queue a new session before it starts listening;
    ``wait_until_ready()`` returns once it listens.
    """

    def __init__(
        self, realtime_model: RealtimeModel, *, turn_detection_disabled: bool = False
    ) -> None:
        super().__init__(realtime_model)
        self._realtime_model: RealtimeModel = realtime_model
        self._opts = replace(realtime_model._opts)
        # the server owns the conversation; the local chat context only
        # remembers what the session synced into us
        self._chat_ctx = llm.ChatContext()
        self._tools = llm.ToolContext.empty()
        self._tool_choice: llm.ToolChoice | None = None
        self._instructions: str | None = None
        # set once a session.update went out: from then on every update
        # carries every field, since the server merges updates and an
        # omitted field keeps its old value
        self._configured = False
        # call ids of server function calls whose output has not been sent
        self._open_calls: set[str] = set()
        # ids of the caller turns the server transcribed: the session puts
        # them in the chat context, and they are not typed turns to send back
        self._server_user_items: set[str] = set()
        # a reconnect replays the session configuration before anything else
        self._connections = 0
        # set once the server listens on the current connection
        self._ready = asyncio.Event()
        self._ready_at = 0.0  # loop time it started listening; valid while _ready is set

        self._msg_ch: Chan[dict] = Chan()
        # the event the send task pulled off the channel but has not sent yet —
        # parked while the write is in flight so a dying socket (or a cancelled
        # send task) cannot drop an event the channel no longer holds
        self._pending_send: dict | None = None
        self._input_resampler: rtc.AudioResampler | None = None
        # 20 ms appends, the server's own ingest frame, silence included: the
        # server's VAD owns the turn, and a caller's onset reaches it without
        # waiting for a larger buffer to fill
        self._bstream = utils.audio.AudioByteStream(
            SAMPLE_RATE, NUM_CHANNELS, samples_per_channel=SAMPLE_RATE // 50
        )

        self._closing = False
        self._current_generation: _ResponseGeneration | None = None
        # Item ids whose spoken transcript already streamed as interim deltas:
        # their `.done` carries the whole text and must not repeat it.
        self._transcript_delta_items: set[str] = set()
        self._generate_reply_futures: dict[str, asyncio.Future[GenerationCreatedEvent]] = {}

        self._main_atask = asyncio.create_task(
            self._main_task(), name="urun_realtime_session_main_task"
        )

    # -- properties ---------------------------------------------------------

    @property
    def chat_ctx(self) -> llm.ChatContext:
        return self._chat_ctx

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools

    async def wait_until_ready(self) -> None:
        """Return once the server has started this session and applied its
        configuration: its ``session.updated``, or its ``session.created``
        when there was nothing to configure. The server may queue a new
        session first; it buffers the audio sent while queued, up to a
        bounded backlog, and replays it once the session starts. A reconnect
        waits again."""
        await self._ready.wait()

    # -- context sync --------------------------------------------------------

    async def _update_session(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        chat_ctx: NotGivenOr[llm.ChatContext] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> None:
        # the agent's start configures instructions and tools together: one
        # session.update carries both
        if utils.is_given(instructions):
            self._instructions = instructions
        if utils.is_given(tools):
            self._tools = llm.ToolContext(tools)
        if utils.is_given(chat_ctx):
            # the history the agent starts with stays local: the server
            # session starts its own conversation, and a user message sent
            # to it is a new turn it answers
            self._chat_ctx = chat_ctx.copy()
        self._send_session_update()

    async def update_instructions(self, instructions: str) -> None:
        self._instructions = instructions
        self._send_session_update()

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        # the server keeps its own conversation; it takes from the client the
        # outputs of the function calls it made and new user text messages,
        # each a typed turn it answers like speech
        known = {item.id for item in self._chat_ctx.items} | self._server_user_items
        for item in chat_ctx.items:
            if item.type == "function_call_output" and item.call_id in self._open_calls:
                self._open_calls.discard(item.call_id)
                self.send_event(
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "function_call_output",
                            "call_id": item.call_id,
                            "output": item.output,
                        },
                    }
                )
            elif (
                item.type == "message"
                and item.role == "user"
                and item.id not in known
                and (text := item.text_content)
            ):
                self.send_event(
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": text}],
                        },
                    }
                )
        self._chat_ctx = chat_ctx.copy()

    async def update_tools(self, tools: list[llm.Tool]) -> None:
        self._tools = llm.ToolContext(tools)
        self._send_session_update()

    def update_options(self, *, tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN) -> None:
        if utils.is_given(tool_choice) and tool_choice != self._tool_choice:
            self._tool_choice = tool_choice
            self._send_session_update()

    def _session_update_event(self) -> dict | None:
        """The session's configuration as one ``session.update``, or ``None``
        while the session was never configured and there is nothing to
        configure (the endpoint's defaults hold).

        The server merges each update into the session, so a configured
        session sends every field: ``null`` instructions and an empty tool
        list reset what an earlier update set."""
        tools = _tool_schemas(self._tools.flatten())
        if not self._configured and not self._instructions and not tools:
            return None
        session: dict = {
            "type": "realtime",
            "instructions": self._instructions or None,
            "tools": tools,
        }
        tool_choice = "auto" if self._tool_choice is None else self._tool_choice
        if isinstance(tool_choice, str) and tool_choice in _TOOL_CHOICES:
            session["tool_choice"] = tool_choice
        session["output_modalities"] = ["audio"]
        return {"type": "session.update", "session": session}

    def _send_session_update(self) -> None:
        event = self._session_update_event()
        if event is not None:
            self._configured = True
            self.send_event(event)

    # -- audio in -----------------------------------------------------------

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        for resampled in self._resample_audio(frame):
            for nf in self._bstream.write(resampled.data.tobytes()):
                self.send_event(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(nf.data).decode("utf-8"),
                    }
                )

    def _resample_audio(self, frame: rtc.AudioFrame) -> list[rtc.AudioFrame]:
        # the resampler keeps the channel count, so a stereo input is mixed
        # down first
        frame = utils.audio.downmix_to_mono(frame)
        if self._input_resampler:
            if frame.sample_rate != self._input_resampler._input_rate:
                self._input_resampler = None

        if self._input_resampler is None and frame.sample_rate != SAMPLE_RATE:
            self._input_resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate,
                output_rate=SAMPLE_RATE,
                num_channels=NUM_CHANNELS,
            )

        if self._input_resampler:
            return list(self._input_resampler.push(frame))
        return [frame]

    def push_video(self, frame: rtc.VideoFrame) -> None:
        logger.debug("push_video is ignored: the uRun voice wire carries audio only")

    def commit_audio(self) -> None:
        # server VAD commits the turn; the client never does
        logger.debug("commit_audio is a no-op: the uRun voice wire is server-VAD")

    def clear_audio(self) -> None:
        self._bstream.clear()

    # -- generation control --------------------------------------------------

    def generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> asyncio.Future[GenerationCreatedEvent]:
        if utils.is_given(instructions) and instructions:
            # the server starts its replies on its own and takes no
            # per-reply configuration; dropping the instructions would
            # answer something other than what was asked
            refused: asyncio.Future[GenerationCreatedEvent] = asyncio.Future()
            refused.set_exception(
                llm.RealtimeError(
                    "uRun realtime voice takes no per-reply instructions; "
                    "set the agent's instructions instead"
                )
            )
            return refused
        event_id = utils.shortuuid("response_create_")
        fut: asyncio.Future[GenerationCreatedEvent] = asyncio.Future()
        self._generate_reply_futures[event_id] = fut
        self.send_event({"type": "response.create", "event_id": event_id})

        def _on_timeout() -> None:
            if self._generate_reply_futures.pop(event_id, None) is fut and not fut.done():
                fut.set_exception(llm.RealtimeError("generate_reply timed out."))

        handle = asyncio.get_event_loop().call_later(_GENERATE_REPLY_TIMEOUT, _on_timeout)

        def _on_done(_: asyncio.Future) -> None:
            handle.cancel()
            self._generate_reply_futures.pop(event_id, None)

        fut.add_done_callback(_on_done)
        return fut

    def interrupt(self) -> None:
        # the server cancels its own reply on the caller's speech onset
        logger.debug("interrupt is a no-op: the server cancels the reply itself")

    def truncate(
        self,
        *,
        message_id: str,
        modalities: list[Literal["text", "audio"]],
        audio_end_ms: int,
        audio_transcript: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        logger.debug("truncate is a no-op: the server truncates the reply to what was heard")

    # -- lifecycle -----------------------------------------------------------

    def send_event(self, event: dict) -> None:
        with contextlib.suppress(ChanClosed):
            self._msg_ch.send_nowait(event)

    async def aclose(self) -> None:
        self._closing = True
        self._close_current_generation("session closed")
        self._msg_ch.close()
        # the queued events drain first, within the same bound as the close
        # handshake: a peer that stops reading without closing would hold a
        # send forever, and the shutdown with it
        timeout = self._opts.conn_options.timeout
        done, _ = await asyncio.wait({self._main_atask}, timeout=timeout)
        if not done:
            unsent = self._msg_ch.qsize() + (self._pending_send is not None)
            await utils.aio.cancel_and_wait(self._main_atask)
            self._discard_pending()
            raise APIConnectionError(
                f"uRun realtime voice stopped taking events; closed with {unsent} "
                f"queued events unsent after {timeout}s"
            )
        await self._main_atask

    def _close_current_generation(self, reason: str | None = None) -> None:
        if self._current_generation is None:
            return
        self._current_generation._close()
        self._current_generation = None
        self._transcript_delta_items.clear()
        if reason == "session closed":
            logger.debug("discarded the reply in progress", extra={"reason": reason})
        elif reason:
            logger.warning(
                "discarded the reply in progress; it is cut short", extra={"reason": reason}
            )

    # -- connection ----------------------------------------------------------

    @utils.log_exceptions(logger=logger)
    async def _main_task(self) -> None:
        num_retries = 0
        max_retries = self._opts.conn_options.max_retry
        loop = asyncio.get_running_loop()

        def work_pending() -> bool:
            # aclose() closes the channel while buffered events may still be
            # queued; keep the loop alive until the queue is drained (or the
            # retry budget dies loudly instead of silently dropping them)
            return (
                not self._msg_ch.closed
                or not self._msg_ch.empty()
                or self._pending_send is not None
            )

        while work_pending():
            try:
                self._ready.clear()  # each connection is a new server session
                ws_conn = await self._create_ws_conn()
                await self._run_ws(ws_conn)
            except APIError as e:
                # renew the budget only for a connection that served for a while.
                # Sends prove nothing: a server that accepts and closes still
                # takes the caller's live audio, and would be retried forever
                if self._ready.is_set() and loop.time() - self._ready_at >= _STABLE_CONNECTION_S:
                    num_retries = 0
                if max_retries == 0 or not e.retryable:
                    self._emit_error(e, recoverable=False)
                    raise
                elif num_retries == max_retries:
                    self._emit_error(e, recoverable=False)
                    raise APIConnectionError(
                        f"uRun realtime voice connection failed after {num_retries} attempts"
                    ) from e
                else:
                    self._emit_error(e, recoverable=True)
                    retry_interval = self._opts.conn_options._interval_for_retry(num_retries)
                    logger.warning(
                        "failed to connect to uRun realtime voice; retrying",
                        exc_info=e,
                        extra={
                            "attempt": num_retries,
                            "max_retries": max_retries,
                            "retry_interval_s": retry_interval,
                        },
                    )
                    await asyncio.sleep(retry_interval)
                num_retries += 1
            except Exception as e:
                self._emit_error(e, recoverable=False)
                raise
        # the send channel is closed (aclose): drain cleanly
        self._discard_pending()

    def _discard_pending(self) -> None:
        self._close_current_generation("session closed")
        for fut in self._generate_reply_futures.values():
            if not fut.done():
                fut.set_exception(llm.RealtimeError("realtime session closed"))
        self._generate_reply_futures.clear()

    async def _create_ws_conn(self) -> aiohttp.ClientWebSocketResponse:
        url = _realtime_url(self._opts.base_url, self._opts.model)
        headers = {
            "User-Agent": "LiveKit Agents",
            "Authorization": f"Bearer {self._opts.api_key}",
        }
        t0 = time.perf_counter()
        try:
            ws = await asyncio.wait_for(
                self._realtime_model._ensure_http_session().ws_connect(url=url, headers=headers),
                self._opts.conn_options.timeout,
            )
        except aiohttp.WSServerHandshakeError as e:
            raise APIStatusError(
                f"uRun realtime voice upgrade refused (model {self._opts.model!r})",
                status_code=e.status,
                body=e.message,
            ) from e
        except aiohttp.ClientError as e:
            raise APIConnectionError("uRun realtime voice client connection error") from e
        except asyncio.TimeoutError as e:
            raise APIConnectionError("uRun realtime voice connection timed out") from e
        self._report_connection_acquired(time.perf_counter() - t0)
        return ws

    async def _send_ws_event(self, ws_conn: aiohttp.ClientWebSocketResponse, event: dict) -> None:
        """Send one client event, classifying a connection reset on the way out
        like the receive-side drop, so the retry budget applies instead of a
        fatal generic exit."""
        try:
            await ws_conn.send_str(json.dumps(event))
        except (aiohttp.ClientConnectionError, ConnectionError) as e:
            raise APIConnectionError("uRun realtime voice connection closed while sending") from e

    async def _run_ws(self, ws_conn: aiohttp.ClientWebSocketResponse) -> None:
        closing = False

        @utils.log_exceptions(logger=logger)
        async def _send_task() -> None:
            nonlocal closing

            async def _send_one(event: dict) -> None:
                # park the event before sending and clear it only after the
                # send succeeded: a send that dies (or is cancelled mid-write)
                # leaves the event parked, and the next connection replays it
                self._pending_send = event
                await self._send_ws_event(ws_conn, event)
                self._pending_send = None

            if self._connections > 0:
                # a reconnect opens a fresh server session: configure it
                # before anything else reaches it. Sent unparked — the parked
                # event below still needs its own replay.
                if (update := self._session_update_event()) is not None:
                    await self._send_ws_event(ws_conn, update)
                # calls made on the lost session cannot be answered on this one
                self._open_calls.clear()
            self._connections += 1
            if self._pending_send is not None:
                # a previous connection died with an event mid-send
                await _send_one(self._pending_send)
            async for event in self._msg_ch:
                await _send_one(event)
            # the queue is drained; the finally block below owns the close, so
            # the handshake is never cancelled mid-flight — cancelling it
            # aborts the socket and can discard frames the peer has not read
            closing = True

        @utils.log_exceptions(logger=logger)
        async def _recv_task() -> None:
            while True:
                msg = await ws_conn.receive()
                if msg.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    if closing:  # closing is expected, see _send_task
                        return
                    raise APIConnectionError("uRun realtime voice connection closed unexpectedly")
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                if self._closing:
                    # draining after aclose; the generation is already discarded
                    continue
                try:
                    event = json.loads(msg.data)
                except json.JSONDecodeError:
                    # a malformed frame is dropped, never the session; the raw
                    # payload is not logged
                    logger.warning("dropping a malformed uRun realtime voice frame")
                    continue
                if not isinstance(event, dict):
                    logger.warning("dropping a non-object uRun realtime voice frame")
                    continue
                try:
                    self._handle_event(event)
                except Exception:
                    logger.exception(
                        "failed to handle uRun realtime voice event",
                        extra={"event_type": event.get("type")},
                    )

        tasks = [
            asyncio.create_task(_send_task(), name="urun_realtime_send_task"),
            asyncio.create_task(_recv_task(), name="urun_realtime_recv_task"),
        ]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            try:
                if closing:
                    # the queue drained: close gracefully before tearing the
                    # tasks down. Cancelling the receive task first would mark
                    # the socket ABNORMAL_CLOSURE inside aiohttp, and the close
                    # would then abort the TCP connection, discarding frames
                    # the peer has not read yet. The receive task returns on
                    # its own here — close() feeds it a closing message while
                    # it waits.
                    # Bounded so a peer that never completes the handshake
                    # cannot stall task teardown; on timeout the close's
                    # cancellation closes the socket and the cleanup below
                    # tears down the tasks.
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(
                            ws_conn.close(), timeout=self._opts.conn_options.timeout
                        )
            finally:
                # runs even if the graceful close above is cancelled, so the
                # tasks are always torn down and the socket is always closed
                await utils.aio.cancel_and_wait(*tasks)
                # on the failure paths this is the only close; after a graceful
                # one it is a no-op on the already-closed socket. Bounded for
                # the same reason as the graceful close: a peer that never
                # reads must not stall the teardown.
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(ws_conn.close(), timeout=self._opts.conn_options.timeout)
                # whether the run ended cleanly, on a drop, or on a retry,
                # whatever reply was in flight is over: close its streams so
                # consumers of the generation do not wait forever
                self._close_current_generation("connection closed")

    # -- server events -------------------------------------------------------

    def _mark_ready(self) -> None:
        if not self._ready.is_set():
            self._ready_at = asyncio.get_running_loop().time()
            self._ready.set()

    def _handle_event(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "session.queued" or kind == "conversation.created":
            logger.debug("uRun realtime voice session event", extra={"event_type": kind})
        elif kind == "session.created":
            if self._session_update_event() is None:
                self._mark_ready()
        elif kind == "session.updated":
            self._mark_ready()
        elif kind == "input_audio_buffer.speech_started":
            # the server's onset of caller speech; it cancels the reply in flight
            self.emit("input_speech_started", InputSpeechStartedEvent())
        elif kind == "input_audio_buffer.speech_stopped":
            self.emit(
                "input_speech_stopped",
                InputSpeechStoppedEvent(user_transcription_enabled=True),
            )
        elif kind == "input_audio_buffer.committed":
            logger.debug("the server committed the turn")
        elif kind == "response.created":
            self._handle_response_created(event)
        elif kind == "response.in_progress":
            pass
        elif kind == "response.output_item.added":
            self._handle_output_item_added(event)
        elif kind == "response.content_part.added":
            self._handle_content_part_added(event)
        elif kind == "response.output_audio.delta":
            self._handle_audio_delta(event)
        elif kind == "response.output_audio_transcript.delta":
            self._handle_transcript_delta(event)
        elif kind == "response.output_audio_transcript.done":
            self._handle_transcript_done(event)
        elif kind == "response.output_text.delta" or kind == "response.output_text.done":
            pass  # the same text as the audio transcript; reading both would double it
        elif kind == "response.output_audio.done":
            pass
        elif kind == "response.content_part.done" or kind == "conversation.item.added":
            pass  # the server owns its conversation; the reply streams below
        elif (
            kind == "response.function_call_arguments.delta"
            or kind == "response.function_call_arguments.done"
        ):
            pass  # the call is dispatched whole from its response.output_item.done
        elif kind == "response.output_item.done":
            item = event.get("item") or {}
            if item.get("type") == "function_call":
                self._handle_function_call(item)
            else:
                self._handle_item_done(event)
        elif kind == "conversation.item.done":
            item = event.get("item") or {}
            if item.get("type") == "message" and item.get("role") == "user":
                self._handle_user_transcript(item)
            else:
                self._handle_item_done(event)
        elif kind == "response.done":
            self._handle_response_done(event)
        elif kind == "error":
            self._handle_error(event)
        else:
            logger.debug("unhandled uRun realtime voice event", extra={"event_type": kind})

    def _handle_response_created(self, event: dict) -> None:
        if self._current_generation is not None:
            # a new response replaces an unfinished one; close the old one so
            # its consumers do not wait forever
            self._close_current_generation("replaced by a new response")
        response = event.get("response") or {}
        generation = _ResponseGeneration(
            message_ch=Chan(),
            function_ch=Chan(),
            messages={},
            _created_timestamp=time.time(),
        )
        generation_ev = GenerationCreatedEvent(
            message_stream=generation.message_ch,
            function_stream=generation.function_ch,
            user_initiated=False,
            response_id=response.get("id"),
        )
        for fut in list(self._generate_reply_futures.values()):
            if not fut.done():
                generation_ev.user_initiated = True
                fut.set_result(generation_ev)
        self._current_generation = generation
        self.emit("generation_created", generation_ev)

    def _handle_output_item_added(self, event: dict) -> None:
        if self._current_generation is None:
            return
        item = event.get("item") or {}
        item_id = item.get("id")
        if item.get("type") != "message" or not item_id:
            return
        item_generation = _MessageGeneration(
            message_id=item_id,
            text_ch=Chan(),
            audio_ch=Chan(),
            modalities=asyncio.get_running_loop().create_future(),
        )
        self._current_generation.message_ch.send_nowait(
            MessageGeneration(
                message_id=item_id,
                text_stream=item_generation.text_ch,
                audio_stream=item_generation.audio_ch,
                modalities=item_generation.modalities,
            )
        )
        self._current_generation.messages[item_id] = item_generation

    def _handle_content_part_added(self, event: dict) -> None:
        if self._current_generation is None:
            return
        item_generation = self._current_generation.messages.get(event.get("item_id", ""))
        if item_generation is None:
            return
        part_type = (event.get("part") or {}).get("type")
        if not item_generation.modalities.done():
            item_generation.modalities.set_result(
                ["text"] if part_type == "text" else ["audio", "text"]
            )
        if part_type == "text":
            logger.warning("uRun sent a text-only reply part; the reply has no audio to play")

    def _handle_audio_delta(self, event: dict) -> None:
        if self._current_generation is None:
            return
        item_generation = self._current_generation.messages.get(event.get("item_id", ""))
        if item_generation is None:
            return
        if self._current_generation._first_token_timestamp is None:
            self._current_generation._first_token_timestamp = time.time()
        data = base64.b64decode(event.get("delta") or "")
        with contextlib.suppress(ChanClosed):
            item_generation.audio_ch.send_nowait(
                rtc.AudioFrame(
                    data=data,
                    sample_rate=SAMPLE_RATE,
                    num_channels=NUM_CHANNELS,
                    samples_per_channel=len(data) // 2,
                )
            )

    def _handle_transcript_delta(self, event: dict) -> None:
        """One interim piece of the reply's spoken transcript.

        The pieces are the reply's text as it is spoken, so a consumer sees
        what the agent says while it says it. The item's `.done` carries the
        whole text afterwards and is suppressed for an item that already
        streamed — the text is out, and a second copy would duplicate it.
        """
        if self._current_generation is None:
            return
        item_id = event.get("item_id")
        if not isinstance(item_id, str):
            return
        item_generation = self._current_generation.messages.get(item_id)
        if item_generation is None:
            return
        delta = event.get("delta")
        if not isinstance(delta, str) or not delta:
            return
        self._transcript_delta_items.add(item_id)
        with contextlib.suppress(ChanClosed):
            item_generation.text_ch.send_nowait(delta)

    def _handle_transcript_done(self, event: dict) -> None:
        if self._current_generation is None:
            return
        item_id = event.get("item_id")
        if not isinstance(item_id, str):
            return
        # An item whose text already streamed as interim deltas needs no
        # second copy of the whole transcript (the consumer assembled it).
        if item_id in self._transcript_delta_items:
            return
        item_generation = self._current_generation.messages.get(item_id)
        if item_generation is None:
            return
        transcript = event.get("transcript") or ""
        with contextlib.suppress(ChanClosed):
            item_generation.text_ch.send_nowait(transcript)

    def _handle_user_transcript(self, item: dict) -> None:
        """The server's transcript of a caller turn, as a final user transcript."""
        item_id = item.get("id")
        transcript = " ".join(
            part["transcript"]
            for part in item.get("content") or []
            if isinstance(part, dict) and isinstance(part.get("transcript"), str)
        ).strip()
        if not isinstance(item_id, str) or not transcript:
            return
        self._server_user_items.add(item_id)
        self.emit(
            "input_audio_transcription_completed",
            InputTranscriptionCompleted(item_id=item_id, transcript=transcript, is_final=True),
        )

    def _handle_item_done(self, event: dict) -> None:
        if self._current_generation is None:
            return
        item = event.get("item") or {}
        item_generation = self._current_generation.messages.get(item.get("id", ""))
        if item_generation is None:
            return
        item_generation.text_ch.close()
        item_generation.audio_ch.close()
        if not item_generation.modalities.done():
            item_generation.modalities.set_result(["audio", "text"])

    def _handle_function_call(self, item: dict) -> None:
        """A completed server function call, handed to LiveKit's tool runner.

        The runner's output comes back through ``update_chat_ctx``, which
        sends it to the server; the server then speaks the result itself.
        """
        call_id = item.get("call_id")
        name = item.get("name")
        if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
            logger.warning("dropping a uRun function call with no call_id or name")
            return
        if self._current_generation is None:
            logger.warning(
                "dropping a uRun function call that arrived outside a response",
                extra={"function": name},
            )
            return
        arguments = item.get("arguments")
        self._open_calls.add(call_id)
        with contextlib.suppress(ChanClosed):
            self._current_generation.function_ch.send_nowait(
                llm.FunctionCall(
                    id=item.get("id") or call_id,
                    call_id=call_id,
                    name=name,
                    arguments=arguments if isinstance(arguments, str) and arguments else "{}",
                )
            )

    def _handle_response_done(self, event: dict) -> None:
        if self._current_generation is None:
            return
        response = event.get("response") or {}
        generation = self._current_generation
        created_timestamp = generation._created_timestamp
        first_token_timestamp = generation._first_token_timestamp
        for item_generation in generation.messages.values():
            if not item_generation.modalities.done():
                item_generation.modalities.set_result(["audio", "text"])
        generation._close()
        self._current_generation = None
        self._transcript_delta_items.clear()

        usage = response.get("usage") or {}
        duration = time.time() - created_timestamp
        ttft = first_token_timestamp - created_timestamp if first_token_timestamp else -1
        self.emit(
            "metrics_collected",
            RealtimeModelMetrics(
                request_id=response.get("id") or "",
                timestamp=created_timestamp,
                ttft=ttft,
                duration=duration,
                cancelled=response.get("status") == "cancelled",
                label=self._realtime_model.label,
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
                tokens_per_second=usage.get("output_tokens", 0) / duration if duration > 0 else 0,
                input_token_details=RealtimeModelMetrics.InputTokenDetails(),
                output_token_details=RealtimeModelMetrics.OutputTokenDetails(
                    text_tokens=usage.get("output_token_details", {}).get("text_tokens", 0),
                    audio_tokens=usage.get("output_token_details", {}).get("audio_tokens", 0),
                ),
                metadata=Metadata(
                    model_name=self._realtime_model.model,
                    model_provider=self._realtime_model.provider,
                ),
            ),
        )

    def _handle_error(self, event: dict) -> None:
        body = _error_body(event)
        code = body.get("code")
        message = body.get("message") or "unknown uRun realtime voice error"
        self._emit_error(llm.RealtimeError(message, code=code), recoverable=True)

        # fail the generate_reply() this refuses now, not at its timeout
        fut = self._generate_reply_futures.get(body.get("event_id") or "")
        if fut is None and code == "duplex_engine_owns_turns":
            # the refusal names no client event; the newest pending request is
            # the one refused, as an earlier one may be awaiting its reply
            fut = next(
                (f for f in reversed(self._generate_reply_futures.values()) if not f.done()), None
            )
        if fut is not None and not fut.done():
            if code == "duplex_engine_owns_turns":
                message = (
                    f"{message.rstrip('.')}. To have the agent speak first, add a user message "
                    "with agent.update_chat_ctx() instead."
                )
            fut.set_exception(llm.RealtimeError(message, code=code))

    def _emit_error(self, error: Exception, recoverable: bool) -> None:
        self.emit(
            "error",
            RealtimeModelError(
                timestamp=time.time(),
                label=self._realtime_model.label,
                error=error,
                recoverable=recoverable,
            ),
        )
