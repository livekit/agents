from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
import weakref
from collections import deque
from collections.abc import AsyncIterable, Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any, Literal

import aiohttp

from deepslate.core import (
    BaseDeepslateClient,
    ChatMessageDict,
    DeepslateOptions,
    DeepslateSession,
    DeepslateSessionListener,
    ElevenLabsTtsConfig,
    FunctionToolDict,
    HostedTtsConfig,
    HostedVoiceCloneConfig,
    TriggerMode,
    VadConfig,
    build_user_agent,
)
from livekit import rtc
from livekit.agents import NOT_GIVEN, FunctionTool, NotGiven, NotGivenOr, llm, utils
from livekit.agents.llm import (
    FunctionCall,
    GenerationCreatedEvent,
    InputSpeechStartedEvent,
    InputSpeechStoppedEvent,
    InputTranscriptionCompleted,
    MessageGeneration,
    RawFunctionTool,
    Tool,
    ToolChoice,
    ToolContext,
)
from livekit.agents.llm.chat_context import Instructions
from livekit.agents.llm.tool_context import (
    get_raw_function_info,
    is_function_tool,
    is_raw_function_tool,
)
from livekit.agents.metrics import RealtimeModelMetrics
from livekit.agents.metrics.base import Metadata
from livekit.agents.types import TimedString

from ..log import logger

DEEPSLATE_BASE_URL = "https://app.deepslate.eu"

SETTLE_GRACE_PERIOD = 0.5


def _resolve(value: NotGivenOr[str], env_var: str) -> str:
    if utils.is_given(value):
        return value
    return os.environ.get(env_var) or ""


@dataclass
class _ResponseGeneration:
    message_ch: utils.aio.Chan[MessageGeneration]
    function_ch: utils.aio.Chan[FunctionCall]
    text_ch: utils.aio.Chan[str]
    audio_ch: utils.aio.Chan[rtc.AudioFrame]
    response_id: str
    created_timestamp: float
    turn_id: int = 0
    first_token_timestamp: float | None = None
    audio_transcript: str = ""
    raw_text: str = ""
    spoken_text: str = ""
    last_audio_bytes_played: int = 0
    text_complete: bool = False
    response_ended: bool = False
    settle_watchdog: asyncio.Task[None] | None = None
    uninterruptable: bool = False
    audio_bytes: int = 0
    audio_sample_rate: int | None = None
    audio_channels: int = 1


class RealtimeModel(llm.RealtimeModel):
    """Real-time language model using Deepslate.

    Connects to Deepslate's WebSocket API for streaming LLM responses.
    Audio format is auto-detected from the first audio frame.
    """

    def __init__(
        self,
        *,
        vendor_id: NotGivenOr[str] = NOT_GIVEN,
        organization_id: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        model: NotGivenOr[str] = NOT_GIVEN,
        base_url: str = DEEPSLATE_BASE_URL,
        system_prompt: str = "You are a helpful assistant.",
        temperature: float = 0.3,
        generate_reply_timeout: float = 30.0,
        vad_config: NotGivenOr[VadConfig] = NOT_GIVEN,
        tts_config: NotGivenOr[
            ElevenLabsTtsConfig | HostedTtsConfig | HostedVoiceCloneConfig
        ] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        ws_url: NotGivenOr[str] = NOT_GIVEN,
        experiments: NotGivenOr[Mapping[str, Any]] = NOT_GIVEN,
        max_retries: int = 3,
    ) -> None:
        """Initialize a Deepslate RealtimeModel.

        Args:
            vendor_id: Deepslate vendor ID. Falls back to DEEPSLATE_VENDOR_ID env var.
            organization_id: Deepslate organization ID. Falls back to DEEPSLATE_ORGANIZATION_ID env var.
            api_key: Deepslate API key. Falls back to DEEPSLATE_API_KEY env var.
            model: Realtime model to use: a ``DeepslateModel`` (e.g.
                   ``DeepslateModel.OPAL_V2_1``) or any model id string, which is
                   how e.g. preview models are selected.
                   Falls back to the DEEPSLATE_MODEL env var; when neither is set the
                   platform default is used. Not used when ``ws_url`` is set.
            base_url: Base URL for Deepslate API.
            system_prompt: System prompt for the model.
            temperature: Sampling temperature (0.0 to 2.0). Higher values produce more random output.
            generate_reply_timeout: Timeout in seconds for generate_reply and say (0 = no timeout).
            vad_config: Voice activity detection tuning.
            tts_config: TTS configuration. When provided, audio output is enabled.
                        Use ``ElevenLabsTtsConfig`` for ElevenLabs-hosted synthesis,
                        ``HostedTtsConfig`` for Deepslate-hosted (already cloned/existing) voices,
                        or ``HostedVoiceCloneConfig`` to clone a voice on the fly by
                        supplying a raw audio sample. When not given, only text
                        output is provided.
            http_session: Optional shared aiohttp session.
            ws_url: Full WebSocket URL to connect to instead of ``base_url``.
            experiments: Server-side experiments to enable. Experiments carry zero
                         stability guarantees and may change or disappear without a
                         version bump.
            max_retries: Reconnection attempts before the session reports a fatal error.
                         Applies to the initial connect and to mid-session reconnects;
                         0 fails on the first connection failure.
        """
        tts = None if isinstance(tts_config, NotGiven) else tts_config

        super().__init__(
            capabilities=llm.RealtimeCapabilities(
                message_truncation=False,
                turn_detection=True,
                user_transcription=True,
                # The server replies to tool output itself. With False, livekit-agents
                # interrupts that reply and requests a second one.
                auto_tool_reply_generation=True,
                audio_output=tts is not None,
                manual_function_calls=False,
                per_response_tool_choice=False,
                supports_say=True,
                mutable_instructions=True,
                mutable_tools=True,
            )
        )

        self._tts_config = tts
        self._vad_config = vad_config if utils.is_given(vad_config) else VadConfig()

        if utils.is_given(ws_url):
            deepslate_vendor_id = vendor_id if utils.is_given(vendor_id) else ""
            deepslate_organization_id = organization_id if utils.is_given(organization_id) else ""
            deepslate_api_key = api_key if utils.is_given(api_key) else ""
            deepslate_model = model if utils.is_given(model) else None
        else:
            deepslate_vendor_id = _resolve(vendor_id, "DEEPSLATE_VENDOR_ID")
            if not deepslate_vendor_id:
                raise ValueError(
                    "Deepslate vendor ID is required. "
                    "Provide it via the vendor_id parameter or set the DEEPSLATE_VENDOR_ID environment variable."
                )

            deepslate_organization_id = _resolve(organization_id, "DEEPSLATE_ORGANIZATION_ID")
            if not deepslate_organization_id:
                raise ValueError(
                    "Deepslate organization ID is required. "
                    "Provide it via the organization_id parameter or set the DEEPSLATE_ORGANIZATION_ID environment variable."
                )

            deepslate_api_key = _resolve(api_key, "DEEPSLATE_API_KEY")
            if not deepslate_api_key:
                raise ValueError(
                    "Deepslate API key is required. "
                    "Provide it via the api_key parameter or set the DEEPSLATE_API_KEY environment variable."
                )

            deepslate_model = _resolve(model, "DEEPSLATE_MODEL") or None

        self._opts = DeepslateOptions(
            vendor_id=deepslate_vendor_id,
            organization_id=deepslate_organization_id,
            api_key=deepslate_api_key,
            model=deepslate_model,
            base_url=base_url,
            system_prompt=system_prompt,
            temperature=temperature,
            ws_url=ws_url if utils.is_given(ws_url) else None,
            generate_reply_timeout=generate_reply_timeout,
            max_retries=max_retries,
            experiments=experiments if utils.is_given(experiments) else None,
        )

        self._sessions: weakref.WeakSet[RealtimeSession] = weakref.WeakSet()
        self._client = BaseDeepslateClient(
            opts=self._opts,
            user_agent=build_user_agent("livekit-plugins-deepslate", "livekit-agents"),
            http_session=http_session,
        )

    @property
    def provider(self) -> str:
        """Return the provider identifier for this model."""
        return "deepslate"

    @property
    def model(self) -> str:
        """Return the model identifier used in emitted usage/metrics metadata."""
        return self._opts.model or "opal"

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        """Create a new Deepslate real-time session."""
        if turn_detection_disabled:
            logger.warning("turn_detection_disabled is not supported and will be ignored")
        session = RealtimeSession(realtime_model=self)
        self._sessions.add(session)
        return session

    def update_options(
        self,
        *,
        system_prompt: NotGivenOr[str] = NOT_GIVEN,
        temperature: NotGivenOr[float] = NOT_GIVEN,
    ) -> None:
        """Update model options.

        Changes take effect on the next session initialization (e.g., after reconnect).
        To apply immediately to an active session use
        ``RealtimeSession.update_instructions()``.
        """
        for opts in (self._opts, *(session._opts for session in self._sessions)):
            if utils.is_given(system_prompt):
                opts.system_prompt = system_prompt
            if utils.is_given(temperature):
                opts.temperature = temperature

    async def aclose(self) -> None:
        """Close the model and release the underlying HTTP client."""
        await self._client.aclose()


class RealtimeSession(
    llm.RealtimeSession[Literal["deepslate_server_event_received"]],
    DeepslateSessionListener,
):
    """A session for the Deepslate Realtime API."""

    def __init__(self, realtime_model: RealtimeModel):
        """Initialize the session and start the underlying core session."""
        super().__init__(realtime_model)
        self._realtime_model: RealtimeModel = realtime_model

        self._session_start_time = time.monotonic()
        self._connection_attempt_started_at = self._session_start_time

        self._audio_ch = utils.aio.Chan[rtc.AudioFrame]()
        self._video_warned = False
        self._audio_task = asyncio.create_task(self._audio_worker())

        self._tools = llm.ToolContext.empty()
        self._chat_ctx = llm.ChatContext.empty()
        self._chat_ctx_synced = False

        self._generations: dict[int, _ResponseGeneration] = {}
        self._last_turn_id: int | None = None
        self._open_requests: deque[asyncio.Future[GenerationCreatedEvent]] = deque()
        self._pending_uninterruptable: bool = False
        self._pending_user_text: dict[str, str] = {}

        self._speech_starting_at: float | None = None
        self._user_turn_started_at: float | None = None

        self._pending_queries: dict[str, asyncio.Future[str]] = {}
        self._was_ready = False

        self._tools_dicts: list[FunctionToolDict] = []
        self._tool_choice: ToolChoice | None = None
        self._tool_tasks: set[asyncio.Task[None]] = set()
        self._tool_sync_lock = asyncio.Lock()
        self._outstanding_tool_calls: set[str] = set()

        self._opts = replace(realtime_model._opts)
        self._session = DeepslateSession(
            client=realtime_model._client,
            options=self._opts,
            vad_config=realtime_model._vad_config,
            tts_config=realtime_model._tts_config,
            listener=self,
        )
        self._session.start()

    @property
    def chat_ctx(self) -> llm.ChatContext:
        """Return a copy of the current chat context."""
        return self._chat_ctx.copy()

    @property
    def tools(self) -> ToolContext:
        """Return a copy of the current tool context."""
        return self._tools.copy()

    async def update_instructions(self, instructions: str | Instructions) -> None:
        """Update the system prompt, applying it to the running session."""
        if isinstance(instructions, Instructions):
            modality: Literal["audio", "text"] = (
                "audio" if self._realtime_model.capabilities.audio_output else "text"
            )
            instructions = instructions.render(modality=modality)

        await self._session.reconfigure(system_prompt=instructions)

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        """Capture new user messages and handle function call outputs.

        The first context a session receives is the history it starts with. Its user
        messages are not sent to the server as new input.
        """
        existing_ids = {item.id for item in self._chat_ctx.items}
        starting_history = not self._chat_ctx_synced
        self._chat_ctx_synced = True
        if starting_history and any(item.type == "message" for item in chat_ctx.items):
            logger.warning(
                "Deepslate cannot load existing chat history, the session starts without it"
            )

        pending_user_text: dict[str, str] = {}
        for item in chat_ctx.items:
            if item.type != "message" or item.role != "user":
                continue
            is_new = item.id not in existing_ids and not starting_history
            if (is_new or item.id in self._pending_user_text) and (text := item.text_content):
                pending_user_text[item.id] = text
        self._pending_user_text = pending_user_text

        for item in chat_ctx.items:
            if item.type != "function_call_output" or item.id in existing_ids:
                continue
            if item.call_id not in self._outstanding_tool_calls:
                continue
            self._outstanding_tool_calls.remove(item.call_id)
            await self._session.send_tool_response(item.call_id, item.output)

        self._chat_ctx = chat_ctx.copy()

    async def update_tools(self, tools: list[FunctionTool | RawFunctionTool | Any]) -> None:
        """Sync tool definitions to the server."""
        tools_dicts: list[FunctionToolDict] = []
        for tool in tools:
            if is_function_tool(tool):
                schema = llm.utils.build_legacy_openai_schema(tool, internally_tagged=True)
                tools_dicts.append(
                    {
                        "type": "function",
                        "function": {
                            "name": schema["name"],
                            "description": schema.get("description", ""),
                            "parameters": schema.get("parameters", {}),
                        },
                    }
                )
            elif is_raw_function_tool(tool):
                info = get_raw_function_info(tool)
                tools_dicts.append(
                    {
                        "type": "function",
                        "function": {
                            "name": info.name,
                            "description": info.raw_schema.get("description", ""),
                            "parameters": info.raw_schema.get("parameters", {}),
                        },
                    }
                )

        self._tools_dicts = tools_dicts
        self._tools = llm.ToolContext(tools)
        await self._sync_tool_choice()
        logger.debug("updated tools", extra={"tools": [t["function"]["name"] for t in tools_dicts]})

    def update_options(self, *, tool_choice: NotGivenOr[ToolChoice | None] = NOT_GIVEN) -> None:
        """Apply a tool_choice constraint.

        The base ``RealtimeSession.update_options`` is synchronous and called
        fire-and-forget, so the server sync runs as a tracked background task
        rather than being awaited.
        """
        if not utils.is_given(tool_choice) or tool_choice == self._tool_choice:
            return
        self._tool_choice = tool_choice
        task = asyncio.create_task(self._sync_tool_choice())
        self._tool_tasks.add(task)
        task.add_done_callback(self._tool_tasks.discard)
        task.add_done_callback(self._on_tool_task_done)

    def _on_tool_task_done(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled() and (exc := task.exception()) is not None:
            logger.error("tool_choice sync failed", exc_info=exc)

    def _effective_tools_dicts(self) -> list[FunctionToolDict]:
        tc = self._tool_choice
        if tc == "none":
            return []
        if isinstance(tc, dict):
            name = tc.get("function", {}).get("name")
            return [t for t in self._tools_dicts if t.get("function", {}).get("name") == name]
        if tc == "required":
            logger.warning("tool_choice 'required' is not supported by Deepslate, using 'auto'")
        return self._tools_dicts

    async def _sync_tool_choice(self) -> None:
        async with self._tool_sync_lock:
            await self._session.update_tools(self._effective_tools_dicts())

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        """Push an audio frame to Deepslate."""
        if not self._audio_ch.closed:
            self._audio_ch.send_nowait(frame)

    async def _audio_worker(self) -> None:
        async for frame in self._audio_ch:
            try:
                await self._session.send_audio(
                    frame.data.tobytes(),
                    frame.sample_rate,
                    frame.num_channels,
                )
            except Exception:
                logger.error("failed to send audio to Deepslate", exc_info=True)

    def push_video(self, frame: rtc.VideoFrame) -> None:
        """Video input is not supported by Deepslate."""
        if not self._video_warned:
            self._video_warned = True
            logger.warning("Deepslate does not support video input")

    async def send_text(
        self,
        text: str,
        mode: TriggerMode = TriggerMode.NO_TRIGGER,
    ) -> None:
        """Send text input to Deepslate."""
        await self._session.initialize()
        await self._session.send_text(text, trigger=mode)

    async def speak_direct(
        self,
        text: str,
        include_in_history: bool = True,
        uninterruptable: bool = False,
    ) -> None:
        """Bypass the LLM and speak text directly via TTS.

        Audio of the current reply that LiveKit has already received still plays first. To
        replace the current reply, interrupt the agent session before calling this.
        """
        await self._session.initialize()
        self._pending_uninterruptable = uninterruptable
        try:
            await self._session.send_direct_speech(text, include_in_history, uninterruptable)
        except BaseException:
            self._pending_uninterruptable = False
            raise

    async def query_conversation(
        self,
        prompt: str | None = None,
        instructions: str | None = None,
    ) -> str:
        """Run a one-shot side-channel inference against the current conversation.

        Returns the model's complete text reply.
        """
        query_id = utils.shortuuid("query_")
        fut: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self._pending_queries[query_id] = fut
        try:
            await self._session.initialize()
            await self._session.send_conversation_query(query_id, prompt, instructions)
            return await fut
        finally:
            self._pending_queries.pop(query_id, None)

    async def export_chat_history(
        self, await_pending: bool = False, exclude_audio: bool = False
    ) -> list[ChatMessageDict]:
        """Request the server to export the current chat history and return it.

        Also emitted as a ``deepslate_server_event_received`` event with ``type="chat_history"``.
        """
        return await self._session.export_chat_history(await_pending, exclude_audio)

    def generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[Tool]] = NOT_GIVEN,
    ) -> asyncio.Future[GenerationCreatedEvent]:
        """Request the model to generate a reply."""
        return asyncio.create_task(
            self._generate_reply(
                instructions=instructions,
                tool_choice=tool_choice,
                tools=tools,
            )
        )

    async def _generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[Tool]] = NOT_GIVEN,
    ) -> GenerationCreatedEvent:
        if utils.is_given(tool_choice):
            logger.warning("tool_choice is not supported in generate_reply and will be ignored")

        if utils.is_given(tools):
            await self.update_tools(tools)

        async def submit() -> None:
            await self._session.initialize()
            pending = list(self._pending_user_text.values())
            self._pending_user_text = {}
            if pending:
                for text in pending[:-1]:
                    await self._session.send_text(text, trigger=TriggerMode.NO_TRIGGER)
                if utils.is_given(instructions):
                    await self._session.send_text(pending[-1], trigger=TriggerMode.NO_TRIGGER)
                    await self._session.trigger_inference(instructions=instructions)
                else:
                    await self._session.send_text(pending[-1], trigger=TriggerMode.IMMEDIATE)
            else:
                await self._session.trigger_inference(
                    instructions=instructions if utils.is_given(instructions) else None
                )

        return await self._request_generation("generate_reply", submit)

    def say(self, text: str | AsyncIterable[str]) -> asyncio.Future[GenerationCreatedEvent]:
        """Speak ``text`` verbatim through Deepslate's TTS, bypassing the LLM."""
        return asyncio.create_task(self._say(text))

    async def _say(self, text: str | AsyncIterable[str]) -> GenerationCreatedEvent:
        spoken = text if isinstance(text, str) else "".join([chunk async for chunk in text])

        async def submit() -> None:
            await self._session.initialize()
            await self._session.send_direct_speech(spoken, True, False)

        return await self._request_generation("say", submit)

    async def _request_generation(
        self, operation: str, submit: Callable[[], Awaitable[None]]
    ) -> GenerationCreatedEvent:
        fut: asyncio.Future[GenerationCreatedEvent] = asyncio.get_running_loop().create_future()
        self._open_requests.append(fut)
        try:
            await submit()
            timeout = self._opts.generate_reply_timeout
            if timeout <= 0:
                return await fut
            try:
                return await asyncio.wait_for(fut, timeout=timeout)
            except asyncio.TimeoutError as e:
                raise llm.RealtimeError(f"{operation} timed out after {timeout}s") from e
        finally:
            with contextlib.suppress(ValueError):
                self._open_requests.remove(fut)

    def commit_audio(self) -> None:
        """Deepslate uses server-side VAD for auto-commit."""
        pass

    def clear_audio(self) -> None:
        """Audio buffer clearing is not yet supported by the Deepslate backend."""
        logger.debug("clear_audio is not supported by Deepslate")

    def interrupt(self) -> None:
        """Interrupt all currently open generations."""
        for gen in list(self._generations.values()):
            self._settle_generation(gen, cancelled=True)

    def truncate(
        self,
        *,
        message_id: str,
        modalities: list[Literal["text", "audio"]],
        audio_end_ms: int,
        audio_transcript: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """Deepslate handles truncation server-side automatically."""
        pass

    async def aclose(self) -> None:
        """Close the session."""
        self._outstanding_tool_calls.clear()

        tool_tasks = tuple(self._tool_tasks)
        for task in tool_tasks:
            task.cancel()
        if tool_tasks:
            await asyncio.gather(*tool_tasks, return_exceptions=True)

        for gen in list(self._generations.values()):
            self._settle_generation(gen, cancelled=True)
        self._fail_pending_requests("the session was closed")

        if not self._audio_ch.closed:
            self._audio_ch.close()

        with contextlib.suppress(asyncio.CancelledError):
            await self._audio_task

        self._report_session_duration()

        await self._session.close()

    async def on_connecting(self) -> None:
        if self._was_ready:
            # The server drops requests of the previous connection
            self._fail_pending_requests("the session reconnected")
        self._outstanding_tool_calls.clear()
        for gen in list(self._generations.values()):
            self._settle_generation(gen, cancelled=True)
        self._generations.clear()
        self._last_turn_id = None
        self._speech_starting_at = None
        self._user_turn_started_at = None
        self._connection_attempt_started_at = time.monotonic()

    async def on_session_initialized(self) -> None:
        self._was_ready = True
        self._report_connection_acquired(time.monotonic() - self._connection_attempt_started_at)
        self.emit(
            "deepslate_server_event_received",
            SimpleNamespace(type="session_initialized"),
        )

    async def on_text_fragment(self, text: str, turn_id: int | None = None) -> None:
        self.emit(
            "deepslate_server_event_received",
            SimpleNamespace(type="text_fragment", text=text, turn_id=turn_id),
        )

        gen = self._open_generation(turn_id)
        if gen is None:
            return
        gen.raw_text += text
        if gen.first_token_timestamp is None:
            gen.first_token_timestamp = time.time()

        if self._realtime_model._tts_config is None:
            gen.text_ch.send_nowait(text)
            gen.audio_transcript += text

    async def on_audio_chunk(
        self,
        pcm_bytes: bytes,
        sample_rate: int,
        channels: int,
        transcript: str | None,
        turn_id: int | None = None,
    ) -> None:
        gen = self._open_generation(turn_id)
        if gen is None:
            return

        frame = rtc.AudioFrame(
            data=pcm_bytes,
            sample_rate=sample_rate,
            num_channels=channels,
            samples_per_channel=len(pcm_bytes) // 2 // max(channels, 1),
        )
        gen.audio_ch.send_nowait(frame)
        gen.audio_bytes += len(pcm_bytes)
        gen.audio_sample_rate = sample_rate
        gen.audio_channels = channels

        if gen.first_token_timestamp is None:
            gen.first_token_timestamp = time.time()

    async def on_model_speech_progress(
        self,
        turn_id: int,
        text: str,
        audio_bytes_played: int,
        exact: bool,
    ) -> None:
        gen = self._generations.get(turn_id)
        if gen is None:
            return

        previous_bytes_played = gen.last_audio_bytes_played
        if audio_bytes_played < previous_bytes_played:
            logger.warning(
                "speech progress went backward, playback reports may be out of sync",
                extra={
                    "turn_id": turn_id,
                    "audio_bytes_played": audio_bytes_played,
                    "previous_audio_bytes_played": previous_bytes_played,
                },
            )

        bytes_per_second = (gen.audio_sample_rate or 24000) * (gen.audio_channels or 1) * 2
        start_time = min(previous_bytes_played, audio_bytes_played) / bytes_per_second
        end_time = audio_bytes_played / bytes_per_second
        gen.last_audio_bytes_played = audio_bytes_played

        if text:
            gen.text_ch.send_nowait(TimedString(text, start_time=start_time, end_time=end_time))
            gen.audio_transcript += text
            gen.spoken_text += text
            self.emit(
                "deepslate_server_event_received",
                SimpleNamespace(type="audio_transcript", text=text, turn_id=turn_id),
            )

        self._maybe_settle_after_playback(gen)

    async def on_inference_complete(self, turn_id: int) -> None:
        self.emit(
            "deepslate_server_event_received",
            SimpleNamespace(type="inference_complete", turn_id=turn_id),
        )
        gen = self._generations.get(turn_id)
        if gen is not None:
            gen.text_complete = True
            self._maybe_settle_after_playback(gen)

    async def on_turn_snapshot(self, message: ChatMessageDict, is_final: bool) -> None:
        self.emit(
            "deepslate_server_event_received",
            SimpleNamespace(type="turn_snapshot", message=message, is_final=is_final),
        )

        if not is_final:
            return

        turn_id = message.get("turn_id")
        if turn_id is None:
            return
        gen = self._generations.get(turn_id)
        if gen is None:
            return

        gen.text_complete = True
        gen.response_ended = True
        if message.get("delivery_status") == "DELIVERY_INTERRUPTED":
            self._settle_generation(gen, cancelled=True)
            return
        self._maybe_settle_after_playback(gen)

    async def on_tool_call(
        self, call_id: str, name: str, params: dict, turn_id: int | None = None
    ) -> None:
        if turn_id is None:
            turn_id = self._last_turn_id if self._last_turn_id is not None else 0

        gen = self._generations.get(turn_id)
        reopened = gen is None
        if gen is None:
            logger.warning(
                "tool call arrived after its turn settled, running it on a reopened generation",
                extra={"function_name": name, "call_id": call_id, "turn_id": turn_id},
            )
            gen = self._create_generation(turn_id, reopened=True)

        self._outstanding_tool_calls.add(call_id)
        gen.function_ch.send_nowait(
            FunctionCall(
                call_id=call_id,
                name=name,
                arguments=json.dumps(params),
            )
        )
        logger.debug("tool call request", extra={"function_name": name, "call_id": call_id})

        if reopened:
            gen.response_ended = True
            self._settle_generation(gen)

    async def on_response_begin(self, turn_id: int = 0) -> None:
        self._create_generation(turn_id)

    async def on_response_end(self, turn_id: int = 0) -> None:
        gen = self._generations.get(turn_id)
        if gen is None:
            return
        gen.response_ended = True
        if self._realtime_model._tts_config is None:
            self._settle_generation(gen)
            return
        self._maybe_settle_after_playback(gen)

    async def on_user_transcription(self, text: str, language: str | None, turn_id: int) -> None:
        item_id = utils.shortuuid("item_")
        # The server already has the spoken turn, so update_chat_ctx must not send it again
        self._chat_ctx.add_message(role="user", content=text, id=item_id)
        self.emit(
            "input_audio_transcription_completed",
            InputTranscriptionCompleted(
                item_id=item_id,
                transcript=text,
                is_final=True,
                turn_started_at=self._user_turn_started_at,
            ),
        )
        self._user_turn_started_at = None

    async def on_chat_history(self, messages: list[ChatMessageDict]) -> None:
        self.emit(
            "deepslate_server_event_received",
            SimpleNamespace(type="chat_history", messages=messages),
        )

    async def on_conversation_query_result(self, query_id: str, text: str) -> None:
        fut = self._pending_queries.pop(query_id, None)
        if fut is not None and not fut.done():
            fut.set_result(text)
        else:
            logger.warning(
                "received a conversation query result for an unknown query",
                extra={"query_id": query_id},
            )

    def _fail_pending_requests(self, reason: str) -> None:
        for fut in self._pending_queries.values():
            if not fut.done():
                fut.set_exception(llm.RealtimeError(f"conversation query failed: {reason}"))
        self._pending_queries.clear()

        for request in self._open_requests:
            if not request.done():
                request.set_exception(llm.RealtimeError(f"request failed: {reason}"))
        self._open_requests.clear()

    async def on_error(self, category: str, message: str, trace_id: str | None) -> None:
        trace_suffix = f" (trace_id={trace_id})" if trace_id else ""
        error_msg = f"[Deepslate] {category}: {message}{trace_suffix}"
        logger.error(
            "server error",
            extra={"category": category, "error_message": message, "trace_id": trace_id},
        )
        self.emit(
            "error",
            llm.RealtimeModelError(
                timestamp=time.time(),
                label=self._realtime_model.label,
                error=RuntimeError(error_msg),
                recoverable=False,
            ),
        )

    async def on_fatal_error(self, e: Exception) -> None:
        self.emit(
            "error",
            llm.RealtimeModelError(
                timestamp=time.time(),
                label=self._realtime_model.label,
                error=e,
                recoverable=False,
            ),
        )

    async def on_vad_state_event(
        self,
        from_state: str,
        to_state: str,
        session_time_ms: int,
        packet_id: int,
    ) -> None:
        open_gens = list(self._generations.values())
        if to_state == "SPEECH_STARTING":
            self._speech_starting_at = time.time()
        elif from_state == "SPEECH_STARTING" and to_state == "SPEECH":
            self._user_turn_started_at = self._speech_starting_at
            protected = any(
                gen.uninterruptable and not self._audio_drained(gen) for gen in open_gens
            )
            if not protected:
                self.emit("input_speech_started", InputSpeechStartedEvent())
                for gen in open_gens:
                    self._settle_generation(gen, cancelled=True)
        elif from_state == "SPEECH_ENDING" and to_state == "SILENCE":
            self.emit(
                "input_speech_stopped",
                InputSpeechStoppedEvent(
                    user_transcription_enabled=self._realtime_model.capabilities.user_transcription
                ),
            )

        self.emit(
            "deepslate_server_event_received",
            SimpleNamespace(
                type="vad_state_event",
                from_state=from_state,
                to_state=to_state,
                session_time_ms=session_time_ms,
                packet_id=packet_id,
            ),
        )

    async def on_context_truncated(
        self,
        truncated_turn_ids: list[int],
        response_turn_id: int,
    ) -> None:
        self.emit(
            "deepslate_server_event_received",
            SimpleNamespace(
                type="context_truncated",
                truncated_turn_ids=truncated_turn_ids,
                response_turn_id=response_turn_id,
            ),
        )

    def _open_generation(self, turn_id: int | None) -> _ResponseGeneration | None:
        if turn_id is None:
            turn_id = self._last_turn_id if self._last_turn_id is not None else 0
        return self._generations.get(turn_id)

    def _create_generation(self, turn_id: int, *, reopened: bool = False) -> _ResponseGeneration:
        # A reopened generation only carries a late tool call, so it leaves the
        # waiting request and the uninterruptable flag to the next real reply
        request = None
        is_uninterruptable = False
        if not reopened:
            request = self._open_requests.popleft() if self._open_requests else None
            is_uninterruptable = self._pending_uninterruptable
            self._pending_uninterruptable = False

        response_id = utils.shortuuid("resp_")
        gen = _ResponseGeneration(
            message_ch=utils.aio.Chan(),
            function_ch=utils.aio.Chan(),
            text_ch=utils.aio.Chan(),
            audio_ch=utils.aio.Chan(),
            response_id=response_id,
            created_timestamp=time.time(),
            turn_id=turn_id,
            uninterruptable=is_uninterruptable,
        )
        self._generations[turn_id] = gen
        self._last_turn_id = turn_id

        has_audio = self._realtime_model._tts_config is not None
        msg_modalities: asyncio.Future[list[Literal["text", "audio"]]] = asyncio.Future()
        if has_audio:
            msg_modalities.set_result(["audio"])
        else:
            msg_modalities.set_result(["text"])
            gen.audio_ch.close()

        gen.message_ch.send_nowait(
            MessageGeneration(
                message_id=response_id,
                text_stream=gen.text_ch,
                audio_stream=gen.audio_ch,
                modalities=msg_modalities,
            )
        )

        generation_ev = GenerationCreatedEvent(
            message_stream=gen.message_ch,
            function_stream=gen.function_ch,
            user_initiated=request is not None,
            response_id=response_id,
        )

        self.emit("generation_created", generation_ev)

        if request is not None and not request.done():
            request.set_result(generation_ev)

        return gen

    def _text_fully_spoken(self, gen: _ResponseGeneration) -> bool:
        if not gen.text_complete:
            return False
        if not gen.raw_text:
            return True
        return not gen.raw_text[len(gen.spoken_text) :].strip()

    def _audio_drained(self, gen: _ResponseGeneration) -> bool:
        if not gen.response_ended:
            return False
        return gen.last_audio_bytes_played >= gen.audio_bytes

    def _delivery_complete(self, gen: _ResponseGeneration) -> bool:
        if not gen.response_ended:
            return False
        if self._audio_drained(gen):
            return True
        if not gen.raw_text:
            return False
        return self._text_fully_spoken(gen)

    def _maybe_settle_after_playback(self, gen: _ResponseGeneration) -> None:
        if not gen.response_ended:
            return
        if self._delivery_complete(gen):
            self._settle_generation(gen)
            return
        self._start_settle_watchdog(gen)

    def _start_settle_watchdog(self, gen: _ResponseGeneration) -> None:
        if gen.settle_watchdog is not None:
            return
        gen.settle_watchdog = asyncio.create_task(
            self._settle_watchdog_task(gen),
            name=f"deepslate.settle_watchdog.turn_{gen.turn_id}",
        )

    async def _settle_watchdog_task(self, gen: _ResponseGeneration) -> None:
        try:
            while True:
                bytes_per_second = (gen.audio_sample_rate or 24000) * (gen.audio_channels or 1) * 2
                bytes_seen = gen.audio_bytes
                played_before = gen.last_audio_bytes_played
                unplayed = max(bytes_seen - played_before, 0)

                await asyncio.sleep(unplayed / bytes_per_second + SETTLE_GRACE_PERIOD)

                if self._generations.get(gen.turn_id) is not gen:
                    return
                if self._delivery_complete(gen):
                    logger.debug(
                        "settling turn after full playback", extra={"turn_id": gen.turn_id}
                    )
                    self._settle_generation(gen)
                    return
                if gen.audio_bytes > bytes_seen or gen.last_audio_bytes_played != played_before:
                    continue

                if bool(gen.raw_text) and not self._text_fully_spoken(gen):
                    logger.warning(
                        "settling turn with an incomplete live transcript, speech progress stalled",
                        extra={
                            "turn_id": gen.turn_id,
                            "spoken_chars": len(gen.spoken_text),
                            "total_chars": len(gen.raw_text),
                            "audio_bytes_played": gen.last_audio_bytes_played,
                            "audio_bytes": gen.audio_bytes,
                        },
                    )
                else:
                    logger.debug(
                        "settling turn on playback watchdog",
                        extra={
                            "turn_id": gen.turn_id,
                            "audio_bytes_played": gen.last_audio_bytes_played,
                            "audio_bytes": gen.audio_bytes,
                        },
                    )
                self._settle_generation(gen)
                return
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception(
                "settle watchdog failed, settling turn", extra={"turn_id": gen.turn_id}
            )
            self._settle_generation(gen)

    def _settle_generation(self, gen: _ResponseGeneration, *, cancelled: bool = False) -> None:
        if (watchdog := gen.settle_watchdog) is not None:
            gen.settle_watchdog = None
            if watchdog is not asyncio.current_task():
                watchdog.cancel()
        if self._generations.get(gen.turn_id) is not gen:
            return
        if not gen.text_ch.closed:
            if gen.audio_transcript == "":
                gen.text_ch.send_nowait("")
            gen.text_ch.close()
        gen.audio_ch.close()
        gen.function_ch.close()
        gen.message_ch.close()
        del self._generations[gen.turn_id]
        self._emit_generation_metrics(gen, cancelled=cancelled)

    def _emit_generation_metrics(self, gen: _ResponseGeneration, *, cancelled: bool) -> None:
        now = time.time()
        duration = now - gen.created_timestamp
        ttft = (
            gen.first_token_timestamp - gen.created_timestamp
            if gen.first_token_timestamp is not None
            else -1.0
        )

        self.emit(
            "metrics_collected",
            RealtimeModelMetrics(
                label=self._realtime_model.label,
                request_id=gen.response_id,
                timestamp=gen.created_timestamp,
                duration=duration,
                ttft=ttft,
                cancelled=cancelled,
                input_token_details=RealtimeModelMetrics.InputTokenDetails(),
                output_token_details=RealtimeModelMetrics.OutputTokenDetails(),
                metadata=self._metadata(),
            ),
        )

    def _metadata(self) -> Metadata:
        return Metadata(
            model_name=self._realtime_model.model,
            model_provider=self._realtime_model.provider,
        )

    def _report_connection_acquired(self, acquire_time: float) -> None:
        self.emit(
            "metrics_collected",
            RealtimeModelMetrics(
                label=self._realtime_model.label,
                request_id="",
                timestamp=time.time(),
                acquire_time=acquire_time,
                input_token_details=RealtimeModelMetrics.InputTokenDetails(),
                output_token_details=RealtimeModelMetrics.OutputTokenDetails(),
                metadata=self._metadata(),
            ),
        )

    def _report_session_duration(self) -> None:
        self.emit(
            "metrics_collected",
            RealtimeModelMetrics(
                label=self._realtime_model.label,
                request_id="",
                timestamp=time.time(),
                session_duration=time.monotonic() - self._session_start_time,
                input_token_details=RealtimeModelMetrics.InputTokenDetails(),
                output_token_details=RealtimeModelMetrics.OutputTokenDetails(),
                metadata=self._metadata(),
            ),
        )
