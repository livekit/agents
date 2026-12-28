from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

from livekit import rtc

from ..log import logger
from ..types import NOT_GIVEN, NotGivenOr, TimedString
from ..utils import aio, is_given, shortuuid
from .chat_context import ChatContext, ChatMessage, FunctionCall
from .delegation import DelegationDetectionOptions
from .duplex import (
    DuplexAudioFrame,
    DuplexCapabilities,
    DuplexModel,
    DuplexOutputTranscriptDelta,
    DuplexSession,
)
from .realtime import (
    GenerationCreatedEvent,
    InputTranscriptionCompleted,
    MessageGeneration,
    RealtimeCapabilities,
    RealtimeError,
    RealtimeModel,
    RealtimeModelError,
    RealtimeSession,
)
from .tool_context import Tool, ToolChoice, ToolContext
from .utils import compute_chat_ctx_diff

# a floor this low is digital silence; it keeps the gate's ratios finite when a model emits zeros
_SILENCE_FLOOR = 1e-4

# transcript is text the model says it spoke; when no sound ever opens a burst for it, this much
# audio later it is emitted as a text-only generation rather than lost. audio is never held for it
_UNCLAIMED_TRANSCRIPT_MS = 3000

# how long a requested reply waits for the model to start speaking before it counts as declined
_REPLY_TIMEOUT = 10.0

# a provider may stop sending rather than stream its own silence; waiting out the frame in hand
# plus this long is the silence the gate never received
_AUDIO_TIMEOUT = 0.8

# how far ahead of its sound a fragment is handed over: span labels sit about a frame early
# against the audible onset, and text a little early reads better than late
_ATTACH_LEAD_MS = 300


class AudioGate(Protocol):
    """Decides which frames of the model's output carry speech worth playing."""

    def update(self, frame: rtc.AudioFrame) -> bool:
        """True while the frame belongs to an open burst of output."""
        ...

    def deactivate(self) -> None:
        """End the open burst, keeping whatever has been learned about the model."""
        ...


class FixedGate:
    """Opens on output that stands out from a silence the plugin already knows."""

    def __init__(
        self,
        silence: float,
        *,
        activation_ratio: float = 3.0,
        deactivation_ratio: float = 1.8,
        min_silence_duration: float = 0.5,
    ) -> None:
        self._floor = max(silence, _SILENCE_FLOOR)
        self._activation_ratio = activation_ratio
        self._deactivation_ratio = deactivation_ratio
        self._min_silence_duration = min_silence_duration
        self._open = False
        self._quiet = 0.0

    def deactivate(self) -> None:
        self._open = False
        self._quiet = 0.0

    def update(self, frame: rtc.AudioFrame) -> bool:
        samples = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(np.square(samples)))) / 32768.0 if samples.size else 0.0

        if not self._open:
            if rms > self._floor * self._activation_ratio:
                self._open = True
                self._quiet = 0.0
        elif rms < self._floor * self._deactivation_ratio:
            self._quiet += frame.duration
            if self._quiet >= self._min_silence_duration:
                self._open = False
        else:
            self._quiet = 0.0

        return self._open


class AdaptiveNoiseGate:
    """Opens on output that stands out from the model's own silence.

    The floor is the quietest ``min_silence_duration`` stretch the model produced while it was
    not speaking, within ``window``: speech never raises it, and no single frame defines it.
    Thresholds are ratios against it and durations count audio rather than wall clock, so one
    set of defaults ports across providers, frame sizes and networks.
    """

    def __init__(
        self,
        *,
        activation_ratio: float = 3.0,
        deactivation_ratio: float = 1.8,
        min_silence_duration: float = 0.5,
        window: float = 10.0,
    ) -> None:
        self._activation_ratio = activation_ratio
        self._deactivation_ratio = deactivation_ratio
        self._min_silence_duration = min_silence_duration
        self._window = window
        self._history: deque[tuple[float, float]] = deque()
        self._history_duration = 0.0
        self._stretch_sum = 0.0
        self._stretch_duration = 0.0
        self._open = False
        self._quiet = 0.0

    def deactivate(self) -> None:
        self._open = False
        self._quiet = 0.0

    def update(self, frame: rtc.AudioFrame) -> bool:
        samples = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(np.square(samples)))) / 32768.0 if samples.size else 0.0

        if not self._open:
            # only silence teaches the floor, and only a whole stretch of it
            self._stretch_sum += rms * frame.duration
            self._stretch_duration += frame.duration
            if self._stretch_duration >= self._min_silence_duration:
                mean = self._stretch_sum / self._stretch_duration
                self._history.append((mean, self._stretch_duration))
                self._history_duration += self._stretch_duration
                self._stretch_sum = self._stretch_duration = 0.0
                while self._history_duration > self._window and len(self._history) > 1:
                    self._history_duration -= self._history.popleft()[1]

        if self._history:
            floor = min(level for level, _ in self._history)
        elif self._stretch_duration:
            floor = self._stretch_sum / self._stretch_duration
        else:
            floor = rms
        floor = max(floor, _SILENCE_FLOOR)

        if not self._open:
            if rms > floor * self._activation_ratio:
                self._open = True
                self._quiet = 0.0
        elif rms < floor * self._deactivation_ratio:
            self._quiet += frame.duration
            if self._quiet >= self._min_silence_duration:
                self._open = False
        else:
            self._quiet = 0.0

        return self._open


@dataclass
class _Burst:
    """One stretch of audible model output, presented to the framework as a generation.

    It forwards the audio as it arrives and attaches each transcript fragment once its sound is
    reached, placed on the forwarded audio for the synchronizer.
    """

    id: str
    message_ch: aio.Chan[MessageGeneration]
    function_ch: aio.Chan[FunctionCall]
    text_ch: aio.Chan[str]
    audio_ch: aio.Chan[rtc.AudioFrame]
    audio_start_ms: int
    """Where on the adapter's audio clock the burst opened."""
    heard_ms: int
    """The adapter's audio clock after the last frame the burst forwarded."""
    anchor_ms: int | None = None
    """Span clock minus audio clock, fixed by the first fragment: the sound that opened the gate
    and the oldest unclaimed fragment describe the same moment."""
    opened_at: float = field(default_factory=time.time)
    abandoned: bool = False
    """Interrupted by the framework, which no longer reads it; its sound plays out unheard."""
    transcript: str = ""
    _last_annotation: float = 0.0

    def attach(self, fragment: DuplexOutputTranscriptDelta) -> None:
        self.transcript += fragment.text
        text: str = fragment.text
        if fragment.start_ms is not None and self.anchor_ms is not None:
            # placed on the forwarded audio so the synchronizer paces against real speech; the
            # annotations never go backwards, since it indexes them by time
            offset = self.anchor_ms + self.audio_start_ms
            start = max(self._last_annotation, (fragment.start_ms - offset) / 1000)
            end = (
                max(start, (fragment.end_ms - offset) / 1000)
                if fragment.end_ms is not None
                else None
            )
            self._last_annotation = start if end is None else end
            text = TimedString(
                fragment.text, start_time=start, end_time=NOT_GIVEN if end is None else end
            )
        if not self.text_ch.closed:
            self.text_ch.send_nowait(text)

    def close(self) -> ChatMessage | None:
        """End the generation; returns what it said, if anything."""
        if not self.text_ch.closed:
            self.text_ch.close()
        if not self.audio_ch.closed:
            self.audio_ch.close()
        self.function_ch.close()
        self.message_ch.close()
        if self.transcript:
            # under the id and time the framework will use for it, so a context update matches
            return ChatMessage(
                id=self.id,
                role="assistant",
                content=[self.transcript],
                created_at=self.opened_at,
            )
        return None


class DuplexRealtimeAdapter(RealtimeModel):
    """Runs a :class:`DuplexModel` inside an ``AgentSession``.

    Segments the model's continuous output into generations and presents them as an ordinary
    ``RealtimeSession``; output the model never transcribes still plays, it just has no chat item.
    """

    def __init__(
        self,
        duplex_model: DuplexModel,
        *,
        gate: Callable[[], AudioGate] | None = None,
        audio_timeout: float = _AUDIO_TIMEOUT,
        pause_after_inactivity: float | None = None,
    ) -> None:
        """Run a duplex model as an ordinary realtime session.

        Args:
            duplex_model: The model to wrap.
            gate: Decides which output frames carry speech. Defaults to the model's own gate,
                or an adaptive one that learns the model's silence.
            audio_timeout: How long to wait for the next frame before the output counts as
                finished, for a provider that stops sending rather than streaming its silence.
            pause_after_inactivity: Seconds of inactivity before the model pauses.
                Defaults to None (disabled). LiveKit uses local speech detection
                to resume the model. The next reply may take longer.
        """
        caps: DuplexCapabilities = duplex_model.capabilities
        if pause_after_inactivity is not None:
            if (
                isinstance(pause_after_inactivity, bool)
                or not 0 < pause_after_inactivity < math.inf
            ):
                raise ValueError("pause_after_inactivity must be a positive number of seconds")
            if not caps.supports_inactivity_pause:
                raise ValueError(f"{duplex_model.model} does not support pause_after_inactivity")
        self._pause_after_inactivity = pause_after_inactivity
        super().__init__(
            capabilities=RealtimeCapabilities(
                message_truncation=False,
                turn_detection=True,
                user_transcription=caps.user_transcription,
                auto_tool_reply_generation=caps.auto_tool_reply_generation,
                eager_tool_outputs=caps.eager_tool_outputs,
                audio_output=True,
                manual_function_calls=False,
                supports_overlapping_speech=True,
                mutable_chat_context=caps.mutable_chat_context,
                mutable_instructions=caps.mutable_instructions,
                mutable_tools=caps.mutable_tools,
                per_response_tool_choice=False,
                supports_say=False,
            )
        )
        self._duplex_model = duplex_model
        self._gate = gate
        self._audio_timeout = audio_timeout

    @property
    def pause_after_inactivity(self) -> float | None:
        """Seconds of inactivity before the model pauses, or None to keep it connected."""
        return self._pause_after_inactivity

    @property
    def duplex_model(self) -> DuplexModel:
        return self._duplex_model

    @property
    def model(self) -> str:
        return self._duplex_model.model

    @property
    def provider(self) -> str:
        return self._duplex_model.provider

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        # turn detection is inherent to a duplex model, so it is never asked to be off
        gate = (
            self._gate() if self._gate else self._duplex_model.audio_gate()
        ) or AdaptiveNoiseGate()
        return _DuplexRealtimeSession(self, self._duplex_model.session(), gate, self._audio_timeout)

    async def aclose(self) -> None:
        await self._duplex_model.aclose()


class _DuplexRealtimeSession(RealtimeSession):
    def __init__(
        self,
        adapter: DuplexRealtimeAdapter,
        duplex: DuplexSession,
        gate: AudioGate,
        audio_timeout: float,
    ) -> None:
        super().__init__(adapter)
        self._duplex = duplex
        self._gate = gate
        self._burst: _Burst | None = None
        # the last burst to place words on its sound: its anchor tells text for audio it already
        # played from the words of the next utterance
        self._last_burst: _Burst | None = None
        self._audio_timeout = audio_timeout
        # the adapter's clock: output audio heard so far, which arrives at playback pace
        self._audio_ms = 0
        # the model's words waiting for the sound that carries them, and since when
        self._fragments: deque[DuplexOutputTranscriptDelta] = deque()
        self._waiting_since_ms = 0
        self._last_output_at = 0.0
        # user_initiated has to be settled before a burst's event goes out, or the framework
        # schedules it as a turn of the model's own as well
        self._pending_reply: asyncio.Future[GenerationCreatedEvent] | None = None
        # the tool_choice the framework last set; one that forces a call makes a lone call a reply
        self._tool_choice: ToolChoice | None = None
        # the conversation as the framework sees it: the adapter names every message, so this is
        # what a context update diffs against, and only what is new reaches the model
        self._chat_ctx = ChatContext.empty()
        self._agent_busy: Callable[[], bool] | None = None
        if adapter.pause_after_inactivity is not None:
            from ._duplex_idle import _DuplexIdle

            duplex._duplex_idle = _DuplexIdle(
                duplex,
                pause_after_inactivity=adapter.pause_after_inactivity,
                busy=self._busy,
            )
            duplex.on("_delegated_response", duplex._duplex_idle.activity)
            duplex.on("function_call", duplex._duplex_idle.activity)
            duplex.on("input_audio_transcription_completed", duplex._duplex_idle.activity)
        self._audio_input = duplex._duplex_idle or duplex

        duplex.on("transcript_delta", self._on_transcript_delta)
        duplex.on("function_call", self._on_function_call)
        duplex.on("session_reconnected", self._on_session_reconnected)
        duplex.on("input_audio_transcription_completed", self._on_input_transcription)
        duplex.on("input_speech_started", lambda ev: self.emit("input_speech_started", ev))
        duplex.on("input_speech_stopped", lambda ev: self.emit("input_speech_stopped", ev))
        duplex.on("metrics_collected", lambda ev: self.emit("metrics_collected", ev))
        duplex.on("delegation_created", lambda ev: self.emit("delegation_created", ev))
        duplex.on("_delegated_response", lambda ev: self.emit("_delegated_response", ev))
        duplex.on("error", lambda ev: self.emit("error", ev))

        self._segment_atask = asyncio.create_task(
            self._segment_task(), name="DuplexRealtimeSession.segment"
        )

    def _busy(self) -> bool:
        # If audio stopped, its clock cannot expire words still waiting for sound.
        if self._fragments and self._burst is None:
            if time.perf_counter() - self._last_output_at < _UNCLAIMED_TRANSCRIPT_MS / 1000:
                return True
            self._emit_as_text(len(self._fragments))
        return (
            self._burst is not None
            or (self._pending_reply is not None and not self._pending_reply.done())
            or self._duplex.background_work_running
            or (self._agent_busy is not None and self._agent_busy())
        )

    def _on_model_output(self) -> None:
        if idle := self._duplex._duplex_idle:
            self._last_output_at = time.perf_counter()
            idle.activity()

    async def _segment_task(self) -> None:
        def _on_timeout() -> None:
            # the provider stopped sending, and that absence is silence too
            self._close_burst()

        loop = asyncio.get_running_loop()
        idle_timeout: asyncio.TimerHandle | None = None
        try:
            async for f in self._duplex.audio_stream:
                if idle_timeout is not None:
                    idle_timeout.cancel()

                self._on_audio_frame(f)

                if self._burst is not None:
                    # from the end of the audio just handed over, not from its arrival
                    idle_timeout = loop.call_later(
                        self._audio_timeout + f.frame.duration, _on_timeout
                    )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # the session's only audio consumer, and the stream cannot be resumed: reporting it
            # keeps a live session from going permanently silent
            logger.exception("duplex audio stream failed")
            self.emit(
                "error",
                RealtimeModelError(
                    timestamp=time.time(),
                    label=self._duplex.duplex_model.label,
                    error=e,
                    recoverable=False,
                ),
            )
        finally:
            if idle_timeout is not None:
                idle_timeout.cancel()
            # the stream is over, so no sound will reach the words still waiting: they belong to
            # the burst in flight, or go out as text on their own rather than be lost
            if (burst := self._burst) is not None:
                self._attach_fragments(burst)
                while self._fragments:
                    burst.attach(self._fragments.popleft())
            self._close_burst()
            if self._fragments:
                self._emit_as_text(len(self._fragments))

    def _on_audio_frame(self, f: DuplexAudioFrame) -> None:
        if f.start_ms is not None:
            self._audio_ms = f.start_ms
        # the gate is the one boundary: a burst is open exactly while the model is audibly
        # producing output, its own pauses inside an utterance included
        if self._gate.update(f.frame):
            burst = self._burst = self._burst or self._open_burst()
            if not burst.audio_ch.closed:
                burst.audio_ch.send_nowait(f.frame)
            self._audio_ms += round(f.frame.duration * 1000)
            burst.heard_ms = self._audio_ms
            self._attach_fragments(burst)
            return

        self._audio_ms += round(f.frame.duration * 1000)
        if self._burst is not None:
            self._close_burst()
        elif (
            self._fragments and self._audio_ms - self._waiting_since_ms >= _UNCLAIMED_TRANSCRIPT_MS
        ):
            logger.error(
                "duplex transcript outlived the audio it describes",
                extra={"lk.pii.transcript": "".join(f.text for f in self._fragments)},
            )
            self._emit_as_text(len(self._fragments))

    def _open_burst(
        self, *, kind: Literal["speech", "text", "tool"] = "speech", resolves_reply: bool = False
    ) -> _Burst:
        burst = _Burst(
            id=shortuuid("item_"),
            message_ch=aio.Chan(),
            function_ch=aio.Chan(),
            text_ch=aio.Chan(),
            audio_ch=aio.Chan(),
            audio_start_ms=self._audio_ms,
            heard_ms=self._audio_ms,
        )
        ev = GenerationCreatedEvent(
            message_stream=burst.message_ch,
            function_stream=burst.function_ch,
            user_initiated=False,
            response_id=burst.id,
        )
        # the model answers on the one stream it has, so speech opening is the reply asked for; a
        # call on its own is not unless the ask forced one, nor is text for sound already played:
        # the speech that follows is
        if (
            (kind == "speech" or resolves_reply)
            and self._pending_reply is not None
            and not self._pending_reply.done()
        ):
            ev.user_initiated = True
            self._pending_reply.set_result(ev)
        self.emit("generation_created", ev)
        if kind != "tool":
            modalities: asyncio.Future[list[Literal["text", "audio"]]] = asyncio.Future()
            modalities.set_result(["audio", "text"])
            burst.message_ch.send_nowait(
                MessageGeneration(
                    message_id=burst.id,
                    text_stream=burst.text_ch,
                    audio_stream=burst.audio_ch,
                    modalities=modalities,
                )
            )
        return burst

    def _close_burst(self) -> None:
        burst, self._burst = self._burst, None
        # the gate never stays open past the burst it opened, so the next one opens on sound again
        self._gate.deactivate()
        if burst is not None:
            # words that arrived after the last frame still describe its sound
            self._attach_fragments(burst)
            if (message := burst.close()) is not None:
                self._chat_ctx.insert(message)
            self._on_model_output()
        self._waiting_since_ms = self._audio_ms

    def _attach_fragments(self, burst: _Burst) -> None:
        # the first fragment anchors the span clock to the audio clock; a later one is due when
        # the audio reaches its span, and one this burst never reaches waits for the next
        while self._fragments:
            fragment = self._fragments[0]
            if fragment.start_ms is not None:
                if burst.anchor_ms is None:
                    burst.anchor_ms = fragment.start_ms - burst.audio_start_ms
                    self._last_burst = burst
                if fragment.start_ms - burst.anchor_ms > burst.heard_ms + _ATTACH_LEAD_MS:
                    break
            burst.attach(self._fragments.popleft())

    def _on_transcript_delta(self, ev: DuplexOutputTranscriptDelta) -> None:
        if not self._fragments:
            self._waiting_since_ms = self._audio_ms
        self._fragments.append(ev)
        self._on_model_output()
        # words for sound the last burst already played go out at once, as text on their own,
        # rather than wait for the next sound and be taken for its words
        last = self._last_burst
        if last is None or last is self._burst or last.anchor_ms is None:
            return
        late = 0
        for fragment in self._fragments:
            if fragment.start_ms is None or fragment.start_ms - last.anchor_ms > last.heard_ms:
                break
            late += 1
        if late:
            self._emit_as_text(late)

    def _emit_as_text(self, count: int) -> None:
        """Hands the oldest ``count`` waiting fragments over as a generation of text alone."""
        burst = self._open_burst(kind="text")
        for _ in range(count):
            burst.attach(self._fragments.popleft())
        if (message := burst.close()) is not None:
            self._chat_ctx.insert(message)

    def _on_input_transcription(self, ev: InputTranscriptionCompleted) -> None:
        if ev.is_final:
            self._chat_ctx.insert(
                ChatMessage(
                    id=ev.item_id,
                    role="user",
                    content=[ev.transcript],
                    transcript_confidence=ev.confidence if ev.confidence is not None else 1.0,
                    created_at=ev.turn_started_at
                    if ev.turn_started_at is not None
                    else time.time(),
                )
            )
        self.emit("input_audio_transcription_completed", ev)

    def _on_function_call(self, call: FunctionCall) -> None:
        self._chat_ctx.insert(call)
        # a call joins the burst in flight so the tool runs while the model talks; alone, it is a
        # generation of its own, over as soon as it is delivered
        if self._burst is not None and not self._burst.abandoned:
            self._burst.function_ch.send_nowait(call)
            return
        # under a tool_choice that forces a call, the call is the reply: the speech it leads to
        # needs the tool's result, which would otherwise queue behind the ask it answers
        tool_choice = self._tool_choice
        forced = (tool_choice == "required" and call.name in self._duplex.tools.function_tools) or (
            isinstance(tool_choice, dict) and tool_choice["function"]["name"] == call.name
        )
        burst = self._open_burst(kind="tool", resolves_reply=forced)
        burst.function_ch.send_nowait(call)
        burst.close()

    def _on_session_reconnected(self, ev: object) -> None:
        # a dropped connection never delivers the rest of a burst, the sound its waiting words
        # describe, or the reply it was asked for
        self._fragments.clear()
        self._close_burst()
        self._last_burst = None
        # A request that woke the provider belongs to the new connection.
        if not self._duplex._paused_for_inactivity:
            self._fail_pending_reply("the session reconnected before the model replied")
        self.emit("session_reconnected", ev)

    # RealtimeSession

    @property
    def duplex_session(self) -> DuplexSession:
        """The wrapped session, for provider-specific events the adapter does not forward."""
        return self._duplex

    @property
    def chat_ctx(self) -> ChatContext:
        return self._chat_ctx.copy()

    @property
    def tools(self) -> ToolContext:
        return self._duplex.tools

    @property
    def background_work_running(self) -> bool:
        return self._duplex.background_work_running

    async def _update_session(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        chat_ctx: NotGivenOr[ChatContext] = NOT_GIVEN,
        tools: NotGivenOr[list[Tool]] = NOT_GIVEN,
    ) -> None:
        # as one unit: an immutable configuration must be complete before the first outbound event
        if is_given(chat_ctx):
            chat_ctx = chat_ctx.copy(exclude_handoff=True, exclude_config_update=True)
            self._chat_ctx = chat_ctx.copy()
        try:
            await self._duplex._update_session(
                instructions=instructions, chat_ctx=chat_ctx, tools=tools
            )
        except BaseException:
            # a session that cannot be configured is unusable, and a session whose start failed is
            # never closed by the framework: nothing else would stop what session() has started
            await self.aclose()
            raise

    async def update_instructions(self, instructions: str) -> None:
        await self._duplex._update_instructions(instructions)

    async def _send_unheard_results_note(self, chat_ctx: ChatContext, note: str) -> None:
        # a duplex model keeps its own context and takes the note on its own channel
        self._duplex._send_unheard_results_note(note)

    async def update_chat_ctx(self, chat_ctx: ChatContext) -> None:
        from ..voice.generation import remove_instructions

        chat_ctx = chat_ctx.copy(exclude_handoff=True, exclude_config_update=True)
        remove_instructions(chat_ctx)
        diff = compute_chat_ctx_diff(self._chat_ctx, chat_ctx)
        # the framework records the model's speech as it was played, which may be less than what
        # the model said; anything else it edits or removes, the model has already been told
        if edited := [
            item_id
            for item_id in diff.to_remove + [item_id for _, item_id in diff.to_update]
            if not isinstance(item := self._chat_ctx.get_by_id(item_id), ChatMessage)
            or item.role != "assistant"
        ]:
            logger.warning(
                "duplex context is append-only; the model keeps what it has been told",
                extra={"item_ids": edited},
            )
        if new_items := [
            item for _, item_id in diff.to_create if (item := chat_ctx.get_by_id(item_id))
        ]:
            await self._duplex._append_items(new_items)
        self._chat_ctx = chat_ctx

    async def update_tools(self, tools: list[Tool]) -> None:
        await self._duplex._update_tools(tools)

    def update_options(self, *, tool_choice: NotGivenOr[ToolChoice | None] = NOT_GIVEN) -> None:
        if is_given(tool_choice):
            self._tool_choice = tool_choice
        self._duplex._update_options(tool_choice=tool_choice)

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        self._audio_input.push_audio(frame)

    def push_video(self, frame: rtc.VideoFrame) -> None:
        idle = self._duplex._duplex_idle
        if idle is not None and not idle.accepting_audio:
            return
        self._duplex.push_video(frame)

    def generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[Tool]] = NOT_GIVEN,
    ) -> asyncio.Future[GenerationCreatedEvent]:
        fut: asyncio.Future[GenerationCreatedEvent] = asyncio.Future()

        def ask() -> None:
            if fut.done():
                return
            try:
                self._duplex._generate_reply(
                    instructions=instructions, tool_choice=tool_choice, tools=tools
                )
            except RealtimeError as e:
                fut.set_exception(e)

        idle = self._duplex._duplex_idle
        if (
            idle is not None
            and type(self._duplex)._generate_reply is not DuplexSession._generate_reply
        ):
            idle.commit_audio(ask)
        else:
            # A model that decides for itself must reject the request without waking.
            ask()
        if fut.done():
            return fut

        # the reply is the next speech to open; asking is a request the model may never answer
        self._fail_pending_reply("a newer ask superseded this one")
        self._pending_reply = fut

        def _on_timeout() -> None:
            if not fut.done():
                fut.set_exception(RealtimeError("the model did not start speaking when asked"))

        timeout = asyncio.get_running_loop().call_later(_REPLY_TIMEOUT, _on_timeout)
        fut.add_done_callback(lambda _: timeout.cancel())
        return fut

    def commit_audio(self) -> None:
        if self._duplex._duplex_idle is not None:
            self._duplex._duplex_idle.commit_audio()

    def clear_audio(self) -> None:
        if self._duplex._duplex_idle is not None:
            self._duplex._duplex_idle.clear_audio()

    def interrupt(self) -> None:
        # barge-in is the model's own and cannot be cancelled, but the framework stops reading
        # the burst in flight, so a call arriving later must not join it
        if self._burst is not None:
            self._burst.abandoned = True

    def delegate(self, instructions: str | None = None) -> None:
        self._duplex.delegate(instructions)

    @property
    def _delegation_detection(self) -> DelegationDetectionOptions | None:
        return self._duplex._delegation_detection

    def truncate(
        self,
        *,
        message_id: str,
        modalities: list[Literal["text", "audio"]],
        audio_end_ms: int,
        audio_transcript: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        pass  # the model owns its output timeline

    def _fail_pending_reply(self, reason: str) -> None:
        # the framework's reply task handles RealtimeError; a cancelled future would end it
        if self._pending_reply is not None and not self._pending_reply.done():
            self._pending_reply.set_exception(RealtimeError(reason))

    async def aclose(self) -> None:
        await (await self._release_and_close())

    async def _release_and_close(self) -> asyncio.Future[None]:
        await aio.cancel_and_wait(self._segment_atask)
        self._close_burst()
        self._fail_pending_reply("the session closed before the model replied")
        return await self._duplex._release_and_close()
