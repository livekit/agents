from __future__ import annotations

import asyncio
import functools
import json
import time
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from opentelemetry import trace

from livekit import rtc

from .. import llm, utils
from ..llm import (
    ChatChunk,
    ChatContext,
    CompletionUsage,
    StopResponse,
    ToolContext,
    ToolError,
    utils as llm_utils,
)
from ..llm.chat_context import DYNAMIC_INSTRUCTIONS_MESSAGE_ID, Instructions
from ..llm.delegation import _DelegatedResponse
from ..log import _exception_log_fields, logger
from ..telemetry import gen_ai as gen_ai_telemetry, input_delta, otel_metrics, trace_types, tracer
from ..types import (
    USERDATA_TIMED_TRANSCRIPT,
    USERDATA_TTS_STARTED_TIME,
    FlushSentinel,
    NotGivenOr,
)
from ..utils import aio
from ..utils.aio import itertools
from . import io
from .speech_handle import SpeechHandle
from .tool_executor import _build_executor_map, _RunningTasks
from .transcription.text_transforms import _apply_text_transforms

if TYPE_CHECKING:
    from .agent import Agent, ModelSettings
    from .agent_session import AgentSession
    from .transcription.text_transforms import TextTransforms


@runtime_checkable
class _ACloseable(Protocol):
    async def aclose(self) -> Any: ...


@dataclass
class _LLMGenerationData:
    text_ch: aio.Chan[str | FlushSentinel]
    function_ch: aio.Chan[llm.FunctionCall]
    generated_text: str = ""
    generated_functions: list[llm.FunctionCall] = field(default_factory=list)
    text_len_before_call: dict[str, int] = field(default_factory=dict)
    """``FunctionCall.id`` -> length of the text generated up to that call"""
    generated_extra: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: utils.shortuuid("item_"))
    started_fut: asyncio.Future[None] = field(default_factory=asyncio.Future)
    started_at: float | None = None
    ttft: float | None = None
    tps: float | None = None


# output for an injected in-progress tool call, phrased so the model waits instead of
# re-issuing the call.
_RUNNING_TOOL_PLACEHOLDER = "The tool call is still in progress."
# extra flag marking an injected pair so it can be stripped before the ctx is forwarded.
_RUNNING_PLACEHOLDER_KEY = "__lk_running_placeholder__"
# first update of a tool an interrupted turn stopped waiting for; a model that can still call
# tools, such as GPT-Live's backend, otherwise calls the tool again
_RELEASED_TOOL_TEMPLATE = (
    "{message} It keeps running in the background, and its result will be delivered to you "
    "automatically when it finishes. Do not call `{function_name}` again, and do not guess its "
    "result."
)


def _inject_running_tool_calls(
    chat_ctx: ChatContext,
    running_calls: Iterable[llm.FunctionCall],
    *,
    placeholder: str = _RUNNING_TOOL_PLACEHOLDER,
) -> None:
    """Add a flagged in-progress pair for each running tool call missing from ``chat_ctx``
    so the model won't re-issue an in-flight call. Mutates in place; strip the pairs with
    :func:`_strip_running_tool_calls` before the ctx is persisted or forwarded."""
    existing = {
        item.call_id
        for item in chat_ctx.items
        if item.type in ("function_call", "function_call_output")
    }
    for fnc_call in running_calls:
        if fnc_call.call_id in existing:
            continue
        existing.add(fnc_call.call_id)
        # copy so the executor's live FunctionCall stays unflagged. The pair gets ids of its
        # own, stable across turns: telemetry tells items apart by id, so the pair matches
        # itself while the tool runs and is never mistaken for the real call once it ends
        call = fnc_call.model_copy(
            update={
                "id": f"{fnc_call.id}_running",
                "extra": {**fnc_call.extra, _RUNNING_PLACEHOLDER_KEY: True},
            }
        )
        chat_ctx.insert(
            [
                call,
                llm.FunctionCallOutput(
                    id=f"{fnc_call.id}_running_output",
                    call_id=fnc_call.call_id,
                    name=fnc_call.name,
                    output=placeholder,
                    is_error=False,
                    created_at=fnc_call.created_at,
                ),
            ]
        )


def _strip_assistant_markup(chat_ctx: ChatContext) -> None:
    """Remove expressive TTS markup from past assistant messages, in place.

    Called when a turn runs with expressive off (toggled off via
    ``session.update_options``, an agent-level override, or a handoff to a TTS
    without a markup dialect): tags left in history would few-shot the LLM into
    emitting markup that nothing downstream converts or strips, so an unsupported
    tag would reach the TTS as literal text and be spoken. Mutates the stored
    history: once a turn runs with expressive off, prior turns' markup is gone
    even if expressive is re-enabled later (the re-injected instructions carry
    the style examples instead).
    """
    from ..tts._provider_format import strip_all_markup

    for item in chat_ctx.items:
        if item.type != "message" or item.role != "assistant":
            continue
        # markup is XML-only here: strip_all_markup leaves square-bracket spans alone
        if not any(isinstance(c, str) and "<" in c for c in item.content):
            continue
        item.content = [strip_all_markup(c) if isinstance(c, str) else c for c in item.content]


def _strip_running_tool_calls(chat_ctx: ChatContext) -> None:
    """Remove the pairs added by :func:`_inject_running_tool_calls`, keeping everything
    else (e.g. items a custom ``llm_node`` added)."""
    flagged = {
        item.call_id
        for item in chat_ctx.items
        if item.type == "function_call" and item.extra.get(_RUNNING_PLACEHOLDER_KEY)
    }
    if not flagged:
        return
    chat_ctx.items[:] = [
        item
        for item in chat_ctx.items
        if not (item.type in ("function_call", "function_call_output") and item.call_id in flagged)
    ]


def perform_llm_inference(
    *,
    node: io.LLMNode,
    chat_ctx: ChatContext,
    tool_ctx: ToolContext,
    model_settings: ModelSettings,
    model: str | None = None,
    provider: str | None = None,
) -> tuple[asyncio.Task[bool], _LLMGenerationData]:
    text_ch = aio.Chan[str | FlushSentinel]()
    function_ch = aio.Chan[llm.FunctionCall]()
    data = _LLMGenerationData(text_ch=text_ch, function_ch=function_ch)
    llm_task = asyncio.create_task(
        _llm_inference_task(node, chat_ctx, tool_ctx, model_settings, data, model, provider)
    )
    llm_task.add_done_callback(lambda _: text_ch.close())
    llm_task.add_done_callback(lambda _: function_ch.close())

    def _cleanup(_: asyncio.Task[bool]) -> None:
        if not data.started_fut.done():
            data.started_fut.set_result(None)

    llm_task.add_done_callback(_cleanup)

    return llm_task, data


def perform_direct_tool_calls(
    tool_calls: Mapping[str, Mapping[str, Any]],
) -> tuple[asyncio.Task[bool], _LLMGenerationData]:
    """Stand in for an LLM step whose whole output is calls to ``tool_calls``.

    ``tool_calls`` maps each tool name to its arguments. No request is made and no
    ``llm_node`` span is recorded, so the calls reach the tool executor the way an LLM's
    do without being attributed to the LLM.
    """
    data = _LLMGenerationData(text_ch=aio.Chan(), function_ch=aio.Chan())
    for name, arguments in tool_calls.items():
        fnc_call = llm.FunctionCall(
            id=f"{data.id}/fnc_{len(data.generated_functions)}",
            call_id=utils.shortuuid("call_"),
            name=name,
            arguments=json.dumps(arguments),
        )
        data.generated_functions.append(fnc_call)
        data.function_ch.send_nowait(fnc_call)
    data.text_ch.close()
    data.function_ch.close()
    data.started_fut.set_result(None)

    async def _generated() -> bool:
        return True

    return asyncio.create_task(_generated()), data


@utils.log_exceptions(logger=logger)
@tracer.start_as_current_span("llm_node")
async def _llm_inference_task(
    node: io.LLMNode,
    chat_ctx: ChatContext,
    tool_ctx: ToolContext,
    model_settings: ModelSettings,
    data: _LLMGenerationData,
    model: str | None = None,
    provider: str | None = None,
) -> bool:
    start_time = time.perf_counter()
    data.started_at = start_time
    current_span = trace.get_current_span()
    data.started_fut.set_result(None)

    text_ch, function_ch = data.text_ch, data.function_ch
    tools = tool_ctx.flatten()

    # the input as this span records it: the full context, or only what was added since
    # the last committed generation when the session records with `input_delta`
    delta = input_delta.compute(input_delta.LLM_NODE, chat_ctx, current_span)

    if current_span.is_recording():
        attrs: dict[str, Any] = {
            trace_types.ATTR_CHAT_CTX: json.dumps(
                delta.chat_ctx.to_dict(
                    exclude_audio=True,
                    exclude_image=True,
                    exclude_timestamp=True,
                    exclude_metrics=True,
                )
            ),
            trace_types.ATTR_FUNCTION_TOOLS: list(tool_ctx.function_tools.keys()),
            trace_types.ATTR_PROVIDER_TOOLS: [
                type(tool).__name__ for tool in tool_ctx.provider_tools
            ],
            trace_types.ATTR_TOOL_SETS: [type(tool_set).__name__ for tool_set in tool_ctx.toolsets],
        }
        current_span.set_attributes(attrs)
        input_delta.set_attributes(current_span, delta)

    # the GenAI inference attributes belong to the nested `llm_request` span, which is the
    # provider call the convention describes — setting them here as well would make a
    # backend summing gen_ai.usage.* report twice the calls and tokens. A custom node that
    # never builds an LLMStream has no such span, and records them here instead.
    inference_recorded = gen_ai_telemetry.track_inference_span(model=model, provider=provider)

    llm_node = node(chat_ctx, tools, model_settings)
    if asyncio.iscoroutine(llm_node):
        llm_node = await llm_node

    # store any updated tools, to ensure subsequent tool calls in the same turn (nested calls)
    # are using the newer tools.
    # tool_ctx here is ephemeral for this turn, and we allow manipulations.
    # _sync_flattened writes back flat edits while preserving Toolset grouping
    # (e.g. tool_ctx.toolsets stays intact for executor routing on handoff).
    tool_ctx._sync_flattened(tools)
    tools_snapshot = tools.copy()

    if isinstance(llm_node, str):
        data.generated_text = llm_node
        text_ch.send_nowait(llm_node)
        current_span.set_attribute(trace_types.ATTR_RESPONSE_TEXT, data.generated_text)
        _record_uninstrumented_inference(
            current_span,
            inference_recorded,
            delta,
            tools,
            data,
            streaming=False,
        )
        return True

    if not isinstance(llm_node, AsyncIterable):
        return False

    # forward llm stream to output channels
    usage: CompletionUsage | None = None
    first_content_at: float | None = None
    last_content_at = 0.0
    try:
        async for chunk in llm_node:
            # extract text content from either str or ChatChunk
            content: str | None = None
            generated = False

            if isinstance(chunk, str):
                content = chunk
                generated = bool(chunk)

            elif isinstance(chunk, ChatChunk):
                if chunk.usage is not None:
                    usage = chunk.usage
                if not chunk.delta:
                    continue

                generated = chunk.has_response()

                if chunk.delta.tool_calls:
                    for tool in chunk.delta.tool_calls:
                        if tool.type != "function":
                            continue

                        if (
                            tool_ctx.get_function_tool(tool.name) is None
                            and tools != tools_snapshot
                        ):
                            tool_ctx._sync_flattened(tools)
                            tools_snapshot = tools.copy()

                        fnc_call = llm.FunctionCall(
                            id=f"{data.id}/fnc_{len(data.generated_functions)}",
                            call_id=tool.call_id,
                            name=tool.name,
                            arguments=tool.arguments,
                            extra=tool.extra or {},
                        )
                        data.generated_functions.append(fnc_call)
                        # text in the call's own chunk counts as before it; the space after the
                        # last sentence doesn't, since it can be released with the next one
                        text_before = data.generated_text + (chunk.delta.content or "")
                        data.text_len_before_call[fnc_call.id] = len(text_before.rstrip())
                        function_ch.send_nowait(fnc_call)

                if chunk.delta.extra:
                    data.generated_extra.update(chunk.delta.extra)

                content = chunk.delta.content

            elif isinstance(chunk, FlushSentinel):
                text_ch.send_nowait(chunk)
                content = None
            else:
                logger.debug(
                    "ignored an unsupported LLM chunk",
                    extra={"chunk_type": type(chunk).__name__},
                )
                content = None

            if generated and data.ttft is None:
                data.ttft = time.perf_counter() - start_time

            # route text content to output channels
            if content:
                now = time.perf_counter()
                if first_content_at is None:
                    first_content_at = now
                last_content_at = now
                data.generated_text += content
                text_ch.send_nowait(content)
    except BaseException as exc:
        # a node that raises still made a request; without this it leaves no inference span
        _record_uninstrumented_inference(
            current_span, inference_recorded, delta, tools, data, error=exc
        )
        raise
    finally:
        if isinstance(llm_node, _ACloseable):
            await llm_node.aclose()

    if (
        usage is not None
        and first_content_at is not None
        and (streaming_window := last_content_at - first_content_at) > 0
    ):
        data.tps = usage.completion_tokens / streaming_window

    current_span.set_attribute(trace_types.ATTR_RESPONSE_TEXT, data.generated_text)
    current_span.set_attribute(
        trace_types.ATTR_RESPONSE_FUNCTION_CALLS,
        json.dumps(
            [fnc.model_dump(exclude={"type", "created_at"}) for fnc in data.generated_functions]
        ),
    )
    if data.ttft is not None:
        current_span.set_attribute(trace_types.ATTR_RESPONSE_TTFT, data.ttft)
    _record_uninstrumented_inference(
        current_span, inference_recorded, delta, tools, data, usage=usage
    )
    return True


def _record_uninstrumented_inference(
    span: trace.Span,
    inference_recorded: list[bool],
    delta: input_delta.InputDelta,
    tools: list[llm.Tool],
    data: _LLMGenerationData,
    *,
    usage: CompletionUsage | None = None,
    streaming: bool = True,
    error: BaseException | None = None,
) -> None:
    """Describe the node itself as the inference, for a custom ``llm_node``.

    An override may generate text without ever building an LLMStream — returning a plain
    str, streaming its own chunks, or calling a third-party engine — and then there is no
    nested ``llm_request`` span to carry the convention's attributes. When one was created,
    this stands down so the counts are not reported twice.

    Custom nodes without an LLMStream are left unattributed to the configured model.
    """
    if inference_recorded:
        return

    gen_ai_telemetry.set_request_attributes(
        span,
        operation=trace_types.GenAIOperationName.CHAT,
        stream=streaming,
        output_type=trace_types.GenAIOutputType.TEXT,
    )
    if error is not None:
        gen_ai_telemetry.set_error_type(span, error)
    finish_reason = gen_ai_telemetry.finish_reason_for(
        function_calls=data.generated_functions, interrupted=error is not None
    )
    gen_ai_telemetry.set_response_attributes(
        span, finish_reasons=[finish_reason], time_to_first_chunk=data.ttft
    )
    if span.is_recording() and gen_ai_telemetry.capture_content_enabled():
        gen_ai_telemetry.set_content_attributes(
            span,
            system_instructions=delta.system_instructions(),
            input_messages=delta.input_messages(),
            tool_definitions=gen_ai_telemetry.to_tool_definitions(tools),
            output_messages=gen_ai_telemetry.to_output_messages(
                text=data.generated_text,
                function_calls=data.generated_functions,
                finish_reason=finish_reason,
            ),
        )
    if usage is not None:
        gen_ai_telemetry.set_usage_attributes(span, usage)


@dataclass
class _TTSGenerationData:
    audio_ch: aio.Chan[rtc.AudioFrame]
    timed_texts_fut: asyncio.Future[aio.Chan[io.TimedString] | None]
    ttfb: float | None = None
    # perf_counter when the first text of this segment reached the TTS provider, as stamped
    # by the TTS stream itself; None when a custom tts_node publishes no stamp
    synthesis_started_at: float | None = None
    # the exception that ended the inference, e.g. a TTS that failed after its retries
    error: BaseException | None = None


def _time_to_first_sentence(
    llm_data: _LLMGenerationData, tts_data: _TTSGenerationData | None
) -> float | None:
    if llm_data.started_at is None or tts_data is None or tts_data.synthesis_started_at is None:
        return None
    return tts_data.synthesis_started_at - llm_data.started_at


def perform_tts_inference(
    *,
    node: io.TTSNode,
    input: AsyncIterable[str],
    model_settings: ModelSettings,
    text_transforms: Sequence[TextTransforms] | None,
    model: str | None = None,
    provider: str | None = None,
) -> tuple[asyncio.Task[bool], _TTSGenerationData]:
    audio_ch = aio.Chan[rtc.AudioFrame]()
    timed_texts_fut = asyncio.Future[aio.Chan[io.TimedString] | None]()
    data = _TTSGenerationData(audio_ch=audio_ch, timed_texts_fut=timed_texts_fut)

    tts_task = asyncio.create_task(
        _tts_inference_task(node, input, model_settings, data, text_transforms, model, provider)
    )

    def _inference_done(task: asyncio.Task[bool]) -> None:
        if not task.cancelled():
            # set before the audio channel closes, so the forwarder sees why it ended
            data.error = task.exception()

        if timed_texts_fut.done() and (timed_text_ch := timed_texts_fut.result()):
            timed_text_ch.close()

        audio_ch.close()

    tts_task.add_done_callback(_inference_done)

    return tts_task, data


@utils.log_exceptions(logger=logger)
@tracer.start_as_current_span("tts_node")
async def _tts_inference_task(
    node: io.TTSNode,
    input: AsyncIterable[str],
    model_settings: ModelSettings,
    data: _TTSGenerationData,
    text_transforms: Sequence[TextTransforms] | None,
    model: str | None = None,
    provider: str | None = None,
) -> bool:
    current_span = trace.get_current_span()
    if model:
        current_span.set_attribute(trace_types.ATTR_GEN_AI_REQUEST_MODEL, model)
    if provider:
        current_span.set_attribute(trace_types.ATTR_GEN_AI_PROVIDER_NAME, provider)

    audio_ch, timed_texts_fut = data.audio_ch, data.timed_texts_fut
    if text_transforms:
        input = _apply_text_transforms(input, text_transforms)

    start_time: float | None = None
    input_tee = itertools.tee(input, 2)

    async def _get_start_time() -> None:
        nonlocal start_time
        async for _ in input_tee[0]:
            start_time = time.perf_counter()
            break

    _start_time_task = asyncio.create_task(_get_start_time())
    try:
        tts_node = node(input_tee[1], model_settings)
        if asyncio.iscoroutine(tts_node):
            tts_node = await tts_node

        if not isinstance(tts_node, AsyncIterable):
            timed_texts_fut.set_result(None)
            return False

        timed_text_ch = aio.Chan[io.TimedString]()
        timed_texts_fut.set_result(timed_text_ch)

        audio_duration = 0.0
        async for audio_frame in tts_node:
            if data.ttfb is None:
                # the framework TTS streams attach the time the text was first sent to the
                # provider; without it (custom tts_node), fall back to the arrival of the
                # first input token, which also counts any text buffering (e.g. sentence
                # tokenization) as TTFB. ttfs takes no such fallback and stays unreported.
                anchor = data.synthesis_started_at = audio_frame.userdata.get(
                    USERDATA_TTS_STARTED_TIME
                )
                if anchor is None:
                    anchor = start_time
                if anchor is not None:
                    data.ttfb = time.perf_counter() - anchor
                    current_span.set_attribute(trace_types.ATTR_RESPONSE_TTFB, data.ttfb)

            for text in audio_frame.userdata.get(USERDATA_TIMED_TRANSCRIPT, []):
                if isinstance(text, io.TimedString):
                    timed_text_ch.send_nowait(text)

            audio_ch.send_nowait(audio_frame)
            audio_duration += audio_frame.duration
        return audio_duration > 0
    finally:
        await aio.gracefully_cancel(_start_time_task)
        await input_tee.aclose()


@dataclass
class _TextOutput:
    text: str
    first_text_fut: asyncio.Future[None]


def perform_text_forwarding(
    *,
    text_output: io.TextOutput | None,
    source: AsyncIterable[str],
) -> tuple[asyncio.Task[None], _TextOutput]:
    out = _TextOutput(text="", first_text_fut=asyncio.Future())
    task = asyncio.create_task(_text_forwarding_task(text_output, source, out))
    return task, out


@utils.log_exceptions(logger=logger)
async def _text_forwarding_task(
    text_output: io.TextOutput | None,
    source: AsyncIterable[str],
    out: _TextOutput,
) -> None:
    # The raw LLM text (expressive markup intact) is forwarded verbatim: it flows into
    # chat history via out.text and on to the transcript sinks. The markup is a TTS audio
    # directive, not spoken text, so the sinks strip it downstream (and surface the leading
    # expression as the segment's lk.expression attribute) — see TranscriptMarkupStripper.
    try:
        async for delta in source:
            if not delta:
                continue
            if text_output is not None:
                await text_output.capture_text(delta)
            # out.text and first_text_fut only count text the output has accepted, as audio
            # only counts what has played
            out.text += delta
            if not out.first_text_fut.done():
                out.first_text_fut.set_result(None)
    finally:
        if isinstance(source, _ACloseable):
            await source.aclose()

        if text_output is not None:
            text_output.flush()


@dataclass
class _AudioOutput:
    first_frame_fut: asyncio.Future[float]
    """Future that will be set with the timestamp of the first frame's capture"""

    captured_segments_before: int
    """Output segment count before this segment starts forwarding.

    With serialized forwarding, an increase proves this segment reached
    ``AudioOutput.capture_frame``.
    """

    started_forwarding_at: float | None = None

    has_captured_own_frame: bool = False
    """Set before ``capture_frame`` so synchronous events are attributed to this segment."""


def perform_audio_forwarding(
    *,
    audio_output: io.AudioOutput,
    tts_output: AsyncIterable[rtc.AudioFrame],
    reconcile_playout_pause: Callable[[], None],
    tts_data: _TTSGenerationData | None = None,
) -> tuple[asyncio.Task[None], _AudioOutput]:
    out = _AudioOutput(
        first_frame_fut=asyncio.Future(),
        captured_segments_before=audio_output.captured_playout_segments,
    )

    def _on_playback_started(ev: io.PlaybackStartedEvent) -> None:
        if out.has_captured_own_frame and not out.first_frame_fut.done():
            out.first_frame_fut.set_result(ev.created_at)

    # out.first_frame_fut should be cancelled in the caller after the playout is finished or interrupted
    audio_output.on("playback_started", _on_playback_started)
    out.first_frame_fut.add_done_callback(
        lambda _: audio_output.off("playback_started", _on_playback_started)
    )
    task = asyncio.create_task(
        _audio_forwarding_task(
            audio_output,
            tts_output,
            out,
            reconcile_playout_pause=reconcile_playout_pause,
            tts_data=tts_data,
        )
    )
    return task, out


@utils.log_exceptions(logger=logger)
async def _audio_forwarding_task(
    audio_output: io.AudioOutput,
    tts_output: AsyncIterable[rtc.AudioFrame],
    out: _AudioOutput,
    *,
    reconcile_playout_pause: Callable[[], None],
    tts_data: _TTSGenerationData | None,
) -> None:
    resampler: rtc.AudioResampler | None = None

    cancelled = False
    try:
        # reconcile any SOS pause before forwarding audio.
        reconcile_playout_pause()

        async for frame in tts_output:
            if out.started_forwarding_at is None:
                out.started_forwarding_at = time.time()

            if (
                not out.first_frame_fut.done()
                and audio_output.sample_rate is not None
                and frame.sample_rate != audio_output.sample_rate
                and resampler is None
            ):
                resampler = rtc.AudioResampler(
                    input_rate=frame.sample_rate,
                    output_rate=audio_output.sample_rate,
                    num_channels=frame.num_channels,
                )

            out.has_captured_own_frame = True

            if resampler:
                for f in resampler.push(frame):
                    await audio_output.capture_frame(f)
            else:
                await audio_output.capture_frame(frame)

        if resampler:
            for frame in resampler.flush():
                await audio_output.capture_frame(frame)

    except asyncio.CancelledError:
        cancelled = True
        raise
    finally:
        if isinstance(tts_output, _ACloseable):
            try:
                await tts_output.aclose()
            except Exception as e:
                logger.warning("error while closing tts output", exc_info=e)

        if not cancelled and tts_data is not None and tts_data.error is not None:
            audio_output._mark_input_truncated()
        audio_output.flush()
        if cancelled:
            audio_output.clear_buffer()


@dataclass
class _ForwardOutput:
    """Result of forwarding one generation segment's audio and text to the outputs."""

    text_out: _TextOutput | None = None
    audio_out: _AudioOutput | None = None
    played: Literal["full", "partial", "skipped"] = "skipped"
    playback_position: float = 0.0
    synchronized_transcript: str | None = None
    tts_failed: bool = False
    """The segment's TTS failed; whatever audio it made still played out."""

    @property
    def forwarded_text(self) -> str:
        """The text that actually reached the user, accounting for interruptions."""
        if self.played == "skipped":
            return ""
        if self.played == "partial" and self.synchronized_transcript is not None:
            return self.synchronized_transcript
        return self.text_out.text if self.text_out else ""


async def forward_generation(
    *,
    speech_handle: SpeechHandle,
    audio_output: io.AudioOutput | None,
    text_output: io.TextOutput | None,
    audio_source: AsyncIterable[rtc.AudioFrame] | None,
    text_source: AsyncIterable[str] | None,
    on_first_frame: Callable[[asyncio.Future[Any], _AudioOutput | None], None],
    reconcile_playout_pause: Callable[[], None],
    tts_data: _TTSGenerationData | None = None,
) -> _ForwardOutput:
    """Forward one segment's audio/text to the outputs, then wait for its playout.

    Returns when the segment has fully played, been interrupted, or never started
    (e.g. interrupted before the first frame). A segment whose ``tts_data`` failed ends as
    ``"partial"``, or ``"skipped"`` if none of its audio played. Callers resolve the
    audio/text sources and own message creation; this is the shared core between the
    pipeline and realtime generation paths.
    """
    out = _ForwardOutput()
    forward_tasks: list[asyncio.Task[Any]] = []
    try:
        audio_out: _AudioOutput | None = None
        if audio_output is not None and audio_source is not None:
            forward_audio_task, audio_out = perform_audio_forwarding(
                audio_output=audio_output,
                tts_output=audio_source,
                reconcile_playout_pause=reconcile_playout_pause,
                tts_data=tts_data,
            )
            forward_tasks.append(forward_audio_task)
            audio_out.first_frame_fut.add_done_callback(lambda fut: on_first_frame(fut, audio_out))
            out.audio_out = audio_out

        text_out: _TextOutput | None = None
        if text_source is not None:
            forward_text_task, text_out = perform_text_forwarding(
                text_output=text_output, source=text_source
            )
            forward_tasks.append(forward_text_task)
            out.text_out = text_out

        if audio_out is None and text_out is not None:
            text_out.first_text_fut.add_done_callback(lambda fut: on_first_frame(fut, None))

        playout_fut: asyncio.Future[Any] | None = None
        await speech_handle.wait_if_not_interrupted(list(forward_tasks))
        if not speech_handle.interrupted and audio_output is not None:
            playout_fut = asyncio.ensure_future(audio_output.wait_for_playout())
            await speech_handle.wait_if_not_interrupted([playout_fut])

        if speech_handle.interrupted:
            await utils.aio.cancel_and_wait(*forward_tasks)
            if audio_output is not None:
                audio_output.clear_buffer()
                playback_ev = await audio_output.wait_for_playout()
                played_own_frame = (
                    audio_out is not None
                    and audio_output.captured_playout_segments > audio_out.captured_segments_before
                )
                if (
                    audio_out is not None
                    and played_own_frame
                    and (
                        (
                            audio_out.first_frame_fut.done()
                            and not audio_out.first_frame_fut.cancelled()
                        )
                        or playback_ev.playback_position > 0
                    )
                ):
                    out.played = "partial"
                    out.playback_position = playback_ev.playback_position
                    out.synchronized_transcript = playback_ev.synchronized_transcript
                # else: audio never reached the speakers, stays "skipped"
            elif text_out is not None and text_out.text:
                out.played = "partial"
            return out

        if audio_output is not None:
            assert playout_fut is not None
            out.tts_failed = tts_data is not None and tts_data.error is not None
            if out.tts_failed and (audio_out is None or not audio_out.has_captured_own_frame):
                # none of its audio played, so the playout event belongs to an earlier segment
                return out
            playback_ev = playout_fut.result()
            out.played = "partial" if out.tts_failed else "full"
            out.playback_position = playback_ev.playback_position
            out.synchronized_transcript = playback_ev.synchronized_transcript
        elif text_out is not None and text_out.text:
            out.played = "full"
        return out
    finally:
        await utils.aio.cancel_and_wait(*forward_tasks)


class _ToolCallHold:
    """Holds a reply's tool calls until the text generated before them is released.

    Used when the text is checked sentence by sentence: a call runs once every sentence
    before it was let through, and is dropped if the reply ends before that.
    """

    def __init__(self) -> None:
        self._released_len = 0
        self._unchecked = False
        self._closed = False
        self._changed = asyncio.Event()

    def release(self, text: str) -> None:
        """``text``, the next part of the reply, was let through."""
        self._released_len += len(text)
        self._changed.set()

    def release_all(self) -> None:
        """The text isn't checked, so no call has to wait."""
        self._unchecked = True
        self._changed.set()

    def close(self) -> None:
        """No more text will be released."""
        self._closed = True
        self._changed.set()

    async def _wait_released(self, text_len: int) -> bool:
        while not self._unchecked and self._released_len < text_len:
            if self._closed:
                return False
            self._changed.clear()
            await self._changed.wait()
        return True

    async def filter(
        self, data: _LLMGenerationData, *, speech_id: str
    ) -> AsyncGenerator[llm.FunctionCall, None]:
        async for fnc_call in data.function_ch:
            # calls the LLM didn't make have no text before them
            if await self._wait_released(data.text_len_before_call.get(fnc_call.id, 0)):
                yield fnc_call
                continue
            logger.debug(
                "dropped a tool call, the text before it was not released",
                extra={"function": fnc_call.name, "speech_id": speech_id},
            )


@dataclass
class _ToolOutput:
    output: list[ToolExecutionOutput]
    first_tool_started_fut: asyncio.Future[None]


def perform_tool_executions(
    *,
    session: AgentSession,
    speech_handle: SpeechHandle,
    tool_ctx: ToolContext,
    tool_choice: NotGivenOr[llm.ToolChoice],
    function_stream: AsyncIterable[llm.FunctionCall],
    tool_execution_started_cb: Callable[[llm.FunctionCall], Any],
    tool_execution_completed_cb: Callable[[ToolExecutionOutput], Any],
) -> tuple[asyncio.Task[None], _ToolOutput]:
    tool_output = _ToolOutput(output=[], first_tool_started_fut=asyncio.Future())
    task = asyncio.create_task(
        _execute_tools_task(
            session=session,
            speech_handle=speech_handle,
            tool_ctx=tool_ctx,
            tool_choice=tool_choice,
            function_stream=function_stream,
            tool_output=tool_output,
            tool_execution_started_cb=tool_execution_started_cb,
            tool_execution_completed_cb=tool_execution_completed_cb,
        ),
        name="execute_tools_task",
    )
    return task, tool_output


@utils.log_exceptions(logger=logger)
async def _execute_tools_task(
    *,
    session: AgentSession,
    speech_handle: SpeechHandle,
    tool_ctx: ToolContext,
    tool_choice: NotGivenOr[llm.ToolChoice],
    function_stream: AsyncIterable[llm.FunctionCall],
    tool_execution_started_cb: Callable[[llm.FunctionCall], Any],
    tool_execution_completed_cb: Callable[[ToolExecutionOutput], Any],
    tool_output: _ToolOutput,
) -> None:
    """Dispatch tools through the activity's _ToolExecutor.

    Tools that never call ``ctx.update()`` behave like classic sync tools. Those
    that do release control to the LLM with the first update as their synthetic
    output, and later updates / the final return are coalesced into deferred replies.
    """

    from .agent import _set_activity_task_info
    from .events import RunContext
    from .run_result import _MockToolsContextVar, _SessionMockTools

    def _tool_completed(out: ToolExecutionOutput) -> None:
        tool_execution_completed_cb(out)
        tool_output.output.append(out)

    activity = session._activity
    if activity is None:
        logger.error(
            "no active AgentActivity to execute tools",
            extra={"speech_id": speech_handle.id},
        )
        return

    # Route AsyncToolset members to their own executor so session-scoped async
    # tools survive handoff; everything else falls back to the activity executor.
    executor_by_name = _build_executor_map(
        toolsets=tool_ctx.toolsets, default=activity._tool_executor
    )

    tasks: list[asyncio.Task[Any]] = []
    try:
        async for fnc_call in function_stream:
            if tool_choice == "none":
                logger.error(
                    "received a tool call with tool_choice set to 'none', ignoring",
                    extra={
                        "function": fnc_call.name,
                        "speech_id": speech_handle.id,
                    },
                )
                continue

            # TODO(theomonnom): assert other tool_choice values

            if (function_tool := tool_ctx.function_tools.get(fnc_call.name)) is None:
                logger.warning(
                    "ignoring call to an unknown tool",
                    extra={"function": fnc_call.name, "speech_id": speech_handle.id},
                )
                _tool_completed(
                    make_tool_output(
                        fnc_call=fnc_call,
                        output=None,
                        # Name the available tools so the model can self-correct
                        exception=ToolError(
                            f"Unknown function: {fnc_call.name} - available tools: "
                            f"{', '.join(tool_ctx.function_tools.keys())}"
                        ),
                    )
                )
                continue

            if not isinstance(function_tool, llm.FunctionTool | llm.RawFunctionTool):
                logger.error(
                    "received an unsupported tool type",
                    extra={
                        "function": fnc_call.name,
                        "speech_id": speech_handle.id,
                        "tool_type": type(function_tool).__name__,
                    },
                )
                _tool_completed(
                    make_tool_output(
                        fnc_call=fnc_call,
                        output=None,
                        exception=ToolError(f"Unknown tool type for function: {fnc_call.name}"),
                    )
                )
                continue

            # parse up front so the executor doesn't repeat the work, and so
            # invalid JSON surfaces as a tool error instead of inside the lock.
            # parse_function_arguments adds json_repair fallback + chat-template
            # token cleanup for misbehaving open-weight models.
            json_args = fnc_call.arguments or "{}"
            try:
                raw_args = llm_utils.parse_function_arguments(json_args)
            except ValueError as e:
                logger.warning(
                    "invalid tool arguments",
                    extra={
                        "function": fnc_call.name,
                        "lk.pii.arguments": fnc_call.arguments,
                        "speech_id": speech_handle.id,
                        **_exception_log_fields(e),
                    },
                )
                _tool_completed(
                    make_tool_output(
                        fnc_call=fnc_call,
                        output=None,
                        exception=ToolError(f"Error parsing arguments for `{fnc_call.name}`: {e}"),
                    )
                )
                continue

            # write repaired arguments back so subsequent LLM turns see valid JSON
            if repaired := llm_utils._repaired_arguments_json(json_args, raw_args):
                fnc_call.arguments = repaired

            if not tool_output.first_tool_started_fut.done():
                tool_output.first_tool_started_fut.set_result(None)

            tool_execution_started_cb(fnc_call)
            try:
                # context-manager mocks (tests) take precedence over session-scoped ones
                agent_type = type(session.current_agent)
                mock_tools: dict[str, Callable] = {
                    **_SessionMockTools.get(session, {}).get(agent_type, {}),
                    **_MockToolsContextVar.get({}).get(agent_type, {}),
                }
                mock = mock_tools.get(fnc_call.name)
                mocked = mock is not None

                run_ctx = RunContext(
                    activity=activity,
                    session=session,
                    speech_handle=speech_handle,
                    function_call=fnc_call,
                )

                logger.debug(
                    "executing tool",
                    extra={
                        "function": fnc_call.name,
                        "mocked": mocked,
                        "lk.pii.arguments": fnc_call.arguments,
                        "speech_id": speech_handle.id,
                    },
                )

                executor = executor_by_name.get(fnc_call.name, activity._tool_executor)
                function_callable = functools.partial(
                    executor.execute,
                    tool=function_tool,
                    run_ctx=run_ctx,
                    raw_arguments=raw_args,
                    mock=mock,
                )

                @tracer.start_as_current_span("function_tool")
                async def _traceable_fnc_tool(
                    function_callable: Callable,
                    fnc_call: llm.FunctionCall,
                    tool_description: str | None,
                    agent_label: str,
                    run_ctx: RunContext,
                ) -> None:
                    current_span = trace.get_current_span()
                    current_span.set_attributes(
                        {
                            trace_types.ATTR_FUNCTION_TOOL_ID: fnc_call.call_id,
                            trace_types.ATTR_FUNCTION_TOOL_NAME: fnc_call.name,
                            trace_types.ATTR_FUNCTION_TOOL_ARGS: fnc_call.arguments,
                        }
                    )
                    gen_ai_telemetry.set_tool_attributes(
                        current_span,
                        name=fnc_call.name,
                        call_id=fnc_call.call_id,
                        description=tool_description,
                        arguments=fnc_call.arguments,
                        agent_name=agent_label,
                    )

                    started_at = time.perf_counter()
                    try:
                        val = await function_callable()
                        output = make_tool_output(fnc_call=fnc_call, output=val, exception=None)
                        if run_ctx._suppress_reply:
                            # a silent update() keeps the output item but asks for no speech
                            output.fnc_call_out.reply_required = False
                        # set only when the tool released through update(): the step that
                        # answers a report is bound by what the report asked for
                        output.reply_tool_choice = run_ctx._reply_tool_choice
                    except BaseException as e:
                        if isinstance(e, ToolError):
                            # Keep detail out of the message body so redaction can
                            # drop it (a log body cannot be redacted). Same pattern
                            # as the invalid-arguments warning above.
                            logger.warning(
                                "ToolError while executing tool",
                                extra={
                                    "function": fnc_call.name,
                                    "speech_id": speech_handle.id,
                                    trace_types.ATTR_LK_ERROR: e.message,
                                },
                            )
                        elif not isinstance(e, StopResponse):
                            logger.exception(
                                "exception occurred while executing tool",
                                extra={"function": fnc_call.name, "speech_id": speech_handle.id},
                            )

                        output = make_tool_output(fnc_call=fnc_call, output=None, exception=e)

                    current_span.set_attribute(
                        trace_types.ATTR_FUNCTION_TOOL_OUTPUT, output.fnc_call_out.output
                    )
                    current_span.set_attribute(
                        trace_types.ATTR_FUNCTION_TOOL_IS_ERROR, output.fnc_call_out.is_error
                    )
                    gen_ai_telemetry.set_tool_result(
                        current_span,
                        result=output.fnc_call_out.output,
                        is_error=output.fnc_call_out.is_error,
                    )
                    otel_metrics.record_execute_tool_duration(
                        time.perf_counter() - started_at,
                        tool_name=fnc_call.name,
                        error=output.fnc_call_out.is_error,
                    )

                    # TODO(theomonnom): Add the agent handoff inside the current_span
                    _tool_completed(output)

                task = asyncio.create_task(
                    _traceable_fnc_tool(
                        function_callable,
                        fnc_call,
                        _tool_description(function_tool),
                        activity.agent.label,
                        run_ctx,
                    ),
                    name=f"func_exec_{fnc_call.name}",  # task name is used for logging when the task is cancelled
                )
                _set_activity_task_info(
                    task, speech_handle=speech_handle, function_call=fnc_call, inline_task=True
                )
                tasks.append(task)
                task.add_done_callback(lambda task: tasks.remove(task))
            except Exception as e:
                # catching exceptions here because even though the function is asynchronous,
                # errors such as missing or incompatible arguments can still occur at
                # invocation time.
                logger.exception(
                    "exception occurred while executing tool",
                    extra={
                        "function": fnc_call.name,
                        "speech_id": speech_handle.id,
                    },
                )
                _tool_completed(make_tool_output(fnc_call=fnc_call, output=None, exception=e))
                continue

        await asyncio.shield(asyncio.gather(*tasks, return_exceptions=True))

    except asyncio.CancelledError:
        if len(tasks) > 0:
            names = [task.get_name() for task in tasks]
            logger.debug(
                "waiting for function call to finish before fully cancelling",
                extra={
                    "functions": names,
                    "speech_id": speech_handle.id,
                },
            )
            await asyncio.gather(*tasks)
    finally:
        await utils.aio.cancel_and_wait(*tasks)

        if len(tool_output.output) > 0:
            logger.debug(
                "tools execution completed",
                extra={"speech_id": speech_handle.id},
            )


def _tool_description(tool: llm.Tool | None) -> str | None:
    """The tool's own description, for ``gen_ai.tool.description``.

    The convention flags this attribute as potentially sensitive, so it is recorded
    only when content capture is on (see ``gen_ai.set_tool_attributes``).
    """
    from ..llm.tool_context import (
        get_function_info,
        get_raw_function_info,
        is_function_tool,
        is_raw_function_tool,
    )

    if tool is None:
        return None
    if is_function_tool(tool):
        return get_function_info(tool).description
    if is_raw_function_tool(tool):
        description = get_raw_function_info(tool).raw_schema.get("description")
        return description if isinstance(description, str) else None
    return None


@dataclass
class ToolExecutionOutput:
    fnc_call: llm.FunctionCall
    fnc_call_out: llm.FunctionCallOutput
    agent_task: Agent | None
    raw_output: Any
    raw_exception: BaseException | None
    reply_tool_choice: llm.ToolChoice | None = None
    """Tool choice of the reply to this output: ``"none"`` for a report from ``update()``"""


def make_tool_output(
    *, fnc_call: llm.FunctionCall, output: Any, exception: BaseException | None
) -> ToolExecutionOutput:
    from .agent import Agent

    if isinstance(output, BaseException):
        exception = output
        output = None

    if exception is not None:
        base_result = llm_utils.make_function_call_output(
            fnc_call=fnc_call, output=None, exception=exception
        )
        return ToolExecutionOutput(
            fnc_call=fnc_call.model_copy(),
            fnc_call_out=base_result.fnc_call_out,
            agent_task=None,
            raw_output=output,
            raw_exception=exception,
        )

    task: Agent | None = None
    fnc_out: Any = output
    if (
        isinstance(output, list)
        or isinstance(output, set)
        or isinstance(output, frozenset)
        or isinstance(output, tuple)
    ):
        agent_tasks = [item for item in output if isinstance(item, Agent)]
        other_outputs = [item for item in output if not isinstance(item, Agent)]
        if len(agent_tasks) > 1:
            logger.error(
                "tool returned more than one agent; ignoring its output",
                extra={
                    "call_id": fnc_call.call_id,
                    "lk.pii.output": output,
                    "function": fnc_call.name,
                },
            )
            return ToolExecutionOutput(
                fnc_call=fnc_call.model_copy(),
                fnc_call_out=llm.FunctionCallOutput(
                    name=fnc_call.name,
                    call_id=fnc_call.call_id,
                    output="the tool returned more than one agent",
                    is_error=True,
                ),
                agent_task=None,
                raw_output=output,
                raw_exception=exception,
            )

        task = next(iter(agent_tasks), None)

        # fmt: off
        fnc_out = (
            other_outputs if task is None
            else None if not other_outputs
            else other_outputs[0] if len(other_outputs) == 1
            else other_outputs
        )
        # fmt: on

    elif isinstance(fnc_out, Agent):
        task = fnc_out
        fnc_out = None

    base_result = llm_utils.make_function_call_output(
        fnc_call=fnc_call, output=fnc_out, exception=None
    )
    if not isinstance(fnc_out, llm.ToolResult):
        # a tool with nothing to say, such as a bare handoff, expects no reply
        base_result.fnc_call_out.reply_required = fnc_out is not None

    return ToolExecutionOutput(
        fnc_call=fnc_call.model_copy(),
        fnc_call_out=base_result.fnc_call_out,
        agent_task=task,
        raw_output=output,
        raw_exception=exception,
    )


def _interrupted_tool_output(out: ToolExecutionOutput) -> llm.FunctionCallOutput:
    """The output to record for a tool that finished on an interrupted turn.

    A handoff answers as a failure, since the interruption left it unapplied.
    """
    fnc_call_out = out.fnc_call_out
    if out.agent_task is not None:
        fnc_call_out.output = "the agent handoff was interrupted and did not happen"
        fnc_call_out.is_error = True

    fnc_call_out.reply_required = False
    return fnc_call_out


async def _release_running_tools(
    session: AgentSession, started_calls: list[llm.FunctionCall], speech_handle: SpeechHandle
) -> None:
    """Hand the tools an interrupted turn stopped waiting for to their executor.

    Each one answers with the running placeholder as its first ``ctx.update()``, so its final
    result arrives later as a deferred reply, like any async tool's.
    """
    running = _RunningTasks.get(session, {})
    released: list[str] = []
    for fnc_call in started_calls:
        task = running.get(fnc_call.call_id)
        if task is None or task.ctx._first_update_fut is None or task.ctx._first_update_fut.done():
            continue
        await task.ctx.update(_RUNNING_TOOL_PLACEHOLDER, template=_RELEASED_TOOL_TEMPLATE)
        released.append(fnc_call.name)

    if released:
        logger.warning(
            "tools still running when the interrupted speech timed out, their results will "
            "arrive as a deferred reply; a long-running tool should call `ctx.update()`",
            extra={"functions": released, "speech_id": speech_handle.id},
        )


INSTRUCTIONS_MESSAGE_ID = "lk.agent_task.instructions"  #  value must not change
"""
The ID of the instructions message in the chat context. (only for stateless LLMs)
"""

# DYNAMIC_INSTRUCTIONS_MESSAGE_ID lives in llm.chat_context: the provider formatters that
# take one system text fold that message back into the preamble, and truncate() keeps it


def update_instructions(
    chat_ctx: ChatContext,
    *,
    instructions: str | Instructions,
    add_if_missing: bool,
    modality: Literal["audio", "text"] = "audio",
) -> None:
    """
    Update the instruction message in the chat context or insert a new one if missing.

    Instructions are rendered for the given modality before storage. A ``dynamic`` section
    becomes its own system message right after the instructions message, so the
    instructions message stays identical across calls and can end a cached prompt prefix.
    Inside one system message the per-call text would defeat the cache: with tools in the
    request, a cache breakpoint partway through a system message is not matched.
    """
    if isinstance(instructions, Instructions):
        text = instructions.render_static(modality=modality)
        dynamic = instructions.dynamic or None
    else:
        text, dynamic = instructions, None

    _remove_by_id(chat_ctx, DYNAMIC_INSTRUCTIONS_MESSAGE_ID)
    idx = _update_instructions_message(chat_ctx, text=text, add_if_missing=add_if_missing)
    if idx is not None and dynamic:
        chat_ctx.items.insert(
            idx + 1,
            llm.ChatMessage(id=DYNAMIC_INSTRUCTIONS_MESSAGE_ID, role="system", content=[dynamic]),
        )


def _update_instructions_message(
    chat_ctx: ChatContext, *, text: str, add_if_missing: bool
) -> int | None:
    idx = chat_ctx.index_by_id(INSTRUCTIONS_MESSAGE_ID)
    if idx is not None:
        if chat_ctx.items[idx].type != "message":
            raise ValueError(
                "expected the instructions inside the chat_ctx to be of type 'message'"
            )
        chat_ctx.items[idx] = llm.ChatMessage(
            id=INSTRUCTIONS_MESSAGE_ID,
            role="system",
            content=[text],
            created_at=chat_ctx.items[idx].created_at,
        )
        return idx
    if add_if_missing:
        chat_ctx.items.insert(
            0, llm.ChatMessage(id=INSTRUCTIONS_MESSAGE_ID, role="system", content=[text])
        )
        return 0
    return None


def mark_instructions_cache_boundary(chat_ctx: ChatContext) -> None:
    """End the instructions message with a :class:`llm.CacheBreakpoint`.

    Run on a turn's working copy, never on the stored history. ``ChatContext.copy()``
    shares message objects, so the message is replaced rather than edited in place.
    """
    idx = chat_ctx.index_by_id(INSTRUCTIONS_MESSAGE_ID)
    if idx is None:
        return
    msg = chat_ctx.items[idx]
    if msg.type != "message" or (msg.content and isinstance(msg.content[-1], llm.CacheBreakpoint)):
        return
    chat_ctx.items[idx] = msg.model_copy(update={"content": [*msg.content, llm.CacheBreakpoint()]})


def remove_instructions(chat_ctx: ChatContext) -> None:
    _remove_by_id(chat_ctx, INSTRUCTIONS_MESSAGE_ID)
    _remove_by_id(chat_ctx, DYNAMIC_INSTRUCTIONS_MESSAGE_ID)


def _remove_by_id(chat_ctx: ChatContext, item_id: str) -> None:
    # loop in case there are items with the same id (shouldn't happen!)
    while (msg := chat_ctx.get_by_id(item_id)) is not None:
        chat_ctx.items.remove(msg)


# follows a reply that left results unheard, so the next reply tells the user what they missed
_UNHEARD_RESULTS_NOTE = (
    "Your last reply may not have told the user these results:\n{results}\n{heard}\n"
    "If that already told them a result, don't repeat it. In your next reply, tell them the "
    "rest in your own words. The calls behind these results are done, so don't make them again."
)
# the note quotes at most this tail of each heard reply
_UNHEARD_RESULTS_HEARD_MAX_CHARS = 200
# id of the pipeline's per-request note, so it is stripped before the request is forwarded
_UNHEARD_RESULTS_NOTE_ID = "lk.unheard_results_note"
# user turns results are kept for at most, so the user can move on from them
_UNHEARD_RESULTS_TURNS = 3


class _UnheardResults:
    """Results the user must hear, kept until a reply after them plays out.

    A tool output that asks for a reply is one, unless a delegation made its call, since then the
    delegation's final response is what the model speaks. A reply
    the user cut off leaves them unheard, and so does a ``duplex`` model's reply after the user
    spoke, since a model that takes its own turns answers the user first.
    """

    def __init__(self) -> None:
        self._results: list[llm.FunctionCallOutput | _DelegatedResponse] = []
        # calls each running delegation made, whose outputs only its final response tells
        self._delegated_tool_calls: dict[str | None, set[str]] = {}
        # what the user heard of the replies that left the results, None until a reply does
        self._heard: tuple[str, ...] | None = None
        # duplex replies that were playing when a result arrived, which may have told it
        self._said_as_results_arrived: list[str] = []
        # when the note last went out; a reply generated after it had the note
        self._noted_at: float | None = None
        self._user_spoke_at: float | None = None
        self._turns = 0
        self._in_user_turn = False

    def __bool__(self) -> bool:
        return bool(self._results)

    def add(self, items: Iterable[llm.ChatItem | _DelegatedResponse]) -> None:
        for item in items:
            if isinstance(item, _DelegatedResponse):
                calls = self._delegated_tool_calls.setdefault(item.delegation_id, set())
                calls.update(c.call_id for c in item.function_calls)
                # an output can land before the response that made its call ends
                self._results = [
                    r
                    for r in self._results
                    if not (isinstance(r, llm.FunctionCallOutput) and r.call_id in calls)
                ]
                if not item.final:
                    continue
                del self._delegated_tool_calls[item.delegation_id]
                if not item.text:
                    continue
            # an output is recorded again when its call is
            elif (
                item.type != "function_call_output"
                or not item.reply_required
                or any(item.call_id in c for c in self._delegated_tool_calls.values())
                or any(
                    isinstance(r, llm.FunctionCallOutput) and r.id == item.id for r in self._results
                )
            ):
                continue
            self._results.append(item)
            self._turns = 0

    def on_user_message(self, msg: llm.ChatMessage) -> None:
        # what the user said before the results arrived is not about them
        if (
            not self._results
            or not msg.text_content
            or msg.created_at < _arrived_at(self._results[0])
        ):
            return
        if self._user_spoke_at is None:
            self._user_spoke_at = msg.created_at
        # user messages with no reply between them are one turn
        if not self._in_user_turn:
            self._in_user_turn = True
            self._turns += 1
            if self._turns > _UNHEARD_RESULTS_TURNS:
                self._results, self._heard, self._noted_at, self._user_spoke_at = (
                    [],
                    None,
                    None,
                    None,
                )
                self._said_as_results_arrived = []

    def on_reply_ended(
        self, *, generated_at: float, text: str, interrupted: bool, duplex: bool
    ) -> str | None:
        """Take a reply that ended, and return the note to send when it left the results unheard.

        A reply can tell only the results that arrived before it was generated. The note goes again
        when a reply generated after it, which had it, is cut off too.
        """
        self._in_user_turn = False
        # a duplex model speaks a result as soon as it arrives, even in a reply already playing
        if duplex and text and any(_arrived_at(r) > generated_at for r in self._results):
            self._said_as_results_arrived.append(text.strip())
        # the note quotes those replies too, so the model can tell whether they told the results
        said = tuple(dict.fromkeys([*self._said_as_results_arrived, text.strip()]))
        # the results the model had when it generated this reply
        results_in_context = {id(r) for r in self._results if _arrived_at(r) <= generated_at}
        if not results_in_context:
            return None
        heard = self._heard
        if interrupted:
            # a reply cut off before a word adds nothing to what the user heard
            if text or heard is None:
                self._heard = said
        elif not text:
            return None
        elif (
            duplex
            and heard is None
            and self._user_spoke_at is not None
            and self._user_spoke_at < generated_at
        ):
            # a duplex model may answer the user first, so the results are still to tell
            self._heard = said
        else:
            self._results = [r for r in self._results if id(r) not in results_in_context]
            self._heard = self._noted_at = self._user_spoke_at = None
            # the results left arrived while this reply played, so only it may have told them
            self._said_as_results_arrived = [text.strip()] if duplex and self._results else []
            return None
        # a note goes out when what the user heard changed, or when this reply had the last note
        # and still left the results unheard
        had_note = self._noted_at is not None and generated_at >= self._noted_at
        if self._heard == heard and not had_note:
            return None
        self._noted_at = time.time()
        return self.note()

    def note(self) -> str | None:
        """The note for the next reply, while a reply left the results unheard."""
        if self._heard is None:
            return None
        tail = " ... ".join(
            t
            if len(t) <= _UNHEARD_RESULTS_HEARD_MAX_CHARS
            else f"...{t[-_UNHEARD_RESULTS_HEARD_MAX_CHARS:]}"
            for t in self._heard
            if t
        )
        return _UNHEARD_RESULTS_NOTE.format(
            results="\n".join(
                f'{i}. "{r.text if isinstance(r, _DelegatedResponse) else r.output}"'
                for i, r in enumerate(self._results, 1)
            ),
            heard=f'They heard up to: "{tail}"' if tail else "They heard none of that reply.",
        )


def _arrived_at(result: llm.FunctionCallOutput | _DelegatedResponse) -> float:
    return result.ended_at if isinstance(result, _DelegatedResponse) else result.created_at


EXPRESSIVE_INSTRUCTIONS_MESSAGE_ID = "lk.expressive.instructions"  #  value must not change
"""
The ID of the expressive TTS markup-guide message in the chat context.
"""


def update_expressive_instructions(chat_ctx: ChatContext, *, text: str) -> None:
    """Insert or replace the expressive markup-guide system message.

    Keyed by :data:`EXPRESSIVE_INSTRUCTIONS_MESSAGE_ID` so per-turn re-injection
    replaces the previous guide instead of accumulating one copy per turn, and a
    turn that runs with expressive off can remove it again
    (:func:`remove_expressive_instructions`).
    """
    idx = chat_ctx.index_by_id(EXPRESSIVE_INSTRUCTIONS_MESSAGE_ID)
    if idx is not None:
        chat_ctx.items[idx] = llm.ChatMessage(
            id=EXPRESSIVE_INSTRUCTIONS_MESSAGE_ID,
            role="system",
            content=[text],
            created_at=chat_ctx.items[idx].created_at,
        )
    else:
        chat_ctx.add_message(role="system", content=text, id=EXPRESSIVE_INSTRUCTIONS_MESSAGE_ID)


def remove_expressive_instructions(chat_ctx: ChatContext) -> None:
    """Remove the expressive markup-guide message added by
    :func:`update_expressive_instructions`, if present."""
    while True:
        if msg := chat_ctx.get_by_id(EXPRESSIVE_INSTRUCTIONS_MESSAGE_ID):
            chat_ctx.items.remove(msg)
        else:
            break
