from __future__ import annotations

import contextvars
import json
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias

from opentelemetry import trace
from opentelemetry.util.types import AttributeValue

from . import trace_types

if TYPE_CHECKING:
    from ..llm import (
        ChatContext,
        ChatItem,
        CompletionUsage,
        FunctionCall,
        FunctionToolCall,
        Tool,
    )

    # both carry the call_id/name/arguments the convention's tool_call part needs
    AnyFunctionCall: TypeAlias = FunctionCall | FunctionToolCall
    from ..metrics import LLMMetrics


_FALSY = ("0", "false", "no", "off")

# the env var name the GenAI conventions standardise for this opt-in
_capture_content: bool = (
    os.environ.get("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "").strip().lower()
    not in _FALSY
)


def set_capture_content(enabled: bool) -> None:
    """When off, spans keep every non-content GenAI attribute and omit the message
    payloads, tool definitions and tool call arguments/results."""
    global _capture_content
    _capture_content = enabled


def capture_content_enabled() -> bool:
    return _capture_content


# A custom `llm_node` may do the inference itself — returning a plain str, streaming its
# own chunks, or calling a third-party engine — and never construct an LLMStream. Those
# paths have no nested `llm_request` span to carry the convention's attributes, so the node
# span records them instead. LLMStream marks the context when it does create one, which is
# what tells the two cases apart.
_on_inference_span_created: contextvars.ContextVar[Callable[[], None] | None] = (
    contextvars.ContextVar("lk_inference_recorded", default=None)
)


def track_inference_span(*, model: str | None = None, provider: str | None = None) -> list[bool]:
    """Start tracking, returning a marker that fills in if an ``llm_request`` span is created.

    Record the node's request identity before a fallback can replace the provider with
    the instance that served the request.

    No reset: the caller runs as its own asyncio task, so the context copy — and this
    variable with it — is discarded when that task finishes.
    """
    span = trace.get_current_span()
    recorded: list[bool] = []

    def on_created() -> None:
        if not recorded and span.is_recording():
            if model:
                span.set_attribute(trace_types.ATTR_GEN_AI_REQUEST_MODEL, model)
            if (normalized := trace_types.gen_ai_provider_name(provider)) is not None:
                span.set_attribute(trace_types.ATTR_GEN_AI_PROVIDER_NAME, normalized)
        recorded.append(True)

    _on_inference_span_created.set(on_created)
    return recorded


def mark_inference_span_recorded() -> None:
    """Called where an ``llm_request`` span is created, so the enclosing node stands down."""
    if (on_created := _on_inference_span_created.get()) is not None:
        on_created()


# The `llm_request` span is created inside the LLMStream, after a custom `llm_node` has
# handed off to `llm.chat()`, so the node cannot reach it through `get_current_span()`.
# Attributes set here travel with the context into the stream's task instead.
_llm_request_attributes: contextvars.ContextVar[Mapping[str, AttributeValue] | None] = (
    contextvars.ContextVar("lk_llm_request_attributes", default=None)
)


def set_llm_request_attributes(attributes: Mapping[str, AttributeValue]) -> None:
    """Set extra attributes on the ``llm_request`` spans of LLM calls started afterwards.

    The ``llm_request`` span is the provider call (the "generation" in backends such as
    Langfuse), and it is only created once ``LLM.chat()`` runs, so it is not the current
    span inside ``llm_node``. Call this from an ``llm_node`` override before delegating to
    ``Agent.default.llm_node`` (or calling ``LLM.chat()``) to annotate that span, e.g. to
    link the generation to a prompt::

        async def llm_node(self, chat_ctx, tools, model_settings):
            gen_ai.set_llm_request_attributes(
                {
                    "langfuse.observation.prompt.name": "support-agent",
                    "langfuse.observation.prompt.version": 3,
                }
            )
            async for chunk in Agent.default.llm_node(self, chat_ctx, tools, model_settings):
                yield chunk

    The attributes apply to every LLM call started later in the current context. Each
    ``llm_node`` runs in its own asyncio task, so they do not outlive the node, and a
    ``FallbackAdapter``'s background recovery probes, which are never served, do not get
    them. Repeated calls merge, with later values taking precedence.

    Args:
        attributes: The span attributes to set on each ``llm_request`` span.
    """
    current = _llm_request_attributes.get() or {}
    _llm_request_attributes.set({**current, **attributes})


def llm_request_attributes() -> Mapping[str, AttributeValue]:
    """The attributes set with :func:`set_llm_request_attributes` in the current context."""
    return _llm_request_attributes.get() or {}


def _is_system_message(item: ChatItem) -> bool:
    return item.type == "message" and item.role in ("system", "developer")


def _split_instructions(items: Sequence[ChatItem]) -> tuple[list[ChatItem], list[ChatItem]]:
    """The agent's instructions are its instructions message. Every other system message
    (``generate_reply(instructions=...)``, the expressive guide, one added through
    ``update_chat_ctx``) is sent in place by chat-completion providers, so it belongs to
    the conversation. A context without that message (a standalone ``llm.chat()``) takes
    the system message it starts with, if any, as its instructions."""
    from ..voice.generation import INSTRUCTIONS_MESSAGE_ID

    for i, item in enumerate(items):
        if item.id == INSTRUCTIONS_MESSAGE_ID and _is_system_message(item):
            return [item], [*items[:i], *items[i + 1 :]]
    if items and _is_system_message(items[0]):
        return [items[0]], list(items[1:])
    return [], list(items)


def _text_part(content: str) -> dict[str, Any]:
    return {"type": "text", "content": content}


def _message_parts(item: ChatItem) -> list[dict[str, Any]]:
    from ..llm import AudioContent, ImageContent, VideoContent

    parts: list[dict[str, Any]] = []
    if item.type == "message":
        for content in item.content:
            if isinstance(content, str):
                parts.append(_text_part(content))
            elif isinstance(content, ImageContent):
                # a data: URL is inline bytes, which the convention models as a blob;
                # recording the base64 payload on a span is never worth its size, so
                # both forms are reported as a uri part without the payload
                image = content.image
                parts.append(
                    {
                        "type": "uri",
                        "modality": "image",
                        "mime_type": content.mime_type,
                        "uri": image
                        if isinstance(image, str) and not image.startswith("data:")
                        else "",
                    }
                )
            elif isinstance(content, AudioContent):
                part: dict[str, Any] = {"type": "blob", "modality": "audio", "content": ""}
                if content.transcript:
                    # the transcript is the only audio content worth carrying; the frames
                    # are recorded separately by session recording, never on a span
                    part["transcript"] = content.transcript
                parts.append(part)
            elif isinstance(content, VideoContent):
                # like audio, the media itself never goes on a span
                video: dict[str, Any] = {"type": "blob", "modality": "video", "content": ""}
                if content.mime_type:
                    video["mime_type"] = content.mime_type
                parts.append(video)
    elif item.type == "function_call":
        parts.append(
            {
                "type": "tool_call",
                "id": item.call_id,
                "name": item.name,
                "arguments": _maybe_json(item.arguments),
            }
        )
    elif item.type == "function_call_output":
        parts.append(
            {
                "type": "tool_call_response",
                "id": item.call_id,
                # Optional extension: the OTel response-part schema permits extra fields.
                **({"name": item.name} if item.name else {}),
                "response": _maybe_json(item.output),
            }
        )
    return parts


def _maybe_json(raw: str) -> Any:
    """Best-effort deserialization, as the convention asks of instrumentations."""
    if not raw:
        return raw
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return raw


def to_system_instructions(source: ChatContext | str) -> list[dict[str, Any]]:
    """LiveKit carries an agent's instructions as the ``system``/``developer`` messages the
    chat context starts with, but they originate from ``Agent(instructions=...)`` rather
    than from the conversation, so they are reported as instructions rather than history.
    A realtime model takes them out of band instead, so that path passes the string."""
    if isinstance(source, str):
        return [_text_part(source)] if source else []
    return _instruction_parts(_split_instructions(source.items)[0])


def to_input_messages(chat_ctx: ChatContext) -> list[dict[str, Any]]:
    """History in the order it was sent. The leading ``system``/``developer`` messages go
    to ``gen_ai.system_instructions`` instead; a later one stays in place as a ``system``
    message. Non-conversational items (agent handoffs, config updates) are skipped."""
    return _conversation_messages(_split_instructions(chat_ctx.items)[1])


def _instruction_parts(items: Sequence[ChatItem]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for item in items:
        if item.type == "message" and (text := item.raw_text_content) is not None:
            parts.append(_text_part(text))
    return parts


def _message_role(item: ChatItem) -> str | None:
    if item.type == "message":
        return "system" if item.role == "developer" else item.role
    if item.type == "function_call":
        return "assistant"
    if item.type == "function_call_output":
        return "tool"
    return None


def _conversation_messages(items: Sequence[ChatItem]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for item, placement in zip(items, _message_layout(items), strict=True):
        if placement == "skipped":
            continue
        parts = _message_parts(item)
        if placement == "merged":
            messages[-1]["parts"].extend(parts)
        else:
            messages.append({"role": _message_role(item), "parts": parts})
    return messages


def _message_layout(items: Sequence[ChatItem]) -> list[str]:
    """How each item lands in ``gen_ai.input.messages``: a "new" message, "merged" into the
    previous one (consecutive tool calls of one assistant turn), or "skipped"."""
    layout: list[str] = []
    last_role: str | None = None
    for item in items:
        role = _message_role(item)
        if role is None or not _message_parts(item):
            layout.append("skipped")
        elif last_role == role == "assistant" and item.type == "function_call":
            layout.append("merged")
        else:
            layout.append("new")
            last_role = role
    return layout


def to_output_messages(
    *,
    text: str | None = None,
    function_calls: Sequence[AnyFunctionCall] = (),
    finish_reason: str | None = None,
) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    if text:
        parts.append(_text_part(text))
    for call in function_calls:
        parts.append(
            {
                "type": "tool_call",
                "id": call.call_id,
                "name": call.name,
                "arguments": _maybe_json(call.arguments),
            }
        )
    if not parts:
        return []

    message: dict[str, Any] = {"role": "assistant", "parts": parts}
    if finish_reason:
        message["finish_reason"] = finish_reason
    return [message]


def to_tool_definitions(tools: Iterable[Tool]) -> list[dict[str, Any]]:
    """``parameters`` is deliberately omitted: the convention marks it NOT RECOMMENDED by
    default because a schema is large, and building one per request would be pure
    overhead for telemetry."""
    from ..llm.tool_context import (
        ProviderTool,
        get_function_info,
        get_raw_function_info,
        is_function_tool,
        is_raw_function_tool,
    )

    definitions: list[dict[str, Any]] = []
    for tool in tools:
        definition: dict[str, Any]
        if is_function_tool(tool):
            info = get_function_info(tool)
            definition = {"type": "function", "name": info.name}
            if info.description:
                definition["description"] = info.description
        elif is_raw_function_tool(tool):
            raw = get_raw_function_info(tool)
            definition = {"type": "function", "name": raw.name}
            if isinstance(description := raw.raw_schema.get("description"), str) and description:
                definition["description"] = description
        elif isinstance(tool, ProviderTool):
            definition = {"type": tool.id, "name": tool.id}
        else:
            continue
        definitions.append(definition)
    return definitions


def finish_reason_for(
    *, function_calls: Sequence[AnyFunctionCall] = (), interrupted: bool = False
) -> str:
    if interrupted:
        # checked first: a generation that emitted a tool call and then failed ended
        # abnormally, and the convention has no `cancelled` value for that
        return trace_types.GenAIFinishReason.ERROR
    if function_calls:
        return trace_types.GenAIFinishReason.TOOL_CALL
    return trace_types.GenAIFinishReason.STOP


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _conversation_id() -> str | None:
    """The convention forbids fabricating one (no UUIDs, trace ids or content hashes),
    so this is the room sid LiveKit already stamps on every record."""
    from ..job import get_job_context

    ctx = get_job_context(required=False)
    if ctx is None:
        return None
    return ctx.job.room.sid or None


def set_content_attributes(
    span: trace.Span,
    *,
    system_instructions: list[dict[str, Any]] | None = None,
    input_messages: list[dict[str, Any]] | None = None,
    output_messages: list[dict[str, Any]] | None = None,
    tool_definitions: list[dict[str, Any]] | None = None,
) -> None:
    """Values are JSON strings: OpenTelemetry attributes cannot hold structured values
    yet, which the convention explicitly allows for spans."""
    if not _capture_content or not span.is_recording():
        return

    attrs: dict[str, AttributeValue] = {}
    if system_instructions:
        attrs[trace_types.ATTR_GEN_AI_SYSTEM_INSTRUCTIONS] = _json(system_instructions)
    if input_messages:
        attrs[trace_types.ATTR_GEN_AI_INPUT_MESSAGES] = _json(input_messages)
    if output_messages:
        attrs[trace_types.ATTR_GEN_AI_OUTPUT_MESSAGES] = _json(output_messages)
    if tool_definitions:
        attrs[trace_types.ATTR_GEN_AI_TOOL_DEFINITIONS] = _json(tool_definitions)
    if attrs:
        span.set_attributes(attrs)


def set_request_attributes(
    span: trace.Span,
    *,
    operation: str | None,
    provider: str | None = None,
    model: str | None = None,
    stream: bool | None = None,
    output_type: str | None = None,
) -> None:
    """Request attributes, with no operation name for a delegating span."""
    if not span.is_recording():
        return

    attrs: dict[str, AttributeValue] = {}
    if operation is not None:
        attrs[trace_types.ATTR_GEN_AI_OPERATION_NAME] = operation
    if (normalized := trace_types.gen_ai_provider_name(provider)) is not None:
        attrs[trace_types.ATTR_GEN_AI_PROVIDER_NAME] = normalized
    if model:
        attrs[trace_types.ATTR_GEN_AI_REQUEST_MODEL] = model
    if stream:
        # "if and only if the request is streaming; if unset, assumed non-streaming"
        attrs[trace_types.ATTR_GEN_AI_REQUEST_STREAM] = True
    if output_type:
        attrs[trace_types.ATTR_GEN_AI_OUTPUT_TYPE] = output_type
    span.set_attributes(attrs)


def set_response_attributes(
    span: trace.Span,
    *,
    response_id: str | None = None,
    model: str | None = None,
    finish_reasons: Sequence[str] | None = None,
    time_to_first_chunk: float | None = None,
) -> None:
    if not span.is_recording():
        return

    attrs: dict[str, AttributeValue] = {}
    if response_id:
        attrs[trace_types.ATTR_GEN_AI_RESPONSE_ID] = response_id
    if model:
        attrs[trace_types.ATTR_GEN_AI_RESPONSE_MODEL] = model
    if finish_reasons:
        attrs[trace_types.ATTR_GEN_AI_RESPONSE_FINISH_REASONS] = list(finish_reasons)
    if time_to_first_chunk is not None and time_to_first_chunk >= 0:
        attrs[trace_types.ATTR_GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK] = time_to_first_chunk
    if attrs:
        span.set_attributes(attrs)


def set_usage_attributes(span: trace.Span, usage: CompletionUsage | LLMMetrics) -> None:
    """Per the convention the detailed counts are subsets of the totals, so cached and
    reasoning tokens are reported alongside — not added to — input and output tokens."""
    if not span.is_recording():
        return

    input_tokens = getattr(usage, "prompt_tokens", 0)
    output_tokens = getattr(usage, "completion_tokens", 0)
    cache_read = getattr(usage, "cache_read_tokens", 0) or getattr(usage, "prompt_cached_tokens", 0)
    cache_write = getattr(usage, "cache_creation_tokens", 0)
    reasoning = getattr(usage, "reasoning_tokens", 0)

    attrs: dict[str, AttributeValue] = {
        trace_types.ATTR_GEN_AI_USAGE_INPUT_TOKENS: input_tokens,
        trace_types.ATTR_GEN_AI_USAGE_OUTPUT_TOKENS: output_tokens,
    }
    if cache_read:
        attrs[trace_types.ATTR_GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] = cache_read
        # the unofficial spelling is what Datadog's mapping table keys on, and the realtime
        # path has always emitted it. #6852 deliberately left it off the pipeline path,
        # which meant cached tokens — usually the largest cost lever in a multi-turn agent —
        # were attributed for realtime sessions and silently absent for pipeline ones.
        attrs[trace_types.ATTR_GEN_AI_USAGE_INPUT_CACHED_TOKENS] = cache_read
    if cache_write:
        attrs[trace_types.ATTR_GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS] = cache_write
    if reasoning:
        attrs[trace_types.ATTR_GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] = reasoning
        # unofficial spelling recognised by Langfuse, kept alongside the standard one
        attrs[trace_types.ATTR_GEN_AI_USAGE_REASONING_TOKENS] = reasoning
    span.set_attributes(attrs)


def set_tool_attributes(
    span: trace.Span,
    *,
    name: str,
    call_id: str | None = None,
    tool_type: str = "function",
    description: str | None = None,
    arguments: str | None = None,
    agent_name: str | None = None,
) -> None:
    if not span.is_recording():
        return

    attrs: dict[str, AttributeValue] = {
        trace_types.ATTR_GEN_AI_OPERATION_NAME: trace_types.GenAIOperationName.EXECUTE_TOOL,
        trace_types.ATTR_GEN_AI_TOOL_NAME: name,
        trace_types.ATTR_GEN_AI_TOOL_TYPE: tool_type,
    }
    if call_id:
        attrs[trace_types.ATTR_GEN_AI_TOOL_CALL_ID] = call_id
    if agent_name:
        # "the human-readable name of the agent executing the tool", conditionally required
        attrs[trace_types.ATTR_GEN_AI_AGENT_NAME] = agent_name
    if _capture_content:
        if description:
            attrs[trace_types.ATTR_GEN_AI_TOOL_DESCRIPTION] = description
        if arguments is not None:
            attrs[trace_types.ATTR_GEN_AI_TOOL_CALL_ARGUMENTS] = _json(_maybe_json(arguments))
    span.set_attributes(attrs)


def set_tool_result(span: trace.Span, *, result: str | None, is_error: bool) -> None:
    if not span.is_recording():
        return
    if is_error:
        # the convention records the result only on success
        span.set_attribute(trace_types.ATTR_ERROR_TYPE, "tool_error")
        return
    if _capture_content and result is not None:
        span.set_attribute(trace_types.ATTR_GEN_AI_TOOL_CALL_RESULT, _json(_maybe_json(result)))


def set_agent_attributes(
    span: trace.Span,
    *,
    operation: str,
    agent_name: str,
    model: str | None = None,
    provider: str | None = None,
) -> None:
    if not span.is_recording():
        return

    attrs: dict[str, AttributeValue] = {
        trace_types.ATTR_GEN_AI_OPERATION_NAME: operation,
        trace_types.ATTR_GEN_AI_AGENT_NAME: agent_name,
    }
    # required on create_agent; the model is conditionally required and an agent is
    # configured with exactly one, which is when the convention asks for it
    if (normalized := trace_types.gen_ai_provider_name(provider)) is not None:
        attrs[trace_types.ATTR_GEN_AI_PROVIDER_NAME] = normalized
    if model:
        attrs[trace_types.ATTR_GEN_AI_REQUEST_MODEL] = model
    span.set_attributes(attrs)


def set_workflow_attributes(span: trace.Span, *, name: str) -> None:
    """LiveKit's session is the convention's workflow."""
    if not span.is_recording():
        return

    attrs: dict[str, AttributeValue] = {
        trace_types.ATTR_GEN_AI_OPERATION_NAME: trace_types.GenAIOperationName.INVOKE_WORKFLOW,
        trace_types.ATTR_GEN_AI_WORKFLOW_NAME: name,
    }
    span.set_attributes(attrs)


def set_error_type(span: trace.Span, error: BaseException | str) -> None:
    """A low-cardinality identifier, never the error message: that is free-form and may
    carry user data."""
    if not span.is_recording():
        return
    if isinstance(error, str):
        span.set_attribute(trace_types.ATTR_ERROR_TYPE, error)
        return

    status_code = getattr(error, "status_code", None)
    if isinstance(status_code, int):
        span.set_attribute(trace_types.ATTR_ERROR_TYPE, str(status_code))
        return
    span.set_attribute(trace_types.ATTR_ERROR_TYPE, type(error).__qualname__)
