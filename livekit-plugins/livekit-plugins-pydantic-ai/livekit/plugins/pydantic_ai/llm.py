# Copyright 2025 LiveKit, Inc.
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
import dataclasses
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Generic, TypeGuard
from weakref import WeakKeyDictionary

import pydantic_core
from pydantic import BaseModel, ValidationError

from livekit.agents import APIConnectionError, APIError, APIStatusError, llm, utils
from livekit.agents.llm import ToolChoice
from livekit.agents.llm.chat_context import ChatContext, ChatItem, ChatMessage
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.voice.agent_activity import _AgentActivityContextVar, _SpeechHandleContextVar
from livekit.agents.voice.agent_session import AgentSession
from livekit.agents.voice.speech_handle import SpeechHandle
from pydantic_ai import (
    AgentRunResultEvent,
    DeferredToolRequests,
    FunctionToolCallEvent,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    OutputToolCallEvent,
    PartDeltaEvent,
    PartStartEvent,
    RunContext,
    SystemPromptPart,
    TextPart,
    TextPartDelta,
    ToolCallPart,
    ToolDefinition,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import (
    AgentRunError,
    ModelHTTPError,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
)
from pydantic_ai.messages import ModelRequestPart, ModelResponsePart
from pydantic_ai.models import Model
from pydantic_ai.output import OutputContext
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.usage import RunUsage

from .log import logger

try:  # Pydantic AI releases that categorize provider errors
    from pydantic_ai.exceptions import ModelAPIError as _ModelAPIError
except ImportError:  # pragma: no cover - older Pydantic AI releases
    _ModelAPIError = ModelHTTPError  # type: ignore[misc, assignment]

TOOL_HISTORY_KEY = "lk.pii.pydantic_ai_tool_history"
"""Key under which the adapter stores a run's tool calls and results on the assistant message.

The value is the JSON form of Pydantic AI ``ModelMessage`` objects (see
``ModelMessagesTypeAdapter``). :func:`chat_ctx_to_messages` puts them back in front of the
assistant message on later turns. The ``lk.pii.`` segment is LiveKit's marker for user data:
tool arguments and results are dropped from exported chat-item logs and traces when the project
has PII redaction enabled.
"""

EMPTY_USER_PROMPT = "(empty)"
"""Neutral user turn added when a request holds only system instructions.

The same placeholder LiveKit's Anthropic formatter uses: providers such as Anthropic reject a
request whose conversation has no user turn (the instructions all move to the system field).
"""


def default_output_to_text(output: Any) -> str:
    """Turn a Pydantic AI run's output into the text the caller hears.

    Strings are spoken as they are; Pydantic models and other structured values are serialized
    to JSON. Pass ``output_to_text`` to :class:`LLMAdapter` to speak a specific field instead
    (for example ``lambda reply: reply.spoken_answer``).
    """
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    if isinstance(output, BaseModel):
        return output.model_dump_json()
    try:
        return pydantic_core.to_json(output).decode()
    except Exception:
        return str(output)


class LLMAdapter(llm.LLM, Generic[AgentDepsT]):
    """Run a Pydantic AI agent as the LLM of a LiveKit ``AgentSession``.

    Tool calls, retries and structured output are handled by Pydantic AI. The LiveKit chat
    context is converted to Pydantic AI message history on every turn, so edits LiveKit makes to
    the history (for example after an interruption) are reflected in the next run. The tool calls
    and results of a run are stored on the assistant message LiveKit records for it, so later
    turns still see them.

    Text is streamed to LiveKit as the model produces it only when that text is the run's final
    answer as-is: plain ``str`` output with no output validators or text output function. Otherwise
    (output validators that may ask for a retry, structured output, output functions) the adapter
    waits for the validated result and speaks it, so a rejected attempt is never spoken.

    Pydantic AI executes the agent's tools while it generates the reply. When LiveKit generates a
    reply preemptively, before the user's turn is confirmed, the adapter holds every function tool
    call and output function until LiveKit keeps that reply, and never runs them if LiveKit
    discards it. Text is still generated ahead of time.
    """

    def __init__(
        self,
        agent: AbstractAgent[AgentDepsT, Any],
        *,
        deps: AgentDepsT | None = None,
        model_settings: ModelSettings | None = None,
        output_to_text: Callable[[Any], str] | None = None,
    ) -> None:
        """Create an adapter around a Pydantic AI agent.

        Args:
            agent: The Pydantic AI agent to run on every LLM turn.
            deps: Dependencies passed to the agent's ``deps`` on every run.
            model_settings: Model settings passed to every run.
            output_to_text: Turns the run's validated output into the text to speak when it is
                not streamed (structured output, or output validated before it is accepted).
                Defaults to :func:`default_output_to_text`.
        """
        super().__init__()
        self._agent = agent
        self._deps = deps
        self._model_settings = model_settings
        self._output_to_text = output_to_text or default_output_to_text
        # One adapter can serve several sessions: what a session's tools returned must only ever
        # reach that session's requests.
        self._unsaved_tool_history: WeakKeyDictionary[AgentSession[Any], _UnsavedToolHistory] = (
            WeakKeyDictionary()
        )

    def _session_tool_history(self) -> _UnsavedToolHistory | None:
        """The unsaved tool history of the current session, or None outside a session."""
        activity = _AgentActivityContextVar.get(None)
        if activity is None:
            return None
        return self._unsaved_tool_history.setdefault(activity.session, _UnsavedToolHistory())

    @property
    def model(self) -> str:
        model = self._agent.model
        if isinstance(model, Model):
            return model.model_name
        if isinstance(model, str):
            return model
        return "unknown"

    @property
    def provider(self) -> str:
        return "Pydantic AI"

    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        # unused, since tool execution takes place in Pydantic AI
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        # only "none" is honored: it disables the Pydantic AI agent's function tools for this run
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> PydanticAIStream[AgentDepsT]:
        if tools:
            logger.warning(
                "LiveKit tools are ignored by the Pydantic AI adapter; "
                "register tools on the Pydantic AI agent instead",
                extra={"tool_count": len(tools)},
            )
        model_settings = self._model_settings
        if tool_choice == "none":
            # Pydantic AI runs its tools itself, so LiveKit's executor cannot refuse them;
            # forward the policy so the model is asked for a text-only reply instead.
            model_settings = ModelSettings(**model_settings) if model_settings else ModelSettings()
            model_settings["tool_choice"] = "none"

        return PydanticAIStream(
            self,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
            agent=self._agent,
            deps=self._deps,
            model_settings=model_settings,
            output_to_text=self._output_to_text,
        )


class PydanticAIStream(llm.LLMStream, Generic[AgentDepsT]):
    def __init__(
        self,
        llm: LLMAdapter[AgentDepsT],
        *,
        chat_ctx: ChatContext,
        tools: list[llm.Tool],
        conn_options: APIConnectOptions,
        agent: AbstractAgent[AgentDepsT, Any],
        deps: AgentDepsT | None,
        model_settings: ModelSettings | None,
        output_to_text: Callable[[Any], str] = default_output_to_text,
    ) -> None:
        super().__init__(llm, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._agent = agent
        self._deps = deps
        self._model_settings = model_settings
        self._output_to_text = output_to_text
        # None outside an AgentSession: the caller owns the chat context there, and gets the tool
        # history in the ``extra`` of the stream's chunks
        self._unsaved_tool_history = llm._session_tool_history()
        # The reply this stream generates, when it runs inside an AgentSession. It is not
        # scheduled yet when LiveKit generates it preemptively and may still discard it.
        self._speech_handle = _SpeechHandleContextVar.get(None)

    async def _run(self) -> None:
        chat_ctx = self._chat_ctx
        if self._unsaved_tool_history is not None:
            chat_ctx = self._unsaved_tool_history.restore(chat_ctx)
        history = chat_ctx_to_messages(chat_ctx)
        if not history:
            return
        history = _with_user_turn(history)

        chunk_id = utils.shortuuid("PAI_")
        stream_text = streams_final_text(self._agent)
        capabilities: list[AbstractCapability[Any]] = []
        if self._speech_handle is not None and not self._speech_handle.scheduled:
            capabilities.append(_WaitForScheduledReply(self._speech_handle))
        tools_ran = False
        text_sent = False
        result_event: AgentRunResultEvent[Any] | None = None
        error: APIError | None = None
        # The whole LiveKit history is passed as message_history: Pydantic AI resumes from a
        # trailing ModelRequest when no user_prompt is given, so the last user turn (or a
        # trailing system message from generate_reply(instructions=...)) is sent as-is.
        try:
            async with self._agent.run_stream_events(
                message_history=history,
                deps=self._deps,  # type: ignore[arg-type]
                model_settings=self._model_settings,
                capabilities=capabilities or None,
            ) as events:
                async for event in events:
                    if isinstance(event, (FunctionToolCallEvent, OutputToolCallEvent)):
                        # an output tool runs the output function, which can have side effects
                        tools_ran = True
                    elif isinstance(event, AgentRunResultEvent):
                        result_event = event
                    elif not stream_text:
                        # Text may still be rejected (output validator / output function) or is
                        # not the answer itself (structured output): wait for the result.
                        continue
                    elif isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                        text_sent |= self._send_text(chunk_id, event.part.content)
                    elif isinstance(event, PartDeltaEvent) and isinstance(
                        event.delta, TextPartDelta
                    ):
                        text_sent |= self._send_text(chunk_id, event.delta.content_delta)
        except _ReplyDiscarded:
            # LiveKit discarded this preemptive reply before a tool or output function ran
            return
        except AgentRunError as e:
            error = _to_api_error(e, retryable=not tools_ran)
        except ValidationError as e:
            error = APIError(
                f"Pydantic AI run failed ({type(e).__name__})", body=None, retryable=False
            )

        if error is not None:
            # Raised outside the except block so the original exception is neither the
            # __cause__ nor the __context__ of the LiveKit error: Pydantic AI errors can chain a
            # ValidationError that holds the rejected tool arguments, and LiveKit logs (and
            # APIConnectionError.__str__ walks) that chain.
            raise error

        if result_event is None:
            return
        result = result_event.result

        if not stream_text:
            output = result.output
            if isinstance(output, DeferredToolRequests):
                logger.warning(
                    "Pydantic AI run ended with deferred tool calls, which the adapter cannot "
                    "resolve; nothing is spoken for this turn",
                    extra={
                        "call_count": len(output.calls),
                        "approval_count": len(output.approvals),
                    },
                )
            else:
                text_sent |= self._send_text(chunk_id, self._output_to_text(output))

        exchanges = completed_tool_exchanges(result.new_messages())
        if exchanges:
            tool_history = ModelMessagesTypeAdapter.dump_python(exchanges, mode="json")
            # Stored on the assistant message LiveKit records for this reply (generated_extra),
            # so the next turn's history still has the tool calls and their results.
            self._event_ch.send_nowait(
                llm.ChatChunk(
                    id=chunk_id,
                    delta=llm.ChoiceDelta(role="assistant", extra={TOOL_HISTORY_KEY: tool_history}),
                )
            )
            if not text_sent and self._unsaved_tool_history is not None:
                # LiveKit only records a reply that produced text, so it would drop these
                self._unsaved_tool_history.add(self._chat_ctx, tool_history)

        usage = _to_completion_usage(result.usage)
        if usage is not None:
            self._event_ch.send_nowait(llm.ChatChunk(id=chunk_id, usage=usage))

    def _send_text(self, chunk_id: str, content: str) -> bool:
        if not content:
            return False
        self._event_ch.send_nowait(
            llm.ChatChunk(
                id=chunk_id,
                delta=llm.ChoiceDelta(role="assistant", content=content),
            )
        )
        return True


class _ReplyDiscarded(Exception):
    """LiveKit discarded the preemptive reply a held tool call or output function belonged to."""


@dataclasses.dataclass
class _WaitForScheduledReply(AbstractCapability[Any]):
    """Hold function tools and output functions until LiveKit keeps a preemptive reply.

    LiveKit runs its own tools only once a reply is confirmed; Pydantic AI runs the agent's tools
    while the reply is generated. A preemptive reply is generated before the user's turn is
    confirmed and is scheduled only if LiveKit keeps it, so side effects wait for that. Output
    tools do not reach ``before_tool_execute``; their output functions are held in
    ``before_output_process``.
    """

    speech_handle: SpeechHandle

    async def before_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        await self._wait_for_scheduled()
        return args

    async def before_output_process(
        self, ctx: RunContext[Any], *, output_context: OutputContext, output: Any
    ) -> Any:
        if output_context.has_function:
            await self._wait_for_scheduled()
        return output

    async def _wait_for_scheduled(self) -> None:
        handle = self.speech_handle
        if handle.scheduled:
            return
        scheduled = asyncio.ensure_future(handle._wait_for_scheduled())
        try:
            await handle.wait_if_not_interrupted([scheduled])
        finally:
            scheduled.cancel()
        if not handle.scheduled:
            raise _ReplyDiscarded()


class _UnsavedToolHistory:
    """Tool exchanges of one session's replies LiveKit did not record, for its later requests.

    LiveKit records the assistant message (and the tool history in its ``extra``) only for a
    reply that produced text, so a run whose output was turned into ``""`` would lose its tool
    calls and results. They are kept here instead, anchored to the last conversation items of
    the request the run answered, and added back as an assistant message without text right
    after the anchor on later turns. An entry is dropped once the chat context holds its calls
    (LiveKit recorded them after all) and the oldest entries are dropped beyond ``max_entries``.
    """

    _ANCHOR_CANDIDATES = 8

    def __init__(self, max_entries: int = 64) -> None:
        self._max_entries = max_entries
        self._entries: OrderedDict[int, tuple[tuple[str, ...], list[Any], frozenset[str]]] = (
            OrderedDict()
        )
        self._next_key = 0

    def add(self, request: ChatContext, tool_history: list[Any]) -> None:
        # The trailing items can be request-only, so the newest item that is still there next turn
        # is the anchor. Instructions are never one: LiveKit re-inserts some of them on every turn
        # under a fixed id (the expressive markup guide), after the caller's newest message.
        conversation = [item for item in request.items if not _is_instructions(item)]
        anchors = tuple(item.id for item in reversed(conversation[-self._ANCHOR_CANDIDATES :]))
        self._entries[self._next_key] = (anchors, tool_history, _tool_call_ids(tool_history))
        self._next_key += 1
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    def restore(self, chat_ctx: ChatContext) -> ChatContext:
        if not self._entries:
            return chat_ctx
        recorded: set[str] = set()
        for item in chat_ctx.items:
            if item.type == "message" and item.role == "assistant":
                recorded |= _tool_call_ids(item.extra.get(TOOL_HISTORY_KEY))
        present = {item.id for item in chat_ctx.items}

        restored: dict[str, list[ChatMessage]] = {}  # anchor id -> messages to add after it
        opening: list[ChatMessage] = []  # of replies given before the conversation had any item
        for key, (anchors, tool_history, call_ids) in list(self._entries.items()):
            if call_ids & recorded:
                del self._entries[key]
                continue
            message = ChatMessage(
                role="assistant", content=[], extra={TOOL_HISTORY_KEY: tool_history}
            )
            if not anchors:
                opening.append(message)
            elif (anchor := next((a for a in anchors if a in present), None)) is not None:
                restored.setdefault(anchor, []).append(message)
        if not restored and not opening:
            return chat_ctx

        items: list[ChatItem] = []
        for item in chat_ctx.items:
            if opening and not _is_instructions(item):
                items.extend(opening)
                opening = []
            items.append(item)
            items.extend(restored.get(item.id, ()))
        items.extend(opening)
        return ChatContext(items)


def _is_instructions(item: ChatItem) -> bool:
    return item.type == "message" and item.role in ("system", "developer")


def _tool_call_ids(tool_history: Any) -> frozenset[str]:
    """The tool call ids in stored tool history (the JSON form of ``ModelMessage`` objects)."""
    if not isinstance(tool_history, list):
        return frozenset()
    return frozenset(
        part["tool_call_id"]
        for message in tool_history
        if isinstance(message, dict)
        for part in message.get("parts", ())
        if isinstance(part, dict) and isinstance(part.get("tool_call_id"), str)
    )


def streams_final_text(agent: AbstractAgent[Any, Any]) -> bool:
    """Whether every text part ``agent`` streams is its final, accepted answer as-is.

    True only for plain ``str`` output with no output validators and no ``TextOutput`` function:
    then text can be spoken while it streams. Output validators and output functions can reject
    a response (``ModelRetry``) or rewrite it after it streamed, and structured output modes
    stream JSON or nothing at all, so for those the adapter speaks the validated result instead.
    Agents whose output configuration can't be inspected are treated as not streamable, so a
    rejected answer is never spoken.
    """
    inner: Any = agent
    for _ in range(16):  # unwrap WrapperAgent (durable execution etc.)
        wrapped = getattr(inner, "wrapped", None)
        if wrapped is None:
            break
        inner = wrapped
    schema = getattr(inner, "_output_schema", None)
    validators = getattr(inner, "_output_validators", None)
    if schema is None or validators is None or validators:
        return False
    if getattr(schema, "mode", None) != "text":
        return False
    processor = getattr(schema, "text_processor", None)
    # TextOutput(fn) uses TextFunctionOutputProcessor, a subclass that may retry or transform.
    return processor is not None and type(processor).__name__ == "TextOutputProcessor"


def completed_tool_exchanges(messages: list[ModelMessage]) -> list[ModelMessage]:
    """Return the tool calls in ``messages`` that completed, each followed by its result.

    Only calls answered by a successful ``ToolReturnPart`` are kept. Calls that were retried,
    failed or denied are left out: a retry carries the validation errors, which can include the
    rejected arguments (Pydantic AI reports it as a ``RetryPromptPart`` or, in newer releases, as
    a ``ToolReturnPart`` whose ``outcome`` is ``'retried'``). Text parts are left out as well,
    since LiveKit already records the spoken text.
    """
    call_ids = {
        part.tool_call_id
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    }
    returned_ids = {
        part.tool_call_id
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if _is_successful_return(part)
    }
    completed = call_ids & returned_ids

    exchanges: list[ModelMessage] = []
    for message in messages:
        if isinstance(message, ModelResponse):
            calls: list[ModelResponsePart] = [
                part
                for part in message.parts
                if isinstance(part, ToolCallPart) and part.tool_call_id in completed
            ]
            if calls:
                exchanges.append(ModelResponse(parts=calls))
        elif isinstance(message, ModelRequest):
            returns: list[ModelRequestPart] = [
                part
                for part in message.parts
                if _is_successful_return(part) and part.tool_call_id in completed
            ]
            if returns:
                exchanges.append(ModelRequest(parts=returns))
    return exchanges


def _is_successful_return(part: ModelRequestPart) -> TypeGuard[ToolReturnPart]:
    # ``outcome`` exists on newer Pydantic AI releases only; older ones report every
    # unsuccessful call as a RetryPromptPart instead.
    return isinstance(part, ToolReturnPart) and getattr(part, "outcome", "success") == "success"


def _load_tool_history(extra: dict[str, Any]) -> list[ModelMessage]:
    """Read the tool exchanges stored on an assistant message, or ``[]``."""
    raw = extra.get(TOOL_HISTORY_KEY)
    if not raw:
        return []
    try:
        messages = ModelMessagesTypeAdapter.validate_python(raw)
    except ValidationError:
        logger.warning("ignoring malformed Pydantic AI tool history on an assistant message")
        return []
    # Only well-formed call / result pairs go back to the model.
    return completed_tool_exchanges(messages)


def _with_user_turn(history: list[ModelMessage]) -> list[ModelMessage]:
    """Add a neutral user turn when ``history`` holds only system instructions.

    ``generate_reply(instructions=...)`` before the caller has spoken leaves a request made only
    of system parts. Pydantic AI moves those to the provider's system field, and providers such
    as Anthropic reject the then empty conversation, so the greeting would never be spoken. The
    system parts stay first (they remain the system prompt) and the placeholder follows them.
    """
    if any(isinstance(message, ModelResponse) for message in history):
        return history
    if any(
        not isinstance(part, SystemPromptPart)
        for message in history
        if isinstance(message, ModelRequest)
        for part in message.parts
    ):
        return history
    last = history[-1]
    assert isinstance(last, ModelRequest)
    anchored = dataclasses.replace(
        last, parts=[*last.parts, UserPromptPart(content=EMPTY_USER_PROMPT)]
    )
    return [*history[:-1], anchored]


def _to_api_error(error: AgentRunError, *, retryable: bool) -> APIError:
    """Map a Pydantic AI run error to a LiveKit error without any model-written content.

    Only the error type, codes, counts and (where Pydantic AI vouches for it) the tool name are
    kept. Messages, bodies and chained causes may echo the model's output or the rejected tool
    arguments, so they are dropped. A run is only retryable while no tool or output tool has been
    called: a retry re-runs the whole agent run, tools and output functions included.
    """
    kind = type(error).__name__
    if isinstance(error, ModelHTTPError):
        detail = f"model {error.model_name!r} request failed with status {error.status_code}"
        return APIStatusError(
            f"Pydantic AI run failed ({kind}): {detail}",
            status_code=error.status_code,
            body=None,
            retryable=retryable,
        )
    if isinstance(error, _ModelAPIError):
        return APIConnectionError(
            f"Pydantic AI run failed ({kind}): model {error.model_name!r} request failed",
            retryable=retryable,
        )
    if isinstance(error, UsageLimitExceeded):
        # e.g. "Exceeded the request_limit of 50": limits and counts only
        return APIError(
            f"Pydantic AI run failed ({kind}): {error.message}", body=None, retryable=False
        )
    if isinstance(error, UnexpectedModelBehavior):
        detail = "unexpected model behavior"
        max_retries = getattr(error, "max_retries", None)
        last_cause = getattr(error, "last_cause", None)
        tool_name = getattr(error, "tool_name", None)
        if max_retries is not None:
            detail = f"retries exhausted (max_retries={max_retries}, last_cause={last_cause})"
            # an unknown tool's name was written by the model, so it is not repeated
            if tool_name and last_cause != "unknown_tool":
                detail += f" for tool {tool_name!r}"
        return APIError(f"Pydantic AI run failed ({kind}): {detail}", body=None, retryable=False)
    return APIError(f"Pydantic AI run failed ({kind})", body=None, retryable=False)


def chat_ctx_to_messages(chat_ctx: ChatContext) -> list[ModelMessage]:
    """Convert a LiveKit ``ChatContext`` into Pydantic AI message history.

    Consecutive request-side items (system, developer and user messages, tool outputs) are
    grouped into one ``ModelRequest``; consecutive response-side items (assistant messages and
    function calls) are grouped into one ``ModelResponse``. Tool outputs become ``ToolReturnPart``s
    whether or not they were errors. Tool calls and results the adapter stored on an assistant
    message (under :data:`TOOL_HISTORY_KEY`) are put back in front of that message. Items without
    text and item types Pydantic AI has no equivalent for (agent handoffs, config updates) are
    skipped.
    """
    messages: list[ModelMessage] = []
    request_parts: list[ModelRequestPart] = []
    response_parts: list[ModelResponsePart] = []

    def flush_request() -> None:
        nonlocal request_parts
        if request_parts:
            messages.append(ModelRequest(parts=request_parts))
            request_parts = []

    def flush_response() -> None:
        nonlocal response_parts
        if response_parts:
            messages.append(ModelResponse(parts=response_parts))
            response_parts = []

    for item in chat_ctx.items:
        if item.type == "message":
            content = item.raw_text_content
            if item.role == "assistant":
                exchanges = _load_tool_history(item.extra)
                if exchanges:
                    flush_request()
                    flush_response()
                    messages.extend(exchanges)
                if content:
                    flush_request()
                    response_parts.append(TextPart(content=content))
            elif not content:
                continue
            elif item.role == "user":
                flush_response()
                request_parts.append(UserPromptPart(content=content))
            elif item.role in ("system", "developer"):
                flush_response()
                request_parts.append(SystemPromptPart(content=content))
        elif item.type == "function_call":
            flush_request()
            response_parts.append(
                ToolCallPart(tool_name=item.name, args=item.arguments, tool_call_id=item.call_id)
            )
        elif item.type == "function_call_output":
            # LiveKit tool errors are already rendered as text for the model, so they are
            # passed as the tool's return content as well.
            flush_response()
            request_parts.append(
                ToolReturnPart(tool_name=item.name, content=item.output, tool_call_id=item.call_id)
            )

    flush_request()
    flush_response()
    return messages


def _to_completion_usage(usage: RunUsage) -> llm.CompletionUsage | None:
    if not usage.requests and not usage.input_tokens and not usage.output_tokens:
        return None
    return llm.CompletionUsage(
        completion_tokens=usage.output_tokens,
        prompt_tokens=usage.input_tokens,
        prompt_cached_tokens=usage.cache_read_tokens,
        cache_creation_tokens=usage.cache_write_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        total_tokens=usage.input_tokens + usage.output_tokens,
    )
