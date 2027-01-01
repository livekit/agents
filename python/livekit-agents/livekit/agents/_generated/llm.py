# GENERATED FILE -- DO NOT EDIT.
# From ABI declarations and authored plugin bases:
#     rust/crates/lk-agents-abi/src/llm/llm.py

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass, replace
from types import TracebackType
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Generic, Literal, Never, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue
from typing_extensions import TypeVar

from livekit import rtc

from .. import _bindings, _core
from ..types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, APIConnectOptions, NotGivenOr
from ..utils import aio, is_given
from .chat_items import ChatRole, MetricsMetadata
from .types import ProviderId
from .usage import TokenUsage

if TYPE_CHECKING:
    from ..llm.chat_context import ChatContext
    from ..llm.tool_context import Tool, ToolChoice
    from .chat_items import InferenceDetail


# Record declarations:
#     rust/crates/lk-agents-abi/src/llm/events.rs
#     rust/crates/lk-agents-abi/src/llm/provider_format/image.rs


class FunctionToolCall(BaseModel):
    type: Literal["function"] = "function"
    name: str
    arguments: str
    call_id: str
    extra: dict[str, JsonValue] | None = None
    """Provider-specific extra data (e.g., Google thought signatures)."""


class ChoiceDelta(BaseModel):
    role: ChatRole | None = None
    content: str | None = None
    tool_calls: list[FunctionToolCall] = Field(default_factory=list)
    extra: dict[str, JsonValue] | None = None
    """Provider-specific extra data (e.g., Google thought signatures)."""


class _CollectedResponse(BaseModel):
    text: str = ""
    tool_calls: list[FunctionToolCall] = Field(default_factory=list)
    usage: TokenUsage | None = None
    extra: dict[str, JsonValue] = Field(default_factory=dict)
    """Provider-specific extra data accumulated across chunks
    (e.g., xAI encrypted reasoning, Google thought signatures).
    """


class ChatChunk(BaseModel):
    id: str
    delta: ChoiceDelta | None = None
    usage: TokenUsage | None = None

    def has_response(self) -> bool:
        """Whether this chunk delivered generation the caller can see.

        Token counts and provider metadata (a gateway deployment stamp, a thought
        signature) reach the caller without being output: they neither start the
        clock on time-to-first-token nor give a retry anything to duplicate.
        """
        return _bindings.chat_chunk_has_response(self)


class LLMError(BaseModel):
    """The public provider error event; its Python exception is retained but never serialized."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    type: Literal["llm_error"] = "llm_error"
    timestamp: float
    label: str
    error: Annotated[Exception, Field(exclude=True)]
    recoverable: bool


@dataclass(kw_only=True, slots=True)
class SerializedImage:
    inference_detail: InferenceDetail
    mime_type: str | None
    data_bytes: bytes | None = None
    external_url: str | None = None


FunctionToolCall.__module__ = "livekit.agents.llm"
ChoiceDelta.__module__ = "livekit.agents.llm"
_CollectedResponse.__module__ = "livekit.agents.llm"
ChatChunk.__module__ = "livekit.agents.llm"
LLMError.__module__ = "livekit.agents.llm"
SerializedImage.__module__ = "livekit.agents.llm.utils"


TEvent = TypeVar("TEvent", default=Never, contravariant=True)


class LLM(
    ABC,
    rtc.EventEmitter[Literal["metrics_collected", "error"] | TEvent],
    Generic[TEvent],
):
    """A language model.

    Plugins implement ``chat()``, returning an ``LLMStream`` whose ``_run`` sends the provider's
    chunks. To support model defaults, use ``conn_options: NotGivenOr[APIConnectOptions] =
    NOT_GIVEN`` in ``chat()`` and pass it through to ``LLMStream``.
    """

    def __init__(self, *, conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN) -> None:
        """``conn_options`` apply to the requests of a session, run or call that supplies none."""
        super().__init__()
        self._conn_options = conn_options if is_given(conn_options) else None
        self._label = f"{type(self).__module__}.{type(self).__name__}"
        self._prewarm_task: asyncio.Task[None] | None = None

    @property
    def label(self) -> str:
        """The name logs and metrics give this instance: its class path."""
        return self._label

    @property
    def model(self) -> str:
        """The model name; ``"unknown"`` until a plugin overrides it."""
        return "unknown"

    @property
    def provider(self) -> str:
        """The provider name; ``"unknown"`` until a plugin overrides it."""
        return "unknown"

    @property
    def metrics_metadata(self) -> MetricsMetadata:
        """The model and provider labelling this instance's turn metrics."""
        return {"model_name": self.model, "model_provider": self.provider}

    def prewarm(self, *, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Pre-warm connection to the LLM service.

        Establishes DNS resolution and the TLS connection to the provider before the first inference
        request, reducing time-to-first-token on the initial reply. It is called automatically when
        a ``VoiceSession`` is constructed and when an agent activity starts, but can also be called
        directly.

        Non-blocking (fire-and-forget) and idempotent. Providers enable it by overriding
        ``_prewarm_impl``.

        Args:
            loop: Event loop to schedule the prewarm request on. Defaults to the running event loop.
        """
        if type(self)._prewarm_impl is LLM._prewarm_impl:
            return  # nothing to warm
        if self._prewarm_task is not None:
            return
        if loop is None:
            loop = asyncio.get_event_loop()

        async def _run() -> None:
            try:
                await self._prewarm_impl()
            except Exception:
                pass

        self._prewarm_task = loop.create_task(_run())

    async def _prewarm_impl(self) -> None:
        """The provider's own ``prewarm``: overriding it enables ``prewarm()``.

        A cheap, token-free request (e.g. listing models) on the client that serves the
        requests, so DNS and TLS are established and a connection is left in the pool. Its
        exceptions are swallowed; a subclass overriding ``aclose`` must call
        ``await super().aclose()`` to cancel one in flight.
        """

    @abstractmethod
    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> LLMStream:
        """Open a completion of ``chat_ctx``, its attempts retried per ``conn_options``.

        Args:
            chat_ctx: The conversation to complete.
            tools: The tools the model may call.
            conn_options: The timeout and retries of the request.
            parallel_tool_calls: Whether the model may call several tools at once.
            tool_choice: Whether and which tool the model must call.
            extra_kwargs: Provider-specific request options.
        """

    def _emit_error(self, api_error: Exception, recoverable: bool) -> None:
        self.emit(
            "error",
            LLMError(
                timestamp=time.time(),
                label=self._label,
                error=api_error,
                recoverable=recoverable,
            ),
        )

    async def aclose(self) -> None:
        """Close the provider and everything it opened."""
        if self._prewarm_task is not None:
            await aio.cancel_and_wait(self._prewarm_task)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    def _core_instance_id(self) -> int | None:
        return id(self)

    def _core_label(self) -> str:
        return self.label

    def _core_model(self) -> str:
        return self.model

    def _core_id(self) -> ProviderId:
        return {"label": self.label, "model": self.model, "provider": self.provider}

    def _core_prewarm(self) -> None:
        self.prewarm()

    def _core_failed(self, error: Exception, recoverable: bool) -> None:
        self._emit_error(error, recoverable)

    def _core_retries_itself(self) -> bool:
        return False

    def _core_conn_options(self) -> APIConnectOptions | None:
        return self._conn_options

    async def _core_chat(
        self, req: _core.ChatRequest, conn: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> LLMStream:
        from .._bindings import chat_request

        chat_ctx, tools = chat_request(req)
        out = self.chat(
            chat_ctx=chat_ctx,
            conn_options=conn,
            tools=tools,
            tool_choice=NOT_GIVEN if req.tool_choice is None else req.tool_choice,
            parallel_tool_calls=(
                NOT_GIVEN if req.parallel_tool_calls is None else req.parallel_tool_calls
            ),
            extra_kwargs=req.extra or NOT_GIVEN,
        )
        out._core_attempts.core = True
        return out


class _NativeCompletion(Protocol):
    """A native completion ``LLMStream._core_open`` opens."""

    async def recv(self) -> ChatChunk | None: ...
    async def aclose(self) -> None: ...


class _LLMEventChannel(aio.Chan[ChatChunk]):
    def __init__(self) -> None:
        super().__init__()
        self.output_sent = False

    def send_nowait(self, value: ChatChunk) -> None:
        super().send_nowait(value)
        # a provider can raise before the consumer reads the chunk
        self.output_sent = self.output_sent or value.has_response()


class LLMStream(ABC):
    """One completion: ``ChatChunk`` out.

    Plugins implement ``_run``: one attempt at the request, sending the provider's chunks to
    ``_event_ch``. The framework runs it under ``conn_options``: a retryable
    ``APIError`` raised before any chunk with content reached the reader runs ``_run`` again
    from the start; once content was delivered, or for any other
    exception, the error ends the stream. The read deadline is armed while a response is owed;
    report progress through ``self._core_attempts``.
    """

    def __init__(
        self,
        llm: LLM,
        *,
        chat_ctx: ChatContext,
        tools: list[Tool] | None,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ) -> None:
        if not is_given(conn_options):
            conn_options = llm._core_conn_options() or DEFAULT_API_CONNECT_OPTIONS
        self._llm = llm
        self._chat_ctx = chat_ctx
        self._tools = tools or []
        self._conn_options = conn_options
        self._event_ch = _LLMEventChannel()
        self._metrics = self._new_metrics()
        # a native completion that retries on its own is attempted once
        attempted = conn_options
        if self._core_native_retries:
            attempted = replace(conn_options, max_retry=0)
        self._core_attempts: _core.ProviderAttempts = _core.ProviderAttempts("llm", attempted, self)
        self._core_attempt_task: asyncio.Task[None] | None = None
        self._core_cancelled = False
        self._task = asyncio.create_task(self._main_task(), name="LLM._main_task")
        self._task.add_done_callback(lambda _: self._event_ch.close())

    @abstractmethod
    async def _run(self) -> None:
        """One attempt: send the request and push every chunk to ``_event_ch``.

        Called once per attempt, in a fresh task; a retry calls it again with nothing kept
        from the failed attempt. Raise ``APIError`` (its ``kind`` names what failed and
        decides the retry) to fail the attempt. Cancellation means a deadline passed or the stream was
        closed: clean up and let it propagate.
        """

    _core_native_retries: ClassVar[bool] = False
    """The native completion ``_core_open`` opens retries on its own: no attempt is repeated."""

    async def _core_open(self) -> _NativeCompletion:
        """A native completion, which ``_core_run_native`` drains."""
        raise NotImplementedError

    async def _core_run_native(self) -> None:
        """A ``_run`` over ``_core_open``: its chunks to ``send``."""
        native = await self._core_open()
        try:
            await _bindings.drain(native, self.send)
        finally:
            await native.aclose()

    def _new_metrics(self) -> _core.LlmMetricState:
        llm = self._llm
        return _core.LlmMetricState(time.perf_counter(), llm.label, llm.model, llm.provider)

    async def _core_attempt(self, retry: bool) -> None:
        _bindings.attempt_started(self)
        self._metrics = self._new_metrics()
        await self._run()

    def _core_produced(self) -> bool:
        return self._event_ch.output_sent

    def _core_settled(self) -> bool:
        return False

    def _core_retrying(self, error: Exception) -> None:
        self._llm._emit_error(error, True)

    def _core_failed(self, error: Exception) -> None:
        self._llm._emit_error(error, False)

    async def _main_task(self) -> None:
        # run() starts from the task, after the framework set ``core``
        await _bindings.run_attempts(self, self._core_attempts)
        record = self._metrics.finish(time.perf_counter(), False, time.time())
        _bindings.emit_metrics(self._llm, record)

    def send(self, chunk: ChatChunk) -> None:
        """Hand ``chunk`` to the reader."""
        self._metrics.observe(time.perf_counter(), chunk)
        self._event_ch.send_nowait(chunk)

    @property
    def chat_ctx(self) -> ChatContext:
        return self._chat_ctx

    @property
    def tools(self) -> list[Tool]:
        return self._tools

    async def aclose(self) -> None:
        await aio.cancel_and_wait(self._task)
        self._event_ch.close()
        # The reader is done with the stream: what was buffered for it is dropped, not returned.
        while not self._event_ch.empty():
            self._event_ch.recv_nowait()

    async def __anext__(self) -> ChatChunk:
        try:
            val = await self._event_ch.__anext__()
        except StopAsyncIteration:
            if not self._task.cancelled() and (exc := self._task.exception()):
                raise exc  # noqa: B904
            raise StopAsyncIteration from None
        return val

    def __aiter__(self) -> AsyncIterator[ChatChunk]:
        return self

    def to_str_iterable(self) -> AsyncIterable[str]:
        """The stream as its text, for a completion that calls no tool."""

        async def _iterable() -> AsyncIterable[str]:
            async with self:
                async for chunk in self:
                    if chunk.delta and chunk.delta.content:
                        yield chunk.delta.content

        return _iterable()

    async def collect(self) -> _CollectedResponse:
        """Collect the entire stream into a single response.

        Example:
            ```python
            response = await my_llm.chat(chat_ctx=ctx, tools=tools).collect()
            print(response.text)
            ```

        Tool calls are available in ``response.tool_calls``. Use ``Agent.run()``
        when the framework should execute tools and continue the conversation.
        """
        text_parts: list[str] = []
        tool_calls: list[FunctionToolCall] = []
        usage: TokenUsage | None = None
        extra: dict[str, Any] = {}

        async with self:
            async for chunk in self:
                if chunk.delta:
                    if chunk.delta.content:
                        text_parts.append(chunk.delta.content)
                    if chunk.delta.tool_calls:
                        tool_calls.extend(chunk.delta.tool_calls)
                    if chunk.delta.extra:
                        extra.update(chunk.delta.extra)
                if chunk.usage is not None:
                    usage = chunk.usage

        return _CollectedResponse(
            text="".join(text_parts).strip(),
            tool_calls=tool_calls,
            usage=usage,
            extra=extra,
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()




# The public module identity is assigned after all classes are built.
LLM.__module__ = "livekit.agents.llm"
LLMStream.__module__ = "livekit.agents.llm"
