from __future__ import annotations

import asyncio
import dataclasses
import math
import random
import sys
import time
from collections.abc import AsyncIterable
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from opentelemetry import trace

from .._exceptions import APIConnectionError, APIError
from ..log import logger
from ..telemetry import gen_ai as gen_ai_telemetry, trace_types
from ..types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, APIConnectOptions, NotGivenOr
from .chat_context import ChatContext, MetricsMetadata
from .llm import LLM, ChatChunk, LLMStream
from .tool_context import Tool, ToolChoice

if sys.version_info >= (3, 11):
    from asyncio import timeout_at
else:
    from async_timeout import timeout_at

DEFAULT_FALLBACK_API_CONNECT_OPTIONS = APIConnectOptions(
    max_retry=0, timeout=DEFAULT_API_CONNECT_OPTIONS.timeout
)


@dataclass(frozen=True)
class RecoveryBackoff:
    """Exponential backoff configuration for background recovery checks."""

    initial: float = 1.0
    max: float = 30.0
    multiplier: float = 2.0
    jitter: float = 0.1

    def __post_init__(self) -> None:
        if self.initial < 0:
            raise ValueError("initial must be non-negative")
        if self.max < 0:
            raise ValueError("max must be non-negative")
        if self.multiplier < 1:
            raise ValueError("multiplier must be >= 1")
        if not 0 <= self.jitter <= 1:
            raise ValueError("jitter must be between 0 and 1")

    def delay(self, failures: int) -> float:
        """Compute backoff delay in seconds for the given consecutive failure count."""
        if failures <= 0 or self.initial == 0 or self.max == 0:
            return 0.0
        if self.initial >= self.max:
            base = float(self.max)
        elif self.multiplier == 1:
            base = float(self.initial)
        elif (failures - 1) * math.log(self.multiplier) >= math.log(self.max / self.initial):
            base = float(self.max)
        else:
            try:
                base = min(self.max, self.initial * (self.multiplier ** (failures - 1)))
            except OverflowError:
                base = float(self.max)
        if self.jitter == 0 or base == 0:
            return float(base)
        delta = base * self.jitter
        return max(0.0, random.uniform(base - delta, base + delta))


DEFAULT_RECOVERY_BACKOFF = RecoveryBackoff()


@dataclass
class _LLMStatus:
    available: bool
    recovering_task: asyncio.Task[None] | None
    selection_id: int = 0
    failures: int = 0
    next_check_at: float = 0.0


@dataclass
class AvailabilityChangedEvent:
    llm: LLM
    available: bool


class FallbackAdapter(
    LLM[Literal["llm_availability_changed"]],
):
    """Agent Fallback Adapter for LLM. Manages multiple STT instances with automatic fallback
    when the primary provider fails.
    """

    def __init__(
        self,
        llm: list[LLM],
        *,
        attempt_timeout: float = 5.0,
        first_token_timeout: float | None = None,
        # use fallback instead of retrying
        max_retry_per_llm: int = 0,
        retry_interval: float = 0.5,
        retry_on_chunk_sent: bool = False,
        sticky: bool = False,
        recovery_backoff: RecoveryBackoff | None = DEFAULT_RECOVERY_BACKOFF,
    ) -> None:
        """FallbackAdapter is an LLM that can fallback to a different LLM if the current LLM fails.

        Args:
            llm (list[LLM]): List of LLM instances to fallback to.
            attempt_timeout (float, optional): Timeout for each LLM attempt. Defaults to 5.0.
            first_token_timeout (float, optional): Fail over when an attempt yields no text or
                tool call within this many seconds, even if the provider keeps the connection
                alive. Time the model spends reasoning counts against it. Defaults to None
                (disabled).
            max_retry_per_llm (int, optional): Internal retries per LLM. Defaults to 0, which means no
                internal retries, the failed LLM will be skipped and the next LLM will be used.
            retry_interval (float, optional): Interval between retries. Defaults to 0.5.
            retry_on_chunk_sent (bool, optional): Whether to retry when a LLM failed after chunks
                are sent. Defaults to False.
            sticky (bool, optional): Keep using the current LLM until it fails, even if a
                higher-priority LLM recovers. On failure, try the remaining LLMs in the given
                order. Defaults to False.
            recovery_backoff (RecoveryBackoff | None, optional): Backoff configuration between
                failed background recovery checks. Pass None to disable backoff and check on
                every turn. Defaults to DEFAULT_RECOVERY_BACKOFF.

        Raises:
            ValueError: If no LLM instances are provided.
        """
        if len(llm) < 1:
            raise ValueError("at least one LLM instance must be provided.")

        super().__init__()

        self._llm_instances = llm
        self._attempt_timeout = attempt_timeout
        self._first_token_timeout = first_token_timeout
        self._max_retry_per_llm = max_retry_per_llm
        self._retry_interval = retry_interval
        self._retry_on_chunk_sent = retry_on_chunk_sent
        self._sticky = sticky
        self._recovery_backoff = recovery_backoff
        self._attempt_id = 0

        self._status = [
            _LLMStatus(available=True, recovering_task=None) for _ in self._llm_instances
        ]

        # the instance that most recently served a request; used to label metrics & traces
        self._active_instance: LLM = self._llm_instances[0]

        for llm_instance in self._llm_instances:
            llm_instance.on("metrics_collected", self._on_metrics_collected)

    def _llm_order(self) -> list[int]:
        order = list(range(len(self._llm_instances)))
        if self._sticky:
            selected = max(
                order,
                key=lambda i: self._status[i].selection_id if self._status[i].available else 0,
            )
            order.remove(selected)
            order.insert(0, selected)
        return order

    def _next_instance(self) -> LLM:
        """The first available instance in request order, or the primary if all are down."""
        for i in self._llm_order():
            if self._status[i].available:
                return self._llm_instances[i]
        return self._llm_instances[0]

    @property
    def model(self) -> str:
        """The model of the instance that serves next (see :meth:`_next_instance`). Spans and
        metrics read this, so a failover shows the model expected to answer rather than the
        adapter; the instance that actually served is stamped per request by the stream."""
        return self._next_instance().model

    @property
    def provider(self) -> str:
        """The provider of the instance that serves next (see :attr:`model`)."""
        return self._next_instance().provider

    @property
    def metrics_metadata(self) -> MetricsMetadata:
        """Metadata of the instance that most recently served a request (the primary before any traffic)."""  # noqa: E501
        return self._active_instance.metrics_metadata

    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_FALLBACK_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> LLMStream:
        return FallbackLLMStream(
            llm=self,
            conn_options=conn_options,
            chat_ctx=chat_ctx,
            tools=tools or [],
            parallel_tool_calls=parallel_tool_calls,
            tool_choice=tool_choice,
            extra_kwargs=extra_kwargs,
        )

    def prewarm(self, *, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Pre-warm the primary LLM.

        Only the first instance is prewarmed; the remaining instances are not expected to
        serve traffic unless the primary fails.

        Args:
            loop: Event loop to schedule the prewarm request on. Defaults to the
                running event loop.
        """
        if self._llm_instances:
            self._llm_instances[0].prewarm(loop=loop)

    async def aclose(self) -> None:
        for llm_instance in self._llm_instances:
            llm_instance.off("metrics_collected", self._on_metrics_collected)

    def _on_metrics_collected(self, *args: Any, **kwargs: Any) -> None:
        self.emit("metrics_collected", *args, **kwargs)


def _provider_attr(llm: LLM) -> dict[str, str]:
    normalized = trace_types.gen_ai_provider_name(llm.provider)
    return {trace_types.ATTR_GEN_AI_PROVIDER_NAME: normalized} if normalized else {}


class FallbackLLMStream(LLMStream):
    _llm_request_span_name: ClassVar[str] = "llm_fallback_adapter"
    # each instance's request span nests directly under the adapter's
    _llm_attempt_span_name: ClassVar[str | None] = None
    # Provider request spans own the inference operation.
    _genai_operation_name: ClassVar[str | None] = None

    def __init__(
        self,
        llm: FallbackAdapter,
        *,
        chat_ctx: ChatContext,
        tools: list[Tool],
        conn_options: APIConnectOptions,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> None:
        super().__init__(llm, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._fallback_adapter = llm
        self._retry_on_chunk_sent = llm._retry_on_chunk_sent
        # the span this request was made under (llm_node): told which instance served
        self._caller_span = trace.get_current_span()
        self._parallel_tool_calls = parallel_tool_calls
        self._tool_choice = tool_choice
        self._extra_kwargs = extra_kwargs

        self._current_stream: LLMStream | None = None

    @property
    def chat_ctx(self) -> ChatContext:
        if self._current_stream is None:
            return self._chat_ctx
        return self._current_stream.chat_ctx

    @property
    def tools(self) -> list[Tool]:
        if self._current_stream is None:
            return self._tools
        return self._current_stream.tools

    async def _try_generate(
        self, *, llm: LLM, check_recovery: bool = False
    ) -> AsyncIterable[ChatChunk]:
        """
        Try to generate with the given LLM.

        Args:
            llm: The LLM instance to generate with
            check_recovery: When True, indicates this is a background recovery check and the
                          result will not be used. Recovery checks verify if a previously
                          failed LLM has become available again.
        """
        try:
            async with llm.chat(
                chat_ctx=self._chat_ctx,
                tools=self._tools,
                parallel_tool_calls=self._parallel_tool_calls,
                tool_choice=self._tool_choice,
                extra_kwargs=self._extra_kwargs,
                conn_options=dataclasses.replace(
                    self._conn_options,
                    max_retry=self._fallback_adapter._max_retry_per_llm,
                    timeout=self._fallback_adapter._attempt_timeout,
                    retry_interval=self._fallback_adapter._retry_interval,
                ),
            ) as stream:
                if not check_recovery:
                    stream._retry_on_chunk_sent = self._fallback_adapter._retry_on_chunk_sent
                should_set_current = not check_recovery
                first_token_timeout = self._fallback_adapter._first_token_timeout
                deadline = (
                    asyncio.get_running_loop().time() + first_token_timeout
                    if first_token_timeout is not None
                    else None
                )
                try:
                    while True:
                        try:
                            if deadline is None:
                                chunk = await stream.__anext__()
                            else:
                                # keep-alives reset the provider's read timeout, so bound the
                                # wait for the first output here; wait_for can drop a cancel
                                # before 3.12 (cpython#86296), a timeout scope does not
                                async with timeout_at(deadline):
                                    chunk = await stream.__anext__()
                                if chunk.has_response():
                                    deadline = None
                        except StopAsyncIteration:
                            break
                        if should_set_current:
                            should_set_current = False
                            self._current_stream = stream
                            self._fallback_adapter._active_instance = llm
                        yield chunk
                finally:
                    # the probe nests beside the request's real attempts; tell them apart
                    if check_recovery and stream._llm_request_span is not None:
                        stream._llm_request_span.set_attribute(
                            trace_types.ATTR_FALLBACK_RECOVERY, True
                        )

        except asyncio.TimeoutError:
            if check_recovery:
                logger.warning("LLM recovery timed out", extra={"llm": llm.label})
                raise

            logger.warning("LLM timed out; switching to the next model", extra={"llm": llm.label})

            raise
        except APIError as e:
            if check_recovery:
                logger.warning(
                    "LLM recovery failed",
                    exc_info=e,
                    extra={"llm": llm.label},
                )
                raise

            logger.warning(
                "LLM failed; switching to next model",
                exc_info=e,
                extra={"llm": llm.label},
            )
            raise
        except Exception:
            if check_recovery:
                logger.exception("LLM recovery failed", extra={"llm": llm.label})
                raise

            logger.exception("LLM failed; switching to the next model", extra={"llm": llm.label})
            raise

    def _record_recovery_failure(self, llm_status: _LLMStatus, error: BaseException) -> None:
        backoff = self._fallback_adapter._recovery_backoff
        if backoff is None:
            return
        llm_status.failures += 1
        now = asyncio.get_running_loop().time()
        delay = backoff.delay(llm_status.failures)
        retry_after = getattr(error, "retry_after", None)
        if isinstance(retry_after, (int, float)) and retry_after > delay:
            delay = float(retry_after)
        llm_status.next_check_at = now + delay

    def _try_recovery(self, llm: LLM) -> None:
        llm_status = self._fallback_adapter._status[
            self._fallback_adapter._llm_instances.index(llm)
        ]
        backoff = self._fallback_adapter._recovery_backoff
        if backoff is not None and asyncio.get_running_loop().time() < llm_status.next_check_at:
            return
        if llm_status.recovering_task is None or llm_status.recovering_task.done():

            async def _recover_llm_task(llm: LLM) -> None:
                # the probe is never served, so it must not carry the turn's llm_node
                # attributes; this task runs in its own context copy, so the turn keeps them
                gen_ai_telemetry._llm_request_attributes.set(None)
                try:
                    async for _ in self._try_generate(llm=llm, check_recovery=True):
                        pass

                    llm_status.available = True
                    llm_status.failures = 0
                    llm_status.next_check_at = 0.0
                    logger.info("LLM recovered", extra={"llm": llm.label})
                    self._fallback_adapter.emit(
                        "llm_availability_changed",
                        AvailabilityChangedEvent(llm=llm, available=True),
                    )
                except Exception as e:
                    self._record_recovery_failure(llm_status, e)
                    return

            llm_status.recovering_task = asyncio.create_task(_recover_llm_task(llm))

    async def _run(self) -> None:
        start_time = time.time()

        all_failed = all(not llm_status.available for llm_status in self._fallback_adapter._status)
        if all_failed:
            logger.error("all LLMs are unavailable, retrying")

        for i in self._fallback_adapter._llm_order():
            llm = self._fallback_adapter._llm_instances[i]
            llm_status = self._fallback_adapter._status[i]
            if llm_status.available or all_failed:
                self._fallback_adapter._attempt_id += 1
                attempt_id = self._fallback_adapter._attempt_id
                llm_status.selection_id = attempt_id
                text_sent: str = ""
                tool_calls_sent: list[str] = []
                try:
                    async for result in self._try_generate(llm=llm, check_recovery=False):
                        if result.delta:
                            if result.delta.content:
                                text_sent += result.delta.content
                            for tool_call in result.delta.tool_calls:
                                tool_calls_sent.append(tool_call.name)

                        self._event_ch.send_nowait(result)

                    # Restore this selection after concurrent failures without outranking
                    # a newer selection that has not failed.
                    llm_status.selection_id = max(llm_status.selection_id, attempt_id)
                    llm_status.failures = 0
                    llm_status.next_check_at = 0.0
                    if self._fallback_adapter._sticky and not llm_status.available:
                        llm_status.available = True
                        self._fallback_adapter.emit(
                            "llm_availability_changed",
                            AvailabilityChangedEvent(llm=llm, available=True),
                        )

                    # request-side attributes named the instance expected to serve; the
                    # response side names the one that did (from `llm`, not the adapter:
                    # concurrent requests may be served by different instances)
                    response_attrs = {
                        trace_types.ATTR_GEN_AI_RESPONSE_MODEL: llm.model,
                        **_provider_attr(llm),
                    }
                    if self._llm_request_span is not None:
                        self._llm_request_span.set_attributes(
                            {
                                trace_types.ATTR_FALLBACK_LABEL: llm.label,
                                trace_types.ATTR_FALLBACK_INDEX: i,
                                **response_attrs,
                            }
                        )
                    self._caller_span.set_attributes(response_attrs)
                    return
                except Exception as err:  # exceptions already logged inside _try_generate
                    llm_status.selection_id = 0
                    if llm_status.available:
                        llm_status.available = False
                        self._fallback_adapter.emit(
                            "llm_availability_changed",
                            AvailabilityChangedEvent(llm=llm, available=False),
                        )
                    if self._fallback_adapter._recovery_backoff is not None:
                        retry_after = getattr(err, "retry_after", None)
                        if isinstance(retry_after, (int, float)) and retry_after > 0:
                            now = asyncio.get_running_loop().time()
                            llm_status.next_check_at = max(
                                llm_status.next_check_at, now + float(retry_after)
                            )

                    if text_sent or tool_calls_sent:
                        extra = {"text_sent": text_sent, "tool_calls_sent": tool_calls_sent}
                        if not self._fallback_adapter._retry_on_chunk_sent:
                            logger.error(
                                "LLM failed after producing output; skipping retries",
                                extra={
                                    **extra,
                                    "llm": llm.label,
                                    "hint": "enable retry_on_chunk_sent to allow retries after partial output",
                                },
                            )
                            raise

                        logger.warning(
                            "LLM failed after producing output; retrying",
                            extra={**extra, "llm": llm.label},
                        )

            self._try_recovery(llm)

        raise APIConnectionError(
            f"all LLMs failed ({[llm.label for llm in self._fallback_adapter._llm_instances]}) after {time.time() - start_time} seconds"  # noqa: E501
        )

    async def _metrics_monitor_task(self, event_aiter: AsyncIterable[ChatChunk]) -> None:
        async for _ in event_aiter:
            pass
