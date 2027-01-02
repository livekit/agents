# GENERATED FILE -- DO NOT EDIT.
# From #[host(facade)] traits in lk-agents-abi.

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Generic, Literal, cast

from .. import _bindings, _core
from ..log import logger
from ..types import NOT_GIVEN
from ..utils import is_given
from . import llm_availability
from .llm import LLM, LLMStream, TEvent

if TYPE_CHECKING:
    from collections.abc import Sequence

    from livekit.agents.llm import ChatContext, Tool, ToolChoice

    from .. import llm
    from ..types import NotGivenOr
    from .chat_items import MetricsMetadata
    from .connect import APIConnectOptions
    from .llm_fallback import AvailabilityChanged


class FallbackAdapter(_core.FallbackLlm, LLM[Literal["llm_availability_changed"] | TEvent], Generic[TEvent]):
    """`llm.FallbackAdapter`: several LLMs behind one; a failed one is skipped until it recovers."""

    if TYPE_CHECKING:
        _members: list[LLM[Any]]

        def _core_failed(self, error: BaseException, recoverable: bool) -> None: ...

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _bindings.refuse_overrides(cls, ("chat",), "session.llm_node")

    def __init__(
        self,
        llm: Sequence[LLM[Any]],
        *,
        attempt_timeout: float = 5.0,
        max_retry_per_llm: int = 0,
        retry_interval: float = 0.5,
        sticky: bool = False,
    ) -> None:
        """Several LLMs behind one: a failed one is skipped until it recovers.

        Args:
            llm: The LLMs, in order of preference.
            attempt_timeout: The timeout of one attempt.
            max_retry_per_llm: Retries of each before moving to the next.
            retry_interval: The wait between retries.
            sticky: Keep the LLM that last served until it fails, even once a preferred one
                recovers; on failure the rest are tried in order.
        """
        _core.FallbackLlm.__init__(
            self,
            llm,
            attempt_timeout=attempt_timeout,
            max_retry_per_llm=max_retry_per_llm,
            retry_interval=retry_interval,
            sticky=sticky,
        )
        self._members = list(llm)
        LLM.__init__(self)

    def _core_availability_changed(self, ev: AvailabilityChanged) -> None:
        self.emit(
            "llm_availability_changed",
            llm_availability.AvailabilityChangedEvent(self._members[ev.index], ev.available),
        )

    def _core_all_unavailable(self) -> None:
        logger.error("all LLMs are unavailable, retrying..")

    @property
    def _active(self) -> LLM[Any]:
        return self._members[self._core_active_index]

    @property
    def model(self) -> str:
        return self._active.model

    @property
    def provider(self) -> str:
        return self._active.provider

    @property
    def metrics_metadata(self) -> MetricsMetadata:
        return self._active.metrics_metadata

    async def aclose(self) -> None:
        await LLM.aclose(self)
        await _core.FallbackLlm.aclose(self)

    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[Tool] | None = None,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ) -> LLMStream:
        return FallbackLLMStream(
            llm=cast("llm.FallbackAdapter", self),
            chat_ctx=chat_ctx,
            tools=tools,
            parallel_tool_calls=parallel_tool_calls if is_given(parallel_tool_calls) else None,
            tool_choice=tool_choice if is_given(tool_choice) else None,
            extra_kwargs=extra_kwargs if is_given(extra_kwargs) else None,
            conn_options=conn_options if is_given(conn_options) else None,
        )


class FallbackLLMStream(LLMStream):
    """`llm.FallbackAdapter.chat()`: the chain's completion, which retries and falls back."""

    _core_native_retries = True
    _llm: llm.FallbackAdapter

    def __init__(
        self,
        *,
        llm: llm.FallbackAdapter,
        chat_ctx: ChatContext,
        tools: list[Tool] | None,
        parallel_tool_calls: bool | None,
        tool_choice: ToolChoice | None,
        extra_kwargs: dict[str, Any] | None,
        conn_options: APIConnectOptions | None,
    ) -> None:
        super().__init__(
            llm=llm,
            chat_ctx=chat_ctx,
            tools=tools,
            conn_options=conn_options if conn_options is not None else NOT_GIVEN,
        )
        self._parallel_tool_calls: bool | None = parallel_tool_calls
        self._tool_choice: ToolChoice | None = tool_choice
        self._extra_kwargs: dict[str, Any] | None = extra_kwargs
        self._given_conn_options: APIConnectOptions | None = conn_options

    async def _core_open(self) -> _core.FallbackLlmChunks:
        return await self._llm._core_native_chat(
            chat_ctx=self._chat_ctx,
            tools=self._tools,
            parallel_tool_calls=self._parallel_tool_calls,
            tool_choice=self._tool_choice,
            extra_kwargs=self._extra_kwargs,
            conn_options=self._given_conn_options,
        )

    _run = LLMStream._core_run_native


FallbackLLMStream.__module__ = "livekit.agents.llm"
