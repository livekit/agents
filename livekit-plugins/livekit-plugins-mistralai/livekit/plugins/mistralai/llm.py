from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from typing import Any

import httpx2  # mistralai raises httpx2.TimeoutException from its http client

from livekit.agents import APIConnectionError, APIStatusError, APITimeoutError, llm
from livekit.agents.llm import (
    ChatChunk,
    ChatContext,
    ToolChoice,
)
from livekit.agents.llm._provider_format.utils import convert_mid_conversation_instructions
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import is_given, shortuuid
from mistralai.client import Mistral
from mistralai.client.errors import HTTPValidationError, SDKError
from mistralai.client.models import PromptTokensDetails, ReasoningEffort, TextChunk

from .log import logger
from .models import ChatModels, warn_if_deprecated_model

DEFAULT_MODEL: ChatModels = "mistral-5-nano"


@dataclass
class _LLMOptions:
    model: ChatModels | str = DEFAULT_MODEL
    max_completion_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    random_seed: int | None = None
    tool_choice: ToolChoice | None = None
    reasoning_effort: ReasoningEffort | None = None


@dataclass
class _PendingFunctionCall:
    """Accumulates streamed function call deltas."""

    id: str
    name: str
    tool_call_id: str
    arguments: str = ""


class LLM(llm.LLM):
    def __init__(
        self,
        *,
        client: Mistral | None = None,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        model: NotGivenOr[ChatModels | str] = NOT_GIVEN,
        temperature: NotGivenOr[float] = NOT_GIVEN,
        top_p: NotGivenOr[float] = NOT_GIVEN,
        presence_penalty: NotGivenOr[float] = NOT_GIVEN,
        frequency_penalty: NotGivenOr[float] = NOT_GIVEN,
        random_seed: NotGivenOr[int] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        max_completion_tokens: NotGivenOr[int] = NOT_GIVEN,
        reasoning_effort: NotGivenOr[ReasoningEffort] = NOT_GIVEN,
    ) -> None:
        """Create a new instance of MistralAI LLM.

        Args:
            client: Optional pre-configured MistralAI client instance.
            api_key: Your Mistral AI API key. If not provided, will use
                the ``MISTRAL_API_KEY`` environment variable.
            model: The Mistral AI model to use, default is
                ``"mistral-5-nano"``.
            temperature: The temperature to use the LLM with.
            top_p: Nucleus sampling parameter.
            presence_penalty: Penalize new tokens based on their presence
                in the text so far.
            frequency_penalty: Penalize new tokens based on their
                frequency in the text so far.
            random_seed: Random seed for reproducibility.
            tool_choice: Default tool choice strategy
                (``"auto"``, ``"required"``, ``"none"``).
            max_completion_tokens: The max. number of tokens the LLM can
                output.
            reasoning_effort: How much the model reasons before answering.
                Left unset, the server default applies.
        """
        super().__init__()
        self._opts = _LLMOptions()
        self.update_options(
            model=model,
            max_completion_tokens=max_completion_tokens,
            temperature=temperature,
            top_p=top_p,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            random_seed=random_seed,
            tool_choice=tool_choice,
            reasoning_effort=reasoning_effort,
        )

        mistral_api_key = api_key if is_given(api_key) else os.environ.get("MISTRAL_API_KEY")
        if not client and not mistral_api_key:
            raise ValueError("Mistral AI API key is required. Set MISTRAL_API_KEY or pass api_key")
        self._client = client or Mistral(api_key=mistral_api_key)

    async def _prewarm_impl(self) -> None:
        await self._client.models.list_async()

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "MistralAI"

    def update_options(
        self,
        *,
        model: NotGivenOr[ChatModels | str] = NOT_GIVEN,
        max_completion_tokens: NotGivenOr[int] = NOT_GIVEN,
        temperature: NotGivenOr[float] = NOT_GIVEN,
        top_p: NotGivenOr[float] = NOT_GIVEN,
        presence_penalty: NotGivenOr[float] = NOT_GIVEN,
        frequency_penalty: NotGivenOr[float] = NOT_GIVEN,
        random_seed: NotGivenOr[int] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        reasoning_effort: NotGivenOr[ReasoningEffort] = NOT_GIVEN,
    ) -> None:
        if is_given(model):
            self._opts.model = model
            warn_if_deprecated_model(model)
        if is_given(max_completion_tokens):
            self._opts.max_completion_tokens = max_completion_tokens
        if is_given(temperature):
            self._opts.temperature = temperature
        if is_given(top_p):
            self._opts.top_p = top_p
        if is_given(presence_penalty):
            self._opts.presence_penalty = presence_penalty
        if is_given(frequency_penalty):
            self._opts.frequency_penalty = frequency_penalty
        if is_given(random_seed):
            self._opts.random_seed = random_seed
        if is_given(tool_choice):
            self._opts.tool_choice = tool_choice
        if is_given(reasoning_effort):
            self._opts.reasoning_effort = reasoning_effort

    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> LLMStream:
        call_kwargs: dict[str, Any] = {
            k: v
            for k, v in (
                ("max_tokens", self._opts.max_completion_tokens),
                ("temperature", self._opts.temperature),
                ("top_p", self._opts.top_p),
                ("presence_penalty", self._opts.presence_penalty),
                ("frequency_penalty", self._opts.frequency_penalty),
                ("random_seed", self._opts.random_seed),
                ("reasoning_effort", self._opts.reasoning_effort),
                ("tool_choice", tool_choice if is_given(tool_choice) else self._opts.tool_choice),
            )
            if v is not None
        }
        if is_given(parallel_tool_calls):
            call_kwargs["parallel_tool_calls"] = parallel_tool_calls
        if is_given(extra_kwargs):
            call_kwargs.update(extra_kwargs)

        return LLMStream(
            self,
            model=self._opts.model,
            client=self._client,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
            extra_kwargs=call_kwargs,
        )


class LLMStream(llm.LLMStream):
    def __init__(
        self,
        llm_v: LLM,
        *,
        model: str | ChatModels,
        client: Mistral,
        chat_ctx: ChatContext,
        tools: list[llm.Tool],
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        extra_kwargs: dict[str, Any],
    ) -> None:
        super().__init__(llm_v, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._model = model
        self._client = client
        self._extra_kwargs = extra_kwargs
        self._tool_ctx = llm.ToolContext(tools)

    async def _run(self) -> None:
        if self._tool_ctx.provider_tools:
            logger.warning(
                "Mistral Chat Completions API does not support provider tools; skipping %s",
                [t.id for t in self._tool_ctx.provider_tools],
            )

        retryable = True

        try:
            chat_ctx = convert_mid_conversation_instructions(self._chat_ctx)
            messages, _ = chat_ctx.to_provider_format(format="openai")
            for msg in messages:
                if msg.get("role") == "developer":
                    msg["role"] = "system"
            if messages and messages[-1].get("role") == "assistant":
                messages.append({"role": "user", "content": "(empty)"})
            tools_list = self._tool_ctx.parse_function_tools("openai", strict=True)

            call_kwargs = dict(self._extra_kwargs)
            if tools_list:
                call_kwargs["tools"] = tools_list

            async_response = await self._client.chat.stream_async(
                model=self._model,
                messages=messages,
                timeout_ms=int(self._conn_options.timeout * 1000),
                **call_kwargs,
            )

            pending_fnc_calls: dict[int, _PendingFunctionCall] = {}

            async with async_response:
                async for ev in async_response:
                    chunk = ev.data
                    for choice in chunk.choices:
                        if choice.finish_reason == "error":
                            raise APIStatusError(
                                "Mistral stream terminated with finish_reason='error'",
                                status_code=500,
                                request_id=chunk.id,
                                retryable=retryable,
                            )
                        for chat_chunk in _parse_completion_delta(
                            chunk_id=chunk.id,
                            delta=choice.delta,
                            finish_reason=choice.finish_reason,
                            pending_fnc_calls=pending_fnc_calls,
                        ):
                            retryable = False
                            self._event_ch.send_nowait(chat_chunk)

                    if chunk.usage is not None:
                        details = chunk.usage.prompt_tokens_details
                        cached_tokens = (
                            (details.cached_tokens or 0)
                            if isinstance(details, PromptTokensDetails)
                            else 0
                        )
                        self._event_ch.send_nowait(
                            ChatChunk(
                                id=chunk.id,
                                usage=llm.CompletionUsage(
                                    completion_tokens=chunk.usage.completion_tokens or 0,
                                    prompt_tokens=chunk.usage.prompt_tokens or 0,
                                    prompt_cached_tokens=cached_tokens,
                                    total_tokens=chunk.usage.total_tokens or 0,
                                ),
                            )
                        )

            for chat_chunk in _flush_pending_by_index(pending_fnc_calls):
                self._event_ch.send_nowait(chat_chunk)

        except (APIStatusError, APITimeoutError, APIConnectionError):
            raise
        except (asyncio.TimeoutError, httpx2.TimeoutException) as e:
            raise APITimeoutError(retryable=retryable) from e
        except (SDKError, HTTPValidationError) as e:
            raise APIStatusError(
                e.message,
                status_code=e.status_code,
                request_id=e.headers.get("x-request-id"),
                body=e.body,
                retryable=retryable and (e.status_code == 408 or e.status_code >= 500),
            ) from e
        except Exception as e:
            raise APIConnectionError(retryable=retryable) from e


def _parse_completion_delta(
    *,
    chunk_id: str,
    delta: Any,
    finish_reason: str | None,
    pending_fnc_calls: dict[int, _PendingFunctionCall],
) -> list[ChatChunk]:
    chunks: list[ChatChunk] = []

    content = delta.content
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "".join(part.text for part in content if isinstance(part, TextChunk))
    else:
        text = ""
    if text:
        chunks.append(ChatChunk(id=chunk_id, delta=llm.ChoiceDelta(content=text, role="assistant")))

    if isinstance(delta.tool_calls, list):
        for tc in delta.tool_calls:
            call_index = (
                tc.index if tc.index is not None else max(pending_fnc_calls.keys(), default=-1) + 1
            )
            call_id = tc.id if tc.id not in (None, "null") else ""
            name = tc.function.name if tc.function else ""
            args = tc.function.arguments if tc.function else ""
            if isinstance(args, dict):
                args = json.dumps(args)

            existing = pending_fnc_calls.get(call_index)
            if (
                existing is not None
                and call_id
                and existing.tool_call_id
                and existing.tool_call_id != call_id
            ):
                chunks.append(_pending_to_chunk(existing))
                existing = None

            if existing is None:
                pending_fnc_calls[call_index] = _PendingFunctionCall(
                    id=chunk_id, name=name, tool_call_id=call_id, arguments=args
                )
            else:
                if name:
                    existing.name = name
                if call_id and not existing.tool_call_id:
                    existing.tool_call_id = call_id
                existing.arguments += args

    if finish_reason == "tool_calls":
        chunks.extend(_flush_pending_by_index(pending_fnc_calls))

    return chunks


def _pending_to_chunk(fnc: _PendingFunctionCall) -> ChatChunk:
    return ChatChunk(
        id=fnc.id,
        delta=llm.ChoiceDelta(
            role="assistant",
            tool_calls=[
                llm.FunctionToolCall(
                    name=fnc.name,
                    arguments=fnc.arguments,
                    call_id=fnc.tool_call_id or shortuuid("tool_call_"),
                )
            ],
        ),
    )


def _flush_pending_by_index(pending: dict[int, _PendingFunctionCall]) -> list[ChatChunk]:
    chunks = [_pending_to_chunk(fnc) for fnc in pending.values()]
    pending.clear()
    return chunks
