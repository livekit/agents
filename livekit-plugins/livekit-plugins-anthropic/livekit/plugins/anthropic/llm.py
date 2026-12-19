# Copyright 2023 LiveKit, Inc.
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

import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal, cast

import httpx2 as httpx

import anthropic
from livekit.agents import APIConnectionError, APIStatusError, APITimeoutError, llm
from livekit.agents.llm import FunctionToolCall, ToolChoice
from livekit.agents.llm.chat_context import ChatContext
from livekit.agents.llm.tool_context import Tool
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import is_given

from .log import logger
from .models import ChatModels, Effort
from .utils import CACHE_CONTROL_EPHEMERAL

# Claude 4.6+ no longer supports prefilling (trailing assistant messages).
_NO_PREFILL_PATTERNS = ("claude-sonnet-4-6", "claude-opus-4-6")


def _model_disables_prefill(model: str) -> bool:
    """Return True if the model does not support assistant message prefilling."""
    return any(model.startswith(p) for p in _NO_PREFILL_PATTERNS)


_NO_FORCED_TOOL_CHOICE_PATTERNS = (
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-fable-5-1",
    "claude-mythos-5-1",
)


def _request_timeout(
    client_timeout: float | httpx.Timeout | None, conn_options: APIConnectOptions
) -> httpx.Timeout:
    # conn_options.timeout is a connect timeout. Passing it as a plain float would also
    # cap the read timeout, which has to cover a thinking pause between stream events.
    base = (
        client_timeout
        if isinstance(client_timeout, httpx.Timeout)
        else httpx.Timeout(client_timeout)
    )
    return httpx.Timeout(
        connect=conn_options.timeout, read=base.read, write=base.write, pool=base.pool
    )


@dataclass
class _LLMOptions:
    model: str | ChatModels
    user: NotGivenOr[str]
    temperature: NotGivenOr[float]
    parallel_tool_calls: NotGivenOr[bool]
    tool_choice: NotGivenOr[ToolChoice]
    caching: NotGivenOr[Literal["ephemeral"]]
    top_k: NotGivenOr[int]
    max_tokens: NotGivenOr[int]
    effort: NotGivenOr[Effort]
    strict_tool_schema: bool
    """If set to "ephemeral", the system prompt, tools, and chat history will be cached."""


class LLM(llm.LLM):
    def __init__(
        self,
        *,
        model: str | ChatModels = "claude-sonnet-4-6",
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        user: NotGivenOr[str] = NOT_GIVEN,
        client: anthropic.AsyncClient | None = None,
        top_k: NotGivenOr[int] = NOT_GIVEN,
        max_tokens: NotGivenOr[int] = NOT_GIVEN,
        effort: NotGivenOr[Effort] = NOT_GIVEN,
        temperature: NotGivenOr[float] = NOT_GIVEN,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        caching: NotGivenOr[Literal["ephemeral"]] = NOT_GIVEN,
        timeout: NotGivenOr[httpx.Timeout] = NOT_GIVEN,
        max_retries: NotGivenOr[int] = NOT_GIVEN,
        _strict_tool_schema: bool = True,
    ) -> None:
        """
        Create a new instance of Anthropic LLM.

        ``api_key`` must be set to your Anthropic API key, either using the argument or by setting
        the ``ANTHROPIC_API_KEY`` environmental variable.

        model (str | ChatModels): The model to use. Defaults to "claude-sonnet-4-6".
        api_key (str, optional): The Anthropic API key. Defaults to the ANTHROPIC_API_KEY environment variable.
        base_url (str, optional): The base URL for the Anthropic API. Defaults to None.
        user (str, optional): The user for the Anthropic API. Defaults to None.
        client (anthropic.AsyncClient | None): The Anthropic client to use. Defaults to None.
        max_retries (int, optional): Vendor client retries. Defaults to 0 because the framework
            owns retries via ``conn_options``.
        timeout (httpx2.Timeout | None): HTTP timeout configuration for the underlying httpx2 client.
            Defaults to ``httpx2.Timeout(5.0, read=30.0)``, which keeps a tight connect timeout
            while allowing up to 30 s between streamed chunks — long enough for Claude's
            adaptive-thinking phases without masking genuine network stalls.
            Pass a custom ``httpx2.Timeout`` to override (e.g. ``httpx2.Timeout(5.0, read=60.0)``
            for very large contexts or extended thinking budgets).
        effort (Effort, optional): How much the model reasons before it answers, from "low" to "max",
            sent as ``output_config.effort``. Lower effort shortens the time to the first token,
            which matters in voice. Not every model accepts every level. Defaults to the model's
            own default.
        temperature (float, optional): The temperature for the Anthropic API. Defaults to None.
        parallel_tool_calls (bool, optional): Whether to parallelize tool calls. Defaults to None.
        tool_choice (ToolChoice, optional): The tool choice for the Anthropic API. Defaults to "auto".
        caching (Literal["ephemeral"], optional): If set to "ephemeral", caching will be enabled for the system prompt, tools, and chat history.
        """  # noqa: E501

        super().__init__()

        self._forced_tool_choice_warned = False
        self._opts = _LLMOptions(
            model=model,
            user=user,
            temperature=temperature,
            parallel_tool_calls=parallel_tool_calls,
            tool_choice=tool_choice,
            caching=caching,
            top_k=top_k,
            max_tokens=max_tokens,
            effort=effort,
            strict_tool_schema=_strict_tool_schema,
        )
        anthropic_api_key = api_key if is_given(api_key) else os.environ.get("ANTHROPIC_API_KEY")
        if not anthropic_api_key:
            raise ValueError(
                "Anthropic API key is required, either as argument or set"
                " ANTHROPIC_API_KEY environment variable"
            )

        # also handed to the SDK client, which ignores a transport timeout equal to the
        # httpx default (5 s for everything) and would fall back to its own 600 s read
        http_timeout = timeout or httpx.Timeout(5.0, read=30.0)
        self._client = client or anthropic.AsyncClient(
            api_key=anthropic_api_key,
            base_url=base_url if is_given(base_url) else None,
            max_retries=max_retries if is_given(max_retries) else 0,
            timeout=http_timeout,
            http_client=httpx.AsyncClient(
                timeout=http_timeout,
                follow_redirects=True,
                limits=httpx.Limits(
                    max_connections=1000,
                    max_keepalive_connections=100,
                    keepalive_expiry=120,
                ),
            ),
        )

    async def _prewarm_impl(self) -> None:
        await self._client.models.list(limit=1)

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return self._client._base_url.netloc.decode("utf-8")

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
        extra = {}

        if is_given(extra_kwargs):
            extra.update(extra_kwargs)

        if is_given(self._opts.user):
            extra["metadata"] = {**(extra.get("metadata") or {}), "user_id": self._opts.user}

        # an output_config passed to chat(), including its own effort, takes precedence
        if is_given(self._opts.effort):
            extra["output_config"] = {
                "effort": self._opts.effort,
                **(extra.get("output_config") or {}),
            }

        # SDK 1.x dropped temperature/top_p/top_k from messages.create(). Older models
        # still honor them when they are merged into the request JSON.
        sampling: dict[str, Any] = {}
        if is_given(self._opts.temperature):
            sampling["temperature"] = self._opts.temperature
        if is_given(self._opts.top_k):
            sampling["top_k"] = self._opts.top_k
        # the same applies to extra_kwargs (the evals judges pass temperature there),
        # which override the options above
        for param in ("temperature", "top_p", "top_k"):
            if param in extra:
                sampling[param] = extra.pop(param)
        if sampling:
            extra_body = dict(extra.get("extra_body") or {})
            extra_body.update(sampling)
            extra["extra_body"] = extra_body

        extra["max_tokens"] = self._opts.max_tokens if is_given(self._opts.max_tokens) else 1024

        beta_flag: str | None = None
        if tools:
            from .tools import AnthropicTool

            tool_ctx = llm.ToolContext(tools)
            tool_schemas = tool_ctx.parse_function_tools(
                "anthropic", strict=self._opts.strict_tool_schema
            )

            for tool in tool_ctx.provider_tools:
                if isinstance(tool, AnthropicTool):
                    tool_schemas.append(tool.to_dict())
                    if tool.beta_flag:
                        beta_flag = tool.beta_flag

            extra["tools"] = tool_schemas

            tool_choice = tool_choice if is_given(tool_choice) else self._opts.tool_choice
            parallel_tool_calls = (
                parallel_tool_calls
                if is_given(parallel_tool_calls)
                else self._opts.parallel_tool_calls
            )
            anthropic_tool_choice: dict[str, Any] | None = None
            if is_given(tool_choice):
                anthropic_tool_choice = {"type": "auto"}
                if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
                    anthropic_tool_choice = {
                        "type": "tool",
                        "name": tool_choice["function"]["name"],
                    }
                elif isinstance(tool_choice, str):
                    if tool_choice == "required":
                        anthropic_tool_choice = {"type": "any"}
                    elif tool_choice == "none":
                        extra["tools"] = []
                        anthropic_tool_choice = None
            elif is_given(parallel_tool_calls):
                # Anthropic carries disable_parallel_tool_use on the tool_choice
                # object, so send the default "auto" choice to pass it along.
                anthropic_tool_choice = {"type": "auto"}

            if anthropic_tool_choice is not None:
                forced = anthropic_tool_choice["type"] in ("any", "tool")
                if forced and self._opts.model.startswith(_NO_FORCED_TOOL_CHOICE_PATTERNS):
                    if not self._forced_tool_choice_warned:
                        logger.warning(
                            "anthropic llm: this model does not support a forced "
                            "tool_choice; sending 'auto' instead",
                            extra={"lk.pii.model": self._opts.model},
                        )
                        self._forced_tool_choice_warned = True
                    anthropic_tool_choice = {"type": "auto"}
                if is_given(parallel_tool_calls):
                    anthropic_tool_choice["disable_parallel_tool_use"] = not parallel_tool_calls
                extra["tool_choice"] = anthropic_tool_choice

        # Claude 4.6+ does not support prefilling (trailing assistant messages).
        inject_trailing = _model_disables_prefill(self._opts.model)
        anthropic_ctx, extra_data = chat_ctx.to_provider_format(
            format="anthropic", inject_trailing_user_message=inject_trailing
        )
        messages = cast(list[anthropic.types.MessageParam], anthropic_ctx)
        if extra_data.system_messages:
            extra["system"] = [
                anthropic.types.TextBlockParam(text=content, type="text")
                for content in extra_data.system_messages
            ]

        # add cache control
        if self._opts.caching == "ephemeral":
            if extra.get("system"):
                extra["system"][-1]["cache_control"] = CACHE_CONTROL_EPHEMERAL

            if extra.get("tools"):
                extra["tools"][-1]["cache_control"] = CACHE_CONTROL_EPHEMERAL

            seen_assistant = False
            for msg in reversed(messages):
                if (
                    msg["role"] == "assistant"
                    and (content := msg["content"])
                    and not seen_assistant
                ):
                    content[-1]["cache_control"] = CACHE_CONTROL_EPHEMERAL  # type: ignore
                    seen_assistant = True

                elif msg["role"] == "user" and (content := msg["content"]) and seen_assistant:
                    content[-1]["cache_control"] = CACHE_CONTROL_EPHEMERAL  # type: ignore
                    break

        timeout = _request_timeout(self._client.timeout, conn_options)

        async def create_anthropic_stream() -> anthropic.AsyncStream[
            anthropic.types.RawMessageStreamEvent
        ]:
            if beta_flag:
                stream = await self._client.beta.messages.create(
                    betas=[beta_flag],
                    messages=messages,  # type: ignore[arg-type]
                    model=self._opts.model,
                    stream=True,
                    timeout=timeout,
                    **extra,
                )
            else:
                stream = await self._client.messages.create(
                    messages=messages,
                    model=self._opts.model,
                    stream=True,
                    timeout=timeout,
                    **extra,
                )
            return cast(anthropic.AsyncStream[anthropic.types.RawMessageStreamEvent], stream)

        return LLMStream(
            self,
            create_anthropic_stream=create_anthropic_stream,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
        )


# stop reasons that end a reply before the model finished it, with what fixes each
_TRUNCATION_REMEDY: dict[str, str] = {
    "max_tokens": "raise max_tokens on anthropic.LLM to let the model finish",
    "model_context_window_exceeded": "the chat context fills the model's window; shorten it",
}


class LLMStream(llm.LLMStream):
    def __init__(
        self,
        llm: LLM,
        *,
        create_anthropic_stream: Callable[
            [], Awaitable[anthropic.AsyncStream[anthropic.types.RawMessageStreamEvent]]
        ],
        chat_ctx: llm.ChatContext,
        tools: list[Tool],
        conn_options: APIConnectOptions,
    ) -> None:
        super().__init__(llm, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._create_anthropic_stream = create_anthropic_stream

        # current function call that we're waiting for full completion (args are streamed)
        self._tool_call_id: str | None = None
        self._fnc_name: str | None = None
        self._fnc_raw_arguments: str | None = None
        # a finished tool_use block is held until we know it was not cut off: Anthropic sends
        # content_block_stop for a block truncated by max_tokens too, and only the
        # message_delta that follows carries the stop_reason
        self._pending_tool_call: FunctionToolCall | None = None
        self._truncated_tool_call: FunctionToolCall | None = None
        self._stop_reason: str | None = None

        self._request_id: str = ""
        self._ignoring_cot = False  # ignore chain of thought
        self._input_tokens = 0
        self._cache_creation_tokens = 0
        self._cache_read_tokens = 0
        self._output_tokens = 0

    async def _run(self) -> None:
        retryable = True
        # a held tool call is not sent yet, so a failed attempt can still be retried;
        # what it held must not leak into the retry
        self._pending_tool_call = self._truncated_tool_call = None
        self._stop_reason = None
        try:
            async with await self._create_anthropic_stream() as stream:
                async for event in stream:
                    chat_chunk = self._parse_event(event)
                    if chat_chunk is not None:
                        self._event_ch.send_nowait(chat_chunk)
                        retryable = False

                # a stream that ended without reporting a stop_reason has nothing to check
                # the held call against, so it goes out as before this check existed
                if (chat_chunk := self._flush_pending_tool_call()) is not None:
                    self._event_ch.send_nowait(chat_chunk)

                # https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching#tracking-cache-performance
                prompt_token = (
                    self._input_tokens + self._cache_creation_tokens + self._cache_read_tokens
                )
                self._event_ch.send_nowait(
                    llm.ChatChunk(
                        id=self._request_id,
                        usage=llm.CompletionUsage(
                            completion_tokens=self._output_tokens,
                            prompt_tokens=prompt_token,
                            total_tokens=prompt_token + self._output_tokens,
                            prompt_cached_tokens=self._cache_read_tokens,
                            cache_creation_tokens=self._cache_creation_tokens,
                            cache_read_tokens=self._cache_read_tokens,
                        ),
                    )
                )
        except anthropic.APITimeoutError as e:
            raise APITimeoutError(retryable=retryable) from e
        except anthropic.APIStatusError as e:
            raise APIStatusError(
                e.message,
                status_code=e.status_code,
                request_id=e.request_id,
                body=e.body,
            ) from e
        except Exception as e:
            raise APIConnectionError(retryable=retryable) from e

        if self._truncated_tool_call is not None:
            # running a call with half its arguments would be wrong, and dropping it silently
            # leaves the user waiting on a turn that never answers; a retry hits the same limit
            raise APIStatusError(
                f"anthropic llm: the tool call {self._truncated_tool_call.name!r} was cut off "
                f"(stop_reason={self._stop_reason}) after {self._output_tokens} output tokens; "
                f"{_TRUNCATION_REMEDY.get(self._stop_reason or '', '')}",
                request_id=self._request_id or None,
                retryable=False,
            )

    def _flush_pending_tool_call(self) -> llm.ChatChunk | None:
        if self._pending_tool_call is None:
            return None

        tool_call, self._pending_tool_call = self._pending_tool_call, None
        return llm.ChatChunk(
            id=self._request_id,
            delta=llm.ChoiceDelta(role="assistant", tool_calls=[tool_call]),
        )

    def _parse_event(self, event: anthropic.types.RawMessageStreamEvent) -> llm.ChatChunk | None:
        if event.type == "message_start":
            self._request_id = event.message.id
            self._input_tokens = event.message.usage.input_tokens
            self._output_tokens = event.message.usage.output_tokens
            if event.message.usage.cache_creation_input_tokens:
                self._cache_creation_tokens = event.message.usage.cache_creation_input_tokens
            if event.message.usage.cache_read_input_tokens:
                self._cache_read_tokens = event.message.usage.cache_read_input_tokens
        elif event.type == "message_delta":
            # usage on message_delta is cumulative: it replaces the message_start counts
            usage = event.usage
            self._output_tokens = usage.output_tokens
            if usage.input_tokens is not None:
                self._input_tokens = usage.input_tokens
            if usage.cache_creation_input_tokens is not None:
                self._cache_creation_tokens = usage.cache_creation_input_tokens
            if usage.cache_read_input_tokens is not None:
                self._cache_read_tokens = usage.cache_read_input_tokens

            if event.delta.stop_reason is None:
                # a message can carry several message_delta events and the stop_reason is
                # optional on each; one without it says nothing about the held tool call
                return None

            self._stop_reason = event.delta.stop_reason
            if self._stop_reason in _TRUNCATION_REMEDY:
                if self._pending_tool_call is not None:
                    # the last block was a tool_use, so it is the one the limit cut off
                    self._truncated_tool_call = self._pending_tool_call
                    self._pending_tool_call = None
                else:
                    logger.warning(
                        f"anthropic llm: the reply was cut off "
                        f"(stop_reason={self._stop_reason}); "
                        f"{_TRUNCATION_REMEDY[self._stop_reason]}",
                        extra={"output_tokens": self._output_tokens},
                    )
            return self._flush_pending_tool_call()
        elif event.type == "content_block_start":
            # a new block means the held tool call ran to its end
            pending_chunk = self._flush_pending_tool_call()
            if event.content_block.type == "tool_use":
                self._tool_call_id = event.content_block.id
                self._fnc_name = event.content_block.name
                self._fnc_raw_arguments = ""
            return pending_chunk
        elif event.type == "content_block_delta":
            delta = event.delta
            if delta.type == "text_delta":
                text = delta.text

                if self._tools is not None:
                    # anthropic may inject COC when using functions
                    if text.startswith("<thinking>"):
                        self._ignoring_cot = True
                    elif self._ignoring_cot and "</thinking>" in text:
                        text = text.split("</thinking>")[-1]
                        self._ignoring_cot = False

                if self._ignoring_cot:
                    return None

                return llm.ChatChunk(
                    id=self._request_id,
                    delta=llm.ChoiceDelta(content=text, role="assistant"),
                )
            elif delta.type == "input_json_delta":
                assert self._fnc_raw_arguments is not None
                self._fnc_raw_arguments += delta.partial_json

        elif event.type == "content_block_stop":
            if self._tool_call_id is not None:
                assert self._fnc_name is not None
                assert self._fnc_raw_arguments is not None

                self._pending_tool_call = FunctionToolCall(
                    arguments=self._fnc_raw_arguments or "",
                    name=self._fnc_name or "",
                    call_id=self._tool_call_id or "",
                )
                self._tool_call_id = self._fnc_raw_arguments = self._fnc_name = None

        return None
