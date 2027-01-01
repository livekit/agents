from __future__ import annotations

import asyncio
import os
from typing import Any

from livekit.agents import llm
from livekit.agents.inference import InferenceClass
from livekit.agents.inference.llm import ReasoningEffort
from livekit.agents.llm import ChatContext, ToolChoice
from livekit.agents.llm.utils import convert_mid_conversation_instructions
from livekit.agents.types import (
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import is_given
from livekit.plugins.openai import LLM as OpenAILLM

from .models import LLMModels

# Model API ids for which mid-conversation system messages are inlined by default. The
# per-turn instructions LiveKit appends as trailing system messages
# (``generate_reply(instructions=...)``, expressive TTS guides) are rewritten as
# ``<instructions>``-wrapped user messages for these models, the same treatment the
# Gemini, Anthropic, Bedrock and Mistral serializers apply. The list is deliberately
# explicit rather than a family match: chat-template behaviour varies by generation
# within a family (Qwen3.5 rejects a later system turn, Qwen3 renders it), so each id
# is opted in once its behaviour has been checked. Any other model, including other
# Qwen ids and dedicated deployments, receives the request unchanged unless
# ``inline_mid_conversation_instructions`` is passed explicitly.
_INLINE_INSTRUCTIONS_MODELS = frozenset(
    {
        "Qwen/Qwen3.8-27B",
    }
)
_INLINE_INSTRUCTIONS_MODELS_LOWER = frozenset(m.lower() for m in _INLINE_INSTRUCTIONS_MODELS)


def _supports_inline_instructions(model: str) -> bool:
    return model.lower() in _INLINE_INSTRUCTIONS_MODELS_LOWER


class LLM(llm.LLM):
    """Baseten's OpenAI-compatible chat completions: the OpenAI plugin's client, its requests'
    mid-conversation instructions rewritten first for the models that need it. Its events come
    from this object."""

    def __init__(
        self,
        *,
        model: str | LLMModels = "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
        api_key: NotGivenOr[str] = NOT_GIVEN,
        user: NotGivenOr[str] = NOT_GIVEN,
        safety_identifier: NotGivenOr[str] = NOT_GIVEN,
        prompt_cache_key: NotGivenOr[str] = NOT_GIVEN,
        temperature: NotGivenOr[float] = NOT_GIVEN,
        top_p: NotGivenOr[float] = NOT_GIVEN,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        reasoning_effort: NotGivenOr[ReasoningEffort] = NOT_GIVEN,
        base_url: NotGivenOr[str] = "https://inference.baseten.co/v1",
        inline_mid_conversation_instructions: NotGivenOr[bool] = NOT_GIVEN,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
    ):
        """
        Create a new instance of Baseten LLM.

        ``api_key`` must be set to your Baseten API key, either using the argument or by setting
        the ``BASETEN_API_KEY`` environmental variable.

        ``inline_mid_conversation_instructions`` controls how system messages that appear
        after the conversation has started (e.g. ``generate_reply(instructions=...)``) are
        sent. When ``True`` they are rewritten as ``<instructions>``-wrapped user messages,
        which some chat templates require because they only accept a leading system
        message. When ``False`` they are sent as-is, which is what models whose template
        renders system turns anywhere (GLM, Llama, Kimi, DeepSeek) expect. The default is
        ``True`` only for ``Qwen/Qwen3.8-27B`` and ``False`` for every other model id; pass
        it explicitly for other models and for dedicated deployments.
        """
        api_key = api_key if is_given(api_key) else os.environ.get("BASETEN_API_KEY", "")
        if not api_key:
            raise ValueError(
                "BASETEN_API_KEY is required, either as argument or set BASETEN_API_KEY environmental variable"  # noqa: E501
            )

        if not is_given(reasoning_effort):
            if model == "openai/gpt-oss-120b":
                reasoning_effort = "low"

        if not is_given(inline_mid_conversation_instructions):
            inline_mid_conversation_instructions = _supports_inline_instructions(model)
        self._inline_mid_conversation_instructions = inline_mid_conversation_instructions

        super().__init__(conn_options=conn_options)
        self._client = OpenAILLM(
            conn_options=conn_options,
            model=model,
            api_key=api_key,
            base_url=base_url,
            user=user,
            safety_identifier=safety_identifier,
            prompt_cache_key=prompt_cache_key,
            temperature=temperature,
            top_p=top_p,
            parallel_tool_calls=parallel_tool_calls,
            tool_choice=tool_choice,
            reasoning_effort=reasoning_effort,
            _provider="baseten",
        )
        self._client.on("error", lambda ev: self.emit("error", ev))
        self._client.on("metrics_collected", lambda ev: self.emit("metrics_collected", ev))

    @property
    def model(self) -> str:
        return self._client.model

    @property
    def provider(self) -> str:
        return "baseten"

    def update_options(
        self,
        *,
        model: NotGivenOr[str] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> None:
        """Read by the next ``chat()``. ``extra_kwargs`` replaces the persistent kwargs."""
        self._client.update_options(model=model, extra_kwargs=extra_kwargs)

    def prewarm(self, *, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self._client.prewarm(loop=loop)

    async def aclose(self) -> None:
        await self._client.aclose()

    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options: NotGivenOr[APIConnectOptions] = NOT_GIVEN,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        response_format: NotGivenOr[Any] = NOT_GIVEN,
        inference_class: NotGivenOr[InferenceClass] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> llm.LLMStream:
        if self._inline_mid_conversation_instructions:
            # Rewrite mid-conversation system messages before the OpenAI serializer sees
            # them. It passes system messages through as-is, so with none left after the
            # preamble the request is exactly what the OpenAI-compatible endpoint expects.
            # Returns a new ChatContext; the caller's context is left untouched.
            chat_ctx = convert_mid_conversation_instructions(chat_ctx)

        return self._client.chat(
            chat_ctx=chat_ctx,
            tools=tools,
            conn_options=conn_options,
            parallel_tool_calls=parallel_tool_calls,
            tool_choice=tool_choice,
            response_format=response_format,
            inference_class=inference_class,
            extra_kwargs=extra_kwargs,
        )
