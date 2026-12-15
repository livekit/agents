# Copyright 2026 LiveKit, Inc.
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

from typing import Any

import openai

from livekit.agents.llm import ToolChoice
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given
from livekit.plugins.openai.llm import _VLMRunLLM

from ._common import openai_base_url, resolve_api_key
from .log import logger
from .models import ChatModels


class LLM(_VLMRunLLM):
    def __init__(
        self,
        *,
        model: str | ChatModels = "qwen/qwen3.8-27b",
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        client: openai.AsyncClient | None = None,
        temperature: NotGivenOr[float] = NOT_GIVEN,
        top_p: NotGivenOr[float] = NOT_GIVEN,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        max_completion_tokens: NotGivenOr[int] = NOT_GIVEN,
        extra_body: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
        max_retries: NotGivenOr[int] = NOT_GIVEN,
    ) -> None:
        """Create a new instance of a VLM Run gateway LLM.

        Deprecated: use ``openai.LLM.with_vlmrun()`` from ``livekit-plugins-openai``, which this
        class now wraps. It keeps its own defaults (``qwen/qwen3.8-27b``, and ``base_url`` from
        ``VLMRUN_GATEWAY_BASE_URL``, then ``VLMRUN_GATEWAY_URL``, then
        ``https://gateway.vlm.run``) and will be removed in a future release.

        Args:
            model: Gateway model id. Defaults to ``qwen/qwen3.8-27b``.
            api_key: VLM Run API key. Defaults to ``VLMRUN_API_KEY``.
            base_url: Gateway root URL, without the ``/openai`` suffix.
            client: A preconfigured ``openai.AsyncClient``; overrides key and URL.
            temperature: Sampling temperature.
            top_p: Nucleus sampling.
            parallel_tool_calls: Allow parallel tool calls.
            tool_choice: Tool choice strategy.
            max_completion_tokens: Maximum tokens per reply.
            extra_body: Gateway-specific fields, such as ``method`` or ``method_params``.
            max_retries: Retries made by the openai client.
        """
        logger.warning("'vlmrun.LLM' is deprecated; use 'openai.LLM.with_vlmrun()' instead")
        super().__init__(
            model=model,
            api_key=resolve_api_key(api_key if is_given(api_key) else None),
            base_url=openai_base_url(base_url if is_given(base_url) else None),
            client=client,
            temperature=temperature,
            top_p=top_p,
            parallel_tool_calls=parallel_tool_calls,
            tool_choice=tool_choice,
            max_completion_tokens=max_completion_tokens,
            extra_body=extra_body,
            max_retries=max_retries,
        )
