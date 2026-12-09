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

import os

from openai.types import ReasoningEffort

from livekit.agents.llm import ToolChoice
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given
from livekit.plugins.openai import LLM as OpenAILLM

from .models import MossChatModels

MOSS_BASE_URL = "https://inference.moss.dev/v1"


class LLM(OpenAILLM):
    def __init__(
        self,
        *,
        model: str | MossChatModels = "moss/fastlane-1",
        indexes: NotGivenOr[str | list[str]] = NOT_GIVEN,
        project_id: NotGivenOr[str] = NOT_GIVEN,
        project_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: str = MOSS_BASE_URL,
        temperature: NotGivenOr[float] = NOT_GIVEN,
        top_p: NotGivenOr[float] = NOT_GIVEN,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        reasoning_effort: NotGivenOr[ReasoningEffort] = NOT_GIVEN,
        max_completion_tokens: NotGivenOr[int] = NOT_GIVEN,
    ) -> None:
        """Create an LLM that answers through Moss Inference.

        Args:
            model: ``moss/fastlane-1``, or a vendor model that Moss calls, such as
                ``anthropic/claude-haiku-5.5``.
            indexes: Moss indexes to search before the model answers. Moss adds what it finds to
                the prompt. Without it, Moss searches the project's default indexes, if it has
                any, and an empty list turns the search off.
            project_id: Moss project ID. Defaults to the ``MOSS_PROJECT_ID`` environment variable.
            project_key: Moss project key. Defaults to the ``MOSS_PROJECT_KEY`` environment variable.
            reasoning_effort: How long a reasoning model thinks before it answers. ``"none"``
                gives a voice agent the fastest first token.
        """
        project_id = _credential(project_id, "MOSS_PROJECT_ID")
        project_key = _credential(project_key, "MOSS_PROJECT_KEY")
        if not project_id or not project_key:
            raise ValueError(
                "Moss credentials are required: pass project_id and project_key, "
                "or set MOSS_PROJECT_ID and MOSS_PROJECT_KEY"
            )

        headers: NotGivenOr[dict[str, str]] = NOT_GIVEN
        if is_given(indexes):
            names = [indexes] if isinstance(indexes, str) else list(indexes)
            if not all(name.strip() for name in names):
                raise ValueError("Moss index names cannot be empty")
            headers = {"X-Moss-Indexes": ",".join(names)} if names else {"X-Moss-Retrieve": "off"}

        super().__init__(
            model=model,
            api_key=f"{project_id}:{project_key}",
            base_url=base_url,
            temperature=temperature,
            top_p=top_p,
            parallel_tool_calls=parallel_tool_calls,
            tool_choice=tool_choice,
            reasoning_effort=reasoning_effort,
            max_completion_tokens=max_completion_tokens,
            extra_headers=headers,
        )

    @property
    def provider(self) -> str:
        return "Moss"


def _credential(value: NotGivenOr[str], variable: str) -> str:
    return ((value if is_given(value) else os.environ.get(variable)) or "").strip()
