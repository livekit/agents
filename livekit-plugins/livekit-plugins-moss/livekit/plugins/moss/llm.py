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

import httpx2 as httpx
import openai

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
        model: str | MossChatModels = "moss/fastlane-beta",
        project_id: NotGivenOr[str] = NOT_GIVEN,
        project_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: str = MOSS_BASE_URL,
        client: openai.AsyncClient | None = None,
        user: NotGivenOr[str] = NOT_GIVEN,
        temperature: NotGivenOr[float] = NOT_GIVEN,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        timeout: httpx.Timeout | None = None,
        max_retries: NotGivenOr[int] = NOT_GIVEN,
    ) -> None:
        """Create a new instance of Moss Inference LLM.

        Args:
            model: Model to use.
            project_id: Moss project ID. Defaults to ``MOSS_PROJECT_ID``.
            project_key: Moss project key. Defaults to ``MOSS_PROJECT_KEY``.
            base_url: Moss Inference endpoint.
            client: OpenAI client to use as is. ``base_url``, ``timeout`` and
                ``max_retries`` do not apply to it.
            user: End-user identifier sent with each request.
            temperature: Sampling temperature.
            parallel_tool_calls: Whether the model may call several tools in one turn.
            tool_choice: How the model chooses tools.
            timeout: HTTP timeout of the created client. Chat requests use ``conn_options``.
            max_retries: Retries in the created client, on top of the stream's own. Defaults to 0.

        Raises:
            ValueError: If the project ID or key is missing or empty.
        """
        project_id = _credential(project_id, "MOSS_PROJECT_ID")
        project_key = _credential(project_key, "MOSS_PROJECT_KEY")
        if not project_id or not project_key:
            raise ValueError(
                "Moss credentials are required: pass project_id and project_key, "
                "or set MOSS_PROJECT_ID and MOSS_PROJECT_KEY"
            )

        super().__init__(
            model=model,
            api_key=f"{project_id}:{project_key}",
            base_url=base_url,
            client=client,
            user=user,
            temperature=temperature,
            parallel_tool_calls=parallel_tool_calls,
            tool_choice=tool_choice,
            timeout=timeout,
            max_retries=max_retries,
            _strict_tool_schema=False,
        )

    @property
    def provider(self) -> str:
        return "Moss"


def _credential(value: NotGivenOr[str], variable: str) -> str:
    return ((value if is_given(value) else os.environ.get(variable)) or "").strip()
