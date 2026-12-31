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

import os
import platform
from typing import Any
from urllib.parse import urlparse

import httpx2 as httpx
import openai
from openai.types import ReasoningEffort

from livekit.agents import __version__ as livekit_version, get_job_context, llm
from livekit.agents.llm import ChatContext, ToolChoice
from livekit.agents.llm.chat_context import ImageContent
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import is_given
from livekit.plugins.openai.llm import LLM as OpenAILLM

from .models import SarvamLLMModels

SARVAM_API_BASE = "https://api.sarvam.ai"
SARVAM_LLM_BASE_URL_V1 = f"{SARVAM_API_BASE}/v1"
SARVAM_LLM_BASE_URL_V2 = f"{SARVAM_API_BASE}/v2"
USER_AGENT = f"Livekit/{livekit_version} Python/{platform.python_version()}"

# Requests with the same value are routed together, so a conversation's turns reuse the
# prompt cache the earlier ones filled
_SESSION_AFFINITY_HEADER = "x-session-affinity"

# ---------------------------------------------------------------------------
# Model capability / endpoint tables
# ---------------------------------------------------------------------------

_SUPPORTED_MODELS: set[str] = {
    "gemma4",
    "sarvam-105b",
    "glm5.3",
    "glm5.3-flash",
    "deepseekv4.1-flash-1017",
    "deepseekv4.1-flash-1017-interactive",
    "deepseekv4.1-flash-1214",
    "qwen38-27b",
    "sarvam-105b-conversations",
}

# Models that use the /v1 endpoint (everything else uses /v2)
_V1_MODELS: set[str] = {
    "sarvam-105b-conversations",
}

# Models that support vision (image input, inline base64 data URIs)
_VISION_MODELS: set[str] = {
    "gemma4",
    "glm5.3-flash",
    "deepseekv4.1-flash-1017",
    "deepseekv4.1-flash-1017-interactive",
    "deepseekv4.1-flash-1214",
    "qwen38-27b",
}

# Models that support reasoning_effort
_REASONING_EFFORT_MODELS: set[str] = {
    "gemma4",
    "sarvam-105b",
    "glm5.3",
    "glm5.3-flash",
    "deepseekv4.1-flash-1017",
    "deepseekv4.1-flash-1017-interactive",
    "deepseekv4.1-flash-1214",
    "qwen38-27b",
}

# Models that reason before every answer on /v2 unless ``reasoning_effort="none"``, which
# costs seconds of first-token latency; the plugin sends "none" for them unless the caller
# sets reasoning_effort. glm5.3 and glm5.3-flash always think and do not accept "none".
_REASONING_BY_DEFAULT_MODELS: set[str] = {
    "sarvam-105b",
    "deepseekv4.1-flash-1017",
    "deepseekv4.1-flash-1017-interactive",
    "deepseekv4.1-flash-1214",
    "qwen38-27b",
}

# Allowed reasoning_effort values for models that reject other efforts on /v2.
# glm5.3 and glm5.3-flash always think and accept only "low", "high", and "max"
# ("none" and "medium" return 400).
_GLM_REASONING_EFFORTS: frozenset[str] = frozenset({"low", "high", "max"})
_ALLOWED_REASONING_EFFORTS: dict[str, frozenset[str]] = {
    "glm5.3": _GLM_REASONING_EFFORTS,
    "glm5.3-flash": _GLM_REASONING_EFFORTS,
}

# OpenAI SDK fields the Sarvam API does not accept
_UNSUPPORTED_OAI_FIELDS: set[str] = {
    "stream_options",
    "max_completion_tokens",
    "service_tier",
}

# Fields allowed in extra_body (Sarvam-specific pass-through)
_ALLOWED_EXTRA_BODY_PARAMS: set[str] = {
    "frequency_penalty",
    "max_tokens",
    "n",
    "presence_penalty",
    "repetition_penalty",
    "seed",
    "stop",
    "top_k",
}


def _is_v1_url(url: str) -> bool:
    """Whether ``url`` points at a ``/v1`` API root, like ``https://api.sarvam.ai/v1``."""
    return urlparse(url).path.rstrip("/").endswith("/v1")


def _resolve_base_url(model: str) -> str:
    """Return the Sarvam API base URL for *model*.

    ``sarvam-105b-conversations`` uses ``/v1``; all other models use ``/v2``.
    """
    if model in _V1_MODELS:
        return SARVAM_LLM_BASE_URL_V1
    return SARVAM_LLM_BASE_URL_V2


def _api_version(model: str) -> str:
    return "v1" if model in _V1_MODELS else "v2"


def _validate_model(model: str) -> str:
    if model not in _SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported Sarvam model '{model}'. Supported models: {sorted(_SUPPORTED_MODELS)}"
        )
    return model


def _get_api_key(key: NotGivenOr[str]) -> str:
    sarvam_api_key = key if is_given(key) else os.environ.get("SARVAM_API_KEY")
    if not sarvam_api_key:
        raise ValueError(
            "SARVAM_API_KEY is required, either as argument or "
            "set SARVAM_API_KEY environment variable"
        )
    return sarvam_api_key


def _filter_extra_body(extra_body: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in extra_body.items() if k in _ALLOWED_EXTRA_BODY_PARAMS}


def _reasoning_effort_for_model(
    effort: NotGivenOr[ReasoningEffort], model: str, *, pinned_to_v1: bool = False
) -> NotGivenOr[ReasoningEffort]:
    """Drop ``reasoning_effort`` when *model* or a pinned ``/v1`` endpoint rejects it."""
    if not is_given(effort) or model not in _REASONING_EFFORT_MODELS:
        return NOT_GIVEN
    if effort is None:
        return None
    if effort == "none" and pinned_to_v1:
        return NOT_GIVEN
    allowed = _ALLOWED_REASONING_EFFORTS.get(model)
    if allowed is not None and effort not in allowed:
        return NOT_GIVEN
    return effort


def _body_for_model(
    body: dict[str, Any], model: str, *, pinned_to_v1: bool = False
) -> dict[str, Any]:
    """Drop request-body fields unsupported by *model* or a pinned ``/v1`` endpoint."""
    drop: set[str] = set()
    if "wiki_grounding" in body:
        drop.add("wiki_grounding")
    if "reasoning_effort" in body and not is_given(
        _reasoning_effort_for_model(body["reasoning_effort"], model, pinned_to_v1=pinned_to_v1)
    ):
        drop.add("reasoning_effort")
    if not drop:
        return body
    return {k: v for k, v in body.items() if k not in drop}


def _has_image_content(chat_ctx: ChatContext) -> bool:
    """Return True if any user message in *chat_ctx* carries an image."""
    for msg in chat_ctx.messages():
        if msg.role != "user":
            continue
        for item in msg.content:
            if isinstance(item, ImageContent):
                return True
    return False


class LLM(OpenAILLM):
    """Sarvam LLM service — OpenAI-compatible chat completions.

    Supports Sarvam's serverless chat models:

    * ``sarvam-105b`` — text-only, ``/v2`` endpoint
    * ``sarvam-105b-conversations`` — multi-turn optimized, ``/v1`` endpoint
    * ``gemma4`` — vision-capable, ``/v2`` endpoint (reasoning off by default)
    * ``glm5.3`` — text-only, ``/v2`` endpoint (always thinks; default ``max``;
      accepts ``low``/``high``/``max``)
    * ``glm5.3-flash`` — vision-capable, ``/v2`` endpoint (always thinks; default ``high``;
      accepts ``low``/``high``/``max``)
    * ``deepseekv4.1-flash-1017``, ``deepseekv4.1-flash-1017-interactive``,
      ``deepseekv4.1-flash-1214`` — vision-capable, ``/v2`` endpoint
    * ``qwen38-27b`` — vision-capable, ``/v2`` endpoint (sends ``developer`` messages as ``system``)

    ``sarvam-105b``, the DeepSeek V4.1 Flash models, and ``qwen38-27b`` reason before
    every answer unless ``reasoning_effort="none"``, which adds seconds to the first
    token, so the plugin sends ``"none"`` unless you set ``reasoning_effort`` yourself or
    pin a ``/v1`` ``base_url`` (``/v1`` rejects ``"none"``); pass a level such as
    ``"low"`` to turn reasoning back on. Unsupported ``reasoning_effort`` values (such as
    ``"none"`` or ``"medium"`` on ``glm5.3``/``glm5.3-flash``) are omitted so the server
    uses the model's default. ``wiki_grounding`` is accepted for backwards compatibility
    but ignored because Sarvam's ``/v2`` API rejects it (400 even for ``False``).

    The endpoint (``/v1`` vs ``/v2``) is resolved automatically from the model.
    An explicit ``base_url`` always overrides automatic resolution.
    """

    def __init__(
        self,
        *,
        model: str | SarvamLLMModels = "sarvam-105b",
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        client: openai.AsyncClient | None = None,
        user: NotGivenOr[str] = NOT_GIVEN,
        temperature: NotGivenOr[float] = NOT_GIVEN,
        top_p: NotGivenOr[float] = NOT_GIVEN,
        top_k: NotGivenOr[int] = NOT_GIVEN,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        reasoning_effort: NotGivenOr[ReasoningEffort] = NOT_GIVEN,
        max_tokens: NotGivenOr[int] = NOT_GIVEN,
        wiki_grounding: NotGivenOr[bool] = NOT_GIVEN,
        stop: NotGivenOr[str | list[str]] = NOT_GIVEN,
        n: NotGivenOr[int] = NOT_GIVEN,
        seed: NotGivenOr[int] = NOT_GIVEN,
        frequency_penalty: NotGivenOr[float] = NOT_GIVEN,
        presence_penalty: NotGivenOr[float] = NOT_GIVEN,
        repetition_penalty: NotGivenOr[float] = NOT_GIVEN,
        session_affinity: NotGivenOr[str] = NOT_GIVEN,
        extra_headers: NotGivenOr[dict[str, str]] = NOT_GIVEN,
        extra_body: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
        timeout: httpx.Timeout | None = None,
    ) -> None:
        """
        Create a new instance of Sarvam LLM.

        ``api_key`` must be set to your Sarvam API key, either using the
        argument or by setting the ``SARVAM_API_KEY`` environment variable.

        ``session_affinity`` is sent as the ``x-session-affinity`` header. Sarvam routes
        requests with the same value together, so each turn of a conversation can reuse the
        prompt cache the earlier turns filled. Use an opaque value with no personal data,
        and a new one for each conversation. Defaults to an ``x-session-affinity`` entry in
        ``extra_headers``, then to one in the default headers of ``client``, then to the ID
        of the LiveKit job this LLM is created in, which all agents in the call share.
        Outside a job (for example in a prewarm function), no header is sent.

        ``top_k``, ``repetition_penalty`` and ``parallel_tool_calls`` take effect on
        ``/v2`` models. ``/v1``, which serves ``sarvam-105b-conversations``, accepts them
        but applies none of them. ``parallel_tool_calls=False`` limits a turn to one tool
        call.
        """
        validated_model = _validate_model(model)
        sarvam_api_key = _get_api_key(api_key)

        # Resolve base URL: explicit > model-derived
        resolved_base_url = base_url if is_given(base_url) else _resolve_base_url(validated_model)
        # an explicit base_url pins the endpoint: model changes never move it
        self._sarvam_endpoint_pinned = is_given(base_url)
        # /v1 rejects reasoning_effort="none", so a pinned /v1 URL gets no reasoning
        # default in chat(); a pinned /v2 URL or proxy still does
        self._sarvam_pinned_to_v1 = is_given(base_url) and _is_v1_url(base_url)

        # ---- Merge auth / telemetry headers (always enforced) ----
        merged_headers: dict[str, str] = {}
        if is_given(extra_headers):
            merged_headers.update(extra_headers)
        if is_given(session_affinity):
            # header names are case-insensitive: drop the caller's own entry, however it is
            # spelled, or both values would be sent
            merged_headers = {
                k: v for k, v in merged_headers.items() if k.lower() != _SESSION_AFFINITY_HEADER
            }
            merged_headers[_SESSION_AFFINITY_HEADER] = session_affinity
        elif not any(k.lower() == _SESSION_AFFINITY_HEADER for k in merged_headers):
            # carry over a value set on the caller's own client: request headers override
            # the client's, and a model switch can replace the client
            client_headers = client.default_headers if client is not None else {}
            affinity = next(
                (
                    v
                    for k, v in client_headers.items()
                    if k.lower() == _SESSION_AFFINITY_HEADER and isinstance(v, str)
                ),
                None,
            )
            if affinity is None and (job_ctx := get_job_context(required=False)):
                affinity = job_ctx.job.id
            if affinity is not None:
                merged_headers[_SESSION_AFFINITY_HEADER] = affinity
        merged_headers["api-subscription-key"] = sarvam_api_key
        merged_headers["User-Agent"] = USER_AGENT

        # ---- Build extra_body with Sarvam-specific fields ----
        merged_body: dict[str, Any] = {}
        if is_given(extra_body):
            merged_body.update(extra_body)
        if is_given(max_tokens):
            merged_body["max_tokens"] = max_tokens
        if is_given(stop):
            merged_body["stop"] = stop
        if is_given(n):
            merged_body["n"] = n
        if is_given(seed):
            merged_body["seed"] = seed
        if is_given(frequency_penalty):
            merged_body["frequency_penalty"] = frequency_penalty
        if is_given(presence_penalty):
            merged_body["presence_penalty"] = presence_penalty
        if is_given(top_k):
            merged_body["top_k"] = top_k
        if is_given(repetition_penalty):
            merged_body["repetition_penalty"] = repetition_penalty

        # wiki_grounding is dropped by _filter_extra_body: Sarvam /v2 rejects it (400 even for False)
        filtered_body = _filter_extra_body(merged_body)

        # reasoning_effort — only for supported models and values
        effective_reasoning_effort = _reasoning_effort_for_model(
            reasoning_effort, validated_model, pinned_to_v1=self._sarvam_pinned_to_v1
        )

        super().__init__(
            model=validated_model,
            api_key=sarvam_api_key,
            base_url=resolved_base_url,
            client=client,
            user=user,
            temperature=temperature,
            top_p=top_p,
            tool_choice=tool_choice,
            reasoning_effort=effective_reasoning_effort,
            extra_headers=merged_headers,
            extra_body=filtered_body if filtered_body else NOT_GIVEN,
            timeout=timeout,
        )

        # Track the API key, version, and configured reasoning_effort for model switches
        self._sarvam_api_key = sarvam_api_key
        self._sarvam_api_version = _api_version(validated_model)
        self._sarvam_reasoning_effort = reasoning_effort

        # Applied in chat(): the base class would also send it on turns without tools
        self._sarvam_parallel_tool_calls = parallel_tool_calls

    # ------------------------------------------------------------------
    # Public overrides
    # ------------------------------------------------------------------

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "Sarvam"

    def update_options(
        self,
        *,
        model: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """Update the model at runtime.

        Validates the new model and recreates the underlying client when the
        API version changes (``/v1`` ↔ ``/v2``).  When both old and new models
        share the same endpoint, the client is **not** recreated, and neither is
        one created with an explicit ``base_url``, which stays in use.
        """
        if not is_given(model):
            return

        new_model = _validate_model(model)
        new_version = _api_version(new_model)

        if new_version != self._sarvam_api_version and not self._sarvam_endpoint_pinned:
            # Endpoint changed — recreate the client pointing at the new URL
            new_base_url = _resolve_base_url(new_model)
            self._client = _create_sarvam_client(
                api_key=self._sarvam_api_key,
                base_url=new_base_url,
            )
            self._sarvam_api_version = new_version

        self._opts.model = new_model
        self._opts.reasoning_effort = _reasoning_effort_for_model(
            self._sarvam_reasoning_effort, new_model, pinned_to_v1=self._sarvam_pinned_to_v1
        )

    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        response_format: NotGivenOr[Any] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> Any:
        """Build a chat-completion stream with Sarvam-specific param stripping.

        * Strips ``stream_options``, ``max_completion_tokens``, ``service_tier``
          (the Sarvam API does not accept these OpenAI SDK fields).
        * Strips ``reasoning_effort`` for models that don't support it, and sends ``"none"``
          for models that reason by default when the caller didn't set it.
        * Strips ``wiki_grounding`` for models that don't support it.
        * Rejects images sent to non-vision models (client-side ``ValueError``).
        * Rejects ``tool_choice`` without a non-empty ``tools`` array.
        * Strips function calls from the history, and ``parallel_tool_calls``, when the turn
          declares no tools.
        """
        model = self._opts.model

        # --- Image rejection on non-vision models ---
        if model not in _VISION_MODELS and _has_image_content(chat_ctx):
            vision_models = ", ".join(f"'{m}'" for m in sorted(_VISION_MODELS))
            raise ValueError(
                f"Image input is not supported for model '{model}'. "
                f"Use one of {vision_models} for vision capabilities."
            )

        # --- tool_choice without tools ---
        # 'none' and 'auto' are always valid (they don't require tools).
        # 'required' and named-function tool_choice require a non-empty tools array.
        effective_tool_choice = tool_choice if is_given(tool_choice) else self._opts.tool_choice
        effective_tools = tools or []
        if is_given(effective_tool_choice) and not effective_tools:
            tc_str = effective_tool_choice if isinstance(effective_tool_choice, str) else "function"
            if tc_str not in ("none", "auto"):
                raise ValueError(
                    "tool_choice requires a non-empty tools array. "
                    "Provide tools or set tool_choice to 'none' or 'auto'."
                )

        # --- parallel_tool_calls without tools ---
        if not effective_tools:
            parallel_tool_calls = NOT_GIVEN
        elif not is_given(parallel_tool_calls):
            parallel_tool_calls = self._sarvam_parallel_tool_calls

        # --- Orphan tool history when this turn declares no tools ---
        # Sarvam rejects tool messages that no `tools` array can match ("Tool messages
        # found but no tools provided"), and a call the agent never registered stays in
        # chat_ctx for the life of the session, so every later turn 400s until restart.
        # Same guard the AWS plugin applies for Bedrock.
        if not effective_tools:
            chat_ctx = chat_ctx.copy(exclude_function_call=True)

        # Qwen rejects developer messages. Keep the caller's history intact for other models.
        if model == "qwen38-27b":
            chat_ctx = ChatContext(
                [
                    item.model_copy(update={"role": "system"})
                    if item.type == "message" and item.role == "developer"
                    else item
                    for item in chat_ctx.items
                ]
            )

        # --- Strip unsupported fields from caller-provided extra_kwargs ---
        merged_extra: dict[str, Any] = {}
        if is_given(extra_kwargs):
            merged_extra.update(extra_kwargs)

        for field in _UNSUPPORTED_OAI_FIELDS:
            merged_extra.pop(field, None)

        # Strip unsupported fields from caller-provided extra_body and reasoning_effort
        if isinstance(merged_extra.get("extra_body"), dict):
            chat_body = _body_for_model(
                merged_extra["extra_body"], model, pinned_to_v1=self._sarvam_pinned_to_v1
            )
            if chat_body:
                merged_extra["extra_body"] = chat_body
            else:
                merged_extra.pop("extra_body")

        if "reasoning_effort" in merged_extra and not is_given(
            _reasoning_effort_for_model(
                merged_extra["reasoning_effort"], model, pinned_to_v1=self._sarvam_pinned_to_v1
            )
        ):
            merged_extra.pop("reasoning_effort")
        elif (
            model in _REASONING_BY_DEFAULT_MODELS
            and not self._sarvam_pinned_to_v1
            and not is_given(self._opts.reasoning_effort)
            and "reasoning_effort" not in merged_extra
        ):
            # per request rather than in the options, so switching to a model that
            # defaults off (gemma4) or always thinks (glm5.3, glm5.3-flash) doesn't inherit it
            merged_extra["reasoning_effort"] = "none"

        return super().chat(
            chat_ctx=chat_ctx,
            tools=tools,
            conn_options=conn_options,
            parallel_tool_calls=parallel_tool_calls,
            tool_choice=tool_choice,
            response_format=response_format,
            extra_kwargs=merged_extra if merged_extra else NOT_GIVEN,
        )


def _create_sarvam_client(
    *,
    api_key: str,
    base_url: str,
) -> openai.AsyncClient:
    """Create an ``openai.AsyncClient`` with Sarvam auth headers."""
    return openai.AsyncClient(
        api_key=api_key,
        base_url=base_url,
        max_retries=0,
        default_headers={
            "api-subscription-key": api_key,
            "User-Agent": USER_AGENT,
        },
        http_client=httpx.AsyncClient(
            timeout=httpx.Timeout(connect=15.0, read=60.0, write=5.0, pool=5.0),
            follow_redirects=True,
            limits=httpx.Limits(
                max_connections=50,
                max_keepalive_connections=50,
                keepalive_expiry=120,
            ),
        ),
    )
