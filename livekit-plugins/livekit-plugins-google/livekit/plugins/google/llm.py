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

import base64
import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from importlib import import_module
from typing import Any, cast

import google.auth.credentials
from google.auth._default_async import default_async
from google.auth.transport import mtls
from google.genai import Client, types
from google.genai.errors import APIError, ClientError, ServerError
from livekit.agents import APIConnectionError, APIStatusError, llm, utils
from livekit.agents.llm import ToolChoice, utils as llm_utils
from livekit.agents.telemetry.trace_types import ATTR_LK_ERROR
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import is_given

from .log import logger
from .models import ChatModels
from .utils import create_tools_config, to_response_format
from .version import __version__


def _is_gemini_3_model(model: str) -> bool:
    """Check if model is Gemini 3 series"""
    return "gemini-3" in model.lower()


def _is_gemini_4_model(model: str) -> bool:
    """Check if model is Gemini 4 series (e.g. "gemini-4-argon", "gemini-helium")"""
    model = model.lower()
    return "gemini-4" in model or "gemini-helium" in model


def _is_gemini_3_or_newer(model: str) -> bool:
    """Check if model is Gemini 3 or later, for the gates those versions share"""
    return _is_gemini_3_model(model) or _is_gemini_4_model(model)


def _is_gemma_4_model(model: str) -> bool:
    """Check if model is Gemma 4 series"""
    return "gemma-4-" in model.lower()


def _supports_thinking_level(model: str) -> bool:
    """Check if model configures thinking with a level instead of a token budget"""
    return _is_gemini_3_or_newer(model) or _is_gemma_4_model(model)


def _supports_xhigh_thinking(model: str) -> bool:
    """Check if model accepts thinking_level "xhigh", its maximum reasoning depth"""
    model = model.lower()
    return any(
        name in model
        for name in ("gemini-4-hydrogen", "gemini-4-neon", "gemini-helium", "gemini-4-helium")
    )


def _validate_thinking_level(model: str, level: str | types.ThinkingLevel | None) -> None:
    """Raise if the model does not accept the thinking level"""
    if level is not None and level.upper() == "XHIGH" and not _supports_xhigh_thinking(model):
        raise ValueError(f"Model {model} does not support thinking_level 'xhigh'.")


def _normalize_thinking_config(thinking_config: types.ThinkingConfigOrDict) -> types.ThinkingConfig:
    """Put the thinking level in the API's upper case.

    google-genai has no XHIGH member and would send an unknown level as typed.
    """
    if isinstance(thinking_config, dict):
        thinking_config = types.ThinkingConfig.model_validate(thinking_config)
    level = thinking_config.thinking_level
    if level is None:
        return thinking_config
    return thinking_config.model_copy(
        update={"thinking_level": types.ThinkingLevel(level.value.upper())}
    )


def _ignores_sampling_params(model: str) -> bool:
    """Check if model ignores temperature/top_p/top_k, which later ones will reject outright"""
    return _is_gemini_4_model(model)


def _put_a_user_turn_before_an_opening_tool_call(turns: list[dict[str, Any]]) -> None:
    """Gemini 4 rejects a function call that opens the conversation.

    Its error: "function call turn comes immediately after a user turn or after a function
    response turn". A reply started by generate_reply() and interrupted before its text
    was kept leaves exactly that history, so the same placeholder user turn already sent
    at the end of the history goes in front.
    """
    if turns and "function_call" in turns[0]["parts"][0]:
        turns.insert(0, {"role": "user", "parts": [{"text": "."}]})


def _function_calling_config(
    tool_choice: NotGivenOr[ToolChoice], function_tools: Iterable[str]
) -> types.FunctionCallingConfig | None:
    """Map a LiveKit `tool_choice` to Gemini's FunctionCallingConfig (None if unset)."""
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        return types.FunctionCallingConfig(
            mode=types.FunctionCallingConfigMode.ANY,
            allowed_function_names=[tool_choice["function"]["name"]],
        )
    if tool_choice == "required":
        return types.FunctionCallingConfig(
            mode=types.FunctionCallingConfigMode.ANY,
            allowed_function_names=list(function_tools) or None,
        )
    if tool_choice == "auto":
        return types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.AUTO)
    if tool_choice == "none":
        return types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.NONE)
    return None


def _is_gemini_3_flash_model(model: str) -> bool:
    """Check if model is Gemini 3 Flash"""
    m = model.lower()
    return "gemini-3" in m and "flash" in m


def _requires_thought_signatures(model: str) -> bool:
    """Check if model requires thought_signature handling for multi-turn function calling.

    Gemini 2.5+ models require thought signatures to be stored from responses and
    passed back in subsequent requests for proper multi-turn function calling.
    """
    if _is_gemini_3_or_newer(model):
        return True
    model_lower = model.lower()
    return "gemini-2.5" in model_lower or model_lower.startswith("gemini-2.5")


@dataclass
class _LLMOptions:
    model: ChatModels | str
    temperature: NotGivenOr[float]
    tool_choice: NotGivenOr[ToolChoice]
    vertexai: NotGivenOr[bool]
    project: NotGivenOr[str]
    location: NotGivenOr[str]
    max_output_tokens: NotGivenOr[int]
    top_p: NotGivenOr[float]
    top_k: NotGivenOr[float]
    presence_penalty: NotGivenOr[float]
    frequency_penalty: NotGivenOr[float]
    thinking_config: NotGivenOr[types.ThinkingConfigOrDict]
    retrieval_config: NotGivenOr[types.RetrievalConfigOrDict]
    automatic_function_calling_config: NotGivenOr[types.AutomaticFunctionCallingConfigOrDict]
    http_options: NotGivenOr[types.HttpOptions]
    seed: NotGivenOr[int]
    safety_settings: NotGivenOr[list[types.SafetySettingOrDict]]
    service_tier: NotGivenOr[types.ServiceTier]
    cached_content: NotGivenOr[str]
    media_resolution: NotGivenOr[types.MediaResolution]


# Gemini 4 spends output tokens on thinking, so a low ceiling can end a turn before it
# answers. Defaults also differ per surface (32K non-streaming, 64K streaming), so the
# plugin always sends one.
LONG_DECODE_MIN_OUTPUT_TOKENS = 32768
# Complex reasoning runs for minutes; a short client timeout drops a request still in flight.
LONG_DECODE_HTTP_TIMEOUT_MS = 20 * 60 * 1000
# A stop, so a model that keeps asking to continue cannot hold a turn open forever.
LONG_DECODE_MAX_REQUESTS = 32
# The output budget shares a 1M window with the prompt, so raising one is capped by what the
# prompt leaves behind, and never goes past the window itself.
LONG_DECODE_CONTEXT_WINDOW = 1_000_000

BLOCKED_REASONS = [
    types.FinishReason.SAFETY,
    types.FinishReason.SPII,
    types.FinishReason.PROHIBITED_CONTENT,
    types.FinishReason.BLOCKLIST,
    types.FinishReason.LANGUAGE,
    types.FinishReason.RECITATION,
]


class LLM(llm.LLM):
    def __init__(
        self,
        *,
        model: ChatModels | str = "gemini-3.8-flash",
        api_key: NotGivenOr[str] = NOT_GIVEN,
        vertexai: NotGivenOr[bool] = NOT_GIVEN,
        project: NotGivenOr[str] = NOT_GIVEN,
        location: NotGivenOr[str] = NOT_GIVEN,
        temperature: NotGivenOr[float] = NOT_GIVEN,
        max_output_tokens: NotGivenOr[int] = NOT_GIVEN,
        top_p: NotGivenOr[float] = NOT_GIVEN,
        top_k: NotGivenOr[float] = NOT_GIVEN,
        presence_penalty: NotGivenOr[float] = NOT_GIVEN,
        frequency_penalty: NotGivenOr[float] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        thinking_config: NotGivenOr[types.ThinkingConfigOrDict] = NOT_GIVEN,
        retrieval_config: NotGivenOr[types.RetrievalConfigOrDict] = NOT_GIVEN,
        automatic_function_calling_config: NotGivenOr[
            types.AutomaticFunctionCallingConfigOrDict
        ] = NOT_GIVEN,
        http_options: NotGivenOr[types.HttpOptions] = NOT_GIVEN,
        seed: NotGivenOr[int] = NOT_GIVEN,
        safety_settings: NotGivenOr[list[types.SafetySettingOrDict]] = NOT_GIVEN,
        service_tier: NotGivenOr[types.ServiceTier] = NOT_GIVEN,
        cached_content: NotGivenOr[str] = NOT_GIVEN,
        media_resolution: NotGivenOr[types.MediaResolution] = NOT_GIVEN,
        credentials: google.auth.credentials.Credentials | None = None,
    ) -> None:
        """
        Create a new instance of Google GenAI LLM.

        Environment Requirements:
        - For VertexAI: Set the `GOOGLE_APPLICATION_CREDENTIALS` environment variable to the path of the service account key file or use any of the other Google Cloud auth methods.
        The Google Cloud project and location can be set via `project` and `location` arguments or the environment variables
        `GOOGLE_CLOUD_PROJECT` and `GOOGLE_CLOUD_LOCATION`. By default, the project is inferred from the service account key file,
        and the location defaults to "us-central1".
        - For Google Gemini API: Set the `api_key` argument or the `GOOGLE_API_KEY` environment variable.

        Args:
            model (ChatModels | str, optional): The model name to use. Defaults to "gemini-3.8-flash".
            api_key (str, optional): The API key for Google Gemini. If not provided, it attempts to read from the `GOOGLE_API_KEY` environment variable.
            vertexai (bool, optional): Whether to use VertexAI. If not provided, it attempts to read from the `GOOGLE_GENAI_USE_VERTEXAI` environment variable. Defaults to False.
                project (str, optional): The Google Cloud project to use (only for VertexAI). Defaults to None.
                location (str, optional): The location to use for VertexAI API requests. Defaults value is "us-central1".
            temperature (float, optional): Sampling temperature for response generation. Defaults to 0.8.
            max_output_tokens (int, optional): Maximum number of tokens to generate in the output. Defaults to None.
            top_p (float, optional): The nucleus sampling probability for response generation. Defaults to None.
            top_k (int, optional): The top-k sampling value for response generation. Defaults to None.
            presence_penalty (float, optional): Penalizes the model for generating previously mentioned concepts. Defaults to None.
            frequency_penalty (float, optional): Penalizes the model for repeating words. Defaults to None.
            tool_choice (ToolChoice, optional): Specifies whether to use tools during response generation. Defaults to "auto".
            thinking_config (ThinkingConfigOrDict, optional): The thinking configuration for response generation. Defaults to None.
            retrieval_config (RetrievalConfigOrDict, optional): The retrieval configuration for response generation. Defaults to None.
            automatic_function_calling_config (AutomaticFunctionCallingConfigOrDict, optional): The automatic function calling configuration for response generation. Defaults to None.
            http_options (HttpOptions, optional): The HTTP options to use for the session.
            seed (int, optional): Random seed for reproducible generation. Defaults to None.
            safety_settings (list[SafetySettingOrDict], optional): Safety settings for content filtering. Defaults to None.
            service_tier (types.ServiceTier, optional): The service tier for the request (e.g. types.ServiceTier.PRIORITY). Defaults to None.
            cached_content (str, optional): Resource name of an explicit context cache to attach to every request from this LLM instance, e.g. ``"cachedContents/abc123"`` for the Gemini API or ``"projects/<project>/locations/<location>/cachedContents/abc123"`` for VertexAI. The cache must already exist — create it via ``client.caches.create(...)`` and pass the returned ``name``. Gemini rejects ``generateContent`` requests that combine ``cached_content`` with ``system_instruction``, ``tools``, or ``tool_config``, so when this option is set the plugin bakes those fields out of every outgoing request; the cache resource itself must contain whichever of them the model needs (typically the system prompt and the tool schemas). Useful for long-lived static prefixes where implicit caching is unreliable. See https://ai.google.dev/gemini-api/docs/caching for details and minimum prefix-token requirements. Defaults to None.
            media_resolution (types.MediaResolution, optional): The media resolution for the request. Defaults to None.
        """  # noqa: E501
        super().__init__()
        gcp_project = project if is_given(project) else os.environ.get("GOOGLE_CLOUD_PROJECT")
        gcp_location: str | None = (
            location
            if is_given(location)
            else os.environ.get("GOOGLE_CLOUD_LOCATION") or "us-central1"
        )
        use_vertexai = (
            vertexai
            if is_given(vertexai)
            else os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "0").lower() in ["true", "1"]
        )
        gemini_api_key = api_key if is_given(api_key) else os.environ.get("GOOGLE_API_KEY")

        if use_vertexai:
            if not gcp_project:
                _, gcp_project = default_async(  # type: ignore
                    scopes=["https://www.googleapis.com/auth/cloud-platform"]
                )
            if not gcp_project or not gcp_location:
                raise ValueError(
                    "Project is required for VertexAI via project kwarg or GOOGLE_CLOUD_PROJECT environment variable"  # noqa: E501
                )
            gemini_api_key = None  # VertexAI does not require an API key

        else:
            gcp_project = None
            gcp_location = None
            if credentials is not None:
                logger.warning(
                    "'credentials' is only applicable to VertexAI and will be ignored for the Gemini API"
                )
                credentials = None
            if not gemini_api_key:
                raise ValueError(
                    "API key is required for Google API either via api_key or GOOGLE_API_KEY environment variable"  # noqa: E501
                )

        # Validate thinking_config
        if is_given(thinking_config):
            _thinking_budget = None
            _thinking_level = None
            if isinstance(thinking_config, dict):
                _thinking_budget = thinking_config.get("thinking_budget")
                _thinking_level = thinking_config.get("thinking_level")
            elif isinstance(thinking_config, types.ThinkingConfig):
                _thinking_budget = thinking_config.thinking_budget
                _thinking_level = thinking_config.thinking_level

            if _thinking_budget is not None:
                if not isinstance(_thinking_budget, int):
                    raise ValueError("thinking_budget inside thinking_config must be an integer")

            # gemma 4 toggles thinking on and off with nothing in between, and answers any other
            # level with 400 INVALID_ARGUMENT
            # https://ai.google.dev/gemma/docs/core/gemma_on_gemini_api
            if (
                _thinking_level is not None
                and _is_gemma_4_model(model)
                and _thinking_level.upper()
                not in (types.ThinkingLevel.MINIMAL, types.ThinkingLevel.HIGH)
            ):
                raise ValueError(
                    f"Model {model} only supports thinking_level 'minimal' (thinking off) "
                    f"or 'high' (thinking on), got {_thinking_level!r}."
                )

            _validate_thinking_level(model, _thinking_level)

        self._opts = _LLMOptions(
            model=model,
            temperature=temperature,
            tool_choice=tool_choice,
            vertexai=use_vertexai,
            project=project,
            location=location,
            max_output_tokens=max_output_tokens,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            thinking_config=thinking_config,
            retrieval_config=retrieval_config,
            automatic_function_calling_config=automatic_function_calling_config,
            http_options=http_options,
            seed=seed,
            safety_settings=safety_settings,
            service_tier=service_tier,
            cached_content=cached_content,
            media_resolution=media_resolution,
        )
        # use httpx, whose timeout limits each read and not the total request time like aiohttp's;
        # a custom transport bypasses genai's SSL context, so it gets the Vertex client cert here
        client_http_options = (
            http_options.model_copy() if is_given(http_options) else types.HttpOptions()
        )
        client_async_args = dict(client_http_options.async_client_args or {})
        if "transport" not in client_async_args and client_http_options.httpx_async_client is None:
            ssl_ctx = None
            if use_vertexai:
                try:
                    ssl_ctx = mtls.get_default_ssl_context()
                except Exception:
                    logger.warning("failed to load the default client certificate", exc_info=True)
            # ask genai for its backend first, since the transport type would decide it
            try:
                from google.genai._api_client import _get_http_client_backend

                backend = _get_http_client_backend(client_http_options)
            except ImportError:
                backend = "httpx2"
            http = import_module(backend)
            client_async_args["transport"] = http.AsyncHTTPTransport(verify=ssl_ctx or True)
            client_http_options.async_client_args = client_async_args
        self._client = Client(
            api_key=gemini_api_key,
            vertexai=use_vertexai,
            project=gcp_project,
            location=gcp_location,
            credentials=credentials,
            http_options=client_http_options,
        )
        # Store thought_signatures for Gemini 2.5+ multi-turn function calling
        self._thought_signatures: dict[str, bytes] = {}

    async def _prewarm_impl(self) -> None:
        # also fetches auth tokens ahead of time on vertexai
        await self._client.aio.models.list(config={"page_size": 1})

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        if self._client.vertexai:
            return "Vertex AI"
        else:
            return "Gemini"

    def chat(
        self,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        response_format: NotGivenOr[
            types.SchemaUnion | type[llm_utils.ResponseFormatT]
        ] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> LLMStream:
        extra = {}

        if is_given(extra_kwargs):
            extra.update(extra_kwargs)

        tool_choice = tool_choice if is_given(tool_choice) else self._opts.tool_choice
        tool_ctx = llm.ToolContext(tools or [])
        # Mixing built-in (provider) tools with function tools is only supported on the
        # Gemini 3 Developer API (not Vertex).
        # https://ai.google.dev/gemini-api/docs/tool-combination
        is_gemini_3_api = _is_gemini_3_or_newer(self._opts.model) and not self._client.vertexai

        # cached_content may arrive from the constructor or via extra_kwargs; `_run()` keys
        # off the merged request, so match it here.
        using_cache = is_given(self._opts.cached_content) or "cached_content" in extra
        if using_cache:
            # tools/tool_config/system_instruction must be baked into the CachedContent
            # resource, not sent on the request. Don't build them here, and drop any the
            # caller passed directly via extra_kwargs.
            dropped = [k for k in ("tools", "tool_config") if k in extra]
            for key in dropped:
                extra.pop(key, None)
            if tool_ctx.function_tools or tool_ctx.provider_tools or dropped:
                logger.warning(
                    "gemini llm: ignoring tools; bake them into the CachedContent resource",
                    extra={"model": self._opts.model},
                )
        else:
            retrieval_config = (
                self._opts.retrieval_config if is_given(self._opts.retrieval_config) else None
            )
            if isinstance(retrieval_config, dict):
                retrieval_config = types.RetrievalConfig.model_validate(retrieval_config)

            # create_tools_config is the single authority on whether built-in and function
            # tools are actually combined; `mixed` gates the server-side invocation flag.
            tools_config, mixed = create_tools_config(tool_ctx, allow_mixed_tools=is_gemini_3_api)
            fcc = _function_calling_config(tool_choice, tool_ctx.function_tools)

            if fcc is not None or retrieval_config or mixed:
                extra["tool_config"] = types.ToolConfig(
                    function_calling_config=fcc,
                    retrieval_config=retrieval_config,
                    include_server_side_tool_invocations=mixed or None,
                )

            if tools_config:
                extra["tools"] = tools_config

        if is_given(response_format):
            extra["response_schema"] = to_response_format(response_format)
            extra["response_mime_type"] = "application/json"

        if _ignores_sampling_params(self._opts.model):
            # unset them once rather than guard every use below; the model this instance speaks
            # to never changes, so they stay unset and the warning is said once
            ignored: list[str] = []
            for name in ("temperature", "top_p", "top_k"):
                if is_given(getattr(self._opts, name)):
                    ignored.append(name)
                    setattr(self._opts, name, NOT_GIVEN)
            # extra_kwargs reaches the request too, so a value passed that way is dropped here
            # rather than slipping past the options
            for name in ("temperature", "top_p", "top_k"):
                if extra.pop(name, None) is not None and name not in ignored:
                    ignored.append(name)
            if ignored:
                logger.warning(
                    "gemini llm: model ignores sampling parameters, dropping them from the request",
                    extra={"model": self._opts.model, "dropped": sorted(ignored)},
                )

        if is_given(self._opts.temperature):
            extra["temperature"] = self._opts.temperature
        if is_given(self._opts.top_p):
            extra["top_p"] = self._opts.top_p
        if is_given(self._opts.top_k):
            extra["top_k"] = self._opts.top_k

        if _is_gemini_4_model(self._opts.model) and extra.pop("automatic_continuation", None):
            logger.warning(
                "gemini llm: automatic_continuation is driven by this plugin for long decode "
                "and cannot be turned back on; ignoring it",
                extra={"model": self._opts.model},
            )

        if is_given(self._opts.max_output_tokens):
            extra["max_output_tokens"] = self._opts.max_output_tokens
        # a ceiling can also arrive through extra_kwargs, so read it back rather than the options
        caller_max_output_tokens = extra.get("max_output_tokens")
        if _is_gemini_4_model(self._opts.model):
            if caller_max_output_tokens is None:
                # the surfaces disagree on the default, so pin it rather than inherit one
                extra["max_output_tokens"] = LONG_DECODE_MIN_OUTPUT_TOKENS
            elif caller_max_output_tokens < LONG_DECODE_MIN_OUTPUT_TOKENS:
                # left as asked: a voice agent often wants short replies. Said out loud because
                # thinking draws on the same budget, so a low ceiling can end the turn with
                # nothing said.
                logger.warning(
                    "gemini llm: max_output_tokens is below the recommended floor for this "
                    "model; thinking shares the budget, so the turn may finish with no answer",
                    extra={
                        "model": self._opts.model,
                        "max_output_tokens": caller_max_output_tokens,
                        "recommended_minimum": LONG_DECODE_MIN_OUTPUT_TOKENS,
                    },
                )
        if is_given(self._opts.presence_penalty):
            extra["presence_penalty"] = self._opts.presence_penalty
        if is_given(self._opts.frequency_penalty):
            extra["frequency_penalty"] = self._opts.frequency_penalty
        if is_given(self._opts.seed):
            extra["seed"] = self._opts.seed

        # Handle thinking_config based on model version
        if is_given(self._opts.thinking_config):
            thinking_cfg = self._opts.thinking_config

            # Extract the parameters
            _budget = None
            _level: str | types.ThinkingLevel | None = None
            _include_thoughts: bool | None = None
            if isinstance(thinking_cfg, dict):
                _budget = thinking_cfg.get("thinking_budget")
                _level = thinking_cfg.get("thinking_level")
                _include_thoughts = thinking_cfg.get("include_thoughts")
            elif isinstance(thinking_cfg, types.ThinkingConfig):
                _budget = thinking_cfg.thinking_budget
                _level = thinking_cfg.thinking_level
                _include_thoughts = thinking_cfg.include_thoughts

            if _supports_thinking_level(self._opts.model):
                # Gemini 3 and Gemma 4 configure thinking with a level, not a token budget
                if _budget is not None and _level is None:
                    logger.warning(
                        "ignoring thinking_budget for this model; use thinking_level",
                        extra={"model": self._opts.model},
                    )
                if _level is None and _is_gemini_3_model(self._opts.model):
                    # only default the level where the accepted levels are known
                    _level = "minimal" if _is_gemini_3_flash_model(self._opts.model) else "low"
                # the level passes through as given, checked against the model in __init__
                extra["thinking_config"] = types.ThinkingConfig(
                    thinking_level=_level, include_thoughts=_include_thoughts
                )

            else:
                # Gemini 2.5 and earlier: only support thinking_budget
                if _level is not None and _budget is None:
                    raise ValueError(
                        f"Model {self._opts.model} does not support thinking_level. "
                        "Please use thinking_budget (int) instead for Gemini 2.5 and earlier models."
                    )
                if _budget is not None:
                    # Use thinking_budget only
                    extra["thinking_config"] = types.ThinkingConfig(thinking_budget=_budget)
                else:
                    # Pass through original config if no specific handling needed
                    extra["thinking_config"] = self._opts.thinking_config

        # a thinking_config can also arrive through extra_kwargs, so check what will be sent
        if extra.get("thinking_config") is not None:
            thinking_cfg = _normalize_thinking_config(extra["thinking_config"])
            _validate_thinking_level(self._opts.model, thinking_cfg.thinking_level)
            extra["thinking_config"] = thinking_cfg

        if is_given(self._opts.automatic_function_calling_config):
            extra["automatic_function_calling"] = self._opts.automatic_function_calling_config

        if is_given(self._opts.safety_settings):
            extra["safety_settings"] = self._opts.safety_settings

        if is_given(self._opts.service_tier):
            extra["service_tier"] = self._opts.service_tier

        if is_given(self._opts.cached_content):
            extra["cached_content"] = self._opts.cached_content

        if is_given(self._opts.media_resolution):
            extra["media_resolution"] = self._opts.media_resolution

        return LLMStream(
            self,
            client=self._client,
            model=self._opts.model,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
            extra_kwargs=extra,
            caller_set_max_output_tokens=caller_max_output_tokens is not None,
        )

    async def aclose(self) -> None:
        """Close the LLM and release its GenAI HTTP clients."""
        await super().aclose()

        try:
            await self._client.aio.aclose()
        except Exception:
            logger.warning("failed to close the genai client", exc_info=True)


class LLMStream(llm.LLMStream):
    def __init__(
        self,
        llm_v: LLM,
        *,
        client: Client,
        model: str | ChatModels,
        chat_ctx: llm.ChatContext,
        conn_options: APIConnectOptions,
        tools: list[llm.Tool],
        extra_kwargs: dict[str, Any],
        caller_set_max_output_tokens: bool = False,
    ) -> None:
        super().__init__(llm_v, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._client = client
        self._model = model
        self._llm: LLM = llm_v
        self._extra_kwargs = extra_kwargs
        self._tool_ctx = llm.ToolContext(tools)
        # a ceiling the caller chose is a budget to keep; the one this plugin picks for them is
        # not, and a run that exhausts it is given more room rather than cut off
        self._caller_set_max_output_tokens = caller_set_max_output_tokens

    async def _run(self) -> None:
        retryable = True
        request_id = utils.shortuuid()

        try:
            # Pass thought_signatures for Gemini 2.5+ multi-turn function calling
            thought_sigs = (
                self._llm._thought_signatures if _requires_thought_signatures(self._model) else None
            )
            # Request shaping (tools/tool_config) is done in `chat()`. When a cache is
            # attached, `system_instruction` must also live inside the CachedContent
            # resource, so it's dropped from the outgoing request below; per-call
            # instructions then have to travel as a turn instead of in the preamble.
            using_cache = "cached_content" in self._extra_kwargs
            turns_dict, extra_data = self._chat_ctx.to_provider_format(
                format="google",
                thought_signatures=thought_sigs,
                merge_dynamic_instructions=not using_cache,
            )
            if _is_gemini_4_model(self._model):
                _put_a_user_turn_before_an_opening_tool_call(turns_dict)

            turns = [types.Content.model_validate(turn) for turn in turns_dict]
            long_decode = _is_gemini_4_model(self._model)
            timeout_ms = int(self._conn_options.timeout * 1000)
            if long_decode:
                # a reasoning turn runs for minutes; a short read timeout drops a live request
                timeout_ms = max(timeout_ms, LONG_DECODE_HTTP_TIMEOUT_MS)
            # plugin set the timeout unless the caller passed their own http_options.timeout
            plugin_set_timeout = not is_given(self._llm._opts.http_options) or (
                self._llm._opts.http_options.timeout is None
            )
            if is_given(self._llm._opts.http_options):
                # Gen AI deep-copies each request config. Keep live HTTP clients and
                # transports on the SDK client where they were configured.
                http_options = self._llm._opts.http_options.model_copy(
                    update={
                        "httpx_client": None,
                        "httpx_async_client": None,
                        "client_args": None,
                        "async_client_args": None,
                    }
                )
                if http_options.timeout is None:
                    http_options.timeout = timeout_ms
            else:
                http_options = types.HttpOptions(timeout=timeout_ms)

            headers = dict(http_options.headers or {})
            headers["x-goog-api-client"] = f"livekit-agents/{__version__}"
            if plugin_set_timeout and "X-Server-Timeout" not in headers:
                # preset to stop genai deriving a whole-request deadline from the ms timeout (#7987)
                headers["X-Server-Timeout"] = str(int(LONG_DECODE_HTTP_TIMEOUT_MS / 1000))
            http_options.headers = headers
            config = types.GenerateContentConfig(
                system_instruction=(
                    None
                    if using_cache
                    else (
                        [types.Part(text=content) for content in extra_data.system_messages]
                        if extra_data.system_messages
                        else None
                    )
                ),
                http_options=http_options,
                **self._extra_kwargs,
            )
            if long_decode:
                # The SDK follows continuation tokens itself, clearing the finish reason on the
                # way so a caller never sees a hop -- and it never stops. The loop below is the
                # bounded one, so the SDK's is turned off rather than nested inside it.
                config.automatic_continuation = False

            response_generated = False
            # a signature that comes before any output waits for it, so a retry drops it
            pending_signature: llm.ChatChunk | None = None
            finish_reason: types.FinishReason | None = None
            # Long decode: a turn too large for one request comes back in pieces, each carrying
            # the token that resumes it. The SDK follows those tokens itself, but without a stop
            # and only while the caller leaves it enabled, so this drives them instead, under a
            # request count that bounds the turn.
            continuation_token: bytes | None = None
            max_output_tokens = config.max_output_tokens
            # the prompt's own size, for the room a raised budget has to grow into
            initial_prompt_tokens: int | None = None
            # Each request reports its own usage, while a reader of the stream keeps only the
            # last chunk's. Carry the finished ones forward so the last chunk covers the turn.
            settled_usage = llm.CompletionUsage(
                completion_tokens=0, prompt_tokens=0, total_tokens=0
            )

            for request_no in range(LONG_DECODE_MAX_REQUESTS):
                if request_no:
                    config = config.model_copy(
                        update={
                            "continuation_token": continuation_token,
                            "max_output_tokens": max_output_tokens,
                        }
                    )

                terminal: types.Candidate | None = None
                checkpoint: bytes | None = None
                finish_reason = None
                hop_usage: llm.CompletionUsage | None = None
                stream_error: Exception | None = None
                try:
                    stream = await self._client.aio.models.generate_content_stream(
                        model=self._model,
                        contents=cast(types.ContentListUnion, turns),
                        config=config,
                    )
                    async for response in stream:
                        if response.prompt_feedback:
                            raise APIStatusError(
                                response.prompt_feedback.model_dump_json(),
                                retryable=False,
                                request_id=request_id,
                            )

                        if response.usage_metadata is not None:
                            usage = response.usage_metadata
                            if initial_prompt_tokens is None:
                                initial_prompt_tokens = usage.prompt_token_count
                            # thinking tokens are billed as output but reported apart from
                            # the answer's; CompletionUsage counts them in completion_tokens
                            thoughts_tokens = usage.thoughts_token_count or 0
                            hop_usage = llm.CompletionUsage(
                                completion_tokens=(usage.candidates_token_count or 0)
                                + thoughts_tokens,
                                prompt_tokens=usage.prompt_token_count or 0,
                                prompt_cached_tokens=usage.cached_content_token_count or 0,
                                reasoning_tokens=thoughts_tokens,
                                total_tokens=usage.total_token_count or 0,
                            )
                            self._event_ch.send_nowait(
                                llm.ChatChunk(
                                    id=request_id,
                                    # the counters restate the whole request, so only the
                                    # finished ones are added to them
                                    usage=llm.CompletionUsage(
                                        completion_tokens=settled_usage.completion_tokens
                                        + hop_usage.completion_tokens,
                                        prompt_tokens=settled_usage.prompt_tokens
                                        + hop_usage.prompt_tokens,
                                        prompt_cached_tokens=settled_usage.prompt_cached_tokens
                                        + hop_usage.prompt_cached_tokens,
                                        reasoning_tokens=settled_usage.reasoning_tokens
                                        + hop_usage.reasoning_tokens,
                                        total_tokens=settled_usage.total_tokens
                                        + hop_usage.total_tokens,
                                    ),
                                )
                            )

                        if not response.candidates:
                            continue

                        if len(response.candidates) > 1:
                            logger.warning(
                                "gemini llm: there are multiple candidates in the response, returning response from the first one"
                            )

                        candidate = response.candidates[0]
                        if candidate.continuation_token:
                            checkpoint = candidate.continuation_token

                        if candidate.finish_reason is not None:
                            # only a candidate that ended the request says how it ended
                            terminal = candidate
                            finish_reason = candidate.finish_reason
                            if candidate.finish_reason in BLOCKED_REASONS:
                                raise APIStatusError(
                                    f"generation blocked by gemini: {candidate.finish_reason}",
                                    retryable=False,
                                    request_id=request_id,
                                )

                        if not candidate.content or not candidate.content.parts:
                            continue

                        for part in candidate.content.parts:
                            chat_chunk = self._parse_part(request_id, part)
                            if chat_chunk is not None:
                                # a thought- or signature-only turn must still reach the retry below
                                if chat_chunk.has_response():
                                    response_generated = True
                                    retryable = False
                                    if pending_signature is not None:
                                        self._event_ch.send_nowait(pending_signature)
                                        pending_signature = None
                                elif not response_generated:
                                    pending_signature = chat_chunk
                                    continue
                                self._event_ch.send_nowait(chat_chunk)
                except (APIStatusError, APIConnectionError):
                    raise
                except Exception as e:  # noqa: BLE001 - re-raised below unless resumable
                    stream_error = e

                if hop_usage is not None:
                    settled_usage = llm.CompletionUsage(
                        completion_tokens=settled_usage.completion_tokens
                        + hop_usage.completion_tokens,
                        prompt_tokens=settled_usage.prompt_tokens + hop_usage.prompt_tokens,
                        prompt_cached_tokens=settled_usage.prompt_cached_tokens
                        + hop_usage.prompt_cached_tokens,
                        reasoning_tokens=settled_usage.reasoning_tokens
                        + hop_usage.reasoning_tokens,
                        total_tokens=settled_usage.total_tokens + hop_usage.total_tokens,
                    )

                # A request that did not reach a terminal reason has not finished, whether it
                # ended on an error or simply stopped arriving; so has one that said
                # CONTINUATION. Either way a checkpoint resumes it, on the same budget.
                unfinished = (
                    terminal is None or terminal.finish_reason == types.FinishReason.CONTINUATION
                )
                if long_decode and checkpoint and unfinished:
                    if stream_error is not None:
                        logger.warning(
                            "gemini llm: the stream ended early, resuming from the last checkpoint",
                            extra={"model": self._model, ATTR_LK_ERROR: str(stream_error)},
                        )
                    continuation_token = checkpoint
                    continue

                if stream_error is not None:
                    raise stream_error

                if terminal is None:
                    # nothing left to resume from, so the answer stands as whatever arrived
                    logger.warning(
                        "gemini llm: the stream ended without a finish reason, the answer may "
                        "be incomplete",
                        extra={"model": self._model},
                    )
                    break

                if not long_decode or not terminal.continuation_token:
                    break

                if terminal.finish_reason != types.FinishReason.MAX_TOKENS:
                    # a token alongside any other reason is not an invitation to resume
                    break

                if self._caller_set_max_output_tokens:
                    # a budget the caller set is theirs to spend; raising it would cost more
                    # than they asked for, so the answer comes back at their limit
                    logger.warning(
                        "gemini llm: the answer is truncated, the output budget ran out; "
                        "raise max_output_tokens to let the model finish",
                        extra={"model": self._model, "max_output_tokens": max_output_tokens},
                    )
                    break

                if initial_prompt_tokens is None:
                    # the prompt and the output share one window, so without the prompt's size
                    # a larger budget could ask for more than the window holds -- and that
                    # request would fail after this turn has already spoken part of its answer
                    logger.warning(
                        "gemini llm: the answer is truncated, max_output_tokens cannot be "
                        "raised without a prompt token count",
                        extra={"model": self._model, "max_output_tokens": max_output_tokens},
                    )
                    break

                # the ceiling this plugin picked is not a limit the caller asked for, so a run
                # that exhausts it is given more room, as far as the prompt leaves any
                next_budget = min(
                    (max_output_tokens or LONG_DECODE_MIN_OUTPUT_TOKENS) * 2,
                    LONG_DECODE_CONTEXT_WINDOW - initial_prompt_tokens,
                )
                if next_budget <= (max_output_tokens or 0):
                    logger.warning(
                        "gemini llm: the answer is truncated, the prompt leaves no room to "
                        "raise max_output_tokens any further",
                        extra={
                            "model": self._model,
                            "max_output_tokens": max_output_tokens,
                            "prompt_tokens": initial_prompt_tokens,
                        },
                    )
                    break

                max_output_tokens = next_budget
                continuation_token = terminal.continuation_token
            else:
                logger.warning(
                    "gemini llm: long decode did not finish within its request limit, "
                    "returning the answer truncated",
                    extra={"model": self._model, "requests": LONG_DECODE_MAX_REQUESTS},
                )

            if not response_generated:
                raise APIStatusError(
                    "no response generated",
                    retryable=retryable,
                    request_id=request_id,
                    body=f"finish reason: {finish_reason}",
                )

        except ClientError as e:
            raise APIStatusError(
                "gemini llm: client error",
                status_code=e.code,
                body=f"{e.message} {e.status}",
                request_id=request_id,
                retryable=True if e.code in {429, 499} else False,
            ) from e
        except ServerError as e:
            raise APIStatusError(
                "gemini llm: server error",
                status_code=e.code,
                body=f"{e.message} {e.status}",
                request_id=request_id,
                retryable=retryable,
            ) from e
        except APIError as e:
            raise APIStatusError(
                "gemini llm: api error",
                status_code=e.code,
                body=f"{e.message} {e.status}",
                request_id=request_id,
                retryable=retryable,
            ) from e
        except (APIStatusError, APIConnectionError):
            raise
        except Exception as e:
            raise APIConnectionError(
                f"gemini llm: error generating content {str(e)}",
                retryable=retryable,
            ) from e

    def _parse_part(self, id: str, part: types.Part) -> llm.ChatChunk | None:
        if part.function_call:
            tool_call = llm.FunctionToolCall(
                arguments=json.dumps(part.function_call.args),
                name=part.function_call.name,
                call_id=part.function_call.id or utils.shortuuid("function_call_"),
            )

            # Store thought_signature for Gemini 2.5+ multi-turn function calling
            if (
                _requires_thought_signatures(self._model)
                and hasattr(part, "thought_signature")
                and part.thought_signature
            ):
                self._llm._thought_signatures[tool_call.call_id] = part.thought_signature

            chat_chunk = llm.ChatChunk(
                id=id,
                delta=llm.ChoiceDelta(
                    role="assistant",
                    tool_calls=[tool_call],
                    content=None,
                ),
            )
            return chat_chunk

        # Drop thought summaries: when include_thoughts is enabled Gemini streams its
        # reasoning back as parts flagged part.thought=True. These must not reach
        # ChoiceDelta.content, otherwise TTS would speak the model's internal reasoning.
        if part.thought:
            return None

        # Gemini signs text replies too, often on a trailing part with no text. Base64
        # keeps the chat context JSON-serializable.
        extra = None
        if _requires_thought_signatures(self._model) and part.thought_signature:
            encoded = base64.b64encode(part.thought_signature).decode()
            extra = {"google": {"thought_signature": encoded}}
        elif not part.text:
            return None

        return llm.ChatChunk(
            id=id,
            delta=llm.ChoiceDelta(content=part.text or None, role="assistant", extra=extra),
        )
