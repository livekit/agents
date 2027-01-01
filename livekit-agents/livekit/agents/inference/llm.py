from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias, cast

import httpx2 as httpx
import openai
from openai.types.chat import (
    ChatCompletionChunk,
    ChatCompletionMessageParam,
    ChatCompletionPredictionContentParam,
    ChatCompletionToolChoiceOptionParam,
    ChatCompletionToolParam,
    completion_create_params,
)
from openai.types.chat.chat_completion_chunk import Choice
from openai.types.shared.reasoning import Reasoning
from openai.types.shared.reasoning_effort import ReasoningEffort
from openai.types.shared_params import Metadata, Reasoning as ReasoningParam
from typing_extensions import TypedDict

from .. import llm
from .._exceptions import APIConnectionError, APIError, APIStatusError, APITimeoutError
from ..llm import ToolChoice, utils as llm_utils
from ..llm.chat_context import ChatContext
from ..llm.tool_context import Tool
from ..log import logger
from ..types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGiven,
    NotGivenOr,
)
from ..utils import is_given, resolve_env_int
from ._realtime_models import (
    is_duplex_model,
    is_google_duplex_model,
    is_realtime_model,
    is_translation_model,
)
from ._utils import (
    HEADER_INFERENCE_PROVIDER,
    InferenceClass,
    RegionRestriction,
    _resolve_provider,
    _resolve_region_restrictions,
    access_token_available,
    create_access_token,
    create_client_access_token,
    extract_quota_usage,
    get_default_inference_url,
    get_inference_headers,
    resolve_credentials,
)

lk_oai_debug = resolve_env_int("LK_OPENAI_DEBUG")

# Reasoning models don't support sampling parameters.
# See: https://platform.openai.com/docs/guides/reasoning
_REASONING_UNSUPPORTED_PARAMS: set[str] = {
    "temperature",
    "top_p",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "n",
}

# xAI reasoning models only restrict presence_penalty, frequency_penalty, stop.
# They still support temperature and top_p.
_XAI_REASONING_UNSUPPORTED_PARAMS: set[str] = {
    "presence_penalty",
    "frequency_penalty",
    "stop",
}

# gpt-6 rejects these while it reasons, and accepts every one of them again at
# reasoning_effort "none" (probed 2026-10-20 on gpt-6.1-sol over both the chat
# and responses transports, gpt-6-sol and gpt-6-luna). It differs from the
# o-series/gpt-5 set in two ways: n is accepted while reasoning so it is absent
# here, and stop is rejected so it is added. seed is in neither set.
_GPT6_REASONING_UNSUPPORTED_PARAMS: set[str] = {
    "temperature",
    "top_p",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "stop",
}

# Model prefix -> set of param names that should be dropped
_UNSUPPORTED_PARAMS: dict[str, set[str]] = {
    "o1": _REASONING_UNSUPPORTED_PARAMS,
    "o3": _REASONING_UNSUPPORTED_PARAMS,
    "o4": _REASONING_UNSUPPORTED_PARAMS,
    "gpt-5": _REASONING_UNSUPPORTED_PARAMS,
    "gpt-6": _GPT6_REASONING_UNSUPPORTED_PARAMS,
    "grok-4-1-fast-reasoning": _XAI_REASONING_UNSUPPORTED_PARAMS,
    "grok-4.20-0309-reasoning": _XAI_REASONING_UNSUPPORTED_PARAMS,
    "grok-4.20-multi-agent": _XAI_REASONING_UNSUPPORTED_PARAMS,
}

# temperature/top_p are accepted by gpt-5.1+ only at reasoning_effort
# "none"; see the note in drop_unsupported_params.
_SAMPLING_PARAMS: set[str] = {"temperature", "top_p"}

# Params OpenAI accepts again at reasoning_effort "none", by model prefix. The
# keys mirror the prefixes in _UNSUPPORTED_PARAMS, and these sets are read-only:
# drop_unsupported_params subtracts from them, never mutates them.
_KEPT_AT_EFFORT_NONE: dict[str, set[str]] = {
    "gpt-5": _SAMPLING_PARAMS,
    "gpt-6": _GPT6_REASONING_UNSUPPORTED_PARAMS,
}

# These Chat models default to reasoning on and require explicit "none" with function tools.
_TOOL_MODELS_REQUIRING_NONE: frozenset[str] = frozenset(
    {
        "gpt-5.5",
        "gpt-5.6",
        "gpt-5.6-luna",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-6-luna",
        "gpt-6-sol",
        "gpt-6.1-terra",
    }
)

_MODEL_THINK_TAGS = {
    "google/gemma-4-31b-it": ("<|channel>thought", "<channel|>"),
}


def drop_unsupported_params(
    model: str, params: dict[str, Any], tools: list[Any] | None = None
) -> dict[str, Any]:
    """Remove parameters that are not supported by the given model.

    Strips any provider prefix (e.g. ``openai/o3-pro`` -> ``o3-pro``) before
    matching against known model prefixes. Chat Completions passes a tool list
    (possibly empty). Responses omits it and uses the nested reasoning object.
    """
    result = dict(params)
    extra_body = result.get("extra_body") if tools is not None else None
    if not isinstance(extra_body, dict):
        extra_body = {}
    request_model = result.get("model", model)
    effective_model = extra_body.get("model", request_model)
    if not isinstance(effective_model, str):
        effective_model = model
    model_name = effective_model.split("/")[-1]
    openai_model = effective_model.removeprefix("openai/")
    requires_none_with_tools = openai_model in _TOOL_MODELS_REQUIRING_NONE

    version = _openai_model_version(effective_model)
    if tools is not None and version == (4, 1):
        result.pop("reasoning_effort", None)
    if "prompt_cache_options" in result and _rejects_prompt_cache_options(effective_model):
        logger.warning(
            "Ignoring prompt_cache_options because %s does not support them.", effective_model
        )
        result.pop("prompt_cache_options")

    if tools is not None:
        effective_tools = extra_body.get("tools", result.get("tools", tools))
        has_function_tools = isinstance(effective_tools, list) and any(
            isinstance(tool, dict) and tool.get("type") == "function" for tool in effective_tools
        )
        effort = extra_body.get("reasoning_effort", result.get("reasoning_effort"))
        if has_function_tools and (requires_none_with_tools or model_name.startswith("gpt-5.4")):
            if "reasoning_effort" in extra_body:
                extra_body = {
                    key: value for key, value in extra_body.items() if key != "reasoning_effort"
                }
                result["extra_body"] = extra_body
            if requires_none_with_tools:
                if effort is not None and effort != "none":
                    logger.warning(
                        "%s only supports reasoning_effort='none' with function tools, "
                        "overriding reasoning_effort=%r",
                        effective_model,
                        effort,
                    )
                result["reasoning_effort"] = "none"
            else:
                result.pop("reasoning_effort", None)

        effort = extra_body.get("reasoning_effort", result.get("reasoning_effort"))
        keep_sampling = effort == "none" or (openai_model == "gpt-5.4" and effort is None)
    else:
        keep_sampling = _reasoning_effort_is_none(model_name, result, chat=False)

    for prefix, unsupported in _UNSUPPORTED_PARAMS.items():
        if model_name.startswith(prefix):
            kept_at_none = _KEPT_AT_EFFORT_NONE.get(prefix)
            if kept_at_none and min_reasoning_effort(model_name) == "none" and keep_sampling:
                # These models accept their sampling params again at effort
                # "none" (their lowest supported effort). Verified against the
                # API on gpt-5.6-luna (2026-10): "none" + temperature -> 200,
                # "low" + temperature -> 400, on both the chat completions and
                # responses APIs; re-verified for gpt-6 on gpt-6.1-sol,
                # gpt-6-sol and gpt-6-luna (2026-10-20). The reasoning guide no
                # longer documents this restriction. Applies only to models in
                # _MIN_REASONING_EFFORT whose floor is "none" — new gpt-5.1+
                # and gpt-6 models must be added there or the params stay
                # stripped.
                unsupported = unsupported - kept_at_none
            result = {k: v for k, v in result.items() if k not in unsupported}
            break
    return result


def _reasoning_effort_is_none(model: str, params: dict[str, Any], *, chat: bool) -> bool:
    if chat and model == "gpt-5.4":
        # GPT-5.4 defaults to no reasoning after tool filtering. The OpenAI
        # client merges extra_body last, so its overrides still apply.
        extra_body = params.get("extra_body") or {}
        effort = extra_body.get("reasoning_effort", params.get("reasoning_effort", "none"))
        return extra_body.get("model", model) in ("gpt-5.4", "openai/gpt-5.4") and effort == "none"

    # chat completions sends effort as params["reasoning_effort"]; the
    # responses LLMs send it as params["reasoning"], an openai Reasoning
    # object or a plain dict
    if params.get("reasoning_effort") == "none":
        return True
    reasoning = params.get("reasoning")
    if isinstance(reasoning, dict):
        return reasoning.get("effort") == "none"
    return getattr(reasoning, "effort", None) == "none"


# lowest supported reasoning effort per model; "none" requires gpt-5.1+
_MIN_REASONING_EFFORT: dict[str, ReasoningEffort] = {
    "gpt-5.1": "none",
    "gpt-5.2": "none",
    "gpt-5.4": "none",
    "gpt-5.4-mini": "none",
    "gpt-5.4-nano": "none",
    "gpt-5.5": "none",
    "gpt-5.6-luna": "none",
    "gpt-5.6-sol": "none",
    "gpt-5.6-terra": "none",
    "gpt-6-luna": "none",
    "gpt-6-sol": "none",
    "gpt-6.1-sol": "low",
    "gpt-6.1-terra": "none",
    "gpt-6.3-astra": "low",
    "gpt-5": "minimal",
    "gpt-5-mini": "minimal",
    "gpt-5-nano": "minimal",
}


_GPT_VERSION = re.compile(r"^(?:openai/)?gpt-(\d+)(?:\.(\d+))?(?:-|$)", re.I)
_BREAKPOINT_FORMATS = ("openai", "openai.responses")


def _openai_model_version(model: str) -> tuple[int, int] | None:
    if re.match(r"^(?:openai/)?gpt-4o(?:-|$)", model, re.I):
        return (4, 0)
    match = _GPT_VERSION.match(model)
    if not match:
        return None
    return int(match[1]), int(match[2] or 0)


def _rejects_prompt_cache_options(model: str) -> bool:
    version = _openai_model_version(model)
    if version is not None:
        return version < (5, 6)
    # Unversioned aliases and other providers pass through.
    return bool(re.match(r"^(?:openai/)?(?:gpt-oss-(?:20|120)b|o[134])(?:-|$)", model, re.I))


def supports_prompt_cache_breakpoints(model: str) -> bool:
    """Whether an OpenAI model accepts ``prompt_cache_breakpoint`` content parts.

    OpenAI supports breakpoints on GPT-5.6 and later, so any ``gpt-<major>.<minor>``
    at or above 5.6 qualifies, future families such as gpt-6 included. Every other
    name is out: gpt-oss, the o-series, the chat-latest aliases, and models from
    other providers (``google/...``). Older models answer HTTP 400 to the field.
    """
    version = _openai_model_version(model)
    return version is not None and version >= (5, 6)


def min_reasoning_effort(model: str) -> ReasoningEffort | None:
    """Lowest reasoning effort the model supports, or None if the model has no
    reasoning-effort control.

    Strips any provider prefix (e.g. ``openai/gpt-5`` -> ``gpt-5``) before matching.
    """
    return _MIN_REASONING_EFFORT.get(model.split("/")[-1])


ReasoningSetting: TypeAlias = ReasoningEffort | Reasoning | ReasoningParam
"""A reasoning effort such as ``"low"``, or a Responses ``reasoning`` object such as
``{"effort": "low", "summary": "auto"}``."""

# least to most; the values of ReasoningEffort
_EFFORT_ORDER: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def _reasoning_fields(reasoning: ReasoningSetting) -> dict[str, Any]:
    """Return a reasoning setting as Responses ``reasoning`` fields.

    A bare effort becomes ``{"effort": ...}`` and ``None`` becomes ``{}``. Unset fields are
    dropped, since the Responses API rejects explicit nulls on its enum fields.
    """
    if reasoning is None:
        return {}
    if isinstance(reasoning, str):
        return {"effort": reasoning}
    if isinstance(reasoning, Reasoning):
        return reasoning.model_dump(exclude_none=True)
    return {k: v for k, v in reasoning.items() if v is not None}


def _to_reasoning_effort(reasoning: ReasoningSetting) -> ReasoningEffort:
    """Return the effort of a reasoning setting, for the chat completions API.

    Raises:
        ValueError: The setting has a field other than the effort, such as ``summary``,
            which chat completions has no place for.
    """
    fields = _reasoning_fields(reasoning)
    unsupported = sorted(set(fields) - {"effort"})
    if unsupported:
        raise ValueError(
            f"chat completions takes only a reasoning effort, not {', '.join(unsupported)}; "
            "use inference.responses.LLM for those"
        )
    return cast(ReasoningEffort, fields.get("effort"))


def _reject_responses_reasoning(kwargs: Mapping[str, Any]) -> None:
    """Reject the Responses ``reasoning`` field in chat completions ``extra_kwargs``.

    The openai SDK has no such chat completions argument: its ``TypeError`` reached the
    caller as a connection error, after every retry.

    Raises:
        ValueError: ``kwargs`` has a ``reasoning`` key.
    """
    if "reasoning" in kwargs:
        raise ValueError(
            "extra_kwargs['reasoning'] is a Responses API field; inference.LLM takes "
            "reasoning= or extra_kwargs['reasoning_effort']"
        )


def _warn_if_below_min_effort(model: str, effort: str | None) -> None:
    """Log a warning when ``effort`` is below the lowest the model supports.

    Only warns, and never changes the effort: :func:`min_reasoning_effort` can lag
    behind the API, so the request is still sent as configured.
    """
    lowest = min_reasoning_effort(model)
    if effort not in _EFFORT_ORDER or lowest is None:
        return
    if _EFFORT_ORDER.index(effort) < _EFFORT_ORDER.index(lowest):
        logger.warning(
            "reasoning effort is below the lowest the model supports, the API may reject it",
            extra={"model": model, "effort": effort, "lowest": lowest},
        )


OpenAIModels = Literal[
    "openai/gpt-4o",
    "openai/gpt-4o-mini",
    "openai/gpt-4.1",
    "openai/gpt-4.1-mini",
    "openai/gpt-4.1-nano",
    "openai/gpt-5",
    "openai/gpt-5-mini",
    "openai/gpt-5-nano",
    "openai/gpt-5.1",
    "openai/gpt-5.1-chat-latest",
    "openai/gpt-5.2",
    "openai/gpt-5.2-chat-latest",
    "openai/gpt-5.3-chat-latest",
    "openai/gpt-5.4",
    "openai/gpt-5.4-mini",
    "openai/gpt-5.4-nano",
    "openai/gpt-5.5",
    "openai/gpt-5.6-luna",
    "openai/gpt-5.6-sol",
    "openai/gpt-5.6-terra",
    "openai/gpt-6-luna",
    "openai/gpt-6-sol",
    "openai/gpt-6.1-sol",
    "openai/gpt-6.1-terra",
    "openai/gpt-6.3-astra",
    "openai/chat-latest",
    "openai/gpt-oss-120b",
]

GoogleModels = Literal[
    "google/gemini-4-argon",
    "google/gemini-4-hydrogen",
    "google/gemini-4-neon",
    "google/gemini-helium",
    "google/gemini-3.1-pro",
    "google/gemini-3-flash",
    "google/gemini-3.1-flash-lite",
    "google/gemini-3.5-flash",
    "google/gemini-2.5-pro",
    "google/gemini-2.5-flash",
    "google/gemini-2.5-flash-lite",
]

KimiModels = Literal[
    "moonshotai/kimi-k2.5",
    "moonshotai/kimi-k2.6",
]

DeepSeekModels = Literal[
    "deepseek-ai/deepseek-v3",
    "deepseek-ai/deepseek-v3.2",
]

ZAIModels = Literal["zai/glm-5.1"]

XAIModels = Literal[
    "xai/grok-4-1-fast-non-reasoning",
    "xai/grok-4-1-fast-reasoning",
    "xai/grok-4.20-0309-non-reasoning",
    "xai/grok-4.20-0309-reasoning",
    "xai/grok-4.20-multi-agent-0309",
    "xai/grok-4.3",
    "xai/grok-4.5",
]

MetaModels = Literal[
    "meta/muse-spark-1.3",
    "meta/muse-wonder-1.0",
    "meta/muse-ember-1.1",
]

LLMModels = (
    OpenAIModels | GoogleModels | KimiModels | DeepSeekModels | ZAIModels | XAIModels | MetaModels
)


PromptCacheOptions: TypeAlias = completion_create_params.PromptCacheOptions


class ChatCompletionOptions(TypedDict, total=False):
    frequency_penalty: float | None
    logit_bias: dict[str, int] | None
    logprobs: bool | None
    max_completion_tokens: int | None
    max_tokens: int | None
    metadata: Metadata | None
    modalities: list[Literal["text", "audio"]] | None
    n: int | None
    parallel_tool_calls: bool
    prediction: ChatCompletionPredictionContentParam | None
    presence_penalty: float | None
    prompt_cache_key: str
    prompt_cache_options: PromptCacheOptions
    prompt_cache_retention: Literal["in_memory", "24h"] | None
    reasoning_effort: ReasoningEffort | None
    safety_identifier: str
    seed: int | None
    service_tier: Literal["auto", "default", "flex", "scale", "priority"] | None
    stop: str | None | list[str] | None
    store: bool | None
    temperature: float | None
    top_logprobs: int | None
    top_p: float | None
    user: str
    verbosity: Literal["low", "medium", "high"] | None
    web_search_options: completion_create_params.WebSearchOptions

    # livekit-typed arguments
    tool_choice: ToolChoice
    # TODO(theomonnomn): support repsonse format
    # response_format: completion_create_params.ResponseFormat


@dataclass
class _LLMOptions:
    model: LLMModels | str
    provider: str | None
    base_url: str
    api_key: str
    api_secret: str
    inference_class: InferenceClass | None
    extra_kwargs: ChatCompletionOptions | dict[str, Any]
    prompt_cache_breakpoints: bool | Literal["auto"]
    reasoning_effort: ReasoningEffort = None
    region_restriction: RegionRestriction | None = None


class LLM(llm.LLM):
    def __init__(
        self,
        model: LLMModels | str,
        *,
        provider: NotGivenOr[str | None] = NOT_GIVEN,
        base_url: str | None = None,
        api_key: str | None = None,
        api_secret: str | None = None,
        inference_class: InferenceClass | None = None,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        extra_kwargs: ChatCompletionOptions | dict[str, Any] | None = None,
        prompt_cache_breakpoints: bool | Literal["auto"] = "auto",
        reasoning: NotGivenOr[ReasoningSetting] = NOT_GIVEN,
    ) -> None:
        """
        Args:
            provider: Deprecated. Provider pinning will no longer be supported on
                March 1, 2027. Omit this argument to let LiveKit route requests and
                use fallback providers.
            region_restrictions: Region whose provider endpoints may serve this model, such as
                ``"eu"``. It also covers fallback models. A request that no endpoint there
                can serve fails. See :data:`RegionRestriction`.
            prompt_cache_breakpoints: Send each :class:`llm.CacheBreakpoint` in the chat
                context as an OpenAI ``prompt_cache_breakpoint``. ``"auto"`` sends them
                when :func:`supports_prompt_cache_breakpoints` accepts the current model;
                ``True`` or ``False`` overrides that.
            reasoning: How much the model reasons, such as ``"low"``, sent as
                ``reasoning_effort``. It takes the same values as
                ``inference.responses.LLM``, but only the effort: a ``summary`` or other
                Responses field raises ``ValueError``, as does
                ``extra_kwargs["reasoning"]``. It overrides
                ``extra_kwargs["reasoning_effort"]``, and a ``chat()`` call's own
                ``extra_kwargs["reasoning_effort"]`` overrides it for that turn. Unset, no
                effort is sent and the provider's default applies.
        """
        super().__init__()

        _reject_responses_reasoning(extra_kwargs or {})
        reasoning_effort = _to_reasoning_effort(reasoning) if is_given(reasoning) else None
        region_restriction = _resolve_region_restrictions(region_restrictions)
        lk_base_url = base_url if base_url else get_default_inference_url(region_restriction)

        lk_api_key, lk_api_secret = resolve_credentials(api_key, api_secret)

        self._opts = _LLMOptions(
            model=model,
            provider=_resolve_provider(provider=provider),
            base_url=lk_base_url,
            api_key=lk_api_key,
            api_secret=lk_api_secret,
            inference_class=inference_class,
            extra_kwargs=extra_kwargs or {},
            prompt_cache_breakpoints=prompt_cache_breakpoints,
            reasoning_effort=reasoning_effort,
            region_restriction=region_restriction,
        )
        self._check_reasoning()
        self._client = openai.AsyncClient(
            api_key=create_client_access_token(self._opts.api_key, self._opts.api_secret),
            base_url=self._opts.base_url,
            max_retries=0,
            http_client=httpx.AsyncClient(
                timeout=httpx.Timeout(connect=15.0, read=5.0, write=5.0, pool=5.0),
                follow_redirects=True,
                limits=httpx.Limits(
                    max_connections=50, max_keepalive_connections=50, keepalive_expiry=120
                ),
            ),
        )

    def prewarm(self, *, loop: asyncio.AbstractEventLoop | None = None) -> None:
        # prewarm runs once: without a token yet (token mode, before the job) leave it
        # for the call that the job makes
        if access_token_available(self._opts.api_key, self._opts.api_secret):
            super().prewarm(loop=loop)

    async def _prewarm_impl(self) -> None:
        self._client.api_key = create_access_token(self._opts.api_key, self._opts.api_secret)
        await self._client.models.list()

    async def aclose(self) -> None:
        await super().aclose()
        await self._client.close()

    @classmethod
    def from_model_string(cls, model: str) -> LLM:
        """Create a LLM instance from a model string"""
        return cls(model)

    def update_options(
        self,
        *,
        model: NotGivenOr[LLMModels | str] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[ChatCompletionOptions | dict[str, Any]] = NOT_GIVEN,
        prompt_cache_breakpoints: NotGivenOr[bool | Literal["auto"]] = NOT_GIVEN,
        reasoning: NotGivenOr[ReasoningSetting] = NOT_GIVEN,
    ) -> None:
        """Update LLM configuration options.

        Each option is read on the next ``chat()`` call, so a swap
        takes effect on the agent's next turn without recreating the
        LLM. ``extra_kwargs`` *replaces* the persistent kwargs dict
        rather than merging — pass ``{}`` to clear it. ``reasoning``
        changes only the effort and leaves ``extra_kwargs`` as is;
        ``None`` clears it.
        """
        # validated first, so a rejected setting changes nothing
        if is_given(extra_kwargs):
            _reject_responses_reasoning(extra_kwargs)
        reasoning_effort = _to_reasoning_effort(reasoning) if is_given(reasoning) else NOT_GIVEN
        if is_given(model):
            self._opts.model = model
        if is_given(extra_kwargs):
            self._opts.extra_kwargs = dict(extra_kwargs)
        # isinstance rather than is_given: mypy cannot narrow the bool | Literal union through it
        if not isinstance(prompt_cache_breakpoints, NotGiven):
            self._opts.prompt_cache_breakpoints = prompt_cache_breakpoints
        if not isinstance(reasoning_effort, NotGiven):
            self._opts.reasoning_effort = reasoning_effort
        if is_given(model) or is_given(extra_kwargs) or is_given(reasoning):
            self._check_reasoning()

    def _check_reasoning(self) -> None:
        """Warn about a reasoning effort that is unlikely to do what the caller meant.

        Logs when it overrides a different ``extra_kwargs["reasoning_effort"]``, or is
        below the model's lowest. It only warns; nothing it checks is changed.
        """
        effort = self._opts.reasoning_effort
        if effort is None:
            return
        configured = self._opts.extra_kwargs.get("reasoning_effort")
        if configured is not None and configured != effort:
            logger.warning(
                "reasoning overrides extra_kwargs['reasoning_effort']",
                extra={"reasoning": effort, "reasoning_effort": configured},
            )
        _warn_if_below_min_effort(self._opts.model, effort)

    @property
    def model(self) -> str:
        """Get the model name for this LLM instance."""
        return self._opts.model

    @property
    def provider(self) -> str:
        return "livekit"

    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        response_format: NotGivenOr[
            completion_create_params.ResponseFormat | type[llm_utils.ResponseFormatT]
        ] = NOT_GIVEN,
        inference_class: NotGivenOr[InferenceClass] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> LLMStream:
        extra = {}
        if is_given(extra_kwargs):
            _reject_responses_reasoning(extra_kwargs)
            extra.update(extra_kwargs)

        parallel_tool_calls = (
            parallel_tool_calls
            if is_given(parallel_tool_calls)
            else self._opts.extra_kwargs.get("parallel_tool_calls", NOT_GIVEN)
        )
        if is_given(parallel_tool_calls):
            extra["parallel_tool_calls"] = parallel_tool_calls

        extra_tool_choice = self._opts.extra_kwargs.get("tool_choice", NOT_GIVEN)
        tool_choice = tool_choice if is_given(tool_choice) else extra_tool_choice
        if is_given(tool_choice):
            oai_tool_choice: ChatCompletionToolChoiceOptionParam
            if isinstance(tool_choice, dict):
                oai_tool_choice = {
                    "type": "function",
                    "function": {"name": tool_choice["function"]["name"]},
                }
                extra["tool_choice"] = oai_tool_choice
            elif tool_choice in ("auto", "required", "none"):
                oai_tool_choice = tool_choice
                extra["tool_choice"] = oai_tool_choice

        if is_given(response_format):
            extra["response_format"] = llm_utils.to_openai_response_format(response_format)  # type: ignore

        extra.update(self._opts.extra_kwargs)
        # a turn's headers win on a shared key; a new dict, as the stream stamps SDK headers on it
        call_headers = extra_kwargs.get("extra_headers") if is_given(extra_kwargs) else None
        model_headers = cast(
            "Mapping[str, str] | None", self._opts.extra_kwargs.get("extra_headers")
        )
        if call_headers or model_headers:
            extra["extra_headers"] = {**(model_headers or {}), **(call_headers or {})}
        if self._opts.reasoning_effort is not None:
            # a turn's own extra_kwargs override it, as on inference.responses.LLM
            turn = extra_kwargs if is_given(extra_kwargs) else {}
            extra["reasoning_effort"] = turn.get("reasoning_effort", self._opts.reasoning_effort)

        effective_inference_class = (
            inference_class if is_given(inference_class) else self._opts.inference_class
        )

        self._client.api_key = create_access_token(self._opts.api_key, self._opts.api_secret)
        return LLMStream(
            self,
            model=self._opts.model,
            provider=self._opts.provider,
            inference_class=effective_inference_class,
            region_restriction=self._opts.region_restriction,
            strict_tool_schema=True,
            client=self._client,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
            extra_kwargs=extra,
            prompt_cache_breakpoints=self._resolve_prompt_cache_breakpoints(),
        )

    def _resolve_prompt_cache_breakpoints(self) -> bool:
        # resolved per chat() so update_options(model=...) re-evaluates "auto"
        setting = self._opts.prompt_cache_breakpoints
        if isinstance(setting, bool):
            return setting
        return supports_prompt_cache_breakpoints(self._opts.model)


class LLMStream(llm.LLMStream):
    def __init__(
        self,
        llm_v: LLM | llm.LLM,
        *,
        model: LLMModels | str,
        provider: str | None = None,
        inference_class: InferenceClass | None = None,
        region_restriction: RegionRestriction | None = None,
        strict_tool_schema: bool,
        client: openai.AsyncClient,
        chat_ctx: llm.ChatContext,
        tools: list[Tool],
        conn_options: APIConnectOptions,
        extra_kwargs: dict[str, Any],
        provider_fmt: str = "openai",  # used internally for chat_ctx format
        prompt_cache_breakpoints: bool = False,
    ) -> None:
        super().__init__(llm_v, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._model = model
        self._provider = provider
        self._inference_class = inference_class
        self._region_restriction = region_restriction
        self._provider_fmt = provider_fmt
        # the other formatters take no such argument and drop CacheBreakpoint themselves
        self._prompt_cache_breakpoints = prompt_cache_breakpoints and (
            provider_fmt in _BREAKPOINT_FORMATS
        )
        self._strict_tool_schema = strict_tool_schema
        self._client = client
        self._llm = llm_v
        self._extra_kwargs = dict(extra_kwargs)
        self._tool_ctx = llm.ToolContext(tools)

    async def _run(self) -> None:
        # current function call that we're waiting for full completion (args are streamed)
        # (defined inside the _run method to make sure the state is reset for each run/attempt)
        self._oai_stream: openai.AsyncStream[ChatCompletionChunk] | None = None
        self._tool_call_id: str | None = None
        self._fnc_name: str | None = None
        self._fnc_raw_arguments: str | None = None
        self._tool_extra: dict[str, Any] | None = None
        self._tool_index: int | None = None
        retryable = True

        try:
            fmt_kwargs: dict[str, Any] = {}
            if self._prompt_cache_breakpoints:
                fmt_kwargs["prompt_cache_breakpoints"] = True
            chat_ctx, _ = self._chat_ctx.to_provider_format(format=self._provider_fmt, **fmt_kwargs)
            tool_schemas = cast(
                list[ChatCompletionToolParam],
                self._tool_ctx.parse_function_tools("openai", strict=self._strict_tool_schema),
            )
            request_options = drop_unsupported_params(
                str(self._model), self._extra_kwargs, tools=tool_schemas
            )
            request_model = request_options.pop("model", self._model)
            request_tools = request_options.pop("tools", tool_schemas or openai.omit)
            extra_body = request_options.get("extra_body")
            if not isinstance(extra_body, dict):
                extra_body = {}
            effective_model = extra_body.get("model", request_model)
            effective_tools = extra_body.get("tools", request_tools)
            if not isinstance(effective_tools, list) or not effective_tools:
                request_tools = openai.omit
                request_options.pop("tool_choice", None)
                if extra_body:
                    request_options["extra_body"] = {
                        key: value
                        for key, value in extra_body.items()
                        if key not in ("tools", "tool_choice")
                    }
            self._prepare_request(
                model=str(effective_model),
                tools=effective_tools if isinstance(effective_tools, list) else [],
            )
            if lk_oai_debug:
                tool_choice = request_options.get("tool_choice", NOT_GIVEN)
                logger.debug(
                    "chat.completions.create",
                    extra={
                        "fnc_ctx": tool_schemas,
                        "tool_choice": tool_choice,
                        "lk.pii.chat_ctx": chat_ctx,
                    },
                )
            extra_headers = request_options.setdefault("extra_headers", {})
            extra_headers.update(
                get_inference_headers(
                    inference_class=self._inference_class,
                    region_restriction=self._region_restriction,
                )
            )
            if self._provider:
                extra_headers[HEADER_INFERENCE_PROVIDER] = self._provider

            self._oai_stream = stream = await self._client.chat.completions.create(
                messages=cast(list[ChatCompletionMessageParam], chat_ctx),
                tools=request_tools,
                model=request_model,
                stream_options={"include_usage": True},
                stream=True,
                timeout=httpx.Timeout(self._conn_options.timeout),
                **request_options,
            )

            thinking_filter = llm_utils.ThinkingTokenFilter(
                *_MODEL_THINK_TAGS.get(
                    self._model, (llm_utils.THINK_TAG_START, llm_utils.THINK_TAG_END)
                )
            )
            async with stream:
                async for chunk in stream:
                    for choice in chunk.choices:
                        chat_chunk = self._parse_choice(chunk.id, choice, thinking_filter)
                        if chat_chunk is not None:
                            if chat_chunk.has_response():
                                retryable = False
                            self._event_ch.send_nowait(chat_chunk)

                    if chunk.usage is not None:
                        tokens_details = chunk.usage.prompt_tokens_details
                        cached_tokens = tokens_details.cached_tokens if tokens_details else 0
                        cache_creation_tokens = (
                            tokens_details.cache_write_tokens if tokens_details else 0
                        )
                        completion_details = chunk.usage.completion_tokens_details
                        reasoning_tokens = (
                            completion_details.reasoning_tokens if completion_details else 0
                        )
                        usage_chunk = llm.ChatChunk(
                            id=chunk.id,
                            usage=llm.CompletionUsage(
                                completion_tokens=chunk.usage.completion_tokens or 0,
                                prompt_tokens=chunk.usage.prompt_tokens or 0,
                                prompt_cached_tokens=cached_tokens or 0,
                                cache_creation_tokens=cache_creation_tokens or 0,
                                reasoning_tokens=reasoning_tokens or 0,
                                total_tokens=chunk.usage.total_tokens or 0,
                                service_tier=getattr(chunk, "service_tier", None),
                            ),
                        )
                        self._event_ch.send_nowait(usage_chunk)

        except openai.APITimeoutError:
            raise APITimeoutError(retryable=retryable) from None
        except httpx.TimeoutException as e:
            # Only the request call runs inside the openai client's error mapping, so a
            # timeout waiting on the stream body arrives as the raw httpx exception.
            raise APITimeoutError(retryable=retryable) from e
        except openai.APIStatusError as e:
            if e.status_code == 429:
                self._log_rate_limited(e)
            raise APIStatusError(
                e.message,
                status_code=e.status_code,
                request_id=e.request_id,
                body=e.body,
                retryable=retryable,
            ) from None
        except APIError:
            raise
        except Exception as e:
            raise APIConnectionError(retryable=retryable) from e

    def _prepare_request(self, *, model: str, tools: list[Any]) -> None:
        """Apply provider rules after request overrides and before sending each attempt."""

    def _log_rate_limited(self, e: openai.APIStatusError) -> None:
        """Log the gateway's quota snapshot when a request is rejected with 429.

        The gateway stamps X-LiveKit-Inference-{RPM,TPM,Credits}-{Limit,Used}
        on rejections so customers can see which limit they hit and by how much.
        """
        extra: dict[str, Any] = {"model": self._model, "request_id": e.request_id}
        extra.update(extract_quota_usage(e.response.headers))
        logger.warning("LLM request rate limited by inference gateway", extra=extra)

    def _parse_choice(
        self, id: str, choice: Choice, thinking_filter: llm_utils.ThinkingTokenFilter
    ) -> llm.ChatChunk | None:
        delta = choice.delta

        # https://github.com/livekit/agents/issues/688
        # the delta can be None when using Azure OpenAI (content filtering)
        if delta is None:
            return None

        delta.content = llm_utils.strip_thinking_tokens(
            delta.content, thinking_filter, final=choice.finish_reason is not None
        )

        # Calls completed by this delta. A provider can send several parallel calls
        # in one chunk (e.g. Ollama), so they are collected and emitted together.
        completed: list[llm.FunctionToolCall] = []

        if delta.tool_calls:
            for tool in delta.tool_calls:
                if not tool.function:
                    continue

                if self._fnc_raw_arguments is not None and (
                    tool.index != self._tool_index
                    or (tool.id and self._tool_call_id and tool.id != self._tool_call_id)
                ):
                    if self._fnc_name:
                        completed.append(
                            llm.FunctionToolCall(
                                arguments=self._fnc_raw_arguments or "",
                                name=self._fnc_name or "",
                                call_id=self._tool_call_id or "",
                                extra=self._tool_extra,
                            )
                        )
                    self._tool_call_id = self._fnc_name = self._fnc_raw_arguments = None
                    self._tool_extra = None

                if tool.function.name:
                    if self._fnc_name or tool.index != self._tool_index:
                        self._tool_call_id = self._fnc_raw_arguments = None
                    self._tool_index = tool.index
                    self._tool_call_id = tool.id or self._tool_call_id
                    self._fnc_name = tool.function.name
                    self._fnc_raw_arguments = self._fnc_raw_arguments or ""
                    self._fnc_raw_arguments += tool.function.arguments or ""
                    # Extract extra from tool call (e.g., Google thought signatures)
                    self._tool_extra = getattr(tool, "extra_content", None)
                elif tool.function.arguments:
                    if self._fnc_raw_arguments is None:
                        self._tool_index = tool.index
                        self._tool_call_id = tool.id
                        self._fnc_raw_arguments = ""
                    self._fnc_raw_arguments += tool.function.arguments

        if choice.finish_reason in ("tool_calls", "stop") and self._tool_call_id and self._fnc_name:
            completed.append(
                llm.FunctionToolCall(
                    arguments=self._fnc_raw_arguments or "",
                    name=self._fnc_name or "",
                    call_id=self._tool_call_id or "",
                    extra=self._tool_extra,
                )
            )
            self._tool_call_id = self._fnc_name = self._fnc_raw_arguments = None
            self._tool_extra = None

        # Extract extra from delta (e.g., Google thought signatures on text parts),
        # plus reasoning streamed by OpenAI-compatible endpoints in
        # delta.reasoning_content (DeepSeek, vLLM, etc.) or delta.reasoning (OpenRouter, etc.).
        raw_extra = getattr(delta, "extra_content", None)
        delta_extra: dict[str, Any] | None = (
            dict(raw_extra) if isinstance(raw_extra, dict) else raw_extra
        )
        raw_reasoning = getattr(delta, "reasoning_content", None)
        if not isinstance(raw_reasoning, str) or not raw_reasoning:
            raw_reasoning = getattr(delta, "reasoning", None)
        if isinstance(raw_reasoning, str) and raw_reasoning:
            if isinstance(delta_extra, dict):
                delta_extra.setdefault("reasoning", raw_reasoning)
            else:
                delta_extra = {"reasoning": raw_reasoning}

        if completed:
            return llm.ChatChunk(
                id=id,
                delta=llm.ChoiceDelta(
                    role="assistant",
                    content=delta.content,
                    extra=delta_extra,
                    tool_calls=completed,
                ),
            )

        if not delta.content and not delta_extra:
            return None

        return llm.ChatChunk(
            id=id,
            delta=llm.ChoiceDelta(
                content=delta.content,
                role="assistant",
                extra=delta_extra,
            ),
        )


def llm_from_model_string(model: str) -> llm.LLM | llm.RealtimeModel | llm.DuplexModel:
    """Create the inference model a ``llm=`` string names.

    Gemini Live Duplex model strings resolve to
    :class:`livekit.agents.inference.GeminiLiveDuplexModel`, other duplex model strings to
    :class:`livekit.agents.inference.DuplexModel`, realtime (speech-to-speech) model strings to
    :class:`livekit.agents.inference.RealtimeModel`, every other string to
    :class:`livekit.agents.inference.LLM`.

    Raises:
        ValueError: If the string names a translation model, which holds no conversation;
            run one with :class:`livekit.agents.inference.TranslationModel` instead.
    """
    if is_translation_model(model):
        raise ValueError(f"{model} is a translation model; use inference.TranslationModel")

    if is_google_duplex_model(model):
        # imported lazily: the realtime package imports this module
        from .realtime import GeminiLiveDuplexModel

        return GeminiLiveDuplexModel.from_model_string(model)

    if is_duplex_model(model):
        # imported lazily: the realtime package imports this module
        from .realtime import DuplexModel

        return DuplexModel.from_model_string(model)

    if is_realtime_model(model):
        # imported lazily: the realtime package imports this module
        from .realtime import RealtimeModel

        return RealtimeModel.from_model_string(model)

    return LLM.from_model_string(model)
