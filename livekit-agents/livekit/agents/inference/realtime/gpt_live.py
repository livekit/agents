from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypedDict, overload
from urllib.parse import urlencode

import aiohttp
from openai.types.responses import ResponseTextConfigParam
from openai.types.shared_params import Reasoning

from livekit.agents import llm
from livekit.agents._exceptions import APIStatusError
from livekit.agents.inference._utils import (
    HEADER_INFERENCE_PROVIDER,
    RegionRestriction,
    _resolve_provider,
    _resolve_region_restrictions,
    create_access_token,
    create_api_error_from_response,
    get_default_inference_url,
    get_inference_headers,
    resolve_credentials,
)
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils.misc import is_given

from ...llm._realtime import gpt_live_types as types
from ...llm._realtime.gpt_live import (
    DEFAULT_VOICE,
    DecisionEventEnvelope as DecisionEventEnvelope,
    DecisionsOptions as DecisionsOptions,
    DecisionsTrigger as DecisionsTrigger,
    GPTLiveModel as _GPTLiveModel,
    GPTLiveSession as _GPTLiveSession,
)
from ...llm.delegation import DEFAULT_DETECTOR_MODEL
from .._realtime_models import DuplexModels, OpenAIDuplexModels, is_google_duplex_model
from ..llm import LLM as InferenceLLM

# outside the EU, where the default detector model is not reliably served
_REGIONAL_DETECTOR_MODEL = "openai/gpt-6-luna"

# the gateway refuses a session.start it cannot run; reconnecting resends the same one
_FATAL_ERROR_CODES = frozenset(
    {
        "invalid_model",
        "unsupported_server_tool",
        "unsupported_service_tier",
        "invalid_delegated_model",
        "unsupported_delegated_model",
        "invalid_triggers",
        "decisions_not_enabled",
        "decisions_not_available",
    }
)


class OpenAIResponsesOptions(TypedDict, total=False):
    """The backend Responses model GPT-Live delegates work to, under ``delegation="responses"``.

    A key left unset is not sent, and the service's own default applies.
    """

    model: str
    """An OpenAI LLM LiveKit Inference serves; ``gpt-5.6-luna`` when unset."""
    instructions: str
    """Instructions for the backend model, distinct from the voice model's."""
    tool_choice: llm.ToolChoice | None
    parallel_tool_calls: bool
    reasoning: Reasoning
    """Responses reasoning settings, for example ``{"effort": "medium"}``."""
    text: ResponseTextConfigParam
    """Responses text settings, for example ``{"verbosity": "low"}``."""
    max_output_tokens: int
    """Upper bound on the tokens one backend response may generate; at least 16."""


class OpenAIDuplexOptions(TypedDict, total=False):
    speech_eagerness: types.SpeechEagerness
    """How readily the model starts to reply when the caller pauses, as in ``GPTLiveModel``."""
    delegation: Literal["responses", "client", "decisions"]
    """Where delegated work goes, fixed for the life of the session. ``responses`` (the default)
    runs it on a backend model, so ``@function_tool`` works as usual; ``client`` hands it to the
    application as a ``delegation_created`` event; ``decisions`` evaluates questions."""
    responses_options: OpenAIResponsesOptions
    decisions_options: DecisionsOptions
    triggers: list[DecisionsTrigger]
    delegation_recovery: bool | llm.DelegationDetectionOptions
    """Delegate a turn the model should have and did not, as in ``GPTLiveModel``."""
    resend_unheard_results: bool
    """Resend results the caller did not hear, as in ``GPTLiveModel``."""


@dataclass
class _InferenceOptions:
    provider: str | None
    api_key: str
    api_secret: str
    region_restriction: RegionRestriction | None = None


class DuplexModel(_GPTLiveModel):
    """Full-duplex voice model, served through LiveKit Inference."""

    @overload
    def __init__(
        self,
        model: OpenAIDuplexModels,
        *,
        provider: NotGivenOr[str | None] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        api_secret: str | None = None,
        voice: NotGivenOr[str] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[OpenAIDuplexOptions] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        max_session_duration: NotGivenOr[float | None] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        pass

    @overload
    def __init__(
        self,
        model: str,
        *,
        provider: NotGivenOr[str | None] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        api_secret: str | None = None,
        voice: NotGivenOr[str] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        max_session_duration: NotGivenOr[float | None] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        pass

    def __init__(
        self,
        model: DuplexModels | str,
        *,
        provider: NotGivenOr[str | None] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        api_secret: str | None = None,
        voice: NotGivenOr[str] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[OpenAIDuplexOptions | dict[str, Any]] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        max_session_duration: NotGivenOr[float | None] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """
        Args:
            model: Provider-prefixed duplex model, for example ``openai/gpt-live-1``.
            provider: Deprecated. Provider pinning will no longer be supported on
                March 1, 2027. Omit this argument to let LiveKit route requests and
                use fallback providers.
            region_restrictions: Region whose provider endpoints may serve this model, such as
                ``"eu"``. It also covers fallback models. A request that no endpoint there
                can serve fails. See :data:`RegionRestriction`. It also applies to the default
                ``delegation_recovery`` detector; restrict the model of your own ``detector``
                yourself. It cannot be combined with decisions delegation or triggers.
            voice: Output voice, ``marin`` by default for GPT-Live.
            extra_kwargs: Model-specific options; :class:`OpenAIDuplexOptions` for GPT-Live.
                Delegated work runs on the default service tier only.
            http_session: Optional shared HTTP session.
            max_session_duration: Seconds before the connection is recycled.
            conn_options: Retry/backoff and connection settings.
        """
        if "/" not in model:
            raise ValueError("model must be provider-prefixed, for example 'openai/gpt-live-1'")
        if is_google_duplex_model(model):
            raise ValueError(
                f"{model} is a Gemini Live Duplex model; use inference.GeminiLiveDuplexModel"
            )
        options: dict[str, Any] = dict(extra_kwargs) if is_given(extra_kwargs) else {}
        if unknown := options.keys() - OpenAIDuplexOptions.__optional_keys__:
            raise ValueError(f"unsupported extra_kwargs for {model}: {sorted(unknown)}")
        responses_options = options.get("responses_options")
        if responses_options and responses_options.get("service_tier") not in (None, "default"):
            raise ValueError("LiveKit Inference runs GPT-Live delegation on the default tier only")

        region_restriction = _resolve_region_restrictions(region_restrictions)
        recovery = options.get("delegation_recovery", False)
        regional_detector: llm.DelegationDetector | None = None
        if region_restriction is not None:
            # OpenAI does not say where in-session decisions run, so the gateway refuses them
            if options.get("delegation") == "decisions" or options.get("triggers"):
                raise ValueError("region_restrictions does not support decisions or triggers")
            if recovery is not False:
                recovery = {} if recovery is True else dict(recovery)
                if not recovery.get("detector"):
                    in_eu = region_restriction == "eu"
                    detector_llm = InferenceLLM(
                        DEFAULT_DETECTOR_MODEL if in_eu else _REGIONAL_DETECTOR_MODEL,
                        # a verdict is only useful within the turn
                        extra_kwargs={} if in_eu else {"reasoning_effort": "none"},
                        base_url=base_url,
                        api_key=api_key,
                        api_secret=api_secret,
                        region_restrictions=region_restriction,
                    )
                    regional_detector = llm.DelegationDetector(detector_llm)
                    # the detector closes only a model it owns
                    regional_detector._owned_model = detector_llm
                    recovery["detector"] = regional_detector

        resolved_api_key, resolved_api_secret = resolve_credentials(api_key, api_secret)

        super().__init__(
            model=model,
            voice=voice if is_given(voice) else DEFAULT_VOICE,
            speech_eagerness=options.get("speech_eagerness", NOT_GIVEN),
            delegation=options.get("delegation", "responses"),
            responses_options=responses_options if responses_options is not None else NOT_GIVEN,
            decisions_options=options.get("decisions_options", NOT_GIVEN),
            triggers=options.get("triggers", NOT_GIVEN),
            delegation_recovery=recovery,
            resend_unheard_results=options.get("resend_unheard_results", False),
            api_key="livekit-inference",
            base_url=base_url or get_default_inference_url(region_restriction),
            http_session=http_session,
            max_session_duration=max_session_duration,
            conn_options=conn_options,
        )
        if regional_detector is not None:
            self._owned_detector = regional_detector
        self._inference_opts = _InferenceOptions(
            provider=_resolve_provider(provider=provider),
            region_restriction=region_restriction,
            api_key=resolved_api_key,
            api_secret=resolved_api_secret,
        )
        self._provider_label = "LiveKit Inference Duplex"

    @classmethod
    def from_model_string(cls, model: str) -> DuplexModel:
        """Create a DuplexModel instance from a model string"""
        return cls(model)

    @property
    def provider(self) -> str:
        return "livekit"

    def session(self) -> DuplexSession:
        return DuplexSession(self)


class DuplexSession(_GPTLiveSession):
    def __init__(self, duplex_model: DuplexModel) -> None:
        self._inference_model = duplex_model
        super().__init__(duplex_model)

    def _create_ws_response_error(self, error: aiohttp.ClientResponseError) -> APIStatusError:
        """Preserve gateway status, quota details, request ID, and retry policy on refusal."""
        return create_api_error_from_response(error)

    def _create_ws_url_and_headers(self) -> tuple[str, dict[str, str]]:
        opts = self._inference_model._inference_opts
        url, _ = super()._create_ws_url_and_headers()
        url = f"{url}?{urlencode({'model': self._opts.model})}"
        headers = get_inference_headers(region_restriction=opts.region_restriction)
        # signed per connection, so a reconnect never presents an expired token
        headers["Authorization"] = f"Bearer {create_access_token(opts.api_key, opts.api_secret)}"
        if opts.provider:
            headers[HEADER_INFERENCE_PROVIDER] = opts.provider
        return url, headers

    async def _update_tools(self, tools: list[llm.Tool]) -> None:
        hosted = sorted(
            tool.id
            for tool in llm.ToolContext(tools).flatten()
            if isinstance(tool, llm.ProviderTool)
        )
        if hosted:
            # hosted tools bill separately from the delegated tokens the gateway meters
            raise llm.RealtimeError(
                f"LiveKit Inference does not run hosted tools on GPT-Live, so the model can never "
                f"call {hosted}. Use function tools, or the OpenAI plugin's GPTLiveModel directly."
            )
        await super()._update_tools(tools)

    def _is_fatal_error(self, error: types.ErrorBody) -> bool:
        return (error.code or "") in _FATAL_ERROR_CODES or super()._is_fatal_error(error)
