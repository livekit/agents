from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import timedelta
from typing import TYPE_CHECKING, Any, TypedDict

from .. import _core, llm
from .._generated.realtime_options import InferenceGateway
from ..llm import gpt_live, gpt_live_types
from ..llm.duplex import WebSocketTarget
from ..llm.gpt_live import (
    DecisionEventEnvelope,
    DecisionsOptions,
    DecisionsTrigger,
    ResponsesDelegationOptions as OpenAIResponsesOptions,
)
from ..llm.openai_protocol import (
    AudioTranscription,
    NoiseReduction,
    OpenAIRealtimeModel,
    Reasoning,
    Tracing,
    Truncation,
    TurnDetection,
    Voice,
)
from ..llm.tool_context import ToolChoice
from ..types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, APIConnectOptions, ErrorKind, NotGivenOr
from ..utils import is_given
from . import InferenceClass, get_default_inference_url, resolve_credentials
from .decision_model import RegionRestriction, _resolve_region_restrictions

if TYPE_CHECKING:
    from .._generated.realtime_wire import Modalities

__all__ = [
    "RealtimeModel",
    "DecisionEventEnvelope",
    "DecisionsOptions",
    "DecisionsTrigger",
    "DuplexModel",
    "DuplexSession",
    "OpenAIDuplexOptions",
    "OpenAIResponsesOptions",
]


class RealtimeModel(OpenAIRealtimeModel):
    """OpenAI-compatible realtime model authenticated through LiveKit Inference."""

    _dialect = "inference"
    _provider_label = "livekit.agents.inference.realtime.RealtimeModel"

    def __init__(
        self,
        model: str,
        *,
        provider: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        api_secret: str | None = None,
        inference_class: InferenceClass | None = None,
        voice: Voice | None = None,
        modalities: list[Modalities] | None = None,
        input_audio_transcription: NotGivenOr[AudioTranscription | None] = NOT_GIVEN,
        input_audio_noise_reduction: NotGivenOr[NoiseReduction | None] = NOT_GIVEN,
        turn_detection: NotGivenOr[TurnDetection | None] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice | None] = NOT_GIVEN,
        speed: NotGivenOr[float] = NOT_GIVEN,
        tracing: NotGivenOr[Tracing | None] = NOT_GIVEN,
        truncation: NotGivenOr[Truncation | None] = NOT_GIVEN,
        reasoning: NotGivenOr[Reasoning | None] = NOT_GIVEN,
        max_response_output_tokens: NotGivenOr[int | None] = NOT_GIVEN,
        max_session_duration: NotGivenOr[timedelta | None] = NOT_GIVEN,
        conn_options: APIConnectOptions | None = None,
    ) -> None:
        if "/" not in model:
            raise ValueError("model must be provider-prefixed, for example 'openai/gpt-realtime'")
        api_key, api_secret = resolve_credentials(api_key, api_secret)
        self._gateway = InferenceGateway(
            api_secret=api_secret, provider=provider, inference_class=inference_class
        )
        super().__init__(
            model=model,
            voice=voice,
            modalities=modalities,
            tool_choice=tool_choice,
            base_url=base_url or get_default_inference_url(),
            input_audio_transcription=input_audio_transcription,
            input_audio_noise_reduction=input_audio_noise_reduction,
            turn_detection=turn_detection,
            speed=speed,
            tracing=tracing,
            truncation=truncation,
            reasoning=reasoning,
            max_response_output_tokens=max_response_output_tokens,
            api_key=api_key,
            max_session_duration=max_session_duration,
            conn_options=conn_options,
        )

    @classmethod
    def from_model_string(cls, model: str) -> RealtimeModel:
        """A RealtimeModel from ``"provider/model"``."""
        return cls(model)

    @property
    def provider(self) -> str:
        return "livekit"


class OpenAIDuplexOptions(TypedDict, total=False):
    speech_eagerness: gpt_live_types.SpeechEagerness
    delegation: gpt_live_types.DelegationTarget
    responses_options: OpenAIResponsesOptions
    decisions_options: DecisionsOptions
    triggers: list[DecisionsTrigger]


class DuplexModel(gpt_live.GPTLiveModel):
    """GPT-Live over LiveKit Inference.

    Pass ``triggers`` in ``extra_kwargs`` to evaluate questions as the transcript
    changes. Each trigger uses the provider's question format. This one runs on
    each input transcript delta::

        from livekit.agents import inference
        from livekit.agents.inference.realtime import DecisionsTrigger

        trigger: DecisionsTrigger = {
            "type": "decisions",
            "event_type": "session.input_transcript.delta",
            "decisions": {
                "model": "openai/gpt-6-luna-decisions",
                "questions": [{
                    "name": "intent",
                    "type": "choice",
                    "instructions": "What does the caller need?",
                    "choices": [{"value": "booking"}, {"value": "other"}],
                }],
            },
        }
        model = inference.DuplexModel("openai/gpt-live-1", extra_kwargs={"triggers": [trigger]})

    In ``@agent.on_enter``, subscribe to ``decision_event`` on ``agent.duplex_session``.
    The handler receives a ``DecisionEventEnvelope`` for each event. When
    ``envelope.event["type"] == "decision.completed"``, read the answers from
    ``envelope.event["decision"]["answers"]``.

    For manual evaluation, set ``delegation="decisions"`` and ``decisions_options``
    in ``extra_kwargs``, then call ``create_decision()`` on the duplex session.
    Both modes deliver results through the same event.
    """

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
        extra_kwargs: NotGivenOr[OpenAIDuplexOptions | dict[str, Any]] = NOT_GIVEN,
        max_session_duration: NotGivenOr[float | None] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        if "/" not in model:
            raise ValueError("model must be provider-prefixed, for example 'openai/gpt-live-1'")
        options: dict[str, Any] = dict(extra_kwargs) if is_given(extra_kwargs) else {}
        if unknown := options.keys() - OpenAIDuplexOptions.__optional_keys__:
            raise ValueError(f"unsupported extra_kwargs for {model}: {sorted(unknown)}")
        responses = options.get("responses_options")
        if responses and responses.get("service_tier") not in (None, "default"):
            raise ValueError("LiveKit Inference runs GPT-Live delegation on the default tier only")
        region = _resolve_region_restrictions(
            region_restrictions,
            duplex_decisions=options.get("delegation") == "decisions"
            or bool(options.get("triggers")),
        )
        self._key, self._secret = resolve_credentials(api_key, api_secret)
        self._region = region
        self._pin = provider if is_given(provider) else None
        super().__init__(
            model=model,
            api_key="livekit-inference",
            base_url=base_url or _core.decision_gateway_url(region),
            voice=voice if is_given(voice) else gpt_live.DEFAULT_VOICE,
            conn_options=conn_options,
            max_session_duration=max_session_duration,
            **options,
        )

    @classmethod
    def from_model_string(cls, model: str) -> DuplexModel:
        return cls(model)

    @property
    def provider(self) -> str:
        return "livekit"

    def session(self) -> DuplexSession:
        return DuplexSession(self)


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


class DuplexSession(gpt_live.GPTVoiceSession):
    _error_kinds: dict[str, ErrorKind] = {
        **gpt_live.GPTVoiceSession._error_kinds,
        **dict.fromkeys(_FATAL_ERROR_CODES, "invalid_request"),
    }

    def __init__(self, duplex_model: DuplexModel) -> None:
        self._gateway = duplex_model
        opts = duplex_model._opts
        super().__init__(duplex_model, options=replace(opts, responses=opts.responses.copy()))

    def _connection_target(self) -> WebSocketTarget:
        # A reconnect must sign a new bearer, never reuse the previous connection's token.
        model = self._gateway
        headers = dict(_core.decision_gateway_headers(model._key, model._secret, model._region))
        if model._pin:
            headers["X-LiveKit-Inference-Provider"] = model._pin
        return WebSocketTarget(
            gpt_live._live_sessions_url(self._opts.base_url, is_azure=False),
            params={"model": self._opts.model},
            headers=headers,
            request_id_header="X-LiveKit-Request-Id",
        )

    async def _update_tools(self, tools: list[llm.Tool]) -> None:
        hosted = sorted(
            t.id for t in llm.ToolContext(tools).flatten() if isinstance(t, llm.ProviderTool)
        )
        if hosted:
            raise llm.RealtimeError(
                f"LiveKit Inference does not run hosted tools on GPT-Live: {hosted}"
            )
        await super()._update_tools(tools)
