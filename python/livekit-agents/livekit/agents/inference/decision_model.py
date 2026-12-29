from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, cast

from .. import _core
from ..llm.decisions import DecisionModel as BaseDecisionModel
from ..metrics import DecisionMetrics
from ..types import NOT_GIVEN, NotGivenOr
from ..utils import is_given

RegionRestriction = Literal["us", "eu", "india"]


def _resolve_region_restrictions(
    region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None,
    *,
    duplex_decisions: bool = False,
) -> RegionRestriction | None:
    if isinstance(region_restrictions, str):
        region_restrictions = [region_restrictions]
    regions = list(region_restrictions) if region_restrictions is not None else None
    return cast("RegionRestriction | None", _core.decision_region(regions, duplex_decisions))


DecisionModels = Literal[
    "openai/gpt-6-luna-decisions",
    "openai-us/gpt-6-luna-decisions",
    "openai-eu/gpt-6-luna-decisions",
    "google/gemini-decision-2",
    "microsoft/decision-1",
    "microsoft-eu/decision-1",
]


class DecisionModel(_core.DecisionGateway, BaseDecisionModel):
    """Decision models served through LiveKit Inference (``POST /v1/decisions``).

    Unlike the BYOK plugins, this calls the inference gateway with LiveKit
    credentials; the gateway calls the provider with LiveKit's key. Every provider
    speaks the same body, so ``model`` is the only thing that changes between them.

    Example::

        model = inference.DecisionModel("openai/gpt-6-luna-decisions")
        response = await model.evaluate(
            input=chat_ctx,
            decisions={"handoff": llm.Probability("The caller requests a human.")},
        )

    Credentials resolve from the arguments, then ``LIVEKIT_INFERENCE_API_KEY`` /
    ``LIVEKIT_INFERENCE_API_SECRET``, then ``LIVEKIT_API_KEY`` / ``LIVEKIT_API_SECRET``.
    A project the endpoint is not enabled for gets a non-retryable 403.
    """

    def __init__(
        self,
        model: NotGivenOr[DecisionModels | str] = NOT_GIVEN,
        *,
        fallback: NotGivenOr[list[DecisionModels | str] | DecisionModels | str] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """
        Args:
            model: Gateway model id, ``"<provider>/<model>"``. Defaults to
                ``"openai/gpt-6-luna-decisions"``, or with ``region_restrictions`` to
                ``"openai-us/gpt-6-luna-decisions"`` for ``"us"`` and
                ``"openai-eu/gpt-6-luna-decisions"`` for ``"eu"``. Other regions have no default.
            fallback: Gateway model ids to try in order when ``model`` fails. The gateway
                does this inside the same request. Leave it unset to use the gateway's
                default for ``model``; an empty list turns that default off. To fall back
                to a model outside the gateway, use ``llm.DecisionModelFallbackAdapter``.
            region_restrictions: Region whose provider endpoints may serve this model, such as
                ``"eu"``. It also covers fallback models. A request that no endpoint there
                can serve fails. See :data:`RegionRestriction`. A ``model`` you name must have a
                provider in that region, such as ``"microsoft-eu/decision-1"`` for ``"eu"``.
            base_url: Inference gateway base URL. Defaults to the environment's
                gateway (see ``get_default_inference_url``).
            api_key: Gateway API key (see the class docstring for resolution).
            api_secret: Gateway API secret (see the class docstring).
        """
        alternatives = [fallback] if isinstance(fallback, str) else fallback
        _core.DecisionGateway.__init__(
            self,
            model if is_given(model) else None,
            alternatives if is_given(alternatives) else None,
            _resolve_region_restrictions(region_restrictions),
            base_url if is_given(base_url) else None,
            api_key if is_given(api_key) else None,
            api_secret if is_given(api_secret) else None,
        )
        BaseDecisionModel.__init__(self, capabilities=self._core_gateway_capabilities)

    @property
    def provider(self) -> str:
        return "livekit"

    def _core_gateway_metrics(self, metrics: DecisionMetrics) -> None:
        self.emit("metrics_collected", metrics)

    # The request resolves this model to its Rust provider, which implements the attempt.
    _evaluate_impl = BaseDecisionModel.evaluate
