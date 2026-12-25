from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, cast

from livekit import rtc
from livekit.agents import http

from .. import _core
from .._bindings import create_api_error_from_http
from .._generated.decision_gateway import DecisionHttpError
from .._generated.decision_request import DecisionBatch
from ..llm.decisions import (
    Decision,
    DecisionCapabilities,
    DecisionModel as BaseDecisionModel,
    DecisionResponse,
)
from ..types import NOT_GIVEN, APIConnectOptions, NotGivenOr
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


class DecisionModel(BaseDecisionModel):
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
        http_session: http.HttpSession | None = None,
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
            http_session: Optional caller-owned session. Otherwise uses the job's
                HTTP session. Outside a job, use ``async with http.open()``.
        """
        super().__init__(
            capabilities=DecisionCapabilities(decision_kinds=["probability", "choice", "score"])
        )
        alternatives = [fallback] if isinstance(fallback, str) else fallback
        self._gateway = _core.DecisionGateway(
            model if is_given(model) else None,
            alternatives if is_given(alternatives) else None,
            _resolve_region_restrictions(region_restrictions),
            base_url if is_given(base_url) else None,
            api_key if is_given(api_key) else None,
            api_secret if is_given(api_secret) else None,
        )
        self._session = http_session

    @property
    def model(self) -> str:
        return self._gateway.model

    @property
    def provider(self) -> str:
        return "livekit"

    async def _evaluate_impl(
        self,
        *,
        input: str,
        decisions: Mapping[str, Decision],
        conn_options: APIConnectOptions,
        extra_headers: Mapping[str, str],
        audio: rtc.AudioFrame | None = None,
    ) -> DecisionResponse:
        post = self._gateway.request(
            DecisionBatch(input, dict(decisions), audio, dict(extra_headers))
        )
        session = self._session or http.http_session()
        async with session.post(
            post.url, headers=dict(post.headers), json=post.body, conn_options=conn_options
        ) as response:
            reply = self._gateway.reply(
                response.status, list(response.headers.items()), await response.text()
            )
            if isinstance(reply, DecisionHttpError):
                raise create_api_error_from_http(
                    reply.message,
                    status=response.status,
                    request_id=reply.request_id,
                    body=reply.body,
                )
            return reply
