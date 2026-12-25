from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from livekit import rtc

from .. import _core
from .._generated.decision_request import DecisionBatch
from .._generated.llm_fallback import AvailabilityChanged
from ..log import logger
from ..types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, APIConnectOptions, NotGivenOr
from ..utils import is_given
from .chat_context import ChatContext
from .decisions import (
    Decision,
    DecisionModel,
    DecisionResponse,
    _format_transcript,
)


@dataclass
class DecisionAvailabilityChangedEvent:
    model: DecisionModel
    available: bool


class DecisionModelFallbackAdapter(
    _core.FallbackDecision, DecisionModel[Literal["decision_availability_changed"]]
):
    """Sends a batch of decisions to the next decision model when the current one fails.

    Models are tried in the given order. A model whose request fails is skipped by later
    requests until a background copy of a request succeeds on it. If every model is marked
    unavailable, all of them are tried again.

    Only a failed request moves on to the next model. A response that answers some decisions
    and reports others in ``errors`` is returned as it is.

    Probabilities and scores are not calibrated across models, so a threshold tuned for one
    model can behave differently on another. ``DecisionResponse.model`` and
    ``DecisionResponse.provider`` name the model that answered.

    Example::

        model = llm.DecisionModelFallbackAdapter(
            [
                inference.DecisionModel("openai/gpt-6-luna-decisions"),
                microsoft_ai.DecisionModel(),
            ]
        )
        response = await model.evaluate(
            input=chat_ctx,
            decisions={"handoff": llm.Probability("The caller requests a human.")},
        )
    """

    def __init__(
        self,
        models: list[DecisionModel],
        *,
        attempt_timeout: float = 1.0,
        max_retry_per_model: int = 0,
        retry_interval: float = 0.5,
    ) -> None:
        """
        Args:
            models: Decision models in priority order.
            attempt_timeout: Timeout for each request to a model, in seconds. It applies to
                every model and replaces a model's own default. Set it from the latency of
                the slowest model: a healthy model that answers later than this is marked
                unavailable. Keep it below any deadline the caller sets on ``evaluate``: a
                model is only marked unavailable when its request fails, not when the caller
                cancels first.
            max_retry_per_model: Retries on the same model before moving on. Defaults to 0,
                which moves on after the first failure.
            retry_interval: Seconds between retries on the same model.

        Raises:
            ValueError: If no model is given, a model does not take text input, or the
                models share no decision kind.
        """
        self._models = list(models)
        _core.FallbackDecision.__init__(
            self, self._models, attempt_timeout, max_retry_per_model, retry_interval
        )
        DecisionModel.__init__(self, capabilities=self._core_chain_capabilities)
        for model in self._models:
            model.on("metrics_collected", self._on_metrics_collected)

    def _core_availability_changed(self, ev: AvailabilityChanged) -> None:
        self.emit(
            "decision_availability_changed",
            DecisionAvailabilityChangedEvent(self._models[ev.index], ev.available),
        )

    def _core_all_unavailable(self) -> None:
        logger.error("all decision models are unavailable, retrying")

    def _core_failed(self, error: BaseException, recoverable: bool) -> None:
        pass

    def _next_instance(self) -> DecisionModel:
        return self._models[self._core_active_index]

    @property
    def model(self) -> str:
        """The model expected to answer the next request."""
        return self._next_instance().model

    @property
    def provider(self) -> str:
        """The provider expected to answer the next request."""
        return self._next_instance().provider

    async def evaluate(
        self,
        *,
        input: NotGivenOr[str | ChatContext] = NOT_GIVEN,
        decisions: Mapping[str, Decision],
        audio: rtc.AudioFrame | Sequence[rtc.AudioFrame] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        extra_headers: NotGivenOr[Mapping[str, str]] = NOT_GIVEN,
    ) -> DecisionResponse:
        """Evaluate a batch of decisions on the first model that answers.

        Args:
            input: Text to evaluate, sent as-is, or a conversation converted to a
                transcript of user and assistant text.
            decisions: Decisions keyed by name.
            audio: Not supported; the adapter only takes text input.
            conn_options: The adapter's ``attempt_timeout``, ``max_retry_per_model`` and
                ``retry_interval`` replace the phase timeouts and retry settings.
                The total timeout still limits the request across all models.
            extra_headers: Headers sent with every attempt on every model, and with a
                failed model's recovery check.

        Raises:
            APIConnectionError: If every model fails.
        """
        _core.decision_input(self.capabilities, is_given(input), audio is not None)
        assert isinstance(input, (str, ChatContext))
        if not decisions:
            # no request is made, so this must not count as a model answering
            return DecisionResponse(results={}, model=self.model, provider=self.provider)

        # every model, and a later recovery check, reads the conversation as it is now
        text = input if isinstance(input, str) else _format_transcript(input)
        return await self._evaluate_impl(
            input=text,
            decisions=decisions,
            conn_options=conn_options,
            extra_headers=dict(extra_headers) if is_given(extra_headers) else {},
        )

    async def _evaluate_impl(
        self,
        *,
        input: str,
        decisions: Mapping[str, Decision],
        conn_options: APIConnectOptions,
        extra_headers: Mapping[str, str],
        audio: rtc.AudioFrame | None = None,
    ) -> DecisionResponse:
        batch = DecisionBatch(input, dict(decisions), None, dict(extra_headers))
        _core.DecisionRequest(batch, self.capabilities.decision_kinds)
        return await self._core_native_evaluate(batch, conn_options)

    async def aclose(self) -> None:
        """Cancel active batches and recovery checks. The caller owns the models."""
        await _core.FallbackDecision.aclose(self)
        for model in self._models:
            model.off("metrics_collected", self._on_metrics_collected)

    def _on_metrics_collected(self, *args: Any, **kwargs: Any) -> None:
        self.emit("metrics_collected", *args, **kwargs)
