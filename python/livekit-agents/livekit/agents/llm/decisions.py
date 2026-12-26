"""Batched probability estimates, choices, and scores over a conversation snapshot."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Generic, Literal, Never

from typing_extensions import TypeVar

from livekit import rtc

from .. import _core
from .._generated.decision_request import DecisionBatch
from .._generated.decisions import (
    Choice,
    ChoiceResult,
    Decision,
    DecisionCapabilities,
    DecisionKind,
    DecisionResponse,
    DecisionResult,
    Probability,
    ProbabilityResult,
    Score,
    ScoreResult,
)
from .._generated.types import ProviderId
from ..metrics import DecisionMetrics
from ..types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, APIConnectOptions, NotGivenOr
from ..utils import is_given
from .chat_context import ChatContext


def _format_transcript(chat_ctx: ChatContext, *, include_context_events: bool = False) -> str:
    """Convert a conversation into the transcript decision models receive.

    Only user and assistant text is kept, one ``role: text`` line per message, with
    expressive markup removed. Instructions, system and developer messages, and
    non-text content are always left out.

    Args:
        chat_ctx: The conversation to convert.
        include_context_events: Also include tool calls, tool outputs, agent handoffs,
            and interrupted assistant replies.
    """
    return _core.decision_transcript(chat_ctx.items, include_context_events)


# an adapter names its extra events here; a model that names none keeps strict event names
TEvent = TypeVar("TEvent", contravariant=True, default=Never)


class DecisionModel(
    ABC,
    rtc.EventEmitter[Literal["metrics_collected"] | TEvent],
    Generic[TEvent],
):
    """Provider-neutral batched decisions over a text input or conversation, and audio
    for models with ``"audio"`` in ``capabilities.input_modalities``.

    A ChatContext is converted to a ``role: text`` transcript, so every provider receives
    the same text. In ``on_user_turn_completed``, add the new message to the context first.
    """

    def __init__(self, *, capabilities: DecisionCapabilities) -> None:
        super().__init__()
        self._capabilities = capabilities
        self._label = f"{type(self).__module__}.{type(self).__name__}"

    @property
    def label(self) -> str:
        return self._label

    @property
    def capabilities(self) -> DecisionCapabilities:
        return self._capabilities

    @property
    def model(self) -> str:
        return "unknown"

    @property
    def provider(self) -> str:
        return "unknown"

    async def evaluate(
        self,
        *,
        input: NotGivenOr[str | ChatContext] = NOT_GIVEN,
        decisions: Mapping[str, Decision],
        audio: rtc.AudioFrame | Sequence[rtc.AudioFrame] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        extra_headers: NotGivenOr[Mapping[str, str]] = NOT_GIVEN,
    ) -> DecisionResponse:
        """Evaluate a batch of decisions.

        Args:
            input: Text to evaluate, sent as-is, or a conversation converted to a
                transcript of user and assistant text. Required without ``audio``;
                with it, optional text the provider reads alongside the recording.
            decisions: Decisions keyed by name.
            audio: A recording for the model to hear, combined into one frame. Requires
                ``"audio"`` in ``capabilities.input_modalities``, and required when
                ``"text"`` is not.
            conn_options: Retry and per-attempt timeout settings.
            extra_headers: Headers sent with every attempt.

        Each requested name appears in either ``results`` or ``errors``. Request failures
        and malformed responses raise.
        """
        _core.decision_input(self.capabilities, is_given(input), audio is not None)
        frame = None
        if audio is not None:
            # combine_audio_frames returns anything but a list unchanged
            frames = audio if isinstance(audio, rtc.AudioFrame) else list(audio)
            frame = rtc.combine_audio_frames(frames)
        if isinstance(input, ChatContext):
            text = _format_transcript(input)
        else:
            text = input if is_given(input) else ""
        headers = dict(extra_headers) if is_given(extra_headers) else {}
        if not decisions:
            return DecisionResponse(results={}, model=self.model, provider=self.provider)

        request = _core.DecisionRequest(
            DecisionBatch(text, dict(decisions), frame, headers), self.capabilities.decision_kinds
        )
        return await request.evaluate(self, conn_options)

    def _core_capabilities(self) -> DecisionCapabilities:
        return self.capabilities

    def _core_id(self) -> ProviderId:
        return {"label": self.label, "model": self.model, "provider": self.provider}

    async def _core_metrics(self, metrics: DecisionMetrics) -> None:
        self.emit("metrics_collected", metrics)

    def _core_label(self) -> str:
        return f"{self.label} ({self.model})"

    async def _core_attempt(
        self, batch: DecisionBatch, conn_options: APIConnectOptions
    ) -> DecisionResponse:
        # Text-only plugins can omit the audio parameter.
        if batch.audio is None:
            return await self._evaluate_impl(
                input=batch.input,
                decisions=batch.decisions,
                conn_options=conn_options,
                extra_headers=batch.extra_headers,
            )
        return await self._evaluate_impl(
            input=batch.input,
            decisions=batch.decisions,
            conn_options=conn_options,
            extra_headers=batch.extra_headers,
            audio=batch.audio,
        )

    @abstractmethod
    async def _evaluate_impl(
        self,
        *,
        input: str,
        decisions: Mapping[str, Decision],
        conn_options: APIConnectOptions,
        extra_headers: Mapping[str, str],
        audio: rtc.AudioFrame | None = None,
    ) -> DecisionResponse:
        """Evaluate decisions over ``input``, and over ``audio`` when given.

        ``evaluate`` checks ``capabilities.input_modalities`` first, so ``audio`` is
        ``None`` unless the model takes ``"audio"``, and is never ``None`` when the model
        takes only ``"audio"``.
        """

    async def aclose(self) -> None:
        """Release resources owned by this model, if any."""


__all__ = [
    "Choice",
    "ChoiceResult",
    "Decision",
    "DecisionCapabilities",
    "DecisionKind",
    "DecisionModel",
    "DecisionResponse",
    "DecisionResult",
    "Probability",
    "ProbabilityResult",
    "Score",
    "ScoreResult",
]
