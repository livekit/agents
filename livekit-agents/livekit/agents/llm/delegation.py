from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, TypedDict

from livekit import rtc

from ..log import logger
from ..telemetry import trace_types
from ..types import APIConnectOptions
from .chat_context import ChatContext, ChatMessage
from .decisions import DecisionModel, Probability, ProbabilityResult, _format_transcript
from .llm import LLM
from .tool_context import (
    ProviderTool,
    Tool,
    function_tool,
    is_function_tool,
    is_raw_function_tool,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..inference._utils import RegionRestriction
    from ..inference.llm import LLMModels
    from ..metrics import AgentMetrics, LLMMetrics
    from .chat_context import FunctionCall

DEFAULT_DETECTOR_MODEL = "google/gemma-4-31b-it"

# how late a caller turn may start and still count as said over the agent's message: a turn
# starts when its first words are transcribed, which trails the speech itself (not the grace period)
_SPOKEN_OVER_SLACK = 1.0
# the backend's history keeps no overlap, so a turn said over the agent is delegated with this
# note; it quotes nothing the caller said, which would reach the backend as a developer message
_SPOKEN_OVER_NOTE = (
    "The caller's last turn was said while the agent was still speaking, so they may not have "
    "heard all of it."
)

# a verdict that arrives late is worth nothing, so a failure is not retried
_CONN_OPTIONS = APIConnectOptions(max_retry=0)

DEFAULT_PROMPT = (
    "A caller talks to a voice agent that cannot act on its own: only its backend can, through its "
    "tools, listed in the input when known, and the voice agent has to hand the backend each such "
    "request and each answer to the backend's questions. Sometimes it forgets, and answers, "
    "promises or goes quiet instead. True when the caller's last turn asks for something only the "
    "backend can do; or answers a question the agent asked for such work with a yes, a no, a "
    "choice or a detail, a bare 'okay', 'mm-hmm' or 'yep' given as that answer included, even said "
    "while the agent was still speaking; or the agent says it is doing or has done something that "
    "needs the backend; and no tool call has done it yet. False for thanks, small talk and other "
    "turns that answer nothing, a question the conversation already answers, a request the agent "
    "is still collecting details for, work a tool call already did, or a turn after which the "
    "agent asks the caller a new question they have not answered yet."
)


@dataclass
class DelegationCreatedEvent:
    """A delegation started, by the model or by ``delegate()``."""

    id: str
    source: Literal["model", "manual"] = "model"
    """``manual`` when the application started it with ``delegate()``."""


@dataclass
class _DelegatedResponse:
    """One finished response of a delegated model, reported so the framework can trace it."""

    delegation_id: str | None
    provider: str
    model: str
    started_at: float
    ended_at: float
    response_id: str | None = None
    response_model: str | None = None
    metrics: LLMMetrics | None = None
    instructions: str | None = None
    text: str = ""
    function_calls: list[FunctionCall] = field(default_factory=list)
    error: str | None = None
    """Why the response did not complete, when it did not."""
    final: bool = False
    """Whether the delegation produces no more responses after this one."""


@dataclass
class DelegationCheck:
    """A finished user turn the model did not delegate, for a detector to judge."""

    chat_ctx: ChatContext
    """The conversation up to and including the turn, with the agent's reply to it."""
    tools: list[Tool] = field(default_factory=list)
    """What delegated work can do."""
    instructions: str | None = None
    """The agent's instructions, where a delegation policy usually lives."""


class DelegationDetectionOptions(TypedDict, total=False):
    detector: DelegationDetector
    """Defaults to ``DelegationDetector()``; a subclass overriding ``detect`` judges another way."""
    grace_period: float
    """How long the model has to delegate on its own once it is quiet after the turn; 0.5 s."""


DEFAULT_GRACE_PERIOD = 0.5


class DelegationDetector(rtc.EventEmitter[Literal["metrics_collected"]]):
    def __init__(
        self,
        model: LLM | DecisionModel | LLMModels | str = DEFAULT_DETECTOR_MODEL,
        *,
        prompt: str = DEFAULT_PROMPT,
        max_items: int = 20,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
    ) -> None:
        """Judge whether a turn the model did not delegate needed delegated work, reporting the
        model's usage as ``metrics_collected``.

        Args:
            model: An LLM, which answers through a forced tool call; a decision model, which
                delegates at a probability of 0.5 or more; or a LiveKit Inference LLM name.
            prompt: The question asked about each turn.
            max_items: How many of the newest conversation items the model reads.
            region_restrictions: Region whose provider endpoints may serve a model given by name,
                as in ``inference.LLM``. Set it on the model itself when passing an instance.
        """
        super().__init__()
        # a model made from a name is the detector's own, so aclose closes it
        self._owned_model: LLM | None = None
        if isinstance(model, str):
            from ..inference import LLM as InferenceLLM

            model = self._owned_model = InferenceLLM(model, region_restrictions=region_restrictions)
        elif region_restrictions is not None:
            raise ValueError("region_restrictions applies to a model name; set it on the model")
        if isinstance(model, DecisionModel) and "text" not in model.capabilities.input_modalities:
            raise ValueError("delegation detection requires a decision model that takes text input")
        self._model = model
        self._model.on("metrics_collected", self._forward_metrics)
        self._prompt = prompt
        self._max_items = max_items

    @property
    def model(self) -> LLM | DecisionModel:
        return self._model

    async def aclose(self) -> None:
        self._model.off("metrics_collected", self._forward_metrics)
        if self._owned_model is not None:
            await self._owned_model.aclose()

    def _forward_metrics(self, metrics: AgentMetrics) -> None:
        self.emit("metrics_collected", metrics)

    async def detect(self, check: DelegationCheck) -> bool | str:
        """``False`` leaves the turn, ``True`` delegates it, and a string delegates it with that
        string as a note to the delegated work."""
        tools: list[str] = []
        for tool in check.tools:
            if is_function_tool(tool):
                tools.append(f"- {tool.info.name}: {tool.info.description or ''}")
            elif is_raw_function_tool(tool):
                tools.append(f"- {tool.info.name}: {tool.info.raw_schema.get('description', '')}")
            elif isinstance(tool, ProviderTool):
                tools.append(f"- {tool.id}: a tool the provider hosts")
        parts = ["## Backend tools", "\n".join(tools) or "(none)"]
        if check.instructions:
            parts += ["## The voice agent's instructions", check.instructions]
        # the transcript keeps no overlap: a caller turn that started while an agent message was
        # playing reads like an ordinary reply, so it is marked from the messages' playback times
        messages = [m for m in check.chat_ctx.items if isinstance(m, ChatMessage)]
        playing = [
            (m.metrics["started_speaking_at"], m.metrics["stopped_speaking_at"])
            for m in messages
            if m.role == "assistant"
            and "started_speaking_at" in m.metrics
            and "stopped_speaking_at" in m.metrics
        ]
        spoken_over = {
            m.id
            for m in messages
            if m.role == "user"
            and any(
                a <= m.metrics.get("started_speaking_at", m.created_at) <= b + _SPOKEN_OVER_SLACK
                for a, b in playing
            )
        }
        lines = []
        for item in check.chat_ctx.items[-self._max_items :]:
            line = _format_transcript(ChatContext(items=[item]), include_context_events=True)
            if line and item.id in spoken_over:
                line = line.replace("user:", "user (said while the agent was still speaking):", 1)
            if line:
                lines.append(line)
        parts += ["## Conversation", "\n".join(lines)]
        input = "\n\n".join(parts)
        if isinstance(self._model, DecisionModel):
            response = await self._model.evaluate(
                input=input,
                decisions={"delegate": Probability(self._prompt)},
                conn_options=_CONN_OPTIONS,
            )
            result = response.results.get("delegate")
            if not isinstance(result, ProbabilityResult):
                logger.warning(
                    "delegation decision failed",
                    extra={trace_types.ATTR_LK_ERRORS: response.errors},
                )
                return False
            delegate = result.value >= 0.5
        else:

            @function_tool
            async def report(delegate: bool) -> None:
                """Report the verdict.

                Args:
                    delegate: Whether the turn needs the backend now.
                """

            collected = await self._model.chat(
                chat_ctx=ChatContext(
                    items=[
                        ChatMessage(
                            role="system",
                            content=[
                                f"{self._prompt}\nJudge only from the input, then call report."
                            ],
                        ),
                        ChatMessage(role="user", content=[input]),
                    ]
                ),
                tools=[report],
                tool_choice="required",
                conn_options=_CONN_OPTIONS,
            ).collect()
            call = next((c for c in collected.tool_calls if c.name == "report"), None)
            try:
                args = json.loads(call.arguments) if call is not None else None
            except json.JSONDecodeError:
                args = None
            if not isinstance(args, dict):
                logger.warning("delegation detector did not report a verdict")
                return False
            delegate = args.get("delegate") is True

        last = next((m for m in reversed(messages) if m.role == "user"), None)
        if delegate and last is not None and last.id in spoken_over:
            return _SPOKEN_OVER_NOTE
        return delegate


def _resolve_delegation_detection_options(
    config: bool | DelegationDetectionOptions,
) -> DelegationDetectionOptions | None:
    """Return the options with every default filled in, or None when recovery is off."""
    if config is False:
        return None
    config = {} if config is True else config
    return DelegationDetectionOptions(
        detector=config.get("detector") or DelegationDetector(),
        grace_period=config.get("grace_period", DEFAULT_GRACE_PERIOD),
    )
