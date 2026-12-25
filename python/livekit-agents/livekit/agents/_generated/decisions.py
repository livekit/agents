# GENERATED FILE -- DO NOT EDIT.
#
# Written by `cargo run -p lk-agents-codegen -- --write` (in `rust/`) from the `#[host(record)]`
# declarations in:
#     rust/crates/lk-agents-abi/src/llm/decisions.rs
#
# Edit the Rust declaration and re-run `cargo run -p lk-agents-codegen -- --write`. CI regenerates and fails on a
# non-empty diff, so a hand edit here is reverted rather than merged.

from __future__ import annotations

import builtins
from dataclasses import dataclass, field
from inspect import get_annotations
from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, Field, JsonValue

DecisionKind: TypeAlias = Literal["probability", "choice", "score"]


@dataclass(frozen=True)
class Probability:
    """Estimate the probability that the prompt is true."""

    prompt: str


@dataclass(frozen=True)
class Choice:
    """Select one named option. Descriptions explain when each option applies."""

    prompt: str
    options: dict[str, str]


@dataclass(frozen=True)
class Score:
    """Estimate the expected index on an ordered scale, starting at zero."""

    prompt: str
    levels: list[str]


Decision: TypeAlias = Probability | Choice | Score


class ProbabilityResult(BaseModel):
    kind: Literal["probability"] = "probability"
    value: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    provider_data: dict[str, JsonValue] = Field(default_factory=dict)


class ChoiceResult(BaseModel):
    kind: Literal["choice"] = "choice"
    value: str
    probabilities: dict[str, Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]] | None = None
    provider_data: dict[str, JsonValue] = Field(default_factory=dict)


class ScoreResult(BaseModel):
    kind: Literal["score"] = "score"
    value: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    probabilities: dict[int, Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]]
    levels: list[str]
    provider_data: dict[str, JsonValue] = Field(default_factory=dict)


DecisionResult: TypeAlias = Annotated[
    ProbabilityResult | ChoiceResult | ScoreResult,
    Field(discriminator="kind"),
]


class DecisionResponse(BaseModel):
    results: dict[str, DecisionResult]
    errors: dict[str, str] = Field(default_factory=dict)
    """Failed decisions are absent from results."""
    model: str = ""
    provider: str = ""
    request_id: str = ""
    input_tokens: Annotated[int, Field(ge=0)] | None = None
    output_tokens: Annotated[int, Field(ge=0)] | None = None


@dataclass(frozen=True)
class DecisionCapabilities:
    decision_kinds: list[DecisionKind]
    input_modalities: list[Literal['text', 'audio']] = field(default_factory=lambda: builtins.list(['text']))


Probability.__annotations__ = get_annotations(Probability, eval_str=True)
Probability.__module__ = "livekit.agents.llm"
Choice.__annotations__ = get_annotations(Choice, eval_str=True)
Choice.__module__ = "livekit.agents.llm"
Score.__annotations__ = get_annotations(Score, eval_str=True)
Score.__module__ = "livekit.agents.llm"
ProbabilityResult.__module__ = "livekit.agents.llm"
ChoiceResult.__module__ = "livekit.agents.llm"
ScoreResult.__module__ = "livekit.agents.llm"
DecisionResponse.__module__ = "livekit.agents.llm"
DecisionCapabilities.__annotations__ = get_annotations(DecisionCapabilities, eval_str=True)
DecisionCapabilities.__module__ = "livekit.agents.llm"
