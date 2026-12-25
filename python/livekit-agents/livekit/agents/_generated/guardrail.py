# GENERATED FILE -- DO NOT EDIT.
#
# Written by `cargo run -p lk-agents-codegen -- --write` (in `rust/`) from the `#[host(record)]`
# declarations in:
#     rust/crates/lk-agents-abi/src/voice/guardrail.rs
#
# Edit the Rust declaration and re-run `cargo run -p lk-agents-codegen -- --write`. CI regenerates and fails on a
# non-empty diff, so a hand edit here is reverted rather than merged.

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

from .decisions import Decision, DecisionResponse

GuardrailHook: TypeAlias = Literal["user_turn", "agent_sentence", "agent_turn"]


@dataclass
class GuardrailCheck:
    handler: str
    hook: GuardrailHook
    decisions: dict[str, Decision]
    history: bool
    timeout: float
    block_on_error: bool
    eager: bool
    enabled: bool


@dataclass
class GuardrailUpdate:
    decisions: dict[str, Decision] | None
    history: bool | None
    timeout: float | None
    block_on_error: bool | None
    enabled: bool | None


@dataclass
class GuardrailResult:
    hook: GuardrailHook
    response: DecisionResponse
    input_text: str
    speech_id: str | None
    item_id: str | None
