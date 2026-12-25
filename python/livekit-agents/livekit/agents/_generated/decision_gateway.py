# GENERATED FILE -- DO NOT EDIT.
#
# Written by `cargo run -p lk-agents-codegen -- --write` (in `rust/`) from the `#[host(record)]`
# declarations in:
#     rust/crates/lk-agents-abi/src/inference/decisions.rs
#
# Edit the Rust declaration and re-run `cargo run -p lk-agents-codegen -- --write`. CI regenerates and fails on a
# non-empty diff, so a hand edit here is reverted rather than merged.

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

from pydantic import JsonValue

from .decisions import DecisionResponse


@dataclass
class DecisionPost:
    url: str
    headers: list[tuple[str, str]]
    body: dict[str, JsonValue]


@dataclass
class DecisionHttpError:
    message: str
    request_id: str | None
    body: JsonValue


DecisionReply: TypeAlias = DecisionResponse | DecisionHttpError
