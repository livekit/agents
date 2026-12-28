# GENERATED FILE -- DO NOT EDIT.
#
# Written by `cargo run -p lk-agents-codegen -- --write` (in `rust/`) from the `#[host(record)]`
# declarations in:
#     rust/crates/lk-agents-abi/src/a2a/remote.rs
#
# Edit the Rust declaration and re-run `cargo run -p lk-agents-codegen -- --write`. CI regenerates and fails on a
# non-empty diff, so a hand edit here is reverted rather than merged.

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    from .session_input import InputRequestRef
    from .tool_report import ToolOutcome


@dataclass(kw_only=True, slots=True)
class DelegationPartition:
    """The storage partition whose caller remains active during a delegation."""

    storage_location: str
    storage_project: str
    thread_id: str
    partition_key: str


@dataclass(kw_only=True, slots=True)
class DelegationInput:
    """Internal handoff to a live delegate. Local interactions receive text in `request`;
    remote task messages can carry business input without claiming a response reservation.
    """

    arguments: object
    structured: bool
    input_request: InputRequestRef | None


@dataclass(kw_only=True, slots=True)
class RemoteEventPending:
    pass


@dataclass(kw_only=True, slots=True)
class RemoteEventProgress:
    text: str


@dataclass(kw_only=True, slots=True)
class RemoteEventExact:
    text: str


@dataclass(kw_only=True, slots=True)
class RemoteEventInputRequired:
    input_request: InputRequestRef | None
    """Native occurrence observed by this operation, never reconstructed from model history."""
    question: str
    verbatim: str | None
    verbatim_full: bool
    approval: bool
    outcome: ToolOutcome


@dataclass(kw_only=True, slots=True)
class RemoteEventOutcome:
    outcome: ToolOutcome


@dataclass(kw_only=True, slots=True)
class RemoteEventFollow:
    task_id: str
    thread_id: str


RemoteEvent: TypeAlias = (
    RemoteEventPending
    | RemoteEventProgress
    | RemoteEventExact
    | RemoteEventInputRequired
    | RemoteEventOutcome
    | RemoteEventFollow
)
