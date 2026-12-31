# GENERATED FILE -- DO NOT EDIT.
#
# Written by `cargo run -p lk-agents-codegen -- --write` (in `rust/`) from the `#[host(record)]`
# declarations in:
#     rust/crates/lk-agents-abi/src/a2a/door.rs
#
# Edit the Rust declaration and re-run `cargo run -p lk-agents-codegen -- --write`. CI regenerates and fails on a
# non-empty diff, so a hand edit here is reverted rather than merged.

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .a2a_card import EndpointDescriptor
    from .storage_options import TurnOptions
    from .telemetry import RecordingRequest


@dataclass(kw_only=True, slots=True)
class DoorConfig:
    server_record: RecordingRequest | None = None
    """The server's recording settings, which `record` overrides for this endpoint."""
    record: RecordingRequest | None = None
    partition_key: str
    holder: str
    endpoint: EndpointDescriptor
    options: TurnOptions
