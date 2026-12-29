# GENERATED FILE -- DO NOT EDIT.
#
# Written by `cargo run -p lk-agents-codegen -- --write` (in `rust/`) from the `#[host(record)]`
# declarations in:
#     rust/crates/lk-agents-abi/src/a2a/client.rs
#
# Edit the Rust declaration and re-run `cargo run -p lk-agents-codegen -- --write`. CI regenerates and fails on a
# non-empty diff, so a hand edit here is reverted rather than merged.

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    from a2a.types.a2a_pb2 import TaskState


@dataclass(kw_only=True, slots=True)
class MessageMetadata:
    kind: str | None = None
    channel: str | None = None
    verbatim: str | None = None
    merged_into: str | None = None
    reason: str | None = None
    interrupted: bool | None = None
    interruption_reason: str | None = None
    application: dict[str, object] | None = None


@dataclass(kw_only=True, slots=True)
class TextPart:
    text: str
    metadata: dict[str, object] | None = None


@dataclass(kw_only=True, slots=True)
class DataPart:
    data: object
    metadata: dict[str, object] | None = None


@dataclass(kw_only=True, slots=True)
class FilePart:
    url: str | None = None
    data: bytes | None = None
    filename: str | None = None
    media_type: str | None = None
    metadata: dict[str, object] | None = None


MessagePart: TypeAlias = TextPart | DataPart | FilePart


@dataclass(kw_only=True, slots=True)
class Message:
    parts: list[MessagePart]
    metadata: MessageMetadata | None = None
    message_id: str | None = None
    task_id: str | None = None
    context_id: str | None = None
    role: str = "user"
    channel: str | None = None
    received_at: float | None = None
    raw: object | None = None

    @property
    def text(self) -> str:
        """The text parts, joined by newlines."""
        from .. import _core

        return _core._core_a2a_message_text(self)

    @property
    def data(self) -> dict[str, object] | None:
        """The first object data part, if any."""
        from .. import _core

        return _core._core_a2a_message_data(self)

    @property
    def caller_turns(self) -> list[str] | None:
        """The caller's own recent turns a delegating frontend attached, oldest first."""
        from .. import _core

        return _core._core_a2a_caller_turns(self)


@dataclass(kw_only=True, slots=True)
class Artifact:
    artifact_id: str
    name: str | None = None
    description: str | None = None
    parts: list[MessagePart]
    metadata: dict[str, object]


@dataclass(kw_only=True, slots=True)
class TaskUpdate:
    state: TaskState
    """Upstream protocol state, including authentication interruption and unspecified status."""
    text: str
    progress: bool = False
    """The working message or update explicitly requests progress presentation."""
    task_id: str
    context_id: str
    metadata: dict[str, object]
    artifacts: list[Artifact]


@dataclass(kw_only=True, slots=True)
class AgentCard:
    name: str
    description: str
    extensions: list[str]
    input_schema: dict[str, object]
    structured_input: bool


MessageInput: TypeAlias = str | Message
"""A string is shorthand for a generated message with one text part."""


MessageMetadata.__module__ = "livekit.agents.a2a"
TextPart.__module__ = "livekit.agents.a2a"
DataPart.__module__ = "livekit.agents.a2a"
FilePart.__module__ = "livekit.agents.a2a"
Message.__module__ = "livekit.agents.a2a"
Artifact.__module__ = "livekit.agents.a2a"
TaskUpdate.__module__ = "livekit.agents.a2a"
