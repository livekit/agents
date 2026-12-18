# GENERATED FILE -- DO NOT EDIT.
#
# Written by `cargo run -p lk-agents-codegen -- --write` (in `rust/`) from the
# `#[host(class)]` declarations of `lk-agents-abi`. `_core.pyi` re-exports it.

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, Self

from opentelemetry.trace import SpanKind as HostSpanKind, StatusCode as HostStatusCode
from opentelemetry.util.types import AttributeValue

from livekit.agents._core import SpanKind, StatusCode
from livekit.protocol.agent import Job

from .cli import LogRecord
from .telemetry import (
    EndedSpan,
    EvaluationRecord,
    Outcome,
    ProcessFields,
    ReportJob,
    ReportTag,
    SessionReport,
    SpanContext,
)

class _core_Attribution:
    """Immutable attribution for host callbacks. The active native job controls routing."""
    def __new__(cls) -> Self: ...
    def record_log(self, record: LogRecord, span: SpanContext | None) -> None:
        """Forward a log emitted inside a native callback to its active recording."""
    def for_job(self, job: Job, sdk_version: str) -> _core_Attribution: ...
    def with_thread(self, thread: str | None) -> _core_Attribution: ...
    def with_job_from(self, parent: _core_Attribution) -> _core_Attribution: ...
    def same_job(self, parent: _core_Attribution) -> bool:
        """Compare dispatches by ownership, even when a job ID is reused."""
    @property
    def report_job(self) -> ReportJob | None: ...
    @property
    def thread(self) -> str | None: ...
    @property
    def log_fields(self) -> dict[str, str]: ...
    def for_call(self) -> _core_Attribution: ...
    def for_text_run(self) -> _core_Attribution: ...
    def for_request(self, channel: str | None) -> _core_Attribution: ...
    @property
    def channel(self) -> str | None: ...

class TelemetrySpan:
    """A span started through the host's OpenTelemetry API (an application span, or a framework span
    around host-only code). Ended once; recorded by the process's exporter.
    """
    def __new__(
        cls,
        name: str,
        scope: str,
        *,
        parent: SpanContext | None = None,
        kind: SpanKind | HostSpanKind | None = None,
        start_time: int | None = None,
        ids: SpanContext | None = None,
        attribution: _core_Attribution | None = None,
    ) -> Self:
        """A missing parent starts a trace. The SDK bridge supplies IDs for an existing span."""
    @property
    def context(self) -> SpanContext: ...
    def is_recording(self) -> bool:
        """Whether the span has not ended."""
    def set_attribute(self, key: str, value: AttributeValue) -> None:
        """`None` removes nothing and is ignored."""
    def set_attributes(self, attributes: Mapping[str, AttributeValue]) -> None:
        """Each attribute, as `set_attribute` sets it."""
    def add_event(
        self,
        name: str,
        attributes: Mapping[str, AttributeValue] | None = None,
        timestamp: int | None = None,
    ) -> None: ...
    def set_status(self, code: StatusCode | HostStatusCode, description: str | None = None) -> None:
        """`description` is kept only with `Error`; `Ok` is final."""
    def update_name(self, name: str) -> None: ...
    def end(self, end_time: int | None = None) -> None:
        """Ends the span; later calls do nothing."""

def _core_conversation_keys() -> list[str]: ...

def _core_genai_content(key: str) -> bool:
    """Whether a GenAI attribute carries content in a hosted log."""

def _core_process_fields(sdk_version: str) -> ProcessFields: ...

def _core_telemetry_install(
    sdk_version: str,
    *,
    cloud_agent_id: str | None = None,
    deployment_id: str | None = None,
    python_version: str | None = None,
) -> None:
    """Starts the process's exporter, stamping `sdk_version`, with the application endpoint from
    the `OTEL_EXPORTER_OTLP_*` environment, and the process's product statistics unless they
    are opted out of. Later calls do nothing.
    """

def configure(
    *,
    endpoint: str | None = None,
    headers: Mapping[str, str] | None = None,
    metadata: Mapping[str, object] | None = None,
    allow_pii: bool | None = None,
) -> None:
    """Send the process's spans and metrics to an OTLP/HTTP protobuf endpoint; arguments override
    the `OTEL_EXPORTER_OTLP_*` environment.
    """

def _core_telemetry_export(
    span: EndedSpan,
    *,
    attribution: _core_Attribution | None = None,
) -> None:
    """Records a span the application's OpenTelemetry SDK ended (the bridge of an SDK provider),
    using the context captured when the span started.
    """

def set_capture_content(enabled: bool) -> None:
    """Whether model request and response messages and judge explanations are recorded."""

async def _core_telemetry_shutdown() -> None:
    """The process-exit flush: every destination's queue, bounded."""

class _core_LoopWatch:
    """One asyncio loop's stall watch: the loop's
    own timer beats it every 20 ms; the process's detector records a beat 100 ms old as a stall,
    with the loop thread's stack where it can be read. Beats take no lock.
    """
    def __new__(
        cls,
        os_thread: int,
        *,
        parent: SpanContext | None = None,
        job: _core_Attribution | None = None,
        whole_process: bool = False,
    ) -> Self:
        """Watches the loop running on OS thread `os_thread` (`threading.get_native_id()`); its
        stalls go under `parent` and count on `job`'s sessions. `whole_process`: the process runs
        this job alone (the process executor), so its other running Python threads join the job's
        profile; otherwise the profile holds the loop thread alone.
        """
    def beat(self) -> None:
        """The loop ran."""
    def close(self) -> None:
        """The loop is done; a stall in progress is recorded."""

def session_report_json(report: SessionReport) -> str:
    """The console's ``session_report.json``: the report's identity, events, options, timestamp,
    audio recording, chat history (with timestamps) and usage (without absent fields), as
    Python's ``json.dumps`` writes it.
    """

class Tagger:
    """Tag sessions with metadata for observability.

    The Tagger allows adding string tags (key:value format) with optional
    structured metadata to sessions. Tags and metadata are uploaded to
    LiveKit Cloud at session end.

    Example:
    ```python
    # Mark session as successful
    ctx.tagger.success(reason="Task completed successfully")

    # Mark session as failed
    ctx.tagger.fail(reason="User hung up before completing booking")

    # Add custom tags
    ctx.tagger.add("voicemail:true")
    ctx.tagger.add("language:es")

    # Add tags with structured metadata
    ctx.tagger.add(
        "appointment:booked",
        metadata={"slot_id": "abc123", "calendar": "cal.com"},
    )

    # Remove a tag
    ctx.tagger.remove("voicemail:true")
    ```
    """
    def __new__(cls) -> Self: ...
    def success(self, reason: str | None = None) -> None:
        """Mark the session as successful; ``reason`` is kept apart from the tag."""
    def fail(self, reason: str | None = None) -> None:
        """Mark the session as failed; ``reason`` is kept apart from the tag."""
    def add(self, tag: str, *, metadata: object | None = None) -> None:
        """Add a ``key:value`` tag, with optional structured metadata."""
    def remove(self, tag: str) -> None:
        """Remove a tag; removing an absent one does nothing."""
    @property
    def tags(self) -> frozenset[str]:
        """The session's tags."""
    def entries(self) -> list[ReportTag]:
        """The tags in insertion order, with their metadata and when they were added."""
    @property
    def evaluations(self) -> list[EvaluationRecord]:
        """The judgments recorded by judge groups."""
    @property
    def outcome(self) -> Outcome | None:
        """``"success"``, ``"fail"`` or ``None``."""
    @property
    def outcome_reason(self) -> str | None:
        """The reason given with the outcome."""
    def _core_record_judgment(
        self,
        name: str,
        verdict: Literal["pass", "fail", "maybe"],
        reasoning: str,
        instructions: str,
    ) -> None:
        """One judgment of a judge group's result: its ``lk.judge.<name>:<verdict>`` tag and record."""
    def _core_stamp(self, report: SessionReport) -> SessionReport:
        """``report`` with the session's tags, evaluations and outcome as of now."""
