from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import os
import platform
import threading
import traceback
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

from opentelemetry import context as otel_context, trace
from opentelemetry.trace import NonRecordingSpan, SpanContext, SpanKind, Status
from opentelemetry.util._decorator import _agnosticcontextmanager

from . import _core
from ._generated import facades_telemetry as _facades, public_telemetry as _public, semconv
from ._generated.public_telemetry import *  # noqa: F403
from ._generated.telemetry import (
    ProcessAttributes as _ProcessAttributes,
    TelemetryContext as _TelemetryContext,
)

__all__: list[str] = []
__all__ += _public.__all__


async def _shutdown() -> None:
    await _core._core_telemetry_shutdown()


_provider_adopted = False


def _process_fields() -> _ProcessAttributes:
    from .version import __version__

    global _process
    if _process.process is not None:
        return _process.process
    fields = _ProcessAttributes(
        sdk_version=__version__,
        region=os.getenv("LIVEKIT_REGION_NAME") or None,
        agent_version=os.getenv("LIVEKIT_DEPLOYED_AGENT_VERSION")
        or os.getenv("LIVEKIT_AGENT_VERSION")
        or None,
        deployment_id=os.getenv("LIVEKIT_AGENT_DEPLOYMENT") or None,
        cloud_agent_id=os.getenv("LIVEKIT_AGENT_ID") or None,
    )
    _process = _TelemetryContext(process=fields)
    return fields


def _install() -> None:
    global _provider_adopted
    fields = _process_fields()
    _core._core_telemetry_install(fields, python_version=platform.python_version())
    if _provider_adopted:
        return
    _provider_adopted = True
    provider = trace.get_tracer_provider()
    if isinstance(provider, trace.ProxyTracerProvider):
        trace.set_tracer_provider(_TracerProvider())
    elif _is_sdk(provider):
        provider.add_span_processor(_bridge())  # type: ignore[attr-defined]


class _LoopMonitor:
    _TICK = 0.02  # the core reports a beat older than 100 ms as a stall

    def __init__(self) -> None:
        self._handle: asyncio.TimerHandle | None = None
        self._watch: _core._core_LoopWatch | None = None

    def start(self, job: str | None, *, whole_process: bool) -> None:
        # whole_process: this job owns the process, so its profile includes the other threads.
        self._watch = _core._core_LoopWatch(
            threading.get_native_id(), parent=_current(), job=job, whole_process=whole_process
        )
        self._tick(asyncio.get_running_loop())

    def stop(self) -> None:
        if self._handle is not None:
            self._handle.cancel()
            self._handle = None
        if self._watch is not None:
            self._watch.close()
            self._watch = None

    def _tick(self, loop: asyncio.AbstractEventLoop) -> None:
        if self._watch is not None:
            self._watch.beat()
        self._handle = loop.call_later(self._TICK, self._tick, loop)


def _context(span: SpanContext) -> otel_context.Context:
    return trace.set_span_in_context(NonRecordingSpan(span))


def _activate(span: SpanContext) -> None:
    # Never detached: the copied context it runs in ends with the host call.
    otel_context.attach(_context(span))


def _current() -> SpanContext:
    return trace.get_current_span().get_span_context()


# Logging and the exporter share the environment from the first setup.
_process = _TelemetryContext()


def _call_context(parent: _TelemetryContext | None = None) -> _TelemetryContext:
    return dataclasses.replace(parent or _process, channel="voice")


_starting = contextvars.ContextVar[_TelemetryContext | None]("starting_job", default=None)


_tool_context = contextvars.ContextVar[_TelemetryContext | None]("tool_context", default=None)


@contextmanager
def _preparing_tools(context: _TelemetryContext) -> Iterator[None]:
    # Native toolsets can keep a copy of this context until their idle connection closes.
    token = _tool_context.set(context)
    try:
        yield
    finally:
        _tool_context.reset(token)


def _job_context() -> _TelemetryContext:
    from .job import get_job_context

    job = get_job_context(required=False)
    return job._telemetry if job is not None else _starting.get() or _process


def _current_context() -> _TelemetryContext:
    """The snapshot owned by the active run, voice session, request or job."""
    from .voice import _BindingContextVar, _VoiceBinding
    from .voice.agent_run import _run_hooks

    job = _job_context()
    binding = _BindingContextVar.get(None)
    preparing = _tool_context.get()
    if preparing is not None:
        context = preparing
    elif isinstance(binding, _VoiceBinding):
        host = binding.session._host
        context = host.telemetry if host is not None else job
    elif binding is not None:
        context = binding.telemetry
    else:
        hooks = _run_hooks.get()
        context = hooks.telemetry if hooks is not None else job

    # A callback can keep its binding after leaving the job that created it.
    if context.job is not job.job:
        return dataclasses.replace(context, process=job.process, job=job.job)
    return context


class _Span(_facades._Span):
    def set_status(self, status: Status | trace.StatusCode, description: str | None = None) -> None:
        if isinstance(status, Status):
            self._native.set_status(status.status_code, status.description)
        else:
            self._native.set_status(status, description)

    def record_exception(
        self,
        exception: BaseException,
        attributes: Mapping[str, Any] | None = None,
        timestamp: int | None = None,
        escaped: bool = False,
    ) -> None:
        stack = "".join(traceback.format_exception(type(exception), exception, None))
        event = {
            semconv.EXCEPTION_TYPE: type(exception).__name__,
            semconv.EXCEPTION_MESSAGE: str(exception),
            semconv.EXCEPTION_STACKTRACE: stack,
        }
        self.add_event(semconv.EVENT_EXCEPTION, {**event, **(attributes or {})}, timestamp)


class _Tracer(trace.Tracer):
    def __init__(self, scope: str) -> None:
        self._scope = scope

    def start_span(
        self,
        name: str,
        context: otel_context.Context | None = None,
        kind: SpanKind = SpanKind.INTERNAL,
        attributes: Mapping[str, Any] | None = None,
        links: Sequence[trace.Link] | None = None,
        start_time: int | None = None,
        record_exception: bool = True,
        set_status_on_exception: bool = True,
    ) -> trace.Span:
        core = _core.TelemetrySpan(
            name,
            self._scope,
            parent=trace.get_current_span(context).get_span_context(),
            kind=kind,
            start_time=start_time,
            telemetry=_current_context(),
        )
        span = _Span(core)
        if attributes:
            span.set_attributes(attributes)
        return span

    @_agnosticcontextmanager
    def start_as_current_span(
        self,
        name: str,
        context: otel_context.Context | None = None,
        kind: SpanKind = SpanKind.INTERNAL,
        attributes: Mapping[str, Any] | None = None,
        links: Sequence[trace.Link] | None = None,
        start_time: int | None = None,
        record_exception: bool = True,
        set_status_on_exception: bool = True,
        end_on_exit: bool = True,
    ) -> Iterator[trace.Span]:
        span = self.start_span(name, context, kind, attributes, links, start_time)
        with trace.use_span(
            span, end_on_exit, record_exception, set_status_on_exception
        ) as current:
            yield current


class _TracerProvider(trace.TracerProvider):
    def get_tracer(self, instrumenting_module_name: str, *args: Any, **kwargs: Any) -> _Tracer:
        return _Tracer(instrumenting_module_name)


def _is_sdk(provider: trace.TracerProvider) -> bool:
    try:
        from opentelemetry.sdk.trace import TracerProvider as SdkTracerProvider
    except ImportError:
        return False
    return isinstance(provider, SdkTracerProvider)


def _bridge() -> Any:
    from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor

    class Bridge(SpanProcessor):
        def __init__(self) -> None:
            # A span can end in another task, after its job or turn has exited.
            self._owners: dict[
                tuple[int, int], tuple[weakref.ReferenceType[trace.Span], _TelemetryContext]
            ] = {}

        def on_start(
            self, span: trace.Span, parent_context: otel_context.Context | None = None
        ) -> None:
            identity = _current_context()
            if identity != _process:
                context = span.get_span_context()
                key = (context.trace_id, context.span_id)

                def discard(_ref: weakref.ReferenceType[trace.Span]) -> None:
                    self._owners.pop(key, None)

                # The SDK passes a different ReadableSpan to on_end. If the original is
                # abandoned instead, its weak reference releases the captured identity.
                self._owners[key] = (weakref.ref(span, discard), identity)

        def on_end(self, span: ReadableSpan) -> None:
            context = span.get_span_context()
            if context is None:
                return
            owner = self._owners.pop((context.trace_id, context.span_id), None)
            _core._core_telemetry_export(span, telemetry=owner[1] if owner is not None else None)

        def shutdown(self) -> None:
            self._owners.clear()

    return Bridge()


# Independent of the global provider, so framework spans are always recorded.
_tracer = _Tracer("livekit-agents")


@contextmanager
def _detached_span(name: str, attributes: Mapping[str, Any]) -> Iterator[trace.Span]:
    # Never made current, so long-lived tasks started inside do not parent under it.
    span = _tracer.start_span(name, attributes=attributes)
    try:
        yield span
    except Exception as error:
        span.record_exception(error)
        span.set_status(trace.StatusCode.ERROR, type(error).__name__)
        raise
    finally:
        span.end()
