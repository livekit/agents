from __future__ import annotations

import asyncio
import contextvars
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
from ._generated.telemetry import ProcessFields as _ProcessFields

__all__: list[str] = []
__all__ += _public.__all__


async def _shutdown() -> None:
    await _core._core_telemetry_shutdown()


_provider_adopted = False
_fields: _ProcessFields | None = None
_fields_lock = threading.Lock()


def _process_fields() -> _ProcessFields:
    from .version import __version__

    global _fields
    with _fields_lock:
        if _fields is None:
            _fields = _core._core_process_fields(__version__)
        return _fields


def _install() -> None:
    global _provider_adopted
    fields = _process_fields()
    _core._core_telemetry_install(
        fields.sdk_version,
        cloud_agent_id=fields.cloud_agent_id,
        deployment_id=fields.deployment_id,
        python_version=platform.python_version(),
    )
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

    def start(self, job: _core._core_Attribution, *, whole_process: bool) -> None:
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


_callback_job = contextvars.ContextVar[_core._core_Attribution | None]("callback_job", default=None)


def _activate(span: SpanContext | None, job: _core._core_Attribution | None = None) -> None:
    # The copied context ends with the host call.
    if span is not None:
        otel_context.attach(_context(span))
    # Stream pulls can carry just a child span. Keep the job from the stream open.
    if job is not None:
        _callback_job.set(job)


def _current() -> SpanContext:
    return trace.get_current_span().get_span_context()


class _TelemetryContext:
    """Materialize the native fields once per binding, outside the logging filters."""

    __slots__ = ("_last_job", "log_fields", "native")

    def __init__(self, native: _core._core_Attribution) -> None:
        self.native = native
        self.log_fields = native.log_fields
        self._last_job: tuple[_core._core_Attribution, _TelemetryContext | None] | None = None

    def for_active_job(self, job: _TelemetryContext) -> _TelemetryContext:
        # A binding can outlive its job. Cache one lookup across filters and handlers.
        cached = self._last_job
        if cached is not None and cached[0] is job.native:
            return cached[1] or self
        rebound = None
        if not self.native.same_job(job.native):
            rebound = _TelemetryContext(self.native.with_job_from(job.native))
        self._last_job = (job.native, rebound)
        return rebound or self

    def with_thread(self, thread: str) -> _TelemetryContext:
        return _TelemetryContext(self.native.with_thread(thread))


_process: _TelemetryContext = _TelemetryContext(_core._core_Attribution())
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


def _current_context() -> _core._core_Attribution:
    return _active_context().native


def _active_context() -> _TelemetryContext:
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

    return context if context is job else context.for_active_job(job)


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
        identity = _current_context()
        core = _core.TelemetrySpan(
            name,
            self._scope,
            parent=trace.get_current_span(context).get_span_context(),
            kind=kind,
            start_time=start_time,
            attribution=identity,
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
                tuple[int, int], tuple[weakref.ReferenceType[trace.Span], _core._core_Attribution]
            ] = {}

        def on_start(
            self, span: trace.Span, parent_context: otel_context.Context | None = None
        ) -> None:
            identity = _current_context()
            if identity is not _process.native:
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
            identity = owner[1] if owner is not None else _process.native
            _core._core_telemetry_export(span, attribution=identity)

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
