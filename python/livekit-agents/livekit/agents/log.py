from __future__ import annotations

import logging
from collections.abc import Mapping
from types import TracebackType
from typing import TypeAlias

from ._generated import semconv
from ._generated.telemetry import TelemetryContext

DEV_LEVEL = 23
TRACE_LEVEL = 5
logging.addLevelName(DEV_LEVEL, "DEV")
logging.addLevelName(TRACE_LEVEL, "TRACE")


_ExcInfo: TypeAlias = (
    BaseException
    | bool
    | tuple[type[BaseException], BaseException, TracebackType | None]
    | tuple[None, None, None]
    | None
)


class Logger(logging.Logger):
    def trace(
        self,
        message: str,
        *args: object,
        exc_info: _ExcInfo = None,
        extra: Mapping[str, object] | None = None,
        stack_info: bool = False,
        stacklevel: int = 1,
    ) -> None:
        if self.isEnabledFor(TRACE_LEVEL):
            self._log(
                TRACE_LEVEL,
                message,
                args,
                exc_info=exc_info,
                extra=extra,
                stack_info=stack_info,
                stacklevel=stacklevel,
            )

    def dev(
        self,
        message: str,
        *args: object,
        exc_info: _ExcInfo = None,
        extra: Mapping[str, object] | None = None,
        stack_info: bool = False,
        stacklevel: int = 1,
    ) -> None:
        if self.isEnabledFor(DEV_LEVEL):
            self._log(
                DEV_LEVEL,
                message,
                args,
                exc_info=exc_info,
                extra=extra,
                stack_info=stack_info,
                stacklevel=stacklevel,
            )


_logger_class = logging.getLoggerClass()
logging.setLoggerClass(Logger)
logger: Logger = logging.getLogger("livekit.agents")  # type: ignore[assignment]
logging.setLoggerClass(_logger_class)


def _add_context(record: logging.LogRecord, fallback: TelemetryContext | None = None) -> None:
    from . import telemetry

    context = telemetry._current_context()
    if context is telemetry._process and fallback is not None:
        context = fallback
    if context.thread:
        record.__dict__.setdefault(semconv.LK_THREAD_ID, context.thread)
    if context.channel:
        record.__dict__.setdefault(semconv.LK_CHANNEL, context.channel)
    job = context.job or (fallback.job if fallback else None)
    if job is not None:
        record.__dict__.setdefault("job_id", job.job_id)
        if job.room_name is not None:
            record.__dict__.setdefault("room", job.room_name)
        if job.room_id is not None:
            record.__dict__.setdefault("room_id", job.room_id)


class _LogFieldsFilter(logging.Filter):
    """Fill missing fields after logging has merged the caller's extra fields."""

    def __init__(self, fields: dict[str, object]) -> None:
        super().__init__()
        self.fields = fields
        self.context: TelemetryContext | None = None

    def filter(self, record: logging.LogRecord) -> bool:
        _add_context(record, self.context)
        for key, value in self.fields.items():
            record.__dict__.setdefault(key, value)
        return True


class _GlobalLogFieldsFilter(_LogFieldsFilter):
    def __init__(self) -> None:
        from . import telemetry

        process = telemetry._process_fields()
        fields: dict[str, object] = {"sdk_version": process.sdk_version}
        for key in ("region", "agent_version", "agent_deployment"):
            if value := getattr(process, key):
                fields[key] = value
        super().__init__(fields)
