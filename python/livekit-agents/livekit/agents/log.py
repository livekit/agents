from __future__ import annotations

import logging
from collections.abc import Mapping
from types import TracebackType
from typing import TYPE_CHECKING, TypeAlias

from . import _core
from ._generated import semconv

if TYPE_CHECKING:
    from .telemetry import _TelemetryContext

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


_CONVERSATION_KEYS = frozenset(_core._core_conversation_keys())


def _add_context(record: logging.LogRecord, fallback: _TelemetryContext | None = None) -> None:
    from . import telemetry

    context = telemetry._active_context()
    if context is telemetry._process and fallback is not None:
        context = fallback
    if not getattr(record, "_lk_native", False):
        for key in _CONVERSATION_KEYS:
            record.__dict__.pop(key, None)
    fields = context.log_fields
    if fallback is not None and "job_id" not in fields:
        # Startup logs can already have dispatch fields before recording starts.
        fields = {
            k: v for k, v in fallback.log_fields.items() if k not in _CONVERSATION_KEYS
        } | fields
    for key, value in fields.items():
        if key == semconv.LK_PII_ROOM_NAME and hasattr(record, "room"):
            continue
        record.__dict__.setdefault(key, value)


class _LogFieldsFilter(logging.Filter):
    """Fill missing fields after logging has merged the caller's extra fields."""

    def __init__(self, fields: dict[str, object]) -> None:
        super().__init__()
        self.fields = fields
        self.context: _TelemetryContext | None = None

    def filter(self, record: logging.LogRecord) -> bool:
        _add_context(record, self.context)
        for key, value in self.fields.items():
            record.__dict__.setdefault(key, value)
        return True


class _GlobalLogFieldsFilter(_LogFieldsFilter):
    def __init__(self) -> None:
        from . import telemetry

        super().__init__(dict(telemetry._process_fields().log_fields))
