from __future__ import annotations

import contextvars
import logging
import os
from collections.abc import Mapping
from types import TracebackType
from typing import TypeAlias

from ._generated import semconv
from .version import __version__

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


# Dispatch establishes the channel before storage or the job context is available.
_starting_channel = contextvars.ContextVar[str | None]("starting_channel", default=None)


def _add_conversation_fields(
    record: logging.LogRecord, *, thread: str | None = None, channel: str | None = None
) -> None:
    from .voice.agent_run import current_conversation

    active_thread, active_channel = current_conversation(fallback_channel=channel)

    if not hasattr(record, semconv.LK_THREAD_ID) and (value := active_thread or thread):
        setattr(record, semconv.LK_THREAD_ID, value)
    if active_channel:
        record.__dict__.setdefault(semconv.LK_CHANNEL, active_channel)


class _LogFieldsFilter(logging.Filter):
    """Fill missing fields after logging has merged the caller's extra fields."""

    def __init__(self, fields: Mapping[str, object]) -> None:
        super().__init__()
        self._fields = fields

    def filter(self, record: logging.LogRecord) -> bool:
        # A child process also drains records outside the job's Python context.
        if "job_id" in self._fields and not hasattr(record, semconv.LK_CHANNEL):
            _add_conversation_fields(record, channel="voice")
        for key, value in self._fields.items():
            record.__dict__.setdefault(key, value)
        return True


class _GlobalLogFieldsFilter(_LogFieldsFilter):
    def __init__(self) -> None:
        fields = {"sdk_version": __version__}
        for field, variable in (
            ("region", "LIVEKIT_REGION_NAME"),
            ("agent_version", "LIVEKIT_AGENT_VERSION"),
            ("agent_deployment", "LIVEKIT_AGENT_DEPLOYMENT"),
        ):
            if value := os.environ.get(variable):
                fields[field] = value
        super().__init__(fields)

    def filter(self, record: logging.LogRecord) -> bool:
        _add_conversation_fields(record)
        return super().filter(record)
