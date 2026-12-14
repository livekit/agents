from __future__ import annotations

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


def _add_conversation_fields(
    record: logging.LogRecord, *, thread: str | None = None, channel: str | None = None
) -> None:
    from .voice.agent_run import current_channel, current_thread_id

    if not hasattr(record, semconv.LK_THREAD_ID) and (value := current_thread_id() or thread):
        setattr(record, semconv.LK_THREAD_ID, value)
    if not hasattr(record, semconv.LK_CHANNEL) and (value := current_channel() or channel):
        setattr(record, semconv.LK_CHANNEL, value)


class _GlobalLogFieldsFilter(logging.Filter):
    def __init__(self) -> None:
        super().__init__()
        self._fields = {"sdk_version": __version__}
        for field, variable in (
            ("region", "LIVEKIT_REGION_NAME"),
            ("agent_version", "LIVEKIT_AGENT_VERSION"),
            ("agent_deployment", "LIVEKIT_AGENT_DEPLOYMENT"),
        ):
            if value := os.environ.get(variable):
                self._fields[field] = value

    def filter(self, record: logging.LogRecord) -> bool:
        # Apply defaults after logging has merged the caller's extra fields.
        for key, value in self._fields.items():
            record.__dict__.setdefault(key, value)

        _add_conversation_fields(record)
        return True
