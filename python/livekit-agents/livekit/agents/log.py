from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping
from types import TracebackType
from typing import TypeAlias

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


# Set by LiveKit Cloud on deployed agents and inherited by job processes; unset elsewhere.
_deployed_region = os.environ.get("LIVEKIT_REGION_NAME") or None


class _GlobalLogFieldsFilter(logging.Filter):
    # Never overwrites an attribute already on the record, so extra={"region": ...} wins.
    def filter(self, record: logging.LogRecord) -> bool:
        if _deployed_region is not None and not hasattr(record, "region"):
            record.region = _deployed_region

        return True


_global_log_fields_filter = _GlobalLogFieldsFilter()


def _add_global_log_fields(handler: logging.Handler) -> None:
    # A filter, not a record factory: the factory runs before makeRecord applies `extra`,
    # so a user-provided extra={"region": ...} would raise KeyError.
    if _deployed_region is None:
        return

    if _global_log_fields_filter not in handler.filters:
        handler.addFilter(_global_log_fields_filter)


_COMPONENT_2 = re.compile(r"Candidate has an unknown component: Cand\[[^:]*:[^:]*:2:")
_COLLISION = "A BUNDLE group contains a codec collision between "
_FEEDBACK = "Warning: Inconsistent congestion control feedback types, ignoring all."


def _known_opus_collision(text: str) -> bool:
    text = text.removeprefix("Bundled payload type collision: ")
    if not text.startswith(_COLLISION):
        return False

    codecs, suffix, _ = text[len(_COLLISION) :].partition(". All codecs must share")
    left, _, right = codecs.partition(" and ")
    if not suffix or "mime_type: audio/opus," not in left or not right:
        return False

    # Accept only DTX vs omitted DTX, or DTX vs stereo. All other fields must match.
    a, _, params_a = left.partition("parameters: {")
    b, _, params_b = right.partition("parameters: {")
    if a != b or not params_a.endswith("}}}") or not params_b.endswith("}}}"):
        return False
    first = set(params_a[:-3].split(", ")) - {""}
    second = set(params_b[:-3].split(", ")) - {""}
    if "usedtx: 1" in second:
        first, second = second, first
    return first - second == {"usedtx: 1"} and second - first in (set(), {"stereo: 1"})


# TODO: Remove each rule once supported versions of rust-sdks or LiveKit Server
# include the upstream fix for that diagnostic.
def _libwebrtc_level(record: logging.LogRecord) -> int:
    # The RTC FFI passes target, line, module and message as separate logging arguments.
    if record.name != "livekit" or record.msg != "%s:%s:%s - %s":
        return record.levelno
    match record.args:
        case ("libwebrtc", _, _, str(message)):
            source, _, text = message.rstrip("\r\n").partition("): ")
        case _:
            return record.levelno

    if record.levelno == logging.ERROR and source.startswith("(sdp_offer_answer.cc:"):
        if text == _FEEDBACK or _known_opus_collision(text):
            return logging.WARNING
    if record.levelno == logging.WARNING:
        if source.startswith("(peer_connection.cc:") and _COMPONENT_2.match(text):
            return logging.DEBUG
        if source.startswith("(webrtc_video_engine.cc:") and text.startswith(
            "Factory produced duplicate codecs, ignoring "
        ):
            return logging.DEBUG
    return record.levelno
