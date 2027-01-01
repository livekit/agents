"""Hands log collection to LiveKit Cloud, with one output file per job."""

from __future__ import annotations

import contextlib
import contextvars
import enum
import json
import logging
import os
import sys
import threading
from collections import deque
from collections.abc import Callable
from typing import Any, Protocol, TextIO

from .version import __version__

HOSTED_LOGS_ENV = "LIVEKIT_HOSTED_LOGS"
HOSTED_LOGS_ENABLED = "true"
HOSTED_LOGS_HANDOFF_FILE_ENV = "LIVEKIT_HOSTED_LOGS_HANDOFF_FILE"
HOSTED_LOGS_JOBS_DIR_ENV = "LIVEKIT_HOSTED_LOGS_JOBS_DIR"
_HANDED_OFF_ENV = "LIVEKIT_HOSTED_LOGS_HANDED_OFF"

# A job that never starts a session gets its decision only when it ends, so the held
# records need a limit. The newest records are kept.
_MAX_HELD_RECORDS = 10_000

_handed_off = False

current_job_output: contextvars.ContextVar[JobOutput | None] = contextvars.ContextVar(
    "lk_hosted_job_output", default=None
)


def _enabled() -> bool:
    """Whether LiveKit Cloud collects this agent's logs."""
    return os.environ.get(HOSTED_LOGS_ENV) == HOSTED_LOGS_ENABLED


def _handoff_file() -> str | None:
    """The hand-off file path, or None when hosted logs are off."""
    if not _enabled():
        return None
    return os.environ.get(HOSTED_LOGS_HANDOFF_FILE_ENV) or None


def _jobs_dir() -> str | None:
    """The per-job log file directory, or None when hosted logs are off."""
    if not _enabled():
        return None
    return os.environ.get(HOSTED_LOGS_JOBS_DIR_ENV) or None


def hand_off() -> None:
    """Write the hand-off file, which tells LiveKit Cloud to collect logs and stops OTLP export."""
    global _handed_off
    path = _handoff_file()
    jobs_dir = _jobs_dir()
    if path is None or jobs_dir is None:
        return
    if os.environ.get(_HANDED_OFF_ENV) == "1":
        _handed_off = True
        return
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        os.makedirs(jobs_dir, exist_ok=True)
        with open(tmp, "w") as f:
            json.dump({"sdk": "python", "version": __version__}, f)
        os.replace(tmp, path)
    except OSError:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        return
    os.environ[_HANDED_OFF_ENV] = "1"
    _handed_off = True


def logs_handed_off() -> bool:
    """Whether this process handed log collection to LiveKit Cloud."""
    return _handed_off


class _LogsDecision(enum.StrEnum):
    """The session's logs decision, as named in ``job-<id>.<decision>.log``."""

    PRIVATE = "private"
    EXPORT = "export"


def _decision(*, logs: bool) -> _LogsDecision:
    """``EXPORT`` when the session allows logs, else ``PRIVATE`` (not collected)."""
    return _LogsDecision.EXPORT if logs else _LogsDecision.PRIVATE


class JobOutput(Protocol):
    """A job's log file, renamed to record the session's logs decision."""

    fields: dict[str, Any]
    redaction: bool

    def decide(self, *, logs: bool, redaction: bool) -> None: ...

    def update_logs(self, enabled: bool) -> None: ...

    def close(self) -> None: ...


def _output_path(path: str, job_id: str, logs: bool) -> str:
    return os.path.join(os.path.dirname(path), f"job-{job_id}.{_decision(logs=logs).value}.log")


def _new_job_file(jobs_dir: str, job_id: str) -> str:
    """The path of a job's new file, after removing any file an earlier attempt left."""
    for decision in ("", f".{_LogsDecision.EXPORT.value}", f".{_LogsDecision.PRIVATE.value}"):
        for done in ("", ".done"):
            with contextlib.suppress(OSError):
                os.remove(os.path.join(jobs_dir, f"job-{job_id}{decision}{done}.log"))
    return os.path.join(jobs_dir, f"job-{job_id}.log")


def _dup_onto_std(path: str) -> bool:
    """Point fd 1 and fd 2 at ``path``; False if it can't be opened."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    except OSError:
        return False
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    return True


def _redact(record: logging.LogRecord) -> logging.LogRecord:
    """A copy without PII fields or exception details, marked as redacted."""
    from . import _core
    from ._generated import semconv

    redacted_message = "exception details redacted"

    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            fields = {}
            for key, item in value.items():
                name = str(key)
                if "pii" in name.split(".") or name == semconv.EXCEPTION_STACKTRACE:
                    continue
                if name.startswith("gen_ai.") and _core._core_genai_content(name):
                    continue
                fields[key] = redacted_message if name == semconv.EXCEPTION_MESSAGE else clean(item)
            return fields
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        return value

    fields = record.__dict__.copy()
    # Positional formatting arguments are not structured log fields.
    fields.pop("args", None)
    fields.pop("exc_info", None)
    copy = logging.makeLogRecord(clean(fields))
    copy.args = record.args
    if record.exc_info and record.exc_info[0] is not None:
        copy.exc_info = None
        copy.exc_text = f"{record.exc_info[0].__name__}: {redacted_message}"
    elif record.exc_text:
        copy.exc_text = redacted_message
    copy.stack_info = None
    copy.__dict__["lk.redaction.enabled"] = True
    return copy


class _ProcessOutput:
    """The log file of a job process, which writes to it through fd 1 and fd 2."""

    def __init__(self, path: str, job_id: str, fields: dict[str, Any], *, redaction: bool) -> None:
        self._path = path
        self._job_id = job_id
        self._decided = False
        self.redaction = redaction
        self.fields = fields
        self.on_decided: Callable[[], None] | None = None

    def decide(self, *, logs: bool, redaction: bool) -> None:
        if self._decided:
            return
        self._decided = True
        self.redaction = self.redaction or redaction
        new_path = _output_path(self._path, self._job_id, logs)
        try:
            os.rename(self._path, new_path)
        except OSError:
            if not _dup_onto_std(new_path):
                _dup_onto_std(os.devnull)
        self._path = new_path
        if self.on_decided is not None:
            self.on_decided()

    def update_logs(self, enabled: bool) -> None:
        # Never rename private data into the collector's file on a later opt-in.
        path = _output_path(self._path, self._job_id, enabled)
        if path == self._path:
            return
        if _dup_onto_std(path):
            self._path = path
        elif _dup_onto_std(os.devnull):
            # Neither destination is active. Retry on the next change.
            self._path = os.path.join(os.path.dirname(self._path), f"job-{self._job_id}.log")
        else:
            raise OSError("failed to redirect hosted job output")

    def close(self) -> None:
        pass


def _warn_dropped_held_records(dropped: int) -> None:
    if dropped:
        logging.getLogger("livekit.agents").warning(
            "dropped the oldest log records held before the session started",
            extra={"dropped": dropped},
        )


class _JobStreamHandler(logging.StreamHandler[TextIO]):
    """Writes records to stdout, which is the job file, holding them until the decision."""

    def __init__(self, output: _ProcessOutput) -> None:
        super().__init__(sys.stdout)
        self._output = output
        self._held: deque[logging.LogRecord] | None = deque(maxlen=_MAX_HELD_RECORDS)
        self._dropped = 0
        output.on_decided = self.write_held

    def emit(self, record: logging.LogRecord) -> None:
        if self._held is not None:
            if len(self._held) == _MAX_HELD_RECORDS:
                self._dropped += 1
            self._held.append(record)
            return
        super().emit(record)

    def write_held(self) -> None:
        """Write the records held before the decision, redacted when the job requires it."""
        self.acquire()
        try:
            held, self._held = list(self._held or ()), None
            for record in held:
                super().emit(record)
        finally:
            self.release()
        _warn_dropped_held_records(self._dropped)

    def format(self, record: logging.LogRecord) -> str:
        return super().format(_redact(record) if self._output.redaction else record)


class _JobFieldsFilter(logging.Filter):
    """Adds the job fields to each record."""

    def __init__(self, output: JobOutput) -> None:
        super().__init__()
        self._output = output

    def filter(self, record: logging.LogRecord) -> bool:
        _add_job_fields(record, self._output)
        return True


def redirect_job_output(
    job_id: str, fields: dict[str, Any], *, redaction: bool
) -> JobOutput | None:
    """Send this job process's output and log records to the job's file."""
    from .cli import _LineHandler, _LogFormatter
    from .log import _GlobalLogFieldsFilter, logger

    jobs_dir = _jobs_dir()
    if not _handed_off or jobs_dir is None:
        return None
    path = _new_job_file(jobs_dir, job_id)
    root = logging.getLogger()
    if not _dup_onto_std(path):
        logger.warning(
            "failed to open the hosted log file, dropping this job's output",
            extra={"job_id": job_id},
        )
        _dup_onto_std(os.devnull)
        for h in list(root.handlers):
            if isinstance(h, _LineHandler):
                root.removeHandler(h)
        return None
    output = _ProcessOutput(path, job_id, fields, redaction=redaction)

    handler = _JobStreamHandler(output)
    handler.addFilter(_JobFieldsFilter(output))
    handler.setFormatter(_LogFormatter("json", ensure_ascii=False))
    handler.addFilter(_GlobalLogFieldsFilter())
    for h in list(root.handlers):
        if isinstance(h, _LineHandler):
            root.removeHandler(h)
    root.addHandler(handler)
    return output


class _ThreadJobOutput:
    """The log file of a thread job, written by the thread router, held until the decision."""

    def __init__(
        self, path: str, stream: TextIO, job_id: str, fields: dict[str, Any], *, redaction: bool
    ) -> None:
        self._path = path
        self._stream = stream
        self._job_id = job_id
        self._decided = False
        self._closed = False
        self._other_path: str | None = None
        self._lock = threading.Lock()
        self._held: deque[logging.LogRecord] | None = deque(maxlen=_MAX_HELD_RECORDS)
        self._dropped = 0
        self._router: _ThreadJobRouter | None = None
        self.redaction = redaction
        self.fields = fields

    def emit(self, record: logging.LogRecord, router: _ThreadJobRouter) -> None:
        with self._lock:
            if self._closed:
                return
            if self._held is not None:
                self._router = router
                if len(self._held) == _MAX_HELD_RECORDS:
                    self._dropped += 1
                self._held.append(record)
                return
            self._stream.write(router.line(record, self) + "\n")
            self._stream.flush()

    def decide(self, *, logs: bool, redaction: bool) -> None:
        with self._lock:
            if self._decided or self._closed:
                return
            self._decided = True
            self.redaction = self.redaction or redaction
            held, self._held = list(self._held or ()), None
            renamed = self._rename(f"job-{self._job_id}.{_decision(logs=logs).value}")
            flushed = True
            if renamed and self._router is not None:
                for record in held:
                    try:
                        self._stream.write(self._router.line(record, self) + "\n")
                    except Exception:
                        self._router.handleError(record)
                try:
                    self._stream.flush()
                except OSError:
                    flushed = False
                    self._closed = True
                    with contextlib.suppress(OSError):
                        self._stream.close()
        if not renamed:
            self._warn_output_dropped("rename")
        if not flushed:
            self._warn_output_dropped("write")
        _warn_dropped_held_records(self._dropped)

    def update_logs(self, enabled: bool) -> None:
        with self._lock:
            path = _output_path(self._path, self._job_id, enabled)
            if self._closed or path == self._path:
                return
            # Keep each interval in its own destination. Reopening appends to that file.
            self._stream.close()
            try:
                self._stream = open(path, "a", encoding="utf-8")
            except OSError:
                self._closed = True
            else:
                self._other_path, self._path = self._path, path
                return
        self._warn_output_dropped("switch")

    def close(self) -> None:
        with _outputs_lock:
            if _thread_outputs.get(self._job_id) is self:
                del _thread_outputs[self._job_id]
        with self._lock:
            if self._closed:
                return
            renamed = self._rename(f"{os.path.basename(self._path)[: -len('.log')]}.done")
            if self._other_path:
                try:
                    os.rename(self._other_path, self._other_path.removesuffix(".log") + ".done.log")
                except OSError:
                    renamed = False
            self._closed = True
            self._held = None
            with contextlib.suppress(OSError):
                self._stream.close()
        if not renamed:
            self._warn_output_dropped("rename")

    def _rename(self, stem: str) -> bool:
        new_path = os.path.join(os.path.dirname(self._path), f"{stem}.log")
        try:
            os.rename(self._path, new_path)
        except OSError:
            self._closed = True
            with contextlib.suppress(OSError):
                self._stream.close()
            return False
        self._path = new_path
        return True

    def _warn_output_dropped(self, failed_action: str) -> None:
        from .log import logger

        token = current_job_output.set(None)
        try:
            logger.warning(
                "hosted log file operation failed; dropping the rest of the job output",
                extra={"job_id": self._job_id, "operation": failed_action},
            )
        finally:
            current_job_output.reset(token)


_thread_outputs: dict[str, _ThreadJobOutput] = {}
_outputs_lock = threading.Lock()


def native_job_id(record: logging.LogRecord) -> str | None:
    # The Rust drain thread has no Python job context. Only native records carry
    # the emitting task's identity. Ordinary logging extras are caller-controlled.
    if not getattr(record, "_lk_native", False):
        return None
    job_id = getattr(record, "job_id", None)
    return job_id if isinstance(job_id, str) else None


def _thread_output(record: logging.LogRecord) -> _ThreadJobOutput | None:
    output = current_job_output.get()
    if isinstance(output, _ThreadJobOutput):
        return output
    if job_id := native_job_id(record):
        with _outputs_lock:
            return _thread_outputs.get(job_id)
    return None


def thread_job_output(job_id: str, fields: dict[str, Any], *, redaction: bool) -> JobOutput | None:
    """Open the log file of a thread job."""
    jobs_dir = _jobs_dir()
    if not _handed_off or jobs_dir is None:
        return None
    path = _new_job_file(jobs_dir, job_id)
    try:
        stream = open(path, "a", encoding="utf-8")
    except OSError:
        return None
    output = _ThreadJobOutput(path, stream, job_id, fields, redaction=redaction)
    with _outputs_lock:
        _thread_outputs[job_id] = output
    return output


def _add_job_fields(record: logging.LogRecord, output: JobOutput) -> None:
    """Set the job fields that the record doesn't already have."""
    for key, value in output.fields.items():
        if not hasattr(record, key):
            setattr(record, key, value)


class _ThreadJobRouter(logging.Handler):
    """Sends each record to the current thread job's file."""

    def emit(self, record: logging.LogRecord) -> None:
        output = _thread_output(record)
        if output is None:
            return
        try:
            _add_job_fields(record, output)
            output.emit(record, self)
        except Exception:
            self.handleError(record)

    def line(self, record: logging.LogRecord, output: _ThreadJobOutput) -> str:
        """The record as one JSON line, redacted when the job requires it."""
        return self.format(_redact(record) if output.redaction else record)


def _not_routed(record: logging.LogRecord) -> bool:
    """Filter for other handlers: skip records that the thread router writes."""
    return _thread_output(record) is None


def install_thread_router() -> None:
    """Route thread job records to their files, and keep them out of other handlers."""
    from .cli import _LogFormatter
    from .log import _GlobalLogFieldsFilter

    root = logging.getLogger()
    if any(isinstance(h, _ThreadJobRouter) for h in root.handlers):
        return
    for handler in root.handlers:
        handler.addFilter(_not_routed)
    router = _ThreadJobRouter()
    router.setFormatter(_LogFormatter("json", ensure_ascii=False))
    router.addFilter(_GlobalLogFieldsFilter())
    root.addHandler(router)


hand_off()
