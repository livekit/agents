from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import sys
from builtins import ExceptionGroup
from collections.abc import Coroutine, Mapping
from typing import Any

from . import _core
from ._bindings import APIConnectionError, APIError, APIStatusError, CLIError
from ._generated.cli import (
    CliArgs,
    CliArgsConsole,
    CliArgsStart,
    CliParseResultDisplay,
    LogLevel,
    LogRecord,
    LogStyle,
)
from ._generated.worker_options import ProcessOptions
from .http import client as http_client
from .job import JobExecutorType
from .log import _add_global_log_fields, logger
from .utils.aio import TaskSet, close_loop
from .worker import AgentServer

__all__ = ["run_app"]

NOISY_LOGGERS = [
    "asyncio",
    "httpx",
    "httpx2",
    "httpcore",
    "httpcore2",
    "openai",
    "watchfiles",
    "anthropic",
    "websockets.client",
    "aiohttp.access",
    "livekit",
    "botocore",
    "aiobotocore",
    "urllib3.connectionpool",
    "mcp.client",
]


def run_app(server: AgentServer) -> None:
    """Run ``server`` with the command (start, console) given on the command line."""
    http_client._export_ca_paths()
    if status := _launch(sys.argv[1:], server):
        raise SystemExit(status)


def _launch(argv: list[str], server: AgentServer) -> int:
    parsed = _core.parse_cli([sys.argv[0], *argv])
    if isinstance(parsed, CliParseResultDisplay):
        print(parsed.message, file=sys.stderr if parsed.stderr else sys.stdout, end="")
        return parsed.exit_code
    try:
        args = parsed.args
        return _dispatch(server, args)
    except CLIError as error:
        print(str(error), file=sys.stderr)
        return 2


def _dispatch(server: AgentServer, args: CliArgs) -> int:
    if isinstance(args, CliArgsConsole):
        return _run_console(server, args.connect_addr, args.record, args.endpoint)
    return _run_worker(server, args)


_RECORD_ATTRIBUTES = frozenset(logging.makeLogRecord({}).__dict__) | {"asctime", "message"}


def _job_log_record(record: logging.LogRecord, formatter: logging.Formatter) -> LogRecord:
    normalized = _log_record(record, formatter, code_location=True)
    if record.exc_info and (error := record.exc_info[1]) is not None:
        normalized.fields["exception.message"] = str(error)
    normalized.fields.pop("room", None)  # The exporter stamps lk.pii.room_name.
    return normalized


def _log_record(
    record: logging.LogRecord, formatter: logging.Formatter, *, code_location: bool
) -> LogRecord:
    fields = {
        key: _lenient(value)
        for key, value in record.__dict__.items()
        if key not in _RECORD_ATTRIBUTES and not key.startswith("_")
    }
    if isinstance(record.msg, dict):
        fields.update(_lenient_mapping(record.msg))
    if record.exc_info and (error := record.exc_info[1]) is not None:
        fields.setdefault("exception.type", type(error).__name__)
        if isinstance(error, APIError):
            fields.setdefault("retryable", error.retryable)
            status = error.__cause__ if isinstance(error, APIConnectionError) else error
            if isinstance(status, APIStatusError):
                fields.setdefault("status_code", status.status_code)
            if request_id := error.request_id or getattr(status, "request_id", None):
                fields.setdefault("request_id", request_id)
            if error.detail:
                fields.setdefault("lk.pii.provider_detail", error.detail)
        elif isinstance(error, OSError) and error.errno is not None:
            fields.setdefault("errno", error.errno)
    if code_location:
        for key, value in (
            ("code.file.path", record.pathname),
            ("code.function.name", record.funcName),  # None on a line the core logged
            ("code.line.number", record.lineno),
        ):
            if value:
                fields.setdefault(key, value)
    return LogRecord(
        level=record.levelname,
        logger=record.name,
        process_id=record.process,
        timestamp=record.created,
        message=record.getMessage() if not isinstance(record.msg, dict) else "",
        fields=fields,
        exception=formatter.formatException(record.exc_info)
        if record.exc_info
        else record.exc_text,
        stack=formatter.formatStack(record.stack_info) if record.stack_info else None,
    )


def _lenient_mapping(value: Mapping[object, object]) -> dict[str, object]:
    return {str(key): _lenient(item) for key, item in value.items()}


def _lenient(value: object) -> object:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return _lenient_mapping(value)
    if isinstance(value, (list, tuple)):
        return [_lenient(v) for v in value]
    if callable(isoformat := getattr(value, "isoformat", None)):
        return str(isoformat())
    return str(value)


class _LogFormatter(logging.Formatter):
    def __init__(self, style: LogStyle, *, ensure_ascii: bool) -> None:
        super().__init__()
        self._line_style: LogStyle = style
        self._ensure_ascii = ensure_ascii

    def format(self, record: logging.LogRecord) -> str:
        normalized = _log_record(record, self, code_location=self._line_style == "json")
        line = _core.format_log_record(normalized, self._line_style)
        if self._ensure_ascii and self._line_style == "json":
            return json.dumps(json.loads(line), ensure_ascii=True, separators=(",", ":"))
        return line


class _LineHandler(logging.StreamHandler):  # type: ignore[type-arg]
    # One write(2) per record: job processes share the worker's stdout, and whole-line writes
    # do not interleave.

    def __init__(self) -> None:
        super().__init__(sys.stdout)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            encoding = getattr(self.stream, "encoding", None) or "utf-8"
            line = (self.format(record) + self.terminator).encode(encoding, "backslashreplace")
            try:
                fd = self.stream.fileno()
            except (AttributeError, OSError, ValueError):
                self.stream.write(line.decode(encoding))
                self.flush()
                return
            self.flush()  # what print() buffered goes first
            while line:
                line = line[os.write(fd, line) :]
        except RecursionError:
            raise
        except Exception:
            self.handleError(record)


# Passed to the job processes so each configures its own logging the same way.
_log_config: tuple[LogLevel, LogStyle] | None = None


# TODO: Remove this filter once upstream fixes the noisy libwebrtc diagnostics.
def _show_rtc_log(record: logging.LogRecord) -> bool:
    # The RTC FFI passes target, line, module and message as logging arguments.
    args = record.args
    if record.name != "livekit" or not isinstance(args, tuple) or len(args) != 4:
        return True
    if args[0] != "libwebrtc":
        return True
    return os.environ.get("LIVEKIT_RTC_DEBUG", "").strip().lower() in ("true", "1")


def setup_logging(log_level: LogLevel, style: LogStyle = "json") -> logging.Handler:
    global _log_config
    _log_config = (log_level, style)
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(errors="backslashreplace")
    encoding = (getattr(sys.stdout, "encoding", None) or "").lower().replace("_", "-")
    handler = _LineHandler()
    handler.addFilter(_show_rtc_log)
    handler.setFormatter(_LogFormatter(style, ensure_ascii=encoding not in ("utf-8", "utf8")))
    _add_global_log_fields(handler)
    root = logging.getLogger()
    root.addHandler(handler)
    level = _core.host_log_level(log_level)
    if log_level == "trace":
        logging.addLevelName(level, "TRACE")
    root.setLevel(level)
    for name in NOISY_LOGGERS:
        noisy = logging.getLogger(name)
        if noisy.level == logging.NOTSET:
            noisy.setLevel(logging.WARN)
    for framework in (logger, logging.getLogger("livekit.plugins")):
        if framework.level == logging.NOTSET:
            framework.setLevel(level)
    return handler


def _run_worker(server: AgentServer, args: CliArgsStart, *, unregistered: bool = False) -> int:
    try:
        server._config.update(args.options, args.process)
    except ValueError as configuration_error:
        raise CLIError(str(configuration_error)) from configuration_error
    server._config.simulation = args.simulation
    devmode = args.dev
    setup_logging(args.log_level, "dev" if devmode else "json")

    shutdown = _core.Shutdown(server._config.shutdown_timeout, server._config.drain_timeout)
    shutdown.listen()
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.slow_callback_duration = 0.1
    serve = _serve(server, devmode, args.cli_addr, unregistered=unregistered)
    try:
        loop.run_until_complete(_run_until_exit(server, shutdown, serve, drain=not devmode))
    except Exception as error:
        # Message first: the launcher shows it, and the traceback only on request.
        logger.error("worker failed", exc_info=error)
        return 1
    finally:
        _close_loop(loop, shutdown)
    return 0


async def _run_until_exit(
    server: AgentServer,
    shutdown: _core.Shutdown,
    main: Coroutine[Any, Any, None],
    *,
    drain: bool,
) -> None:
    """Run ``main`` until it ends or shutdown begins, then finish the server; raise its failure."""
    async with TaskSet() as tasks:
        main_task = tasks.spawn(main, name="worker_main_task_cli")
        try:
            # shielded: the server keeps serving while it drains
            await tasks.first_completed(asyncio.shield(main_task), shutdown.wait())
        finally:
            await _finish_server(server, shutdown, drain=drain)


async def _serve(
    server: AgentServer, devmode: bool, cli_addr: str | None, *, unregistered: bool = False
) -> None:
    channel = None
    if cli_addr:
        config = server._config
        channel = _core.dev_channel(
            cli_addr,
            config.agent_name,
            config.ws_url,
            config.api_key,
            config.api_secret,
            server._ensure_runtime(),
        )
    async with TaskSet() as tasks:
        if channel is not None:
            tasks.spawn(channel, name="dev_channel")
        await server._run(devmode=devmode, unregistered=unregistered)


async def _finish_server(server: AgentServer, shutdown: _core.Shutdown, *, drain: bool) -> None:
    shutdown.begin()
    try:
        if drain:
            await _drain(server, shutdown.drain_remaining())
    finally:
        await server.aclose()


async def _drain(server: AgentServer, timeout: float) -> None:
    if timeout <= 0:
        return
    try:
        await server._drain(timeout)
    except TimeoutError:
        logger.warning("drain timed out, closing remaining work")


def _close_loop(loop: asyncio.AbstractEventLoop, shutdown: _core.Shutdown) -> None:
    shutdown.begin()
    failures = close_loop(loop)
    shutdown.closed()
    if failures:
        raise ExceptionGroup("event-loop task cleanup failed", failures)


def _run_console(
    server: AgentServer, connect_addr: str, record: bool, endpoint: str | None = None
) -> int:
    setup_logging("debug", "console")
    if endpoint is not None and endpoint not in server._a2a_endpoints:
        names = ", ".join(sorted(server._a2a_endpoints)) or "(none)"
        raise CLIError(f"unknown text endpoint {endpoint!r}. Available endpoints: {names}")
    if endpoint is None:
        from .voice._session_bindings import ConsoleCall

        ConsoleCall.addr, ConsoleCall.record = connect_addr, record
    server._update_options(ProcessOptions(job_executor_type=JobExecutorType.THREAD))

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    shutdown = _core.Shutdown(server._config.shutdown_timeout, 0.0)

    exit_code = 0

    async def _call() -> None:
        nonlocal exit_code
        # The console owns one voice job or one endpoint connection.
        try:
            if endpoint is not None:
                try:
                    await server._a2a_endpoints[endpoint]._run_console(
                        connect_addr, server._config.agent_name
                    )
                except Exception as exc:
                    logger.error("console endpoint %r failed: %s", endpoint, exc, exc_info=exc)
                    exit_code = 1
                return
            await server._simulate_job("console-room", agent_identity="console", fake_job=True)
            await server._drain(None)
        finally:
            shutdown.begin()

    calls = TaskSet()
    server._on_started.append(
        lambda: loop.call_soon_threadsafe(lambda: calls.spawn(_call(), name="console_call"))
    )

    shutdown.listen()
    serve = server._run(devmode=True, unregistered=True)
    try:
        loop.run_until_complete(_run_until_exit(server, shutdown, serve, drain=False))
    finally:
        loop.run_until_complete(calls.aclose())
        _close_loop(loop, shutdown)

    return exit_code
