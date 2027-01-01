from __future__ import annotations

import copy
import io
import logging
import pickle
import queue
import sys
import threading
from collections.abc import Callable, Mapping, Sequence, Set, ValuesView
from contextlib import suppress
from typing import Any

from .. import utils
from ..utils.aio import duplex_unix


class LogQueueListener:
    def __init__(
        self,
        duplex: utils.aio.duplex_unix._Duplex,
        prepare_fnc: Callable[[logging.LogRecord], None],
    ):
        self._thread: threading.Thread | None = None
        self._duplex = duplex
        self._prepare_fnc = prepare_fnc

    def start(self) -> None:
        self._thread = threading.Thread(target=self._monitor, name="ipc_log_listener")
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return

        # join the thread first so it can drain all remaining log records
        # from the socket buffer before we close the duplex. The sending end
        # must already be closed (child process exited) so recv_bytes() will
        # see EOF after the buffer is consumed and the thread will exit.
        self._thread.join(timeout=2)
        if self._thread.is_alive():
            # fallback: force-close the duplex to unblock the thread
            self._duplex.close()
            self._thread.join()
        else:
            self._duplex.close()
        self._thread = None

    def handle(self, record: logging.LogRecord) -> None:
        self._prepare_fnc(record)

        lger = logging.getLogger(record.name)
        if not lger.isEnabledFor(record.levelno):
            return

        lger.callHandlers(record)

    def _monitor(self) -> None:
        failure_count = 0
        while True:
            try:
                data = self._duplex.recv_bytes()
            except utils.aio.duplex_unix.DuplexClosed:
                break

            try:
                record = pickle.loads(data)
                self.handle(record)
            except Exception as exc:
                failure_count += 1
                if failure_count == 1:
                    self._report_failure(f"failed to process a record ({type(exc).__name__}).")

        if failure_count > 1:
            self._report_failure(f"failed to process {failure_count} records in total.")

    @staticmethod
    def _report_failure(message: str) -> None:
        # Bypass failing log handlers and keep draining even if stderr is closed.
        with suppress(Exception):
            sys.stderr.write(f"ipc_log_listener: {message}\n")


def _safe_str(value: object) -> str:
    try:
        return str(value)
    except Exception:
        return f"<{type(value).__name__}>"


class _LogPickler(pickle.Pickler):
    def reducer_override(self, obj: object) -> Any:
        # Some exceptions serialize successfully but need constructor arguments
        # that pickle cannot restore. This also covers errors inside model events.
        if isinstance(obj, BaseException):
            return str, (_safe_str(obj),)
        return NotImplemented

    @classmethod
    def _dumps(cls, obj: object) -> bytes:
        buffer = io.BytesIO()
        cls(buffer).dump(obj)
        return buffer.getvalue()

    @classmethod
    def serialize(cls, record: logging.LogRecord) -> bytes:
        try:
            return cls._dumps(record)
        except Exception:
            # Only probe individual fields when the whole record fails.
            for key, value in vars(record).items():
                try:
                    vars(record)[key] = cls._picklable(value)
                except RecursionError:  # a container that holds itself
                    vars(record)[key] = f"<{type(value).__name__}>"
            return cls._dumps(record)

    @classmethod
    def _picklable(cls, value: object) -> Any:
        try:
            cls._dumps(value)
            return value
        except Exception:
            # Go through a container instead of using its str(): that has the repr of each
            # item, and the repr of an aiohttp error has the request headers.
            if isinstance(value, Mapping):
                return {
                    k if cls._picklable(k) is k else _safe_str(k): cls._picklable(v)
                    for k, v in value.items()
                }
            if isinstance(value, (Sequence, Set, ValuesView)):
                return [cls._picklable(v) for v in value]
            return _safe_str(value)


class LogQueueHandler(logging.Handler):
    _sentinal = None

    def __init__(self, duplex: utils.aio.duplex_unix._Duplex) -> None:
        super().__init__()
        self._duplex = duplex
        self._send_q = queue.SimpleQueue[bytes | None]()
        self._send_thread = threading.Thread(target=self._forward_logs, name="ipc_log_forwarder")
        self._send_thread.start()

    @property
    def thread(self) -> threading.Thread:
        return self._send_thread

    def _forward_logs(self) -> None:
        while True:
            serialized_record = self._send_q.get()
            if serialized_record is None:
                break

            try:
                self._duplex.send_bytes(serialized_record)
            except duplex_unix.DuplexClosed:
                break

        self._duplex.close()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            # Check if Python is shutting down
            if sys.is_finalizing():
                return

            # Format before clearing the traceback and arguments. Only change
            # the copy sent to the worker so other handlers see the original.
            msg = self.format(record)
            record = copy.copy(record)
            record.message = record.msg = msg
            record.args = record.exc_info = record.stack_info = None

            # The websockets library attaches the live connection to the record.
            if hasattr(record, "websocket"):
                record.websocket = None

            self._send_q.put_nowait(_LogPickler.serialize(record))
        except Exception:
            self.handleError(record)

    def close(self) -> None:
        super().close()
        self._send_q.put_nowait(self._sentinal)
