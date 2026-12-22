from __future__ import annotations

import copy
import io
import logging
import pickle
import queue
import sys
import threading
from collections.abc import Callable
from typing import Any

from .. import utils
from ..utils.aio import duplex_unix


class _LogPickler(pickle.Pickler):
    def reducer_override(self, obj: object) -> Any:
        # Some exceptions serialize successfully but need constructor arguments
        # that pickle cannot restore. This also covers errors inside model events.
        if isinstance(obj, BaseException):
            return str, (str(obj),)
        return NotImplemented


def _serialize(obj: object) -> bytes:
    buffer = io.BytesIO()
    _LogPickler(buffer).dump(obj)
    return buffer.getvalue()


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
        while True:
            try:
                data = self._duplex.recv_bytes()
            except utils.aio.duplex_unix.DuplexClosed:
                break

            try:
                record = pickle.loads(data)
                self.handle(record)
            except Exception:
                # Each frame contains one record. Keep draining the socket so
                # the child can flush its queue and exit.
                continue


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

            # from https://github.com/python/cpython/blob/91b7f2e7f6593acefda4fa860250dd87d6f849bf/Lib/logging/handlers.py#L1453
            msg = self.format(record)
            record = copy.copy(record)
            record.message = msg
            record.msg = msg
            record.args = None
            record.exc_info = None
            # pass formatted exc_text since stack trace is not pickleable
            record.exc_text = record.exc_text
            record.stack_info = None

            # https://websockets.readthedocs.io/en/stable/topics/logging.html#logging-to-json
            # webosckets library add "websocket" attribute to log records, which is not pickleable
            if hasattr(record, "websocket"):
                record.websocket = None

            try:
                data = _serialize(record)
            except Exception:
                # Only probe individual fields when the whole record fails.
                for key, value in vars(record).items():
                    try:
                        _serialize(value)
                    except Exception:
                        vars(record)[key] = str(value)
                data = _serialize(record)

            self._send_q.put_nowait(data)

        except Exception:
            self.handleError(record)

    def close(self) -> None:
        super().close()
        self._send_q.put_nowait(self._sentinal)
