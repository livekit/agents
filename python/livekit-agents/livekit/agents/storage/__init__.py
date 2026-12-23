from __future__ import annotations

import functools
import os
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from .. import _core as _native_api
from .._generated import facades_storage as _facades, public_storage as _public, semconv
from .._generated.public_storage import *  # noqa: F403
from .._generated.storage_class import LocalStorageOptions
from ..llm import ChatContext
from ..log import logger
from .context import (
    ContextStore,
    Row,
    SqlValue,
    load_context,
    persisted,
    save_context,
)
from .session_state import BoundContext, SessionState

if TYPE_CHECKING:
    from livekit.protocol import agent


class Storage:
    """Where threads live: the abstract type ``AgentServer(storage=)`` and
    ``a2a_session(storage=)`` take. Construct ``AgentDBStorage`` or ``SQLiteStorage``."""

    def __init__(self, args: dict[str, Any]) -> None:
        if type(self) is Storage:
            raise TypeError("Storage is abstract: construct AgentDBStorage or SQLiteStorage")
        self._native = _native_api.Storage(**args)
        # rebuilt from in job processes; an omitted holder stays omitted so each takes its pid
        self._args = args

    @property
    def _core(self) -> _native_api.Storage:
        return self._native

    @property
    def holder(self) -> str:
        """This process's lease holder id: the explicit one, else ``<hostname>-<pid>``."""
        return self._core.holder

    def __reduce__(self) -> tuple[functools.partial[Storage], tuple[()]]:
        return functools.partial(_rebuild, type(self), self._args), ()

    @property
    def threads(self) -> _native_api.Storage:
        """Thread lifecycle: ``create_thread``, ``get_thread``, ``list_threads``,
        ``update_thread``, ``delete_thread``, ``get_thread_items``, ``get_thread_tasks``."""
        return self._core

    async def _open(self, thread_id: str) -> _native_api.Thread:
        return await self._core.open(thread_id)

    async def aclose(self) -> None:
        """Releases the backend's resources; repeat-safe."""
        await self._core.aclose()


def _rebuild(cls: type[Storage], args: dict[str, Any]) -> Storage:
    storage = cls.__new__(cls)
    Storage.__init__(storage, args)
    return storage


class _StorageHandle(Storage):
    def __init__(self, native: _native_api.Storage) -> None:
        self._native = native
        self._args = {}

    def __reduce__(self) -> tuple[functools.partial[Storage], tuple[()]]:
        raise TypeError("borrowed storage handles cannot be copied")


class AgentDBStorage(Storage):
    """Threads on LiveKit Cloud, in ``LIVEKIT_URL``'s project. ``AgentServer``'s credentials do
    not configure it.

    Args:
        api_key, api_secret: The project's key pair, ``LIVEKIT_API_KEY`` and
            ``LIVEKIT_API_SECRET`` when omitted.
        lease_ttl: Lease lifetime; ``LIVEKIT_AGENTDB_LEASE_TTL`` (float seconds) when omitted,
            else 30 seconds.
        renew_interval: Renewal interval; ``LIVEKIT_AGENTDB_RENEW_INTERVAL`` (float seconds)
            when omitted, else 10 seconds. Must be positive and less than half ``lease_ttl``.
        holder: This worker's lease holder id; ``<hostname>-<pid>`` of the process that opens
            threads when omitted.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_secret: str | None = None,
        lease_ttl: timedelta | None = None,
        renew_interval: timedelta | None = None,
        holder: str | None = None,
    ) -> None:
        args = {
            "api_key": api_key or None,
            "api_secret": api_secret or None,
            "lease_ttl": lease_ttl,
            "renew_interval": renew_interval,
            "holder": holder,
        }
        super().__init__(args)

    @property
    def _core(self) -> _native_api.Storage:
        from ..job import get_job_context

        ctx = get_job_context(required=False)
        if ctx is None or not ctx._uses_job_tokens:
            return self._native
        # A server namespace can predate dispatch or be shared by several job threads.
        # Each job needs its own token provider and SQL connections.
        if self not in ctx._job_storage:
            ctx._job_storage[self] = _native_api.Storage(**self._args)
        return ctx._job_storage[self]


class SQLiteStorage(Storage):
    """Threads in a local directory: ``registry.sqlite`` and ``threads/<id>.sqlite``.

    Args:
        directory: Defaults to ``~/.livekit/agent-threads/<project-id>``, or
            ``$LIVEKIT_AGENT_THREADS_DIR/<project-id>`` when that is set. A relative path
            resolves against the working directory once; job processes receive the absolute path.
        project_id: Local project namespace; defaults to ``"default"``.
        lease_ttl, renew_interval: As for ``AgentDBStorage``, for processes sharing the
            directory.
        holder: This worker's lease holder id; ``<hostname>-<pid>`` when omitted.
    """

    def __init__(
        self,
        *,
        directory: str | os.PathLike[str] | None = None,
        project_id: str = "default",
        lease_ttl: timedelta | None = None,
        renew_interval: timedelta | None = None,
        holder: str | None = None,
    ) -> None:
        args = {
            "local": LocalStorageOptions(
                directory=os.fspath(directory) if directory is not None else None,
                project_id=project_id,
            ),
            "lease_ttl": lease_ttl,
            "renew_interval": renew_interval,
            "holder": holder,
        }
        super().__init__(args)
        self._args["local"] = LocalStorageOptions(
            directory=self._core.location, project_id=project_id
        )


class Thread(_facades.Thread):
    """``ctx.thread``: the durable thread. There is nothing to open or close."""

    def __init__(
        self, storage: Storage, thread_id: str, *, partition_key: str = DEFAULT_PARTITION_KEY
    ) -> None:
        self._storage = storage
        self._partition_key = partition_key
        self._native = _native_api._core_ThreadHandle(storage.threads, thread_id, partition_key)

    def partition(self, partition_key: str) -> Partition:
        """A partition of this thread: its history and its tasks."""
        return Partition(self._native, partition_key)

    async def chat_history(self, partition_key: str | None = None) -> ChatContext:
        """The selected partition's history; the bound partition when omitted."""
        return await self.partition(partition_key or self._partition_key).history()


async def _call_thread(
    storage: Storage, job: agent.Job, *, partition_key: str = DEFAULT_PARTITION_KEY
) -> Thread | None:
    """The thread the job's ``thread_id`` names; ``None`` when it names none or does not
    resolve."""
    try:
        thread = await storage.threads._core_call_thread(job)
    except StorageError as e:
        logger.warning(
            "the call's thread could not be resolved; the call runs without it",
            extra={"error": str(e), "requested_thread_id": job.thread_id},
        )
        return None
    if thread is None:
        return None
    if thread.thread_id != job.thread_id:
        logger.warning(
            "the call's thread resolved to another ID",
            extra={
                "requested_thread_id": job.thread_id,
                semconv.LK_THREAD_ID: thread.thread_id,
            },
        )
    return Thread(storage, thread.thread_id, partition_key=partition_key)


__all__ = [
    "DEFAULT_PARTITION_KEY",
    "BoundContext",
    "SessionState",
    "ContextStore",
    "Row",
    "SqlValue",
    "persisted",
    "load_context",
    "save_context",
    "AgentDBStorage",
    "SQLiteStorage",
    "Storage",
    "Thread",
]
__all__ += _public.__all__
