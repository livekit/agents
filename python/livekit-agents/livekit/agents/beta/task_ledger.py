"""A ledger of delegated tasks, shared by a delegating agent and its delegate.

A frontend that delegates work to a backend over A2A sees only the tool call it made. Between
that call and the backend's answer, the frontend's model cannot tell whether the work is done,
what the backend asked, or what it found, so it guesses, repeats the request, or says "still
waiting". The ledger closes that gap with one table in the thread's database,
``agent_task_ledger``, that both agents read and write: one row per task with its state
(``submitted``, ``working``, ``input-required``, ``completed``, ``failed``, ``cancelled``), the
open question, the latest progress line and a one-line result. Rows are written in independent
transactions, so an entry outlives the turn that wrote it.

The module is opt-in. Nothing changes for agents that do not import it.

The backend wraps each turn::

    @server.a2a_session(endpoint="back_office", description="Handles the account.")
    async def back_office(ctx: A2ASessionContext) -> object:
        ledger = TaskLedger(ctx.store)
        async with ledger.track(ctx) as turn:
            result = await agent.run(ctx.message, ...)
            return turn.report(result)

``track`` records the task as working, each ``ctx.update`` line as its progress, a reported
``InputRequired`` as input-required with its question, a reported result as completed, and an
exception as failed. ``TaskLedger.tracked(handler)`` does the same around a whole handler.

The frontend wraps its delegation tool and installs the note::

    ledger = TaskLedger(store)
    agent = Agent(tools=[ledger.wrap(remote)], ...)
    ledger.install(session, evidence_check=True)

``wrap`` records each call as a submitted task, continues an open task instead of sending the
same request again, and returns the task's ledger entry as the tool result. ``install``
registers an ``llm_node`` that adds one note, built from the ledger, to every model request
(``model_settings.notes``). With ``evidence_check=True`` a reply sentence whose numbers and ids
the ledger and the run's own tool outputs do not back is held while a task is open.

Two cautions. The note is a request note, sent as a system message after the request's items and
never saved to history: it changes with the ledger, and a saved copy would freeze a state that is
already stale. The tool result carries the ledger entry, not the bare "running" text: the model
sees the task's state and latest progress as an observation tied to its own call.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
import uuid
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Collection, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol, TypeAlias, TypeVar

from .._generated.tool_report import (
    ToolOutcomeCancelled,
    ToolOutcomeCompleted,
    ToolOutcomeFailed,
    ToolOutcomeInputRequired,
    ToolOutcomeRejected,
    ToolOutcomeToolError,
    ToolOutcomeUpdate,
    ToolOutcomeValue,
    ToolReport,
)
from ..a2a import _ExpertTool
from ..llm import LLM, ChatChunk, ChatContext
from ..llm.tool_context import (
    Completed,
    Failed,
    InputRequired,
    RawFunctionTool,
    Rejected,
    Tool,
    Toolset,
    Working,
    function_tool,
)
from ..log import logger
from ..storage.context import Row, SqlValue
from ..types import FlushSentinel
from ..utils import aio
from ..voice import ModelSettings
from ..voice.events import RunContext
from .policy_plan import PERSON_STEP_TOOL, PlanProgress, PolicyPlan, ToolSucceeded

__all__ = [
    "HOLD_LINE",
    "LEDGER_TABLE",
    "TaskAnswered",
    "TaskAsked",
    "TaskCancelled",
    "TaskCompleted",
    "TaskEffect",
    "TaskEntry",
    "TaskEvent",
    "TaskFailed",
    "TaskLedger",
    "TaskLedgerError",
    "TaskProgressed",
    "TaskRequested",
    "TaskStarted",
    "TaskState",
    "ToolRan",
    "TrackedTurn",
    "backed_by",
    "render_entry",
    "render_note",
    "transition",
]

LEDGER_TABLE = "agent_task_ledger"
"""The table in the thread's database that holds the ledger."""

HOLD_LINE = "One moment."
"""What the frontend says when the evidence check held back a whole reply."""

TaskState = Literal["submitted", "working", "input-required", "completed", "failed", "cancelled"]
"""A task's lifecycle state. The last three are terminal: a terminal task cannot reopen."""

_TERMINAL: frozenset[str] = frozenset({"completed", "failed", "cancelled"})
_STATES: dict[str, TaskState] = {
    "submitted": "submitted",
    "working": "working",
    "input-required": "input-required",
    "completed": "completed",
    "failed": "failed",
    "cancelled": "cancelled",
}

# the frontend's key for a task whose A2A id it has not learned yet
_PENDING = "pending:"
# the key the delegation records on the frontend's call once the peer assigned a task id
_TASK_ID_EXTRA = "lk.delegation.task_id"
# how much of a result the ledger keeps as the one-line summary
_SUMMARY_CHARS = 200
# how much of a request, a question or a progress line the note shows
_LINE_CHARS = 120


class TaskLedgerError(ValueError):
    """An event the task's lifecycle refuses: reopening a terminal task, a question without
    text, or two different terminal outcomes."""


@dataclass(frozen=True)
class TaskEffect:
    """A tool the task ran: its name and when, and whether it writes. No arguments, no results."""

    tool: str
    at: float
    write: bool = False


@dataclass
class TaskEntry:
    """One ledger row."""

    task_id: str
    agent: str
    """The remote agent the task was delegated to: its stable id, or empty on the backend."""
    request: str
    """The delegation text; the caller's last turns follow it, one per line, when available."""
    state: TaskState = "submitted"
    question: str | None = None
    """The backend's question while the task is input-required; kept once answered."""
    agreed_input: str | None = None
    """The validated answer to the question, once given."""
    progress: str | None = None
    """The latest progress line only."""
    progress_at: float | None = None
    result: str | None = None
    """A one-line summary of the accepted output."""
    failure: str | None = None
    effects: list[TaskEffect] = field(default_factory=list)
    created_at: float = 0.0
    updated_at: float = 0.0
    original: str = ""
    """The delegation text as first sent, without caller turns or follow-ups."""

    @property
    def open(self) -> bool:
        return self.state not in _TERMINAL

    @property
    def pending_id(self) -> bool:
        """Whether the frontend recorded the task before the peer assigned its A2A id."""
        return self.task_id.startswith(_PENDING)

    @property
    def request_line(self) -> str:
        """The delegation text alone, without the caller's turns."""
        return self.original or self.request.split("\n", 1)[0]


@dataclass(frozen=True)
class TaskStarted:
    """The delegate claimed the task: it is working."""


@dataclass(frozen=True)
class TaskProgressed:
    """A progress line; recorded only while the task is working."""

    text: str


@dataclass(frozen=True)
class TaskAsked:
    """The delegate needs input: the task waits on ``question``."""

    question: str


@dataclass(frozen=True)
class TaskAnswered:
    """The person's validated answer to the open question; the task is working again."""

    text: str


@dataclass(frozen=True)
class TaskRequested:
    """A follow-up to the same task: more detail or a correction, appended to its request."""

    text: str


@dataclass(frozen=True)
class TaskCompleted:
    """The accepted output, as its one-line summary."""

    result: str


@dataclass(frozen=True)
class TaskFailed:
    failure: str


@dataclass(frozen=True)
class TaskCancelled:
    pass


@dataclass(frozen=True)
class ToolRan:
    """A tool the task ran; its name only."""

    tool: str
    write: bool = False


TaskEvent: TypeAlias = (
    TaskStarted
    | TaskProgressed
    | TaskAsked
    | TaskAnswered
    | TaskRequested
    | TaskCompleted
    | TaskFailed
    | TaskCancelled
    | ToolRan
)
"""What changes a ledger entry; ``transition`` applies one."""


# --- pure functions ---------------------------------------------------------------------


def transition(entry: TaskEntry, event: TaskEvent, *, now: float | None = None) -> TaskEntry:
    """``entry`` after ``event``, as a new value; ``entry`` itself is unchanged.

    The lifecycle: a task starts ``submitted``, is ``working`` once its delegate claims it, waits
    in ``input-required`` on a question and works again on the answer, and ends ``completed``,
    ``failed`` or ``cancelled``. A terminal task cannot reopen: a start, a question, an answer or
    a follow-up on it raises ``TaskLedgerError``, as does a second, different terminal outcome;
    the same outcome again, a late progress line or a late tool record changes nothing. Progress
    is recorded only while the task is working; elsewhere it is ignored. A question needs text.
    """
    at = time.time() if now is None else now
    same = replace(entry, effects=list(entry.effects))

    if not entry.open:
        if isinstance(event, TaskProgressed | ToolRan | TaskStarted):
            return same
        if isinstance(event, TaskCompleted) and entry.state == "completed":
            return same
        if isinstance(event, TaskFailed) and entry.state == "failed":
            return same
        if isinstance(event, TaskCancelled) and entry.state == "cancelled":
            return same
        raise TaskLedgerError(f"task {entry.task_id} is {entry.state}; it cannot take {event!r}")

    if isinstance(event, TaskStarted):
        return replace(same, state="working", updated_at=at)
    if isinstance(event, TaskProgressed):
        if entry.state != "working":
            return same
        return replace(same, progress=event.text, progress_at=at, updated_at=at)
    if isinstance(event, TaskAsked):
        if not event.question.strip():
            raise TaskLedgerError(f"task {entry.task_id}: input-required needs a question")
        return replace(same, state="input-required", question=event.question, updated_at=at)
    if isinstance(event, TaskAnswered):
        state: TaskState = "working" if entry.state == "input-required" else entry.state
        return replace(same, state=state, agreed_input=event.text, updated_at=at)
    if isinstance(event, TaskRequested):
        request = f"{entry.request}\n{event.text}" if entry.request else event.text
        return replace(same, request=request, updated_at=at)
    if isinstance(event, TaskCompleted):
        return replace(same, state="completed", result=event.result, updated_at=at)
    if isinstance(event, TaskFailed):
        return replace(same, state="failed", failure=event.failure, updated_at=at)
    if isinstance(event, TaskCancelled):
        return replace(same, state="cancelled", updated_at=at)
    same.effects.append(TaskEffect(tool=event.tool, at=at, write=event.write))
    return replace(same, updated_at=at)


def render_entry(entry: TaskEntry, *, now: float | None = None) -> str:
    """One line for the model: the task's id, agent, state and what it last reported."""
    at = time.time() if now is None else now
    who = f" ({entry.agent})" if entry.agent else ""
    head = f"task {entry.task_id}{who}: {entry.state}"
    if entry.state in ("submitted", "working"):
        line = f'{head} — "{_clip(entry.request_line)}"'
        if entry.progress is not None:
            ago = _ago(entry.progress_at, at)
            line += f'; latest: "{_clip(entry.progress)}"{ago}'
        return line
    if entry.state == "input-required":
        return (
            f'{head} — asks: "{_clip(entry.question or "")}" (for: "{_clip(entry.request_line)}")'
        )
    ago = _ago(entry.updated_at, at)
    if entry.state == "completed":
        return f'{head}{ago} — result: "{_clip(entry.result or "")}"'
    if entry.state == "failed":
        return f'{head}{ago} — "{_clip(entry.failure or "")}"'
    return f'{head}{ago} — "{_clip(entry.request_line)}"'


def render_note(
    entries: Sequence[TaskEntry], *, now: float, recent_seconds: float = 300, max_tasks: int = 8
) -> str:
    """The system note: open tasks with their state, question and latest progress, then tasks
    that ended in the last ``recent_seconds`` with their result or failure, newest first, at most
    ``max_tasks`` lines. Empty when there is nothing to say."""
    opened = [entry for entry in entries if entry.open]
    ended = [
        entry for entry in entries if not entry.open and entry.updated_at >= now - recent_seconds
    ]
    opened.sort(key=lambda entry: entry.created_at, reverse=True)
    ended.sort(key=lambda entry: entry.updated_at, reverse=True)
    shown = (opened + ended)[:max_tasks]
    if not shown:
        return ""
    lines = [render_entry(entry, now=now) for entry in shown]
    return (
        "Delegated tasks, from the shared task ledger (task ids are for tool calls only; never "
        "say them):\n- "
        + "\n- ".join(lines)
        + "\nSay only what these entries show. Do not state the outcome of a task that is not "
        "completed; if asked, give its latest progress."
    )


_FIRST_PERSON = re.compile(
    r"\b(i|i'm|i've|i'll|i'd|we|we're|we've|we'll|we'd|let me|myself|ourselves)\b", re.IGNORECASE
)
# a number or an id: any token with a digit in it, with its leading currency or hash sign
_SPECIFIC = re.compile(r"[#$€£]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d,])|[#$€£]?[A-Za-z]*\d[\w.\-/:]*")


def _specifics(sentence: str) -> list[str]:
    values = []
    for match in _SPECIFIC.finditer(sentence):
        token = match.group().lstrip("#$€£").rstrip(".,;:").lower().replace(",", "")
        if token:
            values.append(token)
    return values


def backed_by(sentence: str, evidence: str) -> bool:
    """Whether the numbers and ids in ``sentence`` appear in ``evidence``: at least two in three
    of them. A sentence with no number or id has nothing to back, and is not backed. A sentence in
    the first person, about the agent itself, is never backed: no record speaks for the agent."""
    if not evidence or _FIRST_PERSON.search(sentence):
        return False
    values = _specifics(sentence)
    if not values:
        return False
    seen = set(_specifics(evidence))
    found = sum(1 for value in values if value in seen)
    return found * 3 >= len(values) * 2


def _clip(text: str, limit: int = _LINE_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _ago(at: float | None, now: float) -> str:
    if at is None:
        return ""
    seconds = max(0, int(now - at))
    if seconds < 60:
        return f" ({seconds}s ago)"
    return f" ({seconds // 60}m ago)"


def _summary(output: object) -> str:
    text = output if isinstance(output, str) else _as_text(output)
    text = " ".join(text.split())
    return text[:_SUMMARY_CHARS]


def _as_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except TypeError:
        return str(value)


# --- the store --------------------------------------------------------------------------


class LedgerTransaction(Protocol):
    async def execute(self, sql: str, params: Sequence[SqlValue] | None = None) -> None: ...

    async def fetch(self, sql: str, params: Sequence[SqlValue] | None = None) -> list[Row]: ...


class LedgerStore(Protocol):
    """What the ledger needs of a store: ``ctx.store`` and a session's ``ContextStore`` fit."""

    def independent_transaction(self) -> AbstractAsyncContextManager[LedgerTransaction]: ...


_CREATE = (
    f"CREATE TABLE IF NOT EXISTS {LEDGER_TABLE} ("
    "task_id TEXT PRIMARY KEY, agent TEXT NOT NULL, request TEXT NOT NULL, "
    "state TEXT NOT NULL, question TEXT, agreed_input TEXT, progress TEXT, progress_at REAL, "
    "result TEXT, failure TEXT, effects TEXT NOT NULL, created_at REAL NOT NULL, "
    "updated_at REAL NOT NULL, original TEXT NOT NULL DEFAULT '', "
    "version INTEGER NOT NULL DEFAULT 0, applied TEXT NOT NULL DEFAULT '[]')"
)
_COLUMNS = (
    "task_id, agent, request, state, question, agreed_input, progress, progress_at, result, "
    "failure, effects, created_at, updated_at, original"
)
_SELECT = f"SELECT {_COLUMNS} FROM {LEDGER_TABLE}"
_UPSERT = f"INSERT OR REPLACE INTO {LEDGER_TABLE} ({_COLUMNS}) VALUES ({', '.join('?' * 14)})"
_SELECT_VERSIONED = f"SELECT {_COLUMNS}, version, applied FROM {LEDGER_TABLE}"
# A write lands only on the version it was computed from; the writer then looks for its token.
_INSERT_NEW = (
    f"INSERT OR IGNORE INTO {LEDGER_TABLE} ({_COLUMNS}, version, applied) "
    f"VALUES ({', '.join('?' * 16)})"
)
_UPDATE_IF = (
    f"UPDATE {LEDGER_TABLE} SET agent = ?, request = ?, state = ?, question = ?, "
    "agreed_input = ?, progress = ?, progress_at = ?, result = ?, failure = ?, effects = ?, "
    "created_at = ?, updated_at = ?, original = ?, version = ?, applied = ? "
    "WHERE task_id = ? AND version = ?"
)
# How many write tokens a row keeps, and how often a contended write is tried again.
_APPLIED_TOKENS = 32
_WRITE_ATTEMPTS = 8
_DELETE = f"DELETE FROM {LEDGER_TABLE} WHERE task_id = ?"
_DELETE_IF_LANDED = (
    f"DELETE FROM {LEDGER_TABLE} WHERE task_id = ? AND EXISTS (SELECT 1 FROM {LEDGER_TABLE} "
    "WHERE task_id = ? AND instr(applied, ?) > 0)"
)


def _row(entry: TaskEntry) -> list[SqlValue]:
    effects = json.dumps(
        [{"tool": effect.tool, "at": effect.at, "write": effect.write} for effect in entry.effects]
    )
    return [
        entry.task_id,
        entry.agent,
        entry.request,
        entry.state,
        entry.question,
        entry.agreed_input,
        entry.progress,
        entry.progress_at,
        entry.result,
        entry.failure,
        effects,
        entry.created_at,
        entry.updated_at,
        entry.original,
    ]


def _text(value: SqlValue) -> str | None:
    return None if value is None else str(value)


def _number(value: SqlValue) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _entry(row: Row) -> TaskEntry:
    effects: list[TaskEffect] = []
    for item in json.loads(_text(row[10]) or "[]"):
        if isinstance(item, dict) and isinstance(item.get("tool"), str):
            at = item.get("at")
            effects.append(
                TaskEffect(
                    tool=item["tool"],
                    at=float(at) if isinstance(at, int | float) else 0.0,
                    write=bool(item.get("write", False)),
                )
            )
    return TaskEntry(
        task_id=_text(row[0]) or "",
        agent=_text(row[1]) or "",
        request=_text(row[2]) or "",
        state=_STATES.get(_text(row[3]) or "", "submitted"),
        question=_text(row[4]),
        agreed_input=_text(row[5]),
        progress=_text(row[6]),
        progress_at=_number(row[7]),
        result=_text(row[8]),
        failure=_text(row[9]),
        effects=effects,
        created_at=_number(row[11]) or 0.0,
        updated_at=_number(row[12]) or 0.0,
        original=_text(row[13]) or "",
    )


def _versioned(row: Row) -> tuple[TaskEntry, int, list[str]]:
    """The entry of a ``_SELECT_VERSIONED`` row, its version and its write tokens."""
    version = row[14]
    tokens = json.loads(_text(row[15]) or "[]")
    return (
        _entry(row),
        int(version) if isinstance(version, int) else 0,
        [t for t in tokens if isinstance(t, str)],
    )


_Output = TypeVar("_Output")


class TaskLedger:
    """The ledger over one thread's store.

    Reads and writes each run in their own independent transaction, so an entry commits even
    when the turn around it is interrupted or rolled back. A transaction reads committed rows and
    applies its writes when it ends, so a read-modify-write (``apply``, ``adopt``) is a
    conditional write: it lands only on the row version it read, and a writer that lost the race
    reads the row again and reapplies its event.
    """

    def __init__(
        self,
        store: LedgerStore,
        *,
        plans: bool | Literal["required"] = False,
        plan: PolicyPlan | Callable[[], PolicyPlan | None] | None = None,
    ) -> None:
        """Args:
        store: The thread's store, ``ctx.store`` or a session's ``ContextStore``.
        plans: Track the procedure being followed (``policy_plan``) beside the tasks: the plans
            the delegate writes with ``plan_tool``, the tools that succeeded and the steps the
            person did. Its events live in this thread's store only. ``"required"`` makes the
            delegate write a plan: after ``require_plan(situation)``, the delegate's model from
            ``plan_llm`` forces ``write_plan`` until the situation has a plan.
        plan: A prepared ``PolicyPlan``, or a function returning the latest one; implies
            ``plans``. A plan the delegate writes for a situation replaces the prepared one.
        """
        self._store = store
        self._table_ready = False
        self._background = _Background()
        # the delegation calls running in this process, each with the entry it is on
        self._live: set[_CallWatcher] = set()
        self.plan_progress: PlanProgress | None = (
            PlanProgress(store, plan, required=plans == "required")
            if plans or plan is not None
            else None
        )
        self._person_tool = False

    async def _ensure_table(self) -> None:
        # a transaction reads only what was committed before its first write, so the table is
        # created in its own transaction before anything reads it
        if self._table_ready:
            return
        async with self._store.independent_transaction() as tx:
            await tx.execute(_CREATE)
        self._table_ready = True

    async def read(self) -> list[TaskEntry]:
        """Every entry, oldest first."""
        await self._ensure_table()
        async with self._store.independent_transaction() as tx:
            rows = await tx.fetch(f"{_SELECT} ORDER BY created_at, task_id")
        return [_entry(row) for row in rows]

    async def get(self, task_id: str) -> TaskEntry | None:
        await self._ensure_table()
        async with self._store.independent_transaction() as tx:
            rows = await tx.fetch(f"{_SELECT} WHERE task_id = ?", [task_id])
        return _entry(rows[0]) if rows else None

    async def write(self, entry: TaskEntry) -> None:
        """Insert or replace one entry as it is."""
        await self._ensure_table()
        async with self._store.independent_transaction() as tx:
            await tx.execute(_UPSERT, _row(entry))

    async def apply(
        self, task_id: str, event: TaskEvent, *, default: TaskEntry | None = None
    ) -> TaskEntry:
        """Read the entry, apply ``event`` and write the result on the version read.

        An unknown task raises ``KeyError`` unless ``default`` supplies the entry to start from.
        """
        await self._ensure_table()
        token = uuid.uuid4().hex
        for _ in range(_WRITE_ATTEMPTS):
            now = time.time()
            async with self._store.independent_transaction() as tx:
                rows = await tx.fetch(f"{_SELECT_VERSIONED} WHERE task_id = ?", [task_id])
            version: int | None = None
            tokens: list[str] = []
            if rows:
                entry, version, tokens = _versioned(rows[0])
                if token in tokens:
                    return entry
            elif default is not None:
                entry = replace(default, task_id=task_id)
                if not entry.created_at:
                    entry.created_at = now
            else:
                raise KeyError(task_id)
            entry = transition(entry, event, now=now)
            await self._write_if(entry, version, tokens, token)
        # the last write may have landed
        async with self._store.independent_transaction() as tx:
            rows = await tx.fetch(f"{_SELECT_VERSIONED} WHERE task_id = ?", [task_id])
        if rows and token in _versioned(rows[0])[2]:
            return _versioned(rows[0])[0]
        raise TaskLedgerError(f"task {task_id} kept changing; {type(event).__name__} not recorded")

    async def _write_if(
        self,
        entry: TaskEntry,
        version: int | None,
        tokens: list[str],
        token: str,
        *,
        replaces: str | None = None,
    ) -> None:
        """Write ``entry`` with ``token`` if its row is still at ``version`` (``None``: absent).

        With ``replaces``, the same batch deletes that row, but only once this write landed, so
        the move commits whole or not at all."""
        applied = json.dumps([*tokens, token][-_APPLIED_TOKENS:])
        async with self._store.independent_transaction() as tx:
            if version is None:
                await tx.execute(_INSERT_NEW, [*_row(entry), 1, applied])
            else:
                await tx.execute(
                    _UPDATE_IF, [*_row(entry)[1:], version + 1, applied, entry.task_id, version]
                )
            if replaces is not None:
                await tx.execute(_DELETE_IF_LANDED, [replaces, entry.task_id, token])

    async def adopt(self, pending_id: str, task_id: str) -> TaskEntry | None:
        """Give the frontend's pending entry the task id its peer assigned.

        When the delegate already recorded the task under that id, its lifecycle fields win and
        the pending entry's request, agent and creation time are kept; the pending row goes away.
        Returns the entry now under ``task_id``, or ``None`` when neither row exists.
        """
        await self._ensure_table()
        token = uuid.uuid4().hex
        for _ in range(_WRITE_ATTEMPTS):
            async with self._store.independent_transaction() as tx:
                rows = await tx.fetch(
                    f"{_SELECT_VERSIONED} WHERE task_id IN (?, ?)", [pending_id, task_id]
                )
            found = {
                row_entry.task_id: (row_entry, version, tokens)
                for row_entry, version, tokens in map(_versioned, rows)
            }
            pending = found.get(pending_id)
            recorded = found.get(task_id)
            if recorded is not None and token in recorded[2]:
                if pending is not None:
                    async with self._store.independent_transaction() as tx:
                        await tx.execute(_DELETE, [pending_id])
                return recorded[0]
            if pending is None:
                return recorded[0] if recorded is not None else None
            first = pending[0]
            if recorded is None:
                merged = replace(first, task_id=task_id, effects=list(first.effects))
                version: int | None = None
                tokens: list[str] = []
            else:
                kept, version, tokens = recorded
                merged = replace(
                    kept,
                    request=first.request
                    if len(first.request) >= len(kept.request)
                    else kept.request,
                    agent=first.agent or kept.agent,
                    original=first.original or kept.original,
                    created_at=min(first.created_at, kept.created_at)
                    or max(first.created_at, kept.created_at),
                    effects=list(kept.effects),
                )
            await self._write_if(merged, version, tokens, token, replaces=pending_id)
        async with self._store.independent_transaction() as tx:
            rows = await tx.fetch(f"{_SELECT_VERSIONED} WHERE task_id = ?", [task_id])
        if rows and token in _versioned(rows[0])[2]:
            return _versioned(rows[0])[0]
        raise TaskLedgerError(f"task {task_id} kept changing; the pending entry was not adopted")

    # --- the plan ---------------------------------------------------------------------------

    def _progress(self) -> PlanProgress:
        if self.plan_progress is None:
            raise RuntimeError("this ledger tracks no plan; construct it with plans=True")
        return self.plan_progress

    def plan_tool(self, tools: Collection[str]) -> Tool:
        """The ``write_plan`` tool for the delegate: ``Agent(tools=[*tools, ledger.plan_tool(names)])``.
        ``tools`` names the delegate's tools a step may name."""
        return self._progress().plan_tool(tools)

    async def require_plan(self, situation: str) -> None:
        """Name the situation of the delegate's next run. With ``plans="required"`` and no plan
        for it in the thread, that run's requests force ``write_plan`` (``plan_llm``), and the plan
        is recorded under ``situation``; with ``plans=True`` it only names it."""
        await self._progress().require(situation)

    def plan_llm(self, llm: LLM) -> LLM:
        """The delegate's model: ``Agent(llm=ledger.plan_llm(model), ...)``. With
        ``plans="required"`` it forces ``write_plan`` while the required plan is missing, at most
        twice per situation; otherwise it is ``llm``."""
        return self._progress().forcing_llm(llm)

    def person_step_tool(self) -> Tool:
        """The ``record_step`` tool for the frontend, which hears the person report a step they
        did; the frontend's note then tells it to call the tool."""
        self._person_tool = True
        return self._progress().person_step_tool()

    async def plan_note(self) -> str:
        """The procedure in progress, from a fresh read: each active procedure with its done and
        remaining steps and the transfer conditions; empty when nothing is planned. The delegate
        puts it on its request (an ``Agent.run`` has no request notes)."""
        if self.plan_progress is None:
            return ""
        tracker = await self.plan_progress.load()
        return tracker.render(person_tool=PERSON_STEP_TOOL if self._person_tool else None)

    async def flush(self) -> None:
        """Wait for the background reads ``install`` started."""
        await self._background.settled()

    async def aclose(self) -> None:
        """Cancel and join the background reads ``install`` started."""
        await self._background.aclose()

    # --- the delegate's side --------------------------------------------------------------

    @asynccontextmanager
    async def track(
        self,
        ctx: TurnLike,
        *,
        agent: str = "",
        write_tools: Collection[str] = (),
        plan_steps: bool = True,
    ) -> AsyncIterator[TrackedTurn]:
        """Record a backend turn on its task.

        On entry the task is working, created from ``ctx.task_id`` and ``ctx.message`` when the
        frontend never recorded it; a task that waited on a question takes this turn's message as
        its answer. While the turn runs, each ``ctx.update`` line is its progress. On exit, what
        the turn gave ``turn.report`` decides the outcome: ``InputRequired`` or a run that asks a
        question makes the task input-required with that question; any other output completes it
        with a one-line summary; an exception fails it with the error's type and message, and is
        re-raised. A turn that reports nothing leaves the task working: the frontend records the
        outcome it receives. Tool calls a reported run made are recorded as effects, by name;
        those in ``write_tools`` as writes. A call that approval held (it asked, or a check of
        the answer held it) is not an effect. A turn without a task id is not tracked. With a
        plan tracked and ``plan_steps``, each call of the reported run whose output is not an
        error is recorded as a tool that succeeded; pass ``plan_steps=False`` when the turn
        records its tools' results itself.
        """
        task_id = ctx.task_id
        turn = TrackedTurn(self, task_id, write_tools=frozenset(write_tools), plan_steps=plan_steps)
        if task_id is None:
            yield turn
            return

        message = ctx.message.text_content or ""
        await self._claim(task_id, agent=agent, message=message)
        original_update = ctx.update

        async def update(text: str) -> None:
            await self._note(task_id, TaskProgressed(text))
            await original_update(text)

        # the instance attribute shadows the method for this turn only
        setattr(ctx, "update", update)  # noqa: B010
        try:
            yield turn
        except asyncio.CancelledError:
            await self._note(task_id, TaskCancelled())
            raise
        except GeneratorExit:
            raise
        except BaseException as e:
            await self._note(task_id, TaskFailed(f"{type(e).__name__}: {e}"))
            raise
        finally:
            setattr(ctx, "update", original_update)  # noqa: B010
        await turn._settle()

    def tracked(
        self, handler: Callable[[Any], Awaitable[_Output]]
    ) -> Callable[[Any], Awaitable[_Output]]:
        """``track`` around a whole ``a2a_session`` handler, reporting what it returns.

        The handler's ``ctx.store`` is the store this ledger must be built on; construct the
        ledger per turn (``TaskLedger(ctx.store).tracked(...)`` inside a thin handler) or pass
        a store that spans turns.
        """

        async def run(ctx: Any) -> _Output:
            async with self.track(ctx) as turn:
                return turn.report(await handler(ctx))

        return run

    async def _claim(self, task_id: str, *, agent: str, message: str) -> None:
        now = time.time()
        default = TaskEntry(
            task_id=task_id, agent=agent, request=message, created_at=now, original=message
        )
        entry = await self.get(task_id)
        if entry is None:
            # the frontend may hold the task under a pending id: the same request, not ended
            for pending in await self.read():
                if (
                    pending.pending_id
                    and pending.open
                    and _normalized(pending.request_line) == _normalized(message)
                ):
                    adopted = await self.adopt(pending.task_id, task_id)
                    entry = adopted if adopted is not None else None
                    break
        if entry is not None and entry.state == "input-required":
            await self._note(task_id, TaskAnswered(message))
        await self.apply(task_id, TaskStarted(), default=default)

    async def _claimed_row(self, pending: TaskEntry) -> TaskEntry | None:
        """The row a delegate moved ``pending`` to when it claimed it: the newest open row of the
        same agent with the same original request, no longer under a pending id."""
        wanted = _normalized(pending.request_line)
        rows = [
            row
            for row in await self.read()
            if not row.pending_id
            and row.open
            and row.agent == pending.agent
            and _normalized(row.request_line) == wanted
        ]
        return max(rows, key=lambda row: row.created_at) if rows else None

    async def _note(self, task_id: str, event: TaskEvent) -> None:
        """Apply an event the flow must survive: a refused or failed write is logged."""
        try:
            await self.apply(task_id, event)
        except (TaskLedgerError, KeyError):
            # the event's text can hold the caller's details: log its kind only
            logger.warning(
                "task ledger refused an event",
                extra={"taskId": task_id, "event": type(event).__name__},
            )
        except Exception:
            logger.exception("task ledger write failed", extra={"taskId": task_id})

    # --- the caller's side ----------------------------------------------------------------

    def wrap(self, remote: RemoteLike, *, recent_caller_turns: int = 3) -> Toolset:
        """``remote.as_tool()`` with the ledger around its delegation tool.

        Each call records a submitted task with the request and the caller's last
        ``recent_caller_turns`` user turns, verbatim. A call that repeats an open task of the
        same remote continues that task: the texts match once whitespace and case are folded,
        or the new text starts with "continue". The continuation passes the task's id to the
        remote tool, which the framework treats as a follow-up on that task; while the peer's
        id is still unknown the request is sent as new work under the same ledger entry. The
        tool result is the task's ledger entry, then the remote's own words.
        """
        return _LedgerToolset(self, remote, recent_caller_turns)

    def install(self, session: NodeHost, *, evidence_check: bool = False) -> None:
        """Register the session's ``llm_node``: the note on every request, and the check.

        The note is built from the latest ledger read. A read runs in the background after each
        request so it never delays a reply; when the last history item is a tool result the read
        happens first, since a delegation just answered. The note goes in ``model_settings.notes``:
        sent after the request's items, never saved.

        With ``evidence_check``, while any task is open each reply sentence that is not a question
        and whose numbers or ids are not ``backed_by`` the ledger's results, progress and questions
        together with the run's own tool outputs is held back and logged. A reply held in full
        becomes ``HOLD_LINE``. Sentences without numbers or ids are not checked.
        """
        latest: list[TaskEntry] = []
        plan_text = ""

        async def refresh() -> None:
            nonlocal latest, plan_text
            try:
                latest = await self.read()
                plan_text = await self.plan_note()
            except Exception as e:  # a failed read must never break a reply
                logger.warning(
                    "task ledger not read for the note",
                    extra={"error": f"{type(e).__name__}: {e}"},
                )

        async def llm_node(
            ctx: RunContext[Any],
            chat_ctx: ChatContext,
            tools: list[Tool],
            model_settings: ModelSettings,
        ) -> AsyncIterator[ChatChunk | str | FlushSentinel]:
            items = chat_ctx.items
            if items and items[-1].type == "function_call_output":
                await refresh()
            else:
                self._background.spawn(refresh())
            entries = latest
            now = time.time()
            note = render_note(entries, now=now)
            if note:
                model_settings.notes.append(note)
            if plan_text:
                model_settings.notes.append(plan_text)

            stream = _chunks(session.default.llm_node(ctx, chat_ctx, tools, model_settings))
            if not evidence_check or not any(entry.open for entry in entries):
                async for chunk in stream:
                    yield chunk
                return

            guard = _EvidenceGuard(_evidence(entries, items))
            async for chunk in stream:
                if isinstance(chunk, str):
                    text = guard.feed(chunk)
                    if text:
                        yield text
                    continue
                if isinstance(chunk, FlushSentinel):
                    rest = guard.flush()
                    if rest:
                        yield rest
                    yield chunk
                    continue
                delta = chunk.delta
                if delta is None or not delta.content:
                    yield chunk
                    continue
                text = guard.feed(delta.content)
                if not text and not delta.tool_calls:
                    continue
                yield chunk.model_copy(update={"delta": delta.model_copy(update={"content": text})})
            rest = guard.flush()
            if rest:
                yield rest
            if guard.held and not guard.said:
                yield HOLD_LINE

        session.llm_node(llm_node)


class TurnLike(Protocol):
    """What ``track`` needs of an ``A2ASessionContext``."""

    task_id: str | None
    message: Any

    def update(self, text: str) -> Awaitable[None]: ...


class RemoteLike(Protocol):
    """What ``wrap`` needs of a ``RemoteAgent``."""

    @property
    def id(self) -> str: ...

    def as_tool(self) -> Toolset: ...


class DefaultNodes(Protocol):
    def llm_node(
        self,
        ctx: RunContext[Any],
        chat_ctx: ChatContext,
        tools: list[Tool],
        model_settings: ModelSettings,
    ) -> object: ...


class NodeHost(Protocol):
    """What ``install`` needs of a ``VoiceSession``."""

    @property
    def default(self) -> DefaultNodes: ...

    def llm_node(self, f: Any) -> Any: ...


class TrackedTurn:
    """What ``track`` yields: where the turn reports its output and the tools it ran."""

    def __init__(
        self,
        ledger: TaskLedger,
        task_id: str | None,
        *,
        write_tools: frozenset[str],
        plan_steps: bool = True,
    ):
        self._ledger = ledger
        self._plan_steps = plan_steps
        self.task_id = task_id
        self._write_tools = write_tools
        self._output: object = None
        self._reported = False
        self._tools: list[tuple[str, bool]] = []

    def report(self, output: _Output) -> _Output:
        """Record what the turn returns and hand it back unchanged: ``return turn.report(...)``."""
        self._output = output
        self._reported = True
        return output

    def tool_ran(self, name: str, *, write: bool | None = None) -> None:
        """Record a tool the task ran, when the turn drives tools itself."""
        self._tools.append((name, write if write is not None else name in self._write_tools))

    async def _settle(self) -> None:
        if self.task_id is None:
            return
        for name, write in self._tools:
            await self._ledger._note(self.task_id, ToolRan(name, write=write))
        if not self._reported:
            return
        output = self._output
        for name in _run_tools(output):
            await self._ledger._note(self.task_id, ToolRan(name, write=name in self._write_tools))
        progress = self._ledger.plan_progress
        if progress is not None and self._plan_steps:
            for name, result in _succeeded_tools(output):
                try:
                    await progress.record(ToolSucceeded(name, result))
                except Exception:
                    logger.exception("plan progress write failed", extra={"taskId": self.task_id})
        event = _outcome_event(output)
        if event is not None:
            await self._ledger._note(self.task_id, event)


def _outcome_event(output: object) -> TaskEvent | None:
    """The ledger event a backend turn's output means."""
    if isinstance(output, InputRequired):
        return TaskAsked(output.question)
    if isinstance(output, Completed):
        return TaskCompleted(_summary(output.value))
    if isinstance(output, Failed):
        return TaskFailed(output.error)
    if isinstance(output, Rejected):
        return TaskFailed(f"rejected: {output.reason}")
    if isinstance(output, Working):
        return TaskProgressed(output.message) if output.message else None
    status = getattr(output, "status", None)
    if status == "input_required":
        return TaskAsked(str(getattr(output, "question", "")))
    if status == "completed":
        return TaskCompleted(_summary(getattr(output, "output", "")))
    if status == "no_output":
        return None
    return TaskCompleted(_summary(output))


def _run_tools(output: object) -> list[str]:
    """The names of the tool calls a run result recorded, when ``output`` is one; a call that
    approval held is left out."""
    new_messages = getattr(output, "new_messages", None)
    if not callable(new_messages):
        return []
    try:
        items = new_messages()
    except Exception:
        return []
    if not isinstance(items, list | tuple):
        return []
    names = []
    for item in items:
        if getattr(item, "type", None) == "function_call":
            name = getattr(item, "name", None)
            if isinstance(name, str) and not _held_for_approval(item):
                names.append(name)
    return names


def _succeeded_tools(output: object) -> list[tuple[str, str]]:
    """The run's calls that ran and whose output is not an error, in order: name and output."""
    new_messages = getattr(output, "new_messages", None)
    if not callable(new_messages):
        return []
    try:
        items = new_messages()
    except Exception:
        return []
    if not isinstance(items, list | tuple):
        return []
    failed = {
        getattr(item, "call_id", None)
        for item in items
        if getattr(item, "type", None) == "function_call_output"
        and getattr(item, "is_error", False)
    }
    answered = {
        getattr(item, "call_id", None): str(getattr(item, "output", "") or "")
        for item in items
        if getattr(item, "type", None) == "function_call_output"
    }
    names: list[tuple[str, str]] = []
    for item in items:
        if getattr(item, "type", None) != "function_call" or _held_for_approval(item):
            continue
        call_id = getattr(item, "call_id", None)
        name = getattr(item, "name", None)
        if isinstance(name, str) and call_id in answered and call_id not in failed:
            names.append((name, answered[call_id]))
    return names


def _held_for_approval(call: object) -> bool:
    """A call whose body never ran: it asked for approval, or a check of the answer held it."""
    extra = getattr(call, "extra", None)
    if not isinstance(extra, dict):
        return False
    if extra.get("lk.approval") == "asked":
        return True
    check = extra.get("lk.approval_check")
    return check is not None and check != "agreed"


# --- the caller's tool ------------------------------------------------------------------


class _LedgerToolset(Toolset):
    """The remote's toolset with its delegation tool replaced by the ledger's."""

    def __init__(self, ledger: TaskLedger, remote: RemoteLike, recent_caller_turns: int) -> None:
        self._ledger = ledger
        self._remote = remote
        self._recent = recent_caller_turns
        self._inner = remote.as_tool()
        self._tool: _LedgerTool | None = None
        self._cancels: dict[str, _LedgerCancelTool] = {}
        super().__init__(id=f"{self._inner.id}:ledger")

    def _toolset_dependencies(self) -> Sequence[Toolset]:
        return [self._inner]

    @property
    def tools(self) -> Sequence[Tool | Toolset]:
        inner = list(self._inner.tools)
        expert: RawFunctionTool[..., object] | None = next(
            (tool for tool in inner if isinstance(tool, _ExpertTool)), None
        )
        if expert is None:
            expert = next(
                (
                    tool
                    for tool in inner
                    if isinstance(tool, RawFunctionTool)
                    and not tool.info.name.startswith("cancel_")
                ),
                None,
            )
        if expert is None:
            return []
        if self._tool is None or self._tool._expert is not expert:
            self._tool = _LedgerTool(self._ledger, self._remote, expert, self._recent)
        others: list[Tool | Toolset] = []
        for tool in inner:
            if tool is expert:
                continue
            if isinstance(tool, RawFunctionTool) and tool.info.name.startswith("cancel_"):
                cancel = self._cancels.get(tool.info.name)
                if cancel is None or cancel._inner is not tool:
                    cancel = self._cancels[tool.info.name] = _LedgerCancelTool(self._ledger, tool)
                others.append(cancel)
            else:
                others.append(tool)
        return [self._tool, *others]


class _LedgerTool(_ExpertTool):
    """The delegation tool with the ledger around each call."""

    def __init__(
        self,
        ledger: TaskLedger,
        remote: RemoteLike,
        expert: RawFunctionTool[..., object],
        recent_caller_turns: int,
    ) -> None:
        tool = function_tool(self._invoke, raw_schema=expert.info.raw_schema)
        RawFunctionTool.__init__(self, tool._func, tool.info)
        self._ledger = ledger
        self._remote = remote
        self._expert = expert
        self._recent = recent_caller_turns

    @property
    def remote_id(self) -> str:
        return self._remote.id

    async def _call(self, ctx: object, arguments: dict[str, object]) -> object:
        """The remote tool's own body, with the context it is given."""
        result = self._expert(ctx, arguments)
        return await result if inspect.isawaitable(result) else result

    async def _invoke(self, ctx: RunContext[Any], raw_arguments: dict[str, object]) -> object:
        ledger = self._ledger
        request = _request_text(raw_arguments)
        explicit = raw_arguments.get("task_id")
        arguments = dict(raw_arguments)
        try:
            entries = await ledger.read()
        except Exception:
            logger.exception("task ledger not read before a delegation; the call runs untracked")
            return await self._call(ctx, raw_arguments)

        match = _continuation(entries, agent=self._remote.id, request=request, explicit=explicit)
        if match is not None and match.pending_id:
            # without the peer's task id the call cannot name the task, so it starts new work
            match = None
        if match is None:
            call_id = _call_id(ctx)
            entry = TaskEntry(
                task_id=f"{_PENDING}{call_id}",
                agent=self._remote.id,
                request=_with_caller_turns(request, ctx, self._recent),
                created_at=time.time(),
                updated_at=time.time(),
                original=request,
            )
            await ledger.write(entry)
        else:
            follow_up = (
                TaskAnswered(request) if match.state == "input-required" else TaskRequested(request)
            )
            entry = await ledger.apply(match.task_id, follow_up)
            if not entry.pending_id and explicit is None:
                arguments["task_id"] = entry.task_id

        watcher = _CallWatcher(ledger, entry)
        # A follow-up to a task whose original call is still running is handed to that call; this
        # call's reply only acknowledges the hand-over, and the original call records the outcome.
        forwarded = match is not None and any(
            live.entry.task_id == match.task_id for live in ledger._live
        )
        observed = _ObservedContext(ctx, watcher)
        ledger._live.add(watcher)
        try:
            report = await self._call(observed, arguments)
        except asyncio.CancelledError:
            # the local wait stopped; the remote work, and its ledger entry, go on
            raise
        except Exception as e:
            if not forwarded:
                await watcher.adopt_id(ctx)
                await watcher.note(TaskFailed(f"{type(e).__name__}: {e}"))
            raise
        finally:
            ledger._live.discard(watcher)
        if forwarded:
            return _with_entry(report, await ledger.get(entry.task_id) or watcher.entry)
        await watcher.adopt_id(ctx)
        event = _report_event(report)
        if event is not None:
            await watcher.note(event)
        return _with_entry(report, watcher.entry)


# The runtime's reply when the frontend model's cancel is confirmed: the task's observed state
# is cancelled. A refused or unconfirmed cancel leaves the ledger entry as it is.
_CANCEL_CONFIRMED = "The task is cancelled; it has stopped."


class _LedgerCancelTool(RawFunctionTool[..., object]):
    """The remote's cancel tool, recording a confirmed cancellation on the ledger."""

    def __init__(self, ledger: TaskLedger, inner: RawFunctionTool[..., object]) -> None:
        tool = function_tool(self._invoke, raw_schema=inner.info.raw_schema)
        super().__init__(tool._func, tool.info)
        self._ledger = ledger
        self._inner = inner

    async def _invoke(self, ctx: RunContext[Any], raw_arguments: dict[str, object]) -> object:
        result = self._inner(ctx, raw_arguments)
        report = await result if inspect.isawaitable(result) else result
        task_id = raw_arguments.get("task_id")
        outcome = report.outcome if isinstance(report, ToolReport) else None
        if (
            isinstance(task_id, str)
            and isinstance(outcome, ToolOutcomeValue)
            and outcome.text == _CANCEL_CONFIRMED
        ):
            await self._ledger._note(task_id, TaskCancelled())
        return report


class _Background:
    """Short writes and reads that outlive the call that started them, owned and awaitable."""

    def __init__(self) -> None:
        self._tasks = aio.TaskSet()
        self._running: set[asyncio.Task[None]] = set()

    def spawn(self, aw: Awaitable[None]) -> None:
        if self._tasks.closed:
            if inspect.iscoroutine(aw):
                aw.close()
            return
        task = self._tasks.spawn(aw)
        self._running.add(task)
        task.add_done_callback(self._running.discard)

    async def settled(self) -> None:
        """Wait for everything spawned so far; a failure was logged by its task."""
        while self._running:
            await asyncio.gather(*self._running, return_exceptions=True)

    async def aclose(self) -> None:
        await self._tasks.aclose()


class _CallWatcher:
    """The ledger entry one delegation call is on, kept current as the call reports."""

    def __init__(self, ledger: TaskLedger, entry: TaskEntry) -> None:
        self._ledger = ledger
        self.entry = entry
        self._pending = _Background()

    async def note(self, event: TaskEvent) -> None:
        try:
            try:
                self.entry = await self._ledger.apply(self.entry.task_id, event)
            except KeyError:
                # the delegate may have claimed the pending row under the peer's task id
                moved = (
                    await self._ledger._claimed_row(self.entry) if self.entry.pending_id else None
                )
                if moved is None:
                    raise
                self.entry = await self._ledger.apply(moved.task_id, event)
        except (TaskLedgerError, KeyError):
            logger.warning(
                "task ledger refused an event",
                extra={"taskId": self.entry.task_id, "event": type(event).__name__},
            )
        except Exception:
            logger.exception("task ledger write failed", extra={"taskId": self.entry.task_id})

    async def progress(self, text: str) -> None:
        """A progress line from the remote: the task is working, whoever recorded it."""
        if self.entry.state == "submitted":
            await self.note(TaskStarted())
        await self.note(TaskProgressed(text))

    def note_later(self, event: TaskEvent) -> None:
        """``note`` from a synchronous report path."""
        self._pending.spawn(self.note(event))

    async def adopt_id(self, ctx: RunContext[Any]) -> None:
        """Take the A2A task id the delegation recorded on the call, once it is known."""
        await self._pending.settled()
        if not self.entry.pending_id:
            return
        extra = getattr(getattr(ctx, "function_call", None), "extra", None)
        task_id = extra.get(_TASK_ID_EXTRA) if isinstance(extra, dict) else None
        if not isinstance(task_id, str) or not task_id:
            return
        try:
            adopted = await self._ledger.adopt(self.entry.task_id, task_id)
        except Exception:
            logger.exception("task ledger could not adopt the task id", extra={"taskId": task_id})
            return
        if adopted is not None:
            self.entry = adopted


class _ObservedContext:
    """The ``RunContext`` the remote tool runs with: every attribute is the real context's, and
    the progress, questions and running fact that pass through are recorded on the ledger."""

    def __init__(self, inner: RunContext[Any], watcher: _CallWatcher) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_watcher", watcher)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value: object) -> None:
        setattr(self._inner, name, value)

    def update(self, message: str, *, silent: bool = False) -> Awaitable[None]:
        inner: RunContext[Any] = self._inner
        watcher: _CallWatcher = self._watcher

        async def recorded() -> None:
            await watcher.adopt_id(inner)
            await watcher.progress(message)
            await inner.update(message, silent=silent)

        return recorded()

    def _tool_update(self, report: ToolReport) -> None:
        inner: RunContext[Any] = self._inner
        watcher: _CallWatcher = self._watcher
        outcome = report.outcome
        if isinstance(outcome, ToolOutcomeInputRequired):
            watcher.note_later(TaskAsked(outcome.question))
        elif isinstance(outcome, ToolOutcomeUpdate):
            # the running fact: the entry first, the framework's own words after it
            line = render_entry(watcher.entry)
            report = replace(report, outcome=replace(outcome, message=f"{line}\n{outcome.message}"))
        inner._tool_update(report)


def _request_text(raw_arguments: dict[str, object]) -> str:
    request = raw_arguments.get("request")
    if isinstance(request, str):
        return request
    business = {key: value for key, value in raw_arguments.items() if key != "task_id"}
    return json.dumps(business, ensure_ascii=False, sort_keys=True, default=str)


def _call_id(ctx: RunContext[Any]) -> str:
    call = getattr(ctx, "function_call", None)
    call_id = getattr(call, "call_id", None) if call is not None else None
    return call_id if isinstance(call_id, str) and call_id else f"{time.time_ns()}"


def _with_caller_turns(request: str, ctx: RunContext[Any], count: int) -> str:
    """The request, then the last ``count`` user turns of the run's chat context, verbatim."""
    if count <= 0:
        return request
    history: ChatContext | None = None
    session = getattr(ctx, "live_session", None)
    if session is not None:
        history = getattr(session, "history", None)
    else:
        run = getattr(ctx, "_run", None)
        history = getattr(run, "chat_ctx", None) if run is not None else None
    if history is None:
        return request
    turns = [
        text
        for item in history.items
        if item.type == "message" and item.role == "user" and (text := item.text_content)
    ]
    lines = [request]
    lines.extend(f"caller: {turn}" for turn in turns[-count:])
    return "\n".join(lines)


def _normalized(text: str) -> str:
    return " ".join(text.lower().split())


def _continuation(
    entries: Sequence[TaskEntry], *, agent: str, request: str, explicit: object
) -> TaskEntry | None:
    """The open task of ``agent`` this request continues, if any."""
    if isinstance(explicit, str) and explicit:
        # an explicit id names one task of this delegate, or none: never another delegate's
        # task, and never a text match in its place
        for entry in entries:
            if entry.task_id == explicit and entry.open and entry.agent == agent:
                return entry
        return None
    wanted = _normalized(request)
    continues = wanted.startswith("continue")
    opened = [entry for entry in entries if entry.open and entry.agent == agent]
    opened.sort(key=lambda entry: entry.created_at, reverse=True)
    for entry in opened:
        if continues or _normalized(entry.request_line) == wanted:
            return entry
    return None


def _report_event(report: object) -> TaskEvent | None:
    """The ledger event a delegation's final report means."""
    if not isinstance(report, ToolReport):
        return _outcome_event(report)
    outcome = report.outcome
    if isinstance(outcome, ToolOutcomeInputRequired):
        return TaskAsked(outcome.question)
    if isinstance(outcome, ToolOutcomeCompleted | ToolOutcomeValue):
        return TaskCompleted(_summary(outcome.text))
    if isinstance(outcome, ToolOutcomeFailed):
        return TaskFailed(outcome.error)
    if isinstance(outcome, ToolOutcomeRejected):
        return TaskFailed(f"rejected: {outcome.reason}")
    if isinstance(outcome, ToolOutcomeToolError):
        return TaskFailed(outcome.message)
    if isinstance(outcome, ToolOutcomeCancelled):
        return TaskCancelled()
    return None


def _with_entry(report: object, entry: TaskEntry) -> object:
    """The report with the ledger entry before the remote's words, where the model alone reads
    them: a verbatim text reaches the person as written and is left alone."""
    line = render_entry(entry)
    if not isinstance(report, ToolReport):
        return report
    outcome = report.outcome
    if isinstance(outcome, ToolOutcomeValue):
        if outcome.verbatim:
            more = f"{line}\n{outcome.more}" if outcome.more else line
            return replace(report, outcome=replace(outcome, more=more))
        return replace(report, outcome=replace(outcome, text=f"{line}\n{outcome.text}"))
    if isinstance(outcome, ToolOutcomeCompleted) and not outcome.verbatim:
        return replace(report, outcome=replace(outcome, text=f"{line}\n{outcome.text}"))
    if isinstance(outcome, ToolOutcomeFailed):
        return replace(report, outcome=replace(outcome, error=f"{line}\n{outcome.error}"))
    if isinstance(outcome, ToolOutcomeToolError):
        return replace(report, outcome=replace(outcome, message=f"{line}\n{outcome.message}"))
    return report


# --- the evidence check -----------------------------------------------------------------

_SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*\s+")


def _evidence(entries: Sequence[TaskEntry], items: Sequence[Any]) -> str:
    """What a reply sentence's numbers and ids are checked against: the ledger's results,
    progress and questions, and the run's own tool outputs."""
    parts = []
    for entry in entries:
        for text in (entry.result, entry.progress, entry.question, entry.failure):
            if text:
                parts.append(text)
    for item in items:
        if getattr(item, "type", None) == "function_call_output":
            output = getattr(item, "output", None)
            if isinstance(output, str):
                parts.append(output)
    return "\n".join(parts)


class _EvidenceGuard:
    """Reply text, sentence by sentence: a sentence that is not a question and whose numbers or
    ids the evidence does not back is held."""

    def __init__(self, evidence: str) -> None:
        self._evidence = evidence
        self._buffer = ""
        self.held = 0
        self.said = False

    def _check(self, sentence: str) -> str:
        if not sentence.strip():
            return sentence
        stripped = sentence.rstrip()
        is_question = stripped.endswith("?") or stripped.endswith(('?"', "?'", "?)"))
        if not is_question and _specifics(sentence) and not backed_by(sentence, self._evidence):
            self.held += 1
            logger.info(
                "a reply sentence was held: its numbers or ids are not in the ledger or the "
                "run's tool outputs",
                extra={"chars": len(sentence)},
            )
            return ""
        self.said = True
        return sentence

    def feed(self, text: str) -> str:
        self._buffer += text
        out = ""
        while match := _SENTENCE_END.search(self._buffer):
            sentence, self._buffer = self._buffer[: match.end()], self._buffer[match.end() :]
            out += self._check(sentence)
        return out

    def flush(self) -> str:
        rest, self._buffer = self._buffer, ""
        return self._check(rest)


async def _chunks(stream: object) -> AsyncIterator[ChatChunk | str | FlushSentinel]:
    """The chunks an ``llm_node`` produces, whichever shape it returns them in."""
    if inspect.isawaitable(stream):
        stream = await stream
    if stream is None:
        return
    if isinstance(stream, str):
        yield stream
        return
    if isinstance(stream, ChatChunk | FlushSentinel):
        yield stream
        return
    if isinstance(stream, AsyncIterable):
        async for chunk in stream:
            yield chunk
