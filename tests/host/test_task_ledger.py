"""The task ledger: its lifecycle, the note, the evidence check, and both agents' sides over a
thread's SQLite store."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from livekit.agents._generated.tool_report import (
    ToolOutcomeInputRequired,
    ToolOutcomeToolError,
    ToolOutcomeUpdate,
    ToolOutcomeValue,
    ToolReport,
)
from livekit.agents.beta.task_ledger import (
    HOLD_LINE,
    TaskAnswered,
    TaskAsked,
    TaskCancelled,
    TaskCompleted,
    TaskEntry,
    TaskFailed,
    TaskLedger,
    TaskLedgerError,
    TaskProgressed,
    TaskRequested,
    TaskStarted,
    ToolRan,
    backed_by,
    render_note,
    transition,
)
from livekit.agents.llm import ChatContext, ChatMessage, FunctionCall, FunctionCallOutput, Toolset
from livekit.agents.llm.tool_context import InputRequired, function_tool
from livekit.agents.storage import ContextStore, Storage, Thread
from livekit.agents.voice import ModelSettings

NOW = 1_700_000_000.0


def entry(state: str = "submitted", **fields: Any) -> TaskEntry:
    values: dict[str, Any] = {
        "task_id": "task-1",
        "agent": "back_office",
        "request": "Cancel order 4412",
        "created_at": NOW - 30,
        "updated_at": NOW - 30,
    }
    values.update(fields)
    return TaskEntry(state=state, **values)  # type: ignore[arg-type]


# --- lifecycle ----------------------------------------------------------------------------


def test_every_allowed_edge() -> None:
    working = transition(entry(), TaskStarted(), now=NOW)
    assert working.state == "working" and working.updated_at == NOW

    progressed = transition(working, TaskProgressed("Looking up the order"), now=NOW + 1)
    assert progressed.progress == "Looking up the order" and progressed.progress_at == NOW + 1

    asked = transition(progressed, TaskAsked("Which email is on the order?"), now=NOW + 2)
    assert asked.state == "input-required" and asked.question == "Which email is on the order?"

    answered = transition(asked, TaskAnswered("jo@example.com"), now=NOW + 3)
    assert answered.state == "working" and answered.agreed_input == "jo@example.com"
    assert answered.question == "Which email is on the order?"

    detailed = transition(answered, TaskRequested("The blue one, size M"), now=NOW + 4)
    assert detailed.request == "Cancel order 4412\nThe blue one, size M"
    assert detailed.request_line == "Cancel order 4412"

    acted = transition(detailed, ToolRan("cancel_order", write=True), now=NOW + 5)
    assert [(e.tool, e.write, e.at) for e in acted.effects] == [("cancel_order", True, NOW + 5)]

    done = transition(acted, TaskCompleted("Order 4412 is cancelled."), now=NOW + 6)
    assert done.state == "completed" and done.result == "Order 4412 is cancelled."

    failed = transition(working, TaskFailed("TimeoutError: the store did not answer"), now=NOW)
    assert failed.state == "failed" and failed.failure.startswith("TimeoutError")

    cancelled = transition(asked, TaskCancelled(), now=NOW)
    assert cancelled.state == "cancelled"

    # a transition never changes its input
    assert entry().state == "submitted" and acted.effects and not detailed.effects


@pytest.mark.parametrize("state", ["completed", "failed", "cancelled"])
def test_a_terminal_task_cannot_reopen(state: str) -> None:
    ended = entry(state, result="done", failure="broke")
    for event in (
        TaskAsked("More?"),
        TaskAnswered("yes"),
        TaskRequested("and this"),
    ):
        with pytest.raises(TaskLedgerError):
            transition(ended, event, now=NOW)
    # a second, different outcome is refused; the same outcome again changes nothing
    others = {
        "completed": TaskFailed("x"),
        "failed": TaskCancelled(),
        "cancelled": TaskCompleted("x"),
    }
    with pytest.raises(TaskLedgerError):
        transition(ended, others[state], now=NOW)
    same = {
        "completed": TaskCompleted("x"),
        "failed": TaskFailed("x"),
        "cancelled": TaskCancelled(),
    }
    assert transition(ended, same[state], now=NOW) == ended
    # late progress, a late start and a late tool record are ignored
    assert transition(ended, TaskProgressed("still going"), now=NOW) == ended
    assert transition(ended, TaskStarted(), now=NOW) == ended
    assert transition(ended, ToolRan("lookup"), now=NOW) == ended


def test_progress_is_recorded_only_while_working() -> None:
    submitted = entry()
    assert transition(submitted, TaskProgressed("early"), now=NOW) == submitted
    waiting = entry("input-required", question="Which one?")
    assert transition(waiting, TaskProgressed("meanwhile"), now=NOW) == waiting


def test_input_required_needs_a_question() -> None:
    with pytest.raises(TaskLedgerError):
        transition(entry("working"), TaskAsked("   "), now=NOW)


# --- the note -----------------------------------------------------------------------------


def test_note_is_empty_with_nothing_to_say() -> None:
    assert render_note([], now=NOW) == ""
    old = entry("completed", result="done", updated_at=NOW - 1000)
    assert render_note([old], now=NOW) == ""


def test_note_shows_an_open_task_with_its_question() -> None:
    note = render_note([entry("input-required", question="Which email?")], now=NOW)
    assert note.startswith("Delegated tasks")
    assert "task task-1 (back_office): input-required" in note
    assert 'asks: "Which email?"' in note
    assert '"Cancel order 4412"' in note


def test_note_shows_the_latest_progress_and_its_age() -> None:
    working = entry("working", progress="Checking the order", progress_at=NOW - 12)
    note = render_note([working], now=NOW)
    assert 'working — "Cancel order 4412"; latest: "Checking the order" (12s ago)' in note


def test_note_keeps_recent_results_and_drops_old_ones() -> None:
    recent = entry("completed", task_id="t-recent", result="Order 4412 is cancelled.")
    recent.updated_at = NOW - 60
    failed = entry("failed", task_id="t-failed", failure="ValueError: no such order")
    failed.updated_at = NOW - 120
    old = entry("completed", task_id="t-old", result="long ago", updated_at=NOW - 600)
    note = render_note([old, recent, failed], now=NOW, recent_seconds=300)
    assert (
        'task t-recent (back_office): completed (1m ago) — result: "Order 4412 is cancelled."'
        in note
    )
    assert 'task t-failed (back_office): failed (2m ago) — "ValueError: no such order"' in note
    assert "t-old" not in note


def test_note_caps_the_tasks_it_lists_open_first() -> None:
    entries = [entry("working", task_id=f"open-{i}", created_at=NOW - i) for i in range(6)]
    entries += [
        entry("completed", task_id=f"done-{i}", result="ok", updated_at=NOW - i) for i in range(6)
    ]
    note = render_note(entries, now=NOW, max_tasks=8)
    lines = [line for line in note.splitlines() if line.startswith("- ")]
    assert len(lines) == 8
    assert all("open-" in line for line in lines[:6])
    assert all("done-" in line for line in lines[6:])


# --- the evidence check -------------------------------------------------------------------


def test_backed_when_its_numbers_and_ids_are_in_the_evidence() -> None:
    evidence = "Order W4412 found. Total $31.50, shipped on 2024-03-02."
    assert backed_by("Your order W4412 shipped on 2024-03-02.", evidence)
    assert backed_by("The total is $31.50.", evidence)
    assert backed_by("That is 31.50 dollars.", evidence)


def test_two_in_three_rule() -> None:
    evidence = "Order 4412, total 31.50"
    assert backed_by("Order 4412 for 31.50 arrives in 9 days.", evidence)  # two of three
    assert not backed_by("Order 4412 arrives in 9 days, 7 hours.", evidence)  # one of three
    assert not backed_by("Order 9999 arrives in 2 days.", evidence)  # none of two


def test_first_person_is_never_backed() -> None:
    evidence = "Order 4412 is cancelled."
    assert not backed_by("I have cancelled order 4412.", evidence)
    assert not backed_by("Let me cancel order 4412.", evidence)
    assert not backed_by("We've cancelled order 4412.", evidence)
    assert backed_by("Order 4412 is cancelled.", evidence)


def test_without_numbers_or_evidence_nothing_is_backed() -> None:
    assert not backed_by("Your order is cancelled.", "Order 4412 is cancelled.")
    assert not backed_by("Order 4412 is cancelled.", "")


# --- the store ----------------------------------------------------------------------------

OpenStore = Callable[[str], Awaitable[ContextStore]]


@pytest.fixture
async def open_store(thread_storage: Storage) -> AsyncIterator[OpenStore]:
    """A ``ContextStore`` on one thread, per partition: the frontend's and the backend's."""
    thread_id = (await thread_storage.threads.create_thread()).thread_id
    stores: list[ContextStore] = []

    async def open_partition(partition: str) -> ContextStore:
        activation = await thread_storage.threads._core_context_store(thread_id, partition)
        store = ContextStore(activation=activation, thread=Thread(thread_storage, thread_id))
        stores.append(store)
        return store

    yield open_partition
    for store in stores:
        store._close()


async def test_apply_and_read_round_trip(open_store: OpenStore) -> None:
    ledger = TaskLedger(await open_store("default"))
    assert await ledger.read() == []

    with pytest.raises(KeyError):
        await ledger.apply("task-1", TaskStarted())
    started = await ledger.apply("task-1", TaskStarted(), default=entry(created_at=0))
    assert started.state == "working" and started.created_at > 0

    await ledger.apply("task-1", TaskProgressed("Looking it up"))
    await ledger.apply("task-1", ToolRan("lookup_order"))
    await ledger.apply("task-1", TaskAsked("Which email?"))
    (read,) = await ledger.read()
    assert read.state == "input-required" and read.question == "Which email?"
    assert read.progress == "Looking it up" and read.progress_at is not None
    assert [(e.tool, e.write) for e in read.effects] == [("lookup_order", False)]
    assert read.request == "Cancel order 4412" and read.agent == "back_office"

    done = await ledger.apply("task-1", TaskCompleted("Order 4412 is cancelled."))
    assert done.state == "completed"
    # the second side of the same thread reads the same row
    other = TaskLedger(await open_store("back"))
    (seen,) = await other.read()
    assert seen.result == "Order 4412 is cancelled." and seen.state == "completed"
    with pytest.raises(TaskLedgerError):
        await other.apply("task-1", TaskAsked("Reopen?"))


class FakeTurn:
    """What ``track`` reads of an ``A2ASessionContext``."""

    def __init__(self, task_id: str | None, message: str, store: ContextStore) -> None:
        self.task_id = task_id
        self.message = ChatMessage(role="user", content=[message])
        self.store = store
        self.sent: list[str] = []

    async def update(self, text: str) -> None:
        self.sent.append(text)


async def test_track_records_a_backend_turn(open_store: OpenStore) -> None:
    store = await open_store("back")
    ledger = TaskLedger(store)

    first = FakeTurn("task-1", "Cancel order 4412", store)
    async with ledger.track(first, agent="back_office") as turn:
        (claimed,) = await ledger.read()
        assert claimed.state == "working" and claimed.request == "Cancel order 4412"
        await first.update("Looking up the order")
        turn.report(InputRequired("Which email is on the order?"))
    assert first.sent == ["Looking up the order"]
    (asked,) = await ledger.read()
    assert asked.state == "input-required" and asked.question == "Which email is on the order?"
    assert asked.progress == "Looking up the order"

    second = FakeTurn("task-1", "jo@example.com", store)
    async with ledger.track(second) as turn:
        (resumed,) = await ledger.read()
        assert resumed.state == "working" and resumed.agreed_input == "jo@example.com"
        run = SimpleNamespace(
            status="completed",
            output="Order 4412 is cancelled. A refund of 31.50 follows in 5 days.",
            new_messages=lambda: [FunctionCall(call_id="x", arguments="{}", name="cancel_order")],
        )
        assert turn.report(run) is run
    (done,) = await ledger.read()
    assert done.state == "completed"
    assert done.result == "Order 4412 is cancelled. A refund of 31.50 follows in 5 days."
    assert [e.tool for e in done.effects] == ["cancel_order"]
    # the progress method is the turn's own again
    assert second.update.__func__ is FakeTurn.update  # type: ignore[attr-defined]


async def test_track_leaves_out_calls_that_approval_held(open_store: OpenStore) -> None:
    store = await open_store("back")
    ledger = TaskLedger(store)
    asked = FunctionCall(call_id="a", arguments="{}", name="cancel_order")
    asked.extra["lk.approval"] = "asked"
    held = FunctionCall(call_id="b", arguments="{}", name="cancel_order")
    held.extra.update({"lk.approval": "granted", "lk.approval_check": "not_agreed"})
    ran = FunctionCall(call_id="c", arguments="{}", name="refund_order")
    ran.extra.update({"lk.approval": "granted", "lk.approval_check": "agreed"})
    async with ledger.track(FakeTurn("task-3", "Cancel order 4412", store)) as turn:
        turn.report(
            SimpleNamespace(
                status="completed", output="ok", new_messages=lambda: [asked, held, ran]
            )
        )
    (done,) = await ledger.read()
    assert [e.tool for e in done.effects] == ["refund_order"]


async def test_track_fails_the_task_on_an_exception(open_store: OpenStore) -> None:
    store = await open_store("back")
    ledger = TaskLedger(store)
    turn = FakeTurn("task-2", "Refund order 9", store)
    with pytest.raises(ValueError, match="no such order"):
        async with ledger.track(turn):
            raise ValueError("no such order")
    (failed,) = await ledger.read()
    assert failed.state == "failed" and failed.failure == "ValueError: no such order"


async def test_track_without_a_task_records_nothing(open_store: OpenStore) -> None:
    store = await open_store("back")
    ledger = TaskLedger(store)
    async with ledger.track(FakeTurn(None, "hello", store)) as turn:
        turn.report("hi")
    assert await ledger.read() == []


# --- the caller's tool --------------------------------------------------------------------

Respond = Callable[[Any, dict[str, object]], Awaitable[object]]


class FakeRemote:
    """A ``RemoteAgent`` whose delegation tool answers as the test says."""

    def __init__(self, respond: Respond) -> None:
        self.id = "https://backend.example/back_office/v1"
        self.calls: list[dict[str, object]] = []
        self._respond = respond

    def as_tool(self) -> Toolset:
        async def _invoke(ctx: Any, raw_arguments: dict[str, object]) -> object:
            self.calls.append(dict(raw_arguments))
            return await self._respond(ctx, raw_arguments)

        tool = function_tool(
            _invoke,
            raw_schema={
                "name": "back_office",
                "description": "Handles the account.",
                "parameters": {
                    "type": "object",
                    "properties": {"request": {"type": "string"}},
                    "required": ["request"],
                },
            },
        )
        return Toolset(id="back_office", tools=[tool])


class FakeRunContext:
    """What the wrapped tool reads of a ``RunContext`` on a text run."""

    def __init__(self, call_id: str, *turns: str) -> None:
        self.function_call = FunctionCall(call_id=call_id, arguments="{}", name="back_office")
        self.live_session = None
        self._run = SimpleNamespace(
            chat_ctx=ChatContext([ChatMessage(role="user", content=[t]) for t in turns])
        )
        self.updates: list[str] = []
        self.reports: list[ToolReport] = []

    async def update(self, message: str, *, silent: bool = False) -> None:
        self.updates.append(message)

    def _tool_update(self, report: ToolReport) -> None:
        self.reports.append(report)


async def test_wrap_records_the_call_and_returns_the_entry(open_store: OpenStore) -> None:
    ledger = TaskLedger(await open_store("default"))

    async def respond(ctx: Any, raw_arguments: dict[str, object]) -> object:
        return ToolReport(outcome=ToolOutcomeValue(text="Order 4412 is cancelled."))

    remote = FakeRemote(respond)
    toolset = await ledger.wrap(remote, recent_caller_turns=2).setup()
    try:
        (tool,) = toolset.tools
        assert tool.info.name == "back_office"
        ctx = FakeRunContext("call-1", "hi there", "it's order 4412", "please cancel it")
        report = await tool(ctx, {"request": "Cancel order 4412"})
    finally:
        await toolset.aclose()

    assert isinstance(report, ToolReport) and isinstance(report.outcome, ToolOutcomeValue)
    first, rest = report.outcome.text.split("\n", 1)
    assert first.startswith(
        "task pending:call-1 (https://backend.example/back_office/v1): completed"
    )
    assert 'result: "Order 4412 is cancelled."' in first
    assert rest == "Order 4412 is cancelled."
    (recorded,) = await ledger.read()
    assert recorded.state == "completed"
    assert (
        recorded.request == "Cancel order 4412\ncaller: it's order 4412\ncaller: please cancel it"
    )
    assert remote.calls == [{"request": "Cancel order 4412"}]


async def test_wrap_continues_an_open_task(open_store: OpenStore) -> None:
    ledger = TaskLedger(await open_store("default"))

    async def respond(ctx: Any, raw_arguments: dict[str, object]) -> object:
        # the delegation learns the peer's task id, reports progress and the running fact
        ctx.function_call.extra["lk.delegation.task_id"] = "task-1"
        await ctx.update("Looking up the order")
        ctx._tool_update(
            ToolReport(outcome=ToolOutcomeUpdate(message="Remote task is running", raw=""))
        )
        if "task_id" in raw_arguments:
            return ToolReport(outcome=ToolOutcomeValue(text="Order 4412 is cancelled."))
        return ToolReport(outcome=ToolOutcomeInputRequired(question="Which email is on the order?"))

    remote = FakeRemote(respond)
    toolset = await ledger.wrap(remote).setup()
    try:
        (tool,) = toolset.tools
        ctx = FakeRunContext("call-1")
        first = await tool(ctx, {"request": "Cancel order 4412"})
        assert isinstance(first, ToolReport)
        assert isinstance(first.outcome, ToolOutcomeInputRequired)
        (waiting,) = await ledger.read()
        assert waiting.task_id == "task-1" and waiting.state == "input-required"
        assert waiting.progress == "Looking up the order"
        assert ctx.updates == ["Looking up the order"]
        (fact,) = ctx.reports
        assert isinstance(fact.outcome, ToolOutcomeUpdate)
        assert fact.outcome.message.startswith(
            "task task-1 (https://backend.example/back_office/v1): working"
        )
        assert fact.outcome.message.endswith("\nRemote task is running")

        again = await tool(FakeRunContext("call-2"), {"request": "cancel order 4412"})
        assert isinstance(again, ToolReport) and isinstance(again.outcome, ToolOutcomeValue)
        assert remote.calls[1] == {"request": "cancel order 4412", "task_id": "task-1"}
        (done,) = await ledger.read()
        assert done.task_id == "task-1" and done.state == "completed"
        assert done.agreed_input == "cancel order 4412"
        assert again.outcome.text.startswith(
            "task task-1 (https://backend.example/back_office/v1): completed"
        )
    finally:
        await toolset.aclose()


async def test_wrap_continues_on_continue(open_store: OpenStore) -> None:
    ledger = TaskLedger(await open_store("default"))

    async def respond(ctx: Any, raw_arguments: dict[str, object]) -> object:
        continued = raw_arguments.get("task_id")
        ctx.function_call.extra["lk.delegation.task_id"] = continued or f"task-{len(remote.calls)}"
        await ctx.update("Checking")
        return ToolReport(outcome=ToolOutcomeInputRequired(question="Which one?"))

    remote = FakeRemote(respond)
    toolset = await ledger.wrap(remote).setup()
    try:
        (tool,) = toolset.tools
        await tool(FakeRunContext("c1"), {"request": "Change the delivery address"})
        await tool(FakeRunContext("c2"), {"request": "Continue, it is 5 Elm Street"})
        await tool(FakeRunContext("c3"), {"request": "Also check my points balance"})
    finally:
        await toolset.aclose()
    assert remote.calls[1]["task_id"] == "task-1"
    assert "task_id" not in remote.calls[2]
    entries = {e.task_id: e for e in await ledger.read()}
    assert set(entries) == {"task-1", "task-3"}
    assert entries["task-1"].agreed_input == "Continue, it is 5 Elm Street"


# --- the note in the session --------------------------------------------------------------


class FakeSession:
    """A ``VoiceSession`` as ``install`` sees it: the registered node and the default one."""

    def __init__(self, replies: list[list[str]]) -> None:
        self.node: Any = None
        self.replies = replies
        self.seen: list[ChatContext] = []
        self.default = SimpleNamespace(llm_node=self._default)

    def llm_node(self, f: Any) -> Any:
        self.node = f
        return f

    async def _default(
        self, ctx: Any, chat_ctx: ChatContext, tools: list[Any], model_settings: ModelSettings
    ) -> AsyncIterator[str]:
        self.seen.append(chat_ctx)
        for chunk in self.replies.pop(0):
            yield chunk

    async def reply(self, chat_ctx: ChatContext) -> str:
        parts = []
        async for chunk in self.node(None, chat_ctx, [], ModelSettings()):
            parts.append(chunk if isinstance(chunk, str) else "")
        return "".join(parts)


async def test_install_adds_the_note_as_the_last_system_message(open_store: OpenStore) -> None:
    ledger = TaskLedger(await open_store("default"))
    await ledger.apply("task-1", TaskStarted(), default=entry(created_at=0))
    await ledger.apply("task-1", TaskProgressed("Checking order 4412"))
    session = FakeSession([["Sure."], ["Sure."], ["Sure."]])
    ledger.install(session)

    # a tool result just arrived: the note comes from a fresh read
    after_tool = ChatContext(
        [
            ChatMessage(role="system", content=["Be brief."]),
            ChatMessage(role="user", content=["Any news?"]),
            FunctionCallOutput(call_id="c1", output="Order 4412 found.", is_error=False),
        ]
    )
    assert await session.reply(after_tool) == "Sure."
    (seen,) = session.seen
    last = seen.items[-1]
    assert last.type == "message" and last.role == "system"
    assert 'latest: "Checking order 4412"' in (last.text_content or "")
    assert [item.type for item in after_tool.items] == [
        "message",
        "message",
        "function_call_output",
    ]

    # elsewhere the last read serves, and a read runs in the background for the next reply
    await ledger.apply("task-1", TaskCompleted("Order 4412 is cancelled."))
    conversation = ChatContext([ChatMessage(role="user", content=["Is it done?"])])
    await session.reply(conversation)
    stale = session.seen[1].items[-1]
    assert stale.type == "message" and "working" in (stale.text_content or "")
    await ledger.flush()
    await session.reply(conversation)
    fresh = session.seen[2].items[-1]
    assert fresh.type == "message" and 'result: "Order 4412 is cancelled."' in (
        fresh.text_content or ""
    )
    await ledger.aclose()


async def test_evidence_check_holds_unbacked_sentences(open_store: OpenStore) -> None:
    ledger = TaskLedger(await open_store("default"))
    await ledger.apply("task-1", TaskStarted(), default=entry(created_at=0))
    await ledger.apply("task-1", TaskProgressed("Found order 4412"))
    session = FakeSession(
        [
            [
                "Your order 4412 is found. ",
                "The refund of $31 is on its way. ",
                "Is that okay for 2 items?",
            ],
            ["Refund 31 dollars sent."],
        ]
    )
    ledger.install(session, evidence_check=True)
    turn = ChatContext(
        [
            ChatMessage(role="user", content=["Where is my refund?"]),
            FunctionCallOutput(call_id="c1", output="Looking up order 4412", is_error=False),
        ]
    )
    assert await session.reply(turn) == "Your order 4412 is found. Is that okay for 2 items?"
    assert await session.reply(turn) == HOLD_LINE
    await ledger.aclose()


async def test_evidence_check_is_off_without_an_open_task(open_store: OpenStore) -> None:
    ledger = TaskLedger(await open_store("default"))
    await ledger.apply("task-1", TaskCompleted("done"), default=entry(created_at=0))
    session = FakeSession([["Your refund of $31 is on its way."]])
    ledger.install(session, evidence_check=True)
    turn = ChatContext([FunctionCallOutput(call_id="c1", output="ok", is_error=False)])
    assert await session.reply(turn) == "Your refund of $31 is on its way."
    await ledger.aclose()


# --- review fixes -------------------------------------------------------------------------


def test_a_partial_number_is_not_backed() -> None:
    assert not backed_by("Your order 412 is cancelled.", "Order 4412 is cancelled.")
    assert backed_by("Your order 4412 is cancelled.", "Order 4412 is cancelled.")


class GatedStore:
    """A store whose next transaction, once armed, waits before it commits."""

    def __init__(self, inner: ContextStore) -> None:
        self._inner = inner
        self.read_done = asyncio.Event()
        self.release = asyncio.Event()
        self._armed = False

    def arm(self) -> None:
        self._armed = True

    @asynccontextmanager
    async def independent_transaction(self) -> AsyncIterator[Any]:
        gated, self._armed = self._armed, False
        async with self._inner.independent_transaction() as tx:
            if not gated:
                yield tx
                return

            class Tx:
                async def fetch(self, sql: str, params: Any = None) -> Any:
                    rows = await tx.fetch(sql, params)
                    return rows

                async def execute(self, sql: str, params: Any = None) -> None:
                    await tx.execute(sql, params)

            yield Tx()
            self.read_done.set()
            await self.release.wait()


async def test_a_racing_write_does_not_erase_a_newer_one(open_store: OpenStore) -> None:
    store = await open_store("default")
    gated = GatedStore(store)
    front, back = TaskLedger(gated), TaskLedger(store)
    await back.apply("task-1", TaskStarted(), default=entry(created_at=0))
    await front.read()  # the table exists before the gated transaction

    gated.arm()
    progress = asyncio.create_task(front.apply("task-1", TaskProgressed("Found the order")))
    await gated.read_done.wait()
    await back.apply("task-1", ToolRan("cancel_order", write=True))
    gated.release.set()
    await progress

    (row,) = await back.read()
    assert [e.tool for e in row.effects] == ["cancel_order"]
    assert row.progress == "Found the order"


async def test_wrap_continues_a_repeated_multiline_request(open_store: OpenStore) -> None:
    ledger = TaskLedger(await open_store("default"))

    async def respond(ctx: Any, raw_arguments: dict[str, object]) -> object:
        ctx.function_call.extra["lk.delegation.task_id"] = "task-1"
        await ctx.update("Looking up the orders")
        return ToolReport(outcome=ToolOutcomeInputRequired(question="Which email?"))

    remote = FakeRemote(respond)
    toolset = await ledger.wrap(remote, recent_caller_turns=1).setup()
    request = "Cancel order 4412.\nKeep order 4413."
    try:
        (tool,) = toolset.tools
        await tool(FakeRunContext("call-1", "cancel one keep the other"), {"request": request})
        await tool(FakeRunContext("call-2", "the same again"), {"request": request})
    finally:
        await toolset.aclose()
    assert remote.calls[1] == {"request": request, "task_id": "task-1"}


async def test_an_explicit_id_of_another_delegate_leaves_that_task_alone(
    open_store: OpenStore,
) -> None:
    ledger = TaskLedger(await open_store("default"))
    other = entry("working", task_id="task-9", agent="https://backend.example/shipping/v1")
    await ledger.write(other)

    async def respond(ctx: Any, raw_arguments: dict[str, object]) -> object:
        return ToolReport(outcome=ToolOutcomeToolError(message="unknown task id task-9"))

    toolset = await ledger.wrap(FakeRemote(respond)).setup()
    try:
        (tool,) = toolset.tools
        await tool(FakeRunContext("call-1"), {"request": "Refund it", "task_id": "task-9"})
    finally:
        await toolset.aclose()
    shipping = await ledger.get("task-9")
    assert shipping is not None and shipping.state == "working"


async def test_a_forwarded_follow_up_does_not_complete_the_task(open_store: OpenStore) -> None:
    ledger = TaskLedger(await open_store("default"))
    release = asyncio.Event()

    calls = 0

    async def respond(ctx: Any, raw_arguments: dict[str, object]) -> object:
        nonlocal calls
        calls += 1
        if calls > 1:
            # the runtime hands the input to the original call and acknowledges it
            return ToolReport(
                outcome=ToolOutcomeValue(
                    text="This request is already tracked by the existing remote task."
                )
            )
        ctx.function_call.extra["lk.delegation.task_id"] = "task-1"
        await ctx.update("Booking the appointment")
        await release.wait()
        return ToolReport(outcome=ToolOutcomeValue(text="Booked for Tuesday at nine."))

    toolset = await ledger.wrap(FakeRemote(respond)).setup()
    try:
        (tool,) = toolset.tools
        first = asyncio.create_task(tool(FakeRunContext("call-1"), {"request": "Book Tuesday"}))
        while [row.state for row in await ledger.read()] != ["working"]:
            await asyncio.sleep(0.01)
        await tool(FakeRunContext("call-2"), {"request": "Book Tuesday"})
        (open_row,) = await ledger.read()
        assert open_row.state == "working"
        release.set()
        await first
    finally:
        await toolset.aclose()
    (done,) = await ledger.read()
    assert done.state == "completed" and done.result == "Booked for Tuesday at nine."


async def test_a_confirmed_cancel_closes_the_task(open_store: OpenStore) -> None:
    ledger = TaskLedger(await open_store("default"))
    await ledger.write(
        entry(
            "input-required", agent="https://backend.example/back_office/v1", question="Which date?"
        )
    )
    remote = FakeRemote(lambda ctx, args: asyncio.sleep(0))

    async def cancel(ctx: Any, raw_arguments: dict[str, object]) -> object:
        return ToolReport(outcome=ToolOutcomeValue(text="The task is cancelled; it has stopped."))

    cancel_tool = function_tool(
        cancel,
        raw_schema={
            "name": "cancel_back_office",
            "description": "Cancel a task.",
            "parameters": {"type": "object", "properties": {"task_id": {"type": "string"}}},
        },
    )
    inner = remote.as_tool()
    remote.as_tool = lambda: Toolset(id="back_office", tools=[*inner.tools, cancel_tool])  # type: ignore[method-assign]
    toolset = await ledger.wrap(remote).setup()
    try:
        tool = next(t for t in toolset.tools if t.info.name == "cancel_back_office")
        await tool(FakeRunContext("call-1"), {"task_id": "task-1"})
    finally:
        await toolset.aclose()
    row = await ledger.get("task-1")
    assert row is not None and row.state == "cancelled"


async def test_held_sentences_and_refused_events_stay_out_of_the_logs(
    open_store: OpenStore, caplog: pytest.LogCaptureFixture
) -> None:
    ledger = TaskLedger(await open_store("default"))
    await ledger.apply("task-1", TaskCompleted("done"), default=entry(created_at=0))
    caplog.set_level(logging.DEBUG)
    await ledger._note("task-1", TaskAsked("Is your account 99881234?"))

    await ledger.apply("task-2", TaskStarted(), default=entry(task_id="task-2", created_at=0))
    session = FakeSession([["Your account 55501234 is closed."]])
    ledger.install(session, evidence_check=True)
    turn = ChatContext([FunctionCallOutput(call_id="c1", output="ok", is_error=False)])
    await session.reply(turn)
    await ledger.aclose()

    logged = " ".join(f"{r.getMessage()} {r.__dict__}" for r in caplog.records)
    assert "99881234" not in logged and "55501234" not in logged


def test_a_grouped_amount_is_backed() -> None:
    assert backed_by("Your balance is $1,234.56.", "Balance: $1,234.56")
    assert not backed_by("Your balance is $1,234.56.", "Balance: $234.56")


async def test_an_apply_that_lands_on_its_last_attempt_succeeds(
    open_store: OpenStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from livekit.agents.beta import task_ledger

    monkeypatch.setattr(task_ledger, "_WRITE_ATTEMPTS", 1)
    ledger = TaskLedger(await open_store("default"))
    started = await ledger.apply("task-1", TaskStarted(), default=entry(created_at=0))
    assert started.state == "working"


async def test_adoption_moves_the_row_in_one_write(open_store: OpenStore) -> None:
    store = await open_store("default")
    ledger = TaskLedger(store)
    await ledger.write(entry("working", task_id="pending:call-1"))
    batches: list[int] = []

    class Counting:
        def independent_transaction(self) -> Any:
            inner = store.independent_transaction()

            class Ctx:
                async def __aenter__(self) -> Any:
                    tx = await inner.__aenter__()
                    writes = 0

                    class Tx:
                        async def fetch(self, sql: str, params: Any = None) -> Any:
                            return await tx.fetch(sql, params)

                        async def execute(self, sql: str, params: Any = None) -> None:
                            nonlocal writes
                            writes += 1
                            await tx.execute(sql, params)

                    self._count = lambda: writes
                    return Tx()

                async def __aexit__(self, *exc: Any) -> Any:
                    if self._count():
                        batches.append(self._count())
                    return await inner.__aexit__(*exc)

            return Ctx()

    adopter = TaskLedger(Counting())  # type: ignore[arg-type]
    await adopter.read()  # the table exists before the counted writes
    batches.clear()
    adopted = await adopter.adopt("pending:call-1", "task-1")
    assert adopted is not None and adopted.task_id == "task-1"
    assert [row.task_id for row in await ledger.read()] == ["task-1"]
    # the new row and the removal of the pending one commit together
    assert batches == [2]


async def test_a_repeat_of_a_pending_request_that_starts_new_work_is_recorded(
    open_store: OpenStore,
) -> None:
    ledger = TaskLedger(await open_store("default"))
    release = asyncio.Event()
    calls = 0

    async def respond(ctx: Any, raw_arguments: dict[str, object]) -> object:
        nonlocal calls
        calls += 1
        if calls == 1:
            await release.wait()
            return ToolReport(outcome=ToolOutcomeValue(text="Order 4412 ships Monday."))
        # no task id was sent, so the remote started new work and answered it
        return ToolReport(outcome=ToolOutcomeValue(text="Order 4412 ships Tuesday."))

    toolset = await ledger.wrap(FakeRemote(respond)).setup()
    try:
        (tool,) = toolset.tools
        first = asyncio.create_task(tool(FakeRunContext("call-1"), {"request": "Where is 4412"}))
        while not await ledger.read():
            await asyncio.sleep(0.01)
        await tool(FakeRunContext("call-2"), {"request": "Where is 4412"})
        release.set()
        await first
    finally:
        await toolset.aclose()
    results = sorted(row.result or "" for row in await ledger.read())
    assert results == ["Order 4412 ships Monday.", "Order 4412 ships Tuesday."]


async def test_a_question_after_the_delegate_claimed_the_pending_row_is_recorded(
    open_store: OpenStore, caplog: pytest.LogCaptureFixture
) -> None:
    from livekit.agents.beta.task_ledger import _CallWatcher

    store = await open_store("default")
    front, back = TaskLedger(store), TaskLedger(store)
    pending = entry(
        "submitted",
        task_id="pending:call-1",
        agent="https://backend.example/back_office/v1",
        request="Move my appointment to Tuesday",
        original="Move my appointment to Tuesday",
    )
    await front.write(pending)
    # the delegate claims the frontend's pending row under the peer's task id
    await back._claim("task-1", agent="", message="Move my appointment to Tuesday")
    watcher = _CallWatcher(front, pending)
    caplog.set_level(logging.WARNING)

    await watcher.note(TaskAsked("Please confirm: Tuesday at nine. Yes or no?"))

    assert watcher.entry.task_id == "task-1"
    row = await front.get("task-1")
    assert row is not None and row.state == "input-required"
    assert row.question == "Please confirm: Tuesday at nine. Yes or no?"
    assert not [r for r in caplog.records if "refused" in r.getMessage()]
