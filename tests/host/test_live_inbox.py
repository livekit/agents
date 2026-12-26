"""An `inbox="live"` endpoint: one owner keeps a held tool body running while later messages get
their own tasks and answers, and the body's result returns to the task that started it."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import httpx
import pytest

from livekit.agents import Agent, APIStatusError, InputRequired, RunContext
from livekit.agents._generated.a2a_metadata import KIND, MERGED_INTO
from livekit.agents.a2a import A2ASessionContext
from livekit.agents.llm import ChatContext
from livekit.agents.storage import ContextStore
from tests.fakes import FakeLLM, Hang, Reply, tool_call, until

from .a2a_door import message_send

Door = Callable[..., AbstractAsyncContextManager[httpx.AsyncClient]]


@dataclass
class BookingService:
    """The business system the held tool calls: it answers only once released."""

    gate: asyncio.Event = field(default_factory=asyncio.Event)
    started: list[str | None] = field(default_factory=list)
    effects: list[str | None] = field(default_factory=list)
    acknowledged: asyncio.Event = field(default_factory=asyncio.Event)
    updated: asyncio.Event = field(default_factory=asyncio.Event)
    pause: Hang = field(default_factory=Hang)


def front_desk(service: BookingService) -> Agent:
    def reply(chat_ctx: ChatContext) -> Reply:
        last = chat_ctx.items[-1]
        if last.type == "message" and last.role == "user":
            return {
                "Reserve a room.": tool_call("reserve"),
                "When is check-in?": "Check-in is at 3pm.",
                "Book a taxi.": tool_call("taxi"),
                "Which room?": tool_call("choose"),
                "The double.": "The double it is.",
                "Is breakfast included?": [service.pause, "Breakfast is included."],
                "Book a taxi.\nWhen is check-in?": "Your taxi is booked and check-in is at 3pm.",
                "Cancel it.\nCancel all.": APIStatusError("refused", status_code=400),
            }[last.text_content or ""]
        if last.type == "function_call_output" and last.output == "Taxi T1":
            return "Your taxi is T1."
        # A delivery turn finds the held call's output in place, where the call was made.
        if any(
            i.type == "function_call_output" and i.output == "Reservation R1"
            for i in chat_ctx.items
        ):
            return "Booked reservation R1."
        service.acknowledged.set()
        return "I'm checking availability."

    agent = Agent(name="desk", instructions="Help.", llm=FakeLLM(reply))

    @agent.tool
    async def reserve(ctx: RunContext) -> str:
        """Reserve the room."""
        service.started.append(ctx.task_id)
        await ctx.update("Checking the booking service.")
        service.updated.set()
        await service.gate.wait()
        service.effects.append(ctx.task_id)
        return "Reservation R1"

    @agent.tool
    async def taxi(ctx: RunContext) -> str:
        """Book a taxi."""
        return "Taxi T1"

    @agent.tool
    async def choose(ctx: RunContext) -> InputRequired:
        """Ask which room."""
        return InputRequired("Single or double?")

    return agent


def send(
    text: str,
    message_id: str,
    *,
    context_id: str | None = None,
    task_id: str | None = None,
    kind: str | None = None,
) -> dict[str, object]:
    body = message_send(text, message_id, context_id=context_id)
    message = body["params"]["message"]  # type: ignore[index]
    if task_id is not None:
        message["taskId"] = task_id
    if kind is not None:
        message["metadata"] = {KIND: kind}
    return body


@asynccontextmanager
async def streaming(door: httpx.AsyncClient, body: dict[str, object]) -> AsyncIterator[Stream]:
    stream = Stream(door, body | {"method": "message/stream"})
    stream.reader = asyncio.create_task(stream.read())
    try:
        yield stream
    finally:
        stream.reader.cancel()
        await asyncio.gather(stream.reader, return_exceptions=True)


class Stream:
    """A ``message/stream`` read in the background, its events kept as they arrive."""

    def __init__(self, door: httpx.AsyncClient, body: dict[str, object]) -> None:
        self.door, self.body = door, body
        self.events: list[dict[str, object]] = []
        self.error: dict[str, object] | None = None
        self.reader: asyncio.Task[None]

    async def read(self) -> None:
        async with self.door.stream("POST", "/v1", json=self.body) as response:
            async for line in response.aiter_lines():
                if line.startswith("data:"):
                    frame = json.loads(line.removeprefix("data:"))
                    if "error" in frame:
                        self.error = frame["error"]
                    else:
                        self.events.append(frame["result"])

    @property
    def task(self) -> dict[str, object]:
        return self.events[0]["task"]  # type: ignore[return-value]

    def progress(self) -> list[str]:
        return [
            e["statusUpdate"]["status"]["message"]["parts"][0]["text"]  # type: ignore[index]
            for e in self.events
            if "statusUpdate" in e
            and e["statusUpdate"]["status"]["state"] == "TASK_STATE_WORKING"  # type: ignore[index]
            and "message" in e["statusUpdate"]["status"]  # type: ignore[index, operator]
        ]

    def final(self) -> dict[str, object]:
        return self.events[-1]["statusUpdate"]  # type: ignore[return-value]

    def answer(self) -> list[str]:
        return [
            part["text"]
            for e in self.events
            if "artifactUpdate" in e
            for part in e["artifactUpdate"]["artifact"]["parts"]  # type: ignore[index]
            if "text" in part
        ]


async def get_task(door: httpx.AsyncClient, task_id: str, context_id: str) -> dict[str, object]:
    body = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tasks/get",
        "params": {"id": task_id, "contextId": context_id},
    }
    return (await door.post("/v1", json=body)).json()["result"]  # type: ignore[no-any-return]


async def cancel_task(door: httpx.AsyncClient, task_id: str, context_id: str) -> None:
    params = {"id": task_id, "contextId": context_id}
    body = {"jsonrpc": "2.0", "id": 3, "method": "tasks/cancel", "params": params}
    assert "error" not in (await door.post("/v1", json=body)).json()


def handler_for(agent: Agent) -> Callable[[A2ASessionContext], object]:
    async def handler(ctx: A2ASessionContext) -> object:
        return await agent.run(ctx.message, context=ctx.store.bind())

    return handler


async def test_a_held_tool_keeps_its_task_while_a_side_question_and_another_task_complete(
    a2a_door: Door,
) -> None:
    """The exit story of a live backend: the booking body is held at its service, a side
    question and an independent taxi booking each get their own task and answer, then the
    release delivers one reservation to the booking task alone."""
    service = BookingService()
    async with (
        a2a_door(handler_for(front_desk(service)), inbox="live") as door,
        streaming(door, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(lambda: booking.progress(), "the held tool's progress was not streamed")
        booking_task, thread = booking.task["id"], booking.task["contextId"]
        assert booking.progress() == ["Checking the booking service."]
        assert service.started == [booking_task]

        side = (
            await door.post("/v1", json=send("When is check-in?", "m-side", context_id=thread))
        ).json()
        taxi = (
            await door.post("/v1", json=send("Book a taxi.", "m-taxi", context_id=thread))
        ).json()

        side_task, taxi_task = side["result"]["task"], taxi["result"]["task"]
        assert side_task["status"]["state"] == "TASK_STATE_COMPLETED"
        assert side_task["artifacts"][0]["parts"][0]["text"] == "Check-in is at 3pm."
        assert taxi_task["status"]["state"] == "TASK_STATE_COMPLETED"
        assert taxi_task["artifacts"][0]["parts"][0]["text"] == "Your taxi is T1."
        assert len({booking_task, side_task["id"], taxi_task["id"]}) == 3
        assert service.effects == [], "the service is still held"
        held = await get_task(door, booking_task, thread)
        assert held["status"]["state"] == "TASK_STATE_WORKING"

        service.gate.set()
        await until(lambda: booking.reader.done(), "the booking task did not settle on release")

    assert booking.final()["status"]["state"] == "TASK_STATE_COMPLETED"
    assert "Booked reservation R1." in "".join(booking.answer())
    assert service.started == [booking_task]
    assert service.effects == [booking_task], "one business effect, on the booking's task"
    for task in (side_task, taxi_task):
        assert MERGED_INTO not in json.dumps(task)


@pytest.mark.parametrize("inbox", ["queue", "live"])
async def test_an_admitted_correction_keeps_the_original_task_open(
    a2a_door: Door, inbox: str
) -> None:
    release = asyncio.Event()
    started = asyncio.Event()
    calls: list[str] = []

    async def book(ctx: A2ASessionContext) -> str:
        calls.append(ctx.task_id)
        if len(calls) == 1:
            started.set()
            await release.wait()
            return "Friday"
        return "Saturday"

    async with (
        a2a_door(book, inbox=inbox) as door,
        streaming(door, send("Book Friday", "start")) as first,
    ):
        await until(lambda: started.is_set() and first.events, "the booking did not start")
        task, thread = first.task["id"], first.task["contextId"]
        correction = send("Actually Saturday", "change", context_id=thread, task_id=task)
        async with streaming(door, correction) as second:
            # Wait for durable acceptance before the first handler can finish.
            await until(lambda: second.events, "the correction was not admitted")
            release.set()
            await asyncio.wait_for(asyncio.gather(first.reader, second.reader), timeout=5)
            for stream in (first, second):
                assert stream.task["id"] == stream.final()["taskId"] == task
                assert stream.answer() == ["Saturday"]
                assert stream.final()["status"]["state"] == "TASK_STATE_COMPLETED"

        saved = await get_task(door, task, thread)
        assert [m["messageId"] for m in saved["history"]] == ["start", "change"]
        assert saved["artifacts"][0]["parts"][0]["text"] == "Saturday"
        late = send("Actually Sunday", "late", context_id=thread, task_id=task)
        assert "error" in (await door.post("/v1", json=late)).json()
        assert calls == [task, task]


@pytest.mark.parametrize("asks", [True, False], ids=["question", "failure"])
@pytest.mark.parametrize("inbox", ["queue", "live"])
async def test_a_question_or_failure_of_an_overtaken_turn_is_not_sent(
    a2a_door: Door, inbox: str, asks: bool
) -> None:
    """A turn that a waiting correction overtook sends neither its question nor its failure."""
    release = asyncio.Event()
    calls: list[str] = []

    async def book(ctx: A2ASessionContext) -> str | InputRequired:
        calls.append(ctx.task_id)
        if len(calls) > 1:
            return "Saturday"
        await release.wait()
        if asks:
            return InputRequired("Window or aisle?")
        raise RuntimeError("the booking system is down")

    async with (
        a2a_door(book, inbox=inbox) as door,
        streaming(door, send("Book Friday", "start")) as first,
    ):
        await until(lambda: calls and first.events, "the booking did not start")
        task, thread = first.task["id"], first.task["contextId"]
        correction = send("Actually Saturday", "change", context_id=thread, task_id=task)
        async with streaming(door, correction) as second:
            await until(lambda: second.events, "the correction was not admitted")
            release.set()
            await asyncio.wait_for(asyncio.gather(first.reader, second.reader), timeout=5)
            for stream in (first, second):
                updates = [e["statusUpdate"] for e in stream.events if "statusUpdate" in e]
                states = {u["status"]["state"] for u in updates}  # type: ignore[index]
                assert not states & {"TASK_STATE_INPUT_REQUIRED", "TASK_STATE_FAILED"}
                assert stream.final()["taskId"] == task
                assert stream.answer() == ["Saturday"]
        assert calls == [task, task]


async def test_a_correction_waits_for_a_turn_longer_than_the_wait_timeout(
    a2a_door: Door,
) -> None:
    """A `queue` correction to a working task waits as long as that task works."""
    release = asyncio.Event()
    calls: list[str] = []

    async def book(ctx: A2ASessionContext) -> str:
        calls.append(ctx.task_id)
        if len(calls) == 1:
            await release.wait()
            return "Friday"
        return "Saturday"

    async with (
        a2a_door(book, inbox="queue", wait_timeout=timedelta(seconds=0.2)) as door,
        streaming(door, send("Book Friday", "start")) as first,
    ):
        await until(lambda: calls and first.events, "the booking did not start")
        task, thread = first.task["id"], first.task["contextId"]
        correction = send("Actually Saturday", "change", context_id=thread, task_id=task)
        async with streaming(door, correction) as second:
            await until(lambda: second.events, "the correction was not admitted")
            await asyncio.sleep(1)
            release.set()
            await asyncio.wait_for(asyncio.gather(first.reader, second.reader), timeout=5)
            for stream in (first, second):
                assert stream.final()["taskId"] == task
                assert stream.answer() == ["Saturday"]
        assert calls == [task, task]


async def test_a_follow_up_reaches_a_managed_agent_whose_tool_asked_as_a_new_message(
    a2a_door: Door,
) -> None:
    """On `queue`, a question held back for a follow-up is not what the follow-up answers."""
    gate = asyncio.Event()
    read: list[str] = []

    def reply(chat_ctx: ChatContext) -> Reply:
        last = chat_ctx.items[-1]
        read.append(f"{last.type}: {last.text_content if last.type == 'message' else last.output}")
        if last.type == "message" and last.text_content == "Book a seat.":
            return tool_call("seat")
        return "Booked for Saturday."

    agent = Agent(name="desk", instructions="Help.", llm=FakeLLM(reply))

    @agent.tool
    async def seat(ctx: RunContext) -> InputRequired:
        """Ask for the seat."""
        await gate.wait()
        return InputRequired("Window or aisle?")

    async with (
        a2a_door(handler_for(agent), inbox="queue") as door,
        streaming(door, send("Book a seat.", "start")) as first,
    ):
        await until(lambda: read and first.events, "the booking did not start")
        task, thread = first.task["id"], first.task["contextId"]
        change = send("Actually Saturday", "change", context_id=thread, task_id=task)
        async with streaming(door, change) as second:
            await until(lambda: second.events, "the follow-up was not admitted")
            gate.set()
            await asyncio.wait_for(asyncio.gather(first.reader, second.reader), timeout=5)
            for stream in (first, second):
                assert stream.final()["taskId"] == task
                assert stream.final()["status"]["state"] == "TASK_STATE_COMPLETED"
                assert stream.answer() == ["Booked for Saturday."]
    assert read[-1] == "message: Actually Saturday"


@pytest.mark.parametrize("inbox", ["queue", "live"])
async def test_a_follow_up_is_refused_when_its_task_is_canceled(a2a_door: Door, inbox: str) -> None:
    """A follow-up that waited for a canceled task never runs; each send hears the refusal an
    ended task gives."""
    started = asyncio.Event()
    calls: list[str] = []

    async def book(ctx: A2ASessionContext) -> None:
        calls.append(ctx.message.text_content or "")
        started.set()
        await asyncio.Future[None]()

    async with (
        a2a_door(book, inbox=inbox) as door,
        streaming(door, send("Book Friday", "start")) as first,
    ):
        await until(lambda: started.is_set() and first.events, "the booking did not start")
        task, thread = first.task["id"], first.task["contextId"]

        def follow_up(message_id: str) -> dict[str, object]:
            return send("Actually Saturday", message_id, context_id=thread, task_id=task)

        blocking = asyncio.create_task(door.post("/v1", json=follow_up("blocking")))
        async with streaming(door, follow_up("streaming")) as second:
            await until(lambda: second.events, "the follow-up was not admitted")
            listing: dict[str, object] = {"jsonrpc": "2.0", "id": 4, "method": "tasks/list"}
            listing["params"] = {"contextId": thread}
            async with asyncio.timeout(10):  # until the blocking send was admitted too
                while (await door.post("/v1", json=listing)).json()["result"]["totalSize"] < 3:
                    await asyncio.sleep(0.01)
            await cancel_task(door, task, thread)
            answered = (await asyncio.wait_for(blocking, timeout=10)).json()
            await asyncio.wait_for(second.reader, timeout=10)
        late = (await door.post("/v1", json=follow_up("late"))).json()

    assert calls == ["Book Friday"]
    assert second.task["id"] == task
    assert late["error"]["message"] == "a follow-up to a terminal task must start a new task"
    assert answered["error"] == second.error == late["error"]


async def test_a_follow_up_is_refused_while_its_canceled_turn_still_works(a2a_door: Door) -> None:
    """On `queue`, a follow-up that waits for the partition of a canceled task is refused before
    the canceled turn lets the partition go."""
    started, release = asyncio.Event(), asyncio.Event()
    calls: list[str] = []

    async def book(ctx: A2ASessionContext) -> None:
        calls.append(ctx.message.text_content or "")
        started.set()
        try:
            await asyncio.Future[None]()
        finally:
            await release.wait()

    async with (
        a2a_door(book, inbox="queue", wait_timeout=timedelta(seconds=0.2)) as door,
        streaming(door, send("Book Friday", "start")) as first,
    ):
        await until(lambda: started.is_set() and first.events, "the booking did not start")
        task, thread = first.task["id"], first.task["contextId"]
        change = send("Actually Saturday", "change", context_id=thread, task_id=task)
        async with streaming(door, change) as second:
            await until(lambda: second.events, "the follow-up was not admitted")
            await asyncio.sleep(1)  # past its wait: it still waits for the open task
            assert not second.reader.done()
            await cancel_task(door, task, thread)
            await asyncio.wait_for(second.reader, timeout=10)
        late = (await door.post("/v1", json=change | {"id": 9})).json()
        release.set()

    assert calls == ["Book Friday"]
    assert second.error is not None and second.error == late["error"]
    assert second.error["message"] == "a follow-up to a terminal task must start a new task"


STEAL_LEASE = """
import sqlite3, sys
with sqlite3.connect(sys.argv[1]) as db:
    db.execute("UPDATE partitions SET lease_holder = 'other', lease_token = 'taken'")
"""


def steal_lease(tmp_path: Path) -> None:
    """Gives the only thread's lease to another worker."""
    (thread,) = (tmp_path / "storage").rglob("AT_*.sqlite")
    # its own process: a second SQLite in this one drops the file locks of the first
    subprocess.run([sys.executable, "-c", STEAL_LEASE, thread], check=True)


@pytest.mark.parametrize("asked", [False, True])
@pytest.mark.parametrize("inbox", ["queue", "live"])
async def test_a_lost_turn_stops_a_tool_outside_a_block(
    a2a_door: Door, tmp_path: Path, inbox: str, asked: bool
) -> None:
    """A turn whose lease another worker took stops its tool where it waits, also after a cancel
    that only asked it to."""
    started, heard, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()
    agent = Agent(name="booking", instructions="Help.", llm=FakeLLM([tool_call("book")]))

    @agent.tool
    async def book(ctx: RunContext) -> str:
        """Book a table."""

        async def listen() -> None:
            try:
                async with ctx.allow_cancellation():
                    await asyncio.Future[None]()
            finally:
                heard.set()

        listener = asyncio.create_task(listen())
        started.set()
        try:
            await asyncio.wait([listener])
            await asyncio.Future[None]()
        finally:
            stopped.set()
        return "unreachable"

    async with (
        a2a_door(handler_for(agent), inbox=inbox) as door,
        streaming(door, send("Book Friday", "start")) as stream,
    ):
        await until(lambda: started.is_set() and stream.events, "the tool did not start")
        if asked:
            await cancel_task(door, stream.task["id"], stream.task["contextId"])
            await asyncio.wait_for(heard.wait(), timeout=10)
            assert not stopped.is_set()
        steal_lease(tmp_path)
        await asyncio.wait_for(stopped.wait(), timeout=10)


async def test_a_lost_turn_leaves_a_canceled_tools_cleanup_running(
    a2a_door: Door, tmp_path: Path
) -> None:
    """A tool that a cancel already stopped ends its cleanup when its turn is lost too."""
    cleaning, release, cleaned = asyncio.Event(), asyncio.Event(), asyncio.Event()
    lost = asyncio.Event()
    model = FakeLLM([[tool_call("find", call_id="c1"), tool_call("pay", call_id="c2")]])
    agent = Agent(name="booking", instructions="Help.", llm=model)

    @agent.tool
    async def find(ctx: RunContext) -> str:
        """Find a table."""
        try:
            async with ctx.allow_cancellation():
                await asyncio.Future[None]()
        finally:
            cleaning.set()
            await release.wait()
            cleaned.set()
        return "unreachable"

    @agent.tool
    async def pay(ctx: RunContext) -> str:
        """Pay for it."""
        try:
            await asyncio.Future[None]()
        finally:
            lost.set()
        return "unreachable"

    async with (
        a2a_door(handler_for(agent), inbox="queue") as door,
        streaming(door, send("Book Friday", "start")) as stream,
    ):
        await until(lambda: model.requests and stream.events, "the tools did not start")
        await cancel_task(door, stream.task["id"], stream.task["contextId"])
        await asyncio.wait_for(cleaning.wait(), timeout=10)
        steal_lease(tmp_path)
        await asyncio.wait_for(lost.wait(), timeout=10)
        release.set()
        await asyncio.wait_for(cleaned.wait(), timeout=10)


async def test_only_an_explicit_task_id_continues_a_task_on_a_live_endpoint(
    a2a_door: Door,
) -> None:
    """A message without `taskId` is new work for the current agent with its own task, even
    while another task waits for input; the question is answered only by naming its task."""
    service = BookingService()
    async with a2a_door(handler_for(front_desk(service)), inbox="live") as door:
        asked = (await door.post("/v1", json=send("Which room?", "m-ask"))).json()["result"]["task"]
        thread = asked["contextId"]
        assert asked["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"

        unaddressed = (
            await door.post("/v1", json=send("When is check-in?", "m-new", context_id=thread))
        ).json()["result"]["task"]
        assert unaddressed["id"] != asked["id"]
        assert unaddressed["status"]["state"] == "TASK_STATE_COMPLETED"
        assert unaddressed["artifacts"][0]["parts"][0]["text"] == "Check-in is at 3pm."
        still = await get_task(door, asked["id"], thread)
        assert still["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"

        answered = (
            await door.post(
                "/v1",
                json=send("The double.", "m-answer", context_id=thread, task_id=asked["id"]),
            )
        ).json()["result"]["task"]

    assert answered["id"] == asked["id"]
    assert answered["status"]["state"] == "TASK_STATE_COMPLETED"
    assert answered["artifacts"][0]["parts"][0]["text"] == "The double it is."
    for task in (asked, unaddressed, answered):
        assert MERGED_INTO not in json.dumps(task)


async def test_a_per_channel_map_runs_delegation_live_and_batches_direct_messages(
    a2a_door: Door,
) -> None:
    """`inbox={"delegation": "live", "a2a": "batch"}`: delegated messages each keep their own
    task under the live owner, while a burst of direct messages is answered as one turn, the
    earlier task pointing at the later with `mergedInto`, all before the held booking ends."""
    service = BookingService()
    async with (
        a2a_door(
            handler_for(front_desk(service)), inbox={"delegation": "live", "a2a": "batch"}
        ) as door,
        streaming(door, send("Reserve a room.", "m-booking", kind="delegation")) as booking,
    ):
        await until(lambda: booking.progress(), "the delegated tool's progress was not streamed")
        thread = booking.task["contextId"]
        async with streaming(
            door, send("Is breakfast included?", "m-side", context_id=thread, kind="delegation")
        ) as side:
            await until(service.pause.started.is_set, "the side question's turn did not start")
            async with streaming(
                door, send("Book a taxi.", "m-direct-1", context_id=thread)
            ) as first:
                await until(lambda: first.events, "the first direct message was not admitted")
                async with streaming(
                    door, send("When is check-in?", "m-direct-2", context_id=thread)
                ) as last:
                    await until(lambda: last.events, "the second direct message was not admitted")
                    service.pause.release()
                    await until(
                        lambda: side.reader.done() and first.reader.done() and last.reader.done(),
                        "the side question and the direct burst were not answered",
                    )
        assert service.effects == [] and not booking.reader.done(), "the booking is still held"
        service.gate.set()
        await until(lambda: booking.reader.done(), "the booking did not settle")

    assert booking.final()["status"]["state"] == "TASK_STATE_COMPLETED"
    assert "Booked reservation R1." in "".join(booking.answer())
    assert service.effects == [booking.task["id"]]
    assert side.final()["status"]["state"] == "TASK_STATE_COMPLETED"
    assert side.answer() == ["Breakfast is included."]
    assert (
        first.final()["status"]["state"]
        == last.final()["status"]["state"]
        == ("TASK_STATE_COMPLETED")
    )
    assert last.answer() == ["Your taxi is booked and check-in is at 3pm."]
    assert MERGED_INTO not in json.dumps(last.final())
    assert json.dumps(first.final()).count(last.task["id"]) == 1, "the earlier one is merged"
    assert MERGED_INTO in json.dumps(first.final())
    for stream in (booking, side):
        assert MERGED_INTO not in json.dumps(stream.events)


async def test_a_standalone_bound_run_settles_its_held_tool_before_returning() -> None:
    """Outside a live endpoint a bound run is not a hidden live owner: admitted progress does
    not release the run, which returns only once the body it started has delivered its result."""
    service = BookingService()
    store = ContextStore()
    run = asyncio.create_task(front_desk(service).run("Reserve a room.", context=store.bind()))
    await until(service.updated.is_set, "the tool's progress was not admitted")
    assert not run.done(), "the run returned while its tool body was still held"
    assert not service.acknowledged.is_set(), "progress released the model turn"

    service.gate.set()
    result = await asyncio.wait_for(run, 2)

    assert result.status == "completed"
    assert result.output == "Booked reservation R1."
    assert service.effects == [None]


async def test_an_unbound_run_in_a_live_handler_is_not_a_hidden_live_owner(a2a_door: Door) -> None:
    """A handler's run without the endpoint's binding settles its own body: progress reaches the
    task, but it releases no model turn, and the task ends with the body's result."""
    service = BookingService()
    agent = front_desk(service)

    async def handler(ctx: A2ASessionContext) -> object:
        return await agent.run(ctx.message)

    async with (
        a2a_door(handler, inbox="live") as door,
        streaming(door, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(service.updated.is_set, "the tool's progress was not admitted")
        assert not booking.reader.done() and not service.acknowledged.is_set()
        service.gate.set()
        await until(lambda: booking.reader.done(), "the booking did not settle")

    assert booking.final()["status"]["state"] == "TASK_STATE_COMPLETED"
    assert booking.answer() == ["Booked reservation R1."]
    assert service.effects == [booking.task["id"]]


async def test_a_live_turn_that_works_past_the_inbox_poll_completes(a2a_door: Door) -> None:
    """A tool that works past the owner's inbox poll without reporting completes its task."""
    agent = Agent(
        name="desk",
        instructions="Help.",
        llm=FakeLLM([tool_call("search"), "Your room is booked."]),
    )

    @agent.tool
    async def search(ctx: RunContext) -> str:
        """Search for a room."""
        await asyncio.sleep(1.5)
        return "Room 12"

    async with a2a_door(handler_for(agent), inbox="live") as door:
        response = await door.post("/v1", json=send("Book a room.", "m-book"))

    task = response.json()["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_COMPLETED"
    assert task["artifacts"][0]["parts"][0]["text"] == "Your room is booked."


async def test_a_request_canceled_before_its_turn_leaves_the_running_live_task_alone(
    a2a_door: Door,
) -> None:
    """A request canceled before the owner picks it up leaves a running turn's result delivered."""
    hold = Hang()
    agent = Agent(
        name="desk",
        instructions="Help.",
        llm=FakeLLM({"Reserve a room.": tool_call("reserve"), "Room 12": "Your room is booked."}),
    )

    @agent.tool
    async def reserve(ctx: RunContext) -> str:
        """Reserve the room."""
        await hold.wait()
        return "Room 12"

    async with (
        a2a_door(handler_for(agent), inbox="live") as door,
        streaming(door, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(hold.started.is_set, "the booking tool did not start")
        thread = booking.task["contextId"]
        async with streaming(door, send("Book a taxi.", "m-taxi", context_id=thread)) as taxi:
            await until(lambda: taxi.events, "the taxi request was not admitted")
            cancel = {"id": taxi.task["id"], "contextId": thread}
            await door.post(
                "/v1", json={"jsonrpc": "2.0", "id": 3, "method": "tasks/cancel", "params": cancel}
            )
            await asyncio.sleep(1.2)
            hold.release()
            await until(lambda: booking.reader.done(), "the booking task did not settle", 5)
        taxi_task = await get_task(door, taxi.task["id"], thread)

    assert booking.final()["status"]["state"] == "TASK_STATE_COMPLETED"
    assert booking.answer() == ["Your room is booked."]
    assert taxi_task["status"]["state"] == "TASK_STATE_CANCELED"


async def test_a_live_turns_model_failure_fails_the_task_with_the_providers_error(
    a2a_door: Door,
) -> None:
    """A provider error under a live owner reaches the handler as the provider raised it, as it
    does outside live; it used to surface as a `TypeError` building a fallback `APIError`."""
    agent = Agent(name="desk", instructions="Help.", llm=FakeLLM([KeyError("boom")]))
    raised: list[BaseException] = []

    async def handler(ctx: A2ASessionContext) -> object:
        try:
            return await agent.run(ctx.message, context=ctx.store.bind())
        except BaseException as error:
            raised.append(error)
            raise

    async with a2a_door(handler, inbox="live") as door:
        task = (await door.post("/v1", json=send("Start", "m-start"))).json()["result"]["task"]

    assert task["status"]["state"] == "TASK_STATE_FAILED"
    assert [type(error) for error in raised] == [KeyError]


async def test_every_waiter_of_a_failed_live_turn_raises_the_providers_error(
    a2a_door: Door,
) -> None:
    """A live turn failing at the provider fails every request it served with the provider's own
    error; the first waiter used to take it, leaving the others a broken fallback."""
    service = BookingService()
    agent = front_desk(service)
    raised: list[BaseException] = []

    async def handler(ctx: A2ASessionContext) -> object:
        try:
            return await agent.run(ctx.message, context=ctx.store.bind())
        except BaseException as error:
            raised.append(error)
            raise

    async with (
        a2a_door(handler, inbox={"delegation": "live", "a2a": "batch"}) as door,
        streaming(door, send("Reserve a room.", "m-booking", kind="delegation")) as booking,
    ):
        await until(lambda: booking.progress(), "the delegated tool's progress was not streamed")
        thread = booking.task["contextId"]
        async with streaming(
            door, send("Is breakfast included?", "m-side", context_id=thread, kind="delegation")
        ) as side:
            await until(service.pause.started.is_set, "the side question's turn did not start")
            async with streaming(door, send("Cancel it.", "m-1", context_id=thread)) as first:
                await until(lambda: first.events, "the first direct message was not admitted")
                async with streaming(door, send("Cancel all.", "m-2", context_id=thread)) as last:
                    await until(lambda: last.events, "the second direct message was not admitted")
                    service.pause.release()
                    await until(
                        lambda: side.reader.done() and first.reader.done() and last.reader.done(),
                        "the side question and the failed burst did not settle",
                    )
        service.gate.set()
        await until(lambda: booking.reader.done(), "the booking did not settle")

    assert last.final()["status"]["state"] == "TASK_STATE_FAILED"
    assert raised, "the failed turn raised in its handler"
    assert all(isinstance(error, APIStatusError) for error in raised), raised
