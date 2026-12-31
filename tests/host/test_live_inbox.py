"""An `inbox="live"` endpoint: one owner keeps a held tool body running while later messages get
their own tasks and answers, and the body's result returns to the task that started it."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from datetime import timedelta

import httpx
import pytest

from livekit.agents import (
    Agent,
    APIStatusError,
    DelegationOptions,
    InputRequired,
    RunContext,
    VoiceSession,
    _core,
)
from livekit.agents._generated.a2a_metadata import KIND, MERGED_INTO
from livekit.agents.a2a import A2ASessionContext, AgentClient, RemoteAgent
from livekit.agents.llm import ChatContext
from livekit.agents.storage import ContextStore
from tests.fakes import FakeLLM, Hang, Reply, before_status, tool_call, until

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
        self.reader: asyncio.Task[None]

    async def read(self) -> None:
        async with self.door.stream("POST", "/v1", json=self.body) as response:
            async for line in response.aiter_lines():
                if line.startswith("data:"):
                    self.events.append(json.loads(line.removeprefix("data:"))["result"])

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


async def chunks(*parts: str) -> AsyncIterator[str]:
    for part in parts:
        yield part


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


async def test_a_delegated_change_of_a_merged_task_gets_the_owners_answer(a2a_door: Door) -> None:
    """Two calls share a turn, which merges the first call's task; a change then names that task."""
    release = asyncio.Event()
    turns: list[str] = []
    calls = {
        "table": tool_call("hotel", request="table"),
        "terrace": tool_call("hotel", request="terrace"),
    }

    async def book(ctx: A2ASessionContext) -> str:
        turns.append(ctx.message.text_content or "")
        if len(turns) == 1:
            await release.wait()
        return f"Done: {turns[-1]}"

    def frontend(history: ChatContext) -> Reply:
        last = before_status(history)[-1]
        return calls.get(last.text_content or "", "Okay.") if last.type == "message" else "Okay."

    def outputs() -> list[str]:
        return [i.output for i in session.history.items if i.type == "function_call_output"]

    async with (
        a2a_door(book, inbox="batch", debounce=timedelta(seconds=0.3)) as door,
        VoiceSession(vad=None, delegation=DelegationOptions(routing_model=None)) as session,
    ):
        remote = RemoteAgent(str(door.base_url).rstrip("/"), name="hotel", token="t")
        await session.start(
            Agent(
                name="front", instructions="Help.", tools=[remote.as_tool()], llm=FakeLLM(frontend)
            )
        )
        await session.generate_reply(user_input="table")
        await until(outputs, "the first call was not admitted")
        merged = outputs()[0].split()[2]
        calls["Friday"] = tool_call("hotel", request="Friday", task_id=merged)
        await session.generate_reply(user_input="terrace")
        await until(lambda: turns, "no shared turn")
        await session.generate_reply(user_input="Friday")
        await until(lambda: len(outputs()) == 3, "the change was not admitted")
        release.set()
        await until(lambda: "Done: Friday" in outputs()[1], "the answer never arrived", 5)
    assert turns == ["table\nterrace", "Friday"]


@pytest.mark.parametrize("inbox", ["queue", "live", "batch"])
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
@pytest.mark.parametrize("inbox", ["queue", "live", "batch"])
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
            # sent later, and it names no task: once its wait ran out, so did the correction's
            async with streaming(door, send("Any parking?", "side", context_id=thread)) as side:
                await until(lambda: side.reader.done(), "the question did not run out of its wait")
                assert side.final()["status"]["state"] == "TASK_STATE_FAILED"  # type: ignore[index]
            release.set()
            await asyncio.wait_for(asyncio.gather(first.reader, second.reader), timeout=5)
            for stream in (first, second):
                assert stream.final()["taskId"] == task
                assert stream.answer() == ["Saturday"]
        assert calls == [task, task]


async def test_a_batched_correction_keeps_its_task_when_another_message_follows(
    a2a_door: Door,
) -> None:
    """A `batch` turn answers one task: a later message without a task is the next turn's."""
    release = asyncio.Event()
    turns: list[tuple[str, str]] = []

    async def desk(ctx: A2ASessionContext) -> str:
        turns.append((ctx.task_id, ctx.message.text_content or ""))
        if len(turns) == 1:
            await release.wait()
        return f"Done: {turns[-1][1]}"

    async with (
        a2a_door(desk, inbox="batch") as door,
        streaming(door, send("Book Friday", "start")) as first,
    ):
        await until(lambda: turns and first.events, "the booking did not start")
        task, thread = first.task["id"], first.task["contextId"]
        change = send("Actually Saturday", "change", context_id=thread, task_id=task)
        async with streaming(door, change) as second:
            await until(lambda: second.events, "the correction was not admitted")
            async with streaming(door, send("Any parking?", "side", context_id=thread)) as side:
                await until(lambda: side.events, "the question was not admitted")
                release.set()
                await asyncio.wait_for(asyncio.gather(first.reader, side.reader), timeout=5)
                assert first.answer() == ["Done: Actually Saturday"]
                assert side.answer() == ["Done: Any parking?"]
                assert turns[1:] == [
                    (task, "Actually Saturday"),
                    (side.task["id"], "Any parking?"),
                ]


async def test_two_changes_in_one_batch_turn_end_on_their_task(a2a_door: Door) -> None:
    """The requests of a task end on that task when one `batch` turn takes both changes."""
    release = asyncio.Event()
    turns: list[str] = []

    async def book(ctx: A2ASessionContext) -> str:
        turns.append(ctx.message.text_content or "")
        if len(turns) == 1:
            await release.wait()
        return f"Done: {turns[-1]}"

    async with (
        a2a_door(book, inbox="batch") as door,
        streaming(door, send("Book Friday", "start")) as first,
    ):
        await until(lambda: turns and first.events, "the booking did not start")
        task, thread = first.task["id"], first.task["contextId"]
        day = send("Actually Saturday", "day", context_id=thread, task_id=task)
        size = send("Seven people", "size", context_id=thread, task_id=task)
        async with streaming(door, day) as second, streaming(door, size) as third:
            await until(lambda: second.events and third.events, "the changes were not admitted")
            release.set()
            streams = (first, second, third)
            await asyncio.wait_for(asyncio.gather(*(s.reader for s in streams)), timeout=5)
            for stream in streams:
                assert stream.task["id"] == stream.final()["taskId"] == task
                assert stream.answer() == [f"Done: {turns[1]}"]
    assert sorted(turns[1].splitlines()) == ["Actually Saturday", "Seven people"]


@pytest.mark.parametrize("named", ["first", "first first", "first owner", "owner first"])
@pytest.mark.parametrize("asked", [False, True], ids=["batch", "question"])
async def test_corrections_of_a_merged_task_change_the_task_that_answers_it(
    a2a_door: Door, asked: bool, named: str
) -> None:
    """A task answered under another task's id stands for it; each request ends on the id it named."""
    release = asyncio.Event()
    turns: list[tuple[str, str]] = []

    async def book(ctx: A2ASessionContext) -> object:
        turns.append((ctx.task_id, ctx.message.text_content or ""))
        if asked and len(turns) == 1:
            return InputRequired("Which day?")
        if len(turns) == 1 + asked:
            await release.wait()
        return f"Done: {turns[-1][1]}"

    inbox, debounce = ("queue", 0.0) if asked else ("batch", 0.2)
    async with (
        a2a_door(book, inbox=inbox, debounce=timedelta(seconds=debounce)) as door,
        streaming(door, send("Book a table", "start")) as first,
        AsyncExitStack() as stack,
    ):
        await until(lambda: first.reader.done() if asked else first.events, "not admitted")
        merged, thread = first.task["id"], first.task["contextId"]
        more = await stack.enter_async_context(
            streaming(door, send("Friday, seven people", "more", context_id=thread))
        )
        await until(lambda: len(turns) == 1 + asked and more.events, "no shared turn")
        owner = more.task["id"]
        targets = [merged if name == "first" else owner for name in named.split()]
        changes: list[Stream] = []
        for i, target in enumerate(targets):
            body = send(f"Change {i}", f"change-{i}", context_id=thread, task_id=target)
            change = await stack.enter_async_context(streaming(door, body))
            await until(lambda change=change: change.events, "a correction was not admitted")
            changes.append(change)
        release.set()
        streams = (first, more, *changes)
        await asyncio.wait_for(asyncio.gather(*(s.reader for s in streams)), timeout=5)
        resend = [c.body | {"method": "message/send"} for c in changes]
        again = [(await door.post("/v1", json=b)).json()["result"]["task"] for b in resend]
    corrected = turns[1 + asked :]
    assert {task for task, _ in corrected} == {owner}
    asks = [line for _, text in corrected for line in text.splitlines()]
    assert asks == [f"Change {i}" for i in range(len(targets))]
    answer = [f"Done: {corrected[-1][1]}"]
    assert more.final()["taskId"] == owner and more.answer() == answer
    assert first.final()["taskId"] == merged
    if not asked:
        assert first.final()["metadata"][MERGED_INTO] == owner
    for change, resent, target in zip(changes, again, targets, strict=True):
        assert change.task["id"] == change.final()["taskId"] == resent["id"] == target
        assert change.final()["status"]["state"] == "TASK_STATE_COMPLETED"
        # the answer is the owner's: a request that named the merged task is sent there
        assert change.answer() == (answer if target == owner else [])
        if target == merged:
            assert change.final()["metadata"][MERGED_INTO] == owner
            assert resent["metadata"][MERGED_INTO] == owner


@pytest.mark.parametrize("inbox", ["queue", "live", "batch"])
async def test_a_correction_of_a_task_canceled_meanwhile_does_not_run(
    a2a_door: Door, inbox: str
) -> None:
    """The correction's request ends with the canceled task, not with work of its own."""
    release = asyncio.Event()
    turns: list[str] = []

    async def book(ctx: A2ASessionContext) -> str:
        turns.append(ctx.message.text_content or "")
        await release.wait()
        return "Friday"

    async with (
        a2a_door(book, inbox=inbox) as door,
        streaming(door, send("Book Friday", "start")) as first,
    ):
        await until(lambda: turns and first.events, "the booking did not start")
        task, thread = first.task["id"], first.task["contextId"]
        change = send("Actually Saturday", "change", context_id=thread, task_id=task)
        async with streaming(door, change) as second:
            await until(lambda: second.events, "the correction was not admitted")
            params = {"id": task, "contextId": thread}
            cancel = {"jsonrpc": "2.0", "id": 3, "method": "tasks/cancel", "params": params}
            assert "result" in (await door.post("/v1", json=cancel)).json()
            release.set()
            await asyncio.wait_for(asyncio.gather(first.reader, second.reader), timeout=5)
    for stream in (first, second):
        assert stream.task["id"] == stream.final()["taskId"] == task
        assert stream.final()["status"]["state"] == "TASK_STATE_CANCELED"
    assert turns == ["Book Friday"]


@pytest.mark.parametrize("inbox", ["queue", "live", "batch"])
async def test_a_corrected_answer_replaces_the_text_already_streamed(
    a2a_door: Door, inbox: str
) -> None:
    """The first caller's stream and reply end with the corrected answer alone."""
    release = asyncio.Event()
    turns: list[A2ASessionContext] = []

    async def book(ctx: A2ASessionContext) -> AsyncIterator[str]:
        turns.append(ctx)
        if len(turns) == 1:
            await release.wait()
            yield "Friday"
        else:
            yield "Saturday"

    async with a2a_door(book, inbox=inbox) as door:
        client = AgentClient(str(door.base_url).rstrip("/"), token="t")
        first = await client.send("Book Friday")
        await until(lambda: turns, "the booking did not start")
        change = await client.send(
            "Actually Saturday", thread_id=first.thread_id, task_id=turns[0].task_id
        )
        release.set()
        for reply in (first, change):
            update = [update async for update in reply][-1]
            assert [part.text for a in update.artifacts for part in a.parts] == ["Saturday"]
            assert update.text == "Saturday"
        await client.aclose()


@pytest.mark.parametrize("inbox", ["queue", "live", "batch"])
@pytest.mark.parametrize("outcome", [None, InputRequired("Which day?"), RuntimeError("closed")])
async def test_text_of_an_overtaken_turn_goes_when_the_outcome_has_no_answer(
    a2a_door: Door, inbox: str, outcome: object
) -> None:
    """No output, a question and a failure clear the text that the turn before them streamed."""
    release = asyncio.Event()
    turns: list[A2ASessionContext] = []

    async def book(ctx: A2ASessionContext) -> object:
        turns.append(ctx)
        if len(turns) == 1:
            await release.wait()
            return await ctx.stream(chunks("Booked for Friday"))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async with (
        a2a_door(book, inbox=inbox) as door,
        streaming(door, send("Book Friday", "start")) as first,
    ):
        await until(lambda: turns and first.events, "the booking did not start")
        task, thread = first.task["id"], first.task["contextId"]
        change = send("Never mind", "change", context_id=thread, task_id=task)
        async with streaming(door, change) as second:
            await until(lambda: second.events, "the correction was not admitted")
            release.set()
            await asyncio.wait_for(first.reader, timeout=5)
    streamed, cleared = (e["artifactUpdate"] for e in first.events if "artifactUpdate" in e)
    assert cleared["artifact"]["artifactId"] == streamed["artifact"]["artifactId"]
    assert (cleared["artifact"]["parts"], cleared["append"]) == ([{"text": ""}], False)


@pytest.mark.parametrize("inbox", ["queue", "live", "batch"])
async def test_text_of_a_lone_turn_with_no_output_stays(a2a_door: Door, inbox: str) -> None:
    """A handler that streams text and returns nothing keeps its text when nobody overtook it."""

    async def book(ctx: A2ASessionContext) -> None:
        await ctx.stream(chunks("One moment"))

    async with a2a_door(book, inbox=inbox) as door:
        client = AgentClient(str(door.base_url).rstrip("/"), token="t")
        update = [update async for update in await client.send("Book Friday")][-1]
        assert update.text == "One moment"
        await client.aclose()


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
        _core.skip_host_time(1.5)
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
            _core.skip_host_time(1.2)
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
