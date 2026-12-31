"""An `inbox="live"` endpoint: one owner keeps a held tool body running while later messages get
their own tasks and answers, and the body's result returns to the task that started it."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager, closing
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from livekit.agents import (
    Agent,
    APIStatusError,
    DelegationOptions,
    InputRequired,
    RunContext,
    TextSession,
    VoiceSession,
    _core,
)
from livekit.agents._generated.a2a_metadata import KIND, MERGED_INTO
from livekit.agents.a2a import A2ASessionContext, AgentClient, RemoteAgent
from livekit.agents.llm import ChatContext, FunctionTool
from livekit.agents.storage import ContextStore, Storage, Thread
from tests.fakes import FakeLLM, Hang, Reply, before_status, tool_call, until

from .a2a_door import message_send
from .a2a_peer import Peer
from .test_delegation_tasks import call_route, travel_task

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


def handler_for(
    agent: Agent, delegation: DelegationOptions | None = None
) -> Callable[[A2ASessionContext], object]:
    async def handler(ctx: A2ASessionContext) -> object:
        return await agent.run(ctx.message, context=ctx.store.bind(), delegation=delegation)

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


def asking_desk(*routing: Hang) -> tuple[Agent, DelegationOptions]:
    """A desk that asks for the day, and a routing model that takes the next message as the
    answer, after each pause of ``routing``."""

    def reply(chat_ctx: ChatContext) -> Reply:
        said = last_said(chat_ctx)
        return tool_call("ask") if said == "Book a table" else f"Done: {said}"

    desk = Agent(name="desk", instructions="Help.", llm=FakeLLM(reply))

    @desk.tool
    async def ask(ctx: RunContext) -> InputRequired:
        """Ask for the day."""
        return InputRequired("Which day?")

    answers = tool_call("route_input_response", candidates=[0], unclear=False)
    return desk, DelegationOptions(routing_model=FakeLLM(lambda _: [*routing, answers]))


@pytest.mark.parametrize("named", ["first", "first first", "first owner", "owner first"])
@pytest.mark.parametrize("asked", [False, True], ids=["batch", "question"])
async def test_corrections_of_a_merged_task_change_the_task_that_answers_it(
    a2a_door: Door, asked: bool, named: str
) -> None:
    """A task answered under another task's id stands for it; each request ends on the id it named."""
    release, routing = asyncio.Event(), Hang()
    turns: list[tuple[str, str]] = []
    desk, routed = asking_desk(routing)

    async def book(ctx: A2ASessionContext) -> object:
        turns.append((ctx.task_id, ctx.message.text_content or ""))
        if asked:
            # the second message answers the question of the first task once it is routed
            return await desk.run(ctx.message, context=ctx.store.bind(), delegation=routed)
        if len(turns) == 1:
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
        routing.release()
        streams = (first, more, *changes)
        await asyncio.wait_for(asyncio.gather(*(s.reader for s in streams)), timeout=5)
        resend = [c.body | {"method": "message/send"} for c in changes]
        again = [(await door.post("/v1", json=b)).json()["result"]["task"] for b in resend]
    corrected = turns[1 + asked :]
    assert {task for task, _ in corrected} == {owner}
    asks = [line for _, text in corrected for line in text.splitlines()]
    assert asks == [f"Change {i}" for i in range(len(targets))]
    answer = [f"Done: {corrected[-1][1]}"]

    def told(stream: Stream) -> list[str]:
        # an agent streams its text before a change overtakes it, and the outcome replaces it
        return stream.answer()[-1:] if asked else stream.answer()

    assert more.final()["taskId"] == owner and told(more) == answer
    assert first.final()["taskId"] == merged
    if not asked:
        assert first.final()["metadata"][MERGED_INTO] == owner
    for change, resent, target in zip(changes, again, targets, strict=True):
        assert change.task["id"] == change.final()["taskId"] == resent["id"] == target
        assert change.final()["status"]["state"] == "TASK_STATE_COMPLETED"
        # the answer is the owner's: a request that named the merged task is sent there
        assert told(change) == (answer if target == owner else [])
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


@pytest.mark.parametrize("kind", ["delegation", None])
@pytest.mark.parametrize("inbox", ["queue", "batch"])
async def test_a_new_request_leaves_a_waiting_task_waiting(
    a2a_door: Door, inbox: str, kind: str | None
) -> None:
    """Two requests ask for a card in one conversation, and each task ends with its own answer."""
    requests: dict[str, str] = {}

    async def payments(ctx: A2ASessionContext) -> str | InputRequired:
        text = ctx.message.text_content or ""
        if ctx.task_id not in requests:
            requests[ctx.task_id] = text
            return InputRequired("Which card?")
        return f"{requests[ctx.task_id]}: paid with {text}"

    async with a2a_door(payments, inbox=inbox) as door:
        body = send("Flight", "m-flight", kind=kind)
        flight = (await door.post("/v1", json=body)).json()["result"]["task"]
        thread = flight["contextId"]
        body = send("Hotel", "m-hotel", context_id=thread, kind=kind)
        hotel = (await door.post("/v1", json=body)).json()["result"]["task"]
        assert hotel["id"] != flight["id"]
        for task in (flight, hotel):
            saved = await get_task(door, task["id"], thread)
            assert saved["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"  # type: ignore[index]

        for task, card in ((flight, "Visa"), (hotel, "Amex")):
            answer = send(card, f"m-{card}", context_id=thread, task_id=task["id"], kind=kind)
            assert "result" in (await door.post("/v1", json=answer)).json()
            # a batch request returns its own receipt, so the result is read from the task
            saved = await get_task(door, task["id"], thread)
            text = saved["artifacts"][0]["parts"][0]["text"]  # type: ignore[index]
            assert text == f"{requests[task['id']]}: paid with {card}"


@dataclass
class Router:
    """A routing model that takes the message as the answer to every question it is offered."""

    offered: list[tuple[str, list[str]]] = field(default_factory=list)
    histories: list[str] = field(default_factory=list)

    def options(self) -> DelegationOptions:
        return DelegationOptions(routing_model=FakeLLM(self.route))

    def route(self, chat_ctx: ChatContext) -> Reply:
        prompt = json.loads(chat_ctx.items[-1].text_content or "")  # type: ignore[union-attr]
        if "proposed_call" in prompt:
            answers = prompt["candidates"][0]["responses"]
            action = "respond" if answers else "continue"
            return call_route(prompt, action, prompt["candidates"][0]["task_id"])
        questions = [candidate["question"] for candidate in prompt["candidates"]]
        self.offered.append((prompt["latest_message"], questions))
        self.histories.append(json.dumps(prompt["history"]))
        selected = list(range(len(questions)))
        return tool_call("route_input_response", candidates=selected, unclear=False)


def last_said(chat_ctx: ChatContext) -> str:
    said = [i for i in chat_ctx.items if i.type == "message" and i.role == "user"]
    return said[-1].text_content or ""


def outputs(chat_ctx: ChatContext) -> list[str]:
    return [i.output for i in chat_ctx.items if i.type == "function_call_output"]


def booking_desk(
    reply: Callable[[ChatContext], Reply], *tools: FunctionTool
) -> tuple[Agent, list[str]]:
    """A desk that reads each booking back, and the days it booked."""
    agent = Agent(name="desk", instructions="Help.", llm=FakeLLM(reply), tools=list(tools))
    booked: list[str] = []

    @agent.tool(needs_approval=lambda ctx, day: f"Book {day}?")
    async def book(ctx: RunContext, day: str) -> str:
        """Book a day."""
        booked.append(day)
        return f"Booked {day}."

    return agent, booked


@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])
async def test_a_managed_desk_is_offered_only_the_questions_of_the_messages_task(
    a2a_door: Door, inbox: str
) -> None:
    """Two bookings wait for a yes: each answer approves the booking its task asked about."""
    router = Router()

    def reply(chat_ctx: ChatContext) -> Reply:
        last = chat_ctx.items[-1]
        if last.type == "function_call_output":
            return last.output
        return tool_call("book", day=last_said(chat_ctx).split()[-1])

    agent, booked = booking_desk(reply)
    async with a2a_door(handler_for(agent, router.options()), inbox=inbox) as door:
        body = send("Book friday", "m-friday", kind="delegation")
        friday = (await door.post("/v1", json=body)).json()["result"]["task"]
        thread = friday["contextId"]
        body = send("Book monday", "m-monday", context_id=thread, kind="delegation")
        monday = (await door.post("/v1", json=body)).json()["result"]["task"]
        for task, day in ((friday, "friday"), (monday, "monday")):
            answer = send(
                f"Yes, {day}", f"y-{day}", context_id=thread, task_id=task["id"], kind="delegation"
            )
            await door.post("/v1", json=answer)
            saved = await get_task(door, task["id"], thread)
            text = saved["artifacts"][0]["parts"][0]["text"]  # type: ignore[index]
            assert text == f"Booked {day}."

    assert router.offered == [("Yes, friday", ["Book friday?"]), ("Yes, monday", ["Book monday?"])]
    assert "monday" not in router.histories[0] and "friday" not in router.histories[1]
    assert booked == ["friday", "monday"]


@pytest.mark.parametrize(
    ("answered", "asks", "question", "bookings"),
    [
        ("room", tool_call("book", day="friday"), "Book friday?", ["friday"]),
        ("room", tool_call("travel", request="Book friday"), "Which flight?", []),
        ("meal", tool_call("book", day="friday"), "Vegetarian?", []),
    ],
)
async def test_a_question_asked_when_a_slow_tool_ends_belongs_to_the_task_that_started_it(
    a2a_door: Door, peer: Peer, answered: str, asks: Reply, question: str, bookings: list[str]
) -> None:
    """The room's lookup ends after the meal's request, and only then the desk, or the remote
    agent it calls, asks."""
    peer.events = lambda message: travel_task(message, "flight", "Which flight?")
    router = Router()
    found = asyncio.Event()

    def reply(chat_ctx: ChatContext) -> Reply:
        results = outputs(chat_ctx)
        if last_said(chat_ctx) == "Yes" and booked == bookings:
            return "Done."
        if "Room 12" in results:
            return asks
        if last_said(chat_ctx) == "Order a meal":
            return tool_call("meal")
        return "Checking." if results else tool_call("lookup")

    remote = RemoteAgent(peer.url, name="travel")
    agent, booked = booking_desk(reply, remote.as_tool())

    @agent.tool
    async def lookup(ctx: RunContext) -> str:
        """Look for a room."""
        await ctx.update("Looking.")
        await found.wait()
        return "Room 12"

    @agent.tool
    async def meal(ctx: RunContext) -> InputRequired:
        """Order a meal."""
        return InputRequired("Vegetarian?")

    async with (
        a2a_door(handler_for(agent, router.options()), inbox="live") as door,
        streaming(door, send("Book friday", "m-room", kind="delegation")) as room,
    ):
        await until(lambda: room.progress(), "the lookup did not start")
        thread = room.task["contextId"]
        body = send("Order a meal", "m-meal", context_id=thread, kind="delegation")  # type: ignore[arg-type]
        dinner = (await door.post("/v1", json=body)).json()["result"]["task"]
        found.set()
        await until(lambda: room.reader.done(), "the desk did not ask to book")
        task = room.task if answered == "room" else dinner
        yes = send("Yes", "m-yes", context_id=thread, task_id=task["id"], kind="delegation")  # type: ignore[arg-type]
        await door.post("/v1", json=yes)

    assert router.offered == [("Yes", [question])]
    assert booked == bookings


class Day(BaseModel):
    day: str


@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])
async def test_a_question_asked_after_a_child_agent_ends_belongs_to_the_task_that_ended_it(
    a2a_door: Door, inbox: str
) -> None:
    """The second request completes the child, so the desk's own question waits on its task."""
    router = Router()

    def pick(chat_ctx: ChatContext) -> Reply:
        if last_said(chat_ctx) == "On friday":
            return tool_call("final_result", day="friday")
        return "Which day?"

    child = Agent(name="day", instructions="Ask.", output_type=Day, llm=FakeLLM(pick))

    def reply(chat_ctx: ChatContext) -> Reply:
        if booked:
            return "Booked."
        return tool_call("book", day="friday") if outputs(chat_ctx) else tool_call("day")

    agent, booked = booking_desk(reply, child.as_tool())
    async with a2a_door(handler_for(agent, router.options()), inbox=inbox) as door:
        body = send("Plan a trip", "m-trip", kind="delegation")
        thread = (await door.post("/v1", json=body)).json()["result"]["task"]["contextId"]
        body = send("On friday", "m-day", context_id=thread, kind="delegation")
        asking = (await door.post("/v1", json=body)).json()["result"]["task"]
        yes = send("Yes", "m-yes", context_id=thread, task_id=asking["id"], kind="delegation")
        await door.post("/v1", json=yes)

    assert router.offered[-1] == ("Yes", ["Book friday?"])
    assert booked == ["friday"]


@pytest.mark.parametrize("second", ["delegated", "direct", "after a cancel", "of a nested child"])
@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])
async def test_a_task_whose_child_agent_another_task_ends_is_merged_into_it(
    a2a_door: Door, inbox: str, second: str
) -> None:
    """A later yes to the first task is refused, and a task canceled before stays canceled."""

    def pick(chat_ctx: ChatContext) -> Reply:
        hours = last_said(chat_ctx) == "What are your hours?"
        return tool_call("final_result", day="any") if hours else "Which day?"

    child = Agent(name="day", instructions="Ask.", output_type=Day, llm=FakeLLM(pick))
    if second == "of a nested child":
        done = tool_call("final_result", day="any")
        llm = FakeLLM(lambda chat_ctx: done if outputs(chat_ctx) else tool_call("day"))
        tools = [child.as_tool()]
        child = Agent(name="trip", instructions="Plan.", output_type=Day, llm=llm, tools=tools)
    ask = tool_call(child.name)
    llm = FakeLLM(lambda chat_ctx: "We open at nine." if outputs(chat_ctx) else ask)
    desk = Agent(name="desk", instructions="Help.", llm=llm, tools=[child.as_tool()])
    async with a2a_door(handler_for(desk), inbox=inbox) as door:
        body = send("Plan a trip", "m-trip", kind="delegation")
        trip = (await door.post("/v1", json=body)).json()["result"]["task"]
        thread = trip["contextId"]
        if second == "after a cancel":
            params = {"id": trip["id"], "contextId": thread}
            cancel = {"jsonrpc": "2.0", "id": 3, "method": "tasks/cancel", "params": params}
            await door.post("/v1", json=cancel)
        kind = None if second == "direct" else "delegation"
        body = send("What are your hours?", "m-hours", context_id=thread, kind=kind)
        hours = (await door.post("/v1", json=body)).json()["result"]["task"]
        assert hours["status"]["state"] == "TASK_STATE_COMPLETED"
        saved = await get_task(door, trip["id"], thread)
        yes = send("Friday", "m-yes", context_id=thread, task_id=trip["id"], kind="delegation")
        assert "terminal task" in (await door.post("/v1", json=yes)).json()["error"]["message"]

    merged = saved.get("metadata", {}).get(MERGED_INTO)  # type: ignore[attr-defined]
    state = saved["status"]["state"]  # type: ignore[index]
    if second == "after a cancel":
        assert (state, merged) == ("TASK_STATE_CANCELED", None)
    else:
        assert (state, merged) == ("TASK_STATE_COMPLETED", hours["id"])


@pytest.mark.parametrize("ending", ["run fails", "handler fails", "canceled"])
@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])
async def test_a_turn_that_ends_a_child_agent_and_then_fails_still_ends_the_waiting_task(
    a2a_door: Door, inbox: str, ending: str
) -> None:
    """The child agent does not come back, so nothing is left to take the waiting task's answer."""
    asked = tool_call("final_result", day="any")
    child = Agent(
        name="day", instructions="Ask.", output_type=Day, llm=FakeLLM(["Which day?", asked])
    )
    gate = Hang()
    last: dict[str, Reply] = {"run fails": ValueError("no model"), "canceled": [gate, "Nine."]}
    llm = FakeLLM([tool_call("day"), last.get(ending, "We open at nine.")])
    desk = Agent(name="desk", instructions="Help.", llm=llm, tools=[child.as_tool()])

    async def handler(ctx: A2ASessionContext) -> object:
        result = await desk.run(ctx.message, context=ctx.store.bind())
        if ending == "handler fails" and ctx.messages[0].message_id == "m-hours":
            raise ValueError("no answer")
        return result

    async with a2a_door(handler, inbox=inbox) as door:
        body = send("Plan a trip", "m-trip", kind="delegation")
        trip = (await door.post("/v1", json=body)).json()["result"]["task"]
        thread = trip["contextId"]
        body = send("What are your hours?", "m-hours", context_id=thread, kind="delegation")
        async with streaming(door, body) as hours:
            if ending == "canceled":
                await asyncio.wait_for(gate.started.wait(), timeout=5)
                params = {"id": hours.task["id"], "contextId": thread}
                cancel = {"jsonrpc": "2.0", "id": 3, "method": "tasks/cancel", "params": params}
                await door.post("/v1", json=cancel)
                if inbox != "live":
                    gate.release()  # these see a cancel only between two steps
            await asyncio.wait_for(hours.reader, timeout=5)
        yes = send("Friday", "m-yes", context_id=thread, task_id=trip["id"], kind="delegation")
        assert "terminal task" in (await door.post("/v1", json=yes)).json()["error"]["message"]
        saved = await get_task(door, trip["id"], thread)
    assert saved["metadata"][MERGED_INTO] == hours.task["id"]  # type: ignore[index]


async def test_a_task_answered_before_its_child_agent_ends_keeps_its_next_question(
    a2a_door: Door,
) -> None:
    """The trip is answered while the hours' turn still runs: a later turn of the hours' task
    does not end the trip, which waits on a new question by then."""
    gate, room_gate = Hang(), Hang()

    def pick(chat_ctx: ChatContext) -> Reply:
        hours = last_said(chat_ctx) == "What are your hours?"
        return [gate, tool_call("final_result", day="any")] if hours else "Which day?"

    day = Agent(name="day", instructions="Ask.", output_type=Day, llm=FakeLLM(pick))
    asks = FakeLLM(lambda ctx: [room_gate, "Which?"] if last_said(ctx) == "Friday" else "Which?")
    room = Agent(name="room", instructions="Ask.", output_type=Day, llm=asks)
    desk = Agent(
        name="desk",
        instructions="Help.",
        llm=FakeLLM(lambda chat_ctx: tool_call("room" if outputs(chat_ctx) else "day")),
        tools=[day.as_tool(), room.as_tool()],
    )
    picked_up: list[str] = []

    async def handler(ctx: A2ASessionContext) -> object:
        picked_up.append(ctx.messages[0].message_id)
        return await desk.run(ctx.message, context=ctx.store.bind())

    async with a2a_door(handler, inbox="live") as door:

        async def post(text: str, message_id: str, **named: str) -> dict[str, Any]:
            body = send(text, message_id, kind="delegation", **named)
            return (await door.post("/v1", json=body)).json()["result"]["task"]

        trip = await post("Plan a trip", "m-trip")
        thread = trip["contextId"]
        body = send("What are your hours?", "m-hours", context_id=thread, kind="delegation")
        async with streaming(door, body) as hours:
            await asyncio.wait_for(gate.started.wait(), timeout=5)
            friday = asyncio.create_task(
                post("Friday", "m-friday", context_id=thread, task_id=trip["id"])
            )
            await until(lambda: "m-friday" in picked_up, "the answer was not picked up")
            gate.release()
            await asyncio.wait_for(room_gate.started.wait(), timeout=5)
            named = str(hours.task["id"])
            more = asyncio.create_task(
                post("Which one?", "m-more", context_id=thread, task_id=named)
            )
            await until(lambda: "m-more" in picked_up, "the next message was not picked up")
            room_gate.release()
            await asyncio.wait_for(asyncio.gather(friday, more), timeout=5)
        trip = await get_task(door, trip["id"], thread)
        assert trip["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"


@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])
async def test_the_open_question_of_a_shared_remote_task_belongs_to_the_task_that_asked_it(
    a2a_door: Door, peer: Peer, inbox: str
) -> None:
    """The seat request continues the flight's remote task, whose question it replaces."""

    def events(message: dict[str, Any]) -> list[dict[str, Any]]:
        text = message["parts"][0]["text"]
        if text == "Yes, the seat":
            return travel_task(message, "flight", "Seat paid.", completed=True)
        question = "Pay 40 for the seat?" if message.get("taskId") else "Book friday?"
        asked = travel_task(message, "flight", question)
        asked[0]["task"]["status"]["message"]["messageId"] = question
        return asked

    def reply(chat_ctx: ChatContext) -> Reply:
        last, said = chat_ctx.items[-1], last_said(chat_ctx)
        if last.type == "function_call_output":
            return last.output
        if said == "Yes, the flight":
            return "Nothing to confirm."
        known = {"task_id": "flight"} if "seat" in said else {}
        return tool_call("travel", request=said, **known)

    peer.events = events
    router = Router()
    agent = Agent(
        name="desk",
        instructions="Help.",
        llm=FakeLLM(reply),
        tools=[RemoteAgent(peer.url, name="travel").as_tool()],
    )
    async with a2a_door(handler_for(agent, router.options()), inbox=inbox) as door:
        body = send("Book a flight", "m-flight", kind="delegation")
        flight = (await door.post("/v1", json=body)).json()["result"]["task"]
        thread = flight["contextId"]
        body = send("A better seat", "m-seat", context_id=thread, kind="delegation")
        seat = (await door.post("/v1", json=body)).json()["result"]["task"]
        replaced = await get_task(door, flight["id"], thread)
        for task, name in ((flight, "flight"), (seat, "seat")):
            yes = send(
                f"Yes, the {name}",
                f"y-{name}",
                context_id=thread,
                task_id=task["id"],
                kind="delegation",
            )
            await door.post("/v1", json=yes)
        saved = await get_task(door, seat["id"], thread)

    assert replaced["status"]["state"] == "TASK_STATE_COMPLETED"  # type: ignore[index]
    assert router.offered == [("Yes, the seat", ["Pay 40 for the seat?"])]
    assert saved["artifacts"][0]["parts"][0]["text"] == "Seat paid."  # type: ignore[index]


@pytest.mark.parametrize("answer", ["typed", "spoken"])
async def test_a_call_keeps_the_remote_question_of_a_child_agent_that_ended(
    a2a_door: Door, thread_storage: Storage, peer: Peer, answer: str
) -> None:
    """The task that waits on the question can still answer it after the call, and ends when the
    call answers it."""

    def events(message: dict[str, Any]) -> list[dict[str, Any]]:
        paid = message["parts"][0]["text"] == "Visa"
        return travel_task(message, "flight", "Paid." if paid else "Which card?", completed=paid)

    def pick(chat_ctx: ChatContext) -> Reply:
        if last_said(chat_ctx) == "Parking?":
            return tool_call("final_result", day="any")
        return "Which card?" if outputs(chat_ctx) else tool_call("travel", request="Book")

    def reply(chat_ctx: ChatContext) -> Reply:
        said = last_said(chat_ctx)
        if chat_ctx.items[-1].type == "function_call_output" or said == "Hours?":
            return "Done."
        return tool_call("travel", request=said) if said == "Visa" else tool_call("trip")

    peer.events = events
    router = Router()
    travel = RemoteAgent(peer.url, name="travel").as_tool()
    child = Agent(
        name="trip", instructions="Ask.", output_type=Day, llm=FakeLLM(pick), tools=[travel]
    )
    desk = Agent(
        name="desk", instructions="Help.", llm=FakeLLM(reply), tools=[child.as_tool(), travel]
    )
    handler = handler_for(desk, router.options())
    async with a2a_door(handler, inbox="live", partition_key="desk") as door:
        body = send("Book", "m-book", kind="delegation")
        asked = (await door.post("/v1", json=body)).json()["result"]["task"]
        thread = asked["contextId"]
        await door.post(
            "/v1", json=send("Parking?", "m-park", context_id=thread, kind="delegation")
        )
        stores = _core._core_ContextStores(thread_storage.threads)
        store = ContextStore(
            activation=await stores.bound(thread, "desk"),
            thread=Thread(thread_storage, thread, partition_key="desk"),
        )
        async with VoiceSession(
            context=store.bind(), vad=None, delegation=router.options()
        ) as call:
            await call.start(desk)
            await call.generate_reply(user_input="Visa" if answer == "spoken" else "Hours?")
            await call.wait_for_idle()
        store._close()
        if answer == "typed":
            router.offered.clear()
            visa = send("Visa", "m-visa", context_id=thread, task_id=asked["id"], kind="delegation")
            await door.post("/v1", json=visa)
        saved = await get_task(door, asked["id"], thread)

    assert router.offered[-1] == ("Visa", ["Which card?"])
    assert saved["status"]["state"] == "TASK_STATE_COMPLETED"  # type: ignore[index]


@asynccontextmanager
async def waiting_booking(
    a2a_door: Door, storage: Storage, peer: Peer, *trips: str
) -> AsyncIterator[tuple[httpx.AsyncClient, dict[str, Any], VoiceSession]]:
    """A typed booking waits on the card question of each trip, beside a call on the same
    conversation."""

    def events(message: dict[str, Any]) -> list[dict[str, Any]]:
        if (trip := message.get("taskId")) is not None:
            ended = travel_task(message, trip, "It ended.", completed=True)
            if message["parts"][0]["text"].startswith("Drop"):
                ended[0]["task"]["status"]["state"] = "TASK_STATE_CANCELED"
            return ended
        trip = message["parts"][0]["text"]
        return travel_task(message, trip, f"Which card for the {trip}?")

    def reply(chat_ctx: ChatContext) -> Reply:
        said = last_said(chat_ctx)
        if chat_ctx.items[-1].type == "function_call_output" and said != "Book":
            return "Paid."
        if said != "Book":
            return tool_call("travel", request=said, task_id=said.split()[-1])
        if any(i.type == "function_call" for i in chat_ctx.items):
            both = list(range(len(trips)))
            return tool_call("present_input_requests", requests=both, text="Which cards?")
        return [tool_call("travel", request=trip) for trip in trips]

    def route(chat_ctx: ChatContext) -> Reply:
        prompt = json.loads(chat_ctx.items[-1].text_content or "")  # type: ignore[union-attr]
        if "proposed_call" in prompt:
            if prompt["proposed_call"]["request"].startswith("Drop"):
                return call_route(prompt, "continue", trips[0])
            answered = [c["task_id"] for c in prompt["candidates"] if c["responses"]]
            return call_route(prompt, "respond" if answered else "new", *answered)
        trip = prompt["latest_message"].split()[-1]
        visa = prompt["latest_message"].startswith("Visa")
        picked = [n for n, c in enumerate(prompt["candidates"]) if visa and trip in c["question"]]
        return tool_call("route_input_response", candidates=picked, unclear=False)

    peer.events = events
    remote = RemoteAgent(peer.url, name="travel")
    desk = Agent(name="desk", instructions="Help.", llm=FakeLLM(reply), tools=[remote.as_tool()])
    routed = DelegationOptions(routing_model=FakeLLM(route))
    async with a2a_door(handler_for(desk, routed), inbox="live", partition_key="desk") as door:
        asked = (await door.post("/v1", json=send("Book", "m-book"))).json()["result"]["task"]
        assert asked["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
        thread_id = asked["contextId"]
        stores = _core._core_ContextStores(storage.threads)
        store = ContextStore(
            activation=await stores.bound(thread_id, "desk"),
            thread=Thread(storage, thread_id, partition_key="desk"),
        )
        async with VoiceSession(context=store.bind(), vad=None, delegation=routed) as call:
            await call.start(desk)
            yield door, asked, call
        store._close()


@pytest.mark.parametrize("closing", ["typed answer", "spoken answer", "canceled"])
async def test_a_task_ends_when_the_remote_question_it_forwarded_closes(
    a2a_door: Door, thread_storage: Storage, peer: Peer, closing: str
) -> None:
    """It names the task whose turn closed it, if a task did, and a later answer is refused."""
    async with waiting_booking(a2a_door, thread_storage, peer, "flight") as booking:
        door, asked, call = booking
        thread, merged = asked["contextId"], None
        if closing == "typed answer":
            visa = send("Visa for the flight", "m-visa", context_id=thread)
            merged = (await door.post("/v1", json=visa)).json()["result"]["task"]["id"]
        elif closing == "spoken answer":
            await call.generate_reply(user_input="Visa for the flight")
            await call.wait_for_idle()
        else:
            drop = send("Drop the flight", "m-drop", context_id=thread)
            merged = (await door.post("/v1", json=drop)).json()["result"]["task"]["id"]

        saved = await get_task(door, asked["id"], thread)
        late = send("Visa", "m-late", context_id=thread, task_id=asked["id"])
        assert "terminal task" in (await door.post("/v1", json=late)).json()["error"]["message"]

    assert saved["status"]["state"] == "TASK_STATE_COMPLETED"  # type: ignore[index]
    assert "message" not in saved["status"]  # type: ignore[operator]
    assert saved.get("metadata", {}).get(MERGED_INTO) == merged  # type: ignore[attr-defined]


async def test_a_task_waits_until_the_last_question_it_forwarded_closes(
    a2a_door: Door, thread_storage: Storage, peer: Peer
) -> None:
    async with waiting_booking(a2a_door, thread_storage, peer, "flight", "hotel") as booking:
        door, asked, _ = booking
        states = []
        for trip in ("flight", "hotel"):
            visa = send(f"Visa for the {trip}", f"m-{trip}", context_id=asked["contextId"])
            await door.post("/v1", json=visa)
            saved = await get_task(door, asked["id"], asked["contextId"])
            states.append(saved["status"]["state"])  # type: ignore[index]
    assert states == ["TASK_STATE_INPUT_REQUIRED", "TASK_STATE_COMPLETED"]


def yes_to_days(
    *days: str, routing: Hang | None = None
) -> tuple[Agent, list[str], DelegationOptions]:
    """A desk with a read-back for each booking, and a routing model that takes a yes as the
    answer to the questions of the days it names."""

    def named(text: str) -> list[str]:
        return [day for day in days if day in text]

    def reply(chat_ctx: ChatContext) -> Reply:
        if chat_ctx.items[-1].type == "function_call_output":
            return outputs(chat_ctx)[-1]
        said = last_said(chat_ctx)
        calls = [tool_call("book", day=day) for day in named(said)]
        return calls or "Behind the hotel."

    def route(chat_ctx: ChatContext) -> Reply:
        prompt = json.loads(chat_ctx.items[-1].text_content or "")  # type: ignore[union-attr]
        said, asked = prompt["latest_message"], prompt["candidates"]
        yes = named(said) if said.startswith("Yes") else []
        picked = [n for n, c in enumerate(asked) if any(day in c["question"] for day in yes)]
        verdict = tool_call("route_input_response", candidates=picked, unclear=False)
        return [routing, verdict] if routing is not None and yes else verdict

    agent, booked = booking_desk(reply)
    return agent, booked, DelegationOptions(routing_model=FakeLLM(route))


async def waiting_days(door: httpx.AsyncClient, *days: str) -> list[dict[str, Any]]:
    """A task for each day, all in one conversation, waiting for a yes."""
    tasks: list[dict[str, Any]] = []
    for day in days:
        thread = tasks[0]["contextId"] if tasks else None
        body = send(f"Book {day}", f"m-{day}", context_id=thread)
        tasks.append((await door.post("/v1", json=body)).json()["result"]["task"])
        assert tasks[-1]["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
    return tasks


@pytest.mark.parametrize(
    ("said", "answered"),
    [
        ("Yes, friday", ["friday"]),
        ("Where can I park?", []),
        ("Yes, friday and monday", ["friday", "monday"]),
    ],
)
@pytest.mark.parametrize("inbox", ["queue", "batch"])
async def test_a_direct_message_completes_the_tasks_whose_questions_it_answers(
    a2a_door: Door, inbox: str, said: str, answered: list[str]
) -> None:
    agent, booked, routed = yes_to_days("friday", "monday")
    async with a2a_door(handler_for(agent, routed), inbox=inbox) as door:
        tasks = await waiting_days(door, "friday", "monday")
        thread = tasks[0]["contextId"]
        body = send(said, "m-said", context_id=thread)
        own = (await door.post("/v1", json=body)).json()["result"]["task"]
        assert own["status"]["state"] == "TASK_STATE_COMPLETED"
        for task, day in zip(tasks, ("friday", "monday"), strict=True):
            saved: Any = await get_task(door, task["id"], thread)
            ended = (saved["status"]["state"], saved.get("metadata", {}).get(MERGED_INTO))
            waiting = ("TASK_STATE_INPUT_REQUIRED", None)
            assert ended == (("TASK_STATE_COMPLETED", own["id"]) if day in answered else waiting)
    assert sorted(booked) == answered


@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])
async def test_words_for_a_task_whose_question_closed_go_out_once_as_new_work(
    a2a_door: Door, inbox: str
) -> None:
    """Another client answers without the task's ID before the front desk's own words name it."""
    turns: list[A2ASessionContext] = []
    desk, routed = asking_desk()

    async def book(ctx: A2ASessionContext) -> object:
        turns.append(ctx)
        return await desk.run(ctx.message, context=ctx.store.bind(), delegation=routed)

    def frontend(history: ChatContext) -> Reply:
        last = before_status(history)[-1]
        if last.type == "function_call_output":
            return last.output
        known = {"task_id": turns[0].task_id} if turns else {}
        return tool_call("hotel", request=last_said(history), **known)

    async with a2a_door(book, inbox=inbox) as door:
        remote = RemoteAgent(str(door.base_url).rstrip("/"), name="hotel", token="t")
        front = Agent(
            name="front", instructions="Help.", tools=[remote.as_tool()], llm=FakeLLM(frontend)
        )
        session = TextSession(agent=front, delegation=DelegationOptions(routing_model=None))
        store = ContextStore()
        await session.run("Book a table", context=store.bind())
        asked, thread = turns[0].task_id, turns[0].thread.id
        friday = send("Friday", "m-friday", context_id=thread)
        owner = (await door.post("/v1", json=friday)).json()["result"]["task"]
        told = await session.run("Friday morning", context=store.bind())
        saved: Any = await get_task(door, asked, thread)

    assert [turn.message.text_content for turn in turns] == [
        "Book a table",
        "Friday",
        "Friday morning",
    ]
    assert len({turn.task_id for turn in turns}) == 3
    assert "Done: Friday morning" in str(told.output)
    assert saved["status"]["state"] == "TASK_STATE_COMPLETED"
    assert saved["metadata"][MERGED_INTO] == owner["id"]


@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])
async def test_a_task_ends_when_its_question_that_was_not_shown_is_asked_again(
    a2a_door: Door, inbox: str
) -> None:
    """One step asks to approve both days and shows only friday; monday is asked again later."""

    def reply(chat_ctx: ChatContext) -> Reply:
        said, days = last_said(chat_ctx), ["friday", "monday"][len(booked) :]
        if said == "Book both":
            return [tool_call("book", day=day) for day in days]
        return tool_call("book", day=days[0]) if days else "Both are booked."

    _, _, routed = yes_to_days("friday", "monday")
    agent, booked = booking_desk(reply)
    async with a2a_door(handler_for(agent, routed), inbox=inbox) as door:
        [both] = await waiting_days(door, "both")
        thread = both["contextId"]
        for day in ("friday", "monday"):
            await door.post("/v1", json=send(f"Yes, {day}", f"y-{day}", context_id=thread))
        saved = await get_task(door, both["id"], thread)
    assert booked == ["friday", "monday"]
    assert saved["status"]["state"] == "TASK_STATE_COMPLETED"  # type: ignore[index]


@pytest.mark.parametrize("ending", ["fails", "is canceled"])
@pytest.mark.parametrize("inbox", ["queue", "batch"])
async def test_a_direct_message_that_answers_nothing_and_does_not_complete_ends_no_waiting_task(
    a2a_door: Door, inbox: str, ending: str
) -> None:
    gate = Hang()

    def reply(chat_ctx: ChatContext) -> Reply:
        if last_said(chat_ctx) == "Book friday":
            return tool_call("book", day="friday")
        return ValueError("no model") if ending == "fails" else [gate, "Behind the hotel."]

    agent, _ = booking_desk(reply)
    async with a2a_door(handler_for(agent), inbox=inbox) as door:
        [friday] = await waiting_days(door, "friday")
        thread = friday["contextId"]
        async with streaming(door, send("Where can I park?", "m-park", context_id=thread)) as park:
            if ending == "is canceled":
                await asyncio.wait_for(gate.started.wait(), timeout=5)
                params = {"id": park.task["id"], "contextId": thread}
                cancel = {"jsonrpc": "2.0", "id": 3, "method": "tasks/cancel", "params": params}
                await door.post("/v1", json=cancel)
                gate.release()
            await asyncio.wait_for(park.reader, timeout=5)
        own: Any = await get_task(door, str(park.task["id"]), thread)
        saved: Any = await get_task(door, friday["id"], thread)
    ended = {"fails": "TASK_STATE_FAILED", "is canceled": "TASK_STATE_CANCELED"}[ending]
    assert [own["status"]["state"], saved["status"]["state"]] == [
        ended,
        "TASK_STATE_INPUT_REQUIRED",
    ]


async def cancel(door: httpx.AsyncClient, task: dict[str, Any]) -> None:
    """Cancels a waiting task, which the client is told."""
    params = {"id": task["id"], "contextId": task["contextId"]}
    body = {"jsonrpc": "2.0", "id": 3, "method": "tasks/cancel", "params": params}
    told = (await door.post("/v1", json=body)).json()["result"]
    assert told["status"]["state"] == "TASK_STATE_CANCELED"


@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])
async def test_a_task_canceled_while_its_answer_is_routed_books_nothing(
    a2a_door: Door, inbox: str
) -> None:
    routing = Hang()
    agent, booked, routed = yes_to_days("friday", "monday", routing=routing)
    async with a2a_door(handler_for(agent, routed), inbox=inbox) as door:
        friday, monday = await waiting_days(door, "friday", "monday")
        thread = friday["contextId"]
        async with streaming(door, send("Yes, friday", "m-yes", context_id=thread)) as yes:
            await asyncio.wait_for(routing.started.wait(), timeout=5)
            await cancel(door, friday)
            routing.release()
            await asyncio.wait_for(yes.reader, timeout=5)
        saved: list[Any] = [await get_task(door, task["id"], thread) for task in (friday, monday)]
    states = [task["status"]["state"] for task in saved]
    assert booked == []
    assert states == ["TASK_STATE_CANCELED", "TASK_STATE_INPUT_REQUIRED"]
    assert MERGED_INTO not in json.dumps(saved)


@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])
async def test_only_a_yes_to_the_new_question_books_after_a_waiting_task_is_canceled(
    a2a_door: Door, inbox: str
) -> None:
    agent, booked, routed = yes_to_days("friday")
    async with a2a_door(handler_for(agent, routed), inbox=inbox) as door:
        [friday] = await waiting_days(door, "friday")
        await cancel(door, friday)
        for state, days in [("INPUT_REQUIRED", []), ("COMPLETED", ["friday"])]:
            said = send("Yes, friday", f"m-{state}", context_id=friday["contextId"])
            answer = (await door.post("/v1", json=said)).json()["result"]["task"]
            assert (answer["status"]["state"], booked) == (f"TASK_STATE_{state}", days)


@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])
async def test_a_yes_saved_before_its_canceled_task_is_read_books_nothing_later(
    a2a_door: Door, tmp_path: Path, inbox: str
) -> None:
    """The save of the yes lands, then the task's row cannot be read and the turn fails."""
    agent, booked, routed = yes_to_days("friday")
    async with a2a_door(handler_for(agent, routed), inbox=inbox) as door:
        [friday] = await waiting_days(door, "friday")
        await cancel(door, friday)
        thread = friday["contextId"]
        mark = f"UPDATE tasks SET status = '%s' WHERE task_id = '{friday['id']}'"
        path = tmp_path / "storage" / "threads" / f"{thread}.sqlite"
        with closing(sqlite3.connect(path, isolation_level=None)) as db:
            db.execute(
                "CREATE TRIGGER unreadable AFTER UPDATE OF state ON partitions "
                "WHEN json(NEW.state) LIKE '%\"responding\"%' "
                f"BEGIN {mark % 'unreadable'}; END"
            )
            await door.post("/v1", json=send("Yes, friday", "m-yes", context_id=thread))
            db.execute("DROP TRIGGER unreadable")
            assert db.execute(mark % "canceled" + " AND status = 'unreadable'").rowcount == 1
        said = send("What about friday?", "m-about", context_id=thread)
        asked = (await door.post("/v1", json=said)).json()["result"]["task"]
    assert (asked["status"]["state"], booked) == ("TASK_STATE_INPUT_REQUIRED", [])


async def test_a_call_is_told_that_the_task_behind_a_yes_was_canceled(
    a2a_door: Door, thread_storage: Storage
) -> None:
    """A call asks for its own approval, so only its model sees what became of the typed one."""
    agent, booked, routed = yes_to_days("friday")
    async with a2a_door(handler_for(agent, routed), inbox="queue", partition_key="desk") as door:
        [friday] = await waiting_days(door, "friday")
        thread = friday["contextId"]
        stores = _core._core_ContextStores(thread_storage.threads)
        store = ContextStore(
            activation=await stores.bound(thread, "desk"),
            thread=Thread(thread_storage, thread, partition_key="desk"),
        )
        async with VoiceSession(context=store.bind(), vad=None, delegation=routed) as call:
            await call.start(agent)
            await cancel(door, friday)
            await call.generate_reply(user_input="Yes, friday")
            await call.wait_for_idle()
        store._close()
    assert isinstance(agent.llm, FakeLLM)
    messages = [item for item in agent.llm.requests[-1].items if item.type == "message"]
    told = [item.text_content or "" for item in messages if item.role == "system"]
    assert any("was canceled" in text for text in told)
    assert booked == []


async def test_an_answer_given_outside_an_endpoint_names_no_other_waiting_task(
    a2a_door: Door, thread_storage: Storage
) -> None:
    """A standalone run answers friday while monday, the newer task, still waits."""
    agent, booked, routed = yes_to_days("friday", "monday")
    async with a2a_door(handler_for(agent, routed), inbox="queue", partition_key="desk") as door:
        friday, monday = await waiting_days(door, "friday", "monday")
        thread = friday["contextId"]
        stores = _core._core_ContextStores(thread_storage.threads)
        store = ContextStore(
            activation=await stores.bound(thread, "desk"),
            thread=Thread(thread_storage, thread, partition_key="desk"),
        )
        await agent.run("Yes, friday", context=store.bind(), delegation=routed)
        store._close()
        saved: list[Any] = [await get_task(door, task["id"], thread) for task in (friday, monday)]
    states = [task["status"]["state"] for task in saved]
    assert booked == ["friday"]
    assert states == ["TASK_STATE_COMPLETED", "TASK_STATE_INPUT_REQUIRED"]
    assert MERGED_INTO not in json.dumps(saved)


def forwarding_desk(peer: Peer, *held: Hang) -> Agent:
    """A desk whose own call forwards a yes to the remote task that asked, after `held`."""

    def events(message: dict[str, Any]) -> list[dict[str, Any]]:
        text = message["parts"][0]["text"]
        if (day := message.get("taskId")) is not None:
            return travel_task(message, day, f"Booked {day}.", completed=True)
        day = text.split()[-1]
        return travel_task(message, day, f"Book {day}?")

    def reply(chat_ctx: ChatContext) -> Reply:
        said = last_said(chat_ctx)
        if chat_ctx.items[-1].type == "function_call_output":
            return outputs(chat_ctx)[-1]
        if said == "Where can I park?":
            return "Behind the hotel."
        if said.startswith("Yes"):
            return [*held, tool_call("travel", request=said, task_id=said.split()[-1])]
        return tool_call("travel", request=said)

    peer.events = events
    tools = [RemoteAgent(peer.url, name="travel").as_tool()]
    return Agent(name="desk", instructions="Help.", llm=FakeLLM(reply), tools=tools)


@pytest.mark.parametrize("inbox", ["queue", "batch"])
async def test_without_a_routing_model_the_agents_own_call_answers_and_ends_the_waiting_task(
    a2a_door: Door, peer: Peer, inbox: str
) -> None:
    """The desk's model sees the open questions and names the remote task it answers."""
    desk = forwarding_desk(peer)
    async with a2a_door(handler_for(desk), inbox=inbox) as door:
        tasks = await waiting_days(door, "friday", "monday")
        thread, states = tasks[0]["contextId"], []
        for said in ("Where can I park?", "Yes, friday"):
            await door.post("/v1", json=send(said, f"m-{said}", context_id=thread))
            saved: list[Any] = [await get_task(door, task["id"], thread) for task in tasks]
            states.append([task["status"]["state"] for task in saved])
    waiting = "TASK_STATE_INPUT_REQUIRED"
    assert states == [[waiting, waiting], ["TASK_STATE_COMPLETED", waiting]]


@pytest.mark.parametrize("closing", ["forwarded", "asked again"])
@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])
async def test_words_for_a_waiting_task_are_answered_after_the_turn_that_closes_its_question(
    a2a_door: Door, peer: Peer, inbox: str, closing: str
) -> None:
    hang, routed = Hang(), None
    if closing == "forwarded":
        desk = forwarding_desk(peer, hang)
    else:  # only friday is shown, so the yes books it and monday is asked again
        desk, _, routed = yes_to_days("friday", "monday", routing=hang)
    async with a2a_door(handler_for(desk, routed), inbox=inbox) as door:
        [asked] = await waiting_days(door, "friday and monday")
        thread = asked["contextId"]
        late = send("Where can I park?", "m-late", context_id=thread, task_id=asked["id"])
        async with streaming(
            door, send("Yes, friday and monday", "m-yes", context_id=thread)
        ) as yes:
            await asyncio.wait_for(hang.started.wait(), timeout=5)
            async with streaming(door, late) as words:
                await until(lambda: words.events, "the late words were not admitted")
                hang.release()
                await asyncio.wait_for(asyncio.gather(yes.reader, words.reader), timeout=5)
        answer: Any = await get_task(door, str(yes.task["id"]), thread)
    assert answer["artifacts"][0]["parts"][0]["text"] == "Behind the hotel."
    assert words.final()["metadata"][MERGED_INTO] == yes.task["id"]  # type: ignore[index]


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
