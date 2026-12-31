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
    Rejected,
    RunContext,
    SessionState,
    VoiceSession,
    Working,
    _core,
    persisted,
)
from livekit.agents._generated.a2a_metadata import KIND, MERGED_INTO
from livekit.agents.a2a import A2ASessionContext, AgentClient, RemoteAgent
from livekit.agents.llm import ChatContext, FunctionCallOutput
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
    reply: Reply = "Booked reservation R1."


@dataclass
class Desk:
    session: SessionState = persisted(default_factory=SessionState)
    nights: int = persisted(default=1)


def front_desk(service: BookingService) -> Agent:
    def reply(chat_ctx: ChatContext) -> Reply:
        last = chat_ctx.items[-1]
        if last.type == "message" and last.role == "user":
            return {
                "Reserve a room.": tool_call("reserve"),
                "Hello.\nReserve a room.": tool_call("reserve"),
                "When is check-in?": "Check-in is at 3pm.",
                "Make it two nights.": tool_call("stay", nights=2),
                "Book a taxi.": tool_call("taxi"),
                "Which room?": tool_call("choose"),
                "The double.": "The double it is.",
                "Is breakfast included?": [service.pause, "Breakfast is included."],
                "Book a taxi.\nWhen is check-in?": "Your taxi is booked and check-in is at 3pm.",
                "Cancel it.\nCancel all.": APIStatusError("refused", status_code=400),
            }[last.text_content or ""]
        if last.type == "function_call_output" and last.output == "Taxi T1":
            return "Your taxi is T1."
        if last.type == "function_call_output" and last.output == "Stay saved":
            return "Noted: two nights."
        # A delivery turn finds the held call's output in place, where the call was made.
        if any(
            i.type == "function_call_output" and i.output == "Reservation R1"
            for i in chat_ctx.items
        ):
            return service.reply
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
    async def stay(ctx: RunContext[Desk], nights: int) -> str:
        """Save the nights of the stay."""
        ctx.context.nights = nights
        return "Stay saved"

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


async def test_a_follow_up_to_a_live_agent_is_a_turn_beside_its_running_tool(
    a2a_door: Door,
) -> None:
    """A message that names a live task gets a model turn of that task while its tool is held."""
    service = BookingService()
    agent = front_desk(service)
    requests: dict[str, int] = {}

    async def handler(ctx: A2ASessionContext) -> object:
        app = await ctx.store.load_context(Desk())
        result = await agent.run(ctx.message, context=ctx.store.bind(app))
        requests[ctx.messages[0].message_id] = result.usage.requests
        return result

    async with (
        a2a_door(handler, inbox="live") as door,
        streaming(door, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(lambda: booking.progress(), "the held tool's progress was not streamed")
        task, thread = booking.task["id"], booking.task["contextId"]
        follow_up = send("Make it two nights.", "m-change", context_id=thread, task_id=task)
        async with streaming(door, follow_up) as change:
            await until(lambda: change.progress(), "the reply was not streamed")
            assert change.progress() == ["Noted: two nights."]
            held = await get_task(door, task, thread)
            assert held["status"]["state"] == "TASK_STATE_WORKING"  # type: ignore[index]
            assert change.task["id"] == task
            assert service.effects == [], "the tool is still held"

            service.gate.set()
            for stream in (change, booking):
                await asyncio.wait_for(stream.reader, timeout=5)
                assert stream.final()["taskId"] == task
                assert stream.final()["status"]["state"] == "TASK_STATE_COMPLETED"
                assert "Booked reservation R1." in "".join(stream.answer())
        assert requests["m-booking"] > 0
        assert requests["m-change"] == 0, "the outcome's usage counts for one request"
        saved = await get_task(door, task, thread)
        assert [m["messageId"] for m in saved["history"]] == ["m-booking", "m-change"]  # type: ignore[attr-defined]
    assert service.started == [task]


@pytest.mark.parametrize(
    ("change", "reply"),
    [
        ("Make it two nights.", "Noted: two nights."),
        ("When is check-in?", "Check-in is at 3pm."),
    ],
)
async def test_a_follow_up_gets_its_reply_when_the_task_ends_right_after(
    a2a_door: Door, change: str, reply: str
) -> None:
    """The reply comes before the outcome, on the follow-up's stream and on a resend's."""
    service = BookingService()
    agent = front_desk(service)

    async def handler(ctx: A2ASessionContext) -> object:
        app = await ctx.store.load_context(Desk())
        return await agent.run(ctx.message, context=ctx.store.bind(app))

    async with (
        a2a_door(handler, inbox="live") as door,
        streaming(door, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(lambda: booking.progress(), "the held tool's progress was not streamed")
        task, thread = booking.task["id"], booking.task["contextId"]
        follow_up = send(change, "m-change", context_id=thread, task_id=task)
        async with streaming(door, follow_up) as first:
            async with asyncio.timeout(5):
                while reply not in json.dumps((await get_task(door, task, thread))["status"]):
                    await asyncio.sleep(0.002)
            service.gate.set()
            await asyncio.wait_for(asyncio.gather(first.reader, booking.reader), timeout=5)
        async with streaming(door, follow_up) as resend:
            await asyncio.wait_for(resend.reader, timeout=5)
        for stream in (first, resend):
            assert stream.progress() == [reply]
            assert stream.answer() == ["Booked reservation R1."]


@pytest.mark.parametrize(
    ("change", "state", "end"),
    [
        ("Which room?", "TASK_STATE_INPUT_REQUIRED", "TASK_STATE_COMPLETED"),
        ("Cancel it.\nCancel all.", "TASK_STATE_FAILED", "TASK_STATE_FAILED"),
    ],
)
async def test_a_follow_ups_question_or_failure_beside_a_held_tool_is_sent_once(
    a2a_door: Door, change: str, state: str, end: str
) -> None:
    """It is the state the follow-up and its resend end with, and never progress too."""
    service = BookingService()
    async with (
        a2a_door(handler_for(front_desk(service)), inbox="live") as door,
        streaming(door, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(service.acknowledged.is_set, "the booking's first turn did not reply")
        task, thread = booking.task["id"], booking.task["contextId"]
        follow_up = send(change, "m-change", context_id=thread, task_id=task)
        for _ in range(2):
            async with streaming(door, follow_up) as stream:
                await asyncio.wait_for(stream.reader, timeout=5)
            assert (stream.progress(), stream.final()["status"]["state"]) == ([], state)  # type: ignore[index]
        service.gate.set()
        await asyncio.wait_for(booking.reader, timeout=5)
    assert booking.progress() == ["Checking the booking service."]
    assert booking.final()["status"]["state"] == end  # type: ignore[index]


async def test_an_answer_that_starts_a_held_tool_streams_its_reply_once(a2a_door: Door) -> None:
    """A follow-up whose own request runs the turn already streamed the reply as answer text."""
    service = BookingService()
    async with (
        a2a_door(handler_for(front_desk(service)), inbox="live") as door,
        streaming(door, send("Which room?", "m-ask")) as asked,
    ):
        await asyncio.wait_for(asked.reader, timeout=5)
        task, thread = asked.task["id"], asked.task["contextId"]
        answer = send("Reserve a room.", "m-answer", context_id=thread, task_id=task)
        async with streaming(door, answer) as stream:
            async with asyncio.timeout(5):
                while "I'm checking availability." not in json.dumps(
                    (await get_task(door, task, thread))["status"]
                ):
                    await asyncio.sleep(0.01)
            service.gate.set()
            await asyncio.wait_for(stream.reader, timeout=5)
    assert "I'm checking availability." in stream.answer()
    assert stream.progress() == ["Checking the booking service."]
    assert stream.final()["status"]["state"] == "TASK_STATE_COMPLETED"  # type: ignore[index]


@pytest.mark.parametrize(
    ("ending", "state", "answer"),
    [
        ("runs", "TASK_STATE_COMPLETED", ["Noted: two nights."]),
        ("returns nothing", "TASK_STATE_COMPLETED", []),
        ("raises", "TASK_STATE_FAILED", []),
    ],
)
@pytest.mark.parametrize("second", [False, True], ids=["one-change", "second-change"])
async def test_a_picked_up_change_gives_its_task_the_outcome(
    a2a_door: Door, second: bool, ending: str, state: str, answer: list[str]
) -> None:
    """A turn of the task, its first message's or another change's, ends before the handler of a
    picked-up change calls `agent.run`: the change still decides how the task ends."""
    service = BookingService()
    agent = front_desk(service)
    entered, answered = asyncio.Event(), asyncio.Event()

    async def handler(ctx: A2ASessionContext) -> object:
        app = await ctx.store.load_context(Desk())
        if ctx.messages[0].message_id == "m-change":
            entered.set()
            await answered.wait()
            if ending == "returns nothing":
                return None
            if ending == "raises":
                raise ValueError("no such stay")
        result = await agent.run(ctx.message, context=ctx.store.bind(app))
        if result.status == "completed":
            answered.set()
        return result

    async with a2a_door(handler, inbox="live") as door:
        named: dict[str, str] = {}
        if second:
            asked = (await door.post("/v1", json=send("Which room?", "m-ask"))).json()["result"]
            named = {"context_id": asked["task"]["contextId"], "task_id": asked["task"]["id"]}
        async with streaming(door, send("Reserve a room.", "m-booking", **named)) as first:
            await until(lambda: first.progress(), "the held tool's progress was not streamed")
            task, thread = first.task["id"], first.task["contextId"]
            change = send("Make it two nights.", "m-change", context_id=thread, task_id=task)
            async with streaming(door, change) as changed:
                await until(entered.is_set, "the change was not picked up")
                service.gate.set()
                await asyncio.wait_for(asyncio.gather(first.reader, changed.reader), timeout=5)
        for stream in (first, changed):
            assert stream.final()["taskId"] == task
            assert stream.final()["status"]["state"] == state  # type: ignore[index]
        assert changed.answer() == answer
        assert first.answer()[-1:] == (answer or [""]), "the old answer's text is replaced"
        saved = await get_task(door, task, thread)
        assert saved["status"]["state"] == state  # type: ignore[index]


@pytest.mark.parametrize(
    ("hold", "answer"),
    [
        ("picked-up", None),
        ("submitted", None),
        ("beside-the-tool", None),
        ("beside-the-tool", "Nothing to change."),
        ("beside-the-tool-whose-turn-fails", "Nothing to change."),
    ],
)
async def test_a_waiting_handler_gets_the_tasks_saved_outcome(
    a2a_door: Door, hold: str, answer: str | None
) -> None:
    """The newest change ends the task without `agent.run`, after the tool's turn or beside it;
    the tool's own handler also gets its turn's history and usage."""
    service = BookingService()
    if hold == "beside-the-tool-whose-turn-fails":
        service.reply = APIStatusError("refused", status_code=400)
    agent = front_desk(service)
    replied, returns, entered, go = (asyncio.Event() for _ in range(4))
    if hold != "submitted":
        returns.set()
    got: dict[str, str] = {}
    booked: list[str] = []
    requests: list[int] = []

    async def handler(ctx: A2ASessionContext) -> object:
        message = ctx.messages[0].message_id
        if message == "m-newest":
            entered.set()
            await go.wait()
            if answer is None:
                raise RuntimeError("the change failed")
            return answer
        try:
            result = await agent.run(ctx.message, context=ctx.store.bind())
        except Exception as error:
            got[message] = str(error)
            raise
        got[message] = f"{result.status}: {result.output}"
        if message == "m-booking":
            history = result.all_messages()
            booked.extend(i.output for i in history if i.type == "function_call_output")
            requests.append(result.usage.requests)
            replied.set()
            await returns.wait()
        return result

    outcome = "RuntimeError: the change failed" if answer is None else f"completed: {answer}"
    async with (
        a2a_door(handler, inbox="live") as door,
        streaming(door, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(service.acknowledged.is_set, "the booking's first turn did not reply")
        named = {"context_id": booking.task["contextId"], "task_id": booking.task["id"]}
        async with streaming(door, send("When is check-in?", "m-early", **named)) as early:  # type: ignore[arg-type]
            await until(early.progress, "the early change got no reply")
            if hold == "submitted":
                service.gate.set()
                await until(replied.is_set, "the tool's turn did not end")
            async with streaming(door, send("Never mind.", "m-newest", **named)) as newest:  # type: ignore[arg-type]
                await until(lambda: newest.events, "the newest change was not accepted")
                returns.set()
                await until(entered.is_set, "the newest change was not picked up")
                if hold == "picked-up":
                    service.gate.set()
                    await until(replied.is_set, "the tool's turn did not end")
                go.set()
                await until(lambda: "m-early" in got, "the waiting handler got no outcome")
                assert got["m-early"] == outcome
                service.gate.set()
                readers = (booking.reader, early.reader, newest.reader)
                await asyncio.wait_for(asyncio.gather(*readers), timeout=5)
        if hold.startswith("beside-the-tool"):
            await until(lambda: "m-booking" in got, "the tool's own handler got no outcome")
            assert got["m-booking"] == outcome
            assert booked == ([] if answer is None else ["Reservation R1"])
        if hold == "beside-the-tool" and answer is not None:
            assert requests[0] > 0, "the tool's own turn asked the model"


async def test_a_working_answer_after_the_tools_ended_releases_every_waiter(a2a_door: Door) -> None:
    """The last handler answers `Working`: each request and waiting handler ends with it."""
    service = BookingService()
    agent = front_desk(service)
    replied, entered, go = (asyncio.Event() for _ in range(3))
    got: dict[str, str] = {}

    async def handler(ctx: A2ASessionContext) -> object:
        message = ctx.messages[0].message_id
        if message == "m-newest":
            entered.set()
            await go.wait()
            return Working("The hotel will confirm.")
        result = await agent.run(ctx.message, context=ctx.store.bind())
        got[message] = result.status
        if message == "m-booking":
            replied.set()
        return result

    async with (
        a2a_door(handler, inbox="live") as door,
        streaming(door, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(service.acknowledged.is_set, "the booking's first turn did not reply")
        named = {"context_id": booking.task["contextId"], "task_id": booking.task["id"]}
        async with streaming(door, send("When is check-in?", "m-early", **named)) as early:  # type: ignore[arg-type]
            await until(early.progress, "the early change got no reply")
            async with streaming(door, send("Never mind.", "m-newest", **named)) as newest:  # type: ignore[arg-type]
                await until(entered.is_set, "the newest change was not picked up")
                service.gate.set()
                await until(replied.is_set, "the tool's turn did not end")
                go.set()
                readers = (booking.reader, early.reader, newest.reader)
                await asyncio.wait_for(asyncio.gather(*readers), timeout=5)
    for stream in (booking, early, newest):
        assert stream.final()["status"]["state"] == "TASK_STATE_WORKING"  # type: ignore[index]
        assert stream.progress()[-1] == "The hotel will confirm."
    assert got == {"m-booking": "completed", "m-early": "no_output"}


async def test_a_wait_that_its_handler_gave_up_ends_with_the_task(a2a_door: Door) -> None:
    """No handler of the task is left to wait, and the first request's stream still ends."""
    service = BookingService()
    agent = front_desk(service)
    replied, entered, gave_up, go = (asyncio.Event() for _ in range(4))

    async def handler(ctx: A2ASessionContext) -> object:
        message = ctx.messages[0].message_id
        if message == "m-newest":
            entered.set()
            await go.wait()
            raise RuntimeError("the change failed")
        run = asyncio.ensure_future(agent.run(ctx.message, context=ctx.store.bind()))
        if message == "m-early":
            await entered.wait()
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)
            gave_up.set()
            return "I will tell you later."
        result = await run
        replied.set()
        return result

    async with (
        a2a_door(handler, inbox="live") as door,
        streaming(door, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(service.acknowledged.is_set, "the booking's first turn did not reply")
        named = {"context_id": booking.task["contextId"], "task_id": booking.task["id"]}
        async with streaming(door, send("When is check-in?", "m-early", **named)) as early:  # type: ignore[arg-type]
            await until(early.progress, "the early change got no reply")
            async with streaming(door, send("Never mind.", "m-newest", **named)) as newest:  # type: ignore[arg-type]
                await until(gave_up.is_set, "the early change did not give up")
                service.gate.set()
                await until(replied.is_set, "the tool's turn did not end")
                go.set()
                readers = (booking.reader, early.reader, newest.reader)
                await asyncio.wait_for(asyncio.gather(*readers), timeout=5)


async def test_a_question_beside_a_running_tool_releases_no_waiting_handler(a2a_door: Door) -> None:
    """A handler asks without `agent.run`: the waiting one gets what the tool's turn gives."""
    service = BookingService()
    agent = front_desk(service)
    got: dict[str, str] = {}

    async def handler(ctx: A2ASessionContext) -> object:
        message = ctx.messages[0].message_id
        if message == "m-newest":
            return InputRequired("Which dates?")
        result = await agent.run(ctx.message, context=ctx.store.bind())
        got[message] = result.status
        return result

    async with (
        a2a_door(handler, inbox="live") as door,
        streaming(door, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(service.acknowledged.is_set, "the booking's first turn did not reply")
        named = {"context_id": booking.task["contextId"], "task_id": booking.task["id"]}
        async with streaming(door, send("When is check-in?", "m-early", **named)) as early:  # type: ignore[arg-type]
            await until(early.progress, "the early change got no reply")
            async with streaming(door, send("Never mind.", "m-newest", **named)) as newest:  # type: ignore[arg-type]
                await asyncio.wait_for(newest.reader, timeout=5)
                assert newest.final()["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"  # type: ignore[index]
                service.gate.set()
                await until(lambda: len(got) == 2, "a waiting handler got no outcome")
    assert got == {"m-booking": "completed", "m-early": "completed"}


@pytest.fixture
def durable_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVEKIT_AGENT_DURABLE_STREAMS", "1")


@pytest.mark.usefixtures("durable_streams")
async def test_a_subscriber_reads_the_outcome_a_picked_up_change_gives(a2a_door: Door) -> None:
    """The replaced answer does not end its subscription, and a resent change adds nothing."""
    service = BookingService()
    agent = front_desk(service)
    entered, answered, go = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def handler(ctx: A2ASessionContext) -> object:
        app = await ctx.store.load_context(Desk())
        if ctx.messages[0].message_id == "m-change":
            entered.set()
            await go.wait()
        result = await agent.run(ctx.message, context=ctx.store.bind(app))
        answered.set()
        return result

    async with (
        a2a_door(handler, inbox="live") as door,
        streaming(door, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(lambda: booking.progress(), "the held tool's progress was not streamed")
        task, thread = booking.task["id"], booking.task["contextId"]
        params = {"id": task, "contextId": thread, "offset": "-1"}
        subscribe = {"jsonrpc": "2.0", "id": 4, "method": "SubscribeToTask", "params": params}
        change = send("Make it two nights.", "m-change", context_id=thread, task_id=task)
        async with streaming(door, change) as changed:
            await until(entered.is_set, "the change was not picked up")
            service.gate.set()
            await until(answered.is_set, "the booking's turn did not end")
            subscriber = Stream(door, subscribe)
            subscriber.reader = asyncio.create_task(subscriber.read())
            await until(lambda: subscriber.events, "the subscription did not begin")
            go.set()
            await asyncio.wait_for(asyncio.gather(changed.reader, subscriber.reader), timeout=5)
        assert subscriber.final()["status"]["state"] == "TASK_STATE_COMPLETED"  # type: ignore[index]
        assert subscriber.answer()[-1] == "Noted: two nights."
        async with streaming(door, change) as resend:
            await asyncio.wait_for(resend.reader, timeout=5)
        replay = Stream(door, subscribe)
        await asyncio.wait_for(replay.read(), timeout=5)
        assert replay.events == subscriber.events


@pytest.mark.parametrize("ending", ["canceled", "rejected"])
async def test_a_turn_that_ends_canceled_or_rejected_leaves_the_outcome_to_a_picked_up_change(
    a2a_door: Door, ending: str
) -> None:
    """Another change's handler cancels or rejects before the first one calls `agent.run`."""
    service = BookingService()
    agent = front_desk(service)
    entered, answered, go = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def handler(ctx: A2ASessionContext) -> object:
        message = ctx.messages[0].message_id
        if message == "m-other":
            if ending == "rejected":
                return Rejected("no such stay")
            raise asyncio.CancelledError
        if message == "m-change":
            entered.set()
            await go.wait()
        app = await ctx.store.load_context(Desk())
        result = await agent.run(ctx.message, context=ctx.store.bind(app))
        answered.set()
        return result

    async with (
        a2a_door(handler, inbox="live") as door,
        streaming(door, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(lambda: booking.progress(), "the held tool's progress was not streamed")
        task, thread = booking.task["id"], booking.task["contextId"]
        change = send("Make it two nights.", "m-change", context_id=thread, task_id=task)
        other = send("Never mind.", "m-other", context_id=thread, task_id=task)
        async with streaming(door, change) as changed:
            await until(entered.is_set, "the change was not picked up")
            service.gate.set()
            await until(answered.is_set, "the tool's turn did not end")
            async with streaming(door, other) as ended, asyncio.timeout(5):
                while len((await get_task(door, task, thread))["history"]) < 3:  # type: ignore[arg-type]
                    await asyncio.sleep(0.01)
                go.set()
                await asyncio.gather(booking.reader, changed.reader, ended.reader)
        saved = await get_task(door, task, thread)
    for stream in (booking, changed, ended):
        assert stream.final()["status"]["state"] == "TASK_STATE_COMPLETED"  # type: ignore[index]
        assert stream.answer()[-1] == "Noted: two nights."
    assert "interrupted" not in json.dumps(saved)


async def test_a_cancel_stops_a_change_that_never_calls_the_agent(a2a_door: Door) -> None:
    """Both requests end and nothing runs, though the task's tool belongs to the conversation."""
    service = BookingService()
    agent = front_desk(service)
    entered = asyncio.Event()
    stopped: list[str] = []

    async def handler(ctx: A2ASessionContext) -> object:
        message = ctx.messages[0].message_id
        try:
            if message == "m-change":
                entered.set()
                await asyncio.Event().wait()
            return await agent.run(ctx.message, context=ctx.store.bind())
        except asyncio.CancelledError:
            stopped.append(message)
            raise

    async with (
        a2a_door(handler, inbox="live") as door,
        streaming(door, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(service.acknowledged.is_set, "the booking's first turn did not reply")
        task, thread = booking.task["id"], booking.task["contextId"]
        change = send("Make it two nights.", "m-change", context_id=thread, task_id=task)
        async with streaming(door, change) as changed:
            await until(entered.is_set, "the change was not picked up")
            params = {"id": task, "contextId": thread}
            cancel = {"jsonrpc": "2.0", "id": 3, "method": "tasks/cancel", "params": params}
            assert "result" in (await door.post("/v1", json=cancel)).json()
            await asyncio.wait_for(asyncio.gather(booking.reader, changed.reader), timeout=5)
    assert sorted(stopped) == ["m-booking", "m-change"] and service.effects == []
    for stream in (booking, changed):
        assert stream.final()["taskId"] == task
        assert stream.final()["status"]["state"] == "TASK_STATE_CANCELED"  # type: ignore[index]


async def test_a_running_tool_does_not_hold_back_a_changes_own_answer(a2a_door: Door) -> None:
    """A change whose handler answers without `agent.run` ends the task while its tool runs."""
    service = BookingService()
    agent = front_desk(service)

    async def handler(ctx: A2ASessionContext) -> object:
        if ctx.messages[0].message_id == "m-change":
            return "Nothing to change."
        return await agent.run(ctx.message, context=ctx.store.bind())

    async with (
        a2a_door(handler, inbox="live") as door,
        streaming(door, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(service.acknowledged.is_set, "the booking's first turn did not reply")
        task, thread = booking.task["id"], booking.task["contextId"]
        change = send("Make it two nights.", "m-change", context_id=thread, task_id=task)
        async with streaming(door, change) as changed:
            await asyncio.wait_for(changed.reader, timeout=5)
        assert changed.answer() == ["Nothing to change."]
        assert service.effects == [], "the tool is still held"
        service.gate.set()


@pytest.mark.parametrize("late", [False, True], ids=["beside-the-tool", "after-the-tool"])
async def test_a_delegating_call_ends_with_its_live_tasks_result_after_a_change(
    a2a_door: Door, late: bool
) -> None:
    """A change forwarded after the held tool's progress keeps the caller's call open until the
    task's result, which the change's call carries, also when the tool ends before the change's
    handler calls `agent.run`."""
    service = BookingService()
    desk = front_desk(service)
    entered, resume = asyncio.Event(), asyncio.Event()
    threads: list[str] = []
    relayed: list[str] = []

    async def handler(ctx: A2ASessionContext) -> object:
        threads.append(ctx.thread.id)
        app = await ctx.store.load_context(Desk())
        if late and len(threads) == 2:
            entered.set()
            await resume.wait()
        result = await desk.run(ctx.message, context=ctx.store.bind(app))
        resume.set()
        return result

    def frontend(history: ChatContext) -> Reply:
        last = before_status(history)[-1]
        text = last.text_content if last.type == "message" else None
        if text == "Reserve a room.":
            return tool_call("hotel", request=text)
        if text == "Make it two nights.":
            return tool_call("hotel", request=text, task_id=service.started[0])
        if text and "Noted: two nights." in text:
            relayed.append(text)
        return "Okay."

    async with (
        a2a_door(handler, inbox="live") as door,
        VoiceSession(
            context=ContextStore().bind(),
            vad=None,
            delegation=DelegationOptions(routing_model=None),
        ) as session,
    ):
        remote = RemoteAgent(str(door.base_url).rstrip("/"), name="hotel", token="t")
        await session.start(
            Agent(
                name="front", instructions="Help.", tools=[remote.as_tool()], llm=FakeLLM(frontend)
            )
        )
        await session.generate_reply(user_input="Reserve a room.")
        await until(lambda: service.updated.is_set(), "the held tool reported no progress")
        async with asyncio.timeout(5):
            # the backend's model is free: its first turn ended beside the held tool
            while "I'm checking availability." not in json.dumps(
                (await get_task(door, service.started[0], threads[0]))["status"]
            ):
                await asyncio.sleep(0.01)

        def outputs() -> list[FunctionCallOutput]:
            return [i for i in session.history.items if i.type == "function_call_output"]

        await session.generate_reply(user_input="Make it two nights.")
        await until(
            lambda: entered.is_set() if late else relayed or outputs()[0].is_error,
            "the change had no turn",
            5,
        )
        assert not outputs()[0].is_error, outputs()[0].output
        service.gate.set()
        result = "Noted: two nights." if late else "Booked reservation R1."
        await until(lambda: result in outputs()[-1].output, "the result never arrived", 5)
        first, _change = outputs()
        assert "has ended" in first.output
    assert service.effects == [service.started[0]]


@pytest.mark.parametrize("change", ["Make it two nights.", "When is check-in?"])
async def test_a_later_handler_of_a_live_task_saves_its_context_only_if_unchanged(
    a2a_door: Door, change: str
) -> None:
    """The first handler to return saves; a later one that saves another value keeps nothing."""
    service = BookingService()
    agent = front_desk(service)
    nights: dict[str, int] = {}
    stored: list[object] = []

    async def handler(ctx: A2ASessionContext) -> object:
        app = await ctx.store.load_context(Desk())
        async with ctx.store.independent_transaction() as tx:
            await tx.execute("CREATE TABLE IF NOT EXISTS returns (nights INTEGER)")
        async with ctx.store.transaction() as tx:
            stored[:] = [app.nights, await tx.fetch("SELECT nights FROM returns")]
        result = await agent.run(ctx.message, context=ctx.store.bind(app))
        nights[ctx.messages[0].message_id] = app.nights
        await ctx.store.save_context(app)
        async with ctx.store.transaction() as tx:
            await tx.execute("INSERT INTO returns VALUES (?)", [app.nights])
        return result

    async with (
        a2a_door(handler, inbox="live") as door,
        streaming(door, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(lambda: booking.progress(), "the held tool's progress was not streamed")
        task, thread = booking.task["id"], booking.task["contextId"]
        follow_up = send(change, "m-change", context_id=thread, task_id=task)
        async with streaming(door, follow_up) as changed:
            await until(lambda: changed.progress(), "the reply was not streamed")
            service.gate.set()
            await asyncio.wait_for(asyncio.gather(changed.reader, booking.reader), timeout=5)
        await door.post("/v1", json=send("When is check-in?", "m-side", context_id=thread))

    if change == "Make it two nights.":
        assert (nights["m-booking"], nights["m-change"]) == (1, 2)
        assert stored == [1, [[1]]]
    else:
        assert stored == [1, [[1], [1]]]


@pytest.mark.parametrize("order", ["after-the-outcome", "before-the-outcome"])
@pytest.mark.parametrize("nights", [1, 2])
async def test_overlapping_saves_of_a_live_task_end_it(
    a2a_door: Door, order: str, nights: int
) -> None:
    """Equal saves are both kept; the later of two that differ fails, and so does an open task."""
    service = BookingService()
    agent = front_desk(service)
    loaded, go, replied = (asyncio.Event() for _ in range(3))
    stored: list[object] = []

    async def handler(ctx: A2ASessionContext) -> object:
        app = await ctx.store.load_context(Desk())
        async with ctx.store.independent_transaction() as tx:
            await tx.execute("CREATE TABLE IF NOT EXISTS returns (nights INTEGER)")
        async with ctx.store.transaction() as tx:
            stored[:] = [app.nights, await tx.fetch("SELECT nights FROM returns")]
        if ctx.messages[0].message_id == "m-change":
            loaded.set()
            await go.wait()
            app.nights = nights
            await ctx.store.save_context(app)
            return "Noted."
        result = await agent.run(ctx.message, context=ctx.store.bind(app))
        await ctx.store.save_context(app)
        async with ctx.store.transaction() as tx:
            await tx.execute("INSERT INTO returns VALUES (?)", [app.nights])
        replied.set()
        return result

    async with (
        a2a_door(handler, inbox="live") as door,
        streaming(door, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(service.acknowledged.is_set, "the booking's first turn did not reply")
        named = {"context_id": booking.task["contextId"], "task_id": booking.task["id"]}
        async with streaming(door, send("Never mind.", "m-change", **named)) as change:  # type: ignore[arg-type]
            await until(loaded.is_set, "the change was not picked up")
            if order == "before-the-outcome":
                service.gate.set()
                await until(replied.is_set, "the tool's turn did not end")
            go.set()
            await asyncio.wait_for(change.reader, timeout=5)
            service.gate.set()
            await asyncio.wait_for(booking.reader, timeout=5)
        fails = order == "before-the-outcome" and nights == 2
        for stream in (change, booking):
            state = "TASK_STATE_FAILED" if fails else "TASK_STATE_COMPLETED"
            assert stream.final()["status"]["state"] == state  # type: ignore[index]
        side = send("When is check-in?", "m-side", context_id=named["context_id"])  # type: ignore[arg-type]
        await asyncio.wait_for(door.post("/v1", json=side), timeout=5)
    kept = nights == 1 or order == "before-the-outcome"
    assert stored == ([1, [[1]]] if kept else [2, []])


@pytest.mark.parametrize("ending", ["failed", "canceled"])
async def test_every_handler_of_a_live_task_gets_the_way_it_ended(
    a2a_door: Door, ending: str
) -> None:
    """A task that ends in its last handler ends so for the others: no result, nothing saved."""
    service = BookingService()
    agent = front_desk(service)
    checking = asyncio.Event()
    raised: list[str] = []
    stored: list[object] = []

    async def handler(ctx: A2ASessionContext) -> object:
        app = await ctx.store.load_context(Desk())
        async with ctx.store.independent_transaction() as tx:
            await tx.execute("CREATE TABLE IF NOT EXISTS confirmed (answer TEXT)")
        async with ctx.store.transaction() as tx:
            stored[:] = await tx.fetch("SELECT answer FROM confirmed")
        try:
            result = await agent.run(ctx.message, context=ctx.store.bind(app))
        except (Exception, asyncio.CancelledError) as error:
            raised.append(repr(error))
            raise
        if ctx.messages[0].message_id == "m-booking":
            checking.set()
            if ending == "canceled":
                await asyncio.Event().wait()
            raise ValueError("no such reservation")
        async with ctx.store.transaction() as tx:
            await tx.execute("INSERT INTO confirmed VALUES (?)", [str(result.output)])
        return result

    async with (
        a2a_door(handler, inbox="live") as door,
        streaming(door, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(lambda: booking.progress(), "the held tool's progress was not streamed")
        task, thread = booking.task["id"], booking.task["contextId"]
        follow_up = send("Make it two nights.", "m-change", context_id=thread, task_id=task)
        async with streaming(door, follow_up) as change:
            await until(lambda: change.progress(), "the reply was not streamed")
            service.gate.set()
            await asyncio.wait_for(checking.wait(), timeout=5)
            if ending == "canceled":
                params = {"id": task, "contextId": thread}
                body = {"jsonrpc": "2.0", "id": 3, "method": "tasks/cancel", "params": params}
                await door.post("/v1", json=body)
            await asyncio.wait_for(asyncio.gather(change.reader, booking.reader), timeout=5)
            for stream in (change, booking):
                state = stream.final()["status"]["state"]  # type: ignore[index]
                assert state == f"TASK_STATE_{ending.upper()}"
        await door.post("/v1", json=send("When is check-in?", "m-side", context_id=thread))

    assert stored == []
    expected = "no such reservation" if ending == "failed" else "CancelledError"
    assert len(raised) == 1 and expected in raised[0], raised


async def test_canceling_a_live_task_ends_the_request_that_already_got_its_reply(
    a2a_door: Door,
) -> None:
    """A cancel after the follow-up's reply ends both streams canceled and stops the tool."""
    service = BookingService()
    async with (
        a2a_door(handler_for(front_desk(service)), inbox="live") as door,
        streaming(door, send("Reserve a room.", "m-booking")) as booking,
    ):
        await until(lambda: booking.progress(), "the held tool's progress was not streamed")
        task, thread = booking.task["id"], booking.task["contextId"]
        follow_up = send("Make it two nights.", "m-change", context_id=thread, task_id=task)
        async with streaming(door, follow_up) as change:
            await until(lambda: change.progress(), "the reply was not streamed")
            params = {"id": task, "contextId": thread}
            await door.post(
                "/v1", json={"jsonrpc": "2.0", "id": 3, "method": "tasks/cancel", "params": params}
            )
            for stream in (change, booking):
                await asyncio.wait_for(stream.reader, timeout=5)
                assert stream.final()["status"]["state"] == "TASK_STATE_CANCELED"
        async with streaming(door, follow_up) as resend:
            await asyncio.wait_for(resend.reader, timeout=5)
        assert resend.progress() == change.progress(), "a cancel keeps the reply"
        # a new owner takes the next message, so the canceled one closed
        side = await door.post("/v1", json=send("When is check-in?", "m-side", context_id=thread))
        assert side.json()["result"]["task"]["status"]["state"] == "TASK_STATE_COMPLETED"
    assert service.effects == []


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


async def test_an_overtaken_agent_turns_text_is_not_in_the_live_tasks_answer(
    a2a_door: Door,
) -> None:
    """The first caller's reply holds only the answer of the turn that ended the task."""
    service = BookingService()
    agent = front_desk(service)
    joined: list[str] = []

    async def handler(ctx: A2ASessionContext) -> object:
        async with agent.run_stream(ctx.message, context=ctx.store.bind()) as run:
            joined.append(ctx.task_id)  # the running conversation has its message
            await ctx.stream(run.stream_text(delta=True))
            return await run.result()

    async with a2a_door(handler, inbox="live") as door:
        client = AgentClient(str(door.base_url).rstrip("/"), token="t")
        first = await client.send("Is breakfast included?")
        await until(service.pause.started.is_set, "the first turn did not start")
        change = await client.send(
            "When is check-in?", thread_id=first.thread_id, task_id=joined[0]
        )
        await until(lambda: len(joined) == 2, "the follow-up did not join the conversation")
        service.pause.release()
        for reply in (first, change):
            update = [update async for update in reply][-1]
            assert update.text == "Check-in is at 3pm."
            assert [part.text for a in update.artifacts for part in a.parts] == [update.text]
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


async def test_direct_messages_to_a_delegated_live_task_each_stream_their_reply(
    a2a_door: Door,
) -> None:
    """Under `batch`, both messages of one turn, and a resend, name the task the live owner runs
    and get the turn's reply before the outcome."""
    service = BookingService()
    async with (
        a2a_door(
            handler_for(front_desk(service)), inbox={"delegation": "live", "a2a": "batch"}
        ) as door,
        streaming(door, send("Reserve a room.", "m-booking", kind="delegation")) as booking,
    ):
        await until(service.acknowledged.is_set, "the booking's first turn did not reply")
        task, thread = booking.task["id"], booking.task["contextId"]
        side = send("Is breakfast included?", "m-side", context_id=thread, kind="delegation")
        taxi = send("Book a taxi.", "m-direct-1", context_id=thread, task_id=task)
        check_in = send("When is check-in?", "m-direct-2", context_id=thread, task_id=task)
        async with streaming(door, side):
            # a message that arrives before this turn holds the owner gets a turn of its own
            await until(service.pause.started.is_set, "the side question's turn did not start")
            async with streaming(door, taxi) as first:
                await until(lambda: first.events, "the first direct message was not admitted")
                async with streaming(door, check_in) as last:
                    await until(lambda: last.events, "the second direct message was not admitted")
                    service.pause.release()
                    await until(lambda: first.progress() and last.progress(), "a reply was lost", 5)
                    service.gate.set()
                    await asyncio.wait_for(asyncio.gather(first.reader, last.reader), timeout=5)
        async with streaming(door, taxi) as resend:
            await asyncio.wait_for(resend.reader, timeout=5)
        for stream in (first, last, resend):
            assert stream.task["id"] == stream.final()["taskId"] == task
            assert stream.progress() == ["Your taxi is booked and check-in is at 3pm."]
            assert stream.answer() == ["Booked reservation R1."]


@pytest.mark.parametrize("late", [False, True], ids=["beside-the-tool", "after-the-tool"])
async def test_a_change_of_a_merged_task_on_a_live_owner_is_the_owners(
    a2a_door: Door, late: bool
) -> None:
    """A change that names a merged task gets its own reply while the owner's tool runs, and gives
    the owner its outcome when the tool ends before the change's handler calls `agent.run`."""
    service = BookingService()
    agent = front_desk(service)
    entered, answered = asyncio.Event(), asyncio.Event()

    async def handler(ctx: A2ASessionContext) -> object:
        if late and ctx.messages[0].message_id == "m-change":
            entered.set()
            await answered.wait()
        result = await agent.run(ctx.message, context=ctx.store.bind())
        if ctx.messages[-1].message_id == "m-2":
            answered.set()
        return result

    inbox = {"delegation": "live", "a2a": "batch"}
    side = send("Is breakfast included?", "m-side", kind="delegation")
    async with a2a_door(handler, inbox=inbox) as door, streaming(door, side) as live:
        await until(service.pause.started.is_set, "the live turn did not start")
        thread = live.task["contextId"]
        shared = [send("Hello.", "m-1", context_id=thread)]
        shared.append(send("Reserve a room.", "m-2", context_id=thread))
        async with streaming(door, shared[0]) as first:
            await until(lambda: first.events, "the first message was not admitted")
            async with streaming(door, shared[1]) as owner:
                await until(lambda: owner.events, "the second message was not admitted")
                merged = first.task["id"]
                change = send("When is check-in?", "m-change", context_id=thread, task_id=merged)
                async with streaming(door, change) as changed:
                    await until(lambda: changed.events, "the change was not admitted")
                    service.pause.release()
                    await until(entered.is_set if late else changed.progress, "no change", 5)
                    service.gate.set()
                    readers = (first.reader, owner.reader, changed.reader)
                    await asyncio.wait_for(asyncio.gather(*readers), timeout=5)
        async with streaming(door, change) as resend:
            await asyncio.wait_for(resend.reader, timeout=5)
    reply = "Check-in is at 3pm."
    assert owner.answer()[-1] == (reply if late else "Booked reservation R1.")
    for stream in (changed, resend):
        assert stream.progress() == ([] if late else [reply])
        assert stream.task["id"] == stream.final()["taskId"] == merged
        assert stream.final()["metadata"][MERGED_INTO] == owner.task["id"]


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


async def test_a_failed_overtaken_turns_error_stays_out_of_the_log_message(
    a2a_door: Door, caplog: pytest.LogCaptureFixture
) -> None:
    """The provider's words may hold the person's: only the redacted attribute has them."""
    pause = Hang()
    llm = FakeLLM([[pause, APIStatusError("no room for Ann", status_code=400)], "Done."])
    agent = Agent(name="desk", instructions="Help.", llm=llm)
    joined: list[str] = []

    async def handler(ctx: A2ASessionContext) -> object:
        async with agent.run_stream(ctx.message, context=ctx.store.bind()) as run:
            joined.append(ctx.task_id)
            return await run.result()

    async with (
        a2a_door(handler, inbox="live") as door,
        streaming(door, send("Book for Ann.", "m-start")) as first,
    ):
        await until(pause.started.is_set, "the first turn did not start")
        named = {"context_id": first.task["contextId"], "task_id": first.task["id"]}
        async with streaming(door, send("For Bob.", "m-change", **named)) as change:  # type: ignore[arg-type]
            await until(lambda: len(joined) == 2, "the change did not join the conversation")
            pause.release()
            await asyncio.wait_for(asyncio.gather(first.reader, change.reader), timeout=5)
    [record] = [r for r in caplog.records if "a turn failed while" in r.getMessage()]
    assert "Ann" not in record.getMessage()
    assert "no room for Ann" in str(vars(record)["lk.pii.error"])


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
