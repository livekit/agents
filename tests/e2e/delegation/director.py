"""The director of a delegation: the script service of its apps, which also answers their models
with the delegation policy and each backend tool step, and gives the test its backend and task
handles."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Literal, NotRequired, TypedDict, final

from aiohttp import web

from livekit.agents._generated.storage_class import TaskRecord
from livekit.agents.llm import ChatContext, ChatMessage
from livekit.agents.storage import DEFAULT_PARTITION_KEY, Storage

from ..framework.app import ActorFailure, Timeline
from ..framework.script import Script, serving
from ..framework.scripted import ToolCall

PolicyFailure = ActorFailure
Inbox = Literal["queue", "batch", "live"]  # how a backend's inbox admits messages


@final
class Start(TypedDict):
    """A model's intent to start work on `start` with the person's words."""

    start: str
    request: str


@final
class Send(TypedDict):
    """A model's intent to send words to a task on `send`, by its ID once it knows it."""

    send: str
    request: str
    task: str | None


@final
class Cancel(TypedDict):
    """A model's intent to cancel a task on `cancel`."""

    cancel: str
    task: str


@final
class Answers(TypedDict):
    """A router's verdict on the questions it was shown: those the words answer."""

    answers: list[str]
    unclear: bool


@final
class Route(TypedDict):
    """A router's verdict on a call: it responds to or continues `task`, or is new work."""

    route: Literal["respond", "continue", "new"]
    task: NotRequired[str]


@final
class QuestionsShown(TypedDict):
    """What a router is shown to judge which presented questions the words answer."""

    words: str
    questions: list[str]


@final
class TasksShown(TypedDict):
    """What a router is shown to judge where a call goes: the task it names, and the answers
    each task holds."""

    words: str
    selected: str | None
    tasks: dict[str, list[str]]


Intent = Start | Send | Cancel
Verdict = Answers | Route
# a part of a reply the director gives a model
Part = str | ToolCall | Intent | Verdict


@dataclass(frozen=True)
class Latency:
    """Real model timing, sized to cross the framework timers a scenario needs and no more."""

    frontend_first_token: float = 0.4
    router_first_token: float = 0.3
    backend_first_token: float = 0.3
    seconds_per_token: float = 0.02


@dataclass
class Step:
    kind: str
    value: float | str | dict[str, str]  # seconds to work, text, or a delegated request
    done: asyncio.Future[None] = field(
        default_factory=lambda: asyncio.get_running_loop().create_future()
    )


class Task:
    """One task a backend received: what reached it, what its tool asked, and the steps the test
    gives its tool."""

    def __init__(
        self, director: Director, backend: Backend, number: int, task_id: str, thread_id: str
    ) -> None:
        self.director, self.backend, self.number, self.id = director, backend, number, task_id
        self.thread_id = thread_id
        self.parent: Task | None = None  # the task whose backend delegated this one
        self.messages: list[str] = []
        self.asked: list[str] = []
        self.updates: list[str] = []  # the progress its tool reported
        self.acted: list[str] = []  # the actions its backend's protected tool ran
        self.runs: list[str] = []  # the call ID of each run of its backend's tools
        self.expected = 1  # its opening request, then each utterance the test aims at it
        self.cancel_requested = False  # the person asked to cancel it
        self._cancelled = asyncio.Event()  # its backend tool saw its run cancelled
        self._steps: asyncio.Queue[Step] = asyncio.Queue()
        self._handed: Step | None = None
        self._stepping = 0  # tool calls waiting for their next step
        self._arrived = asyncio.Event()

    def __repr__(self) -> str:
        return f"{self.backend.name}#{self.number}"

    @property
    def idle(self) -> bool:
        """Its tool returned a question or a result and was not called since."""
        handed = self._handed
        return self._stepping == 0 and handed is not None and handed.kind in ("ask", "result")

    @property
    def lineage(self) -> list[Task]:
        """This task, then each task above it up to the one the frontend started."""
        return [self] + (self.parent.lineage if self.parent is not None else [])

    async def work(self, seconds: float) -> None:
        """The tool keeps working for `seconds` without reporting anything."""
        await self._give(Step("wait", seconds), f"{self} worked {seconds} s")

    async def update(self, text: str) -> None:
        self.updates.append(text)
        await self._give(Step("update", text), f"{self} reported {text!r}")

    async def say(self, text: str) -> None:
        """The tool says `text` exactly, as a receipt is said, and goes on working."""
        await self._give(Step("say", text), f"{self} said {text!r}")

    async def ask(self, question: str) -> None:
        self.asked.append(question)
        await self._give(Step("ask", question), f"{self} asked {question!r}")

    async def delegate(self, backend: Backend, request: str) -> None:
        """The tool hands `request` to its backend's model for the nested `backend`; the task that
        backend receives for it is this one's child."""
        self.director.delegated[backend.name, request] = self
        self.director.handed.append((backend.name, request))
        await self._give(
            Step("delegate", {"backend": backend.name, "request": request}),
            f"{self} delegated {request!r} to {backend.name}",
        )

    async def propose(self, action: str) -> None:
        """The tool hands its backend's model `action`, which the backend's protected tool runs only
        once the person approved its read-back."""
        self.director.proposed.append(action)
        await self._give(Step("propose", action), f"{self} proposed {action!r}")

    async def finish(self, result: str) -> None:
        await self._give(Step("result", result), f"{self} returned {result!r}")

    async def fail(self, reason: str) -> None:
        """A business step fails: the tool returns `Failed` and the backend's task fails."""
        await self._give(Step("fail", reason), f"{self} failed {reason!r}")

    async def cancelled(self) -> None:
        """Returns once its backend tool saw its run cancelled."""
        await self.director.timeline.bounded(
            self._cancelled.wait(), f"{self}'s tool was never cancelled"
        )

    async def received(self, *, now: bool = False) -> list[str]:
        """Every message that reached this task, once each utterance aimed at it arrived or the
        wait ran out; with `now`, what reached it by this moment, which a scenario reads after
        an event that closes the window."""
        if now:
            self.director.timeline.add("test", f"{self} has received {self.messages}")
            return list(self.messages)

        async def every_one() -> None:
            while len(self.messages) < self.expected:
                self._arrived.clear()
                await self._arrived.wait()

        try:
            await self.director.timeline.bounded(every_one(), f"{self} received")
        except PolicyFailure:
            raise
        except AssertionError:
            pass
        return list(self.messages)

    async def state(self) -> str:
        """The task's A2A state in its backend's store, at this moment."""
        state = await self._stored_state()
        self.director.timeline.add("test", f"{self} is {state} on {self.backend.name}")
        return state

    async def reached(self, state: str) -> None:
        """Returns once the backend's store shows this task in `state`, such as "canceled"."""

        async def polled() -> None:
            while await self._stored_state() != state:
                await asyncio.sleep(0.2)

        await self.director.timeline.bounded(polled(), f"{self} was never {state} on its backend")
        self.director.timeline.add("test", f"{self} is {state} on {self.backend.name}")

    async def failure(self) -> str:
        """The text its backend failed it with, from its backend's store."""
        record = await self._stored()
        message = record.data.status_message if record is not None else None
        parts = message.get("parts", []) if isinstance(message, dict) else []
        text = "".join(str(part.get("text", "")) for part in parts)
        self.director.timeline.add("test", f"{self} failed with {text!r} on {self.backend.name}")
        return text

    async def queued(self) -> None:
        """Returns once a message aimed at this task waits in its backend's store for its turn."""

        async def polled() -> None:
            while not any(
                record.status == "submitted"
                and isinstance(first := next(iter(record.data.history), None), dict)
                and first.get("taskId") == self.id
                for record in await self._records()
            ):
                await asyncio.sleep(0.2)

        await self.director.timeline.bounded(polled(), f"no message waited for {self}")
        self.director.timeline.add("test", f"a message waits for {self} on {self.backend.name}")

    async def _stored_state(self) -> str:
        record = await self._stored()
        return "unknown" if record is None else record.status

    async def _stored(self) -> TaskRecord | None:
        return next((record for record in await self._records() if record.task_id == self.id), None)

    async def _records(self) -> list[TaskRecord]:
        assert self.backend.storage is not None, f"{self.backend.name} never started"
        storage = self.backend.storage()
        try:
            thread = await storage.threads.open(self.thread_id)
            return await thread.tasks(self.backend.partition)
        finally:
            await storage.aclose()

    async def _give(self, step: Step, what: str) -> None:
        if step.kind in ("update", "say", "ask", "result", "fail"):
            self.director.produced[str(step.value), step.kind] += 1
        self._steps.put_nowait(step)
        await self.director.timeline.bounded(asyncio.shield(step.done), what)

    async def next_step(self) -> Step:
        # the tool asking again means the step it was handed is done
        if self._handed is not None and not self._handed.done.done():
            self._handed.done.set_result(None)
        self._stepping += 1
        try:
            step = await self._steps.get()
        finally:
            self._stepping -= 1
        self._handed = step
        if step.kind in ("ask", "result", "fail", "delegate", "propose"):
            step.done.set_result(None)
        return step

    def arrived(self, text: str) -> None:
        self.messages.append(text)
        self._arrived.set()


class Backend:
    """A backend of the delegation, in its own agent process or in `worker`'s, which the test
    drives through its tasks."""

    def __init__(
        self,
        director: Director,
        name: str,
        inbox: Inbox,
        calls: tuple[Backend, ...],
        finishes_when_cancelled: bool,
        worker: str | None,
    ) -> None:
        self.director, self.name, self.calls = director, name, calls
        self.inbox: Inbox = inbox
        self.finishes_when_cancelled = finishes_when_cancelled
        self.worker = worker
        self.storage: Callable[[], Storage] | None = None  # opens its process's store, once started
        # a backend in another agent's process keeps its tasks in a partition of its own
        self.partition = DEFAULT_PARTITION_KEY if worker is None else name
        self.tasks: dict[str, Task] = {}
        self._new: asyncio.Queue[Task] = asyncio.Queue()

    async def task(self) -> Task:
        """The next task this backend received, in arrival order."""
        return await self.director.timeline.bounded(
            self._new.get(), f"{self.name} never received a task"
        )

    def arrived(self, task_id: str, thread_id: str, text: str) -> Task:
        task = self.tasks.get(task_id)
        if task is None:
            number = len(self.tasks) + 1
            task = self.tasks[task_id] = Task(self.director, self, number, task_id, thread_id)
            task.parent = self.director.delegated.pop((self.name, text), None)
            self._new.put_nowait(task)
        task.arrived(text)
        return task


@dataclass
class Utterance:
    """What the person means by their words, which the scripted models act on: start work on
    backends, answer (or approve the read-back of), change or cancel tasks, or a reply the frontend
    gives; `unclear` words could answer several presented questions. A task below another
    backend's task is reached through the tasks above it."""

    text: str
    starts: tuple[Backend, ...] = ()
    answers: tuple[Task, ...] = ()
    approves: tuple[Task, ...] = ()  # answered with a yes to their read-back
    changes: tuple[Task, ...] = ()
    cancels: tuple[Task, ...] = ()
    reply: str | None = None
    unclear: bool = False
    # a frontend model request showed these words as the latest human message
    taken: asyncio.Event = field(default_factory=asyncio.Event, compare=False)

    def __str__(self) -> str:
        meant = (
            [f"starts {', '.join(backend.name for backend in self.starts)}"] if self.starts else []
        )
        for verb, tasks in (
            ("answers", self.answers),
            ("approves", self.approves),
            ("changes", self.changes),
            ("cancels", self.cancels),
        ):
            if tasks:
                meant.append(f"{verb} {', '.join(map(str, tasks))}")
        if self.unclear:
            meant.append("unclear")
        return f"{self.text!r}" + (f" ({'; '.join(meant)})" if meant else "")


Policy = Callable[
    ["Director", str, str, ChatContext, list[str], Mapping[str, list[str]]], list[Part]
]


class Director(Script[ToolCall | Intent | Verdict]):
    """The script service of a delegation: answers its models with the delegation policy and
    every backend tool step, and keeps what the person meant by their words."""

    def __init__(self, policy: Policy, latency: Latency, timeline: Timeline) -> None:
        super().__init__(
            timeline,
            {
                "frontend": latency.frontend_first_token,
                "router": latency.router_first_token,
                "backend": latency.backend_first_token,
            },
            latency.seconds_per_token,
        )
        self.policy = policy
        self.backends: dict[str, Backend] = {}
        # the person's words, each time they said them
        self.utterances: dict[str, list[Utterance]] = {}
        # a nested backend and the request a task's tool handed it, until that backend receives it
        self.delegated: dict[tuple[str, str], Task] = {}
        # the text tools produced, by its kind (update, say, ask, result, fail), with its count
        self.produced: Counter[tuple[str, str]] = Counter()
        # every request a tool handed to a nested backend, and every action a tool proposed
        self.handed: list[tuple[str, str]] = []
        self.proposed: list[str] = []

    def say(self, utterance: Utterance, *, typed: bool = False) -> Utterance:
        """Record what the person means by their words; spoken words get a tone of their own,
        which the person's microphone and the frontend's recognizer share."""
        self.utterances.setdefault(utterance.text, []).append(utterance)
        if not typed:
            self.phrase(utterance.text)
        for task in utterance.answers + utterance.changes:
            for reached in task.lineage:
                reached.expected += 1
        for task in utterance.cancels:
            task.cancel_requested = True
        self.timeline.add("person", f"{'types' if typed else 'says'} {utterance}")
        return utterance

    def meant(self, text: str, occurrence: int) -> Utterance | None:
        """What the person meant the `occurrence`th time (from 1) they said `text`, if they did."""
        said = self.utterances.get(text, [])
        return said[occurrence - 1] if 0 < occurrence <= len(said) else None

    def key(self, agent: str, role: str) -> tuple[str, str]:
        """An agent has two models: its own and its router."""
        return agent, "router" if role == "router" else "model"

    def actor(self, agent: str, role: str) -> str:
        return " ".join(self.key(agent, role))

    def asked(self, agent: str, role: str, chat_ctx: ChatContext) -> None:
        """A frontend request that shows the person's words as its latest human message took
        them."""
        if role == "frontend":
            said = [
                item.text_content or ""
                for item in chat_ctx.items
                if isinstance(item, ChatMessage) and item.role == "user"
            ]
            if said and len(self.utterances.get(said[-1], [])) >= said.count(said[-1]):
                self.utterances[said[-1]][said.count(said[-1]) - 1].taken.set()

    def reply(
        self,
        agent: str,
        role: str,
        chat_ctx: ChatContext,
        tools: list[str],
        notes: Mapping[str, list[str]],
    ) -> list[Part]:
        return self.policy(self, agent, role, chat_ctx, tools, notes)

    def routes(self) -> list[web.RouteDef]:
        return [
            *super().routes(),
            web.post("/received", self._received),
            web.post("/step", self._step),
            web.post("/asked", self._asked),
            web.post("/acted", self._acted),
            web.post("/cancelled", self._cancelled),
        ]

    async def _received(self, request: web.Request) -> web.Response:
        body = await request.json()
        task = self.backends[body["backend"]].arrived(
            body["task_id"], body["thread_id"], body["text"]
        )
        self.timeline.add(task.backend.name, f"{task} ({task.id}) received {body['text']!r}")
        return web.json_response({})

    async def _asked(self, request: web.Request) -> web.Response:
        body = await request.json()
        task = self.backends[body["backend"]].tasks[body["task_id"]]
        task.asked.append(body["question"])
        self.produced[body["question"], "ask"] += 1
        self.timeline.add(f"{task.backend.name} tool", f"{task} read back {body['question']!r}")
        return web.json_response({})

    async def _acted(self, request: web.Request) -> web.Response:
        body = await request.json()
        task = self.backends[body["backend"]].tasks[body["task_id"]]
        task.acted.append(body["action"])
        self.timeline.add(f"{task.backend.name} tool", f"{task} acted {body['action']!r}")
        return web.json_response({})

    async def _cancelled(self, request: web.Request) -> web.Response:
        body = await request.json()
        task = self.backends[body["backend"]].tasks[body["task_id"]]
        task._cancelled.set()
        self.timeline.add(f"{task.backend.name} tool", f"{task} was cancelled")
        return web.json_response({})

    async def _step(self, request: web.Request) -> web.Response:
        body = await request.json()
        backend = self.backends[body["backend"]]
        task = backend.tasks[body["task_id"]]
        if body["call"] not in task.runs:
            task.runs.append(body["call"])
        step = await task.next_step()
        self.timeline.add(f"{backend.name} tool", f"{task} {step.kind} {step.value!r}")
        return web.json_response({step.kind: step.value})


@asynccontextmanager
async def directing(
    policy: Policy, latency: Latency, timeline: Timeline
) -> AsyncIterator[Director]:
    director = Director(policy, latency, timeline)
    async with serving(director):
        yield director
