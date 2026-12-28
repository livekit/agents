"""The director of a delegation: an HTTP service in the test process that every app
process asks for each model reply and each backend tool step. It applies the latency profile,
keeps one timeline clock and gives the test its backend and task handles."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, TypeVar

from aiohttp import web

from livekit.agents._generated.storage_class import TaskRecord
from livekit.agents.llm import ChatContext, ChatMessage
from livekit.agents.storage import DEFAULT_PARTITION_KEY, Storage

from ..resources import CLOSE_SECONDS, finish_cleanup

T = TypeVar("T")
WAIT_SECONDS = 20.0
AGENT_TONE = 1000
SKIP_STEP = 2.0  # under a lease's 3 s renewal interval
SKIP_PAUSE = 0.2  # real time between steps for lease renewals to land


@dataclass(frozen=True)
class Latency:
    """Real model timing, sized to cross the framework timers a scenario needs and no more."""

    frontend_first_token: float = 0.4
    router_first_token: float = 0.3
    backend_first_token: float = 0.3
    seconds_per_token: float = 0.02

    def first_token(self, role: str) -> float:
        return {
            "frontend": self.frontend_first_token,
            "router": self.router_first_token,
            "backend": self.backend_first_token,
        }[role]


class PolicyFailure(AssertionError):
    """A scripted model could not act on what the framework showed it."""


@dataclass
class Step:
    kind: str
    value: object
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
        await self._give(
            Step("delegate", {"backend": backend.name, "request": request}),
            f"{self} delegated {request!r} to {backend.name}",
        )

    async def propose(self, action: str) -> None:
        """The tool hands its backend's model `action`, which the backend's protected tool runs only
        once the person approved its read-back."""
        await self._give(Step("propose", action), f"{self} proposed {action!r}")

    async def finish(self, result: str) -> None:
        await self._give(Step("result", result), f"{self} returned {result!r}")

    async def fail(self, reason: str) -> None:
        """A business step fails: the tool returns `Failed` and the backend's task fails."""
        await self._give(Step("fail", reason), f"{self} failed {reason!r}")

    async def cancelled(self) -> None:
        """Returns once its backend tool saw its run cancelled."""
        await self.director.bounded(self._cancelled.wait(), f"{self}'s tool was never cancelled")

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
            await self.director.bounded(every_one(), f"{self} received")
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

        await self.director.bounded(polled(), f"{self} was never {state} on its backend")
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

        await self.director.bounded(polled(), f"no message waited for {self}")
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
        self._steps.put_nowait(step)
        await self.director.bounded(asyncio.shield(step.done), what)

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
        inbox: str,
        calls: tuple[Backend, ...],
        finishes_when_cancelled: bool,
        worker: str | None,
    ) -> None:
        self.director, self.name, self.inbox, self.calls = director, name, inbox, calls
        self.finishes_when_cancelled = finishes_when_cancelled
        self.worker = worker
        self.storage: Callable[[], Storage] | None = None  # opens its process's store, once started
        # a backend in another agent's process keeps its tasks in a partition of its own
        self.partition = DEFAULT_PARTITION_KEY if worker is None else name
        self.tasks: dict[str, Task] = {}
        self._new: asyncio.Queue[Task] = asyncio.Queue()

    async def task(self) -> Task:
        """The next task this backend received, in arrival order."""
        return await self.director.bounded(self._new.get(), f"{self.name} never received a task")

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
    asks_about: Task | None = None  # answered with what the request shows of the task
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


class Timeline:
    """Every actor's events on the test process's clock."""

    def __init__(self) -> None:
        self.start = time.monotonic()
        self.entries: list[tuple[float, str, str]] = []

    def add(self, actor: str, text: str) -> None:
        self.entries.append((time.monotonic() - self.start, actor, text))

    def render(self) -> str:
        width = max((len(actor) for _, actor, _ in self.entries), default=0)
        return "\n".join(f"{at:7.2f}  {actor:<{width}}  {text}" for at, actor, text in self.entries)


Policy = Callable[["Director", str, str, ChatContext, list[str]], list[Any]]


class Director:
    """Answers every model request and tool step of a delegation; a scripted model that cannot act
    on its request fails the test with the reason."""

    def __init__(self, policy: Policy, latency: Latency) -> None:
        self.policy, self.latency = policy, latency
        self.url = ""
        self.timeline = Timeline()
        self.backends: dict[str, Backend] = {}
        # the person's words, each time they said them
        self.utterances: dict[str, list[Utterance]] = {}
        self.phrases: dict[int, str] = {}
        # an agent's next model or router replies, by agent and whether it is the router
        self.overrides: dict[tuple[str, bool], list[Any]] = {}
        # a nested backend and the request a task's tool handed it, until that backend receives it
        self.delegated: dict[tuple[str, str], Task] = {}
        self.failure: str | None = None
        self._failed = asyncio.Event()
        # host time skipped in every app process, and each process's last applied skip
        self.skipped = 0.0
        self.clocks: dict[int, tuple[str, float]] = {}
        self.paused: set[str] = set()  # agents whose processes are frozen
        self._clock_moved = asyncio.Condition()

    def fail(self, reason: str) -> None:
        self.timeline.add("director", "FAILED: " + reason)
        if self.failure is None:
            self.failure = reason
            self._failed.set()

    async def bounded(self, work: Awaitable[T], what: str, timeout: float = WAIT_SECONDS) -> T:
        """`work`'s result, unless a scripted model failed first or `timeout` passed."""
        waiting = asyncio.ensure_future(work)
        failed = asyncio.ensure_future(self._failed.wait())
        try:
            done, _ = await asyncio.wait(
                (waiting, failed), timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            failed.cancel()
        if waiting in done:
            try:
                return waiting.result()
            except TimeoutError:
                raise AssertionError(what) from None
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        if self.failure is not None:
            raise PolicyFailure(f"{what}: {self.failure}")
        raise AssertionError(f"{what} within {timeout} s")

    def say(self, utterance: Utterance, *, typed: bool = False) -> Utterance:
        """Record what the person means by their words; spoken words get a tone of their own,
        which the person's microphone and the frontend's recognizer share."""
        self.utterances.setdefault(utterance.text, []).append(utterance)
        if not typed and utterance.text not in self.phrases.values():
            used = set(self.phrases)
            pitch = next(p for p in range(300, 4000, 200) if p not in used and p != AGENT_TONE)
            self.phrases[pitch] = utterance.text
        for task in utterance.answers + utterance.changes:
            for reached in task.lineage:
                reached.expected += 1
        for task in utterance.cancels:
            task.cancel_requested = True
        self.timeline.add("person", f"{'types' if typed else 'says'} {utterance}")
        return utterance

    def meant(self, text: str, occurrence: int) -> Utterance:
        """What the person meant the `occurrence`th time (from 1) they said `text`."""
        said = self.utterances.get(text, [])
        if not said:
            raise PolicyFailure(f"the person never said {text!r}")
        if occurrence > len(said):
            raise PolicyFailure(f"the person said {text!r} {len(said)} times, not {occurrence}")
        return said[occurrence - 1]

    async def _model(self, request: web.Request) -> web.Response:
        body = await request.json()
        received = time.monotonic()
        agent, role = body["agent"], body["role"]
        actor = f"{agent} {'router' if role == 'router' else 'model'}"
        chat_ctx = ChatContext.from_dict(body["chat_ctx"])
        self.timeline.add(actor, "asked: " + _summary(chat_ctx))
        if role == "frontend":
            said = [
                item.text_content or ""
                for item in chat_ctx.items
                if isinstance(item, ChatMessage) and item.role == "user"
            ]
            if said and len(self.utterances.get(said[-1], [])) >= said.count(said[-1]):
                self.utterances[said[-1]][said.count(said[-1]) - 1].taken.set()
        try:
            # a provider format groups an assistant message by its id before the first "/"
            groups = [
                item.id.split("/")[0]
                for item in chat_ctx.items
                if isinstance(item, ChatMessage) and item.role == "assistant"
            ]
            shared = sorted({group for group in groups if groups.count(group) > 1})
            if shared:
                raise PolicyFailure(
                    f"a real model would refuse this request: two assistant messages share "
                    f"the tool-call group {shared[0]!r}"
                )
            overridden = self.overrides.get((agent, role == "router"))
            parts = overridden.pop(0) if overridden else None
            if parts is None:
                parts = self.policy(self, agent, role, chat_ctx, body["tools"])
        except PolicyFailure as failure:
            self.fail(f"{actor}: {failure}")
            return web.json_response({"error": str(failure)})
        self.timeline.add(actor, "replies " + json.dumps(parts))
        await asyncio.sleep(max(0.0, received + self.latency.first_token(role) - time.monotonic()))
        return web.json_response(
            {"parts": parts, "seconds_per_token": self.latency.seconds_per_token}
        )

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
        step = await task.next_step()
        self.timeline.add(f"{backend.name} tool", f"{task} {step.kind} {step.value!r}")
        return web.json_response({step.kind: step.value})

    async def skip(self, seconds: float) -> None:
        """Move every app process's host clock forward `seconds`, in steps shorter than a
        lease's renewal interval, so only a paused holder loses its lease."""
        steps = math.ceil(seconds / SKIP_STEP)
        spread = 0.0
        for _ in range(steps):
            started = time.monotonic()
            async with self._clock_moved:
                self.skipped += seconds / steps
                self._clock_moved.notify_all()
                live = {pid for pid, (agent, _) in self.clocks.items() if agent not in self.paused}

            async def applied(live: set[int] = live) -> None:
                async with self._clock_moved:
                    await self._clock_moved.wait_for(
                        lambda: all(
                            pid not in self.clocks or self.clocks[pid][1] >= self.skipped
                            for pid in live
                        )
                    )

            await self.bounded(applied(), "an app process never skipped its clock")
            spread = max(spread, time.monotonic() - started)
            await asyncio.sleep(SKIP_PAUSE)
        self.timeline.add(
            "delegation",
            f"skipped {seconds} s in {steps} steps; each step reached every process within "
            f"{spread * 1000:.0f} ms",
        )

    async def _clock(self, request: web.Request) -> web.Response:
        """A process's long poll, answered once more than the `at` seconds it applied were
        skipped."""
        pid, agent, at = (
            int(request.query["pid"]),
            request.query["agent"],
            float(request.query["at"]),
        )
        async with self._clock_moved:
            self.clocks[pid] = (agent, at)
            self._clock_moved.notify_all()
            try:
                await self._clock_moved.wait_for(lambda: self.skipped > at)
            except asyncio.CancelledError:
                # the process ended
                self.clocks.pop(pid, None)
                self._clock_moved.notify_all()
                raise
        return web.json_response({})

    async def _skipped(self, request: web.Request) -> web.Response:
        return web.json_response({"skipped": self.skipped})

    async def _phrase(self, request: web.Request) -> web.Response:
        text = self.phrases.get(int(request.match_info["pitch"]))
        if text is not None:
            self.timeline.add("frontend stt", f"hears the tone of {text!r}")
        return web.json_response({"text": text})


def _summary(chat_ctx: ChatContext) -> str:
    """The request's last item, which is what a reply answers."""
    if not chat_ctx.items:
        return "(empty)"
    item = chat_ctx.items[-1]
    if item.type == "message":
        return f"{item.role}: {(item.text_content or '')[:160]!r}"
    if item.type == "function_call_output":
        return f"output of {item.call_id}: {item.output[:160]!r}"
    if item.type == "function_call":
        return f"call {item.name} {item.arguments}"
    return item.type


@asynccontextmanager
async def directing(policy: Policy, latency: Latency) -> AsyncIterator[Director]:
    director = Director(policy, latency)
    app = web.Application()
    app.router.add_post("/model", director._model)
    app.router.add_post("/received", director._received)
    app.router.add_post("/step", director._step)
    app.router.add_post("/asked", director._asked)
    app.router.add_post("/acted", director._acted)
    app.router.add_post("/cancelled", director._cancelled)
    app.router.add_get("/phrase/{pitch}", director._phrase)
    app.router.add_get("/clock", director._clock)
    app.router.add_get("/clock/skipped", director._skipped)
    # a tool's step request ends with its process
    runner = web.AppRunner(app, shutdown_timeout=CLOSE_SECONDS, handler_cancellation=True)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        host, port = runner.addresses[0]
        director.url = f"http://{host}:{port}"
        yield director
    finally:
        await finish_cleanup(runner.cleanup())
