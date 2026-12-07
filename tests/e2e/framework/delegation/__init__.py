"""A delegation: a front desk and its desks, each a real agent process, the director that
answers their models and desk tools, and the person on a call. The test says the topology,
what the person says and what each desk does; it asserts what the person hears and what each
desk received."""

from __future__ import annotations

import asyncio
import functools
import json
import os
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TypedDict, Unpack

import pytest
from a2a.types.a2a_pb2 import TaskState

from livekit.agents._generated.public_a2a import AgentClient, Reply
from livekit.agents.a2a import AgentThreadGrant, Credentials
from livekit.agents.storage import AgentDBStorage, SQLiteStorage, Storage, ThreadNotFound

from ...resources import REQUEST_SECONDS, finish_cleanup
from ...sfu import KEY, SECRET
from ..app import E2E, RunningApp
from ..voice import Hearing, VoiceClient
from .director import WAIT_SECONDS, Desk, Director, PolicyFailure, Task, Utterance
from .policy import ACKNOWLEDGEMENT

FRONT = "front"
DELEGATION_APP = "tests.e2e.apps.delegation_agent"
SCOPE = "e2e"  # the scope of every conversation the person has with the front desk
SUBMITTED, WORKING = TaskState.TASK_STATE_SUBMITTED, TaskState.TASK_STATE_WORKING
SPEECH_SECONDS = 0.8  # how long the person's tone for any words plays


class Meaning(TypedDict, total=False):
    """What the person means by their words; see `Utterance`."""

    starts: Desk | Sequence[Desk]
    answers: Task | Sequence[Task]
    approves: Task | Sequence[Task]
    changes: Task | Sequence[Task]
    cancels: Task | Sequence[Task]
    reply: str
    unclear: bool


def _utterance(text: str, meaning: Meaning) -> Utterance:
    def tasks(given: Task | Sequence[Task]) -> tuple[Task, ...]:
        return (given,) if isinstance(given, Task) else tuple(given)

    starts = meaning.get("starts", ())
    approves = tasks(meaning.get("approves", ()))
    return Utterance(
        text,
        starts=(starts,) if isinstance(starts, Desk) else tuple(starts),
        # a yes to a task's read-back answers its question
        answers=tasks(meaning.get("answers", ())) + approves,
        approves=approves,
        changes=tasks(meaning.get("changes", ())),
        cancels=tasks(meaning.get("cancels", ())),
        reply=meaning.get("reply"),
        unclear=meaning.get("unclear", False),
    )


def _named(agent: Desk | str) -> str:
    return agent if isinstance(agent, str) else agent.name


class Call:
    """The person on a call with the front desk. Hearing passes over the front desk's
    acknowledgement of new work, whole or cut off, when it is said alone; the timeline still
    records it."""

    def __init__(self, director: Director, client: VoiceClient) -> None:
        self.director, self.client = director, client
        self.spoke: list[tuple[float, float]] = []  # when each of the person's tones played

    async def say(self, text: str, **meaning: Unpack[Meaning]) -> None:
        """Speak `text` and return once the front desk took it as the person's latest words;
        `meaning` is what the person means by it, which the front desk's model acts on."""
        utterance = self.director.say(_utterance(text, meaning))
        started = time.monotonic()
        self.spoke.append((started, started + SPEECH_SECONDS))
        await self.client.say(text)
        await self.client.source.wait_for_playout()
        await self.director.bounded(utterance.taken.wait(), f"the front desk never took {text!r}")

    @asynccontextmanager
    async def speaking(self, text: str, **meaning: Unpack[Meaning]) -> AsyncIterator[None]:
        """The block runs while the person says `text`, from a quarter into their words, when
        the front desk is hearing them."""
        saying = asyncio.ensure_future(self.say(text, **meaning))
        try:
            await asyncio.sleep(SPEECH_SECONDS / 4)
            yield
        finally:
            await saying

    async def hear(self) -> str:
        """The next utterance, once the person received all of its audio."""
        while True:
            speech = await self.director.bounded(self.client.hear(), "the person heard nothing")
            assert speech.audio_seconds > 0, f"{speech.text!r} reached no audio"
            if not speech.text.strip() or not ACKNOWLEDGEMENT.startswith(speech.text.strip()):
                self.director.timeline.add("person", f"hears {speech.text!r}")
                return speech.text
            self.director.timeline.add("person", f"hears {speech.text!r} (passed over)")

    async def hearing(self, *, within: float = WAIT_SECONDS) -> Speech:
        """The next utterance while it plays; it must start within `within` seconds."""
        deadline = time.monotonic() + within
        while True:
            hearing = await self.director.bounded(
                self.client.hearing(),
                f"the person heard nothing start within {within} s",
                timeout=max(0.0, deadline - time.monotonic()),
            )
            if not await hearing.is_part_of(ACKNOWLEDGEMENT):
                self.director.timeline.add("person", f"starts hearing {hearing.text!r}")
                return Speech(self.director, hearing)
            self.director.timeline.add("person", f"hears {hearing.text!r} (passed over)")

    async def acknowledgement(self) -> Speech:
        """The front desk's acknowledgement, as it starts playing."""
        hearing = await self.director.bounded(
            self.client.hearing(), "the person heard no acknowledgement"
        )
        await self.director.bounded(hearing.heard(ACKNOWLEDGEMENT.split()[0]), "an utterance")
        assert ACKNOWLEDGEMENT.startswith(hearing.text.strip()), (
            f"the person heard {hearing.text!r}, not the acknowledgement"
        )
        self.director.timeline.add("person", f"starts hearing {hearing.text!r}")
        return Speech(self.director, hearing)

    async def hears_nothing(self, seconds: float) -> None:
        """Nothing starts playing for `seconds`: the window a negative assertion needs."""
        try:
            hearing = await self.director.bounded(self.client.hearing(), "", timeout=seconds)
        except PolicyFailure:
            raise
        except AssertionError:
            self.director.timeline.add("person", f"heard nothing for {seconds} s")
            return
        await hearing.is_part_of(ACKNOWLEDGEMENT)
        raise AssertionError(f"the person heard {hearing.text!r} within {seconds} s")

    def talked_over(self) -> list[float]:
        """When the person heard the front desk while one of their own tones played."""
        return [
            at for at in self.client.heard.tone_at for start, end in self.spoke if start < at < end
        ]


class Speech:
    """An utterance the person is hearing."""

    def __init__(self, director: Director, hearing: Hearing) -> None:
        self.director, self.hearing = director, hearing

    async def heard(self, words: str) -> None:
        """Returns once the person heard `words`: the moment to cut in."""
        await self.director.bounded(self.hearing.heard(words), f"the person never heard {words!r}")
        self.director.timeline.add("person", f"has heard {self.hearing.text!r}")


class Chat:
    """The person writing to the front desk's text door on a thread. Each message is its own
    request; the person reads every text its streamed reply carries (a progress note, a
    question, a result or a failure), across replies in the order the texts arrive."""

    def __init__(self, director: Director, client: AgentClient, thread: str) -> None:
        self.director, self.client, self.thread = director, client, thread
        self._texts: asyncio.Queue[str | AssertionError] = asyncio.Queue()
        self._replies: list[asyncio.Task[None]] = []

    async def send(self, text: str, **meaning: Unpack[Meaning]) -> None:
        """Send `text` and return once the front desk admitted it, without waiting for its
        turn; `meaning` is what the person means by it, which the front desk's model acts on."""
        self.director.say(_utterance(text, meaning), typed=True)
        reply = await self.director.bounded(
            self.client.send(text, thread_id=self.thread), f"the front desk never admitted {text!r}"
        )
        number = len(self._replies) + 1
        self.director.timeline.add("person", f"sent {text!r} as reply {number} ({reply.task_id})")
        self._replies.append(asyncio.ensure_future(self._follow(reply, number)))

    async def _follow(self, reply: Reply, number: int) -> None:
        try:
            async for update in reply:
                state = TaskState.Name(update.state).removeprefix("TASK_STATE_").lower()
                readable = update.progress or update.state not in (SUBMITTED, WORKING)
                if update.text and readable:
                    self.director.timeline.add(
                        "person", f"reads {update.text!r} ({state}, {number})"
                    )
                    self._texts.put_nowait(update.text)
                else:
                    self.director.timeline.add("person", f"reply {number} is {state}")
        except Exception as error:
            self.director.timeline.add("person", f"reply {number} broke: {error}")
            self._texts.put_nowait(AssertionError(f"reply {number} broke: {error}"))
        finally:
            await reply.aclose()

    async def read(self) -> str:
        """The next text the person reads."""
        text = await self.director.bounded(self._texts.get(), "the person read nothing")
        if isinstance(text, AssertionError):
            raise text
        return text

    async def aclose(self) -> None:
        for following in self._replies:
            following.cancel()
        await asyncio.gather(*self._replies, return_exceptions=True)
        await self.client.aclose()


class Delegation:
    def __init__(self, e2e: E2E, director: Director) -> None:
        self.e2e, self.director = e2e, director
        self.apps: dict[str, RunningApp] = {}
        self.front_inbox = "queue"  # the inbox of the front desk's text door, set before it starts
        # every agent runs against the configured project and its AgentDB, set before it starts
        self.project = False
        self._project_threads: list[str] = []  # deleted at the end

    def desk(
        self,
        name: str,
        *,
        inbox: str = "queue",
        calls: Sequence[Desk] = (),
        finishes_when_cancelled: bool = False,
        worker: str | None = None,
    ) -> Desk:
        """A desk in its own process, or with `worker=FRONT` in the front desk's; `calls` are
        the desks it can delegate to. A desk that `finishes_when_cancelled` has a tool that keeps
        taking its steps through a cancel, as a business step that cannot stop."""
        if name in self.director.desks or name == FRONT:
            raise ValueError(f"the delegation already has {name!r}")
        if worker not in (None, FRONT):
            raise ValueError(f"a desk lives in its own process or in {FRONT}'s, not in {worker}'s")
        if (worker is not None and calls) or any(desk.worker is not None for desk in calls):
            raise ValueError(f"a desk in {FRONT}'s process neither calls nor is called by a desk")
        desk = Desk(self.director, name, inbox, tuple(calls), finishes_when_cancelled, worker)
        self.director.desks[name] = desk
        return desk

    def override(self, agent: str, *parts: object, router: bool = False) -> None:
        """`agent`'s next model reply, or with `router` its router's, is `parts` instead of the
        policy's: a model that misbehaves for one turn."""
        self.director.overrides.setdefault((agent, router), []).append(list(parts))

    async def skip(self, seconds: float) -> None:
        """Move the host clock of every agent process forward, for a framework timer of several
        seconds; leases and their expiry follow, since storage reads the same clock."""
        await self.director.skip(seconds)

    async def kill(self, agent: Desk | str) -> None:
        """Crash `agent`'s process: no cleanup runs."""
        await self._process(agent).kill()
        self.director.timeline.add(_named(agent), "killed")

    async def restart(self, agent: Desk | str) -> None:
        """Start `agent` again with its data, where its callers reach it; a running one stops
        first."""
        await self._process(agent).restart()
        self.director.timeline.add(_named(agent), "restarted")

    def shut_down(self, agent: Desk | str) -> None:
        """Begin a clean shutdown of `agent`, as a deployment's stop does."""
        self._process(agent).shut_down()
        self.director.timeline.add(_named(agent), "shutting down")

    async def exited(self, agent: Desk | str) -> None:
        """Returns once `agent`'s process ended by itself."""
        try:
            await self._process(agent).exited(WAIT_SECONDS)
        except TimeoutError:
            raise AssertionError(f"{_named(agent)} never exited") from None
        self.director.timeline.add(_named(agent), "exited")

    def pause(self, agent: Desk | str) -> None:
        """Freeze `agent`'s processes, as a hung host: its connections stay open, unanswered,
        and its clock stops until it resumes."""
        self._process(agent).pause()
        self.director.paused.add(_named(agent))
        self.director.timeline.add(_named(agent), "paused")

    def resume(self, agent: Desk | str) -> None:
        self._process(agent).resume()
        self.director.paused.discard(_named(agent))
        self.director.timeline.add(_named(agent), "resumed")

    def _process(self, agent: Desk | str) -> RunningApp:
        """`agent`'s own process; a desk in another agent's process has none to kill, restart,
        pause or shut down."""
        desk = self.director.desks.get(_named(agent))
        if desk is not None and desk.worker is not None:
            raise ValueError(
                f"{desk.name} lives in {desk.worker}'s process: kill, restart, pause and shut "
                "down need a desk in its own process"
            )
        return self.apps[_named(agent)]

    async def thread(self) -> str:
        """A new conversation in the front desk's store, for a call and a chat to share."""
        front = self.apps.get(FRONT) or await self._start()
        storage = self._storage(front)
        try:
            thread = (await storage.threads.create_thread(scope=SCOPE)).thread_id
        finally:
            await storage.aclose()
        if self.project:
            self._project_threads.append(thread)
        return thread

    def _storage(self, app: RunningApp) -> Storage:
        """A client of `app`'s thread store: the project's AgentDB, or its SQLite directory."""
        if self.project:
            return AgentDBStorage()
        return SQLiteStorage(directory=Path(app.env["LIVEKIT_AGENT_THREADS_DIR"]) / "default")

    @asynccontextmanager
    async def call(self, *, thread: str | None = None) -> AsyncIterator[Call]:
        """The person calls the front desk, on `thread` or a new conversation."""
        thread = thread or await self.thread()
        async with self.e2e.voice_client(
            self.apps[FRONT], phrases=self.director.phrases, thread_id=thread
        ) as client:
            self.director.timeline.add("person", "is on the call")
            yield Call(self.director, client)
        self.director.timeline.add("person", "hung up")

    @asynccontextmanager
    async def chat(self, *, thread: str | None = None) -> AsyncIterator[Chat]:
        """The person writes to the front desk's text door, on `thread` or a new conversation."""
        thread = thread or await self.thread()
        token = Credentials(KEY, SECRET).thread_grant_token(
            AgentThreadGrant(scope=SCOPE, create=True, write=True, read=True)
        )
        chat = Chat(
            self.director, AgentClient(self.apps[FRONT].endpoint(FRONT), token=token), thread
        )
        try:
            yield chat
        finally:
            await finish_cleanup(chat.aclose())

    async def _start(self) -> RunningApp:
        """Every desk in its own process, callees first, then the front desk with the desks
        nobody else calls; the project mode skips without the project's variables."""
        if self.project:
            names = ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
            if missing := [name for name in names if not os.environ.get(name)]:
                pytest.skip(f"the project mode needs {', '.join(missing)}")
        started: dict[str, RunningApp] = {}
        waiting = [desk for desk in self.director.desks.values() if desk.worker is None]
        while waiting:
            ready = [d for d in waiting if all(c.name in started for c in d.calls)]
            apps = await asyncio.gather(
                *(self._app(d, "desk", d.inbox, d.calls, started) for d in ready)
            )
            started.update((d.name, app) for d, app in zip(ready, apps, strict=True))
            waiting = [d for d in waiting if d not in ready]
        called = {c.name for d in self.director.desks.values() for c in d.calls}
        top = tuple(d for d in self.director.desks.values() if d.name not in called)
        front = await self._app(None, "front", self.front_inbox, top, started)
        self.director.timeline.add("delegation", "started")
        return front

    async def _app(
        self,
        desk: Desk | None,
        role: str,
        inbox: str,
        calls: Sequence[Desk],
        started: dict[str, RunningApp],
    ) -> RunningApp:
        name = desk.name if desk is not None else FRONT
        hosted = [called for called in calls if called.worker is not None]
        delegation = {
            "name": name,
            "role": role,
            "inbox": inbox,
            "finishes_when_cancelled": desk is not None and desk.finishes_when_cancelled,
            "calls": {
                called.name: started[called.name].endpoint(called.name)
                for called in calls
                if called.worker is None
            },
            "hosts": [
                {
                    "name": called.name,
                    "inbox": called.inbox,
                    "finishes_when_cancelled": called.finishes_when_cancelled,
                    "calls": {},
                }
                for called in hosted
            ],
            "project": self.project,
            "director": self.director.url,
        }
        env = {"E2E_DELEGATION": json.dumps(delegation)}
        if not self.project:
            # the front desk's text door registers over WebTransport, self-signed on the local SFU
            env["LIVEKIT_WORKER_INSECURE"] = "1"
        voice = role == "front"
        try:
            app = await self.e2e.start_app(
                DELEGATION_APP, env=env, voice=voice, project=self.project
            )
        except RuntimeError as error:
            if not voice:
                raise
            # a worker that exited before it registered starts once more, before anything happened
            reason = str(error).strip().splitlines()[-1][:300]
            self.director.timeline.add(name, f"never registered, starting again: {reason}")
            app = await self.e2e.start_app(
                DELEGATION_APP, env=env, voice=voice, project=self.project
            )
        self.apps[name] = app
        for served in ([] if desk is None else [desk]) + hosted:
            served.storage = functools.partial(self._storage, app)
        self.director.timeline.add(name, f"started, logs in {app.directory}")
        return app

    async def aclose(self) -> None:
        """Delete the conversations it made in the project's AgentDB."""
        if not self._project_threads:
            return
        storage = AgentDBStorage()
        try:
            for thread in self._project_threads:
                async with asyncio.timeout(REQUEST_SECONDS):
                    try:
                        await storage.threads.delete_thread(thread)
                    except ThreadNotFound:
                        pass
        finally:
            await storage.aclose()

    def report(self) -> str:
        """The timeline, then what each agent process logged besides WebRTC."""
        sections = [self.director.timeline.render()]
        for name, app in self.apps.items():
            logged = [
                line[:400]
                for log in sorted(app.directory.glob("app-*.log"))
                for line in log.read_text(errors="replace").splitlines()
                if "libwebrtc" not in line
            ]
            sections.append(f"--- {name} logged ---\n" + "\n".join(logged[-20:]))
        return "\n\n".join(sections)
