"""A delegation: a frontend and its backends, each a real agent process, the director that
answers their models and backend tools, and the person on a call. The test says the topology,
what the person says and what each backend does; it asserts what the person hears and what each
backend received."""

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

from ..framework.app import E2E, RunningApp
from ..framework.script import WAIT_SECONDS, Request
from ..framework.voice import Hearing, VoiceClient
from ..resources import REQUEST_SECONDS, finish_cleanup
from ..sfu import KEY, SECRET
from .director import Backend, Director, PolicyFailure, Task, Utterance
from .policy import ACKNOWLEDGEMENT

FRONTEND = "frontend"
DELEGATION_APP = "tests.e2e.delegation.agent"
SCOPE = "e2e"  # the scope of every conversation the person has with the frontend
SUBMITTED, WORKING = TaskState.TASK_STATE_SUBMITTED, TaskState.TASK_STATE_WORKING
SPEECH_SECONDS = 0.8  # how long the person's tone for any words plays


class Meaning(TypedDict, total=False):
    """What the person means by their words; see `Utterance`."""

    starts: Backend | Sequence[Backend]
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
        starts=(starts,) if isinstance(starts, Backend) else tuple(starts),
        # a yes to a task's read-back answers its question
        answers=tasks(meaning.get("answers", ())) + approves,
        approves=approves,
        changes=tasks(meaning.get("changes", ())),
        cancels=tasks(meaning.get("cancels", ())),
        reply=meaning.get("reply"),
        unclear=meaning.get("unclear", False),
    )


def _named(agent: Backend | str) -> str:
    return agent if isinstance(agent, str) else agent.name


class Call:
    """The person on a call with the frontend. Hearing passes over the frontend's
    acknowledgement of new work, whole or cut off, when it is said alone; the timeline still
    records it."""

    def __init__(self, director: Director, client: VoiceClient) -> None:
        self.director, self.client = director, client
        self.spoke: list[tuple[float, float]] = []  # when each of the person's tones played

    async def say(self, text: str, **meaning: Unpack[Meaning]) -> None:
        """Speak `text` and return once the frontend took it as the person's latest words;
        `meaning` is what the person means by it, which the frontend's model acts on."""
        utterance = self.director.say(_utterance(text, meaning))
        started = time.monotonic()
        self.spoke.append((started, started + SPEECH_SECONDS))
        await self.client.say(text)
        await self.client.source.wait_for_playout()
        await self.director.bounded(utterance.taken.wait(), f"the frontend never took {text!r}")

    @asynccontextmanager
    async def speaking(self, text: str, **meaning: Unpack[Meaning]) -> AsyncIterator[None]:
        """The block runs while the person says `text`, from a quarter into their words, when
        the frontend is hearing them."""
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
        """The frontend's acknowledgement, as it starts playing."""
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
        """When the person heard the frontend while one of their own tones played."""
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
    """The person writing to the frontend's text door on a thread. Each message is its own
    request; the person reads every text its streamed reply carries (a progress note, a
    question, a result or a failure), across replies in the order the texts arrive."""

    def __init__(self, director: Director, client: AgentClient, thread: str) -> None:
        self.director, self.client, self.thread = director, client, thread
        self._texts: asyncio.Queue[str | AssertionError] = asyncio.Queue()
        self._replies: list[asyncio.Task[None]] = []

    async def send(self, text: str, **meaning: Unpack[Meaning]) -> None:
        """Send `text` and return once the frontend admitted it, without waiting for its
        turn; `meaning` is what the person means by it, which the frontend's model acts on."""
        self.director.say(_utterance(text, meaning), typed=True)
        reply = await self.director.bounded(
            self.client.send(text, thread_id=self.thread), f"the frontend never admitted {text!r}"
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
        self.frontend_inbox = "queue"  # the inbox of the frontend's text door, set before it starts
        # every agent runs on LiveKit Cloud, in the configured project, set before it starts
        self.cloud = False
        self._cloud_threads: list[str] = []  # deleted at the end

    def backend(
        self,
        name: str,
        *,
        inbox: str = "queue",
        calls: Sequence[Backend] = (),
        finishes_when_cancelled: bool = False,
        worker: str | None = None,
    ) -> Backend:
        """A backend in its own process, or with `worker=FRONTEND` in the frontend's; `calls` are
        the backends it can delegate to. A backend that `finishes_when_cancelled` has a tool that
        keeps taking its steps through a cancel, as a business step that cannot stop."""
        if name in self.director.backends or name == FRONTEND:
            raise ValueError(f"the delegation already has {name!r}")
        if worker not in (None, FRONTEND):
            raise ValueError(
                f"a backend lives in its own process or in {FRONTEND}'s, not in {worker}'s"
            )
        if (worker is not None and calls) or any(backend.worker is not None for backend in calls):
            raise ValueError(
                f"a backend in {FRONTEND}'s process neither calls nor is called by a backend"
            )
        backend = Backend(self.director, name, inbox, tuple(calls), finishes_when_cancelled, worker)
        self.director.backends[name] = backend
        return backend

    def override(
        self, agent: str, *parts: object, router: bool = False, repeat: bool = False
    ) -> None:
        """`agent`'s next model reply, or with `router` its router's, is `parts` instead of the
        policy's: a model that misbehaves for one turn; with `repeat`, every later reply until
        the test ends, which is never reported unused."""
        if repeat:
            self.director.repeated[(agent, router)] = list(parts)
        else:
            self.director.overrides.setdefault((agent, router), []).append(list(parts))

    def requests(self, agent: Backend | str) -> list[Request]:
        """Every model request `agent` made so far, oldest first, as its model was shown it; its
        router's are left out."""
        return [r for r in self.director.requests.get(_named(agent), []) if r.role != "router"]

    async def skip(self, seconds: float) -> None:
        """Move the host clock of every agent process forward, for a framework timer of several
        seconds; leases and their expiry follow, since storage reads the same clock."""
        await self.director.skip(seconds)

    async def kill(self, agent: Backend | str) -> None:
        """Crash `agent`'s process: no cleanup runs."""
        await self._process(agent).kill()
        self.director.timeline.add(_named(agent), "killed")

    async def restart(self, agent: Backend | str) -> None:
        """Start `agent` again with its data, where its callers reach it; a running one stops
        first."""
        await self._process(agent).restart()
        self.director.timeline.add(_named(agent), "restarted")

    def shut_down(self, agent: Backend | str) -> None:
        """Begin a clean shutdown of `agent`, as a deployment's stop does."""
        self._process(agent).shut_down()
        self.director.timeline.add(_named(agent), "shutting down")

    async def exited(self, agent: Backend | str) -> None:
        """Returns once `agent`'s process ended by itself."""
        try:
            await self._process(agent).exited(WAIT_SECONDS)
        except TimeoutError:
            raise AssertionError(f"{_named(agent)} never exited") from None
        self.director.timeline.add(_named(agent), "exited")

    def pause(self, agent: Backend | str) -> None:
        """Freeze `agent`'s processes, as a hung host: its connections stay open, unanswered,
        and its clock stops until it resumes."""
        self._process(agent).pause()
        self.director.paused.add(_named(agent))
        self.director.timeline.add(_named(agent), "paused")

    def resume(self, agent: Backend | str) -> None:
        self._process(agent).resume()
        self.director.paused.discard(_named(agent))
        self.director.timeline.add(_named(agent), "resumed")

    def _process(self, agent: Backend | str) -> RunningApp:
        """`agent`'s own process; a backend in another agent's process has none to kill, restart,
        pause or shut down."""
        backend = self.director.backends.get(_named(agent))
        if backend is not None and backend.worker is not None:
            raise ValueError(
                f"{backend.name} lives in {backend.worker}'s process: kill, restart, pause and "
                "shut down need a backend in its own process"
            )
        return self.apps[_named(agent)]

    async def thread(self) -> str:
        """A new conversation in the frontend's store, for a call and a chat to share."""
        frontend = self.apps.get(FRONTEND) or await self._start()
        storage = self._storage(frontend)
        try:
            thread = (await storage.threads.create_thread(scope=SCOPE)).thread_id
        finally:
            await storage.aclose()
        if self.cloud:
            self._cloud_threads.append(thread)
        return thread

    def _storage(self, app: RunningApp) -> Storage:
        """A client of `app`'s thread store: AgentDB on LiveKit Cloud, or its SQLite directory."""
        if self.cloud:
            return AgentDBStorage()
        return SQLiteStorage(directory=Path(app.env["LIVEKIT_AGENT_THREADS_DIR"]) / "default")

    @asynccontextmanager
    async def call(self, *, thread: str | None = None) -> AsyncIterator[Call]:
        """The person calls the frontend, on `thread` or a new conversation."""
        thread = thread or await self.thread()
        async with self.e2e.voice_client(
            self.apps[FRONTEND], phrases=self.director.phrases, thread_id=thread
        ) as client:
            self.director.timeline.add("person", "is on the call")
            yield Call(self.director, client)
        self.director.timeline.add("person", "hung up")

    @asynccontextmanager
    async def chat(self, *, thread: str | None = None) -> AsyncIterator[Chat]:
        """The person writes to the frontend's text door, on `thread` or a new conversation."""
        thread = thread or await self.thread()
        token = Credentials(KEY, SECRET).thread_grant_token(
            AgentThreadGrant(scope=SCOPE, create=True, write=True, read=True)
        )
        chat = Chat(
            self.director, AgentClient(self.apps[FRONTEND].endpoint(FRONTEND), token=token), thread
        )
        try:
            yield chat
        finally:
            await finish_cleanup(chat.aclose())

    async def _start(self) -> RunningApp:
        """Every backend in its own process, callees first, then the frontend with the backends
        nobody else calls; the cloud mode skips without the configured project's variables."""
        if self.cloud:
            names = ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
            if missing := [name for name in names if not os.environ.get(name)]:
                pytest.skip(f"the cloud mode needs {', '.join(missing)}")
        started: dict[str, RunningApp] = {}
        waiting = [backend for backend in self.director.backends.values() if backend.worker is None]
        while waiting:
            ready = [d for d in waiting if all(c.name in started for c in d.calls)]
            apps = await asyncio.gather(
                *(self._app(d, "backend", d.inbox, d.calls, started) for d in ready)
            )
            started.update((d.name, app) for d, app in zip(ready, apps, strict=True))
            waiting = [d for d in waiting if d not in ready]
        called = {c.name for d in self.director.backends.values() for c in d.calls}
        top = tuple(d for d in self.director.backends.values() if d.name not in called)
        frontend = await self._app(None, "frontend", self.frontend_inbox, top, started)
        self.director.timeline.add("delegation", "started")
        return frontend

    async def _app(
        self,
        backend: Backend | None,
        role: str,
        inbox: str,
        calls: Sequence[Backend],
        started: dict[str, RunningApp],
    ) -> RunningApp:
        name = backend.name if backend is not None else FRONTEND
        hosted = [called for called in calls if called.worker is not None]
        delegation = {
            "name": name,
            "role": role,
            "inbox": inbox,
            "finishes_when_cancelled": backend is not None and backend.finishes_when_cancelled,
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
            "cloud": self.cloud,
        }
        env = {"E2E_DELEGATION": json.dumps(delegation), "E2E_SCRIPT": self.director.url}
        if not self.cloud:
            # the frontend's text door registers over WebTransport, self-signed on the local SFU
            env["LIVEKIT_WORKER_INSECURE"] = "1"
        voice = role == "frontend"
        try:
            app = await self.e2e.start_app(DELEGATION_APP, env=env, voice=voice, project=self.cloud)
        except RuntimeError as error:
            if not voice:
                raise
            # a worker that exited before it registered starts once more, before anything happened
            reason = str(error).strip().splitlines()[-1][:300]
            self.director.timeline.add(name, f"never registered, starting again: {reason}")
            app = await self.e2e.start_app(DELEGATION_APP, env=env, voice=voice, project=self.cloud)
        self.apps[name] = app
        for served in ([] if backend is None else [backend]) + hosted:
            served.storage = functools.partial(self._storage, app)
        self.director.timeline.add(name, f"started, logs in {app.directory}")
        return app

    async def aclose(self) -> None:
        """Delete the conversations it made in AgentDB on LiveKit Cloud."""
        if not self._cloud_threads:
            return
        storage = AgentDBStorage()
        try:
            for thread in self._cloud_threads:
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
