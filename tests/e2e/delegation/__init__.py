"""A delegation: a frontend and its backends, each a real agent process, the director that
answers their models and backend tools, and the person on a call. The test says the topology,
what the person says and what each backend does; it asserts what the person hears and what each
backend received."""

from __future__ import annotations

import asyncio
import functools
import json
import os
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TypedDict, Unpack

import pytest

from livekit.agents.a2a import AgentThreadGrant, Credentials
from livekit.agents.storage import AgentDBStorage, SQLiteStorage, Storage, ThreadNotFound

from ..framework.app import E2E, WAIT_SECONDS, RunningApp
from ..framework.script import Request
from ..framework.text import TextClient
from ..framework.voice import Hearing, VoiceClient
from ..resources import REQUEST_SECONDS
from ..sfu import KEY, SECRET
from .director import Backend, Director, Inbox, Part, Task, Utterance
from .policy import ACKNOWLEDGEMENT

FRONTEND = "frontend"
DELEGATION_APP = "tests.e2e.delegation.agent"
SCOPE = "e2e"  # the scope of every conversation the person has with the frontend


class BackendConfig(TypedDict):
    """A backend's process or partition, as `agent.py` serves it."""

    name: str
    inbox: Inbox
    finishes_when_cancelled: bool
    calls: dict[str, str]  # the backends it calls, by their URL


class AgentConfig(BackendConfig):
    """An agent process of the delegation, as `agent.py` reads it from `E2E_DELEGATION`."""

    role: str
    hosts: list[BackendConfig]  # the backends it serves in its own process
    cloud: bool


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
    if not meaning:
        raise ValueError(
            f"give {text!r} a meaning (starts, answers, approves, changes, cancels, reply or "
            "unclear): the models act on what the person means"
        )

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


class Call(VoiceClient):
    """The person on a call with the frontend: their words carry a meaning, which the frontend's
    model must take, and they pass over the frontend's acknowledgement of new work, whole or cut
    off, when it is said alone."""

    director: Director  # set as the call starts

    def passes_over(self, words: str) -> bool:
        return ACKNOWLEDGEMENT.startswith(words)

    async def say(self, text: str, **meaning: Unpack[Meaning]) -> None:
        """Speak `text` and return once the frontend took it as the person's latest words;
        `meaning` is what the person means by it, which the frontend's model acts on."""
        utterance = self.director.say(_utterance(text, meaning))
        await super().say(text)
        await self._taken(utterance)

    @asynccontextmanager
    async def speaking(self, text: str, **meaning: Unpack[Meaning]) -> AsyncIterator[None]:
        """The block runs while the person says `text`, when the frontend is hearing them."""
        utterance = self.director.say(_utterance(text, meaning))
        async with super().speaking(text):
            yield
        await self._taken(utterance)

    async def acknowledgement(self) -> Hearing:
        """The frontend's acknowledgement, as it starts playing."""
        hearing = await self.timeline.bounded(self._opened(), "the person heard no acknowledgement")
        await hearing.heard(ACKNOWLEDGEMENT.split()[0])
        assert ACKNOWLEDGEMENT.startswith(hearing.text.strip()), (
            f"the person heard {hearing.text!r}, not the acknowledgement"
        )
        return hearing

    async def _taken(self, utterance: Utterance) -> None:
        await self.timeline.bounded(
            utterance.taken.wait(), f"the frontend never took {utterance.text!r}"
        )


class Chat(TextClient):
    """The person writing to the frontend's text door on a thread; their words carry a meaning,
    which the frontend's model acts on."""

    director: Director  # set as the chat starts

    async def send(self, text: str, **meaning: Unpack[Meaning]) -> None:
        """Send `text` and return once the frontend admitted it, without waiting for its
        turn; `meaning` is what the person means by it."""
        self.director.say(_utterance(text, meaning), typed=True)
        await super().send(text)


class Delegation:
    def __init__(self, e2e: E2E, director: Director) -> None:
        self.e2e, self.director = e2e, director
        self.apps: dict[str, RunningApp] = {}
        # the inbox of the frontend's text door, set before it starts
        self.frontend_inbox: Inbox = "queue"
        # every agent runs on LiveKit Cloud, in the configured project, set before it starts
        self.cloud = False
        self._cloud_threads: list[str] = []  # deleted at the end

    def backend(
        self,
        name: str,
        *,
        inbox: Inbox = "queue",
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
        self,
        agent: str,
        *parts: Part,
        shown: str | None = None,
        router: bool = False,
        repeat: bool = False,
    ) -> None:
        """`agent`'s model, or with `router` its router, replies `parts` instead of the default
        rules: to its next request, which the test fails if it never comes; with `shown`, to its
        next request that shows that text, no error if none does; with `repeat`, to every later
        request."""
        key = (agent, "router" if router else "model")
        if repeat:
            self.director.repeated[key] = list(parts)
        else:
            self.director.overrides.setdefault(key, []).append((shown, list(parts)))

    def requests(self, agent: Backend | str) -> list[Request]:
        """Every model request `agent` made so far, oldest first, as its model was shown it; its
        router's are left out."""
        return [r for r in self.director.requests.get(_named(agent), []) if r.role != "router"]

    async def told(self, agent: Backend | str, text: str) -> None:
        """Returns once a request of `agent`'s model showed `text`, such as an outcome the
        framework reports in its own words."""

        async def shown() -> None:
            while not any(text in line for r in self.requests(agent) for line in r.shown):
                await asyncio.sleep(0.1)

        await self.director.timeline.bounded(shown(), f"{_named(agent)} was never told {text!r}")
        self.director.timeline.add("test", f"{_named(agent)} was told {text!r}")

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
            self.apps[FRONTEND],
            phrases=self.director.phrases,
            thread_id=thread,
            client=Call,
        ) as call:
            assert isinstance(call, Call)
            call.director = self.director
            self.director.timeline.add("person", "is on the call")
            yield call
        self.director.timeline.add("person", "hung up")

    @asynccontextmanager
    async def chat(self, *, thread: str | None = None) -> AsyncIterator[Chat]:
        """The person writes to the frontend's text door, on `thread` or a new conversation."""
        thread = thread or await self.thread()
        token = Credentials(KEY, SECRET).thread_grant_token(
            AgentThreadGrant(scope=SCOPE, create=True, write=True, read=True)
        )
        async with self.e2e.chat_client(
            self.apps[FRONTEND],
            FRONTEND,
            token=token,
            thread_id=thread,
            client=Chat,
        ) as chat:
            assert isinstance(chat, Chat)
            chat.director = self.director
            yield chat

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
        inbox: Inbox,
        calls: Sequence[Backend],
        started: dict[str, RunningApp],
    ) -> RunningApp:
        name = backend.name if backend is not None else FRONTEND
        hosted = [called for called in calls if called.worker is not None]
        delegation: AgentConfig = {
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
