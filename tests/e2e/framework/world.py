"""A delegation world: a front desk and its desks, each a real agent process, the director that
answers their models and desk tools, and the person on a call. The test says the topology,
what the person says and what each desk does; it asserts what the person hears and what each
desk received."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

from livekit.agents.storage import SQLiteStorage

from .app import E2E, RunningApp
from .director import Desk, Director, Task, Utterance
from .voice import Hearing, VoiceClient

FRONT = "front"
WORLD_APP = "tests.e2e.apps.world"


class Call:
    """The person on a call with the front desk."""

    def __init__(self, director: Director, client: VoiceClient) -> None:
        self.director, self.client = director, client

    async def say(
        self,
        text: str,
        *,
        starts: Desk | None = None,
        answers: Task | None = None,
        reply: str | None = None,
    ) -> None:
        """Speak `text`; `starts`, `answers` or `reply` is what the person means by it, which
        the front desk's model acts on."""
        self.director.say(Utterance(text, starts=starts, answers=answers, reply=reply))
        await self.client.say(text)

    async def hear(self) -> str:
        """The next utterance, once the person received all of its audio."""
        speech = await self.director.bounded(self.client.hear(), "the person heard nothing")
        assert speech.audio_seconds > 0, f"{speech.text!r} reached no audio"
        self.director.timeline.add("person", f"hears {speech.text!r}")
        return speech.text

    async def hearing(self) -> Speech:
        """The next utterance while it plays."""
        hearing = await self.director.bounded(self.client.hearing(), "the person heard nothing")
        return Speech(self.director, hearing)


class Speech:
    """An utterance the person is hearing."""

    def __init__(self, director: Director, hearing: Hearing) -> None:
        self.director, self.hearing = director, hearing

    async def heard(self, words: str) -> None:
        """Returns once the person heard `words`: the moment to cut in."""
        await self.director.bounded(self.hearing.heard(words), f"the person never heard {words!r}")
        self.director.timeline.add("person", f"has heard {self.hearing.text!r}")


class World:
    def __init__(self, e2e: E2E, director: Director) -> None:
        self.e2e, self.director = e2e, director
        self.apps: dict[str, RunningApp] = {}

    def desk(self, name: str, *, inbox: str = "queue", calls: Sequence[Desk] = ()) -> Desk:
        """A desk in its own process; `calls` are the desks it can delegate to."""
        if name in self.director.desks or name == FRONT:
            raise ValueError(f"the world already has {name!r}")
        desk = Desk(self.director, name, inbox, tuple(calls))
        self.director.desks[name] = desk
        return desk

    def override(self, agent: str, *parts: object) -> None:
        """`agent`'s next model reply is `parts` instead of the policy's."""
        self.director.overrides.setdefault(agent, []).append(list(parts))

    @asynccontextmanager
    async def call(self) -> AsyncIterator[Call]:
        front = self.apps.get(FRONT) or await self._start()
        storage = SQLiteStorage(directory=Path(front.env["LIVEKIT_AGENT_THREADS_DIR"]) / "default")
        try:
            thread_id = (await storage.threads.create_thread(scope="e2e")).thread_id
        finally:
            await storage.aclose()
        async with self.e2e.voice_client(
            front, phrases=self.director.phrases, thread_id=thread_id
        ) as client:
            self.director.timeline.add("person", "is on the call")
            yield Call(self.director, client)

    async def _start(self) -> RunningApp:
        """Every desk, callees first, then the front desk with the desks nobody else calls."""
        started: dict[str, RunningApp] = {}
        waiting = list(self.director.desks.values())
        while waiting:
            ready = [d for d in waiting if all(c.name in started for c in d.calls)]
            apps = await asyncio.gather(
                *(self._app(d.name, "desk", d.inbox, d.calls, started) for d in ready)
            )
            started.update((d.name, app) for d, app in zip(ready, apps, strict=True))
            waiting = [d for d in waiting if d not in ready]
        called = {c.name for d in self.director.desks.values() for c in d.calls}
        top = tuple(d for d in self.director.desks.values() if d.name not in called)
        front = await self._app(FRONT, "front", "queue", top, started)
        self.director.timeline.add("world", "started")
        return front

    async def _app(
        self,
        name: str,
        role: str,
        inbox: str,
        calls: Sequence[Desk],
        started: dict[str, RunningApp],
    ) -> RunningApp:
        world = {
            "name": name,
            "role": role,
            "inbox": inbox,
            "calls": {desk.name: started[desk.name].endpoint(desk.name) for desk in calls},
            "director": self.director.url,
        }
        # the front desk's text door registers over WebTransport, self-signed on the local SFU
        env = {"E2E_WORLD": json.dumps(world), "LIVEKIT_WORKER_INSECURE": "1"}
        app = await self.e2e.start_app(WORLD_APP, env=env, voice=role == "front")
        self.apps[name] = app
        self.director.timeline.add(name, f"started, logs in {app.directory}")
        return app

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
