"""A delegation world: a front desk and its desks, each a real agent process, the director that
answers their models and desk tools, and the person on a call. The test says the topology,
what the person says and what each desk does; it asserts what the person hears and what each
desk received."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TypedDict, Unpack

from livekit.agents.storage import SQLiteStorage

from .app import E2E, RunningApp
from .director import WAIT_SECONDS, Desk, Director, PolicyFailure, Task, Utterance
from .policy import ACKNOWLEDGEMENT
from .voice import Hearing, VoiceClient

FRONT = "front"
WORLD_APP = "tests.e2e.apps.world"
SPEECH_SECONDS = 0.8  # how long the person's tone for any words plays


class Meaning(TypedDict, total=False):
    """What the person means by their words; see `Utterance`."""

    starts: Desk | Sequence[Desk]
    answers: Task | Sequence[Task]
    changes: Task | Sequence[Task]
    cancels: Task | Sequence[Task]
    reply: str
    unclear: bool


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

        def tasks(given: Task | Sequence[Task]) -> tuple[Task, ...]:
            return (given,) if isinstance(given, Task) else tuple(given)

        starts = meaning.get("starts", ())
        utterance = self.director.say(
            Utterance(
                text,
                starts=(starts,) if isinstance(starts, Desk) else tuple(starts),
                answers=tasks(meaning.get("answers", ())),
                changes=tasks(meaning.get("changes", ())),
                cancels=tasks(meaning.get("cancels", ())),
                reply=meaning.get("reply"),
                unclear=meaning.get("unclear", False),
            )
        )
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


class World:
    def __init__(self, e2e: E2E, director: Director) -> None:
        self.e2e, self.director = e2e, director
        self.apps: dict[str, RunningApp] = {}

    def desk(
        self,
        name: str,
        *,
        inbox: str = "queue",
        calls: Sequence[Desk] = (),
        finishes_when_cancelled: bool = False,
    ) -> Desk:
        """A desk in its own process; `calls` are the desks it can delegate to. A desk that
        `finishes_when_cancelled` has a tool that keeps taking its steps through a cancel, as
        a business step that cannot stop."""
        if name in self.director.desks or name == FRONT:
            raise ValueError(f"the world already has {name!r}")
        desk = Desk(self.director, name, inbox, tuple(calls), finishes_when_cancelled)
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
                *(self._app(d, "desk", d.inbox, d.calls, started) for d in ready)
            )
            started.update((d.name, app) for d, app in zip(ready, apps, strict=True))
            waiting = [d for d in waiting if d not in ready]
        called = {c.name for d in self.director.desks.values() for c in d.calls}
        top = tuple(d for d in self.director.desks.values() if d.name not in called)
        front = await self._app(None, "front", "queue", top, started)
        self.director.timeline.add("world", "started")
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
        world = {
            "name": name,
            "role": role,
            "inbox": inbox,
            "finishes_when_cancelled": desk is not None and desk.finishes_when_cancelled,
            "calls": {desk.name: started[desk.name].endpoint(desk.name) for desk in calls},
            "director": self.director.url,
        }
        # the front desk's text door registers over WebTransport, self-signed on the local SFU
        env = {"E2E_WORLD": json.dumps(world), "LIVEKIT_WORKER_INSECURE": "1"}
        app = await self.e2e.start_app(WORLD_APP, env=env, voice=role == "front")
        self.apps[name] = app
        if desk is not None:
            desk.threads = Path(app.env["LIVEKIT_AGENT_THREADS_DIR"]) / "default"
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
