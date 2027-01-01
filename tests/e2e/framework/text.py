"""A person writing to an agent's text door: each message its own request, every streamed reply
read as it arrives."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from a2a.types.a2a_pb2 import TaskState

from livekit.agents._generated.public_a2a import AgentClient, Reply

from .app import Timeline


@dataclass(frozen=True)
class Update:
    """One streamed update of a reply to the person's message: its text, its task state (such as
    `working`), whether the agent marked it progress, and the reply's number from 1."""

    text: str
    state: str
    progress: bool
    reply: int

    @property
    def readable(self) -> bool:
        """The person reads its text: a progress note, a question, a result or a failure."""
        return bool(self.text) and (self.progress or self.state not in ("submitted", "working"))


class TextClient:
    """The person writing to an agent's text door, on `thread` if given. Each message is its own
    request; the person reads every text its streamed reply carries, across replies in the order
    the texts arrive. Each wait is bounded on the test's timeline."""

    def __init__(self, client: AgentClient, thread: str | None, timeline: Timeline) -> None:
        self.client, self.thread, self.timeline = client, thread, timeline
        # every streamed update of every reply, in arrival order
        self.updates: list[Update] = []
        self._read = 0  # the updates before it were read, or are not for reading
        # a reply that broke, after how many updates
        self._broken: list[tuple[int, AssertionError]] = []
        self._arrived = asyncio.Event()
        self._replies: list[asyncio.Task[None]] = []

    async def send(self, text: str) -> None:
        """Send `text` and return once the agent admitted it, without waiting for its reply."""
        reply = await self.timeline.bounded(
            self.client.send(text, thread_id=self.thread), f"the agent never admitted {text!r}"
        )
        number = len(self._replies) + 1
        self.timeline.add("person", f"sent {text!r} as reply {number} ({reply.task_id})")
        self._replies.append(asyncio.ensure_future(self._follow(reply, number)))

    async def _follow(self, reply: Reply, number: int) -> None:
        try:
            async for streamed in reply:
                state = TaskState.Name(streamed.state).removeprefix("TASK_STATE_").lower()
                update = Update(streamed.text, state, streamed.progress, number)
                self.updates.append(update)
                if update.readable:
                    self.timeline.add("person", f"reads {update.text!r} ({state}, {number})")
                else:
                    self.timeline.add("person", f"reply {number} is {state}")
                self._arrived.set()
        except Exception as error:
            self.timeline.add("person", f"reply {number} broke: {error}")
            self._broken.append(
                (len(self.updates), AssertionError(f"reply {number} broke: {error}"))
            )
            self._arrived.set()
        finally:
            await reply.aclose()

    async def read(self) -> str:
        """The next text the person reads, taken from `updates` in order."""

        async def readable() -> str:
            while True:
                while self._read < len(self.updates):
                    if self._broken and self._broken[0][0] <= self._read:
                        raise self._broken.pop(0)[1]
                    update = self.updates[self._read]
                    self._read += 1
                    if update.readable:
                        return update.text
                if self._broken:
                    raise self._broken.pop(0)[1]
                self._arrived.clear()
                await self._arrived.wait()

        return await self.timeline.bounded(readable(), "the person read nothing")

    async def aclose(self) -> None:
        for following in self._replies:
            following.cancel()
        await asyncio.gather(*self._replies, return_exceptions=True)
        await self.client.aclose()
