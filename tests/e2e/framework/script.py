"""The test side of the script service: an HTTP service in the test process that each app's
scripted models, tones and clock talk to (`scripted.py` is the app side). It answers a model
after its first-token latency, keeps one timeline and moves every app's host clock."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import AsyncIterator, Awaitable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, TypeVar

from aiohttp import web

from livekit.agents.llm import ChatContext, ChatMessage

from ..resources import CLOSE_SECONDS, finish_cleanup
from .media import AGENT_TONE

T = TypeVar("T")
S = TypeVar("S", bound="Script")
WAIT_SECONDS = 20.0
SKIP_STEP = 2.0  # under a lease's 10 s renewal interval
SKIP_PAUSE = 0.2  # real time between steps for lease renewals to land


class ScriptFailure(AssertionError):
    """A scripted model could not act on what the framework showed it."""


@dataclass
class Request:
    """A model request as its model was shown it: the role of the model asked, each message as
    "role: text" and each tool output as "output: text", and its tool choice ("none" forbids a
    tool call)."""

    role: str
    shown: list[str]
    tool_choice: str | None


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


class Script:
    """Answers every model request of a test's apps: with a one-turn override, else a repeated
    one, else the policy (`reply`); a scripted model that cannot act fails the test with the
    reason. A feature subclasses it for its own routes, policy and labels."""

    def __init__(self, first_token: Mapping[str, float], seconds_per_token: float) -> None:
        # each role's first-token latency, and the time between a reply's words
        self.first_token, self.seconds_per_token = first_token, seconds_per_token
        self.url = ""
        self.timeline = Timeline()
        self.phrases: dict[int, str] = {}
        # the reply the test gave to each of the person's words, which the default policy says
        self.replies: dict[str, str] = {}
        # a model's next replies, by `key`
        self.overrides: dict[tuple[str, object], list[Any]] = {}
        # a model's reply to every request after its one-turn overrides, by `key`
        self.repeated: dict[tuple[str, object], list[Any]] = {}
        # each agent's model requests, oldest first
        self.requests: dict[str, list[Request]] = {}
        self.failure: str | None = None
        self._failed = asyncio.Event()
        # host time skipped in every app process, and each process's last applied skip
        self.skipped = 0.0
        self.clocks: dict[int, tuple[str, float]] = {}
        self.paused: set[str] = set()  # agents whose processes are frozen
        self._clock_moved = asyncio.Condition()

    def fail(self, reason: str) -> None:
        self.timeline.add("script", "FAILED: " + reason)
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
            raise ScriptFailure(f"{what}: {self.failure}")
        raise AssertionError(f"{what} within {timeout} s")

    def phrase(self, text: str) -> None:
        """Give `text` a tone of its own, which the person's microphone and an app's recognizer
        share."""
        if text not in self.phrases.values():
            used = set(self.phrases)
            pitch = next(p for p in range(300, 4000, 200) if p not in used and p != AGENT_TONE)
            self.phrases[pitch] = text

    def key(self, agent: str, role: str) -> tuple[str, object]:
        """The model a request of `agent`'s for `role` asks, as overrides name it."""
        return agent, role

    def actor(self, agent: str, role: str) -> str:
        """How the timeline names `agent`'s model for `role`."""
        return f"{agent} {role}"

    def asked(self, agent: str, role: str, chat_ctx: ChatContext) -> None:
        """Sees every model request before it is answered, overridden or not."""

    def reply(self, agent: str, role: str, chat_ctx: ChatContext, tools: list[str]) -> list[Any]:
        """The policy, for a request no override answers: the reply the test gave to the
        request's latest human message."""
        said = next(
            (
                item.text_content or ""
                for item in reversed(chat_ctx.items)
                if isinstance(item, ChatMessage) and item.role == "user"
            ),
            None,
        )
        if said is None or said not in self.replies:
            raise ScriptFailure(f"the test gave no reply to {said!r}")
        return [self.replies[said]]

    def routes(self) -> list[web.RouteDef]:
        return [
            web.post("/model", self._model),
            web.get("/phrase/{pitch}", self._phrase),
            web.get("/clock", self._clock),
            web.get("/clock/skipped", self._skipped),
        ]

    async def _model(self, request: web.Request) -> web.Response:
        body = await request.json()
        received = time.monotonic()
        agent, role = body["agent"], body["role"]
        actor = self.actor(agent, role)
        chat_ctx = ChatContext.from_dict(body["chat_ctx"])
        self.timeline.add(actor, "asked: " + _summary(chat_ctx))
        shown = [
            f"{item.role}: {item.text_content}"
            if isinstance(item, ChatMessage)
            else f"output: {item.output}"
            for item in chat_ctx.items
            if isinstance(item, ChatMessage) or item.type == "function_call_output"
        ]
        self.requests.setdefault(agent, []).append(Request(role, shown, body["tool_choice"]))
        self.asked(agent, role, chat_ctx)
        try:
            # a provider format groups an assistant message by its id before the first "/"
            groups = [
                item.id.split("/")[0]
                for item in chat_ctx.items
                if isinstance(item, ChatMessage) and item.role == "assistant"
            ]
            shared = sorted({group for group in groups if groups.count(group) > 1})
            if shared:
                raise ScriptFailure(
                    f"a real model would refuse this request: two assistant messages share "
                    f"the tool-call group {shared[0]!r}"
                )
            overridden = self.overrides.get(self.key(agent, role))
            parts = overridden.pop(0) if overridden else self.repeated.get(self.key(agent, role))
            if parts is None:
                parts = self.reply(agent, role, chat_ctx, body["tools"])
        except ScriptFailure as failure:
            self.fail(f"{actor}: {failure}")
            return web.json_response({"error": str(failure)})
        self.timeline.add(actor, "replies " + json.dumps(parts))
        await asyncio.sleep(max(0.0, received + self.first_token[role] - time.monotonic()))
        return web.json_response({"parts": parts, "seconds_per_token": self.seconds_per_token})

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
            "script",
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
            self.timeline.add("stt", f"hears the tone of {text!r}")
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
async def serving(script: S) -> AsyncIterator[S]:
    """`script`, served on loopback at its `url` until the block ends."""
    app = web.Application()
    app.add_routes(script.routes())
    # a request held open, such as a clock's long poll, ends with its process
    runner = web.AppRunner(app, shutdown_timeout=CLOSE_SECONDS, handler_cancellation=True)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        host, port = runner.addresses[0]
        script.url = f"http://{host}:{port}"
        yield script
    finally:
        await finish_cleanup(runner.cleanup())
