"""The app side of the test's script service: a scripted model, the person's tones and the host
clock, for an app the e2e harness starts with the service's URL in `E2E_SCRIPT`."""

import asyncio
import json
import os
import urllib.request
from collections.abc import Callable
from typing import Any

import aiohttp

from livekit.agents import _core, llm
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions

SCRIPT = os.environ.get("E2E_SCRIPT", "")


def follow_clock(agent: str) -> None:
    """Apply each host-time skip the script service makes to this process, the worker or a job; a
    process that was paused catches up in one skip, as one long pause."""
    applied = 0.0
    while True:
        query = f"pid={os.getpid()}&agent={agent}&at={applied}"
        with urllib.request.urlopen(f"{SCRIPT}/clock?{query}"):
            pass
        with urllib.request.urlopen(f"{SCRIPT}/clock/skipped") as response:
            skipped = json.load(response)["skipped"]
        _core.skip_host_time(skipped - applied)
        applied = skipped


async def ask(path: str, body: dict[str, Any]) -> Any:
    async with aiohttp.ClientSession() as http:
        async with http.post(SCRIPT + path, json=body, timeout=aiohttp.ClientTimeout()) as r:
            r.raise_for_status()
            return await r.json()


class ScriptedLLM(llm.LLM):
    """`agent`'s model, which the script service answers; its reply starts after the first-token
    latency and streams a word at a time."""

    def __init__(self, agent: str, role: str) -> None:
        super().__init__()
        self.agent, self.role = agent, role

    @property
    def model(self) -> str:
        return f"scripted:{self.agent}:{self.role}"

    def scripted(
        self, chat_ctx: llm.ChatContext, tools: list[str]
    ) -> tuple[llm.ChatContext, list[str], Callable[[dict[str, Any]], dict[str, Any]]]:
        """What the script service is shown of a request, and how a call it replies becomes this
        model's tool call; an app adapts both to its own tools."""
        return chat_ctx, tools, lambda call: call

    def chat(
        self,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        tool_choice: object = None,
        **kwargs: object,
    ) -> llm.LLMStream:
        stream = _ScriptedStream(
            self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options
        )
        stream.tool_choice = tool_choice if isinstance(tool_choice, str) else None
        return stream


class _ScriptedStream(llm.LLMStream):
    tool_choice: str | None = None

    async def _run(self) -> None:
        assert isinstance(self._llm, ScriptedLLM)
        tools = [
            str(getattr(tool, "name", None) or getattr(getattr(tool, "info", None), "name", None))
            for tool in self._tools
        ]
        chat_ctx, tools, called = self._llm.scripted(self._chat_ctx, tools)
        reply = await ask(
            "/model",
            {
                "agent": self._llm.agent,
                "role": self._llm.role,
                "tools": tools,
                "tool_choice": self.tool_choice,
                "chat_ctx": chat_ctx.to_dict(),
            },
        )
        if "error" in reply:
            raise RuntimeError(reply["error"])
        for part in reply["parts"]:
            if isinstance(part, dict):
                part = called(part)
                call = llm.FunctionToolCall(
                    name=part["call"],
                    arguments=json.dumps(part["arguments"]),
                    call_id=f"call_{os.urandom(4).hex()}",
                )
                self.send(
                    llm.ChatChunk(
                        id="reply", delta=llm.ChoiceDelta(role="assistant", tool_calls=[call])
                    )
                )
                continue
            for index, word in enumerate(part.split(" ")):
                if index:
                    await asyncio.sleep(reply["seconds_per_token"])
                text = word if index == 0 else " " + word
                self.send(
                    llm.ChatChunk(id="reply", delta=llm.ChoiceDelta(role="assistant", content=text))
                )


class ScriptedPhrases(dict[int, str]):
    """The person's tones, learned from the script service the first time each is heard."""

    def __contains__(self, pitch: object) -> bool:
        if not super().__contains__(pitch):
            with urllib.request.urlopen(f"{SCRIPT}/phrase/{pitch}") as response:
                text = json.load(response)["text"]
            if text is None:
                return False
            self[pitch] = text  # type: ignore[index]
        return True
