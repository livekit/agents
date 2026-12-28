"""One agent process of a delegation, built from `E2E_DELEGATION`: the frontend, with a voice
and a text entry point and the backends it hosts, or a backend, whose one tool takes its steps from
the director. Every model in it is a `DirectedLLM`: the director answers each request with real
latency."""

import asyncio
import json
import os
import threading
import urllib.request
from dataclasses import dataclass
from typing import Any

import aiohttp

from livekit.agents import (
    Agent,
    AgentServer,
    DelegationOptions,
    Failed,
    InputRequired,
    RunContext,
    SessionState,
    TextSession,
    VoiceSession,
    _core,
    llm,
    persisted,
)
from livekit.agents.a2a import A2AEndpoint, A2ASessionContext, RemoteAgent
from livekit.agents.job import JobContext
from livekit.agents.storage import DEFAULT_PARTITION_KEY, AgentDBStorage
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions

from ..framework.media import ToneSTT, ToneTTS
from .policy import HAND_OVER, PROPOSE

DELEGATION: dict[str, Any] = json.loads(os.environ["E2E_DELEGATION"])
NAME: str = DELEGATION["name"]
DIRECTOR: str = DELEGATION["director"]

# on LiveKit Cloud, threads are in its AgentDB; without, in local SQLite
server = AgentServer(storage=AgentDBStorage() if DELEGATION["cloud"] else None)


def follow_clock() -> None:
    """Apply each host-time skip the director makes to this process, the worker or a job; a
    process that was paused catches up in one skip, as one long pause."""
    applied = 0.0
    while True:
        query = f"pid={os.getpid()}&agent={NAME}&at={applied}"
        with urllib.request.urlopen(f"{DIRECTOR}/clock?{query}"):
            pass
        with urllib.request.urlopen(f"{DIRECTOR}/clock/skipped") as response:
            skipped = json.load(response)["skipped"]
        _core.skip_host_time(skipped - applied)
        applied = skipped


threading.Thread(target=follow_clock, name="e2e-clock", daemon=True).start()


async def ask(path: str, body: dict[str, Any]) -> Any:
    async with aiohttp.ClientSession() as http:
        async with http.post(DIRECTOR + path, json=body, timeout=aiohttp.ClientTimeout()) as r:
            r.raise_for_status()
            return await r.json()


class DirectedLLM(llm.LLM):
    """`agent`'s model, which the director answers; its reply starts after the first-token
    latency and streams a word at a time."""

    def __init__(self, agent: str, role: str) -> None:
        super().__init__()
        self.agent, self.role = agent, role

    @property
    def model(self) -> str:
        return f"directed:{self.agent}:{self.role}"

    def chat(
        self,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        **kwargs: object,
    ) -> llm.LLMStream:
        return _DirectedStream(
            self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options
        )


class _DirectedStream(llm.LLMStream):
    async def _run(self) -> None:
        assert isinstance(self._llm, DirectedLLM)
        tools = [
            str(getattr(tool, "name", None) or getattr(getattr(tool, "info", None), "name", None))
            for tool in self._tools
        ]
        reply = await ask(
            "/model",
            {
                "agent": self._llm.agent,
                "role": self._llm.role,
                "tools": tools,
                "chat_ctx": self._chat_ctx.to_dict(),
            },
        )
        if "error" in reply:
            raise RuntimeError(reply["error"])
        for part in reply["parts"]:
            if isinstance(part, dict):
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


class DirectedPhrases(dict[int, str]):
    """The person's tones, learned from the director the first time each is heard."""

    def __contains__(self, pitch: object) -> bool:
        if not super().__contains__(pitch):
            with urllib.request.urlopen(f"{DIRECTOR}/phrase/{pitch}") as response:
                text = json.load(response)["text"]
            if text is None:
                return False
            self[pitch] = text  # type: ignore[index]
        return True


def remote_tools(backends: dict[str, A2AEndpoint | str]) -> list[Any]:
    """A tool for each backend, reached by its endpoint in this process or by its URL."""
    return [
        RemoteAgent(target, id=name, name=name, description=f"The {name} backend.").as_tool()
        for name, target in backends.items()
    ]


@dataclass
class Backend:
    """What a backend keeps between messages, loaded and saved as an application does."""

    session: SessionState = persisted(default_factory=SessionState)


def serve_backend(
    backend: dict[str, Any], partition_key: str = DEFAULT_PARTITION_KEY
) -> A2AEndpoint:
    """Serve the backend `backend` describes on this process's server, in `partition_key`."""
    name = backend["name"]

    @server.a2a_session(
        endpoint=name,
        description=f"The {name} backend.",
        inbox=backend["inbox"],
        partition_key=partition_key,
    )
    async def handle(ctx: A2ASessionContext) -> object:
        task_id = ctx.task_id
        app = Backend()
        await ctx.store.load_context(app)
        await ask(
            "/received",
            {
                "backend": name,
                "task_id": task_id,
                "thread_id": ctx.thread.id,
                "text": ctx.message.text_content,
            },
        )
        agent = Agent(
            name=name,
            context_type=Backend,
            instructions="Hand each request to work and report what it returns.",
            llm=DirectedLLM(name, "backend"),
            tools=remote_tools(backend["calls"]),
        )

        failed: list[str] = []

        async def steps(run: RunContext) -> str | InputRequired | Failed:
            while True:
                try:
                    step = await ask("/step", {"backend": name, "task_id": task_id})
                    if "wait" in step:
                        await asyncio.sleep(step["wait"])
                    elif "update" in step:
                        await run.update(step["update"])
                    elif "say" in step:
                        await run.say(step["say"])
                    elif "ask" in step:
                        return InputRequired(step["ask"])
                    elif "result" in step:
                        return str(step["result"])
                    elif "delegate" in step:
                        delegated = step["delegate"]
                        return HAND_OVER.format(delegated["backend"]) + str(delegated["request"])
                    elif "propose" in step:
                        return PROPOSE + str(step["propose"])
                    else:
                        failed.append(step["fail"])
                        return Failed(step["fail"])
                except asyncio.CancelledError:
                    await ask("/cancelled", {"backend": name, "task_id": task_id})
                    if not backend["finishes_when_cancelled"]:
                        raise

        @agent.tool
        async def work(run: RunContext, request: str) -> str | InputRequired | Failed:
            """Work on the person's request, or on their answer to this backend's question; the
            output may hand a request to a nested backend or propose an action."""
            async with run.allow_cancellation():
                return await steps(run)

        async def read_back(run: RunContext, action: str) -> str:
            question = f"{action}?"
            await ask("/asked", {"backend": name, "task_id": task_id, "question": question})
            return question

        @agent.tool(needs_approval=read_back)
        async def act(run: RunContext, action: str) -> str | InputRequired | Failed:
            """Carry out an action work proposed, once the person approved it."""
            await ask("/acted", {"backend": name, "task_id": task_id, "action": action})
            async with run.allow_cancellation():
                return await steps(run)

        result = await TextSession(
            agent=agent, delegation=DelegationOptions(routing_model=DirectedLLM(name, "router"))
        ).run(ctx.message, context=ctx.store.bind(app))
        await ctx.store.save_context(app)
        # a failed business step fails the backend's task, whatever its model replied
        return Failed(failed[0]) if failed else result

    return handle


if DELEGATION["role"] == "frontend":
    # each backend the frontend hosts serves in a partition of its own
    hosted = {
        backend["name"]: serve_backend(backend, backend["name"]) for backend in DELEGATION["hosts"]
    }
    frontend = Agent(
        name=NAME,
        instructions="Help the person; delegate their requests to the backends.",
        llm=DirectedLLM(NAME, "frontend"),
        tools=remote_tools({**DELEGATION["calls"], **hosted}),
    )

    @server.rtc_session()
    async def call(ctx: JobContext) -> None:
        stt = ToneSTT()
        stt.phrases = DirectedPhrases()
        session = VoiceSession(
            stt=stt,
            tts=ToneTTS(),
            vad=None,
            turn_handling={"turn_detection": "stt"},
            aec_warmup_duration=0,
            delegation=DelegationOptions(routing_model=DirectedLLM(NAME, "router")),
            context=ctx.store.bind(),
        )
        await session.start(agent=frontend, room=ctx.room)

    @server.a2a_session(endpoint=NAME, description="The frontend.", inbox=DELEGATION["inbox"])
    async def text(ctx: A2ASessionContext) -> object:
        return await TextSession(
            agent=frontend,
            delegation=DelegationOptions(routing_model=DirectedLLM(NAME, "router")),
        ).run(ctx.message, context=ctx.store.bind())

else:
    serve_backend(DELEGATION)
