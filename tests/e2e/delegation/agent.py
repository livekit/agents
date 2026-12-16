"""One agent process of a delegation, built from `E2E_DELEGATION`: the frontend, with a voice
and a text entry point and the backends it hosts, or a backend, whose one tool takes its steps from
the director. Every model in it is a `ScriptedLLM`: the director answers each request with real
latency."""

import asyncio
import json
import os
import threading
from dataclasses import dataclass
from typing import Any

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
    persisted,
)
from livekit.agents.a2a import A2AEndpoint, A2ASessionContext, RemoteAgent
from livekit.agents.job import JobContext
from livekit.agents.storage import DEFAULT_PARTITION_KEY, AgentDBStorage

from ..framework.media import ToneSTT, ToneTTS
from ..framework.scripted import ScriptedLLM, ScriptedPhrases, ask, follow_clock
from .policy import HAND_OVER, PROPOSE

DELEGATION: dict[str, Any] = json.loads(os.environ["E2E_DELEGATION"])
NAME: str = DELEGATION["name"]

# on LiveKit Cloud, threads are in its AgentDB; without, in local SQLite
server = AgentServer(storage=AgentDBStorage() if DELEGATION["cloud"] else None)


threading.Thread(target=follow_clock, args=(NAME,), name="e2e-clock", daemon=True).start()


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
            llm=ScriptedLLM(name, "backend"),
            tools=remote_tools(backend["calls"]),
        )

        failed: list[str] = []

        async def steps(run: RunContext) -> str | InputRequired | Failed:
            while True:
                try:
                    call = run.function_call.call_id
                    step = await ask("/step", {"backend": name, "task_id": task_id, "call": call})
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
            return await steps(run)

        async def read_back(run: RunContext, action: str) -> str:
            question = f"{action}?"
            await ask("/asked", {"backend": name, "task_id": task_id, "question": question})
            return question

        @agent.tool(needs_approval=read_back)
        async def act(run: RunContext, action: str) -> str | InputRequired | Failed:
            """Carry out an action work proposed, once the person approved it."""
            await ask("/acted", {"backend": name, "task_id": task_id, "action": action})
            return await steps(run)

        result = await TextSession(
            agent=agent, delegation=DelegationOptions(routing_model=ScriptedLLM(name, "router"))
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
        llm=ScriptedLLM(NAME, "frontend"),
        tools=remote_tools({**DELEGATION["calls"], **hosted}),
    )

    @server.rtc_session()
    async def call(ctx: JobContext) -> None:
        stt = ToneSTT()
        stt.phrases = ScriptedPhrases()
        session = VoiceSession(
            stt=stt,
            tts=ToneTTS(),
            vad=None,
            turn_handling={"turn_detection": "stt"},
            aec_warmup_duration=0,
            delegation=DelegationOptions(routing_model=ScriptedLLM(NAME, "router")),
            context=ctx.store.bind(),
        )
        await session.start(agent=frontend, room=ctx.room)

    @server.a2a_session(endpoint=NAME, description="The frontend.", inbox=DELEGATION["inbox"])
    async def text(ctx: A2ASessionContext) -> object:
        return await TextSession(
            agent=frontend,
            delegation=DelegationOptions(routing_model=ScriptedLLM(NAME, "router")),
        ).run(ctx.message, context=ctx.store.bind())

else:
    serve_backend(DELEGATION)
