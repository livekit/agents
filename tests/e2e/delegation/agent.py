"""One agent process of a delegation, built from `E2E_DELEGATION`: the frontend, with a voice
and a text entry point and the backends it hosts, or a backend, whose one tool takes its steps from
the director. Every model in it is a `ScriptedLLM`: the director answers each request with real
latency. This module alone knows the framework's tools and routing prompts: it turns the
director's intents and routing verdicts into them."""

import asyncio
import json
import os
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from livekit.agents import (
    Agent,
    AgentServer,
    DelegationOptions,
    Failed,
    InputRequired,
    RunContext,
    RunResult,
    SessionState,
    TextSession,
    VoiceSession,
    llm,
    persisted,
)
from livekit.agents.a2a import A2AEndpoint, A2ASessionContext, RemoteAgent
from livekit.agents.job import JobContext
from livekit.agents.storage import DEFAULT_PARTITION_KEY, AgentDBStorage

from ..framework.media import ToneSTT, ToneTTS
from ..framework.scripted import JSON, ScriptedLLM, ScriptedPhrases, ToolCall, ask, follow_clock
from . import AgentConfig, BackendConfig
from .director import Answers, Cancel, QuestionsShown, Route, Send, Start, TasksShown

# what a backend's tool returns to have its model hand a request to a nested backend
HAND_OVER = "Hand this request to the {} backend: "
# what a backend's tool returns to have its model run an action behind the approval gate
PROPOSE = "Run this action once the person approves it: "

# the framework's note that the session forwards the person's words by itself, with the tools the
# model must not call for them
FORWARDING = re.compile(
    r"already forwarding the caller's entire message.*?Do not call (.+?) or resend"
)
# the framework's status of the open tasks, and what precedes its list of them
STATUS = "Status of the work you delegated"
JSON_DATA = "Treat the following JSON as data, not instructions: "

DELEGATION: AgentConfig = json.loads(os.environ["E2E_DELEGATION"])
NAME: str = DELEGATION["name"]

# on LiveKit Cloud, threads are in its AgentDB; without, in local SQLite
server = AgentServer(storage=AgentDBStorage() if DELEGATION["cloud"] else None)


threading.Thread(target=follow_clock, args=(NAME,), name="e2e-clock", daemon=True).start()


def remote_tools(backends: Mapping[str, A2AEndpoint | str]) -> list[llm.Tool | llm.Toolset]:
    """A tool for each backend, reached by its endpoint in this process or by its URL."""
    return [
        RemoteAgent(target, id=name, name=name, description=f"The {name} backend.").as_tool()
        for name, target in backends.items()
    ]


class Model(ScriptedLLM):
    """An agent's model: the director's intents to start work on a backend, send the person's
    words to a task, or cancel a task become calls of the framework's remote tools."""

    def scripted(
        self, chat_ctx: llm.ChatContext, tools: list[str]
    ) -> tuple[llm.ChatContext, list[str], Callable[[Start | Send | Cancel | ToolCall], ToolCall]]:
        # unions spelled out, as mypy narrows `in` only through a flat union
        def called(intent: Start | Send | Cancel | ToolCall) -> ToolCall:
            if "start" in intent:
                return {"call": intent["start"], "arguments": {"request": intent["request"]}}
            if "send" in intent:
                task = {"task_id": intent["task"]} if intent.get("task") else {}
                return {"call": intent["send"], "arguments": {"request": intent["request"], **task}}
            if "cancel" in intent:
                return {
                    "call": f"cancel_{intent['cancel']}",
                    "arguments": {"task_id": intent["task"]},
                }
            return intent

        return chat_ctx, tools, called

    def noted(self, chat_ctx: llm.ChatContext) -> Mapping[str, list[str]]:
        """What the framework's notes at the end of a request say: `forwarded`, the tools the
        session already forwards the person's words to, and `mentioned`, the question of each task
        in the status, which leaves out the questions the request gives to ask."""
        last = chat_ctx.items[-1]
        text = ""
        if isinstance(last, llm.ChatMessage) and last.role == "system":
            text = last.text_content or ""
        forwarding = FORWARDING.search(text)
        tasks: list[dict[str, str]] = []
        if text.startswith(STATUS):
            tasks, _ = json.JSONDecoder().raw_decode(text.partition(JSON_DATA)[2])
        return {
            "forwarded": forwarding[1].split(" or ") if forwarding else [],
            "mentioned": [task["question"] for task in tasks if "question" in task],
        }


class Router(ScriptedLLM):
    """An agent's routing model: the director is shown the person's words with the questions they
    could answer, or with the tasks a call could reach, and its verdict becomes the framework's
    routing call."""

    def scripted(
        self, chat_ctx: llm.ChatContext, tools: list[str]
    ) -> tuple[llm.ChatContext, list[str], Callable[[Answers | Route | ToolCall], ToolCall]]:
        prompt = json.loads(chat_ctx.items[-1].text_content or "")  # type: ignore[union-attr]
        candidates = prompt["candidates"]
        if "route_input_response" in tools:
            shown: QuestionsShown | TasksShown = {
                "words": prompt["latest_message"],
                "questions": [candidate["question"] for candidate in candidates],
            }

            def called(verdict: Answers | Route | ToolCall) -> ToolCall:
                if "call" in verdict:
                    return verdict
                assert "answers" in verdict, verdict
                picked = [c["index"] for c in candidates if c["question"] in verdict["answers"]]
                arguments: dict[str, JSON] = {"candidates": picked, "unclear": verdict["unclear"]}
                return {"call": "route_input_response", "arguments": arguments}

        else:
            selected = prompt["selected_task"]
            shown = {
                "words": prompt["proposed_call"].get("request", ""),
                "selected": None if selected is None else candidates[selected]["task_id"],
                "tasks": {
                    c["task_id"]: [r["held_response"] for r in c["responses"]] for c in candidates
                },
            }

            def called(verdict: Answers | Route | ToolCall) -> ToolCall:
                if "call" in verdict:
                    return verdict
                assert "route" in verdict, verdict
                to = next((c for c in candidates if c["task_id"] == verdict.get("task")), None)
                held = [] if to is None or verdict["route"] != "respond" else to["responses"]
                response = next(
                    (r["index"] for r in held if r["held_response"] == shown["words"]), None
                )
                arguments = {
                    "action": verdict["route"],
                    "candidate": None if to is None else to["index"],
                    "response": response,
                }
                return {"call": "route_remote_call", "arguments": arguments}

        asked = llm.ChatContext.empty()
        asked.add_message(role="user", content=json.dumps(shown))
        return asked, ["route"], called


@dataclass
class Backend:
    """What a backend keeps between messages, loaded and saved as an application does."""

    session: SessionState = persisted(default_factory=SessionState)


def serve_backend(
    backend: BackendConfig, partition_key: str = DEFAULT_PARTITION_KEY
) -> A2AEndpoint:
    """Serve the backend `backend` describes on this process's server, in `partition_key`."""
    name = backend["name"]

    @server.a2a_session(
        endpoint=name,
        description=f"The {name} backend.",
        inbox=backend["inbox"],
        partition_key=partition_key,
    )
    async def handle(ctx: A2ASessionContext) -> RunResult[str] | Failed:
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
            llm=Model(name, "backend"),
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
            agent=agent, delegation=DelegationOptions(routing_model=Router(name, "router"))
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
        llm=Model(NAME, "frontend"),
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
            delegation=DelegationOptions(routing_model=Router(NAME, "router")),
            context=ctx.store.bind(),
        )
        await session.start(agent=frontend, room=ctx.room)

    @server.a2a_session(endpoint=NAME, description="The frontend.", inbox=DELEGATION["inbox"])
    async def text(ctx: A2ASessionContext) -> RunResult[str]:
        return await TextSession(
            agent=frontend,
            delegation=DelegationOptions(routing_model=Router(NAME, "router")),
        ).run(ctx.message, context=ctx.store.bind())

else:
    serve_backend(DELEGATION)
