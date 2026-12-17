"""A conversation app whose model the test's script service answers."""

from livekit.agents import Agent, AgentServer, RunResult, TextSession
from livekit.agents.a2a import A2ASessionContext

from ..framework.scripted import ScriptedLLM

server = AgentServer()


@server.a2a_session(endpoint="desk", description="Answer as the test scripts")
async def text(ctx: A2ASessionContext) -> RunResult[str]:
    agent = Agent(name="desk", instructions="Answer the person.", llm=ScriptedLLM("desk", "model"))
    return await TextSession(agent=agent).run(ctx.message, context=ctx.store.bind())
