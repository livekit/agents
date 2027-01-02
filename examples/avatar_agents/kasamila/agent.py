"""Kasamila browser-rendered avatar example.

The agent publishes its normal audio track. The visitor's browser renders the
avatar with the @kasamila/livekit binding. Run `python agent.py dev`.
"""

from dotenv import load_dotenv

from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli, inference
from livekit.plugins import kasamila

load_dotenv()

server = AgentServer()


@server.rtc_session(agent_name="kasamila-avatar")
async def start_agent(ctx: JobContext) -> None:
    """Publish a normal agent audio track, marked for the browser."""
    await ctx.connect()
    session = AgentSession(
        stt=inference.STT(model="deepgram/nova-3"),
        llm=inference.LLM(model="openai/gpt-4.1-mini"),
        tts=inference.TTS(model="cartesia/sonic-3"),
    )
    avatar = kasamila.AvatarSession()
    await avatar.start(session, room=ctx.room)
    await session.start(
        room=ctx.room,
        agent=Agent(instructions="Use brief, natural spoken responses in the caller's language."),
    )


if __name__ == "__main__":
    cli.run_app(server)
