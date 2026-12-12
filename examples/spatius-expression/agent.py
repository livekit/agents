"""Run with the local Spatius plugin: python agent.py dev.

Set LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET for a LiveKit Cloud project
with Inference enabled, and SPATIUS_API_KEY, SPATIUS_APP_ID, SPATIUS_AVATAR_ID
for a Spectrum avatar. Join the room with a Spatius-capable frontend.
"""

from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli, inference
from livekit.plugins import spatius

server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()
    session = AgentSession(
        stt=inference.STT("deepgram/flux-general", language="en"),
        llm=inference.LLM("google/gemini-2.5-flash"),
        tts=inference.TTS("cartesia/sonic-3"),
    )
    avatar = spatius.AvatarSession(model="spectrum")
    await avatar.start(session, room=ctx.room)

    agent = Agent(
        instructions="You are a hotel concierge. Give guests short, practical answers.",
        tools=[avatar.expression_tool()],  # enum comes from avatar.available_emotions
    )
    await session.start(agent=agent, room=ctx.room)
    session.generate_reply(instructions="Welcome the guest and ask how you can help.")


if __name__ == "__main__":
    cli.run_app(server)
