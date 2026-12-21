"""Talk to an agent using LiveKit Inference for STT and LLM and Aniwaffle for TTS."""

from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli, inference
from livekit.plugins import aniwaffle

server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    """Start a voice agent in the assigned room."""
    session = AgentSession(
        stt=inference.STT("deepgram/flux-general", language="en"),
        llm=inference.LLM("google/gemma-4-31b-it"),
        tts=aniwaffle.TTS(voice="builtin_voice_051"),
    )
    await session.start(
        room=ctx.room,
        agent=Agent(
            instructions=(
                "Give concise spoken answers in English. "
                "Use context from earlier turns and avoid markdown."
            )
        ),
    )


if __name__ == "__main__":
    cli.run_app(server)
