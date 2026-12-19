"""A voice agent that listens and speaks with Klassifier.

Run:
    export KLASSIFIER_API_KEY=...
    export LIVEKIT_URL=... LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=...
    export OPENAI_API_KEY=...          # for the LLM below; use any LLM plugin
    pip install livekit-plugins-klassifier "livekit-agents[openai,silero]"
    python voice_agent.py dev
"""

from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, cli
from livekit.plugins import klassifier, openai, silero


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="You are a helpful voice assistant. Answer briefly.")


async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()

    session = AgentSession(
        vad=silero.VAD.load(),
        stt=klassifier.STT(language="en"),
        llm=openai.LLM(model="gpt-4o-mini"),
        tts=klassifier.TTS(voice="sarah", language="en-US", speed=1.0),
    )
    await session.start(agent=Assistant(), room=ctx.room)
    await session.generate_reply(instructions="Greet the user and offer your help.")


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
