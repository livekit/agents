"""A voice agent on Meta Muse Realtime Voice, whose tool runs through the delegation backend.

Install the Meta plugin with `pip install "livekit-agents[meta]"`, then run with LIVEKIT_URL,
LIVEKIT_API_KEY, LIVEKIT_API_SECRET and MODEL_API_KEY (or META_API_KEY) set:

    python meta_realtime_agent.py console
"""

import logging

from dotenv import load_dotenv

from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli
from livekit.agents.llm import function_tool
from livekit.plugins import meta

logger = logging.getLogger("meta-realtime-agent")

load_dotenv()


class WeatherAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="You are a friendly voice assistant. Keep your replies short and "
            "conversational, without lists or special characters.",
        )

    async def on_enter(self) -> None:
        # response.create takes no parameters, so the instructions go in as a developer
        # instruction, which stays in the conversation
        self.session.generate_reply(instructions="Greet the user and offer to check the weather.")

    @function_tool
    async def lookup_weather(self, location: str) -> str:
        """Look up the current weather for a location.

        Args:
            location: The city or region to look up.
        """
        logger.info("looking up the weather")
        return "sunny with a temperature of 70 degrees."


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session = AgentSession(
        # Muse Realtime Voice detects turns and handles interruptions itself, so no STT, TTS or
        # VAD is needed. The agent's tools become delegation tools: the server's backend model
        # calls them, and the voice model speaks the answer.
        llm=meta.realtime.RealtimeModel(),
    )
    await session.start(agent=WeatherAgent(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
