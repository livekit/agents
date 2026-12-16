import logging
from pathlib import Path

from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    RunContext,
    cli,
    function_tool,
)
from livekit.plugins import google

logger = logging.getLogger("duplex-agent")

load_dotenv(Path(__file__).parent / ".env.local")


class MyAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="You are a friendly voice assistant. Greet the user briefly as soon as "
            "the conversation starts. Keep your responses short and conversational.",
        )

    @function_tool
    async def get_weather(self, context: RunContext, location: str) -> str:
        """Look up the current weather for a city.

        Args:
            location: The city to get the weather for.
        """
        logger.info(f"TOOL CALLED: get_weather(location={location!r})")
        return f"It is 17 degrees Celsius and raining in {location}, with wind at 20 km/h."


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    ctx.log_context_fields = {"room": ctx.room.name}

    session = AgentSession(
        llm=google.realtime.GeminiLiveDuplexModel(),
    )

    await session.start(agent=MyAgent(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
