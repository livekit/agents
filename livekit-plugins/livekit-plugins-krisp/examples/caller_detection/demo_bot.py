"""Demo voice bot that acts on Krisp AI Caller Detection results.

This stands in for the customer's own voice bot. It runs a normal conversation, listens
for the connector's result on the ``krisp.caller_detection`` data topic, and when the
synthetic score reaches a threshold it either drops the call or moves the conversation to
a cheaper model.

The bot does not depend on the connector: with the connector stopped it is a normal voice
bot, and a missing or ``unknown`` result changes nothing.

Run with:
    python demo_bot.py dev
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Literal

from dotenv import load_dotenv

from livekit import rtc
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli, inference
from livekit.plugins import krisp

load_dotenv()

logger = logging.getLogger("caller-detection-demo-bot")

AGENT_NAME = os.getenv("DEMO_BOT_AGENT_NAME", "caller-detection-demo-bot")
TOPIC = "krisp.caller_detection"

# The threshold belongs to whoever runs the bot, not to the connector.
SYNTHETIC_THRESHOLD = float(os.getenv("SYNTHETIC_THRESHOLD", "0.8"))
ON_SYNTHETIC = os.getenv("ON_SYNTHETIC", "downgrade").lower()  # "drop" or "downgrade"

PRIMARY_LLM = os.getenv("DEMO_BOT_PRIMARY_LLM", "openai/gpt-4.1")
CHEAP_LLM = os.getenv("DEMO_BOT_CHEAP_LLM", "openai/gpt-4.1-nano")

INSTRUCTIONS = (
    "You are a friendly customer service agent answering a phone call. "
    "Keep your answers short and conversational."
)

Action = Literal["none", "drop", "downgrade"]


def decide(result: krisp.CallerDetectionResult) -> Action:
    """Apply the threshold. No score (an ``unknown`` verdict) never triggers an action."""
    if result.synthetic_score is None or result.synthetic_score < SYNTHETIC_THRESHOLD:
        return "none"
    return "drop" if ON_SYNTHETIC == "drop" else "downgrade"


class DemoAgent(Agent):
    def __init__(self, *, greet: bool = True, **kwargs: object) -> None:
        super().__init__(instructions=INSTRUCTIONS, **kwargs)  # type: ignore[arg-type]
        self._greet = greet

    async def on_enter(self) -> None:
        if self._greet:
            self.session.generate_reply(instructions="Greet the caller and ask how you can help.")


server = AgentServer()


@server.rtc_session(agent_name=AGENT_NAME)
async def entrypoint(ctx: JobContext) -> None:
    ctx.log_context_fields = {"room": ctx.room.name}

    session: AgentSession = AgentSession(
        stt=inference.STT("deepgram/nova-3", language="multi"),
        llm=inference.LLM(PRIMARY_LLM),
        tts=inference.TTS("cartesia/sonic-3", voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"),
    )
    handled = False

    async def act(result: krisp.CallerDetectionResult) -> None:
        action = decide(result)
        logger.info(
            "caller detection result received",
            extra={
                "verdict": result.verdict,
                "synthetic_score": result.synthetic_score,
                "reason": result.reason,
                "threshold": SYNTHETIC_THRESHOLD,
                "action": action,
            },
        )
        if action == "drop":
            # Deleting the room ends the SIP call for everyone.
            await ctx.delete_room()
        elif action == "downgrade":
            # Continue the same conversation on the cheaper model, without greeting again.
            session.update_agent(
                DemoAgent(
                    greet=False,
                    llm=inference.LLM(CHEAP_LLM),
                    chat_ctx=session.current_agent.chat_ctx,
                )
            )

    def on_data(packet: rtc.DataPacket) -> None:
        nonlocal handled
        if packet.topic != TOPIC or handled:
            return
        try:
            result = krisp.CallerDetectionResult.from_dict(json.loads(packet.data))
        except (ValueError, TypeError):
            logger.warning("ignoring a malformed caller detection message")
            return
        handled = True
        task = asyncio.create_task(act(result))
        task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)

    # Registered before the session starts so an early result isn't missed.
    ctx.room.on("data_received", on_data)

    await session.start(agent=DemoAgent(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
