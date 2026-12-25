"""Classify the caller's mood while GPT-Live handles the conversation.

Run with LIVEKIT_URL, LIVEKIT_API_KEY and LIVEKIT_API_SECRET set:
    python gpt_live_decisions.py console
The serving gateway must support Decisions inside GPT-Live sessions.
"""

import logging

from dotenv import load_dotenv

from livekit.agents import Agent, AgentServer, JobContext, VoiceSession, cli, inference
from livekit.agents.inference.realtime import DecisionEventEnvelope, DuplexSession

load_dotenv()
logger = logging.getLogger("decisions-agent")
server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session = VoiceSession(
        vad=None,
        llm=inference.DuplexModel(
            "openai/gpt-live-1",
            extra_kwargs={
                "triggers": [
                    {
                        "type": "decisions",
                        "event_type": "session.input_transcript.delta",
                        "decisions": {
                            "model": "openai/gpt-6-luna-decisions",
                            "questions": [
                                {
                                    "type": "choice",
                                    "name": "mood",
                                    "instructions": "What is the caller's mood?",
                                    "choices": [{"value": "happy"}, {"value": "sad"}],
                                }
                            ],
                        },
                    }
                ]
            },
        ),
    )
    agent = Agent(instructions="Have a friendly, concise conversation with the caller.")

    @agent.on_enter
    async def listen(session: VoiceSession) -> None:
        live = agent.duplex_session
        assert isinstance(live, DuplexSession)

        def on_decision(envelope: DecisionEventEnvelope) -> None:
            if envelope.event.get("type") == "decision.completed":
                # The answers can contain customer information. Log only the event id.
                logger.info("Mood evaluation completed %s", envelope.event_id)

        live.on("decision_event", on_decision)  # pyright: ignore[reportUnknownMemberType]
        session.generate_reply(instructions="Greet the caller.")

    await session.start(agent=agent, room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
