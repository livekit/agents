import logging

from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    TurnHandlingOptions,
    UserInputTranscribedEvent,
    cli,
    inference,
    stt,
)
from livekit.plugins import pyannoteai

logger = logging.getLogger("pyannoteai-multi-speaker")

load_dotenv()

# A voice agent for a shared microphone (a meeting room, a kiosk, a car), where LiveKit
# receives several voices on one audio track.
#
# pyannoteAI Live-1 tells the voices apart and labels each transcript with a speaker_id.
# The wrapped STT doesn't need diarization of its own: it only ever hears one speaker's turn.
# MultiSpeakerAdapter then picks the primary speaker (the consistently loudest voice) and
# labels everyone else for the LLM.
#
# Requires PYANNOTE_API_KEY (https://dashboard.pyannote.ai).


class MultiSpeakerAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="You are a helpful voice assistant in a room where several people may be "
            "talking. Messages that start with [Background speaker] come from other people "
            "nearby: don't respond to them unless the user refers to them. "
            "Keep your responses concise, and don't use markdown or special characters."
        )

    async def on_enter(self) -> None:
        self.session.generate_reply(instructions="greet the user and offer your assistance")


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session: AgentSession = AgentSession(
        stt=stt.MultiSpeakerAdapter(
            stt=pyannoteai.DiarizationAdapter(
                stt=inference.STT(model="deepgram/nova-3", language="en"),
            ),
            background_format="[Background speaker {speaker_id}] {text}",
        ),
        llm=inference.LLM(model="google/gemma-4-31b-it"),
        tts=inference.TTS(model="fishaudio/s2.1-pro", voice="fa4c9eb3dccc4806b382b40d61c6b10a"),
        turn_handling=TurnHandlingOptions(turn_detection=inference.TurnDetector()),
    )

    @session.on("user_input_transcribed")
    def _on_user_input_transcribed(ev: UserInputTranscribedEvent) -> None:
        if ev.is_final:
            logger.info("final transcript", extra={"speaker_id": ev.speaker_id})

    await session.start(agent=MultiSpeakerAgent(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
