"""Talk to an agent using LiveKit Inference for STT and LLM and Aniwaffle for TTS."""

from collections.abc import AsyncIterable

from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli, inference
from livekit.plugins import aniwaffle

server = AgentServer()


async def pronounce_inline_code(text: AsyncIterable[str]) -> AsyncIterable[str]:
    """Name delimiters in single-backtick examples for this English-speaking agent."""
    # Once filter_markdown strips the backticks, code and real markup look identical.
    names = {
        "<": "open angle bracket",
        ">": "close angle bracket",
        "[": "open square bracket",
        "]": "close square bracket",
    }
    in_code = False
    previous = ""
    async for chunk in text:
        out = []
        for char in chunk:
            if char == "`":
                in_code = not in_code
            elif char == "\n":
                in_code = False
            if in_code and (char in names or previous in names):
                # Keep words apart in expressions like items[0], even across tokens.
                if previous != "`" and not (previous.isspace() or char.isspace()):
                    out.append(" ")
            out.append(names.get(char, char) if in_code else char)
            previous = char
        yield "".join(out)


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    """Start a voice agent in the assigned room."""
    session: AgentSession = AgentSession(
        stt=inference.STT("deepgram/flux-general", language="en"),
        llm=inference.LLM("google/gemma-4-31b-it"),
        tts=aniwaffle.TTS(voice="builtin_voice_051"),
        tts_text_transforms=[pronounce_inline_code, "filter_markdown", "filter_emoji"],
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
