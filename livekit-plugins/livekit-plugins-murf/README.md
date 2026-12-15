# Murf AI plugin for LiveKit Agents

Support for [Murf AI](https://murf.ai/)'s voice AI services in LiveKit Agents.

More information is available in the [API docs](https://murf.ai/api/docs).

## Installation

```bash
pip install livekit-plugins-murf
```

## Pre-requisites

You'll need an API key from Murf AI. It can be set as an environment variable: `MURF_API_KEY` 

## Background voice cancellation (optional)

Murf BVC removes background voices and noise from the user's audio before VAD, turn detection and
STT see it. It runs on CPU inside the agent process. It is an optional extra, so agents that only
use `murf.TTS` never install or load it:

```bash
pip install "livekit-agents[murf-bvc]"
```

or, if you install plugins directly:

```bash
pip install "livekit-plugins-murf[bvc]"
```

Either one also installs Murf TTS, so you don't need `murf` listed separately. In a
`pyproject.toml` or `requirements.txt`, use the same name, for example
`livekit-agents[openai,murf-bvc]`. Installing only `livekit-agents[murf]` or `livekit-plugins-murf`
does not include BVC.

It supports Linux (glibc 2.28+, x86_64 or aarch64) and macOS, and uses the same `MURF_API_KEY`.

```python
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, JobProcess, cli, room_io
from livekit.plugins import murf

server = AgentServer()


def prewarm(proc: JobProcess):
    murf.prewarm_bvc()  # optional: fetch the license and load models before the first call


server.setup_fnc = prewarm


@server.rtc_session()
async def entrypoint(ctx: JobContext):
    session = AgentSession(
        tts=murf.TTS(voice="Natalie", style="Conversational", model="FALCON"),
        # ... your STT, LLM, VAD, turn detection
    )
    await session.start(
        room=ctx.room,
        agent=Agent(instructions="You are a helpful assistant."),
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(noise_cancellation=murf.BVC()),
        ),
    )


if __name__ == "__main__":
    cli.run_app(server)
```

`murf.BVC` and `murf.prewarm_bvc` are imported only when first accessed. Without the extra installed,
accessing them raises an `ImportError` that says how to install it.
