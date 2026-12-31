# Murf AI plugin for LiveKit Agents

Support for [Murf AI](https://murf.ai/)'s voice AI services in LiveKit Agents:

- **Background voice cancellation** (`murf.BVC`, optional): filters background voices and noise
  out of the user's audio before VAD, turn detection and STT hear it.
- **Text-to-speech** (`murf.TTS`): streaming speech synthesis with Murf Falcon voices.

More information is available in the [API docs](https://murf.ai/api/docs).

## Installation

Requires Python 3.10 or later.

```bash
# Text-to-speech only
pip install livekit-plugins-murf

# Text-to-speech and background voice cancellation
pip install "livekit-plugins-murf[bvc]"
```

The `bvc` extra installs a native wheel for Linux (glibc 2.28+, x86_64 or aarch64) and macOS. Agents
that only use `murf.TTS` don't need it, and never load it.

## Pre-requisites

You'll need an API key from [Murf AI](https://murf.ai/api). Set it as the environment variable
`MURF_API_KEY`. The same key is used for TTS and BVC.

## Background voice cancellation

Murf BVC keeps the person talking to your agent and removes everyone and everything else (TV,
other people in the room, street and office noise). It runs on CPU inside the agent process, before
VAD, turn detection and STT, so your agent sees fewer false interruptions and fewer transcripts of
someone else's words. It works with any STT, LLM and TTS.

Pass `murf.BVC()` as the noise cancellation for the room's audio input. We recommend calling
`murf.prewarm_bvc()` in the server's setup function, so audio is processed from the first call:

```python
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, JobProcess, cli, room_io
from livekit.plugins import murf

server = AgentServer()


def prewarm(proc: JobProcess):
    murf.prewarm_bvc()


server.setup_fnc = prewarm


@server.rtc_session()
async def entrypoint(ctx: JobContext):
    session = AgentSession(
        tts=murf.TTS(voice="Natalie", style="Conversational"),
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

If your client uses pre-connect audio, speech recorded before the connection is ready isn't
filtered by BVC. To filter everything the agent hears, set `pre_connect_audio=False` in
`AudioInputOptions`; speech from before the connection is then dropped.

## Text-to-speech

```python
from livekit.agents import AgentSession
from livekit.plugins import murf

session = AgentSession(
    tts=murf.TTS(
        voice="Natalie",
        style="Conversational",
        locale="en-US",
    ),
    # ... your STT, LLM, VAD, turn detection
)
```

Audio streams over a WebSocket. Set `streaming=False` to synthesize over HTTP instead.

### Parameters

- **`voice`**: Default `Gordon`. Voice ID from
  [Murf's voice library](https://murf.ai/api/docs/voices-styles/voice-library).
- **`style`**: Voice style, for example `Conversational`, `Narration` or `Promo`. See the voice
  library for the styles each voice supports.
- **`locale`**: Locale for synthesis, for example `en-US` or `hi-IN`. Inferred from the voice
  when omitted.
- **`model`**: Default `falcon-2.1`.
- **`speed`**: Speech rate, from `-50` to `50`. Positive values are faster.
- **`pitch`**: Speech pitch, from `-50` to `50`. Positive values are higher.
- **`sample_rate`**: Default `24000`. **`encoding`**: Default `pcm`.
- **`streaming`**: Default `True` (WebSocket). `False` uses HTTP.

`update_options()` changes `locale`, `voice`, `style`, `speed` and `pitch` for later speech.
