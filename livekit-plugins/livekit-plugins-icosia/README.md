# ICOSIA plugin for LiveKit Agents

Support for [ICOSIA (ICO-1)](https://icosia.ai) real-time interactive AI avatars — single-photo full-body avatars with gesture presets, 1:1 product demonstrations, and native WebRTC publishing into your LiveKit room.

See the [ICOSIA integration docs](https://docs.livekit.io/agents/models/avatar/plugins/icosia/) and [ICOSIA developer documentation](https://developers.icosia.ai) for more information.

A standalone repository is also maintained at [github.com/icosia-ai/icosia-livekit-agent](https://github.com/icosia-ai/icosia-livekit-agent).

## Installation

```bash
pip install livekit-plugins-icosia
```

## Pre-requisites

Create a free test key (`ik_test_...`) or live key (`ik_live_...`) at [console.icosia.ai/platform/keys](https://console.icosia.ai/platform/keys) and set:

```bash
export ICOSIA_API_KEY="ik_test_..."
export ICOSIA_AVATAR_ID="av_..."  # optional; defaults to the first ready avatar
```

## Usage

```python
from livekit.agents import Agent, AgentSession, JobContext
from livekit.plugins import icosia, openai, silero


async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()

    avatar = icosia.AvatarSession(
        quality="720p",
        profile="interactive_stream",
        idle_mode="silent_listen",
    )
    session = AgentSession(
        vad=silero.VAD.load(),
        stt=openai.STT(),
        llm=openai.LLM(model="gpt-4o-mini"),
        tts=openai.TTS(),
    )

    await session.start(agent=Agent(instructions="You are a helpful AI host."), room=ctx.room)
    await avatar.start(session, room=ctx.room)
```

`AvatarSession` attaches as the session's audio tail (`replace_audio_tail`), resamples arbitrary TTS frames into 24 kHz 16-bit signed little-endian mono PCM over the `icosia.v1` WebSocket, maps `clear_buffer()` barge-ins to `intervene.interrupt`, publishes subtitles on data-channel topic `ico.subtitle`, and ends the ICOSIA session via `DELETE /v1/sessions/{id}` on shutdown. Starting `session.start(...)` before `avatar.start(...)` installs the room audio sink so closing the avatar mid-session restores room audio; if `avatar.start(...)` is called before `session.start(...)` to avoid publishing a local agent audio track, closing the avatar detaches the wrapped audio output cleanly.
