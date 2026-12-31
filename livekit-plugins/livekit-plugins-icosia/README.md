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

`AvatarSession` attaches as the session's audio tail (`replace_audio_tail`), resamples arbitrary TTS frames into 24 kHz 16-bit signed little-endian mono PCM over the `icosia.v1` WebSocket, maps `clear_buffer()` barge-ins to `intervene.interrupt`, publishes subtitles on data-channel topic `ico.subtitle`, and ends the ICOSIA session via `DELETE /v1/sessions/{id}` on shutdown.

### Startup & room readiness

After ICOSIA reports `session.ready`, `AvatarSession.start(...)` waits up to `join_timeout_s` (default `15.0` s) for the new avatar participant to join the LiveKit room and publish its video track before binding audio output (ignoring any stale same-identity participant already in the room). If it times out, the control WebSocket drops permanently, or the session closes during the wait, `start()` raises `IcosiaError`, deletes the remote ICOSIA session, and leaves the original audio output untouched. When `avatar.start(...)` is called before the local `Room` connects (e.g., before `ctx.connect()`), `start()` does not deadlock and defers join verification until the room connects, triggering automatic room-audio fallback and an `AvatarError` if the avatar still does not join in time.

### Fallback & error handling

- **Temporary reconnect fallback:** When the control WebSocket drops and is reconnecting, `AvatarSession` logs a warning (without emitting an `error` event) and temporarily routes audio to the room audio output (or the user's pre-existing `output.audio`). Playout timing and `playback_started` are anchored to ICOSIA's `command.on_air` event (falling back to the session's last measured `latency_s`, or 5 s before the first `on_air`, plus a 0.5 s tail margin). If the drop occurs mid-speech before `drive.speech.audio.end` was delivered, remaining frames wait up to the estimated remaining playout duration (at least 1 s, bounded so offline waits never hang): if the WebSocket becomes ready in time, the clip resumes with `when="queue"`; otherwise the remainder switches to room audio after the avatar finishes. If the drop occurs after `drive.speech.audio.end` was already delivered, the in-flight sentence drains for its estimated remaining playback duration and finishes cleanly (`interrupted=False`) before the next reply starts. If the user interrupts while the control WebSocket is offline and the interrupted clip has not yet finished playing when reconnect succeeds, `intervene.interrupt` is replayed once before any new clip is opened. Once reconnected, audio switches back to the avatar after any in-flight room-audio reply finishes.
- **Permanent disconnect or participant departure:** If reconnects are exhausted, the WebSocket closes with a non-retryable code, or the avatar participant leaves the room unexpectedly, `AvatarSession` emits an `AvatarError` (with `recoverable` and `reason`) immediately on both `AvatarSession` (`"error"`) and `AgentSession` (`"error"`, wrapped in `ErrorEvent`) without closing `AgentSession`. If the control WebSocket was lost while the avatar participant is still in the room and estimated to still be playing buffered audio, `AvatarSession` keeps keepalives running until the avatar finishes (bounded, and released immediately on barge-in, participant departure, `avatar.aclose()`, or session close), then continues remaining audio on room audio and ends the remote ICOSIA session. Otherwise it restores the previous audio output (or lazily publishes RoomIO's room audio track when `avatar.start(...)` was called before `session.start(...)`, unless room audio output was disabled or the session is `text_only`) and ends the remote ICOSIA session immediately without interrupting an in-flight room-audio reply.
- **No room audio available:** If room audio output is disabled (`audio_output=False`), the session is `text_only`, or no fallback sink exists, in-flight avatar speech finishes as interrupted without hanging, and permanent loss emits `AvatarError(recoverable=False)`.
