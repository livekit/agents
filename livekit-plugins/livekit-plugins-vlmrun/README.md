# VLM Run plugin for LiveKit Agents

VLM Run's realtime vision models on the [VLM Run gateway](https://docs.vlm.run/gateway/introduction)
WebSocket API, as a `RealtimeModel` for LiveKit agents. `google/gemma4-e2b-it:realtime` sees the
room's camera, and each reply answers the agent's instructions about the latest camera frame.
With `audio_input=True` it also hears the room: it transcribes the user, and reads each frame
with the recent transcript.

`vlmrun.DecisionModel` answers typed questions (probability, choice, score) through the gateway's
[System One](https://docs.vlm.run/gateway/system-one) API.

For the gateway's OpenAI-compatible chat completions, use `openai.LLM.with_vlmrun()` from
`livekit-plugins-openai`. `vlmrun.LLM` still works but is deprecated.

## Installation

```bash
pip install livekit-plugins-vlmrun
```

## Pre-requisites

Set `VLMRUN_API_KEY` (from [app.vlm.run](https://app.vlm.run)); the realtime models need a key
from a signed-in organization. `vlmrun.RealtimeModel` and `vlmrun.DecisionModel` read
`VLMRUN_GATEWAY_BASE_URL` (or `VLMRUN_GATEWAY_URL`) to use another gateway;
`openai.LLM.with_vlmrun()` takes `base_url` instead.

## Realtime

```python
from livekit.agents import Agent, AgentSession, room_io
from livekit.plugins import silero, vlmrun

session = AgentSession(
    llm=vlmrun.RealtimeModel(),  # google/gemma4-e2b-it:realtime, audio off
    vad=silero.VAD.load(),
    tts=...,
)
await session.start(
    agent=Agent(instructions="Answer the user about what the camera shows, in one sentence."),
    room=ctx.room,
    room_options=room_io.RoomOptions(video_input=True),
)
```

- Replies are text, so the session needs a TTS to speak them.
- Turns are detected by the session (VAD or a turn detector).
- Audio is off by default, so the model does not hear the user: a reply answers the agent's
  instructions and the user's latest typed message, not their speech. The session ends the
  user's turn from its VAD and turn detector, so replies need no STT. An STT is optional: a
  reply then waits until it hears words, and it emits the user's transcript, but the framework
  does not pass that transcript to a realtime model.
- `vlmrun.RealtimeModel(audio_input=True)` sends the room's audio to the model, which
  transcribes the user (no STT needed). `transcript_context` (default 15 s) sets how much of
  the transcript a frame is read with.
- Each reply sends the latest camera frame, so video input must be on. A frame older than 5 s
  is not sent.
- The model does not take tools or earlier conversation turns. Per-reply instructions are
  added to the agent's instructions.
- A gateway session lasts up to 10 minutes and is billed by the second it is open; the plugin
  opens a new session when one ends. After 30 s with nothing sent the gateway closes the
  session, and the plugin opens the next one only when there is audio to send or a reply to
  make. A dropped connection is retried up to `conn_options.max_retry` times. See
  [Realtime Live](https://docs.vlm.run/gateway/realtime-live).
- The idle close saves money only when no audio is sent. With audio off (the default), the
  first gateway session opens when the agent starts, later sessions open for a reply, and each
  closes after 30 s with nothing sent. With `audio_input=True`, a published microphone sends
  audio (silence included) all the time, so the session stays open. Audio pushed while
  the next session opens (about 1 s) is held, up to 5 s of it, and sent once the session is
  open. Audio pushed while the plugin waits to retry a failed session is dropped.
- A reply still out when a session ends gets a recoverable `error` event and an empty text
  stream, and the transcript context starts over in the new session.
- A model that reads frames only, such as `geopavlakos/hamer`, does not hear audio. With
  `audio_input=True` the gateway refuses its session or opens it without audio, and the plugin
  emits an unrecoverable `error` event that names the model: set `audio_input=False` or pick a
  model that hears audio.

## Chat completions

```python
from livekit.agents import AgentSession
from livekit.plugins import openai

session = AgentSession(llm=openai.LLM.with_vlmrun(), stt=..., tts=...)  # qwen/qwen4-35b-a3b
```

See the [LiveKit docs](https://docs.livekit.io/agents/models/llm/vlmrun/) for more.

## Decisions

```python
from livekit.agents import llm, utils
from livekit.plugins import vlmrun

async with utils.http_context.open():
    model = vlmrun.DecisionModel()  # qwen/qwen3.8-27b
    context = llm.ChatContext.empty()
    context.add_message(role="user", content="Please let me speak to a person.")
    response = await model.evaluate(
        input=context,
        decisions={
            "handoff": llm.Probability("The caller requests a human."),
            "intent": llm.Choice(
                "What does the caller want?",
                options={"booking": "Make a reservation", "other": "Anything else"},
            ),
            "frustration": llm.Score(
                "How frustrated is the caller?", levels=["Calm", "Annoyed", "Angry"]
            ),
        },
    )
    for name, result in response.results.items():
        print(name, result.value)
```

`input` also accepts a string, which is sent as-is. Each requested decision appears in either
`response.results` or `response.errors`. Request failures and malformed responses raise.
