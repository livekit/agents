# VLM Run plugin for LiveKit Agents

VLM Run's realtime vision models on the [VLM Run gateway](https://docs.vlm.run/gateway/introduction)
WebSocket API. `vlmrun.LLM` answers the user about a camera frame in a voice pipeline (STT, LLM,
TTS): each reply reads the user's words with the frame their turn carries.
`vlmrun.RealtimeModel` sends the room's camera to the model as a `RealtimeModel`; with
`audio_input=True` the model also hears the room.

`vlmrun.DecisionModel` answers typed questions (probability, choice, score) through the gateway's
[System One](https://docs.vlm.run/gateway/system-one) API.

For the gateway's OpenAI-compatible chat completions, use `openai.LLM.with_vlmrun()` from
`livekit-plugins-openai`.

## Installation

```bash
pip install livekit-plugins-vlmrun
```

## Pre-requisites

Set `VLMRUN_API_KEY` (from [app.vlm.run](https://app.vlm.run)); the realtime models need a key
from a signed-in organization. `vlmrun.LLM`, `vlmrun.RealtimeModel` and `vlmrun.DecisionModel` read
`VLMRUN_GATEWAY_BASE_URL` (or `VLMRUN_GATEWAY_URL`) to use another gateway;
`openai.LLM.with_vlmrun()` takes `base_url` instead.

## Vision LLM

`vlmrun.LLM` sends the frame in the user's message, with the agent's instructions and the
user's words, and returns the model's answer. Add the camera's latest frame to the user's message
in `on_user_turn_completed`, as in LiveKit's
[video guide](https://docs.livekit.io/agents/multimodality/vision/video/):

```python
import asyncio

from livekit import rtc
from livekit.agents import Agent, AgentSession, get_job_context
from livekit.agents.llm import ImageContent
from livekit.plugins import deepgram, silero, vlmrun


class VisionAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="Answer the user about what the camera shows, briefly.")
        self._latest_frame: rtc.VideoFrame | None = None

    async def on_enter(self) -> None:
        room = get_job_context().room

        @room.on("track_subscribed")
        def on_track(track: rtc.Track, *_: object) -> None:
            if track.kind == rtc.TrackKind.KIND_VIDEO:
                self._stream = asyncio.create_task(self._read(rtc.VideoStream(track)))

    async def _read(self, stream: rtc.VideoStream) -> None:
        async for event in stream:
            self._latest_frame = event.frame

    async def on_user_turn_completed(self, turn_ctx, new_message) -> None:
        if self._latest_frame is not None:
            new_message.content.append(ImageContent(image=self._latest_frame))
            self._latest_frame = None


session = AgentSession(
    stt=deepgram.STT(),
    llm=vlmrun.LLM(),  # google/gemma4-e2b-it:realtime
    tts=...,
    vad=silero.VAD.load(),
    # a preemptive generation runs before on_user_turn_completed adds the frame
    turn_handling={"preemptive_generation": {"enabled": False}},
)
await session.start(agent=VisionAgent(), room=ctx.room)
```

- Turn off preemptive generation. It calls the LLM with the transcript before
  `on_user_turn_completed` adds the frame, and the framework keeps that reply when the words
  match, so the turn gets no answer.
- A reply needs an image in the user's latest message: a `VideoFrame` or a `data:` URL (an
  image that is not JPEG is re-encoded as JPEG). Without one, or with an `http(s)` URL, the
  call fails with a non-retryable `APIError` that says so. A frame from an earlier turn is
  never sent.
- The reply arrives whole, as one chunk: the model does not stream tokens.
- The prompt is the agent's instructions and the user's latest message. The model does not
  take earlier turns or tools; tools are ignored with a warning.
- Each `vlmrun.LLM` keeps one gateway session open and sends one frame at a time. A changed
  prompt goes out as `session.update`. When the gateway ends the session (after 30 s with
  nothing sent, or after 10 minutes), the next reply opens a new one. A model that reads frames
  only, such as `geopavlakos/hamer`, keeps the prompt it opened with.

### Breaking change from 1.9

In 1.9.x, `vlmrun.LLM` sent chat completions over HTTP. That class is now
`openai.LLM.with_vlmrun()`:

```python
llm = openai.LLM.with_vlmrun(model="qwen/qwen3.8-27b")  # was: vlmrun.LLM()
```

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
