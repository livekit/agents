# VLM Run plugin for LiveKit Agents

VLM Run's realtime vision models on the [VLM Run gateway](https://docs.vlm.run/gateway/introduction)
WebSocket API. `vlmrun.LLM` answers the user about a camera frame in a voice pipeline (STT, LLM,
TTS): each reply reads the user's words with the conversation's latest frame.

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
from a signed-in organization. `vlmrun.LLM` and `vlmrun.DecisionModel` read
`VLMRUN_GATEWAY_BASE_URL` (or `VLMRUN_GATEWAY_URL`) to use another gateway;
`openai.LLM.with_vlmrun()` takes `base_url` instead.

## Vision LLM

`vlmrun.LLM` sends the conversation's latest image, with the agent's instructions and the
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
  match, so the answer is about an earlier turn's frame, or there is none on the first turn.
- Each reply reads the conversation's latest image, so a turn without one is answered about an
  earlier frame. Until the conversation has an image, a turn or a greeting ends with no reply,
  and the plugin logs one warning. A `FallbackAdapter` takes that as a finished reply and does
  not try the next LLM.
- An image is a `VideoFrame` or a `data:` URL (one that is not JPEG is re-encoded as JPEG). An
  `http(s)` URL, a `data:` URL that cannot be decoded, or an image over the gateway's size limit
  fails its own turn once, with a non-retryable `APIError` and one warning. Until there is a new
  image, later replies end with no text; the plugin does not go back to an older image. A
  `FallbackAdapter` tries the next LLM after the error, but takes the empty replies as finished.
- The reply arrives whole, as one chunk: the model does not stream tokens.
- The prompt is the agent's instructions and the user's latest message. The model does not
  take earlier turns or tools; tools are ignored with a warning.
- Each `vlmrun.LLM` keeps one gateway session open and sends one frame at a time. A changed
  prompt goes out as `session.update`. When the gateway ends the session (after 30 s with
  nothing sent, or after 10 minutes), the next reply opens a new one. A model that reads frames
  only, such as `geopavlakos/hamer`, keeps the prompt it opened with.
- `conn_options.timeout` (10 s by default) bounds the whole session open, the gateway's queue
  included. To wait longer in the queue, raise it with `AgentSession(conn_options=...)`.

### Breaking change from 1.9

In 1.9.x, `vlmrun.LLM` sent chat completions over HTTP. That class is now
`openai.LLM.with_vlmrun()`:

```python
llm = openai.LLM.with_vlmrun(model="qwen/qwen3.8-27b")  # was: vlmrun.LLM()
```

For a custom gateway, pass `base_url` with the `/openai` suffix. In 1.9.x it was the gateway root,
and `with_vlmrun()` does not add the suffix or read `VLMRUN_GATEWAY_BASE_URL` or
`VLMRUN_GATEWAY_URL`:

```python
llm = openai.LLM.with_vlmrun(base_url="https://gateway.example.com/openai")
```

`vlmrun.LLM` still accepts the 1.9.x constructor parameters, with a warning; a future release
will drop them. `max_completion_tokens` sets `max_tokens`; the others (`client`, `temperature`,
`top_p`, `parallel_tool_calls`, `tool_choice`, `extra_body`, `max_retries`) are ignored, so an API
key is now required even with a `client`. `with_vlmrun()` takes the same parameters except
`max_retries`: set `conn_options.max_retry` instead.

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
