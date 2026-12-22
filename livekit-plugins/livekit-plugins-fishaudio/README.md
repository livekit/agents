# Fish Audio plugin for LiveKit Agents

Support for voice synthesis and realtime speech-to-text with [Fish Audio](https://fish.audio/).

- Docs: `https://docs.fish.audio/`

## Installation

```bash
pip install livekit-plugins-fishaudio
```

## Prerequisites

Obtain an API key from Fish Audio.

Set the API key as an environment variable:

```
FISH_API_KEY=<your_api_key>
```

## Usage

```python
from livekit.agents import AgentSession
from livekit.plugins import fishaudio

# Basic usage with env-based credentials
tts = fishaudio.TTS()

session = AgentSession(
    tts=tts,
    # ... stt, llm, etc.
)
```

### Speech-to-text

`fishaudio.STT` streams audio to Fish Audio's realtime ASR. It works with LiveKit's turn detection:

```python
from livekit.agents import AgentSession
from livekit.plugins import fishaudio

session = AgentSession(
    stt=fishaudio.STT(),
    # ... llm, tts, vad, etc.
)
```

Fish Audio can also detect the end of each user turn itself:

```python
from livekit.agents import AgentSession, TurnHandlingOptions
from livekit.plugins import fishaudio

session = AgentSession(
    stt=fishaudio.STT(),
    turn_handling=TurnHandlingOptions(turn_detection="stt"),
    # ... llm, tts, etc.
)
```

### Converse (Duplex API)

`fishaudio.realtime.ConverseModel` runs a conversation on Fish Audio's [Duplex API](https://docs.fish.audio/features/duplex-api) with the Live 3 model. Fish Audio listens, detects turns and interruptions, and speaks. The `llm` you pass writes the replies, so instructions, chat context and tools work as with any LLM:

```python
from livekit.agents import AgentSession
from livekit.plugins import fishaudio

session = AgentSession(
    llm=fishaudio.realtime.ConverseModel(
        llm="google/gemma-4-31b-it",  # a LiveKit Inference model, or any llm.LLM
    ),
)
```

No `stt`, `tts`, `vad` or turn detector is needed. Fish Audio decides what interrupts the agent, and only the text the user heard is kept in the chat context. Fish Audio also decides when the user's turn ends, so push-to-talk and other manual turn-taking are not supported.

Fish Audio also transcribes the user. To use another speech-to-text model, pass it as `stt`:

```python
from livekit.plugins import deepgram, fishaudio

model = fishaudio.realtime.ConverseModel(
    llm="google/gemma-4-31b-it",
    stt=deepgram.STTv2(model="flux-general-en"),  # or a LiveKit Inference model
)
```

Fish Audio still decides when each turn starts and ends, and your model supplies its words. The model has to support `recognize()`, or stream word timestamps and end utterances by itself. Streaming is faster, because the words are ready when the turn ends. A model that streams without interim results has to end utterances within about a second of silence. The session gets no interim transcripts, and `answer_asides` has no effect.

The agent speaks English unless you pass `language`, one of `en`, `zh`, `ja`, `es`, `pt`, `fr`, `de` or `ko`. Tell the `llm` in its instructions to reply in that language, and pick a `voice` that speaks it. The user is transcribed in whatever language they speak.

### Echo cancellation

On speakerphones and some phone lines the agent's voice comes back in the user's audio, and the agent interrupts or answers itself. Browsers cancel this echo, phone networks often don't. `enable_echo_cancellation` removes it before the model hears it:

```python
await session.start(agent=MyAgent(), room=ctx.room)
fishaudio.enable_echo_cancellation(session)
await session.generate_reply(instructions="Greet the user.")
```

Call it before the agent speaks. If the agent greets the user in `on_enter`, call it there, with `self.session`. It works with any model.

- A line without echo is left alone, once the agent has spoken for two to three seconds. Until then, and on a line that echoes, a user who talks over the agent can lose words, unless they are much louder than the echo.
- An echo is found when it is up to 1.5 seconds late.
- Only the agent's voice is removed, not background noise or other people.
- Noise cancellation on the room input runs first and alters the echo, which makes it harder to remove.

### Realtime API

`fishaudio.realtime.RealtimeModel` runs a conversation on Fish Audio's Realtime API, a speech-to-speech model that listens, thinks and speaks by itself:

```python
from livekit.agents import AgentSession
from livekit.plugins import fishaudio

session = AgentSession(
    llm=fishaudio.realtime.RealtimeModel(),
)
```

No `stt`, `llm`, `tts`, `vad` or turn detector is needed. Instructions and tools work as with any realtime model. Pass `voice` to use a Fish Audio voice ID. Pass `language` with a BCP-47 tag, such as `"ja"` or `"es-MX"`, to set the language the model replies in. Left out, the model chooses, and tends to reply in the language of its instructions.
