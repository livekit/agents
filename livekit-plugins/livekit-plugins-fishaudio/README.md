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

With `turn_detection="stt"`, Fish Audio is also told when the agent is speaking. A short "mm-hm" or "yeah" from the user then doesn't end the agent's reply. If the user wants to take over, as with "wait, stop", the agent stops. Fish Audio [tells the caller's voice from other voices](https://docs.fish.audio/developer-guide/sdk-guide/cookbook/realtime-voice-agent), so someone else saying "stop" may not stop the agent. Fish Audio tells an "mm-hm" from an interruption only with `STT(turn_detection_mode="auto")`, the default. How soon the agent stops depends on the session's interruption settings and its echo cancellation warm-up. Once the LLM's output before a tool call has ended and played, the agent doesn't count as speaking while the same reply waits for the tool and prepares what comes next, because a short "yeah" may be an answer. This needs no setup, but covers only the first session started in a job.

`AgentSession` uses a VAD unless you turn it off, and the VAD pauses the agent after 0.5 seconds of user speech. The agent then goes quiet for 2 to 3 seconds after a longer "mm-hm" and continues where it stopped. If the session's audio output can't pause, the reply ends instead. To let the agent talk on without that pause, pass `vad=None`. It then stops for a real interruption when its first words are transcribed, or all of them with `interim_results=False`. That is a little later than with the VAD.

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

The agent speaks English unless you pass `language`, one of `en`, `zh`, `ja`, `es`, `pt`, `fr`, `de` or `ko`. Tell the `llm` in its instructions to reply in that language, and pick a `voice` that speaks it. The user is transcribed in whatever language they speak.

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
