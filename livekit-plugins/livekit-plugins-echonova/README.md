# EchoNova plugin for LiveKit Agents

Support for [EchoNova](https://echonova.ai/)'s Arabic-first speech-to-text and
text-to-speech in LiveKit Agents: Modern Standard Arabic, Arabic dialects and English,
including Arabic–English code-switching.

More information is available in the docs for the
[STT](https://docs.livekit.io/agents/models/stt/echonova/) and
[TTS](https://docs.livekit.io/agents/models/tts/echonova/) integrations.

## Installation

```bash
pip install "livekit-agents[echonova]"
```

## Pre-requisites

You'll need an API key from EchoNova. Set it as an environment variable:
`ECHONOVA_API_KEY`.

## Usage

```python
from livekit.agents import AgentSession, inference
from livekit.plugins import echonova, silero

session = AgentSession(
    stt=echonova.STT(language="auto"),
    llm=inference.LLM("openai/gpt-4.1-mini"),
    tts=echonova.TTS(voice="<voice id>"),
    vad=silero.VAD.load(),
    turn_handling={"endpointing": {"min_delay": 0.8}},
)
```

EchoNova returns one final transcript per segment and does no voice activity
detection on the server, so use a VAD, optionally with LiveKit's turn detector.
`turn_detection="stt"` is not supported. A transcript arrives about 0.6 seconds after
the turn ends, so a minimum endpointing delay of about 0.8 seconds keeps a pause
mid-sentence from splitting the turn.

The voice sets the dialect. List the available voices with `await tts.list_voices()`.
