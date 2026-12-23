# Voicemaker plugin for LiveKit Agents

Support for voice synthesis with [Voicemaker](https://voicemaker.in/) in LiveKit Agents.

See the [Voicemaker TTS docs](https://docs.livekit.io/agents/models/tts/voicemaker/) for more information.

## Installation

```bash
pip install livekit-plugins-voicemaker
```

## Pre-requisites

You'll need an API key from Voicemaker. It can be set as an environment variable: `VOICEMAKER_API_KEY`. You can get it from [here](https://developer.voicemaker.in/user/apikeys).

## Usage

```python
from livekit.agents import AgentSession
from livekit.plugins import voicemaker

session = AgentSession(
    tts=voicemaker.TTS(voice_id="ai3-Jony"),
    # ... stt, llm, etc.
)
```

Some voices come in several models, for example ProPlus voices:

```python
tts = voicemaker.TTS(voice_id="proplus-Richard", model="turbo")
```

Multilingual voices such as ProPlus find the language from the text. Set `language` to choose it:

```python
tts = voicemaker.TTS(voice_id="proplus-Richard", model="turbo", language="fr-FR")
```
