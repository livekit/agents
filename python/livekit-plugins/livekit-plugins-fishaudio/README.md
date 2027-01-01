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
from livekit.agents import VoiceSession
from livekit.plugins import fishaudio

# Basic usage with env-based credentials
tts = fishaudio.TTS()

session = VoiceSession(
    tts=tts,
    # ... stt, llm, etc.
)
```

### Speech-to-text

`fishaudio.STT` streams audio to Fish Audio's realtime ASR. It works with LiveKit's turn detection:

```python
from livekit.agents import VoiceSession
from livekit.plugins import fishaudio

session = VoiceSession(
    stt=fishaudio.STT(),
    # ... llm, tts, vad, etc.
)
```

Fish Audio can also detect the end of each user turn itself:

```python
from livekit.agents import VoiceSession
from livekit.plugins import fishaudio

session = VoiceSession(
    stt=fishaudio.STT(),
    turn_handling={"turn_detection": "stt"},
    # ... llm, tts, etc.
)
```

Use the default `STT(turn_detection_mode="auto")` or `"vad"` with either setup. For push-to-talk, pass `STT(turn_detection_mode="manual")` and `turn_handling={"push_to_talk": True}`. Fish Audio then ends the user's turn when `end()` is called on the turn that `session.start_user_turn()` returned. `"manual"` doesn't work with the session's VAD or turn detector, which don't tell Fish Audio that a turn ended.

Use one `STT` per conversation, also inside a `FallbackAdapter`. Sessions that share one share their keyterms too: the last ones set apply to all.
