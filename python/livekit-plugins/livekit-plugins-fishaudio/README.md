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

### Converse (Duplex API)

`fishaudio.realtime.ConverseModel` runs a conversation on Fish Audio's [Duplex API](https://docs.fish.audio/features/duplex-api) with the Live 3 model. Fish Audio listens, detects turns and interruptions, and speaks. The `llm` you pass writes the replies, from the agent's instructions, chat context and tools:

```python
from livekit.agents import VoiceSession
from livekit.plugins import fishaudio

session = VoiceSession(
    llm=fishaudio.realtime.ConverseModel(
        llm="google/gemma-4-31b-it",  # a LiveKit Inference model, or any llm.LLM
    ),
)
```

No `stt`, `tts`, `vad` or turn detector is needed. Fish Audio decides what interrupts the agent and when the user's turn ends, so push-to-talk and other manual turn-taking are not supported.

Pass `session.say()` a string. With a realtime model and no `tts`, the framework refuses an async iterable ("say(stream) is not supported on a realtime model without a TTS"), and nothing is said.

Fish Audio reports how much of each reply the user heard. The plugin uses that receipt for later model requests. When the user interrupts, the session history may record an earlier estimate, a longer prefix already reported during speech, or no text at all. A request started before the receipt arrives can miss the final words.

During an agent change, Converse briefly queues incoming turns. If a main turn is waiting when the 200 ms wait expires, the session records the turn and emits a recoverable error without answering it. This can also happen after a standalone `ConverseSession.update_instructions()` call. Once the intended agent is ready, call `generate_reply()` if the question is still pending.

The agent speaks English unless you pass `language`, one of `en`, `zh`, `ja`, `es`, `pt`, `fr`, `de` or `ko`. Tell the `llm` in its instructions to reply in that language, and pick a `voice` that speaks it. Fish Audio transcribes the user.
