# BreezeBlue TTS plugin for LiveKit Agents

Stream text from your agent to [Breeze TTS 2.6](https://docs.breezeblue.ai/guides/bidirectional-text-to-speech)
and play speech as it arrives. The plugin excludes synthesized turns from Breeze's
user-facing history.

## Quickstart

Install the `breezeblue` extra from a LiveKit Agents release that includes the plugin.

```sh
pip install 'livekit-agents[breezeblue]'
```

To try an unreleased version, run `python -m pip install ./livekit-plugins/livekit-plugins-breezeblue`
from the root of a checkout containing the plugin.

Set `BREEZE_API_KEY` to your [Breeze API key](https://breezeblue.ai/app/developer/api-keys)
and pass a saved voice ID.

```python
from livekit.agents import AgentSession
from livekit.plugins import breezeblue

session = AgentSession(tts=breezeblue.TTS(voice="your-breeze-voice-id"))
```

## Voice and model

- `model` defaults to `"breeze-tts-2.6"`, currently the only model supported by
  the bidirectional endpoint.
- `language` provides an optional language hint, such as `"en"` or `"zh"`.
- Leave `instructions` unset to use the saved voice's original speaking style.
  Set it to guide emotion or delivery.
- `voice_settings=breezeblue.VoiceSettings(speed=1.1, volume=1.0)` adjusts speech
  rate and volume.

Call `update_options()` to change the voice or instructions for subsequent speech.
Set `instructions=""` to clear the speaking style.

Both streaming and complete text use the same WebSocket API. Breeze decides when
it has enough context to start speaking. Long replies continue in a new turn
near the service's 2,000-character limit, preferring word boundaries.
