# BreezeBlue TTS plugin for LiveKit Agents

Use the [Breeze Developer API](https://docs.breezeblue.ai/) for text-to-speech in a LiveKit Agent.

## Quickstart

Install the `breezeblue` extra from a LiveKit Agents release that includes this plugin.

```sh
pip install 'livekit-agents[breezeblue]'
```

To try the plugin from source before a release, run this from the root of a checkout containing it.

```sh
python -m pip install ./livekit-plugins/livekit-plugins-breezeblue
```

Set `BREEZE_API_KEY` in the environment and pass a saved Breeze voice ID to your agent's TTS.

```python
from livekit.agents import AgentSession
from livekit.plugins import breezeblue

session = AgentSession(tts=breezeblue.TTS(voice="your-breeze-voice-id"))
```

## Model and voice settings

We recommend setting `model` to the Breeze model ID you want to use. New model IDs
can be used without upgrading the plugin. If omitted, Breeze uses its
[default model selection](https://docs.breezeblue.ai/guides/text-to-speech).

For multilingual models, explicitly set the target `language` (the API's
`language_code`), such as `"zh"` for Chinese:

```python
provider = breezeblue.TTS(
    voice="your-breeze-voice-id",
    model="breeze-tts-2-multilingual",
    language="zh",
)
```

- `instructions` is optional and defaults to `None`. Leave it unset to preserve
  a cloned voice's original style; set it when you want to guide emotion or delivery.
- `voice_settings=breezeblue.VoiceSettings(...)` accepts `guidance_scale`, plus
  HTTP-only `speed` and `volume`. Unset values use the API defaults.
- `max_characters` defaults to `1000`. HTTP rejects larger inputs. WebSocket
  starts a new turn when the client or server limit is reached.

Use `update_options()` to change `voice` or `instructions` for subsequent speech.
Set `instructions=""` to clear speaking instructions.

## Streaming options

HTTP is the default transport. By default, both transports synthesize streamed
LLM text sentence by sentence in an `AgentSession`, and stream the resulting audio.
Use a separate TTS instance for each session.

Set `transport="websocket"` to send sentences within a shared generation turn,
keeping audio flowing as the LLM produces text. Breeze handles sentence pauses.

`input_chunk_length_schedule=[120, 160, 250]` optionally submits 120 characters,
then 160, then chunks of 250. Remaining text is submitted at the end. Counts must
be positive integers no greater than `max_characters`. This option is WebSocket-only;
fixed character boundaries may split words and affect pronunciation.

```python
provider = breezeblue.TTS(
    voice="your-breeze-voice-id",
    transport="websocket",
)
```

See the [Breeze API documentation](https://docs.breezeblue.ai/) for provider details.
The [LiveKit BreezeBlue guide](https://docs.livekit.io/agents/models/tts/breezeblue/)
is pending publication with the plugin release.
