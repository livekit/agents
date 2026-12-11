# Typecast plugin for LiveKit Agents

Generate speech with [Typecast](https://typecast.ai/docs).
See the [Typecast TTS docs](https://docs.livekit.io/agents/models/tts/typecast/) once the integration is released.

## Installation

```bash
pip install "livekit-agents[typecast]"
export TYPECAST_API_KEY="your-api-key"
```

The plugin requires LiveKit Agents 1.9.1 or later and defaults to `ssfm-v31`.
Use the [voice catalog](https://typecast.ai/docs/api-reference/voices/list-voices) to find a voice that supports your model.
See the [Typecast streaming API reference](https://typecast.ai/docs/api-reference/text-to-speech/streaming-with-timestamps) for synthesis options and timestamp support.
