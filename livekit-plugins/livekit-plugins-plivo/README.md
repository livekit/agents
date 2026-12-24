# Plivo plugin for LiveKit Agents

Support for [Plivo](https://www.plivo.com/)'s voice AI models in LiveKit Agents.

Refer [TTS](https://docs.livekit.io/agents/models/tts/plugins/plivo/) integration docs for further details.

## Installation

```bash
pip install livekit-plugins-plivo
```

## Pre-requisites

You'll need an auth ID and an auth token from Plivo. They can be set as environment variables: `PLIVO_AUTH_ID` and `PLIVO_AUTH_TOKEN`

## Speech-to-text

`plivo.STT` transcribes a live stream (interim and final results, voice activity events) and
recorded audio.

```python
from livekit.plugins import plivo

session = AgentSession(
    stt=plivo.STT(language="en"),  # or a list of up to 4: ["en", "hi"]
    # llm, tts, ...
)
```

The model defaults to `mayna-v1`. `keyterms=["Siobhan"]` boosts words to expect, such as names.
With a language list, each final result splits its text by language in `source_languages` and
`source_texts`. Speaker diarization is not supported, and the word times of a stream are estimates.
