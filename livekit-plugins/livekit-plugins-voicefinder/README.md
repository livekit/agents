# Voicefinder plugin for LiveKit Agents

Support for text-to-speech with [Voicefinder](https://voicefinder.io/) in LiveKit Agents.

Voicefinder's Voyager 1 model has 800+ voices in 55+ languages and accents, emotion tags such as `[cheerful]` or `[whispers]` and plain-language read direction. Every clip carries an AudioSeal watermark and C2PA Content Credentials.

See the [Voicefinder API docs](https://voicefinder.io/en/developers/docs) for the API, models and voices.

## Installation

```bash
pip install livekit-plugins-voicefinder
```

## Pre-requisites

You'll need an API key from Voicefinder. It can be set as an environment variable: `VOICEFINDER_API_KEY`. You can create one [here](https://voicefinder.io/app/developers).

## Usage

```python
from livekit.agents import AgentSession
from livekit.plugins import voicefinder

session = AgentSession(
    tts=voicefinder.TTS(
        voice="ece473e1-5f02-44b3-9042-3f25d79f6679",  # Abigail, English (United States)
        language="en",
    ),
    # ... stt, llm, etc.
)
```

For Spanish from Spain, for example, use `voice="369a0443-821d-4edb-b120-a99b77e239b5"` (Alba) and `language="es"`. List the voices, with their language, accent and styles, with `GET https://api.voicefinder.io/v1/voices` (free, it does not spend credits):

```bash
curl -H "xi-api-key: $VOICEFINDER_API_KEY" "https://api.voicefinder.io/v1/voices?language=es&page_size=100"
```

### Options

| Option | What it does |
|---|---|
| `voice` | `voice_id` from `GET /v1/voices` |
| `language` | Language of the text: `"en"`, `"es"`, `"pt-BR"`… (the accent comes from the voice) |
| `sample_rate` | 8000, 16000, 24000 (default), 44100 or 48000. 8 and 16 kHz are downsampled by the API, for telephony |
| `speed` | 0.85 to 1.25 (1.0 by default) |
| `style_id` | One of the voice's recorded styles (`styles` in `GET /v1/voices`) |
| `emotion_intensity` | How strongly tags like `[excited]` come through, 1 to 6 |
| `instruct` | A read-style hint in plain words, up to 100 characters |

All of them can be changed with `update_options()`. Emotion tags go in the text at the start of a sentence (`[cheerful] Your order shipped today.`) and are not read aloud.

## Latency

This plugin uses Voicefinder's HTTP API, which renders and marks each request completely before it sends the first byte (the C2PA credentials are signed over the whole file). It is not a word-by-word streaming TTS: `AgentSession` sends the reply one sentence at a time, and the first audio of a turn plays once its first sentence has been rendered. Short first sentences keep that wait short.
