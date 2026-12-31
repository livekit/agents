# FonadaLabs plugin for LiveKit Agents

A LiveKit Agents plugin for the FonadaLabs voice AI APIs:

- **TTS** — Klone V3 Flash (streaming)
- **STT / ASR** — Komet latest (default), Komet v4 and Kapture 3.1

More information is available in the docs for the [STT](https://docs.livekit.io/agents/integrations/stt/fonadalabs/) and [TTS](https://docs.livekit.io/agents/integrations/tts/fonadalabs/) integrations.

## Features

- ⚡ **Low-latency streaming TTS**: Klone V3 Flash streams 24 kHz PCM over a pooled WebSocket and starts speaking as soon as the first sentence of the LLM reply is complete
- 🎙️ **Voice Arena voices**: pick any voice by its `share_id`
- 🇮🇳 **Indian languages**: 12 TTS languages, 11 ASR languages, with automatic language detection
- 🎛️ **Style control**: `instruct` (e.g. `"calm, friendly"`), `num_step`, `speed`
- 🔒 **Secure**: API key sent as a `Bearer` header

## Installation

```bash
pip install livekit-plugins-fonadalabs
```

## Pre-requisites

You'll need an API key from FonadaLabs (https://fonadalabs.ai). Set it as an environment variable: `FONADALABS_API_KEY`.

## Usage

```python
from livekit.agents import Agent
from livekit.plugins import fonadalabs, openai, silero

agent = Agent(
    instructions="You are a helpful voice assistant.",
    stt=fonadalabs.STT(model="komet_v4", language="hi"),
    llm=openai.LLM(model="gpt-4o-mini"),
    tts=fonadalabs.TTS(
        model="klone_v3_flash",
        language="Hindi",
        share_id="UFNPsnEd",  # Voice Arena share_id
    ),
    vad=silero.VAD.load(),
)
```

## Text-to-Speech

| Model | Transport | Languages | Notes |
|---|---|---|---|
| `klone_v3_flash` | WebSocket `wss://api.fonada.ai/v1/text-to-speech/ws` | 12 | Streaming, lowest latency |

### Parameters

| Argument | Description |
|---|---|
| `share_id` | **Required.** Voice Arena `share_id` of the voice (8 characters, e.g. `"UFNPsnEd"`). Voice names are not accepted |
| `model` | `"klone_v3_flash"` (default) |
| `language` | ISO code, display name or tag (`"hi"` / `"Hindi"` / `"hi-IN"`) |
| `instruct` | Style hint, e.g. `"calm, friendly"` |
| `num_step` | Generation steps, 8–64 (server default 32) |
| `speed` | 0.25–4.0 |
| `tokenizer` | Sentence tokenizer for streamed text (default: `tokenize.blingfire.SentenceTokenizer`) |

Find a voice in Voice Arena and copy its `share_id`. An unknown `share_id` fails with `404 voice_not_found`.

Streamed text is split into sentences: the first sentence is sent on its own so audio starts early, and the rest are batched into a few larger requests.

### Klone V3 Flash languages

| Code | Language | Code | Language |
|---|---|---|---|
| `bn` | Bengali | `mr` | Marathi |
| `en` | English | `or` | Odia |
| `gu` | Gujarati | `pa` | Punjabi |
| `hi` | Hindi | `ta` | Tamil |
| `kn` | Kannada | `te` | Telugu |
| `ml` | Malayalam | `ur` | Urdu |

## Speech-to-Text

| Model | Endpoint | Languages |
|---|---|---|
| `komet_latest` — always the newest Komet model, chosen by the server (default) | `POST https://api.fonada.ai/v1/speech-to-text` | 11 + `auto` |
| `komet_v4` — Komet v4 | `POST https://api.fonada.ai/v1/speech-to-text` | 11 + `auto` |
| `kapture_v3_1` — Kapture 3.1 | `POST https://api.fonada.ai/v1/speech-to-text` | 11 + `auto` |

Recognition is VAD-buffered: LiveKit collects each utterance (using Silero VAD) and the plugin transcribes it with a single request.

### Parameters

| Argument | Description |
|---|---|
| `model` | `"komet_latest"` (default), `"komet_v4"` or `"kapture_v3_1"`. `komet_latest` picks up new models without a code change; pin `komet_v4` for fixed results |
| `language` | ISO code, display name or tag (`"hi"` / `"Hindi"` / `"hi-IN"`), or `"auto"` to detect the spoken language |
| `mode` | `"native"` (default): every word in the language's own script. `"codemix"`: English words stay in Latin script (every language except English, plus `auto`, on Komet; Hindi, Tamil, Telugu and `auto` only on Kapture 3.1) |
| `hotwords` | Names or terms to favour when spoken, up to 500. Write them in the script they should appear in |
| `hotword_boost` | How strongly to favour `hotwords`, 0–20 (server default 3). Keep it near 3 |
| `fallback_language` | Language to use when `language="auto"` is not confident |

```python
stt = fonadalabs.STT(
    language="auto", fallback_language="hi", mode="codemix", hotwords=["गर्वित शर्मा"]
)
```

### STT languages

| Code | Language | Code | Language |
|---|---|---|---|
| `en` | English | `mr` | Marathi |
| `bn` | Bengali | `or` | Odia |
| `gu` | Gujarati | `pa` | Punjabi |
| `hi` | Hindi | `ta` | Tamil |
| `kn` | Kannada | `te` | Telugu |
| `ml` | Malayalam | | |

## Documentation

- LiveKit docs: [STT](https://docs.livekit.io/agents/integrations/stt/fonadalabs/), [TTS](https://docs.livekit.io/agents/integrations/tts/fonadalabs/)
- Klone V3 Flash: https://fonadalabs.ai/docs/text-to-speech/klone-v3-flash
- Komet v4: https://fonadalabs.ai/docs/speech-to-text/komet-v4
- Kapture 3.1: https://fonadalabs.ai/docs/speech-to-text/kapture-v3-1
