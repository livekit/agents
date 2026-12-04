# WellSaid Labs plugin for LiveKit Agents

Support for text-to-speech with [WellSaid Labs](https://wellsaidlabs.com) voice avatars.

See the [WellSaid Labs API docs](https://docs.wellsaidlabs.com) for the API reference and the voice
avatar catalog, and the [LiveKit Agents docs](https://docs.livekit.io/agents/) for how TTS plugins
fit into a voice agent.

## Installation

```bash
pip install livekit-plugins-wellsaid
```

## Pre-requisites

You'll need an API key with API access from WellSaid Labs.
Set it as an environment variable: `WELLSAID_API_KEY`.

## Usage

```python
from livekit.agents import AgentSession
from livekit.plugins import wellsaid

session = AgentSession(
    tts=wellsaid.TTS(speaker_id=3),
    # ... llm, stt, etc.
)
```

| Parameter | Default | Notes |
| --- | --- | --- |
| `speaker_id` | `3` | id of a WellSaid voice avatar; list them with `GET /v1/avatars` |
| `model` | avatar default | `"caruso"` or `"legacy"`, if the avatar supports it |
| `sample_rate` | `24000` | rate of the emitted audio; WellSaid's MP3 is decoded and resampled to it |
| `api_key` | `WELLSAID_API_KEY` | |
| `base_url` | `https://api.wellsaidlabs.com/v1` | |

`speaker_id` and `model` can be changed mid-session with `update_options()`.

WellSaid renders over HTTP and streams MP3 back, so this is a non-streaming TTS: `AgentSession`
splits the LLM output into sentences and renders each one as it is ready. A default API key accepts
up to 1,000 characters per request, so longer text is split at sentence or word boundaries and
rendered with consecutive requests.
