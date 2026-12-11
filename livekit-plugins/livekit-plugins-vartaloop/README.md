# Vartaloop plugin for LiveKit Agents

Support for [Vartaloop](https://vartaloop.ai/)'s Hinglish and Indian-language text-to-speech in LiveKit Agents.

See the [Vartaloop integration docs](https://docs.livekit.io/agents/models/tts/vartaloop/) for more information, and the [Vartaloop API reference](https://docs.vartaloop.ai) for the API and voices.

## Installation

```bash
pip install livekit-plugins-vartaloop
```

## Pre-requisites

You'll need an API key from Vartaloop. It can be set as an environment variable: `VARTALOOP_API_KEY`

## Usage

```python
from livekit.plugins import vartaloop

tts = vartaloop.TTS(voice="saanvi", expression="neutral", digits="auto")
```

Every option (`voice`, `expression`, `digits`, `speed`, `temperature`, `seed`, `postfx`, `profile`, `roman_hindi`, `raw`) can be changed mid-session with `tts.update_options(...)`; it applies from the next sentence without reconnecting.

### Expressive voices

Voices starting with `hx_` (Hinglish v5 Expressive, for example `hx_bela` and `hx_sahil`) and `x_` (English (US) Expressive, for example `x_becca` and `x_stanley`) take direction inside the text: a mood around words (`<warm> … </warm>`, `<whispers> … </whispers>`), a sound at a point (`<laughs>`, `<sighs>`) or a pause (`<pause>`). Ask the LLM to write them and they are spoken, never read aloud.

```python
tts = vartaloop.TTS(voice="hx_bela", digits="en")
```

The plugin keeps a mood going when the agent's reply is cut into sentences, and never sends a tag on its own. On these voices `expression` becomes a mood around every sentence that has none (`excited`, `sad`, `whisper`, or any of the 82 moods such as `warm` or `reassuring`). On the other voices the tags are removed before synthesis. See the [Hinglish v5 Expressive](https://docs.vartaloop.ai/guides/expressive-hinglish/) and [English (US) Expressive](https://docs.vartaloop.ai/guides/expressive-english/) guides for every tag.
