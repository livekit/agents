# Vartaloop plugin for LiveKit Agents

Support for [Vartaloop](https://vartaloop.ai/)'s Hinglish and Indian-language speech-to-text and text-to-speech in LiveKit Agents.

See the Vartaloop integration docs for [STT](https://docs.livekit.io/agents/models/stt/vartaloop/) and [TTS](https://docs.livekit.io/agents/models/tts/vartaloop/) for more information, and the [Vartaloop API reference](https://docs.vartaloop.ai) for the API and voices.

## Installation

```bash
pip install livekit-plugins-vartaloop
```

## Pre-requisites

You'll need an API key from Vartaloop. It can be set as an environment variable: `VARTALOOP_API_KEY`

Speech-to-text is in alpha and has keys of its own. If you use both, set that one as `VARTALOOP_STT_API_KEY`.

## Usage

```python
from livekit.agents import AgentSession
from livekit.plugins import vartaloop

session = AgentSession(
    stt=vartaloop.STT(language="hi"),
    tts=vartaloop.TTS(voice="saanvi"),
    # llm, vad, turn handling ...
)
```

### Speech-to-text

```python
stt = vartaloop.STT(language="hi", script="native", endpointing_ms=160)
```

- `language`: `hi` for Hindi and Hinglish (the default), `en` for English, `auto` for callers who may speak either.
- `script`: `native` writes Hindi in Devanagari and English in Latin letters, `roman` and `deva` write everything in one of them.
- `endpointing_ms`: the pause after which a final transcript is sent. At 160 ms it is there before the session's turn detection decides to answer. With `turn_detection="stt"` the same pause ends the turn, so use a longer one. With `turn_detection="manual"` use `0`: the whole turn then comes back as one transcript when you commit it.
- `expect`: `digits`, `amount`, `date` or `time` when that is what the agent has asked for; it decides how numbers are written. Change it during the call with `stt.update_options(expect="digits")`.
- `verbatim`: keep numbers as words.

Audio is sent at the rate it comes in and is resampled on the server, so nothing waits in a resampler. If the connection breaks, the words that no final transcript has covered yet are sent again on the next one.

### Text-to-speech

```python
tts = vartaloop.TTS(voice="saanvi", expression="neutral", digits="auto")
```

Every option (`voice`, `expression`, `digits`, `speed`, `temperature`, `seed`, `postfx`, `profile`, `roman_hindi`, `raw`) can be changed mid-session with `tts.update_options(...)`; it applies from the next sentence without reconnecting.

`sample_rate` is 24000 by default; 16000 and 8000 are resampled on the server.
