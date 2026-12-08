# Wittify plugin for LiveKit Agents

Support for streaming speech synthesis with [Wittify](https://wittify.ai) TTS,
built first for Saudi (Najdi) Arabic and also multilingual.

### Languages

- **Saudi Arabic (Najdi dialect)**: the main language
- Also: Burmese, Chinese, Danish, Dutch, English, Finnish, French, German,
  Greek, Polish, Portuguese, Russian, Spanish

There is no language setting: write the text in the language you want spoken.

## Installation

```bash
pip install livekit-plugins-wittify
```

Or with the LiveKit Agents extra:

```bash
uv add "livekit-agents[wittify]"
```

## Pre-requisites

You'll need a Wittify TTS API key. Create one at
https://app.wittify.ai/en/api-management/api-keys, then set it as an
environment variable:

```bash
export WITTIFY_TTS_API_KEY="..."
```

## Usage

```python
from livekit.agents import AgentSession
from livekit.plugins import wittify

session = AgentSession(
    tts=wittify.TTS(voice="saud"),
    # ... stt, llm, vad
)
```

Leave `voice` out to use the server's default voice (`saud`). Once a connection
is open, `tts.server_voices` lists the voices your key can use.

A voice name the server doesn't offer (a typo, say) is never replaced by a
different voice. It fails with a clear, non-retryable error that lists the
available voices: logged when the session starts (`prewarm()`), raised by
`await tts.wait_until_ready()`, and raised by every reply. To catch it at
startup, await `wait_until_ready()` before taking calls:

```python
tts = wittify.TTS(voice="saud")
await tts.wait_until_ready()  # raises if "saud" isn't one of your voices
```

### Voices

`abdulaziz`, `aljawhara`, `asmaa_saeed`, `baraa`, `danah`, `jawaher`, `kadi`,
`maha`, `muhannad`, `raghad`, `rakan`, `reem`, `saud` (default), `yazeed`

Change the voice mid-session without reconnecting:

```python
tts.update_options(voice="...")
```

### Options

| Option | Default | What it does |
| --- | --- | --- |
| `voice` | server default (`saud`) | The voice to speak with. |
| `api_key` | `$WITTIFY_TTS_API_KEY` | Your API key. |
| `base_url` | `$WITTIFY_TTS_URL`, else `wss://api.wittify.ai/tts` | The endpoint to connect to. |
| `sample_rate` | `48000` | Output rate in Hz; must match what the endpoint streams. |
| `first_chunk_min_chars` | `20` | See [How it works](#how-it-works). |
| `batch_chars` | `150` | See [How it works](#how-it-works). |

## How it works

`stream()` and `synthesize()` both use one authenticated WebSocket
(`wss://api.wittify.ai/tts`) and receive 16-bit mono PCM frames as
they are rendered, so playback starts at the first frame.

`stream()` cuts the LLM reply into requests while it is still being written:

- While the first sentence is still arriving, the first request is sent at the
  first comma, semicolon or colon (Latin or Arabic: `,` `;` `:` `،` `؛`) at least
  `first_chunk_min_chars` characters in. Arabic replies often open with one long
  comma-joined sentence, and this starts audio without waiting for all of it.
- Later sentences are batched into requests of at least `batch_chars`
  characters, which gives the model more context for natural prosody.
- Requests are pipelined on the same socket: the server renders the next one
  while the current one is playing.

Connections are pooled and kept warm between turns, and a dropped connection is
replaced in the background, so a turn rarely pays for a new handshake.
