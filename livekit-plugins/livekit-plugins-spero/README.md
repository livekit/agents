# Spero Audio plugin for LiveKit Agents

Support for speech-to-text (streaming WebSocket and batch REST) and text-to-speech with [Spero Audio](https://spero.audio).

See the [Spero Audio documentation](https://spero.audio/docs), [Speech-to-Text](https://spero.audio/speech-to-text), and [Text-to-Speech](https://spero.audio/text-to-speech) pages for API details.

## Installation

```bash
pip install livekit-plugins-spero
```

## Pre-requisites

Set your Spero Audio API key as the environment variable `SPERO_API_KEY`, or pass `api_key=...` directly.

## Usage

### Speech-to-Text (STT)

```python
from livekit.agents import AgentSession
from livekit.plugins import spero

session = AgentSession(
    stt=spero.STT(model="odesa-1-pro", language="en"),
    # ... llm, tts, vad, turn_handling, etc.
)
```

STT models: `odesa-1-pro` (default), `odesa-1-fast`, `odesa-1-mini`.
Supports 36 ISO language codes plus `"auto"`, `smart_format`, `transcription_mode` (`"verbatim"`, `"clean"`, `"verbatim_latin"`), and streaming VAD tuning (`vad_silence_ms`, `partial_ms`, `vad_rms`, `max_turn_s`). Both streaming (`stream()`) and batch REST (`recognize()`) are supported.

### Text-to-Speech (TTS)

```python
from livekit.agents import AgentSession
from livekit.plugins import spero

session = AgentSession(
    tts=spero.TTS(voice="spero-f1"),
    # ... stt, llm, vad, etc.
)
```

Public voices: `spero-f1` (female, US English, default) and `spero-m1` (male, US English).
Streaming synthesis returns 24 kHz mono 16-bit PCM chunks (`stream=True`, `response_format="pcm"`). File mode (`stream=False`) additionally supports `"mp3"`, `"wav"`, `"flac"`, `"opus"`, `"pcm"`, and `"ulaw"`, `speed` (`0.9`–`1.1`), and `sample_rate` (`8000`, `16000`, `24000`).

### Zero Data Retention

Pass `zero_data_retention=True` to `spero.STT(...)` or `spero.TTS(...)` to include the `X-Data-Retention: zero` header on all requests.
