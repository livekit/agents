# Klassifier plugin for LiveKit Agents

Support for speech to text and text to speech with [Klassifier](https://klassifier.com).

- `klassifier.STT`: batch recognition (file transcription) and streaming recognition
  (live transcription with interim and final transcripts).
- `klassifier.TTS`: speech synthesis; audio plays as it arrives.

See [https://docs.livekit.io/agents/](https://docs.livekit.io/agents/) for more information
about LiveKit Agents.

## Installation

```bash
pip install livekit-plugins-klassifier
```

## Pre-requisites

You'll need an API key from Klassifier (API keys page of your account). It can be set as
an environment variable: `KLASSIFIER_API_KEY`, or passed as `api_key=`.

## Usage

```python
from livekit.agents import AgentSession
from livekit.plugins import klassifier, openai, silero

session = AgentSession(
    vad=silero.VAD.load(),
    stt=klassifier.STT(language="en"),
    llm=openai.LLM(model="gpt-4o-mini"),
    tts=klassifier.TTS(voice="sarah", language="en-US"),
)
```

A complete agent is in [examples/voice_agent.py](examples/voice_agent.py).

### STT

```python
stt = klassifier.STT(
    language="tr",  # spoken language code: "en", "tr", "ar", ...
    model="large-v2",  # model of batch (file) transcription
    use_vad=True,  # streaming: the server skips silence
    multilingual=False,  # streaming: detect language changes
)
```

- Streaming (`stt.stream()`, used by `AgentSession`) connects to Klassifier live
  transcription over Socket.IO (`wss://api.klassifier.com:9092`). Input audio is resampled
  to 16 kHz mono and sent in 100 ms chunks. Segments still being spoken arrive as
  `INTERIM_TRANSCRIPT`, completed ones as `FINAL_TRANSCRIPT`.
- Batch (`await stt.recognize(frames)`) posts the audio as WAV to
  `POST /klassifier/tts/file-transcribe`.

### TTS

```python
tts = klassifier.TTS(
    voice="sarah",  # voice name: "sarah", "john", "emily", ...
    language="en-US",  # target language code: "en-US", "tr-TR", ...
    tts_type="voicifier",  # engine of the voice
    speed=1.0,  # 0.8 (slower) to 1.2 (faster)
    sample_rate=24000,  # audio handed to LiveKit is resampled to this rate
)
```

Uses `POST /klassifier/tts/generate-stream`; the audio (WAV or MP3, depending on the voice)
is decoded while it streams in.

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
```

The tests run against local fakes; they make no network calls to Klassifier.
