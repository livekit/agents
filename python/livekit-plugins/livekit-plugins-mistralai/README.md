# Mistral AI Plugin for LiveKit Agents

Support for Mistral AI STT, TTS, and LLM services.

## Installation

```bash
pip install livekit-plugins-mistralai
```

## Pre-requisites

You'll need an API key from Mistral AI. It can be set as an environment variable:

```bash
export MISTRAL_API_KEY=your_api_key_here
```

## Usage

### Speech-to-Text (STT)

#### Offline transcription

```python
from livekit.plugins import mistralai

# Default model is realtime `voxtral-mini-transcribe-realtime-3`; pass a batch model for offline transcription
stt = mistralai.STT(model="voxtral-mini-transcribe-3")

# With context biasing and speaker diarization
stt = mistralai.STT(
    model="voxtral-small-transcribe-3-1",
    context_bias=["LiveKit", "Voxtral", "Mistral"],
    diarize=True,
)
```

#### Realtime streaming transcription

Voxtral 3 (`voxtral-mini-transcribe-realtime-3` / `voxtral-mini-transcribe-realtime-3-1`) streams
interim transcripts over a WebSocket connection with server-side turn detection enabled by default
(tunable via `turn_detection` or updated mid-session with `await stt.update_turn_detection(...)`).

To disable server-side turn detection, pass `turn_detection=None` (e.g. when your `AgentSession`
uses its own client-side VAD or manual turn control) or pass a `vad` instance directly to
`mistralai.STT(vad=...)` (which disables server-side turn detection and flushes when the supplied
VAD detects end of speech; no default VAD is bundled).

```python
from livekit.plugins import mistralai, silero

# Server-side turn detection with server defaults (default model)
stt = mistralai.STT(language="en")

# Tuned server-side turn detection
stt = mistralai.STT(
    model="voxtral-mini-transcribe-realtime-3-1",
    turn_detection={"min_silence_ms": 400, "end_timeout_ms": 1500},
)

# Without server-side turn detection (driven by AgentSession VAD or manual flush())
stt = mistralai.STT(turn_detection=None)

# With a user-supplied VAD run by the plugin (automatically disables server-side turn detection)
stt = mistralai.STT(vad=silero.VAD.load())

# With speaker diarization (disables server-side turn detection)
stt = mistralai.STT(
    model="voxtral-mini-transcribe-realtime-3-1",
    diarize=True,
)
```

### Text-to-Speech (TTS)

The Voxtral 3 model (`voxtral-mini-tts-3`) is the default and streams PCM speech over the realtime
WebSocket API (`use_realtime=True`) as text is generated, using a pool of reused connections.

```python
from livekit.plugins import mistralai

# Using a built-in voice (supports Voxtral 3 multilingual `voice_<n>` voices and legacy voices)
tts = mistralai.TTS(voice="voice_447")  # Margaret, en-US

# Using expressiveness (1–5) and IPA pronunciation hints
tts = mistralai.TTS(
    model="voxtral-mini-tts-3-1",
    voice="voice_3141",
    expressiveness=3,
    phoneme_hints={"tomato": ["t", "ə", "m", "ɑ", "t", "oʊ"]},
)

# Using zero-shot voice cloning
import base64
ref_audio_b64 = base64.b64encode(open("sample.mp3", "rb").read()).decode()
tts = mistralai.TTS(ref_audio=ref_audio_b64)

# Synthesize over HTTP instead of the realtime WebSocket
tts = mistralai.TTS(use_realtime=False, response_format="mp3")
```

### LLM

```python
from livekit.plugins import mistralai

llm = mistralai.LLM()

# With all available options
llm = mistralai.LLM(
    model="mistral-large-latest",
    temperature=0.7,
    top_p=0.9,
    max_completion_tokens=150,
    presence_penalty=0.1,
    frequency_penalty=0.1,
    random_seed=42,
    tool_choice="auto",
)

# With provider tools
agent = Agent(
    llm=llm,
    tools=[
        mistralai.tools.WebSearch(),
        mistralai.tools.CodeInterpreter(),
        mistralai.tools.DocumentLibrary(library_ids=["<your-library-id>"]),
        mistralai.tools.Connector(connector_id="<your_connector_id>")
    ]
)
```
