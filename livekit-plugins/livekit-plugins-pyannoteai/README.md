# pyannoteAI plugin for LiveKit Agents

Real-time speaker diarization for any STT, using [pyannoteAI](https://www.pyannote.ai) Live-1.

See the [speaker diarization documentation](https://docs.livekit.io/agents/models/stt/diarization/) for more information.

## Installation

```bash
pip install livekit-plugins-pyannoteai
```

## Pre-requisites

You'll need an API key from the [pyannoteAI dashboard](https://dashboard.pyannote.ai). It can be set as an environment variable: `PYANNOTE_API_KEY`

## Usage

Wrap any STT in `DiarizationAdapter`. Live-1 decides who is speaking, and the wrapped STT
transcribes one speaker's turn at a time, so it doesn't need diarization of its own. Every final
transcript carries a `speaker_id` such as `SPEAKER_00`.

To focus the agent on the primary speaker, wrap the adapter in `MultiSpeakerAdapter`:

```python
from livekit.agents import AgentSession, TurnHandlingOptions, inference, stt
from livekit.plugins import pyannoteai

session = AgentSession(
    stt=stt.MultiSpeakerAdapter(
        stt=pyannoteai.DiarizationAdapter(
            stt=inference.STT(model="deepgram/nova-3", language="en"),
        ),
        background_format="[Background speaker {speaker_id}] {text}",
    ),
    turn_handling=TurnHandlingOptions(turn_detection=inference.TurnDetector()),
    # ... llm, tts, etc.
)
```

Use a turn detector or VAD for turn detection, not `turn_detection="stt"`: the adapter signals the
end of speech before the turn's transcript is ready. The adapter emits final transcripts only, one
per speaker turn.

See [`pyannoteai_multi_speaker.py`](https://github.com/livekit/agents/blob/main/examples/voice_agents/pyannoteai_multi_speaker.py) for a
complete agent.
