# PyAI Hear and Speak for LiveKit Agents

Use [PyAI](https://docs.pyai.com/guides/livekit-agents) for speech recognition
and synthesis in a Python voice agent. You can use either provider on its own.

```sh
uv add "livekit-agents[pyai]"
```

Create a server-side [PyAI API key](https://console.pyai.com/keys) and set
`PYAI_API_KEY` in the agent worker environment. Grant `hear:stream` for streaming,
`hear:transcribe` for recorded audio and `speak:synthesize` for synthesis.
PyAI meters usage on your PyAI account.

Pass the providers to your existing session alongside your language model and VAD.

```python
from livekit.agents import AgentSession
from livekit.plugins import pyai

session = AgentSession(
    stt=pyai.STT(),
    llm=llm,
    tts=pyai.TTS(voice="stock_emma_en_gb"),
    vad=vad,
)
```

Hear detects the language by default. Set `pyai.STT(language="en")` to supply
a hint. Hear accepts a continuous stream of audio or a recorded buffer via
`recognize()`. Speak accepts complete text segments and sends back mono PCM
audio at 24 kHz by default.
