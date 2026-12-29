# TrueOpen plugin for LiveKit Agents

Use Huihui Qwen3.8 27B for streaming chat and Qwen3-TTS 1.7B for speech.
Create a key in the [TrueOpen console](https://platform.trueopen.ai/) and
set `TRUEOPEN_API_KEY` in your agent environment.

Install from the repository root during review with
`uv pip install -e ./livekit-plugins/livekit-plugins-trueopen`.

```python
from livekit.agents import AgentSession
from livekit.plugins import trueopen

session = AgentSession(
    llm=trueopen.LLM(),
    tts=trueopen.TTS(voice="nova", speed=1.0),
)
```

Configure speech recognition separately for voice input. The TTS plugin accepts
complete text and returns mono 24 kHz PCM. It splits long input into sequential
requests of up to 200 characters and 600 UTF-8 bytes. Choose alloy, nova, echo,
fable, onyx or shimmer and a speed from 0.25 to 4.0.

[TrueOpen API documentation](https://platform.trueopen.ai/guides)
