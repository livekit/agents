# OpenAI plugin for LiveKit Agents

Support for OpenAI Realtime API, Responses API, Decisions API, LLM, TTS, and STT APIs.

Also includes support for a large number of OpenAI-compatible APIs including [Azure OpenAI](https://docs.livekit.io/agents/integrations/llm/azure-openai/), [Cerebras](https://docs.livekit.io/agents/integrations/cerebras/), [Fireworks](https://docs.livekit.io/agents/integrations/llm/fireworks/), [Perplexity](https://docs.livekit.io/agents/integrations/llm/perplexity/), [Telnyx](https://docs.livekit.io/agents/integrations/llm/telnyx/), [xAI](https://docs.livekit.io/agents/integrations/llm/xai/), [Ollama](https://docs.livekit.io/agents/integrations/llm/ollama/), [DeepSeek](https://docs.livekit.io/agents/integrations/llm/deepseek/), and [SambaNova](https://docs.livekit.io/agents/integrations/llm/sambanova/).

See [https://docs.livekit.io/agents/integrations/openai/](https://docs.livekit.io/agents/integrations/openai/) for more information.

## Installation

```bash
pip install livekit-plugins-openai
```

## Pre-requisites

You'll need an API key from OpenAI. It can be set as an environment variable: `OPENAI_API_KEY`

## Jarbird

Jarbird is an OpenAI-compatible router. Point `base_url` at it and use your Jarbird key:

```python
import os

from livekit.plugins import openai

llm = openai.LLM(
    base_url="https://jarbird.com/api/v1",
    api_key=os.environ["JARBIRD_API_KEY"],
    model="anthropic/claude-sonnet-5.6",
)
```

Ordinary relays can see non-ZDR prompts. Setting `provider.zdr: true` pins sensitive calls to OpenRouter. See https://jarbird.com/safety/.

## Text to speech

[OpenAI retires its Speech API models on January 6, 2027](https://developers.openai.com/api/docs/deprecations).
On hosted OpenAI, `openai.TTS()` now uses `gpt-realtime-2.1-mini` and logs a
migration warning. Selecting a retiring model raises `ValueError`.
To use Realtime without the warning, set the model explicitly.

```python
from livekit.plugins import openai

tts = openai.TTS(model="gpt-realtime-2.1-mini")
```

Realtime may rephrase the input. Check your voice and speed settings before
migrating. Use `synthesize(text)` for complete text or `stream()` for incremental
input. Each stream sends sentences over one WebSocket. Call `end_input()` to
send the remaining text and finish the stream.

Azure and custom endpoints keep the HTTP Speech API default.
