# OpenAI plugin for LiveKit Agents

Support for OpenAI Realtime API, Responses API, Decisions API, LLM, TTS, and STT APIs.

Also includes support for a large number of OpenAI-compatible APIs including [Azure OpenAI](https://docs.livekit.io/agents/integrations/llm/azure-openai/), [Cerebras](https://docs.livekit.io/agents/integrations/cerebras/), [Fireworks](https://docs.livekit.io/agents/integrations/llm/fireworks/), [Perplexity](https://docs.livekit.io/agents/integrations/llm/perplexity/), [Telnyx](https://docs.livekit.io/agents/integrations/llm/telnyx/), [xAI](https://docs.livekit.io/agents/integrations/llm/xai/), [Ollama](https://docs.livekit.io/agents/integrations/llm/ollama/), [DeepSeek](https://docs.livekit.io/agents/integrations/llm/deepseek/), [SambaNova](https://docs.livekit.io/agents/integrations/llm/sambanova/), and [GMI Cloud](https://docs.gmicloud.ai/inference-engine/api-reference/llm-api-reference).

See [https://docs.livekit.io/agents/integrations/openai/](https://docs.livekit.io/agents/integrations/openai/) for more information.

## Installation

```bash
pip install livekit-plugins-openai
```

## Pre-requisites

You'll need an API key from OpenAI. It can be set as an environment variable: `OPENAI_API_KEY`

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
