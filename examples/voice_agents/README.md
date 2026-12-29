# Voice Agents Examples

This directory contains examples demonstrating various capabilities and integrations with the LiveKit Agents framework.

## Model Configuration

Most examples use **LiveKit Inference** by default, which provides a unified API for accessing STT, LLM, and TTS models:

```python
from livekit.agents import inference

session = AgentSession(
    stt=inference.STT("deepgram/nova-3"),
    llm=inference.LLM("google/gemma-4-31b-it"),  # low-latency gemma, hosted on LiveKit
    tts=inference.TTS("cartesia/sonic-3"),
)
```

**Note:** OpenAI Realtime and xAI Grok Voice models are available through `inference.RealtimeModel`, and OpenAI GPT-Live through `inference.DuplexModel(model="openai/gpt-live-1")`; use provider plugin classes for direct credentials or for other real-time models such as Amazon Nova Sonic.

## Table of Contents

### Getting Started

- [`basic_agent.py`](./basic_agent.py) - A fundamental voice agent with STT, turn detection, preemptive generation, and metrics collection; switch its LLM to `inference.responses.LLM` for OpenAI models over the Responses API

### Guardrails

- [`decision_guardrail.py`](./decision_guardrail.py) - Check user turns and agent sentences with a decision model, then block or steer the agent's replies

### MCP & External Integrations

- [`mcp/`](./mcp/) - Model Context Protocol (MCP) integration examples
  - [`mcp-agent.py`](./mcp/mcp-agent.py) - Connecting an agent to an MCP server
  - [`server.py`](./mcp/server.py) - MCP server example
- [`trueopen_customer_support/`](./trueopen_customer_support/) - Multi-turn English customer support voice agent using OpenAI-compatible TrueOpen LLM (`enable_thinking=False`) and chunked serialized Qwen3-TTS (`<= 200` chars / `<= 600` UTF-8 bytes) with Silero VAD barge-in

### RAG & Knowledge Management

- [`llamaindex-rag/`](./llamaindex-rag/) - RAG implementation with LlamaIndex
  - [`chat_engine.py`](./llamaindex-rag/chat_engine.py) - Chat engine integration
  - [`query_engine.py`](./llamaindex-rag/query_engine.py) - Query engine used as a function tool
  - [`retrieval.py`](./llamaindex-rag/retrieval.py) - Document retrieval

### Tracing & Error Handling

- [`otel_trace.py`](./otel_trace.py) - OpenTelemetry (OTLP) integration for conversation tracing

## Additional Resources

- [LiveKit Agents Documentation](https://docs.livekit.io/agents/)
- [Agents Starter Example](https://github.com/livekit-examples/agent-starter-python)
- [More Agents Examples](https://github.com/livekit-examples/python-agents-examples)
