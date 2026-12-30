# Moss plugin for LiveKit Agents

Use [Moss Inference](https://www.moss.dev/docs/inference/overview) as the LLM in your LiveKit
agents. Moss Inference is an OpenAI-compatible inference API built for real-time AI agents, and
this plugin connects an agent to its fastlane models.

## The models

The fastlane models are Moss's own low-latency models. They run on Moss GPUs and support tool
calls and structured output.

| Model | Notes |
| --- | --- |
| `moss/fastlane-beta` | fastlane-1.5, the newest model and the default for this plugin. |
| `moss/fastlane-1` | Time to first token under 200 ms on supported fast-lane workloads. |

See [Models](https://www.moss.dev/docs/inference/models) for details and pricing.

## Installation

```bash
pip install livekit-plugins-moss
```

## Pre-requisites

Sign up in the [Moss portal](https://portal.moss.dev), then get your credentials there:

1. Open **Configure → Connect** and copy the **Project ID**.
2. On the same page, select **Create a key** and copy it. The portal shows a key only once.

Export both in the shell that runs your agent:

```bash
export MOSS_PROJECT_ID=your_project_id
export MOSS_PROJECT_KEY=your_project_key
```

## Usage

`moss.LLM()` reads the credentials from the environment and uses `moss/fastlane-beta`:

```python
from livekit.agents import AgentSession
from livekit.plugins import moss

session = AgentSession(
    llm=moss.LLM(),
    # stt, tts, vad, ...
)
```

To use fastlane-1, pass its model id:

```python
llm = moss.LLM(model="moss/fastlane-1")
```

Credentials can also be passed as arguments:

```python
llm = moss.LLM(
    project_id="your_project_id",
    project_key="your_project_key",
)
```

Function tools on the agent are sent to the model with each request, so tool calling works the
same way as with any other LiveKit LLM.

## Options

| Argument | Default | Description |
| --- | --- | --- |
| `model` | `"moss/fastlane-beta"` | Model to use. |
| `project_id` | `MOSS_PROJECT_ID` | Moss project ID. |
| `project_key` | `MOSS_PROJECT_KEY` | Moss project key. |
| `base_url` | `"https://inference.moss.dev/v1"` | Moss Inference endpoint. |
| `client` | `None` | OpenAI client to use as is. `base_url`, `timeout` and `max_retries` do not apply to it. |
| `user` | Not sent | End-user identifier sent with each request. |
| `temperature` | Not sent | Sampling temperature. |
| `parallel_tool_calls` | Not sent | Whether the model may call several tools in one turn. |
| `tool_choice` | Not sent | How the model chooses tools. |
| `timeout` | `None` | HTTP timeout of the created client. Chat requests use `conn_options` instead. |
| `max_retries` | `0` | Retries in the created client, on top of the stream's own `conn_options` retries. |

## Resources

- [Moss Inference overview](https://www.moss.dev/docs/inference/overview)
- [Quickstart](https://www.moss.dev/docs/inference/quickstart)
- [Models](https://www.moss.dev/docs/inference/models)
- [OpenAI compatibility](https://www.moss.dev/docs/inference/openai-compatibility)
- [LLMs in LiveKit Agents](https://docs.livekit.io/agents/models/llm/)
