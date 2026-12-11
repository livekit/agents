# Moss plugin for LiveKit Agents

Use [Moss Inference](https://docs.moss.dev/docs/inference/overview) as the LLM in your LiveKit
agents. Moss Inference is an OpenAI-compatible inference API built for real-time AI agents, and
this plugin connects an agent to its `moss/fastlane-1` model.

## The model

`moss/fastlane-1` is Moss's own low-latency model. It runs on Moss GPUs and is the default for
this plugin. Use it for tool calls and structured output.

| Model | Time to first token |
| --- | --- |
| `moss/fastlane-1` | Under 200 ms on supported fast-lane workloads |

See [Models](https://docs.moss.dev/docs/inference/models) for details and pricing.

## Installation

```bash
pip install livekit-plugins-moss
```

## Pre-requisites

Moss Inference is in private beta. Request access through the
[Moss portal](https://portal.usemoss.dev), then get your credentials there:

1. Open **Configure → Connect** and copy the **Project ID**.
2. On the same page, select **Create a key** and copy it. The portal shows a key only once.

Export both in the shell that runs your agent:

```bash
export MOSS_PROJECT_ID=your_project_id
export MOSS_PROJECT_KEY=your_project_key
```

## Usage

`moss.LLM()` reads the credentials from the environment and answers with `moss/fastlane-1`:

```python
from livekit.agents import AgentSession
from livekit.plugins import moss

session = AgentSession(
    llm=moss.LLM(),
    # stt, tts, vad, ...
)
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
| `model` | `"moss/fastlane-1"` | Model that answers. |
| `project_id` | `MOSS_PROJECT_ID` | Moss project ID. |
| `project_key` | `MOSS_PROJECT_KEY` | Moss project key. |
| `base_url` | `"https://inference.moss.dev/v1"` | Moss Inference endpoint. |

## Resources

- [Moss Inference overview](https://docs.moss.dev/docs/inference/overview)
- [Quickstart](https://docs.moss.dev/docs/inference/quickstart)
- [Models](https://docs.moss.dev/docs/inference/models)
- [OpenAI compatibility](https://docs.moss.dev/docs/inference/openai-compatibility)
- [LLMs in LiveKit Agents](https://docs.livekit.io/agents/models/llm/)
