# Moss plugin for LiveKit Agents

LLM support for [Moss Inference](https://docs.moss.dev/docs/inference/overview), an
OpenAI-compatible API for real-time agents. Moss can search your Moss indexes before the model
answers, so replies are grounded in your data without a separate retrieval step.

## Installation

```bash
pip install livekit-plugins-moss
```

## Pre-requisites

Create a project and a project key in the [Moss portal](https://portal.usemoss.dev). Set
`MOSS_PROJECT_ID` and `MOSS_PROJECT_KEY`, or pass `project_id` and `project_key`.

To ground replies in your data, turn retrieval on in the portal under Configure → Context, and
choose the indexes to search. See
[Configuration](https://docs.moss.dev/docs/inference/configuration).

## Usage

```python
from livekit.agents import AgentSession
from livekit.plugins import moss

session = AgentSession(
    llm=moss.LLM(),
    # stt, tts, vad, ...
)
```

The model is `moss/fastlane-1`, which runs on Moss GPUs next to the search. See
[Models](https://docs.moss.dev/docs/inference/models).
