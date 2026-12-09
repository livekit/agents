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

## Usage

```python
from livekit.agents import AgentSession
from livekit.plugins import moss

session = AgentSession(
    llm=moss.LLM(indexes=["support-faq"]),
    # stt, tts, vad, ...
)
```

`indexes` names the Moss indexes to search on every turn. Without it, Moss searches the project's
default indexes, if it has any, and `indexes=[]` turns the search off.

The default model is `moss/fastlane-1`, which runs next to the search on Moss GPUs. Moss also
serves vendor models, such as `anthropic/claude-haiku-5.5` or `google/gemini-3.5-flash-lite`,
with the same search. See [Models](https://docs.moss.dev/docs/inference/models).
