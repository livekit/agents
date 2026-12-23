# LimOps plugin for LiveKit Agents

Use the [LimOps Realtime API](https://www.limops.net/api/docs/realtime) as the realtime (speech-to-speech)
model of a LiveKit Agents session. LimOps detects turns, transcribes the user, runs the model and speaks the
reply, in 15 languages.

See the [LimOps docs](https://docs.livekit.io/agents/models/realtime/limops/) for more information.

## Installation

```bash
pip install livekit-plugins-limops
```

## Pre-requisites

1. [Create a LimOps account](https://www.limops.net/inscription).
2. [Create an API key](https://www.limops.net/settings/api-tokens) with the `voiceai:realtime` scope, which isn't granted by default.
3. Set it as `LIMOPS_API_KEY` in your environment.

The voices, languages and events are in the [API documentation](https://www.limops.net/api/docs/realtime).

## Usage

```python
from livekit.agents import Agent, AgentSession
from livekit.plugins import limops

session = AgentSession(llm=limops.realtime.RealtimeModel(voice="limops", language="en"))

await session.start(agent=Agent(instructions="You are a helpful assistant."), room=ctx.room)
await session.say("Hello, how can I help you?")
```

`session.say()` speaks a text as written in the session's voice, without a TTS plugin.

Set `language` to the language the agent starts in. Without it, the agent starts in French, then
follows the language of the user.

## What differs from other realtime models

- **Order of the conversation**: the API puts every new item at the end. A message that
  `update_chat_ctx()` inserts or changes goes there too.
- **Replies**: `update_chat_ctx()` doesn't change the text of a reply. The API keeps what the user
  heard of an interrupted reply by itself.
- **Function calls of a history**: the API only takes the calls that its model makes, so those of a
  restored conversation, and their results, go in as system messages.
- **Images**: they are ignored, with a warning.
- **Voice**: it can't change once the agent has spoken.
- **Session length**: the API ends a session after one hour. The plugin opens a new one after 55
  minutes, between two replies, and gives it the conversation.
