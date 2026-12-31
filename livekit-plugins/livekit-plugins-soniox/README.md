# Soniox plugin for LiveKit Agents

Support for Soniox [Speech-to-Text](https://soniox.com/docs/stt/get-started), [Text-to-Speech](https://soniox.com/docs/tts/get-started) and [Omnio](https://docs.soniox.com/omnio) (speech-to-speech) APIs, using WebSocket streaming interfaces.

See [STT documentation](https://docs.livekit.io/agents/models/stt/soniox/) and [TTS documentation](https://docs.livekit.io/agents/models/tts/soniox/) for more information.

## Installation

```bash
pip install livekit-plugins-soniox
```

## Pre-requisites

The Soniox plugin requires an API key to authenticate. You can get your Soniox API key [here](https://console.soniox.com/).

Set API key in your `.env` file:

```
SONIOX_API_KEY=<your_soniox_api_key>
```

## Usage

### Speech-to-Text (STT)

Use Soniox STT in an `AgentSession` or as a standalone transcription service:

```python
from livekit.plugins import soniox

session = AgentSession(
    stt=soniox.STT(),
    # ... llm, tts, etc.
)
```

### Text-to-Speech (TTS)

Use Soniox TTS for real-time speech synthesis:

```python
from livekit.plugins import soniox

session = AgentSession(
    tts=soniox.TTS(
        language="en",
        voice="Maya",
        speed=1.0,  # 0.7-1.3
    ),
    # ... stt, llm, etc.
)
```

The TTS supports real-time streaming from LLM - text chunks are tokenized and sent to Soniox as words are formed, enabling low-latency speech synthesis.

### Omnio (speech-to-speech)

Omnio hears the user, decides when to speak, calls tools and stops itself when the user talks
over it, so the session needs no STT, VAD, LLM or TTS:

```python
from livekit.plugins import soniox

session = AgentSession(
    llm=soniox.realtime.RealtimeModel(
        voice="Emma", typing_enabled=True, system_events_enabled=True
    ),
)
await session.start(Agent(instructions="You are a helpful assistant."), room=ctx.room)
```

- Instructions, tools and settings are fixed when the interaction starts. A handoff to another
  agent starts a new interaction whose history is the new agent's `chat_ctx`, unless its
  instructions, tools and `chat_ctx` are all the same. Pass `chat_ctx=self.chat_ctx` to the new
  agent to carry the conversation over.
- `session.generate_reply(instructions=...)` reaches Omnio as a system event, which needs
  `system_events_enabled=True`; Omnio decides itself whether to speak. Typed input
  (`generate_reply(user_input=...)`) needs `typing_enabled=True`. To have Omnio speak first in
  every interaction, pass `opening={"mode": "agent"}`.
- `tool_choice` and per-reply `tools` have no effect.
- In an agent, `self.realtime_llm_session.send_event(...)` and `.set_state(...)` send Omnio events
  and application state. Events need `user_events_enabled` or `system_events_enabled`.
- `session.say()` needs a TTS on the session, and Omnio is not told what it said.
- Omnio's `tool_cancel` does not stop a tool that is already running; its result is not sent to
  Omnio.
- Omnio says goodbye before it calls a tool that ends the call, so use
  `EndCallTool(end_instructions=None)`. With the default, the session waits 5 s for a second
  goodbye before it hangs up.
- `user_state` turns `speaking` only when Omnio stops an output that is playing, and only briefly
  if the user was not the cause. A user who talks for longer than `user_away_timeout` (15 s by
  default) without interrupting the agent is marked `away` until their final transcript arrives.
- The plugin tells Omnio how much of each output the user has heard. This is an estimate: the time
  since the agent started playing it, minus `playout_delay` (0.3 s by default). Raise
  `playout_delay` if there is more delay between the agent and the listener.
- The plugin does not reconnect: if the connection drops or the interaction reaches
  `max_duration_ms`, the session closes with an error.
- With `llm.RealtimeModelFallbackAdapter`, Omnio works as a fallback but not as the first model.

## More information and reference

Explore integration details and find comprehensive examples:
- [Soniox STT LiveKit integration guide](https://soniox.com/docs/integrations/livekit)
- [Soniox API reference](https://soniox.com/docs/api-reference)
- [Soniox STT languages](https://soniox.com/docs/stt/concepts/supported-languages) and [Soniox TTS languages](https://soniox.com/docs/tts/concepts/languages)
- [Soniox TTS voices](https://soniox.com/docs/tts/concepts/voices)
