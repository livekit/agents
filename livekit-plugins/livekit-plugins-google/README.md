# Google AI plugin for LiveKit Agents

Support for Gemini, Gemini Live, Gemini decisions, Cloud Speech-to-Text, and Cloud Text-to-Speech.

See [https://docs.livekit.io/agents/integrations/google/](https://docs.livekit.io/agents/integrations/google/) for more information.

## Installation

```bash
pip install livekit-plugins-google
```

## Pre-requisites

For credentials, you'll need a Google Cloud account and obtain the correct credentials. Credentials can be passed directly or via Application Default Credentials as specified in [How Application Default Credentials works](https://cloud.google.com/docs/authentication/application-default-credentials).

To use the STT and TTS API, you'll need to enable the respective services for your Google Cloud project.

- Cloud Speech-to-Text API
- Cloud Text-to-Speech API

## Live API model support

LiveKit supports the Gemini Live API through both the Gemini Developer API and Vertex AI. Model availability and behavior differ between APIs. Some models, such as `gemini-3.8-live`, are available on both.

For model/API pairs that appear incompatible, the plugin logs a warning and lets the API decide whether the model is available.

The following models are supported by Gemini Developer API:

- gemini-3.8-live
- gemini-3.8-live-extended-thinking
- gemini-4-live
- gemini-live-1
- gemini-3.1-flash-live-preview
- gemini-2.5-flash-native-audio-preview-09-2025
- gemini-2.5-flash-native-audio-preview-12-2025

On the Gemini Developer API, `gemini-3.8-live` does not support `thinking_config.thinking_level`. Use `gemini-3.8-live-extended-thinking` for configurable thinking.

`gemini-live-1` takes no conversation history: the plugin doesn't seed it with the chat context, and of later chat context changes only new user messages are sent. A new session would start without the conversation, so once connected, changes to instructions (on the Gemini API), voice, temperature or `tool_behavior` apply only when a new session starts, and the plugin logs a warning. The session declares every tool it has seen; for function tools, `update_tools` changes which ones may be called and calls to the others are refused. Provider tools such as `GoogleSearch` can't be narrowed this way and stay active until a new session, which declares only the tools set then. A tool the session never declared, or one whose parameters changed, is declared on the next new session, and calls to a tool with changed parameters are refused until then; a changed description alone refuses nothing. Replies are requested with realtime text, and tools are called only with `thinking_level` `LOW` or above. `enable_affective_dialog` and `proactivity` aren't supported and are ignored.

`gemini-live-1` declares tools `NON_BLOCKING` by default. With `thinking_level` above `MINIMAL` the server rejects `BLOCKING` tools and `scheduling` on tool responses: `tool_behavior=BLOCKING` raises in the constructor (and is ignored with a warning in `update_options`), and `tool_response_scheduling` is dropped with a warning, so a tool result that wants no reply still gets a spoken answer. `thinking_budget` isn't supported; use `thinking_level`.

And these on Vertex AI:

- gemini-3.8-live
- gemini-live-2.5-flash-native-audio

### Gemini 3.1 compatibility

Gemini 3.1 Live does not allow system instructions to be changed after the
session has started. `AgentSession.update_instructions()` is ignored for
`gemini-3.1-flash-live-preview`, while
`session.generate_reply(instructions=...)` will throw an error.

For dynamic behavior with Gemini 3.1, a new session must be created with the
updated instructions. For turn-specific context, consider including the extra context in
the user message or a tool result before the model responds instead of relying
on mid-session instruction updates.

References:

- [Gemini API Models](https://ai.google.dev/gemini-api/docs/models)
- [Gemini Live API thinking](https://ai.google.dev/gemini-api/docs/live-api/thinking)
- [Vertex Live API](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/live-api)

## Live Avatar

On Vertex AI, `gemini-3.8-live` can render a lip-synced talking-head video with its speech. Set `avatar_config` on the `RealtimeModel` and publish the video with `AvatarSession`:

```python
from google.genai import types
from livekit.plugins import google

model = google.realtime.RealtimeModel(
    model="gemini-3.8-live",
    vertexai=True,
    avatar_config=types.AvatarConfig(avatar_name="Kira"),
)
session = AgentSession(llm=model)
avatar = google.realtime.AvatarSession(model)
await avatar.start(session, room=ctx.room)
await session.start(agent=MyAgent(), room=ctx.room)
```

The agent participant publishes the avatar as a camera track and a microphone track. One avatar is supported per `RealtimeModel` session.

Known limits, which follow from publishing Gemini's stream as it arrives:

- Start the avatar before the session, as above. Started after it, the session has already published its own room audio track, which stays published and silent next to the avatar's, so the agent has two microphone tracks. If you need this order, start the session with `room_options=room_io.RoomOptions(audio_output=False)`.
- What the room hears is the stream Gemini renders, and the session's audio output only keeps time with it. The avatar goes quiet when a reply is interrupted or the session's audio output is turned off, but a reply the session holds back or drops in other ways can still be heard: one interrupted before it started playing, or a server-initiated reply that arrives while a `say()` that cannot be interrupted is playing. `playback_started` marks when the session receives the reply's first frame.
- Speech that is not in the stream, such as `session.say()` with a TTS model or with supplied audio, is mixed into the avatar's audio track. The avatar does not lip-sync it, and it is only audible while the stream flows: not before the first video frame, and not during a reconnect.
- Every agent of the session must use the avatar's `RealtimeModel`. After a handoff to an agent with another LLM nothing renders the stream, so the video stops and that agent's speech is not heard; the avatar logs a warning and does not queue it.
- The avatar appears about a second after the model connects, and again after each reconnect, while the decoder takes in the start of the stream.

If the avatar closes while the session keeps running, the agent's speech goes back to the audio output the session had before the avatar started. A reply playing at that moment is cut off, and speech queued behind it plays on that output. A session started after the avatar published no room audio of its own, so it has none to go back to.

- [Configure Live Avatars](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/configure-live-avatars)

## Gemini Live Duplex

`gemini-live-duplex-1` is a full-duplex voice model: it listens and speaks at once, backchannels, and handles barge-in itself. It runs on the Live Interactions API rather than the Live API, so it has its own class:

```python
from livekit.agents import AgentSession
from livekit.plugins import google

session = AgentSession(
    llm=google.realtime.GeminiLiveDuplexModel(voice="Kore"),
)
```

It is available on the Gemini Developer API only, in English (`en-US`). Instructions, voice, and provider tools are fixed once the session starts; function tools can change. Each new interaction is seeded with the conversation so far, but the model takes no text mid-session, so `generate_reply()` is not supported: ask for a greeting in the instructions instead. Function tools and `google.tools.GoogleSearch()` run in the background while the model keeps talking. The API has no session resumption, so after a dropped connection the plugin starts a new interaction seeded with the conversation so far; calls still running at the drop are lost, and their results are dropped with a warning. Once the interaction exists, only an authentication or permission error ends the session; other error events are reported as recoverable and the conversation continues.
