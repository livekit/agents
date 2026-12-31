# MeshLite plugin for LiveKit Agents

Support for the [MeshLite](https://meshlite.io) avatar: a lip-synced face rendered in the visitor's own browser.

The agent keeps its own STT, LLM and TTS (or realtime model). The plugin does three things:

1. **Starts the MeshLite session.** With your MeshLite secret key, the agent creates the avatar session on the MeshLite API (`POST /api/v1/client-sessions`). The session token is short-lived, single-use, and bound to your website origin and publishable key.
2. **Hands the token to the visitor's page only**, through the `meshlite.session_token` RPC. Only the visitor participant gets it; the secret key never enters the room.
3. **Routes the agent's voice to that page** over the avatar data-stream protocol (`lk.audio_stream`, `lk.clear_buffer`, `lk.playback_started`, `lk.playback_finished`). The MeshLite web SDK plays it in sync with the face. When the reply language changes, the plugin can also ask the page to adjust the lips (`meshlite.set_language`, MeshLite web SDK 1.11.62 or later).

The agent can speak any language. Set the one it starts in with `AvatarSession(language="es")`.

MeshLite adds no participant and no video track to the room.

## Installation

```bash
pip install livekit-plugins-meshlite
```

## Pre-requisites

From the [MeshLite console](https://console.meshlite.io): a secret key, a publishable key of the same workspace, your website origin declared in the console, and optionally an avatar id.

```bash
MESHLITE_API_KEY=ml_sk_...
MESHLITE_PUBLISHABLE_KEY=ml_pk_...
MESHLITE_ORIGIN=https://www.example.com
MESHLITE_AVATAR_ID=...          # optional, workspace default otherwise
```

## Usage

```python
from livekit.agents import AgentSession
from livekit.plugins import meshlite

session = AgentSession(stt=..., llm=..., tts=...)

avatar = meshlite.AvatarSession()  # reads the MESHLITE_* variables above
await avatar.start(session, room=ctx.room)  # after ctx.connect(), before session.start()

await session.start(agent=..., room=ctx.room)
```

On the page, in this order:

1. Mount the MeshLite web SDK with these options:
   - `audio: "livekit"`
   - `publishableKey`: the same key as the agent
   - `avatar`: the same avatar id as the agent
   - `sessionToken`: a function that calls the agent's `meshlite.session_token` RPC and returns the `sessionToken` of the JSON reply
2. Attach the room with `avatar.attachLiveKit(room)`, **before** connecting. The SDK then receives the agent's voice from the first word, and queues it until the face is ready.
3. Connect with `livekit-client` (`room.connect(...)`).

See the [MeshLite integration docs](https://docs.livekit.io/agents/models/avatar/plugins/meshlite/) for more information (pending a release). The full page code is in the [MeshLite guide](https://meshlite.io/docs#livekit).

## Notes

- Call `session.start()` without waiting for the page: the agent can then speak even before the face is ready. If you want to wait for the face first, give `avatar.wait_for_join()` a short timeout and continue when it expires:

  ```python
  try:
      await avatar.wait_for_join(timeout=5)
  except asyncio.TimeoutError:
      pass  # the face joins later
  ```
- `avatar.aclose()` leaves the visitor in the room and the audio output in place: what the agent says next still goes to the page.
- Room recordings (egress) do not contain the agent's voice, because no audio track is published.
- A full example agent with its page: [meshlite-avatar/livekit-plugins-meshlite](https://github.com/meshlite-avatar/livekit-plugins-meshlite/tree/main/examples/browser-avatar).
