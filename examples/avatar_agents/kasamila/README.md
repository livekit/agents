# Kasamila avatar agent

A LiveKit voice agent whose talking avatar is rendered **in the visitor's browser**.
Kasamila does not publish a second video participant. The agent keeps its normal
STT, LLM, TTS, turn detection, and room audio output. `kasamila.AvatarSession`
marks the connected agent participant so the browser binding can attach that
audio track and draw the avatar locally.

## Client requirement

Frontends must use the Kasamila browser binding
[`@kasamila/livekit`](https://www.npmjs.com/package/@kasamila/livekit)
(published on npm, version **0.1.0**). A client that only waits for an avatar
worker's video track will show audio only.

```bash
npm install @kasamila/livekit@0.1.0 livekit-client
```

Mount a visible `<kasamila-avatar>` element, then attach the renderer after
`room.connect()`:

```js
import { RoomEvent } from "livekit-client";
import { attachKasamilaAvatar } from "@kasamila/livekit";

const handle = await attachKasamilaAvatar({
  element: document.querySelector("kasamila-avatar"),
  room,
  RoomEvent,
  onClose: () => room.disconnect(),
});
```

An authenticated backend must mint a short-lived, origin-bound browser session
with `kasamila.KasamilaAPI().create_session(origin=...)` and return it with
`Cache-Control: no-store`. Keep `KASAMILA_API_KEY` on the server.

## Running the agent

From the repository root:

```bash
uv sync --all-extras --dev
cd examples/avatar_agents/kasamila
uv run agent.py dev
```

You'll need:

- `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`
- `KASAMILA_AVATAR_ID` and `KASAMILA_TEMPLATE_CODE`

A complete runnable demo, including the browser page and session minting
server, is at
https://github.com/kasamila/kasamila-dev/tree/main/examples/realtime-integrations/voice-avatar.
