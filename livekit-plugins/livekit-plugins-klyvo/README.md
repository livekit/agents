# Klyvo plugin for LiveKit Agents

Agent Framework plugin for [Klyvo](https://klyvo-ai.com/?utm_source=livekit) talking avatars.

Klyvo avatars follow the agent's own voice, with lip sync, blinking and emotions. Use one of
the ready-made avatars or orbs, or your own custom avatars, from the
[Klyvo dashboard](https://app.klyvo-ai.com/?utm_source=livekit). The agent keeps its own STT,
LLM and TTS, or its realtime model.

## Showing the avatar in your frontend

The avatar is shown by the `<klyvo-avatar>` element in your page. `AvatarSession` opens a Klyvo session with your API key on your server and
publishes it in the agent's participant attributes (`klyvo.session`, `klyvo.avatar`,
`klyvo.api`). The page connects the element to the room with `KlyvoConnect.livekit()`, which
reads those attributes and the agent's audio track. A client without the element, such as the
Agent Console or the Playground, plays the agent's voice but shows no avatar.

```html
<script src="https://api.klyvo-ai.com/v1/player/klyvo-avatar.js"></script>
<script src="https://api.klyvo-ai.com/v1/player/klyvo-connect.js"></script>

<klyvo-avatar id="avatar" style="width: 360px; height: 360px"></klyvo-avatar>
```

```javascript
import { Room } from "livekit-client";

const room = new Room();
const stop = KlyvoConnect.livekit(room, "#avatar"); // reads the agent's attributes
await room.connect(url, token);
await room.localParticipant.setMicrophoneEnabled(true);
```

The avatar plays the agent's voice in sync with its mouth and mutes the page's copy (pass
`{ play: false }` as a third argument to keep the page playing it). Call `stop()` and
`document.querySelector("#avatar").end()` when you leave the room.

Everyone in the room can read the agent's attributes, so any participant can end the avatar session or make the agent
open a new one (up to `max_sessions`). Use it in rooms with your agent and the people it talks to.

See the [Klyvo player reference](https://klyvo-ai.com/docs/player/?utm_source=livekit) for
player events and options.

## Installation

```bash
pip install livekit-plugins-klyvo
```

## Usage

```python
from livekit.plugins import klyvo

avatar = klyvo.AvatarSession()  # reads KLYVO_API_KEY and KLYVO_AVATAR_ID
await avatar.start(session, room=ctx.room)
```

`avatar_id`, `api_key`, `max_duration_s`, `max_idle_s`, `max_sessions` and `mood`
(`"receptive"`, `"neutral"` or `"irritated"`) can also be passed to the constructor. The API key stays on your
server; the page only receives a short-lived session. Outside a job (tests or scripts), pass
your own `http_session`. In console mode there is no frontend, so `start()` does nothing.

When a session is over (the page was refreshed, a long silence, or `max_duration_s`), the page asks
the agent for a new one and the avatar comes back; after a silence, when someone talks again. Each
new session uses at least one minute of your plan, so `max_sessions` limits how many
one agent opens (default 10; `1` never opens another).

By default, `AgentSession` closes when the person leaves the room, and refreshing the page counts as
leaving: a closed agent gets no new avatar session. To keep the same conversation after a refresh,
start it with `close_on_disconnect` off:

```python
from livekit.agents import room_io

await session.start(
    agent=MyAgent(),
    room=ctx.room,
    room_options=room_io.RoomOptions(close_on_disconnect=False),
)
```

If Klyvo refuses the session (for example, no minutes left on the free plan) or does not
answer within 15 seconds, `start()` raises `klyvo.KlyvoException` with `code`, `status`
and `retryable`. Catch it to keep the agent talking without the avatar. The session ends when
the job shuts down, or with `await avatar.aclose()`.
