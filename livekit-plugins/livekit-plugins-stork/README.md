# LiveKit Plugins Stork

Agent Framework plugin for [Stork Live](https://www.stork.ai/live?utm_source=livekit) avatars.

## Client-side rendering

A Stork Live avatar is drawn by the user's browser, and the lip movement is worked out
there from the agent's voice. So this plugin does very little on the server:

- No avatar worker joins the room, and there is no video track. A standard LiveKit video
  renderer has nothing to show.
- The agent keeps publishing its voice to the room as usual. Audio output is not redirected.
- There is no API key. The library faces are free and carry a "Powered by stork.ai" mark.

The plugin tells the frontend which avatar to draw, through the `stork.avatar` attribute on
the agent participant. Your frontend draws it with the open source
[`stork-live`](https://www.npmjs.com/package/stork-live) package.

See the [client guide](https://github.com/jupiterspins/stork-live/tree/main/integrations/livekit)
and the [reference frontend](https://github.com/jupiterspins/stork-live/tree/main/integrations/livekit/example)
for a working implementation.

## Installation

```bash
pip install livekit-plugins-stork
```

## Usage

```python
from livekit.plugins import stork

avatar = stork.AvatarSession(avatar="a")  # "a" to "h" are free library faces
await avatar.start(session, room=ctx.room)

await session.start(room=ctx.room, agent=...)  # leave audio output enabled
```

`avatar` can also be the https address of an avatar file of your own. When it is omitted,
the plugin reads `STORK_AVATAR` from the environment, then uses `"a"`.
`await avatar.set_avatar("c")` switches the face during a call.

In the frontend:

```js
import { attachToRoom } from 'stork-live/livekit'

const face = await attachToRoom(room, canvas, { audioContext })
```

`attachToRoom` draws the face the agent named and moves its lips with the agent's voice.
The avatar plays that voice itself, slightly delayed so lips and sound line up. Do not also
attach the agent's audio track to an `<audio>` element (in React, leave
`<RoomAudioRenderer />` out), or the voice is heard twice.

`attachToRoom` follows agent participants only, and ignores a `stork.avatar` attribute set by
anyone else. If the named face cannot be loaded, it reports the error and draws the default face.
An avatar address must not carry a query string or fragment.

## Notes

- `wait_for_join()` returns at once, because no avatar participant joins.
- The avatar shows head and shoulders at 512 pixels.
- The frontend helper is for browsers. In a native app, run it in a web view.
