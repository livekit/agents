# ![Humanlike Avatars](./assets/humanlike-avatars.webp)

<p align="center">
  <a href="#examples">Examples</a>&nbsp; ·
  <a href="#quickstart">Quickstart</a>&nbsp; ·
  <a href="#models">Models</a>&nbsp; ·
  <a href="#api-reference">API</a>&nbsp; ·
  <a href="#troubleshooting">Help</a>
</p>

**Humanlike Avatars** gives your LiveKit voice agent a face. Compare the four models below, play a sample with sound or try the interactive 3D demo.

> **Branch status** · This checkout uses the [HOMO 1 plugin](#quickstart). The [LOCO preview](#loco-preview) shows the upcoming browser renderer. Its `version` option requires the updated plugin and a compatible Humanlike API.

## Examples

Select a model to play its recording with sound. **LOCO 1** and **LOCO 2** render in the browser. **HEAD 1** is a research preview. **HOMO 1** shows a presenter speaking and gesturing.

| LOCO 1 | LOCO 2 | HEAD 1 | HOMO 1 |
| :---: | :---: | :---: | :---: |
| [![Play LOCO 1](./assets/lam.gif)](https://media.humanlike.co/avatars/speak/minas_kontis-5e07967c.mp4) | [![Play LOCO 2 with the Atrium portrait](./assets/atrium.gif)](https://media.humanlike.co/avatars/speak/uika_minas_atrium-99bd490d.mp4) | [![Play HEAD 1](./assets/head-1.gif)](https://media.humanlike.co/avatars/demo/head-1-float-03863980.mp4) | [![Play HOMO 1](./assets/homo-1.gif)](https://media.humanlike.co/avatars/demo/homo-1-cap-c09ce822.mp4) |

<p align="center">
  <a href="https://avatars.humanlike.co/uika-minas-atrium?media=3d"><img src="./assets/interactive-demo.svg" alt="Try interactive 3D demo" width="268" height="48"></a>
</p>

**Photorealistic 3D.** In the online demo, select **Speak** to hear a sample. To rotate the head, open [`assets/avatars.html`](./assets/avatars.html) in a browser from your local checkout. Choose LOCO 1 or LOCO 2, select **Play voice** and drag the face. The local viewer needs WebGL 2 and internet access. No API key or LiveKit room is required.

See [model availability](#models) for integration examples. The [LOCO 1](./assets/lam.mp4) and [LOCO 2](./assets/atrium.mp4) clips in this repository include the turns shown above.

## Quickstart

The [Python plugin in this branch](./livekit/plugins/humanlike/avatar.py) defaults to `humanlike/homo-1` and uses the LiveKit participant transport. It requires a Humanlike endpoint that still accepts this transport. Set `HUMANLIKE_API_KEY`, `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` on your agent server.

From the repository root, install the plugin in your agent’s Python environment.

```sh
uv pip install -e ./livekit-agents -e ./livekit-plugins/livekit-plugins-humanlike
```

In your job entrypoint, start the avatar before the agent session. This example assumes a connected room, an `Agent` named `agent` and an `AgentSession` named `session`.

```python
from livekit.plugins import humanlike

avatar = humanlike.AvatarSession(model="humanlike/homo-1")
await avatar.start(session, room=ctx.room)
await session.start(agent=agent, room=ctx.room)
```

## LOCO preview

The following setup, model IDs and API reference describe the upcoming LOCO integration. The agent publishes a participant attribute and each browser animates a 3D face from the agent’s audio. This avoids an additional video track or participant.

You need a working LiveKit Python agent and a web client that can join the same room. This example uses **LOCO 2** with the Atrium portrait. For **LOCO 1**, use `humanlike.AvatarSession()`.

### 1. Configure the agent server

With the LOCO plugin installed, set these variables on the server. Keep the secret key out of the browser and participant attributes.

| Variable | Value |
| --- | --- |
| `HUMANLIKE_API_KEY` | [Humanlike secret key](https://humanlike.co/avatars/key) with the `avatars:write` scope |
| `HUMANLIKE_API_URL` | Origin of the compatible API, without the `/v1` path |

### 2. Start the avatar in Python

Allow the agent to update its own participant attributes and leave its audio output enabled. In your job entrypoint, start the avatar **before** the voice session. Here, `agent` and `session` are your existing `Agent` and `AgentSession`.

```python
from livekit.plugins import humanlike

await ctx.connect()
avatar = humanlike.AvatarSession(version=2, avatar_id="uika_minas_atrium")
await avatar.start(session, room=ctx.room)
try:
    await session.start(agent=agent, room=ctx.room)
except BaseException:
    await avatar.aclose()
    raise
```

Once `avatar.start()` returns, the agent’s `humanlike.avatar.render` attribute is available to current and future viewers.

### 3. Render the face in the browser

Serve your web client over HTTPS or localhost. Add a visible container and load the LiveKit-compatible renderer. Keep the script URL and integrity hash together when upgrading.

```html
<div id="avatar" style="width: min(100%, 480px); aspect-ratio: 1"></div>
<script
  src="https://media.humanlike.co/avatars/web/humanlike-avatar-f29ed249.iife.js"
  integrity="sha384-q3SF0W3HPhfwMH+O6bX/SgjjycZOf0Z0l/XjUYjL3+Yw9dXu/XOu8yK1Wc9NZTa0"
  crossorigin="anonymous"></script>
```

Subscribe to the agent’s microphone track in LiveKit Client JS. In a click or tap handler, call `const detach = await showAvatar(room)` with the connected room. The renderer plays the agent’s audio, so skip any separate playback of that track.

```js
async function showAvatar(room) {
  await room.startAudio();
  const element = document.getElementById("avatar");
  const detach = HumanlikeAvatar.attachLoco1ToRoom(room, element);
  room.once("disconnected", detach);
  return () => {
    room.off("disconnected", detach);
    detach();
  };
}
```

**Verify the connection.** Ask the agent to speak. Look for the face in `#avatar`, check that the lips follow the speech and listen for a single voice. Join from a second browser to confirm that late viewers see the same face.

## Models

### LiveKit avatars in the LOCO preview

| Model | Default `avatar_id` |
| --- | --- |
| **LOCO 1** · `humanlike/loco-1` | `minas_kontis` |
| **LOCO 2** · `humanlike/loco-2` | `uika_minas_kontis` |

LOCO 1 uses LAM and is the default. LOCO 2 uses UIKA. Both use the same `attachLoco1ToRoom` browser code. Choose one constructor for the [LOCO preview](#loco-preview).

```python
# LOCO 1 with the default portrait
avatar = humanlike.AvatarSession(version=1, avatar_id="minas_kontis")
```

```python
# LOCO 2 with the Webcam portrait
avatar = humanlike.AvatarSession(version=2, avatar_id="uika_minas_webcam")
```

<details>
<summary>More LOCO 2 portraits</summary>

| [Default](https://avatars.humanlike.co/uika-minas-kontis) | [Webcam](https://avatars.humanlike.co/uika-minas-webcam) |
| :---: | :---: |
| [![Play the default LOCO 2 portrait](./assets/uika.gif)](https://media.humanlike.co/avatars/speak/uika_minas_kontis-5a10140b.mp4) | [![Play the Webcam portrait](./assets/webcam.gif)](https://media.humanlike.co/avatars/speak/uika_minas_webcam-bb5c235a.mp4) |

Pass `uika_minas_kontis` for Default or `uika_minas_webcam` for Webcam. The [Atrium portrait](https://avatars.humanlike.co/uika-minas-atrium) in the LOCO example uses `uika_minas_atrium`. Browse the [avatar gallery](https://avatars.humanlike.co/) for more examples.

</details>

<details>
<summary>List the avatars available to your API key</summary>

Run this request on the agent server.

```sh
curl -fsS "$HUMANLIKE_API_URL/v1/avatar/avatars" \
  -H "Authorization: Bearer $HUMANLIKE_API_KEY"
```

Filter `data` by `model` and pass the chosen entry’s `id` as `avatar_id`. The `defaults` object maps each model ID to its default avatar ID.

</details>

### Other Humanlike models

**HOMO 1** animates a photo in [Humanlike Rooms](https://humanlike.co/docs/avatars/rooms). Rooms also accepts custom **LAM** heads as exported ZIP files. These Rooms sessions run separately from the LOCO integration.

<details>
<summary>HOMO 1 and custom LAM request examples</summary>

Send one JSON body to `POST /v1/avatar/sessions` on your server with a bearer key and `Content-Type: application/json`. Each successful request starts a metered Rooms session. End it with `DELETE /v1/avatar/sessions/{id}`.

**HOMO 1** takes a head-and-shoulders photo.

```json
{
  "model": "humanlike/homo-1",
  "avatar": {
    "image_url": "https://humanlike.co/homo-1/andreas-input-still.jpg"
  }
}
```

**LAM** takes a ZIP file. This example uses the same exported head as the default LOCO 1 portrait.

```json
{
  "model": "humanlike/lam",
  "avatar": {
    "asset_url": "https://media.humanlike.co/avatars/loco-1/minas_kontis-11c78f98.zip"
  }
}
```

</details>

**HEAD 1** is available as a [recorded research demo](https://media.humanlike.co/avatars/demo/head-1-float-03863980.mp4). A session request for `humanlike/head-1` returns HTTP 422 with `model_unavailable`.

## API reference

### `humanlike.AvatarSession` in the LOCO preview

All arguments are keyword-only. Create one instance per session.

| Argument | Behavior |
| --- | --- |
| `version` | Selects LOCO 1 (`1`) or LOCO 2 (`2`). Defaults to LOCO 1 when no model is supplied. |
| `model` | Selects a [model ID](#models) directly. If you also pass `version`, both must select the same model. |
| `avatar_id` | Selects a face from the chosen model’s catalog. Omit it for that model’s default. |
| `api_key`, `api_url` | Override the corresponding server environment variables. |
| `start_timeout` | Timeout in seconds for each session creation request. Defaults to `30`. |
| `conn_options` | LiveKit `APIConnectOptions` for connection timeouts and retries. Retries reuse one idempotency key. |
| `http_session` | An open `aiohttp.ClientSession`. Required outside a LiveKit job. The caller owns it. |

### Session lifecycle

Calling `await avatar.start(session, room=ctx.room)` starts a metered Humanlike session. Its lifetime is independent of the number of viewers.

- **Remove a viewer.** Call `detach()` when removing the avatar from the page. The agent and other viewers are unaffected.
- **Stop the avatar for everyone.** Call `await avatar.aclose()` in Python. This ends the Humanlike session and clears the attribute while the voice agent stays connected.
- **Shut down the job.** LiveKit calls `aclose()` automatically. The plugin also schedules cleanup at the API’s session time limit. Outside a job, call `aclose()` in a `finally` block before closing the HTTP session.

## Troubleshooting

<details>
<summary>I hear the agent but see no face</summary>

1. Inspect the agent’s `humanlike.avatar.render` attribute. If it is empty, check the agent’s permissions and confirm the avatar session is active.
2. Verify that the renderer loaded without an integrity error, that `#avatar` has a visible size and that you passed the connected room to `showAvatar`.
3. Check the browser view directly. A standard video tile or a recording of room tracks alone cannot show a face drawn in the browser.

</details>

<details>
<summary>The mouth stays still or the voice plays twice</summary>

For a still mouth, verify the microphone track subscription and enable playback from a click or tap. For an echo, remove any other audio element that plays the same agent track.

</details>

<details>
<summary>The API returns <code>transport_removed</code> or <code>unknown_avatar</code></summary>

- `transport_removed` means the request used a retired transport. Check whether the agent is using the older participant transport. The LOCO preview needs a plugin and API that support client rendering with external audio.
- For `unknown_avatar`, [list the available avatars](#models) and confirm that the selected ID belongs to the requested model.

</details>

For a session-specific issue, capture `avatar.session_id` and `avatar.model` while the session is active. Keep API keys and room tokens out of logs.
