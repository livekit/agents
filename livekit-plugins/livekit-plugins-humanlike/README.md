# ![Humanlike Avatars](./assets/humanlike-avatars.webp)

<p align="center">
  <a href="#examples">Examples</a>&nbsp; ·
  <a href="#quickstart">Quickstart</a>&nbsp; ·
  <a href="#models">Models</a>&nbsp; ·
  <a href="#api-reference">API</a>&nbsp; ·
  <a href="#troubleshooting">Help</a>
</p>

Give a LiveKit voice agent a face with **one ID or one photo URL**. The plugin chooses a LiveKit video track when the avatar supports it. For browser-only avatars, the Humanlike viewer draws the face using the agent’s audio.

> **Developer preview** · This branch builds the Python plugin at `1.8.9` and pairs with browser SDK `0.4.0-livekit.1`. The older PyPI release `0.1.0` uses a different API. Use a Humanlike endpoint that supports the new avatar catalog and session transports.

## Examples

Select a portrait to play the recording with sound. **LOCO 1** runs in LiveKit, **HEAD 1** is a research recording of FounderLike Take 55, and **HOMO 1** sends photo video from Humanlike Rooms to LiveKit.

| LOCO 1 | HEAD 1 | HOMO 1 |
| :---: | :---: | :---: |
| [![Play LOCO 1 in the orange Studio](./assets/loco-1-studio.gif)](./assets/loco-1-studio.mp4) | [![Play FounderLike Take 55](./assets/head-1-take-55.gif)](https://media.humanlike.co/founderlike/take-55.mp4?v=0525041d) | [![Play the HOMO 1 avatar close-up](./assets/homo-1-portrait.gif)](./assets/homo-1-portrait.mp4) |

<p align="center">
  <a href="https://avatars.humanlike.co/uika-minas-atrium?media=3d"><img src="./assets/interactive-demo.svg" alt="Try interactive 3D demo" width="268" height="48"></a>
</p>

For the Studio scene, open [the 3D viewer](./assets/avatars.html) from your checkout and select **Play voice**. Drag to turn the LOCO 1 portrait as it speaks. The viewer opens in the orange **Studio**. Try **Garden**, **Loft** or **Blue** without interrupting playback. You need WebGL 2 and internet access. You can try it without an API key or LiveKit room.

See [model availability](#models) for integration examples.

## Quickstart

You need a working LiveKit Python agent and a web page served over HTTPS or localhost. Choose a prepared portrait or bring your own photo.

### 1. Configure the agent server

In your agent’s Python environment, run this command from the root of the LiveKit Agents repository.

```sh
uv pip install -e ./livekit-agents -e "./livekit-plugins/livekit-plugins-humanlike[video]"
```

If you have the preview bundle, you can install the wheel from its root instead.

```sh
uv pip install "./dist/livekit_plugins_humanlike-1.8.9-py3-none-any.whl[video]"
```

For a browser-only integration with `render="client"`, you can omit `[video]`. The older `[photo]` extra installs the same dependency. Set these variables on the server. Keep the secret key out of the browser and participant attributes.

| Variable | Value |
| --- | --- |
| `HUMANLIKE_API_KEY` | [Humanlike secret key](https://humanlike.co/avatars/key) with the `avatars:write` scope |
| `HUMANLIKE_API_URL` | Optional API origin, without the `/v1` path. Defaults to `https://api.humanlike.co`. |
| `LIVEKIT_URL` | The same WebSocket URL your agent uses. Required for video. |

### 2. Start the avatar in Python

In a LiveKit job, connect the room and call `start_avatar` before starting your existing `AgentSession`. The helper uses the current job’s room. Give the agent permission to update its own participant attributes. Start with a fresh session so the plugin can connect synthesized speech to the video worker. For video, set `LIVEKIT_URL`. Recent LiveKit jobs issue the worker token. On older Agents versions or outside a job, also set `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` on your server. Outside a job, pass a connected room and HTTP session.

```python
from livekit.plugins.humanlike import start_avatar

await ctx.connect()
await start_avatar(session, "minas_kontis")
await session.start(agent=agent, room=ctx.room)
```

The job closes the avatar automatically on shutdown. To use the default head, call `await start_avatar(session)`. The helper checks the catalog for a supplied ID. To keep the face in the browser, replace the avatar line with this call.

```python
await start_avatar(session, "minas_kontis", render="client")
```

If your app only accepts native tracks, set `render="video"`. An unsupported avatar will fail explicitly. Keep the returned object to read `avatar.render_mode` and `avatar.avatar_identity` after startup.

**Use your own photo.** Replace the ID with the photo URL. Use an HTTPS image the service can read and that you have permission to animate. A clear, front-facing photo with the head and shoulders in frame works best.

```python
await start_avatar(session, "https://humanlike.co/homo-1/andreas-input-still.jpg")
```

The photo selects HOMO 1 automatically. You can skip Studio, the avatar ID and the model name. The call starts a metered video session and waits for the video feed. Use a fresh session with no existing audio output. Your agent keeps its configured TTS.

<details>
<summary><strong>Choose a voice, languages and a system prompt</strong></summary>

Use these options with either a photo or an ID. Here `session` already has Azure Speech TTS. The helper infers the voice provider. Pass `agent` to append instructions before the conversation begins.

```python
avatar = await start_avatar(
    session,
    agent=agent,
    image_url="https://example.com/portrait.jpg",
    voice_id="el-GR-AthinaNeural",
    languages=["el-GR"],
    system_prompt="Greet visitors and answer in short sentences.",
)
```

For a bilingual agent, set `languages=["el-GR", "en-US"]` and configure a multilingual voice and speech recognizer. The first language is the fallback. Each job should have its own agent and TTS instance. Your app still selects its language model, speech recognizer and TTS credentials.

</details>

<details>
<summary><strong>Use a saved avatar from AI Studio</strong></summary>

Open **Avatars → My avatars**, select a saved portrait and choose **Use with API**. For LOCO 1, select a prepared **LiveKit 3D head**. You can also save a voice, languages and a system prompt. Confirm you have permission to share these settings with workspace apps, then choose **Enable and get ID**. Copy the ID into `HUMANLIKE_AVATAR_ID` on your agent server.

```python
import os

await start_avatar(session, os.environ["HUMANLIKE_AVATAR_ID"], agent=agent)
```

Automatic mode prefers the saved head. When Studio reports that the profile has no head, the plugin requests its saved photo. Set `model="humanlike/homo-1"` to choose that photo directly. Pass `agent=agent` only for trusted profiles. This allows Studio to append its prompt and language preferences to existing text instructions. Omit `agent` to leave the instructions unchanged.

The workspace key must have access to the profile. Edits apply to new sessions. **Disable access** blocks new sessions and lets active calls finish.

</details>

### 3. Display the avatar

**Video mode** works with a standard LiveKit client. Subscribe to the linked participant’s camera (`humanlike-video`) and microphone (`humanlike-voice`). Play the voice once. The agent handles the conversation and captions. The avatar worker publishes the media with `lk.publish_on_behalf` set to the agent’s identity. Show one tile for the pair.

**Client mode** needs the Humanlike browser renderer. The hosted and bundled viewers support both modes and follow the selected agent’s identity.

**Plain HTML without npm**

Paste this tag where the portrait should appear. It adds **Join room** and **Leave room**, loads the LiveKit client on demand and handles audio playback.

```html
<script src="https://avatars.humanlike.co/avatar.js" data-livekit></script>
```

[`avatar.js`](https://avatars.humanlike.co/avatar.js) and [`v1.js`](https://avatars.humanlike.co/v1.js) serve the same preview build. Both follow the agent’s render mode. Use the packaged script to pin a specific version.

When a viewer clicks **Join room**, the script sends `POST /viewer-token` to your server. Authorize the viewer and return `{ "url": "wss://…", "token": "…" }` with a short-lived token that allows joining and subscribing to the agent’s room. Keep API keys on the server. To use a different endpoint on your site, set `data-livekit="/api/viewer-token"`.

<details>
<summary>Already connected to LiveKit?</summary>

Load the script without `data-livekit` so your app keeps control of the connection.

```html
<script src="https://avatars.humanlike.co/avatar.js"></script>
```

In your join handler, pass the connected LiveKit room.

```js
const detach = await HumanlikeAvatar.mount(room);
```

This starts audio and creates the portrait. The script removes it on disconnect. Call `detach()` to remove it earlier. To choose a container, pass `{ target: element }` as the second argument. Avoid playing the same voice through a second audio element.

</details>

<details>
<summary>Complete HTML page with a join button</summary>

```html
<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Humanlike Avatars for LiveKit</title>
<style>
  body { margin: 5vh auto; padding: 0 16px; max-width: min(420px, 60vh);
    background: #f5f8fc; color: #17213a; font: 16px system-ui }
  h1 { margin: 0 0 16px; letter-spacing: -.05em }
</style>
<h1>Humanlike Avatars</h1>
<script src="https://avatars.humanlike.co/avatar.js" data-livekit></script>
</html>
```

</details>

<details>
<summary>React or JavaScript with npm</summary>

Copy `humanlike-avatar-0.4.0-livekit.1.tgz` from the preview’s `dist` folder into your web project. Install it there.

```sh
npm install ./humanlike-avatar-0.4.0-livekit.1.tgz
```

For React, call `room.startAudio()` from your join button. Pass the connected room to `Avatar`.

```jsx
import { Avatar } from "@humanlike/avatar/react";

export function AgentPortrait({ room }) {
  return <Avatar room={room} />;
}
```

The component detaches on unmount. If your app has multiple agents, set `identity` to the LiveKit identity of the agent to draw.

For JavaScript, import `mount` and call it in your join handler.

```js
import { mount } from "@humanlike/avatar";

const detach = await mount(room);
```

</details>

<details>
<summary>Portrait, minimal, full or custom controls</summary>


Choose how much of the call UI to show. Switching controls leaves the room and avatar running.

| Mode | React |
| --- | --- |
| Portrait only | `<Avatar room={room} />` |
| Minimal | `<Avatar room={room} controls="minimal" />` |
| Full | `<Avatar room={room} controls />` |
| Custom | `<Avatar room={room} controls={["mic", "captions", "leave"]} />` |

Minimal shows the microphone and leave buttons. They fade after a few seconds. Move the pointer, tap the portrait or focus a button to bring them back. Full adds a camera button next to the mic, captions, reactions, screen sharing, chat, call info and participants. The strings `"portrait"` and `"full"` also work.

On phones and in narrow players, Full keeps the microphone, camera, **More options** (⋮), chat and leave buttons in one row. Open **More options** to send any of eight reactions, toggle captions or start and stop screen sharing in supported browsers. This menu also includes call info, participants and an option to join by phone if you supply dial-in details.

Use any combination of `"mic"`, `"camera"`, `"sound"`, `"captions"`, `"reactions"`, `"screen"`, `"chat"`, `"info"`, `"participants"`, `"phone"`, `"fullscreen"` and `"leave"`. Microphone toggles the viewer's own mic. Publishing audio requires microphone permission. The optional sound button controls avatar playback. Captions follow the displayed agent's LiveKit transcriptions, or you can pass the current text as `caption={line}`. Leave disconnects the local room by default. Supply `onLeave` to handle it in your app.

**Turn on camera** requests video only and publishes it to the room. Allow the `camera` source on the viewer token. **Turn off camera** stops the video. Removing the button also turns off a camera started by the player.

Screen sharing publishes the viewer’s chosen screen or window to the LiveKit room without system audio. It starts only after the viewer clicks **Share screen** and accepts the browser prompt. Use a browser with display capture support and a viewer token that allows publishing `screen_share`. Use **Stop sharing** or the browser’s stop button to end it. Removing the control also stops a share started by this player.

### Optional waiting room

Render `WaitingRoom` before connecting to LiveKit. Guests can check their camera and mic privately or skip both. Each check stops when the guest joins, leaves the page or hides the tab.

```jsx
import { Avatar, WaitingRoom } from '@humanlike/avatar/react';

function Call({ room, join, questionsEnabled }) {
  if (room) return <Avatar room={room} controls frame="meet" />;

  return (
    <WaitingRoom
      questions={questionsEnabled && [
        { id: 'purpose', label: 'What brings you here?', options: ['Demo', 'Interview'], required: true },
        { id: 'topic', label: 'What would you like to discuss?' },
      ]}
      onJoin={({ username, answers }) => join({ username, answers })}
    />
  );
}
```

Your `join` function receives the display name and answers keyed by question ID. Connect the room there and keep both inputs off until the guest chooses to share. Reject the promise on failure to offer a retry. Omit `questions` for a name only, or use `enabled: false` to hide one question. Hidden and blank answers are omitted.

For plain JavaScript, call `HumanlikeAvatar.mountWaitingRoom(element, { questions, onJoin })` before connecting. Call the returned cleanup function when you replace the form with the player.

### Width and height

`WaitingRoom` and `Avatar` are separate components in `@humanlike/avatar/react`. Use the waiting room for private device checks and questions. Connect in `onJoin`, then render the avatar. If your app already has a join screen, use `Avatar` on its own.

```jsx
const panel = { width: '100%', height: '100dvh' };

function Call({ room, join }) {
  return room
    ? <Avatar {...panel} room={room} controls />
    : <WaitingRoom {...panel} onJoin={join} />;
}
```

The call and waiting room follow the browser height as the window changes. For an embedded panel, set `height: 500` to keep a fixed height. Set either dimension independently on each component. Numbers are pixels. CSS strings such as `"80%"`, `"500px"` and `"60dvh"` also work. A percentage height needs a parent with a defined height. Long forms scroll inside the waiting room.

* `size="full"` fills both dimensions of the parent. `size="full" height={500}` overrides just the height.
* Omit `size` or use `size="auto"` for the default layout. The call presets and waiting room hide the fullscreen button by default. To add it, set `fullscreen="button"` independently of the layout size.

For plain HTML, add `data-width="100%" data-height="500"` to the LiveKit script. Use `data-size="full"` to fill both dimensions. In JavaScript, pass `width` and `height` to `mountWaitingRoom` or `mountLiveKitAvatar`. The waiting room handle also accepts `setSize({ width: '100%', height: 500 })` without clearing answers.

The self view waits for the first camera frame. Turning the camera off stops capture without waiting for the fade. A temporary frame stays in memory during the fade and is then discarded. The player respects your device’s reduced motion setting for camera, chat, sizing and fullscreen transitions.

### Reactions

Open **Reactions** in the full toolbar or **More options** on phones. For a custom toolbar, include `"reactions"` in the control list. Tap an emoji or use the arrow keys and Enter. This works with the camera off. Other participants with reactions enabled see the emoji and your display name. Allow `canPublishData` on the viewer token to share a reaction. The player sends only the short reaction ID on the `humanlike.reaction.v1` topic.

Turning on your call camera starts recognition automatically when reactions are enabled. A green dot on the smile button shows that the detector is running.

| Reaction | What the camera looks for |
| --- | --- |
| 👍 or ❤️ | Hold a thumbs up or a two-handed heart for about half a second. |
| 👏 | Clap twice, separating your hands between claps. Keep both hands in view. |
| ✅ | Nod down and back up with your hands out of the way. |
| 😂 | Hold a broad smile with raised cheeks or an open mouth for at least 3 seconds. |
| 😮 | Hold a rounded open mouth with raised brows or wide eyes for at least 0.75 seconds. |

The laugh emoji lasts 4 seconds. The detector uses visible expressions only, so a sustained smile can trigger it even in silence. Small or blurred hands can still be missed. Use the picker to send any emoji directly.

Automatic reactions start at least 2.6 seconds apart. After three in a rolling minute, the gap grows to 8 seconds, then to 15 seconds after five. The limit is six per rolling minute. Older reactions drop out automatically. Manual picks keep their usual timing.

The detector uses the published camera while the call page is visible. It stops when the camera turns off, the page is hidden or you leave. It ignores private device previews and screen shares. Recognition runs on the device. Only the reaction ID goes into the reaction message. Publishing your call video works as usual.

Prepare the local worker and models when building your app.

```sh
node node_modules/@humanlike/avatar/dist/prepare-gestures.mjs public/avatar-gestures
```

Serve the resulting directory at `/avatar-gestures/` on the page’s origin. Use `application/wasm` for WASM files. If you restrict workers with a content security policy, allow same-origin workers and allow `'wasm-unsafe-eval'` in the worker’s `script-src`.

The gesture classifier supplies hand landmarks as well as a thumbs-up prediction. If it fails, a separate hand model can take over. The face model reads head movement and expression scores. When palms overlap, the worker can also check for repeated inward motion near recently tracked hands using a 96 × 64 sample. Browsers without worker canvas support use hand landmarks alone for claps. If the worker is unavailable, you can still choose an emoji manually.

For manual reactions only, set `gestureReactions={false}` in React or `data-gesture-reactions="false"` in HTML.

### Choosing devices

In Full and custom layouts, use the arrows beside the microphone and camera. Each list opens over the other controls, with a check next to the selected device. Use the arrow keys to browse, Enter to select and Escape to close the list. Opening a menu leaves your sharing settings unchanged.

* **Camera**. The camera menu starts a private preview automatically when the browser confirms access. Otherwise, choose **Preview camera** and allow access. Switch cameras in the list to check framing. Closing the menu stops the private preview. Use the main camera button to share video. If your camera is already on, the menu shows the live call feed.
* **Microphone**. If device names are hidden, **Show audio devices** briefly opens the mic to list available inputs and speakers. You stay muted. The meter shows your level when your call microphone is on.
* **Speaker**. Choose an output and use **Test speaker** for a local chime. If the browser only offers **System default**, use your system sound settings.

### Automatic Picture in Picture

The player can keep the avatar in a floating window without an extra button. How it opens depends on the browser.

* **Safari**. Clicking **Join call** in the waiting room requests a 16:9 window immediately. Safari needs a user gesture and can decline a request made later when you switch tabs. Mount the waiting room and player under the same parent. If you nest them in different wrappers, mark their shared call container with `data-avatar-call`. Give each call its own container.
* **Direct entry on Safari**. If the player is already mounted, add `data-avatar-start` to your existing Join or Play button inside the same `data-avatar-call` container. The click requests PiP while starting playback. A page that starts entirely on its own cannot guarantee a floating window.
* **Browsers with automatic PiP on tab switch**. Serve the page over HTTPS and switch tabs during the call. Browsers can require permission, an active microphone or camera, or recent audible playback. The player never turns on a device for this.

If the browser declines, the call stays on the page. Safari keeps the Join window open across tab switches until you dismiss it or leave the call. A window opened automatically on a tab switch closes when you return. The browser controls its final size and placement.

Only the avatar appears in the floating window. Your camera, shared screen, chat and controls stay in the call. Use `selfView="pip"` for the separate, draggable camera tile inside the page.

### Camera and screen layouts

```jsx
<Avatar room={room} controls frame="meet" selfView="pip" screenView="thumbnail" />
```

This keeps the avatar large and shows your camera and shared screen in separate corners. In plain HTML use `data-self-view="pip" data-screen-view="thumbnail"`.

| Setting | Layout |
| --- | --- |
| `selfView` | `pip` shows a movable camera preview. `side-by-side` places it beside the avatar. The default is `pip` with the camera control and `hidden` otherwise. |
| `screenView` | `thumbnail` shows a movable screen preview. `pip` keeps the screen large with the avatar on top. `side-by-side` puts the screen to the left of the faces. The default is `thumbnail` with the screen control and `hidden` otherwise. |

Tap a thumbnail to make it large. Tap the avatar to restore the layout. Drag a thumbnail and release it to glide to the nearest corner. Drop it on another thumbnail to swap corners. With reduced motion enabled, thumbnails dock immediately. Drag the inside corner to resize. With a thumbnail focused, use the arrow keys to move it, `+` or `-` to resize and `0` to reset its size.

These settings display existing local LiveKit tracks. The self preview is mirrored and muted. Changing the layout never starts capture. Hiding a tile keeps that track published. Use **Turn off camera** or **Stop sharing** to stop publishing.

### Call info and participants

Open **More options** and choose **Call info** or **Participants** (**People** on phones). Wide framed calls also show both shortcuts on the right of the toolbar. Include `"info"` and `"participants"` independently in custom controls.

```jsx
<Avatar room={room} frame="meet" controls={["mic", "camera", "info", "participants", "leave"]} />
```

**Call info** samples incoming and outgoing audio and video once a second while open. The charts show media bitrate in kbps or Mbps. Playback from a local recording counts as zero incoming call traffic. Connection quality, round trip time, jitter and packet loss appear when available.

**Participants** shows everyone in the room, including you. The count, names, microphone, camera and screen sharing indicators follow the live room.

### Speaking indicators and gallery view

The microphone button fills as you speak. Blue bars follow the speaker’s audio level on the avatar, participant tiles and in the Participants list. Muting your microphone clears your indicator.

Focus is the default. Choose **Participants** then **Gallery view** to keep everyone visible, even with cameras off. To start in Gallery, set `participantView="gallery"` in React or `data-participant-view="gallery"` in plain HTML.

```jsx
<Avatar room={room} controls frame="meet" participantView="gallery" />
```

Gallery places tiles beside the avatar or below it on narrow screens. Each tile shows an initial until the first frame arrives from a camera track the room already receives. Gallery replaces your self preview and keeps screen sharing separate. Switching back to Focus restores your camera layout. Neither view starts capture or changes subscriptions.

Use `onParticipantViewChange` to follow the viewer’s choice of `"focus"` or `"gallery"`. Gallery works with full and custom controls. Include `"participants"` in a custom list to show the switch.

### Chat and phone

**Chat** uses LiveKit text streams on `lk.chat`. Everyone in the room can read messages. Grant `canPublishData` to send. The player keeps the last 100 messages in memory while chat is enabled. If your app already handles this topic, omit `"chat"` and use your existing chat UI.

When chat is closed, incoming messages appear in a white bubble for seven seconds. Hover over the bubble or focus it to keep it visible. Select it to open chat, or dismiss it with × or Escape to keep the unread dot. Blue underlined links open in a separate tab in both views.

**Quick replies** work whenever chat is enabled and you can send messages. Choose **Got it** to send that text to everyone or **Reply** to type in the bubble. An incoming message won’t replace a reply in progress. If you dismiss the bubble, your draft stays in chat.

**Shared links** appears automatically when someone shares a web address in chat. Select the link count on a bubble or **Shared links** in chat to see the addresses, who last shared them and a copy button for each one. The count includes each distinct address once across the last 100 messages. Return with **Back to chat** or Escape.

Open **More options** (⋮) and choose **Join by phone** (**Phone** on mobile) for the room number and PIN. Use an existing inbound number with routing to the same LiveKit room. The player opens the device dialer only when the viewer selects **Open dialer**. It does not create phone routes or place outbound calls.

```jsx
const dialIn = { number: roomPhoneNumber, pin: roomPin };
<Avatar room={room} controls={["mic", "chat", "phone", "leave"]} dialIn={dialIn} />
```

Use an international number beginning with `+`. The optional PIN is a string of digits. In plain HTML set `data-controls="mic chat phone leave"` and return `dialIn` alongside `url` and `token` from your viewer endpoint. Use `data-dial-in` and `data-pin` only for public dial-in details.

### Framed controls

Choose a visual style for Full or a custom control list. The controls and room stay the same when the style changes.

```jsx
<Avatar room={room} controls frame="humanlike" />
```

| Frame | Appearance |
| --- | --- |
| `"humanlike"` | Matches the waiting room with a white frame, blue active controls and light panels. |
| `"plain"` | White icons share a floating glass toolbar over the video. |
| `"meet"` | Rounded tiles, circular controls and a dark toolbar. |

In plain HTML, set `data-controls="full"` and `data-frame="humanlike"`, `data-frame="plain"` or `data-frame="meet"` on the script. Plain keeps the full set of actions. Minimal shows just the microphone and leave buttons.

The frame fits inside the player dimensions. The avatar name and **You** appear on their respective tiles with matching labels in side-by-side view. Switching frames keeps the call and chat open. Portrait and Minimal keep their original layouts.

### Floating controls

Omit `frame` for floating controls. Full mode shows the agent’s name. Set `label` to override it or add a name to a custom button list. Choose a placement with `labelStyle` in React or `data-label-style` in HTML.

| Style | Placement |
| --- | --- |
| `plain` (default) | White text in the upper left |
| `frosted` | Upper left on frosted glass |
| `meet` | Google Meet style with white text in the lower left |
| `interview` | Humanlike’s interview label in the lower left on a dark, blurred background |

On narrow tiles the toolbar moves below the name. Portrait and Minimal keep the name hidden.

```jsx
const controls = ["mic", "screen", "leave"];

<Avatar room={room} controls={controls} label="Minas Kontis" labelStyle="frosted" />
```

For plain HTML, use the hosted script or `example/humanlike-avatar.iife.js` from the preview bundle with the same presets or a list of buttons separated by spaces. Use `data-label` and `data-label-style="frosted"` to set the name and style.

```html
<script src="./humanlike-avatar.iife.js" data-livekit data-controls="minimal"></script>
```

</details>

**Check the connection.** Ask the agent to speak. Look for lip movement and listen for a single voice. Join from another browser to confirm that late viewers see the same portrait.

### How the avatar connects

| Mode | Agent server | Viewer |
| --- | --- | --- |
| Video | Sends synthesized speech to a private Humanlike session. A linked participant relays the returned face and voice into LiveKit. | Standard LiveKit camera and microphone tracks. A track recording can include the face. |
| Client | Publishes the agent’s usual audio and a public render description. | The browser animates a LOCO head or body. Track recordings omit the browser-drawn face. |

The LiveKit token, private room links and photo URL stay out of participant attributes. Video requires outbound WebRTC and CPU on the agent server for decoding and republishing. Speech completion is estimated because the rendering service does not acknowledge the exact playback time. Video and client usage may have different rates.

The same React component also works outside LiveKit. Use `<Avatar connection="rooms" room={room} render={session.render} />` for Humanlike Rooms or `<Avatar connection="audio" track={track} render={session.render} />` for a browser audio track. Both need a client render description. If a Humanlike Rooms session delivers video instead, display its video track in a `<video>` element.

## Models

### LiveKit avatars

Choose the face by ID. Both generations run on **LOCO 1** (`humanlike/loco-1`). The current catalog offers video and client rendering for the original head. The v2 heads currently use the browser. The plugin reads `render_modes` for each catalog ID.

| Portrait | Head | Python |
| --- | --- | --- |
| Minas, original | v1 | `await start_avatar(session, "minas_kontis")` |
| Minas, updated | v2 | `await start_avatar(session, "minas_kontis_v2")` |
| Minas, Atrium | v2 | `await start_avatar(session, "minas_atrium")` |
| Minas, Webcam | v2 | `await start_avatar(session, "minas_webcam")` |

<details>
<summary>List the avatars available to your API key</summary>

Run this request on the agent server.

```sh
curl -fsS "$HUMANLIKE_API_URL/v1/avatar/avatars" \
  -H "Authorization: Bearer $HUMANLIKE_API_KEY"
```

Filter `data` by `model` and pass the chosen entry’s `id` as `avatar_id`. The catalog lists shared faces. Copy your workspace avatar ID from Studio.

</details>

### Other Humanlike models

For a direct [Humanlike Rooms](https://humanlike.co/docs/avatars/rooms) integration, use the HTTP API below. The LiveKit helper handles the HOMO 1 connection for you. Custom LOCO 1 ZIP files require a direct Rooms video session.

<details>
<summary>HOMO 1 and custom LOCO 1 request examples</summary>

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

For a saved photo, replace `avatar` with `{"id": "av_…"}` using the full ID from Studio. Use one image source per request.

Your server chooses the voice. Use `session.audio.voice` for a Studio preference or supply your own provider and voice ID to your TTS. Stream the resulting mono 24 kHz PCM audio to `session.transport.agent_url`. For trusted profiles, your agent can also use `session.agent.languages` and `session.agent.system_prompt` when present. Keep the agent URL and instructions on your server.

**LOCO 1** accepts a custom ZIP file for Rooms video sessions. This example uses the same exported head as the default LOCO 1 portrait.

```json
{
  "model": "humanlike/loco-1",
  "avatar": {
    "asset_url": "https://media.humanlike.co/avatars/loco-1/minas_kontis-11c78f98.zip"
  }
}
```

</details>

**HEAD 1** is available as a [recorded research demo with FounderLike Take 55](https://media.humanlike.co/founderlike/take-55.mp4?v=0525041d). A session request for `humanlike/head-1` returns HTTP 422 with `model_unavailable`.

## API reference

### `start_avatar(session, source=None, ...)`

Pass your LiveKit `AgentSession` and an optional avatar ID or HTTPS photo URL. You can also use `avatar_id=` or `image_url=`. Choose one source. All other options are keyword-only.

To stop early, keep the result with `avatar = await start_avatar(session, source)` and call `await avatar.aclose()`. For the two-step API, use `humanlike.AvatarSession(avatar_id=...)` or `humanlike.AvatarSession(image_url=...)`, then call `await avatar.start(session, room=ctx.room, agent=agent)`.

| Argument | Behavior |
| --- | --- |
| `room` | Defaults to the current LiveKit job’s room. Pass a connected room outside a job. |
| `agent` | Your LiveKit agent. Required for inline languages or a prompt. |
| `avatar_id` | A catalog or Studio ID. Omit both ID and photo to use `minas_kontis`. Unknown IDs fail. |
| `image_url` | An HTTPS photo for HOMO 1. Mutually exclusive with `avatar_id`. Requires the `video` extra. |
| `avatar_provider` | `humanlike` is the only avatar provider supported by this plugin. |
| `model` | Inferred from the catalog or Studio profile. A photo URL selects `humanlike/homo-1`. |
| `render` | `"auto"` prefers video when supported. `"video"` requires native tracks. `"client"` requires a browser-renderable avatar. |
| `voice_provider` | `azure`, `cartesia` or `elevenlabs`. Checks the TTS configured on `AgentSession`. Omit to infer it. |
| `voice_id` | Voice name or ID for that TTS. Overrides a saved voice. Without a voice preference the agent keeps its own voice. |
| `use_saved_voice` | Defaults to `True`. Set to `False` to ignore the Studio voice. |
| `use_saved_instructions` | With `agent=agent`, saved instructions apply by default. Set to `False` to use only your own prompt and languages. |
| `languages` | One to twelve codes, such as `["el-GR", "en-US"]`. One code also sets the language on a supported TTS. Multiple codes guide replies and leave multilingual speech configuration to your app. |
| `system_prompt` | Up to 4,000 characters appended to existing text instructions. Inline values override the corresponding Studio fields. Pass `agent=agent` to `start` when supplying a prompt or languages. |
| `api_key`, `api_url` | Override the corresponding server environment variables. |
| `start_timeout` | Seconds per catalog or session request, token creation and video connection. Defaults to `30`. |
| `conn_options` | LiveKit `APIConnectOptions` for connection timeouts and retries. Retries reuse one idempotency key. |
| `http_session` | An open `aiohttp.ClientSession`. Required outside a LiveKit job. The caller owns it. |

### Session lifecycle

Calling `await start_avatar(...)` starts a metered Humanlike session. Its lifetime is independent of the number of viewers.

- **Remove a viewer.** Select **Leave room** or call `detach()` if your app mounted the avatar. The agent and other viewers are unaffected.
- **Stop the avatar for everyone.** Call `await avatar.aclose()` in Python. This ends metering and clears the attribute. Client mode leaves the agent’s usual audio connected. Video mode disconnects the linked participant and its voice, so close it with the voice session.
- **Shut down the job.** LiveKit calls `aclose()` automatically. The plugin also schedules cleanup at the API’s session time limit. Outside a job, call `aclose()` in a `finally` block before closing the HTTP session.

## Troubleshooting

<details>
<summary>I hear the agent but see no face</summary>

1. Inspect the agent’s `humanlike.avatar.render` attribute. If it is empty, check the agent’s permissions and confirm the avatar session is active.
2. For the single tag, check the response from `POST /viewer-token`. In an existing app, verify that `mount` received the connected room and its container has a visible size.
3. For `avatar.render_mode == "video"`, check the camera subscription on `avatar.avatar_identity`. For `"client"`, check that the browser renderer is mounted.

</details>

<details>
<summary>The mouth stays still or the voice plays twice</summary>

For a still mouth, verify the microphone track subscription and enable playback from a click or tap. For an echo, remove any other audio element that plays the same agent track.

</details>

<details>
<summary>The API returns <code>transport_removed</code> or <code>unknown_avatar</code></summary>

- `transport_removed` means the request used a retired transport. Verify that the running agent imports this checkout and sends `rooms` for video or `external` for client rendering.
- For `unknown_avatar`, [list the available avatars](#models) and confirm the selected ID or check Studio access.

</details>

For a session-specific issue, capture `avatar.session_id` and `avatar.model` while the session is active. Keep API keys and room tokens out of logs.
