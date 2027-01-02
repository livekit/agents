# Kasamila plugin for LiveKit Agents

Support for the [Kasamila](https://www.kasamila.com/) virtual avatar.

Kasamila renders a real-time, voice-driven whole-body digital human **in the end user's browser**, driven by the agent's existing audio track. The agent keeps its normal STT, LLM, TTS, turn detection, and room audio output. This plugin does not publish a second video participant.

See the [Kasamila runtime docs](https://www.kasamila.com/portal/docs/native-v8?lang=en) and the [LiveKit integration guide](https://github.com/kasamila/kasamila-dev/tree/main/examples/realtime-integrations/livekit) for more information.

## Client requirement

Frontends must use the Kasamila browser binding [`@kasamila/livekit`](https://www.npmjs.com/package/@kasamila/livekit) (npm, version 0.1.0). A client that only waits for an avatar worker's video track will show audio only.

## Installation

```bash
pip install livekit-plugins-kasamila
```

## Pre-requisites

You'll need a [Kasamila workspace](https://www.kasamila.com/portal) with a published avatar. Set these environment variables:

- `KASAMILA_AVATAR_ID` — 12-digit avatar id
- `KASAMILA_TEMPLATE_CODE` — 3-digit template code (defaults to `001`)
- `KASAMILA_API_KEY` — backend only; used to mint short-lived browser sessions
- `KASAMILA_RESOURCE_BASE_URL` — HTTPS resource directory ending in `/`, or set `KASAMILA_MANAGED_MEDIA=1` for managed templates

## Usage

Call `avatar.start()` after `ctx.connect()`. Keep the standard room audio output.

```python
from livekit.plugins import kasamila

await ctx.connect()
avatar = kasamila.AvatarSession()
await avatar.start(session, room=ctx.room)
await session.start(room=ctx.room, agent=agent)
```

The plugin adds public Kasamila identifiers to the connected agent participant and clears them on job shutdown.

An authenticated backend mints a short-lived, origin-bound browser session. Return the result as JSON with `Cache-Control: no-store`.

```python
async with kasamila.KasamilaAPI() as client:
    bootstrap = await client.create_session(origin="https://app.example.org")
```
