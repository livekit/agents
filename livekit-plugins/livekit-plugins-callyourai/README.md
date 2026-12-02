# callyour.ai plugin for LiveKit Agents

Support for [callyour.ai](https://callyour.ai) virtual avatars: a lip-synced, photo-real face
for your voice agent, made from one photo.

## Installation

```bash
pip install livekit-plugins-callyourai
```

## Pre-requisites

You'll need an API key from callyour.ai, set as the environment variable `CALLYOURAI_API_KEY`.
Sign-up works over the API, so a coding agent can do it too: see
[api.callyour.ai/llms.txt](https://api.callyour.ai/llms.txt). New accounts get free credit after
confirming their email, and a ready-made avatar can be used without uploading a photo.

## Usage

```python
from livekit.agents import AgentSession
from livekit.plugins import callyourai

session = AgentSession(...)
avatar = callyourai.AvatarSession(avatar_id="...")
await avatar.start(session, room=ctx.room)
await session.start(agent=..., room=ctx.room)
```

Optional:

- `wait_seconds=60` waits in a queue when every avatar is busy; the agent talks voice-only
  until the avatar is live.
- `hd=True` uses Live HD; `upgrade_to_hd=True` starts on a normal avatar and switches to Live HD
  mid-call.
- `await avatar.set_mood("friendly")` and `await avatar.set_action("wave")` change the face and
  play gestures.
