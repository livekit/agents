# Akapulu plugin for LiveKit Agents

Support for [Akapulu Labs](https://akapulu.com) talking avatars.

See the [Akapulu docs](https://docs.akapulu.com) for setup.

## Installation

```bash
pip install "livekit-agents[akapulu]"
```

## Pre-requisites

Environment variables:

- `AKAPULU_API_KEY`
- `AKAPULU_AVATAR_ID`
- `LIVEKIT_URL`
- `LIVEKIT_API_KEY`
- `LIVEKIT_API_SECRET`

## Usage

```python
from livekit.plugins import akapulu

avatar = akapulu.AvatarSession(show_ai_label=True)
await avatar.start(agent_session, ctx.room)
await agent_session.start(room=ctx.room, agent=my_agent)
await avatar.wait_until_call_ready()
```

`AvatarSession` mints the Avatar participant JWT, starts a LiveKit-transport session
on Akapulu Labs, opens the worker sockets, and forwards assistant PCM. Connect the
agent room (`agent_session.start`) before `wait_until_call_ready`: that wait needs
the room connected so it can see Avatar video. The Akapulu worker joins the room and
publishes the avatar video and audio.
