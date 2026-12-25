# Akapulu plugin for LiveKit Agents

Support for [Akapulu Labs](https://akapulu.com) talking avatars.

See the [Akapulu integration docs](https://docs.livekit.io/agents/models/avatar/plugins/akapulu/) for more information.

## Installation

```bash
pip install "livekit-agents[akapulu]"
```

## Pre-requisites

Environment variables, or the matching `AvatarSession` and `start` arguments:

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
await avatar.wait_for_join()
```

`AvatarSession` mints the Avatar participant JWT, starts a LiveKit-transport session
on Akapulu Labs, and sends assistant audio to the avatar worker with
`DataStreamAudioOutput`. Connect the agent room (`agent_session.start`) before
`wait_for_join`: that wait needs the room connected so it can see the Avatar
participant and video track. The Akapulu worker joins the room and publishes the
avatar video and audio.
