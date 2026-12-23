# Selvia AI plugin for LiveKit Agents

Give a LiveKit voice agent a face with a realistic 3D avatar from [Selvia AI](https://selviaai.com). The avatar joins the
room as its own participant and speaks your agent's voice, with matching lips, facial expressions and body language.
Your agent keeps its own speech recognition, model and voice.

See the [Selvia AI integration docs](https://docs.livekit.io/agents/models/avatar/plugins/selviaai/) for more information.

## Installation

```bash
pip install livekit-plugins-selviaai
```

## Pre-requisites

- An API key with the permissions `read` and `sessions`, from the [Selvia AI console](https://console.selviaai.com) →
  Developers. It can be set as an environment variable: `SELVIAAI_API_KEY`
- The id of one of your avatars: it is on the avatar's page in the console.

The plugin makes the avatar's join token with your own LiveKit credentials (`LIVEKIT_URL`, `LIVEKIT_API_KEY`,
`LIVEKIT_API_SECRET`). Only that token is sent to Selvia AI. Your LiveKit server must be reachable from the internet.

## Usage

```python
from livekit.plugins import selviaai

avatar = selviaai.AvatarSession(agent_id=123)  # SELVIAAI_API_KEY from env
await avatar.start(session, room=ctx.room)  # before session.start
await session.start(agent=Agent(...), room=ctx.room)
```

`start()` returns once the avatar is in the room, normally after 2 to 8 seconds. When no avatar is free, one is started
for you: that takes about 90 seconds, and `start()` waits for it up to 3 minutes. The session ends when the agent session
closes, when your agent leaves the room, or when you call `aclose()`. On a free account it ends after 5 minutes.

If the avatar leaves before your agent does, the agent goes on with its own voice, and the log says why the avatar left.

### Emotions

The face follows the emotion of what is said, with nothing to tag. It is richest with `AgentSession(expressive=True)` and
a voice that supports it: your model writes the mood, and the voice and the face both follow. Without it the avatar goes
by the words. Voices that report word times make the timing of the expressions more exact. Leave `use_tts_aligned_transcript`
off (the default) with `expressive=True`: aligned transcripts don't contain the mood, so the face would go by the words only.

### While the avatar is live

```python
await avatar.set_stage(camera="close")  # far, mid, close, or auto to let the avatar choose again
await avatar.set_stage(backdrop="library")
await avatar.set_expression("enthusiasm", intensity=0.8)  # wins over the mood of the words
```

## Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `agent_id` | required | Your avatar. |
| `avatar_id` | the avatar's own | Another face for this session. |
| `look` | the avatar's own | Another studio look for this session, e.g. `{"backdrop": "library", "face_light": 1.1}`. |
| `external_user_id`, `external_session_id` | none | Your own ids, given back in the session's record. |
| `api_key` | `SELVIAAI_API_KEY` | Your Selvia AI API key. |
| `api_url` | `SELVIAAI_API_URL` or `https://talk.selviaai.com` | Selvia AI API base URL. |
| `avatar_participant_identity` | `"selviaai-avatar-agent"` | The LiveKit identity the avatar joins under. |
| `avatar_participant_name` | `"selviaai-avatar-agent"` | The LiveKit display name the avatar joins under. |

If the avatar can't start, `start()` raises `selviaai.SelviaAIException` with a `code`, such as `concurrency_limit` or
`room_join_failed` ([all codes](https://selviaai.com/docs/api/reference/errors)). Catch it to go on with the voice alone.
