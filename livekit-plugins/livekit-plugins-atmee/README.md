# Atmee plugin for LiveKit Agents

Give a LiveKit voice agent a face with an [Atmee](https://www.atmee.ai/) avatar. The avatar joins
the room as its own participant and speaks with lips in sync, in one of two ways:

- `atmee.AvatarSession` alone: the avatar lip-syncs the agent's audio. Your agent keeps its own
  speech recognition, model and voice.
- With `atmee.TTS` (text mode, v2 avatars): the avatar speaks the agent's LLM replies in its own
  voice.

Any Atmee avatar renders by its id, v1 (a talking head generated from a single portrait) or v2
(moves as a whole). Create avatars in the [Atmee studio](https://www.atmee.ai/docs/studio/create-an-avatar),
with the [Atmee API](https://www.atmee.ai/docs/api/create-avatar) or with
`create_avatar()` on an `atmee.AtmeeAPI` client. The
[avatar example](https://github.com/livekit/agents/tree/main/examples/avatar) includes both Atmee modes.

See the [Atmee integration docs](https://docs.livekit.io/agents/models/avatar/plugins/atmee/) for more information.

## Installation

```bash
pip install livekit-plugins-atmee
```

## Pre-requisites

You'll need an API key from Atmee, created at [atmee.ai/studio/api-keys](https://www.atmee.ai/studio/api-keys).
It can be set as an environment variable: `ATMEE_API_KEY`

The plugin mints the avatar participant's join token with your own LiveKit credentials
(`LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`); only that token is sent to Atmee.

## Usage

```python
from livekit.plugins import atmee

avatar = atmee.AvatarSession(avatar_id="...")  # ATMEE_API_KEY from env
await avatar.start(session, room=ctx.room)  # before session.start
await session.start(agent=Agent(...), room=ctx.room)
```

`start()` returns once Atmee has acknowledged the session; the avatar's video and audio tracks
appear in the room a few seconds later. It first reads the avatar's generation:
a v1 start may take up to 1 minute (3 with `wait_for="avatar_joined"`). The first v2 session after
a quiet period can take a few minutes, so a v2 start may take up to 5 (7.5). The session ends when
your agent leaves the room, when `aclose()` runs (registered as a job shutdown callback), or at
`max_duration_seconds`. If `aclose()` runs while `start()` is still waiting, the render that start
opens is ended and `start()` raises `atmee.AtmeeException` with `code="closed"`.

### Start the agent first

Started before `session.start()`, the avatar carries the agent's voice from the first word, but a
slow v2 start keeps the user waiting with no agent. To let the agent talk right away and give it a
face once the avatar is in the room, start the avatar after the session, without awaiting it:

```python
await session.start(agent=Agent(...), room=ctx.room)  # the agent speaks with its own voice

async def attach_avatar() -> None:
    avatar = atmee.AvatarSession(avatar_id=avatar_id, wait_for="avatar_joined")
    try:
        await avatar.start(session, room=ctx.room)  # the agent's voice moves to the avatar
    except atmee.AtmeeException:
        logger.warning("continuing without an avatar", exc_info=True)

attach_task = asyncio.create_task(attach_avatar())  # keep a reference
```

### Renderer replacement

When the machine rendering the avatar retires or is lost, the plugin starts a replacement under the
same identity and moves the agent's audio to it, then emits `avatar_replaced` with the new
`AvatarSessionInfo`. Each replacement is billed as its own render within what is left of
`max_duration_seconds`. If none can be started, it emits `avatar_lost` (with the error, if any) and
gives the agent back its previous audio output, if it had one. An `atmee.TTS` then goes on
voicing the replies there, without the face:

```python
@avatar.on("avatar_lost")
def on_avatar_lost(error: Exception | None) -> None:
    session.shutdown()  # or carry on without the avatar
```

### Face direction

`set_emotion()` sets the avatar's emotion until the next call, and `gesture()` makes it perform a
short gesture described in a few words. Both show about 2 seconds after the call:

```python
avatar.set_emotion("happy")  # one of atmee.EMOTIONS
avatar.gesture("waves hello", seconds=2)
```

Emotions and gestures need a v2 avatar: a v1 avatar's face follows the conversation on its own and
ignores them. To have the LLM direct the face in time with its words, use text mode.

## Text mode

`atmee.TTS` speaks the agent's replies in the avatar's voice. Text mode needs a v2 avatar: with a
v1 avatar, each reply raises `atmee.AtmeeStatusError` with `code="avatar_has_no_voice"`.

Enable [expressive mode](https://docs.livekit.io/agents/models/tts/expressive/) on the
agent or session to let the LLM steer the voice and face together. LiveKit adds the
expression instructions, converts the markers before synthesis and keeps them out of
captions. The LLM can also ask for one gesture per reply, such as "waves hello", where it
should happen in the words; `avatar.gesture()` makes one from code.

```python
session = AgentSession(
    stt=...,
    llm=...,
    tts=atmee.TTS(avatar_id=avatar_id),
    expressive=True,
    use_tts_aligned_transcript=True,
)
avatar = atmee.AvatarSession(avatar_id=avatar_id)
await avatar.start(session, room=ctx.room)
await session.start(agent=Agent(instructions="You are a helpful assistant."), room=ctx.room)
```

| Parameter | Default | Description |
| --- | --- | --- |
| `avatar_id` | required | The Atmee v2 avatar whose voice to use. |
| `api_key` | `ATMEE_API_KEY` | Your Atmee API key. |
| `api_url` | `ATMEE_API_URL` or `https://api.atmanity.us` | Atmee API base URL. |
| `language` | not set | BCP 47 language code of the conversation, such as `en` or `fr-FR`. A hint: the voice also infers the language from the text. |

In expressive mode, LiveKit groups text into sentences to keep expression markers intact.
Atmee sends those sentences as parts of one reply. With `use_tts_aligned_transcript=True`,
captions use the word timings returned by Atmee.

Atmee streams the audio back over one speech session for the conversation. It is billed for
the speech it voices and ends with the job. An agent session never closes its agents' TTS:
call `aclose()` on one you stop using before the job ends, as the example does when its agent
hands off.

A speech session opened while the `AvatarSession` of the same avatar renders is linked to that
render and shares its slot among your plan's concurrent sessions. One opened for another avatar,
or before the avatar has started, takes a slot of its own for as long as it lasts: starting the
agent session first opens it then, so start the avatar first, as above, to use one slot.

## AvatarSession parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `avatar_id` | required | The Atmee avatar to render. |
| `api_key` | `ATMEE_API_KEY` | Your Atmee API key. |
| `api_url` | `ATMEE_API_URL` or `https://api.atmanity.us` | Atmee API base URL. |
| `avatar_participant_identity` | `"atmee-avatar-agent"` | The LiveKit identity the avatar joins under. Must be unique per concurrent avatar in a room. |
| `avatar_participant_name` | `"atmee-avatar-agent"` | The LiveKit display name the avatar joins under. |
| `max_duration_seconds` | `3600` | Hard ceiling of the session. |
| `wait_for` | `"initializing"` | `"avatar_joined"` makes `start()` block until the avatar is in the room; connect the agent to the room first (`await ctx.connect()`): the avatar starts publishing only once the agent is there. |
| `metadata` | `None` | Free-form JSON stored with the session on the Atmee side. |

`AvatarSession` and `AtmeeAPI` failures raise `atmee.AtmeeException`, a LiveKit `APIError`, with `status_code`, `code` and
`message`: `atmee.AtmeeStatusError` when the API answered with an error, `atmee.AtmeeConnectionError`
when it could not be reached and `atmee.AtmeeTimeoutError` when it did not answer in time.
`atmee.AtmeeNoCapacityError` (check `retry_after`), `atmee.AtmeeAvatarNotReadyError` and
`atmee.AtmeeAvatarBusyError` (the avatar is already in another live session) are subclasses worth
handling. `atmee.AtmeeAvatarWarmingError` means a v2 avatar was still getting ready when the
start's wait ran out; nothing was billed, and you can try again after `retry_after`.
