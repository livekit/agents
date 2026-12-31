# Aniwaffle plugin for LiveKit Agents

Support for Japanese and English text-to-speech with [Aniwaffle](https://aniwaffle.com/) in LiveKit Agents.

See the [Aniwaffle integration docs](https://docs.livekit.io/agents/models/tts/aniwaffle/) for more information, and the [Aniwaffle docs](https://aniwaffle.com/docs) for the API, models and voices.

## Installation

```bash
pip install livekit-plugins-aniwaffle
```

## Pre-requisites

You'll need an API key from Aniwaffle. It can be set as an environment variable: `ANIWAFFLE_API_KEY`. You can create one in [Aniwaffle Studio](https://aniwaffle.com/app/keys).

## Usage

```python
from livekit.agents import AgentSession
from livekit.plugins import aniwaffle

session = AgentSession(
    tts=aniwaffle.TTS(voice="builtin_voice_051"),  # Maki
    # ... stt, llm, etc.
)
```

- **Voices:** the default is Nagi (`builtin_voice_062`). `GET https://aniwaffle.com/v1/voices` lists the voices your account can use.
- **Models:** the default is Waffle Mono Flash (`waffle:0.1-flash-preview`). See the [model IDs](https://aniwaffle.com/docs/models) for the others.
- **Sample rate:** the default is 24 kHz, which every plan supports. `sample_rate=44100` and `sample_rate=48000` need a Creator or Pro plan.
- **Japan endpoint:** set `base_url="https://jp.aniwaffle.com"`.

### Delivery cues

Replies can carry [Waffle tags](https://aniwaffle.com/docs/emotion-tags), such as `<happy>一緒に行こう！</happy>` or `[laughing]`. The plugin sends them on and removes other markup. Some tags can stay visible in the transcript, so check what your users see.

### Stereo

Waffle Stereo returns two channels, and a room plays one by default. Set the room's audio output to two channels, or the speech plays at half speed:

```python
from livekit.agents import AgentSession, room_io
from livekit.plugins import aniwaffle

session = AgentSession(
    tts=aniwaffle.TTS(model="waffle:0.1-stereo-preview"),
    # ... stt, llm, etc.
)
await session.start(
    agent=agent,
    room=ctx.room,
    room_options=room_io.RoomOptions(
        audio_output=room_io.AudioOutputOptions(num_channels=2),
    ),
)
```

The channel count is fixed for the session, so `update_options` does not switch between mono and stereo models.

### Short sentences

Replies are divided by LiveKit's `blingfire.SentenceTokenizer`, which joins short sentences. To start speaking after the first one, for example with short Japanese sentences, pass a tokenizer that keeps them apart:

```python
from livekit.agents import tokenize

tts = aniwaffle.TTS(tokenizer=tokenize.blingfire.SentenceTokenizer(min_sentence_len=1))
```
