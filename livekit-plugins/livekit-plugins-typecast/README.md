# Typecast plugin for LiveKit Agents

Generate speech with [Typecast](https://typecast.ai/docs).

## Setup

```bash
pip install livekit-plugins-typecast
export TYPECAST_API_KEY="your-api-key"
```

Select a voice that supports your model from the [voice catalog](https://typecast.ai/docs/api-reference/voices/list-voices).
Built-in and custom voice IDs are supported.
The plugin recognizes `ssfm-v21`, `ssfm-v30`, and `ssfm-v31`.
Check the selected voice's supported models before you synthesize.

```python
from livekit.plugins import typecast

speech = typecast.TTS(
    voice="YOUR_VOICE_ID",
    model="ssfm-v31",
    language="kor",  # ISO 639-3; omit for automatic language detection
    prompt_options=typecast.PromptOptions(emotion_type="smart"),
    timestamp_granularity="word",
)
```

`PromptOptions` supports preset emotion and Smart Emotion.
Smart Emotion supports optional `previous_text` and `next_text` on compatible models.
`OutputOptions` supports WAV or MP3, pitch, tempo, volume or target LUFS, and silence removal.
Volume and target LUFS cannot be used together.
See the [Typecast streaming API reference](https://typecast.ai/docs/api-reference/text-to-speech/streaming-with-timestamps) for options and model compatibility.

## Native sentence streaming

Use `speech.stream()` to send incremental text input.
The plugin buffers input until it detects a sentence boundary, then synthesizes that sentence and emits audio as it arrives.
This is the plugin's native streaming input path; it does not use LiveKit's `StreamAdapter`.
Use the plugin directly for word- or character-level alignment.
Wrapping it explicitly in `StreamAdapter` can reduce alignment to sentence level.

`timestamp_granularity` accepts `"word"` or `"character"`.
Word timestamps are the default.
Character timestamps can be more useful for Japanese and Chinese.
Set `use_tts_aligned_transcript=True` in `AgentSession` to use the generated alignment for LiveKit transcription:

```python
from livekit.agents import AgentSession
from livekit.plugins import typecast

speech = typecast.TTS(
    voice="YOUR_VOICE_ID",
    model="ssfm-v31",
    language="eng",
    timestamp_granularity="word",
)

session = AgentSession(tts=speech, use_tts_aligned_transcript=True)
```

The example configures TTS and aligned transcripts for an `AgentSession`.
Add your agent, room connection, and session start code for your application.

## Timestamp and audio limitations

Typecast can deliver timestamp alignment after it has delivered the corresponding audio.
Captions can therefore appear late.
LiveKit's transcript synchronizer does not guarantee sample-accurate alignment.

Streaming processes input one sentence at a time, so the first audio waits for a sentence boundary.
Inputs longer than 2,000 characters are split across synthesis requests.
A network error after audio has been emitted can leave the reply incomplete; the plugin does not automatically retry that request.

The plugin supports LiveKit Agents 1.9.0 and later.
On 1.9.0, a session with TTS-aligned transcripts and transcription synchronization disabled can include unspoken words in captions and conversation history.
This can occur when synthesis plays some audio, fails before returning any timestamps, and the session stays open.
Use LiveKit Agents 1.9.1 or later for the [upstream fix](https://github.com/livekit/agents/pull/8775).

Streaming WAV uses 32 kHz mono; streaming MP3 uses 44.1 kHz mono.
The output format and sample rate cannot be changed after constructing the TTS instance.
