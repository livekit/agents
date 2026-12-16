# ElevenLabs plugin for LiveKit Agents

Support for voice synthesis with [ElevenLabs](https://elevenlabs.io/).

See [https://docs.livekit.io/agents/integrations/tts/elevenlabs/](https://docs.livekit.io/agents/integrations/tts/elevenlabs/) for more information.

## Installation

```bash
pip install livekit-plugins-elevenlabs
```

## Pre-requisites

You'll need an API key from ElevenLabs. It can be set as an environment variable: `ELEVEN_API_KEY`

## Realtime speech-to-text audio chunks

Configure the outgoing audio chunk duration when creating the STT instance:

```python
from livekit.plugins import elevenlabs

stt = elevenlabs.STT(
    model="scribe_v2_realtime",
    audio_chunk_duration_ms=100,
)
```

`audio_chunk_duration_ms` accepts a positive integer in milliseconds and defaults
to 50. At 100 ms, continuous audio produces approximately 10 audio messages per
second instead of 20, at the cost of up to 50 ms additional buffering. Larger
chunks do not pace reconnect backlogs or guarantee that provider queue errors
are avoided. Flushes send any remaining partial chunk before the commit.

This option applies only to realtime STT and is set at construction time.

## Scribe v3 Live turn prediction

Enable server-side turn prediction with `scribe_v3_live`:

```python
from livekit.plugins import elevenlabs, silero

stt = elevenlabs.STT(
    model="scribe_v3_live",
    commit_strategy="turn_prediction",
    server_vad={"vad_silence_threshold_secs": 2.0},
    vad=silero.VAD.load(),
)
```

Set `turn_handling={"turn_detection": "stt"}` on `AgentSession` to use the
server's commits as turn boundaries. `server_vad` is optional and configures the
VAD fallback. Other models do not support `turn_prediction`.

For `scribe_v3_live` with `turn_prediction`, the plugin requests word timestamps
by default so LiveKit can measure the endpointing delay from the last word.
Pass `include_timestamps=False` when creating the STT instance to opt out.

Set `end_of_turn_threshold` to change the turn probability at which Scribe
commits the turn, from 0.7 to 0.95. The server defaults to 0.9, and lower values
end the turn sooner.

To start the LLM before Scribe commits, set `eager_end_of_turn_threshold`, from
0.3 to 0.95 and at most `end_of_turn_threshold`. Scribe then reports when the
turn has probably ended and when the user resumes, and the plugin passes both on
as a preflight and an interim transcript. Keep preemptive generation enabled on
`AgentSession`.

```python
stt = elevenlabs.STT(
    model="scribe_v3_live",
    commit_strategy="turn_prediction",
    end_of_turn_threshold=0.8,
    eager_end_of_turn_threshold=0.5,
    vad=silero.VAD.load(),
)
```

`preflight_threshold` does the same on the client, by comparing the score of
each partial transcript, and cannot be combined with
`eager_end_of_turn_threshold`. Use a threshold greater than 0 and less than
`end_of_turn_threshold`. The default is `None` (disabled).

> **Warning:** With `scribe_v3_live` and `turn_prediction`, the server can force
> a segment commit after approximately 36 seconds of audio while the user is
> still speaking. Without a local `vad` passed to `elevenlabs.STT`, the plugin
> treats that commit as end of speech and can trigger an early agent response.

The optional local `vad` helps detect forced segment commits during long turns.
The plugin keeps the turn open when the last turn probability is below
`end_of_turn_threshold`,
34–38 seconds of audio have been sent since the previous server commit, and
local VAD still detects speech. The plugin still emits a final transcript for
that segment.
This is a heuristic because the provider does not report why it committed.

If no new segment text arrives, the plugin emits end of speech after the server
silence threshold plus 0.5 seconds (2.0 seconds with the server default).
When new segment text arrives, the plugin cancels this fallback and waits for
the segment's final transcript.
The timer can expire even if background audio keeps local VAD in the speaking
state. Without a local `vad`, automatic server commits continue to end speech.
The plugin logs deferrals at DEBUG and fallback timeouts at WARNING.
Before reconnecting, the plugin finishes any deferred turn.
If local VAD fails, the plugin warns and disables the guard for that connection
while transcription continues.

With a local `vad`, the first partial that emits start of speech enables a
separate timeout for that fresh turn. If no commit arrives and VAD stays silent
for the server silence threshold plus 0.5 seconds (2.0 seconds by default), the
plugin emits end of speech. Further partials do not extend this deadline. VAD
speech cancels the timer; when speech ends, a fresh silence window starts. A
provider commit disables this guard for the rest of that turn, including
continuations after a forced segment commit. The timeout does not promote
partial text to a final transcript. It is limited to `scribe_v3_live` with an
automatic commit strategy and is disabled if local VAD fails.

The other commit strategies are `manual` and `vad`. If `commit_strategy` is
omitted, the plugin uses `vad` when `server_vad` is a dict and `manual` otherwise.
An explicit strategy takes precedence over `server_vad`.

Use `stt.update_options(commit_strategy=...)` to change strategies. This reconnects
active streams, so change strategies between turns. A stream-level strategy
update applies to the owning STT and all its active streams.
