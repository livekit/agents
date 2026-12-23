# Gradium plugin for LiveKit Agents

Support for [Gradium](https://gradium.ai/)-hosted models in LiveKit Agents.

More information is available in the docs for the
[TTS](https://docs.livekit.io/agents/integrations/tts/gradium/) and [STT](https://docs.livekit.io/agents/integrations/stt/gradium/) integrations.

## Installation

```bash
pip install livekit-plugins-gradium
```

## Pre-requisites

You'll need an API key from Gradium. It can be set as an environment variable: `GRADIUM_API_KEY`.

You also need to deploy a model to Gradium and will need your model endpoint to configure the plugin.

## Preemptive generation

The STT ends a turn when the server's VAD detects a pause: it asks the server to flush the words
the model still holds, and emits the final transcript on the server's reply. Before that, as soon
as the VAD trips, it sends a `PREFLIGHT_TRANSCRIPT` with the words heard so far. With preemptive generation (on by default), the
LLM request starts earlier and only restarts if the final transcript differs.

To turn it off and only start generation from final transcripts:

```python
from livekit.plugins import gradium

stt = gradium.STT(preflight_trigger=None)
```

### What to expect

In the best case, every word has already been transcribed when the VAD trips, and the LLM
gets its request as soon as the VAD trips instead of when the turn is finalized. The 350 ms
between the trip and the final transcript is measured against the plugin defaults
(`vad_bucket=2`, `vad_threshold=0.9`):

```text
ms              -480        0       300       700     1050        1500    1850
                |           |       |         |       |           |       |
user speech     ████████████                                                   user stops speaking at 0 ms
silence                     ········T·········                                 T: last words transcribed (300 ms); VAD trips at 700 ms
finalize                                      ════════                         flush, then final transcript at 1050 ms

preflight on                                  ────────────────────●            LLM request at 700 ms, first token at 1500 ms
preflight off                                         ────────────────────●    LLM request at 1050 ms, first token at 1850 ms
gain                                                              ◄───────►    first token 350 ms earlier
```

A lower `vad_bucket` or `vad_threshold` makes the VAD trip earlier, closer to the last words.
That ends turns sooner, but a pause in the middle of a sentence is more likely to end the turn
early, and a word still held by the model at the trip makes the final transcript differ from the
preview, which costs a second LLM call. When tuning the VAD parameters, also check the number of
LLM calls to ensure you still benefit from preemptive generation.

### Pauses inside a sentence

By default the first VAD trip ends the turn once the server answers the flush. If the user pauses
mid-sentence and resumes, the sentence is split into two turns and the first LLM request is
wasted. `vad_confirm_steps` trades latency for fewer of those early endings: after the trip, the
turn ends only when the server has answered the flush **and** that many more steps (80 ms each)
had the VAD above `vad_threshold`.

```python
stt = gradium.STT(vad_confirm_steps=3)
```

Steps below the threshold don't count, but don't restart the count either: after the user stops,
the VAD can hover around the threshold for seconds, and that must not hold the turn open. What
keeps the turn open is new words after the flush reply: the user is talking again, the count
restarts, and the next trip flushes again, so words the model held in the meantime are not lost.
The preview is only sent again if the words changed.

The trade-off:

- `0` (default): lowest latency, mid-sentence pauses end the turn.
- `N > 0`: the turn ends once the flush reply has arrived and `N` steps above the threshold have
  followed the trip, so at least `N × 80 ms` after the trip. A pause the user resumes from costs
  an extra flush request, and a second preview if the words changed.
- A sound the model does not transcribe (a breath, an "mm") while the VAD stays above the
  threshold does not keep the turn open.

## Full-duplex TTS

`FullDuplexTTS` speaks several voices together with Gradium's `full-duplex-tts` model. The speakers hear
each other inside one session, so turn-taking and backchannels sound like a real conversation. The
output is one mixed audio track, so it drops in wherever a TTS goes, including an `AgentSession`.

The text picks its speaker with an inline `<speaker id="N">` tag. Text before the first tag goes
to `speaker` (0 by default). Speaker IDs also accept single quotes or no quotes. Optional
`</speaker>` tags are stripped, and the selected speaker continues until the next opening tag.

```python
from livekit.plugins import gradium

tts = gradium.FullDuplexTTS(
    voice_ids=["4SZHfMpw-p46Ywgs", "_6Aslh2DxfmnRLmP"],  # speaker 0, speaker 1
    extra_json_config=gradium.FullDuplexTTSJsonConfig(turn_gap=4),
)

script = (
    '<speaker id="0">So, chess. I keep losing to kids who move instantly,[[ha]] and then type gg. '
    '<speaker id="1">[playful] That is the **most** humbling hobby you could pick.'
)
async for audio in tts.synthesize(script):
    ...
```

Behind an LLM, tell the model to start each speaker's part with its tag. Gradium's
[conversation tags](https://docs.gradium.ai/guides/conversation-tags) include listener reactions
such as `[[oh wow]]`, emotions such as `[whispering]` or `[dramatic:1.5]`, `[laughter]`,
`**stressed**` words and `<break time="1s"/>`. See the
[Full-Duplex TTS guide](https://docs.gradium.ai/guides/full-duplex-tts) for how to write lines that
sound natural.

To let the LLM add emotions, sounds, pauses, and stress with LiveKit's `<expr>` markers, include
`tts.markup.llm_instructions()` in your agent's instructions. `AgentSession(expressive=True)`
does not inject these instructions for `FullDuplexTTS`. Gradium converts the markers in both
`synthesize()` and `stream()`. If your prompt also uses Gradium's native `**stress**`
markers, keep only the emoji filter so the Markdown filter doesn't strip them.

```python
from livekit.agents import Agent, AgentSession

agent = Agent(
    instructions='Write a dialogue. Start each speaker turn with <speaker id="0"> or '
    '<speaker id="1">.\n\n' + (tts.markup.llm_instructions() or ""),
)
session = AgentSession(tts=tts, tts_text_transforms=["filter_emoji"])
```

Set `tts_text_transforms=None` to disable both text filters.

- One `synthesize` call or one stream instance is one Gradium session. For streaming, call
  `end_input()` after the script and create a fresh stream for each segment. Each stream starts with
  the configured `speaker`. Add a speaker tag to select a different opening speaker.
- Provide two or three voices. Speaker 0 is the first voice.
- Omit `separate_output_streams` or set it to `False` in `extra_json_config`. Other values raise
  `ValueError` because `FullDuplexTTS` emits one mixed track.
- A misspelled emotion is skipped silently. Pass `log_level="warning"` to get the server's warning
  in the `livekit.plugins.gradium` logger.
- Use aligned transcripts (`use_tts_aligned_transcript=True`) so the speaker tags don't appear in
  the transcription.
